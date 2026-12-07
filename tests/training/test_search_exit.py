"""Exercise closed-deck search targets through real native games and Adam."""

from pathlib import Path

import numpy as np
import pytest
import torch

from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.checkpoint import load_policy
from manabot.backends.torch.policy import ActorCritic
from manabot.backends.torch.rl import NumericalError
from manabot.env.match import Match
from manabot.recipes.builders import gray_ogre_self_play
from manabot.sim.search.local_update_receipt import LocalSearchConfig
from manabot.training.learning import DampedPolicyLearning
from manabot.training.loops import search_exit as exit_loop
from manabot.training.loops.self_play import (
    CLOCKS,
    Counts,
    FreshRun,
    collection_layout,
    create,
    device_settings,
    self_play,
    write_milestone,
)
from manabot.training.state.game_errors import (
    GameAttempt,
    GameErrorPolicy,
    GameErrorState,
    settle,
)
from manabot.training.state.training_setup import admitted_setup
from manabot.training.updates.search_target import (
    SearchTargetLearning,
    cross_fitted_value,
    search_policy,
    search_target_loss,
    update_search_target_iteration,
)
import managym
from tests.fixtures.training_records import recording


def settings() -> exit_loop.SearchExit:
    base = gray_ogre_self_play(horizon=2)
    assert base.match is not None
    base = base.model_copy(
        update={
            "match": base.match.model_copy(update={"decklists": "closed"}),
            "learning": DampedPolicyLearning(
                gradient="damped_policy",
                ema=None,
                minibatch_rows=4,
                learning_rate_min=5e-5,
                learning_rate_max=5e-5,
            ),
            "game_errors": GameErrorPolicy(recover_capacity=True),
            "checkpoint_learner": False,
            "checkpoint_every": 1,
            "transitions": 1,
        }
    )
    return exit_loop.SearchExit(
        self_play=base,
        search=LocalSearchConfig(rollouts=4, depth=2, prior_floor=0.01, beta=0.02),
        target_learning=SearchTargetLearning(epochs=1),
        batch_roots=6,
        search_streams=2,
    )


def assert_closed(batch: managym.ObservationBatch) -> None:
    seat_axis, offsets, _ = batch.tables()["decklists"]
    spans = np.frombuffer(offsets, dtype=np.int32)
    assert seat_axis and (spans[1::2] == spans[2::2]).all()
    assert (spans[::2][:-1] < spans[1::2]).all()


def test_real_closed_deck_rollouts_learn_and_reopen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ex = settings()
    base = ex.self_play
    rng = np.random.default_rng(79101)
    rollout_values = exit_loop.rollout_values
    sample_root = exit_loop.search_root
    calls: list[int] = []
    attempted = 0
    checks = 0
    attempts: list[GameAttempt] = []
    error_policy = base.game_errors
    assert error_policy is not None

    def record_attempt(state: GameErrorState, attempt: GameAttempt) -> GameErrorState:
        attempts.append(attempt)
        return settle(state, attempt, error_policy)

    def bounded() -> None:
        nonlocal checks
        checks += 1
        assert checks < 2000, "fixture should finish its quota and drain"

    def sometimes_unavailable(*args, **kwargs):
        nonlocal attempted
        attempted += 1
        if attempted == 1:
            raise managym.InfeasibleHypothesis("fixture: unsampleable root")
        return sample_root(*args, **kwargs)

    def inspect_rollouts(roots, evaluate, layout, **kwargs):
        calls.append(len(roots))
        for root in roots:
            assert len(root.worlds) == 2
            for world in root.worlds:
                assert world.restore().decision_observation().decklists_closed

        def checked(batch):
            assert_closed(batch)
            return evaluate(batch)

        return rollout_values(roots, checked, layout, **kwargs)

    monkeypatch.setattr(exit_loop, "search_root", sometimes_unavailable)
    monkeypatch.setattr(exit_loop, "rollout_values", inspect_rollouts)
    with device_settings(base):
        learner, ema = create(base, seed=17)
        assert isinstance(learner.agent, ActorCritic)
        collection = exit_loop.collect_search_targets(
            ex, learner, rng, seed=4, check=bounded, record_attempt=record_attempt
        )
        assert max(calls) == 2
        assert collection.fallbacks == 1
        assert attempted == ex.batch_roots + 1
        assert collection.games == 2
        assert collection.game_errors.completed == 2
        targets = collection.targets
        assert len(targets) == ex.batch_roots
        assert all(
            t.outcome in (-1, 0, 1) and t.played_action in t.actions for t in targets
        )
        assert all(t.values.shape == (2, len(t.actions)) for t in targets)
        cursor = 0
        for attempt in attempts:
            env = managym.Env(seed=attempt.seed)
            env.reset(Match(attempt.matchup).to_rust())
            for action in attempt.actions:
                assert isinstance(action, int)
                _, _, terminated, truncated, info = env.step(action)
                assert not truncated
            assert terminated
            winner = info.get("winner_index")
            for target in targets[cursor : cursor + attempt.valid_samples]:
                assert target.outcome == (
                    0 if winner is None else 1 if winner == target.viewer else -1
                )
            cursor += attempt.valid_samples
        assert cursor == len(targets)
        rows = [t.observation for t in targets]
        batch = rows[0][0].gather(rows)
        assert_closed(batch)
        layout = collection_layout(base)
        agent = learner.agent
        assert agent.training
        prepared = on_device(agent.prepare(batch, layout=layout), learner.device)
        with torch.no_grad(), agent.inference_scope(layout=layout) as inference:
            collected_logits, collected_value = agent(inference.prepare(batch))
            learned_logits, learned_value = agent(prepared)
        torch.testing.assert_close(collected_logits, learned_logits)
        torch.testing.assert_close(collected_value, learned_value)

        def update(learning):
            return update_search_target_iteration(
                learner,
                targets,
                learning,
                rng,
                alpha=ex.search.alpha,
                learning_rate=5e-5,
                max_grad_norm=0.267,
                minibatch_rows=4,
                layout=layout,
            )

        first = update(ex.target_learning)
        assert first["optimizer_steps"] == 2
        assert first["value_mse"] > 0
        # Even with Adam momentum from the first update, policy-only ExIt
        # leaves critic-specific weights and their Adam steps untouched.
        critic = dict(agent.value_head.named_parameters())
        before = {name: param.detach().clone() for name, param in critic.items()}
        policy = tuple(agent.policy_head.parameters())
        policy_before = [param.detach().clone() for param in policy]
        update(ex.target_learning.model_copy(update={"value_coef": 0.0}))
        assert any(
            not torch.equal(param, old)
            for param, old in zip(policy, policy_before, strict=True)
        )
        for name, param in critic.items():
            assert param.grad is None
            torch.testing.assert_close(param, before[name], rtol=0, atol=0)

        path = write_milestone(
            base,
            FreshRun(tmp_path, 17),
            learner,
            ema,
            Counts(updates=1),
            setup=admitted_setup(base, agent, None),
        )
        load_policy(path)


def test_target_temperature_changes_loss_without_recollecting() -> None:
    prior = np.array([0.7, 0.3])
    q = np.array([-0.1, 0.3])
    logits = torch.tensor([[2.0, -1.0, -torch.inf]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])

    def objective(beta: float):
        target = search_policy(prior, [0, 1], q, alpha=0.02, beta=beta)
        policy = torch.tensor([[*target, 0.0]], dtype=torch.float32)
        return search_target_loss(
            logits,
            torch.zeros(1),
            valid,
            policy,
            None,
            None,
            SearchTargetLearning(),
        )[0]

    sharp, soft = objective(0.02), objective(0.3)
    assert sharp > soft
    sharp.backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0, 2] == 0
    with torch.no_grad():
        logits[0, 0] = torch.nan
    with pytest.raises(NumericalError, match="nonfinite_legal_logits"):
        objective(0.02)


def test_cross_fit_does_not_reward_selecting_the_luckiest_action() -> None:
    rng = np.random.default_rng(10)
    prior = np.full(4, 0.25)
    actions = list(range(4))
    cross_fit, same_sample = [], []
    for scores in rng.choice([-1.0, 1.0], size=(512, 8, 4)):
        cross_fit.append(
            cross_fitted_value(prior, actions, scores, alpha=0.02, beta=0.02)
        )
        q = scores.mean(axis=0)
        same_sample.append(search_policy(prior, actions, q, alpha=0.02, beta=0.02) @ q)
    assert abs(np.mean(cross_fit)) < 0.05
    assert np.mean(same_sample) > 0.25


def test_canonical_rl_stops_and_publishes_on_active_time(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("ETUDE_OUT", str(tmp_path / "out"))
    with recording(
        experiment="search_exit",
        run="pure_rl",
        seed=17,
        clocks=CLOCKS,
        directory=tmp_path / "track",
    ) as run:
        path = self_play(
            settings().self_play, run, updates=4, max_training_seconds=1e-9
        )
        assert run.at("updates") == 1
        assert run.at("training_seconds") > 1e-9
        assert run.at("learner_transitions") > 0
    assert path.name == "00000001-raw.safetensors"
    load_policy(path)
