"""Current-policy PUCT admission and search behavior, without fitting."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from manabot.backends.torch.checkpoint import (
    BACKEND as TORCH_BACKEND,
    load_checkpoint,
    save_checkpoint,
)
from manabot.backends.torch.policy import ActorCritic
from manabot.env.decision_settings import DecisionSettings
from manabot.env.match import Match
from manabot.env.observation import ObservationSpace
from manabot.infra.config import ModelConfig
from manabot.infra.identity import file_sha256
from manabot.sim.guidance import PolicyPriorRandomLeafEvaluator, build_registered_player
from manabot.sim.registration import PlayerRegistration, SearchSemantics
from manabot.sim.replay import verify_record
from manabot.sim.search.branch import SELECTED_BRANCH_DRIVER_ID
from manabot.sim.search.puct import (
    AgentLeafEvaluator,
    DeterminizedPuctPlayer,
    puct_source_sha256,
)
from tests.fixtures.observation_rows import observation_arrays
from tests.fixtures.registered_game import play_registered
from tests.fixtures.scene_checkpoint import save_scene_checkpoint
from tests.sim.test_local_update import small_match
from tests.sim.test_mcts import _fresh_engine_and_observation


def _flat_agent(*, categorical: bool = False) -> tuple[ActorCritic, ObservationSpace]:
    torch.set_num_threads(1)
    space = ObservationSpace()
    agent = ActorCritic(
        space,
        ModelConfig(
            hidden_dim=16,
            num_attention_heads=2,
            value_kind="categorical_wdl" if categorical else "scalar",
        ),
    )
    with torch.no_grad():
        for parameter in agent.parameters():
            parameter.zero_()
    return agent, space


@pytest.mark.parametrize("signed", [-1.0, 0.0, 1.0, 2.0])
def test_signed_critic_units_and_actor_inversion(signed: float) -> None:
    env, obs = _fresh_engine_and_observation(51)
    agent, space = _flat_agent()
    agent.value_semantic = "signed_outcome"
    with torch.no_grad():
        agent.value_head[-1].bias.fill_(signed)
    evaluator = AgentLeafEvaluator(agent, space)
    actor = int(env.current_agent_index())
    for hero in (actor, 1 - actor):
        leaf = evaluator.evaluate(
            env, obs, root_player=hero, node_player=actor, seed=0, max_steps=3
        )
        score = (signed + 1) / 2
        assert leaf.root_value == pytest.approx(score if hero == actor else 1 - score)


def test_categorical_critic_preserves_expected_win_score() -> None:
    env, obs = _fresh_engine_and_observation(51)
    agent, space = _flat_agent(categorical=True)
    with torch.no_grad():
        agent.value_head[-1].bias.copy_(torch.tensor([0.2, 0.3, 0.5]).log())
    actor = int(env.current_agent_index())
    leaf = AgentLeafEvaluator(agent, space).evaluate(
        env, obs, root_player=actor, node_player=actor, seed=0, max_steps=3
    )
    assert leaf.root_value == pytest.approx(0.5 + 0.3 / 2)


def test_checkpoint_semantics_are_required_and_cannot_contradict_architecture(
    tmp_path: Path,
) -> None:
    agent, space = _flat_agent()
    path = tmp_path / "unknown.pt"
    configs = Match(small_match()).to_rust()
    save_checkpoint(agent, space, path, player_configs=configs)
    loaded, _ = load_checkpoint(str(path))
    with pytest.raises(ValueError, match="explicit value semantic"):
        AgentLeafEvaluator(loaded, space)
    AgentLeafEvaluator(loaded, space, value_mode="neutral")
    for semantic in ("signed_outcome", "win_logit"):
        save_checkpoint(
            agent,
            space,
            path,
            player_configs=configs,
            extra={"value_semantic": semantic},
        )
        loaded, _ = load_checkpoint(str(path))
        assert loaded.value_semantic == semantic
    categorical, _ = _flat_agent(categorical=True)
    save_checkpoint(
        categorical,
        space,
        path,
        player_configs=configs,
        extra={"value_semantic": "win_logit"},
    )
    with pytest.raises(ValueError, match="conflict"):
        load_checkpoint(str(path))
    save_checkpoint(
        agent,
        space,
        path,
        player_configs=configs,
        extra={"value_semantic": "probability"},
    )
    with pytest.raises(ValueError, match="unsupported checkpoint value semantic"):
        load_checkpoint(str(path))


def test_nonfinite_values_and_incomplete_offers_fail_closed() -> None:
    env, obs = _fresh_engine_and_observation(51)
    agent, space = _flat_agent()
    agent.value_semantic = "signed_outcome"
    evaluator = AgentLeafEvaluator(agent, space)
    with pytest.raises(ValueError, match="complete legal offers"):
        evaluator.root_priors(env, obs, action_count=env.action_count() + 1)
    with torch.no_grad():
        agent.value_head[-1].bias.fill_(float("nan"))
    with pytest.raises(ValueError, match="nonfinite"):
        evaluator.root_priors(env, obs, action_count=env.action_count())


def test_live_player_deadline_yields_no_decision() -> None:
    env, obs = _fresh_engine_and_observation(51)
    agent, space = _flat_agent()
    agent.value_semantic = "signed_outcome"
    player = DeterminizedPuctPlayer(
        4, worlds=1, max_steps=3, evaluator=AgentLeafEvaluator(agent, space)
    )
    wrapper = SimpleNamespace(_engine=env, match=Match(small_match()))
    player.start_game(wrapper, 0)
    player.deadline = 1.0
    with pytest.raises(TimeoutError):
        player.act(wrapper, observation_arrays(space, obs))
    assert player.stats.decisions == 0


def test_scene_leaf_evaluators_score_every_legal_offer(tmp_path: Path) -> None:
    torch.set_num_threads(1)
    env, obs = _fresh_engine_and_observation(51)
    path = tmp_path / "scene.safetensors"
    save_scene_checkpoint(path, DecisionSettings())
    agent, space = TORCH_BACKEND.load_policy(str(path))
    count = env.action_count()
    assert count > 1
    actor = int(env.current_agent_index())
    leaf = AgentLeafEvaluator(agent, space)
    priors = leaf.root_priors(env, obs, action_count=count)
    assert len(priors) == count and priors.sum() == pytest.approx(1)
    own = leaf.evaluate(
        env, obs, root_player=actor, node_player=actor, seed=0, max_steps=3
    )
    other = leaf.evaluate(
        env, obs, root_player=1 - actor, node_player=actor, seed=0, max_steps=3
    )
    assert own.root_value == pytest.approx(1 - other.root_value)
    prior_only = PolicyPriorRandomLeafEvaluator(agent, space)
    np.testing.assert_allclose(
        prior_only.root_priors(env, obs, action_count=count), priors, rtol=1e-6
    )
    with pytest.raises(ValueError, match="complete legal offers"):
        leaf.root_priors(env, obs, action_count=count + 1)

    save_scene_checkpoint(
        path, DecisionSettings(max_actions=1, action_overflow="first-legal")
    )
    agent, space = TORCH_BACKEND.load_policy(str(path))
    with pytest.raises(ValueError, match="complete legal offers"):
        AgentLeafEvaluator(agent, space).root_priors(env, obs, action_count=count)


@pytest.mark.parametrize("scene", [False, True], ids=["v11", "scene"])
def test_registered_puct_completes_games_and_replays(
    tmp_path: Path, scene: bool
) -> None:
    torch.set_num_threads(1)
    torch.manual_seed(15)
    if scene:
        path = tmp_path / "fixture.safetensors"
        save_scene_checkpoint(
            path, DecisionSettings(), player_configs=Match(small_match()).to_rust()
        )
        agent, _ = TORCH_BACKEND.load_policy(str(path))
    else:
        space = ObservationSpace()
        agent = ActorCritic(
            space,
            ModelConfig(hidden_dim=16, num_attention_heads=2),
        )
        path = tmp_path / "fixture.pt"
        save_checkpoint(
            agent,
            space,
            path,
            player_configs=Match(small_match()).to_rust(),
            extra={"value_semantic": "signed_outcome"},
        )
    identity = "0" * 64
    common = dict(
        role="challenger",
        compute_class_id="bounded-fixture",
        information_boundary="acting-viewer-only-v1",
        content_suite="tiny-fixture",
        observation_abi_sha256=identity,
        action_abi_sha256=identity,
        matchup_sha256=identity,
        player_seed_derivation_id="fixture-seed",
    )
    candidate = PlayerRegistration(
        **common,
        player_id="puct-fixture",
        display_name="PUCT fixture",
        runner_kind="checkpoint",
        checkpoint_sha256=file_sha256(path),
        checkpoint_bytes=path.stat().st_size,
        parameter_count=agent.parameter_count,
        training_seed=15,
        artifact_id="untrained-fixture-15",
        evidence_class="fixture",
        player_spec=dict(
            kind="agent_puct",
            sims=2,
            worlds=1,
            c_puct=1.5,
            max_steps=2,
            device="cpu",
            batch_size=1,
            value_mode="learned",
            branch_audit=True,
            branch_driver_id=SELECTED_BRANCH_DRIVER_ID,
            implementation_source_sha256=puct_source_sha256(),
        ),
        search_call_seed_derivation_id="mcts-mix-player-seed-decision-v1",
        search_semantics=SearchSemantics(
            branch_audit=True,
            root_prior="checkpoint-canonical-policy/v1",
            leaf_evaluator="checkpoint-declared-value-win-score/v1",
        ),
    )
    bad = candidate.model_dump()
    bad["player_spec"]["worlds"] = 3
    with pytest.raises(ValueError, match="invalid agent PUCT"):
        PlayerRegistration.model_validate(bad)
    drift = candidate.model_copy(
        update={
            "player_spec": {
                **candidate.player_spec,
                "implementation_source_sha256": identity,
            }
        }
    )
    with pytest.raises(ValueError, match="source drift"):
        build_registered_player(
            drift, seed=1, checkpoint_path=str(path), backend=TORCH_BACKEND
        )
    wrong_bytes = candidate.model_copy(update={"checkpoint_sha256": identity})
    with pytest.raises(ValueError, match="byte identity drift"):
        build_registered_player(
            wrong_bytes, seed=1, checkpoint_path=str(path), backend=TORCH_BACKEND
        )
    opponent = PlayerRegistration(
        **common,
        player_id="random-fixture",
        display_name="Random",
        runner_kind="code",
        source_sha256=identity,
        player_spec={"kind": "random"},
    )
    for leg in range(2):
        registrations = [candidate, opponent] if leg == 0 else [opponent, candidate]
        game = play_registered(
            registrations, str(path), small_match(), deal_seed=93, player_seed=7
        )
        end = game.record.games[0].end
        assert end is not None and end.status == "complete"
        receipt, _ = verify_record(game.record, failed=False)
        assert receipt.passed, receipt
