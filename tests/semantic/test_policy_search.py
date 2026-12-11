"""Independent view-only policies search native games without training imports."""

from collections.abc import Callable
from dataclasses import replace
import random

import numpy as np
import pytest

from manabot.verify.text_observation import keep_opening_hands
import managym
from managym import search
from managym.policy import (
    PolicyDecision,
    PolicyDescriptor,
    PolicyRunner,
    PolicyView,
)
from managym.search import (
    SearchConfig,
    SearchError,
    regularized_update,
    search_decision,
    search_decision_stages,
    search_descriptor,
)


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def perf_counter(self) -> float:
        return self.now


class IndependentSession:
    def __init__(
        self,
        *,
        seed: int = 0,
        invalid: str | None = None,
        clock: Clock | None = None,
        expire_after: int = 1,
    ) -> None:
        self.rng = random.Random(seed)
        self.invalid = invalid
        self.clock = clock
        self.expire_after = expire_after
        self.evaluations: list[managym.ObservationBatch] = []
        self.closed = False

    def observe(self, view: PolicyView) -> None:
        pass

    def choose(self, view: PolicyView) -> PolicyDecision:
        raise AssertionError("Search must not choose with the live session")

    def observation_layout(self) -> managym.ObservationLayout:
        return managym.ObservationLayout(policy_history=True)

    def evaluate(
        self, batch: managym.ObservationBatch
    ) -> tuple[np.ndarray, np.ndarray]:
        assert not self.closed
        self.evaluations.append(batch)
        if self.clock and len(self.evaluations) >= self.expire_after:
            self.clock.now = 31
        counts = batch.action_counts
        logits = np.full((len(counts), max(counts)), -np.inf)
        for row, count in enumerate(counts):
            logits[row, :count] = 0
            if count > 2:
                logits[row, 1] = -np.inf
                logits[row, 0] = np.log(2)
        if self.invalid == "alignment":
            logits = logits[:0]
        if self.invalid == "support":
            logits[:] = -np.inf
        if self.invalid in ("nan_logit", "positive_infinity"):
            logits[0, 0] = np.nan if self.invalid == "nan_logit" else np.inf
        values = np.full(
            len(counts),
            {
                "nonfinite": np.nan,
                "range": 1.25,
            }.get(self.invalid, 0.25),
        )
        return logits, values

    def close(self) -> None:
        assert not self.closed
        self.closed = True


def _game(*, closed: bool = False) -> tuple[managym.Env, managym.Observation]:
    engine = managym.Env(seed=42)
    observation, _ = engine.reset(
        managym.GameSetup(
            [
                managym.PlayerConfig("a", {"Mountain": 12, "Gray Ogre": 12}),
                managym.PlayerConfig("b", {"Forest": 12, "Llanowar Elves": 12}),
            ],
            decklists="closed" if closed else "open",
        )
    )
    assert observation.decklists_closed is closed
    return engine, observation


def _runner(session: IndependentSession, seat: int) -> PolicyRunner:
    return PolicyRunner(
        session,
        PolicyDescriptor("Independent", "test", "fixed-runner", supports_search=True),
        seat,
    )


def test_positional_search_config_keeps_its_world_budget() -> None:
    config = SearchConfig("local_update", "physical_deal", 16, 12, 30, 0.02, 1)
    assert config == SearchConfig(worlds=16, depth=12)
    with pytest.raises(ValueError, match="exactly one"):
        SearchConfig("local_update", "physical_deal", 16, rollouts=32)


def test_independent_search_preserves_live_game_rng_and_zero_support() -> None:
    engine, observation = _game()
    live = IndependentSession()
    runner = _runner(live, int(engine.current_agent_index()))
    original = engine.state_digest()
    rng = live.rng.getstate()
    spec = SearchConfig(worlds=2, depth=2)
    decision = search_decision(runner, engine, observation, spec, seed=7)
    assert engine.state_digest() == original
    assert live.rng.getstate() == rng
    assert [batch.batch_size for batch in live.evaluations] == [1, 4, 4]
    assert not live.closed
    assert decision.mirror is not None and decision.belief is not None
    assert decision.mirror.worlds == decision.belief.sampled_worlds == 2
    assert decision.mirror.rollouts == 2 * sum(p > 0 for p in decision.mirror.prior)
    assert decision.belief.model == "managym.determinize/physical-deal/v2"
    prior = np.array(decision.mirror.prior)
    np.testing.assert_allclose(
        decision.probabilities,
        regularized_update(
            prior,
            np.array(decision.search_scores, dtype=np.float64),
            np.full(len(prior), 1 / len(prior)),
            alpha=spec.alpha,
            beta=spec.beta,
        ),
    )
    assert np.array_equal(np.array(decision.probabilities) > 0, prior > 0)
    assert decision.probabilities[decision.action] > 0
    repeated = search_decision(runner, engine, observation, spec, seed=7)
    assert repeated.action == decision.action
    assert repeated.mirror is not None
    assert repeated.mirror.receipt_sha256 == decision.mirror.receipt_sha256


def test_search_widens_offer_limits_for_the_root_and_its_rollouts() -> None:
    class NarrowSession(IndependentSession):
        def observation_layout(self) -> managym.ObservationLayout:
            return managym.ObservationLayout(
                limits=managym.ObservationLimits(actions=1, relations=1),
                policy_history=True,
            )

    deck = {"Mountain": 6, "Gray Ogre": 6, "Hill Giant": 6, "Lightning Bolt": 6}
    engine = managym.Env(seed=42)
    engine.reset(
        managym.GameSetup(
            [managym.PlayerConfig("a", deck), managym.PlayerConfig("b", deck)]
        )
    )
    # The first seat mulligans, so the second seat's keep or mulligan leads to a
    # card to bottom: more offers than the root has.
    observation = engine.step(1)[0]
    seat = int(engine.current_agent_index())
    count = len(observation.action_space.actions)
    child = engine.clone_env()
    assert len(child.step(0)[0].action_space.actions) > count > 1

    live = NarrowSession()
    decision = search_decision(
        _runner(live, seat),
        engine,
        observation,
        SearchConfig(worlds=2, depth=2),
        seed=7,
    )

    assert len(decision.probabilities) == count
    assert decision.mirror is not None and decision.mirror.rollouts > 0
    root, *rollouts = [batch.layout.limits for batch in live.evaluations]
    assert root.actions == count
    defaults = managym.ObservationLimits()
    assert rollouts and all(
        (limits.actions, limits.relations) == (defaults.actions, defaults.relations)
        for limits in rollouts
    )


def test_search_leaf_values_follow_the_rollout_actor_perspective() -> None:
    engine, observation = _game()
    viewer = int(engine.current_agent_index())
    live = IndependentSession()
    decision = search_decision(
        _runner(live, viewer),
        engine,
        observation,
        SearchConfig(worlds=1, depth=1),
        seed=19,
    )
    assert decision.mirror is not None
    assert [batch.batch_size for batch in live.evaluations] == [
        1,
        len(decision.mirror.searched_actions),
    ]
    rng = np.random.default_rng(19 ^ 0x345ABC)
    world = engine.clone_env()
    world.determinize(seed=int(rng.integers(0, 2**63)), perspective=viewer)
    for action, (prior, score) in enumerate(
        zip(decision.mirror.prior, decision.search_scores, strict=True)
    ):
        if prior == 0:
            assert score is None
            continue
        branch = world.clone_env()
        branch.step(action)
        assert score == pytest.approx(
            0.25 if branch.current_agent_index() == viewer else -0.25
        )


def test_search_is_independent_of_the_actual_hidden_deal() -> None:
    engine, observation = _game()
    seat = int(engine.current_agent_index())
    alternative = engine.clone_env()
    alternative.determinize(seed=1007, perspective=seat)
    assert engine.semantic_viewer_state_hash(
        seat
    ) == alternative.semantic_viewer_state_hash(seat)
    spec = SearchConfig(worlds=2, depth=2)
    first = search_decision(
        _runner(IndependentSession(), seat), engine, observation, spec, seed=18
    )
    second = search_decision(
        _runner(IndependentSession(), seat),
        alternative,
        observation,
        spec,
        seed=18,
    )
    assert first.mirror is not None and second.mirror is not None
    assert first.mirror.receipt_sha256 == second.mirror.receipt_sha256
    assert first.probabilities == second.probabilities


def test_search_evaluates_the_live_root_projection_with_recent_events() -> None:
    engine, observation = _game()
    observation = keep_opening_hands(engine, observation)
    action = next(
        index
        for index, choice in enumerate(observation.action_space.actions)
        if int(choice.action_type) == int(managym.ActionEnum.PRIORITY_PLAY_LAND)
    )
    observation, *_ = engine.step(action)
    assert observation.recent_events
    assert not engine.observation_for_player(
        int(engine.current_agent_index())
    ).recent_events
    session = IndependentSession()
    search_decision(
        _runner(session, int(engine.current_agent_index())),
        engine,
        observation,
        SearchConfig(worlds=1, depth=1),
        seed=8,
    )
    received = session.evaluations[0]
    expected = managym.encode_observation_batch(
        [observation], session.observation_layout()
    )
    assert received.to_bytes() == expected.to_bytes()


def test_runner_retains_search_evidence_and_complete_composition_identity() -> None:
    engine, observation = _game()
    runner = _runner(IndependentSession(), int(engine.current_agent_index()))
    base = runner.descriptor
    spec = SearchConfig(worlds=1, depth=1)
    runner.configure_search(spec, seed=7)
    assert runner.descriptor.id != base.id
    assert runner.descriptor.config["base_policy"] == base.id
    assert runner.descriptor.base_policy == base
    first_id = runner.descriptor.id
    runner.configure_search(SearchConfig(worlds=2, depth=1), seed=7)
    assert runner.descriptor.id != first_id
    original = engine.state_digest()
    action = runner(engine, observation)
    assert runner.last_decision is not None and runner.last_decision.mirror is not None
    assert action == runner.last_decision.action
    assert runner.last_decision.mirror.worlds == 2
    assert engine.state_digest() == original
    with pytest.raises(ValueError, match="cannot change"):
        runner.configure_search(None, seed=7)


def test_search_identity_binds_execution_and_keeps_display_metadata_separate() -> None:
    base = PolicyDescriptor(
        "First label", "independent", "test-runner", supports_search=True
    )
    spec = SearchConfig(worlds=1, depth=1)
    original = search_descriptor(base, spec)
    renamed = search_descriptor(
        replace(base, name="Better label", group="Training run"), spec
    )
    assert original.id == renamed.id
    assert (
        original.id
        != search_descriptor(replace(base, runner="changed-runner"), spec).id
    )


def test_closed_decklists_refuse_before_policy_evaluation() -> None:
    engine, observation = _game(closed=True)
    live = IndependentSession()
    original = engine.state_digest()
    with pytest.raises(SearchError, match="decklist closed") as failure:
        search_decision(
            _runner(live, int(engine.current_agent_index())),
            engine,
            observation,
            SearchConfig(worlds=1, depth=1),
            seed=0,
        )
    assert failure.value.reason == "mirror_world_unavailable"
    assert live.evaluations == []
    assert engine.state_digest() == original


@pytest.mark.parametrize(
    "invalid",
    ["alignment", "support", "nan_logit", "positive_infinity", "nonfinite", "range"],
)
def test_invalid_search_outputs_commit_nothing(
    invalid: str,
) -> None:
    engine, observation = _game()
    original = engine.state_digest()
    live = IndependentSession(invalid=invalid)
    runner = _runner(live, int(engine.current_agent_index()))
    with pytest.raises(SearchError) as failure:
        search_decision(
            runner, engine, observation, SearchConfig(worlds=1, depth=1), seed=3
        )
    assert failure.value.reason == "mirror_invalid_evaluation"
    assert engine.state_digest() == original
    assert not live.closed


@pytest.mark.parametrize("recurrent", [False, True])
def test_unsupported_or_recurrent_policy_cannot_search(recurrent: bool) -> None:
    engine, observation = _game()
    live = IndependentSession()
    runner = _runner(live, int(engine.current_agent_index()))
    runner = PolicyRunner(
        live,
        replace(runner.base_descriptor, supports_search=recurrent, recurrent=recurrent),
        runner.seat,
    )
    with pytest.raises(SearchError, match="current view|does not support"):
        search_decision(runner, engine, observation, SearchConfig(), seed=0)
    assert live.evaluations == []


def test_search_timeout_preserves_pending_decision_and_allows_explicit_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, observation = _game()
    original = engine.state_digest()
    clock = Clock()
    monkeypatch.setattr(search, "time", clock)
    live = IndependentSession(clock=clock)
    runner = _runner(live, int(engine.current_agent_index()))
    with pytest.raises(SearchError) as failure:
        search_decision(
            runner, engine, observation, SearchConfig(worlds=1, depth=1), seed=4
        )
    assert failure.value.reason == "mirror_deadline_exceeded"
    assert engine.state_digest() == original
    live.clock = None
    decision = search_decision(
        runner, engine, observation, SearchConfig(worlds=1, depth=1), seed=4
    )
    assert decision.probabilities[decision.action] > 0
    assert engine.state_digest() == original


def test_completed_probe_survives_a_refinement_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, observation = _game()
    runner = _runner(IndependentSession(), int(observation.agent.player_index))
    original = engine.state_digest()
    spec = SearchConfig(worlds=17, depth=1)
    stages = list(search_decision_stages(runner, engine, observation, spec, seed=8))
    assert [stage.mirror.worlds for stage in stages if stage.mirror] == [16, 17]
    clock = Clock()
    monkeypatch.setattr(search, "time", clock)
    late = _runner(IndependentSession(clock=clock, expire_after=3), runner.seat)
    retained = search_decision(late, engine, observation, spec, seed=8)
    assert retained.mirror is not None and stages[0].mirror is not None
    assert retained.mirror.receipt_sha256 == stages[0].mirror.receipt_sha256
    assert retained.mirror.seconds == clock.now
    assert engine.state_digest() == original


def test_prior_floor_restricts_the_simplex_and_skips_a_certain_choice() -> None:
    engine, observation = _game()
    session = IndependentSession()
    runner = _runner(session, int(observation.agent.player_index))
    spec = SearchConfig(rollouts=1000, depth=12, prior_floor=1)
    [decision] = search_decision_stages(runner, engine, observation, spec, seed=1)
    assert decision.mirror is not None
    assert decision.mirror.worlds == 0
    assert decision.mirror.rollouts == 0
    assert decision.mirror.searched_actions == []
    assert decision.probabilities[decision.action] == 1
    assert all(score is None for score in decision.search_scores)
    assert len(session.evaluations) == 1


def test_search_identity_binds_the_prior_floor_on_the_same_support() -> None:
    engine, observation = _game()
    runner = _runner(IndependentSession(), int(observation.agent.player_index))
    first = SearchConfig(worlds=1, prior_floor=0)
    second = replace(first, prior_floor=0.01)
    descriptor = search_descriptor(runner.base_descriptor, first, source="fixture")
    assert (
        descriptor.id
        != search_descriptor(runner.base_descriptor, second, source="fixture").id
    )
    a = search_decision(runner, engine, observation, first, seed=1)
    b = search_decision(runner, engine, observation, second, seed=1)
    assert a.probabilities == b.probabilities and a.mirror and b.mirror
    assert a.mirror.receipt_sha256 != b.mirror.receipt_sha256


def test_prior_floor_keeps_worlds_and_rngs_for_remaining_actions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine, observation = _game()
    observation = keep_opening_hands(engine, observation)
    for _ in range(32):
        if engine.action_count() >= 3:
            break
        preferred = next(
            (
                i
                for i, action in enumerate(observation.action_space.actions)
                if action.action_type == managym.ActionEnum.PRIORITY_PLAY_LAND
            ),
            0,
        )
        observation, *_ = engine.step(preferred)
    else:
        pytest.fail("fixture did not reach three legal choices")

    class LowPriorSession(IndependentSession):
        def evaluate(
            self, batch: managym.ObservationBatch
        ) -> tuple[np.ndarray, np.ndarray]:
            logits, values = super().evaluate(batch)
            if len(self.evaluations) == 1:
                logits[0] = -np.inf
                logits[0, :3] = np.log([0.7, 0.295, 0.005])
            return logits, values

    captures: list[search.Root] = []
    original = search.rollout_values

    def track(
        roots: list[search.Root],
        evaluate: search.Evaluate,
        layout: managym.ObservationLayout,
        *,
        depth: int,
        threads: int,
        check: Callable[[], None],
    ) -> list[search.RolloutValues]:
        captures.extend(roots)
        return original(
            roots, evaluate, layout, depth=depth, threads=threads, check=check
        )

    monkeypatch.setattr(search, "rollout_values", track)
    for floor in (0, 0.01):
        runner = _runner(LowPriorSession(), int(observation.agent.player_index))
        spec = SearchConfig(worlds=3, depth=2, prior_floor=floor)
        [decision] = search_decision_stages(runner, engine, observation, spec, seed=23)
    full, pruned = captures
    assert full.actions == [0, 1, 2]
    assert pruned.actions == [0, 1]
    assert full.rollout_seeds is not None
    assert pruned.rollout_seeds == [row[:2] for row in full.rollout_seeds]
    # Academy materializes these worlds before admitting their snapshots.
    assert all(isinstance(world, managym.GameSnapshot) for world in full.worlds)
    assert all(isinstance(world, managym.GameSnapshot) for world in pruned.worlds)
    assert [
        world.state_digest
        for world in full.worlds
        if isinstance(world, managym.GameSnapshot)
    ] == [
        world.state_digest
        for world in pruned.worlds
        if isinstance(world, managym.GameSnapshot)
    ]
    assert decision.search_scores[2] is None and decision.probabilities[2] == 0
