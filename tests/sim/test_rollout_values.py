"""Batched search uses native positions and keeps their world and action order."""

from dataclasses import replace
from itertools import islice

import numpy as np
import pytest

from manabot.belief.deck_belief import UniformDeckBelief, deck_evidence
from manabot.env.decision_settings import DecisionSettings
from manabot.infra.profiler import Profiler
from manabot.scene.rows import SceneRows, SceneSpace
from manabot.sim.search.deck_worlds import hypothesized_worlds
from manabot.sim.search.flat_mirror import turn_reader
import managym
from managym.decision import DecisionFrame
from managym.search import (
    Root,
    SearchError,
    _RolloutVectorCache,
    physical_search_worlds,
    policy_probabilities,
    rollout_values,
)
from tests.env.test_game_snapshot import setup
from tests.sim.test_closed_deck_search import _history, _tla_root


def uniform(
    batch: managym.ObservationBatch,
) -> tuple[np.ndarray, np.ndarray]:
    counts = batch.action_counts
    return np.zeros((len(counts), max(counts))), np.full(len(counts), 0.25)


def test_policy_probabilities_mask_each_prefix_and_keep_zero_support() -> None:
    logits = np.array([[1000, -np.inf, 1001, np.nan], [2, np.inf, np.nan, np.inf]])
    many, one = policy_probabilities(logits, [3, 1])
    np.testing.assert_allclose(many, np.array([1.0, 0.0, np.e]) / (1 + np.e))
    np.testing.assert_array_equal(one, [1.0])
    assert policy_probabilities(logits[:0], []) == []
    for count in (0, -1, 2, 5):
        with pytest.raises(SearchError, match="Invalid legal-action logits"):
            policy_probabilities(logits[1:], [count])
    for invalid in (-np.inf, np.nan, np.inf):
        with pytest.raises(SearchError, match="Invalid legal-action logits"):
            policy_probabilities(np.array([[invalid]]), [1])


def test_rollout_mana_override_leaves_only_the_live_prefix_exportable() -> None:
    engine = managym.Env(seed=42)
    engine.reset(setup("open"))
    engine.step(0)
    root = engine.snapshot()
    record = root.to_replay_json()
    for mode in ("auto", "manual"):
        branch = root.restore(managym.RestoreOptions._rollout(mana_payment=mode))
        with pytest.raises(managym.AgentError, match="no replayable prefix"):
            branch.snapshot().to_replay_json()
    for invalid in ("automatic", True):
        with pytest.raises(ValueError, match="mana_payment"):
            managym.RestoreOptions._rollout(mana_payment=invalid)
    assert engine.snapshot().to_replay_json() == record
    assert (
        managym.GameSnapshot.from_replay_json(record).state_digest == root.state_digest
    )


def test_threaded_rollouts_preserve_scalar_play_and_the_source() -> None:
    engine = managym.Env(seed=42, decision_memory_include_own=True)
    engine.reset(setup("open"))
    snapshot = engine.snapshot()
    viewer = snapshot.acting_player
    assert viewer is not None
    worlds = [
        snapshot.restore(managym.RestoreOptions.determinize(viewer, seed)).snapshot()
        for seed in range(4)
    ]
    actions = list(range(engine.action_count()))
    seeds = [[100 * row + action for action in actions] for row in range(len(worlds))]
    root = Root(viewer, worlds, [0.25] * len(worlds), actions, seeds)
    layout = managym.ObservationLayout()
    [scalar_threads] = rollout_values(
        [root], uniform, layout, depth=6, threads=1, check=lambda: None
    )
    profiler = Profiler()
    observed_rows: list[int] = []
    trace: list[list[int]] = []

    def evaluate(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        observed_rows.append(batch.batch_size)
        return uniform(batch)

    [parallel_threads] = rollout_values(
        [root],
        evaluate,
        layout,
        depth=6,
        threads=8,
        forward_rows=3,
        command_trace=trace,
        check=lambda: None,
        profiler=profiler,
    )
    assert max(observed_rows) == 3
    stats = profiler.get_stats()
    for phase in ("step", "encode", "load/step"):
        assert stats[phase]["total_time"] > 0
    assert stats["load/encode"]["total_time"] == 0
    np.testing.assert_array_equal(scalar_threads.by_depth, parallel_threads.by_depth)
    np.testing.assert_array_equal(scalar_threads.commands, parallel_threads.commands)
    np.testing.assert_array_equal(scalar_threads.terminal, parallel_threads.terminal)
    assert engine.state_digest() == snapshot.state_digest
    assert snapshot.skip_trivial
    assert snapshot.decision_memory_enabled and snapshot.decision_memory_include_own

    for row, world in enumerate(worlds):
        for col, action in enumerate(actions):
            branch = world.restore(
                managym.RestoreOptions.exact(enable_decision_memory=False)
            )
            rng = np.random.default_rng(seeds[row][col])
            for depth in range(6):
                assert trace[depth][row * len(actions) + col] == (
                    -1 if branch.is_game_over() else action
                )
                if not branch.is_game_over():
                    _, _, _, truncated, _ = branch.step(action)
                    assert not truncated
                if branch.is_game_over():
                    winner = branch.winner_index()
                    signed = (
                        0.0 if winner is None else (1.0 if winner == viewer else -1.0)
                    )
                else:
                    signed = 0.25 if branch.current_agent_index() == viewer else -0.25
                    count = branch.action_count()
                    action = int(rng.choice(count, p=np.full(count, 1 / count)))
                assert parallel_threads.by_depth[depth, row, col] == signed


def test_reused_rollout_vector_packs_a_smaller_wave_in_logical_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = managym.Env(seed=42)
    engine.reset(setup("open"))
    snapshot = engine.snapshot()
    viewer = snapshot.acting_player
    assert viewer is not None
    root = Root(viewer, [snapshot] * 3, [1 / 3] * 3, [0, 1], [[1, 2], [3, 4], [5, 6]])
    layout = managym.ObservationLayout(limits=managym.ObservationLimits(actions=1))

    def evaluate(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        logits, _ = uniform(batch)
        return logits, np.linspace(0.1, 0.9, batch.batch_size)

    options = dict(
        depth=3, threads=2, action_overflow="first-legal", check=lambda: None
    )
    trace_fresh: list[list[int]] = []
    [fresh] = rollout_values(
        [root], evaluate, layout, command_trace=trace_fresh, **options
    )
    vectors = []
    new_vector = managym.VectorEnv

    def track_vector(*args, **kwargs):
        vector = new_vector(*args, **kwargs)
        vectors.append(vector)
        return vector

    monkeypatch.setattr(managym, "VectorEnv", track_vector)
    with _RolloutVectorCache() as cache:
        rollout_values([root, root], evaluate, layout, _vector_cache=cache, **options)
        trace_reused: list[list[int]] = []
        profiler = Profiler()
        [reused] = rollout_values(
            [root],
            evaluate,
            layout,
            command_trace=trace_reused,
            profiler=profiler,
            _vector_cache=cache,
            **options,
        )

    assert len(vectors) == 1
    # Six live branches fill three slots in each of the two native partitions.
    rows = vectors[0]._active_observation_rows([True] * 16)
    assert [slot for slot, row in enumerate(rows) if row is not None] == [
        0,
        1,
        2,
        8,
        9,
        10,
    ]
    assert not cache.vectors
    assert trace_fresh == trace_reused
    assert trace_reused[0] == [0, 1, 0, 1, 0, 1]
    assert profiler.get_stats()["load/encode"]["total_time"] == 0
    np.testing.assert_array_equal(reused.by_depth, fresh.by_depth)
    np.testing.assert_array_equal(reused.commands, fresh.commands)
    np.testing.assert_array_equal(reused.terminal, fresh.terminal)
    assert reused.truncated_decisions == fresh.truncated_decisions > 0


def test_reused_rollout_vector_works_with_scene_space(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = managym.Env(seed=42)
    engine.reset(setup("open"))
    snapshot = engine.snapshot()
    viewer = snapshot.acting_player
    assert viewer is not None
    root = Root(viewer, [snapshot] * 3, [1 / 3] * 3, [0, 1], [[1, 2], [3, 4], [5, 6]])
    space = SceneSpace(DecisionSettings(max_actions=1, action_overflow="first-legal"))

    def evaluate(batch: SceneRows) -> tuple[np.ndarray, np.ndarray]:
        counts = batch.action_counts
        return np.zeros((len(counts), max(counts))), np.linspace(0.1, 0.9, len(counts))

    options = dict(
        depth=3, threads=2, action_overflow="first-legal", check=lambda: None
    )
    trace_fresh: list[list[int]] = []
    [fresh] = rollout_values(
        [root], evaluate, space, command_trace=trace_fresh, **options
    )
    vectors = []
    new_vector = managym.VectorEnv

    def track_vector(*args, **kwargs):
        vector = new_vector(*args, **kwargs)
        vectors.append(vector)
        return vector

    monkeypatch.setattr(managym, "VectorEnv", track_vector)
    with _RolloutVectorCache() as cache:
        rollout_values([root, root], evaluate, space, _vector_cache=cache, **options)
        trace_reused: list[list[int]] = []
        [reused] = rollout_values(
            [root],
            evaluate,
            space,
            command_trace=trace_reused,
            _vector_cache=cache,
            **options,
        )

    assert len(vectors) == 1
    assert not cache.vectors
    assert trace_fresh == trace_reused
    np.testing.assert_array_equal(reused.by_depth, fresh.by_depth)
    np.testing.assert_array_equal(reused.commands, fresh.commands)
    np.testing.assert_array_equal(reused.terminal, fresh.terminal)
    assert reused.truncated_decisions == fresh.truncated_decisions > 0


def test_weighted_deck_worlds_share_a_frontier_and_leave_the_root_intact() -> None:
    fmt = managym.format.Limited.of_boosters(["tla"])
    belief = UniformDeckBelief(fmt)
    engine = _tla_root()
    digest = engine.state_digest()
    viewer = engine.current_agent_index()
    assert viewer is not None
    evidence = deck_evidence(engine, _history(engine, viewer), fmt)
    sampled = belief.sample(evidence, count=2, seed=7)
    batch = replace(
        sampled,
        samples=tuple(
            replace(sample, weight=weight)
            for sample, weight in zip(sampled.samples, (0.25, 0.75), strict=True)
        ),
    )
    worlds = hypothesized_worlds(engine, batch, fmt, seed=7).worlds
    assert len(worlds) == 2
    weights = [world.sample.weight for world in worlds]
    root = Root(viewer, [world.engine for world in worlds], weights, [0], [[11], [12]])
    rows: list[int] = []

    def evaluate(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        rows.append(batch.batch_size)
        logits, _ = uniform(batch)
        return logits, np.linspace(0.1, 0.9, batch.batch_size)

    [result] = rollout_values(
        [root], evaluate, managym.ObservationLayout(), depth=2, check=lambda: None
    )
    assert rows == [2, 2]
    np.testing.assert_array_equal(result.pooled, np.asarray(weights) @ result.values)
    assert result.pooled[0] != pytest.approx(result.values.mean())
    assert engine.state_digest() == digest


def test_physical_rollout_prefix_matches_a_smaller_pruned_search() -> None:
    engine = _tla_root("open")
    frame = DecisionFrame.from_json(engine.semantic_decision_frame_json())
    viewer = frame.actor
    viewer_hash = engine.semantic_viewer_state_hash(viewer)
    actions = list(range(len(frame.offers)))
    assert len(actions) >= 2

    def check() -> None:
        pass

    def run(count: int, offers: list[int], depth: int) -> np.ndarray:
        worlds = list(
            islice(
                physical_search_worlds(
                    engine, frame, viewer_hash, seed=17, check=check
                ),
                count,
            )
        )
        root = Root.from_physical_worlds(viewer, worlds, offers)
        [result] = rollout_values(
            [root], uniform, managym.ObservationLayout(), depth=depth, check=check
        )
        return result.by_depth

    largest = run(4, actions, 5)
    smaller = run(2, actions[-2:], 3)
    np.testing.assert_array_equal(smaller, largest[:3, :2, -2:])


def test_turn_limits_follow_each_root_and_leave_terminal_outcomes_exact() -> None:
    engine = managym.Env(seed=42)
    engine.reset(setup("open"))
    engine.step(0)
    engine.step(0)

    def pass_priority() -> int:
        frame = DecisionFrame.from_json(engine.semantic_decision_frame_json())
        return next(
            i
            for i, offer in enumerate(frame.offers)
            if offer["verb"] == "pass_priority"
        )

    def root(action: int) -> Root:
        snapshot = engine.snapshot()
        assert snapshot.acting_player is not None
        return Root(snapshot.acting_player, [snapshot], [1.0], [action], [[7]])

    engine.step(pass_priority())
    assert engine.decision_observation().turn.turn_number == 1
    early = root(pass_priority())
    engine.step(pass_priority())
    assert engine.decision_observation().turn.turn_number == 2
    late = root(pass_priority())

    for _ in range(64):
        terminal = root(0)
        engine.step(0)
        if engine.is_game_over():
            break
    else:
        pytest.fail("fixture did not reach a terminal action")
    winner = engine.winner_index()
    assert winner is not None
    terminal_score = 1 if winner == terminal.viewer else -1

    def choose_last(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        counts = np.asarray(batch.action_counts)
        logits = np.full((len(counts), counts.max()), -np.inf)
        logits[np.arange(len(counts)), counts - 1] = 0
        return logits, np.full(len(counts), 0.25)

    layout = managym.ObservationLayout()
    options = dict(
        depth=5, threads=1, check=lambda: None, _read_turns=turn_reader(layout)
    )
    roots = [early, late, terminal]
    with pytest.raises(ValueError, match="one limit per root"):
        rollout_values(roots, choose_last, layout, _turn_limits=[2], **options)
    first, second, ended = rollout_values(
        roots, choose_last, layout, _turn_limits=[2, 3, 100], **options
    )
    assert first.commands.item() == 1
    assert second.commands.item() == 3
    for result, turn in ((first, 2), (second, 3)):
        assert not result.terminal.item()
        assert result.leaf_turns.item() == turn
        assert result.values.item() == -0.25  # the next turn's chooser
        assert result.by_depth[-1].item() == -0.25
    assert ended.terminal.item() and ended.commands.item() == 1
    np.testing.assert_array_equal(ended.by_depth, terminal_score)


def board(rows: SceneRows) -> tuple[np.ndarray, np.ndarray]:
    """Uniform play with a value that depends on each row's own board."""
    return np.zeros((len(rows), rows.action_capacity)), rows.node_counts / 4096


@pytest.mark.parametrize("complete_offers", [False, True])
def test_format_rollouts_match_across_pools_and_chunks(complete_offers: bool) -> None:
    engine = managym.Env(seed=42)
    engine.reset(setup("open"))
    snapshot = engine.snapshot()
    viewer = snapshot.acting_player
    assert viewer is not None
    actions = list(range(engine.action_count()))
    seeds = [list(actions), [100 + action for action in actions]]
    worlds = [
        snapshot.restore(managym.RestoreOptions.determinize(viewer, seed)).snapshot()
        for seed in range(2)
    ]
    root = Root(viewer, worlds, [0.5, 0.5], actions, seeds)
    space = SceneSpace(complete_offers=complete_offers)
    [whole] = rollout_values(
        [root], board, space, depth=5, threads=1, check=lambda: None
    )
    [chunked] = rollout_values(
        [root], board, space, depth=5, forward_rows=3, check=lambda: None
    )
    np.testing.assert_array_equal(whole.by_depth, chunked.by_depth)
    np.testing.assert_array_equal(whole.commands, chunked.commands)
    assert whole.leaf_turns is not None and (whole.leaf_turns >= 1).all()
    # The rows are the native Scene of the position each branch reached.
    for col, action in enumerate(actions):
        branch = worlds[0].restore()
        branch.step(action)
        if not branch.is_game_over():
            expected = space.encode(branch)
            sign = 1 if branch.current_agent_index() == viewer else -1
            assert whole.by_depth[0, 0, col] == sign * expected.node_counts[0] / 4096


def test_format_rollouts_cap_or_keep_offers_past_the_action_limit() -> None:
    engine = managym.Env(seed=42)
    engine.reset(setup("open"))
    viewer = engine.current_agent_index()
    assert viewer is not None
    root = Root(viewer, [engine], [1.0], [0], [[0]])
    narrow = DecisionSettings(max_actions=1)

    def run(space: SceneSpace, overflow: str) -> int:
        [result] = rollout_values(
            [root],
            board,
            space,
            depth=3,
            action_overflow=overflow,
            check=lambda: None,
        )
        return result.truncated_decisions

    assert run(SceneSpace(narrow, complete_offers=True), "error") == 0
    capped = SceneSpace(DecisionSettings(max_actions=1, action_overflow="first-legal"))
    assert run(capped, "first-legal") > 0
    with pytest.raises(managym.ObservationCapacity):
        run(SceneSpace(narrow), "error")
