"""Batched search uses native positions and keeps their world and action order."""

from dataclasses import replace
from itertools import islice

import numpy as np
import pytest

from manabot.belief.deck_belief import UniformDeckBelief, deck_evidence
from manabot.infra.profiler import Profiler
from manabot.sim.search.deck_worlds import hypothesized_worlds
import managym
from managym.decision import DecisionFrame
from managym.search import Root, physical_search_worlds, rollout_values
from tests.env.test_game_snapshot import setup
from tests.sim.test_closed_deck_search import _history, _tla_root


def uniform(
    batch: managym.ObservationBatch,
) -> tuple[np.ndarray, np.ndarray]:
    counts = batch.action_counts
    return np.zeros((len(counts), max(counts))), np.full(len(counts), 0.25)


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
    for phase in ("step", "encode", "load/step", "load/encode"):
        assert stats[phase]["total_time"] > 0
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
