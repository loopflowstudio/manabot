"""Sweep prefixes preserve paired worlds and Etude's fixed-deal schedule."""

from dataclasses import replace

import numpy as np
import pytest

from experiments.search_sweep import (
    CHAMPION_CHECKPOINT,
    GPU_CHECKPOINT,
    Budget,
    PositionRecord,
    Recording,
    ataraxos_budget,
    profiler_seconds,
    report,
    score_prefix,
    seatings,
    training_jobs,
)
from manabot.infra.profiler import Profiler
import managym
from managym.search import Root, regularized_update, rollout_values


def test_prefix_uses_requested_depth_worlds_and_common_world_differences() -> None:
    record = Recording(
        PositionRecord(
            deal_seed=42,
            commands=5,
            turn=3,
            viewer_state_hash="hash",
            prior=[0.60, 0.39, 0.01],
            world_seconds=0,
            rollout_seconds=0,
            evaluation_seconds=0,
            evaluation_rows=[],
            simulated_commands=0,
        ),
        np.array(
            [
                [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                [[0.2, 0.4, 1], [0.6, 0.4, 1], [-1, 1, 1]],
            ]
        ),
    )
    budget = Budget(2, 2, 0.02)
    prefix = score_prefix(record, budget)
    expected = regularized_update(
        np.array([0.60 / 0.99, 0.39 / 0.99, 0.0]),
        np.array([0.4, 0.4, np.nan]),
        np.full(3, 1 / 3),
        alpha=budget.alpha,
        beta=budget.beta,
    )
    np.testing.assert_array_equal(prefix.target, expected)
    assert prefix.paired_se == pytest.approx(0.2)
    assert prefix.searched_actions == 2
    assert score_prefix(record, replace(budget, depth=1)).paired_se == 0
    skip = score_prefix(record, replace(budget, prior_floor=0.5))
    np.testing.assert_array_equal(skip.target, [1, 0, 0])
    assert skip.searched_actions == 0 and skip.paired_se is None


@pytest.mark.parametrize(
    ("offers", "worlds", "rollouts"), [(2, 500, 1000), (3, 334, 1002), (4, 250, 1000)]
)
def test_ataraxos_budget_tries_every_offer_in_each_world(
    offers: int, worlds: int, rollouts: int
) -> None:
    budget = ataraxos_budget(offers)
    assert budget == Budget(worlds, 40, 0, alpha=0.002, beta=0.02)
    assert budget.worlds * offers == rollouts


def test_finalists_share_deals_and_checkpoint_with_distinct_match_keys() -> None:
    panels = seatings(GPU_CHECKPOINT, deals=3)
    first, second = panels[:3], panels[3:]
    assert [panel.config for panel in first] == [panel.config for panel in second]
    assert len({panel.matches()[0].key for panel in panels}) == 6
    for panels_for_arm, beta in ((first, 0.02), (second, 1.0)):
        for panel in panels_for_arm:
            assert panel.games == 1  # A vector arena match owns all four legs.
            assert panel.config.precision == "float32"
            search, base = panel.players
            assert search.checkpoint == base.checkpoint == GPU_CHECKPOINT
            config = search.config["local_update"]
            assert config["worlds"] == 16
            assert config["depth"] == 12
            assert config["prior_floor"] == 0.01
            assert config["alpha"] == 0.02
            assert config["beta"] == beta
            assert config["sampling"] == "physical_deal"
            assert set(search.config) == {"local_update"}
            assert not base.config


def test_benchmark_job_and_flame_report_declare_nested_timers() -> None:
    jobs = training_jobs()
    assert [job.name for job in jobs] == [
        "ataraxos-w64",
        "ataraxos-w64-compact",
        "ataraxos-w384l8-paired",
    ]
    checkpoints = [GPU_CHECKPOINT, GPU_CHECKPOINT, CHAMPION_CHECKPOINT]
    for job, checkpoint in zip(jobs, checkpoints, strict=True):
        assert job.inputs[0].name == "policy"
        assert job.inputs[0].sha256 == checkpoint.artifact.sha256
        assert job.smoke is not None
    compact, champion = jobs[1:]
    assert "compare_forward_rows" not in compact.config.model_dump()
    assert champion.config.compare_forward_rows == 256
    assert champion.config.compare_repeats == 3
    assert champion.config.model_copy(
        update={
            "compare_forward_rows": compact.config.compare_forward_rows,
            "compare_repeats": compact.config.compare_repeats,
        }
    ) == compact.config
    assert champion.config.compare_baseline
    assert champion.config.bucketed_shapes and champion.config.live_tokens
    page = report()
    assert any(panel.kind == "flame" and panel.prefix == "time/" for panel in page.perf)

    engine = managym.Env(seed=42)
    from tests.env.test_game_snapshot import setup

    engine.reset(setup("open"))
    snap = engine.snapshot()
    viewer = snap.acting_player
    assert viewer is not None
    actions = list(range(engine.action_count()))
    root = Root(viewer, [snap], [1.0], actions, [[10 + a for a in actions]])
    profiler = Profiler(enabled=True)

    def fake_eval(batch: managym.ObservationBatch) -> tuple[np.ndarray, np.ndarray]:
        with profiler.track("prepare"):
            counts = batch.action_counts
        with profiler.track("forward"):
            with profiler.track("transfer"):
                pass
            with profiler.track("model"):
                logits = np.zeros((len(counts), max(counts)))
                values = np.full(len(counts), 0.1)
            with profiler.track("readback"):
                pass
            with profiler.track("mask"):
                pass
        return logits, values

    with profiler.track("search"):
        with profiler.track("rollout"):
            rollout_values(
                [root],
                fake_eval,
                managym.ObservationLayout(),
                depth=2,
                threads=1,
                check=lambda: None,
                profiler=profiler,
            )
    phases = profiler_seconds(profiler)
    expected = {
        "time/search",
        "time/search/rollout",
        "time/search/rollout/load",
        "time/search/rollout/step",
        "time/search/rollout/encode",
        "time/search/rollout/gather",
        "time/search/rollout/prepare",
        "time/search/rollout/forward",
        "time/search/rollout/forward/transfer",
        "time/search/rollout/forward/model",
        "time/search/rollout/forward/readback",
        "time/search/rollout/forward/mask",
        "time/search/rollout/sample",
    }
    assert expected <= set(phases)
    children_sum = sum(
        phases[key]
        for key in (
            "time/search/rollout/load",
            "time/search/rollout/step",
            "time/search/rollout/encode",
            "time/search/rollout/gather",
            "time/search/rollout/prepare",
            "time/search/rollout/forward",
            "time/search/rollout/sample",
        )
    )
    assert children_sum <= phases["time/search/rollout"] + 1e-6
