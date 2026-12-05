"""Sweep prefixes preserve paired worlds and Etude's fixed-deal schedule."""

from dataclasses import replace
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from experiments.search_sweep import (
    CHAMPION_CHECKPOINT,
    GPU_CHECKPOINT,
    BenchConfig,
    Budget,
    PositionRecord,
    Recording,
    ataraxos,
    ataraxos_budget,
    open_session,
    report,
    score_prefix,
    seatings,
    training_jobs,
)
from manabot.backends.torch import placement
from manabot.backends.torch.policy import ActorCritic
from manabot.infra.profiler import ForwardMetrics, Profiler
from manabot.policy.checkpoint import PolicyCheckpoint
from manabot.policy.inference import HostForward, InferenceLayout
from manabot.sim import policy_provider
from manabot.sim.registration import EvalPrecision
from managym.search import regularized_update
from tests.fixtures.search_checkpoint import write_search_checkpoint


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


def test_benchmark_jobs_bind_checkpoints_budgets_and_flame_report() -> None:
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
    assert (
        champion.config.model_copy(
            update={
                "compare_forward_rows": compact.config.compare_forward_rows,
                "compare_repeats": compact.config.compare_repeats,
            }
        )
        == compact.config
    )
    assert champion.config.compare_baseline
    assert champion.config.bucketed_shapes and champion.config.live_tokens
    page = report()
    assert any(panel.kind == "flame" and panel.prefix == "time/" for panel in page.perf)


def test_cpu_benchmark_times_the_real_rollout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    checkpoint = tmp_path / "search.safetensors"
    write_search_checkpoint(checkpoint)
    config = BenchConfig(turns=(3,), rollouts=8, depth=2, repeats=2, threads=1)
    with open_session(checkpoint) as (descriptor, session):
        first, second = ataraxos(descriptor, session, config)
    assert first.target == second.target and first.action == second.action
    for row in (first, second):
        assert row.evaluation_rows == [row.rollouts] * config.depth
        assert row.simulated_commands == row.rollouts * config.depth
        phases = row.phases
        rollout = "time/search/rollout"
        assert row.forward_seconds == pytest.approx(phases[f"{rollout}/forward"])
        assert row.stepping_seconds == pytest.approx(
            phases[f"{rollout}/step"] + phases[f"{rollout}/load/step"]
        )
        assert row.encoding_seconds == pytest.approx(
            phases[f"{rollout}/encode"] + phases[f"{rollout}/load/encode"]
        )
        for phase in (
            "load",
            "step",
            "encode",
            "gather",
            "sample",
            "prepare",
            "forward/transfer",
            "forward/model",
            "forward/readback",
            "forward/mask",
        ):
            assert phases[f"{rollout}/{phase}"] > 0
        children = sum(
            seconds
            for name, seconds in phases.items()
            if name.rpartition("/")[0] == rollout
        )
        assert children <= phases[rollout] <= phases["time/search"] <= row.seconds


def test_cuda_benchmark_binds_compaction_in_the_policy_and_evaluator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = tmp_path / "search.safetensors"
    write_search_checkpoint(checkpoint)
    load_forward = placement.load_forward

    def load_on_cpu(
        path: Path | PolicyCheckpoint,
        precision: EvalPrecision,
        device_name: Literal["cpu", "cuda", "mps"],
        *,
        compiled: bool,
        profiler: Profiler,
        metrics: ForwardMetrics | None,
    ) -> tuple[ActorCritic, HostForward]:
        assert device_name == "cuda"
        assert compiled
        return load_forward(path, precision, "cpu", profiler=profiler, metrics=metrics)

    def select_cuda(*, checkpoints: tuple[Path, ...]) -> Literal["cuda"]:
        assert checkpoints == (checkpoint,)
        return "cuda"

    monkeypatch.setattr(policy_provider, "baseline_device", select_cuda)
    monkeypatch.setattr(placement, "load_forward", load_on_cpu)
    with open_session(checkpoint) as (compact, compact_session):
        assert compact.runner == compact_session.runner_identity
        assert compact.runner == policy_provider.runner_identity(
            "cuda",
            "float32",
            InferenceLayout.fastest("cuda", attention_on=True, rows=1),
        )
    with open_session(checkpoint, layout=InferenceLayout.PADDED) as (
        padded,
        padded_session,
    ):
        assert padded.runner == padded_session.runner_identity
        assert padded.runner == policy_provider.runner_identity(
            "cuda", "float32", InferenceLayout.PADDED
        )
    assert padded.id != compact.id
