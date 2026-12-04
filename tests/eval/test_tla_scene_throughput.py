"""Verify the frozen roster split and the admitted equal-time comparisons."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from decimal import Decimal
import json
from pathlib import Path
from types import SimpleNamespace

from etude.checkpoints import CheckpointRecord
from etude.controller.declarations import read_training_jobs
from etude.eval.query import statsdb
from etude.eval.records import Benchmark, Match, assemble
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.experiment import state_of
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.records import ArtifactRef
from etude.train.read import read_all
import pytest

from experiments import tla_scene_throughput as study, tla_scene_timing as timing
from experiments.tla_frontier import LARGE, SMALL, corpus
from manabot.eval.tla_control import read_endpoint_deals
from manabot.eval.tla_trophy_deals import held_out_deal, held_out_pairing
from manabot.infra.identity import canonical_sha256
from manabot.recipes.tla_trophy_pools import POOLS, corpus_input, corpus_path
from manabot.sim.card_evidence import GameTrace, retain_evidence
from tests.eval.test_card_evaluation import card_fixture
from tests.fixtures.training_records import recording


def test_strength_jobs_share_the_raw_export_grid_and_equal_update_endpoint() -> None:
    smoke, scene, v11 = study.training_jobs()
    assert smoke.seeds == (study.SMOKE_SEED,)
    assert scene.seeds == v11.seeds == study.SEEDS
    assert smoke.config.updates == 10
    assert (
        scene.config.updates
        == study.SCENE_CEILING
        > study.ENDPOINT
        == v11.config.updates
    )
    assert all(
        job.config.updates % study.EXPORT_EVERY == 0
        and job.config.checkpoint_every == study.EXPORT_EVERY
        and job.config.checkpoint_weights == "raw"
        and job.config.streams == 16
        for job in (smoke, scene, v11)
    )
    assert len(study.SEEDS) * (scene.max_usd + v11.max_usd) == Decimal("9.80")


def test_timing_is_one_job_with_alternating_matched_arms(tmp_path: Path) -> None:
    [request] = read_training_jobs(Path(study.__file__), ("--stage", "timing"))
    assert request.job.name == "timing"
    assert request.job.max_usd == Decimal("1.50")
    assert request.job.max_attempts == 1

    config = timing.TimingConfig()
    arms = list(timing.timing_arms(config))
    matched, probes = arms[:6], arms[6:]
    assert [arm.scorer for arm in matched] == [
        "scene-pre-r14",
        "scene",
        "v11",
        "v11",
        "scene",
        "scene-pre-r14",
    ]
    assert all(arm.updates == 5 for arm in matched)
    for arm in matched:
        settings = timing.reading(config, arm, tmp_path).settings
        assert (
            settings.streams == settings.collection_rows == settings.learner_rows == 16
        )
        assert settings.learning.minibatch_rows is None
        assert settings.precision == "bf16"
    assert [arm.execution_rows for arm in probes] == [64, 64, 128, 128, 256, 256, 64]
    assert probes[-1].size == "w160l8" and probes[-1].updates == 5
    assert all(arm.minibatch_rows == 256 for arm in probes)


def test_timing_uses_collected_rows_and_only_top_level_active_time() -> None:
    rows = [
        {
            "rows": 1000,
            "retained": 75,
            "time/collection": 2,
            "time/learning": 1,
            "time/learning/minibatches": 0.8,
            "learner_forwards": 4,
            "optimizer_exposures": 64,
            "numerical/optimizer_steps": 1,
        },
        {
            "rows": 500,
            "retained": 25,
            "time/collection": 1,
            "time/learning": 1,
            "learner_forwards": 2,
            "optimizer_exposures": 16,
            "numerical/optimizer_steps": 1,
        },
    ]
    summary = timing.timing_summary(rows)
    assert summary["active_ms_per_row"] == 3.5
    assert summary["phase_ms_per_row"]["time/learning/minibatches"] == 0.8
    assert summary["learner_rows_per_forward"] == pytest.approx(80 / 6)
    assert summary["optimizer_steps"] == 2


def test_preparation_timing_pairs_all_workloads_and_keeps_their_receipts_separate() -> (
    None
):
    [request] = read_training_jobs(
        Path(study.__file__), ("--stage", "timing-preparation")
    )
    assert request.job.name == "timing-preparation"
    assert request.job.seeds != (timing.SEED,)
    config = timing.TimingConfig(compare_preparation=True)
    arms = list(timing.timing_arms(config))
    forward, reverse = arms[:12], arms[12:]
    assert forward == [replace(arm, block=1) for arm in reversed(reverse)]
    assert len({arm.workload for arm in forward}) == 6
    readings = []
    for arm in arms:
        ms = 1 if arm.size == SMALL else 3
        if arm.implementation == "chunk-numeric":
            ms *= 2 if arm.block == 1 else 4
        readings.append(
            (
                arm,
                [
                    {
                        "rows": 1000,
                        "time/collection": ms,
                        "time/learning": 0,
                        "learner_forwards": 1,
                        "optimizer_exposures": 1,
                        "numerical/optimizer_steps": 1,
                    },
                ]
                * 2,
            )
        )
    summaries = timing.summarize_workloads(readings)
    assert len(summaries) == 6
    for summary in summaries:
        assert summary["chunk_numeric_over_eager_by_block"] == {1: 2, 2: 4}
        assert summary["minibatch_rows"] == (
            None if summary["execution_rows"] == 16 else 256
        )
    medium = next(
        s for s in summaries if s["size"] == LARGE and s["execution_rows"] == 16
    )
    assert medium["implementations"]["scene-eager"]["active_ms_per_row"] == 3
    small = next(
        s for s in summaries if s["size"] == SMALL and s["execution_rows"] == 16
    )
    assert small["implementations"]["scene-eager"]["active_ms_per_row"] == 1


def test_compile_timing_pairs_all_workloads_and_measures_break_even() -> None:
    [request] = read_training_jobs(Path(study.__file__), ("--stage", "timing-compile"))
    assert request.job.name == "timing-compile"
    config = timing.TimingConfig(compare_compile=True)
    arms = list(timing.timing_arms(config))
    forward, reverse = arms[:12], arms[12:]
    assert forward == [replace(arm, block=1) for arm in reversed(reverse)]
    assert len({arm.workload for arm in forward}) == 6
    assert all(timing.reading(config, arm).chunk_numeric for arm in arms)
    readings = []
    for arm in arms:
        compiled = arm.implementation == "compiled"
        active = 1 if compiled and arm.block == 1 else 2
        warm = {
            "rows": 1000,
            "time/collection": active,
            "time/learning": 0,
            "learner_forwards": 1,
            "optimizer_exposures": 1,
            "numerical/optimizer_steps": 1,
            "compile/seconds": 0,
        }
        cold = warm | {"time/collection": 50, "compile/seconds": 10 if compiled else 0}
        recompile = warm | {"compile/seconds": 2, "time/collection": active + 2}
        readings.append((arm, [cold, recompile, warm, warm, warm]))
    summaries = timing.summarize_workloads(readings)
    assert len(summaries) == 6
    for summary in summaries:
        assert summary["compiled_over_eager_by_block"] == {1: 0.5, 2: 1}
        assert summary["compile_break_even_updates_by_block"] == {1: 12, 2: None}


def test_recurrence_timing_pairs_eager_and_chunked_learning_at_all_workloads() -> None:
    [request] = read_training_jobs(
        Path(study.__file__), ("--stage", "timing-recurrence")
    )
    assert request.job.name == "timing-recurrence"
    assert request.job.seeds == (timing.RECURRENCE_SEED,)
    assert request.job.max_usd == Decimal("3.37")
    config = timing.TimingConfig(compare_recurrence=True)
    arms = list(timing.timing_arms(config))
    forward, reverse = arms[:12], arms[12:]
    assert forward == [replace(arm, block=1) for arm in reversed(reverse)]
    assert len({arm.workload for arm in forward}) == 6
    assert all(timing.reading(config, arm).chunk_numeric for arm in arms)
    warm = {
        "rows": 1000,
        "time/collection": 1,
        "time/learning": 1,
        "learner_forwards": 1,
        "optimizer_exposures": 1,
        "numerical/optimizer_steps": 1,
    }
    readings = [
        (arm, [warm, warm | {"time/learning": arm.block / 2}])
        if arm.implementation == "chunked-gru"
        else (arm, [warm, warm])
        for arm in arms
    ]
    summaries = timing.summarize_workloads(readings)
    assert len(summaries) == 6
    for summary in summaries:
        assert summary["chunked_gru_over_eager_by_block"] == {1: 0.75, 2: 1}


@pytest.mark.parametrize("gpu_name", ["NVIDIA RTX PRO 6000 Blackwell", "NVIDIA L40S"])
def test_compile_timing_records_cuda_hardware(
    gpu_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    gpu = SimpleNamespace(name=gpu_name, uuid="test-device")
    run = SimpleNamespace(
        out=tmp_path, seed=timing.COMPILE_SEED, log=lambda *a, **k: None
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: gpu)
    monkeypatch.setattr(timing, "probe_hardware", lambda: {"gpu_name": gpu_name})
    monkeypatch.setattr(timing, "source_commit", lambda _: "test-revision")
    monkeypatch.setattr(timing, "track", lambda **_: nullcontext(run))
    monkeypatch.setattr(timing, "timing_arms", lambda _: [timing.Arm("scene", 1, 16)])
    monkeypatch.setattr(
        timing, "measure_run", lambda *a, **k: {"rows": [], "recipe_settings": {}}
    )

    timing.train_timing(timing.TimingConfig(compare_compile=True))

    receipt = json.loads((tmp_path / "timing.json").read_text())
    assert receipt["mode"] == "cuda"
    assert receipt["hardware"] == {"gpu_name": gpu_name, "gpu_uuid": "test-device"}
    with pytest.raises(ValueError, match="needs an NVIDIA L4"):
        timing.train_timing(timing.TimingConfig(compare_preparation=True))


@pytest.mark.experiment_data(POOLS)
def test_frozen_deals_are_playable_and_disjoint_from_training() -> None:
    assert study.DEAL_INDICES == tuple(
        i for i in range(74) if i not in {5, 6, 8, 15, 26, 27, 30, 35, 38, 49}
    )
    training = corpus()
    training_mains = {tuple(sorted(deck.main.items())) for deck in training.decks}
    held_out_mains = {
        tuple(sorted(deck.main.items()))
        for index in study.DEAL_INDICES
        for deck in held_out_pairing(
            held_out_deal(index), corpus_path(), study.CORPUS_SHA256
        ).matchup.lists
    }
    assert len(training.decks) == 134
    assert training.decklists == "open"
    assert len(held_out_mains) == 128
    assert training_mains.isdisjoint(held_out_mains)


def checkpoint(
    run: str, update: int, seconds: float | None, weights: str = "raw"
) -> CheckpointRecord:
    return CheckpointRecord(
        run=run,
        experiment="tla_scene_throughput",
        ordinal=update + 1,
        at={
            "updates": update,
            **({"training_seconds": seconds} if seconds is not None else {}),
        },
        artifact=ArtifactRef(
            uri=f"file:///test/{run}/{update:08d}-{weights}.safetensors",
            sha256=f"{update:064x}",
            size_bytes=1,
        ),
    )


def run(
    family: study.Family,
    points: Sequence[tuple[int, float]],
    *,
    seed: int = study.SEEDS[0],
    finished: bool = True,
) -> TrainingRunSummary:
    name = f"{family}@{seed}"
    return replace(
        TrainingRunSummary.queued(name, "tla_scene_throughput", family, seed),
        checkpoints=Checkpoints(
            [checkpoint(name, update, seconds) for update, seconds in points]
            + [checkpoint(name, 205, 100, weights="ema")]
        ),
        state="finished" if finished else "running",
    )


def test_equal_time_uses_only_the_one_sided_active_seconds_window() -> None:
    anchor = checkpoint("v11", 200, 100)
    candidates = (
        checkpoint("scene", 180, None),
        checkpoint("scene", 185, 94.99),
        checkpoint("scene", 190, 95),
        checkpoint("scene", 195, 100),
        checkpoint("scene", 200, 100.01),
    )
    for scene, expected in (
        (candidates, candidates[3]),
        (candidates[:3], candidates[2]),
        (candidates[:2], None),
        (candidates[-1:], None),
    ):
        point = study.time_comparison(study.SEEDS[0], 200, anchor, scene, ended=True)
        assert point.candidate == expected
    missing_clock = study.time_comparison(
        study.SEEDS[0], 400, checkpoint("v11", 400, None), candidates, ended=True
    )
    assert missing_clock.candidate is None
    assert missing_clock.missing_reason == "v11 anchor has no active training clock"


def test_declares_only_fixed_raw_seed_pairs_on_the_same_64_deals() -> None:
    scene = run("scene", [(195, 96), (400, 220)])
    v11 = run("v11", [(200, 100), (400, 200)])
    state = ExperimentState(experiment="tla_scene_throughput", runs=(scene, v11))
    points = tuple(study.comparison_schedule(state))
    first, missing, equal_update = points[:3]
    assert first.candidate == scene.checkpoints.at("updates", 195).last
    assert first.opponent == v11.checkpoints.at("updates", 200).last
    assert missing.candidate is None
    assert not list(missing.seatings())
    assert equal_update.candidate == scene.checkpoints.at("updates", 400).last

    [job] = study.eval_jobs(state)
    assert isinstance(job.tournament, Benchmark)
    assert job.inputs == (corpus_input(),)
    assert job.inputs[0].sha256 == study.CORPUS_SHA256
    assert job.tournament.environment.config["backend"] == "torch-cpu-float32"
    resolved, gaps = assemble([job.recorded()]).resolve(
        state.lines, experiment=state.experiment
    )
    assert not gaps
    assert len(resolved.schedule()) == 6 * 64
    groups = [
        job.tournament.seatings[i : i + 64]
        for i in range(0, len(job.tournament.seatings), 64)
    ]
    assert len(groups) == 6  # The two head-to-heads and four native-v4 points.
    for group in groups:
        assert [seating.config for seating in group] == [
            held_out_deal(index) for index in study.DEAL_INDICES
        ]
        assert all(seating.seeds == "one" and seating.games == 1 for seating in group)
        assert all(str(study.SEEDS[0]) in seating.name for seating in group)

    unfinished = replace(state, runs=(run("scene", [(195, 96)], finished=False), v11))
    assert next(study.comparison_schedule(unfinished)).candidate is None


def deal_result(
    match: Match,
    scores: tuple[float | None, ...],
    directory: Path,
    *,
    missing_replay: int | None = None,
) -> Result:
    plays = []
    card_plays = []
    blobs = []
    for leg, score in enumerate(scores):
        valid = score is not None
        plays.append({"seat": 0, "game": leg, "score": score, "valid": valid})
        if leg == missing_replay:
            continue
        game = card_fixture(
            deal=study.Deal.model_validate(match.config).seed,
            leg=leg,
            winner=None if score in (None, 0.5) else (leg + int(score == 0)) % 2,
        )
        if not valid:
            trace = {**game.trace.data, "failure": "timeout", "terminated": False}
            trace.pop("game_trace_sha256")
            digest = canonical_sha256(trace)
            game = game.model_copy(
                update={
                    "outcome": "timeout",
                    "trace_sha256": digest,
                    "trace": GameTrace(data={**trace, "game_trace_sha256": digest}),
                }
            )
        ref = retain_evidence(directory, game)
        blobs.append((directory / ref.path).read_bytes())
        card_plays.append(
            {
                "seat": 0,
                "game": game.game,
                "evidence_sha256": ref.sha256,
                "evidence_bytes": ref.bytes,
            }
        )
    return Result(
        tables={"plays": plays, "card_plays": card_plays},
        blobs=blobs,
        execution={"backend": "torch", "device": "cpu"},
    )


def test_report_uses_sealed_seatings_and_complete_replayed_deals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(study, "DEAL_INDICES", (0, 1))
    experiment = study.EXPERIMENT
    first, second = study.SEEDS
    for seed, scene_seconds in ((first, 199), (second, 183)):
        for family, seconds in (("scene", scene_seconds), ("v11", 200)):
            summary = run(family, [(400, seconds)], seed=seed)
            with recording(
                experiment=experiment,
                run=summary.name,
                job=family,
                seed=seed,
                config=study.recipe(family, 400),
                clocks=("updates", "training_seconds"),
                directory=tmp_path,
                strict=True,
            ) as active:
                milestone = summary.checkpoints.at("updates", 400).last
                assert milestone is not None
                active.checkpoint(milestone.artifact, milestone.at)

    state = state_of(read_all(tmp_path, experiment), experiment, retained=())
    [job] = study.eval_jobs(state)
    assert isinstance(job.tournament, Benchmark)
    tournament, gaps = assemble([job.recorded()]).resolve(
        state.lines, experiment=experiment
    )
    assert not gaps
    scores = {
        study.seating_name(first, "time", 400, 0): (1, 1, 1, 1),
        study.seating_name(first, "time", 400, 1): (1, 1, 0, 0),
        study.seating_name(second, "updates", 400, 0): (1, 0, 0, 0),
        study.seating_name(second, "updates", 400, 1): (1, 1, None, 1),
        study.seating_name(first, "scene", 400, 0): (0, 0, 0, 0),
        study.seating_name(first, "scene", 400, 1): (1, 0, 0, 0),
        study.seating_name(first, "v11", 400, 0): (1, 1, 1, 1),
        study.seating_name(first, "v11", 400, 1): (1, 1, 1, 1),
    }
    without_replay = study.seating_name(first, "v11", 400, 1)
    calls = tournament.schedule()
    selected = {call.match.key: call for call in calls if call.seating in scores}
    checkpoints = tuple(point.ref for point in job.checkpoints)
    with evaluating(
        job.tournament,
        experiment=experiment,
        checkpoints=checkpoints,
        lines=state.lines,
        matches=[call.match for call in selected.values()],
        directory=tmp_path,
        run=study.SCORED_RUN,
    ) as active:
        for match in active.matches:
            seating = selected[match.key].seating
            assert seating is not None
            active.store(
                match,
                deal_result(
                    match,
                    scores[seating],
                    tmp_path / "blobs",
                    missing_replay=2 if seating == without_replay else None,
                ),
            )

    superseded = next(
        call.match
        for call in calls
        if call.seating == study.seating_name(first, "time", 400, 0)
    )
    with evaluating(
        job.tournament.environment,
        experiment=experiment,
        matches=[superseded],
        directory=tmp_path,
        run="later-delivery",
    ) as active:
        active.store(
            superseded, deal_result(superseded, (0, 0, 0, 0), tmp_path / "blobs")
        )
    with statsdb(experiment, tmp_path) as db:
        [latest] = read_endpoint_deals(
            [superseded], db=db, environment=job.tournament.environment
        )
    assert (latest.run, latest.score) == ("later-delivery", 0)

    scene_run = f"scene@{first}"
    with recording(
        experiment=experiment,
        run=scene_run,
        job="scene",
        seed=first,
        config=study.recipe("scene", 400),
        clocks=("updates", "training_seconds"),
        directory=tmp_path,
        strict=True,
        resume=True,
    ) as active:
        newer = checkpoint(scene_run, 405, 200)
        active.checkpoint(newer.artifact, newer.at)
    updated = state_of(read_all(tmp_path, experiment), experiment, retained=())
    new_time_partner = next(
        point.candidate
        for point in study.comparison_schedule(updated)
        if point.seed == first and point.panel == "time" and point.update == 400
    )
    assert new_time_partner is not None and new_time_partner.at["updates"] == 405

    view = study.report(source=tmp_path)
    assert (
        f"| {first} | Equal time | u400 | u400 | 75.0% (50.0%–100.0%) | 6/0/2 | 8/8/8 |"
        in view
    )
    assert f"| {first} | Equal updates | u400 | u400 | 75.0% (50.0%–100.0%) |" in view
    assert f"| {first} | scene u400 | v11 u400 | 12.5% (0.0%–25.0%) |" in view
    assert "u405" not in view
    assert f"| {second} | u400 | u400 at 200.00 s," in view
    assert "| Missing | 183.00 s | No Scene raw milestone in the 5% window |" in view
    assert f"| {second} | Equal time | Missing | u400 | — | — | 0/0/0 |" in view
    assert (
        f"| {second} | Equal updates | u400 | u400 | Incomplete (1/2 deals) | 4/0/3 | 8/7/8 |"
        in view
    )
    assert f"| {first} | scene u400 | — | 12.5% (0.0%–25.0%) |" in view
    assert (
        f"| {first} | v11 u400 | — | Incomplete (1/2 deals) | 8/0/0 | 8/8/7 |" in view
    )
    assert not study.report().evals
