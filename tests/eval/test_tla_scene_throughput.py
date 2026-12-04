"""Verify the frozen roster split and the admitted equal-time comparisons."""

from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from etude.checkpoints import CheckpointRecord
from etude.controller.declarations import read_training_jobs
from etude.controller.experiment import Experiment
from etude.eval.records import Benchmark, assemble
from etude.eval.tournament import evaluating, played
from etude.experiment import state_of
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.page import build, render
from etude.records import ArtifactRef
from etude.train.read import read_all
import pytest

from experiments import tla_scene_throughput as study, tla_scene_timing as timing
from experiments.tla_frontier import corpus
from manabot.eval.tla_trophy_deals import held_out_deal, held_out_pairing
from manabot.recipes.tla_trophy_pools import POOLS, corpus_input, corpus_path
from tests.fixtures.training_records import recording


def test_strength_ceiling_leaves_the_equal_update_endpoint_and_export_grid_intact() -> (
    None
):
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
    assert study.equal_time_partner(anchor, candidates) == candidates[3]
    assert study.equal_time_partner(anchor, candidates[:3]) == candidates[2]
    assert study.equal_time_partner(anchor, candidates[:2]) is None
    assert study.equal_time_partner(anchor, candidates[-1:]) is None
    assert study.equal_time_partner(checkpoint("v11", 400, None), candidates) is None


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


def test_report_draws_the_scored_seed_and_records_the_missing_anchor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(study, "DEAL_INDICES", (0, 1))
    experiment = "tla_scene_throughput"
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
    names = {
        study.seating_name(first, "time", 400, index) for index in study.DEAL_INDICES
    }
    calls = tournament.schedule()
    wanted = {call.match.key for call in calls if call.seating in names}
    assert len(wanted) == len(study.DEAL_INDICES)
    assert all(sum(call.match.key == key for call in calls) == 2 for key in wanted)
    checkpoints = tuple(point.ref for point in job.checkpoints)
    pending = played(
        job.tournament,
        experiment=experiment,
        checkpoints=checkpoints,
        directory=tmp_path,
    ).new
    matches = [match for match in pending if match.key in wanted]
    assert len(matches) == len(wanted)
    with evaluating(
        job.tournament,
        experiment=experiment,
        checkpoints=checkpoints,
        lines=state.lines,
        matches=matches,
        directory=tmp_path,
        run=job.name,
    ) as active:
        for match in active.matches:
            active.store(
                match,
                {"plays": [{"seat": 0, "score": 0.75}, {"seat": 1, "score": 0.25}]},
            )

    page = build(
        tmp_path,
        Experiment(
            name=experiment,
            file=Path(study.__file__),
            eval=study.eval_jobs,
            report=study.report,
        ),
    )
    for panel in page.panel_selections[:2]:
        points = [
            point
            for point in page.points
            if point.selection == panel.selection and point.value is not None
        ]
        assert points
        assert all(point.value == 0.75 and point.whole for point in points)
        assert {point.run for point in points} == {f"scene@{first}"}
    assert f"Equal active time, seed {first}" in render(page)
    admission = study.equal_time_table(state)
    [missing] = [
        line
        for line in admission.splitlines()
        if line.startswith(f"| {second} | u400 |")
    ]
    assert "200.00 s" in missing
    assert "| Missing | 183.00 s | No Scene raw milestone in the 5% window |" in missing
