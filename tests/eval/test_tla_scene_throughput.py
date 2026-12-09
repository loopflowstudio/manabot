"""Verify the frozen roster split and the admitted equal-time comparisons."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from decimal import Decimal
import json
import os
from pathlib import Path
from unittest.mock import Mock

from etude.checkpoints import CheckpointRecord
from etude.eval.query import statsdb
from etude.eval.records import Benchmark, Match, assemble
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.experiment import state_of
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.reconciler.declarations import read_training_jobs
from etude.records import ArtifactRef
from etude.train.read import read_all
import pytest

from experiments import (
    tla_scene_program_compile as program_compile,
    tla_scene_throughput as study,
    tla_scene_timing as timing,
)
from experiments.tla_frontier import corpus
from manabot.backends.torch.compile import compilation_allowed
from manabot.backends.torch.policy import ActorCritic
from manabot.eval.tla_control import read_endpoint_deals
from manabot.eval.tla_trophy_deals import held_out_deal, held_out_pairing
from manabot.infra.identity import canonical_sha256
from manabot.recipes.tla_trophy_pools import POOLS, corpus_input, corpus_path
from manabot.sim.card_evidence import GameTrace, retain_evidence
from manabot.training.loops import self_play as execution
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


def test_program_compile_probe_replays_only_its_arm_megacache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    run = Mock(out=tmp_path, seed=61002)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(program_compile, "track", Mock(return_value=nullcontext(run)))
    cache_pairs: dict[tuple[str, str], int] = {}
    private_dirs: set[Path] = set()
    slots: list[tuple[str, str]] = []

    def measure(config, entrypoint, *, seed, timeout):
        assert seed == 61002 and entrypoint is program_compile.run_reading
        settings = config.model_validate_json(config.model_dump_json()).settings
        assert settings.precision == "bf16" and settings.streams == 16
        if config.arm == "v11":
            assert settings.scene is None and settings.v11_model.hidden_dim == 384
            assert settings.v11_model.attention_layers == 8
        else:
            assert (
                settings.scene is not None and settings.scene.encoder == "transformer"
            )
        assert os.environ["MANABOT_COMPILE_CACHE_REMOTE"] == "0"
        slot = (config.shape, config.arm)
        slots.append(slot)
        mega = Path(os.environ["MANABOT_COMPILE_CACHE_DIR"])
        assert (mega / "mark").exists() == (slot in cache_pairs)
        mega.mkdir(parents=True, exist_ok=True)
        (mega / "mark").touch()
        cache_pairs[slot] = cache_pairs.get(slot, 0) + 1
        for key in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR"):
            path = Path(os.environ[key])
            assert not path.exists() and path not in private_dirs
            path.mkdir()
            private_dirs.add(path)
        assert timeout > 0
        return {
            "rows": [
                {
                    "time/collection": 0.1,
                    "time/learning": 0.2,
                    "rows": 10,
                    "u1_collection_compile/fxgraph_cache_miss": 1,
                    "numerical/rejected_steps": 2,
                    "numerical/nonfinite_count": 3,
                }
            ]
        }

    monkeypatch.setattr(program_compile, "measure_run", measure)
    program_compile.train_probe(program_compile.ProbeConfig())
    assert len(cache_pairs) == 7 and set(cache_pairs.values()) == {2}
    assert slots[:7] == slots[7:][::-1]
    readings = json.loads((tmp_path / "program_compile.json").read_text())["readings"]
    assert len(readings) == 14
    assert readings[-1]["u1_collection_compile"] == {"fxgraph_cache_miss": 1}
    assert readings[-1]["rejected_steps"] == 2 and readings[-1]["nonfinite"] == 3


def test_v11_timing_worker_runs_eager_when_cuda_compile_is_enabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = timing.reading(timing.TimingConfig(), timing.Arm("v11", 1, 16))
    agent = Mock(spec=ActorCritic, _compile_forward=True, debug=False)
    prepared = Mock()
    prepared.legal.device.type = "cuda"
    compiled = Mock()
    run = Mock()

    def self_play(
        settings: execution.SelfPlay, active: object, *, updates: int
    ) -> None:
        assert settings is config.settings
        assert active is run and updates == config.updates
        assert ActorCritic.forward_distribution(agent, prepared) is (
            agent._forward_distribution_body.return_value
        )

    monkeypatch.setenv("MANABOT_TORCH_COMPILE", "1")
    monkeypatch.setattr("manabot.backends.torch.policy.run_compiled_forward", compiled)
    monkeypatch.setattr(timing, "track", Mock(return_value=nullcontext(run)))
    monkeypatch.setattr(execution, "self_play", self_play)

    assert compilation_allowed()
    timing.run_reading(config)
    agent._forward_distribution_body.assert_called_once_with(
        prepared, agent._prepared_programs.return_value
    )
    compiled.assert_not_called()
    assert compilation_allowed()


def test_timing_uses_collected_rows_and_only_top_level_active_time() -> None:
    learner_prep = "time/learning/minibatches/forward_and_loss/preparation_and_transfer"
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
    assert learner_prep not in summary["phase_ms_per_row"]
    rows[1][learner_prep] = 0.25
    assert timing.timing_summary(rows)["phase_ms_per_row"][learner_prep] == 0.5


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
    for seed, scene_points in (
        (first, [(400, 199), (500, 210)]),
        (second, [(400, 182), (500, 183)]),
    ):
        for family, points in (("scene", scene_points), ("v11", [(400, 200)])):
            name = f"{family}@{seed}"
            with recording(
                experiment=experiment,
                run=name,
                job=family,
                seed=seed,
                config=study.recipe(family, points[-1][0]),
                clocks=("updates", "training_seconds"),
                directory=tmp_path,
                strict=True,
            ) as active:
                for update, seconds in points:
                    milestone = checkpoint(name, update, seconds)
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

    sealed = study.report(source=tmp_path)
    scene_run = f"scene@{second}"
    with recording(
        experiment=experiment,
        run=scene_run,
        job="scene",
        seed=second,
        config=study.recipe("scene", 500),
        clocks=("updates", "training_seconds"),
        directory=tmp_path,
        strict=True,
        resume=True,
    ) as active:
        newer = checkpoint(scene_run, 505, 199)
        active.checkpoint(newer.artifact, newer.at)
    updated = state_of(read_all(tmp_path, experiment), experiment, retained=())
    new_time_partner = next(
        point.candidate
        for point in study.comparison_schedule(updated)
        if point.seed == second and point.panel == "time" and point.update == 400
    )
    assert new_time_partner is not None and new_time_partner.at["updates"] == 505

    view = study.report(source=tmp_path)
    assert view == sealed
    assert (
        f"| {first} | Equal time | u400 | u400 | 75.0% (50.0%–100.0%) | 6/0/2 | 8/8/8 |"
        in view
    )
    assert f"| {first} | Equal updates | u400 | u400 | 75.0% (50.0%–100.0%) |" in view
    assert f"| {first} | scene u400 | v11 u400 | 12.5% (0.0%–25.0%) |" in view
    assert "u505" not in view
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
