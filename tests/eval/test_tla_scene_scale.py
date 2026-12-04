"""Seat every encoder comparison from Etude records and score complete deals."""

from collections import Counter
from dataclasses import replace
import hashlib
from pathlib import Path

from etude.eval.records import Match
from etude.eval.result import Emit, Result, Tables
from etude.eval.tournament import evaluating
from etude.experiment import observe
from etude.launch.records import GPU, Standing, Status
import pytest

from experiments import tla_scene_scale as study
from tests.eval.test_tla_endpoints import endpoint_deal_result
from tests.eval.tla_trial_fixture import schedule
from tests.fixtures.training_records import recording


def test_encoder_grid_scores_complete_deals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = tmp_path / "track"
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    assert study.PRIMARY_DEALS == range(64)
    monkeypatch.setattr(study, "PRIMARY_DEALS", range(3))
    monkeypatch.setattr(study, "PROGRESS_DEALS", range(2))
    monkeypatch.setattr(study, "ANCHOR_DEALS", range(160, 162))

    experiment = "tla_scene_scale"
    jobs = study.training_jobs(stage="encoders")
    assert len(jobs) == 2 and all(job.seeds == (40901, 40902) for job in jobs)
    assert (
        sum(len(job.seeds) * job.max_usd for job in jobs if job.max_usd is not None)
        == 12
    )
    for job in jobs:
        assert (job.config.updates, job.config.streams, job.config.rows) == (
            300,
            256,
            256,
        )
        for seed in job.seeds:
            name = f"{job.name}@{seed}"
            monkeypatch.setenv("RUNPOD_POD_ID", f"fixture-pod-{seed}")
            monkeypatch.setenv("ETUDE_ATTEMPT", name)
            monkeypatch.setenv("ETUDE_COMMIT", "1" * 40)
            with recording(
                experiment=experiment,
                run=name,
                job=job.name,
                config=job.config,
                seed=seed,
                clocks=("updates", "training_seconds"),
                directory=directory,
                strict=True,
            ) as run:
                for update in range(301):
                    clock = update * (
                        1.5 if job.config.scene.encoder == "transformer" else 1.0
                    )
                    if update:
                        run.log(
                            {
                                "numerical/nonfinite_count": 0,
                                "numerical/rejected_steps": 0,
                                "numerical/behavior_log_ratio_selected_abs_max": 0.001,
                                "coordinates/rss_bytes": 1e9,
                                "coordinates/vram_peak_bytes": 1e9,
                            },
                            updates=update,
                            training_seconds=clock,
                        )
                    if update % 50:
                        continue
                    policy = run.out / "policies" / f"{update:08d}-raw.safetensors"
                    policy.parent.mkdir(parents=True, exist_ok=True)
                    policy.write_bytes(f"{name}-u{update}".encode())
                    run.checkpoint(policy, updates=update, training_seconds=clock)

    state = observe(directory, experiment)
    assert len(state.runs) == 4
    assert all(run.state == "finished" for run in state.runs)
    runs = []
    for run in state.runs:
        assert run.stored is not None
        (writer,) = run.stored.writers
        stored = run.stored.model_copy(
            update={"writers": (writer.model_copy(update={"started_ms": 1}),)}
        )
        checkpoints = type(run.checkpoints)(
            cp.model_copy(update={"wall_ms": 1000 + int(cp.at["updates"])})
            for cp in run.checkpoints
        )
        status = Status(
            run=run.address,
            phase="done",
            reason=None,
            outcome=None,
            cause=None,
            until=None,
            clocks={},
            attempts=1,
            rental_ended=True,
            attempt=writer.attempt,
            machine=f"fixture-machine-{run.seed}",
            hardware=GPU(id="NVIDIA L4", count=1),
            shared=2,
            usd=0,
        )
        runs.append(
            replace(
                run,
                checkpoints=checkpoints,
                stored=stored,
                standing=Standing.model_construct(status=status),
            )
        )
    # Each paired allocation stays live through both example endpoints.
    state = replace(state, runs=tuple(runs))
    arms, errors = study.encoder_runs(state)
    assert not errors
    windows = study.shared_windows(arms)
    assert len(windows) == 2
    selected, failures = study.equal_time(arms, windows)
    assert not failures
    assert {saved.at["training_seconds"] for saved in selected.values()} == {300}
    no_time, failures = study.equal_time(arms, windows[:1])
    assert not no_time and len(failures) == 2
    no_time, failures = study.equal_time(
        arms, (replace(windows[0], start_ms=windows[0].end_ms + 1), windows[1])
    )
    assert not no_time and all("outside" in error for error in failures)

    evals = study.eval_jobs(state)
    assert Counter(job.tournament.seatings[0].tags[0] for job in evals) == {
        "encoder-u100": 4,
        "encoder-u200": 4,
        "encoder-u300": 4,
        "encoder-equal-time": 4,
        "native-v4-u100": 4,
        "native-v4-u200": 4,
        "native-v4-u300": 4,
        "screen-ep1-u300": 8,
        "screen-ep2-u300": 8,
        "screen-ep1-u400": 8,
        "screen-ep2-u400": 8,
        "anchor-u2000": 4,
    }
    scheduled = {
        entry.match.key: entry.match for job in evals for entry in schedule(job, state)
    }
    environment = evals[0].tournament.environment
    missing = next(iter(scheduled.values()))
    with evaluating(
        environment,
        experiment=experiment,
        matches=list(scheduled.values()),
        directory=directory,
        run="fixture-scoring",
    ) as active:
        for match in scheduled.values():
            # Distinct deal means exercise resampling across deals.
            score = (match.config["seed"] - 40900) % 3 / 2
            legs = (score, score, score, None) if match == missing else (score,) * 4
            active.store(match, endpoint_deal_result(legs))

    scores, ineligible = study.endpoint_scores(state, directory)
    assert len(ineligible) == 1 and "Colab archive equal time" in ineligible[0]
    pools = {score.label: score for score in scores}
    assert pools["encoder-u100"].rate is None
    assert pools["encoder-u100"].complete == 7
    for family in ("encoder-u300", "encoder-equal-time"):
        pooled = pools[family]
        assert pooled.scheduled == pooled.complete == 12
        assert pooled.rate is not None
        assert pooled.rate.mean == 0.5
        assert (pooled.rate.lower, pooled.rate.upper) == (0, 1)
    pair = pools["encoder-equal-time-40901-vs-40902"]
    assert {row.update for row in pair.checkpoints} == {200, 300}
    assert all(row.training_seconds == 300 for row in pair.checkpoints)
    assert (
        pair.checkpoints[0].sha256
        == hashlib.sha256(b"scene-w160l8-transformer@40901-u200").hexdigest()
    )
    assert pair.execution == ({"backend": "torch", "device": "cpu"},)

    guards = study.training_guards(state, directory)
    assert len(guards) == 4 and not any(guard.failures for guard in guards)
    assert study.wide_encoder(scores, guards) == "gru"
    assert (
        study.wide_encoder(
            scores, [*guards[:3], replace(guards[3], failures=("nonfinite",))]
        )
        is None
    )


def test_encoder_scorer_marks_incomplete_deals_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deal = study.held_out_deal(0)
    player = study.trophy_heuristic("native-v4")
    match = Match[study.Deal](players=(player, player), config=deal)
    complete = endpoint_deal_result((1, 0, 0.5, 1))
    partial = endpoint_deal_result((1, 0, 0.5, None))

    def play(_matches: list[Match[study.Deal]], emit: Emit[study.Deal]) -> None:
        emit(match, partial)
        emit(match, complete)

    results: list[Tables | Result | Exception] = []

    def retain(_match: Match[study.Deal], result: Tables | Result | Exception) -> None:
        results.append(result)

    monkeypatch.setattr(study, "play_batch", play)
    study.play_complete_deals([match], retain)
    failure, delivered = results
    assert isinstance(failure, ValueError)
    assert delivered is complete
