"""Seat every encoder comparison from Etude records and score complete deals."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

from etude.errors import LauncherError
from etude.eval.records import Match
from etude.eval.result import Emit, Result, Tables
from etude.eval.tournament import evaluating
from etude.experiment import observe
from etude.launch.records import GPU, Standing, Status
from etude.out import OutFile, OutFiles
from etude.records import RunRecord, RunSubmission
from etude.run import LocatedRun, RunListing, as_storage
from etude.storage import Storage
from etude.train.read import RunData
import pytest

from experiments import recover_scene_scale_deals as recovery, tla_scene_scale as study
from tests.eval.test_tla_endpoints import endpoint_deal_result
from tests.eval.tla_trial_fixture import schedule
from tests.fixtures.training_records import recording


@pytest.mark.parametrize("field", ("engine_extension_sha256", "engine_source_sha256"))
def test_scene_recovery_rejects_wrong_runtime_before_opening_store(
    field: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class StoreOpened(Exception):
        pass

    def open_store(source: str) -> Storage:
        raise StoreOpened(source)

    monkeypatch.setattr(recovery, "as_storage", open_store)
    monkeypatch.setattr(
        recovery.subprocess, "check_output", lambda *a, **kw: recovery.REVISION
    )
    monkeypatch.setattr(
        recovery,
        "process_fingerprints",
        lambda: recovery.SCORING_RUNTIME | {field: "0" * 64},
    )
    args = ["recover_scene_scale_deals", "--source", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(StoreOpened):
        recovery.main()

    receipts = tmp_path / "receipts"
    monkeypatch.setattr(
        sys, "argv", [*args, "--run", "recovery", "--directory", str(receipts)]
    )
    with pytest.raises(SystemExit) as rejected:
        recovery.main()
    assert rejected.value.code == 2
    assert field in capsys.readouterr().err
    assert not receipts.exists()


def test_encoder_grid_scores_complete_deals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = tmp_path / "track"
    monkeypatch.setenv("ETUDE_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("RUNPOD_POD_ID", raising=False)
    assert study.PRIMARY_DEALS == range(64)
    monkeypatch.setattr(study, "PRIMARY_DEALS", range(3))
    monkeypatch.setattr(study, "PROGRESS_DEALS", range(2))
    monkeypatch.setattr(study, "ANCHOR_DEALS", range(160, 162))

    experiment = "tla_scene_scale"
    jobs = study.training_jobs(stage="encoders")
    assert len(jobs) == 2 and all(job.seeds == (40901, 40902) for job in jobs)
    assert (
        sum(len(job.seeds) * job.max_usd for job in jobs if job.max_usd is not None)
        == 20
    )
    for job in jobs:
        assert (job.config.updates, job.config.streams, job.config.rows) == (
            300,
            256,
            256,
        )
        for seed in job.seeds:
            name = f"{job.name}@{seed}"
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
                                study.ALL_ACTION_MAX: 0.01,
                                study.ALL_ACTION_MEAN: 0.002,
                                "coordinates/rss_bytes": 1e9,
                                "coordinates/vram_peak_bytes": 1e9,
                                "execution/backend": "torch",
                                "execution/device": "cuda",
                                "execution/precision": "bf16",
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
                members = []
                for relative, body in (
                    (
                        "game-attempts/0000.jsonl",
                        '{"attempt":{"outcome":"unreadable"}}\n',
                    ),
                    (
                        "failures/action-cutoff-fixture.json",
                        json.dumps(
                            {
                                "counts_by_kind": {
                                    "target": {
                                        "decisions": 12,
                                        "overflows": 2,
                                        "dropped_actions": 7,
                                    },
                                    "priority": {
                                        "decisions": 18,
                                        "overflows": 1,
                                        "dropped_actions": 4,
                                    },
                                }
                            }
                        ),
                    ),
                ):
                    path = run.out / relative
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(body)
                    members.append(
                        OutFile(
                            key=f"out/{relative}",
                            sha256=hashlib.sha256(body.encode()).hexdigest(),
                            size_bytes=len(body.encode()),
                        )
                    )
                (run.out.parent / "out.json").write_text(
                    OutFiles(files=tuple(members)).model_dump_json()
                )

    old_job = "scene-w160l8-paired-gru"
    with recording(
        experiment=experiment,
        run=f"{old_job}@40901",
        job=old_job,
        config=jobs[0].config,
        seed=40901,
        clocks=("updates", "training_seconds"),
        directory=directory,
        strict=True,
    ) as old:
        policy = old.out / "00000300-raw.safetensors"
        policy.write_bytes(b"historical checkpoint")
        old.checkpoint(policy, updates=300, training_seconds=9999)

    state = observe(directory, experiment)
    assert len(state.runs) == 5
    assert all(run.state == "finished" for run in state.runs)
    (historical,) = [run for run in state.runs if run.launch == old_job]
    runs = []
    standings = []
    for run in state.runs:
        if run == historical:
            continue
        assert run.stored is not None
        (writer,) = run.stored.writers
        assert writer.pod is None
        stored = run.stored.model_copy(
            update={"writers": (writer.model_copy(update={"started_ms": 1}),)}
        )
        checkpoints = type(run.checkpoints)(
            cp.model_copy(update={"wall_ms": 100_000 + int(cp.at["updates"]) * 1000})
            for cp in run.checkpoints
        )
        status = Status(
            run=run.address,
            phase="done",
            reason=None,
            outcome="succeeded",
            cause=None,
            until=None,
            clocks={},
            attempts=1,
            rental_ended=True,
            attempt=writer.attempt,
            machine="fixture-machine",
            hardware=GPU(id="NVIDIA RTX PRO 6000 Blackwell Server Edition", count=1),
            shared=4,
            usd=0,
        )
        standing = Standing(
            record=RunRecord(
                id=run.address,
                experiment=experiment,
                seed=run.seed,
                submission=RunSubmission(
                    spec=next(job.plain() for job in jobs if job.name == run.launch)
                ),
            ),
            status=status,
        )
        standings.append(standing)
        runs.append(
            replace(
                run,
                checkpoints=checkpoints,
                stored=stored,
                standing=standing,
            )
        )
    state = replace(state, runs=(*runs, historical))
    arms, errors = study.encoder_runs(state)
    assert not errors
    timing = study.equal_time(arms)
    selected = timing.checkpoints
    assert timing.state == "eligible" and not timing.reasons and selected is not None
    assert {saved.at["training_seconds"] for saved in selected.values()} == {300}
    assert study.equal_time(arms[:1]).state == "pending"

    for hardware in ("NVIDIA L40S", "NVIDIA L4"):
        moved = replace(
            state,
            runs=tuple(
                replace(
                    run,
                    standing=Standing.model_construct(
                        status=run.status.model_copy(
                            update={"hardware": GPU(id=hardware, count=1)}
                        )
                    ),
                )
                for run in runs
                if run.status is not None
            ),
        )
        moved_arms, errors = study.encoder_runs(moved)
        assert not errors
        assert study.equal_time(moved_arms).state == (
            "eligible" if hardware == "NVIDIA L40S" else "ineligible"
        )

    last = runs[-1]
    assert last.status is not None
    split = replace(
        state,
        runs=(
            *runs[:-1],
            replace(
                last,
                standing=Standing.model_construct(
                    status=last.status.model_copy(update={"machine": "other-machine"})
                ),
            ),
        ),
    )
    split_arms, _ = study.encoder_runs(split)
    assert study.equal_time(split_arms).reasons == (
        "encoder writers did not share one GPU allocation",
    )

    # One seed's final save cuts off other seeds' solo saves as well.
    early_finish = replace(
        last,
        checkpoints=type(last.checkpoints)(
            cp.model_copy(update={"wall_ms": 370_000})
            if cp.at["updates"] == 300
            else cp
            for cp in last.checkpoints
        ),
    )
    shared_arms, _ = study.encoder_runs(replace(state, runs=(*runs[:-1], early_finish)))
    shared = study.equal_time(shared_arms)
    assert shared.state == "eligible" and shared.checkpoints is not None
    assert {cp.at["training_seconds"] for cp in shared.checkpoints.values()} == {
        225,
        250,
    }

    early_runs = []
    for run in runs:
        if run.seed == 40901 and run.launch.endswith("-gru"):
            assert run.stored is not None
            (writer,) = run.stored.writers
            run = replace(
                run,
                stored=run.stored.model_copy(
                    update={
                        "writers": (writer.model_copy(update={"started_ms": 113_339}),),
                    }
                ),
                checkpoints=type(run.checkpoints)(
                    cp.model_copy(update={"wall_ms": 114_000})
                    if cp.at["updates"] == 0
                    else cp
                    for cp in run.checkpoints
                ),
            )
        early_runs.append(run)
    early_state = replace(state, runs=tuple(early_runs))
    running_state = replace(
        early_state,
        runs=tuple(
            replace(run, state="running", checkpoints=run.checkpoints.at("updates", 0))
            for run in early_runs
        ),
    )
    pending_grid = study.comparisons(running_state)
    early = pending_grid.timing
    assert not pending_grid.matchups and early.state == "ineligible"
    assert (
        "transformer@40901: u0 precedes shared writer start by 13.339 s"
        in early.reasons
    )
    assert any("awaiting finished u300" in reason for reason in early.reasons)

    grid = study.comparisons(state)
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
    cpu = {"backend": "torch", "device": "cpu", "precision": "float32"}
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
            active.store(match, replace(endpoint_deal_result(legs), execution=cpu))

    scores = study.endpoint_scores(state, directory, grid)
    missing_evidence, timing = grid.missing, grid.timing
    assert (
        len(missing_evidence) == 1 and "Colab archive equal time" in missing_evidence[0]
    )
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
    transformer_job = next(
        job.name for job in jobs if job.config.scene.encoder == "transformer"
    )
    assert (
        pair.checkpoints[0].sha256
        == hashlib.sha256(f"{transformer_job}@40901-u200".encode()).hexdigest()
    )
    assert all("paired" not in cp.line for score in scores for cp in score.checkpoints)
    assert pair.execution == (cpu,)

    listing = RunListing.read(as_storage(directory), experiments={experiment})
    guards, diagnostics = study.training_readings(grid.arms, experiment, listing)
    assert len(guards) == 4 and not any(guard.failures for guard in guards)
    choice = study.encoder_choice(scores)
    assert study.wide_encoder(scores, guards, grid, choice).encoder == "gru"
    missing_archive = "screen-ep1-u300-gru@40901-vs-40901"
    missing_heuristic = "native-v4-u300-transformer@40902"
    partial = [
        replace(score, rate=study.RateInterval(mean=0.6, lower=0.51, upper=0.7))
        if score.label == "encoder-u300"
        else replace(score, rate=None, complete=2, incomplete_deals=(2,))
        if score.label == missing_archive
        else score
        for score in scores
        if score.label != missing_heuristic
    ]
    provisional = study.encoder_choice(partial)
    assert provisional.encoder == "transformer"
    pending = study.wide_encoder(partial, guards, grid, provisional)
    assert pending.state == "pending" and pending.encoder is None
    assert pending.missing_deliveries == (
        f"{missing_archive}: 2/3 admitted deals",
        f"{missing_heuristic}: awaiting u300 checkpoint pairing",
    )
    failed = study.wide_encoder(
        scores, [*guards[:3], replace(guards[3], failures=("nonfinite",))], grid, choice
    )
    assert failed.state == "guard failed" and failed.encoder is None
    assert "nonfinite" in failed.reasons[0]
    failed_run = study.wide_encoder(
        scores, [*guards[:3], replace(guards[3], training_state="failed")], grid, choice
    )
    assert failed_run.state == "ineligible" and failed_run.encoder is None
    assert all(
        (
            row.unreadable_games,
            row.first_64_decisions,
            row.first_64_overflows,
            row.first_64_dropped_actions,
        )
        == (1, 30, 3, 11)
        for row in diagnostics
    )

    archive_label = "screen-ep1-u300-gru@40901-vs-40901"
    (archive_job,) = [job for job in evals if job.tournament.name == archive_label]
    opponent = next(iter(schedule(archive_job, state))).match.players[1]
    pin = pools[archive_label].checkpoints[1]
    assert isinstance(opponent, study.CheckpointPlayer)
    assert opponent.name == f"{pin.line}-u{pin.update}"
    assert (pin.sha256, pin.size_bytes) == (
        opponent.checkpoint.artifact.sha256,
        opponent.checkpoint.artifact.size_bytes,
    )
    assert pin.training_seconds == study.EP1[0].checkpoints[0].training_seconds

    endpoint = next(job for job in evals if job.name == "encoder-u300-40901-vs-40901")
    endpoint_matches = sorted(
        (item.match for item in schedule(endpoint, state)),
        key=lambda match: study.held_out_index(match.config),
    )
    rejected_receipts = (
        {"backend": "torch", "device": "cpu"},
        {**cpu, "device": "mps"},
        {**cpu, "precision": "bf16"},
    )
    with evaluating(
        environment,
        experiment=experiment,
        matches=endpoint_matches,
        directory=directory,
        run="rejected-execution",
    ) as active:
        for match, execution in zip(endpoint_matches, rejected_receipts, strict=True):
            active.store(
                match, replace(endpoint_deal_result((1,) * 4), execution=execution)
            )

    # The CLI reuses the observation for scoring and reads metrics only for
    # admitted writers, including when other experiments share the store.
    for other in (experiment, "unrelated-experiment"):
        with recording(
            experiment=other, run="unrelated-job", clocks=(), directory=directory
        ):
            pass
    observed = []
    standing_requests = []
    read_listing = RunListing.read
    read_metrics = study.read_all

    def read_scoped(
        cls: type[RunListing], storage: Storage, *, experiments: set[str] | None = None
    ) -> RunListing:
        assert experiments == {experiment}
        listing = read_listing(storage, experiments=experiments)
        observed.append(listing)
        return listing

    def read_admitted(
        source: RunListing,
        name: str,
        *,
        declarations: list[LocatedRun] | None = None,
        metrics: frozenset[str] | None = None,
    ) -> list[RunData]:
        assert source is observed[-1] and name == experiment
        assert {run.file.experiment for run in source.declarations} == {name}
        if metrics is None:
            assert declarations is not None and len(declarations) == 4
            assert all(
                run.name in {f"{job.name}@{seed}" for job in jobs for seed in job.seeds}
                for run in declarations
            )
        return read_metrics(source, name, declarations=declarations, metrics=metrics)

    def outage(name: str) -> tuple[Standing, ...]:
        assert name == experiment
        standing_requests.append(name)
        raise LauncherError("ssh: connect to host fixture port 22: Operation timed out")

    monkeypatch.setattr(RunListing, "read", classmethod(read_scoped))
    monkeypatch.setattr(study.client, "standing", outage)
    monkeypatch.setattr(study, "read_all", read_admitted)
    monkeypatch.setattr(sys, "argv", ["tla_scene_scale", "--source", str(directory)])
    study.main()
    assert len(observed) == len(standing_requests) == 1
    readout = json.loads(capsys.readouterr().out)
    published = {score["label"]: score for score in readout["scores"]}
    unavailable = "launcher unavailable: placement and terminal cause unavailable"
    assert readout["launcher_unavailable"] == unavailable
    assert readout["equal_time"] == "pending"
    assert readout["equal_time_reasons"] == [unavailable]
    assert len(readout["training_checkpoints"]) == 28
    assert len([label for label in published if label.startswith("encoder-u300-")]) == 4
    assert all(not label.startswith("encoder-equal-time") for label in published)
    assert published["encoder-u300"]["rate"] is None
    assert published["encoder-u100"]["rate"] is None
    assert published["encoder-u300"]["configured_precision"] == ["float32"]
    assert published["encoder-u300"]["missing_readings"] == ["execution/precision"]
    rejected = published[endpoint.name]
    assert (rejected["scheduled"], rejected["delivered"], rejected["complete"]) == (
        3,
        3,
        0,
    )
    assert rejected["incomplete_deals"] == [0, 1, 2]
    assert rejected["rejected_deals"] == [
        {
            "index": index,
            "match": match.key,
            "run": "rejected-execution",
            "score": 1.0,
            "execution": execution,
        }
        for index, (match, execution) in enumerate(
            zip(endpoint_matches, rejected_receipts, strict=True)
        )
    ]
    row = readout["training_diagnostics"][0]
    assert row["all_action_log_ratio_max"] == 0.01
    assert row["mean_update_all_action_log_ratio"] == pytest.approx(0.002)
    assert row["configured_execution"]["precision"] == "bf16"
    assert row["execution"]["precision"] == ["bf16"]
    assert "combat/block/saturated" in row["missing_readings"]
    assert readout["encoder_choice"]["encoder"] is None
    assert readout["encoder_for_wide_run"]["encoder"] is None
    assert readout["encoder_for_wide_run"]["state"] == "pending"
    assert readout["encoder_for_wide_run"]["missing_deliveries"] == [
        f"{endpoint.name}: 0/3 admitted deals"
    ]

    with evaluating(
        environment,
        experiment=experiment,
        matches=endpoint_matches,
        directory=directory,
        run="replacement-cpu",
    ) as active:
        for index, match in enumerate(endpoint_matches):
            active.store(
                match, replace(endpoint_deal_result((index / 2,) * 4), execution=cpu)
            )

    def restored(name: str) -> tuple[Standing, ...]:
        assert name == experiment
        standing_requests.append(name)
        last = standings[-1]
        other_machine = last.status.model_copy(update={"machine": "other-machine"})
        return (*standings[:-1], last.model_copy(update={"status": other_machine}))

    monkeypatch.setattr(study.client, "standing", restored)
    study.main()
    assert len(observed) == len(standing_requests) == 2
    readout = json.loads(capsys.readouterr().out)
    assert readout["launcher_unavailable"] is None
    assert readout["equal_time"] == "ineligible"
    assert readout["equal_time_reasons"] == [
        "encoder writers did not share one GPU allocation"
    ]
    published = {score["label"]: score for score in readout["scores"]}
    assert published["encoder-u300"]["rate"] == {"mean": 0.5, "lower": 0, "upper": 1}
    assert published[endpoint.name]["rejected_deals"] == []
    assert published["encoder-u300"]["execution"] == [cpu]
    assert published["encoder-u300"]["missing_readings"] == []
    assert readout["encoder_choice"]["encoder"] == "gru"
    assert readout["encoder_for_wide_run"] == {
        "state": "selected",
        "encoder": "gru",
        "reasons": ["u300 score did not clear the switch bar"],
        "missing_deliveries": [],
    }


def test_encoder_setup_failure_is_ineligible_while_queue_is_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment = "tla_scene_scale"
    standings = []
    for job in study.training_jobs():
        for seed in job.seeds:
            address = f"{experiment}/{job.name}@{seed}"
            failed_setup = job.config.scene.encoder == "gru" and seed == 40902
            standings.append(
                Standing(
                    record=RunRecord(
                        id=address,
                        experiment=experiment,
                        seed=seed,
                        submission=RunSubmission(spec=job.plain()),
                    ),
                    status=Status(
                        run=address,
                        phase="done",
                        reason=None,
                        outcome="lost" if failed_setup else "cancelled",
                        cause="setup_failed" if failed_setup else None,
                        until=None,
                        clocks={},
                        attempts=1,
                        rental_ended=True,
                        shared=4,
                        usd=0,
                    ),
                )
            )
    monkeypatch.setattr(
        "etude.experiment.client.standing", lambda _experiment: tuple(standings)
    )
    listing = RunListing.read(as_storage(tmp_path), experiments={experiment})
    state = observe(listing, experiment)
    assert len(state.runs) == 4 and all(not run.checkpoints for run in state.runs)
    grid = study.comparisons(state)
    assert not grid.matchups and grid.timing.state == "ineligible"
    timing = grid.timing
    assert "gru@40902: done: lost (setup_failed)" in timing.reasons
    assert sum("cancelled" in reason for reason in timing.reasons) == 3
    choice = study.encoder_choice([])
    decision = study.wide_encoder([], [], grid, choice)
    assert decision.state == "ineligible" and decision.reasons == timing.reasons

    (failed,) = [item for item in standings if item.status.cause == "setup_failed"]
    historical_job = "scene-w160l8-paired-gru"
    historical_address = f"{experiment}/{historical_job}@40902"
    current_job = study.training_jobs()[0]
    assert all(
        job.name not in ("scene-w160l8-paired-gru", "scene-w160l8-paired-transformer")
        for job in study.training_jobs()
    )
    historical = Standing(
        record=RunRecord(
            id=historical_address,
            experiment=experiment,
            seed=40902,
            submission=RunSubmission(
                spec=current_job.plain().model_copy(update={"name": historical_job})
            ),
        ),
        status=failed.status.model_copy(update={"run": historical_address}),
    )
    queued = failed.status.model_copy(
        update={
            "phase": "queued",
            "reason": "capacity",
            "outcome": None,
            "cause": None,
            "attempts": 0,
            "rental_ended": None,
            "shared": 1,
        }
    )
    standings[:] = [historical, failed.model_copy(update={"status": queued})]
    state = observe(listing, experiment)
    assert {run.state for run in state.runs} == {"failed", "queued"}
    grid = study.comparisons(state)
    assert not grid.matchups and grid.timing.state == "pending"


def test_encoder_scorer_marks_incomplete_deals_retryable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    deal = study.held_out_deal(0)
    player = study.trophy_heuristic("native-v4")
    match = Match[study.Deal](players=(player, player), config=deal)
    complete = replace(
        endpoint_deal_result((1, 0, 0.5, 1), device="mps"),
        execution={"backend": "torch", "device": "mps", "precision": "bf16"},
    )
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
