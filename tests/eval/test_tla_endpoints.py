"""Standing endpoint rows account for missing seeds and complete crossed deals."""

from dataclasses import replace
from pathlib import Path

from etude.eval.query import statsdb
from etude.eval.records import (
    Benchmark,
    checkpoint_player,
)
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.experiment import state_of
from etude.jobs import (
    Checkpoints,
    ExperimentState,
    RunState,
    TrainingJob,
)
from etude.records import Continuation
from etude.train.read import read_all
import pytest

from experiments import tla_trial_template
from manabot.eval import tla_control
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import (
    COHORTS,
    LARGE,
    MEDIUM,
    Preset,
    cohort,
)
from tests.eval.tla_trial_fixture import (
    COMPARISON,
    EXPERIMENT,
    NAME,
    PREFIX,
    candidate,
    family_jobs,
    record_candidate,
    recorded_state,
    schedule,
    trial_cohort,
    trial_records_fixture as trial_records_fixture,
    trial_state,
    trial_training,
)


def trial_endpoints(
    source: Path,
    state: ExperimentState,
    training: TrainingJob[tla_trial_template.Config],
    family: tla_control.EndpointFamily,
) -> list[tla_control.EndpointResult]:
    return tla_control.endpoint_results(
        state,
        training=training,
        preset=MEDIUM,
        version=COMPARISON,
        family=family,
        source=source,
    )


def endpoint_deal_result(
    scores: tuple[float | None, ...], *, device: str = "cpu"
) -> Result:
    return Result(
        tables={
            "plays": [
                {
                    "seat": seat,
                    "game": leg,
                    "score": 1 - score if seat == 1 and score is not None else score,
                    "valid": score is not None,
                    "failure": "timeout" if score is None else None,
                }
                for leg, score in enumerate(scores)
                for seat in (0, 1)
            ]
        },
        execution={"backend": "torch", "device": device},
    )


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
@pytest.mark.parametrize("version", ["tla-v1", "tla-v2", "full-grid"])
def test_comparison_plan_projects_the_same_pairs_to_jobs_and_reports(
    trial_records: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: Preset,
    version: str,
) -> None:
    controls = trial_cohort(version, preset, monkeypatch).controls(preset)
    first = controls[0]
    seeds = (first.seed + 10, first.seed)
    state = trial_state(
        *(candidate(first, preset=preset, seed=seed) for seed in seeds), preset=preset
    )
    training = trial_training(preset, seeds=seeds)

    def unexpected_io(*args: object, **kwargs: object) -> None:
        pytest.fail("planning touched evaluation I/O")

    with monkeypatch.context() as patch:
        for name in (
            "corpus_input",
            "trophy_environment",
            "trophy_heuristic",
            "statsdb",
        ):
            patch.setattr(tla_control, name, unexpected_io)
        plan = tla_control.plan_comparisons(
            state, training=training, preset=preset, version=version
        )

    identities = [
        (pair.family, pair.candidate.key, getattr(pair.opponent, "name", pair.opponent))
        for pair in plan.comparisons
    ]
    assert len(set(identities)) == len(identities)

    jobs = tla_control.control_evaluations(
        state, training=training, preset=preset, version=version
    )
    line_order = {line.name: index for index, line in enumerate(state.lines)}
    assert tuple(line.seed for line in state.lines) == seeds[::-1]
    for job in jobs:
        order = [line_order[checkpoint.line] for checkpoint in job.checkpoints]
        assert order == sorted(order)

    prefix = f"{version}-{preset.name}-{NAME}"
    time_jobs = family_jobs(jobs, "equal-time", prefix=prefix)
    update_jobs = family_jobs(jobs, "equal-updates", prefix=prefix)
    assert jobs.index(time_jobs[-1]) < jobs.index(update_jobs[0])
    families: tuple[tla_control.EndpointFamily, ...] = ("equal-time", "equal-updates")
    for family, scheduled in zip(families, (time_jobs, update_jobs), strict=True):
        matches = [call.match for job in scheduled for call in schedule(job, state)]
        endpoints = [
            endpoint for endpoint in plan.endpoints if endpoint.family == family
        ]
        rows = tla_control.endpoint_results(
            state,
            training=training,
            preset=preset,
            version=version,
            family=family,
            source=trial_records,
        )
        assert [(row.seed, row.control) for row in rows] == [
            (seed, control) for seed in seeds for control in controls
        ]
        for endpoint, row in zip(endpoints, rows, strict=True):
            pair = endpoint.comparison
            assert pair is not None and any(
                pair is member for member in plan.comparisons
            )
            assert endpoint.missing is None
            assert (endpoint.seed, endpoint.control) == (row.seed, row.control)
            assert (row.candidate, row.control_pin) == (
                pair.candidate.ref,
                pair.opponent,
            )
            players = (checkpoint_player(pair.candidate.ref), pair.opponent)
            expected = [match for match in matches if match.players == players]
            assert len(expected) == row.scheduled == tla_control.ENDPOINT_DEALS
            assert {deal.match.key: deal.match for deal in row.deals} == {
                match.key: match for match in expected
            }


def test_plan_distinguishes_final_save_shared_update_and_active_time() -> None:
    control = cohort(COMPARISON).medium[0]
    run = candidate(control, preset=MEDIUM)
    run = replace(
        run,
        checkpoints=Checkpoints(
            c.model_copy(
                update={"at": {**c.at, "training_seconds": c.at["updates"] * 116.7}}
            )
            for c in run.checkpoints
        ),
    )
    plan = tla_control.plan_comparisons(
        trial_state(run),
        training=trial_training(seeds=(control.seed,)),
        preset=MEDIUM,
        version=COMPARISON,
    )
    anchor_deals = range(
        tla_control.ENDPOINT_DEALS, tla_control.ENDPOINT_DEALS + tla_control.DEALS
    )
    assert {
        (pair.family, pair.candidate.at["updates"], pair.deals)
        for pair in plan.comparisons
        if pair.family == "anchors"
        or (pair.family == "heuristic" and len(pair.deals) > tla_control.DEALS)
    } == {
        ("heuristic", 800, range(tla_control.ENDPOINT_DEALS)),
        ("anchors", 800, anchor_deals),
    }
    assert {
        (endpoint.family, endpoint.comparison.candidate.at["updates"])
        for endpoint in plan.endpoints
        if endpoint.comparison is not None
    } == {("equal-time", 300), ("equal-updates", 400)}


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
@pytest.mark.parametrize("comparison", ["tla-v1", "tla-v2", "full-grid"])
def test_equal_update_endpoint_uses_the_shared_grid(
    trial_records: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: Preset,
    comparison: str,
) -> None:
    controls = trial_cohort(comparison, preset, monkeypatch).controls(preset)
    target = (
        preset.updates
        if comparison == "full-grid"
        else controls[0].checkpoints[-1].updates
    )
    run = candidate(controls[0], preset=preset)
    state = trial_state(run, preset=preset)
    training = trial_training(preset, seeds=(controls[0].seed,))
    jobs = tla_control.control_evaluations(
        state, training=training, preset=preset, version=comparison
    )
    prefix = f"{comparison}-{preset.name}-{NAME}"
    matches = [
        call.match
        for job in family_jobs(jobs, "equal-updates", prefix=prefix)
        if job.name.endswith(f"-u{target}")
        for call in schedule(job, state)
    ]
    assert len(matches) == len(controls) * tla_control.ENDPOINT_DEALS
    with evaluating(
        jobs[0].tournament.environment,
        experiment=EXPERIMENT,
        matches=matches,
        directory=trial_records,
        run="shared-update",
    ) as active:
        for match in matches:
            active.store(match, endpoint_deal_result((1, 1, 0, 1)))
    rows = tla_control.endpoint_results(
        state,
        training=training,
        preset=preset,
        version=comparison,
        family="equal-updates",
        source=trial_records,
    )
    assert [row.control_pin for row in rows] == [
        control.player(target) for control in controls
    ]
    (checkpoint,) = run.checkpoints.at("updates", target)
    for row in rows:
        assert row.candidate == checkpoint.ref
        assert (row.missing, row.complete, row.score) == (
            None,
            tla_control.ENDPOINT_DEALS,
            0.75,
        )


def test_running_candidate_releases_equal_time_after_passing_control_end(
    trial_records: Path,
) -> None:
    control = cohort(COMPARISON).medium[0]
    run = candidate(control, preset=MEDIUM, end=400, state="running")
    run = replace(
        run,
        checkpoints=Checkpoints(
            c.model_copy(
                update={"at": {**c.at, "training_seconds": c.at["updates"] * 116.7}}
            )
            for c in run.checkpoints
        ),
    )
    before = replace(run, checkpoints=Checkpoints(run.checkpoints[:2]))
    training = trial_training(seeds=(control.seed,))
    pending = trial_endpoints(
        trial_records, trial_state(before), training, "equal-time"
    )
    assert all(row.missing == "training-in-progress" for row in pending)

    state = trial_state(run)
    jobs = tla_control.control_evaluations(
        state, training=training, preset=MEDIUM, version=COMPARISON
    )
    equal_time = family_jobs(jobs, "equal-time")
    checkpoint = run.checkpoints[-2]
    assert checkpoint.at["updates"] == 300
    matches = [
        call.match
        for job in equal_time
        for call in schedule(job, state)
        if call.checkpoint == checkpoint.key
    ]
    assert len(matches) == 2 * tla_control.ENDPOINT_DEALS
    with evaluating(
        jobs[0].tournament.environment,
        experiment=EXPERIMENT,
        matches=matches,
        directory=trial_records,
        run="early-time-endpoint",
    ) as active:
        for match in matches:
            active.store(match, endpoint_deal_result((1, 0, 0, 1)))
    for row in trial_endpoints(trial_records, state, training, "equal-time"):
        assert row.candidate == checkpoint.ref
        assert row.control_pin == row.control.player(400)
        assert (row.missing, row.complete, row.score) == (
            None,
            tla_control.ENDPOINT_DEALS,
            0.5,
        )


def test_equal_update_target_is_per_control(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    short = replace(first, checkpoints=first.checkpoints[:6])
    off_grid = replace(second, checkpoints=second.checkpoints[:1])
    monkeypatch.setitem(
        COHORTS, COMPARISON, replace(selected, medium=(short, off_grid))
    )
    run = candidate(first, preset=MEDIUM, end=400)
    state = trial_state(run)
    rows = trial_endpoints(
        trial_records, state, trial_training(seeds=(first.seed,)), "equal-updates"
    )
    (shared, missing) = rows
    (checkpoint,) = run.checkpoints.at("updates", 300)
    assert (shared.candidate, shared.control_pin, shared.scheduled) == (
        checkpoint.ref,
        short.player(300),
        tla_control.ENDPOINT_DEALS,
    )
    assert (
        missing.candidate,
        missing.control_pin,
        missing.scheduled,
        missing.missing,
    ) == (None, None, 0, "no-final-update")


@pytest.mark.parametrize("family", ["equal-time", "equal-updates"])
def test_endpoint_readout_keeps_absent_and_checkpointless_seeds(
    trial_records: Path, family: tla_control.EndpointFamily
) -> None:
    first, second = cohort(COMPARISON).medium
    state = trial_state(candidate(second, end=0, state="failed"))
    (training,) = tla_trial_template.training_jobs()
    results = trial_endpoints(trial_records, state, training, family)

    assert [(row.seed, row.control, row.missing) for row in results] == [
        (seed, control, missing)
        for seed, missing in (
            (first.seed, "no-training-line"),
            (second.seed, "no-saved-checkpoint"),
        )
        for control in (first, second)
    ]
    for row in results:
        assert row.candidate is None
        assert row.control_pin is None
        assert (row.scheduled, row.delivered, row.complete, row.score) == (
            0,
            0,
            0,
            None,
        )


@pytest.mark.parametrize("family", ["equal-time", "equal-updates"])
def test_endpoint_readout_scores_the_declared_verification_roster(
    trial_records: Path, family: tla_control.EndpointFamily
) -> None:
    first, second = cohort(COMPARISON).medium
    training = trial_training(name="verification-rc", seeds=(first.seed, 40903, 40904))
    admitted = candidate(first, job=training.name, preset=MEDIUM)
    verification = candidate(first, seed=40903, job=training.name)
    omitted = candidate(second, job=training.name, preset=MEDIUM)
    other_job = candidate(first, seed=40904)
    state = trial_state(admitted, verification, omitted, other_job)
    jobs = tla_control.control_evaluations(
        state, training=training, preset=MEDIUM, version=COMPARISON
    )
    original = tla_control.control_evaluations(
        state,
        training=trial_training(
            name=training.name, seeds=(*training.seeds, second.seed)
        ),
        preset=MEDIUM,
        version=COMPARISON,
    )
    prefix = f"{COMPARISON}-medium-{training.name}"
    admitted_keys = {c.key for run in (admitted, verification) for c in run.checkpoints}
    omitted_keys = {c.key for c in omitted.checkpoints}
    for scheduled_family in ("heuristic", "equal-time", "equal-updates", "anchors"):
        unfiltered = {
            (called.checkpoint, called.match.key)
            for job in family_jobs(original, scheduled_family, prefix=prefix)
            for called in schedule(job, state)
        }
        roster_matches = {
            (called.checkpoint, called.match.key)
            for job in family_jobs(jobs, scheduled_family, prefix=prefix)
            for called in schedule(job, state)
        }
        assert {checkpoint for checkpoint, _ in unfiltered} & omitted_keys
        assert roster_matches == {
            pair for pair in unfiltered if pair[0] in admitted_keys
        }

    assert verification.checkpoints.last is not None
    checkpoint = verification.checkpoints.last.ref
    matches = [
        called.match
        for job in family_jobs(jobs, family, prefix=prefix)
        for called in schedule(job, state)
        if called.checkpoint == checkpoint.key
    ]
    assert len(matches) == 8
    with evaluating(
        jobs[0].tournament.environment,
        experiment=EXPERIMENT,
        matches=matches,
        directory=trial_records,
        run="verification-endpoints",
    ) as active:
        for match in matches:
            active.store(match, endpoint_deal_result((1, 1, 0, 1)))

    rows = trial_endpoints(trial_records, state, training, family)
    assert [(row.seed, row.control) for row in rows] == [
        (seed, control) for seed in training.seeds for control in (first, second)
    ]
    for row in rows[2:4]:
        assert row.candidate == checkpoint
        assert row.control_pin == row.control.player(400)
        assert (row.scheduled, row.delivered, row.complete, row.score) == (
            4,
            4,
            4,
            0.75,
        )
    for row in rows[4:]:
        assert (row.candidate, row.control_pin, row.deals, row.missing) == (
            None,
            None,
            (),
            "no-training-line",
        )


def test_same_launch_name_requires_matching_config(trial_records: Path) -> None:
    first, _ = cohort(COMPARISON).medium
    (training,) = tla_trial_template.training_jobs()
    intended = candidate(first, preset=MEDIUM)
    wrong = replace(intended, name=f"{intended.name}-older")
    record_candidate(
        trial_records,
        wrong,
        MEDIUM,
        (400, 800),
        config=training.config.model_copy(update={"epochs": 1}),
    )
    wrong_only = recorded_state(trial_records)
    assert tla_trial_template.eval_jobs(wrong_only) == []
    rows = trial_endpoints(trial_records, wrong_only, training, "equal-updates")
    assert all(row.missing == "no-training-line" and not row.deals for row in rows)

    record_candidate(trial_records, intended, MEDIUM, (400, 800))
    records = read_all(trial_records, EXPERIMENT)
    intended_only = state_of(
        [record for record in records if record.name == intended.name],
        EXPERIMENT,
        retained=(),
    )
    with_both = state_of(records, EXPERIMENT, retained=())
    assert {line.launch for line in with_both.lines} == {NAME}
    assert len({line.job for line in with_both.lines}) == 2
    original_jobs = tla_trial_template.eval_jobs(intended_only)
    jobs = tla_trial_template.eval_jobs(with_both)
    for family in ("heuristic", "equal-time", "equal-updates", "anchors"):
        original = {
            called.match.key
            for job in family_jobs(original_jobs, family)
            for called in schedule(job, intended_only)
        }
        assert original
        assert {
            called.match.key
            for job in family_jobs(jobs, family)
            for called in schedule(job, with_both)
        } == original
    assert {c.run for job in jobs for c in job.checkpoints} == {intended.name}

    job = family_jobs(original_jobs, "equal-updates")[0]
    match = schedule(job, intended_only)[0].match
    with evaluating(
        job.tournament.environment,
        experiment=EXPERIMENT,
        matches=[match],
        directory=trial_records,
        run="intended-launch-eval",
    ) as active:
        active.store(match, endpoint_deal_result((1, 1, 1, 1)))
    rows = trial_endpoints(trial_records, with_both, training, "equal-updates")
    assert all(row.missing is None for row in rows if row.seed == first.seed)
    assert [
        (deal.match.key, deal.run, deal.score)
        for row in rows
        for deal in row.deals
        if deal.run is not None
    ] == [(match.key, "intended-launch-eval", 1)]


def test_declared_smoke_config_schedules_heuristic_in_smoke_store(
    trial_records: Path,
) -> None:
    first, _ = cohort(COMPARISON).medium
    (training,) = tla_trial_template.training_jobs()
    assert training.smoke is not None
    initial = replace(first.checkpoints[0], updates=0, training_seconds=0)
    smoke = candidate(replace(first, checkpoints=(initial,)), end=0)
    record_candidate(trial_records, smoke, MEDIUM, (0,), config=training.smoke)
    smoke_state = recorded_state(trial_records)
    (heuristic,) = tla_trial_template.eval_jobs(smoke_state)
    assert heuristic.name == f"{PREFIX}-heuristic"
    assert len(schedule(heuristic, smoke_state)) == tla_control.DEALS

    full = replace(candidate(first), name=f"{smoke.name}-full")
    record_candidate(trial_records, full, MEDIUM, (400,))
    mixed_state = recorded_state(trial_records)
    jobs = tla_trial_template.eval_jobs(mixed_state)
    assert {c.run for job in jobs for c in job.checkpoints} == {full.name}


def test_endpoint_families_schedule_the_last_save_at_their_own_target(
    trial_records: Path,
) -> None:
    control = cohort(COMPARISON).medium[0]
    run = candidate(control, preset=MEDIUM)
    saves = []
    for first in run.checkpoints.at("updates", 400, 800):
        last = first.model_copy(
            update={
                "artifact": first.artifact.model_copy(
                    update={
                        "uri": first.artifact.uri.replace(
                            ".safetensors", "-last.safetensors"
                        ),
                        "sha256": "2" * 64,
                    }
                ),
            }
        )
        saves.extend((first, last))
    record_candidate(
        trial_records, replace(run, checkpoints=Checkpoints(saves)), MEDIUM, (400, 800)
    )
    state = recorded_state(trial_records)
    assert tuple(c.key for c in state.run(run.name).checkpoints) == tuple(
        c.key for c in saves
    )
    jobs = tla_trial_template.eval_jobs(state)
    heuristic, top_up = family_jobs(jobs, "heuristic")
    assert heuristic.name == f"{PREFIX}-heuristic"
    assert {call.checkpoint for call in schedule(heuristic, state)} == {
        c.key for c in saves
    }
    equal_updates = family_jobs(jobs, "equal-updates")
    anchors = family_jobs(jobs, "anchors")
    assert len(equal_updates) == 2 and len(anchors) == 1
    for job in [top_up, *anchors]:
        assert {call.checkpoint for call in schedule(job, state)} == {saves[-1].key}
    for job in equal_updates:
        assert {call.checkpoint for call in schedule(job, state)} == {saves[1].key}

    (training,) = tla_trial_template.training_jobs()
    rows = trial_endpoints(trial_records, state, training, "equal-updates")
    admitted = [row for row in rows if row.seed == control.seed]
    assert all(
        row.candidate is not None and row.candidate.key == saves[1].key
        for row in admitted
    )
    assert {deal.match.key for row in admitted for deal in row.deals} == {
        call.match.key for job in equal_updates for call in schedule(job, state)
    }


def test_competing_roots_skip_the_seed_while_a_linked_continuation_plays(
    trial_records: Path,
) -> None:
    first, second = cohort(COMPARISON).medium
    primary = candidate(first)
    parent = candidate(second, end=200)
    record_candidate(trial_records, parent, MEDIUM, (200,))
    (stored,) = read_all(trial_records, EXPERIMENT)
    assert stored.file is not None
    child = candidate(second, job=f"{NAME}-continued")
    record_candidate(
        trial_records,
        child,
        MEDIUM,
        (400,),
        config=tla_trophy.preset_config(MEDIUM, tla_trial_template.Config, updates=500),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=200
        ),
    )
    record_candidate(trial_records, primary, MEDIUM, (400,))
    before = recorded_state(trial_records)
    original_jobs = tla_trial_template.eval_jobs(before)
    job = next(
        job
        for job in family_jobs(original_jobs, "equal-updates")
        if job.name.endswith("-u400")
    )
    primary_keys = {c.key for c in before.run(primary.name).checkpoints}
    original_match = next(
        called.match
        for called in schedule(job, before)
        if called.checkpoint in primary_keys
    )
    with evaluating(
        job.tournament.environment,
        experiment=EXPERIMENT,
        matches=[original_match],
        directory=trial_records,
        run="original-attempt-eval",
    ) as active:
        active.store(original_match, endpoint_deal_result((1, 1, 1, 1)))

    retry = replace(candidate(first, end=350), name=f"{primary.name}-retry")
    record_candidate(trial_records, retry, MEDIUM, (350,))
    after = recorded_state(trial_records)
    assert [(line.seed, line.name) for line in after.lines] == [
        (first.seed, primary.name),
        (first.seed, retry.name),
        (second.seed, parent.name),
    ]
    jobs = tla_trial_template.eval_jobs(after)
    assert {c.run for job in jobs for c in job.checkpoints} == {parent.name, child.name}
    continuation_keys = {
        c.key for run in after.runs if run.line == parent.name for c in run.checkpoints
    }
    assert all(
        called.checkpoint in continuation_keys
        for job in jobs
        for called in schedule(job, after)
    )
    with statsdb(EXPERIMENT, trial_records) as db:
        (delivery,) = tla_control.read_endpoint_deals(
            [original_match], db=db, environment=job.tournament.environment
        )
    assert (delivery.run, delivery.score) == ("original-attempt-eval", 1)

    (training,) = tla_trial_template.training_jobs()
    for family in ("equal-time", "equal-updates"):
        rows = trial_endpoints(trial_records, after, training, family)
        assert [(row.seed, row.control) for row in rows] == [
            (seed, control)
            for seed in (first.seed, second.seed)
            for control in (first, second)
        ]
        for row in rows[:2]:
            assert row.missing == "ambiguous-training-line"
            assert row.competing_lines == (primary.name, retry.name)
            assert (row.candidate, row.control_pin, row.deals, row.score) == (
                None,
                None,
                (),
                None,
            )
        for row in rows[2:]:
            assert row.missing is None
            assert row.candidate is not None
            assert row.candidate.line == parent.name
            assert row.candidate.key.endswith(
                f"/{child.name}/checkpoints/u400.safetensors"
            )
            assert row.scheduled == 4


@pytest.mark.parametrize(
    ("state", "missing"),
    [("finished", "no-comparable-time"), ("running", "training-in-progress")],
)
def test_endpoint_readout_keeps_seed_without_equal_time_endpoint(
    trial_records: Path, state: RunState, missing: tla_control.EndpointMissing
) -> None:
    first, second = cohort(COMPARISON).medium
    trial = trial_state(candidate(first), candidate(second, speed=10, state=state))
    (training,) = tla_trial_template.training_jobs()

    for family in ("equal-time", "equal-updates"):
        results = trial_endpoints(trial_records, trial, training, family)
        assert [row.seed for row in results] == [
            first.seed,
            first.seed,
            second.seed,
            second.seed,
        ]
        assert [row.control for row in results[2:]] == [first, second]
        for row in results:
            if family == "equal-time" and row.seed == second.seed:
                assert (row.candidate, row.missing, row.scheduled) == (None, missing, 0)
                assert row.control_pin is None
            else:
                assert row.candidate is not None
                assert row.control_pin == row.control.player(400)
                assert (row.missing, row.scheduled) == (None, 4)


def test_endpoint_readout_counts_complete_deals_after_same_target_continuation(
    trial_records: Path,
) -> None:
    control = cohort(COMPARISON).medium[0]
    (training,) = tla_trial_template.training_jobs()
    training = training.model_copy(update={"seeds": (control.seed,)})
    preset = MEDIUM
    parent = candidate(control, end=200, speed=30)
    record_candidate(trial_records, parent, preset, (100, 200))
    records = read_all(trial_records, EXPERIMENT)
    (stored,) = records
    assert stored.file is not None
    parent_state = state_of(records, EXPERIMENT, retained=())
    missing = trial_endpoints(trial_records, parent_state, training, "equal-updates")
    assert [(row.seed, row.candidate, row.missing) for row in missing] == [
        (parent.seed, None, "no-final-update"),
        (parent.seed, None, "no-final-update"),
    ]
    missing_time = trial_endpoints(trial_records, parent_state, training, "equal-time")
    assert [(row.control_pin, row.missing) for row in missing_time] == [
        (None, "no-comparable-time"),
        (None, "no-comparable-time"),
    ]
    child = candidate(control, job=f"{NAME}-continued", speed=1.6)
    record_candidate(
        trial_records,
        child,
        preset,
        (300, 400),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=200
        ),
    )
    state = recorded_state(trial_records)
    jobs = tla_control.control_evaluations(
        state, training=training, preset=preset, version=COMPARISON
    )
    equal_time = family_jobs(jobs, "equal-time")
    filled = trial_endpoints(trial_records, state, training, "equal-updates")
    assert [(row.seed, row.control) for row in filled] == [
        (row.seed, row.control) for row in missing
    ]
    for row in filled:
        assert (row.missing, row.scheduled) == (None, 4)
        assert row.control_pin == row.control.player(400)
        assert row.candidate is not None
        assert row.candidate.key.endswith(f"{child.name}/checkpoints/u400.safetensors")
    left, right = trial_endpoints(trial_records, state, training, "equal-time")
    assert [(row.seed, row.control) for row in (left, right)] == [
        (row.seed, row.control) for row in missing_time
    ]
    assert all(
        (pair.scheduled, pair.delivered, pair.complete, pair.score) == (4, 0, 0, None)
        for pair in (left, right)
    )
    for pair in (left, right):
        assert pair.control_pin == pair.control.player(250)
        assert pair.candidate is not None
        assert pair.candidate.key.endswith(f"{child.name}/checkpoints/u400.safetensors")
        assert pair.candidate.policy is not None
        assert pair.candidate.policy.seed == parent.seed
        exact_keys = {
            item.match.key
            for job in equal_time
            for item in schedule(job, state)
            if item.checkpoint == pair.candidate.key
            and item.match.players[1] == pair.control_pin
        }
        assert {deal.match.key for deal in pair.deals} == exact_keys

    loss = left.deals[0].match
    partial = right.deals[0].match
    for name, match, result in (
        ("original-cpu", loss, endpoint_deal_result((0, 0, 0, 0))),
        ("continued-cpu", partial, endpoint_deal_result((1, 1, 1, None))),
    ):
        with evaluating(
            left.environment,
            experiment=EXPERIMENT,
            matches=[match],
            directory=trial_records,
            run=name,
        ) as active:
            active.store(match, result)

    first, second = trial_endpoints(trial_records, state, training, "equal-time")
    assert (first.scheduled, first.delivered, first.complete, first.score) == (
        4,
        1,
        1,
        0,
    )
    assert (second.scheduled, second.delivered, second.complete, second.score) == (
        4,
        1,
        0,
        None,
    )
    assert first.deals[0].execution == {"backend": "torch", "device": "cpu"}
    assert second.deals[0] == tla_control.EndpointDeal(
        partial, "continued-cpu", None, None
    )
    assert second.deals[1].run is None
    with statsdb(EXPERIMENT, trial_records) as db:
        assert db.execute(
            "select valid, score, failure from plays where match = ? and game = 3 and seat = 0",
            [partial.key],
        ).fetchone() == (False, None, "timeout")

    with evaluating(
        second.environment,
        experiment=EXPERIMENT,
        matches=[second.deals[0].match],
        directory=trial_records,
        run="recovered-cpu",
    ) as recovery:
        recovery.store(partial, endpoint_deal_result((1, 1, 0, 0)))
    _, recovered = trial_endpoints(trial_records, state, training, "equal-time")
    assert (recovered.delivered, recovered.complete, recovered.score) == (1, 1, 0.5)
    assert recovered.deals[0].run == "recovered-cpu"
    assert recovered.deals[0].match.key == partial.key


def test_endpoint_readout_uses_deliveries_from_each_target_and_tournament(
    trial_records: Path,
) -> None:
    control = cohort(COMPARISON).medium[0]
    state = trial_state(candidate(control))
    (training,) = tla_trial_template.training_jobs()
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    aligned = next(
        job
        for job in family_jobs(jobs, "equal-updates")
        if job.name.endswith(f"{control.run}-u400")
    )
    assert isinstance(aligned.tournament, Benchmark)
    first, second, third, fourth = (item.match for item in schedule(aligned, state))
    environment = aligned.tournament.environment
    with evaluating(
        environment,
        experiment=EXPERIMENT,
        matches=[first, second],
        directory=trial_records,
        run="a-local-cpu",
    ) as active:
        active.store(first, endpoint_deal_result((0, 0.5, 0.5, 1)))
        active.store(second, endpoint_deal_result((0, 0, 0, 0)))

    with evaluating(
        aligned.tournament,
        experiment=EXPERIMENT,
        matches=[second, third],
        checkpoints=tuple(c.ref for c in aligned.checkpoints),
        lines=state.lines,
        directory=trial_records,
        run=aligned.name,
    ) as active:
        active.store(second, endpoint_deal_result((1, 1, 1, 1), device="cuda"))
        active.store(third, endpoint_deal_result((1, 1, 1, 0), device="cuda"))

    with evaluating(
        environment.model_copy(update={"files": "b" * 64}),
        experiment=EXPERIMENT,
        matches=[fourth],
        directory=trial_records,
        run="other-environment",
    ) as active:
        active.store(fourth, endpoint_deal_result((1, 1, 1, 1), device="cuda"))

    for family in ("equal-time", "equal-updates"):
        results = trial_endpoints(trial_records, state, training, family)
        pair = next(pair for pair in results if pair.control_pin == first.players[1])
        assert (pair.scheduled, pair.delivered, pair.complete) == (4, 3, 3)
        assert pair.score == pytest.approx(0.75)
        deliveries = {deal.match.key: deal for deal in pair.deals}
        assert deliveries[first.key].execution == {"backend": "torch", "device": "cpu"}
        for match in (second, third):
            assert deliveries[match.key].run == aligned.name
            assert deliveries[match.key].execution == {
                "backend": "torch",
                "device": "cuda",
            }
        assert deliveries[fourth.key].run is None
