"""Standing TLA trials seat eligible checkpoints on the frozen comparison grid."""

from collections import Counter
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from etude import Resources
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
)
from etude.jobs import (
    Checkpoints,
    RunState,
    TrainingRunSummary,
    evaluation_group,
)
from etude.records import Continuation
from etude.report import Matches
from etude.train.read import read_all
import pytest

from experiments import tla_trial_template
from manabot.eval import tla_control, tla_trophy_deals
from manabot.recipes.tla_trophy_cohort import (
    LARGE,
    MEDIUM,
    SMALL,
    Preset,
    cohort,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.eval.tla_trial_fixture import (
    COMPARISON,
    EXPERIMENT,
    MEDIUM_400,
    NAME,
    PREFIX,
    candidate,
    control_on_grid,
    family_jobs,
    record_candidate,
    recorded_state,
    schedule,
    trial_state,
    trial_training,
)


@pytest.mark.parametrize(
    ("speed", "endpoint_update", "control_updates"),
    [(0.95, 350, (350, 400)), (0.98, 400, (400, 400)), (1.5, 400, (250, 300))],
)
def test_equal_time_has_one_endpoint_for_the_cohort(
    speed: float, endpoint_update: int, control_updates: tuple[int, ...]
) -> None:
    controls = cohort("tla-v1").medium
    run = candidate(controls[0], speed=speed)
    comparisons = tla_control.time_comparisons(run.checkpoints, controls, ended=True)
    (endpoint,) = (pair for pair in comparisons if pair.endpoint)
    assert comparisons[-1] == endpoint
    assert endpoint.candidate.at["updates"] == endpoint_update
    assert tuple(pin.updates for pin in endpoint.pins) == control_updates


def test_equal_time_requires_every_control_and_a_timed_checkpoint() -> None:
    first, second = cohort(COMPARISON).medium
    early = candidate(first, speed=3, end=50)
    assert (
        tla_control.time_comparisons(early.checkpoints, (first, second), ended=True)
        == []
    )
    run = candidate(first, end=50)
    late = replace(second, checkpoints=second.checkpoints[1:])
    assert tla_control.time_comparisons(run.checkpoints, (first,), ended=True)
    assert (
        tla_control.time_comparisons(run.checkpoints, (first, late), ended=True) == []
    )
    untimed = run.checkpoints[0].model_copy(update={"at": {"updates": 50}})
    assert tla_control.time_comparisons([untimed], (first, second), ended=True) == []


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=lambda preset: preset.name)
def test_equal_time_pairs_are_stable_across_running_prefixes(preset: Preset) -> None:
    controls = cohort(COMPARISON).controls(preset)
    overlap_end = sum(
        control.checkpoints[-1].training_seconds for control in controls
    ) / len(controls)
    for source in controls:
        for percent in range(40, 251, 5):
            records = candidate(
                source, speed=percent / 100, end=preset.updates
            ).checkpoints
            ended = tla_control.time_comparisons(records, controls, ended=True)
            (endpoint,) = (pair for pair in ended if pair.endpoint)
            assert ended[-1] == endpoint
            overlap = min(records[-1].at["training_seconds"], overlap_end)
            assert endpoint == min(
                ended,
                key=lambda pair: abs(pair.candidate.at["training_seconds"] - overlap),
            )
            assert len({pair.candidate.key for pair in ended}) == len(ended)
            for pair in ended:
                seconds = pair.candidate.at["training_seconds"]
                for pin, control in zip(pair.pins, controls, strict=True):
                    assert pin == min(
                        control.checkpoints,
                        key=lambda pin: abs(pin.training_seconds - seconds),
                    )
                    assert abs(seconds - pin.training_seconds) <= 0.15 * max(
                        seconds, pin.training_seconds
                    )
            final_pairs = [replace(pair, endpoint=False) for pair in ended]
            for size in range(1, len(records) + 1):
                running = tla_control.time_comparisons(
                    records[:size], controls, ended=False
                )
                assert [replace(pair, endpoint=False) for pair in running] == [
                    pair
                    for pair in final_pairs
                    if pair.candidate.at["updates"] <= records[size - 1].at["updates"]
                ]
                assert [pair for pair in running if pair.endpoint] in ([], [endpoint])
                if records[size - 1].at["training_seconds"] <= overlap_end:
                    assert not any(pair.endpoint for pair in running)


@pytest.mark.parametrize(
    ("speed", "count", "total_caps"), [(1.0, 13, "24.35"), (1.5, 16, "26.30")]
)
def test_medium_trial_budget_and_fanout(
    speed: float, count: int, total_caps: str
) -> None:
    first, second = cohort("tla-v1").medium
    runs = tuple(
        candidate(control, speed=speed, preset=MEDIUM) for control in (first, second)
    )
    training = tla_trial_template.training_jobs()[0]
    jobs = tla_control.control_evaluations(
        trial_state(*runs), training=training, preset=MEDIUM, version="tla-v1"
    )
    assert len(jobs) == count
    assert training.max_usd is not None
    assert sum(job.max_usd for job in jobs) + len(runs) * training.max_usd == Decimal(
        total_caps
    )

    third_seed = candidate(first, speed=speed, seed=40903, preset=MEDIUM)
    with_third_seed = tla_control.control_evaluations(
        trial_state(*runs, third_seed),
        training=trial_training(seeds=(*training.seeds, 40903)),
        preset=MEDIUM,
        version="tla-v1",
    )
    assert {job.name for job in with_third_seed} == {job.name for job in jobs}


def test_queued_seed_counts_toward_the_slot_game_quota() -> None:
    assert tla_trial_template.COMPARISON == COMPARISON
    first, second = cohort(COMPARISON).medium
    run = candidate(second, end=100)
    queued = TrainingRunSummary.queued(
        f"{NAME}@{first.seed}", EXPERIMENT, NAME, first.seed
    )
    state = trial_state(queued, run)
    heuristic, *_ = tla_trial_template.eval_jobs(state)
    assert isinstance(heuristic.tournament, Benchmark)
    assert all(seat.games == 2 for seat in heuristic.tournament.seatings)
    assert Counter(c.checkpoint for c in schedule(heuristic, state)) == {
        run.checkpoints[-1].key: 32
    }


@pytest.mark.parametrize("resources", [Resources(vram_gb=8, ram_gb=8, vcpus=9), None])
def test_eval_resources_do_not_change_matches(resources: Resources | None) -> None:
    state = trial_state(candidate(cohort(COMPARISON).medium[0], end=100))
    standing = tla_trial_template.eval_jobs(state)
    default = tla_control.DEFAULT_EVAL_RESOURCES
    assert standing
    assert default == Resources(vram_gb=6, ram_gb=6, vcpus=6)
    # Etude's CUDA lane defaults to one worker per three allocated vCPUs, up to four.
    assert default.vcpus is not None and min(4, default.vcpus // 3) == 2

    overrides = tla_control.control_evaluations(
        state,
        training=trial_training(),
        preset=MEDIUM,
        version=COMPARISON,
        resources=resources,
    )
    for original, override in zip(standing, overrides, strict=True):
        original_job = original.lower(state, lines=state.lines)
        override_job = override.lower(state, lines=state.lines)
        assert original_job.resources == default
        assert override_job == original_job.model_copy(update={"resources": resources})


def test_trial_uses_its_comparison_for_evaluations_and_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparison = "tla-v1"
    monkeypatch.setattr(tla_trial_template, "COMPARISON", comparison)
    state = trial_state(candidate(cohort(comparison).medium[0]))

    jobs = tla_trial_template.eval_jobs(state)
    assert jobs
    assert jobs == tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=comparison
    )
    assert tla_trial_template.report() == tla_control.control_report(
        NAME, MEDIUM, version=comparison
    )


def test_equal_time_claims_shared_matches_before_equal_updates() -> None:
    runs = tuple(
        candidate(control, preset=MEDIUM) for control in cohort(COMPARISON).medium
    )
    state = trial_state(*runs)
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    time_jobs = family_jobs(jobs, "equal-time")
    update_jobs = family_jobs(jobs, "equal-updates")
    assert jobs.index(time_jobs[-1]) < jobs.index(update_jobs[0])
    time_matches, update_matches = (
        {called.match.key for job in family for called in schedule(job, state)}
        for family in (time_jobs, update_jobs)
    )
    assert time_matches == update_matches


def test_presets_use_disjoint_tournament_names_and_tags() -> None:
    medium = tla_control.control_evaluations(
        trial_state(candidate(cohort(COMPARISON).medium[0], preset=MEDIUM)),
        training=trial_training(MEDIUM),
        preset=MEDIUM,
        version=COMPARISON,
    )
    large = tla_control.control_evaluations(
        trial_state(candidate(cohort(COMPARISON).large[0], preset=LARGE), preset=LARGE),
        training=trial_training(LARGE),
        preset=LARGE,
        version=COMPARISON,
    )
    assert {job.name for job in medium}.isdisjoint(job.name for job in large)
    for preset, jobs in ((MEDIUM, medium), (LARGE, large)):
        prefix = f"{COMPARISON}-{preset.name}-{NAME}"
        assert {
            tag
            for job in jobs
            if isinstance(job.tournament, Benchmark)
            for tag in job.tournament.seatings[0].tags
        } == {
            f"{prefix}-{family}"
            for family in ("heuristic", "equal-updates", "equal-time", "anchors")
        }
        report = tla_control.control_report(NAME, preset, version=COMPARISON)
        for curve, family in zip(
            report.evals[1:3], ("equal-updates", "equal-time"), strict=True
        ):
            assert curve.matches == tuple(
                Matches(seating=f"{prefix}-{family}-deal-{i}") for i in range(1, 161)
            )


@pytest.mark.parametrize(
    ("run_state", "end"), [("running", 400), ("failed", 1400), ("finished", 4000)]
)
def test_fresh_large_run_schedules_deals_on_its_own_grid(
    run_state: RunState, end: int
) -> None:
    source = cohort(COMPARISON).large[0]
    grid = control_on_grid(source, LARGE)
    initial = replace(grid.checkpoints[0], updates=0, training_seconds=0)
    run = candidate(
        replace(grid, checkpoints=(initial, *grid.checkpoints)),
        end=end,
        state=run_state,
    )
    state = trial_state(run, preset=LARGE)
    prefix = f"{COMPARISON}-large-{NAME}"
    jobs = tla_control.control_evaluations(
        state, training=trial_training(LARGE), preset=LARGE, version=COMPARISON
    )
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        assert Counter(c.checkpoint for c in schedule(job, state)) == {
            checkpoint.key: len(job.tournament.seatings)
            for checkpoint in job.checkpoints
        }

    by_name = {job.name: job for job in jobs}
    heuristic = by_name[f"{prefix}-heuristic"]
    assert [c.at["updates"] for c in heuristic.checkpoints] == list(
        range(0, end + 1, 200)
    )
    time_jobs = {name for name in by_name if name.startswith(f"{prefix}-equal-time-")}
    assert time_jobs
    time_endpoints = {name for name in time_jobs if name.endswith("-endpoint")}
    if run_state == "running":
        assert not time_endpoints
    else:
        target = min(end, 2000)
        pin = source.player(target).name.replace("/", "-")
        assert time_endpoints == {f"{prefix}-equal-time-{pin}-endpoint"}
        endpoint = by_name[next(iter(time_endpoints))]
        assert [c.at["updates"] for c in endpoint.checkpoints] == [target]
        assert len(schedule(endpoint, state)) == 128

    heuristic_endpoint = by_name.get(f"{prefix}-heuristic-endpoint")
    anchors = {name for name in by_name if name.startswith(f"{prefix}-anchors-")}
    if run_state == "finished":
        assert heuristic_endpoint is not None
        assert tuple(heuristic_endpoint.checkpoints) == (run.checkpoints[-1],)
        (anchor,) = anchors
        anchor_matches = {
            called.match.key for called in schedule(by_name[anchor], state)
        }
        control_matches = {
            called.match.key
            for job in jobs
            if job.name.startswith(
                (f"{prefix}-equal-updates-", f"{prefix}-equal-time-")
            )
            for called in schedule(job, state)
        }
        assert len(anchor_matches) == 32
        assert anchor_matches.isdisjoint(control_matches)
        assert len(jobs) == 14
        assert sum(job.max_usd for job in jobs) + LARGE.max_usd == Decimal("29.70")
    else:
        assert heuristic_endpoint is None
        assert not anchors


def test_same_preset_etude_continue_preserves_checkpoints_in_the_learner_line(
    tmp_path: Path,
) -> None:
    source = cohort(COMPARISON).medium[0]
    parent = candidate(source, end=200)
    record_candidate(tmp_path, parent, MEDIUM, (100, 200))
    (stored,) = read_all(tmp_path, EXPERIMENT)
    assert stored.file is not None
    child = candidate(source, job=f"{NAME}-continued")
    record_candidate(
        tmp_path,
        child,
        MEDIUM,
        (300, 400),
        continues=Continuation(
            parent=stored.file.source_key, clock="updates", value=200
        ),
    )
    state = recorded_state(tmp_path)
    (line,) = state.lines
    assert line.name == parent.name
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    heuristic, *_ = jobs
    assert heuristic.name == f"{PREFIX}-heuristic"
    assert {c.at["updates"]: c.run for c in heuristic.checkpoints} == {
        100: parent.name,
        200: parent.name,
        300: child.name,
        400: child.name,
    }
    assert Counter(c.checkpoint for c in schedule(heuristic, state)) == {
        c.key: 32 for c in heuristic.checkpoints
    }
    endpoints = [
        job for job in family_jobs(jobs, "equal-time") if job.name.endswith("-endpoint")
    ]
    assert len(endpoints) == 2
    assert all(
        [(c.run, c.at["updates"]) for c in job.checkpoints] == [(child.name, 400)]
        for job in endpoints
    )


@pytest.mark.parametrize(
    "entry_point",
    [
        tla_control.plan_comparisons,
        tla_control.control_evaluations,
        tla_control.endpoint_results,
    ],
)
def test_comparisons_reject_mixed_checkpoint_roles(
    entry_point: Callable[..., object],
) -> None:
    first, second = (candidate(control) for control in cohort(COMPARISON).medium)
    ema = second.checkpoints[-1].model_copy(update={"role": "ema"})
    state = trial_state(
        first, replace(second, checkpoints=Checkpoints((*second.checkpoints, ema)))
    )
    with pytest.raises(ValueError, match="one job and role"):
        entry_point(state, training=trial_training(), preset=MEDIUM, version=COMPARISON)


def test_trial_seats_all_seeds_and_lowers_verified_control_inputs() -> None:
    v1_prefix = f"tla-v1-medium-{NAME}"
    selected = cohort("tla-v1")
    first, second = selected.medium
    preset = MEDIUM_400
    third_seed = candidate(first, speed=1.8, seed=40903)
    runs = (candidate(first), candidate(second), third_seed)
    state = trial_state(*runs, preset=preset)
    jobs = tla_control.control_evaluations(
        state,
        training=trial_training(preset, seeds=(first.seed, second.seed, 40903)),
        preset=preset,
        version="tla-v1",
    )
    by_name = {job.name: job for job in jobs}
    assert len(by_name) == len(jobs)
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        extended = (
            len(job.tournament.seatings) > 32 or job.name == f"{v1_prefix}-heuristic"
        )
        assert job.require_hours() == (1 if extended else 0.5)
        assert job.max_usd == Decimal("1.30" if extended else "0.65")
    families = {
        family: family_jobs(jobs, family, prefix=v1_prefix)
        for family in ("equal-updates", "equal-time", "anchors")
    }
    assert len(families["equal-updates"]) == 8
    assert len(families["equal-time"]) == 18
    assert len(families["anchors"]) == 1
    for family, group in families.items():
        for job in group:
            assert isinstance(job.tournament, Benchmark)
            seatings = job.tournament.seatings
            assert all(isinstance(seat.players[0], CheckpointSlot) for seat in seatings)
            assert len({seat.players[1].key for seat in seatings}) == 1
            assert all(seat.games == 3 for seat in seatings)
            assert all(seat.seeds == "every" for seat in seatings)
            start = 161 if family == "anchors" else 1
            if job.name.endswith("-endpoint"):
                start = 33
            assert [seat.name for seat in seatings] == [
                f"{v1_prefix}-{family}-deal-{i}"
                for i in range(start, start + len(seatings))
            ]
            assert [seat.config for seat in seatings] == [
                tla_trophy_deals.held_out_deal(i - 1)
                for i in range(start, start + len(seatings))
            ]

    for suffix, deals in (("heuristic", 32), ("heuristic-endpoint", 128)):
        job = by_name[f"{v1_prefix}-{suffix}"]
        matches = schedule(job, state)
        assert Counter(c.checkpoint for c in matches) == dict.fromkeys(
            (c.key for c in job.checkpoints), deals
        )
        for called in matches:
            opponent = called.match.players[1]
            assert isinstance(opponent, Code)
            assert opponent.config["version"] == HEURISTIC_VERSION
            assert called.tags == (f"{v1_prefix}-heuristic",)

    # The faster seed meets earlier control pins at equal time.
    fast_pins = {100: 50, 200: 100, 300: 150, 400: 250}
    for family in ("equal-updates", "equal-time"):
        counts: Counter[tuple[str, int, str]] = Counter()
        match_keys = set()
        for job in families[family]:
            for called in schedule(job, state):
                a, b = called.match.players
                assert isinstance(a, CheckpointPlayer) and isinstance(
                    b, CheckpointPlayer
                )
                assert not b.checkpoint.at
                assert called.tags == (f"{v1_prefix}-{family}",)
                assert called.match.index == 0
                assert called.match.key not in match_keys
                match_keys.add(called.match.key)
                counts[
                    a.checkpoint.key, int(a.checkpoint.at["updates"]), b.checkpoint.key
                ] += 1

        expected = {}
        for run in runs:
            for checkpoint in run.checkpoints.at("updates", *fast_pins):
                update = int(checkpoint.at["updates"])
                pin = (
                    fast_pins[update]
                    if family == "equal-time" and run == third_seed
                    else update
                )
                for control in (first, second):
                    expected[
                        checkpoint.key, update, control.player(pin).checkpoint.key
                    ] = 160 if update == 400 else 32
        assert counts == expected

    anchors = [match for job in families["anchors"] for match in schedule(job, state)]
    assert len(anchors) == 3 * 32
    assert all(c.match.players[1] == selected.anchors[0] for c in anchors)

    # Lower the real job using Etude's worker format. Pins arrive as verified
    # inputs, including when the slot holds candidates at different updates.
    for control in (first, second):
        opponent = control.player(100)
        (time_job,) = (
            job
            for job in families["equal-time"]
            if isinstance(job.tournament, Benchmark)
            and job.tournament.seatings[0].players[1] == opponent
        )
        assert {c.at["updates"] for c in time_job.checkpoints} == {100, 200}
        plain = time_job.lower(state, lines=state.lines)
        (recorded,) = evaluation_group(plain).evaluations
        assert recorded.play.module == "manabot.eval.tla_trophy_deals"
        assert recorded.play.load() is tla_trophy_deals.play_batch
        assert all(
            item.uri and item.sha256 and item.size_bytes for item in plain.inputs
        )
        ref = opponent.checkpoint
        assert any(
            item.uri == ref.address
            and item.sha256 == ref.artifact.sha256
            and item.size_bytes == ref.artifact.size_bytes
            for item in plain.inputs
        )


def test_failed_run_densifies_only_its_overlapping_endpoint() -> None:
    v1_prefix = f"tla-v1-medium-{NAME}"
    control = cohort("tla-v1").medium[0]
    run = candidate(control, speed=0.9, end=300, state="failed")
    jobs = tla_control.control_evaluations(
        trial_state(run), training=trial_training(), preset=MEDIUM, version="tla-v1"
    )
    assert not family_jobs(jobs, "anchors", prefix=v1_prefix)
    assert f"{v1_prefix}-heuristic-endpoint" not in {job.name for job in jobs}
    assert {
        job.tournament.seatings[0].players[1].key
        for job in family_jobs(jobs, "equal-time", prefix=v1_prefix)
        if job.name.endswith("-endpoint") and isinstance(job.tournament, Benchmark)
    } == {opponent.player(350).key for opponent in cohort("tla-v1").medium}


def test_terminal_time_pairs_extend_the_running_tournaments() -> None:
    v1_prefix = f"tla-v1-medium-{NAME}"
    first, second = cohort("tla-v1").medium
    preset = MEDIUM_400
    runs = (
        candidate(first, speed=0.95, end=350, state="running"),
        candidate(second, end=350, state="running"),
    )
    running = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(
                trial_state(*runs, preset=preset),
                training=trial_training(preset),
                preset=preset,
                version="tla-v1",
            ),
            "equal-time",
            prefix=v1_prefix,
        )
    }
    finished = (candidate(first, speed=0.95), candidate(second))
    state = trial_state(*finished, preset=preset)
    final = {
        job.name: job
        for job in family_jobs(
            tla_control.control_evaluations(
                state, training=trial_training(preset), preset=preset, version="tla-v1"
            ),
            "equal-time",
            prefix=v1_prefix,
        )
    }
    assert running.keys() < final.keys()
    for name, old in running.items():
        assert old.tournament == final[name].tournament
        assert {c.key for c in old.checkpoints} <= {
            c.key for c in final[name].checkpoints
        }

    first_endpoint = finished[0].checkpoints[-2].key  # u350 is off the stride.
    second_endpoint = finished[1].checkpoints[-1].key
    assert first_endpoint not in {
        c.key for job in running.values() for c in job.checkpoints
    }
    assert finished[0].checkpoints[-1].key not in {
        c.key for job in final.values() for c in job.checkpoints
    }
    expected_extra = {
        first.player(350).key: {first_endpoint: 128},
        first.player(400).key: {second_endpoint: 128},
        second.player(400).key: {first_endpoint: 128, second_endpoint: 128},
    }
    extra_by_pin = {
        job.tournament.seatings[0].players[1].key: job
        for name, job in final.items()
        if name.endswith("-endpoint") and isinstance(job.tournament, Benchmark)
    }
    assert extra_by_pin.keys() == expected_extra.keys()
    for pin, extra in extra_by_pin.items():
        assert (
            Counter(c.checkpoint for c in schedule(extra, state)) == expected_extra[pin]
        )
        base = final[extra.name.removesuffix("-endpoint")]
        base_counts = Counter(c.checkpoint for c in schedule(base, state))
        assert all(base_counts[key] == 32 for key in expected_extra[pin])


def test_empty_trial_and_unsupported_declarations() -> None:
    state = trial_state()
    assert (
        tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version=COMPARISON
        )
        == []
    )
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_evaluations(
            state, training=trial_training(SMALL), preset=SMALL, version=COMPARISON
        )
    with pytest.raises(ValueError, match="small has no controls"):
        tla_control.control_report(NAME, SMALL, version=COMPARISON)
    with pytest.raises(ValueError, match="tla-v0"):
        tla_control.control_evaluations(
            state, training=trial_training(), preset=MEDIUM, version="tla-v0"
        )
