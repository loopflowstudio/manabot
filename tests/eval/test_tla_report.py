"""Etude report panels place the trial and its archived comparison evidence."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
)
from etude.eval.tournament import evaluating, stored_runs
from etude.experiment_state import stored_state
from etude.jobs import (
    EvalJob,
    ExperimentState,
)
from etude.page import Page, build_page
from etude.reconciler.declarations import declare_experiment
from etude.reconciler.experiment import ExperimentFile
from etude.report import Include, Matches
from etude.run import RunListing
from etude.storage import DirectoryStorage
import pytest

from experiments import tla_trial_template
from manabot.eval import tla_control
from manabot.recipes import tla_trophy_cohort
from manabot.recipes.tla_trophy_cohort import (
    LARGE,
    MEDIUM,
    V2_MEDIUM_TOURNAMENTS,
    HeuristicEvaluation,
    HeuristicTournament,
    Preset,
    cohort,
    heuristic_archive,
)
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.eval.tla_trial_fixture import (
    COMPARISON,
    EXPERIMENT,
    LARGE_NAME,
    MEDIUM_400,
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


def test_report_selects_family_tags_and_only_compatible_heuristic_overlays() -> None:
    # tla-v1 controls were scored against native-v3, so their heuristic curve is omitted.
    v1_prefix = f"tla-v1-medium-{NAME}"
    v1_report = tla_control.control_report(NAME, MEDIUM, version="tla-v1")
    assert v1_report.include == (
        Include(experiment="tla_learning_utilization", jobs=("control",)),
    )
    for control in cohort("tla-v1").medium:
        assert f"{control.experiment}/{control.run}" in v1_report.evals[0].title
    assert [panel.matches for panel in v1_report.evals] == [
        (Matches(tag=f"{v1_prefix}-heuristic"),),
        tuple(
            Matches(seating=f"{v1_prefix}-equal-updates-deal-{i}")
            for i in range(1, 161)
        ),
        tuple(
            Matches(seating=f"{v1_prefix}-equal-time-deal-{i}") for i in range(1, 161)
        ),
        Matches(tag=f"{v1_prefix}-anchors"),
    ]

    # The retained tla-v2 controls were scored against HEURISTIC_VERSION (native-v4),
    # so their heuristic tournaments overlay directly.
    report = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    assert report.include == (
        Include(
            experiment="tla_aligned_bf16",
            jobs=("screen-ep2",),
            tournaments=(
                "tla-bf16-held-out-32-screen-ep2",
                "tla-bf16-held-out-extra-128-screen-ep2-u400",
            ),
        ),
    )
    assert (
        Matches(tournament="tla-bf16-held-out-32-screen-ep2") in report.evals[0].matches
    )
    assert [panel.matches for panel in report.evals[1:]] == [
        tuple(
            Matches(seating=f"{PREFIX}-equal-updates-deal-{i}") for i in range(1, 161)
        ),
        tuple(Matches(seating=f"{PREFIX}-equal-time-deal-{i}") for i in range(1, 161)),
        Matches(tag=f"{PREFIX}-anchors"),
    ]

    large = tla_control.control_report(NAME, LARGE, version=COMPARISON)
    assert large.include == (
        Include(experiment="tla_trophies_colab_500k_v2", jobs=("w160l8",)),
    )
    assert large.evals[0].matches == (
        Matches(tag=f"{COMPARISON}-large-{NAME}-heuristic"),
    )
    assert "tla_trophies_colab_500k_v2/w160l8@40902" in large.evals[0].title


def register_heuristic_tournaments(
    monkeypatch: pytest.MonkeyPatch, *evaluations: HeuristicEvaluation
) -> tuple[HeuristicTournament, ...]:
    archive = heuristic_archive(
        *tla_trophy_cohort.HEURISTIC_ARCHIVE.values(), *evaluations
    )
    monkeypatch.setattr(tla_trophy_cohort, "HEURISTIC_ARCHIVE", archive)
    return tuple(evaluation.key for evaluation in evaluations)


def test_reports_share_archive_scoring_across_comparisons(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = cohort(COMPARISON)
    future = replace(selected, version="tla-next", medium=selected.medium[1:])
    monkeypatch.setitem(tla_trophy_cohort.COHORTS, future.version, future)

    retained = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    next_report = tla_control.control_report(NAME, MEDIUM, version=future.version)
    assert retained.include == next_report.include
    assert retained.evals[0].title == next_report.evals[0].title
    assert "(float32 candidate, bf16 archive)" in next_report.evals[0].title


def test_report_keeps_distinct_archive_scoring_precisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    tournaments = register_heuristic_tournaments(
        monkeypatch,
        HeuristicEvaluation(
            second.experiment,
            "float32-held-out",
            HEURISTIC_VERSION,
            "float32",
            job="screen-ep2",
        ),
    )
    second = replace(
        second, heuristic_tournaments=(*V2_MEDIUM_TOURNAMENTS, *tournaments)
    )
    monkeypatch.setitem(
        tla_trophy_cohort.COHORTS, COMPARISON, replace(selected, medium=(first, second))
    )

    report = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    assert report.include[0].tournaments == tuple(
        sorted(evaluation.tournament for evaluation in second.heuristic_evaluations)
    )
    assert "(float32 candidate, bf16/float32 archive)" in report.evals[0].title


def test_mixed_heuristics_keep_both_controls_in_head_to_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retained = cohort(COMPARISON)
    older = cohort("tla-v1").medium[1]
    first = retained.medium[0]
    tournaments = register_heuristic_tournaments(
        monkeypatch,
        HeuristicEvaluation(
            first.experiment, "older-screen", "native-v3", "float32", job="older"
        ),
    )
    current = replace(
        first,
        heuristic_tournaments=(*tournaments, *first.heuristic_tournaments),
    )
    mixed = replace(retained, medium=(current, older))
    monkeypatch.setattr(tla_control, "cohort", lambda version: mixed)

    report = tla_control.control_report(NAME, MEDIUM, version=COMPARISON)
    tournaments = tuple(sorted(e.tournament for e in first.heuristic_evaluations))
    assert report.include == (
        Include(
            experiment=current.experiment, jobs=("screen-ep2",), tournaments=tournaments
        ),
        Include(experiment=older.experiment, jobs=("control",)),
    )
    heuristic = report.evals[0]
    assert heuristic.matches == (
        Matches(tag=f"{PREFIX}-heuristic"),
        *(Matches(tournament=tournament) for tournament in tournaments),
    )
    assert (
        f"no {HEURISTIC_VERSION} evaluation for {older.experiment}/{older.run}"
        in heuristic.title
    )
    assert current.run not in heuristic.title

    state = trial_state(candidate(current))
    jobs = tla_control.control_evaluations(
        state, training=trial_training(), preset=MEDIUM, version=COMPARISON
    )
    run_by_pin = {
        run.player(pin.updates).key: run.run
        for run in mixed.medium
        for pin in run.checkpoints
    }
    for family in ("equal-updates", "equal-time"):
        assert {
            run_by_pin[called.match.players[1].key]
            for job in family_jobs(jobs, family)
            for called in schedule(job, state)
        } == {current.run, older.run}


def test_report_selects_heuristic_tournaments_by_preset_in_one_experiment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    incumbent = cohort(COMPARISON)
    experiment = "tla-v2-rc"
    register_heuristic_tournaments(
        monkeypatch,
        *(
            HeuristicEvaluation(experiment, name, HEURISTIC_VERSION, "float32", job=job)
            for name, job in (
                ("medium-shared", "medium"),
                ("medium-40901", "medium"),
                ("medium-40902", "medium"),
                ("large-shared", "large"),
            )
        ),
    )
    medium = tuple(
        replace(
            run,
            experiment=experiment,
            run=f"medium@{run.seed}",
            heuristic_tournaments=(
                (experiment, "medium-shared"),
                (experiment, f"medium-{run.seed}"),
            ),
        )
        for run in incumbent.medium
    )
    large = replace(
        incumbent.large[0],
        experiment=experiment,
        run="large@40902",
        heuristic_tournaments=((experiment, "large-shared"),),
    )
    promoted = replace(
        incumbent,
        medium=medium,
        large=(large, replace(large, seed=40901, run="large@40901")),
    )
    monkeypatch.setattr(tla_control, "cohort", lambda version: promoted)

    for preset, tournaments in (
        (MEDIUM, ("medium-40901", "medium-40902", "medium-shared")),
        (LARGE, ("large-shared",)),
    ):
        report = tla_control.control_report(NAME, preset, version=COMPARISON)
        assert report.include == (
            Include(
                experiment=experiment, jobs=(preset.name,), tournaments=tournaments
            ),
        )
        assert report.evals[0].matches[1:] == tuple(
            Matches(tournament=tournament) for tournament in tournaments
        )
        assert report.evals[0].title == (
            "Score against the heuristic (progress history) "
            "(source-tournament context, all scored seeds)"
        )
        assert "only under matching training conditions" in report.evals[2].title


def store_results(
    directory: Path, state: ExperimentState, jobs: list[EvalJob]
) -> Counter[tuple[str, int, str]]:
    coverage: Counter[tuple[str, int, str]] = Counter()
    stored: set[tuple[str, str]] = set()
    for job in jobs:
        assert isinstance(job.tournament, Benchmark)
        checkpoints = {c.key: c for c in job.checkpoints}
        scheduled = schedule(job, state)
        assert len(scheduled) == len(job.checkpoints) * len(job.tournament.seatings)
        matches = []
        for called in scheduled:
            match = called.match
            learner = match.players[0]
            assert isinstance(learner, CheckpointPlayer)
            checkpoint = checkpoints[learner.checkpoint.key]
            # The page credits every schedule that can read this result.
            coverage[checkpoint.run, checkpoint.ordinal, job.name] += 1
            key = (job.tournament.environment.identity, match.key)
            if key not in stored:
                stored.add(key)
                matches.append(match)
        if not matches:
            continue
        with evaluating(
            job.tournament,
            experiment=state.experiment,
            checkpoints=tuple(c.ref for c in job.checkpoints),
            lines=state.lines,
            matches=matches,
            directory=directory,
            run=job.name,
        ) as active:
            for match in active.matches:
                opponent = match.players[1]
                value = 0.6 if "@40902-" in opponent.name else 0.8
                active.store(
                    match,
                    {
                        "plays": [
                            {"seat": 0, "score": value},
                            {"seat": 1, "score": 1 - value},
                        ]
                    },
                )
    return coverage


def heuristic_scores(page: Page) -> dict[tuple[str | None, float], float]:
    selection = page.panel_selections[0].selection
    assert selection is not None
    (heuristic,) = (
        i for i, player in enumerate(page.players) if player.name == "heuristic"
    )
    return {
        (
            page.players[cell.subject].line,
            page.players[cell.subject].at["updates"],
        ): cell.value
        for cell in page.cells
        if cell.selection == selection
        and cell.opponent == heuristic
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    }


def trial_page(
    directory: Path,
    coverage: Counter[tuple[str, int, str]],
) -> Page:
    listing = RunListing.read(DirectoryStorage(directory))
    definition = ExperimentFile(
        name=EXPERIMENT,
        eval=tla_trial_template.eval_jobs,
        file=Path(tla_trial_template.__file__),
        report=tla_trial_template.report,
    )
    declaration = declare_experiment(definition, stored_state(listing, EXPERIMENT))
    page = build_page(EXPERIMENT, declaration, listing)
    selected = cohort(tla_trial_template.COMPARISON)
    external_overlays = {
        f"A Curve panel names tournament {evaluation.tournament!r}, which no tournament declares."
        for run in selected.controls(tla_trial_template.PRESET)
        for evaluation in run.heuristic_evaluations
        if evaluation.version == HEURISTIC_VERSION
    }
    assert set(page.notes) <= external_overlays
    run_names = {run.key: run.name for run in page.training.runs}
    assert {
        (run_names[entry.run], entry.ordinal, entry.tournament): entry.played
        for entry in page.coverage
    } == coverage
    assert all(not entry.unplayed and not entry.failed for entry in page.coverage)

    return page


def test_medium_report_keeps_played_comparisons_when_fresh_large_starts(
    trial_records: Path,
) -> None:
    selected = cohort(tla_trial_template.COMPARISON)
    first, second = selected.medium
    for control, speed in ((first, 1.0), (second, 1.5)):
        run = candidate(control, speed=speed, preset=MEDIUM)
        record_candidate(trial_records, run, MEDIUM, (100, 200, 300, 400, 800))
    before = recorded_state(trial_records)
    jobs = tla_trial_template.eval_jobs(before)
    coverage = store_results(trial_records, before, jobs)

    large = candidate(selected.large[0], end=200, job=LARGE_NAME)
    record_candidate(trial_records, large, LARGE, (100, 200))
    after = recorded_state(trial_records)
    assert tla_trial_template.eval_jobs(after) == jobs
    large_jobs = tla_control.control_evaluations(
        after,
        training=trial_training(LARGE, name=LARGE_NAME),
        preset=LARGE,
        version=selected.version,
    )
    assert {c.run for job in large_jobs for c in job.checkpoints} == {large.name}
    trial_page(trial_records, coverage)


@pytest.mark.parametrize("select_other_source", [False, True])
def test_heuristic_context_draws_extra_seed_and_names_colliding_source(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch, select_other_source: bool
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    tournament = first.heuristic_evaluations[0].tournament
    source_job = first.run.split("@", 1)[0]
    other_experiment = "other-screen"
    other_seed = 40904

    def store_context(experiment: str, seeds: tuple[int, ...]) -> None:
        for seed in seeds:
            run = candidate(first, seed=seed, job=source_job, experiment=experiment)
            record_candidate(trial_records, run, MEDIUM, (100,))
        state = recorded_state(trial_records, experiment)
        jobs = tla_control.control_evaluations(
            state,
            training=trial_training(name=source_job, seeds=seeds),
            preset=MEDIUM,
            version=COMPARISON,
        )
        (job,) = family_jobs(
            jobs, "heuristic", prefix=f"{COMPARISON}-medium-{source_job}"
        )
        assert isinstance(job.tournament, Benchmark)
        job = job.model_copy(
            update={
                "name": tournament,
                "tournament": job.tournament.model_copy(update={"name": tournament}),
            }
        )
        store_results(trial_records, state, [job])

    store_context(first.experiment, (first.seed, second.seed, 40903))
    store_context(other_experiment, (other_seed,))
    controls = selected.medium
    if select_other_source:
        other = replace(
            second,
            experiment=other_experiment,
            run=f"{source_job}@{other_seed}",
            seed=other_seed,
            heuristic_tournaments=register_heuristic_tournaments(
                monkeypatch,
                HeuristicEvaluation(
                    other_experiment,
                    tournament,
                    HEURISTIC_VERSION,
                    "tf32",
                    job=source_job,
                ),
            ),
        )
        controls = (first, other)
        selected = replace(selected, medium=controls)
        monkeypatch.setitem(tla_trophy_cohort.COHORTS, COMPARISON, selected)
    record_candidate(
        trial_records, candidate(first, preset=MEDIUM), MEDIUM, (100, 200, 400, 800)
    )
    state = recorded_state(trial_records)
    jobs = tla_trial_template.eval_jobs(state)
    for family in ("equal-updates", "equal-time"):
        assert {
            called.match.players[1].key
            for job in family_jobs(jobs, family)
            for called in schedule(job, state)
        } == {run.player(update).key for run in controls for update in (200, 400)}
    page = trial_page(trial_records, store_results(trial_records, state, jobs))

    title = page.report.evals[0].title
    assert "source-tournament context, all scored seeds" in title
    assert "(float32 candidate, bf16 archive)" in title
    assert "tf32" not in title
    assert (
        f"duplicate tournament names omit {other_experiment}/{tournament}" in title
    ) == (select_other_source)
    if select_other_source:
        assert page.report.include[1] == Include(
            experiment=other_experiment, jobs=(source_job,)
        )
    assert heuristic_scores(page) == pytest.approx(
        {
            (f"{NAME}@{first.seed}", 100): 0.8,
            (f"{NAME}@{first.seed}", 200): 0.8,
            (f"{NAME}@{first.seed}", 400): 0.8,
            (f"{NAME}@{first.seed}", 800): 0.8,
            (first.run, 100): 0.8,
            (second.run, 100): 0.8,
            (f"{source_job}@40903", 100): 0.8,
        }
    )


def test_archive_only_source_includes_its_scored_job(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    selected = cohort(COMPARISON)
    first, second = selected.medium
    archive_experiment = "old-screen"
    archive_job = "scored"
    tournament = "held-out-round"
    scored = candidate(first, job=archive_job, experiment=archive_experiment)
    unrelated = candidate(first, job="unrelated", experiment=archive_experiment)
    with monkeypatch.context() as launch:
        for run in (scored, unrelated):
            launch.setenv("ETUDE_JOB_NAME", run.launch)
            record_candidate(trial_records, run, MEDIUM, (100,))
    archive_state = recorded_state(trial_records, archive_experiment)
    (job,) = family_jobs(
        tla_control.control_evaluations(
            archive_state,
            training=trial_training(name=archive_job),
            preset=MEDIUM,
            version=COMPARISON,
        ),
        "heuristic",
        prefix=f"{COMPARISON}-medium-{archive_job}",
    )
    assert isinstance(job.tournament, Benchmark)
    archived = job.model_copy(
        update={
            "name": tournament,
            "tournament": job.tournament.model_copy(update={"name": tournament}),
        }
    )
    coverage = store_results(trial_records, archive_state, [archived])
    first = replace(
        first,
        heuristic_tournaments=register_heuristic_tournaments(
            monkeypatch,
            HeuristicEvaluation(
                archive_experiment,
                tournament,
                HEURISTIC_VERSION,
                "float32",
                job=archive_job,
            ),
        ),
    )
    monkeypatch.setitem(
        tla_trophy_cohort.COHORTS, COMPARISON, replace(selected, medium=(first, second))
    )
    trial = candidate(first, preset=MEDIUM)
    record_candidate(trial_records, trial, MEDIUM, (100, 400, 800))
    state = recorded_state(trial_records)
    coverage.update(
        store_results(trial_records, state, tla_trial_template.eval_jobs(state))
    )
    page = trial_page(trial_records, coverage)

    assert {run.name for run in page.training.runs} == {trial.name, scored.name}
    assert (
        Include(
            experiment=archive_experiment,
            jobs=(archive_job,),
            tournaments=(tournament,),
        )
        in page.report.include
    )
    assert heuristic_scores(page) == pytest.approx(
        {
            (trial.line, 100): 0.8,
            (trial.line, 400): 0.8,
            (trial.line, 800): 0.8,
            (scored.line, 100): 0.8,
        }
    )


def test_candidate_heuristic_tournaments_name_colliding_control_archive(
    trial_records: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    preset = MEDIUM_400
    monkeypatch.setattr(tla_trial_template, "PRESET", preset)
    selected = cohort(COMPARISON)
    first, second = selected.medium
    source_job = first.run.split("@", 1)[0]
    archived_run = candidate(first, job=source_job, experiment=first.experiment)
    record_candidate(trial_records, archived_run, preset, (100, 400))
    archived = recorded_state(trial_records, first.experiment)
    archived_jobs = family_jobs(
        tla_control.control_evaluations(
            archived,
            training=trial_training(preset, name=source_job),
            preset=preset,
            version=COMPARISON,
        ),
        "heuristic",
        prefix=f"{COMPARISON}-medium-{source_job}",
    )
    names = tuple(job.name.replace(source_job, NAME) for job in archived_jobs)
    assert names == (f"{PREFIX}-heuristic", f"{PREFIX}-heuristic-endpoint")
    for job, name in zip(archived_jobs, names, strict=True):
        assert isinstance(job.tournament, Benchmark)
        store_results(
            trial_records,
            archived,
            [
                job.model_copy(
                    update={
                        "name": name,
                        "tournament": job.tournament.model_copy(update={"name": name}),
                    }
                )
            ],
        )
    first = replace(
        first,
        heuristic_tournaments=register_heuristic_tournaments(
            monkeypatch,
            *(
                HeuristicEvaluation(
                    first.experiment, name, HEURISTIC_VERSION, "bf16", job=source_job
                )
                for name in names
            ),
        ),
    )
    second = replace(second, heuristic_tournaments=())
    monkeypatch.setitem(
        tla_trophy_cohort.COHORTS, COMPARISON, replace(selected, medium=(first, second))
    )

    run = candidate(first)
    record_candidate(trial_records, run, preset, (100, 400))
    state = recorded_state(trial_records)
    jobs = tla_trial_template.eval_jobs(state)
    for family in ("equal-updates", "equal-time"):
        assert {
            called.match.players[1].key
            for job in family_jobs(jobs, family)
            for called in schedule(job, state)
        } == {
            control.player(update).key
            for control in (first, second)
            for update in (100, 400)
        }
    page = trial_page(trial_records, store_results(trial_records, state, jobs))

    assert all(not included.tournaments for included in page.report.include)
    title = page.report.evals[0].title
    assert "source-tournament context" not in title
    assert " candidate, " not in title
    for name in names:
        assert f"{first.experiment}/{name}" in title
    selection = page.panel_selections[0].selection
    assert selection is not None
    assert {
        (page.players[cell.subject].line, page.players[cell.subject].at["updates"])
        for cell in page.cells
        if cell.selection == selection
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == {(run.name, 100), (run.name, 400)}


@pytest.mark.parametrize("preset", [MEDIUM, LARGE], ids=["medium", "large"])
@pytest.mark.parametrize("comparison", ["tla-v1", "tla-v2", "full-grid"])
def test_page_pools_paired_controls_and_places_only_candidates(
    trial_records: Path,
    monkeypatch: pytest.MonkeyPatch,
    preset: Preset,
    comparison: str,
) -> None:
    directory = trial_records
    monkeypatch.setattr(tla_trial_template, "PRESET", preset)
    monkeypatch.setattr(tla_trial_template, "COMPARISON", comparison)

    selected = trial_cohort(comparison, preset, monkeypatch)
    controls = selected.controls(preset)
    first_update = 2 * preset.checkpoint_every
    target = controls[0].checkpoints[-1].updates
    # A twice-as-fast second seed can reach u800 within a frozen u400 control's time.
    fast_seed = controls[1].seed if len(controls) > 1 else None
    for control in controls:
        speed = 2.0 if control.seed == fast_seed else 1.0
        run = candidate(control, preset=preset, speed=speed)
        record_candidate(
            directory,
            run,
            preset,
            (first_update, 2 * first_update, target, preset.updates),
        )

    state = recorded_state(directory)
    runs = state.runs
    jobs = tla_trial_template.eval_jobs(state)
    assert jobs
    checkpoints = {c.key: c for run in runs for c in run.checkpoints}
    expected_coverage = store_results(directory, state, jobs)
    if preset == LARGE:
        stored = stored_runs(EXPERIMENT, directory=directory).tournaments
        assert any("-equal-time-" in name for name in stored)
        assert not any("-equal-updates-" in name for name in stored)

    page = trial_page(directory, expected_coverage)
    assert [panel.title for panel in page.report.evals[1:]] == [
        "Score at equal updates (progress history)",
        "Score at equal active training time "
        "(progress history, only under matching training conditions)",
        "Score against the anchors (progress history)",
    ]
    assert page.report.evals[0].title.startswith(
        "Score against the heuristic (progress history)"
    )
    # The compiler offers each tournament and its family tag, the fixed
    # deal names, and a handful of panel unions and global choices.
    assert len(page.selections) <= 2 * len(jobs) + 2 * tla_control.ENDPOINT_DEALS + 5
    run_names = {run.key: run.name for run in page.training.runs}
    assert {
        (run_names[player.run], player.ordinal) for player in page.players if player.placed
    } == {(checkpoint.run, checkpoint.ordinal) for checkpoint in checkpoints.values()}
    for panel_index in (1, 2):
        selection = page.panel_selections[panel_index].selection
        assert selection is not None and page.drawn[selection].seated
        points = {
            (point.line, point.at["updates"]): point.value
            for point in page.points
            if point.selection == selection and point.commit is None and not point.split
        }
        expected = {
            (run.line, checkpoint.at["updates"]): 0.7 if preset == MEDIUM else 0.6
            for run in runs
            for checkpoint in run.checkpoints
            if checkpoint.at["updates"] <= target
            or (panel_index == 2 and run.seed == fast_seed)
        }
        assert points == pytest.approx(expected)

    anchor_selection = page.panel_selections[3].selection
    assert anchor_selection is not None and not page.drawn[anchor_selection].seated
    anchor = next(
        index
        for index, player in enumerate(page.players)
        if player.name == selected.anchors[0].name
    )
    assert not page.players[anchor].placed
    assert {
        (
            page.players[cell.subject].line,
            page.players[cell.subject].at["updates"],
        ): cell.value
        for cell in page.cells
        if cell.selection == anchor_selection
        and cell.opponent == anchor
        and cell.commit is None
        and not cell.split
        and not cell.fixed
    } == pytest.approx({(run.line, preset.updates): 0.6 for run in runs})
