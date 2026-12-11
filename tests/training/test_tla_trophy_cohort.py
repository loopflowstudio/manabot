"""Frozen comparison cohorts resolve verified checkpoint pins offline."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import re

from etude.eval.records import Benchmark, CheckpointPlayer, assemble
from etude.experiment import state_of
from etude.records import ArtifactRef
from etude.train.read import read_all
import pytest

from manabot.eval.tla_control import (
    ENDPOINT_DEALS,
    control_evaluations,
    equal_update_target,
)
from manabot.recipes import tla_trophy, tla_trophy_cohort
from manabot.recipes.tla_trophy_cohort import (
    COHORTS,
    HEURISTIC_ARCHIVE,
    LARGE,
    MEDIUM,
    SMALL,
    V2_MEDIUM_TOURNAMENTS,
    Cohort,
    ControlRun,
    cohort,
    heuristic_archive,
)
from tests.eval.tla_trial_fixture import control_on_grid
from tests.fixtures.training_records import recording

LEDGER = Path(tla_trophy_cohort.__file__).with_name("tla_trophy.md")


def assert_cohort_pins(cohorts: dict[str, Cohort]) -> None:
    for version, selected in cohorts.items():
        assert version == selected.version
        for preset in (MEDIUM, LARGE):
            controls = selected.controls(preset)
            assert controls
            assert len({control.seed for control in controls}) == len(controls)
            for control in controls:
                updates = [pin.updates for pin in control.checkpoints]
                assert updates == list(range(updates[0], updates[-1] + 1, updates[0]))
                assert equal_update_target(preset, control) is not None
                times = [pin.training_seconds for pin in control.checkpoints]
                assert times[0] > 0 and all(a < b for a, b in zip(times, times[1:]))
                for pin in control.checkpoints:
                    player = control.player(pin.updates)
                    ref = player.checkpoint
                    assert (
                        player.name
                        == f"{control.experiment}/{control.run}-u{pin.updates}"
                    )
                    assert (
                        ref.address == ref.artifact.uri == f"{control.uri}/{pin.file}"
                    )
                    assert ref.address.startswith("r2://manabot/jobs/")
                    assert ref.at == {}
                    assert re.fullmatch(r"[0-9a-f]{64}", pin.sha256)
                    assert ref.artifact.sha256 == pin.sha256
                    assert ref.artifact.size_bytes == pin.size_bytes > 0
        with pytest.raises(ValueError, match="small has no controls"):
            selected.controls(SMALL)
        assert cohort(version) == selected


def test_cohort_pins_are_ordered_outside_checkpoints() -> None:
    assert_cohort_pins(COHORTS)

    v1 = cohort("tla-v1")
    assert (v1.saturation_ceiling.attack, v1.saturation_ceiling.block) == (0.151, 0.111)
    v2 = cohort("tla-v2")
    for selected in (v1, v2):
        for preset, stop, cadence in ((MEDIUM, 400, 50), (LARGE, 2000, 100)):
            for control in selected.controls(preset):
                assert [pin.updates for pin in control.checkpoints] == list(
                    range(cadence, stop + 1, cadence)
                )
                assert equal_update_target(preset, control) == stop
    assert (v2.saturation_ceiling.attack, v2.saturation_ceiling.block) == (0.093, 0.046)
    assert v1.large[0] is v2.large[0]
    assert v2.large[0].heuristic_evaluations[0].version == "native-v3"


def ledger_rows(ledger: str, heading: str) -> dict[str, list[str]]:
    _, title, body = ledger.partition(f"\n## {heading}\n")
    assert title, heading
    rows: dict[str, list[str]] = {}
    for line in body.split("\n## ", 1)[0].splitlines():
        if line.startswith("| `"):
            version, *cells = (cell.strip() for cell in line.strip("|").split("|"))
            version = version.strip("`")
            assert version not in rows, version
            rows[version] = cells
    return rows


def control_label(run: ControlRun) -> str:
    evaluations = ", ".join(
        dict.fromkeys(
            f"`{item.version}` in `{item.precision}`"
            for item in run.heuristic_evaluations
        )
    )
    heuristic = evaluations or "no heuristic evaluation"
    return f"`{run.experiment}/{run.run}` (`{run.commit}`, {heuristic})"


def assert_ledger(ledger: str, cohorts: dict[str, Cohort]) -> None:
    recipes = ledger_rows(ledger, "Recipes")
    comparisons = ledger_rows(ledger, "Comparisons")
    assert tla_trophy.RECIPE_VERSION in recipes
    for comparison, *_ in recipes.values():
        assert comparison.strip("`") in cohorts
    assert comparisons.keys() == cohorts.keys()
    for version, selected in cohorts.items():
        medium, large, anchors, attack, block = comparisons[version]
        assert medium == ", ".join(map(control_label, selected.medium))
        assert large == ", ".join(map(control_label, selected.large))
        assert anchors == ", ".join(f"`{anchor.name}`" for anchor in selected.anchors)
        assert attack.endswith("%") and block.endswith("%")
        assert float(attack[:-1]) / 100 == pytest.approx(
            selected.saturation_ceiling.attack
        )
        assert float(block[:-1]) / 100 == pytest.approx(
            selected.saturation_ceiling.block
        )


def test_ledger_lists_recipe_versions_and_comparison_pins() -> None:
    assert all(
        run.heuristic_tournaments == V2_MEDIUM_TOURNAMENTS
        for run in cohort("tla-v2").medium
    )
    assert_ledger(LEDGER.read_text(), COHORTS)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("change_version", [False, True], ids=["precision", "version"])
def test_archive_rejects_conflicting_tournament_registration(
    reverse: bool, change_version: bool
) -> None:
    evaluation = HEURISTIC_ARCHIVE[V2_MEDIUM_TOURNAMENTS[0]]
    conflicting = (
        replace(evaluation, version="native-v3")
        if change_version
        else replace(evaluation, precision="float32")
    )
    entries = (conflicting, evaluation) if reverse else (evaluation, conflicting)
    with pytest.raises(
        ValueError,
        match=f"Conflicting heuristic scoring descriptions for {evaluation.experiment}/{evaluation.tournament}",
    ):
        heuristic_archive(*entries)


def test_three_control_seeds_schedule_without_a_recipe_promotion(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    retained = cohort("tla-v2")
    controls = tuple(
        replace(
            control_on_grid(retained.medium[0], MEDIUM),
            experiment="synthetic_controls",
            run=f"w384l8@{seed}",
            commit="0123456789ab",
            seed=seed,
            heuristic_tournaments=(),
        )
        for seed in (101, 102, 103)
    )
    new = replace(retained, version="tla-test", medium=controls)
    cohorts = {**COHORTS, new.version: new}
    monkeypatch.setattr(tla_trophy_cohort, "COHORTS", cohorts)
    ledger = LEDGER.read_text()
    retained_cells = ledger_rows(ledger, "Comparisons")[retained.version]
    before_guards, heading, guards = ledger.partition("\n## Guard status")
    new_row = (
        "| `tla-test` | "
        + ", ".join(map(control_label, controls))
        + " | "
        + " | ".join(retained_cells[1:])
        + " |"
    )
    assert tla_trophy.RECIPE_VERSION == "tla-v4"
    assert_ledger(f"{before_guards.rstrip()}\n{new_row}\n{heading}{guards}", cohorts)
    assert_cohort_pins(cohorts)

    experiment, job = "synthetic_trial", "candidate"
    config = tla_trophy.preset_config(MEDIUM)
    for seed in MEDIUM.seeds:
        run = f"{job}@{seed}"
        with recording(
            experiment=experiment,
            run=run,
            job=job,
            seed=seed,
            config=config,
            clocks=("updates", "training_seconds"),
            directory=tmp_path,
            strict=True,
        ) as training:
            training.checkpoint(
                ArtifactRef(
                    uri=f"r2://manabot/jobs/{experiment}/{run}/out/policies/u{MEDIUM.updates}.safetensors",
                    sha256="1" * 64,
                    size_bytes=1,
                ),
                {
                    "updates": MEDIUM.updates,
                    "training_seconds": controls[0].checkpoints[-1].training_seconds,
                },
            )

    state = state_of(read_all(tmp_path, experiment), experiment, retained=())
    assert {run.seed for run in state.runs} == set(MEDIUM.seeds)
    checkpoints = [
        checkpoint.key for run in state.runs for checkpoint in run.checkpoints
    ]
    assert len(checkpoints) == len(MEDIUM.seeds)
    training_job = tla_trophy.training_job(
        job,
        preset=MEDIUM,
        train=tla_trophy.train,
        config=config,
        smoke=tla_trophy.smoke_config(),
    )
    jobs = control_evaluations(
        state, training=training_job, preset=MEDIUM, version=new.version
    )
    for family in ("equal-updates", "equal-time"):
        tag = f"{new.version}-{MEDIUM.name}-{job}-{family}"
        scheduled: Counter[tuple[str, str]] = Counter()
        for evaluation in jobs:
            assert isinstance(evaluation.tournament, Benchmark)
            seating = evaluation.tournament.seatings[0]
            if tag not in seating.tags:
                continue
            opponent = seating.players[1]
            assert isinstance(opponent, CheckpointPlayer)
            tournament, gaps = assemble([evaluation.recorded()]).resolve(
                state.lines, experiment=experiment
            )
            assert not gaps
            scheduled.update(
                (opponent.name, call.checkpoint) for call in tournament.schedule()
            )
        assert scheduled == {
            (control.player(MEDIUM.updates).name, checkpoint): ENDPOINT_DEALS
            for control in controls
            for checkpoint in checkpoints
        }
