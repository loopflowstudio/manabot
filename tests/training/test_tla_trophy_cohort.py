"""The standing cohort resolves verified checkpoint pins offline."""

from dataclasses import replace
from pathlib import Path
import re

import pytest

from manabot.recipes import tla_trophy_cohort
from manabot.recipes.tla_trophy_cohort import (
    COHORTS,
    LARGE,
    MEDIUM,
    RECIPE_VERSION,
    SMALL,
    cohort,
)


def test_cohort_pins_are_ordered_outside_checkpoints() -> None:
    for version, selected in COHORTS.items():
        assert version == selected.version
        for preset in (MEDIUM, LARGE):
            controls = selected.controls(preset)
            assert tuple(control.seed for control in controls) == preset.seeds
            for control in controls:
                assert [pin.updates for pin in control.checkpoints] == list(
                    range(
                        preset.checkpoint_every,
                        preset.updates + 1,
                        preset.checkpoint_every,
                    )
                )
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

    assert RECIPE_VERSION == "tla-v3"
    v1 = cohort("tla-v1")
    assert (v1.saturation_ceiling.attack, v1.saturation_ceiling.block) == (0.151, 0.111)
    assert v1.heuristic_version == "native-v3"
    v2 = cohort("tla-v2")
    assert (v2.saturation_ceiling.attack, v2.saturation_ceiling.block) == (0.093, 0.046)
    assert v2.heuristic_version == "native-v4"
    assert cohort() == replace(v2, version="tla-v3")


def test_ledger_names_a_comparison_and_its_control_runs_for_each_recipe() -> None:
    ledger = Path(tla_trophy_cohort.__file__).with_name("tla_trophy.md").read_text()
    rows = {
        cells[1].strip().strip("`"): cells
        for row in ledger.splitlines()
        if row.startswith("| `tla-v")
        for cells in (row.split("|"),)
    }
    assert RECIPE_VERSION in rows
    for cells in rows.values():
        comparison, control_runs = cells[7].strip().strip("`"), cells[8]
        assert comparison in COHORTS
        selected = cohort(comparison)
        assert set(re.findall(r"`([^`\s]+/[^`\s]+)`", control_runs)) == {
            f"{run.experiment}/{run.run}" for run in (*selected.medium, *selected.large)
        }
