"""The standing cohort resolves verified checkpoint pins without reading R2."""

import re

import pytest

from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import cohort


def test_cohort_pins_are_ordered_outside_checkpoints() -> None:
    selected = cohort()
    for preset in (tla_trophy.MEDIUM, tla_trophy.LARGE):
        controls = selected.controls(preset)
        assert tuple(control.seed for control in controls) == preset.seeds
        for control in controls:
            assert [pin.updates for pin in control.checkpoints] == list(
                range(
                    preset.checkpoint_every, preset.updates + 1, preset.checkpoint_every
                )
            )
            times = [pin.training_seconds for pin in control.checkpoints]
            assert times[0] > 0 and all(a < b for a, b in zip(times, times[1:]))
            for pin in control.checkpoints:
                player = control.player(pin.updates)
                ref = player.checkpoint
                record = control.record(pin.updates)
                assert ref.address == ref.artifact.uri == f"{control.uri}/{record.file}"
                assert ref.artifact == record.artifact
                assert ref.address.startswith("r2://manabot/jobs/")
                assert re.fullmatch(r"[0-9a-f]{64}", pin.sha256)
                assert (
                    pin.size_bytes > 0
                    and ref.at["training_seconds"] == pin.training_seconds
                )
    assert selected.teacher == selected.large[0].player(2000)
    assert (selected.saturation_ceiling.attack, selected.saturation_ceiling.block) == (
        0.151,
        0.111,
    )
    with pytest.raises(ValueError, match="small has no controls"):
        selected.controls(tla_trophy.SMALL)
