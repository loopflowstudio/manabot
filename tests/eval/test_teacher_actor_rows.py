from pathlib import Path

from etude.eval.records import CheckpointPlayer, Code
from etude.experiment import state_of, stored_state
from etude.run import RunListing
from etude.storage import DirectoryStorage
from etude.train.read import read
import pytest

from experiments import tla_teacher_actor_rows as trial
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.fixtures.training_records import recording

EXPERIMENT = "tla_teacher_actor_rows"


def record_run(directory: Path, arm: str, seed: int, seconds: int) -> str:
    name = f"{arm}@{seed}"
    with recording(
        experiment=EXPERIMENT,
        run=name,
        job=arm,
        seed=seed,
        directory=directory,
        clocks=("updates",),
        strict=True,
    ) as run:
        milestones = range(4, 41, 4)
        for update in milestones:
            policy = run.out / f"{update:08d}-raw.safetensors"
            policy.write_text(f"{name} at {update}")
            run.checkpoint(policy, updates=update)
            run.log({trial.WALL_METRIC: update * seconds}, updates=update)
    return name


def test_trial_seats_timed_raw_checkpoints_on_same_held_out_deals(
    tmp_path: Path,
) -> None:
    runs = [
        record_run(tmp_path, "dense", 40901, 50),
        record_run(tmp_path, "actor", 40901, 30),
        record_run(tmp_path, "actor", 40902, 49),
        record_run(tmp_path, "dense", 40902, 50),
    ]
    stored = [read(tmp_path, EXPERIMENT, name) for name in runs]
    assert trial.eval_jobs(state_of(stored[:-1], EXPERIMENT, retained=())) == []
    listing = RunListing.read(DirectoryStorage(tmp_path))
    state = stored_state(listing, EXPERIMENT)
    assert all(
        run.stored is not None and not run.stored.metrics() for run in state.runs
    )
    (job,) = trial.eval_jobs(state)
    seatings = job.tournament.seatings
    assert len(seatings) == 8 * trial.DEALS

    for tag, expected in (
        ("equal-updates-40901", (40, 40)),
        ("equal-time-40901", (40, 24)),
        ("equal-updates-40902", (40, 40)),
        ("equal-time-40902", (40, 40)),
    ):
        selected = [s for s in seatings if tag in s.tags]
        deals = [trial.held_out_deal(i) for i in range(trial.DEALS)]
        assert [s.config for s in selected] == deals * 3
        for seating in selected:
            first, second = seating.players
            assert isinstance(first, CheckpointPlayer)
            if "head-to-head" in seating.name:
                assert isinstance(second, CheckpointPlayer)
                assert (
                    first.checkpoint.at["updates"],
                    second.checkpoint.at["updates"],
                ) == expected
            else:
                assert isinstance(second, Code)
                assert second.config["version"] == HEURISTIC_VERSION
                expected_update = (
                    expected[1] if "dense-heuristic" in seating.name else expected[0]
                )
                assert first.checkpoint.at["updates"] == expected_update
            assert seating.games == 1
            assert seating.seeds == "one"


def test_trial_rejects_nonmonotonic_wall_receipt(tmp_path: Path) -> None:
    name = record_run(tmp_path, "actor", 40901, 0)
    (run,) = state_of([read(tmp_path, EXPERIMENT, name)], EXPERIMENT, retained=()).runs
    with pytest.raises(ValueError, match="one timed raw checkpoint"):
        trial.checkpoint_times(run)
