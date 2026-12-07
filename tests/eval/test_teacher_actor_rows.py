from dataclasses import replace
from pathlib import Path

from etude.eval.records import checkpoint_player
from etude.experiment_state import stored_state
from etude.jobs import ExperimentState
from etude.run import RunListing
from etude.storage import DirectoryStorage
import pytest

from experiments import tla_teacher_actor_rows as trial
from manabot.eval.tla_control import trophy_heuristic
from manabot.sim.heuristic import HEURISTIC_VERSION
from tests.fixtures.training_records import recording

EXPERIMENT = "tla_teacher_actor_rows"


def record_run(directory: Path, arm: str, seed: int, seconds: int) -> None:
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
        for update in range(4, 41, 4):
            policy = run.out / f"{update:08d}-raw.safetensors"
            policy.write_text(f"{name} at {update}")
            run.checkpoint(policy, updates=update)
            run.log({trial.WALL_METRIC: 1 + update * seconds}, updates=update)


def discover(directory: Path) -> ExperimentState:
    return stored_state(RunListing.read(DirectoryStorage(directory)), EXPERIMENT)


def test_trial_seats_timed_raw_checkpoints_on_same_held_out_deals(
    tmp_path: Path,
) -> None:
    # At 40901 actor u40 falls halfway between dense u24 and u28.
    record_run(tmp_path, "dense", 40901, 40)
    record_run(tmp_path, "actor", 40901, 26)
    record_run(tmp_path, "actor", 40902, 49)
    record_run(tmp_path, "dense", 40902, 50)
    state = discover(tmp_path)
    assert trial.eval_jobs(replace(state, runs=state.runs[:-1])) == []
    assert all(
        run.stored is not None and not run.stored.metrics() for run in state.runs
    )
    (job,) = trial.eval_jobs(state)
    seatings = job.tournament.seatings
    assert len(seatings) == 8 * trial.DEALS

    assert all(s.games == 1 and s.seeds == "one" for s in seatings)

    deals = [trial.held_out_deal(i) for i in range(trial.DEALS)]
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    for seed, endpoint, dense_update in (
        (40901, "equal-updates", 40),
        (40901, "equal-time", 24),
        (40902, "equal-updates", 40),
        (40902, "equal-time", 40),
    ):
        (actor,) = state.run(f"actor@{seed}").checkpoints.at("updates", 40)
        (dense,) = state.run(f"dense@{seed}").checkpoints.at("updates", dense_update)
        candidate, control = checkpoint_player(actor.ref), checkpoint_player(dense.ref)
        for matchup, players in (
            ("head-to-head", (candidate, control)),
            ("actor-heuristic", (candidate, heuristic)),
            ("dense-heuristic", (control, heuristic)),
        ):
            matches = [
                (s.config, s.players)
                for s in seatings
                if f"{endpoint}-{seed}" in s.tags and f"-{matchup}-deal-" in s.name
            ]
            assert matches == [(deal, players) for deal in deals]


def test_trial_rejects_nonmonotonic_wall_receipt(tmp_path: Path) -> None:
    record_run(tmp_path, "actor", 40901, 0)
    (run,) = discover(tmp_path).runs
    with pytest.raises(ValueError, match="one timed raw checkpoint"):
        trial.checkpoint_times(run)
