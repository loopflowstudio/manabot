"""Admit the paid allocation shapes and resolve the worker's actual pairings."""

from collections.abc import Sequence
from dataclasses import replace
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.controller.declarations import read_training_jobs
from etude.eval.records import Match
from etude.eval.result import Emit
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.records import ArtifactRef
import pytest

from experiments import tla_scene_allocation as study
from manabot.eval.batch_play import SpecFor
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import POOLS
from manabot.sim.matchup import DeckMatchup
from manabot.training.learning import DampedPolicyLearning, IterationSchedule

FDN_POOLS = "experiments/data/mtg540/pools-v1/corpus.json"


@pytest.mark.experiment_data(POOLS)
def test_paid_grid_resolves_standing_learning_and_safe_update_five() -> None:
    jobs = read_training_jobs(
        Path(study.__file__), given=("--training-hours", "11.75"), local=True
    )
    assert [(request.job.name, request.seed) for request in jobs] == [
        (arm, 40902) for arm in study.ARMS
    ]
    standing = tla_trophy.settings(tla_trophy.Config()).learning
    assert isinstance(standing, DampedPolicyLearning)
    assert standing.iteration_schedule == IterationSchedule(
        steps=4000, reference_steps=10_000
    )
    assert standing.ema == 0.999 and standing.minibatch_rows == 256
    dims = (
        (160, 5, 8, 2, 800),
        (160, 5, 8, 6, 800),
        (160, 5, 12, 4, 800),
        (256, 4, 8, 4, 1024),
        (384, 6, 8, 2, 1536),
        (384, 6, 8, 6, 1536),
    )
    for index, request in enumerate(jobs):
        job = request.job
        assert job.config is not None
        config = study.Config.model_validate_json(job.config)
        assert config.arm == job.name
        assert config.updates == 800 and config.checkpoint_every == 100
        assert job.max_hours == 11.75 and job.max_usd == Decimal("2.28")
        assert job.max_attempts == 1
        assert tuple(job.inputs) == (tla_trophy.corpus_input(),)
        assert config.arm in job.setup and "pytest" not in job.setup
        resolved = study.settings(config)
        assert (
            resolved.streams,
            resolved.transitions,
            resolved.workers,
            resolved.threads,
        ) == (256, 64, 1, 1)
        assert resolved.run_settings.combat_probe_every == 0
        assert resolved.learning == standing
        assert resolved.precision == "bf16" and resolved.checkpoint_weights == "raw"
        assert resolved.batch_closure == "complete-games"
        assert resolved.deck_source is not None
        assert (
            len(resolved.deck_source.decks) == 7859
            and resolved.deck_source.decklists == "closed"
        )
        assert resolved.game_errors is not None
        assert resolved.game_errors.threshold == 0.25
        if (scene := resolved.scene) is None:
            assert config.arm == study.CONTROL
            assert resolved.model == tla_trophy.stabilized_w384l8()
            assert (
                resolved.collection_rows,
                resolved.bootstrap_rows,
                resolved.learner_rows,
            ) == (None, 512, 512)
            assert resolved.game_errors.unreadable_threshold == 0
        else:
            assert not resolved.checkpoint_learner
            assert scene.encoder == "transformer" and not scene.card_frames
            assert (
                scene.width,
                scene.heads,
                scene.depth,
                scene.program_depth,
                resolved.model.attention_feedforward_dim,
            ) == dims[index]
            assert (
                resolved.collection_rows,
                resolved.bootstrap_rows,
                resolved.learner_rows,
            ) == (256, 256, 256)
            assert resolved.game_errors.unreadable_threshold == 0.01
    assert sum(request.job.max_usd for request in jobs) + study.SCORING_USD <= 20


@pytest.mark.parametrize(
    "arm", ("scene-w160l8-p6", "scene-w384l8-p6-m4", study.CONTROL)
)
def test_setup_gate_exercises_real_collection_and_learner(arm: str) -> None:
    study.verify_cuda_parity(arm, device="cpu")


def closed_cohort() -> ExperimentState:
    runs = []
    for arm in study.ARMS:
        name = f"{arm}@{study.SEED}"
        run = TrainingRunSummary.queued(name, study.STUDY, arm, study.SEED)
        control = arm == study.CONTROL
        records = Checkpoints(
            CheckpointRecord(
                run=name,
                experiment=study.STUDY,
                policy=PolicyKey(job=arm, seed=study.SEED),
                ordinal=i + 1,
                at={
                    "updates": update,
                    "training_seconds": update * (2 if control else 1),
                },
                artifact=ArtifactRef(
                    uri=f"r2://manabot/jobs/{study.STUDY}/{name}/{update}-raw.safetensors",
                    sha256=sha256(f"{name}/{update}".encode()).hexdigest(),
                    size_bytes=1,
                ),
            )
            for i, update in enumerate(
                (0, 200, 400, 600) if control else (0, 200, 400, 600, 800)
            )
        )
        runs.append(
            replace(
                run, state="stopped" if control else "finished", checkpoints=records
            )
        )
    return ExperimentState(study.STUDY, runs=tuple(runs))


@pytest.mark.experiment_data(POOLS, FDN_POOLS)
def test_scoring_keeps_capped_milestones_and_pins_fdn_separately(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    state = closed_cohort()
    path = tmp_path / "scoring.json"
    monkeypatch.setattr(study, "SCORING_SELECTION", path)
    running = replace(
        state, runs=(*state.runs[:-1], replace(state.runs[-1], state="running"))
    )
    assert not study.eval_jobs(running)
    control = state.runs[-1]
    last = control.checkpoints[-1]
    ema = last.model_copy(
        update={
            "ordinal": last.ordinal + 1,
            "at": {"updates": 800, "training_seconds": 1600},
            "artifact": last.artifact.model_copy(
                update={"uri": last.artifact.uri.replace("-raw", "-ema")}
            ),
        }
    )
    state = replace(
        state,
        runs=(
            *state.runs[:-1],
            replace(control, checkpoints=Checkpoints((*control.checkpoints, ema))),
        ),
    )
    lines = study.trained_checkpoints(state)
    assert all(0 not in line for line in lines.values())
    assert 800 not in lines[study.CONTROL]
    timed = study.equal_time(lines)
    assert timed[study.CONTROL].at["updates"] == 400
    assert {record.at["updates"] for record in study.equal_update(lines).values()} == {
        600
    }
    empty = {**lines, study.CONTROL: {}}
    assert study.CONTROL not in study.equal_time(empty)
    assert not study.equal_update(empty)
    (primary,) = study.eval_jobs(state)
    assert primary.name.endswith("-equal-time")
    assert len(primary.tournament.seatings) == 28 * 64
    assert primary.max_usd == Decimal("4.00") and primary.max_hours == 3.5
    for stage, count in (("equal-update", 28 * 64), ("trajectory-native", 27 * 32)):
        path.write_text(json.dumps({"stage": stage, "max_hours": 1, "max_usd": "0.75"}))
        (job,) = study.eval_jobs(state)
        assert job.name.endswith("-" + stage)
        assert job.max_usd == Decimal("0.75") and job.max_hours == 1
        assert job.tournament.environment == primary.tournament.environment
        assert len(job.tournament.seatings) == count
    path.write_text(
        json.dumps(
            {
                "stage": "fdn-top",
                "rationale": "Pin the two Scene finalists and the standing control",
                "checkpoints": {
                    arm: timed[arm].artifact.sha256
                    for arm in (*tuple(study.SCENES)[:2], study.CONTROL)
                },
            }
        )
    )
    (fdn,) = study.eval_jobs(state)
    assert fdn.name.endswith("-fdn-top")
    assert len(fdn.tournament.seatings) == 6 * 64
    assert fdn.tournament.environment != primary.tournament.environment
    path.write_text('{"stage":"equal-time"}')
    (reopened,) = study.eval_jobs(state)
    assert reopened.tournament == primary.tournament

    def inspect_pairing(
        matches: Sequence[Match[study.Deal]],
        emit: Emit[study.Deal],
        pairing_for: SpecFor[study.Deal],
        *,
        device: str,
        replay_workers: int,
    ) -> None:
        (match,) = matches
        pairing = pairing_for(match)
        assert device == "cuda" and replay_workers == 2
        assert pairing.game_seconds == 300 and pairing.precision == "bf16"
        assert pairing.leg_numbers == (0, 1, 2, 3)
        assert isinstance(pairing.matchup, DeckMatchup)
        assert (
            pairing.arena == expected_arena
            and pairing.matchup.population_sha256 == expected_source
        )

    monkeypatch.setattr(study, "play_deals", inspect_pairing)
    for job, expected_arena in ((primary, study.TLA_ARENA), (fdn, study.FDN_ARENA)):
        assert job.play_batch is not None and not job.environment
        expected_source = job.inputs[0].sha256
        job.play_batch(tuple(job.tournament.seatings[0].matches()), lambda _: None)
