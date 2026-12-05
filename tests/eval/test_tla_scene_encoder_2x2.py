"""Check that the Scene comparison controls its recipe and evaluation pools."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

from etude.checkpoints import CheckpointRecord, PolicyKey
from etude.controller.declarations import read_training_jobs
from etude.eval.records import CheckpointPlayer, Code, checkpoint_player
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.records import ArtifactRef
import pytest

from experiments import (
    tla_scene_encoder_2x2 as study,
    tla_scene_object_stats as historical,
)
from manabot.env.observation import ObservationSpace
from manabot.eval.pairing import admit_pairing
from manabot.eval.tla_trophy_deals import ARENA, trophy_pairings
from manabot.infra.config import ObservationConfig
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import POOLS
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from tests.eval.test_vector_eval import _fixture_checkpoint


@pytest.mark.experiment_data(POOLS)
def test_training_grid_requires_reviewed_blackwell_smokes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tla_trophy.ROOT / "experiments/tla_scene_encoder_2x2.py"
    experiment = path.stem
    smoke_names = {"gru-frames-smoke", "tf-frames-smoke"}
    empty = ExperimentState(experiment)
    fresh = read_training_jobs(path, state=empty)
    assert {request.job.name for request in fresh} == smoke_names
    assert len(fresh) == 2

    seed = study.SEEDS[0]
    digests = ("a" * 64, "b" * 64)
    runs = []
    for name, sha256 in zip(sorted(smoke_names), digests, strict=True):
        run = TrainingRunSummary.queued(f"{name}@{seed}", experiment, name, seed)
        checkpoint = CheckpointRecord(
            run=run.name,
            experiment=experiment,
            policy=PolicyKey(job=name, seed=seed),
            ordinal=1,
            at={"updates": study.SMOKE_UPDATES, "training_seconds": 123},
            artifact=ArtifactRef(
                uri=f"r2://manabot/jobs/{experiment}/{run.name}/raw.safetensors",
                sha256=sha256,
                size_bytes=1,
            ),
        )
        runs.append(
            replace(run, state="finished", checkpoints=Checkpoints([checkpoint]))
        )

    qualified = replace(empty, runs=tuple(runs))
    monkeypatch.setattr(study, "GRID_SMOKE_CHECKPOINTS", None)
    assert {job.name for job in study.training_jobs(qualified)} == smoke_names
    monkeypatch.setattr(study, "GRID_SMOKE_CHECKPOINTS", digests)
    failed = replace(qualified, runs=(runs[0], replace(runs[1], state="failed")))
    assert {job.name for job in study.training_jobs(failed)} == smoke_names
    incomplete = replace(
        qualified,
        runs=(
            runs[0],
            replace(
                runs[1],
                checkpoints=Checkpoints(
                    [runs[1].checkpoints[0].model_copy(update={"at": {"updates": 9}})]
                ),
            ),
        ),
    )
    assert {job.name for job in study.training_jobs(incomplete)} == smoke_names
    # A recheck can coexist with a previous receipt for the same job and seed.
    earlier = replace(
        runs[0],
        name=f"gru-frames-smoke-earlier@{seed}",
        checkpoints=Checkpoints(
            [
                runs[0].checkpoints[0].model_copy(
                    update={
                        "artifact": runs[0].checkpoints[0].artifact.model_copy(
                            update={"sha256": "c" * 64}
                        )
                    }
                )
            ]
        ),
    )
    requests = read_training_jobs(
        path,
        state=replace(qualified, runs=(*runs, earlier)),
        function=study.training_jobs,
    )
    smoke = {
        request.job.name: request for request in requests if "smoke" in request.job.name
    }
    assert set(smoke) == {"gru-frames-smoke", "tf-frames-smoke"}

    grid = [request for request in requests if request.job.name not in smoke]
    assert {(request.job.name, request.seed) for request in grid} == {
        (arm, seed) for arm, _, _ in study.ARMS for seed in study.SEEDS
    }
    baseline = study.settings(study.Config())
    learning = baseline.learning
    assert isinstance(learning, DampedPolicyLearning)
    assert learning.iteration_schedule == IterationSchedule(
        steps=2000, reference_steps=10_000
    )
    assert learning.minibatch_rows == 64
    assert baseline.deck_source is not None
    assert len(baseline.deck_source.decks) == 7859
    assert baseline.deck_source.decklists == "closed"
    assert baseline.precision == "bf16" and baseline.checkpoint_weights == "raw"
    controls = baseline.model_dump(exclude={"scene", "checkpoint_every"})
    by_arm = {name: (encoder, frames) for name, encoder, frames in study.ARMS}
    for request in requests:
        job = request.job
        assert job.config is not None
        config = study.Config.model_validate_json(job.config)
        is_smoke = job.name in smoke
        encoder, frames = by_arm[job.name.removesuffix("-smoke")]
        assert (config.encoder, config.card_frames) == (encoder, frames)
        assert config.updates == (study.SMOKE_UPDATES if is_smoke else study.ENDPOINT)
        assert config.checkpoint_every == (study.SMOKE_UPDATES if is_smoke else 50)
        assert tuple(job.inputs) == (tla_trophy.corpus_input(),)
        resolved = study.settings(config)
        assert resolved.scene is not None
        assert (resolved.scene.width, resolved.scene.heads, resolved.scene.depth) == (
            160,
            5,
            8,
        )
        assert resolved.model_dump(exclude={"scene", "checkpoint_every"}) == controls

    assert sum(request.job.max_usd for request in requests) <= 20


@pytest.mark.experiment_data(POOLS)
def test_held_out_panel_is_disjoint_from_trophy_training() -> None:
    deals = study.held_out_panel()
    assert len(deals) == 64
    assert (
        len({position for deal in deals for position in (deal.first, deal.second)})
        == 128
    )
    assert [deal.first // 2 for deal in deals] == list(study.PANEL)


@pytest.mark.experiment_data(POOLS, "experiments/data/mtg540/pools-v1/corpus.json")
def test_evaluation_shares_one_time_budget_across_all_comparisons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    experiment = "tla_scene_encoder_2x2"
    runs = []
    for seed in study.SEEDS:
        for index, (arm, _, _) in enumerate(study.ARMS):
            name = f"{arm}@{seed}"
            # At the common budget, each challenger has reached update 200.
            extra_seconds = study.ENDPOINT - 220 + index if index else 0
            checkpoints = Checkpoints(
                CheckpointRecord(
                    run=name,
                    experiment=experiment,
                    policy=PolicyKey(job=arm, seed=seed),
                    ordinal=ordinal,
                    at={
                        "updates": update,
                        "training_seconds": update + extra_seconds,
                    },
                    artifact=ArtifactRef(
                        uri=f"r2://manabot/jobs/{experiment}/{name}/{update}.safetensors",
                        sha256="a" * 64,
                        size_bytes=1,
                    ),
                )
                for ordinal, update in enumerate(
                    (50, 200, study.ENDPOINT - 50, study.ENDPOINT), start=1
                )
            )
            runs.append(
                replace(
                    TrainingRunSummary.queued(name, experiment, arm, seed),
                    state="finished",
                    checkpoints=checkpoints,
                )
            )
    state = ExperimentState(experiment, runs=tuple(runs))
    timed = study.comparison_seatings(state, "equal-time")
    assert len(timed) == 2 * 10 * 64
    assert Counter(seating.tags[0] for seating in timed) == {
        study.comparison_tag("equal-time", first, second, seed): 64
        for first, second in study.ALL_PAIRS + study.NATIVE_PAIRS
        for seed in study.SEEDS
    }
    duel_checkpoints = {}
    heuristic_checkpoints = {}
    for seating in timed:
        (match,) = seating.matches()
        _, opponent = match.players
        if isinstance(opponent, Code):
            assert opponent.name == "heuristic"
            assert opponent.config["version"] == study.NATIVE
        checkpoints = (
            heuristic_checkpoints if isinstance(opponent, Code) else duel_checkpoints
        )
        for player in match.players:
            if isinstance(player, Code):
                assert player is opponent
                continue
            assert isinstance(player, CheckpointPlayer)
            assert player.checkpoint.policy is not None
            key = player.checkpoint.policy.job, player.checkpoint.policy.seed
            assert checkpoints.setdefault(key, player.checkpoint) == player.checkpoint
    assert heuristic_checkpoints == duel_checkpoints
    updates = {
        arm: {duel_checkpoints[arm, seed].at["updates"] for seed in study.SEEDS}
        for arm in study.ARM_NAMES
    }
    assert updates == {
        "gru-base": {study.ENDPOINT},
        "gru-frames": {200},
        "tf-base": {200},
        "tf-frames": {200},
    }
    assert len(study.comparison_seatings(state, "early")) == 2 * 8 * 64
    assert len(study.comparison_seatings(state, "equal-update")) == 2 * 10 * 64
    assert len(study.comparison_seatings(state, "own-u50")) == 2 * 4 * 16
    assert len(study.comparison_seatings(state, "fdn")) == 2 * 9 * 64
    jobs = study.eval_jobs(state)
    benchmarks = [job.tournament for job in jobs]
    assert [benchmark.name for benchmark in benchmarks] == [
        f"{study.STUDY}-{stage}" for stage in study.COMPARISONS
    ]
    assert all(
        [(entry.name, entry.value) for entry in job.environment]
        == [("MANABOT_EVAL_DEVICE", "cpu")]
        for job in jobs
    )
    assert all(job.workers == 1 for job in jobs)
    assert {
        matches.seating for curve in study.report().evals for matches in curve.matches
    } == {seating.name for benchmark in benchmarks for seating in benchmark.seatings}
    assert all(
        benchmark.environment == benchmarks[0].environment
        for benchmark in benchmarks[:-1]
    )
    assert benchmarks[-1].environment.config["pools"] == study.FDN_CORPUS_SHA256
    assert benchmarks[-1].environment != benchmarks[0].environment
    partial = replace(state, runs=state.runs[:-1])
    assert len(study.comparison_seatings(partial, "equal-time")) == 10 * 64

    ref = _fixture_checkpoint(tmp_path, 737, ObservationSpace(ObservationConfig()))
    (tmp_path / jobs[0].inputs[0].name).symlink_to(tla_trophy.ROOT / POOLS)
    (tmp_path / jobs[-1].inputs[0].name).symlink_to(study.FDN_CORPUS)
    monkeypatch.setenv("ETUDE_INPUTS_DIR", str(tmp_path))
    for job, pairing, arena in (
        (jobs[0], trophy_pairings(), ARENA),
        (jobs[-1], study.fdn_pairing, study.FDN_ARENA),
    ):
        benchmark = job.tournament
        seating = next(
            seat for seat in benchmark.seatings if isinstance(seat.players[1], Code)
        )
        (match,) = seating.model_copy(
            update={"players": (checkpoint_player(ref), seating.players[1])}
        ).matches()
        spec = pairing(match)
        assert benchmark.environment.name == arena == spec.arena
        request = admit_pairing(match, spec, output_dir=tmp_path).request
        assert request.key.arena_version == request.purpose == arena
        assert request.deal_seeds == (seating.config.seed,)
        assert request.game_seconds == 120
        if pairing is study.fdn_pairing:
            retained = historical.fdn_pairing_spec(match)
            assert (retained.matchup, retained.deal, retained.arena) == (
                spec.matchup,
                spec.deal,
                historical.FDN_ARENA,
            )
