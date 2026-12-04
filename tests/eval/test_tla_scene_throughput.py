"""Verify the frozen roster split and the admitted equal-time comparisons."""

from collections.abc import Sequence
from dataclasses import replace

from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, assemble
from etude.jobs import Checkpoints, ExperimentState, TrainingRunSummary
from etude.records import ArtifactRef
import pytest

from experiments import tla_scene_throughput as study
from experiments.tla_frontier import corpus
from manabot.eval.tla_trophy_deals import held_out_deal, held_out_pairing
from manabot.recipes.tla_trophy_pools import POOLS, corpus_input, corpus_path


@pytest.mark.experiment_data(POOLS)
def test_frozen_deals_are_playable_and_disjoint_from_training() -> None:
    assert study.DEAL_INDICES == tuple(
        i for i in range(74) if i not in {5, 6, 8, 15, 26, 27, 30, 35, 38, 49}
    )
    training = corpus()
    training_mains = {tuple(sorted(deck.main.items())) for deck in training.decks}
    held_out_mains = {
        tuple(sorted(deck.main.items()))
        for index in study.DEAL_INDICES
        for deck in held_out_pairing(
            held_out_deal(index), corpus_path(), study.CORPUS_SHA256
        ).matchup.lists
    }
    assert len(training.decks) == 134
    assert training.decklists == "open"
    assert len(held_out_mains) == 128
    assert training_mains.isdisjoint(held_out_mains)


def checkpoint(
    run: str, update: int, seconds: float | None, weights: str = "raw"
) -> CheckpointRecord:
    return CheckpointRecord(
        run=run,
        experiment="tla_scene_throughput",
        ordinal=update + 1,
        at={
            "updates": update,
            **({"training_seconds": seconds} if seconds is not None else {}),
        },
        artifact=ArtifactRef(
            uri=f"file:///test/{run}/{update:08d}-{weights}.safetensors",
            sha256=f"{update:064x}",
            size_bytes=1,
        ),
    )


def run(
    family: study.Family, points: Sequence[tuple[int, float]], *, finished: bool = True
) -> TrainingRunSummary:
    seed = study.SEEDS[0]
    name = f"{family}@{seed}"
    return replace(
        TrainingRunSummary.queued(name, "tla_scene_throughput", family, seed),
        checkpoints=Checkpoints(
            [checkpoint(name, update, seconds) for update, seconds in points]
            + [checkpoint(name, 205, 100, weights="ema")]
        ),
        state="finished" if finished else "running",
    )


def test_equal_time_uses_only_the_one_sided_active_seconds_window() -> None:
    anchor = checkpoint("v11", 200, 100)
    candidates = (
        checkpoint("scene", 180, None),
        checkpoint("scene", 185, 94.99),
        checkpoint("scene", 190, 95),
        checkpoint("scene", 195, 100),
        checkpoint("scene", 200, 100.01),
    )
    assert study.equal_time_partner(anchor, candidates) == candidates[3]
    assert study.equal_time_partner(anchor, candidates[:3]) == candidates[2]
    assert study.equal_time_partner(anchor, candidates[:2]) is None
    assert study.equal_time_partner(anchor, candidates[-1:]) is None
    assert study.equal_time_partner(checkpoint("v11", 400, None), candidates) is None


def test_declares_only_fixed_raw_seed_pairs_on_the_same_64_deals() -> None:
    scene = run("scene", [(195, 96), (400, 220)])
    v11 = run("v11", [(200, 100), (400, 200)])
    state = ExperimentState(experiment="tla_scene_throughput", runs=(scene, v11))
    points = tuple(study.comparison_schedule(state))
    first, missing, equal_update = points[:3]
    assert first.candidate == scene.checkpoints.at("updates", 195).last
    assert first.opponent == v11.checkpoints.at("updates", 200).last
    assert missing.candidate is None
    assert not list(missing.seatings())
    assert equal_update.candidate == scene.checkpoints.at("updates", 400).last

    [job] = study.eval_jobs(state)
    assert isinstance(job.tournament, Benchmark)
    assert job.inputs == (corpus_input(),)
    assert job.inputs[0].sha256 == study.CORPUS_SHA256
    assert job.tournament.environment.config["backend"] == "torch-cpu-float32"
    resolved, gaps = assemble([job.recorded()]).resolve(
        state.lines, experiment=state.experiment
    )
    assert not gaps
    assert len(resolved.schedule()) == 6 * 64
    groups = [
        job.tournament.seatings[i : i + 64]
        for i in range(0, len(job.tournament.seatings), 64)
    ]
    assert len(groups) == 6  # The two head-to-heads and four native-v4 points.
    for group in groups:
        assert [seating.config for seating in group] == [
            held_out_deal(index) for index in study.DEAL_INDICES
        ]
        assert all(seating.seeds == "one" and seating.games == 1 for seating in group)
        assert all(str(study.SEEDS[0]) in seating.name for seating in group)

    unfinished = replace(state, runs=(run("scene", [(195, 96)], finished=False), v11))
    assert next(study.comparison_schedule(unfinished)).candidate is None
