"""Compare scalar and categorical critics on the set-balanced TLA/FDN trophy recipe."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from decimal import Decimal
import json
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, Seating, checkpoint_player
from etude.jobs import EvalJob, ExperimentState, TrainingJob, checkpoint_inputs_for
from etude.records import ArtifactRef
from etude.report import Report, Score

from experiments import fdn_vs_fdn_tla as joint
from manabot.env.match import Match
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import Deal, filtered_pool_pairing
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck
from manabot.training.decks import UniformDecks
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head

SEEDS = (66901, 66902)
UPDATES = (200, 400)
DEALS = range(32)
TEACHER_FILE = "out/policies/00000800-raw.safetensors"
TEACHER = CheckpointRecord(
    experiment="fdn_vs_fdn_tla",
    run="fdn-tla@40902",
    ordinal=9,
    at={"updates": 800},
    file=TEACHER_FILE,
    artifact=ArtifactRef(
        uri=f"r2://manabot/jobs/fdn_vs_fdn_tla/fdn-tla@40902/{TEACHER_FILE}",
        sha256="3a8d8221a500f9232875de9c60bfeb88478a3ca19f7a938e7c9a24eb4001e177",
        size_bytes=33_978_802,
    ),
)
type ValueKind = Literal["scalar", "categorical_wdl"]
ARMS: dict[str, ValueKind] = {"scalar": "scalar", "wdl": "categorical_wdl"}
OPPONENTS = {"native-v4": None, "teacher": checkpoint_player(TEACHER.ref)}


class Config(tla_trophy.Config):
    value_kind: ValueKind


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    tla = base.deck_source
    assert tla is not None and tla.entry_ids is not None
    fdn = joint.playable("fdn", "train")
    source = UniformDecks(
        decks=(*map(deck, fdn), *tla.decks),
        entry_ids=(
            *(f"fdn:{pool.id}" for pool in fdn),
            *(f"tla:{key}" for key in tla.entry_ids),
        ),
        group_sizes=(len(fdn), len(tla.decks)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    student = validate_training_model(
        base.model.model_copy(update={"value_kind": config.value_kind})
    )
    learning = base.learning.model_copy(
        update={
            "value_lambda": 0.80,
            "policy_lambda": 0.50,
            "kickstart": tla_trophy.kickstart(200),
        }
    )
    return base.model_copy(
        update={"deck_source": source, "model": student, "learning": learning}
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(
    revision: str | None = None,
    stage: Literal["train", "evaluate"] = "train",
    hours: float = 5.0,
    attempts: int = MEDIUM.max_attempts,
) -> list[TrainingJob[Config]]:
    if stage == "evaluate":
        return []
    preset = replace(
        MEDIUM,
        updates=400,
        checkpoint_every=100,
        seeds=SEEDS,
        max_hours=hours,
        max_attempts=attempts,
        max_usd=Decimal("1.50"),
    )
    return [
        tla_trophy.training_job(
            name,
            preset=preset,
            revision=revision,
            train=train,
            config=tla_trophy.preset_config(preset, Config, value_kind=kind),
            smoke=tla_trophy.smoke_config(Config, value_kind=kind),
            inputs=(
                joint.corpus_input("fdn"),
                *checkpoint_inputs_for(TEACHER, "teacher"),
            ),
        )
        for name, kind in ARMS.items()
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    players = {
        (run.launch, run.seed, checkpoint.at["updates"]): checkpoint_player(
            checkpoint.ref
        )
        for run in state.runs
        if run.launch in ARMS and run.seed in SEEDS
        for checkpoint in run.checkpoints.at("updates", *UPDATES)
        if checkpoint.role == "policy"
        and (checkpoint.file or "").endswith("-raw.safetensors")
    }
    jobs = []
    for pop in joint.POPULATIONS:
        for seed in SEEDS:
            for update in UPDATES:
                scalar = players.get(("scalar", seed, update))
                wdl = players.get(("wdl", seed, update))
                if scalar is None or wdl is None:
                    continue
                prefix = f"{pop.upper()} {seed}"
                seats: list[Seating] = list(
                    joint._seatings(
                        pop, DEALS, f"{prefix} WDL vs scalar", scalar, first_seat=wdl
                    )
                )
                for arm, player in (("scalar", scalar), ("wdl", wdl)):
                    for label, opponent in OPPONENTS.items():
                        seats.extend(
                            joint._seatings(
                                pop,
                                DEALS,
                                f"{prefix} {arm} vs {label}",
                                opponent,
                                first_seat=player,
                            )
                        )
                jobs.append(
                    EvalJob(
                        tournament=Benchmark(
                            name=f"value-head-{pop}-{seed}-u{update}",
                            environment=joint._environment(pop),
                            seatings=tuple(seats),
                            rollups=CARD_ROLLUPS,
                        ),
                        play_batch=joint.play_batch,
                        inputs=(joint.corpus_input(pop),),
                        extras=("artifacts", "evaluation"),
                        setup=machine_setup(" --extra artifacts --extra evaluation"),
                        max_hours=12,
                    )
                )
    return jobs


def report() -> Report:
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=tuple(
            head_to_head(
                f"{pop.upper()} · seed {seed} · {label}",
                tuple(f"{pop.upper()} {seed} {label} deal {i + 1}" for i in DEALS),
            )
            for pop in joint.POPULATIONS
            for seed in SEEDS
            for label in (
                "WDL vs scalar",
                *(f"{arm} vs {opp}" for arm in ARMS for opp in OPPONENTS),
            )
        ),
        perf=PERF,
        ml=ML,
    )


def calibrate(checkpoint: Path, population: joint.Population, out: Path) -> None:
    """Score sampled play against native-v4 on mini-r2 using the pinned diagnostic."""
    import numpy as np

    # The report's reproduction command supplies the archived diagnostic.
    from value_calibration import (
        GameSpec,
        _load_policy,
        calibration_summary,
        collect_games,
    )

    policy, space = _load_policy(checkpoint, "mlx", "float32")
    pools = joint.playable(population, "held_out")
    specs = []
    for i in DEALS:
        deal = joint.held_out_deal(population, i)
        pairing = filtered_pool_pairing(
            Deal(first=deal.first, second=deal.second, seed=deal.seed),
            pools,
            joint.corpus_input(population).sha256,
        )
        for leg in range(pairing.legs):
            seat = leg % 2
            specs.append(
                GameSpec(
                    game_id=len(specs),
                    deal_index=i,
                    leg=leg,
                    seed=deal.seed,
                    setup=Match(pairing.matchup.match(leg)).to_rust(),
                    player_policies=("agent", "heuristic")
                    if seat == 0
                    else ("heuristic", "agent"),
                    agent_seats=(seat,),
                )
            )
    data, _ = collect_games(policy, space, specs, num_streams=8, rng_seed=66900)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "decisions.npz", **data)
    complete = np.bincount(np.unique(data["game_id"]) // 4, minlength=len(DEALS)) == 4
    keep = complete[data["deal_id"]]
    if not keep.any():
        raise ValueError("no complete four-leg calibration deals")
    summary, bins = calibration_summary(
        data["v"][keep], data["outcome"][keep], data["deal_id"][keep]
    )
    (out / "summary.json").write_text(
        json.dumps(
            {
                "population": population,
                "complete_deals": np.flatnonzero(complete).tolist(),
                "summary": asdict(summary),
                "bins": bins,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=calibrate.__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("population", choices=joint.POPULATIONS)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    calibrate(args.checkpoint, args.population, args.out)
