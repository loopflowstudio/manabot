"""Test the standing 64-transition floor as an exact two-seat collection quota."""

from dataclasses import replace
from typing import Literal

from etude.checkpoints import CheckpointRef
from etude.eval.records import checkpoint_player
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report, Score, Series

from experiments import fdn_vs_fdn_tla as joint
from manabot.eval.tla_control import comparable_time
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck
from manabot.training.decks import UniformDecks
from manabot.training.learning import BatchClosure
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head

ARMS: tuple[BatchClosure, BatchClosure] = ("complete-games", "exact-quota")
ENDPOINT_DEALS = 160


class Config(tla_trophy.Config):
    batch_closure: BatchClosure


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    tla = base.deck_source
    assert tla is not None and tla.entry_ids is not None
    fdn = joint.playable("fdn", "train")
    decks = UniformDecks(
        decks=(*tla.decks, *(deck(pool) for pool in fdn)),
        entry_ids=(
            *(f"tla:{name}" for name in tla.entry_ids),
            *(f"fdn:{pool.id}" for pool in fdn),
        ),
        group_sizes=(len(tla.decks), len(fdn)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    return SelfPlay(
        **{**dict(base), "deck_source": decks, "batch_closure": config.batch_closure}
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(
    revision: str | None = None,
    stage: Literal["train", "evaluate"] = "train",
    hours: float = MEDIUM.max_hours,
) -> list[TrainingJob[Config]]:
    if stage == "evaluate":
        return []
    window = replace(MEDIUM, max_hours=min(hours, MEDIUM.max_hours))
    return [
        tla_trophy.training_job(
            arm,
            preset=window,
            train=train,
            config=tla_trophy.preset_config(MEDIUM, Config, batch_closure=arm),
            smoke=tla_trophy.smoke_config(Config, batch_closure=arm),
            inputs=(joint.corpus_input("fdn"),),
            revision=revision,
        )
        for arm in ARMS
    ]


def time_pair(
    exact: dict[float, CheckpointRef], complete: dict[float, CheckpointRef]
) -> tuple[CheckpointRef, CheckpointRef] | None:
    """Anchor the shorter u800 clock and take the other arm's nearest saved policy."""
    ends = [
        grid[MEDIUM.updates].at.get("training_seconds", 0)
        for grid in (exact, complete)
        if MEDIUM.updates in grid
    ]
    if not ends or min(ends) <= 0:
        return None
    target = min(ends)
    pair = []
    for grid in (exact, complete):
        if MEDIUM.updates not in grid:
            # Every scheduled save through the first one past the target must be present.
            for update in MEDIUM.checkpoint_updates:
                saved = grid.get(update)
                if saved is None or saved.at.get("training_seconds", 0) <= 0:
                    return None
                if saved.at["training_seconds"] >= target:
                    break
            else:
                return None
        timed = [c for c in grid.values() if c.at.get("training_seconds", 0) > 0]
        pair.append(
            min(
                timed,
                key=lambda c: (abs(c.at["training_seconds"] - target), c.at["updates"]),
            )
        )
    candidate, control = pair
    if comparable_time(
        candidate.at["training_seconds"], control.at["training_seconds"]
    ):
        return candidate, control
    return None


def matchup(
    pop: joint.Population,
    seed: int,
    arm: BatchClosure,
    family: str,
    first: CheckpointRef,
    second: CheckpointRef | None,
    deals: int,
) -> EvalJob:
    label = f"{pop.upper()} {family}"
    name = f"closure-{pop}-{family}-{arm}-{seed}-u{first.at['updates']:.0f}"
    seats = joint._seatings(
        pop,
        range(deals),
        label,
        checkpoint_player(second) if second else None,
        first_seat=checkpoint_player(first),
    )
    return joint._eval_job(name, pop, (), seats, max_hours=12)


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    grids: dict[tuple[str, int], dict[float, CheckpointRef]] = {}
    for line in state.lines:
        if (
            line.launch not in ARMS
            or line.role != "policy"
            or line.seed not in MEDIUM.seeds
        ):
            continue
        key = (line.launch, line.seed)
        if key in grids:
            raise ValueError(f"Ambiguous batch closure learner for {key}")
        grids[key] = {
            c.at["updates"]: c
            for c in line.checkpoints
            if c.at.get("updates") in MEDIUM.checkpoint_updates
        }

    jobs = []
    for seed in MEDIUM.seeds:
        complete = grids.get(("complete-games", seed), {})
        exact = grids.get(("exact-quota", seed), {})
        for pop in joint.POPULATIONS:
            for arm, grid in zip(ARMS, (complete, exact), strict=True):
                if early := grid.get(MEDIUM.checkpoint_every):
                    jobs.append(
                        matchup(pop, seed, arm, "early-native-v4", early, None, 32)
                    )
                if final := grid.get(MEDIUM.updates):
                    jobs.append(
                        matchup(
                            pop, seed, arm, "native-v4", final, None, ENDPOINT_DEALS
                        )
                    )
            if pair := time_pair(exact, complete):
                jobs.append(
                    matchup(
                        pop, seed, "exact-quota", "equal-time", *pair, ENDPOINT_DEALS
                    )
                )
                for arm, checkpoint in zip(reversed(ARMS), pair, strict=True):
                    if checkpoint.at["updates"] != MEDIUM.updates:
                        jobs.append(
                            matchup(
                                pop,
                                seed,
                                arm,
                                "native-v4",
                                checkpoint,
                                None,
                                ENDPOINT_DEALS,
                            )
                        )
            if MEDIUM.updates not in complete or MEDIUM.updates not in exact:
                continue
            jobs.append(
                matchup(
                    pop,
                    seed,
                    "exact-quota",
                    "equal-updates",
                    exact[MEDIUM.updates],
                    complete[MEDIUM.updates],
                    ENDPOINT_DEALS,
                )
            )
    return jobs


def report() -> Report:
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0, 1)),
        evals=tuple(
            head_to_head(
                f"{pop.upper()} held out · {title}",
                tuple(f"{pop.upper()} {family} deal {i + 1}" for i in range(deals)),
            )
            for pop in joint.POPULATIONS
            for family, title, deals in (
                (
                    "equal-time",
                    "Exact quota vs complete games at matched active time",
                    ENDPOINT_DEALS,
                ),
                (
                    "equal-updates",
                    "Exact quota vs complete games at u800",
                    ENDPOINT_DEALS,
                ),
                ("native-v4", "Endpoint score against native-v4", ENDPOINT_DEALS),
                ("early-native-v4", "u100 score against native-v4", 32),
            )
        ),
        perf=PERF,
        ml=(
            Series(
                title="Seat trajectories ending in a bootstrap",
                keys=("bootstrapped_tail_fraction",),
            ),
            *ML,
        ),
    )
