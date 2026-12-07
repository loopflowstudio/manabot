"""E1: matched-format deck schedules on FDN, VOW, FRA and TLA.

Compare joint self-play with uniform and 75%-newest expansion. At u600 the
expansion stages last 100 updates each, followed by 200 shared joint updates.
A separate u400 screen scales the four edges to 66, 133, 200 and 266. Blends
take ten updates. The learner and its rate schedule never restart at an edge.

Coordinate packed colab-g4-s8 training with the scheduler after merge. Run
held-out evaluations on mini-r2. Job caps can be shortened to the live lease.
"""

import argparse
from collections.abc import Mapping
from dataclasses import replace
from decimal import Decimal
from typing import Literal

from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, markdown_file

from experiments.deck_schedule_eval import (
    BASE_DEALS,
    CHECKPOINT_EVERY,
    DEAL_SEEDS,
    EXTRA_DEALS,
    POPULATIONS,
    SEEDS,
    Deal,
    corpus_input,
    corpus_path,
    held_out_jobs,
    screen_report,
)
from manabot.eval.study_scores import Study, read_scores, render_readout
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck, read_playable_pools
from manabot.training.deck_schedule import DeckSchedule, DeckStage
from manabot.training.decks import UniformDecks

type Arm = Literal["joint-4set", "uniform-expanding", "asymmetric-75-25"]
ARMS: tuple[Arm, ...] = ("joint-4set", "uniform-expanding", "asymmetric-75-25")
DEFAULT_UPDATES = 600


class Config(tla_trophy.Config):
    arm: Arm
    updates: int = DEFAULT_UPDATES
    checkpoint_every: int = CHECKPOINT_EVERY
    workers: int = 1
    threads: int = 1


def deck_schedule(arm: Arm, updates: int) -> DeckSchedule:
    joint = DeckStage(name="joint", weights=(0.25,) * 4, updates=None)
    if arm == "joint-4set":
        return DeckSchedule(groups=POPULATIONS, stages=(joint,))
    # The one-update smoke exercises the first stage of the shortest screen.
    horizon = max(updates, 400)
    edges = [i * horizon // 6 for i in range(5)]
    stages: list[DeckStage] = []
    for index, population in enumerate(POPULATIONS):
        if arm == "asymmetric-75-25" and index:
            weights = (0.25 / index,) * index + (0.75,)
        else:
            weights = (1 / (index + 1),) * (index + 1)
        stages.append(
            DeckStage(
                name=f"add-{population}",
                weights=weights + (0.0,) * (3 - index),
                updates=edges[index + 1] - edges[index],
            )
        )
    return DeckSchedule(groups=POPULATIONS, stages=(*stages, joint))


def training_decks() -> UniformDecks:
    groups = tuple(
        read_playable_pools(corpus_path(pop), corpus_input(pop).sha256, "train")
        for pop in POPULATIONS
    )
    return UniformDecks(
        decks=tuple(deck(pool) for pools in groups for pool in pools),
        entry_ids=tuple(
            f"{pop}:{pool.id}"
            for pop, pools in zip(POPULATIONS, groups, strict=True)
            for pool in pools
        ),
        group_sizes=tuple(map(len, groups)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )


def train(config: Config) -> None:
    settings = tla_trophy.settings(
        config,
        deck_source=training_decks(),
        deck_schedule=deck_schedule(config.arm, config.updates),
    )
    tla_trophy.train_settings(settings, config)


def training_jobs(
    revision: str | None = None,
    updates: int = DEFAULT_UPDATES,
    hours: float = 20.0,
    usd_per_run: float = 4.0,
) -> list[TrainingJob[Config]]:
    if not 400 <= updates <= 600:
        raise ValueError("the E1 screen requires 400 to 600 updates")
    preset = replace(
        MEDIUM,
        updates=updates,
        checkpoint_every=CHECKPOINT_EVERY,
        max_hours=hours,
        max_usd=Decimal(str(usd_per_run)),
        max_attempts=4,
    )
    return [
        tla_trophy.training_job(
            arm,
            preset=preset,
            train=train,
            config=Config(arm=arm, updates=updates),
            smoke=tla_trophy.smoke_config(Config, arm=arm),
            revision=revision,
            seeds=SEEDS,
            inputs=tuple(corpus_input(pop) for pop in POPULATIONS if pop != "TLA"),
        )
        for arm in ARMS
    ]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    return held_out_jobs(
        state,
        populations=POPULATIONS,
        arms=ARMS,
        default_updates=DEFAULT_UPDATES,
        ladder=range(CHECKPOINT_EVERY, DEFAULT_UPDATES, CHECKPOINT_EVERY),
    )


def report() -> Report:
    screen = screen_report(POPULATIONS)
    lead = Curve(
        title="TLA held-out score against native-v4",
        matches=Matches(tag="tla-native-v4"),
        caption="TLA entered at u300. The u600 game-row point includes the extra deals.",
    )
    return screen.model_copy(
        update={
            "title": "Uniform set expansion pulls ahead after consolidation",
            "summary": (
                "Uniform expansion gained 4.19 points over joint training against "
                "native-v4 at u600 (95% paired interval 2.92 to 5.50). "
                "Direct head-to-heads remained within the uncertainty of an even match."
            ),
            "tier": "experiment",
            "verdict": "deferred",
            "tags": ("training", "curriculum", "multi-set"),
            "revisit": (
                "E3 set expansion: repeat the paired gain through consolidation.",
                "Calibrate the gain with more training seeds and direct opponents.",
            ),
            "baseline": "joint-4set",
            "clock": "updates",
            "lead": lead,
            "body": markdown_file(
                "reports/four_set_curriculum.md",
                exclude=("Held-out trajectory",),
                slots={
                    "other-format-curves": tuple(
                        curve for curve in screen.evals if curve.matches != lead.matches
                    )
                },
            ),
        }
    )


def _locate_deal(config: Mapping[str, object], _update: int) -> tuple[str, int]:
    deal = Deal.model_validate(config)
    start = DEAL_SEEDS[deal.population]
    index = deal.seed - start
    if deal != Deal(
        population=deal.population,
        seed=deal.seed,
        first=2 * index,
        second=2 * index + 1,
    ):
        raise ValueError(f"unexpected deal for {deal.population} index {index}")
    return deal.population, index


STUDY = Study(
    label="E1",
    experiment="four_set_curriculum_v2",
    environment_prefix="deck-schedule-",
    populations=POPULATIONS,
    arms=ARMS,
    seeds=SEEDS,
    updates=range(CHECKPOINT_EVERY, DEFAULT_UPDATES + 1, CHECKPOINT_EVERY),
    endpoint=DEFAULT_UPDATES,
    base_deals=len(BASE_DEALS),
    endpoint_deals=EXTRA_DEALS.stop,
    locate_deal=_locate_deal,
    contrasts={
        "uniform-expanding − joint-4set": (-1, 1, 0),
        "asymmetric-75-25 − joint-4set": (-1, 0, 1),
        "uniform-expanding − asymmetric-75-25": (0, 1, -1),
    },
    consolidation_from=400,
)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Read scored E1 deals without running games."
    )
    parser.add_argument(
        "--source", required=True, help="Etude track directory or bucket"
    )
    parser.add_argument(
        "runs", nargs="*", help="physical tournament or launch paths relative to source"
    )
    args = parser.parse_args()
    print(
        render_readout(STUDY, read_scores(STUDY, args.source, args.runs), wilson=True)
    )
