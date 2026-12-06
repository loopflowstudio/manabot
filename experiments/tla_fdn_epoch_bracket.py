"""Screen epochs and learning rate on the set-balanced, from-scratch tla-v3 recipe.

Each candidate faces the one-epoch control at equal updates and at the nearest
comparable active training time. Etude reuses match results when a checkpoint
pair satisfies both comparisons.
"""

from dataclasses import replace
from decimal import Decimal
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    CheckpointSlot,
    Code,
    Seating,
    checkpoint_player,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report, Score, Series, markdown_file
from pydantic import Field

from experiments import fdn_vs_fdn_tla as joint
from manabot.eval.tla_control import comparable_time
from manabot.eval.tla_trophy_deals import trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import deck, read_playable_pools
from manabot.training.decks import UniformDecks
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head

CONTROL = "ep1-lr1"
SEED = 40902
MILESTONES = (100, 200, 300, 400)
ENDPOINT = MILESTONES[-1]
# Six concurrent slots share one rental and its startup allowance.
PRESET = replace(
    MEDIUM,
    updates=ENDPOINT,
    checkpoint_every=100,
    seeds=(SEED,),
    max_hours=13,
    max_usd=Decimal("2.50"),
    max_attempts=1,
)
ARMS = {
    f"ep{epochs}-lr{rate}": (epochs, rate)
    for epochs, rate in ((1, 1), (2, 1), (4, 1), (1, 4), (2, 3), (4, 3))
}


class Config(tla_trophy.Config):
    epochs: int = Field(ge=1)
    rate_multiplier: int = Field(ge=1)


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    tla = base.deck_source
    assert isinstance(tla, UniformDecks) and tla.entry_ids is not None
    fdn = read_playable_pools(
        joint.corpus_path("fdn"), joint.corpus_input("fdn").sha256, "train"
    )
    roster = UniformDecks(
        decks=(*tla.decks, *(deck(pool) for pool in fdn)),
        entry_ids=(
            *(f"tla:{key}" for key in tla.entry_ids),
            *(f"fdn:{pool.id}" for pool in fdn),
        ),
        group_sizes=(len(tla.decks), len(fdn)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    learning = base.learning.model_copy(
        update={
            "epochs": config.epochs,
            "learning_rate_max": config.rate_multiplier / 10_000,
            "learning_rate_scale": 0.5 * config.rate_multiplier,
        }
    )
    return base.model_copy(update={"deck_source": roster, "learning": learning})


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(revision: str | None = None) -> list[TrainingJob[Config]]:
    return [
        tla_trophy.training_job(
            name,
            preset=PRESET,
            train=train,
            config=tla_trophy.preset_config(
                PRESET, Config, epochs=epochs, rate_multiplier=rate
            ),
            smoke=tla_trophy.smoke_config(Config, epochs=epochs, rate_multiplier=rate),
            revision=revision,
            inputs=(joint.corpus_input("fdn"),),
        )
        for name, (epochs, rate) in ARMS.items()
    ]


type Comparison = Literal["heuristic", "updates", "time"]


def seat_name(pop: joint.Population, comparison: Comparison, deal: int) -> str:
    return f"{pop.upper()} {comparison} deal {deal + 1}"


def evaluation(
    arm: str,
    candidate: CheckpointRecord,
    pop: joint.Population,
    comparison: Comparison,
    opponent: Code | CheckpointPlayer,
) -> EvalJob:
    update = int(candidate.at["updates"])
    name = f"bracket-{pop}-{arm}-u{update}-{comparison}"
    return EvalJob(
        play_batch=joint.play_batch,
        checkpoints=(candidate,),
        tournament=Benchmark(
            name=name,
            environment=joint._environment(pop),
            seatings=tuple(
                Seating(
                    name=seat_name(pop, comparison, index),
                    players=(CheckpointSlot(), opponent),
                    config=joint.held_out_deal(pop, index, precision="bf16"),
                    games=1,
                    seeds="one",
                )
                for index in range(64 if update == ENDPOINT else 32)
            ),
        ),
        inputs=(joint.corpus_input(pop),),
        setup=machine_setup(" --extra artifacts --extra evaluation --extra mlx"),
        extras=("artifacts", "evaluation", "mlx"),
        max_hours=4,
        max_attempts=1,
    )


def time_partner(
    seconds: float, controls: dict[int, CheckpointRecord]
) -> CheckpointRecord | None:
    """Nearest control once no undelivered milestone can be nearer."""
    grid: list[CheckpointRecord] = []
    for update in MILESTONES:
        if update not in controls:
            return None
        checkpoint = controls[update]
        grid.append(checkpoint)
        if checkpoint.at["training_seconds"] >= seconds:
            break
    return min(grid, key=lambda c: abs(c.at["training_seconds"] - seconds))


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    policies = {
        run.launch: {
            int(c.at["updates"]): c
            for c in run.checkpoints
            if c.role == "policy" and c.at.get("updates") in MILESTONES
        }
        for run in state.runs
        if run.launch in ARMS and run.seed == SEED
    }
    controls = policies.get(CONTROL, {})
    jobs: list[EvalJob] = []
    for arm, milestones in policies.items():
        for update, candidate in milestones.items():
            opponents: dict[Comparison, Code | CheckpointPlayer] = {
                "heuristic": trophy_heuristic("native-v4")
            }
            if arm != CONTROL:
                if update in controls:
                    opponents["updates"] = checkpoint_player(controls[update].ref)
                seconds = candidate.at["training_seconds"]
                near = time_partner(seconds, controls)
                if near is not None and comparable_time(
                    seconds, near.at["training_seconds"]
                ):
                    opponents["time"] = checkpoint_player(near.ref)
            jobs.extend(
                evaluation(arm, candidate, pop, comparison, opponent)
                for pop in joint.POPULATIONS
                for comparison, opponent in opponents.items()
            )
    return jobs


def report() -> Report:
    titles: dict[Comparison, str] = {
        "heuristic": "against native-v4",
        "updates": "against control at equal updates",
        "time": "against control at matched active time",
    }
    return Report(
        title="Two epochs learned faster per rollout, not per hour",
        summary=(
            "Two baseline-rate epochs led midway through training per rollout, "
            "but tied at matched active time on the packed L40S."
        ),
        tier="experiment",
        verdict="kept",
        tags=("tla", "fdn", "optimizer", "epochs", "learning-rate"),
        revisit=(
            "Retest two epochs across seeds when extra learner passes cost less on target hardware.",
            "Check whether a modest learning-rate increase helps at one epoch.",
        ),
        lead=head_to_head(
            "TLA and FDN held out against control at matched active time",
            [seat_name(pop, "time", i) for pop in joint.POPULATIONS for i in range(64)],
        ).model_copy(
            update={
                "caption": "Two epochs at the baseline rate stayed near parity at matched time."
            }
        ),
        body=markdown_file("reports/tla_fdn_epoch_bracket.md"),
        clock="updates",
        baseline=CONTROL,
        score=Score(
            table="plays", value="score", unit="games", reference=0.5, range=(0.0, 1.0)
        ),
        evals=tuple(
            head_to_head(
                f"{pop.upper()} held out {title}",
                [seat_name(pop, comparison, i) for i in range(64)],
            )
            for pop in joint.POPULATIONS
            for comparison, title in titles.items()
        ),
        ml=(
            *ML,
            Series(
                title="Critic explained variance",
                keys=("value_scale/explained_variance",),
            ),
            Series(title="Adam steps per update", keys=("numerical/optimizer_steps",)),
        ),
        perf=(
            *PERF,
            Series(
                title="Active training pace",
                keys=("updates_per_hour",),
                unit="updates/hour",
            ),
        ),
    )
