"""Screen trace clocks on TLA trophies, extend selected runs, and confirm on fresh seeds.

Etude launch selects screen groups or a fresh confirmation pair. Etude continue
extends or forks a screen run with its optimizer, collector and absolute clocks.
"""

from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointPlayer,
    Code,
    Environment,
    Seating,
    checkpoint_player,
)
from etude.eval.source import digest_files
from etude.jobs import (
    EvalJob,
    ExperimentState,
    TrainingJob,
    TrainingRunSummary,
    checkpoint_inputs_for,
)
from etude.report import Curve, Matches, Report, Score, Series, markdown_file
from pydantic import Field

from experiments.fdn_vs_fdn_tla import TEACHER
from manabot.eval.tla_control import comparable_time
from manabot.eval.tla_trophy_deals import (
    held_out_deal,
    play_batch,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_model
from manabot.policy.credit_clock import Clock
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input
from manabot.training.panels import ML, PERF
from manabot.training.report import head_to_head

if TYPE_CHECKING:
    from manabot.training.loops.self_play import SelfPlay


SCREEN_SEED = 40902
CONFIRM_SEEDS = (57201, 57202)
DEALS = 32


class Config(tla_trophy.Config):
    policy_lambda: float = Field(default=0.5, ge=0, le=1)
    value_lambda: float = Field(default=0.8, ge=0, le=1)
    policy_lambda_clock: Clock = "decision"
    value_lambda_clock: Clock = "decision"
    advantage_quantile: float = Field(default=0.75, ge=0, le=1)
    # All stages are prefixes of the same u400 recipe, including resumed forks.
    fade_updates: int = Field(default=200, ge=1)


def round_arm(policy: float | None = None, value: float | None = None) -> Config:
    return Config(
        policy_lambda=0.5 if policy is None else policy,
        value_lambda=0.8 if value is None else value,
        policy_lambda_clock="decision" if policy is None else "own-turn",
        value_lambda_clock="decision" if value is None else "own-turn",
    )


GROUPS = {
    "decision": {"control": Config(), "decision-085": Config(policy_lambda=0.85)},
    "policy": {
        f"policy-{int(100 * p):03}": round_arm(policy=p) for p in (0.3, 0.5, 0.7, 0.85)
    },
    "value": {f"value-{int(100 * v):03}": round_arm(value=v) for v in (0.5, 0.7, 0.85)},
    "both": {
        f"both-{int(100 * p):03}-{int(100 * v):03}": round_arm(p, v)
        for p, v in ((0.3, 0.5), (0.5, 0.8), (0.7, 0.85))
    },
}


def settings(config: Config) -> "SelfPlay":
    base = tla_trophy.settings(config)
    model = validate_training_model(
        base.model.model_copy(
            update={
                "hidden_dim": 384,
                "attention_layers": 8,
                "num_attention_heads": 6,
                "attention_feedforward_dim": 1536,
                "attention_qk_norm": True,
            }
        )
    )
    learning = base.learning.model_copy(
        update={
            "policy_lambda": config.policy_lambda,
            "value_lambda": config.value_lambda,
            "advantage_quantile": config.advantage_quantile,
            "policy_lambda_clock": config.policy_lambda_clock,
            "value_lambda_clock": config.value_lambda_clock,
            "filter_scope": "actor",
            "logit_z_loss": 1e-4,
            "epochs": 1,
            "kickstart": tla_trophy.kickstart(config.fade_updates),
        }
    )
    return base.model_copy(update={"model": model, "learning": learning})


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(
    revision: str | None = None,
    stage: Literal["screen", "confirm", "evaluate"] = "screen",
    arm_group: Literal["all", "decision", "policy", "value", "both"] = "all",
    updates: int | None = None,
    checkpoint_every: int = 50,
    winner_policy_clock: Clock = "own-turn",
    winner_policy_lambda: float = 0.5,
    winner_value_clock: Clock = "decision",
    winner_value_lambda: float = 0.8,
    winner_advantage_quantile: float = 0.75,
) -> list[TrainingJob[Config]]:
    """Stage 2 uses etude continue on the selected parent (examples in the report)."""
    if stage == "evaluate":
        return []
    if stage == "screen":
        arms = {
            name: config
            for group, members in GROUPS.items()
            if arm_group in ("all", group)
            for name, config in members.items()
        }
        seeds = (SCREEN_SEED,)
    else:
        if arm_group != "all":
            raise ValueError("arm-group selects screen arms")
        arms = {
            "control": Config(),
            "finalist": Config(
                policy_lambda=winner_policy_lambda,
                policy_lambda_clock=winner_policy_clock,
                value_lambda=winner_value_lambda,
                value_lambda_clock=winner_value_clock,
                advantage_quantile=winner_advantage_quantile,
            ),
        }
        seeds = CONFIRM_SEEDS
    horizon = updates if updates is not None else (100 if stage == "screen" else 400)
    preset = replace(
        MEDIUM,
        updates=horizon,
        checkpoint_every=checkpoint_every,
        seeds=seeds,
        max_hours=12 if stage == "screen" else 22,
        max_usd=Decimal("1.80") if stage == "screen" else Decimal("4.00"),
        max_attempts=3,
    )
    jobs = []
    for name, arm in arms.items():
        overrides = arm.model_dump(
            include=set(Config.model_fields) - set(tla_trophy.Config.model_fields)
        )
        jobs.append(
            tla_trophy.training_job(
                name,
                preset=preset,
                train=train,
                config=tla_trophy.preset_config(preset, Config, **overrides),
                smoke=tla_trophy.smoke_config(Config, **overrides),
                revision=revision,
                inputs=checkpoint_inputs_for(TEACHER, "teacher"),
            )
        )
    return jobs


def seating_name(clock: str, seed: int | None, deal: int) -> str:
    return f"{clock} seed {seed} deal {deal + 1}"


def trained_checkpoints(run: TrainingRunSummary) -> list[CheckpointRecord]:
    # A continuation republishes its parent's last policy before its first update.
    start = (
        run.continues.value if run.continues and run.continues.clock == "updates" else 0
    )
    return [c for c in run.checkpoints if c.at.get("updates", 0) > start]


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    runs = [r for r in state.runs if r.checkpoints]
    if not runs:
        return []
    pools = corpus_input()
    env = Environment(
        name="tla-turn-lambda",
        files=digest_files(
            (
                Path(__file__),
                ROOT / "manabot/eval/tla_control.py",
                ROOT / "manabot/eval/tla_trophy_deals.py",
                ROOT / "manabot/eval/pairing.py",
                ROOT / "manabot/eval/batch_play.py",
                ROOT / "manabot/eval/behaviour.py",
                ROOT / "manabot/recipes/tla_trophy_pools.py",
            )
        ),
        config={"pools": pools.sha256, "heuristic_version": "native-v4"},
    )

    def match(
        name: str,
        held: CheckpointRecord,
        opponent: Code | CheckpointPlayer,
        clocks: tuple[str, ...],
        seed: int | None,
    ) -> EvalJob:
        return EvalJob(
            name=name,
            checkpoints=(),
            play_batch=play_batch,
            tournament=Benchmark(
                name=name,
                environment=env,
                seatings=tuple(
                    Seating(
                        name=seating_name(clock, seed, i),
                        players=(checkpoint_player(held.ref), opponent),
                        config=held_out_deal(i),
                        games=1,
                        seeds="one",
                        tags=(clock,),
                    )
                    for clock in clocks
                    for i in range(DEALS)
                ),
            ),
            inputs=(pools,),
            setup=machine_setup(" --extra artifacts --extra evaluation"),
            extras=("artifacts", "evaluation"),
            max_hours=2,
            max_attempts=3,
        )

    jobs = []
    for run in runs:
        trained = trained_checkpoints(run)
        milestones = [
            c
            for c in trained
            if c.at["updates"] in (100, 150, 300, 400) or c == run.final
        ]
        for candidate in milestones:
            jobs.append(
                match(
                    f"{run.name}-u{int(candidate.at['updates'])}-native-v4",
                    candidate,
                    trophy_heuristic("native-v4"),
                    ("heuristic",),
                    run.seed,
                )
            )
        controls = [r for r in runs if r.launch == "control" and r.seed == run.seed]
        control_checkpoints = [
            ckpt for r in controls for ckpt in trained_checkpoints(r)
        ]
        if run.launch == "control" or not control_checkpoints:
            continue
        by_time = sorted(
            (c for c in control_checkpoints if c.at.get("training_seconds", 0) > 0),
            key=lambda c: c.at["training_seconds"],
        )
        for candidate in milestones:
            update = int(candidate.at["updates"])
            seconds = candidate.at.get("training_seconds")
            same_update = next(
                (c for c in control_checkpoints if c.at.get("updates") == update), None
            )
            if same_update is None:
                continue
            nearest = None
            if seconds and by_time:
                matched_time = same_update.at.get("training_seconds")
                if matched_time and comparable_time(seconds, matched_time):
                    nearest = same_update
                elif (
                    by_time[0].at["training_seconds"]
                    <= seconds
                    <= by_time[-1].at["training_seconds"]
                ):
                    closest = min(
                        by_time, key=lambda c: abs(c.at["training_seconds"] - seconds)
                    )
                    if comparable_time(seconds, closest.at["training_seconds"]):
                        nearest = closest
            # When both clocks select the same checkpoint, one set of games serves both.
            for opponent in control_checkpoints:
                clocks = tuple(
                    clock
                    for clock, target in (
                        ("equal-updates", same_update),
                        ("equal-time", nearest),
                    )
                    if opponent == target
                )
                if clocks:
                    label = f"{run.name}-u{update}-vs-control-u{int(opponent.at['updates'])}"
                    jobs.append(
                        match(
                            label,
                            candidate,
                            checkpoint_player(opponent.ref),
                            clocks,
                            run.seed,
                        )
                    )
    return jobs


def report() -> Report:
    def comparison(title: str, clock: str, seeds: tuple[int, ...]) -> Curve:
        return head_to_head(
            title,
            [
                seating_name(clock, seed, deal)
                for seed in seeds
                for deal in range(DEALS)
            ],
        )

    seeds = (SCREEN_SEED, *CONFIRM_SEEDS)
    return Report(
        title="Counting turns changed which decisions the actor learned from",
        summary=(
            "Own-turn policy decay kept more pass-priority rows but far fewer blocker "
            "and terminal decisions, with no held-out play scored yet."
        ),
        tier="experiment",
        verdict="open",
        tags=("tla", "credit-assignment", "trace-clock", "cast-timing"),
        revisit=(
            "Score held-out strength, cast timing and critic calibration after the early screen.",
            "Repeat a promising setting on fresh seeds with matched hardware and revision.",
        ),
        lead=Series(
            title="Policy entropy",
            keys=("entropy",),
            unit="nats",
            caption="Own-turn policy decay ran at higher entropy over updates 11–20.",
        ),
        body=markdown_file("reports/tla_turn_lambda.md"),
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5),
        evals=(
            Curve(
                title="TLA held-out score against native-v4",
                matches=Matches(tag="heuristic"),
            ),
            comparison(
                "Head-to-head against control at equal updates", "equal-updates", seeds
            ),
            comparison(
                "Head-to-head against control at matched training time",
                "equal-time",
                seeds,
            ),
            *(
                comparison(
                    f"Confirmation seed {seed} against control at equal updates",
                    "equal-updates",
                    (seed,),
                )
                for seed in CONFIRM_SEEDS
            ),
        )
        + tuple(
            Curve(
                title=title,
                matches=Matches(tag="heuristic"),
                score=Score(table="behaviour", value=taken, per=offered, range=(0, 1)),
            )
            for title, taken, offered in (
                (
                    "Own main-phase casts made in Main 1",
                    "main1_casts",
                    "main_phase_casts",
                ),
                (
                    "Cast when cast and pass were legal in Main 1",
                    "main1_casts",
                    "main1_offers",
                ),
                (
                    "Cast when cast and pass were legal in Main 2",
                    "main2_casts",
                    "main2_offers",
                ),
                (
                    "Cast when cast and pass were legal on the opponent’s turn",
                    "opponent_turn_casts",
                    "opponent_turn_offers",
                ),
            )
        ),
        ml=ML,
        perf=PERF,
    )
