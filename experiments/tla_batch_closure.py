"""Validate `batch_closure="exact-quota"` against `complete-games` on Scene `w256l12-p6`.

Three arms × two independent seeds (40901, 40902) = 6 packed runs on one shared
RTX PRO 6000 / Colab G4, all stopping at matched active training time (5.0 h):

- `complete-games` (control): `batch_closure="complete-games"`, `transitions=64`
- `exact-quota`: `batch_closure="exact-quota"`, `transitions=64`
- `exact-quota-matched`: `batch_closure="exact-quota"`, `transitions=160`
  (matches `complete-games`'s ~41k learner decisions per update)

All arms use Scene `w256l12-p6` (`rmsnorm_swiglu`, 19.25M parameters),
`ema=0.99` with `ema_warmup=True`, EMA milestone checkpoints aligned on a
~4.1M-decision / ~0.5h cadence, and Scene combat-saturation probes. Held-out
TLA trophy evaluations (32-deal learning curves + 160-deal endpoints vs
`native-v4` and direct paired H2H at matched active time and equal learner
decisions) run locally on M4 Max MLX at $0.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, Seating, checkpoint_player
from etude.jobs import Checkpoints, EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score, Series, markdown_file
from etude.train.tracking import track
from pydantic import Field

from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    play_batch,
    trophy_environment,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_head_width
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import LARGE, MEDIUM
from manabot.recipes.tla_trophy_pools import corpus_input
from manabot.scene.config import SceneConfig
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
from manabot.training.learning import BatchClosure
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.report import behaviour_curves


@dataclass(frozen=True)
class Arm:
    name: str
    batch_closure: BatchClosure
    transitions: int
    checkpoint_every: int


SCENE = SceneConfig(
    width=256,
    heads=4,
    depth=12,
    encoder="transformer",
    program_depth=6,
    mlp_mult=4,
    backbone="rmsnorm_swiglu",
)
ARMS: tuple[Arm, ...] = (
    Arm("scene-complete-games", "complete-games", transitions=64, checkpoint_every=100),
    Arm("scene-exact-quota", "exact-quota", transitions=64, checkpoint_every=250),
    Arm(
        "scene-exact-quota-matched",
        "exact-quota",
        transitions=160,
        checkpoint_every=100,
    ),
)
ARMS_BY_NAME: dict[str, Arm] = {arm.name: arm for arm in ARMS}
PAIRS: tuple[tuple[str, str], ...] = (
    ("scene-exact-quota", "scene-complete-games"),
    ("scene-exact-quota-matched", "scene-complete-games"),
    ("scene-exact-quota", "scene-exact-quota-matched"),
)
SEEDS: tuple[int, ...] = MEDIUM.seeds  # (40901, 40902)
ACTIVE_HOURS = 5.0
MAX_UPDATES = 8_000
EXPERIMENT_USD = Decimal("24.00")
RUN_USD = EXPERIMENT_USD / (len(ARMS) * len(SEEDS))  # $4.00 / run across 6 packed slots
CURVE_DEALS = 32
ENDPOINT_DEALS = 160
NATIVE = HEURISTIC_VERSION
DECISION_TOLERANCE = 0.15


class Config(tla_trophy.Config):
    batch_closure: BatchClosure
    transitions: int = Field(default=64, ge=1)
    max_training_seconds: float | None = Field(default=ACTIVE_HOURS * 3600.0, gt=0)


def settings(config: Config) -> SelfPlay:
    validate_training_head_width(SCENE.width, SCENE.heads)
    base = tla_trophy.settings(config, scene=SCENE, schedule_steps=LARGE.updates)
    local = config.device == "cpu"
    learning = base.learning.model_copy(update={"ema": 0.99, "ema_warmup": True})
    return base.model_copy(
        update={
            "learning": learning,
            "batch_closure": config.batch_closure,
            "transitions": min(config.transitions, 4) if local else config.transitions,
            "checkpoint_weights": "ema",
            "checkpoint_learner": False,
        }
    )


def train(config: Config) -> None:
    from manabot.backends.torch.runtime import admit_execution

    resolved = settings(config)
    admit_execution(resolved.device)
    with track(clocks=CLOCKS, config=config) as run:
        self_play(
            resolved,
            run,
            updates=config.updates,
            max_training_seconds=config.max_training_seconds,
        )


def training_jobs(
    revision: str | None = None,
    stage: Literal["train", "evaluate"] = "train",
    active_hours: float = ACTIVE_HOURS,
) -> list[TrainingJob[Config]]:
    if stage == "evaluate":
        return []
    validate_training_head_width(SCENE.width, SCENE.heads)
    jobs: list[TrainingJob[Config]] = []
    for arm in ARMS:
        preset = replace(
            MEDIUM,
            updates=MAX_UPDATES,
            checkpoint_every=arm.checkpoint_every,
            seeds=SEEDS,
            # Hold scarce Colab G4s for Colab's full ~12h window; max_training_seconds + max_usd stop the run.
            max_hours=11.9,
            max_usd=RUN_USD,
            max_attempts=6,
        )
        jobs.append(
            tla_trophy.training_job(
                arm.name,
                preset=preset,
                train=train,
                config=tla_trophy.preset_config(
                    preset,
                    Config,
                    batch_closure=arm.batch_closure,
                    transitions=arm.transitions,
                    max_training_seconds=active_hours * 3600.0,
                ),
                smoke=tla_trophy.smoke_config(
                    Config,
                    updates=2,
                    checkpoint_every=1,
                    batch_closure=arm.batch_closure,
                    transitions=2,
                    max_training_seconds=None,
                    combat_probe_every=1,
                ),
                revision=revision,
            )
        )
    return jobs


def policy_checkpoints(state: ExperimentState, arm: str, seed: int) -> Checkpoints:
    runs = [run for run in state.runs if run.launch == arm and run.seed == seed]
    if len({run.line for run in runs}) > 1:
        raise ValueError(f"{arm} has multiple training lines for seed {seed}")
    return Checkpoints(
        c
        for run in runs
        for c in run.checkpoints
        if c.role == "policy" and c.at.get("updates", 0) > 0
    )


def arm_finished(state: ExperimentState, arm: str, seed: int) -> bool:
    runs = [run for run in state.runs if run.launch == arm and run.seed == seed]
    return bool(runs) and all(run.state == "finished" for run in runs)


def nearest_on_clock(
    checkpoints: Checkpoints,
    clock: Literal["training_seconds", "learner_transitions"],
    target: float,
    *,
    tolerance: float,
) -> CheckpointRecord | None:
    positive = [c for c in checkpoints if c.at.get(clock, 0) > 0]
    if not positive or target <= 0:
        return None
    chosen = min(
        positive,
        key=lambda c: (abs(c.at[clock] - target), c.at.get("updates", 0)),
    )
    if abs(chosen.at[clock] - target) <= tolerance * max(chosen.at[clock], target):
        return chosen
    return None


def matched_endpoints(
    by_arm: dict[str, Checkpoints],
    clock: Literal["training_seconds", "learner_transitions"],
    *,
    tolerance: float = 0.15,
) -> dict[str, CheckpointRecord]:
    finals = {
        arm: max(ckpts, key=lambda c: c.at.get("updates", 0))
        for arm, ckpts in by_arm.items()
        if ckpts
    }
    if len(finals) != len(ARMS):
        return {}
    values = [c.at.get(clock, 0) for c in finals.values()]
    if min(values) <= 0:
        return {}
    target = min(values)
    selected: dict[str, CheckpointRecord] = {}
    for arm, ckpts in by_arm.items():
        match = nearest_on_clock(ckpts, clock, target, tolerance=tolerance)
        if match is None:
            return {}
        selected[arm] = match
    return selected


def _seating_precision(checkpoints: Sequence[CheckpointRecord]) -> EvalPrecision:
    # Full GPU checkpoints score in fast MLX/CUDA bf16; tiny CPU smoke stays float32.
    return (
        "bf16" if all(c.at.get("updates", 0) >= 50 for c in checkpoints) else "float32"
    )


def _eval_job(
    name: str,
    seats: tuple[Seating[Deal], ...],
) -> EvalJob:
    pools = corpus_input()
    return EvalJob(
        play_batch=play_batch,
        tournament=Benchmark(
            name=name,
            environment=trophy_environment(pools.sha256),
            seatings=seats,
            rollups=CARD_ROLLUPS,
        ),
        inputs=(pools,),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        max_hours=12.0,
        max_usd=Decimal("1.30"),
        max_attempts=1,
    )


def _native_seatings(
    arm: str,
    seed: int,
    checkpoint: CheckpointRecord,
    deals: range,
    *,
    tags: tuple[str, ...],
) -> tuple[Seating[Deal], ...]:
    precision = _seating_precision((checkpoint,))
    candidate = checkpoint_player(checkpoint.ref)
    heuristic = trophy_heuristic(NATIVE)
    update = int(checkpoint.at["updates"])
    return tuple(
        Seating(
            name=f"scene-closure-{arm}-{seed}-u{update}-vs-native-deal-{i + 1}",
            players=(candidate, heuristic),
            config=held_out_deal(i, precision=precision),
            games=1,
            seeds="one",
            tags=tags,
        )
        for i in deals
    )


def _h2h_seatings(
    seed: int,
    panel: Literal["equal-time", "equal-decisions"],
    first_arm: str,
    second_arm: str,
    first: CheckpointRecord,
    second: CheckpointRecord,
    deals: range,
) -> tuple[Seating[Deal], ...]:
    precision = _seating_precision((first, second))
    p1 = checkpoint_player(first.ref)
    p2 = checkpoint_player(second.ref)
    tags = (
        f"scene-h2h-{panel}",
        f"scene-h2h-{panel}-{first_arm}-vs-{second_arm}",
        f"scene-h2h-{panel}-{first_arm}-vs-{second_arm}-s{seed}",
    )
    return tuple(
        Seating(
            name=f"scene-closure-{panel}-{first_arm}-vs-{second_arm}-s{seed}-deal-{i + 1}",
            players=(p1, p2),
            config=held_out_deal(i, precision=precision),
            games=1,
            seeds="one",
            tags=tags,
        )
        for i in deals
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    jobs: list[EvalJob] = []
    for seed in SEEDS:
        by_arm = {arm.name: policy_checkpoints(state, arm.name, seed) for arm in ARMS}
        # 1. Learning curves vs native-v4 (32 deals per saved checkpoint; 1 deal for smoke).
        for arm in ARMS:
            ckpts = sorted(by_arm[arm.name], key=lambda c: c.at.get("updates", 0))
            if not ckpts:
                continue
            smoke_only = all(c.at.get("updates", 0) < 50 for c in ckpts)
            curve_deals = range(1) if smoke_only else range(CURVE_DEALS)
            seats: list[Seating[Deal]] = []
            for ckpt in ckpts:
                seats.extend(
                    _native_seatings(
                        arm.name,
                        seed,
                        ckpt,
                        curve_deals,
                        tags=(
                            "scene-native-v4-curve",
                            f"scene-native-v4-curve-{arm.name}",
                        ),
                    )
                )
            jobs.append(
                _eval_job(
                    f"scene-closure-native-curve-{arm.name}-s{seed}-agents-v1",
                    tuple(seats),
                )
            )

        if not all(arm_finished(state, arm.name, seed) for arm in ARMS):
            continue
        if any(
            all(c.at.get("updates", 0) < 50 for c in by_arm[arm.name]) for arm in ARMS
        ):
            continue

        # 2. Matched active-time and equal-decision endpoints (160 deals vs native-v4 + H2H).
        time_pins = matched_endpoints(by_arm, "training_seconds", tolerance=0.15)
        decision_pins = matched_endpoints(
            by_arm, "learner_transitions", tolerance=DECISION_TOLERANCE
        )

        # Top up each endpoint checkpoint (deals 32..159) against native-v4 once per unique save.
        seen_topups: set[tuple[str, int]] = set()
        for panel, pins in (
            ("equal-time", time_pins),
            ("equal-decisions", decision_pins),
        ):
            for arm_name, ckpt in pins.items():
                key = (arm_name, int(ckpt.at["updates"]))
                if key in seen_topups:
                    continue
                seen_topups.add(key)
                jobs.append(
                    _eval_job(
                        f"scene-closure-native-topup-{arm_name}-s{seed}-u{key[1]}-agents-v1",
                        _native_seatings(
                            arm_name,
                            seed,
                            ckpt,
                            range(CURVE_DEALS, ENDPOINT_DEALS),
                            tags=(
                                "scene-native-v4-endpoint",
                                f"scene-native-v4-endpoint-{panel}",
                                f"scene-native-v4-endpoint-{arm_name}",
                            ),
                        ),
                    )
                )

        # Direct paired H2H across all three arm pairs on deals 0..159.
        seen_pairs: set[tuple[str, str, int, int]] = set()
        for panel, pins in (
            ("equal-time", time_pins),
            ("equal-decisions", decision_pins),
        ):
            if not pins:
                continue
            for first_arm, second_arm in PAIRS:
                first, second = pins[first_arm], pins[second_arm]
                pair_key = (
                    first_arm,
                    second_arm,
                    int(first.at["updates"]),
                    int(second.at["updates"]),
                )
                if pair_key in seen_pairs:
                    continue
                seen_pairs.add(pair_key)
                jobs.append(
                    _eval_job(
                        f"scene-closure-h2h-{panel}-{first_arm}-vs-{second_arm}-s{seed}-agents-v1",
                        _h2h_seatings(
                            seed,
                            panel,
                            first_arm,
                            second_arm,
                            first,
                            second,
                            range(ENDPOINT_DEALS),
                        ),
                    )
                )
    return jobs


def report() -> Report:
    return Report(
        title="Exact-quota batch closure on Scene self-play",
        summary=(
            "At a matched 5.0 active hours on two seeds, exact-quota (64) beat "
            "complete-games 56.7% head to head and +5.3 pp vs native-v4, at 1.27x "
            "decisions/s and ~2 GiB less VRAM. Scene tla-v4 now defaults to it."
        ),
        tier="experiment",
        verdict="promoted",
        revisit=(
            "Repeat at W384L12_P6 or on another set.",
            "Runs past ~7.5 active hours reach the end of the update-indexed schedule.",
        ),
        tags=("scene", "training", "tla", "batch-closure"),
        body=markdown_file("reports/tla_batch_closure.md"),
        clock="training_seconds",
        baseline="scene-complete-games",
        score=Score(
            table="plays", value="score", unit="games", reference=0.5, range=(0, 1)
        ),
        evals=(
            Curve(
                title="TLA held out vs native-v4 (active training time)",
                matches=Matches(tag="scene-native-v4-curve"),
            ),
            *(
                Curve(
                    title=f"TLA held out · {first} vs {second} ({panel})",
                    matches=Matches(tag=f"scene-h2h-{panel}-{first}-vs-{second}"),
                )
                for panel in ("equal-time", "equal-decisions")
                for first, second in PAIRS
            ),
            *behaviour_curves(matches=Matches(tag="scene-native-v4-curve")),
        ),
        perf=(
            *PERF,
            Series(
                title="Active training pace",
                keys=("updates_per_hour",),
                unit="updates/hour",
            ),
        ),
        ml=(
            Series(
                title="Seat trajectories ending in a bootstrap",
                keys=("bootstrapped_tail_fraction",),
            ),
            *ML,
        ),
    )
