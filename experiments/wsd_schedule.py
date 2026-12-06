"""Validate horizon-free 10k-ready WSD (Warmup-Stable-Decay) schedules.

Stage 1 trains three from-scratch joint FDN+TLA `w384l8` trunks to `u1000`
with EMA warmup (`checkpoint_weights="ema"`) and warm-Adam learner milestones
every 200 updates:

- `compressed-1000`: standing `IterationSchedule(steps=1000, reference_steps=10_000)`
  with `tau_scale=0.1` (`LR: 1e-4 -> 1.99e-5`, `tau: 0.10 -> 0.0063`).
- `stable-10k`: uncompressed 10k-horizon trunk (`iteration_schedule=None`,
  `tau_scale=0.1`; `LR = 1e-4` flat through `u2299`, `tau: 0.10 -> 0.0126` at `u1000`).
- `stable-10k-tau05`: uncompressed 10k-horizon trunk (`iteration_schedule=None`,
  `tau_scale=0.05`; `LR = 1e-4` flat through `u2299`, while `tau` matches
  `compressed-1000` to 4 decimal places at `u200/u400/u800/u1000`).

Stage 2 (queued once `stable-10k` and `stable-10k-tau05` publish their
`00000800-learner.safetensors` milestones) forks 200-update warm-Adam cooldowns
(`LR: 1e-4 -> 1.99e-5`, flat `tau = 0.0063`) to compare `u800 + 200 cooldown`
directly against `compressed-1000@u1000`.
"""

from decimal import Decimal
import os
from pathlib import Path
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    CheckpointSlot,
    Seating,
    checkpoint_player,
)
from etude.jobs import EvalJob, ExperimentState, TrainingJob, checkpoint_inputs_for
from etude.records import ArtifactRef
from etude.report import Curve, Matches, Report, Score
from etude.spec import Input, Variable
from etude.train.tracking import track
from pydantic import Field

from experiments import fdn_vs_fdn_tla as joint
from experiments.mana_taps import OBSERVATION
from manabot.eval.tla_trophy_deals import trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.recipes import tla_trophy
from manabot.recipes.builders import REFERENCE_UPDATES
from manabot.recipes.tla_trophy_pools import deck, read_playable_pools
from manabot.training.decks import UniformDecks
from manabot.training.learning import DampedPolicyLearning, IterationSchedule
from manabot.training.loops.self_play import CLOCKS, SelfPlay, self_play
from manabot.training.panels import ML, PERF
from manabot.training.state.game_errors import GameErrorPolicy

SEED = 68101
COOLDOWN_SEED = 68102
STAGE1_UPDATES = 1_000
COOLDOWN_UPDATES = 200
CHECKPOINT_EVERY = 200
EVAL_UPDATES = frozenset({400, 800, 1_000})
CONTROL = "compressed-1000"
DEALS = range(64)
HEURISTIC = "native-v4"
PRECISION = "bf16"
EVAL_EXTRAS = ("artifacts", "evaluation", "mlx")
EVAL_SETUP = machine_setup(" --extra artifacts --extra evaluation --extra mlx")

COOLDOWN_PARENTS: dict[str, tuple[str, CheckpointRecord]] = {
    "cooldown-from-10k": (
        "stable-10k",
        CheckpointRecord(
            experiment="wsd_schedule",
            run=f"stable-10k@{SEED}",
            ordinal=4,
            at={"updates": 800},
            file="out/policies/00000800-learner.safetensors",
            artifact=ArtifactRef(
                uri=f"r2://manabot/jobs/wsd_schedule/stable-10k@{SEED}/out/policies/00000800-learner.safetensors",
                sha256="32394774717f4296af19f68b77ccd00681c1afd42fbe7dc08cfa46bc330732e0",
                size_bytes=432_624_370,
            ),
        ),
    ),
    "cooldown-from-10k-tau05": (
        "stable-10k-tau05",
        CheckpointRecord(
            experiment="wsd_schedule",
            run=f"stable-10k-tau05@{SEED}",
            ordinal=4,
            at={"updates": 800},
            file="out/policies/00000800-learner.safetensors",
            artifact=ArtifactRef(
                uri=f"r2://manabot/jobs/wsd_schedule/stable-10k-tau05@{SEED}/out/policies/00000800-learner.safetensors",
                sha256="859c460bf3543edee978be61950d7d6f6c7be2bacdec4b43740a35819bba7b0c",
                size_bytes=432_624_386,
            ),
        ),
    ),
}


def _base_learning(
    *,
    iteration_schedule: IterationSchedule | None,
    tau_scale: float,
    tau_power: float = 0.3,
) -> DampedPolicyLearning:
    return DampedPolicyLearning(
        gradient="damped_policy",
        iteration_schedule=iteration_schedule,
        tau_scale=tau_scale,
        tau_power=tau_power,
        filter_scope="actor_critic",
        logit_z_loss=1e-4,
        epochs=1,
        minibatch_rows=256,
        ema=0.999,
        ema_warmup=True,
    )


def cooldown_learning(
    steps: int = 200, *, target_tau: float = 0.0063
) -> DampedPolicyLearning:
    """Warm-Adam WSD cooldown: decays LR 1e-4 -> 1.99e-5 without spiking tau."""
    return _base_learning(
        iteration_schedule=IterationSchedule(
            steps=steps, reference_steps=REFERENCE_UPDATES
        ),
        tau_scale=target_tau,
        tau_power=0.0,
    )


ARMS: dict[str, DampedPolicyLearning] = {
    CONTROL: _base_learning(
        iteration_schedule=IterationSchedule(
            steps=STAGE1_UPDATES, reference_steps=REFERENCE_UPDATES
        ),
        tau_scale=0.1,
    ),
    "stable-10k": _base_learning(
        iteration_schedule=None,
        tau_scale=0.1,
    ),
    "stable-10k-tau05": _base_learning(
        iteration_schedule=None,
        tau_scale=0.05,
    ),
}


class Config(tla_trophy.Config):
    updates: int = Field(default=STAGE1_UPDATES, ge=1)
    checkpoint_every: int = Field(default=CHECKPOINT_EVERY, ge=1)
    learning: DampedPolicyLearning = ARMS[CONTROL]
    use_pretrained: bool = False
    workers: int = Field(default=1, ge=1)
    threads: int = Field(default=1, ge=1)


def settings(config: Config, *, pretrained: Path | None = None) -> SelfPlay:
    groups = [
        read_playable_pools(
            joint.corpus_path(pop), joint.corpus_input(pop).sha256, "train"
        )
        for pop in joint.POPULATIONS
    ]
    source = UniformDecks(
        decks=tuple(deck(pool) for group in groups for pool in group),
        entry_ids=tuple(
            f"{pop}:{pool.id}"
            for pop, group in zip(joint.POPULATIONS, groups, strict=True)
            for pool in group
        ),
        group_sizes=tuple(map(len, groups)),
        sampling="uniform-independent-v1",
        decklists="closed",
    )
    local = config.device == "cpu"
    return SelfPlay(
        deck_source=source,
        observation=OBSERVATION.model_copy(update={"max_facts": 2048}),
        model=tla_trophy.stabilized_w384l8(),
        learning=config.learning,
        pretrained=pretrained,
        device=config.device,
        streams=config.streams,
        threads=config.threads,
        workers=config.workers,
        transitions=1 if local else 64,
        precision="float32" if local else PRECISION,
        bootstrap_rows=config.rows,
        learner_rows=config.rows,
        checkpoint_every=config.checkpoint_every,
        checkpoint_weights="ema",
        checkpoint_learner=True,
        run_settings=config.run_settings,
        game_errors=GameErrorPolicy(
            threshold=0.25,
            window=100,
            warmup=100,
            recover_capacity=True,
            max_game_actions=40_000,
        ),
    )


def train(config: Config) -> None:
    with track(clocks=CLOCKS, config=config) as run:
        pretrained = run.input("pretrained") if config.use_pretrained else None
        self_play(
            settings(config, pretrained=pretrained),
            run,
            updates=config.updates,
        )


def training_jobs(
    revision: str | None = None,
    stage: Literal["train", "cooldown", "evaluate"] = "train",
) -> list[TrainingJob[Config]]:
    if stage == "evaluate":
        return []
    inputs = tuple(joint.corpus_input(pop) for pop in joint.POPULATIONS)
    jobs: list[TrainingJob[Config]] = []
    if stage == "train":
        for name, learning in ARMS.items():
            cfg = Config(
                updates=STAGE1_UPDATES,
                checkpoint_every=CHECKPOINT_EVERY,
                learning=learning,
            )
            jobs.append(
                TrainingJob(
                    name=name,
                    train=train,
                    config=cfg,
                    smoke=tla_trophy.smoke_config(
                        Config, learning=learning, use_pretrained=False
                    ),
                    seeds=(SEED,),
                    inputs=inputs,
                    environment=tuple(
                        Variable(name=key, value=str(cfg.threads))
                        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                    ),
                    repo=str(joint.ROOT),
                    revision=revision,
                    setup=machine_setup(" --extra artifacts"),
                    extras=("artifacts",),
                    max_hours=16,
                    max_usd=Decimal("3.50"),
                    max_attempts=6,
                )
            )
    cool_lrn = cooldown_learning(COOLDOWN_UPDATES, target_tau=0.0063)
    for name, (_, parent) in COOLDOWN_PARENTS.items():
        cfg = Config(
            updates=COOLDOWN_UPDATES,
            checkpoint_every=100,
            learning=cool_lrn,
            use_pretrained=True,
        )
        jobs.append(
            TrainingJob(
                name=name,
                train=train,
                config=cfg,
                smoke=tla_trophy.smoke_config(
                    Config, learning=cool_lrn, use_pretrained=False
                ),
                seeds=(COOLDOWN_SEED,),
                inputs=(*inputs, *checkpoint_inputs_for(parent, "pretrained")),
                environment=tuple(
                    Variable(name=key, value=str(cfg.threads))
                    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                repo=str(joint.ROOT),
                revision=revision,
                setup=machine_setup(" --extra artifacts"),
                extras=("artifacts",),
                max_hours=4,
                max_usd=Decimal("3.00"),
                max_attempts=4,
            )
        )
    return jobs


def _h2h_eval_job(
    *,
    name: str,
    pop: str,
    cp: CheckpointRecord,
    opponent: CheckpointRecord,
    corpus: Input,
) -> EvalJob:
    return EvalJob(
        play_batch=joint.play_batch,
        checkpoints=(cp,),
        tournament=Benchmark(
            name=name,
            environment=joint._environment(pop),
            seatings=tuple(
                Seating(
                    name=f"{pop}-h2h-deal-{index + 1}",
                    players=(
                        CheckpointSlot(),
                        checkpoint_player(opponent.ref),
                    ),
                    config=joint.held_out_deal(pop, index, PRECISION),
                    games=1,
                    seeds="one",
                    tags=(f"{pop}-h2h",),
                )
                for index in DEALS
            ),
        ),
        inputs=(corpus,),
        setup=EVAL_SETUP,
        extras=EVAL_EXTRAS,
        max_hours=4,
        max_attempts=2,
    )


def eval_jobs(
    state: ExperimentState,
    stage: Literal["train", "cooldown", "evaluate"] = "evaluate",
) -> list[EvalJob]:
    if stage != "evaluate":
        return []
    policies: dict[str, dict[int, CheckpointRecord]] = {}
    for run in state.runs:
        targets = (
            frozenset({COOLDOWN_UPDATES})
            if run.launch in COOLDOWN_PARENTS
            else EVAL_UPDATES
        )
        arm_cps = {
            int(cp.at["updates"]): cp
            for cp in run.checkpoints
            if cp.role == "policy" and int(cp.at.get("updates", -1)) in targets
        }
        if arm_cps:
            policies[run.launch] = arm_cps
    if not policies:
        return []
    heuristic = trophy_heuristic(HEURISTIC)
    control_cps = policies.get(CONTROL, {})
    eval_slice = os.environ.get("WSD_EVAL_SLICE", "all")
    jobs: list[EvalJob] = []
    for arm, arm_cps in policies.items():
        is_cooldown = arm in COOLDOWN_PARENTS
        if eval_slice == "cooldown" and not is_cooldown:
            continue
        if eval_slice in {"u400", "u800", "u1000"} and is_cooldown:
            continue
        for update, cp in arm_cps.items():
            if eval_slice in {"u400", "u800", "u1000"} and f"u{update}" != eval_slice:
                continue
            for pop in joint.POPULATIONS:
                corpus: Input = joint.corpus_input(pop)
                env = joint._environment(pop)
                jobs.append(
                    EvalJob(
                        play_batch=joint.play_batch,
                        checkpoints=(cp,),
                        tournament=Benchmark(
                            name=f"wsd-{pop}-{arm}-u{update}-vs-v4",
                            environment=env,
                            seatings=tuple(
                                Seating(
                                    name=f"{pop}-v4-deal-{index + 1}",
                                    players=(CheckpointSlot(), heuristic),
                                    config=joint.held_out_deal(pop, index, PRECISION),
                                    games=1,
                                    seeds="one",
                                    tags=(f"{pop}-v4",),
                                )
                                for index in DEALS
                            ),
                        ),
                        inputs=(corpus,),
                        setup=EVAL_SETUP,
                        extras=EVAL_EXTRAS,
                        max_hours=4,
                        max_attempts=2,
                    )
                )
                if is_cooldown:
                    ctrl_u1000 = control_cps.get(STAGE1_UPDATES)
                    if ctrl_u1000 is not None:
                        jobs.append(
                            _h2h_eval_job(
                                name=f"wsd-{pop}-{arm}-u{update}-vs-compressed-u1000",
                                pop=pop,
                                cp=cp,
                                opponent=ctrl_u1000,
                                corpus=corpus,
                            )
                        )
                    parent_arm = COOLDOWN_PARENTS[arm][0]
                    parent_u1000 = policies.get(parent_arm, {}).get(STAGE1_UPDATES)
                    if parent_u1000 is not None:
                        jobs.append(
                            _h2h_eval_job(
                                name=f"wsd-{pop}-{arm}-u{update}-vs-trunk-u1000",
                                pop=pop,
                                cp=cp,
                                opponent=parent_u1000,
                                corpus=corpus,
                            )
                        )
                else:
                    ctrl_cp = control_cps.get(update)
                    if ctrl_cp is not None and arm != CONTROL:
                        jobs.append(
                            _h2h_eval_job(
                                name=f"wsd-{pop}-{arm}-u{update}-vs-compressed",
                                pop=pop,
                                cp=cp,
                                opponent=ctrl_cp,
                                corpus=corpus,
                            )
                        )
    return jobs


def report() -> Report:
    return Report(
        clock="updates",
        score=Score(table="plays", value="score", reference=0.5, range=(0.0, 1.0)),
        evals=tuple(
            Curve(
                title=f"{pop.upper()} held-out score against {HEURISTIC}",
                matches=Matches(tag=f"{pop}-v4"),
            )
            for pop in joint.POPULATIONS
        ),
        ml=ML,
        perf=PERF,
    )
