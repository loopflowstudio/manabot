"""Test Scene stabilization on the TLA trophy recipe and on unseen FDN deals."""

from dataclasses import replace
from decimal import Decimal
from itertools import combinations
import os
from pathlib import Path
import subprocess
import sys
from typing import Literal

from etude import Resources
from etude.checkpoints import CheckpointRecord
from etude.eval.records import Benchmark, Environment, Seating, checkpoint_player
from etude.jobs import Checkpoints, EvalJob, ExperimentState, TrainingJob
from etude.report import Curve, Matches, Report, Score, Series, markdown_file
from etude.spec import Variable
from etude.train.tracking import track
from pydantic import BaseModel, Field

from experiments import fdn_vs_fdn_tla as held_out
from manabot.eval.card_metrics import CARD_ROLLUPS
from manabot.eval.tla_control import DEFAULT_EVAL_RESOURCES, comparable_time
from manabot.eval.tla_trophy_deals import scoring_sources, trophy_heuristic
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_head_width
from manabot.infra.provenance import source_bundle_sha256
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_cohort import MEDIUM
from manabot.scene.config import SceneConfig
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF
import managym

SEED = 40902
CONTROL = "v11-w384l8-control"
NATIVE = "native-v4"
FINALISTS = "MANABOT_SCENE_FINALISTS"
PARITY_USD = Decimal("6.20")
PROBE_USD = Decimal("7.20")
SCREEN_USD = Decimal("23.40")
SCORING_USD_PER_STAGE = Decimal("2.50")
SCREEN_EVAL_RESOURCES = DEFAULT_EVAL_RESOURCES.model_copy(
    update={"vcpus": 12, "exclusive": True}
)


PROBE_ANCHOR = SceneConfig(
    256,
    4,
    8,
    encoder="transformer",
    program_depth=4,
    mlp_mult=4,
    backbone="layernorm_relu",
)
PROBE_SWIGLU = replace(PROBE_ANCHOR, backbone="rmsnorm_swiglu")
PROBE_ARMS = {
    "probe-no-combat-w256l8-p4-init": PROBE_ANCHOR,
    "probe-no-combat-w256l8-p4-clip": PROBE_ANCHOR,
    "probe-no-combat-w256l8-p4-swiglu": PROBE_SWIGLU,
    "probe-no-combat-w384l8-p4-swiglu": replace(PROBE_SWIGLU, width=384, heads=6),
}
SCREEN_ARMS = {
    "scene-w256l8-p4": PROBE_ANCHOR,
    "scene-w256l8-p2": replace(PROBE_ANCHOR, program_depth=2),
    "scene-w256l8-p6": replace(PROBE_ANCHOR, program_depth=6),
    "scene-w256l12-p4": replace(PROBE_ANCHOR, depth=12),
    "scene-w384l8-p4": replace(PROBE_ANCHOR, width=384, heads=6),
}
PROBE = replace(
    MEDIUM,
    updates=200,
    checkpoint_every=25,
    seeds=(SEED,),
    # Hosted Etude sizes dollar-only attempts at the shared rental rate.
    max_hours=None,
    max_usd=PROBE_USD / len(PROBE_ARMS),
    max_attempts=1,
)
SCREEN = replace(
    MEDIUM,
    updates=500,
    checkpoint_every=25,
    seeds=(40903,),
    max_hours=None,
    max_usd=SCREEN_USD / (len(SCREEN_ARMS) + 1),
    max_attempts=1,
)


class Config(tla_trophy.Config):
    scene: SceneConfig | None = None
    separate_critic_clip: bool = False
    learning_rate_max: float | None = Field(default=None, gt=0)


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config, scene=config.scene)
    learning = base.learning.model_copy(
        update={
            "separate_critic_clip": config.separate_critic_clip,
            "learning_rate_max": config.learning_rate_max
            or base.learning.learning_rate_max,
        }
    )
    return base.model_copy(update={"learning": learning})


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


class ParityConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"


def check_parity(config: ParityConfig) -> None:
    import torch

    device = config.device
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Scene collection parity requires native CUDA BF16")
    hardware = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    with track(clocks=["checks"], config=config) as run:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-s",
                "tests/training/test_scene_self_play.py",
                "-k",
                f"stabilized_scene_collection_learner_parity and {device}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        receipt = (
            f"{hardware}, CUDA {torch.version.cuda}, Torch {torch.__version__}\n"
            f"{result.stdout}{result.stderr}"
        )
        (run.out / "collection-parity.txt").write_text(receipt)
        print(receipt, flush=True)
        result.check_returncode()
        run.log({"passed": 1}, checks=1)


def training_jobs(
    revision: str | None = None,
    stage: Literal["parity", "probe", "screen", "evaluate"] = "probe",
    screen_backbone: Literal["layernorm_relu", "rmsnorm_swiglu"] = "layernorm_relu",
    separate_critic_clip: bool = False,
    wide_learning_rate_max: float | None = None,
) -> list[TrainingJob[Config] | TrainingJob[ParityConfig]]:
    """Declare a parity run, the probe ladder, or the screen chosen after the probe."""
    if stage == "parity":
        return [
            TrainingJob(
                name="cuda-collection-parity",
                train=check_parity,
                config=ParityConfig(),
                smoke=ParityConfig(device="cpu"),
                seeds=(SEED,),
                repo=str(tla_trophy.ROOT),
                revision=revision,
                setup=machine_setup(" --extra dev"),
                extras=("dev",),
                resources=tla_trophy.DEFAULT_TRAINING_RESOURCES,
                max_hours=2.01,
                max_usd=PARITY_USD,
                max_attempts=2,
            )
        ]
    if stage == "evaluate":
        return []
    if stage == "probe":
        preset = PROBE
        arms = {
            name: Config(scene=scene, separate_critic_clip=name.endswith("-clip"))
            for name, scene in PROBE_ARMS.items()
        }
    else:
        preset = SCREEN
        arms = {
            name: Config(
                scene=replace(scene, backbone=screen_backbone),
                separate_critic_clip=separate_critic_clip,
                learning_rate_max=wide_learning_rate_max
                if scene.width == 384
                else None,
            )
            for name, scene in SCREEN_ARMS.items()
        }
        arms[CONTROL] = Config()
    jobs: list[TrainingJob[Config] | TrainingJob[ParityConfig]] = []
    for name, arm in arms.items():
        overrides = arm.model_dump(
            include={"scene", "separate_critic_clip", "learning_rate_max"}
        )
        if arm.scene is not None:
            validate_training_head_width(arm.scene.width, arm.scene.heads)
            # Combat edits require the v11 observation columns.
            overrides["combat_probe_every"] = 0
        jobs.append(
            tla_trophy.training_job(
                name,
                preset=preset,
                train=train,
                config=tla_trophy.preset_config(preset, Config, **overrides),
                smoke=tla_trophy.smoke_config(Config, **overrides),
                revision=revision,
            )
        )
    return jobs


def policy_checkpoints(state: ExperimentState, arm: str, seed: int) -> Checkpoints:
    runs = [run for run in state.runs if run.launch == arm and run.seed == seed]
    if len({run.line for run in runs}) > 1:
        raise ValueError(f"{arm} has multiple training lines for seed {seed}")
    if any(
        run.state in ("queued", "running") or run.allocation_phase == "stopped"
        for run in runs
    ):
        return Checkpoints()
    return Checkpoints(c for run in runs for c in run.checkpoints if c.role == "policy")


def endpoints(
    policies: dict[str, Checkpoints], target_update: int
) -> dict[str, CheckpointRecord]:
    """Find the latest update every arm actually saved within the training target."""
    saved = {
        arm: {
            c.at["updates"]: c
            for c in checkpoints
            if 0 < c.at.get("updates", 0) <= target_update
        }
        for arm, checkpoints in policies.items()
    }
    shared = set.intersection(*(set(by_update) for by_update in saved.values()))
    if not shared:
        return {}
    update = max(shared)
    return {arm: by_update[update] for arm, by_update in saved.items()}


def timed_checkpoints(
    policies: dict[str, Checkpoints], end: dict[str, CheckpointRecord]
) -> dict[str, CheckpointRecord]:
    """Use the fastest endpoint's active-time budget for the entire screen."""
    if not end:
        return {}
    budget = min(record.at.get("training_seconds", 0) for record in end.values())
    if budget <= 0:
        return {}
    return {
        arm: max(eligible, key=lambda c: (c.at["training_seconds"], c.at["updates"]))
        for arm, checkpoints in policies.items()
        if (
            eligible := [
                c
                for c in checkpoints
                if 0 < c.at.get("updates", 0) <= end[arm].at["updates"]
                and 0 < c.at.get("training_seconds", 0) <= budget
                and comparable_time(c.at["training_seconds"], budget)
            ]
        )
    }


def score_panels(
    population: held_out.Population,
    panels: dict[str, dict[str, CheckpointRecord]],
    pairs: list[tuple[str, str]],
    *,
    deals: int,
) -> tuple[Seating[held_out.Deal], ...]:
    """Give shared update/time match keys both tags so Etude plays them once."""
    scheduled: dict[tuple[str, str, str], Seating[held_out.Deal]] = {}
    native = trophy_heuristic(NATIVE)
    configs = [
        held_out.held_out_deal(population, i, precision="bf16") for i in range(deals)
    ]
    for panel, checkpoints in panels.items():
        for first, second in pairs:
            if first not in checkpoints or (
                second != NATIVE and second not in checkpoints
            ):
                continue
            candidate = checkpoint_player(checkpoints[first].ref)
            opponent = (
                native
                if second == NATIVE
                else checkpoint_player(checkpoints[second].ref)
            )
            family = second if second in (NATIVE, CONTROL) else "scene-duel"
            tags = (
                f"{population}-{panel}-{family}",
                f"{population}-{panel}-{first}-vs-{second}",
            )
            for i, config in enumerate(configs, start=1):
                name = f"{first}-vs-{second}-deal-{i}"
                key = name, candidate.key, opponent.key
                if key in scheduled:
                    earlier = scheduled[key]
                    scheduled[key] = earlier.model_copy(
                        update={"tags": (*earlier.tags, *tags)}
                    )
                else:
                    scheduled[key] = Seating(
                        name=f"{panel}-{name}",
                        players=(candidate, opponent),
                        config=config,
                        games=1,
                        seeds="one",
                        tags=tags,
                    )
    return tuple(scheduled.values())


def evaluation(
    name: str,
    population: held_out.Population,
    seats: tuple[Seating[held_out.Deal], ...],
    files: str,
    *,
    resources: Resources = DEFAULT_EVAL_RESOURCES,
    max_usd: Decimal = SCORING_USD_PER_STAGE / 2,
) -> EvalJob:
    from experiments.fdn_vs_fdn_tla import play_batch

    pools = held_out.corpus_input(population)
    return EvalJob(
        play_batch=play_batch,
        tournament=Benchmark(
            name=f"scene-stabilized-{name}-agents-v1",
            environment=Environment(
                name=f"scene-stabilized-{population}",
                files=files,
                config={
                    "pools": pools.sha256,
                    "heuristic_version": NATIVE,
                    "card_digest": managym.world_identity()["card_digest"],
                },
            ),
            seatings=seats,
            rollups=CARD_ROLLUPS,
        ),
        inputs=(pools,),
        setup=machine_setup(" --extra artifacts --extra evaluation"),
        extras=("artifacts", "evaluation"),
        # Keep each tournament in its own job so the worker can receive its schedule.
        environment=(Variable(name="MANABOT_SCENE_SCORING_SLOT", value=name),),
        resources=resources,
        max_usd=max_usd,
        max_attempts=1,
    )


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    probe = endpoints(
        {arm: policy_checkpoints(state, arm, SEED) for arm in PROBE_ARMS}, PROBE.updates
    )
    (screen_seed,) = SCREEN.seeds
    screen = {
        arm: policy_checkpoints(state, arm, screen_seed)
        for arm in (*SCREEN_ARMS, CONTROL)
    }
    end = endpoints(screen, SCREEN.updates)
    if not probe and not end:
        return []
    panels = {"updates": end, "time": timed_checkpoints(screen, end)}
    files = source_bundle_sha256(
        [*scoring_sources(), Path(held_out.__file__).resolve()]
    )
    jobs = []
    for population in held_out.POPULATIONS:
        seats = score_panels(
            population,
            {"probe": probe},
            [(arm, NATIVE) for arm in PROBE_ARMS],
            deals=32,
        )
        if seats:
            jobs.append(evaluation(f"{population}-probe", population, seats, files))
    program_arms = [
        name
        for name, config in SCREEN_ARMS.items()
        if (config.width, config.depth) == (PROBE_ANCHOR.width, PROBE_ANCHOR.depth)
    ]
    # The worker reply repeats both checkpoint references in neural head-to-heads.
    for name, pairs, max_usd in (
        ("tla-screen", [(arm, NATIVE) for arm in screen], SCORING_USD_PER_STAGE / 2),
        (
            "tla-screen-head-to-head",
            [(arm, CONTROL) for arm in program_arms],
            SCORING_USD_PER_STAGE / 4,
        ),
        (
            "tla-screen-board-head-to-head",
            [(arm, CONTROL) for arm in SCREEN_ARMS if arm not in program_arms],
            SCORING_USD_PER_STAGE / 4,
        ),
    ):
        seats = score_panels("tla", panels, pairs, deals=64)
        if seats:
            jobs.append(
                evaluation(
                    name,
                    "tla",
                    seats,
                    files,
                    resources=SCREEN_EVAL_RESOURCES,
                    max_usd=max_usd,
                )
            )

    selected = os.environ.get(FINALISTS, "")
    if selected:
        top = tuple(arm.strip() for arm in selected.split(","))
        if len(top) != 3 or len(set(top)) != 3 or not set(top) <= SCREEN_ARMS.keys():
            raise ValueError(f"{FINALISTS} must name three distinct Scene screen arms")
        if not end:
            raise ValueError(
                f"{FINALISTS} requires a shared saved update for the entire screen"
            )
        seats = score_panels("tla", panels, list(combinations(top, 2)), deals=64)
        jobs.append(
            evaluation(
                "tla-finalists", "tla", seats, files, resources=SCREEN_EVAL_RESOURCES
            )
        )
        for name, pairs in (
            ("fdn-screen", [(arm, NATIVE) for arm in (*top, CONTROL)]),
            ("fdn-screen-head-to-head", [(arm, CONTROL) for arm in top]),
        ):
            seats = score_panels("fdn", panels, pairs, deals=64)
            jobs.append(
                evaluation(
                    name,
                    "fdn",
                    seats,
                    files,
                    resources=SCREEN_EVAL_RESOURCES,
                    max_usd=SCORING_USD_PER_STAGE / 4,
                )
            )
    return jobs


def report() -> Report:
    return Report(
        title="Stabilized ScenePolicy on TLA and FDN",
        summary=(
            "W384l8-p4 led direct TLA play against v11 at 53.32% across both panels. "
            "W256l8-p4 led direct u500 play on FDN at 53.91%. "
            "Every direct interval reached or crossed parity."
        ),
        tier="experiment",
        verdict="inconclusive",
        tags=("scene", "training", "tla", "fdn"),
        revisit=("Repeat w256l8-p4 and v11-w384l8 on a second training seed.",),
        body=markdown_file("reports/tla_scene_stabilized.md"),
        clock="updates",
        baseline=CONTROL,
        score=Score(
            table="plays", value="score", unit="games", reference=0.5, range=(0, 1)
        ),
        evals=(
            *(
                Curve(
                    title=f"{population.upper()} probe vs {NATIVE}",
                    matches=Matches(tag=f"{population}-probe-{NATIVE}"),
                )
                for population in held_out.POPULATIONS
            ),
            *(
                Curve(
                    title=f"{population.upper()} at matched {panel} vs {opponent}",
                    matches=Matches(tag=f"{population}-{panel}-{opponent}"),
                )
                for population in held_out.POPULATIONS
                for panel in ("updates", "time")
                for opponent in (NATIVE, CONTROL)
            ),
            *(
                Curve(
                    title=f"TLA finalist duels at matched {panel}",
                    matches=Matches(tag=f"tla-{panel}-scene-duel"),
                )
                for panel in ("updates", "time")
            ),
        ),
        ml=(
            *ML,
            Series(
                title="Critic and program gradient norms",
                keys=(
                    "numerical/gradient_norm_before",
                    "numerical/gradient_norm_critic_readout",
                    "numerical/module_gradient_norm/transformer",
                ),
                unit="L2",
            ),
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
