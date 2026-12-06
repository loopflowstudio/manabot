"""Compare Scene capacity allocations with the standing v11 TLA trophy policy."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from decimal import ROUND_UP, Decimal
from functools import cache
from itertools import combinations
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import traceback
from typing import Literal

from etude.checkpoints import CheckpointRecord
from etude.eval.records import (
    Benchmark,
    Code,
    Environment,
    Match,
    Seating,
    checkpoint_player,
)
from etude.eval.result import Emit
from etude.jobs import EvalJob, ExperimentState, TrainingJob
from etude.report import Report, Series
from etude.spec import Variable
from pydantic import BaseModel, ConfigDict, Field, model_validator

from experiments import tla_scene_encoder_2x2, tla_scene_object_stats
from experiments.tla_scene_encoder_2x2 import fdn_input
from experiments.tla_scene_object_stats import deal_seatings, fdn_pools
from manabot.eval.batch_play import play_deals
from manabot.eval.pairing import PairingSpec
from manabot.eval.tla_trophy_deals import (
    Deal,
    filtered_pool_pairing,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.experiment.setup import machine_setup
from manabot.infra.config import validate_training_head_width
from manabot.infra.provenance import source_bundle_sha256
from manabot.recipes import tla_trophy
from manabot.recipes.tla_trophy_pools import (
    corpus_path,
    read_pools,
    unsupported_pool_cards,
)
from manabot.scene.config import SceneConfig
from manabot.training.loops.self_play import SelfPlay
from manabot.training.panels import ML, PERF
import managym

STUDY = "tla_scene_allocation"
SEED = 40902
NATIVE = "native-v4"
CONTROL = "v11-w384l8-control"
SCENES = {
    "scene-w160l8-p2": SceneConfig(160, 5, 8),
    "scene-w160l8-p6": SceneConfig(160, 5, 8, program_depth=6),
    "scene-w160l12-p4": SceneConfig(160, 5, 12, program_depth=4),
    "scene-w256l8-p4": SceneConfig(256, 4, 8, program_depth=4, mlp_mult=4),
    "scene-w384l8-p2-m4": SceneConfig(384, 6, 8, mlp_mult=4),
    "scene-w384l8-p6-m4": SceneConfig(384, 6, 8, program_depth=6, mlp_mult=4),
}
ARMS = (*SCENES, CONTROL)
TLA_ARENA = "tla-scene-allocation"
FDN_ARENA = f"{TLA_ARENA}-fdn"
TLA_DEALS = tuple(held_out_deal(index, precision="bf16") for index in range(64))
FDN_DEALS = tuple(
    deal.model_copy(update={"precision": "bf16"})
    for deal in tla_scene_object_stats.FDN_DEALS
)
SCORING_SELECTION = Path(__file__).with_name("tla_scene_allocation_scoring.json")
GAME_SECONDS = 300
SCREEN_UPDATES = 800
CHECKPOINT_EVERY = 100
TRAINING_HOURS = 11.5
GROUP_USD_PER_HOUR = Decimal("2.75")
STARTUP_HOURS = Decimal("0.25")  # RunPod startup allowance used in the quote.
SCORING_USD = Decimal("4.00")


class Config(tla_trophy.Config):
    arm: str
    device: Literal["cpu", "cuda"] = "cuda"
    updates: int = Field(default=SCREEN_UPDATES, ge=1)
    checkpoint_every: int = Field(default=CHECKPOINT_EVERY, ge=1)
    workers: int = Field(default=1, ge=1)
    threads: int = Field(default=1, ge=1)
    combat_probe_every: int = Field(default=0, ge=0)


class ParityProbeConfig(BaseModel):
    device: Literal["cpu", "cuda"] = "cuda"


def probe_parity(config: ParityProbeConfig) -> None:
    from etude.train.tracking import track

    from manabot.infra.provenance import engine_source_paths

    with track(config=config) as run:
        print(f"engine={source_bundle_sha256(engine_source_paths())}", flush=True)
        print(f"world={managym.world_identity()['card_digest']}", flush=True)
        failures = []
        for arm in ARMS:
            try:
                verify_cuda_parity(arm, device=config.device)
            except AssertionError:
                failures.append(arm)
                traceback.print_exc()
        run.log(
            {"passed": len(ARMS) - len(failures), "failed": len(failures)},
            arms=len(ARMS),
        )
        if failures:
            raise AssertionError(f"parity failed: {', '.join(failures)}")


def settings(config: Config) -> SelfPlay:
    scene = None if config.arm == CONTROL else SCENES[config.arm]
    return tla_trophy.settings(config, scene=scene)


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(
    revision: str = "HEAD",
    training_hours: float = TRAINING_HOURS,
    parity_probe: bool = False,
) -> list[TrainingJob[Config] | TrainingJob[ParityProbeConfig]]:
    """Quote and launch together so the attempt deadlines use grouped prices."""
    if not 0 < training_hours <= TRAINING_HOURS:
        raise ValueError(
            f"training-hours must be positive and at most {TRAINING_HOURS:g}"
        )
    setup = machine_setup(" --extra artifacts")
    if parity_probe:
        return [
            TrainingJob(
                name="blackwell-parity",
                train=probe_parity,
                config=ParityProbeConfig(),
                smoke=ParityProbeConfig(device="cpu"),
                setup=setup,
                repo=str(tla_trophy.ROOT),
                revision=revision,
                extras=("artifacts",),
                seeds=(SEED,),
                max_hours=0.25,
                max_usd=Decimal("0.50"),
                max_attempts=1,
            )
        ]
    slot_cap = (
        GROUP_USD_PER_HOUR * (Decimal(str(training_hours)) + STARTUP_HOURS) / len(ARMS)
    ).quantize(Decimal("0.01"), rounding=ROUND_UP)
    jobs: list[TrainingJob[Config] | TrainingJob[ParityProbeConfig]] = []
    for arm in ARMS:
        if (scene := SCENES.get(arm)) is not None:
            validate_training_head_width(scene.width, scene.heads)
        config = Config(arm=arm, rows=512 if arm == CONTROL else 256)
        smoke = tla_trophy.smoke_config(Config, arm=arm, rows=16, combat_probe_every=0)
        gate = (
            "uv run --no-sync python -c 'from experiments.tla_scene_allocation "
            f'import verify_cuda_parity; verify_cuda_parity("{arm}")\'\n'
        )
        jobs.append(
            TrainingJob(
                name=f"{arm}-u{SCREEN_UPDATES}",
                train=train,
                config=config,
                smoke=smoke,
                setup=setup + gate,
                repo=str(tla_trophy.ROOT),
                revision=revision,
                inputs=(tla_trophy.corpus_input(),),
                extras=("artifacts",),
                environment=tuple(
                    Variable(name=name, value="1")
                    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")
                ),
                seeds=(SEED,),
                max_hours=training_hours,
                max_usd=slot_cap,
                max_attempts=4,
            )
        )
    return jobs


def verify_cuda_parity(arm: str, *, device: Literal["cpu", "cuda"] = "cuda") -> None:
    """Run the real training forwards on fixture rows, without playing a game."""
    import numpy as np
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from manabot.backends.torch.arrays import on_device
    from manabot.backends.torch.collection import CollectionSession
    from manabot.backends.torch.learner import Learner
    from manabot.backends.torch.rl import policy_logs
    from manabot.backends.torch.runtime import (
        create_policy,
        create_scene_policy,
        scoped,
    )
    from manabot.env.observation import ObservationSpace
    from manabot.infra.profiler import Profiler
    from manabot.policy.inference import InferenceLayout
    from manabot.policy.spans import ObservationSelection
    from manabot.scene.checkpoint import training_input
    from manabot.scene.rows import SceneSpace
    from manabot.training.learning import Precision
    from manabot.training.scene_collection_check import (
        PARITY_REGROUP,
        assert_grouping_parity,
        assert_scene_parity,
        report_critic_roundoff,
    )
    from manabot.verify.choice_inputs import encode
    from manabot.verify.text_observation import priority_root

    precision: Precision = "bf16" if device == "cuda" else "float32"
    atol = 2e-3 if device == "cuda" else 1e-6
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Scene allocation training requires CUDA BF16")
        print(
            f"{arm}: {torch.cuda.get_device_name()} capability={torch.cuda.get_device_capability()}",
            flush=True,
        )
    attention = (
        sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        if device == "cuda" and arm != CONTROL
        else nullcontext()
    )
    with scoped(1, precision, device), attention:
        if device == "cuda":
            assert not torch.backends.cudnn.allow_tf32
        torch.manual_seed(609)
        if arm != CONTROL:
            scene = SCENES[arm]
            space = SceneSpace.from_config(
                tla_trophy.trophy_observation(), card_frames=scene.card_frames
            )
            with TemporaryDirectory() as directory:
                policy = create_scene_policy(space, scene)
                print(
                    f"{arm}: training_input={training_input(scene, policy.vocabulary)}",
                    flush=True,
                )
                assert_scene_parity(
                    policy,
                    device,
                    precision,
                    atol,
                    Path(directory),
                    regroup=PARITY_REGROUP,
                )
        else:
            model = tla_trophy.stabilized_w384l8()
            space = ObservationSpace(tla_trophy.trophy_observation())
            learner = Learner(
                create_policy(space, model),
                device,
                minibatch_rows=16,
                execution_rows=16,
                precision=precision,
            )
            agent = learner.agent
            views = (
                priority_root(("Opt", "Unsummon"), ("Island", "Island", "Hill Giant")),
                priority_root(
                    ("Gray Ogre", "Lightning Bolt"),
                    ("Mountain", "Mountain", "Mountain"),
                ),
            )
            rows = ObservationSelection(
                space,
                tuple(
                    coordinate
                    for view in views
                    for coordinate in encode(
                        view.decision_observation(), space
                    ).coordinates
                ),
            )
            assert len(rows) == 2
            rows = rows.select(np.tile([1, 0], 8))
            layout = InferenceLayout.fastest(device, model.attention_on, rows=256)
            session = CollectionSession(
                device=device, seed=SEED, precision=precision, layout=layout
            )
            with session.scope(agent) as collection:
                sampled = collection.sample(rows, Profiler())
            full = on_device(agent.prepare_admitted(rows, layout=layout), device)
            subset = on_device(
                agent.prepare_admitted(
                    rows.select(np.asarray(PARITY_REGROUP)), layout=layout
                ),
                device,
            )
            with learner.forward_precision():
                logits, values = agent.forward_distribution(full)
                subset_logits, subset_values = agent.forward_distribution(subset)
            label = f"{arm} {device} {precision}"
            if precision == "bf16":
                report_critic_roundoff(
                    agent.forward_distribution,
                    full,
                    subset,
                    values,
                    subset_values,
                    label=label,
                )
            for prepared, outputs, regroup in (
                (full, (logits, values), ()),
                (subset, (subset_logits, subset_values), PARITY_REGROUP),
            ):
                group_logits, group_values = outputs
                legal = prepared.legal
                assert_grouping_parity(
                    sampled,
                    policy_logs(group_logits.float(), legal, check_numerics=True),
                    group_values,
                    legal,
                    label=f"{label} {'regrouped' if regroup else 'full'}",
                    atol=atol,
                    precision=precision,
                    regroup=regroup,
                )


@cache
def certify_tla_panel() -> None:
    training = {tla_trophy.deck(pool).identity for pool in tla_trophy.playable("train")}
    pools = read_pools(corpus_path(), tla_trophy.corpus_input().sha256, "held_out")
    for deal in TLA_DEALS:
        for position in (deal.first, deal.second):
            pool = pools[position]
            if (
                unsupported_pool_cards(pool)
                or tla_trophy.deck(pool).identity in training
            ):
                raise ValueError(
                    f"TLA held-out deal {deal.seed} cannot admit pool {pool.id}"
                )


def tla_pairing(match: Match[Deal]) -> PairingSpec:
    return replace(
        held_out_pairing(
            Deal.model_validate(match.config),
            corpus_path(),
            tla_trophy.corpus_input().sha256,
            arena=TLA_ARENA,
        ),
        game_seconds=GAME_SECONDS,
    )


def fdn_pairing(match: Match[Deal]) -> PairingSpec:
    source = fdn_input()
    directory = os.environ.get("ETUDE_INPUTS_DIR")
    path = (
        Path(directory) / source.name
        if directory
        else tla_scene_object_stats.FDN_CORPUS
    )
    return replace(
        filtered_pool_pairing(
            Deal.model_validate(match.config),
            fdn_pools(path),
            source.sha256,
            arena=FDN_ARENA,
        ),
        game_seconds=GAME_SECONDS,
    )


def play_tla(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, tla_pairing, device="cuda", replay_workers=2)


def play_fdn(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    play_deals(matches, emit, fdn_pairing, device="cuda", replay_workers=2)


def trained_checkpoints(
    state: ExperimentState, selected_runs: dict[str, str] | None = None
) -> dict[str, dict[int, CheckpointRecord]]:
    roster = (
        ARMS
        if selected_runs is None
        else tuple(arm for arm in ARMS if arm in selected_runs)
    )
    pinned = (
        None
        if selected_runs is None
        else {address: arm for arm, address in selected_runs.items()}
    )
    runs = {}
    for run in state.runs:
        arm = run.launch if pinned is None else pinned.get(run.address)
        if arm is None or arm not in roster or run.seed != SEED:
            continue
        if arm in runs:
            raise ValueError(
                f"ambiguous run for {arm}@{SEED}; pin its exact address in runs"
            )
        runs[arm] = run
    # Do not admit a moving endpoint. A capped, stopped run retains its milestones.
    if set(runs) != set(roster) or any(
        run.state in {"queued", "running"} for run in runs.values()
    ):
        return {}
    return {
        arm: {
            int(record.at["updates"]): record
            for record in runs[arm].checkpoints
            if record.role == "policy"
            and record.name.endswith("-raw.safetensors")
            and record.artifact.sha256
            and record.at.get("updates", 0) > 0
            and record.at.get("training_seconds", 0) > 0
        }
        for arm in roster
    }


def equal_time(
    lines: dict[str, dict[int, CheckpointRecord]],
) -> dict[str, CheckpointRecord]:
    endpoints = [
        max(record.at["training_seconds"] for record in line.values())
        for line in lines.values()
        if line
    ]
    if not endpoints:
        return {}
    budget = min(endpoints)
    selected = {}
    for arm, line in lines.items():
        eligible = [
            record
            for record in line.values()
            if record.at["training_seconds"] <= budget
        ]
        if eligible:
            selected[arm] = max(eligible, key=lambda record: record.at["updates"])
            at = selected[arm].at
            print(
                f"{arm}: u{at['updates']:g}, {at['training_seconds']:.1f}s active, {budget - at['training_seconds']:.1f}s undershoot"
            )
        else:
            print(f"{arm}: no trained checkpoint by {budget:.1f}s active")
    return selected


def equal_update(
    lines: dict[str, dict[int, CheckpointRecord]],
) -> dict[str, CheckpointRecord]:
    if not lines:
        return {}
    common = set.intersection(*(set(line) for line in lines.values()))
    return {arm: line[max(common)] for arm, line in lines.items()} if common else {}


def endpoint_seatings(
    stage: str,
    selected: dict[str, CheckpointRecord],
    deals: Sequence[Deal],
    native: Code,
) -> list[Seating[Deal]]:
    players = {
        arm: checkpoint_player(selected[arm].ref) for arm in ARMS if arm in selected
    }
    return [
        seat
        for arm, rival in (
            *((arm, NATIVE) for arm in players),
            *(
                (arm, CONTROL)
                for arm in players
                if arm != CONTROL and CONTROL in players
            ),
            *combinations((arm for arm in players if arm != CONTROL), 2),
        )
        for seat in deal_seatings(
            f"{stage}-{arm}-vs-{rival}",
            players[arm],
            native if rival == NATIVE else players[rival],
            deals,
        )
    ]


class ScoringSelection(BaseModel):
    """Choose one stage per quote without changing scored match identities."""

    model_config = ConfigDict(extra="forbid")

    stage: Literal["equal-time", "equal-update", "trajectory-native", "fdn-top"] = (
        "equal-time"
    )
    checkpoints: dict[str, str] = Field(default_factory=dict)
    finalists: tuple[str, ...] = ()
    runs: dict[str, str] | None = None
    rationale: str = ""
    max_hours: float = Field(default=3.5, gt=0)
    max_usd: Decimal = Field(default=SCORING_USD, gt=0)

    @model_validator(mode="after")
    def validate_roster(self) -> "ScoringSelection":
        if self.runs is not None and (
            CONTROL not in self.runs
            or len(self.runs) < 2
            or not self.runs.keys() <= set(ARMS)
            or len(set(self.runs.values())) != len(self.runs)
            or any(not address.strip() for address in self.runs.values())
        ):
            raise ValueError(
                "runs must pin distinct addresses for v11 and at least one Scene arm"
            )
        return self


def scoring_selection() -> ScoringSelection:
    return (
        ScoringSelection.model_validate_json(SCORING_SELECTION.read_bytes())
        if SCORING_SELECTION.exists()
        else ScoringSelection()
    )


def fdn_finalists(
    selection: ScoringSelection,
    equal_time_records: dict[str, CheckpointRecord],
) -> dict[str, CheckpointRecord]:
    finalists = set(selection.finalists)
    hashes = {arm: record.artifact.sha256 for arm, record in equal_time_records.items()}
    if (
        not selection.rationale.strip()
        or len(finalists) != len(selection.finalists)
        or len(finalists) not in (2, 3)
        or not finalists <= (hashes.keys() - {CONTROL})
        or hashes != selection.checkpoints
    ):
        raise ValueError(
            "FDN needs two or three Scene finalists and every scored TLA equal-time cohort digest"
        )
    return {
        arm: record
        for arm, record in equal_time_records.items()
        if arm == CONTROL or arm in finalists
    }


def eval_jobs(state: ExperimentState) -> list[EvalJob]:
    from experiments.tla_scene_allocation import play_fdn, play_tla

    selection = scoring_selection()
    lines = trained_checkpoints(state, selection.runs)
    if not lines or not all(lines.values()):
        return []
    missing = tuple(arm for arm in ARMS if arm not in lines)
    if missing:
        print(
            f"Partial allocation screen: {', '.join(lines)}; contrasts with {', '.join(missing)} unavailable"
        )
    stage = selection.stage
    fdn = stage == "fdn-top"
    arena = FDN_ARENA if fdn else TLA_ARENA
    native = trophy_heuristic(NATIVE)
    certify_tla_panel()
    match stage:
        case "equal-time":
            timed = equal_time(lines)
            if timed.keys() != lines.keys():
                return []
            seats = endpoint_seatings(stage, timed, TLA_DEALS, native)
        case "equal-update":
            seats = endpoint_seatings(stage, equal_update(lines), TLA_DEALS, native)
        case "trajectory-native":
            shared = set.intersection(*(set(line) for line in lines.values()))
            seats = [
                seat
                for arm, line in lines.items()
                for update in range(
                    CHECKPOINT_EVERY, SCREEN_UPDATES + 1, CHECKPOINT_EVERY
                )
                if update in shared
                for seat in deal_seatings(
                    f"trajectory-{arm}-u{update}-vs-{NATIVE}",
                    checkpoint_player(line[update].ref),
                    native,
                    TLA_DEALS[:32],
                )
            ]
        case "fdn-top":
            timed = equal_time(lines)
            if timed.keys() != lines.keys():
                return []
            seats = endpoint_seatings(
                stage, fdn_finalists(selection, timed), FDN_DEALS, native
            )
    if not seats:
        return []
    source = fdn_input() if fdn else tla_trophy.corpus_input()
    sources = [
        *scoring_sources(),
        Path(__file__).resolve(),
        Path(tla_scene_object_stats.__file__).resolve(),
    ]
    if fdn:
        sources.append(Path(tla_scene_encoder_2x2.__file__).resolve())
    environment = Environment(
        name=arena,
        files=source_bundle_sha256(sources),
        config={
            "pools": source.sha256,
            "deals": [deal.seed for deal in (FDN_DEALS if fdn else TLA_DEALS)],
            "heuristic_version": NATIVE,
            "card_digest": managym.world_identity()["card_digest"],
            "game_seconds": GAME_SECONDS,
            "precision": "bf16",
            "device": "cuda",
            "replay_workers": 2,
        },
    )
    setup = machine_setup(" --extra artifacts --extra evaluation")
    return [
        EvalJob(
            play_batch=play_fdn if fdn else play_tla,
            workers=1,
            tournament=Benchmark(
                name=f"{TLA_ARENA}{'-partial' if missing else ''}-{stage}",
                environment=environment,
                seatings=tuple(
                    seat.model_copy(
                        update={
                            "tags": (*seat.tags, *(f"omits-{arm}" for arm in missing))
                        }
                    )
                    if missing
                    else seat
                    for seat in seats
                ),
            ),
            inputs=(source,),
            setup=setup,
            extras=("artifacts", "evaluation"),
            max_hours=selection.max_hours,
            max_usd=selection.max_usd,
            max_attempts=1,
        )
    ]


def report() -> Report:
    return Report(
        clock="updates",
        evals=(),
        ml=(
            *ML,
            *(
                Series(
                    title=f"Scene module {measure} norms",
                    keys=tuple(
                        f"numerical/module_{measure}_norm/{module}"
                        for module in (
                            "transformer",
                            "program_norm",
                            "blocks",
                            "words",
                            "score",
                            "value",
                        )
                    ),
                    scale="log",
                    unit="L2",
                )
                for measure in ("parameter", "gradient")
            ),
        ),
        perf=PERF,
    )
