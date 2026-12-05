"""Compare Scene capacity allocations with the standing v11 TLA trophy policy."""

from collections.abc import Sequence
from contextlib import nullcontext
from dataclasses import replace
from decimal import Decimal
from functools import cache
from itertools import combinations
import os
from pathlib import Path
from shlex import quote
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
    Version,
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
from manabot.infra.config import ModelConfig, validate_training_model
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
PAID_REVISION = "d753675b26cfed77d819617a5b7582aeeb0bcd18"
PAID_CARDS = "4b96470d1c48fd7a1fc6f2f39dcc6a0c04f9d7d07e38b968f365842655a441ac"
PAID_SCORER_FILES = {
    TLA_ARENA: "a4b83e7a12b40723508023c606daacf7357f18e5a13fd9ad48ad92a559341c3f",
    FDN_ARENA: "a026d5eeadb96017ddcaa9aed4b44bc28cc23a5a1e3973ef6d94fc8c970c36b2",
}
PAID_NATIVE_FILES = "3960430602d95c092770c6430370c8ba547480ee47dbdc8018de89764f078301"
GAME_SECONDS = 300
TRAINING_SLOT_USD = Decimal("2.28")
SCORING_USD = Decimal("4.00")


class Config(tla_trophy.Config):
    arm: str
    device: Literal["cpu", "cuda"] = "cuda"
    updates: int = Field(default=800, ge=1)
    checkpoint_every: int = Field(default=100, ge=1)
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


def scene_model(scene: SceneConfig) -> ModelConfig:
    return validate_training_model(
        tla_trophy.stabilized_w384l8().model_copy(
            update={
                "hidden_dim": scene.width,
                "num_attention_heads": scene.heads,
                "attention_layers": scene.depth,
                "attention_feedforward_dim": (scene.mlp_mult or scene.heads)
                * scene.width,
            }
        )
    )


def settings(config: Config) -> SelfPlay:
    base = tla_trophy.settings(config)
    if config.arm == CONTROL:
        return base
    scene = SCENES[config.arm]
    assert base.game_errors is not None
    return SelfPlay.model_validate(
        dict(base)
        | {
            "model": scene_model(scene),
            "scene": scene,
            "collection_rows": config.rows,
            "checkpoint_learner": False,
            "game_errors": base.game_errors.model_copy(
                update={"unreadable_threshold": 0.01}
            ),
        }
    )


def train(config: Config) -> None:
    tla_trophy.train_settings(settings(config), config)


def training_jobs(
    revision: str = "HEAD",
    training_hours: float = 12.5,
    parity_probe: bool = False,
) -> list[TrainingJob[Config] | TrainingJob[ParityProbeConfig]]:
    """Pass the lease-derived window from the preflight to quote and queue."""
    if scoring_selection().revision is not None:
        return []
    if not 0 < training_hours <= 15:
        raise ValueError("training-hours must be positive and at most 15")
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
    jobs: list[TrainingJob[Config] | TrainingJob[ParityProbeConfig]] = []
    for arm in ARMS:
        if arm in SCENES:
            scene_model(SCENES[arm])
        config = Config(arm=arm, rows=512 if arm == CONTROL else 256)
        smoke = tla_trophy.smoke_config(Config, arm=arm, rows=16, combat_probe_every=0)
        gate = (
            "uv run --no-sync python -c 'from experiments.tla_scene_allocation "
            f'import verify_cuda_parity; verify_cuda_parity("{arm}")\'\n'
        )
        jobs.append(
            TrainingJob(
                name=arm,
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
                max_usd=TRAINING_SLOT_USD,
                max_attempts=1,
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
    from manabot.training.scene_collection_check import assert_scene_parity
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
                    regroup=(13, 3, 8, 1, 15),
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
            layout = InferenceLayout.fastest(device, model.attention_on, rows=256)
            session = CollectionSession(
                device=device, seed=SEED, precision=precision, layout=layout
            )
            with session.scope(agent) as collection:
                sampled = collection.sample(rows, Profiler())
            prepared = on_device(agent.prepare_admitted(rows, layout=layout), device)
            with torch.no_grad(), learner.forward_precision():
                logits, values = agent.forward_distribution(prepared)
            legal = prepared.legal
            logs = policy_logs(logits.float(), legal, check_numerics=True)
            np.testing.assert_allclose(
                sampled.log_probabilities[legal.cpu()],
                logs[legal].cpu(),
                atol=atol,
                rtol=0,
            )
            np.testing.assert_allclose(
                sampled.values, values.float().flatten().cpu(), atol=atol, rtol=0
            )
            print(
                f"{arm}: {device} {precision} collection and learner agree on {len(rows)} rows",
                flush=True,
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
    require_local_scoring()
    play_deals(matches, emit, tla_pairing, device="cuda", replay_workers=2)


def play_fdn(matches: Sequence[Match[Deal]], emit: Emit[Deal]) -> None:
    require_local_scoring()
    play_deals(matches, emit, fdn_pairing, device="cuda", replay_workers=2)


def trained_checkpoints(
    state: ExperimentState, selected_runs: dict[str, str] | None = None
) -> dict[str, dict[int, CheckpointRecord]]:
    roster = (
        ARMS
        if selected_runs is None
        else tuple(arm for arm in ARMS if arm in selected_runs)
    )
    runs = {}
    for run in state.runs:
        if run.launch not in roster or run.seed != SEED:
            continue
        if selected_runs is not None and run.address != selected_runs[run.launch]:
            continue
        if run.launch in runs:
            raise ValueError(
                f"ambiguous run for {run.launch}@{SEED}; pin its exact address in runs"
            )
        runs[run.launch] = run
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
    revision: str | None = None
    rationale: str = ""
    max_hours: float = Field(default=3.5, gt=0)
    max_usd: Decimal = Field(default=SCORING_USD, gt=0)

    @model_validator(mode="after")
    def validate_roster(self) -> "ScoringSelection":
        if self.revision is not None and (
            self.revision != PAID_REVISION or self.runs is None
        ):
            raise ValueError(
                "paid scoring needs the paid revision and explicit run pins"
            )
        if self.runs is not None and (
            CONTROL not in self.runs
            or len(self.runs) < 2
            or not self.runs.keys() <= set(ARMS)
            or any(not address.strip() for address in self.runs.values())
        ):
            raise ValueError("runs must pin v11 and at least one named Scene arm")
        return self


def scoring_selection() -> ScoringSelection:
    return (
        ScoringSelection.model_validate_json(SCORING_SELECTION.read_bytes())
        if SCORING_SELECTION.exists()
        else ScoringSelection()
    )


def require_local_scoring() -> None:
    # Local evaluation invokes this callable without switching source or running
    # setup. The launcher loads the original callbacks in the paid archive.
    if scoring_selection().revision is not None:
        raise RuntimeError("Use the launcher for the paid scoring cohort")


def paid_scoring_setup(environment: Environment) -> str:
    """Verify the worker's extracted source and loaded catalog before playing."""
    fdn = environment.name == FDN_ARENA
    # The paid archive predates this declaration. Call its original helpers and
    # omit historical source paths that do not exist in that archive.
    check = f"""\
from pathlib import Path
from experiments import tla_scene_allocation as runtime

arena = {environment.name!r}
files = [*runtime.scoring_sources(), Path(runtime.__file__).resolve(),
         Path(runtime.tla_scene_object_stats.__file__).resolve()]
if {fdn!r}:
    files.append(Path(runtime.tla_scene_encoder_2x2.__file__).resolve())
version = runtime.trophy_heuristic(runtime.NATIVE).version
actual = (version.commit, runtime.source_bundle_sha256(p for p in files if p.is_file()),
          runtime.managym.world_identity()["card_digest"], version.source)
expected = {(PAID_REVISION, environment.files, environment.config["card_digest"], PAID_NATIVE_FILES)!r}
if actual != expected:
    raise SystemExit(f"{{arena}} paid scoring mismatch: got {{actual}}, expected {{expected}}")
if not {fdn!r}:
    runtime.certify_tla_panel()
print(f"{{arena}} paid scoring runtime verified: {{actual}}")
"""
    return f"uv run --no-sync python -c {quote(check)}\n"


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
    if selection.revision is None:
        certify_tla_panel()
    else:
        native = native.model_copy(
            update={"version": Version(commit=PAID_REVISION, source=PAID_NATIVE_FILES)}
        )
    match stage:
        case "equal-time":
            timed = equal_time(lines)
            if timed.keys() != lines.keys():
                return []
            seats = endpoint_seatings(stage, timed, TLA_DEALS, native)
        case "equal-update":
            seats = endpoint_seatings(stage, equal_update(lines), TLA_DEALS, native)
        case "trajectory-native":
            seats = [
                seat
                for arm, line in lines.items()
                for update in (200, 400, 600, 800)
                if update in line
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
        files=PAID_SCORER_FILES[arena]
        if selection.revision
        else source_bundle_sha256(sources),
        config={
            "pools": source.sha256,
            "deals": [deal.seed for deal in (FDN_DEALS if fdn else TLA_DEALS)],
            "heuristic_version": NATIVE,
            "card_digest": PAID_CARDS
            if selection.revision
            else managym.world_identity()["card_digest"],
            "game_seconds": GAME_SECONDS,
            "precision": "bf16",
            "device": "cuda",
            "replay_workers": 2,
        },
    )
    setup = machine_setup(" --extra artifacts --extra evaluation")
    if selection.revision:
        setup += paid_scoring_setup(environment)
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
            revision=selection.revision,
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
