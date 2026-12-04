"""Measure full paired evaluations on the fixed held-out TLA trophy deals.

One invocation measures one device and runner. It retains the ordinary arena
evidence and a summary of completed games, loader batching and wall time.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import partial
from importlib.metadata import version
import json
from math import ceil
import os
from pathlib import Path
import platform
import time
from uuid import uuid4

from etude.checkpoints import CheckpointRef
from etude.eval.records import Environment, Match, checkpoint_player
from etude.eval.resources import detect_accelerator
from etude.eval.result import Emit, Result, Tables
from etude.eval.tournament import evaluating
from etude.records import ArtifactRef
from pydantic import BaseModel, TypeAdapter

from experiments.mana_taps import OBSERVATION
from experiments.tla_frontier import model
from manabot.env.observation import ObservationSpace
from manabot.eval.agent_loader import (
    EVAL_DEVICES,
    EvalTarget,
    load_with_precision,
    resolve_eval_precision,
    select_device,
    validate_eval_precision,
)
from manabot.eval.agents import PolicyCache, scalar_players
from manabot.eval.batch_play import BatchReport, play_deals
from manabot.eval.pairing import PairingSpec, play_pairing
from manabot.eval.results import EvaluationRow
from manabot.eval.tla_trophy_deals import (
    Deal,
    held_out_deal,
    held_out_pairing,
    scoring_sources,
    trophy_heuristic,
)
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS
from manabot.eval.workers import (
    cuda_memory_bytes,
    eval_workers,
    recommended_workers,
    usable_cpus,
)
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.infra.profiler import ForwardMetrics
from manabot.infra.provenance import source_bundle_sha256
from manabot.policy.checkpoint import read_container
from manabot.policy.inference import InferenceProfile
from manabot.recipes.tla_trophy_pools import corpus_input, corpus_path, read_pools
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision
import managym

ARENA = "eval-throughput"
RANDOM_SEED = 1
SLOTS_ENV = "MANABOT_EVAL_THROUGHPUT_SLOTS"
REPLAY_WORKERS_ENV = "MANABOT_EVAL_THROUGHPUT_REPLAY_WORKERS"


def random_checkpoint(
    path: Path, width: int, heads: int = 8, *, template: Path | None = None
) -> None:
    """Generate seeded weights, optionally keeping another policy's input contract."""
    import torch

    from manabot.backends.torch.checkpoint import save_checkpoint
    from manabot.backends.torch.policy import ActorCritic

    torch.manual_seed(RANDOM_SEED)
    if template is None:
        space, config, readings = ObservationSpace(OBSERVATION), model("w160l8"), None
    else:
        source = read_container(template)
        space, config, readings = source.space, source.model, source.readings
    policy = ActorCritic(
        space,
        config.model_copy(update={"hidden_dim": width, "num_attention_heads": heads}),
        readings=readings,
    )
    save_checkpoint(policy, space, path, player_configs=None)


def checkpoint_ref(path: Path, experiment: str) -> CheckpointRef:
    path = path.resolve(strict=True)
    digest = file_sha256(path)
    return CheckpointRef(
        experiment=experiment,
        job="policy",
        seed=None,
        role="policy",
        name=digest,
        artifact=ArtifactRef(
            uri=path.as_uri(), sha256=digest, size_bytes=path.stat().st_size
        ),
    )


def verified_corpus_sha256(count: int) -> str:
    source = corpus_input()
    max_deals = len(read_pools(corpus_path(), source.sha256, "held_out")) // 2
    if count > max_deals:
        raise ValueError(f"--deals must be at most {max_deals} for this corpus")
    return source.sha256


def trophy_matches(
    ref: CheckpointRef, count: int, precision: EvalPrecision = "float32"
) -> list[Match]:
    candidate = checkpoint_player(ref)
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    return [
        Match(players=(candidate, heuristic), config=held_out_deal(i, precision))
        for i in range(count)
    ]


def sweep_pairing_spec(match: Match) -> PairingSpec:
    return held_out_pairing(
        Deal.model_validate(match.config),
        corpus_path(),
        corpus_input().sha256,
        arena=ARENA,
    )


def local_pairings(matches: Sequence[Match]) -> dict[str, PairingSpec]:
    """Prepare the deck pairings before timing gameplay."""
    return {match.key: sweep_pairing_spec(match) for match in matches}


def completed_games(match: Match, result: Result) -> int:
    plays = [row for row in result.tables["plays"] if row["seat"] == 0]
    if len(plays) != 4 or any(not row["valid"] for row in plays):
        failures = [row["failure"] for row in plays if not row["valid"]]
        raise ValueError(
            f"deal {match.key} did not complete all four games: {failures}"
        )
    return len(plays)


@dataclass(frozen=True)
class ManagedWave:
    worker: str
    device: EvalTarget
    report: BatchReport


def play_sweep(matches: Sequence[Match], emit: Emit) -> None:
    """Play a worker assignment and retain its vector counters."""
    report = play_deals(
        matches,
        emit,
        sweep_pairing_spec,
        slots=int(os.environ.get(SLOTS_ENV, VECTOR_SLOTS)),
        replay_workers=int(os.environ.get(REPLAY_WORKERS_ENV, REPLAY_WORKERS)),
    )
    worker = os.environ.get("ETUDE_EVAL_WORKER_INDEX", str(os.getpid()))
    wave = ManagedWave(worker, select_device(), report)
    path = Path(os.environ["ETUDE_OUTPUT_DIR"]) / "workers" / f"{uuid4().hex}.json"
    path.parent.mkdir(exist_ok=True)
    atomic_json(path, TypeAdapter(ManagedWave).dump_python(wave, mode="json"))


def managed_reports(out: Path, deals: int) -> tuple[EvalTarget, list[BatchReport]]:
    adapter = TypeAdapter(ManagedWave)
    workers: dict[str, list[BatchReport]] = {}
    devices: set[EvalTarget] = set()
    for path in sorted((out / "workers").glob("*.json")):
        wave = adapter.validate_json(path.read_bytes())
        workers.setdefault(wave.worker, []).append(wave.report)
        devices.add(wave.device)
    if sum(report.matches for waves in workers.values() for report in waves) != deals:
        raise RuntimeError(
            "Etude worker reports do not account for all scheduled deals"
        )
    if len(devices) != 1:
        raise RuntimeError(f"Etude workers used different devices: {sorted(devices)}")
    reports = [
        BatchReport(
            matches=sum(report.matches for report in waves),
            seconds=sum(report.seconds for report in waves),
            play_seconds=sum(report.play_seconds for report in waves),
            load_seconds=sum(report.load_seconds for report in waves),
            forward_seconds=sum(report.forward_seconds for report in waves),
            forward_rows=tuple(
                rows for report in waves for rows in report.forward_rows
            ),
            process_peak_rss_bytes=max(
                report.process_peak_rss_bytes for report in waves
            ),
            inference=tuple(sample for report in waves for sample in report.inference),
        )
        for _, waves in sorted(workers.items())
    ]
    return devices.pop(), reports


def select_managed_device(device: EvalTarget | None) -> EvalTarget:
    """Resolve precision against the same checkpoint lane Etude will open."""
    detected = detect_accelerator()
    lane = detected if detected in ("cuda", "metal") else "cpu"
    allowed = ("mlx", "mps") if lane == "metal" else (lane,)
    if device is not None and device not in allowed:
        raise ValueError(
            f"--device {device} is outside Etude's {lane} lane "
            f"(expected {' or '.join(allowed)})"
        )
    return select_device(device, etude_device=lane)


def throughput_environment(corpus_sha256: str, precision: EvalPrecision) -> Environment:
    return Environment(
        name=ARENA,
        files=source_bundle_sha256([*scoring_sources(), Path(__file__).resolve()]),
        config={
            "pools": corpus_sha256,
            "heuristic_version": HEURISTIC_VERSION,
            "card_digest": managym.world_identity()["card_digest"],
            "precision": precision,
        },
    )


def run_managed(
    matches: Sequence[Match],
    out: Path,
    *,
    device: EvalTarget | None,
    precision: EvalPrecision,
    slots: int,
    replay_workers: int,
) -> tuple[float, Path]:
    # Spawned workers import the callback by name even when this CLI is __main__.
    from experiments.eval_throughput import play_sweep

    environment = throughput_environment(
        verified_corpus_sha256(len(matches)), precision
    )
    overrides = {
        SLOTS_ENV: str(slots),
        REPLAY_WORKERS_ENV: str(replay_workers),
        "MANABOT_EVAL_DEVICE": device,
    }
    previous = {key: os.environ.get(key) for key in overrides}
    started = time.perf_counter()
    try:
        for key, value in overrides.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
        with evaluating(
            environment, experiment=ARENA, matches=matches, directory=out / "etude"
        ) as active:
            result = active.play_batch(play_sweep)
            run = active.files.root
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    if result.played != len(matches):
        raise RuntimeError(f"Etude played {result.played} of {len(matches)} deals")
    return time.perf_counter() - started, run


@dataclass(frozen=True)
class ScalarTiming:
    seconds: float
    forward_seconds: float
    forward_rows: list[int]


def run_scalar(
    matches: Sequence[Match],
    *,
    device: EvalTarget,
) -> ScalarTiming:
    specs = local_pairings(matches)
    metrics = ForwardMetrics()
    policies = PolicyCache(partial(load_with_precision, device=device, metrics=metrics))
    # Preload the fixed participants before opening the timing window.
    scalar_players(
        matches[0], precision=specs[matches[0].key].precision, policies=policies
    )
    started = time.perf_counter()
    for match in matches:
        result = play_pairing(match, specs[match.key], policies=policies)
        completed_games(match, result)
    return ScalarTiming(
        time.perf_counter() - started, metrics.forward_seconds, [1] * metrics.calls
    )


def run_vector(
    matches: Sequence[Match],
    out: Path,
    *,
    device: EvalTarget,
    workers: int,
    slots: int,
    replay_workers: int,
    profile: InferenceProfile = InferenceProfile.PADDED,
    profile_inference: bool = False,
) -> tuple[float, list[BatchReport]]:
    specs = local_pairings(matches)
    failures: list[tuple[str, Exception]] = []
    games = 0

    def emit(match: Match, outcome: Tables | Result | Exception) -> None:
        nonlocal games
        if isinstance(outcome, Exception):
            failures.append((match.key, outcome))
        else:
            try:
                games += completed_games(
                    match, outcome if isinstance(outcome, Result) else Result(outcome)
                )
            except ValueError as error:
                failures.append((match.key, error))

    started = time.perf_counter()
    with eval_workers(
        workers,
        device=device,
        slots=slots,
        output_dir=out,
        replay_workers=replay_workers,
        profile=profile,
        profile_inference=profile_inference,
    ) as play:
        reports = play(matches, emit, lambda match: specs[match.key])
    seconds = time.perf_counter() - started
    if failures:
        key, error = failures[0]
        raise RuntimeError(f"deal {key} failed") from error
    if games != 4 * len(matches):
        raise RuntimeError(f"completed {games} games across {len(matches)} deals")
    return seconds, reports


def batching_summary(rows: Sequence[int]) -> dict[str, object]:
    """Summarize batch sizes by forward call and by policy row."""
    sizes = sorted(rows)
    calls = len(sizes)
    total = sum(sizes)
    # Report the upper observed batch size when a percentile falls between calls.
    return {
        "forward_calls": calls,
        "forward_rows": total,
        "mean_rows_per_forward": total / calls if calls else None,
        "max_rows_per_forward": sizes[-1] if calls else 0,
        "row_weighted_mean_rows": sum(size * size for size in sizes) / total
        if total
        else None,
        "p50_rows": sizes[ceil(0.5 * (calls - 1))] if calls else None,
        "p90_rows": sizes[ceil(0.9 * (calls - 1))] if calls else None,
    }


def stage_metrics(seconds: float, remainder: str, **stages: float) -> dict[str, object]:
    """Account for wall time left outside the timed, non-overlapping stages."""
    stages[remainder] = seconds - sum(stages.values())
    return {
        "stage_seconds": stages,
        "largest_stage": max(stages, key=stages.__getitem__),
    }


def vector_metrics(
    reports: Sequence[BatchReport],
    *,
    games: int,
    seconds: float,
) -> dict[str, object]:
    load_seconds = max(report.load_seconds for report in reports)
    forward_seconds = sum(report.forward_seconds for report in reports)
    stages = (
        stage_metrics(
            seconds, "other_arena", forward=forward_seconds, policy_load=load_seconds
        )
        if len(reports) == 1
        else {"worker_forward_seconds": forward_seconds}
    )
    return (
        batching_summary([rows for report in reports for rows in report.forward_rows])
        | stages
        | {
            "workers": len(reports),
            "play_games_per_hour": 3600
            * games
            / max(report.play_seconds for report in reports),
            "process_peak_rss_bytes": [
                report.process_peak_rss_bytes for report in reports
            ],
            "policy_load_seconds": load_seconds,
        }
    )


class ReplayMetrics(BaseModel):
    games: int
    decisions: int
    passed: bool
    seconds: float


def replay_metrics(out: Path, matches: Sequence[Match]) -> ReplayMetrics:
    """Check the ordinary retained legs and replay receipts for every deal."""
    games = decisions = 0
    seconds = 0.0
    rows = TypeAdapter(list[EvaluationRow])
    for match in matches:
        folder = out / "arena" / match.key
        legs = rows.validate_json((folder / "rows.json").read_bytes())
        replay = ReplayMetrics.model_validate_json(
            (folder / "replay.json").read_bytes()
        )
        if (
            sorted(leg.leg for leg in legs) != [0, 1, 2, 3]
            or any(not leg.valid for leg in legs)
            or not replay.passed
            or replay.games != len(legs)
        ):
            raise ValueError(
                f"deal {match.key} did not complete and replay all four games"
            )
        games += replay.games
        decisions += replay.decisions
        seconds += replay.seconds
    return ReplayMetrics(games=games, decisions=decisions, passed=True, seconds=seconds)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--device",
        choices=EVAL_DEVICES,
        help="default: Etude's lane for managed, first available device otherwise",
    )
    parser.add_argument(
        "--runner", choices=("scalar", "vector", "managed"), default="vector"
    )
    parser.add_argument(
        "--precision", choices=("auto", "float32", "bf16"), default="auto"
    )
    parser.add_argument("--slots", type=int, help="slots per vector")
    parser.add_argument("--replay-workers", type=int)
    parser.add_argument(
        "--inference-profile",
        type=InferenceProfile,
        choices=(InferenceProfile.PADDED, InferenceProfile.COMPACT),
        default=InferenceProfile.PADDED,
        help="padded uses full observation capacities, compact buckets shapes and packs live tokens on CUDA",
    )
    parser.add_argument(
        "--profile-inference",
        action="store_true",
        help="record per-worker forward phases and synchronize CUDA for diagnostics",
    )
    parser.add_argument(
        "--workers",
        type=int,
        help=(
            "independent vector workers (default: device recommendation, capped on "
            "accelerators at one worker per full vector of legs, minimum one)"
        ),
    )
    parser.add_argument(
        "--deals",
        type=int,
        help="disjoint held-out pool pairs (default: 32 scalar, 128 otherwise)",
    )
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--checkpoint", type=Path, help="local v11 policy")
    policy.add_argument("--random-width", type=int, choices=(160, 384), default=384)
    args = parser.parse_args()
    if args.workers is not None:
        if args.runner != "vector":
            parser.error("--workers requires --runner vector")
        if args.workers < 1:
            parser.error("--workers must be positive")
    if args.runner == "scalar" and (
        args.slots is not None or args.replay_workers is not None
    ):
        parser.error("--slots and --replay-workers require a vector or managed runner")
    slots = VECTOR_SLOTS if args.slots is None else args.slots
    replay_workers = (
        REPLAY_WORKERS if args.replay_workers is None else args.replay_workers
    )
    if slots < 1 or replay_workers < 1:
        parser.error("--slots and --replay-workers must be positive")
    deals = args.deals
    if deals is None:
        deals = 32 if args.runner == "scalar" else 128
    if deals < 1:
        parser.error("--deals must be positive")
    try:
        select = select_managed_device if args.runner == "managed" else select_device
        device = select(args.device)
        if args.precision != "auto":
            validate_eval_precision(device, args.precision)
    except ValueError as error:
        parser.error(str(error))
    if args.inference_profile == InferenceProfile.COMPACT and device != "cuda":
        parser.error("--inference-profile compact requires --device cuda")
    if args.runner != "vector" and (
        args.inference_profile != InferenceProfile.PADDED or args.profile_inference
    ):
        parser.error("inference comparisons and profiling require --runner vector")
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"--checkpoint {args.checkpoint} is not a file")
    if not corpus_path().is_file():
        parser.error(
            f"the trophy corpus {corpus_path()} is missing; fetch it with "
            "`uv run python -m manabot.data fetch "
            "experiments/data/mtg409/pools-v2/corpus.json`"
        )
    try:
        verified_corpus_sha256(deals)
    except ValueError as error:
        parser.error(str(error))
    out = args.output_dir.resolve()
    if out.exists():
        parser.error(f"--output-dir {out} exists; each arm needs a fresh directory")

    import torch

    path = args.checkpoint
    checkpoint = read_container(path) if path is not None else None

    out.mkdir(parents=True)
    os.environ["ETUDE_OUTPUT_DIR"] = str(out)
    os.environ["OMP_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if checkpoint is None:
        path = out / f"w{args.random_width}l8.safetensors"
        random_checkpoint(path, args.random_width)
        checkpoint = read_container(path)
    ref = checkpoint_ref(path, ARENA)
    config = checkpoint.model
    model_name = f"w{config.hidden_dim}l{config.attention_layers}"
    precision = (
        resolve_eval_precision(device, config)
        if args.precision == "auto"
        else args.precision
    )
    parameters = sum(int(value.size) for value in checkpoint.parameters.values())
    del checkpoint

    matches = trophy_matches(ref, deals, precision)
    load_before = os.getloadavg()
    if args.runner == "managed":
        seconds, run = run_managed(
            matches,
            out,
            device=args.device,
            precision=precision,
            slots=slots,
            replay_workers=replay_workers,
        )
        load_after = os.getloadavg()
        replay = replay_metrics(out, matches)
        device, reports = managed_reports(out, deals)
        metrics = vector_metrics(reports, games=replay.games, seconds=seconds)
        metrics["etude_run"] = str(run.relative_to(out))
    elif args.runner == "scalar":
        timing = run_scalar(matches, device=device)
        seconds = timing.seconds
        load_after = os.getloadavg()
        replay = replay_metrics(out, matches)
        metrics = batching_summary(timing.forward_rows) | stage_metrics(
            seconds,
            "other_arena",
            forward=timing.forward_seconds,
            replay=replay.seconds,
        )
    else:
        workers = args.workers
        if workers is None:
            workers = recommended_workers(
                device,
                cpus=usable_cpus(),
                deals=deals,
                legs=4 * deals,
                slots=slots,
                accelerator_bytes=cuda_memory_bytes() if device == "cuda" else None,
            )
        seconds, reports = run_vector(
            matches,
            out,
            device=device,
            workers=workers,
            slots=slots,
            replay_workers=replay_workers,
            profile=args.inference_profile,
            profile_inference=args.profile_inference,
        )
        load_after = os.getloadavg()
        replay = replay_metrics(out, matches)
        metrics = vector_metrics(reports, games=replay.games, seconds=seconds)
        if args.profile_inference:
            atomic_json(
                out / "performance.json",
                {
                    "workers": [
                        [asdict(sample) for sample in r.inference] for r in reports
                    ]
                },
            )
    summary = {
        "platform": platform.platform(),
        "torch": torch.__version__,
        "etude": version("etude-sdk"),
        "torch_threads": torch.get_num_threads(),
        "device": device,
        "precision": precision,
        "inference_profile": args.inference_profile,
        "runner": args.runner,
        "slots": 1 if args.runner == "scalar" else slots,
        "replay_workers": None if args.runner == "scalar" else replay_workers,
        "model": model_name,
        "parameters": parameters,
        "checkpoint_sha256": ref.artifact.sha256,
        "random_seed": RANDOM_SEED if args.checkpoint is None else None,
        "deals": deals,
        "games": replay.games,
        "seconds": seconds,
        "games_per_hour": 3600 * replay.games / seconds,
        "replay": replay.model_dump(),
        "host_load_avg": {"start": load_before, "end": load_after},
        **metrics,
    }
    if args.runner != "scalar":
        # Worker durations can overlap both gameplay and one another.
        summary["background_replay_seconds"] = replay.seconds
    if device == "mlx":
        summary["mlx"] = version("mlx")
    if device == "cuda":
        summary["gpu"] = torch.cuda.get_device_name()
        summary["cuda"] = torch.version.cuda
    atomic_json(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
