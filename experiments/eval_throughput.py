"""Measure full paired evaluations on the fixed held-out TLA trophy deals.

One invocation measures one device and runner. It retains the ordinary arena
evidence and a summary of completed games, loader batching and wall time.
"""

from __future__ import annotations

import argparse
from collections.abc import AsyncIterable, AsyncIterator, Iterator, Sequence
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
from importlib.metadata import version
import json
from math import ceil
import os
from pathlib import Path
import platform
import subprocess
import time

from etude.checkpoints import CheckpointRef
from etude.eval.batching import Batch
from etude.eval.game import GameReport, MatchStream, PlayMany
from etude.eval.records import Environment, Match, checkpoint_player
from etude.eval.result import Result
from etude.eval.tournament import evaluating
from etude.jobs import Agents
from etude.records import ArtifactRef
from pydantic import BaseModel, TypeAdapter

from experiments import tla_trophies
from experiments.mana_taps import OBSERVATION
from experiments.tla_frontier import model
from experiments.tla_trophies import (
    Deal,
    corpus_input,
    corpus_path,
    held_out_deal,
    held_out_pairing,
    playable,
    trophy_heuristic,
)
from manabot.env.observation import ObservationSpace
from manabot.eval.agent_loader import (
    EVAL_DEVICES,
    EvalTarget,
    load_with_precision,
    resolve_eval_precision,
    select_device,
    validate_eval_precision,
)
from manabot.eval.agents import agents_for, build
from manabot.eval.batch_play import BatchReport
from manabot.eval.pairing import PairingSpec, play_pairing
from manabot.eval.results import EvaluationRow
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS, play_pairings
from manabot.eval.workers import eval_workers, recommended_workers, usable_cpus
from manabot.infra.files import atomic_json
from manabot.infra.identity import file_sha256
from manabot.policy.checkpoint import read_container
from manabot.policy.prepare import Prepared
from manabot.sim.heuristic import HEURISTIC_VERSION
from manabot.sim.registration import EvalPrecision

ARENA = "eval-throughput"
SCALAR_DEALS = 32
VECTOR_DEALS = 128
MANAGED_DEALS = 128
RANDOM_SEED = 1
SLOTS_ENV = "MANABOT_EVAL_THROUGHPUT_SLOTS"
REPLAY_WORKERS_ENV = "MANABOT_EVAL_THROUGHPUT_REPLAY_WORKERS"


def cuda_memory_bytes() -> int:
    """Estimate free CUDA memory without initializing the parent's allocator."""
    try:
        output = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        # Use the smallest free capacity if nvidia-smi reports several GPUs.
        return min(int(line) for line in output.splitlines()) * 1024**2
    except (OSError, subprocess.SubprocessError, ValueError):
        import torch

        return torch.cuda.get_device_properties(0).total_memory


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
    path = corpus_path()
    if file_sha256(path) != source.sha256:
        raise ValueError(f"trophy corpus differs from the data manifest at {path}")
    if len(playable("held_out")) < 2 * count:
        raise ValueError(f"the trophy split has fewer than {2 * count} playable pools")
    return source.sha256


def trophy_matches(
    ref: CheckpointRef, count: int, precision: EvalPrecision = "float32"
) -> list[Match]:
    candidate = checkpoint_player(ref)
    heuristic = trophy_heuristic(HEURISTIC_VERSION)
    # Etude pickles each Match for transport and specializes its type in the worker.
    return [
        Match(players=(candidate, heuristic), config=held_out_deal(i, precision))
        for i in range(count)
    ]


def local_pairings(
    matches: Sequence[Match], precision: EvalPrecision
) -> dict[str, PairingSpec]:
    """Prepare the deck pairings before timing gameplay."""
    digest = verified_corpus_sha256(len(matches))
    pools = playable("held_out")
    return {
        match.key: held_out_pairing(
            Deal.model_validate(match.config).model_copy(
                update={"precision": precision}
            ),
            pools,
            digest,
            arena=ARENA,
        )
        for match in matches
    }


def completed_games(match: Match, result: Result) -> int:
    plays = [row for row in result.tables["plays"] if row["seat"] == 0]
    if len(plays) != 4 or any(not row["valid"] for row in plays):
        failures = [row["failure"] for row in plays if not row["valid"]]
        raise ValueError(
            f"deal {match.key} did not complete all four games: {failures}"
        )
    return len(plays)


async def count_vector_games(
    results: AsyncIterable[tuple[Match, Result | Exception]],
) -> int:
    games = 0
    async for match, outcome in results:
        if isinstance(outcome, Exception):
            raise RuntimeError(f"deal {match.key} failed") from outcome
        games += completed_games(match, outcome)
    return games


async def play_sweep(
    matches: MatchStream[Deal],
) -> AsyncIterator[tuple[Match, Result | Exception]]:
    """Use the production pairing spec with benchmark slot and replay settings."""
    async with aclosing(
        play_pairings(
            matches,
            tla_trophies.pairing_spec,
            slots=int(os.environ.get(SLOTS_ENV, VECTOR_SLOTS)),
            replay_workers=int(os.environ.get(REPLAY_WORKERS_ENV, REPLAY_WORKERS)),
        )
    ) as stream:
        async for outcome in stream:
            yield outcome


@contextmanager
def managed_callback(slots: int, replay_workers: int) -> Iterator[PlayMany]:
    if (slots, replay_workers) == (VECTOR_SLOTS, REPLAY_WORKERS):
        yield tla_trophies.play_many
        return

    # Spawned workers import the callback by name, including when this CLI is __main__.
    from experiments.eval_throughput import play_sweep

    overrides = {SLOTS_ENV: str(slots), REPLAY_WORKERS_ENV: str(replay_workers)}
    previous = {key: os.environ.get(key) for key in overrides}
    try:
        os.environ.update(overrides)
        yield play_sweep
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_managed(
    matches: Sequence[Match],
    out: Path,
    *,
    agents: Agents,
    precision: EvalPrecision,
    slots: int,
    replay_workers: int,
) -> tuple[float, Path]:
    environment = Environment(
        name="tla-trophies",
        files=tla_trophies.ENVIRONMENT_FILES,
        config={"pools": verified_corpus_sha256(len(matches)), "precision": precision},
    )
    started = time.perf_counter()
    with (
        managed_callback(slots, replay_workers) as callback,
        evaluating(
            environment, experiment=ARENA, matches=matches, directory=out / "etude"
        ) as active,
    ):
        result = active.play_many(callback, agents=agents)
        artifacts = active.files.root / "artifacts" / "agents"
    if result.played != len(matches):
        raise RuntimeError(f"Etude played {result.played} of {len(matches)} deals")
    return time.perf_counter() - started, artifacts


@dataclass(frozen=True)
class ScalarTiming:
    seconds: float
    forward_seconds: float
    forward_rows: list[int]


def run_scalar(
    matches: Sequence[Match],
    *,
    ref: CheckpointRef,
    device: EvalTarget,
    precision: EvalPrecision,
) -> ScalarTiming:
    specs = local_pairings(matches, precision)
    forward_rows: list[int] = []
    forward_seconds = 0.0
    forward = load_with_precision(ref, precision, device=device)
    opponent = build(matches[0].players[1], {})

    def timed(inputs: list[object]) -> list[object]:
        nonlocal forward_seconds
        started = time.perf_counter()
        output = forward(inputs)
        forward_seconds += time.perf_counter() - started
        forward_rows.append(
            sum(item.batch for item in inputs if isinstance(item, Prepared))
        )
        return output

    started = time.perf_counter()
    for match in matches:
        spec = specs[match.key]
        result = play_pairing(
            match,
            (timed, opponent),
            matchup=spec.matchup,
            deal=spec.deal,
            matchup_mode=spec.matchup_mode,
            game_seconds=spec.game_seconds,
            arena=spec.arena,
            precision=spec.precision,
        )
        completed_games(match, result)
    return ScalarTiming(time.perf_counter() - started, forward_seconds, forward_rows)


def run_vector(
    matches: Sequence[Match],
    out: Path,
    *,
    device: EvalTarget,
    precision: EvalPrecision,
    workers: int,
    slots: int,
    replay_workers: int,
) -> tuple[float, list[BatchReport]]:
    specs = local_pairings(matches, precision)
    failures: list[tuple[str, Exception]] = []
    games = 0

    def emit(match: Match, outcome: Result | Exception) -> None:
        nonlocal games
        if isinstance(outcome, Exception):
            failures.append((match.key, outcome))
        else:
            try:
                games += completed_games(match, outcome)
            except ValueError as error:
                failures.append((match.key, error))

    started = time.perf_counter()
    with eval_workers(
        workers,
        device=device,
        slots=slots,
        output_dir=out,
        replay_workers=replay_workers,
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


def managed_metrics(
    artifacts: Path, *, deals: int, seconds: float
) -> dict[str, object]:
    reports = [
        GameReport.model_validate_json(path.read_bytes())
        for path in sorted(artifacts.glob("game-*.json"))
    ]
    if sum(report.matches for report in reports) != deals:
        raise RuntimeError("Etude game reports do not account for every scheduled deal")
    result: dict[str, object] = {
        "game_workers": len(reports),
        "worker_matches": [report.matches for report in reports],
        "worker_round_trip_seconds": sum(r.round_trip_seconds for r in reports),
    }
    path = artifacts / "batches.json"
    if not path.is_file():
        # Direct inference records aggregates per process. Durations can overlap.
        calls = sum(report.local_forward_calls for report in reports)
        rows = sum(report.local_rows for report in reports)
        return result | {
            "forward_calls": calls,
            "forward_rows": rows,
            "mean_rows_per_forward": rows / calls if calls else None,
            "max_rows_per_forward": None,
            "row_weighted_mean_rows": None,
            "p50_rows": None,
            "p90_rows": None,
            "background_forward_seconds": sum(r.local_forward_seconds for r in reports),
        }
    batches = TypeAdapter(list[Batch]).validate_json(path.read_bytes())
    forward = sum(b.forward_seconds for b in batches)
    queue = sum(b.queue_wait_seconds for b in batches)
    return (
        result
        | batching_summary([b.rows for b in batches if b.forward_calls])
        | stage_metrics(
            seconds,
            "outside_agent_loop",
            forward=forward,
            queue_wait=queue,
            agent_load=sum(b.load_seconds for b in batches),
            agent_transport=sum(
                b.receive_seconds + b.encode_seconds + b.send_seconds for b in batches
            ),
        )
        | {
            "forward_seconds": forward,
            "queue_wait_seconds": queue,
            "forward_share": forward / seconds,
            "queue_wait_share": queue / seconds,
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
        "--device", choices=EVAL_DEVICES, help="default: first available device"
    )
    parser.add_argument(
        "--runner", choices=("scalar", "vector", "managed"), default="vector"
    )
    parser.add_argument(
        "--precision", choices=("auto", "float32", "bf16"), default="auto"
    )
    parser.add_argument("--slots", type=int, help="slots per vector")
    parser.add_argument(
        "--max-batch", type=int, help="row limit for merging worker requests"
    )
    parser.add_argument("--replay-workers", type=int)
    parser.add_argument("--workers", type=int, help="independent vector workers")
    parser.add_argument("--deals", type=int, help="disjoint held-out pool pairs")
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
    if args.max_batch is not None:
        if args.runner != "managed":
            parser.error("--max-batch requires --runner managed")
        if args.max_batch < 1:
            parser.error("--max-batch must be positive")
    deals = args.deals
    if deals is None:
        deals = {
            "scalar": SCALAR_DEALS,
            "vector": VECTOR_DEALS,
            "managed": MANAGED_DEALS,
        }[args.runner]
    if deals < 1:
        parser.error("--deals must be positive")
    try:
        device = select_device(args.device)
        if args.precision != "auto":
            validate_eval_precision(device, args.precision)
    except ValueError as error:
        parser.error(str(error))
    if args.checkpoint is not None and not args.checkpoint.is_file():
        parser.error(f"--checkpoint {args.checkpoint} is not a file")
    if not corpus_path().is_file():
        parser.error(
            f"the trophy corpus {corpus_path()} is missing; fetch it with "
            "`uv run python -m manabot.data fetch "
            "experiments/data/mtg409/pools-v2/corpus.json`"
        )
    max_deals = len(playable("held_out")) // 2
    if deals > max_deals:
        parser.error(f"--deals must be at most {max_deals} for this corpus")
    out = args.output_dir.resolve()
    if out.exists():
        parser.error(f"--output-dir {out} exists; each arm needs a fresh directory")

    import torch

    path = args.checkpoint
    checkpoint = read_container(path) if path is not None else None
    if checkpoint is not None and not checkpoint.space.one_token:
        parser.error("the throughput comparison requires a v11 checkpoint")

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

    # Local arms compare precisions under the same scheduled match keys.
    matches = trophy_matches(
        ref, deals, precision if args.runner == "managed" else "float32"
    )
    load_before = os.getloadavg()
    if args.runner == "managed":
        os.environ["MANABOT_EVAL_DEVICE"] = device
        agents = agents_for(precision, max_batch=args.max_batch)
        if device == "cpu":
            agents = agents.model_copy(update={"devices": ("cpu",)})
        seconds, artifacts = run_managed(
            matches,
            out,
            agents=agents,
            precision=precision,
            slots=slots,
            replay_workers=replay_workers,
        )
        load_after = os.getloadavg()
        replay = replay_metrics(out, matches)
        metrics = managed_metrics(artifacts, deals=deals, seconds=seconds)
        metrics["etude_artifacts"] = str(artifacts.relative_to(out))
        metrics["max_batch"] = agents.max_batch
    elif args.runner == "scalar":
        timing = run_scalar(matches, ref=ref, device=device, precision=precision)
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
            precision=precision,
            workers=workers,
            slots=slots,
            replay_workers=replay_workers,
        )
        load_after = os.getloadavg()
        replay = replay_metrics(out, matches)
        metrics = vector_metrics(reports, games=replay.games, seconds=seconds)
    summary = {
        "platform": platform.platform(),
        "torch": torch.__version__,
        "etude": version("etude-sdk"),
        "torch_threads": torch.get_num_threads(),
        "device": device,
        "precision": precision,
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
