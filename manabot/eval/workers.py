"""Schedule paired deals across independent, reusable evaluation processes.

The parent resolves the schedule and emits outcomes. Each child plays its
own shard, with its own vector, replay threads and resident checkpoint cache.
"""

from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from multiprocessing.connection import Connection, wait
import os
from pathlib import Path
import pickle
import subprocess
from time import monotonic

from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result

from manabot.eval.agent_loader import (
    EvalTarget,
    clear_backend_cache,
    cuda_total_memory_bytes,
    load_with_precision,
)
from manabot.eval.batch_play import (
    BatchReport,
    Emit,
    PolicyCache,
    play_batch,
    require_distinct_matches,
)
from manabot.eval.pairing import PairingSpec
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS
from manabot.sim.child import ChildProcess
from manabot.sim.registration import EvalPrecision

type SpecFor = Callable[[Match], PairingSpec]
type PlayBatches = Callable[[Sequence[Match], Emit, SpecFor], list[BatchReport]]
type Batch = list[tuple[Match, PairingSpec]]


def recommended_workers(
    device: EvalTarget,
    *,
    cpus: int,
    deals: int,
    legs: int,
    slots: int,
    accelerator_bytes: int | None = None,
) -> int:
    """Choose a worker count from the measured recipes and available capacity."""
    if device == "cpu":
        return max(1, min(cpus, deals))
    count = 1
    if device == "mlx":
        count = 2
    elif device == "cuda":
        count = min(4, cpus // 3)
        if accelerator_bytes is not None:
            count = min(count, accelerator_bytes // (3 * 1024**3))
    return max(1, min(count, legs // slots))


def cpu_quotas(root: Path, membership: Path) -> Iterator[int]:
    """Read the cgroup v2 quotas that constrain this process."""
    try:
        group = next(
            line.removeprefix("0::").lstrip("/")
            for line in membership.read_text().splitlines()
            if line.startswith("0::")
        )
    except (OSError, StopIteration):
        group = ""
    current = root if ".." in Path(group).parts else root / group
    for folder in (current, *current.parents):
        try:
            quota, period = (folder / "cpu.max").read_text().split()
            if quota != "max":
                yield max(1, int(quota) // int(period))
        except (OSError, ValueError, ZeroDivisionError):
            pass
        if folder == root:
            break


def usable_cpus() -> int:
    """Count CPUs available under process affinity and Linux cgroup quotas."""
    affinity = getattr(os, "sched_getaffinity", None)
    try:
        cpus = len(affinity(0)) if affinity is not None else 0
    except OSError:
        cpus = 0
    return min(
        (
            cpus or os.cpu_count() or 1,
            *cpu_quotas(Path("/sys/fs/cgroup"), Path("/proc/self/cgroup")),
        )
    )


def cuda_memory_bytes() -> int:
    """Estimate capacity on the first visible CUDA device."""
    device = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",", 1)[0].strip() or "0"
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.free",
                "--format=csv,noheader,nounits",
                "-i",
                device,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return int(output.strip()) * 1024**2
    except (OSError, subprocess.SubprocessError, ValueError):
        return cuda_total_memory_bytes()


def shard_batch(batch: Batch, count: int) -> list[Batch]:
    """Balance deal counts while keeping checkpoint and precision groups adjacent."""
    groups: dict[tuple[tuple[str, ...], EvalPrecision], Batch] = defaultdict(list)
    for match, spec in batch:
        keys = tuple(
            sorted(
                {
                    player.checkpoint.key
                    for player in match.players
                    if isinstance(player, CheckpointPlayer)
                }
            )
        )
        groups[keys, spec.precision].append((match, spec))

    ordered = [item for key in sorted(groups) for item in groups[key]]
    size, extra = divmod(len(ordered), count)
    shards: list[Batch] = []
    start = 0
    for index in range(count):
        end = start + size + (index < extra)
        shards.append(ordered[start:end])
        start = end
    return shards


@dataclass(frozen=True)
class MatchOutcome:
    key: str
    outcome: Result | Exception


def policy_cache(device: EvalTarget, capacity: int) -> PolicyCache:
    return PolicyCache(
        partial(load_with_precision, device=device),
        capacity=capacity,
        on_evict=partial(clear_backend_cache, device),
    )


def serve(
    connection: Connection,
    device: EvalTarget,
    slots: int,
    replay_workers: int,
    output_dir: Path,
    cache: int,
) -> None:
    """Keep policies resident while serving batches on a child connection."""
    policies = policy_cache(device, cache)

    def emit(match: Match, outcome: Result | Exception) -> None:
        if isinstance(outcome, Exception):
            try:
                # Check decoding too, since some exceptions need extra constructor arguments.
                pickle.loads(pickle.dumps(outcome))
            except Exception:
                outcome = RuntimeError(f"{type(outcome).__name__}: {outcome}")
        connection.send(MatchOutcome(match.key, outcome))

    while True:
        try:
            batch: Batch = connection.recv()
        except EOFError:
            return
        report = play_batch(
            batch,
            emit,
            policies=policies,
            slots=slots,
            replay_workers=replay_workers,
            output_dir=output_dir,
        )
        connection.send(report)


@contextmanager
def eval_workers(
    count: int,
    *,
    device: EvalTarget,
    slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS,
    output_dir: Path,
    cache: int = 4,
) -> Iterator[PlayBatches]:
    """Open a reusable pool and emit settled deals on the caller's thread."""
    if min(count, slots, replay_workers, cache) < 1:
        raise ValueError(
            "worker count, slots, replay workers and cache must be positive"
        )
    children: dict[int, ChildProcess] = {}

    def close_children() -> None:
        for child in children.values():
            child.connection.close()
        deadline = monotonic() + 2
        for child in children.values():
            child.join(timeout=max(0, deadline - monotonic()))
            if child.is_alive():
                child.close()
        children.clear()

    policies = policy_cache(device, cache) if count == 1 else None

    def play(
        matches: Sequence[Match], emit: Emit, spec_for: SpecFor
    ) -> list[BatchReport]:
        require_distinct_matches(matches)
        batch: Batch = []
        for match in matches:
            try:
                spec = spec_for(match)
            except Exception as exc:
                emit(match, exc)
            else:
                batch.append((match, spec))
        if not batch:
            return []
        if policies is not None:
            return [
                play_batch(
                    batch,
                    emit,
                    policies=policies,
                    slots=slots,
                    replay_workers=replay_workers,
                    output_dir=output_dir,
                )
            ]

        active: dict[Connection, int] = {}
        unfinished: dict[int, dict[str, Match]] = {}
        reports: dict[int, BatchReport] = {}

        def lost(index: int) -> None:
            child = children.pop(index)
            active.pop(child.connection, None)
            child.connection.close()
            # The socket can close just before waitpid observes the exit.
            child.join(timeout=1)
            child.close()
            error = RuntimeError(
                f"evaluation worker {index + 1} exited with code {child.exitcode}"
            )
            for match in unfinished.pop(index).values():
                emit(match, error)

        try:
            shards = shard_batch(batch, min(count, len(batch)))
            for index in range(len(shards)):
                child = children.get(index)
                if child is None or not child.is_alive():
                    if child is not None:
                        child.close()
                    child = ChildProcess(
                        "manabot.eval.workers:serve",
                        (device, slots, replay_workers, output_dir, cache),
                    )
                    children[index] = child
            for index, shard in enumerate(shards):
                child = children[index]
                unfinished[index] = {match.key: match for match, _ in shard}
                try:
                    child.connection.send(shard)
                except OSError:
                    lost(index)
                else:
                    active[child.connection] = index
            while active:
                for connection in wait(active):
                    index = active[connection]
                    try:
                        message: MatchOutcome | BatchReport = connection.recv()
                    except (EOFError, OSError):
                        lost(index)
                    else:
                        if isinstance(message, BatchReport):
                            reports[index] = message
                            del active[connection], unfinished[index]
                        else:
                            emit(unfinished[index].pop(message.key), message.outcome)
        except BaseException:
            # A broken caller or submission must leave no unread outcomes for the next call.
            close_children()
            raise
        return [reports[index] for index in sorted(reports)]

    try:
        yield play
    finally:
        close_children()
