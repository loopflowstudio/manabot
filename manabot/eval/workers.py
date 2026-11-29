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

from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result

from manabot.eval.agent_loader import (
    EvalTarget,
    clear_backend_cache,
    load_with_precision,
)
from manabot.eval.batch_play import BatchReport, Emit, PolicyCache, play_batch
from manabot.eval.pairing import PairingSpec
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS
from manabot.sim.child import ChildProcess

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


def shard_batch(batch: Batch, count: int) -> list[Batch]:
    """Balance whole checkpoint groups when possible and split smaller sets."""
    groups: dict[tuple[str, ...], Batch] = defaultdict(list)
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
        groups[keys].append((match, spec))

    shards: list[Batch] = [[] for _ in range(count)]
    if len(groups) >= count:
        for key in sorted(groups, key=lambda key: (-len(groups[key]), key)):
            min(shards, key=len).extend(groups[key])
    else:
        index = 0
        for key in sorted(groups):
            for item in groups[key]:
                shards[index].append(item)
                index = (index + 1) % count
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
            child.close()
        children.clear()

    policies = policy_cache(device, cache) if count == 1 else None

    def play(
        matches: Sequence[Match], emit: Emit, spec_for: SpecFor
    ) -> list[BatchReport]:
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
            # The socket can close just before waitpid observes the exit.
            child.join(timeout=1)
            child.close()
            error = RuntimeError(
                f"evaluation worker {index + 1} exited with code {child.exitcode}"
            )
            for match in unfinished.pop(index).values():
                emit(match, error)

        try:
            for index, shard in enumerate(shard_batch(batch, min(count, len(batch)))):
                child = children.get(index)
                if child is None or not child.is_alive():
                    if child is not None:
                        child.close()
                    child = ChildProcess(
                        "manabot.eval.workers:serve",
                        (device, slots, replay_workers, output_dir, cache),
                    )
                    children[index] = child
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
