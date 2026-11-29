"""Run paired deals and cache local checkpoint policies in one process.

`play_batch` supplies seats to the replay-checked vector arena as it requests
matches. A process can reuse its `PolicyCache` across successive batches.
"""

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Iterator, Sequence
from contextlib import aclosing
from dataclasses import dataclass
from pathlib import Path
import resource
import sys
from time import perf_counter

from etude.checkpoints import CheckpointRef
from etude.eval.agents import Forward, ForwardError, ModelForward
from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result

from manabot.eval.agents import CheckpointInputs, build, read_checkpoint_inputs
from manabot.eval.pairing import PairingSpec
from manabot.eval.vector import (
    REPLAY_WORKERS,
    VECTOR_SLOTS,
    LocalMatches,
    play_pairings,
)
from manabot.sim.registration import EvalPrecision

type LoadPolicy = Callable[[CheckpointRef, EvalPrecision], ModelForward]
type Emit = Callable[[Match, Result | Exception], None]


@dataclass(frozen=True)
class VerifiedCheckpoint:
    inputs: CheckpointInputs
    file_identity: tuple[int, int, int, int]


class PolicyCache:
    """Bound verified host inputs and resident forwards in a single worker.

    Forward residency is keyed by content digest and precision. Each local
    path must pass size and digest verification before it can supply weights.
    """

    def __init__(
        self,
        load: LoadPolicy,
        capacity: int = 4,
        on_evict: Callable[[], None] | None = None,
    ) -> None:
        if capacity < 1:
            raise ValueError("policy cache capacity must be at least 1")
        self._load = load
        self._capacity = capacity
        self._on_evict = on_evict
        self._inputs: OrderedDict[Path, VerifiedCheckpoint] = OrderedDict()
        self._forwards: OrderedDict[tuple[str, EvalPrecision], ModelForward] = (
            OrderedDict()
        )
        self.loads = 0
        self.load_seconds = 0.0

    def read(self, ref: CheckpointRef) -> CheckpointInputs:
        """Reuse verified inputs while the local file and receipt still agree."""
        digest, size = ref.artifact.sha256, ref.artifact.size_bytes
        if digest is None or size is None:
            raise ValueError("checkpoint requires a recorded digest and size")
        path = ref.path
        stat = path.stat()
        if stat.st_size != size:
            raise ValueError("checkpoint differs from its recorded bytes")
        identity = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns)
        cached = self._inputs.get(path)
        if (
            cached is not None
            and cached.file_identity == identity
            and cached.inputs.sha256 == digest
            and cached.inputs.size_bytes == size
        ):
            self._inputs.move_to_end(path)
            return cached.inputs

        inputs = read_checkpoint_inputs(path, digest, size)
        if cached is None and len(self._inputs) == self._capacity:
            self._inputs.popitem(last=False)
        self._inputs[path] = VerifiedCheckpoint(inputs, identity)
        self._inputs.move_to_end(path)
        return inputs

    def forward(self, ref: CheckpointRef, precision: EvalPrecision) -> ModelForward:
        """Get a verified forward, evicting the least recently used one if full."""
        key = (self.read(ref).sha256, precision)
        cached = self._forwards.get(key)
        if cached is not None:
            self._forwards.move_to_end(key)
            return cached

        started = perf_counter()
        try:
            if len(self._forwards) == self._capacity:
                self._forwards.popitem(last=False)
                if self._on_evict is not None:
                    self._on_evict()
            forward = self._load(ref, precision)
            self._forwards[key] = forward
            self.loads += 1
            return forward
        finally:
            self.load_seconds += perf_counter() - started


@dataclass(frozen=True)
class BatchReport:
    matches: int
    seconds: float
    play_seconds: float
    load_seconds: float
    forward_seconds: float
    forward_rows: tuple[int, ...]
    process_peak_rss_bytes: int


def play_batch(
    batch: Sequence[tuple[Match, PairingSpec]],
    emit: Emit,
    *,
    policies: PolicyCache,
    slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS,
    output_dir: Path | None = None,
) -> BatchReport:
    """Play and emit each settled match, including match-local failures."""
    started = perf_counter()
    load_start = policies.load_seconds
    forward_seconds = 0.0
    forward_rows: list[int] = []
    specs = {match.key: spec for match, spec in batch}

    def bind_forward(ref: CheckpointRef, precision: EvalPrecision) -> Forward:
        policies.forward(ref, precision)

        async def call(
            inputs: list[object], *, rows: int | None = None
        ) -> list[object]:
            nonlocal forward_seconds
            assert rows is not None
            try:
                # Look up residency at dispatch so live seats cannot pin evicted models.
                forward = policies.forward(ref, precision)
                began = perf_counter()
                try:
                    return forward(inputs)
                finally:
                    forward_rows.append(rows)
                    forward_seconds += perf_counter() - began
            except Exception as exc:
                raise ForwardError(ref.key, str(exc)) from exc

        return call

    def matches() -> Iterator[tuple[Match, Sequence[object]]]:
        for match, spec in batch:
            try:
                leaves = {
                    player.checkpoint.key: bind_forward(
                        player.checkpoint, spec.precision
                    )
                    for player in match.players
                    if isinstance(player, CheckpointPlayer)
                }
                agents = [build(player, leaves) for player in match.players]
            except Exception as exc:
                emit(match, exc)
                continue
            yield match, agents

    async def play() -> None:
        source = LocalMatches(matches(), target_matches=len(batch))
        async with aclosing(
            play_pairings(
                source,
                lambda match: specs[match.key],
                slots=slots,
                replay_workers=replay_workers,
                output_dir=output_dir,
                read=policies.read,
            )
        ) as results:
            async for match, result in results:
                emit(match, result)

    asyncio.run(play())
    seconds = perf_counter() - started
    load_seconds = policies.load_seconds - load_start
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return BatchReport(
        matches=len(batch),
        seconds=seconds,
        play_seconds=seconds - load_seconds,
        load_seconds=load_seconds,
        forward_seconds=forward_seconds,
        forward_rows=tuple(forward_rows),
        process_peak_rss_bytes=int(
            peak_rss * (1 if sys.platform == "darwin" else 1024)
        ),
    )
