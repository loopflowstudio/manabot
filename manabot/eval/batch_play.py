"""Run paired deals and cache local checkpoint policies in one process.

`play_batch` supplies seats to the replay-checked vector arena as it requests
matches. A process can reuse its `PolicyCache` across successive batches.
"""

import asyncio
from collections import Counter, OrderedDict, deque
from collections.abc import Callable, Collection, Iterable, Sequence
from contextlib import aclosing
from dataclasses import dataclass, field
from pathlib import Path
import resource
import sys
from time import perf_counter

from etude.checkpoints import CheckpointRef
from etude.eval.agents import ForwardError, ModelForward
from etude.eval.records import CheckpointPlayer, Match
from etude.eval.result import Result

from manabot.eval.agents import CheckpointInputs, build, read_checkpoint_inputs
from manabot.eval.pairing import PairingSpec
from manabot.eval.vector import REPLAY_WORKERS, VECTOR_SLOTS, play_pairings
from manabot.sim.registration import EvalPrecision

type LoadPolicy = Callable[[CheckpointRef, EvalPrecision], ModelForward]
type Emit = Callable[[Match, Result | Exception], None]
type PolicyKey = tuple[str, EvalPrecision]


def policy_key(ref: CheckpointRef, precision: EvalPrecision) -> PolicyKey:
    digest = ref.artifact.sha256
    if digest is None or ref.artifact.size_bytes is None:
        raise ValueError("checkpoint requires a recorded digest and size")
    return digest, precision


def require_distinct_matches(matches: Iterable[Match]) -> None:
    seen: set[str] = set()
    for match in matches:
        key = match.key
        if key in seen:
            raise ValueError(f"duplicate match key: {key}")
        seen.add(key)


@dataclass(frozen=True)
class VerifiedCheckpoint:
    inputs: CheckpointInputs
    file_identity: tuple[int, int, int, int]


@dataclass
class ResidentPolicy:
    """A seat's binding to weights whose lifetime belongs to the cache."""

    forward: ModelForward | None

    def __call__(self, inputs: list[object]) -> list[object]:
        assert self.forward is not None, "an active policy was evicted"
        return self.forward(inputs)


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
        self._forwards: OrderedDict[PolicyKey, ResidentPolicy] = OrderedDict()
        self._input_capacity = max(capacity, 2 * VECTOR_SLOTS)
        self.loads = 0
        self.load_seconds = 0.0

    @property
    def capacity(self) -> int:
        return self._capacity

    def size_inputs(self, slots: int) -> None:
        self._input_capacity = max(self.capacity, 2 * slots)
        while len(self._inputs) > self._input_capacity:
            self._inputs.popitem(last=False)

    def resident_keys(self) -> set[PolicyKey]:
        return set(self._forwards)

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

        started = perf_counter()
        try:
            inputs = read_checkpoint_inputs(path, digest, size)
            if cached is None and len(self._inputs) == self._input_capacity:
                self._inputs.popitem(last=False)
            self._inputs[path] = VerifiedCheckpoint(inputs, identity)
            self._inputs.move_to_end(path)
            return inputs
        finally:
            self.load_seconds += perf_counter() - started

    def forward(
        self,
        ref: CheckpointRef,
        precision: EvalPrecision,
        *,
        active: Collection[PolicyKey] = (),
    ) -> ResidentPolicy:
        """Get a verified forward, evicting the oldest idle policy if full."""
        key = policy_key(ref, precision)
        self.read(ref)
        cached = self._forwards.get(key)
        if cached is not None:
            self._forwards.move_to_end(key)
            return cached

        started = perf_counter()
        try:
            if len(self._forwards) == self.capacity:
                idle = next(key for key in self._forwards if key not in active)
                # Settled seats and their tracebacks can outlive the cache entry.
                self._forwards.pop(idle).forward = None
                if self._on_evict is not None:
                    self._on_evict()
            resident = ResidentPolicy(self._load(ref, precision))
            self._forwards[key] = resident
            self.loads += 1
            return resident
        finally:
            self.load_seconds += perf_counter() - started


@dataclass
class ForwardTiming:
    seconds: float = 0.0
    rows: list[int] = field(default_factory=list)


@dataclass
class BoundForward:
    ref: CheckpointRef
    precision: EvalPrecision
    timing: ForwardTiming
    policy: ResidentPolicy | None = None

    async def __call__(
        self, inputs: list[object], *, rows: int | None = None
    ) -> list[object]:
        assert rows is not None and self.policy is not None
        began = perf_counter()
        try:
            outputs = self.policy(inputs)
        except Exception as exc:
            message = str(exc)
        else:
            self.timing.seconds += perf_counter() - began
            self.timing.rows.append(rows)
            return outputs
        # Backend tracebacks can retain the weights after eviction.
        raise ForwardError(self.ref.key, message)


@dataclass(frozen=True)
class MatchPolicies:
    keys: frozenset[PolicyKey]
    forwards: tuple[BoundForward, ...]


class BatchMatches:
    """Grant only deals whose policies fit alongside all unsettled deals."""

    def __init__(
        self,
        batch: Sequence[tuple[Match, PairingSpec]],
        policies: PolicyCache,
        timing: ForwardTiming,
        emit: Emit,
    ) -> None:
        self.target_matches = len(batch)
        self.policies = policies
        self.timing = timing
        self.emit = emit
        self.pending: dict[frozenset[PolicyKey], deque[tuple[Match, PairingSpec]]] = {}
        self.active: dict[str, MatchPolicies] = {}
        self.uses: Counter[PolicyKey] = Counter()
        for match, spec in batch:
            try:
                keys = frozenset(
                    policy_key(player.checkpoint, spec.precision)
                    for player in match.players
                    if isinstance(player, CheckpointPlayer)
                )
                if len(keys) > policies.capacity:
                    raise ValueError(
                        f"match needs {len(keys)} policies but cache capacity is "
                        f"{policies.capacity}"
                    )
            except ValueError as exc:
                emit(match, exc)
                continue
            self.pending.setdefault(keys, deque()).append((match, spec))

    async def take(self, limit: int) -> list[tuple[Match, Sequence[object]]]:
        picked: list[tuple[Match, Sequence[object]]] = []
        resident = self.policies.resident_keys()
        while self.pending and len(picked) < limit:
            free = self.policies.capacity - len(self.uses)
            selected = None
            for keys in self.pending:
                if len(keys - self.uses.keys()) <= free:
                    if selected is None:
                        selected = keys
                    if keys <= resident:
                        selected = keys
                        break
            if selected is None:
                break
            queue = self.pending[selected]
            match, spec = queue.popleft()
            if not queue:
                del self.pending[selected]
            try:
                leaves = {
                    player.checkpoint.key: BoundForward(
                        player.checkpoint, spec.precision, self.timing
                    )
                    for player in match.players
                    if isinstance(player, CheckpointPlayer)
                }
                agents = [build(player, leaves) for player in match.players]
            except Exception as exc:
                self.emit(match, exc)
                continue
            self.active[match.key] = MatchPolicies(selected, tuple(leaves.values()))
            self.uses.update(selected)
            picked.append((match, agents))
        return picked

    def load(self, match: Match) -> None:
        """Bind the forwards after host admission and before the gameplay clock."""
        for forward in self.active[match.key].forwards:
            forward.policy = self.policies.forward(
                forward.ref, forward.precision, active=self.uses
            )

    def settle(self, match: Match) -> None:
        """Release the reservations for a deal after its outcome is yielded."""
        for key in self.active.pop(match.key).keys:
            self.uses[key] -= 1
            if self.uses[key] == 0:
                del self.uses[key]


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
    require_distinct_matches(match for match, _ in batch)
    started = perf_counter()
    policies.size_inputs(slots)
    load_start = policies.load_seconds
    timing = ForwardTiming()
    specs = {match.key: spec for match, spec in batch}

    async def play() -> None:
        source = BatchMatches(batch, policies, timing, emit)
        async with aclosing(
            play_pairings(
                source,
                lambda match: specs[match.key],
                slots=slots,
                replay_workers=replay_workers,
                output_dir=output_dir,
                read=policies.read,
                on_admitted=source.load,
            )
        ) as results:
            async for match, result in results:
                source.settle(match)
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
        forward_seconds=timing.seconds,
        forward_rows=tuple(timing.rows),
        process_peak_rss_bytes=int(
            peak_rss * (1 if sys.platform == "darwin" else 1024)
        ),
    )
