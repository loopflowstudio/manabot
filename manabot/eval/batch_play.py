"""Resolve and emit paired deals over one worker's resident policy cache."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
import resource
import sys
from time import perf_counter

from etude.eval.records import Match
from etude.eval.result import Emit
from pydantic import BaseModel, JsonValue

from manabot.eval.agents import PolicyCache, resident_policies
from manabot.eval.pairing import PairingSpec
from manabot.eval.vector import (
    REPLAY_WORKERS,
    VECTOR_SLOTS,
    ForwardTiming,
    play_pairings,
)

type MatchConfig = BaseModel | Mapping[str, JsonValue]
type SpecFor[C: MatchConfig] = Callable[[Match[C]], PairingSpec]
type Batch[C: MatchConfig] = list[tuple[Match[C], PairingSpec]]


def require_distinct_matches(matches: Iterable[Match]) -> None:
    seen: set[str] = set()
    for match in matches:
        key = match.key
        if key in seen:
            raise ValueError(f"duplicate match key: {key}")
        seen.add(key)


def resolve_pairings[C: MatchConfig](
    matches: Sequence[Match[C]], emit: Emit[C], spec_for: SpecFor[C]
) -> Batch[C]:
    require_distinct_matches(matches)
    batch: Batch[C] = []
    for match in matches:
        try:
            spec = spec_for(match)
        except Exception as error:
            emit(match, error)
        else:
            batch.append((match, spec))
    return batch


@dataclass(frozen=True)
class BatchReport:
    matches: int
    seconds: float
    play_seconds: float
    load_seconds: float
    forward_seconds: float
    forward_rows: tuple[int, ...]
    process_peak_rss_bytes: int


def play_batch[C: MatchConfig](
    batch: Sequence[tuple[Match[C], PairingSpec]],
    emit: Emit[C],
    *,
    policies: PolicyCache,
    slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS,
    output_dir: Path | None = None,
) -> BatchReport:
    """Play and emit each settled match, including match-local failures."""
    require_distinct_matches(match for match, _ in batch)
    return play_resolved(
        batch,
        emit,
        policies=policies,
        slots=slots,
        replay_workers=replay_workers,
        output_dir=output_dir,
    )


def play_resolved[C: MatchConfig](
    batch: Sequence[tuple[Match[C], PairingSpec]],
    emit: Emit[C],
    *,
    policies: PolicyCache,
    slots: int,
    replay_workers: int,
    output_dir: Path | None = None,
) -> BatchReport:
    """Play a resolved wave whose match keys have been checked."""
    started = perf_counter()
    load_start = policies.load_seconds

    timing = ForwardTiming()
    with closing(
        play_pairings(
            batch,
            policies=policies,
            slots=slots,
            replay_workers=replay_workers,
            output_dir=output_dir,
            timing=timing,
        )
    ) as results:
        for match, result in results:
            emit(match, result)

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


def play_deals[C: MatchConfig](
    matches: Sequence[Match[C]],
    emit: Emit[C],
    spec_for: SpecFor[C],
    *,
    policies: PolicyCache | None = None,
    slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS,
) -> BatchReport:
    """Resolve each deal and run the wave using this worker's checkpoint cache."""
    batch = resolve_pairings(matches, emit, spec_for)
    return play_resolved(
        batch,
        emit,
        policies=policies if policies is not None else resident_policies(),
        slots=slots,
        replay_workers=replay_workers,
    )
