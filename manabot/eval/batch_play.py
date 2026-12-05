"""Resolve paired deals and play each wave on its selected policy devices."""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path
import resource
import sys
from time import perf_counter

from etude.eval.records import Match
from etude.eval.result import Emit, Result
from pydantic import BaseModel, JsonValue

from manabot.eval.agent_loader import (
    EvalTarget,
    select_device,
)
from manabot.eval.agents import (
    PolicyCache,
    match_checkpoints,
    resident_policies,
)
from manabot.eval.pairing import PairingSpec
from manabot.eval.vector import (
    REPLAY_WORKERS,
    VECTOR_SLOTS,
    ForwardTiming,
    play_pairings,
)
from manabot.infra.profiler import ForwardMetrics
from manabot.infra.provenance import process_fingerprints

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
class InferenceTiming:
    phases: dict[str, float]
    counters: ForwardMetrics


@dataclass(frozen=True)
class BatchReport:
    matches: int
    seconds: float
    play_seconds: float
    load_seconds: float
    forward_seconds: float
    forward_rows: tuple[int, ...]
    process_peak_rss_bytes: int
    inference: tuple[InferenceTiming, ...] = ()


def peak_rss_bytes() -> int:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(rss * (1 if sys.platform == "darwin" else 1024))


def combine_reports(reports: Sequence[BatchReport]) -> BatchReport:
    """Combine sequential play stages without counting the process peak twice."""
    return BatchReport(
        matches=sum(report.matches for report in reports),
        seconds=sum(report.seconds for report in reports),
        play_seconds=sum(report.play_seconds for report in reports),
        load_seconds=sum(report.load_seconds for report in reports),
        forward_seconds=sum(report.forward_seconds for report in reports),
        forward_rows=tuple(rows for report in reports for rows in report.forward_rows),
        process_peak_rss_bytes=(
            max(report.process_peak_rss_bytes for report in reports)
            if reports
            else peak_rss_bytes()
        ),
        inference=tuple(sample for report in reports for sample in report.inference),
    )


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
    execution: Mapping[str, str | int] | None = None,
) -> BatchReport:
    """Play a resolved wave whose match keys have been checked."""
    started = perf_counter()
    load_start = policies.load_seconds
    precisions = {match.key: spec.precision for match, spec in batch}
    if policies.profiler is not None:
        policies.profiler.reset()
    if policies.metrics is not None:
        policies.metrics.reset()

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
            if execution is not None and isinstance(result, Result):
                result = replace(
                    result,
                    execution={
                        **result.execution,
                        **execution,
                        "precision": precisions[match.key],
                    },
                )
            emit(match, result)

    seconds = perf_counter() - started
    load_seconds = policies.load_seconds - load_start
    inference = ()
    if policies.profiler is not None and policies.metrics is not None:
        inference = (
            InferenceTiming(
                policies.profiler.flame_seconds(), replace(policies.metrics)
            ),
        )
    return BatchReport(
        matches=len(batch),
        seconds=seconds,
        play_seconds=seconds - load_seconds,
        load_seconds=load_seconds,
        forward_seconds=timing.seconds,
        forward_rows=tuple(timing.rows),
        process_peak_rss_bytes=peak_rss_bytes(),
        inference=inference,
    )


def play_deals[C: MatchConfig](
    matches: Sequence[Match[C]],
    emit: Emit[C],
    spec_for: SpecFor[C],
    *,
    policies: PolicyCache | None = None,
    policies_for: Callable[[EvalTarget], PolicyCache] = resident_policies,
    slots: int = VECTOR_SLOTS,
    replay_workers: int = REPLAY_WORKERS,
) -> BatchReport:
    """Resolve each deal and group automatic play by the seats' shared device."""
    batch = resolve_pairings(matches, emit, spec_for)
    if policies is not None:
        return play_resolved(
            batch, emit, policies=policies, slots=slots, replay_workers=replay_workers
        )

    target_for = cache(select_device)
    groups: dict[EvalTarget, Batch[C]] = defaultdict(list)
    for match, spec in batch:
        try:
            target = target_for(checkpoints=match_checkpoints(match))
        except Exception as error:
            emit(match, error)
        else:
            groups[target].append((match, spec))

    reports: list[BatchReport] = []
    for target, group in groups.items():
        execution = {
            **process_fingerprints(),
            "backend": "mlx" if target == "mlx" else "torch",
            "device": "mps" if target == "mlx" else target,
        }

        reports.append(
            play_resolved(
                group,
                emit,
                policies=policies_for(target),
                slots=slots,
                replay_workers=replay_workers,
                execution=execution,
            )
        )
    # Resolved matches that fail device selection still reached admission.
    return replace(combine_reports(reports), matches=len(batch))
