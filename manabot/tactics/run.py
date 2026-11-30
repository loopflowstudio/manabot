"""Score admitted positions in CPU children and retain deterministic reports."""

from collections.abc import Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from multiprocessing.connection import Connection, wait
from pathlib import Path
from statistics import mean

from manabot.infra.files import atomic_json, exclusive_file_lock
from manabot.infra.identity import file_sha256
from manabot.policy.protocol import BackendPolicy
from manabot.sim.child import ChildProcess
from manabot.tactics.admission import Suite, SuitePosition
from manabot.tactics.ladder import Band
from manabot.tactics.play import matchup
from manabot.tactics.position import Family
from manabot.tactics.score import (
    Baseline,
    DealResult,
    code_solver,
    score_checkpoint,
    score_deal,
)

SolverSpec = Baseline | Path


@dataclass(frozen=True)
class PositionResult:
    position: str
    family: Family
    band: Band
    deals: tuple[DealResult, ...] = ()
    failed: str | None = None

    @property
    def rate(self) -> float | None:
        return mean(deal.solved for deal in self.deals) if self.deals else None


@dataclass(frozen=True)
class Aggregate:
    positions: int
    solved: float
    rate: float


@dataclass(frozen=True)
class SuiteResult:
    identity: str
    solver: str
    checkpoint_sha256: str | None
    positions: tuple[PositionResult, ...]
    families: dict[Family, Aggregate]
    bands: dict[Band, Aggregate]
    overall: Aggregate | None

    @property
    def failures(self) -> tuple[PositionResult, ...]:
        return tuple(row for row in self.positions if row.failed is not None)


def label(solver: SolverSpec) -> str:
    return f"checkpoint:{solver}" if isinstance(solver, Path) else solver


def error_message(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def position_result(
    entry: SuitePosition,
    *,
    deals: tuple[DealResult, ...] = (),
    failed: str | None = None,
) -> PositionResult:
    position = entry.position
    return PositionResult(
        position.key, position.family, entry.admission.band, deals, failed
    )


def score_entry(
    entry: SuitePosition, solver: SolverSpec, policy: BackendPolicy | None
) -> PositionResult:
    position = entry.position
    seeds = entry.admission.seeds
    try:
        if isinstance(solver, Path):
            assert policy is not None
            deals = tuple(score_checkpoint(position, seeds, policy))
        else:
            setup = matchup(position)
            deals = tuple(
                score_deal(position, seed, setup, code_solver(solver, seed))
                for seed in seeds
            )
    except (ValueError, RuntimeError, OSError) as error:
        return position_result(entry, failed=error_message(error))
    return position_result(entry, deals=deals)


def collect_scores(
    suite: Suite,
    solver: SolverSpec,
    workers: int,
) -> tuple[PositionResult, ...]:
    if workers < 1:
        raise ValueError("workers must be positive")
    worker_count = min(workers, len(suite.positions))
    pending: dict[Connection, dict[str, SuitePosition]] = {}
    results: dict[str, PositionResult] = {}
    with ExitStack() as stack:
        for index in range(worker_count):
            shard = suite.positions[index::worker_count]
            child = ChildProcess(
                "manabot.tactics.__main__:score_worker", (shard, solver)
            )
            stack.callback(child.close)
            pending[child.connection] = {row.position.key: row for row in shard}

        while pending:
            for connection in wait(pending):
                remaining = pending[connection]
                try:
                    row = connection.recv()
                except (EOFError, OSError):
                    for key, entry in remaining.items():
                        results[key] = position_result(
                            entry,
                            failed="score worker exited before reporting this position",
                        )
                    del pending[connection]
                    continue
                del remaining[row.position]
                results[row.position] = row
                if not remaining:
                    del pending[connection]

    return tuple(results[row.position.key] for row in suite.positions)


def aggregate(rows: Iterable[PositionResult]) -> Aggregate | None:
    rates = [rate for row in rows if (rate := row.rate) is not None]
    if not rates:
        return None
    return Aggregate(len(rates), sum(rates), mean(rates))


def score_suite(suite: Suite, solver: SolverSpec, *, workers: int) -> SuiteResult:
    checkpoint_digest = None
    if isinstance(solver, Path):
        try:
            checkpoint_digest = file_sha256(solver)
        except OSError as error:
            rows = tuple(
                position_result(entry, failed=error_message(error))
                for entry in suite.positions
            )
        else:
            rows = collect_scores(suite, solver, workers)
    else:
        rows = collect_scores(suite, solver, workers)

    families = {
        family: summary
        for family in sorted({row.family for row in rows})
        if (summary := aggregate(row for row in rows if row.family == family))
        is not None
    }
    bands = {
        band: summary
        for band in sorted({row.band for row in rows})
        if (summary := aggregate(row for row in rows if row.band == band)) is not None
    }
    return SuiteResult(
        suite.identity,
        label(solver),
        checkpoint_digest,
        rows,
        families,
        bands,
        aggregate(rows),
    )


def format_rate(rate: float | None) -> str:
    return f"{rate:.1%}" if rate is not None else "—"


def render_report(result: SuiteResult) -> str:
    lines = [
        "# Tactics suite",
        "",
        "Fast training feedback and competency diagnosis. "
        "Use paired tournaments for release and promotion decisions.",
        "",
        f"{len(result.positions)} positions · suite `{result.identity}`",
        "",
        f"Solver `{result.solver}` · closed decklists · CPU",
    ]
    if result.checkpoint_sha256 is not None:
        lines.append(f"Checkpoint SHA-256 `{result.checkpoint_sha256}`")
    failures = result.failures
    if failures:
        lines.extend(("", f"**{len(failures)} position(s) failed**", ""))
        for row in failures:
            lines.append(f"- `{row.position}` — {row.failed}")
    lines.extend(("", "| Family | Solved | Rate |", "| --- | ---: | ---: |"))
    for name in sorted({row.family for row in result.positions}):
        summary = result.families.get(name)
        if summary is None:
            lines.append(f"| {name} | — | — |")
        else:
            lines.append(
                f"| {name} | {summary.solved:g}/{summary.positions} | {summary.rate:.1%} |"
            )
    overall = result.overall
    if overall is not None:
        lines.append(
            f"| **Overall** | **{overall.solved:g}/{overall.positions}** | **{overall.rate:.1%}** |"
        )
    if result.bands:
        lines.extend(("", "| Band | Solved | Rate |", "| --- | ---: | ---: |"))
        for band, summary in result.bands.items():
            lines.append(
                f"| {band} | {summary.solved:g}/{summary.positions} | {summary.rate:.1%} |"
            )
    lines.extend(
        ("", "| Position | Family | Band | Rate |", "| --- | --- | --- | ---: |")
    )
    for row in result.positions:
        rate = "failed" if row.failed is not None else format_rate(row.rate)
        lines.append(f"| {row.position} | {row.family} | {row.band} | {rate} |")
    return "\n".join(lines) + "\n"


def result_payload(result: SuiteResult) -> dict[str, object]:
    return {
        **asdict(result),
        "positions": [{**asdict(row), "rate": row.rate} for row in result.positions],
    }


def write_report(out: Path, report: str, payload: object) -> str:
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(out / ".tactics.lock"):
        (out / "report.md").write_text(report)
        atomic_json(out / "results.json", payload)
    return report


def write_results(out: Path, result: SuiteResult) -> str:
    return write_report(out, render_report(result), result_payload(result))
