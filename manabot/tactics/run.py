"""Score admitted positions in CPU children and retain deterministic reports."""

from collections.abc import Callable, Iterable
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import groupby
from multiprocessing.connection import Connection, wait
from pathlib import Path

from manabot.infra.files import atomic_json, exclusive_file_lock
from manabot.infra.identity import file_sha256
from manabot.policy.protocol import BackendPolicy
from manabot.sim.child import ChildProcess
from manabot.tactics.admission import Suite, SuitePosition
from manabot.tactics.ladder import Band
from manabot.tactics.play import matchup
from manabot.tactics.position import Category, Subset
from manabot.tactics.score import (
    Baseline,
    DealResult,
    baseline_seeds,
    baseline_solver,
    score_checkpoint,
    score_deal,
)

SolverSpec = Baseline | Path


@dataclass(frozen=True)
class PositionResult:
    position: str
    category: Category
    band: Band
    deals: tuple[DealResult, ...] = ()
    failed: str | None = None

    @property
    def solved(self) -> int:
        return sum(deal.solved for deal in self.deals)

    @property
    def rate(self) -> float | None:
        if self.failed is not None or not self.deals:
            return None
        return self.solved / len(self.deals)


@dataclass(frozen=True)
class Aggregate:
    """Solved trials over all trials; each position has the solver's trial count."""

    positions: int
    trials: int
    solved: int
    rate: float


@dataclass(frozen=True)
class SuiteResult:
    identity: str
    solver: str
    checkpoint_sha256: str | None
    positions: tuple[PositionResult, ...]
    categories: dict[Category, Aggregate]
    bands: dict[Band, Aggregate]
    overall: Aggregate | None
    subset: Subset

    @property
    def failures(self) -> tuple[PositionResult, ...]:
        return tuple(row for row in self.positions if row.failed is not None)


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
        position.key, position.category, entry.admission.band, deals, failed
    )


def score_entry(
    entry: SuitePosition, solver: Baseline | BackendPolicy
) -> PositionResult:
    position = entry.position
    seed = entry.admission.seed
    try:
        if isinstance(solver, str):
            setup = matchup(position)
            deals = tuple(
                score_deal(
                    position, seed, setup, baseline_solver(solver, position, trial)
                )
                for trial in baseline_seeds(solver, seed)
            )
        else:
            deals = (score_checkpoint(position, seed, solver),)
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
    scored = [row for row in rows if row.rate is not None]
    if not scored:
        return None
    trials = sum(len(row.deals) for row in scored)
    solved = sum(row.solved for row in scored)
    return Aggregate(len(scored), trials, solved, solved / trials)


def aggregate_by[K: str](
    rows: tuple[PositionResult, ...], key: Callable[[PositionResult], K]
) -> dict[K, Aggregate]:
    return {
        name: summary
        for name, group in groupby(sorted(rows, key=key), key)
        if (summary := aggregate(group)) is not None
    }


def score_suite(suite: Suite, solver: SolverSpec, *, workers: int) -> SuiteResult:
    try:
        checkpoint_digest = file_sha256(solver) if isinstance(solver, Path) else None
    except OSError as error:
        checkpoint_digest = None
        rows = tuple(
            position_result(entry, failed=error_message(error))
            for entry in suite.positions
        )
    else:
        rows = collect_scores(suite, solver, workers)

    return SuiteResult(
        suite.identity,
        f"checkpoint:{solver}" if isinstance(solver, Path) else solver,
        checkpoint_digest,
        rows,
        aggregate_by(rows, lambda row: row.category),
        aggregate_by(rows, lambda row: row.band),
        aggregate(rows),
        suite.subset,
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
        f"{len(result.positions)} positions · subset `{result.subset}` · suite `{result.identity}`",
        "",
        f"Solver `{result.solver}` · closed decklists · refuting villain · CPU",
    ]
    if result.checkpoint_sha256 is not None:
        lines.append(f"Checkpoint SHA-256 `{result.checkpoint_sha256}`")
    failures = result.failures
    if failures:
        lines.extend(("", f"**{len(failures)} position(s) failed**", ""))
        for row in failures:
            lines.append(f"- `{row.position}` — {row.failed}")
    lines.extend(("", "| Category | Solved | Rate |", "| --- | ---: | ---: |"))
    for name in sorted({row.category for row in result.positions}):
        summary = result.categories.get(name)
        if summary is None:
            lines.append(f"| {name} | — | — |")
        else:
            lines.append(
                f"| {name} | {summary.solved}/{summary.trials} | {summary.rate:.1%} |"
            )
    overall = result.overall
    if overall is not None:
        lines.append(
            f"| **Overall** | **{overall.solved}/{overall.trials}** | **{overall.rate:.1%}** |"
        )
    if result.bands:
        lines.extend(("", "| Band | Solved | Rate |", "| --- | ---: | ---: |"))
        for band, summary in result.bands.items():
            lines.append(
                f"| {band} | {summary.solved}/{summary.trials} | {summary.rate:.1%} |"
            )
    lines.extend(
        ("", "| Position | Category | Band | Rate |", "| --- | --- | --- | ---: |")
    )
    for row in result.positions:
        rate = "failed" if row.failed is not None else format_rate(row.rate)
        lines.append(f"| {row.position} | {row.category} | {row.band} | {rate} |")
    return "\n".join(lines) + "\n"


def result_payload(result: SuiteResult) -> dict[str, object]:
    payload = asdict(result)
    payload["positions"] = [
        {**data, "solved": row.solved, "rate": row.rate}
        for data, row in zip(payload["positions"], result.positions, strict=True)
    ]
    return payload


def write_report(out: Path, report: str, payload: object) -> str:
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_file_lock(out / ".tactics.lock"):
        (out / "report.md").write_text(report)
        atomic_json(out / "results.json", payload)
    return report


def write_results(out: Path, result: SuiteResult) -> str:
    return write_report(out, render_report(result), result_payload(result))
