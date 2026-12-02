"""Score admitted positions in CPU children and retain deterministic reports."""

from collections import deque
from collections.abc import Callable, Iterable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from itertools import groupby
from multiprocessing.connection import Connection, wait
from pathlib import Path

from manabot.infra.files import atomic_json, exclusive_file_lock
from manabot.infra.identity import file_sha256
from manabot.policy.protocol import BackendName, BackendPolicy, InferenceScope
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
    villain_hidden_cards: int | None = None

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
    backend: BackendName | None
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
        position.key,
        position.category,
        entry.admission.band,
        deals,
        failed,
        villain_hidden_cards=position.villain_hidden_cards,
    )


@dataclass(frozen=True)
class OpenCheckpoint:
    policy: BackendPolicy
    inference: InferenceScope


def score_entry(
    entry: SuitePosition, solver: Baseline | OpenCheckpoint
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
            deals = (score_checkpoint(position, seed, solver.policy, solver.inference),)
    except (ValueError, RuntimeError, OSError) as error:
        return position_result(entry, failed=error_message(error))
    return position_result(entry, deals=deals)


def score_worker(connection: Connection, backend_name: BackendName) -> None:
    """Score `(solver, entry)` jobs until the parent closes the connection.

    The child keeps the last checkpoint it opened and one inference scope on
    it, so a pool that receives jobs in checkpoint order loads each checkpoint
    and caches its card programs at most once per worker. The scope closes
    when the next checkpoint opens or the worker exits. A checkpoint that
    fails to open fails every job naming it.
    """
    from manabot.backends import local_cpu_backend

    opened: tuple[Path, OpenCheckpoint | str] | None = None
    scope = ExitStack()
    try:
        while True:
            try:
                solver, entry = connection.recv()
            except EOFError:
                return
            if isinstance(solver, str):
                connection.send(score_entry(entry, solver))
                continue
            if opened is None or opened[0] != solver:
                scope.close()
                try:
                    policy, _space = local_cpu_backend(backend_name).load_policy(solver)
                    inference = scope.enter_context(policy.inference_scope())
                    opened = (solver, OpenCheckpoint(policy, inference))
                except Exception as error:
                    scope.close()
                    opened = (solver, error_message(error))
            player = opened[1]
            if isinstance(player, str):
                connection.send(position_result(entry, failed=player))
            else:
                connection.send(score_entry(entry, player))
    finally:
        scope.close()


ScoreJob = tuple[SolverSpec, SuitePosition]


def collect_scores(
    jobs: Sequence[ScoreJob], *, workers: int, backend: BackendName
) -> tuple[PositionResult, ...]:
    """Score jobs on one pool of CPU children, handing each idle child the next job.

    Each result depends only on its job, so dispatch order never changes a score.
    """
    if workers < 1:
        raise ValueError("workers must be positive")
    results: dict[int, PositionResult] = {}
    queue = deque(range(len(jobs)))
    running: dict[Connection, int] = {}

    def fail(index: int, reason: str) -> None:
        results[index] = position_result(jobs[index][1], failed=reason)

    def dispatch(connection: Connection) -> None:
        if not queue:
            return
        index = queue.popleft()
        try:
            connection.send(jobs[index])
        except OSError:  # The child died; another one takes the job.
            queue.appendleft(index)
            return
        running[connection] = index

    with ExitStack() as stack:
        for _ in range(min(workers, len(jobs))):
            child = ChildProcess("manabot.tactics.run:score_worker", (backend,))
            stack.callback(child.close)
            dispatch(child.connection)

        while running:
            for connection in wait(list(running)):
                index = running.pop(connection)
                try:
                    results[index] = connection.recv()
                except (EOFError, OSError):
                    fail(index, "score worker exited before reporting this position")
                    continue
                dispatch(connection)
        for index in queue:
            fail(index, "no score worker remained to report this position")

    return tuple(results[index] for index in range(len(jobs)))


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


def score_suites(
    suite: Suite,
    solvers: Sequence[SolverSpec],
    *,
    workers: int,
    backend: BackendName = "torch",
) -> tuple[SuiteResult, ...]:
    """Score the suite once per solver, sharing one worker pool across solvers."""
    digests: list[str | None] = []
    unreadable: dict[int, str] = {}
    for index, solver in enumerate(solvers):
        try:
            digests.append(file_sha256(solver) if isinstance(solver, Path) else None)
        except OSError as error:
            digests.append(None)
            unreadable[index] = error_message(error)
    jobs = [
        (solver, entry)
        for index, solver in enumerate(solvers)
        if index not in unreadable
        for entry in suite.positions
    ]
    scored = iter(collect_scores(jobs, workers=workers, backend=backend))

    results: list[SuiteResult] = []
    for index, solver in enumerate(solvers):
        if index in unreadable:
            rows = tuple(
                position_result(entry, failed=unreadable[index])
                for entry in suite.positions
            )
        else:
            rows = tuple(next(scored) for _ in suite.positions)
        checkpoint = isinstance(solver, Path)
        results.append(
            SuiteResult(
                suite.identity,
                f"checkpoint:{solver}" if checkpoint else str(solver),
                digests[index],
                backend if checkpoint else None,
                rows,
                aggregate_by(rows, lambda row: row.category),
                aggregate_by(rows, lambda row: row.band),
                aggregate(rows),
                suite.subset,
            )
        )
    return tuple(results)


def format_rate(rate: float | None) -> str:
    return f"{rate:.1%}" if rate is not None else "—"


def render_report(result: SuiteResult) -> str:
    lines = [
        "# Tactics suite",
        "",
        "Fast training feedback and competency diagnosis. "
        "Use paired tournaments for release and promotion decisions.",
        "",
        "Outside `playing_around`, any unseen villain cards are basic lands "
        "whose identities the solver is never shown.",
        "",
        f"{len(result.positions)} positions · subset `{result.subset}` · suite `{result.identity}`",
        "",
        f"Solver `{result.solver}` · closed decklists · refuting villain · CPU"
        + (f" ({result.backend})" if result.backend is not None else ""),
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
    hidden = any(row.villain_hidden_cards is not None for row in result.positions)
    if hidden:
        lines.extend(
            (
                "",
                "| Position | Category | Band | Rate | Lost hand |",
                "| --- | --- | --- | ---: | --- |",
            )
        )
    else:
        lines.extend(
            ("", "| Position | Category | Band | Rate |", "| --- | --- | --- | ---: |")
        )
    for row in result.positions:
        rate = "failed" if row.failed is not None else format_rate(row.rate)
        cells = [row.position, row.category, row.band, rate]
        if hidden:
            cells.append(lost_hands(row))
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def lost_hands(row: PositionResult) -> str:
    """The villain hands that beat the solver on a position, or a dash."""
    hands = sorted({hand for deal in row.deals for hand in deal.lost_hands})
    return "; ".join(", ".join(hand) for hand in hands) or "—"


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
