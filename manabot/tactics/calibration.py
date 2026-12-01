"""Compare complete tactics scores with held-out win rates within model sizes."""

from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path
from statistics import StatisticsError, correlation
from typing import Annotated, Literal

from pydantic import Field, NonNegativeInt, StringConstraints, TypeAdapter

from manabot.infra.identity import StrictModel
from manabot.policy.protocol import BackendName
from manabot.tactics.admission import Suite
from manabot.tactics.run import (
    SuiteResult,
    format_rate,
    result_payload,
    score_suites,
    write_report,
)

PREDICTED_RHO = 0.8
REFUTING_RHO = 0.6
Verdict = Literal["pass", "below_prediction", "refuted", "incomplete"]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class CalibrationCheckpoint(StrictModel):
    label: Name
    group: Name
    update: NonNegativeInt
    checkpoint: Path
    held_out_win_rate: Annotated[float, Field(ge=0, le=1)]


@dataclass(frozen=True)
class CheckpointScore:
    checkpoint: CalibrationCheckpoint
    score: SuiteResult

    @property
    def solve_rate(self) -> float | None:
        overall = self.score.overall
        if self.score.failures or overall is None:
            return None
        return overall.rate


@dataclass(frozen=True)
class GroupAgreement:
    group: str
    spearman_rho: float | None
    update_zero_last: bool | None
    verdict: Verdict


def read_cohort(path: Path) -> tuple[CalibrationCheckpoint, ...]:
    rows = TypeAdapter(list[CalibrationCheckpoint]).validate_json(path.read_bytes())
    if not rows:
        raise ValueError("calibration requires at least one checkpoint group")
    if len({row.label for row in rows}) != len(rows):
        raise ValueError("calibration checkpoint labels must be unique")
    ordered = sorted(rows, key=lambda row: (row.group, row.update))
    for name, group in groupby(ordered, key=lambda row: row.group):
        updates = [row.update for row in group]
        if updates[0] != 0 or len(updates) < 2 or len(set(updates)) != len(updates):
            raise ValueError(
                f"{name} requires unique updates, including update 0 and a later update"
            )
    return tuple(ordered)


def group_agreement(group: str, rows: tuple[CheckpointScore, ...]) -> GroupAgreement:
    rates: list[float] = []
    for row in rows:
        rate = row.solve_rate
        if rate is None:
            return GroupAgreement(group, None, None, "incomplete")
        rates.append(rate)

    held_out = [row.checkpoint.held_out_win_rate for row in rows]
    try:
        rho = correlation(rates, held_out, method="ranked")
    except StatisticsError:
        rho = None  # Constant rates have no rank correlation.
    # read_cohort orders each group by update and requires a later checkpoint.
    zero_last = rates[0] < min(rates[1:])
    if not zero_last or (rho is not None and rho < REFUTING_RHO):
        verdict: Verdict = "refuted"
    elif rho is None or rho < PREDICTED_RHO:
        verdict = "below_prediction"
    else:
        verdict = "pass"
    return GroupAgreement(group, rho, zero_last, verdict)


@dataclass(frozen=True)
class CalibrationResult:
    suite_identity: str
    checkpoints: tuple[CheckpointScore, ...]
    groups: tuple[GroupAgreement, ...]

    @property
    def verdict(self) -> Verdict:
        verdicts = {group.verdict for group in self.groups}
        for verdict in ("incomplete", "refuted", "below_prediction"):
            if verdict in verdicts:
                return verdict
        return "pass"


def calibrate(
    suite: Suite,
    cohort_path: Path,
    *,
    workers: int,
    backend: BackendName = "torch",
) -> CalibrationResult:
    """Score every checkpoint on one worker pool, in cohort order."""
    cohort = read_cohort(cohort_path)
    scores = score_suites(
        suite,
        tuple(cohort_path.parent / row.checkpoint for row in cohort),
        workers=workers,
        backend=backend,
    )
    rows = tuple(
        CheckpointScore(row, score) for row, score in zip(cohort, scores, strict=True)
    )
    groups = tuple(
        group_agreement(name, tuple(group))
        for name, group in groupby(rows, key=lambda row: row.checkpoint.group)
    )
    return CalibrationResult(suite.identity, rows, groups)


def render_calibration(result: CalibrationResult) -> str:
    lines = [
        "# Tactics calibration",
        "",
        f"Suite `{result.suite_identity}` · {result.verdict.replace('_', ' ')}",
        "",
        "| Model group | Spearman ρ | Update 0 last | Verdict |",
        "| --- | ---: | --- | --- |",
    ]
    for group in result.groups:
        rho = f"{group.spearman_rho:.3f}" if group.spearman_rho is not None else "—"
        last = {True: "yes", False: "no", None: "—"}[group.update_zero_last]
        lines.append(
            f"| {group.group} | {rho} | {last} | {group.verdict.replace('_', ' ')} |"
        )
    lines.extend(
        (
            "",
            "| Checkpoint | Model group | Update | Tactics solve rate | Held-out win rate |",
            "| --- | --- | ---: | ---: | ---: |",
        )
    )
    for row in result.checkpoints:
        checkpoint = row.checkpoint
        solve_rate = row.solve_rate
        rate = format_rate(solve_rate) if solve_rate is not None else "failed"
        lines.append(
            f"| {checkpoint.label} | {checkpoint.group} | {checkpoint.update} |"
            f" {rate} | {format_rate(checkpoint.held_out_win_rate)} |"
        )
    for row in result.checkpoints:
        if row.score.failures:
            lines.extend(("", f"### {row.checkpoint.label} failures", ""))
            lines.extend(
                f"- `{position.position}` — {position.failed}"
                for position in row.score.failures
            )
    return "\n".join(lines) + "\n"


def write_calibration(out: Path, result: CalibrationResult) -> str:
    payload = {
        "suite_identity": result.suite_identity,
        "verdict": result.verdict,
        "groups": [asdict(group) for group in result.groups],
        "checkpoints": [
            {
                **row.checkpoint.model_dump(mode="json"),
                "solve_rate": row.solve_rate,
                "score": result_payload(row.score),
            }
            for row in result.checkpoints
        ],
    }
    return write_report(out, render_calibration(result), payload)
