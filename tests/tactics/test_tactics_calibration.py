from collections.abc import Sequence
import json
from pathlib import Path

import pytest

from manabot.policy.protocol import BackendName
from manabot.tactics import calibration
from manabot.tactics.__main__ import main
from manabot.tactics.admission import SUITE_ROOT, Suite
from manabot.tactics.calibration import read_cohort
from manabot.tactics.run import Aggregate, PositionResult, SolverSpec, SuiteResult
from manabot.tactics.score import DealResult


def write_cohort(tmp_path: Path, groups: dict[str, list[float]]) -> Path:
    path = tmp_path / "cohort.json"
    path.write_text(
        json.dumps(
            [
                {
                    "label": f"{group}-{update}",
                    "group": group,
                    "update": update,
                    "checkpoint": f"{group}/{update}.safetensors",
                    "held_out_win_rate": win_rate,
                }
                for group, rates in groups.items()
                for update, win_rate in reversed(list(enumerate(rates)))
            ]
        )
    )
    return path


def test_calibrate_ranks_within_group_and_retains_checkpoint_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cohort = write_cohort(
        tmp_path, {"b": [0.1, 0.2, 0.3, 0.4], "a": [0.5, 0.6, 0.7, 0.8]}
    )
    # Group a has an adjacent tie. Group b ranks monotonically from update 1,
    # but update 0 shares the minimum and refutes the prediction.
    scored = {"a": [0, 2, 2, 8], "b": [0, 0, 6, 8]}
    calls: list[Path] = []

    def score(
        suite: Suite,
        checkpoints: Sequence[SolverSpec],
        *,
        workers: int,
        backend: BackendName,
    ) -> tuple[SuiteResult, ...]:
        assert workers == 2
        assert backend == "mlx"
        assert suite.subset == "tla-launch"
        return tuple(score_one(suite, checkpoint) for checkpoint in checkpoints)

    def score_one(suite: Suite, checkpoint: SolverSpec) -> SuiteResult:
        assert isinstance(checkpoint, Path)
        calls.append(checkpoint)
        wins = scored[checkpoint.parent.name][int(checkpoint.stem)]
        positions = tuple(
            PositionResult(
                f"lethal/example_{i}",
                "lethal",
                "beyond_heuristic",
                (DealResult(0, i < wins, ()),),
            )
            for i in range(8)
        )
        return SuiteResult(
            suite.identity,
            str(checkpoint),
            "a" * 64,
            "mlx",
            positions,
            {},
            {},
            Aggregate(8, 8, wins, wins / 8),
            suite.subset,
        )

    monkeypatch.setattr(calibration, "score_suites", score)
    out = tmp_path / "out"
    assert (
        main(
            [
                "calibrate",
                "--checkpoints",
                str(cohort),
                "--out",
                str(out),
                "--workers",
                "2",
                "--subset",
                "tla-launch",
                "--backend",
                "mlx",
            ],
            root=SUITE_ROOT,
        )
        == 0
    )
    assert calls == [
        tmp_path / group / f"{update}.safetensors"
        for group in ("a", "b")
        for update in range(4)
    ]
    payload = json.loads((out / "results.json").read_bytes())
    assert payload["verdict"] == "refuted"
    assert [row["verdict"] for row in payload["groups"]] == ["pass", "refuted"]
    assert all(
        row["spearman_rho"] == pytest.approx(0.9486832981) for row in payload["groups"]
    )
    assert [row["update_zero_last"] for row in payload["groups"]] == [True, False]
    first = payload["checkpoints"][0]
    assert first["held_out_win_rate"] == 0.5
    assert first["solve_rate"] == 0
    assert first["score"]["checkpoint_sha256"] == "a" * 64
    assert first["score"]["positions"][0]["deals"][0]["solved"] is False
    assert "| a | 0.949 | yes | pass |" in (out / "report.md").read_text()


def test_calibrate_marks_missing_checkpoints_as_incomplete(tmp_path: Path) -> None:
    cohort = write_cohort(tmp_path, {"a": [0.5, 0.6]})
    out = tmp_path / "out"
    assert main(["calibrate", "--checkpoints", str(cohort), "--out", str(out)]) == 1
    payload = json.loads((out / "results.json").read_bytes())
    assert payload["verdict"] == "incomplete"
    assert payload["groups"][0]["spearman_rho"] is None
    assert all(row["solve_rate"] is None for row in payload["checkpoints"])
    assert "FileNotFoundError" in (out / "report.md").read_text()


def test_calibrate_rejects_duplicate_updates_before_scoring(tmp_path: Path) -> None:
    cohort = write_cohort(tmp_path, {"a": [0.5, 0.6]})
    rows = json.loads(cohort.read_bytes())
    rows[0]["update"] = 0
    cohort.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="requires unique updates"):
        read_cohort(cohort)
