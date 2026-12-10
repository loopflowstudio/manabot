"""Tests for policy × category tactics heat matrix rendering and CLI."""

import json
from pathlib import Path

import pytest

from manabot.tactics.__main__ import main
from manabot.tactics.matrix import (
    MatrixEntry,
    MatrixResult,
    MatrixRow,
    parse_matrix_entry,
    render_matrix_html,
    render_matrix_markdown,
    write_matrix,
)
from manabot.tactics.run import Aggregate, PositionResult, SuiteResult
from manabot.tactics.score import DealResult


def _sample_result() -> MatrixResult:
    p_lethal = PositionResult(
        position="lethal/example_a",
        category="lethal",
        band="heuristic_solvable",
        deals=(DealResult(seed=0, solved=True, line=()),),
    )
    p_play = PositionResult(
        position="playing_around/example_b",
        category="playing_around",
        band="beyond_heuristic",
        deals=(
            DealResult(
                seed=0,
                solved=False,
                line=(),
                lost_hands=(("It'll Quench Ya!",),),
            ),
        ),
        villain_hidden_cards=1,
    )
    row_a = MatrixRow(
        label="heuristic",
        group="baseline",
        score=SuiteResult(
            identity="abc123def456",
            solver="heuristic",
            checkpoint_sha256=None,
            backend=None,
            positions=(p_lethal, p_play),
            categories={
                "lethal": Aggregate(positions=1, trials=1, solved=1, rate=1.0),
                "playing_around": Aggregate(positions=1, trials=1, solved=0, rate=0.0),
            },
            bands={},
            overall=Aggregate(positions=2, trials=2, solved=1, rate=0.5),
            subset="all",
        ),
    )
    row_b = MatrixRow(
        label="random",
        group="baseline",
        score=SuiteResult(
            identity="abc123def456",
            solver="random",
            checkpoint_sha256=None,
            backend=None,
            positions=(p_lethal, p_play),
            categories={
                "lethal": Aggregate(positions=1, trials=32, solved=2, rate=2 / 32),
                "playing_around": Aggregate(
                    positions=1, trials=32, solved=1, rate=1 / 32
                ),
            },
            bands={},
            overall=Aggregate(positions=2, trials=64, solved=3, rate=3 / 64),
            subset="all",
        ),
    )
    return MatrixResult(
        suite_identity="abc123def456",
        subset="all",
        categories=("lethal", "playing_around"),
        rows=(row_a, row_b),
    )


def test_parse_matrix_entry_supports_baselines_and_labeled_checkpoints(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "policy.safetensors"
    ckpt.write_bytes(b"stub")

    assert parse_matrix_entry("heuristic") == MatrixEntry(
        label="heuristic", solver="heuristic", group="baseline"
    )
    assert parse_matrix_entry(f"w160 u2000=checkpoint:{ckpt}") == MatrixEntry(
        label="w160 u2000", solver=ckpt, group="checkpoint"
    )
    with pytest.raises(ValueError, match="empty matrix label"):
        parse_matrix_entry("=heuristic")


def test_write_matrix_emits_markdown_json_and_html(tmp_path: Path) -> None:
    result = _sample_result()
    report = write_matrix(tmp_path, result)

    assert "| Policy | Overall | lethal | playing_around |" in report
    assert "| heuristic | 50% (1/2) | 100% (1/1) | 0% (0/1) |" in report
    assert "| random | 4.7% | 6.2% | 3.1% |" in report

    payload = json.loads((tmp_path / "results.json").read_text())
    assert payload["categories"] == ["lethal", "playing_around"]
    assert [row["label"] for row in payload["rows"]] == ["heuristic", "random"]

    html = (tmp_path / "matrix.html").read_text()
    assert "Tactics Competency Heat Matrix" in html
    assert "Transpose (Categories × Policies)" in html
    assert "It'll Quench Ya!" in html
    assert render_matrix_markdown(result) == report
    assert render_matrix_html(result) == html


def test_matrix_cli_rejects_empty_selection(tmp_path: Path) -> None:
    exit_code = main(["matrix", "--out", str(tmp_path / "out")])
    assert exit_code == 1
