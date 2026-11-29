"""The throughput CLI rejects unsupported precision before writing evidence."""

from pathlib import Path
import sys

import pytest

from experiments import eval_throughput


def test_unsupported_explicit_precision_leaves_no_output_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "refused"
    monkeypatch.setenv("MANABOT_EVAL_DEVICE", "cpu")
    monkeypatch.setattr(
        sys,
        "argv",
        ["eval_throughput", "--output-dir", str(out), "--precision", "bf16"],
    )
    with pytest.raises(SystemExit) as error:
        eval_throughput.main()
    assert error.value.code == 2
    assert "precision bf16 requires CUDA, MLX, or MPS" in capsys.readouterr().err
    assert not out.exists()
