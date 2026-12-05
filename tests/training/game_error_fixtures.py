"""Bounded replay of private training game-error receipts on their recorded build."""

import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from managym.recording import runtime_identities


def replay_receipt(path: Path, line: int = 1) -> dict[str, Any]:
    """Replay a private training receipt on its recorded build through the bounded CLI."""
    before = path.read_bytes()
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "manabot.training.state.game_errors",
            str(path),
            "--attempt",
            str(line),
        ],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert result.returncode == 0, result.stderr
    assert path.read_bytes() == before
    assert path.stat().st_mode & 0o777 == 0o600
    replay = json.loads(result.stdout)
    assert replay["matches_runtime"] is True
    assert replay["native_sha256"] == runtime_identities()["engine_extension_sha256"]
    return replay
