"""Tests for scripts/disk_cleanup.py safety and retention boundaries."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import disk_cleanup as dc  # noqa: E402


def _touch_old(path: Path, age_seconds: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * 1024)
    old = time.time() - age_seconds
    os.utime(path, (old, old))
    os.utime(path.parent, (old, old))


def test_preserves_protected_etude_and_open_and_tracked_files(tmp_path: Path) -> None:
    home = tmp_path / "home"
    src = home / "src"
    etude = home / ".etude"

    # Protected live Etude state + old disposable cache/backup
    _touch_old(etude / "launcher.sqlite", 10 * 86400)
    _touch_old(etude / "colab-token.json", 10 * 86400)
    _touch_old(etude / "launcher.sqlite.backup-20261203", 5 * 86400)
    _touch_old(etude / "sources" / "old-src.tar", 48 * 3600)
    _touch_old(etude / "sources" / "fresh-src.tar", 60)
    _touch_old(etude / "cache" / "held-dir" / "blob.bin", 48 * 3600)
    _touch_old(home / ".cache" / "manabot" / "old-ckpt" / "w.bin", 48 * 3600)

    # Manabot git checkout with gitignored .runs and tracked experiments/data/keep.txt
    repo = src / "manabot.sample"
    repo.mkdir(parents=True)
    subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
    (repo / ".gitignore").write_text(".runs/\nexperiments/data/\n")
    _touch_old(repo / ".runs" / "trial" / "out.bin", 48 * 3600)
    os.utime(repo / ".runs", (time.time() - 48 * 3600, time.time() - 48 * 3600))

    # Force-add a tracked file under experiments/data to verify tracked files veto deletion
    _touch_old(repo / "experiments" / "data" / "tracked.json", 48 * 3600)
    subprocess.run(
        ["git", "-C", str(repo), "add", "-f", "experiments/data/tracked.json"],
        check=True,
    )
    os.utime(
        repo / "experiments" / "data",
        (time.time() - 48 * 3600, time.time() - 48 * 3600),
    )

    cands = dc.discover_candidates(
        home=home,
        src_root=src,
        cache_hours=24,
        runs_hours=6,
        etude_cache_hours=24,
        etude_track_days=7,
        backup_days=2,
    )
    open_paths = {etude / "cache" / "held-dir" / "blob.bin"}

    # Dry run deletes nothing
    dry = dc.evaluate_and_clean(cands, dry_run=True, open_paths=open_paths)
    assert any(d.action == "dry_run" for d in dry)
    assert (etude / "sources" / "old-src.tar").exists()
    assert (repo / ".runs").exists()

    # Real run deletes only safe expired candidates
    real = dc.evaluate_and_clean(cands, dry_run=False, open_paths=open_paths)
    assert not (etude / "sources" / "old-src.tar").exists()
    assert not (etude / "launcher.sqlite.backup-20261203").exists()
    assert not (home / ".cache" / "manabot" / "old-ckpt").exists()
    assert not (repo / ".runs").exists()

    # Protected, fresh, open, and tracked paths all survive
    assert (etude / "launcher.sqlite").exists()
    assert (etude / "colab-token.json").exists()
    assert (etude / "sources" / "fresh-src.tar").exists()
    assert (etude / "cache" / "held-dir" / "blob.bin").exists()
    assert (repo / "experiments" / "data" / "tracked.json").exists()
    assert all(d.action != "error" for d in real)
