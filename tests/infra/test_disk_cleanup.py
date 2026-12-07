"""Tests for scripts/disk_cleanup.py safety and retention boundaries."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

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
        workspaces_root=home / ".lf" / "workspaces",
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


def test_open_path_check_preserves_aliased_paths_with_one_parent_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = tmp_path / "cache"
    for name in ("held-file", "held-tree/output.bin", "held-tree-copy/output.bin"):
        _touch_old(cache / name, 48 * 3600)
    alias = tmp_path / "alias"
    alias.symlink_to(cache)
    candidates = [
        dc.Candidate(alias / name, "etude-cache", 0)
        for name in ("held-file", "held-tree", "held-tree-copy")
    ]
    open_paths = {alias / "held-file", cache.resolve() / "held-tree/output.bin"}
    original_resolve = Path.resolve
    resolutions = []

    def record_resolution(path: Path) -> Path:
        resolutions.append(path)
        return original_resolve(path)

    monkeypatch.setattr(Path, "resolve", record_resolution)
    decisions = dc.evaluate_and_clean(candidates, dry_run=True, open_paths=open_paths)

    assert [decision.action for decision in decisions] == ["keep", "keep", "dry_run"]
    assert resolutions == [alias]


@pytest.fixture
def git_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / ".gitignore").write_text(".runs/\nexperiments/data/\n")
    subprocess.run(["git", "-C", str(repo), "add", ".gitignore"], check=True)
    subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.com",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "Ignore run outputs",
        ],
        check=True,
    )
    return repo


def _add_worktree(repo: Path, slot: Path) -> None:
    subprocess.run(
        ["git", "-C", str(repo), "worktree", "add", "-q", "--detach", str(slot)],
        check=True,
    )


def test_discovers_manabot_workspace_slots(tmp_path: Path, git_repo: Path) -> None:
    workspaces = tmp_path / "workspaces"
    bucket = workspaces / "manabot-abc123"
    ready = bucket / ".ready"
    task = bucket / "manabot-task"
    other_bucket = workspaces / "loopflow-def456"
    other_slot = other_bucket / "task"
    for slot in (ready, task, other_slot):
        _add_worktree(git_repo, slot)
    (bucket / "not-a-checkout").mkdir()
    (workspaces / "manabot-linked-bucket").symlink_to(other_bucket)
    (bucket / "linked-slot").symlink_to(other_slot)
    linked_root = tmp_path / "linked-workspaces"
    linked_root.symlink_to(workspaces)

    assert dc.discover_checkouts(tmp_path / "src", workspaces) == [ready, task]
    assert dc.discover_checkouts(bucket, workspaces) == [ready, task]
    assert dc.discover_checkouts(tmp_path / "src", linked_root) == []


def test_cleanup_checks_git_safety_in_workspace_slots(
    tmp_path: Path, git_repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    workspaces = tmp_path / "workspaces"
    bucket = workspaces / "manabot-abc123"
    slot, ready, broken = (bucket / name for name in ("task", ".ready", "broken"))
    for checkout in (slot, ready, broken):
        _add_worktree(git_repo, checkout)

    tracked = ready / "experiments/data/tracked.json"
    broken_run = broken / ".runs/output.bin"
    link_target = tmp_path / "external-data"
    for path in (
        slot / ".runs/output.bin",
        slot / "experiments/data/output.bin",
        tracked,
        broken_run,
        link_target / "output.bin",
    ):
        _touch_old(path, 48 * 3600)
    (ready / ".runs").symlink_to(link_target)
    subprocess.run(
        ["git", "-C", str(ready), "add", "-f", "experiments/data/tracked.json"],
        check=True,
    )
    (broken / ".git").write_text(f"gitdir: {tmp_path / 'missing-gitdir'}\n")
    monkeypatch.setenv("MANABOT_WORKSPACES", str(tmp_path / "unused-workspaces"))
    monkeypatch.setenv("LF_HOME", str(tmp_path / "unused-lf-home"))

    args = [
        "--home",
        str(tmp_path),
        "--src-root",
        str(tmp_path / "src"),
        "--workspaces-root",
        str(workspaces),
        "--skip-open-check",
    ]
    assert dc.main(args) == 0

    assert not (slot / ".runs").exists()
    assert not (slot / "experiments/data").exists()
    assert tracked.exists()
    assert broken_run.exists()
    assert (ready / ".runs").is_symlink()
    assert (link_target / "output.bin").exists()


@pytest.mark.parametrize(
    ("cli", "env", "expected"),
    [
        ("~/cli", {"MANABOT_WORKSPACES": "~/override", "LF_HOME": "~/lf"}, "cli"),
        (None, {"MANABOT_WORKSPACES": " ~/override ", "LF_HOME": "~/lf"}, "override"),
        (None, {"MANABOT_WORKSPACES": " ", "LF_HOME": " ~/lf "}, "lf/workspaces"),
        (None, {"LF_HOME": " "}, "home/.lf/workspaces"),
        (None, {}, "home/.lf/workspaces"),
    ],
)
def test_workspace_root_precedence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cli: str | None,
    env: dict[str, str],
    expected: str,
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    root = dc.resolve_workspaces_root(
        Path(cli) if cli else None, home=tmp_path / "home", env=env
    )
    assert root == tmp_path / expected
