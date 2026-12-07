#!/usr/bin/env python3
"""Safe disk cleanup for Manabot and Etude disposable caches and run outputs.

Complements ``loopflow/scripts/disk-cleanup.sh`` (which reclaims ``target``,
``.venv``, ``node_modules``, ``uv``, ``sccache``, and Docker caches) by
targeting Manabot/Etude-specific disposable storage:

- ``~/.cache/manabot/*`` and ``~/.cache/manabot-evals/*``
- Gitignored, untracked ``.runs`` and ``experiments/data`` in ``~/src/manabot*``
  and Loopflow's ``~/.lf/workspaces/manabot-*/*`` checkouts
- ``~/.etude/cache/*``, ``~/.etude/sources/*``, old ``~/.etude/sessions/*``,
  old ``~/.etude/track/*``, and old ``~/.etude/launcher.sqlite.backup-*``

Uses Python's standard library only so it runs directly under macOS's
``/usr/bin/python3`` without creating or locking a virtual environment.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Iterable, Mapping, Optional, Sequence, Set, Tuple

GIB = 1024**3
MIB = 1024**2
ETUDE_PROTECTED_NAMES = frozenset(
    {
        "launcher.sqlite",
        "launcher.sqlite-wal",
        "launcher.sqlite-shm",
        "launcher.db",
        "colab-token.json",
        "controller-heartbeat",
        "server-heartbeat",
        "reservations",
        "statsdb",
        "server.log",
        "programs",
        "objects",
    }
)


@dataclass(frozen=True)
class Candidate:
    path: Path
    category: str
    retention_seconds: float
    checkout: Optional[Path] = None


@dataclass(frozen=True)
class Decision:
    candidate: Candidate
    action: str  # "remove" | "keep" | "dry_run" | "error"
    reason: str
    size_bytes: int


def format_bytes(size: int) -> str:
    if size >= GIB:
        return f"{size / GIB:.2f} GiB"
    if size >= MIB:
        return f"{size / MIB:.1f} MiB"
    return f"{size} B"


def _dir_size_bytes(path: Path) -> int:
    if path.is_symlink():
        return 0
    try:
        st = path.lstat()
    except OSError:
        return 0
    if not path.is_dir():
        return st.st_size
    total = 0
    stack = [path]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(Path(entry.path))
                        else:
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _newest_mtime(path: Path, max_entries: int = 2000) -> float:
    """Return the newest mtime across ``path`` and up to ``max_entries`` descendants."""
    try:
        newest = path.lstat().st_mtime
    except OSError:
        return time.time()
    if path.is_symlink() or not path.is_dir():
        return newest
    seen = 0
    stack = [path]
    while stack and seen < max_entries:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    seen += 1
                    try:
                        if entry.is_symlink():
                            continue
                        mtime = entry.stat(follow_symlinks=False).st_mtime
                        if mtime > newest:
                            newest = mtime
                        if entry.is_dir(follow_symlinks=False) and seen < max_entries:
                            stack.append(Path(entry.path))
                    except OSError:
                        continue
                    if seen >= max_entries:
                        break
        except OSError:
            continue
    return newest


def collect_open_paths(
    timeout_seconds: int = 30,
) -> Tuple[Optional[Set[Path]], Optional[str]]:
    """Return paths currently held open by running processes via ``lsof``."""
    try:
        proc = subprocess.run(
            ["lsof", "-n", "-P", "-Fn"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError:
        return None, "lsof not found"
    except subprocess.TimeoutExpired:
        return None, "lsof timed out"
    except OSError as exc:
        return None, f"lsof failed: {exc}"
    if proc.returncode not in (0, 1):
        return None, f"lsof exited {proc.returncode}"
    paths: Set[Path] = set()
    for line in proc.stdout.splitlines():
        if line.startswith("n/"):
            paths.add(Path(line[1:]))
    return paths, None


def _index_open_paths(open_paths: Set[Path]) -> Set[Path]:
    indexed: Set[Path] = set()
    for path in open_paths:
        indexed.add(path)
        for parent in path.parents:
            if parent in indexed:
                break
            indexed.add(parent)
    return indexed


def _is_held_open(
    candidate: Path, indexed_open_paths: Set[Path], resolved_parents: dict[Path, Path]
) -> bool:
    if candidate in indexed_open_paths:
        return True

    # The caller rules out symlink candidates. Siblings can share their
    # parent's resolved path when lsof reports the canonical spelling.
    parent = candidate.parent
    if parent not in resolved_parents:
        try:
            resolved_parents[parent] = parent.resolve()
        except OSError:
            return False
    return resolved_parents[parent] / candidate.name in indexed_open_paths


def _git_is_ignored_and_untracked(checkout: Path, target: Path) -> bool:
    """True only if ``target`` is ignored by git and contains zero tracked files."""
    try:
        rel = target.relative_to(checkout).as_posix()
    except ValueError:
        return False
    ignored = subprocess.run(
        ["git", "-C", str(checkout), "check-ignore", "-q", rel],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if ignored.returncode != 0:
        return False
    tracked = subprocess.run(
        ["git", "-C", str(checkout), "ls-files", "--", rel],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=False,
    )
    if tracked.returncode != 0:
        return False
    return not tracked.stdout.strip()


def resolve_workspaces_root(
    workspaces_root: Optional[Path],
    *,
    home: Path,
    env: Optional[Mapping[str, str]] = None,
) -> Path:
    if workspaces_root is not None:
        return workspaces_root.expanduser()
    env = os.environ if env is None else env
    if override := env.get("MANABOT_WORKSPACES", "").strip():
        return Path(override).expanduser()
    lf_home = env.get("LF_HOME", "").strip()
    return (Path(lf_home).expanduser() if lf_home else home / ".lf") / "workspaces"


def _child_directories(root: Path, prefix: str = "") -> Iterable[Path]:
    try:
        if root.is_symlink():
            return
        with os.scandir(root) as entries:
            for entry in entries:
                try:
                    if entry.name.startswith(prefix) and entry.is_dir(
                        follow_symlinks=False
                    ):
                        yield root / entry.name
                except OSError:
                    continue
    except OSError:
        return


def discover_checkouts(src_root: Path, workspaces_root: Path) -> list[Path]:
    entries = set(_child_directories(src_root, "manabot"))
    for bucket in _child_directories(workspaces_root, "manabot-"):
        entries.update(_child_directories(bucket))

    checkouts = []
    for entry in sorted(entries):
        git_path = entry / ".git"
        try:
            if not entry.is_symlink() and (git_path.is_dir() or git_path.is_file()):
                checkouts.append(entry)
        except OSError:
            continue
    return checkouts


def discover_candidates(
    *,
    home: Path,
    src_root: Path,
    workspaces_root: Path,
    cache_hours: float,
    runs_hours: float,
    etude_cache_hours: float,
    etude_track_days: float,
    backup_days: float,
) -> list[Candidate]:
    candidates: list[Candidate] = []

    # 1. Manabot user caches (~/.cache/manabot/*, ~/.cache/manabot-evals/*)
    for cache_dir in (home / ".cache" / "manabot", home / ".cache" / "manabot-evals"):
        if cache_dir.is_dir() and not cache_dir.is_symlink():
            for child in sorted(cache_dir.iterdir()):
                if not child.is_symlink():
                    candidates.append(
                        Candidate(child, "manabot-cache", cache_hours * 3600.0)
                    )

    # 2. Gitignored .runs and experiments/data in Manabot checkouts
    for checkout in discover_checkouts(src_root, workspaces_root):
        for rel_sub, category in (
            (".runs", "checkout-runs"),
            ("experiments/data", "checkout-data"),
        ):
            target = checkout / rel_sub
            try:
                if target.parent.is_symlink() or target.is_symlink():
                    continue
                if target.is_dir():
                    candidates.append(
                        Candidate(target, category, runs_hours * 3600.0, checkout)
                    )
            except OSError:
                continue

    # 3. Etude disposable caches (~/.etude/cache/*, ~/.etude/sources/*,
    #    old ~/.etude/sessions/*, old ~/.etude/track/*, old sqlite backups)
    etude_dir = home / ".etude"
    if etude_dir.is_dir() and not etude_dir.is_symlink():
        for subdir, category, retention_s in (
            ("cache", "etude-cache", etude_cache_hours * 3600.0),
            ("sources", "etude-sources", etude_cache_hours * 3600.0),
            ("sessions", "etude-sessions", etude_track_days * 86400.0),
            ("track", "etude-track", etude_track_days * 86400.0),
        ):
            root = etude_dir / subdir
            if root.is_dir() and not root.is_symlink():
                for child in sorted(root.iterdir()):
                    if not child.is_symlink():
                        candidates.append(Candidate(child, category, retention_s))

        live_db = etude_dir / "launcher.sqlite"
        if live_db.is_file() and live_db.stat().st_size > 0:
            for child in sorted(etude_dir.iterdir()):
                if child.is_symlink() or child.name in ETUDE_PROTECTED_NAMES:
                    continue
                if child.name.startswith("launcher.sqlite.backup-"):
                    candidates.append(
                        Candidate(child, "etude-backup", backup_days * 86400.0)
                    )

    return candidates


def evaluate_and_clean(
    candidates: Iterable[Candidate],
    *,
    dry_run: bool,
    open_paths: Optional[Set[Path]],
    now: Optional[float] = None,
) -> list[Decision]:
    ts = time.time() if now is None else now
    indexed_open_paths = _index_open_paths(open_paths) if open_paths else set()
    resolved_parents: dict[Path, Path] = {}
    decisions: list[Decision] = []
    for cand in candidates:
        if cand.path.is_symlink() or not cand.path.exists():
            continue
        if cand.path.name in ETUDE_PROTECTED_NAMES:
            decisions.append(Decision(cand, "keep", "protected", 0))
            continue
        if cand.checkout is not None and not _git_is_ignored_and_untracked(
            cand.checkout, cand.path
        ):
            decisions.append(
                Decision(cand, "keep", "not gitignored or has tracked files", 0)
            )
            continue
        if indexed_open_paths and _is_held_open(
            cand.path, indexed_open_paths, resolved_parents
        ):
            decisions.append(Decision(cand, "keep", "held open by live process", 0))
            continue
        newest = _newest_mtime(cand.path)
        age = ts - newest
        if age < cand.retention_seconds:
            decisions.append(
                Decision(
                    cand,
                    "keep",
                    f"recent ({age / 3600:.1f}h < {cand.retention_seconds / 3600:.1f}h)",
                    0,
                )
            )
            continue
        size = _dir_size_bytes(cand.path)
        if dry_run:
            decisions.append(Decision(cand, "dry_run", "eligible", size))
            continue
        try:
            if cand.path.is_dir():
                shutil.rmtree(cand.path)
            else:
                cand.path.unlink()
            decisions.append(Decision(cand, "remove", "removed", size))
        except OSError as exc:
            decisions.append(Decision(cand, "error", str(exc), 0))
    return decisions


def run_loopflow_cleanup(src_root: Path, *, dry_run: bool) -> int:
    script = src_root / "loopflow" / "scripts" / "disk-cleanup.sh"
    if not script.is_file():
        print(
            f"note: loopflow disk cleanup script not found at {script}", file=sys.stderr
        )
        return 0
    cmd = [str(script)] + (["--dry-run"] if dry_run else [])
    print(f"==> running {' '.join(cmd)}")
    proc = subprocess.run(cmd, check=False)
    return proc.returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reclaim disposable Manabot and Etude caches and run outputs."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List eligible candidates and reclaimable bytes without deleting.",
    )
    parser.add_argument(
        "--aggressive",
        action="store_true",
        help="Shorten retention (1h for caches/runs/sources, 2d for Etude tracks/sessions).",
    )
    parser.add_argument(
        "--also-loopflow",
        action="store_true",
        help="Also run ../loopflow/scripts/disk-cleanup.sh before Manabot cleanup.",
    )
    parser.add_argument(
        "--home",
        type=Path,
        default=Path.home(),
        help="Home directory containing .cache, .etude and .lf (default: ~).",
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=Path(os.environ.get("MANABOT_SRC", str(Path.home() / "src"))),
        help="Source directory containing manabot* checkouts (default: ~/src).",
    )
    parser.add_argument(
        "--workspaces-root",
        type=Path,
        help=(
            "Loopflow workspace directory containing manabot-* repo buckets "
            "(default: MANABOT_WORKSPACES, then LF_HOME/workspaces, "
            "then .lf/workspaces under --home)."
        ),
    )
    parser.add_argument("--cache-hours", type=float, default=None)
    parser.add_argument("--runs-hours", type=float, default=None)
    parser.add_argument("--etude-cache-hours", type=float, default=None)
    parser.add_argument("--etude-track-days", type=float, default=None)
    parser.add_argument("--backup-days", type=float, default=None)
    parser.add_argument(
        "--skip-open-check",
        action="store_true",
        help="Skip lsof active-file check (not recommended).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cache_hours = (
        args.cache_hours
        if args.cache_hours is not None
        else (1.0 if args.aggressive else 24.0)
    )
    runs_hours = (
        args.runs_hours
        if args.runs_hours is not None
        else (1.0 if args.aggressive else 6.0)
    )
    etude_cache_hours = (
        args.etude_cache_hours
        if args.etude_cache_hours is not None
        else (1.0 if args.aggressive else 24.0)
    )
    etude_track_days = (
        args.etude_track_days
        if args.etude_track_days is not None
        else (2.0 if args.aggressive else 7.0)
    )
    backup_days = (
        args.backup_days
        if args.backup_days is not None
        else (1.0 if args.aggressive else 2.0)
    )

    free_before = shutil.disk_usage(args.home).free
    if args.also_loopflow:
        rc = run_loopflow_cleanup(args.src_root, dry_run=args.dry_run)
        if rc != 0:
            print(f"warning: loopflow disk-cleanup exited {rc}", file=sys.stderr)

    open_paths: Optional[Set[Path]] = None
    if not args.skip_open_check:
        open_paths, err = collect_open_paths()
        if err is not None:
            print(
                f"error: refusing to delete without open-file check ({err})",
                file=sys.stderr,
            )
            if not args.dry_run:
                return 2

    candidates = discover_candidates(
        home=args.home,
        src_root=args.src_root,
        workspaces_root=resolve_workspaces_root(args.workspaces_root, home=args.home),
        cache_hours=cache_hours,
        runs_hours=runs_hours,
        etude_cache_hours=etude_cache_hours,
        etude_track_days=etude_track_days,
        backup_days=backup_days,
    )
    decisions = evaluate_and_clean(
        candidates, dry_run=args.dry_run, open_paths=open_paths
    )

    by_category: dict[str, int] = {}
    errors = 0
    for d in decisions:
        if d.action in ("remove", "dry_run"):
            by_category[d.candidate.category] = (
                by_category.get(d.candidate.category, 0) + d.size_bytes
            )
            if d.size_bytes >= 50 * MIB:
                tag = "would remove" if d.action == "dry_run" else "removed"
                print(
                    f"  {tag:12s} {format_bytes(d.size_bytes):>10s}  "
                    f"[{d.candidate.category}] {d.candidate.path}"
                )
        elif d.action == "error":
            errors += 1
            print(f"  error        {d.candidate.path}: {d.reason}", file=sys.stderr)

    total_bytes = sum(by_category.values())
    free_after = shutil.disk_usage(args.home).free
    mode = "DRY RUN" if args.dry_run else "CLEANED"
    print(
        f"\n[{mode}] total={format_bytes(total_bytes)} across {len(by_category)} categories:"
    )
    for cat, size in sorted(by_category.items(), key=lambda kv: kv[1], reverse=True):
        print(f"  {cat:16s} {format_bytes(size):>10s}")
    print(
        f"disk free: {format_bytes(free_before)} -> {format_bytes(free_after)} "
        f"(delta {format_bytes(max(0, free_after - free_before))})"
    )
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
