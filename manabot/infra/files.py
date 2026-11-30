"""Atomic file replacement for retained run and report records."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import mkstemp
from typing import BinaryIO


@contextmanager
def atomic_output(path: Path) -> Iterator[BinaryIO]:
    """Replace the destination only after the complete sibling file closes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            yield output
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: str | Path, value: object) -> None:
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    os.replace(temporary, path)


@contextmanager
def exclusive_file_lock(path: Path) -> Iterator[None]:
    """Fence local filesystem writers; fail immediately if another owner is active."""
    import fcntl

    with path.open("a+b") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("evaluation already has an active attempt") from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
