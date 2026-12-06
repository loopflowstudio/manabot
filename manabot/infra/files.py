"""Atomic file replacement for retained run and report records."""

from collections.abc import Iterator
from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import mkstemp
from typing import BinaryIO


@contextmanager
def atomic_output(path: Path, *, overwrite: bool = True) -> Iterator[BinaryIO]:
    """Publish the complete hidden sibling, optionally requiring a new destination."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = mkstemp(dir=path.parent, prefix=".")
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as output:
            yield output
        if overwrite:
            temporary.replace(path)
        else:
            path.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path: str | Path, value: object, *, overwrite: bool = True) -> None:
    with atomic_output(Path(path), overwrite=overwrite) as output:
        output.write(
            (
                json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
            ).encode()
        )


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
