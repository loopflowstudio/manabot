"""Retain original HTTP response bytes and retrieval dates for offline ingestion."""

from collections.abc import Callable
from datetime import UTC, datetime
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

from manabot.infra.files import atomic_json


def fetch(
    url: str,
    cache: Path,
    max_bytes: int | None = None,
    *,
    before_request: Callable[[], None] | None = None,
) -> tuple[Path, str]:
    """Cache the original response bytes and their retrieval date for offline reruns."""
    cache.parent.mkdir(parents=True, exist_ok=True)
    receipt = cache.with_suffix(cache.suffix + ".json")
    if cache.exists() and receipt.exists():
        retrieved = json.loads(receipt.read_text())
        if isinstance(retrieved, str):
            return cache, retrieved
        raise ValueError(f"{receipt}: expected a retrieval date")

    if before_request is not None:
        before_request()
    request = Request(url, headers={"User-Agent": "Manabot"})
    if max_bytes is not None:
        request.add_header("Range", f"bytes=0-{max_bytes - 1}")
    tmp = None
    try:
        with urlopen(request, timeout=30) as response:
            with NamedTemporaryFile(dir=cache.parent, delete=False) as output:
                tmp = Path(output.name)
                if max_bytes is None:
                    copyfileobj(response, output)
                else:
                    remaining = max_bytes
                    while remaining and (
                        chunk := response.read(min(remaining, 1 << 20))
                    ):
                        output.write(chunk)
                        remaining -= len(chunk)
        retrieved = datetime.now(UTC).date().isoformat()
        tmp.replace(cache)
        atomic_json(receipt, retrieved)
    except OSError as error:
        raise ValueError(f"{url}: {error}") from error
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)
    return cache, retrieved
