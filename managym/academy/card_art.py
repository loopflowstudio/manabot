"""Same-origin Scryfall art, cached by printing identity with procedural fallback.

Which printing a name shows is `card_faces.name_match`'s decision, so a token
and a card sharing a name never borrow each other's art or credit.

Only explicit requests fetch art; catalog enumeration never warms the cache.
Credits are returned for requested names only, so another viewer's cached cards
cannot disclose their game. One lock serializes cold requests and atomic writes.
"""

from collections.abc import Callable
from functools import cache
import json
import os
from pathlib import Path
import tempfile
from threading import Lock
import time
from typing import Literal, TypedDict
from urllib.request import Request, urlopen

import managym
from managym.academy.card_faces import (
    NameMatch,
    NameRequest,
    art_slug,
    definitions_by_label,
    imported_matches,
    name_match,
)


class ArtCredit(TypedDict):
    artist: str
    source: str
    copyright: str


CARD_BACK = (
    "https://backs.scryfall.io/normal/0/a/0aeebaf5-8c7d-4636-9e82-8c27447861f7.jpg"
)
RETRY_SECONDS = 600
REQUEST_SPACING_SECONDS = 0.1  # Scryfall asks for 50-100 ms between requests.


@cache
def names_by_slug() -> dict[str, str]:
    """The printed name each art slug stands for, retired token names included."""
    return {art_slug(name): name for name in reversed(definitions_by_label())}


def printing(
    slug: str, request: NameRequest, imported: NameMatch | None = None
) -> str | None:
    """The Scryfall printing `slug` shows for this kind of request, if one."""
    name = names_by_slug().get(slug)
    match = imported if name is None else name_match(name, request)
    return match.printing if match is not None else None


def _fetch(url: str, accept: str) -> bytes:
    request = Request(
        url,
        headers={
            "User-Agent": f"managym-academy/{managym.__version__}",
            "Accept": accept,
        },
    )
    with urlopen(request, timeout=8) as response:
        return response.read()


class CardArt:
    """A directory of `<id>-<kind>.jpg` images and `<id>.json` credits."""

    def __init__(
        self,
        directory: Path,
        *,
        enabled: bool = True,
        fetch: Callable[[str, str], bytes] = _fetch,
    ) -> None:
        self.directory = directory
        self.enabled = enabled
        self.fetch = fetch
        self.lock = Lock()
        self.last_request = 0.0
        self.failed: dict[Path, float] = {}

    def image(
        self,
        slug: str,
        kind: Literal["art", "full"],
        request: NameRequest = "object",
        *,
        catalog: Path | None = None,
    ) -> Path | None:
        imported = None
        if self.enabled and slug not in names_by_slug():
            imported = imported_matches(catalog, [slug], by_slug=True).get(slug)
        identity = printing(slug, request, imported)
        if identity is None:
            return None
        size = "art_crop" if kind == "art" else "normal"
        return self._cached(
            self.directory / f"{identity}-{kind}.jpg",
            f"https://cards.scryfall.io/{size}/front/{identity[0]}/{identity[1]}/{identity}.jpg",
            credit=identity,
        )

    def back(self) -> Path | None:
        return self._cached(self.directory / "back-back.jpg", CARD_BACK)

    def credits(
        self,
        names: list[str],
        request: NameRequest = "object",
        *,
        catalog: Path | None = None,
    ) -> dict[str, ArtCredit]:
        """Credits already cached for these names, matched as `image` matches
        them so a credit names only art that was shown; never a cache-wide
        listing."""
        result: dict[str, ArtCredit] = {}
        if not self.enabled:
            return result
        slugs = {name: art_slug(name) for name in names}
        imported = imported_matches(
            catalog,
            (slug for slug in slugs.values() if slug not in names_by_slug()),
            by_slug=True,
        )
        for name, slug in slugs.items():
            identity = printing(slug, request, imported.get(slug))
            path = self.directory / f"{identity}.json"
            if identity is None or not path.is_file():
                continue
            body = json.loads(path.read_text())
            if all(isinstance(body.get(key), str) for key in ArtCredit.__annotations__):
                result[name] = ArtCredit(
                    artist=body["artist"],
                    source=body["source"],
                    copyright=body["copyright"],
                )
        return result

    def _cached(self, path: Path, url: str, credit: str | None = None) -> Path | None:
        """Return the cached image, fetching it (after its credit) on a miss."""
        if not self.enabled:
            return None
        # A warm image never queues behind another card's cold network request.
        if path.is_file():
            return path
        with self.lock:
            if path.is_file():
                return path
            if self.failed.get(path, 0) > time.monotonic():
                return None
            try:
                if credit is not None:
                    self._fetch_credit(credit)
                body = self._request(url, "image/jpeg")
                if not body.startswith(b"\xff\xd8"):
                    raise ValueError("not a JPEG")
                self._write(path, body)
                return path
            except (OSError, ValueError, KeyError, TypeError):
                self.failed[path] = time.monotonic() + RETRY_SECONDS
                return None

    def _fetch_credit(self, identity: str) -> None:
        path = self.directory / f"{identity}.json"
        if path.exists():
            return
        card = json.loads(
            self._request(
                f"https://api.scryfall.com/cards/{identity}", "application/json"
            )
        )
        artist = card.get("artist") or card.get("card_faces", [{}])[0].get("artist")
        if not isinstance(artist, str):
            raise ValueError("missing artist")
        credit = ArtCredit(
            artist=artist,
            source=f"https://scryfall.com/search?q=id%3A{identity}",
            copyright="© Wizards of the Coast LLC",
        )
        self._write(path, json.dumps(credit).encode())

    def _request(self, url: str, accept: str) -> bytes:
        elapsed = time.monotonic() - self.last_request
        time.sleep(max(0, REQUEST_SPACING_SECONDS - elapsed))
        self.last_request = time.monotonic()
        return self.fetch(url, accept)

    def _write(self, path: Path, body: bytes) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                stream.write(body)
                stream.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)


@cache
def card_art() -> CardArt:
    root = Path(os.environ.get("XDG_CACHE_HOME", str(Path.home() / ".cache")))
    return CardArt(
        Path(os.environ.get("ACADEMY_CARD_ART_DIR", str(root / "managym/card-art"))),
        enabled=os.environ.get("ACADEMY_CARD_ART", "on").lower() != "off",
    )
