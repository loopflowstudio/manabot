"""Default art uses only explicit visible-name requests, with no test network."""

import importlib.metadata
import io
import json
from pathlib import Path
from urllib.request import Request

from fastapi.testclient import TestClient
import pytest

import managym
from managym import recording
from managym.academy import card_art, server
from managym.academy.card_art import CardArt, art_slug, printing

JPEG = b"\xff\xd8test-image"
NAME = "Aang's Iceberg"


AJANI_CARD = "f70d1452-6b61-4c63-841f-4256ac498e9f"
AJANI_TOKEN = "b0819e8e-fb7e-43c7-a7cf-d768f43193ac"


def test_a_name_a_card_and_a_token_share_shows_the_card_only_to_a_deck_entry() -> None:
    """Ajani's Pridemate the card and the token have their own printings. A
    deck entry shows the card's; a permanent of that name, which may be the
    token or a copy of the card, shows neither."""
    rows = {
        row["key"]: row
        for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]
    }
    assert rows["m11.ajanis_pridemate"]["scryfall_id"] == AJANI_CARD
    assert rows["token.ajanis_pridemate"]["scryfall_id"] == AJANI_TOKEN
    slug = art_slug("Ajani's Pridemate")
    assert printing(slug, "card") == AJANI_CARD
    assert printing(slug, "object") is None
    assert printing(art_slug("Tarmogoyf"), "object") is None
    assert printing(art_slug("Cadet"), "card") is None
    assert printing(art_slug("Cadet"), "object")


def test_a_name_several_tokens_share_has_no_printing() -> None:
    """Three Beast definitions are all "Beast Token"; no one printing is theirs."""
    rows = managym.content_pool(managym.WORLD_SETUP)["definitions"]
    beasts = [row for row in rows if row["registry_name"] == "Beast Token"]
    assert len(beasts) == 3
    assert printing(art_slug("Beast Token"), "object") is None
    assert printing(art_slug("Beast"), "object") is None
    ally = printing(art_slug("Ally Token"), "object")
    assert ally and printing(art_slug("Ally"), "object") == ally


def test_credits_follow_the_art_each_request_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for identity, artist in [
        (AJANI_CARD, "Card Artist"),
        (AJANI_TOKEN, "Token Artist"),
    ]:
        (tmp_path / f"{identity}.json").write_text(
            json.dumps({"artist": artist, "source": "s", "copyright": "c"})
        )
    art = CardArt(tmp_path, fetch=_fetch)
    monkeypatch.setattr(server, "card_art", lambda: art)
    name = "Ajani's Pridemate"
    with TestClient(server.app) as client:
        seen = client.get("/api/card-art/credits", params={"names": name}).json()
        deck = client.get("/api/card-art/credits", params={"cards": name}).json()
        assert client.get(f"/api/card-art/art/{art_slug(name)}.jpg").status_code == 204
    assert seen == {}
    assert deck[name]["artist"] == "Card Artist"


def _fetch(url: str, accept: str) -> bytes:
    if accept == "application/json":
        return json.dumps({"artist": "Test Artist"}).encode()
    return JPEG


def test_art_miss_hit_full_and_credits_are_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    art = CardArt(tmp_path, fetch=_fetch)
    monkeypatch.setattr(server, "card_art", lambda: art)
    slug = art_slug(NAME)
    with TestClient(server.app) as client:
        response = client.get(f"/api/card-art/art/{slug}.jpg")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"
        assert response.content == JPEG
        # A name's printing can change across upgrades: revalidate, never immutable.
        assert response.headers["cache-control"] == "no-cache"
        etag = response.headers["etag"]
        unchanged = client.get(
            f"/api/card-art/art/{slug}.jpg", headers={"If-None-Match": etag}
        )
        assert unchanged.status_code == 304 and not unchanged.content

        def offline(url: str, accept: str) -> bytes:
            raise AssertionError("cache hit must not fetch")

        art.fetch = offline
        assert client.get(f"/api/card-art/art/{slug}.jpg").content == JPEG
        assert client.get("/api/card-art/credits").json() == {}
        credits = client.get("/api/card-art/credits", params={"names": NAME}).json()
        assert credits[NAME]["artist"] == "Test Artist"
        assert (
            client.get("/api/card-art/credits", params={"names": "Other card"}).json()
            == {}
        )
        art.fetch = _fetch
        assert client.get(f"/api/card-art/full/{slug}.jpg").content == JPEG
        back = client.get("/api/card-art/back.jpg")
        assert back.content == JPEG and "immutable" in back.headers["cache-control"]
        assert client.get("/api/card-art/art/unknown.jpg").status_code == 204
        assert (
            client.get("/api/card-art/art/aang-and-la-ocean-s-fury.jpg").status_code
            == 204
        )
        assert client.get("/api/card-art/art/zeppelin.jpg").status_code == 204


def test_failure_is_memoized_and_off_switch_never_fetches(tmp_path: Path) -> None:
    def unavailable(url: str, accept: str) -> bytes:
        raise OSError("offline")

    art = CardArt(tmp_path, fetch=unavailable)
    assert art.image(art_slug(NAME), "art") is None

    def unexpected(url: str, accept: str) -> bytes:
        raise AssertionError("must not retry during failure memo")

    art.fetch = unexpected
    assert art.image(art_slug(NAME), "art") is None
    art.enabled = False
    assert art.image(art_slug(NAME), "full") is None
    assert art.back() is None
    assert art.credits([NAME]) == {}


def test_seeded_cache_works_without_fetcher(tmp_path: Path) -> None:
    identity = printing(art_slug(NAME), "object")
    (tmp_path / f"{identity}-art.jpg").write_bytes(JPEG)

    def unexpected(url: str, accept: str) -> bytes:
        raise AssertionError("seeded cache fetched")

    art = CardArt(tmp_path, fetch=unexpected)
    assert art.image(art_slug(NAME), "art").read_bytes() == JPEG


def _without_installed_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """A source launch: no `managym` distribution metadata on the path."""
    distribution = importlib.metadata.distribution

    def missing_distribution(name: str) -> importlib.metadata.Distribution:
        if name == "managym":
            raise importlib.metadata.PackageNotFoundError(name)
        return distribution(name)

    monkeypatch.setattr(importlib.metadata, "distribution", missing_distribution)


def test_source_launch_fetches_uncached_art(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _without_installed_metadata(monkeypatch)
    requests: list[Request] = []

    def scryfall(request: Request, timeout: float, context: object = None) -> io.BytesIO:
        requests.append(request)
        if request.get_header("Accept") == "application/json":
            return io.BytesIO(json.dumps({"artist": "Test Artist"}).encode())
        return io.BytesIO(JPEG)

    monkeypatch.setattr(card_art, "urlopen", scryfall)
    art = CardArt(tmp_path)
    monkeypatch.setattr(server, "card_art", lambda: art)
    with TestClient(server.app) as client:
        response = client.get(f"/api/card-art/full/{art_slug(NAME)}.jpg")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    assert response.content == JPEG
    assert [request.get_header("Accept") for request in requests] == [
        "application/json",
        "image/jpeg",
    ]
    assert {request.get_header("User-agent") for request in requests} == {
        f"managym-academy/{managym.__version__}"
    }


def test_source_launch_records_the_engine_version(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _without_installed_metadata(monkeypatch)
    assert managym.__version__ == managym._managym.__version__
    identities = recording.runtime_identities.__wrapped__()
    assert identities["managym_version"] == managym.__version__


def test_a_retired_token_name_reads_its_current_printing() -> None:
    def shown(name: str) -> str | None:
        return printing(art_slug(name), "object")

    assert shown("Ally") == shown("Ally Token")
    assert shown("Treasure") == shown("Treasure Token")
    assert shown("Island Token") is None
