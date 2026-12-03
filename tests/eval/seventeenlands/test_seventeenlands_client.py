"""Check request pacing and retries without contacting 17Lands."""

from email.message import Message
import gzip
from io import BytesIO
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request

import pytest

from manabot.seventeenlands import client


def test_cached_reads_and_live_retries_share_request_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    now = 10.0
    request_times: list[float] = []

    def advance(seconds: float) -> None:
        nonlocal now
        now += seconds

    def open_response(request: Request, *, timeout: int) -> BytesIO:
        request_times.append(now)
        assert request.full_url == "https://www.17lands.com/data/cards?ids=1%2C2"
        assert timeout > 0
        if len(request_times) == 2:
            headers = Message()
            headers["Retry-After"] = "3"
            raise HTTPError(request.full_url, 429, "Try later", headers, None)
        body = b'{"cards":[]}' if len(request_times) == 1 else b'{"cards":[{"id":1}]}'
        return BytesIO(gzip.compress(body))

    monkeypatch.setattr(client, "monotonic", lambda: now)
    monkeypatch.setattr(client, "sleep", advance)
    monkeypatch.setattr(client, "urlopen", open_response)
    api = client.SeventeenLandsClient(tmp_path)
    query = {"ids": "1,2"}
    assert api.get("/data/cards", query) == b'{"cards":[]}'
    assert (
        client.SeventeenLandsClient(tmp_path).get("/data/cards", query)
        == b'{"cards":[]}'
    )
    assert api.get("/data/cards", query, live=True) == b'{"cards":[{"id":1}]}'
    assert api.get("/data/cards", query) == b'{"cards":[{"id":1}]}'
    assert request_times == [10.0, 10.5, 13.5]
