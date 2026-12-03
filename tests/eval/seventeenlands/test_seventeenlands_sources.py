"""Exercise source admission and the live check without contacting 17Lands."""

from io import BytesIO
import json
from pathlib import Path
from urllib.request import Request

from pydantic import ValidationError
import pytest

from manabot.seventeenlands import client
from manabot.seventeenlands.cli import main
from manabot.seventeenlands.sources import (
    DEFAULT_SOURCES,
    Share,
    load_sources,
)

TOKEN = "a" * 32
DRAFT = "b" * 32
PUBLICATION = {
    "published_at": "https://example.org/show-notes",
    "published_in": "Public show notes",
}
HISTORY = {
    **PUBLICATION,
    "url": f"https://www.17lands.com/user_history/{TOKEN}",
    "account": r"Example — [A-F0-9]{4}",
}


def history_response(*accounts: str | None) -> bytes:
    return json.dumps(
        {
            "events": [
                {
                    "id": DRAFT,
                    "account": account,
                    "event_time": "2026-12-02 09:00",
                    "expansion": "Cube - Powered",
                    "format": "TradDraft",
                }
                for account in accounts
            ],
            "next_cursor": None,
        }
    ).encode()


@pytest.mark.parametrize(
    ("accounts", "diagnostic"),
    [
        (("Example — 1ABC", "Other#99999"), "Other#99999"),
        (("Private Example — 1ABC",), "Private Example"),
        ((None,), "no named accounts"),
        ((), "no named accounts"),
    ],
)
def test_check_rejects_unattributed_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    accounts: tuple[str | None, ...],
    diagnostic: str,
) -> None:
    def open_response(request: Request, *, timeout: int) -> BytesIO:
        assert request.full_url == f"{client.ORIGIN}/api/user_history/events/{TOKEN}"
        return BytesIO(history_response(*accounts))

    monkeypatch.setattr(client, "urlopen", open_response)
    with pytest.raises(client.AttributionMismatchError, match=diagnostic):
        client.fetch_history_events(
            client.SeventeenLandsClient(tmp_path), TOKEN, HISTORY["account"], live=True
        )


def test_check_reports_histories_event_links_and_gaps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    result = {
        "on_play": True,
        "won": True,
        "win_type": "ResultType_WinLoss",
        "game_end_reason": None,
        "game_number": 1,
    }
    game = {**result, "history_s3_path": "one-replay"}
    deck = f"https://www.17lands.com/deck/{DRAFT}/0?view=deck"
    replay = f"https://www.17lands.com/history/{DRAFT}/0/1"
    catalog = {
        "players": [
            {
                "slug": "example",
                "name": "Example",
                "shares": [HISTORY],
                "searched": ["Public Twitch commands"],
            },
            {
                "slug": "podcaster",
                "name": "Podcaster",
                "shares": [
                    {**PUBLICATION, "url": deck},
                    {**PUBLICATION, "url": replay},
                ],
                "searched": ["Podcast notes"],
            },
            {
                "slug": "gap",
                "name": "Gap",
                "shares": [],
                "searched": ["Public video descriptions"],
            },
        ]
    }
    path = tmp_path / "sources.json"
    path.write_text(json.dumps(catalog))
    seen: list[str] = []
    cache = tmp_path / "cache"
    account = "Example — 1ABC"

    def open_response(request: Request, *, timeout: int) -> BytesIO:
        seen.append(request.full_url)
        if request.full_url.endswith(TOKEN):
            return BytesIO(history_response(None, account))
        assert (
            request.full_url == f"{client.ORIGIN}/data/event_details?draft_id={DRAFT}"
        )
        return BytesIO(
            json.dumps(
                {
                    "details": {
                        "event_name": "PremierDraft",
                        "match_results": [
                            {"match_id": "match", "game_results": [result, game, game]}
                        ],
                    },
                }
            ).encode()
        )

    monkeypatch.setattr(client, "urlopen", open_response)
    monkeypatch.setattr(client, "sleep", lambda seconds: None)
    client.SeventeenLandsClient(cache).get(f"/api/user_history/events/{TOKEN}")
    # A previously valid cached name cannot establish live attribution.
    account = "Example — 2ABC"
    args = ["check", "--sources", str(path), "--cache-dir", str(cache)]
    assert main(args) == 0
    out, err = capsys.readouterr()
    assert "ok    history Example — 2ABC" in out
    assert "linked event 2 replayable games" in out
    assert "linked game 1 replayable game" in out
    assert "no public sources" in out
    assert not err

    account = "Other#99999"
    assert main(args) == 1
    out, err = capsys.readouterr()
    assert "AttributionMismatchError" in err
    assert "linked event 2 replayable games" in out

    seen.clear()
    assert main([*args, "--player", "gap"]) == 0
    assert not seen
    with pytest.raises(SystemExit) as unknown:
        main([*args, "--player", "unknown"])
    assert unknown.value.code == 2


def test_catalog_loads_roster_and_preserves_link_scope() -> None:
    catalog = load_sources(DEFAULT_SOURCES)
    assert len(catalog.players) == 11
    assert {
        player.slug
        for player in catalog.players
        if any(share.scope == "history" for share in player.shares)
    } == {"dafore", "lsv", "veveil"}
    deck, *_ = next(
        player for player in catalog.players if player.slug == "chord_o_calls"
    ).shares
    assert deck.scope == "event" and deck.game is None
    replay = Share(**PUBLICATION, url=f"https://17lands.com/history/{DRAFT}/1/2")
    assert replay.scope == "game"
    assert replay.game is not None
    assert replay.game.stem == f"{DRAFT}-1-2"


@pytest.mark.parametrize(
    ("share", "diagnostic"),
    [
        ({**PUBLICATION, "url": HISTORY["url"]}, "requires an account pattern"),
        ({**HISTORY, "account": "["}, "invalid account pattern"),
        (
            {**HISTORY, "url": f"https://17lands.com/details/{DRAFT}"},
            "account is only used",
        ),
    ],
)
def test_catalog_requires_account_exclusively_for_histories(
    share: dict[str, str], diagnostic: str
) -> None:
    with pytest.raises(ValidationError, match=diagnostic):
        Share.model_validate(share)
