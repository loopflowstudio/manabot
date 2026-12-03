"""Read typed 17Lands replay and history responses through a paced disk cache."""

from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
import gzip
from hashlib import sha256
from pathlib import Path
import re
from time import monotonic, sleep
from typing import Annotated, Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from manabot.infra.files import atomic_output

ORIGIN = "https://www.17lands.com"
MIN_INTERVAL = 0.5
RETRY_DELAYS = (1.0, 2.0, 4.0)
MAX_RETRY_AFTER = 60.0
RETRY_STATUS = {429, 500, 502, 503, 504}


class SeventeenLandsClient:
    """One request clock for sequential reads from the public site."""

    def __init__(self, cache_dir: Path, *, min_interval: float = MIN_INTERVAL) -> None:
        if not MIN_INTERVAL <= min_interval < float("inf"):
            raise ValueError(
                f"17Lands request interval must be at least {MIN_INTERVAL}s"
            )
        self.cache_dir = cache_dir
        self.min_interval = min_interval
        self._next_request = 0.0

    def get(
        self,
        path: str,
        params: dict[str, str | int] | None = None,
        *,
        live: bool = False,
    ) -> bytes:
        """Return JSON bytes, bypassing the cached response when live checking."""
        url = ORIGIN + path
        if params:
            url += "?" + urlencode(params)
        cache = self.cache_dir / (sha256(url.encode()).hexdigest() + ".json")
        if not live and cache.is_file():
            return cache.read_bytes()

        request = Request(
            url, headers={"Accept": "application/json", "Accept-Encoding": "gzip"}
        )
        for delay in (*RETRY_DELAYS, None):
            sleep(max(0.0, self._next_request - monotonic()))
            self._next_request = monotonic() + self.min_interval
            try:
                with urlopen(request, timeout=30) as response:
                    body = response.read()
                break
            except HTTPError as error:
                if delay is None or error.code not in RETRY_STATUS:
                    raise
                retry_after = retry_after_seconds(error.headers.get("Retry-After"))
                if retry_after > MAX_RETRY_AFTER:
                    raise
                sleep(max(delay, retry_after))
            except (URLError, TimeoutError):
                if delay is None:
                    raise
                sleep(delay)

        if body.startswith(b"\x1f\x8b"):
            body = gzip.decompress(body)
        with atomic_output(cache) as output:
            output.write(body)
        return body


def retry_after_seconds(value: str | None) -> float:
    if not value:
        return 0.0
    if value.isdecimal():
        return float(value)
    try:
        when = parsedate_to_datetime(value)
    except ValueError:
        return 0.0
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


type JsonObject = dict[str, JsonValue]
type Seat = Literal[1, 2]


class GameRef(BaseModel):
    """17Lands uses zero-based indices in its public game links."""

    draft_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    match_index: int = Field(ge=0)
    game_index: int = Field(ge=0)

    @property
    def stem(self) -> str:
        return f"{self.draft_id}-{self.match_index}-{self.game_index}"


class GameResult(BaseModel):
    on_play: bool
    won: bool
    win_type: str
    game_end_reason: str | None
    game_number: int = Field(ge=1)
    history_s3_path: str | None = None
    total_turns: int | None = None
    mulligans: int | None = None
    opponent_mulligans: int | None = None


class GameSummary(GameResult):
    match_id: str
    event_name: str

    def winner(self, viewer: int, opponent: int) -> int | None:
        if self.win_type == "ResultType_WinLoss":
            return viewer if self.won else opponent
        return None


class MatchDetails(BaseModel):
    match_id: str
    game_results: list[GameResult]


class EventDetails(BaseModel):
    event_name: str
    match_results: list[MatchDetails]
    expansion: str = ""
    format: str = ""
    first_event_server_time: float | None = None

    def replay_refs(self, draft_id: str, game: GameRef | None = None) -> list[GameRef]:
        refs = [
            GameRef(draft_id=draft_id, match_index=match_index, game_index=game_index)
            for match_index, match in enumerate(self.match_results)
            for game_index, result in enumerate(match.game_results)
            if result.history_s3_path
        ]
        return refs if game is None else [ref for ref in refs if ref == game]

    def summary(self, ref: GameRef) -> GameSummary:
        match = self.match_results[ref.match_index]
        return GameSummary(
            **match.game_results[ref.game_index].model_dump(),
            match_id=match.match_id,
            event_name=self.event_name,
        )


class EventResponse(BaseModel):
    details: EventDetails


class DeckGroup(BaseModel):
    name: str
    cards: list[int]


class DeckBuild(BaseModel):
    groups: list[DeckGroup]


class HistoryInfo(BaseModel):
    history_path: str
    deck_build: DeckBuild


class History(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)
    seat_id: Seat
    opponent_seat_id: Seat
    events: list[JsonObject]


class HistoryEvent(BaseModel):
    id: str = Field(pattern=r"^[0-9a-f]{32}$")
    account: (
        Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] | None
    )
    expansion: str
    format: str
    event_time: datetime


class HistoryPage(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    events: list[HistoryEvent]


class AttributionMismatchError(ValueError):
    """The history page does not establish the catalog entry's account."""


def fetch_event_details(
    client: SeventeenLandsClient, draft_id: str, *, live: bool = False
) -> EventDetails:
    return EventResponse.model_validate_json(
        client.get("/data/event_details", {"draft_id": draft_id}, live=live)
    ).details


def fetch_history(
    client: SeventeenLandsClient, ref: GameRef
) -> tuple[DeckBuild, History]:
    info = HistoryInfo.model_validate_json(
        client.get("/data/history_info/", ref.model_dump())
    )
    history = History.model_validate_json(
        client.get("/data/history", {"history_path": info.history_path})
    )
    return info.deck_build, history


def fetch_history_events(
    client: SeventeenLandsClient,
    token: str,
    account_pattern: str,
    *,
    live: bool = False,
) -> list[HistoryEvent]:
    """Verify every named row on the first page before returning any of them."""
    page = HistoryPage.model_validate_json(
        client.get(f"/api/user_history/events/{token}", live=live)
    )
    events = [event for event in page.events if event.account is not None]
    if not events:
        raise AttributionMismatchError("history share returned no named accounts")
    for event in events:
        account = event.account
        if account is not None and not re.fullmatch(account_pattern, account):
            raise AttributionMismatchError(
                f"history share returned {account!r}, expected {account_pattern!r}"
            )
    return events
