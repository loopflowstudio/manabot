"""On-camera games, observed positions and the narration between them."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from managym.arena_log import ArenaResult, ArenaSeat
from managym.card_capture import Zone

type GameId = Annotated[
    str, Field(pattern=r"^[a-z0-9-]+/[a-z0-9-]+/[a-z0-9-]+/g[1-9][0-9]*$")
]
type VideoId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{11}$")]
type Seconds = Annotated[int, Field(ge=0)]
type Phase = Literal[
    "Phase_Beginning", "Phase_Main1", "Phase_Combat", "Phase_Main2", "Phase_Ending"
]
type Step = Literal[
    "Step_Untap",
    "Step_Upkeep",
    "Step_Draw",
    "Step_BeginCombat",
    "Step_DeclareAttack",
    "Step_DeclareBlock",
    "Step_CombatDamage",
    "Step_EndCombat",
    "Step_End",
    "Step_Cleanup",
]

ROSTER = {
    "depraz": "Jean-Emmanuel Depraz",
    "steuer": "Nathan Steuer",
    "dominguez": "Javier Domínguez",
    "manfield": "Seth Manfield",
    "schutz": "Stefan Schütz",
    "nielsen": "Simon Nielsen",
    "yukuhiro": "Ken Yukuhiro",
    "duke": "Reid Duke",
    "huschenbeth": "Arne Huschenbeth",
    "kassis": "Eli Kassis",
}


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class VideoSource(Record):
    video: VideoId
    start_s: Seconds
    end_s: Seconds

    @property
    def url(self) -> str:
        return f"https://www.youtube.com/watch?v={self.video}"

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.start_s >= self.end_s:
            raise ValueError("VOD source must have a positive duration")
        return self


class Player(Record):
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    decklist: str | None = None


class CatalogGame(Record):
    number: int = Field(ge=1)
    sources: tuple[VideoSource, ...] = Field(min_length=1)
    note: str | None = None


class Chatter(Record):
    url: str
    topic: str
    quote: str | None = None
    engagement: dict[str, int] = Field(default_factory=dict)


class CatalogMatch(Record):
    round: str = Field(pattern=r"^[a-z0-9-]+$")
    date: date
    format: str
    players: tuple[Player, Player]
    games: tuple[CatalogGame, ...]
    videos: tuple[VideoId, ...] = ()
    chatter: tuple[Chatter, ...] = ()

    @model_validator(mode="after")
    def has_recording(self) -> Self:
        if not (self.games or self.videos):
            raise ValueError("a cataloged match must link a recording")
        return self


class CatalogEvent(Record):
    slug: str = Field(pattern=r"^[a-z0-9-]+$")
    name: str
    source: str
    matches: tuple[CatalogMatch, ...] = ()
    searched_without_vod: bool = False


class Selection(Record):
    game_id: GameId
    reason: str


class Catalog(Record):
    events: tuple[CatalogEvent, ...]
    selected: tuple[Selection, ...] = ()

    def games(self) -> dict[str, GameSource]:
        games: dict[str, GameSource] = {}
        for event in self.events:
            if event.searched_without_vod and event.matches:
                raise ValueError(
                    f"{event.slug}: searched-without-VOD event has matches"
                )
            for match in event.matches:
                players = "-".join(sorted(player.slug for player in match.players))
                for game in match.games:
                    game_id = f"{event.slug}/{match.round}/{players}/g{game.number}"
                    if game_id in games:
                        raise ValueError(f"duplicate catalog game: {game_id}")
                    games[game_id] = GameSource(
                        event=event.name,
                        match=match,
                        game=game,
                    )
        ids = [selection.game_id for selection in self.selected]
        if len(ids) != len(set(ids)) or set(ids) - games.keys():
            raise ValueError("selection must contain unique catalog games")
        return games


class GameSource(Record):
    event: str
    match: CatalogMatch
    game: CatalogGame


class Card(Record):
    name: str
    scryfall_id: str
    scryfall_uri: str
    arena_id: Annotated[int, Field(gt=0)] | None = None
    type_line: str | None = None
    cost: str | None = None
    power: int | None = None
    toughness: int | None = None


class ObservedCard[CardId](Record):
    card: CardId
    tapped: bool | None = None
    controller: ArenaSeat | None = None
    copy_of: CardId | None = None
    face: Literal["front", "back"] | None = None
    card_types: tuple[str, ...] | None = None
    power: int | None = None
    toughness: int | None = None
    attacking: bool = False


class ObservedZone[CardId](Record):
    seat: ArenaSeat
    kind: Zone
    cards: tuple[ObservedCard[CardId], ...] = ()
    count: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def capacity(self) -> Self:
        if self.count is not None and self.count < len(self.cards):
            raise ValueError("zone count is smaller than its visible card count")
        return self


class Observation[CardId](Record):
    at_s: Seconds
    turn: int = Field(ge=1)
    active_seat: ArenaSeat
    phase: Phase | None = None
    step: Step | None = None
    life: dict[Annotated[int, Field(ge=1, le=2)], int] = Field(default_factory=dict)
    zones: tuple[ObservedZone[CardId], ...] = ()
    gap_before: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def unique_zones(self) -> Self:
        if len({(zone.seat, zone.kind) for zone in self.zones}) != len(self.zones):
            raise ValueError("duplicate observed zone")
        return self


class ZoneChange(Record):
    seat: ArenaSeat
    kind: Zone


class Play[CardId](Record):
    after_state: int = Field(ge=0)
    at_s: Seconds
    kind: Literal[
        "mulligan",
        "keep",
        "turn",
        "draw",
        "land",
        "cast",
        "resolve",
        "activate",
        "trigger",
        "attack",
        "block",
        "damage",
        "concede",
        "observe",
    ]
    seat: ArenaSeat | None = None
    card: CardId | None = None
    targets: tuple[CardId, ...] = ()
    text: str = Field(min_length=1)
    evidence: Literal["frame", "caption", "both", "inferred"]
    zones: tuple[ZoneChange, ...] = ()
    life: tuple[ArenaSeat, ...] = ()


class GameTrack[CardId](Record):
    starting_seat: ArenaSeat
    winner_seat: ArenaSeat | None
    result: ArenaResult
    states: tuple[Observation[CardId], ...] = Field(min_length=1)
    plays: tuple[Play[CardId], ...] = ()


class DeckEntry(Record):
    card: int
    count: int = Field(gt=0)


class Deck(Record):
    main: tuple[DeckEntry, ...]
    sideboard: tuple[DeckEntry, ...]


class GameTranscript(GameTrack[int]):
    game_id: GameId
    video: VideoSource
    decks: tuple[Deck | None, Deck | None]
