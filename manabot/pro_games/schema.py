"""On-camera games, observed positions and the narration between them."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from managym.arena_log import ArenaPhase, ArenaResult, ArenaSeat, ArenaStep
from managym.card_capture import Zone

type GameId = Annotated[
    str, Field(pattern=r"^[a-z0-9-]+/[a-z0-9-]+/[a-z0-9-]+/g[1-9][0-9]*$")
]
type VideoId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{11}$")]
type Seconds = Annotated[int, Field(ge=0)]
type PlayerSlug = Annotated[str, Field(pattern=r"^[a-z0-9-]+$")]
type CardReference = Annotated[str, Field(min_length=1)]
type Evidence = Literal["frame", "caption", "both", "inferred"]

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
    slug: PlayerSlug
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

    def players_in_seat_order(
        self, slugs: tuple[PlayerSlug, PlayerSlug]
    ) -> tuple[Player, Player]:
        by_slug = {player.slug: player for player in self.players}
        first, second = slugs
        if first == second or by_slug.keys() != set(slugs):
            raise ValueError("seat players must match the cataloged players")
        return by_slug[first], by_slug[second]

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


class Selection(Record):
    game_id: GameId
    reason: str


class Catalog(Record):
    events: tuple[CatalogEvent, ...]
    selected: tuple[Selection, ...] = ()

    def games(self) -> dict[str, GameSource]:
        games: dict[str, GameSource] = {}
        for event in self.events:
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


@dataclass(frozen=True)
class CardFace:
    card_types: tuple[str, ...]
    is_token: bool


class Card(Record):
    name: str
    scryfall_id: str | None = None
    scryfall_uri: str | None = None
    type_line: str | None = None
    cost: str | None = None
    power: int | None = None
    toughness: int | None = None

    @cached_property
    def faces(self) -> tuple[CardFace, ...]:
        faces = []
        supertypes = {"Token", "Legendary", "Basic", "Snow", "World", "Ongoing"}
        for face in (self.type_line or "").split(" // "):
            words = face.partition(" — ")[0].split()
            faces.append(
                CardFace(
                    tuple(word for word in words if word not in supertypes),
                    "Token" in words,
                )
            )
        return tuple(faces)


class ObservedCard(Record):
    card: CardReference
    tapped: bool | None = None
    controller: ArenaSeat | None = None
    copy_of: CardReference | None = None
    face: Literal["front", "back"] | None = None
    card_types: tuple[str, ...] | None = None
    power: int | None = None
    toughness: int | None = None
    attacking: bool = False


class ObservedZone(Record):
    seat: ArenaSeat
    kind: Zone
    cards: tuple[ObservedCard, ...] = ()
    count: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def capacity(self) -> Self:
        if self.count is not None and self.count < len(self.cards):
            raise ValueError("zone count is smaller than its visible card count")
        return self


class Observation(Record):
    at_s: Seconds
    turn: int = Field(ge=1)
    active_seat: ArenaSeat
    phase: ArenaPhase | None = None
    step: ArenaStep | None = None
    life: dict[Annotated[int, Field(ge=1, le=2)], int] = Field(default_factory=dict)
    zones: tuple[ObservedZone, ...] = ()
    gap_before: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def unique_zones(self) -> Self:
        if len({(zone.seat, zone.kind) for zone in self.zones}) != len(self.zones):
            raise ValueError("duplicate observed zone")
        return self


class Play(Record):
    after_state: int = Field(ge=0)
    at_s: Seconds
    kind: Literal[
        "mulligan",
        "keep",
        "draw",
        "discard",
        "land",
        "cast",
        "resolve",
        "activate",
        "trigger",
        "attack",
        "block",
        "damage",
    ]
    seat: ArenaSeat | None = None
    target_seat: ArenaSeat | None = None
    card: CardReference | None = None
    targets: tuple[CardReference, ...] = ()
    text: str = Field(min_length=1)
    evidence: Evidence


class Ending(Record):
    at_s: Seconds
    how: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    text: str = Field(min_length=1)
    evidence: Evidence


class GameTranscript(Record):
    video: VideoSource
    players: tuple[PlayerSlug, PlayerSlug]
    starting_seat: ArenaSeat
    winner_seat: ArenaSeat | None = None
    result: ArenaResult
    ending: Ending
    states: tuple[Observation, ...] = Field(min_length=1)
    plays: tuple[Play, ...] = ()

    def card_references(self) -> set[str]:
        references = {reference for play in self.plays for reference in play.targets}
        references.update(play.card for play in self.plays if play.card is not None)
        for state in self.states:
            for zone in state.zones:
                for card in zone.cards:
                    references.add(card.card)
                    if card.copy_of is not None:
                        references.add(card.copy_of)
        return references


class DeckEntry(Record):
    card: int
    count: int = Field(gt=0)


class Deck(Record):
    main: tuple[DeckEntry, ...]
    sideboard: tuple[DeckEntry, ...]
