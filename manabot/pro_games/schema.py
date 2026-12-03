"""Catalogs, printing provenance and the timeline of a broadcast game."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from functools import cached_property
from typing import Annotated, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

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

    @model_validator(mode="after")
    def distinct_videos(self) -> Self:
        if len({source.video for source in self.sources}) != len(self.sources):
            raise ValueError("a game must have one range per video")
        return self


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

    def video_source(self, video: VideoId) -> VideoSource:
        for source in self.game.sources:
            if source.video == video:
                return source
        raise ValueError(f"video {video} is missing from catalog")


@dataclass(frozen=True)
class CardFace:
    card_types: tuple[str, ...]
    is_token: bool


class ArenaPrintingSource(Record):
    printing: Annotated[str, Field(pattern=r"^[a-z0-9]+/[^/\s]*[0-9][^/\s]*$")]
    rebalances: int = Field(gt=0)
    url: Annotated[str, Field(pattern=r"^https://\S+$")]


class Card(Record):
    name: str
    scryfall_id: str | None = None
    scryfall_uri: str | None = None
    type_line: str | None = None
    cost: str | None = None
    power: int | None = None
    toughness: int | None = None
    arena_source: ArenaPrintingSource | None = None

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


type ZoneAddress = tuple[ArenaSeat, Zone]
type ZoneCount = Annotated[int, Field(ge=0)]
type SeatNumber = Annotated[int, Field(ge=1, le=2)]


class CardState(ObservedCard):
    """Attributes of a visible card, with a one-based ordinal for duplicate copies."""

    zone: ZoneAddress
    nth: int | None = Field(default=None, ge=1)

    @model_serializer(mode="wrap")
    def serialize(self, handler: SerializerFunctionWrapHandler) -> dict[str, object]:
        # Missing state carries forward. An explicit null clears a field.
        return {
            key: value
            for key, value in handler(self).items()
            if key in self.model_fields_set
        }


class ZoneLook(Record):
    """The visible cards or count observed in a zone."""

    seat: ArenaSeat
    kind: Zone
    cards: tuple[ObservedCard, ...] | None = None
    count: ZoneCount | None = None

    @property
    def address(self) -> ZoneAddress:
        return self.seat, self.kind

    @model_validator(mode="after")
    def capacity(self) -> Self:
        if self.count is not None and self.count < len(self.cards or ()):
            raise ValueError("zone count is smaller than its visible card count")
        return self


class Turn(Record):
    entry: Literal["turn"]
    at_s: Seconds
    turn: int = Field(ge=1)
    active_seat: ArenaSeat


class Look(Record):
    entry: Literal["look"]
    at_s: Seconds
    phase: ArenaPhase | None = None
    step: ArenaStep | None = None
    life: dict[SeatNumber, int] = Field(default_factory=dict)
    zones: tuple[ZoneLook, ...] = ()
    cards: tuple[CardState, ...] = ()
    unobserved: tuple[ZoneAddress, ...] = ()
    gap_before: str | None = None
    note: str | None = None

    @model_validator(mode="after")
    def unique_zones(self) -> Self:
        observed = {zone.address for zone in self.zones}
        if len(observed) != len(self.zones) or observed.intersection(self.unobserved):
            raise ValueError("a look can describe each zone only once")
        return self


class CardMove(Record):
    card: CardReference | None = None
    from_zone: ZoneAddress | None = None
    to_zone: ZoneAddress | None = None
    concealed: bool = False

    @model_validator(mode="after")
    def has_endpoint(self) -> Self:
        if self.from_zone is None and self.to_zone is None:
            raise ValueError("a move needs a zone")
        named_arrival = self.to_zone is not None and self.card is not None
        if self.concealed and not named_arrival:
            raise ValueError("only a named arrival can be concealed")
        return self


class Play(Record):
    entry: Literal["play"]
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
    text: str = Field(min_length=1)
    evidence: Evidence
    moves: tuple[CardMove, ...] = ()
    cards: tuple[CardState, ...] = ()
    life_change: dict[SeatNumber, int] = Field(default_factory=dict)


type TimelineEntry = Annotated[Turn | Play | Look, Field(discriminator="entry")]


class Ending(Record):
    at_s: Seconds
    how: Literal["concession", "lethal_damage"]
    text: str = Field(min_length=1)
    evidence: Evidence


class GameTranscript(Record):
    video: VideoId
    players: tuple[PlayerSlug, PlayerSlug]
    starting_seat: ArenaSeat
    winner_seat: ArenaSeat | None = None
    result: ArenaResult
    ending: Ending
    timeline: tuple[TimelineEntry, ...] = Field(min_length=1)

    @property
    def looks(self) -> tuple[Look, ...]:
        return tuple(entry for entry in self.timeline if isinstance(entry, Look))

    @property
    def plays(self) -> tuple[Play, ...]:
        return tuple(entry for entry in self.timeline if isinstance(entry, Play))

    def card_references(self) -> set[str]:
        references: set[str] = set()
        cards: list[ObservedCard] = []
        for entry in self.timeline:
            if isinstance(entry, Play):
                references.update(
                    move.card for move in entry.moves if move.card is not None
                )
                cards.extend(entry.cards)
            elif isinstance(entry, Look):
                cards.extend(entry.cards)
                for zone in entry.zones:
                    cards.extend(zone.cards or ())
        for card in cards:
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
