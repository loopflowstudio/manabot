"""Catalog of 17Lands shares and their publication evidence."""

from pathlib import Path
import re
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    StringConstraints,
    field_validator,
    model_validator,
)

from manabot.seventeenlands.client import GameRef

DEFAULT_SOURCES = Path("content/seventeenlands/sources.json")
SHARE_PATH = re.compile(
    r"/(?:(?:user_history|details)/[0-9a-f]{32}|"
    r"draft/[0-9a-f]{32}(?:/[0-9]+/[0-9]+)?|"
    r"deck/[0-9a-f]{32}(?:/[0-9]+)?|"
    r"history/[0-9a-f]{32}/[0-9]+/[0-9]+)/?"
)
type NonemptyText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1)
]


class Share(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: NonemptyText
    account: NonemptyText | None = None
    published_at: HttpUrl
    published_in: NonemptyText

    @field_validator("url")
    @classmethod
    def validate_url(cls, value: str) -> str:
        url = urlsplit(value)
        if (
            url.scheme != "https"
            or url.netloc not in {"17lands.com", "www.17lands.com"}
            or not SHARE_PATH.fullmatch(url.path)
        ):
            raise ValueError(
                "expected a 17Lands user_history, details, draft, deck, or history URL"
            )
        return value

    @model_validator(mode="after")
    def validate_account(self) -> Self:
        if self.scope == "history":
            if self.account is None:
                raise ValueError("a user_history share requires an account pattern")
            try:
                re.compile(self.account)
            except re.error as error:
                raise ValueError(f"invalid account pattern: {error}") from error
        elif "account" in self.model_fields_set:
            raise ValueError("account is only used on user_history shares")
        return self

    @property
    def path_parts(self) -> list[str]:
        return urlsplit(self.url).path.strip("/").split("/")

    @property
    def scope(self) -> Literal["history", "event", "game"]:
        kind = self.path_parts[0]
        if kind == "user_history":
            return "history"
        if kind == "history":
            return "game"
        return "event"

    @property
    def identifier(self) -> str:
        """The history token or draft ID in the share URL."""
        return self.path_parts[1]

    @property
    def game(self) -> GameRef | None:
        if self.scope != "game":
            return None
        _, draft_id, match, game = self.path_parts
        return GameRef(draft_id=draft_id, match_index=int(match), game_index=int(game))


class PlayerSources(BaseModel):
    model_config = ConfigDict(extra="forbid")

    slug: str = Field(pattern=r"^[a-z0-9]+(?:_[a-z0-9]+)*$")
    name: NonemptyText
    aliases: list[NonemptyText] = Field(default_factory=list)
    shares: list[Share]
    searched: list[NonemptyText] = Field(min_length=1)


class SourceCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    players: list[PlayerSources] = Field(min_length=1)

    @field_validator("players")
    @classmethod
    def unique_slugs(cls, players: list[PlayerSources]) -> list[PlayerSources]:
        if len({player.slug for player in players}) != len(players):
            raise ValueError("player slugs must be unique")
        return players


def load_sources(path: Path) -> SourceCatalog:
    return SourceCatalog.model_validate_json(path.read_bytes())
