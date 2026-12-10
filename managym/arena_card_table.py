"""Resolve GRE card identities through a corpus card table and bundled Arena ids."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
import json
from pathlib import Path
from typing import Any
from uuid import UUID

from pydantic import BaseModel, TypeAdapter, field_validator

from .arena_log_reader import ArenaLogGame


class ArenaCard(BaseModel):
    name: str
    cost: str | None = None
    colors: list[str] | None = None
    type_line: str | None = None
    keywords: list[str] | None = None
    power: int | None = None
    toughness: int | None = None
    oracle_text: str = ""
    scryfall_id: str | None = None

    @field_validator("scryfall_id")
    @classmethod
    def printing_uuid(cls, value: str | None) -> str | None:
        try:
            return str(UUID(value)) if value else None
        except ValueError:
            return None


@cache
def arena_cards() -> dict[int, ArenaCard]:
    rows = json.loads(Path(__file__).with_name("arena_ids.json").read_text())
    return {
        row["arena_id"]: ArenaCard(name=row["name"])
        for row in rows.values()
        if row["arena_id"]
    }


@dataclass(frozen=True)
class ArenaCardCatalog:
    imported: dict[int, ArenaCard] | None = None

    def identify(self, obj: dict[str, Any]) -> ArenaCard:
        identities = card_identities(obj)
        for table in (self.imported or {}, arena_cards()):
            if (identity := matching_id(table, identities)) is not None:
                return table[identity]
        group = identities[0]
        # Zero is the Arena exporter's explicit placeholder for an unmapped printing.
        if self.imported is None and group < 0:
            raise ValueError(
                f"Card #{group} is a corpus card id; open the log with its cards.json"
            )
        if self.imported is not None and group != 0:
            raise ValueError(
                f"Card #{group} is missing from cards.json and the bundled Arena ids"
            )
        return ArenaCard(name=f"Card #{group}")

    def imported_for(self, game: ArenaLogGame) -> dict[int, ArenaCard]:
        """Select the corpus rows resolved by card objects in this game."""
        if not self.imported:
            return {}
        used = {}
        for state in game.states:
            for obj in state.message.get("gameObjects", ()):
                if obj.get("type") == "GameObjectType_Ability":
                    continue
                if (
                    identity := matching_id(self.imported, card_identities(obj))
                ) is not None:
                    used[identity] = self.imported[identity]
        return used


def card_identities(obj: dict[str, Any]) -> tuple[int, ...]:
    base = obj.get("grpId") or 0
    group = obj.get("overlayGrpId") or base
    return (group, base) if group > 0 and base and base != group else (group,)


def matching_id(table: dict[int, ArenaCard], identities: tuple[int, ...]) -> int | None:
    return next((identity for identity in identities if identity in table), None)


def read_card_table(source: str | bytes) -> ArenaCardCatalog:
    return ArenaCardCatalog(TypeAdapter(dict[int, ArenaCard]).validate_json(source))


def find_card_table(log: Path) -> Path | None:
    return next(
        (
            path
            for parent in log.expanduser().resolve().parents
            if (path := parent / "cards.json").is_file()
        ),
        None,
    )
