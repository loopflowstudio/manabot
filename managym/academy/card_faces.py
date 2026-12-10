"""Printed card faces by name, for the table's card frames.

`card_faces(names)` answers, for each requested name, what a
printed card shows besides its name, art and rules text: the mana cost in
symbols, its colours, the type line, the printed keywords and printed
power/toughness. The engine's definitions take precedence over faces imported
from Arena card tables. A permanent's
current power, toughness and continuous effects stay in the frame's projection,
and the browser asks only for names a viewer already sees, as with card art.

`name_match(name, request)` is the one decision of which definition a name
means, shared by faces, art images and art credits (`card_art`).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import closing
from functools import cache
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Literal, NamedTuple, TypedDict

import managym

# `ManaCost.cost` is indexed by the engine's `Color`: W, U, B, R, G, C, generic.
COLOR_SYMBOLS = ("W", "U", "B", "R", "G", "C")
GENERIC = 6
COLOR_NAMES = ("White", "Blue", "Black", "Red", "Green")
HYBRID_SYMBOLS = dict(zip((*COLOR_NAMES, "Colorless"), COLOR_SYMBOLS, strict=True))
PRINTED_TYPE_ORDER = (
    "Kindred",
    "Enchantment",
    "Artifact",
    "Land",
    "Creature",
    "Planeswalker",
    "Battle",
    "Instant",
    "Sorcery",
)


class CardFace(TypedDict):
    """What a printed face shows besides its name, art and rules text.

    A label several token definitions share ("Beast Token") answers only what
    they all print; a field they disagree on is `None`, never one of them.
    """

    cost: str | None
    # Its colours as letters in printed order (`["G", "W"]`): a colour
    # indicator or token colour when the definition sets one, else the cost's.
    # Empty for colourless cards and lands.
    colors: list[str] | None
    type_line: str | None
    keywords: list[str] | None
    power: int | None
    toughness: int | None


def cost_symbols(mana_cost: dict[str, Any] | None) -> str:
    """X, generic, hybrid, colored and Phyrexian symbols in printed order, then C."""
    if not mana_cost:
        return ""
    cost: list[int] = mana_cost["cost"]
    symbols = ["{X}"] * int(mana_cost.get("x", 0))
    if cost[GENERIC]:
        symbols.append(f"{{{cost[GENERIC]}}}")
    symbols += [
        f"{{{HYBRID_SYMBOLS[left]}/{HYBRID_SYMBOLS[right]}}}"
        for left, right in mana_cost.get("hybrid", [])
    ]
    symbols += [
        f"{{2/{HYBRID_SYMBOLS[color]}}}"
        for color in mana_cost.get("monocolored_hybrid", [])
    ]
    phyrexian = mana_cost.get("phyrexian", [0] * 5)
    for color in printed_order(
        [index for index in range(5) if cost[index] or phyrexian[index]]
    ):
        symbols += [f"{{{COLOR_SYMBOLS[color]}}}"] * cost[color]
        symbols += [f"{{{COLOR_SYMBOLS[color]}/P}}"] * phyrexian[color]
    symbols += ["{C}"] * cost[5]
    if not symbols and mana_cost.get("mana_value") == 0:
        return "{0}"
    return "".join(symbols)


def printed_order(colors: list[int]) -> list[int]:
    """Colors in printed order: around the WUBRG wheel from the start that
    covers them in the shortest arc, so {G}{W}, {W}{B} and {R}{W}."""
    if len(colors) < 2:
        return colors
    starts = [(max((color - start) % 5 for color in colors), start) for start in colors]
    _, start = min(starts)
    return sorted(colors, key=lambda color: (color - start) % 5)


def colors(definition: dict[str, Any]) -> list[str]:
    """The printed colours (CR 105.2, 202.2): an override, else the cost's symbols."""
    override = definition.get("color_override")
    if override is not None:
        found = {COLOR_NAMES.index(name) for name in override}
    else:
        mana_cost = definition.get("mana_cost") or {"cost": [0] * 7}
        found = {index for index in range(5) if mana_cost["cost"][index]}
        found.update(
            index for index, count in enumerate(mana_cost.get("phyrexian", [])) if count
        )
        for pair in mana_cost.get("hybrid", []):
            found.update(
                COLOR_NAMES.index(name) for name in pair if name in COLOR_NAMES
            )
        found.update(
            COLOR_NAMES.index(name)
            for name in mana_cost.get("monocolored_hybrid", [])
            if name in COLOR_NAMES
        )
    return [COLOR_SYMBOLS[index] for index in printed_order(sorted(found))]


def type_line(definition: dict[str, Any]) -> str:
    front = " ".join(
        [s.capitalize() for s in definition["supertypes"]]
        + sorted(definition["types"]["types"], key=PRINTED_TYPE_ORDER.index)
    )
    if definition.get("is_token"):
        front = f"Token {front}"
    subtypes = " ".join(definition["subtypes"])
    return f"{front} — {subtypes}" if subtypes else front


def face(definition: dict[str, Any]) -> CardFace:
    return CardFace(
        cost=cost_symbols(definition.get("mana_cost")),
        colors=colors(definition),
        type_line=type_line(definition),
        keywords=list(definition["keywords"]),
        power=definition.get("power"),
        toughness=definition.get("toughness"),
    )


def agreed[T](values: list[T]) -> T | None:
    return values[0] if all(value == values[0] for value in values) else None


def shared_face(matches: list[CardFace]) -> CardFace:
    """The fields every match prints alike; the rest are `None`."""
    return CardFace(
        cost=agreed([match["cost"] for match in matches]),
        colors=agreed([match["colors"] for match in matches]),
        type_line=agreed([match["type_line"] for match in matches]),
        keywords=agreed([match["keywords"] for match in matches]),
        power=agreed([match["power"] for match in matches]),
        toughness=agreed([match["toughness"] for match in matches]),
    )


# What a name is asked for. A deck entry (`card`) names the one card of that
# name (deck entries are never tokens). Anything else (`object`) names
# whatever a viewer sees by that label: a card, a token, or a copy of either,
# which takes the copied name (CR 707.2), so neither a name nor a token flag
# picks one definition when several share the name.
type NameRequest = Literal["card", "object"]


class NameMatch(NamedTuple):
    """The printed face and Scryfall printing a request resolves to. An
    unresolved label answers only what its definitions share and no printing:
    showing one of them would claim a cost, art and credit it may not have."""

    face: CardFace
    printing: str | None


def art_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def save_imported_faces(db: sqlite3.Connection, faces: Mapping[str, NameMatch]) -> None:
    db.executemany(
        """INSERT INTO imported_card_faces (name, slug, face_json, printing) VALUES (?,?,?,?)
        ON CONFLICT(name) DO UPDATE SET face_json=excluded.face_json, printing=excluded.printing""",
        (
            (name, art_slug(name), json.dumps(match.face), match.printing)
            for name, match in faces.items()
        ),
    )


def imported_matches(
    catalog: Path | None, names: Iterable[str], *, by_slug: bool = False
) -> dict[str, NameMatch]:
    """Load only the requested faces. Old Academy databases have no imports."""
    requested = tuple(dict.fromkeys(names))
    if not requested or catalog is None or not catalog.is_file():
        return {}
    column = "slug" if by_slug else "name"
    slots = ",".join("?" for _ in requested)
    with closing(
        sqlite3.connect(f"{catalog.resolve().as_uri()}?mode=ro", uri=True)
    ) as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_schema WHERE name='imported_card_faces'"
        ).fetchone():
            return {}
        rows = db.execute(
            f"SELECT {column}, face_json, printing FROM imported_card_faces WHERE {column} IN ({slots}) ORDER BY name",
            requested,
        )
        return {
            key: NameMatch(json.loads(face_json), printing)
            for key, face_json, printing in rows
        }


class CatalogDefinition(NamedTuple):
    """One definition: its pool row's kind and deck eligibility joined to its face."""

    deck_entry: bool
    match: NameMatch


@cache
def definitions_by_label() -> dict[str, list[CatalogDefinition]]:
    """Every definition by the label a viewer sees it under.

    The pool (`content_pool`) and the face table (`card_definitions_json`)
    join on `card_def_id`, the face table's index. Labels are pool registry
    names, so an emblem keeps "Emblem — Vivien Reid" though its rules name is
    empty. A deck entry is a non-fixture card (back faces, tokens, emblems and
    meld results never are).
    """
    faces = json.loads(managym.card_definitions_json())
    out: dict[str, list[CatalogDefinition]] = {}
    for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]:
        definition = CatalogDefinition(
            deck_entry=row["kind"] == "card" and not row["fixture"],
            match=NameMatch(face(faces[row["card_def_id"]]), row["scryfall_id"]),
        )
        out.setdefault(row["registry_name"], []).append(definition)
    # Older recordings use the bare subtype. A current catalog label takes precedence.
    _, renames = managym.catalog_token_renames()
    for space, old, new in renames:
        if space == "name" and new is not None and new in out:
            out.setdefault(old, out[new])
    return out


def name_match(name: str, request: NameRequest) -> NameMatch | None:
    """The one match decision behind faces, art and credits.

    A `card` request gets the deck entry of that name, never a back face or
    token. An `object` request gets the definition when only one carries the
    label, and otherwise (Ajani's Pridemate the card and the token, three
    Beast Tokens) only the fields they all print, with no printing. A retired
    token name ("Ally") resolves as the name its definitions carry now; the
    label itself is unchanged.
    """
    matches = [
        item.match
        for item in definitions_by_label().get(name, ())
        if request == "object" or item.deck_entry
    ]
    if not matches:
        return None
    if len(matches) == 1:
        return matches[0]
    return NameMatch(shared_face([match.face for match in matches]), None)


@cache
def names_by_slug() -> dict[str, str]:
    """The printed name each art slug stands for, retired token names included."""
    return {art_slug(name): name for name in reversed(definitions_by_label())}


def card_matches(
    keys: Iterable[str],
    request: NameRequest,
    catalog: Path | None,
    *,
    by_slug: bool = False,
) -> dict[str, NameMatch]:
    """Resolve engine labels first, then load the remaining imported faces together."""
    matches: dict[str, NameMatch] = {}
    missing: list[str] = []
    for key in dict.fromkeys(keys):
        name = names_by_slug().get(key) if by_slug else key
        if name is None or name not in definitions_by_label():
            missing.append(key)
        elif (match := name_match(name, request)) is not None:
            matches[key] = match
    return matches | imported_matches(catalog, missing, by_slug=by_slug)


def card_faces(
    names: list[str], request: NameRequest = "object", *, catalog: Path | None = None
) -> dict[str, CardFace]:
    return {
        name: match.face
        for name, match in card_matches(names, request, catalog).items()
    }
