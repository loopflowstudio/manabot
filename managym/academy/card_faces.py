"""Printed card faces by name, for the table's card frames.

`card_faces(names)` answers, for each requested name the engine defines, what a
printed card shows besides its name, art and rules text: the mana cost in
symbols, its colours, the type line, the printed keywords and printed
power/toughness. Every
value comes from the engine's own card definitions
(`managym.card_definitions_json`); nothing here is game state. A permanent's
current power, toughness and continuous effects stay in the frame's projection,
and the browser asks only for names a viewer already sees, as with card art.

`name_match(name, request)` is the one decision of which definition a name
means, shared by faces, art images and art credits (`card_art`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
import json
from typing import Any, Literal, NamedTuple, TypedDict

import managym

# `ManaCost.cost` is indexed by the engine's `Color`: W, U, B, R, G, C, generic.
COLOR_SYMBOLS = ("W", "U", "B", "R", "G", "C")
GENERIC = 6
HYBRID_SYMBOLS = {"White": "W", "Blue": "U", "Black": "B", "Red": "R", "Green": "G"}
COLOR_NAMES = ("White", "Blue", "Black", "Red", "Green")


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
    """`{X}{2}{W/U}{R}`: X, generic, hybrid, colored symbols in printed order, then C."""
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
    for color in printed_order([index for index in range(5) if cost[index]]):
        symbols += [f"{{{COLOR_SYMBOLS[color]}}}"] * cost[color]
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
        for pair in mana_cost.get("hybrid", []):
            found |= {COLOR_NAMES.index(name) for name in pair}
    return [COLOR_SYMBOLS[index] for index in printed_order(sorted(found))]


def type_line(definition: dict[str, Any]) -> str:
    front = " ".join(
        [s.capitalize() for s in definition["supertypes"]]
        + list(definition["types"]["types"])
    )
    if definition.get("is_token"):
        front = f"Token {front}"
    subtypes = " ".join(definition["subtypes"])
    return f"{front} — {subtypes}" if subtypes else front


@cache
def renamed_token_names() -> dict[str, str]:
    """Each retired token name and the name its definition has now.

    Recordings made before CR 111.4 naming label an unnamed token by its
    subtypes ("Ally"); today the same definition is "Ally Token". Lookups
    resolve the exact current name first and fall back to this table, so a
    retained label keeps its face and art while the label itself is unchanged.
    """
    _, records = managym.catalog_token_renames()
    return {old: new for space, old, new in records if space == "name" and new}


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


@dataclass
class NamedDefinitions:
    """The definitions sharing one printed name, split by kind."""

    card: NameMatch | None = None
    tokens: list[NameMatch] = field(default_factory=list)


@cache
def definitions_by_name() -> dict[str, NamedDefinitions]:
    """Every defined face and its printing by printed name.

    The face table (`card_definitions_json`) and the printing table
    (`content_pool`) list the same definitions in different orders and share
    no key, so each is grouped by name and kind. A token printing is kept only
    for a name one token carries; several are only ever answered together.
    Back faces and other non-token definitions count with cards; a name's
    first card wins.
    """
    faces: dict[tuple[str, bool], list[CardFace]] = {}
    for definition in json.loads(managym.card_definitions_json()):
        faces.setdefault((definition["name"], definition["is_token"]), []).append(
            face(definition)
        )
    printings: dict[tuple[str, bool], list[str | None]] = {}
    for row in managym.content_pool(managym.WORLD_SETUP)["definitions"]:
        key = (row["registry_name"], row["kind"] == "token")
        printings.setdefault(key, []).append(row["scryfall_id"])
    out: dict[str, NamedDefinitions] = {}
    for (name, is_token), matches in faces.items():
        ids = printings.get((name, is_token), [])
        entry = out.setdefault(name, NamedDefinitions())
        if is_token:
            printing = ids[0] if len(ids) == 1 else None
            entry.tokens = [NameMatch(match, printing) for match in matches]
        else:
            entry.card = NameMatch(matches[0], next(filter(None, ids), None))
    return out


def name_match(name: str, request: NameRequest) -> NameMatch | None:
    """The one match decision behind faces, art and credits.

    A `card` request gets the card of that name. An `object` request gets the
    definition when only one carries the name, and otherwise (Ajani's
    Pridemate the card and the token, three Beast Tokens) only the fields they
    all print, with no printing. A retired token name ("Ally") resolves as the
    name its definitions carry now; the label itself is unchanged.
    """
    known = definitions_by_name()
    entry = known.get(name)
    if entry is None and name in renamed_token_names():
        entry = known.get(renamed_token_names()[name])
    if entry is None:
        return None
    if request == "card":
        return entry.card
    matches = ([entry.card] if entry.card else []) + entry.tokens
    if len(matches) == 1:
        return matches[0]
    return NameMatch(shared_face([match.face for match in matches]), None)


def card_faces(
    names: list[str], request: NameRequest = "object"
) -> dict[str, CardFace]:
    found = {name: name_match(name, request) for name in names}
    return {name: match.face for name, match in found.items() if match is not None}
