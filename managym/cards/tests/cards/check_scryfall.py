"""Check the engine's printed faces against exact Scryfall printings.

Maintenance only. Rebuild the extension after changing the catalog.
Usage: uv run python managym/cards/tests/cards/check_scryfall.py --help
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

import managym
from managym.academy.card_faces import COLOR_SYMBOLS, colors, cost_symbols, type_line

USER_AGENT = "manabot-research/0.1"
REQUEST_INTERVAL = 0.1
TOKEN_LAYOUTS = {"token", "double_faced_token"}
NON_CARD_LAYOUTS = TOKEN_LAYOUTS | {
    "art_series",
    "emblem",
    "planar",
    "scheme",
    "vanguard",
}
INSETS = ("adventure", "omen", "prepared")
BACK_FACE_LAYOUTS = {"transform", "modal_dfc"}
TWO_FACES = BACK_FACE_LAYOUTS | {"adventure", "prepare", "double_faced_token"}
UNSUPPORTED_LAYOUTS = {"split", "flip", "aftermath", "reversible_card"}
PIPS = re.compile(r"\{([^{}]+)\}")

# Shared with the cards crate's unnamed_tokens_are_named_for_their_subtypes.
NAMED_TOKENS = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "explicit_token_names.json"
    ).read_text()
)


@dataclass(frozen=True)
class CatalogEntry:
    row: managym.PoolDefinition
    definition: dict
    back_definition: dict | None = None

    @property
    def label(self) -> str:
        return self.row["key"] or self.row["registry_name"]


def build_entries(
    rows: list[managym.PoolDefinition], definitions: list[dict]
) -> list[CatalogEntry]:
    kinds = {row["card_def_id"]: row["kind"] for row in rows}
    entries = []
    for row in rows:
        if row["fixture"] or not row["scryfall_id"]:
            continue
        if row["kind"] not in ("card", "token", "meld_result"):
            continue
        index = row["card_def_id"]
        definition = definitions[index]
        back = None
        if definition.get("back_face") and kinds.get(index + 1) == "back_face":
            candidate = definitions[index + 1]
            if candidate["name"] == definition["back_face"]:
                back = candidate
        entries.append(CatalogEntry(row, definition, back))
    return sorted(entries, key=lambda entry: entry.label)


def printed_pt(printed: int | None, cda: dict | None) -> str | None:
    if cda is None:
        return None if printed is None else str(printed)
    arithmetic = cda.get("Arithmetic", {})
    if arithmetic.get("op") == "Add":
        offset = arithmetic["left"].get("Fixed", 0) + arithmetic["right"].get(
            "Fixed", 0
        )
        if offset:
            return f"{offset}+*"
    return "*"


def engine_face(definition: dict) -> dict:
    pt = {}
    for static in definition.get("statics", ()):
        continuous = static.get("Continuous", {}) if isinstance(static, dict) else {}
        if continuous.get("characteristic_defining"):
            for modification in continuous["modifications"]:
                if isinstance(modification, dict) and "SetBasePt" in modification:
                    pt.update(modification["SetBasePt"])
    return {
        "name": definition["name"],
        "type_line": type_line(definition),
        "mana_cost": cost_symbols(definition.get("mana_cost")),
        "colors": colors(definition),
        **{
            field: printed_pt(definition.get(field), pt.get(field))
            for field in ("power", "toughness")
        },
        "loyalty": definition.get("loyalty"),
        "defense": definition.get("defense"),
    }


def parse_type_line(line: str) -> tuple[bool, list[str], list[str]]:
    front, _, subtypes = line.partition("—")
    words = front.split()
    token = words[:1] == ["Token"]
    return token, words[1:] if token else words, subtypes.split()


def normalize(field: str, value: object) -> object:
    if field == "type_line":
        return parse_type_line(value or "")
    if field == "mana_cost":
        return sorted(PIPS.findall(value or ""))
    if field == "colors":
        return frozenset(value or ())
    return None if value is None else str(value)


def compare_faces(engine: dict, scryfall: dict, label: str = "") -> list[str]:
    return [
        f"{label}{field} is {value!r}, Scryfall has {scryfall.get(field)!r}"
        for field, value in engine.items()
        if normalize(field, value) != normalize(field, scryfall.get(field))
    ]


def token_name(face: dict, key: str | None) -> str:
    return face["name"] if key in NAMED_TOKENS else f"{face['name']} Token"


def token_problems(entry: CatalogEntry, card: dict, faces: list[dict]) -> list[str]:
    engine = engine_face(entry.definition)
    key = entry.row["key"]
    if card["layout"] == "token":
        return compare_faces(engine, {**card, "name": token_name(card, key)})

    names = [token_name(face, key) for face in faces]
    matches = [
        compare_faces(engine, {**face, "name": name}, f"face {i}: ")
        for i, (face, name) in enumerate(zip(faces, names, strict=True), 1)
        if name == engine["name"]
    ]
    return (
        min(matches, key=len)
        if matches
        else [f"no token face named {engine['name']!r} in {names!r}"]
    )


def inset_face(face: dict) -> dict:
    if face.get("colors") is not None:
        return face
    symbols = set(COLOR_SYMBOLS) - {"C"}
    pips = PIPS.findall(face.get("mana_cost") or "")
    derived_colors = symbols.intersection(
        part for pip in pips for part in pip.split("/")
    )
    return {
        **face,
        "colors": sorted(derived_colors.union(face.get("color_indicator") or ())),
    }


def problems(entry: CatalogEntry, card: dict) -> list[str]:
    row, definition = entry.row, entry.definition
    layout = card["layout"]
    faces = card.get("card_faces") or []
    out = []
    if card["id"] != row["scryfall_id"]:
        out.append(f"printing id is {card['id']!r}, expected {row['scryfall_id']!r}")
    if row["kind"] == "card":
        key_set = entry.label.partition(".")[0]
        if card["set"] != key_set:
            out.append(f"printing is from {card['set']!r}, expected {key_set!r}")
        if layout in NON_CARD_LAYOUTS:
            return [*out, f"layout {layout!r} is not a game card"]
    elif row["kind"] == "token" and layout not in TOKEN_LAYOUTS:
        return [*out, f"layout {layout!r} is not a token"]
    elif row["kind"] == "meld_result" and (layout != "meld" or faces):
        return [*out, "meld result requires layout 'meld' with no card_faces"]

    if layout in UNSUPPORTED_LAYOUTS or (faces and layout not in TWO_FACES):
        return [*out, f"layout {layout!r} has no engine face structure"]
    if layout in TWO_FACES and len(faces) != 2:
        return [*out, f"layout {layout!r} needs two Scryfall faces, found {len(faces)}"]

    back_name = definition.get("back_face")
    if layout not in BACK_FACE_LAYOUTS and back_name:
        out.append(f"unexpected engine back face for layout {layout!r}")
    expected_modal = layout == "modal_dfc"
    if bool(definition.get("modal_back")) != expected_modal:
        out.append(f"modal_back must be {expected_modal} for layout {layout!r}")
    inset = None
    if layout == "prepare":
        inset = "prepared"
    elif layout == "adventure":
        inset = (
            "omen"
            if "Omen" in parse_type_line(faces[1]["type_line"])[2]
            else "adventure"
        )
    for key in INSETS:
        if key != inset and definition.get(key) is not None:
            out.append(f"unexpected engine {key} inset for layout {layout!r}")

    if row["kind"] == "token":
        return [*out, *token_problems(entry, card, faces)]
    if not faces:
        return [*out, *compare_faces(engine_face(definition), card)]

    front, second = faces
    if inset is not None:
        # Adventure, Omen and Prepare put the main face's colors on the card.
        front = {**front, "colors": card["colors"]}
        out.extend(compare_faces(engine_face(definition), front, "front: "))
        if definition.get(inset) is None:
            out.append(f"missing engine {inset} inset {second['name']!r}")
        else:
            out.extend(
                compare_faces(
                    engine_face(definition[inset]), inset_face(second), f"{inset}: "
                )
            )
    else:
        out.extend(compare_faces(engine_face(definition), front, "front: "))
        if entry.back_definition is not None:
            out.extend(
                compare_faces(engine_face(entry.back_definition), second, "back: ")
            )
        elif back_name:
            out.append(f"cannot pair engine back face {back_name!r}")
        else:
            out.append(f"missing engine back face {second['name']!r}")
    return out


def fetch(scryfall_id: str) -> dict:
    request = urllib.request.Request(
        f"https://api.scryfall.com/cards/{scryfall_id}",
        headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def bulk_printings(path: Path, ids: set[str]) -> dict[str, dict]:
    """Scan the archive once, keeping only selected printings in memory."""
    selected = {}
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for card in map(json.loads, source):
            if card["id"] in ids:
                selected[card["id"]] = card
                if len(selected) == len(ids):
                    break
    return selected


def main(
    argv: list[str] | None = None,
    *,
    fetch_card: Callable[[str], dict] = fetch,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--bulk", type=Path, help="local Scryfall Default Cards .jsonl.gz"
    )
    parser.add_argument(
        "--set", action="append", default=[], help="key prefix (repeatable)"
    )
    parser.add_argument(
        "--key", action="append", default=[], help="exact catalog key (repeatable)"
    )
    args = parser.parse_args(argv)
    entries = build_entries(
        managym.content_pool(managym.WORLD_SETUP)["definitions"],
        json.loads(managym.card_definitions_json()),
    )
    failures = 0
    for key in sorted(set(args.key) - {entry.row["key"] for entry in entries}):
        print(f"{key}: no catalog printing")
        failures += 1
    if args.set or args.key:
        keys, sets = set(args.key), set(args.set)
        entries = [
            entry
            for entry in entries
            if (key := entry.row["key"])
            and (key in keys or key.partition(".")[0] in sets)
        ]
    if args.bulk and entries:
        try:
            bulk = bulk_printings(
                args.bulk, {entry.row["scryfall_id"] for entry in entries}
            )
        except (OSError, ValueError, EOFError) as error:
            print(f"{args.bulk}: cannot read bulk printings: {error}")
            print(f"checked 0 definitions, {failures + 1} problems")
            return 1
    else:
        bulk = {}

    for i, entry in enumerate(entries):
        printing_id = entry.row["scryfall_id"]
        if args.bulk:
            card = bulk.get(printing_id)
            found = (
                problems(entry, card)
                if card
                else [f"printing {printing_id} is absent from bulk"]
            )
        else:
            if i:
                sleep(REQUEST_INTERVAL)
            try:
                card = fetch_card(printing_id)
            except (OSError, ValueError) as error:
                found = [f"cannot fetch printing {printing_id}: {error}"]
            else:
                found = problems(entry, card)
        for problem in found:
            print(f"{entry.label}: {problem}")
        failures += len(found)
    print(f"checked {len(entries)} definitions, {failures} problems")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
