"""Check the engine's printed faces against exact Scryfall printings.

CI uses the same comparisons against the checked-in printing snapshot.
Rebuild the extension after changing the catalog.
Usage: uv run python managym/cards/tests/cards/check_scryfall.py --help
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import gzip
import http.client
from itertools import batched
import json
from pathlib import Path
import re
import sys
import time
import urllib.request

import managym
from managym.academy.card_faces import COLOR_SYMBOLS, colors, cost_symbols, type_line

USER_AGENT = "manabot-research/0.1"
REQUEST_INTERVAL = 0.15
COLLECTION_SIZE = 75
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
SNAPSHOT = Path("managym/tests/fixtures/scryfall_cards")

# Shared with the cards crate's unnamed_tokens_are_named_for_their_subtypes.
NAMED_TOKENS = json.loads(
    (
        Path(__file__).parent.parent / "fixtures" / "explicit_token_names.json"
    ).read_text()
)
EXCEPTIONS = json.loads(
    (
        Path(__file__).resolve().parents[3] / "tests/fixtures/scryfall_exceptions.json"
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


def printing_rows(rows: list[managym.PoolDefinition]) -> list[managym.PoolDefinition]:
    return [
        row
        for row in rows
        if row["scryfall_id"]
        and not row["fixture"]
        and row["kind"] in ("card", "token", "meld_result")
    ]


def load_snapshot(directory: Path) -> dict[str, dict]:
    cards = {}
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                try:
                    card = json.loads(line)
                    printing_id = card["id"]
                    if not isinstance(printing_id, str) or not printing_id:
                        raise ValueError("expected a printing ID")
                    if card["set"] != path.stem:
                        raise ValueError(
                            f"printing {printing_id} belongs to {card['set']}"
                        )
                    if printing_id in cards:
                        raise ValueError(f"duplicate printing ID {printing_id}")
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}:{number}: {error}") from error
                cards[printing_id] = card
    return cards


def build_entries(
    rows: list[managym.PoolDefinition], definitions: list[dict]
) -> list[CatalogEntry]:
    backs = {}
    for row in rows:
        if row["kind"] == "back_face":
            index = row["card_def_id"]
            back = definitions[index]
            backs[index, back["name"]] = back
    entries = []
    for row in printing_rows(rows):
        index = row["card_def_id"]
        definition = definitions[index]
        back = backs.get((index + 1, definition.get("back_face")))
        entries.append(CatalogEntry(row, definition, back))
    return sorted(entries, key=lambda entry: entry.label)


def printed_pt(printed: int | None, cda: dict | str | None) -> str | None:
    if cda is None:
        return None if printed is None else str(printed)
    match cda:
        case {"Fixed": value}:
            return str(value)
        case {"Arithmetic": {"op": "Add", "left": left, "right": right}}:
            offset = sum(
                term.get("Fixed", 0) for term in (left, right) if isinstance(term, dict)
            )
            if offset:
                return f"{offset}+*"
    return "*"


def engine_face(definition: dict) -> dict:
    pt = {}
    for static in definition.get("statics", ()):
        continuous = static.get("Continuous") if isinstance(static, dict) else None
        if continuous is None:
            continue
        mods = continuous["modifications"]
        # Station's stat box belongs to the striation, not the base face.
        striation = (
            continuous.get("scope") == "This"
            and continuous.get("condition") is not None
            and "Spacecraft" in definition.get("subtypes", ())
            and "BecomeCreature" in mods
        )
        if continuous["characteristic_defining"] or striation:
            for modification in mods:
                match modification:
                    case {"SetBasePt": values}:
                        pt.update(values)
    return {
        "name": definition["name"],
        "type_line": type_line(definition),
        "mana_cost": cost_symbols(definition.get("mana_cost")),
        "colors": colors(definition),
        "power": printed_pt(definition.get("power"), pt.get("power")),
        "toughness": printed_pt(definition.get("toughness"), pt.get("toughness")),
        "loyalty": definition.get("loyalty"),
        "defense": definition.get("defense"),
    }


def normalize(field: str, value: object) -> object:
    if field == "type_line":
        front, _, subtypes = (value or "").partition("—")
        return front.split(), subtypes.split()
    if field == "mana_cost":
        return sorted(PIPS.findall(value or ""))
    if field == "colors":
        return frozenset(value or ())
    return None if value is None else str(value)


def compare_faces(
    engine: dict, scryfall: dict, label: str = "", *, exceptions: dict | None = None
) -> list[str]:
    exceptions = exceptions or {}
    out = []
    for field, value in engine.items():
        actual = scryfall.get(field)
        left, right = normalize(field, value), normalize(field, actual)
        if (exception := exceptions.get(field)) is not None:
            reason = exception.get("reason")
            if not isinstance(reason, str) or not reason.strip():
                out.append(f"{label}Scryfall exception for {field} needs a reason")
            elif left != right and (left, right) == (
                normalize(field, exception["engine"]),
                normalize(field, exception["scryfall"]),
            ):
                continue
            else:
                out.append(f"{label}stale Scryfall exception for {field}: {reason}")
        if left != right:
            out.append(f"{label}{field} is {value!r}, Scryfall has {actual!r}")
    out.extend(
        f"{label}stale Scryfall exception for unknown field {field}"
        for field in sorted(exceptions.keys() - engine.keys())
    )
    return out


def token_problems(
    engine: dict, faces: list[dict], key: str, exceptions: dict
) -> list[str]:
    if key not in NAMED_TOKENS:
        faces = [face | {"name": f"{face['name']} Token"} for face in faces]
    if len(faces) == 1:
        return compare_faces(engine, faces[0], exceptions=exceptions)
    matches = [
        compare_faces(engine, face, f"face {i}: ", exceptions=exceptions)
        for i, face in enumerate(faces, 1)
        if face["name"] == engine["name"]
    ]
    if matches:
        return min(matches, key=len)
    names = [face["name"] for face in faces]
    return [f"no token face named {engine['name']!r} in {names!r}"]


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
    # Scryfall calls a token card with two Roles on one face a flip card.
    if row["kind"] == "token" and layout == "flip":
        layout = "double_faced_token"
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
        subtypes = faces[1]["type_line"].partition("—")[2].split()
        inset = "omen" if "Omen" in subtypes else "adventure"
    for key in INSETS:
        if key != inset and definition.get(key) is not None:
            out.append(f"unexpected engine {key} inset for layout {layout!r}")

    engine = engine_face(definition)
    exceptions = EXCEPTIONS.get(row["scryfall_id"], {})
    if row["kind"] == "token":
        return out + token_problems(engine, faces or [card], row["key"], exceptions)
    if not faces:
        return out + compare_faces(engine, card, exceptions=exceptions)

    front, second = faces
    if inset:
        # Adventure, Omen and Prepare put the main face's colors on the card.
        front = front | {"colors": card["colors"]}
        second = inset_face(second)
        second_definition = definition.get(inset)
    else:
        second_definition = entry.back_definition
    out.extend(compare_faces(engine, front, "front: ", exceptions=exceptions))
    if second_definition is not None:
        out.extend(
            compare_faces(
                engine_face(second_definition), second, f"{inset or 'back'}: "
            )
        )
    elif inset:
        out.append(f"missing engine {inset} inset {second['name']!r}")
    elif back_name:
        out.append(f"cannot pair engine back face {back_name!r}")
    else:
        out.append(f"missing engine back face {second['name']!r}")
    return out


def printings(ids: set[str], bulk: Path | None = None) -> dict[str, dict]:
    """Read selected printings from an archive or the live collection endpoint."""
    selected = {}
    if not ids:
        return selected
    if bulk is not None:
        with gzip.open(bulk, "rt", encoding="utf-8") as source:
            for card in map(json.loads, source):
                if card["id"] in ids:
                    selected[card["id"]] = card
                    if len(selected) == len(ids):
                        break
        return selected

    for i, batch in enumerate(batched(sorted(ids), COLLECTION_SIZE), 1):
        if i > 1:
            time.sleep(REQUEST_INTERVAL)
        request = urllib.request.Request(
            "https://api.scryfall.com/cards/collection",
            data=json.dumps({"identifiers": [{"id": id_} for id_ in batch]}).encode(),
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "application/json",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                cards = json.load(response)["data"]
            requested = set(batch)
            selected.update(
                {card["id"]: card for card in cards if card["id"] in requested}
            )
        except (
            OSError,
            ValueError,
            http.client.HTTPException,
            KeyError,
            TypeError,
        ) as error:
            print(f"Scryfall collection batch {i} failed: {error}", file=sys.stderr)
    return selected


def main(argv: list[str] | None = None) -> int:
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
    for printing_id in sorted(
        EXCEPTIONS.keys() - {entry.row["scryfall_id"] for entry in entries}
    ):
        print(f"{printing_id}: stale Scryfall exception has no catalog printing")
        failures += 1
    for key in sorted(set(args.key) - {entry.row["key"] for entry in entries}):
        print(f"{key}: no catalog printing")
        failures += 1
    known_sets = {
        entry.row["key"].partition(".")[0] for entry in entries if entry.row["key"]
    }
    for prefix in sorted(set(args.set) - known_sets):
        print(f"{prefix}: no catalog printings in set")
        failures += 1
    if args.set or args.key:
        entries = [
            entry
            for entry in entries
            if (key := entry.row["key"])
            and (key in args.key or key.partition(".")[0] in args.set)
        ]
    try:
        cards = printings({entry.row["scryfall_id"] for entry in entries}, args.bulk)
    except (OSError, ValueError, EOFError, KeyError, TypeError) as error:
        if isinstance(error, (KeyError, TypeError)):
            error = "records are not card printings"
        print(f"{args.bulk}: cannot read bulk printings: {error}")
        print(f"checked 0 definitions, {failures + 1} problems")
        return 1

    for entry in entries:
        printing_id = entry.row["scryfall_id"]
        if printing_id in cards:
            found = problems(entry, cards[printing_id])
        elif args.bulk:
            found = [f"printing {printing_id} is absent from bulk"]
        else:
            found = [f"cannot fetch printing {printing_id}"]
        for problem in found:
            print(f"{entry.label}: {problem}")
        failures += len(found)
    print(f"checked {len(entries)} definitions, {failures} problems")
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
