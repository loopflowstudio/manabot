"""Reproduce the December cube assignments from audited lists and frozen judgment.

Run with `uv run --no-project python cube_ledgers.py OUTPUT_DIR`.
The audit must already have written cube-data.json to OUTPUT_DIR. The committed
ledgers supply tier, reviewed rule family, obligation and uncertainty.
"""

import argparse
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from audit import CUBES, CubeCard, CubeData

ROOT = Path(__file__).resolve().parents[1]
STANDARD_ORDER = "fdn tla fra hob msh sos spm tmt ecl trk eoe dft fin tdm".split()
FRA_COMPOSITION = {"01_existing_composition", "03_event_history"}


class Classification(TypedDict):
    coverage_owner: str
    primary_batch: str | None
    tier: str | None
    dependencies: list[str]
    obligation: str
    task: NotRequired[str]
    uncertainty: NotRequired[str]


class CubeRow(Classification):
    oracle_id: str
    name: str
    faces: list[str]
    copies: int
    layout: str
    definition: str | None
    stage1_sets: list[str]
    standard_legal: bool
    arena_paper: bool


class FraReview(TypedDict):
    oracle_id: str
    primary_batch: str


def batch(cube: str, family: str, type_line: str, name: str) -> str:
    if cube == "elemental":
        if family in {"adventure", "casting"}:
            return "adventures"
        if family in {"levels", "forms", "layers", "replacements", "copies"}:
            return "permanents"
        if family in {"choices", "costs"}:
            return "choices-payment"
        return "combat-history"
    if cube == "crucible":
        if family in {"setup", "companion", "costs"}:
            return "setup-payment"
        if family in {"adventure", "casting", "copies", "forms"}:
            return "cast-copy-forms"
        if family in {"layers", "replacements", "combat", "levels"}:
            return "layers-combat"
        if family == "history":
            return "event-history"
        return "selection-utility"
    if type_line.startswith("Land") and family in {
        "composition",
        "costs",
        "replacements",
        "layers",
        "combat",
    }:
        return "lands"
    if name == "Teferi, Time Raveler":
        return "forms-loyalty"
    if family in {"casting", "copies", "companion"} or name in {
        "Batroc the Leaper",
        "Bloodbraid Challenger",
        "Bolas's Citadel",
        "Daze",
        "Force of Vigor",
        "Gush",
        "Hogaak, Arisen Necropolis",
        "Kappa Cannoneer",
        "Mine Collapse",
        "Once Upon a Time",
        "Prismatic Ending",
        "Tear Asunder",
        "Treasure Cruise",
    }:
        return "cast-copy"
    if family in {"forms", "levels", "replacements", "conditions"}:
        return "forms-loyalty"
    if family == "choices":
        return "selection"
    if name in {
        "Astrid Peth",
        "Bloodtithe Harvester",
        "Chainsaw",
        "City of Brass",
        "Cori-Steel Cutter",
        "Dragon's Rage Channeler",
        "Esper Sentinel",
        "Forsaken Miner",
        "Illuminator Virtuoso",
        "Insidious Roots",
        "Ivora, Insatiable Heir",
        "Ledger Shredder",
        "Legion Extruder",
        "Preacher of the Schism",
        "Seasoned Pyromancer",
        "Sentinel of the Nameless City",
        "Sheoldred, the Apocalypse",
        "Staff of the Storyteller",
        "Stitcher's Supplier",
        "Third Path Iconoclast",
        "Titania, Protector of Argoth",
        "Vengevine",
    }:
        return "permanent-engines"
    if family in {"combat", "history", "layers"}:
        return "combat-history"
    if family == "costs" or name in {
        "Avacyn's Pilgrim",
        "Birds of Paradise",
        "Elvish Mystic",
        "Fyndhorn Elves",
        "Mox Emerald",
        "Mox Jet",
        "Mox Pearl",
        "Mox Ruby",
        "Mox Sapphire",
        "Seething Song",
    }:
        return "payment"
    return "permanent-engines"


def extra_dependencies(family: str, card: CubeCard) -> list[str]:
    keywords = set(card["keywords"])
    layout = card["layout"]
    source = "\n".join(f.get("oracle_text", "") for f in card["faces"]).lower()
    rules: set[str] = {family}
    if layout == "adventure" or any(
        " — Adventure" in f["type_line"] for f in card["faces"]
    ):
        rules.add("adventure")
    if layout in {"transform", "modal_dfc", "prototype", "split"}:
        rules.add("forms" if layout == "transform" else "casting")
    if layout in {"saga", "class", "leveler"} or any(
        "Planeswalker" in f["type_line"].partition(" — ")[0] for f in card["faces"]
    ):
        rules.add("levels")
    if "Companion" in keywords:
        rules.update(("companion", "setup"))
    if keywords & {
        "Convoke",
        "Waterbend",
        "Improvise",
        "Delve",
        "Escape",
        "Evoke",
        "Exhaust",
        "Kicker",
        "Multikicker",
        "Replicate",
        "Spree",
        "Bargain",
        "Surge",
        "Collect evidence",
        "Channel",
        "Offspring",
        "Boast",
    }:
        rules.add("costs")
    if keywords & {
        "Warp",
        "Plot",
        "Flashback",
        "Disturb",
        "Affinity",
        "Bestow",
        "Paradigm",
        "Escape",
        "Rebound",
        "Cascade",
        "Overload",
        "Harmonize",
        "Suspend",
        "Sneak",
    }:
        rules.add("casting")
    if keywords & {"Storm", "Offspring", "Replicate", "Eternalize"} or any(
        phrase in source for phrase in ("copy of", "copy that spell", "copy it")
    ):
        rules.add("copies")
    if keywords & {
        "Manifest",
        "Manifest dread",
        "Incubate",
        "Reconfigure",
        "Transform",
    }:
        rules.add("forms")
    if keywords & {
        "Mobilize",
        "Mentor",
        "Exert",
        "Exalted",
        "Battle Cry",
        "Annihilator",
        "Crew",
    }:
        rules.add("combat")
    if keywords & {"Read Ahead", "Regenerate"} or any(
        phrase in source for phrase in ("would enter", "would be dealt", "would draw")
    ):
        rules.add("replacements")
    if any(
        phrase in source
        for phrase in ("top or bottom", "reveals their hand", "at random")
    ):
        rules.add("choices")
    if "exiled with" in source or "until this creature leaves" in source:
        rules.add("forms")
    if family != "composition":
        rules.discard("composition")
    return [family, *sorted(rules - {family})]


def read_ledger(path: Path) -> list[CubeRow]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def classify(
    cube: str,
    oid: str,
    card: CubeCard,
    sets: list[str],
    review: CubeRow,
    fra: dict[str, str],
) -> Classification:
    if card["definition"]:
        return {
            "coverage_owner": "main",
            "primary_batch": None,
            "tier": None,
            "dependencies": [],
            "obligation": "Confirm the admitted definition and all faces against the coverage gates.",
        }

    family = review["dependencies"][0]
    if sets:
        owner = "standard"
        primary = f"standard-{sets[0].lower()}"
    else:
        owner = cube
        primary = f"{cube}-{batch(cube, family, card['type_line'], card['name'])}"
    classification: Classification = {
        "coverage_owner": owner,
        "primary_batch": primary,
        "tier": review["tier"],
        "dependencies": extra_dependencies(family, card),
        "obligation": review["obligation"],
    }
    if primary == "standard-fra" and oid in fra:
        classification["task"] = "MTG-542" if fra[oid] in FRA_COMPOSITION else "MTG-543"
    if "uncertainty" in review:
        classification["uncertainty"] = review["uncertainty"]
    return classification


def write_ledgers(output: Path) -> None:
    data: CubeData = json.loads((output / "cube-data.json").read_bytes())
    cards = data["oracle"]
    fra_path = ROOT.parent / "standard-2026-11" / "sets" / "fra.jsonl"
    fra_reviews: list[FraReview] = [
        json.loads(line) for line in fra_path.read_text(encoding="utf-8").splitlines()
    ]
    fra = {review["oracle_id"]: review["primary_batch"] for review in fra_reviews}

    delivered: dict[str, Classification] = {}
    for export, cube in CUBES.items():
        filename = f"{cube}.jsonl"
        frozen = {
            row["oracle_id"]: row for row in read_ledger(ROOT / "cubes" / filename)
        }
        lines: list[CubeRow] = []
        copies = data["cubes"][export]
        for oid in sorted(copies, key=lambda oid: cards[oid]["name"].casefold()):
            card = cards[oid]
            sets = [
                code.upper() for code in STANDARD_ORDER if code in card["stage1_sets"]
            ]
            if oid not in delivered:
                delivered[oid] = classify(cube, oid, card, sets, frozen[oid], fra)
            row: CubeRow = {
                "oracle_id": oid,
                "name": card["name"],
                "faces": [face["name"] for face in card["faces"]],
                "copies": copies[oid],
                "layout": card["layout"],
                "definition": card["definition"],
                "stage1_sets": sets,
                "standard_legal": card["standard"],
                "arena_paper": card["arena"],
                **delivered[oid],
            }
            lines.append(row)
        (output / filename).write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in lines),
            encoding="utf-8",
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_ledgers(args.output)


if __name__ == "__main__":
    main()
