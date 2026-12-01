"""Reproduce the December cube assignments from audited lists and frozen judgment.

Run with `uv run --no-project python cube_ledgers.py OUTPUT_DIR`.
The audit must already have written cube-data.json to OUTPUT_DIR. The committed
ledgers supply the reviewed cohort, rule family, tier, obligation and uncertainty.
"""

import argparse
import json
from pathlib import Path
from typing import NotRequired, TypedDict

from audit import CUBES, STANDARD_ORDER, CubeCard, CubeData

ROOT = Path(__file__).resolve().parents[1]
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


KEYWORD_RULES = {
    "costs": {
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
    },
    "casting": {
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
    },
    "forms": {"Manifest", "Manifest dread", "Incubate", "Reconfigure", "Transform"},
    "combat": {
        "Mobilize",
        "Mentor",
        "Exert",
        "Exalted",
        "Battle Cry",
        "Annihilator",
        "Crew",
    },
    "copies": {"Storm", "Offspring", "Replicate", "Eternalize"},
    "replacements": {"Read Ahead", "Regenerate"},
}


def extra_dependencies(family: str, card: CubeCard) -> list[str]:
    keywords = set(card["keywords"])
    layout = card["layout"]
    source = "\n".join(f.get("oracle_text", "") for f in card["faces"]).lower()
    rules = {rule for rule, triggers in KEYWORD_RULES.items() if keywords & triggers}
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
    if any(phrase in source for phrase in ("copy of", "copy that spell", "copy it")):
        rules.add("copies")
    if any(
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
    return [family, *sorted(rules - {family})]


def read_ledger(path: Path) -> list[CubeRow]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def classify(
    cube: str,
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

    oid = review["oracle_id"]
    family = review["dependencies"][0]
    if sets:
        owner = "standard"
        primary = f"standard-{sets[0].lower()}"
    else:
        owner = cube
        # Reviewers chose which cards belong in a PR. List order supplies its owner.
        reviewed_batch = review["primary_batch"]
        assert reviewed_batch, oid
        _, cohort = reviewed_batch.split("-", 1)
        primary = f"{owner}-{cohort}"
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


def write_ledgers(data: CubeData, output: Path) -> None:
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
                delivered[oid] = classify(cube, card, sets, frozen[oid], fra)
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
    data: CubeData = json.loads((args.output / "cube-data.json").read_bytes())
    write_ledgers(data, args.output)


if __name__ == "__main__":
    main()
