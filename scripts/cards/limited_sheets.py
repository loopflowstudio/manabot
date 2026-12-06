"""Read checked-in booster membership and the Scryfall selectors for other sets."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import gzip
import json
from pathlib import Path

COLLATION_DIR = Path(__file__).resolve().parents[2] / "managym/cards/src/collation"
BONUS_SHEETS = {"specialGuest", "throughTheAges", "sourceMaterial"}
BOOSTER_SET_TYPES = {"core", "expansion", "draft_innovation", "masters"}
# The List is a bonus slot; Assassin's Creed was sold in Beyond Boosters.
NON_LIMITED_BOOSTERS = {"acr", "plst"}


def collated_sets(directory: Path = COLLATION_DIR) -> list[str]:
    return sorted(path.stem for path in directory.glob("*.json"))


def load_collation(code: str, directory: Path = COLLATION_DIR) -> dict:
    return json.loads((directory / f"{code}.json").read_text(encoding="utf-8"))


def collation_cards(directory: Path = COLLATION_DIR) -> dict[str, dict[str, str]]:
    """Set code -> {oracle_id: name} of non-basic cards in each collation."""
    return {
        code: {
            card["oracle_id"]: card["name"]
            for card in load_collation(code, directory)["cards"]
            if not card["is_basic"]
        }
        for code in collated_sets(directory)
    }


def bonus_cards(collation: dict) -> dict[str, str]:
    """Oracle ID to card name for the Arena booster bonus sheets."""
    booster = collation["boosters"]["arena"]
    if isinstance(booster, str):
        booster = collation["boosters"][booster]
    indices = {
        index
        for name, sheet in booster["sheets"].items()
        if name in BONUS_SHEETS
        for index, _ in sheet["cards"]
    }
    if len(collation["source"]["files"]) > 1 and not indices:
        raise ValueError(
            f"{collation['set']}: multi-set collation has no sheet in BONUS_SHEETS"
        )
    cards = (collation["cards"][index] for index in indices)
    return {card["oracle_id"]: card["name"] for card in cards}


@dataclass(frozen=True)
class LimitedSheet:
    host: str
    code: str
    label: str
    indexed_in_boosters: bool = False
    released_at: str = ""

    @property
    def slug(self) -> str:
        return f"{self.host}-{self.code}"

    @property
    def kind(self) -> str:
        return "spg" if self.code == "spg" else "bonus"

    def contains(self, printing: dict) -> bool:
        return printing["set"] == self.code and (
            not self.released_at or printing["released_at"] == self.released_at
        )


SHEETS = (
    LimitedSheet("bro", "brr", "Retro Artifacts", True),
    LimitedSheet("mom", "mul", "Multiverse Legends", True),
    LimitedSheet("stx", "sta", "Mystical Archive", True),
    LimitedSheet("woe", "wot", "Enchanting Tales", True),
    LimitedSheet("dft", "spg", "Special Guests", released_at="2025-02-14"),
    LimitedSheet("tdm", "spg", "Special Guests", released_at="2025-04-11"),
    LimitedSheet("eoe", "spg", "Special Guests", released_at="2025-08-01"),
    LimitedSheet("ecl", "spg", "Special Guests", released_at="2026-01-23"),
    LimitedSheet("sos", "spg", "Special Guests", released_at="2026-04-24"),
    LimitedSheet("eoe", "eos", "Stellar Sights"),
    LimitedSheet("spm", "mar", "Marvel Universe", released_at="2025-09-26"),
    LimitedSheet("msh", "mar", "Marvel Universe", released_at="2026-06-26"),
    LimitedSheet("tmt", "pza", "Source Material"),
    LimitedSheet("sos", "soa", "Mystical Archive"),
    LimitedSheet("trk", "sds", "Stardates"),
)


def sheets_by_code(sheets: Iterable[LimitedSheet]) -> dict[str, list[LimitedSheet]]:
    by_code = defaultdict(list)
    for sheet in sheets:
        by_code[sheet.code].append(sheet)
    return by_code


def printings(path: Path) -> Iterator[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as source:
        yield from map(json.loads, source)


def main_booster(printing: dict) -> bool:
    return (
        printing["booster"]
        and printing["set_type"] in BOOSTER_SET_TYPES
        and printing["set"] not in NON_LIMITED_BOOSTERS
    )
