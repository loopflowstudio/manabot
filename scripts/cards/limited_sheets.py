"""Map paper Limited sheets to the release whose boosters contain them."""

from collections import defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
import gzip
import json
from pathlib import Path

FIXTURES = Path(__file__).resolve().parents[2] / "managym/cards/tests/fixtures"
BOOSTER_SET_TYPES = {"core", "expansion", "draft_innovation", "masters"}
# The List is a bonus slot; Assassin's Creed was sold in Beyond Boosters.
NON_LIMITED_BOOSTERS = {"acr", "plst"}
# Sets whose every card is in Play Boosters, checked by hand while Scryfall's
# booster flags are unpopulated.
WHOLE_SET_BOOSTERS = {"fra"}


@dataclass(frozen=True)
class LimitedSheet:
    host: str
    code: str
    label: str
    indexed_in_boosters: bool = False
    released_at: str = ""
    fixture: str = ""

    @property
    def slug(self) -> str:
        return f"{self.host}-{self.code}"

    @property
    def kind(self) -> str:
        return "spg" if self.code == "spg" else "bonus"

    @cache
    def printing_ids(self) -> frozenset[str]:
        if not self.fixture:
            return frozenset()
        path = FIXTURES / self.fixture
        ids = [
            json.loads(line)[f"{self.code}_printing_id"]
            for line in path.read_text(encoding="utf-8").splitlines()
        ]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"Empty or duplicate printing selectors in {path}")
        return frozenset(ids)

    def contains(self, printing: dict) -> bool:
        return (
            printing["set"] == self.code
            and (not self.released_at or printing["released_at"] == self.released_at)
            and (not self.fixture or printing["id"] in self.printing_ids())
        )


SHEETS = (
    LimitedSheet("bro", "brr", "Retro Artifacts", True),
    LimitedSheet("mom", "mul", "Multiverse Legends", True),
    LimitedSheet("stx", "sta", "Mystical Archive", True),
    LimitedSheet("woe", "wot", "Enchanting Tales", True),
    LimitedSheet(
        "fdn", "spg", "Special Guests", True, fixture="fdn-spg-bonus-sheet.jsonl"
    ),
    LimitedSheet("dft", "spg", "Special Guests", released_at="2025-02-14"),
    LimitedSheet("tdm", "spg", "Special Guests", released_at="2025-04-11"),
    LimitedSheet("eoe", "spg", "Special Guests", released_at="2025-08-01"),
    LimitedSheet("ecl", "spg", "Special Guests", released_at="2026-01-23"),
    LimitedSheet("sos", "spg", "Special Guests", released_at="2026-04-24"),
    LimitedSheet("fra", "spg", "Special Guests", True, released_at="2026-10-02"),
    LimitedSheet("fin", "fca", "Through the Ages", True),
    LimitedSheet("eoe", "eos", "Stellar Sights"),
    LimitedSheet("spm", "mar", "Marvel Universe", released_at="2025-09-26"),
    LimitedSheet("msh", "mar", "Marvel Universe", released_at="2026-06-26"),
    LimitedSheet(
        "tla", "tle", "Source Material", True, fixture="tle-bonus-sheet.jsonl"
    ),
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
        (printing["booster"] or printing["set"] in WHOLE_SET_BOOSTERS)
        and printing["set_type"] in BOOSTER_SET_TYPES
        and printing["set"] not in NON_LIMITED_BOOSTERS
    )
