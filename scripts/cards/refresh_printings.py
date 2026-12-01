"""Refresh set and booster membership for installed cards from Scryfall.

Pass the downloaded .jsonl.gz file after rebuilding the extension for the
current catalog. Join the authored printing by Scryfall ID, then collect the
sets and booster pools of all printings with the same Oracle ID. Booster pools
use Scryfall's booster flags for standalone sets and the paired bonus sheets
for cross-set slots. A set without flags has no index.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import managym

PRINTINGS = Path(__file__).resolve().parents[2] / "managym/cards/src"
BOOSTER_SET_TYPES = {"core", "expansion", "draft_innovation", "masters"}
# Scryfall classifies The List as masters and Assassin's Creed as
# draft_innovation. The former is a bonus slot, the latter a Beyond Booster.
NON_LIMITED_BOOSTERS = {"acr", "plst"}


def bonus_sheet_hosts() -> dict[tuple[str, str], str]:
    """Map (sheet, printing ID) to its host set. A star includes the whole sheet."""
    hosts = {
        ("brr", "*"): "bro",  # https://magic.wizards.com/en/news/feature/whats-inside-the-brothers-war-boosters
        ("fca", "*"): "fin",  # https://magic.wizards.com/en/news/feature/collecting-final-fantasy
        ("mul", "*"): "mom",  # https://magic.wizards.com/en/news/feature/collecting-march-of-the-machine
        ("sta", "*"): "stx",  # https://magic.wizards.com/en/news/feature/collecting-strixhaven-school-mages-2021-03-25
        ("wot", "*"): "woe",  # https://magic.wizards.com/en/news/feature/collecting-wilds-of-eldraine
    }
    fixtures = PRINTINGS.parent / "tests/fixtures"
    for sheet, host, filename in (
        # https://magic.wizards.com/en/news/feature/collecting-avatar-the-last-airbender
        ("tle", "tla", "tle-bonus-sheet.jsonl"),
        # https://magic.wizards.com/en/news/feature/collecting-foundations
        ("spg", "fdn", "fdn-spg-bonus-sheet.jsonl"),
    ):
        for line in (fixtures / filename).read_text(encoding="utf-8").splitlines():
            printing = json.loads(line)[f"{sheet}_printing_id"]
            selector = (sheet, printing)
            if selector in hosts:
                raise ValueError(f"Duplicate bonus sheet selector: {sheet} {printing}")
            hosts[selector] = host
    return hosts


def refresh(bulk: Path) -> None:
    rows = {
        row["scryfall_id"]: row["key"]
        for row in managym.content_pool("world")["definitions"]
        if row["eligibility"] == "eligible"
    }
    oracle_by_key: dict[str, str] = {}
    sets_by_oracle: dict[str, set[str]] = defaultdict(set)
    boosters_by_oracle: dict[str, set[str]] = defaultdict(set)
    indexed_sets: set[str] = set()
    bonus_hosts = bonus_sheet_hosts()
    missing_selectors = set(bonus_hosts)
    with gzip.open(bulk, "rt", encoding="utf-8") as source:
        for line in source:
            card = json.loads(line)
            oracle = card.get("oracle_id")
            if oracle is None:
                continue
            set_code = card["set"]
            printing = card["id"]
            sets_by_oracle[oracle].add(set_code)
            if (key := rows.get(printing)) is not None:
                oracle_by_key[key] = oracle
            if (
                card["booster"]
                and card["set_type"] in BOOSTER_SET_TYPES
                and set_code not in NON_LIMITED_BOOSTERS
            ):
                boosters_by_oracle[oracle].add(set_code)
                indexed_sets.add(set_code)
            for selector in ((set_code, "*"), (set_code, printing)):
                if host := bonus_hosts.get(selector):
                    boosters_by_oracle[oracle].add(host)
                    missing_selectors.discard(selector)

    keys = {key for key in rows.values() if key is not None}
    if missing := sorted(keys - oracle_by_key.keys()):
        raise ValueError(f"No Oracle ID in {bulk.name} for {', '.join(missing)}")
    if missing_selectors:
        raise ValueError(
            f"Missing bonus sheet printings in {bulk.name}: {sorted(missing_selectors)}"
        )
    if missing_hosts := sorted(set(bonus_hosts.values()) - indexed_sets):
        raise ValueError(
            f"Bonus sheets have no indexed host in {bulk.name}: {missing_hosts}"
        )

    header = f"# Scryfall Default Cards ({bulk.name})\n"
    reprint_rows = [header]
    booster_rows = [header]
    for key, oracle in sorted(oracle_by_key.items()):
        authored_set = key.split(".", 1)[0]
        sets = sets_by_oracle[oracle]
        if authored_set not in sets:
            raise ValueError(f"{key} has no Scryfall printing in {authored_set}")
        if reprints := sorted(sets - {authored_set}):
            reprint_rows.append(f"{key}\t{' '.join(reprints)}\n")
        if boosters := sorted(boosters_by_oracle.get(oracle, ())):
            booster_rows.append(f"{key}\t{' '.join(boosters)}\n")
    (PRINTINGS / "reprints.tsv").write_text("".join(reprint_rows), encoding="utf-8")
    (PRINTINGS / "boosters.tsv").write_text("".join(booster_rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path, help="Scryfall Default Cards .jsonl.gz")
    refresh(parser.parse_args().bulk)


if __name__ == "__main__":
    main()
