"""Refresh set and booster membership for installed cards from Scryfall.

Pass the downloaded .jsonl.gz file after rebuilding the extension for the
current catalog. Join the authored printing by Scryfall ID, then collect the
sets and booster pools of all printings with the same Oracle ID.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import managym

CARDS = Path(__file__).resolve().parents[2] / "managym/cards"
TLA_BONUS_SHEET = CARDS / "tests/fixtures/tle-bonus-sheet.jsonl"


def refresh(bulk: Path) -> None:
    rows = {
        row["scryfall_id"]: row["key"]
        for row in managym.content_pool("world")["definitions"]
        if row["eligibility"] == "eligible"
    }
    oracle_by_key: dict[str, str] = {}
    sets_by_oracle: dict[str, set[str]] = defaultdict(set)
    boosters_by_oracle: dict[str, set[str]] = defaultdict(set)
    # TLA Play Boosters carry the TLE Source Material sheet. TLE has no
    # standalone booster pool.
    # https://magic.wizards.com/en/news/feature/collecting-avatar-the-last-airbender
    tla_bonus_ids = {
        json.loads(line)["tle_printing_id"]
        for line in TLA_BONUS_SHEET.read_text(encoding="utf-8").splitlines()
    }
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
            if card["booster"] and set_code != "tle":
                boosters_by_oracle[oracle].add(set_code)
            if printing in tla_bonus_ids:
                boosters_by_oracle[oracle].add("tla")
                tla_bonus_ids.remove(printing)

    keys = {key for key in rows.values() if key is not None}
    if missing := sorted(keys - oracle_by_key.keys()):
        raise ValueError(f"No Oracle ID in {bulk.name} for {', '.join(missing)}")
    if tla_bonus_ids:
        raise ValueError(
            f"Missing TLA bonus printings in {bulk.name}: {sorted(tla_bonus_ids)}"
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
    (CARDS / "src/reprints.tsv").write_text("".join(reprint_rows), encoding="utf-8")
    (CARDS / "src/boosters.tsv").write_text("".join(booster_rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path, help="Scryfall Default Cards .jsonl.gz")
    refresh(parser.parse_args().bulk)


if __name__ == "__main__":
    main()
