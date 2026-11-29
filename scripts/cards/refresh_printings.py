"""Refresh set membership for installed cards from Scryfall Default Cards.

Pass the downloaded .jsonl.gz file after rebuilding the extension for the
current catalog. Join the authored printing by Scryfall ID, then collect the
set codes of all printings with the same Oracle ID.
"""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import managym

PRINTINGS = Path(__file__).resolve().parents[2] / "managym/cards/src/reprints.tsv"


def refresh(bulk: Path) -> None:
    rows = {
        row["scryfall_id"]: row["key"]
        for row in managym.content_pool("world")["definitions"]
        if row["eligibility"] == "eligible"
    }
    oracle_by_key: dict[str, str] = {}
    sets_by_oracle: dict[str, set[str]] = defaultdict(set)
    with gzip.open(bulk, "rt", encoding="utf-8") as source:
        for line in source:
            card = json.loads(line)
            oracle = card.get("oracle_id")
            if oracle is None:
                continue
            sets_by_oracle[oracle].add(card["set"])
            if (key := rows.get(card["id"])) is not None:
                oracle_by_key[key] = oracle

    keys = {key for key in rows.values() if key is not None}
    if missing := sorted(keys - oracle_by_key.keys()):
        raise ValueError(f"No Oracle ID in {bulk.name} for {', '.join(missing)}")

    lines = [f"# Scryfall Default Cards ({bulk.name})\n"]
    for key, oracle in sorted(oracle_by_key.items()):
        authored_set = key.split(".", 1)[0]
        sets = sets_by_oracle[oracle]
        if authored_set not in sets:
            raise ValueError(f"{key} has no Scryfall printing in {authored_set}")
        if reprints := sorted(sets - {authored_set}):
            lines.append(f"{key}\t{' '.join(reprints)}\n")
    PRINTINGS.write_text("".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path, help="Scryfall Default Cards .jsonl.gz")
    refresh(parser.parse_args().bulk)


if __name__ == "__main__":
    main()
