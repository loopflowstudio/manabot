"""Refresh Oracle IDs, set membership, and uncollated boosters from Scryfall.

Pass the downloaded .jsonl.gz file after rebuilding the extension for the
current catalog. Join the authored printing by Scryfall ID, then collect the
sets and booster pools of all printings with the same Oracle ID. Uncollated
booster pools combine Scryfall's booster flags with their indexed bonus sheets.
Collated sets get their booster membership directly from the collation files.
"""

import argparse
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

if __package__:
    from .limited_sheets import (
        COLLATION_DIR,
        SHEETS,
        collation_cards,
        main_booster,
        printings,
        sheets_by_code,
    )
else:
    from limited_sheets import (
        COLLATION_DIR,
        SHEETS,
        collation_cards,
        main_booster,
        printings,
        sheets_by_code,
    )

PRINTINGS = COLLATION_DIR.parent


def refresh(
    bulk: Path,
    *,
    collation_dir: Path = COLLATION_DIR,
    out_dir: Path = PRINTINGS,
    definitions: Iterable[dict] | None = None,
) -> None:
    if definitions is None:
        import managym

        definitions = managym.content_pool("world")["definitions"]
    rows = {
        row["scryfall_id"]: row["key"]
        for row in definitions
        if row["eligibility"] == "eligible" and row["key"] is not None
    }
    oracle_by_key: dict[str, str] = {}
    sets_by_oracle: dict[str, set[str]] = defaultdict(set)
    boosters_by_oracle: dict[str, set[str]] = defaultdict(set)
    indexed_sets: set[str] = set()
    collated = collation_cards(collation_dir)
    indexed_sheets = [
        sheet
        for sheet in SHEETS
        if sheet.indexed_in_boosters and sheet.host not in collated
    ]
    by_code = sheets_by_code(indexed_sheets)
    found = set()
    for card in printings(bulk):
        oracle = card.get("oracle_id")
        if oracle is None:
            continue
        set_code = card["set"]
        printing = card["id"]
        sets_by_oracle[oracle].add(set_code)
        if (key := rows.get(printing)) is not None:
            oracle_by_key[key] = oracle
        if set_code not in collated and main_booster(card):
            boosters_by_oracle[oracle].add(set_code)
            indexed_sets.add(set_code)
        if set_code in by_code:
            matches = [sheet for sheet in by_code[set_code] if sheet.contains(card)]
            if len(matches) > 1:
                raise ValueError(
                    f"Duplicate bonus sheet selector for {set_code} printing {printing}"
                )
            for sheet in matches:
                boosters_by_oracle[oracle].add(sheet.host)
                found.add(sheet)

    if missing := sorted(set(rows.values()) - oracle_by_key.keys()):
        raise ValueError(f"No Oracle ID in {bulk.name} for {', '.join(missing)}")
    if missing_sheets := sorted(sheet.slug for sheet in set(indexed_sheets) - found):
        raise ValueError(
            f"Missing bonus sheet printings in {bulk.name}: {missing_sheets}"
        )
    if missing_hosts := sorted({sheet.host for sheet in indexed_sheets} - indexed_sets):
        raise ValueError(
            f"Bonus sheets have no indexed host in {bulk.name}: {missing_hosts}"
        )

    header = f"# Scryfall Default Cards ({bulk.name})\n"
    reprint_rows = [header]
    booster_rows = [header]
    oracle_rows = [header]
    for key, oracle in sorted(oracle_by_key.items()):
        authored_set = key.split(".", 1)[0]
        sets = sets_by_oracle[oracle]
        if authored_set not in sets:
            raise ValueError(f"{key} has no Scryfall printing in {authored_set}")
        oracle_rows.append(f"{key}\t{oracle}\n")
        if reprints := sorted(sets - {authored_set}):
            reprint_rows.append(f"{key}\t{' '.join(reprints)}\n")
        if boosters := sorted(boosters_by_oracle.get(oracle, ())):
            booster_rows.append(f"{key}\t{' '.join(boosters)}\n")
    (out_dir / "reprints.tsv").write_text("".join(reprint_rows), encoding="utf-8")
    (out_dir / "boosters.tsv").write_text("".join(booster_rows), encoding="utf-8")
    (out_dir / "oracle_ids.tsv").write_text("".join(oracle_rows), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path, help="Scryfall Default Cards .jsonl.gz")
    refresh(parser.parse_args().bulk)


if __name__ == "__main__":
    main()
