"""Refresh Oracle IDs, set membership, and uncollated boosters from Scryfall.

Pass the downloaded .jsonl.gz file after rebuilding the extension for the
current catalog. Join the authored printing by Scryfall ID, then collect the
sets and booster pools of all printings with the same Oracle ID. Uncollated
booster pools combine Scryfall's booster flags with their indexed bonus sheets.
Collated sets get their booster membership directly from the collation files.
"""

import argparse
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path

if __package__:
    from . import limited_sheets
    from .printing_records import ORACLE_ID, PRINTINGS_DIR, SET_CODE
else:
    import limited_sheets
    from printing_records import ORACLE_ID, PRINTINGS_DIR, SET_CODE


def _update_rows(
    path: Path,
    rows: dict[str, str],
    key: Callable[[str], str] = str,
    *,
    header: str = "",
    footer: str = "",
) -> None:
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    # Appending admissions keeps Git's union driver from duplicating shared rows
    # when two batches insert around the same existing cards.
    order = dict.fromkeys(key(line) for line in previous.splitlines())
    order.update(dict.fromkeys(rows))
    current = (
        header + "".join(f"{rows[key]}\n" for key in order if key in rows) + footer
    )
    if previous != current:
        path.write_text(current, encoding="utf-8")


def refresh(
    bulk: Path,
    *,
    collation_dir: Path = limited_sheets.COLLATION_DIR,
    out_dir: Path = PRINTINGS_DIR,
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
    collated = set(limited_sheets.collated_sets(collation_dir))
    indexed_sheets = [
        sheet
        for sheet in limited_sheets.SHEETS
        if sheet.indexed_in_boosters and sheet.host not in collated
    ]
    by_code = limited_sheets.sheets_by_code(indexed_sheets)
    found = set()
    for card in limited_sheets.printings(bulk):
        oracle = card.get("oracle_id")
        if oracle is None:
            continue
        set_code = card["set"]
        printing = card["id"]
        sets_by_oracle[oracle].add(set_code)
        if (key := rows.get(printing)) is not None:
            oracle_by_key[key] = oracle
        if set_code not in collated and limited_sheets.main_booster(card):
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

    if len(set(oracle_by_key.values())) != len(oracle_by_key):
        raise ValueError(
            f"Duplicate Oracle IDs in the admitted catalog from {bulk.name}"
        )

    by_set: dict[str, dict[str, str]] = defaultdict(dict)
    for key, oracle in sorted(oracle_by_key.items()):
        authored_set, _, name = key.partition(".")
        sets = sets_by_oracle[oracle]
        boosters = boosters_by_oracle.get(oracle, set())
        if (
            not name
            or not ORACLE_ID.fullmatch(oracle)
            or not all(map(SET_CODE.fullmatch, sets | boosters))
        ):
            raise ValueError(f"{key}: invalid printing record in {bulk.name}")
        if authored_set not in sets:
            raise ValueError(f"{key} has no Scryfall printing in {authored_set}")
        reprint_codes = " ".join(sorted(sets - {authored_set})) or "-"
        booster_codes = " ".join(sorted(boosters)) or "-"
        by_set[authored_set][key] = f"{key}\t{oracle}\t{reprint_codes}\t{booster_codes}"

    out_dir.mkdir(parents=True, exist_ok=True)
    sources = {}
    for code, records in by_set.items():
        filename = f"{code}.tsv"
        _update_rows(out_dir / filename, records, lambda line: line.partition("\t")[0])
        include = f'    ("{code}", include_str!("{filename}")),'
        sources[include] = include
    _update_rows(
        out_dir / "sources.rs",
        sources,
        header="// Generated by scripts/cards/refresh_printings.py.\n"
        "pub(super) const SOURCES: &[(&str, &str)] = &[\n",
        footer="];\n",
    )
    for path in out_dir.glob("*.tsv"):
        if path.stem not in by_set:
            path.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bulk", type=Path, help="Scryfall Default Cards .jsonl.gz")
    refresh(parser.parse_args().bulk)


if __name__ == "__main__":
    main()
