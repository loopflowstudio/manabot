"""Read runtime printing records and write mergeable printing rows."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import re

PRINTINGS_DIR = Path(__file__).resolve().parents[2] / "managym/cards/src/printings"
SET_CODE = re.compile(r"[a-z0-9]+")
ORACLE_ID = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def write_printing_rows(
    path: Path,
    rows: dict[str, str],
    key: Callable[[str], str] = str,
    *,
    header: str = "",
    footer: str = "",
) -> None:
    previous = path.read_text(encoding="utf-8") if path.exists() else ""
    existing = previous.removeprefix(header).removesuffix(footer)
    # Git's union driver can repeat unchanged rows when sorted inserts interleave.
    order = dict.fromkeys(key(line) for line in existing.split("\n") if line)
    order.update(dict.fromkeys(rows))
    current = (
        header
        + "".join(f"{rows[row_key]}\n" for row_key in order if row_key in rows)
        + footer
    )
    if previous != current:
        path.write_text(current, encoding="utf-8")


@dataclass(frozen=True)
class Printing:
    oracle_id: str
    reprints: tuple[str, ...]
    boosters: tuple[str, ...]


def _set_codes(text: str) -> tuple[str, ...]:
    if text == "-":
        return ()
    codes = tuple(text.split(" "))
    if codes != tuple(sorted(set(codes))) or not all(map(SET_CODE.fullmatch, codes)):
        raise ValueError(f"invalid or repeated set codes: {text!r}")
    return codes


def read_printings(directory: Path = PRINTINGS_DIR) -> dict[str, Printing]:
    records = {}
    oracle_ids = set()
    shards = sorted(directory.glob("*.tsv"))
    if not shards:
        raise ValueError(f"{directory}: no printing shards")
    for path in shards:
        if not SET_CODE.fullmatch(path.stem):
            raise ValueError(f"{path}: invalid set code")
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            try:
                key, oracle_id, reprints, boosters = line.split("\t")
                set_code, _, name = key.partition(".")
                if set_code != path.stem or not name:
                    raise ValueError(f"misplaced definition key {key!r}")
                if key in records:
                    raise ValueError(f"duplicate definition key {key}")
                if not ORACLE_ID.fullmatch(oracle_id) or oracle_id in oracle_ids:
                    raise ValueError(f"invalid or duplicate Oracle ID {oracle_id!r}")
                record = Printing(oracle_id, _set_codes(reprints), _set_codes(boosters))
                if set_code in record.reprints:
                    raise ValueError(f"{key}: reprints include the authored set")
            except ValueError as error:
                raise ValueError(f"{path}:{number}: {error}") from error
            records[key] = record
            oracle_ids.add(oracle_id)
    return records
