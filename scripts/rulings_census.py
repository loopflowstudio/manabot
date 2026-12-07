"""Check the built-card Oracle rulings ledger against Scryfall's WotC rulings."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from .external_census import name_key
else:
    from external_census import name_key


PRINTINGS = Path("managym/cards/src")
FIXTURES = Path("managym/tests/fixtures")
LEDGER = FIXTURES / "oracle_rulings"
BULK_URL = "https://api.scryfall.com/bulk-data/rulings"
QUOTES = str.maketrans("’‘“”", "''\"\"")
TICKETED_TEST = re.compile(
    r'^#\[ignore = "(?:MTG-[0-9]+|[0-9a-f]{6}): [^\n]+"\]\n'
    r"(?:^#\[[^\n]+\]\n)*^(?:pub )?fn (\w+)\(",
    re.M,
)


def json_rows(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line, text in enumerate(source, 1):
            try:
                row = json.loads(text)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
            except ValueError as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            yield line, row


def rulings(
    path: Path, card_by_oracle: dict[str, str]
) -> dict[tuple[str, str], tuple[str, str]]:
    by_card = {}
    texts = {}
    for line, row in json_rows(path):
        try:
            oracle_id = row["oracle_id"]
            if row["source"] != "wotc" or oracle_id not in card_by_oracle:
                continue
            published_at = row["published_at"]
            if date.fromisoformat(published_at).isoformat() != published_at:
                raise ValueError(f"noncanonical date {published_at!r}")
            comment = " ".join(row["comment"].translate(QUOTES).split())
            if not comment:
                raise ValueError("empty WotC ruling")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{path}:{line}: invalid ruling: {error}") from error
        digest = hashlib.sha256(comment.encode()).hexdigest()[:12]
        if texts.setdefault(digest, comment) != comment:
            raise ValueError(f"{path}:{line}: ruling hash collision {digest}")
        key = (card_by_oracle[oracle_id], digest)
        if key not in by_card or published_at < by_card[key][0]:
            by_card[key] = published_at, comment
    return by_card


def table(path: Path) -> dict[str, str]:
    rows = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.startswith("#"):
            continue
        key, sep, value = line.partition("\t")
        if not sep or not key or not value or key in rows:
            raise ValueError(f"{path}:{number}: invalid or duplicate table row")
        rows[key] = value
    return rows


def ledger(root: Path):
    rows = {}
    classifications = {}
    fields = {"tested": "test", "out-of-scope": "reason", "needs": "needs"}
    for path in sorted((root / LEDGER).glob("*.jsonl")):
        for line, row in json_rows(path):
            try:
                card, digest = row["card"], row["ruling_hash"]
                if not isinstance(card, str) or not card.startswith(f"{path.stem}."):
                    raise ValueError(f"misplaced ruling for {card}")
                status = row["status"]
                detail = fields[status]
                classification = {
                    key: row[key] for key in ("status", "summary", detail)
                }
                if detail == "needs" and not isinstance(row[detail], list):
                    raise ValueError("needs must be a list")
                if (card, digest) in rows:
                    raise ValueError(f"duplicate ruling {card} {digest}")
                prior = classifications.setdefault(digest, classification)
                if prior != classification and not (
                    status == prior["status"] == "tested"
                    and row["summary"] == prior["summary"]
                ):
                    raise ValueError(f"inconsistent classification for ruling {digest}")
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"{path}:{line}: {error}") from error
            rows[card, digest] = row
    return rows, classifications


def ignored_tests(root: Path, tests: set[str]) -> set[str]:
    modules = {}
    ignored = set()
    paths = {
        "cards": root / "managym/cards/tests/cards",
        "rules": root / "managym/tests/rules",
    }
    for test in sorted(tests):
        match = re.fullmatch(r"(cards|rules)::(\w+)::(\w+)", test, re.ASCII)
        if not match:
            raise ValueError(f"invalid test reference {test!r}")
        suite, module, name = match.groups()
        key = (suite, module)
        if key not in modules:
            source = paths[suite] / f"{module}.rs"
            # The Rust guard validates references and attributes with syn.
            modules[key] = set(
                TICKETED_TEST.findall(source.read_text(encoding="utf-8"))
            )
        if name in modules[key]:
            ignored.add(test)
    return ignored


def check(
    root: Path, path: Path, sets: list[str], dump_missing: bool, snapshot: str
) -> bool:
    report = sys.stderr if dump_missing else sys.stdout
    catalog = table(root / PRINTINGS / "oracle_ids.tsv")
    if len(set(catalog.values())) != len(catalog):
        raise ValueError("duplicate Oracle IDs in oracle_ids.tsv")
    reprints = table(root / PRINTINGS / "reprints.tsv") if sets else {}
    selected_sets = set(sets)
    scope = {
        card
        for card in catalog
        if not selected_sets
        or selected_sets.intersection(
            [card.split(".", 1)[0], *reprints.get(card, "").split()]
        )
    }
    if not scope:
        raise ValueError(f"no built cards in scope: {', '.join(sets) or 'catalog'}")
    card_by_oracle = {catalog[card]: card for card in scope}
    expected = rulings(path, card_by_oracle)
    with_rulings = {card for card, _ in expected}
    expected_none = scope - with_rulings
    rows, classifications = ledger(root)
    none = set()
    for shard in sorted((root / LEDGER).glob("*.none.txt")):
        set_code = shard.name.removesuffix(".none.txt")
        for line, card in enumerate(shard.read_text(encoding="utf-8").splitlines(), 1):
            if not card.startswith(f"{set_code}."):
                raise ValueError(f"{shard}:{line}: misplaced card {card}")
            if card in none:
                raise ValueError(f"{shard}:{line}: duplicate zero-ruling card {card}")
            none.add(card)
    outside_scope = catalog.keys() - scope
    current_none = none - outside_scope
    stale = []
    statuses = Counter()
    tested_rows = []
    slugs = {name_key(card.split(".", 1)[1]) for card in catalog}
    for key, row in sorted(rows.items()):
        card, digest = key
        if card in outside_scope:
            continue
        if key not in expected:
            stale.append(f"{card} {digest}: no such WotC ruling")
            continue
        published_at, _ = expected[key]
        if row.get("published_at") != published_at:
            stale.append(f"{card} {digest}: expected published_at {published_at}")
        status = row["status"]
        statuses[status] += 1
        if status == "tested":
            tested_rows.append(row["test"])
        stale.extend(
            f"{card} {digest}: needs {slug}, now a catalog card"
            for slug in row.get("needs", ())
            if name_key(slug) in slugs
        )
    ignored = ignored_tests(root, set(tested_rows))
    missing = expected.keys() - rows.keys()
    missing_none = expected_none - current_none
    for card in sorted(current_none - expected_none):
        reason = "has WotC rulings" if card in with_rulings else "not a built card"
        stale.append(f"{card}: listed as zero-ruling but {reason}")

    print(f"rulings snapshot: {snapshot}", file=report)
    print(
        f"scope: {', '.join(sets) or 'catalog'} ({len(scope)} cards: "
        f"{len(with_rulings)} with {len(expected)} rulings, {len(expected_none)} with none)",
        file=report,
    )
    ignored_count = sum(test in ignored for test in tested_rows)
    print(
        f"ledger rows: {statuses['tested'] - ignored_count} tested, "
        f"{ignored_count} ignored, "
        f"{statuses['needs']} needs, {statuses['out-of-scope']} out-of-scope",
        file=report,
    )
    print(f"missing rulings: {len(missing)}", file=report)
    for card, digest in sorted(
        missing, key=lambda key: (key[0], expected[key][0], key[1])
    ):
        published_at, comment = expected[card, digest]
        if dump_missing:
            print(
                json.dumps(
                    {
                        "card": card,
                        "published_at": published_at,
                        "ruling_hash": digest,
                        **classifications.get(digest, {}),
                        "comment": comment,
                    },
                    ensure_ascii=False,
                )
            )
        else:
            print(f"{card} {published_at} {digest}", file=report)
    print(f"missing zero-ruling cards: {len(missing_none)}", file=report)
    for card in sorted(missing_none):
        print(card, file=report)
    print(f"stale rows: {len(stale)}", file=report)
    for issue in stale:
        print(issue, file=report)
    return not (missing or missing_none or stale)


def fetch(directory: Path) -> tuple[Path, str]:
    curl = ["curl", "-fsSL", "--max-time", "60"]
    bulk = json.loads(subprocess.check_output([*curl, BULK_URL]))
    path = directory / "rulings.jsonl.gz"
    subprocess.run([*curl, bulk["jsonl_download_uri"], "-o", str(path)], check=True)
    return path, bulk["updated_at"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--set", action="append", default=[], metavar="CODE")
    parser.add_argument(
        "--rulings", type=Path, help="local Scryfall JSONL or JSONL gzip"
    )
    parser.add_argument(
        "--dump-missing", action="store_true", help="write authoring stubs to stdout"
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.rulings is not None:
            return int(
                not check(
                    root, args.rulings, args.set, args.dump_missing, str(args.rulings)
                )
            )
        with TemporaryDirectory() as temporary:
            path, snapshot = fetch(Path(temporary))
            return int(not check(root, path, args.set, args.dump_missing, snapshot))
    except (
        OSError,
        EOFError,
        KeyError,
        ValueError,
        subprocess.CalledProcessError,
    ) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
