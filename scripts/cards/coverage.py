"""Audit playable card coverage and refresh the ordered delivery lists."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
import json
import os
from pathlib import Path
import re
import sys

if __package__:
    from . import coverage_records
    from .limited_sheets import collation_cards
    from .printing_records import read_printings
    from .seventeen_lands import trophy_corpus_paths, trophy_pool_cards_path
else:
    import coverage_records
    from limited_sheets import collation_cards
    from printing_records import read_printings
    from seventeen_lands import trophy_corpus_paths, trophy_pool_cards_path

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / ".lf/wave/coverage"
DATA_MANIFEST = ROOT / "experiments/data.manifest.json"
LIMITED_SCOPES = {
    "boosters": "Limited (main)",
    "spg": "Limited (Special Guests)",
    "bonus": "Limited (bonus sheet)",
}
# Sets whose Limited target is closed; collation and trophy-corpus checks fail on
# these sets. In-progress sets (e.g. fin, msh) report that status as
# informational unless explicitly claimed with --close <set>.
CLOSED_LIMITED_SETS = frozenset(
    {"dft", "ecl", "eoe", "fdn", "fin", "fra", "hob", "msh", "sos", "tdm", "tla", "tmt", "vow"}
)


def first_owners(
    ordered_lists: Iterable[tuple[str, Iterable[str]]],
    admitted: Iterable[str],
) -> dict[str, str]:
    owners = dict.fromkeys(admitted, "main")
    for slug, members in ordered_lists:
        for oid in members:
            owners.setdefault(oid, slug)
    return owners


@dataclass
class Catalog:
    definitions: list[dict]
    sets: dict[str, set[str]]

    @classmethod
    def load(cls, snapshot: Path | None, codes: Iterable[str]) -> Catalog:
        if snapshot:
            data = json.loads(snapshot.read_text(encoding="utf-8"))
            definitions, sets = data["pool"]["definitions"], data["sets"]
        else:
            try:
                import managym
            except ImportError as error:
                raise ValueError(
                    "Build the native extension (managym/AGENTS.md#rust-commands-and-bindings)"
                    " or pass --catalog-json."
                ) from error
            definitions = managym.content_pool("world")["definitions"]
            sets = {code: managym.set_cards([code]) for code in codes}

        return cls(
            [row for row in definitions if row["eligibility"] == "eligible"],
            {
                code: {row["key"] for row in rows if row["eligibility"] == "eligible"}
                for code, rows in sets.items()
            },
        )

    def join(
        self,
        memberships: Iterable[Mapping[str, str]],
        inventory: coverage_records.ReleaseInventory | None,
    ) -> dict[str, dict]:
        names = (
            coverage_records.OracleNames(inventory.names, inventory.faces)
            if inventory
            else coverage_records.OracleNames(
                {oid: name for rows in memberships for oid, name in rows.items()},
                {},
            )
        )
        admitted: dict[str, dict] = {}
        for row in self.definitions:
            oid = (
                inventory.oracle_by_printing.get(row["scryfall_id"])
                if inventory
                else None
            )
            oid = oid or names.resolve(row["registry_name"])
            if oid is None:
                if inventory:
                    raise ValueError(
                        f"No unique Oracle identity for {row['key']} ({row['registry_name']})"
                    )
                continue
            if oid in admitted:
                raise ValueError(
                    f"Duplicate Oracle ID {oid} for {admitted[oid]['key']} and {row['key']}"
                )
            admitted[oid] = row
        return admitted


# Match literals before comment openers inside them. Skip Rust's nested block
# comments as one token. Character literals can contain a double quote.
RUST_TOKEN = re.compile(
    r'(?P<raw>r(?P<hashes>\#*)"(?P<raw_text>.*?)"(?P=hashes))'
    r'|(?P<string>"(?:\\.|[^"\\])*")'
    r"|(?P<char>'(?:\\.|[^'\\\n])')|(?P<line>//[^\n]*)|(?P<block>/\*)",
    re.DOTALL,
)
BLOCK_DELIMITER = re.compile(r"/\*|\*/")


RUST_ESCAPE = re.compile(r"\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|\r?\n[ \t\r\n]*|.)")


def decode_escape(match: re.Match[str]) -> str:
    escape = match[0][1:]
    if escape.startswith("u{"):
        return chr(int(escape[2:-1].replace("_", ""), 16))
    if escape.startswith("x") and len(escape) == 3:
        return chr(int(escape[1:], 16))
    if escape.startswith(("\n", "\r\n")):
        return ""
    if escape == "0":
        return "\0"
    if escape == "'":
        return "'"
    return json.loads(f'"{match[0]}"')


def rust_strings(source: str) -> set[str]:
    strings = set()
    position = 0
    while match := RUST_TOKEN.search(source, position):
        position = match.end()
        if match.group("block"):
            depth = 1
            while depth and (delimiter := BLOCK_DELIMITER.search(source, position)):
                position = delimiter.end()
                depth += 1 if delimiter.group() == "/*" else -1
            if depth:
                break
        elif match.group("raw"):
            strings.add(match.group("raw_text"))
        elif literal := match.group("string"):
            try:
                strings.add(RUST_ESCAPE.sub(decode_escape, literal[1:-1]))
            except ValueError:
                continue
    return strings


def untested_cards(
    definitions: Iterable[Mapping[str, str]], directory: Path
) -> dict[str, str]:
    sets_by_name = defaultdict(set)
    for path in directory.glob("*.rs"):
        for name in rust_strings(path.read_text(encoding="utf-8")):
            sets_by_name[name].add(path.stem)

    problems = {}
    for row in definitions:
        key, name = row["key"], row["registry_name"]
        code = key.partition(".")[0]
        named_in = sets_by_name.get(name, ())
        if code in named_in:
            continue
        hints = ", ".join(f"{other}.rs" for other in sorted(named_in))
        hint = f" (also named in {hints})" if hints else ""
        problems[key] = (
            f"admitted_untested: {key} ({name}) — no literal in {code}.rs{hint}"
        )
    return problems


def open_tasks(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {
        row.get("task", row)["identifier"]
        for row in json.loads(path.read_text(encoding="utf-8"))
    }


def cell(value: object) -> str:
    return str(value).replace("|", r"\|").replace("\n", " ")


def table(header: tuple[str, ...], rows: Iterable[Iterable[object]]) -> None:
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(map(cell, row)) + " |")


def title(text: str) -> None:
    print(f"\n## {text}\n")


def print_problems(problems: set[str]) -> None:
    title("Problems")
    for problem in sorted(problems):
        print(f"- {problem}")
    if not problems:
        print("None")


def print_notes(heading: str, notes: set[str]) -> None:
    if not notes:
        return
    title(f"{heading} status (informational)")
    for note in sorted(notes):
        print(f"- {note}")


def standard_target_problems(
    records: coverage_records.Records, inventory: coverage_records.ReleaseInventory
) -> set[str]:
    standard = [target.slug for target in records.targets if target.kind == "standard"]
    cutoff = min(
        (
            inventory.set_release[code][0]
            for code in standard
            if code in inventory.set_release
        ),
        default=None,
    )
    if cutoff is None:
        return set()

    covered = set().union(*(records.members[code] for code in standard))
    by_set: dict[str, list[str]] = defaultdict(list)
    for oid in inventory.legal - covered:
        released, code = inventory.first_paper[oid]
        if released >= cutoff:
            by_set[code].append(inventory.names[oid])

    problems = set()
    for code, names in by_set.items():
        cards = "card" if len(names) == 1 else "cards"
        listed = ", ".join(sorted(names, key=lambda name: (name.casefold(), name)))
        problems.add(
            f"standard_outside_targets: {code} — {len(names)} {cards} ({listed})"
        )
    return problems


@dataclass
class Coverage:
    members: dict[str, dict[str, str]]
    review: dict[str, dict]
    admitted: dict[str, dict]
    owners: dict[str, str]
    inventory: coverage_records.ReleaseInventory | None
    collation: dict[str, dict[str, str]] = field(default_factory=dict)

    def cards(self, target: coverage_records.Target) -> list[tuple[str, str]]:
        return sorted(
            self.members[target.slug].items(),
            key=lambda item: (item[1].casefold(), item[0]),
        )


def print_set_coverage(
    coverage: Coverage,
    host: coverage_records.Target,
    targets: list[coverage_records.Target],
    verified: set[str],
    set_index: set[str] | None,
    booster_keys: set[str],
    oracle_keys: set[str],
    problems: set[str],
) -> None:
    packs = coverage.collation.get(host.slug)

    def row(
        slug: str,
        kind: str,
        cards: Mapping[str, str] | None,
    ) -> tuple:
        # Without booster flags, show the paper list as a labeled estimate.
        unpopulated = cards is None
        ids = (coverage.members[slug] if unpopulated else cards).keys()
        present = ids & coverage.admitted.keys()
        if kind == "boosters" and packs is not None:
            scope = "Limited (collation)"
            index = oracle_keys
            problem = "missing_booster_index"
        elif kind in LIMITED_SCOPES:
            scope = LIMITED_SCOPES[kind]
            index = None if unpopulated else booster_keys
            problem = "missing_booster_index"
        else:
            scope = "Standard" if kind == "standard" else "Paper"
            index = set_index
            problem = "missing_set_index"

        indexed = "—"
        if index is not None:
            unindexed = [
                coverage.admitted[oid]
                for oid in present
                if coverage.admitted[oid]["key"] not in index
            ]
            indexed = len(present) - len(unindexed)
            for card in unindexed:
                problems.add(
                    f"{problem}: {slug} — {card['key']} ({card['registry_name']})"
                )

        total = len(ids)
        new = reprinted = "requires --bulk"
        if unpopulated:
            total = f"{total} (booster_flags_unpopulated)"
            new = reprinted = "—"
        elif (inventory := coverage.inventory) is not None:
            release = inventory.set_release.get(host.slug)
            if release is None or not ids <= inventory.first_paper.keys():
                new = reprinted = "dates unavailable"
            else:
                reprinted = sum(
                    inventory.first_paper[oid][0] < release[0] for oid in ids
                )
                new = len(ids) - reprinted
        return (
            scope,
            slug,
            total,
            new,
            reprinted,
            len(present),
            indexed,
            len(ids & verified),
            len(ids) - len(present),
        )

    title(f"{host.slug} — {host.label}")
    booster_slug = f"{host.slug}-boosters"
    rows = []
    for target in targets:
        rows.append(row(target.slug, target.kind, coverage.members[target.slug]))
        if target == host and booster_slug not in coverage.members:
            rows.append(row(host.slug, "boosters", packs))
    table(
        (
            "Scope",
            "List",
            "Total",
            "New",
            "Reprinted",
            "Admitted",
            "Indexed",
            "Verified",
            "Missing",
        ),
        rows,
    )


def collation_problems(coverage: Coverage, code: str) -> set[str]:
    packs = coverage.collation.get(code)
    if packs is None:
        return {f"missing_collation: {code}"}
    problems = set()
    unadmitted = packs.keys() - coverage.admitted.keys()
    if unadmitted:
        cards = "card" if len(unadmitted) == 1 else "cards"
        problems.add(f"collation_missing_cards: {code} — {len(unadmitted)} {cards}")
    target = coverage.members.get(f"{code}-boosters")
    if target is None or target.keys() != packs.keys():
        theirs = set(target or ())
        problems.add(
            f"collation_target_mismatch: {code} — "
            f"{len(theirs - packs.keys())} only in Limited targets, "
            f"{len(packs.keys() - theirs)} only in collation"
        )
    return problems


def trophy_corpus_problems(
    manifest_files: Mapping[str, Mapping],
    supported: Collection[str],
    code: str,
    root: Path = ROOT,
) -> set[str]:
    """The first of: unregistered corpus, stale card list, unsupported cards."""
    paths = trophy_corpus_paths(code)
    if missing := [p for p in paths if p not in manifest_files]:
        return {f"missing_trophy_corpus: {code} — missing {', '.join(missing)}"}
    try:
        record = json.loads((root / trophy_pool_cards_path(code)).read_bytes())
        names = set(record["cards"])
        current = record["pools_sha256"] == manifest_files[paths.pools]["sha256"]
    except (OSError, ValueError, KeyError, TypeError):
        current = False  # Absent or unreadable; the same command rewrites it.
    if not current:
        return {
            f"stale_trophy_pool_cards: {code} — run refresh_trophy_corpus.py "
            f"--set {code} --cards-only"
        }
    if unsupported := sorted(names - set(supported)):
        cards = "card" if len(unsupported) == 1 else "cards"
        return {
            f"trophy_pool_unsupported_cards: {code} — {len(unsupported)} {cards}: "
            + "; ".join(unsupported)
        }
    return set()


def review_problems(
    coverage: Coverage,
    selected_ids: set[str],
    selected: list[str],
    tasks: set[str] | None,
) -> set[str]:
    problems = set()
    for oid, record in coverage.review.items():
        card = coverage.admitted.get(oid, {})
        if (
            selected
            and oid not in selected_ids
            and card.get("key", "").partition(".")[0] not in selected
        ):
            continue
        if not record.get("defects"):
            continue
        name = card.get("registry_name") or next(
            (rows[oid] for rows in coverage.members.values() if oid in rows), oid
        )
        for defect in record["defects"]:
            status = (
                "stale_defect"
                if tasks is not None and defect not in tasks
                else "open_defect"
            )
            problems.add(f"{status}: {name} — {defect}")
    return problems


def report(
    records: coverage_records.Records,
    catalog: Catalog,
    inventory: coverage_records.ReleaseInventory | None,
    selected: list[str],
    mode: str,
    tasks: set[str] | None,
    cards_dir: Path,
    *,
    manifest_files: Mapping[str, Mapping],
    closed: Collection[str] = CLOSED_LIMITED_SETS,
    root: Path = ROOT,
) -> set[str]:
    targets = {target.slug: target for target in records.targets}
    members = records.members
    arena = next(
        (target for target in targets.values() if target.kind == "arena"), None
    )
    if arena and inventory:
        members = members | {
            arena.slug: {oid: inventory.names[oid] for oid in inventory.arena}
        }
    elif arena and arena.slug in selected:
        raise ValueError("Arena membership requires --bulk")

    collation = collation_cards(cards_dir / "src/collation")
    admitted = catalog.join(
        (*collation.values(), *members.values()),
        inventory,
    )
    owners = first_owners(
        ((slug, members[slug]) for slug in targets if slug in members), admitted
    )
    external = {}
    for code in dict.fromkeys(selected):
        if code in targets:
            continue
        definitions = [
            row for row in catalog.definitions if row["key"].partition(".")[0] == code
        ]
        if not definitions:
            raise ValueError(f"Unknown target or authored set {code!r}")
        if mode != "summary":
            raise ValueError(f"--{mode} requires a target with recorded membership")
        external[code] = definitions

    visible = [
        target
        for target in targets.values()
        if not selected or target.slug in selected or target.host in selected
    ]
    problems = standard_target_problems(records, inventory) if inventory else set()

    coverage = Coverage(
        members,
        records.review,
        admitted,
        owners,
        inventory,
        collation,
    )
    card_lists = [target for target in visible if target.slug in members]
    if mode == "missing":
        print_missing(coverage, card_lists)
        if problems:
            print_problems(problems)
        return set()

    untested = untested_cards(catalog.definitions, cards_dir / "tests/cards")
    witnessed = {oid for oid, row in admitted.items() if row["key"] not in untested}
    open_defects = {
        oid
        for oid, record in records.review.items()
        if any(tasks is None or defect in tasks for defect in record.get("defects", ()))
    }
    verified = witnessed - open_defects
    if mode == "members":
        print_members(coverage, card_lists, witnessed, verified)
        if problems:
            print_problems(problems)
        return set()

    selected_ids = {
        oid for target in visible for oid in coverage.members.get(target.slug, ())
    }
    problems.update(review_problems(coverage, selected_ids, selected, tasks))
    member_keys = {admitted[oid]["key"] for oid in selected_ids & admitted.keys()}
    failures = {
        problem
        for key, problem in untested.items()
        if not selected or key in member_keys or key.partition(".")[0] in selected
    }
    boosters = defaultdict(set)
    key_by_oid = {}
    for key, row in read_printings(cards_dir / "src/printings").items():
        key_by_oid[row.oracle_id] = key
        for code in row.boosters:
            boosters[code].add(key)
    oracle_keys = {
        row["key"] for oid, row in admitted.items() if key_by_oid.get(oid) == row["key"]
    }
    supported = {row["registry_name"] for row in catalog.definitions}
    collation_notes: set[str] = set()
    corpus_notes: set[str] = set()
    by_host: dict[str, list[coverage_records.Target]] = defaultdict(list)
    for target in visible:
        if target.host or target.kind in coverage_records.SET_KINDS:
            by_host[target.host or target.slug].append(target)
    for host, host_targets in by_host.items():
        print_set_coverage(
            coverage,
            targets[host],
            host_targets,
            verified,
            catalog.sets.get(host),
            boosters[host],
            oracle_keys,
            problems,
        )
        findings = collation_problems(coverage, host)
        corpus_findings = trophy_corpus_problems(manifest_files, supported, host, root)
        if host in closed:
            failures.update(findings | corpus_findings)
        else:
            collation_notes.update(findings)
            corpus_notes.update(corpus_findings)

    for code, definitions in external.items():
        title(f"{code} — Authored set")
        tested = sum(row["key"] not in untested for row in definitions)
        table(("Admitted", "Tested"), [(len(definitions), tested)])

    print_ownership(coverage, targets.values(), arena)
    print_notes("Collation", collation_notes)
    print_notes("Trophy corpus", corpus_notes)
    print_problems(problems | failures)
    return failures


def print_missing(coverage: Coverage, targets: list[coverage_records.Target]) -> None:
    slugs = {target.slug for target in targets}
    header = (
        "Card",
        "Owner",
        "Cohort",
        "Tier",
        "Dependencies",
        "Obligation",
        "Uncertainty",
        "Defects",
        "Oracle ID",
    )

    def row(oid: str, name: str) -> tuple:
        review = coverage.review.get(oid, {})
        return (
            name,
            coverage.owners.get(oid, "—"),
            review.get("cohort", "—"),
            review.get("tier", "—"),
            ", ".join(review.get("dependencies", ())) or "—",
            review.get("obligation", "—"),
            review.get("uncertainty", "—"),
            ", ".join(review.get("defects", ())) or "—",
            oid,
        )

    listed: dict[str, set[str]] = defaultdict(set)
    for target in targets:
        title(f"Missing: {target.slug}")
        # In a set report, its booster section adds only the Limited-only cards.
        shared = (
            coverage.members[target.host]
            if target.kind == "boosters" and target.host in slugs
            else {}
        )
        rows = []
        for oid, name in coverage.cards(target):
            listed[target.host or target.slug].add(oid)
            if oid in coverage.admitted or oid in shared:
                continue
            rows.append(row(oid, name))
        table(header, rows)

    # Collated cards no target list names still gate the set's Limited target.
    for host in dict.fromkeys(target.host or target.slug for target in targets):
        packs = coverage.collation.get(host)
        if packs is None:
            continue
        title(f"Missing: {host} collation")
        table(
            header,
            [
                row(oid, name)
                for oid, name in sorted(
                    packs.items(), key=lambda item: (item[1].casefold(), item[0])
                )
                if oid not in coverage.admitted and oid not in listed[host]
            ],
        )


def print_members(
    coverage: Coverage,
    targets: list[coverage_records.Target],
    witnessed: set[str],
    verified: set[str],
) -> None:
    for target in targets:
        title(f"Members: {target.slug}")
        table(
            ("Card", "Oracle ID", "Owner", "Definition", "Tested", "Verified"),
            (
                (
                    name,
                    oid,
                    coverage.owners[oid],
                    coverage.admitted.get(oid, {}).get("key", "—"),
                    "yes" if oid in witnessed else "—",
                    "yes" if oid in verified else "—",
                )
                for oid, name in coverage.cards(target)
            ),
        )


def print_ownership(
    coverage: Coverage,
    targets: Collection[coverage_records.Target],
    arena: coverage_records.Target | None,
) -> None:
    inventory = coverage.inventory
    title("Ownership")
    counts = Counter(coverage.owners.values())
    stages = {"main": "Admitted"}
    for target in targets:
        stages[target.slug] = stages[target.host] if target.host else target.stage
    table(
        ("Stage", "First owner", "Identities", "Net additions"),
        [
            (
                "Admitted",
                "main",
                len(coverage.admitted) if inventory else "requires --bulk",
                "—",
            )
        ]
        + [
            (
                stages[target.slug],
                target.slug,
                len(coverage.members[target.slug]),
                counts[target.slug],
            )
            for target in targets
            if target.slug in coverage.members
        ],
    )
    title("Arena buckets")
    if inventory is None:
        print("requires --bulk")
    elif arena is not None:
        buckets: dict[str, Counter[str]] = defaultdict(Counter)
        for oid, (_, code) in inventory.arena.items():
            buckets[code][stages[coverage.owners[oid]]] += 1
        columns = ("Admitted", "VOW", "Stage 1", "Stage 2", "Stage 3")
        ordered = sorted(
            buckets, key=lambda code: (inventory.set_release[code], code), reverse=True
        )
        total = sum(buckets.values(), Counter())
        table(
            ("Set", "Paper identities", *columns),
            [
                (
                    code,
                    sum(buckets[code].values()),
                    *(buckets[code][stage] for stage in columns),
                )
                for code in ordered
            ]
            + [("Total", len(inventory.arena), *(total[stage] for stage in columns))],
        )

    else:
        print("Arena target is absent from targets.tsv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("report", help="Audit coverage and show actionable gaps")
    update = commands.add_parser(
        "refresh", help="Refresh set, booster, sheet and optional cube lists"
    )
    for command in (show, update):
        command.add_argument(
            "--bulk",
            type=Path,
            required=command is update,
            help="Scryfall Default Cards .jsonl.gz",
        )
        command.add_argument(
            "--as-of",
            type=date.fromisoformat,
            default=date.today(),
            help="Release date cutoff (default today)",
        )
    update.add_argument(
        "--cube",
        action="append",
        default=[],
        metavar="LIST=PATH",
        help="Plain-text cube export",
    )
    show.add_argument(
        "--catalog-json",
        type=Path,
        help="Snapshot with pool and sets from the native catalog",
    )
    show.add_argument(
        "--tasks-json", type=Path, help="Open Tasks exported by lf task list --json"
    )
    show.add_argument(
        "--set",
        type=str.lower,
        action="append",
        default=[],
        metavar="CODE",
        help="Filter set sections and card-specific problems",
    )
    show.add_argument(
        "--close",
        type=str.lower,
        action="append",
        default=[],
        metavar="CODE",
        help="Claim Limited closure for CODE so collation and corpus gates fail on it",
    )
    details = show.add_mutually_exclusive_group()
    details.add_argument(
        "--missing",
        action="store_const",
        dest="mode",
        const="missing",
        help="List unbuilt identities with planning judgment",
    )
    details.add_argument(
        "--members",
        action="store_const",
        dest="mode",
        const="members",
        help="List Oracle identities with their definition, owner and verification",
    )
    show.set_defaults(mode="summary")
    args = parser.parse_args()
    try:
        if args.command == "refresh":
            coverage_records.refresh(
                RECORDS,
                coverage_records.ReleaseInventory.load(
                    args.bulk,
                    args.as_of.isoformat(),
                    set(),
                    sheets=coverage_records.SHEETS,
                    collations=collation_cards(),
                ),
                args.cube,
            )
        else:
            records = coverage_records.read_records(RECORDS)
            set_codes = {
                target.slug
                for target in records.targets
                if target.kind in coverage_records.SET_KINDS
            }
            unknown_close = sorted(set(args.close) - set_codes)
            if unknown_close:
                raise ValueError(f"Unknown set for --close: {', '.join(unknown_close)}")
            codes = set_codes | set(args.set)
            catalog = Catalog.load(args.catalog_json, codes)
            printing_ids = {
                row["scryfall_id"] for row in catalog.definitions if row["scryfall_id"]
            }
            inventory = (
                coverage_records.ReleaseInventory.load(
                    args.bulk, args.as_of.isoformat(), printing_ids
                )
                if args.bulk
                else None
            )
            failures = report(
                records,
                catalog,
                inventory,
                args.set,
                args.mode,
                open_tasks(args.tasks_json),
                ROOT / "managym/cards",
                closed=CLOSED_LIMITED_SETS | set(args.close),
                manifest_files=json.loads(DATA_MANIFEST.read_bytes())["files"],
                root=ROOT,
            )
            if failures:
                print(*sorted(failures), sep="\n", file=sys.stderr)
                sys.exit(1)
    except BrokenPipeError:
        # A reader such as `head` closed the pipe; stop quietly.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
