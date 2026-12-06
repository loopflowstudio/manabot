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
else:
    import coverage_records
    from limited_sheets import collation_cards

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / ".lf/wave/coverage"
LIMITED_SCOPES = {
    "boosters": "Limited (main)",
    "spg": "Limited (Special Guests)",
    "bonus": "Limited (bonus sheet)",
}
# Sets whose Limited target is closed; collation checks fail on these sets.
# In-progress sets (e.g. fin, msh) report collation status as informational
# unless explicitly claimed with --close <set>.
CLOSED_LIMITED_SETS = frozenset({"fdn", "fra", "hob", "tla", "vow"})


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
        memberships: Mapping[str, Mapping[str, str]],
        inventory: coverage_records.ReleaseInventory | None,
    ) -> dict[str, dict]:
        names = (
            coverage_records.OracleNames(inventory.names, inventory.faces)
            if inventory
            else coverage_records.OracleNames(
                {
                    oid: name
                    for rows in memberships.values()
                    for oid, name in rows.items()
                },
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


RUST_ESCAPE = re.compile(r"\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|\r?\n\s*|.)")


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


def test_sets_by_name(directory: Path) -> dict[str, set[str]]:
    sets = defaultdict(set)
    for path in directory.glob("*.rs"):
        for name in rust_strings(path.read_text(encoding="utf-8")):
            sets[name].add(path.stem)
    return sets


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


def print_collation_notes(notes: set[str]) -> None:
    if not notes:
        return
    title("Collation status (informational)")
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


def booster_index(path: Path) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, codes = line.split("\t")
            for code in codes.split():
                index[code].add(key)
    return index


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
    collation_notes: set[str],
    collation_failures: set[str],
    closed: Collection[str],
) -> None:
    packs = coverage.collation.get(host.slug)

    def row(
        target: coverage_records.Target,
        *,
        unpopulated: bool = False,
        from_collation: bool = False,
    ) -> tuple:
        ids = (packs if from_collation else coverage.members[target.slug]).keys()
        present = ids & coverage.admitted.keys()
        kind = "boosters" if unpopulated or from_collation else target.kind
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
                    f"{problem}: {target.slug} — {card['key']} ({card['registry_name']})"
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
            target.slug,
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
        rows.append(row(target))
        if target == host and booster_slug not in coverage.members:
            rows.append(
                row(host, from_collation=True)
                if packs is not None
                else row(host, unpopulated=True)
            )
    findings = collation_problems(coverage, host.slug, booster_slug, packs)
    if host.slug in closed:
        problems.update(findings)
        collation_failures.update(findings)
    else:
        collation_notes.update(findings)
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


def collation_problems(
    coverage: Coverage,
    code: str,
    booster_slug: str,
    packs: dict[str, str] | None,
) -> set[str]:
    if packs is None:
        return {f"missing_collation: {code}"}
    problems = set()
    unadmitted = packs.keys() - coverage.admitted.keys()
    if unadmitted:
        cards = "card" if len(unadmitted) == 1 else "cards"
        problems.add(f"collation_missing_cards: {code} — {len(unadmitted)} {cards}")
    theirs = coverage.members.get(booster_slug, {}).keys()
    if booster_slug not in coverage.members or theirs != packs.keys():
        problems.add(
            f"collation_target_mismatch: {code} — "
            f"{len(theirs - packs.keys())} only in Limited targets, "
            f"{len(packs.keys() - theirs)} only in collation"
        )
    return problems


def card_problems(
    coverage: Coverage,
    catalog: Catalog,
    selected_ids: set[str],
    selected: list[str],
    test_sets: dict[str, set[str]],
    tasks: set[str] | None,
) -> set[str]:
    problems = set()
    oid_by_key = {row["key"]: oid for oid, row in coverage.admitted.items()}
    inventory = coverage.inventory
    for row in catalog.definitions:
        key, name = row["key"], row["registry_name"]
        code = key.partition(".")[0]
        oid = oid_by_key.get(key)
        if selected and oid not in selected_ids and code not in selected:
            continue
        if code not in test_sets.get(name, ()) and (
            not inventory or oid not in inventory.basic or code in selected
        ):
            hints = ", ".join(
                sorted(f"{other}.rs" for other in test_sets.get(name, ()))
            )
            hint = f" (also named in {hints})" if hints else ""
            problems.add(
                f"admitted_untested: {key} ({name}) — no literal in {code}.rs{hint}"
            )
        if "cohort" in coverage.review.get(oid, {}):
            problems.add(
                f"admitted_review: {key} ({name}) — planning judgment still present"
            )

    for oid, record in coverage.review.items():
        if not record.get("defects"):
            continue
        card = coverage.admitted.get(oid, {})
        if (
            selected
            and oid not in selected_ids
            and card.get("key", "").partition(".")[0] not in selected
        ):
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
    closed: Collection[str] = CLOSED_LIMITED_SETS,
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
        {f"{code}-collation": rows for code, rows in collation.items()} | members,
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

    test_sets = test_sets_by_name(cards_dir / "tests/cards")
    witnessed = {
        oid
        for oid, row in admitted.items()
        if row["key"].partition(".")[0] in test_sets.get(row["registry_name"], ())
    }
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
    problems.update(
        card_problems(coverage, catalog, selected_ids, selected, test_sets, tasks)
    )
    boosters = booster_index(cards_dir / "src/boosters.tsv")
    oracle_by_id = dict(
        reversed(line.split("\t"))
        for line in (cards_dir / "src/oracle_ids.tsv")
        .read_text(encoding="utf-8")
        .splitlines()
        if line and not line.startswith("#")
    )
    oracle_keys = {
        row["key"]
        for oid, row in admitted.items()
        if oracle_by_id.get(oid) == row["key"]
    }
    collation_notes: set[str] = set()
    collation_failures: set[str] = set()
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
            collation_notes,
            collation_failures,
            closed,
        )

    for code, definitions in external.items():
        title(f"{code} — Authored set")
        tested = sum(
            code in test_sets.get(row["registry_name"], ()) for row in definitions
        )
        table(("Admitted", "Tested"), [(len(definitions), tested)])

    print_ownership(coverage, targets.values(), arena)
    print_collation_notes(collation_notes)
    print_problems(problems)
    return collation_failures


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
        help="Claim Limited closure for CODE so collation gates fail on it",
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
            )
            if failures:
                sys.exit(1)
    except BrokenPipeError:
        # A reader such as `head` closed the pipe; stop quietly.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(1)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
