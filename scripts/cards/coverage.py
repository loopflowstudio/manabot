"""Audit playable card coverage and refresh the ordered delivery lists."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import csv
from dataclasses import dataclass, field
from datetime import date
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from uuid import UUID

if __package__:
    from .limited_sheets import SHEETS, main_booster, printings
else:
    from limited_sheets import SHEETS, main_booster, printings

ROOT = Path(__file__).resolve().parents[2]
RECORDS = ROOT / ".lf/wave/coverage"
CARD_TESTS = ROOT / "managym/cards/tests/cards"
BOOSTERS = ROOT / "managym/cards/src/boosters.tsv"
TARGET_FIELDS = ("list", "kind", "host", "label")
MEMBER_FIELDS = ("oracle_id", "copies", "name")
ROOT = Path(__file__).resolve().parents[2]
WAVE = ROOT / ".lf/wave/coverage"
SET_KINDS = {"off-standard", "standard"}
SHEET_KINDS = {"spg", "bonus"}
KINDS = SET_KINDS | SHEET_KINDS | {"cube", "arena"}
NONDECK = {
    "art_series",
    "double_faced_token",
    "emblem",
    "planar",
    "scheme",
    "token",
    "vanguard",
}
# Released paper companions from Scryfall's parent-set relationships.
# A product can contain a Standard-legal identity independently of its host.
ADJACENT = {
    "vow": ("pvow", "voc"),
    "fdn": ("fdc", "j25", "pfdn"),
    "tla": ("ptla", "tle"),
    "fra": ("frc", "pfra"),
    "hob": ("hoc",),
    "msh": ("msc",),
    "sos": ("psos", "soc", "soa"),
    "spm": ("pspm", "spe"),
    "tmt": ("pza", "tmc"),
    "ecl": ("ecc", "pecl"),
    "trk": ("sds", "trc"),
    "eoe": ("eoc", "eos", "peoe"),
    "dft": ("drc", "pdft"),
    "fin": ("fca", "fic", "pfin", "pss5", "rfin"),
    "tdm": ("ptdm", "tdc"),
}
REVIEW_FIELDS = {
    "oracle_id",
    "cohort",
    "tier",
    "dependencies",
    "obligation",
    "uncertainty",
    "defects",
}


@dataclass(frozen=True)
class Target:
    slug: str
    kind: str
    host: str
    label: str

    @property
    def stage(self) -> str:
        return {
            "off-standard": "VOW",
            "standard": "Stage 1",
            "spg": "Stage 1",
            "bonus": "Stage 1",
            "cube": "Stage 2",
            "arena": "Stage 3",
        }[self.kind]


@dataclass
class Records:
    targets: list[Target]
    members: dict[str, dict[str, str]]
    review: dict[str, dict]


def read_tsv(path: Path, fields: tuple[str, ...]) -> Iterable[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, dialect="excel-tab")
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"{path}: expected columns {', '.join(fields)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path}:{reader.line_num}: wrong column count")
            yield row


def read_targets(path: Path) -> list[Target]:
    targets: list[Target] = []
    by_slug: dict[str, Target] = {}
    for row in read_tsv(path, TARGET_FIELDS):
        slug, kind, host, label = (row[field] for field in TARGET_FIELDS)
        if (
            slug in by_slug
            or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug)
            or kind not in KINDS
            or not label.strip()
        ):
            raise ValueError(f"{path}: invalid or duplicate target {row}")
        if kind in SHEET_KINDS:
            if host not in by_slug or by_slug[host].kind not in SET_KINDS:
                raise ValueError(f"{path}: {slug} must follow its host {host}")
        elif host:
            raise ValueError(f"{path}: {slug} cannot have a host")
        target = Target(slug, kind, host, label)
        by_slug[slug] = target
        targets.append(target)
    return targets


def oracle_id(value: str, path: Path) -> str:
    try:
        if isinstance(value, str) and str(UUID(value)) == value:
            return value
    except ValueError:
        pass
    raise ValueError(f"{path}: invalid Oracle ID {value!r}")


def read_members(path: Path) -> dict[str, str]:
    members: dict[str, str] = {}
    previous = ("", "")
    for row in read_tsv(path, MEMBER_FIELDS):
        oid = oracle_id(row["oracle_id"], path)
        name = row["name"]
        position = (name.casefold(), oid)
        if (
            not name.strip()
            or oid in members
            or position <= previous
            or not re.fullmatch(r"[1-9][0-9]*", row["copies"])
        ):
            raise ValueError(f"{path}: invalid, duplicate or out-of-order member {row}")
        members[oid] = name
        previous = position
    return members


def read_review(path: Path) -> dict[str, dict]:
    review: dict[str, dict] = {}
    previous = ""
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a review object")
            oid = oracle_id(row.get("oracle_id"), path)
            if oid <= previous or row.keys() - REVIEW_FIELDS:
                raise ValueError(
                    f"{path}: invalid, duplicate or out-of-order review {oid}"
                )
            for key in row.keys() & {"cohort", "tier", "obligation", "uncertainty"}:
                if not isinstance(row[key], str) or not row[key].strip():
                    raise ValueError(f"{path}: {oid} has invalid {key}")
            for key in row.keys() & {"dependencies", "defects"}:
                pattern = r"MTG-[1-9][0-9]*" if key == "defects" else r"\S.*"
                if not isinstance(row[key], list) or any(
                    not isinstance(item, str) or not re.fullmatch(pattern, item)
                    for item in row[key]
                ):
                    raise ValueError(f"{path}: {oid} has invalid {key}")
            if not row.get("cohort") and (
                not row.get("defects") or row.keys() - {"oracle_id", "defects"}
            ):
                raise ValueError(f"{path}: {oid} needs a cohort or a defect-only row")
            review[oid] = row
            previous = oid
    return review


def read_records(directory: Path) -> Records:
    targets = read_targets(directory / "targets.tsv")
    paths = {target.slug for target in targets if target.kind != "arena"}
    if orphan := {path.stem for path in (directory / "targets").glob("*.tsv")} - paths:
        raise ValueError(
            f"{directory}: unknown membership lists: {', '.join(sorted(orphan))}"
        )
    members = {
        slug: read_members(directory / "targets" / f"{slug}.tsv") for slug in paths
    }
    return Records(targets, members, read_review(directory / "review.jsonl"))


def first_owners(
    ordered_lists: Iterable[str],
    memberships: Mapping[str, Iterable[str]],
    admitted: Iterable[str],
) -> dict[str, str]:
    owners = dict.fromkeys(admitted, "main")
    for slug in ordered_lists:
        for oid in memberships[slug]:
            owners.setdefault(oid, slug)
    return owners


class OracleNames:
    def __init__(self, names: Mapping[str, str], faces: Mapping[str, Iterable[str]]):
        self.exact: dict[str, set[str]] = defaultdict(set)
        self.faces: dict[str, set[str]] = defaultdict(set)
        for oid, name in names.items():
            self.exact[name].add(oid)
            for face in faces.get(oid, name.split(" // ")):
                self.faces[face].add(oid)

    def resolve(self, name: str) -> str | None:
        matches = self.exact.get(name) or self.faces.get(name, ())
        return next(iter(matches)) if len(matches) == 1 else None


@dataclass
class ReleaseInventory:
    names: dict[str, str] = field(default_factory=dict)
    faces: dict[str, tuple[str, ...]] = field(default_factory=dict)
    oracle_by_printing: dict[str, str] = field(default_factory=dict)
    paper: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    booster: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    sheets: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    legal: set[str] = field(default_factory=set)
    first_paper: dict[str, str] = field(default_factory=dict)
    set_release: dict[str, tuple[str, str]] = field(default_factory=dict)
    arena: dict[str, tuple[str, str]] = field(default_factory=dict)
    basic: set[str] = field(default_factory=set)

    @classmethod
    def load(cls, bulk: Path, as_of: str, printing_ids: set[str]) -> ReleaseInventory:
        data = cls()
        sheets_by_code = defaultdict(list)
        fixtures_found: set[str] = set()
        for sheet in SHEETS:
            sheets_by_code[sheet.code].append(sheet)

        for card in printings(bulk):
            oid = card.get("oracle_id")
            if not oid or card["layout"] in NONDECK:
                continue
            code, released = card["set"], card["released_at"]
            if card["id"] in printing_ids:
                data.oracle_by_printing[card["id"]] = oid
            if oid not in data.names:
                data.names[oid] = card["name"]
                if faces := card.get("card_faces"):
                    data.faces[oid] = tuple(face["name"] for face in faces)
            is_basic = card["type_line"].startswith("Basic ")
            if is_basic:
                data.basic.add(oid)
            if released > as_of:
                continue
            set_entry = (released, card["set_name"])
            data.set_release[code] = min(
                data.set_release.get(code, set_entry), set_entry
            )
            if "arena" in card["games"] and not is_basic:
                entry = (released, code)
                data.arena[oid] = min(data.arena.get(oid, entry), entry)
            if "paper" not in card["games"]:
                continue
            if main_booster(card):
                data.booster[code]
                if not is_basic:
                    data.booster[code].add(oid)
            if is_basic:
                continue
            data.paper[code].add(oid)
            data.first_paper[oid] = min(data.first_paper.get(oid, released), released)
            if card["legalities"].get("standard") == "legal":
                data.legal.add(oid)
            for sheet in sheets_by_code.get(code, ()):
                if sheet.contains(card):
                    data.sheets[sheet.slug].add(oid)
                    fixtures_found.add(card["id"])

        data.arena = {
            oid: entry for oid, entry in data.arena.items() if oid in data.first_paper
        }
        for sheet in SHEETS:
            if sheet.host in data.paper and (
                missing := sheet.printing_ids() - fixtures_found
            ):
                raise ValueError(
                    f"{bulk}: {sheet.slug} missing printing IDs {', '.join(sorted(missing))}"
                )
        return data

    def members(self, target: Target) -> set[str]:
        if target.kind == "standard":
            return self.paper.get(target.slug, set()) & self.legal
        if target.kind == "off-standard":
            return self.paper.get(target.slug, set())
        if target.kind in SHEET_KINDS:
            return self.sheets.get(target.slug, set())
        if target.kind == "arena":
            return set(self.arena)
        raise ValueError(f"No bulk membership for {target.slug}")


def all_members(
    targets: list[Target],
    committed: dict[str, dict[str, str]],
    inventory: ReleaseInventory | None,
) -> dict[str, dict[str, str]]:
    if inventory is None:
        return committed
    return {
        target.slug: (
            committed[target.slug]
            if target.kind == "cube"
            else {oid: inventory.names[oid] for oid in inventory.members(target)}
        )
        for target in targets
    }


def sheet_targets(targets: list[Target]) -> list[Target]:
    return [
        row
        for target in targets
        if target.kind not in SHEET_KINDS
        for row in (
            target,
            *(
                Target(sheet.slug, sheet.kind, sheet.host, sheet.label)
                for sheet in SHEETS
                if sheet.host == target.slug
            ),
        )
    ]


def write_tsv(path: Path, header: tuple[str, ...], rows: Iterable[tuple]) -> None:
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        dir=path.parent,
        delete=False,
    ) as temporary:
        temp_path = Path(temporary.name)
        try:
            writer = csv.writer(temporary, dialect="excel-tab", lineterminator="\n")
            writer.writerow(header)
            writer.writerows(rows)
            temporary.close()
            temp_path.chmod(0o644)
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def refresh(directory: Path, inventory: ReleaseInventory, cubes: list[str]) -> None:
    previous = read_targets(directory / "targets.tsv")
    targets = sheet_targets(previous)
    cube_paths: dict[str, Path] = {}
    for value in cubes:
        slug, sep, path = value.partition("=")
        if (
            not sep
            or not path
            or slug in cube_paths
            or not any(
                target.slug == slug and target.kind == "cube" for target in targets
            )
        ):
            raise ValueError(f"Expected a unique --cube <list>=<path>, got {value!r}")
        cube_paths[slug] = Path(path)
    names = OracleNames(inventory.names, inventory.faces)
    outputs = {}
    for target in targets:
        if target.kind == "arena":
            continue
        path = directory / "targets" / f"{target.slug}.tsv"
        if target.kind == "cube":
            if target.slug not in cube_paths:
                read_members(path)
                continue
            source = cube_paths[target.slug]
            copies: Counter[str] = Counter()
            for name in source.read_text(encoding="utf-8").splitlines():
                if not name.strip():
                    continue
                oid = names.resolve(name.strip())
                if oid is None:
                    raise ValueError(
                        f"{source}: no unique Oracle identity for {name!r}"
                    )
                copies[oid] += 1
        else:
            copies = dict.fromkeys(inventory.members(target), 1)
            if not copies:
                raise ValueError(
                    f"No released members for {target.slug} in the bulk data"
                )
        outputs[path] = [
            (oid, copies[oid], inventory.names[oid])
            for oid in sorted(
                copies, key=lambda oid: (inventory.names[oid].casefold(), oid)
            )
        ]
    known = {target.slug for target in (*previous, *targets) if target.kind != "arena"}
    if orphan := {path.stem for path in (directory / "targets").glob("*.tsv")} - known:
        raise ValueError(
            f"{directory}: unknown membership lists: {', '.join(sorted(orphan))}"
        )
    for path, rows in outputs.items():
        write_tsv(path, MEMBER_FIELDS, rows)
    write_tsv(
        directory / "targets.tsv",
        TARGET_FIELDS,
        ((target.slug, target.kind, target.host, target.label) for target in targets),
    )
    for slug in known - {target.slug for target in targets}:
        (directory / "targets" / f"{slug}.tsv").unlink(missing_ok=True)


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
        inventory: ReleaseInventory | None,
    ) -> dict[str, dict]:
        names = (
            OracleNames(inventory.names, inventory.faces)
            if inventory
            else OracleNames(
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
            # Rust and JSON share ordinary string escapes. Translate Rust's
            # braced Unicode escapes before decoding any remaining JSON escapes.
            try:
                # Rust has additional escapes, for example backslash-newline
                # continuations, which are whitespace-free.
                inner = re.sub(r"\\\r?\n\s*", "", literal[1:-1])
                pieces = re.split(
                    r"(\\(?:u\{[0-9a-fA-F_]+\}|x[0-9a-fA-F]{2}|.))", inner
                )
                for index in range(1, len(pieces), 2):
                    escape = pieces[index]
                    if escape.startswith("\\u{"):
                        pieces[index] = chr(int(escape[3:-1].replace("_", ""), 16))
                    elif escape.startswith("\\x"):
                        pieces[index] = chr(int(escape[2:], 16))
                    elif escape == "\\0":
                        pieces[index] = "\0"
                    elif escape == "\\'":
                        pieces[index] = "'"
                    else:
                        pieces[index] = json.loads(f'"{escape}"')
                strings.add("".join(pieces))
            except ValueError:
                continue
    return strings


def tested_names(directory: Path) -> dict[str, set[str]]:
    return {
        path.stem: rust_strings(path.read_text(encoding="utf-8"))
        for path in directory.glob("*.rs")
    }


def open_tasks(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return {
        (row["task"] if "task" in row else row)["identifier"]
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


def booster_index(path: Path) -> dict[str, set[str]]:
    index: dict[str, set[str]] = defaultdict(set)
    for line in path.read_text(encoding="utf-8").splitlines():
        if line and not line.startswith("#"):
            key, codes = line.split("\t")
            for code in codes.split():
                index[code].add(key)
    return index


def coverage_row(
    scope: str,
    slug: str,
    ids: Iterable[str],
    admitted: dict[str, dict],
    verified: set[str],
    index: set[str] | None,
    inventory: ReleaseInventory | None,
    host: str,
    *,
    unpopulated: bool = False,
) -> tuple:
    ids = set(ids)
    present = ids & admitted.keys()
    total = f"{len(ids)} (booster_flags_unpopulated)" if unpopulated else len(ids)
    new = reprinted = "—" if unpopulated else "requires --bulk"
    if inventory is not None and not unpopulated:
        release = inventory.set_release.get(host)
        if release is not None:
            reprinted = sum(inventory.first_paper[oid] < release[0] for oid in ids)
            new = len(ids) - reprinted
    indexed = (
        "—" if index is None else sum(admitted[oid]["key"] in index for oid in present)
    )
    return (
        scope,
        slug,
        total,
        new,
        reprinted,
        len(present),
        indexed,
        len(ids & verified),
        len(ids - present),
    )


def report(
    records: Records,
    catalog: Catalog,
    inventory: ReleaseInventory | None,
    selected: list[str],
    missing: bool,
    tasks: set[str] | None,
    cards_dir: Path,
    *,
    list_members: bool = False,
) -> None:
    targets = sheet_targets(records.targets) if inventory else records.targets
    members = all_members(targets, records.members, inventory)
    admitted = catalog.join(members, inventory)
    owners = first_owners(
        (target.slug for target in targets if target.slug in members), members, admitted
    )
    known = {target.slug for target in targets}
    # A named non-target release still gives the authored-set problems the old scanner exposed.
    external = {}
    for code in selected:
        if code not in known:
            external[code] = [
                row
                for row in catalog.definitions
                if row["key"].partition(".")[0] == code
            ]
            if not external[code]:
                raise ValueError(f"Unknown target or authored set {code!r}")
    if "arena" in selected and inventory is None:
        raise ValueError("Arena membership requires --bulk")
    visible = [
        target
        for target in targets
        if not selected or target.slug in selected or target.host in selected
    ]

    if missing:
        if external:
            raise ValueError("--missing requires a target with recorded membership")
        for target in visible:
            if target.slug not in members:
                continue
            title(f"Missing: {target.slug}")
            rows = []
            for oid, name in sorted(
                members[target.slug].items(), key=lambda item: item[1].casefold()
            ):
                if oid in admitted:
                    continue
                review = records.review.get(oid, {})
                rows.append(
                    (
                        name,
                        owners[oid],
                        review.get("cohort", "—"),
                        review.get("tier", "—"),
                        ", ".join(review.get("dependencies", ())) or "—",
                        review.get("obligation", "—"),
                        review.get("uncertainty", "—"),
                        oid,
                    )
                )
            table(
                (
                    "Card",
                    "Owner",
                    "Cohort",
                    "Tier",
                    "Dependencies",
                    "Obligation",
                    "Uncertainty",
                    "Oracle ID",
                ),
                rows,
            )
        return

    tests = tested_names(cards_dir / "tests/cards")
    boosters = booster_index(cards_dir / "src/boosters.tsv")
    problems: set[str] = set()
    witnessed: set[str] = set()
    verified: set[str] = set()
    defects = {oid: review.get("defects", ()) for oid, review in records.review.items()}
    selected_ids = set().union(*(members.get(target.slug, {}) for target in visible))
    actual = {row["key"]: oid for oid, row in admitted.items()}
    external_keys = {row["key"] for rows in external.values() for row in rows}
    if inventory:
        for target in visible:
            if target.kind in SET_KINDS:
                selected_ids.update(inventory.booster.get(target.slug, ()))
                for code in ADJACENT.get(target.slug, ()):
                    selected_ids.update(inventory.paper.get(code, ()))
    for row in catalog.definitions:
        key, name = row["key"], row["registry_name"]
        oid = actual.get(key)
        code = key.partition(".")[0]
        tested = name in tests.get(code, ())
        if tested and oid is not None:
            witnessed.add(oid)
            if all(
                tasks is not None and defect not in tasks
                for defect in defects.get(oid, ())
            ):
                verified.add(oid)
        if (
            selected
            and oid not in selected_ids
            and key not in external_keys
            and code not in selected
        ):
            continue
        if not tested and (
            not inventory or oid not in inventory.basic or code in selected
        ):
            hints = ", ".join(
                sorted(f"{other}.rs" for other, names in tests.items() if name in names)
            )
            hint = f" (also named in {hints})" if hints else ""
            problems.add(
                f"admitted_untested: {key} ({name}) — no literal in {code}.rs{hint}"
            )
        if record := records.review.get(oid):
            if "cohort" in record:
                problems.add(
                    f"admitted_review: {key} ({name}) — planning judgment still present"
                )
    for oid, linked in defects.items():
        if (
            selected
            and oid not in selected_ids
            and actual.get(oid) not in external_keys
        ):
            continue
        name = admitted.get(oid, {}).get("registry_name")
        name = name or next(
            (rows[oid] for rows in members.values() if oid in rows), oid
        )
        for defect in linked:
            status = (
                "stale_defect"
                if tasks is not None and defect not in tasks
                else "open_defect"
            )
            problems.add(f"{status}: {name} — {defect}")

    if list_members:
        if external:
            raise ValueError("--members requires a target with recorded membership")
        for target in visible:
            if target.slug not in members:
                continue
            title(f"Members: {target.slug}")
            table(
                ("Card", "Oracle ID", "Owner", "Definition", "Tested", "Verified"),
                (
                    (
                        name,
                        oid,
                        owners[oid],
                        admitted.get(oid, {}).get("key", "—"),
                        "yes" if oid in witnessed else "—",
                        "yes" if oid in verified else "—",
                    )
                    for oid, name in sorted(
                        members[target.slug].items(),
                        key=lambda item: (item[1].casefold(), item[0]),
                    )
                ),
            )
        return

    def row(
        scope: str,
        slug: str,
        ids: Iterable[str],
        index: set[str] | None,
        host: str,
        *,
        unpopulated: bool = False,
    ) -> tuple:
        ids = set(ids)
        if index is not None:
            for oid in ids & admitted.keys():
                key = admitted[oid]["key"]
                if key not in index:
                    problem = (
                        "missing_booster_index"
                        if scope.startswith("Limited")
                        else "missing_set_index"
                    )
                    problems.add(
                        f"{problem}: {slug} — {key} ({admitted[oid]['registry_name']})"
                    )
        return coverage_row(
            scope,
            slug,
            ids,
            admitted,
            verified,
            index,
            inventory,
            host,
            unpopulated=unpopulated,
        )

    header = (
        "Scope",
        "List",
        "Total",
        "New",
        "Reprinted",
        "Admitted",
        "Indexed",
        "Verified",
        "Missing",
    )
    by_host: dict[str, list[Target]] = defaultdict(list)
    for target in visible:
        if target.kind in SET_KINDS | SHEET_KINDS:
            by_host[target.host or target.slug].append(target)
    for host, host_targets in by_host.items():
        host_target = next(target for target in targets if target.slug == host)
        title(f"{host} — {host_target.label}")
        rows = []
        for target in host_targets:
            ids = members[target.slug]
            if target.kind in SET_KINDS:
                scope = "Standard" if target.kind == "standard" else "Paper"
                rows.append(row(scope, host, ids, catalog.sets.get(host), host))
                if inventory:
                    unpopulated = host not in inventory.booster
                    main = (
                        inventory.paper.get(host, ())
                        if unpopulated
                        else inventory.booster[host]
                    )
                    rows.append(
                        row(
                            "Limited (main)",
                            host,
                            main,
                            None if unpopulated else boosters[host],
                            host,
                            unpopulated=unpopulated,
                        )
                    )
                else:
                    rows.append(("Limited (main)", host, *("requires --bulk",) * 7))
            else:
                scope = "Special Guests" if target.kind == "spg" else "bonus sheet"
                rows.append(
                    row(f"Limited ({scope})", target.slug, ids, boosters[host], host)
                )
        table(header, rows)

    for code, definitions in external.items():
        title(f"{code} — Authored set")
        witnessed = sum(
            row["registry_name"] in tests.get(code, ()) for row in definitions
        )
        table(("Admitted", "Tested"), [(len(definitions), witnessed)])

    title("Adjacent products")
    if inventory is None:
        print("requires --bulk")
    else:
        premier = set().union(
            *(members[target.slug] for target in targets if target.kind == "standard")
        )
        adjacent_rows = []
        for host in by_host:
            products = dict.fromkeys(
                (
                    *ADJACENT.get(host, ()),
                    *(
                        sheet.code
                        for sheet in SHEETS
                        if sheet.host == host and sheet.code != "spg"
                    ),
                )
            )
            for code in products:
                paper = inventory.paper.get(code, set())
                if not paper:
                    continue
                legal = paper & inventory.legal
                outside = legal - premier
                adjacent_rows.append(
                    (
                        host,
                        code,
                        len(paper),
                        len(legal),
                        len(outside),
                        len(outside - admitted.keys()),
                    )
                )
                for oid in sorted(outside, key=inventory.names.__getitem__):
                    problems.add(
                        f"standard_outside_targets: {code} — {inventory.names[oid]}"
                    )
        table(
            (
                "Host",
                "Product",
                "Paper",
                "Standard legal",
                "Outside Standard targets",
                "Outside and missing",
            ),
            adjacent_rows,
        )

    title("Ownership")
    counts = Counter(owners.values())
    stages = {"main": "Admitted"}
    for target in targets:
        stages[target.slug] = stages[target.host] if target.host else target.stage
    table(
        ("Stage", "First owner", "Identities", "Net additions"),
        [("Admitted", "main", len(admitted), "—")]
        + [
            (
                stages[target.slug],
                target.slug,
                len(members[target.slug]),
                counts[target.slug],
            )
            for target in targets
            if target.slug in members
        ],
    )
    title("Arena buckets")
    if inventory is None:
        print("requires --bulk")
    elif "arena" in members:
        buckets: dict[str, Counter[str]] = defaultdict(Counter)
        for oid, (_, code) in inventory.arena.items():
            buckets[code][stages[owners[oid]]] += 1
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

    title("Problems")
    for problem in sorted(problems):
        print(f"- {problem}")
    if not problems:
        print("None")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    show = commands.add_parser("report", help="Audit coverage and show actionable gaps")
    update = commands.add_parser(
        "refresh", help="Refresh set, sheet and optional cube lists"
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
        action="append",
        default=[],
        metavar="CODE",
        help="Filter set and problem sections",
    )
    details = show.add_mutually_exclusive_group()
    details.add_argument(
        "--missing",
        action="store_true",
        help="List unbuilt identities with planning judgment",
    )
    details.add_argument(
        "--members",
        action="store_true",
        help="List Oracle identities with their definition, owner and verification",
    )
    args = parser.parse_args()
    try:
        if args.command == "refresh":
            refresh(
                WAVE,
                ReleaseInventory.load(args.bulk, args.as_of.isoformat(), set()),
                args.cube,
            )
        else:
            records = read_records(WAVE)
            codes = {
                target.slug for target in records.targets if target.kind in SET_KINDS
            } | set(args.set)
            catalog = Catalog.load(args.catalog_json, codes)
            printing_ids = {
                row["scryfall_id"] for row in catalog.definitions if row["scryfall_id"]
            }
            inventory = (
                ReleaseInventory.load(args.bulk, args.as_of.isoformat(), printing_ids)
                if args.bulk
                else None
            )
            report(
                records,
                catalog,
                inventory,
                args.set,
                args.missing,
                open_tasks(args.tasks_json),
                ROOT / "managym/cards",
                list_members=args.members,
            )
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
