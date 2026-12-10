"""Read the ordered coverage records and refresh them from collation and Scryfall."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping
import csv
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from uuid import UUID

if __package__:
    from .limited_sheets import (
        SHEETS,
        LimitedSheet,
        main_booster,
        printings,
        sheets_by_code,
    )
else:
    from limited_sheets import (
        SHEETS,
        LimitedSheet,
        main_booster,
        printings,
        sheets_by_code,
    )

TARGET_FIELDS = ("list", "kind", "label")
MEMBER_FIELDS = ("oracle_id", "copies", "name")
SET_KINDS = {"off-standard", "standard"}
TARGET_KINDS = SET_KINDS | {"cube", "arena"}
NONDECK = {
    "art_series",
    "double_faced_token",
    "emblem",
    "planar",
    "scheme",
    "token",
    "vanguard",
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
    label: str
    host: str = ""

    @property
    def stage(self) -> str:
        return {
            "off-standard": "VOW",
            "standard": "Stage 1",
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


def read_targets(
    path: Path, *, booster_hosts: Collection[str] | None = None
) -> list[Target]:
    targets: list[Target] = []
    if booster_hosts is None:
        booster_hosts = {
            member_file.stem.removesuffix("-boosters")
            for member_file in (path.parent / "targets").glob("*-boosters.tsv")
        }
    for row in read_tsv(path, TARGET_FIELDS):
        slug, kind, label = row["list"], row["kind"], row["label"]
        if (
            not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", slug)
            or kind not in TARGET_KINDS
            or not label.strip()
        ):
            raise ValueError(f"{path}: invalid target {row}")
        targets.append(Target(slug, kind, label))
        if kind in SET_KINDS:
            if slug in booster_hosts:
                targets.append(
                    Target(f"{slug}-boosters", "boosters", "Main boosters", slug)
                )
            targets.extend(
                Target(sheet.slug, sheet.kind, sheet.label, slug)
                for sheet in SHEETS
                if sheet.host == slug
            )
    for slug, count in Counter(target.slug for target in targets).items():
        if count > 1:
            raise ValueError(f"{path}: duplicate target {slug}")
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
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: {error.msg}") from error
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
    paths = {
        target.slug: directory / "targets" / f"{target.slug}.tsv"
        for target in targets
        if target.kind != "arena"
    }
    if (
        orphan := {path.stem for path in (directory / "targets").glob("*.tsv")}
        - paths.keys()
    ):
        raise ValueError(
            f"{directory}: unknown membership lists: {', '.join(sorted(orphan))}"
        )
    members = {}
    for slug, path in paths.items():
        try:
            members[slug] = read_members(path)
        except FileNotFoundError as error:
            raise ValueError(f"{path}: missing membership list; run refresh") from error
    return Records(targets, members, read_review(directory / "review.jsonl"))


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
    first_paper: dict[str, tuple[str, str]] = field(default_factory=dict)
    set_release: dict[str, tuple[str, str]] = field(default_factory=dict)
    arena: dict[str, tuple[str, str]] = field(default_factory=dict)
    basic: set[str] = field(default_factory=set)

    @classmethod
    def load(
        cls,
        bulk: Path,
        as_of: str,
        printing_ids: set[str],
        *,
        sheets: tuple[LimitedSheet, ...] = (),
        collations: Mapping[str, Mapping[str, str]] | None = None,
    ) -> ReleaseInventory:
        data = cls()
        collations = collations or {}
        by_code = sheets_by_code(
            sheet for sheet in sheets if sheet.host not in collations
        )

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
            if code not in collations and main_booster(card):
                # A flagged basic still establishes that this set has booster data.
                boosters = data.booster[code]
                if not is_basic:
                    boosters.add(oid)
            if is_basic:
                continue
            data.paper[code].add(oid)
            entry = (released, code)
            data.first_paper[oid] = min(data.first_paper.get(oid, entry), entry)
            if card["legalities"].get("standard") == "legal":
                data.legal.add(oid)
            for sheet in by_code.get(code, ()):
                if sheet.contains(card):
                    data.sheets[sheet.slug].add(oid)

        data.arena = {
            oid: entry for oid, entry in data.arena.items() if oid in data.first_paper
        }
        for code, cards in collations.items():
            if code not in data.paper:
                continue
            if missing := cards.keys() - data.names.keys():
                raise ValueError(
                    f"{bulk}: {code} collation missing Oracle IDs {', '.join(sorted(missing))}"
                )
            data.booster[code] = set(cards)
        return data

    def members(self, target: Target) -> set[str]:
        if target.kind == "standard":
            return self.paper.get(target.slug, set()) & self.legal
        if target.kind == "off-standard":
            return self.paper.get(target.slug, set())
        if target.kind == "boosters":
            return self.booster[target.host]
        if target.host:
            return self.sheets.get(target.slug, set())
        raise ValueError(f"No bulk membership for {target.slug}")


def read_cube_exports(
    cubes: list[str], targets: list[Target], inventory: ReleaseInventory
) -> dict[str, Counter[str]]:
    if not cubes:
        return {}
    names = OracleNames(inventory.names, inventory.faces)
    cube_targets = {target.slug for target in targets if target.kind == "cube"}
    exports = {}
    for value in cubes:
        slug, _, path = value.partition("=")
        if not path or slug in exports or slug not in cube_targets:
            raise ValueError(f"Expected a unique --cube <list>=<path>, got {value!r}")
        source = Path(path)
        copies = Counter()
        for name in source.read_text(encoding="utf-8").splitlines():
            if not name.strip():
                continue
            oid = names.resolve(name.strip())
            if oid is None:
                raise ValueError(f"{source}: no unique Oracle identity for {name!r}")
            copies[oid] += 1
        exports[slug] = copies
    return exports


def refresh(directory: Path, inventory: ReleaseInventory, cubes: list[str]) -> None:
    targets = read_targets(directory / "targets.tsv", booster_hosts=inventory.booster)
    exports = read_cube_exports(cubes, targets, inventory)
    outputs = {}
    for target in targets:
        if target.kind == "arena":
            continue
        path = directory / "targets" / f"{target.slug}.tsv"
        if target.kind == "cube":
            if target.slug not in exports:
                read_members(path)
                continue
            copies = exports[target.slug]
        else:
            copies = dict.fromkeys(inventory.members(target), 1)
            if not copies and target.kind != "boosters":
                raise ValueError(
                    f"No released members for {target.slug} in the bulk data"
                )
        outputs[path] = [
            (oid, copies[oid], inventory.names[oid])
            for oid in sorted(
                copies, key=lambda oid: (inventory.names[oid].casefold(), oid)
            )
        ]
    known = {target.slug for target in targets if target.kind != "arena"}
    extra = {path.stem for path in (directory / "targets").glob("*.tsv")} - known
    obsolete_boosters = extra & {
        f"{target.slug}-boosters" for target in targets if target.kind in SET_KINDS
    }
    if orphan := extra - obsolete_boosters:
        raise ValueError(
            f"{directory}: unknown membership lists: {', '.join(sorted(orphan))}"
        )
    target_dir = directory / "targets"
    target_dir.mkdir(exist_ok=True)
    # Finish writing every new list before replacing any committed membership.
    with TemporaryDirectory(dir=target_dir) as staging:
        for path, rows in outputs.items():
            staged = Path(staging) / path.name
            with staged.open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out, dialect="excel-tab", lineterminator="\n")
                writer.writerow(MEMBER_FIELDS)
                writer.writerows(rows)
            staged.chmod(0o644)
        for path in outputs:
            (Path(staging) / path.name).replace(path)
    for slug in obsolete_boosters:
        (directory / "targets" / f"{slug}.tsv").unlink(missing_ok=True)
