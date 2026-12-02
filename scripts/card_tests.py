"""Resolve card-test ownership and validate the tests nextest selects or runs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Literal, NotRequired, TypedDict
from xml.etree import ElementTree

CARGO_WORKSPACE = Path("managym")
CARGO_METADATA_ARGS = (
    "cargo",
    "metadata",
    "--locked",
    "--no-deps",
    "--format-version",
    "1",
)
NEXTEST_CI_ARGS = ("--profile", "ci", "--ignore-default-filter")
CARD_ROOT = CARGO_WORKSPACE / "cards"
CARD_PACKAGE = "managym-cards"
CATALOG_MODULES = {
    "definitions": "catalog",
    "scryfall": "catalog",
    "observability": "observability",
}
EXACT_CARD_TESTS = {
    "observability": (
        "observability::every_effect_variant_reaches_the_learning_tokens",
    ),
}

# Test roots declare imports and unconditional, top-level behavior mounts.
# Read whole items so cfg attributes, inline modules and commented-out mounts
# cannot make a same-named test stand in for a behavior file.
ROOT_ITEM = re.compile(
    r"(?:\s+|//[^\n]*"
    r"|(?:#\[allow\(unused_imports\)\]\s*)?use\s+[\w:*{},\s]+;"
    r'|#\[path\s*=\s*"(?P<path>[^"\n\\]+)"\]\s*'
    r"(?://[^\n]*\n\s*)*mod\s+(?P<module>\w+)\s*;)"
)
SET_MOUNT = re.compile(r'^\s*#\[path = "\.\./\.\./\.\./src/(\w+)\.rs"\]$', re.M)


@dataclass(frozen=True)
class CardTestOwnership:
    sources: dict[str, Path]
    set_owners: dict[str, str]
    behavior_owners: dict[str, str]

    def modules(self, target: str) -> tuple[str, ...]:
        return tuple(
            name for name, owner in self.behavior_owners.items() if owner == target
        )


@dataclass(frozen=True)
class CardTestSelection:
    target: str
    modules: tuple[str, ...]
    whole: bool = False
    required_tests: tuple[str, ...] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "required_tests",
            tuple(
                name
                for module in self.modules
                for name in EXACT_CARD_TESTS.get(module, ())
            ),
        )

    def filterset(self) -> str:
        binary = f"binary(={self.target})"
        if self.whole:
            return binary
        names = "|".join(map(re.escape, self.modules))
        return f"({binary} & test(/^({names})::/))"


CargoTarget = TypedDict(
    "CargoTarget",
    {
        "name": str,
        "src_path": str,
        "kind": list[str],
        "test": bool,
        "required-features": NotRequired[list[str]],
    },
)


class CargoPackage(TypedDict):
    manifest_path: str
    targets: list[CargoTarget]


class CargoMetadata(TypedDict):
    packages: list[CargoPackage]
    target_directory: str


def cargo_metadata(root: Path, *, env: dict[str, str] | None = None) -> CargoMetadata:
    return json.loads(
        subprocess.check_output(
            CARGO_METADATA_ARGS,
            cwd=root / CARGO_WORKSPACE,
            env=env,
        )
    )


def tested_targets(
    metadata: CargoMetadata, manifest: Path, kind: Literal["test", "example"]
) -> tuple[CargoTarget, ...]:
    return tuple(
        target
        for package in metadata["packages"]
        if Path(package["manifest_path"]) == manifest
        for target in package["targets"]
        if target["kind"] == [kind] and target["test"]
    )


def card_test_sources(
    root: Path, *, metadata: CargoMetadata | None = None
) -> dict[str, Path]:
    if metadata is None:
        metadata = cargo_metadata(root)
    return {
        target["name"]: Path(os.path.normpath(target["src_path"]))
        for target in tested_targets(metadata, root / CARD_ROOT / "Cargo.toml", "test")
    }


def registered_sets(cards: Path) -> dict[str, str]:
    catalog = set(
        line.strip() for line in (cards / "src/lib.rs").read_text().splitlines()
    )
    owners: dict[str, str] = {}
    for directory in sorted(
        path for path in (cards / "sets").glob("*") if path.is_dir()
    ):
        owner = directory.name
        bucket = directory / "src/lib.rs"
        if f"managym_cards_{owner}::cards," not in catalog:
            raise ValueError(
                f"sets/{owner} is missing from SETS in {cards / 'src/lib.rs'}"
            )
        source = bucket.read_text()
        calls = {line.strip().removesuffix(",") for line in source.splitlines()}
        for module in SET_MOUNT.findall(source):
            if f"{module}::cards()" not in calls:
                raise ValueError(f"{bucket} does not collect src/{module}.rs")
            if previous := owners.get(module):
                raise ValueError(
                    f"src/{module}.rs is registered by {previous} and {owner}"
                )
            owners[module] = owner
    for path in sorted((cards / "src").glob("*.rs")):
        if path.stem not in owners and path.stem not in {
            "lib",
            "printings",
            "tokens",
            "emblems",
        }:
            raise ValueError(f"{path} is missing from the card set registrations")
    return owners


def behavior_mounts(source: Path) -> dict[str, Path]:
    text = source.read_text()
    mounts: dict[str, Path] = {}
    offset = 0
    while offset < len(text):
        item = ROOT_ITEM.match(text, offset)
        if item is None:
            line = text.count("\n", 0, offset) + 1
            raise ValueError(
                f"{source}:{line}: card test roots require unconditional "
                '#[path = "..."] mod <module>; mounts and support imports'
            )
        if module := item["module"]:
            if module in mounts:
                raise ValueError(f"{source} mounts {module} twice")
            mounts[module] = (source.parent / item["path"]).resolve()
        offset = item.end()
    return mounts


def card_test_ownership(
    root: Path, sources: dict[str, Path] | None = None
) -> CardTestOwnership:
    if sources is None:
        sources = card_test_sources(root)
    cards = root / CARD_ROOT
    behavior_dir = cards / "tests/cards"
    for module, owner in CATALOG_MODULES.items():
        path = behavior_dir / f"{module}.rs"
        if not path.is_file():
            raise ValueError(f"Missing required card test {path}")
        if owner not in sources:
            raise ValueError(
                f"{path} requires Cargo test target {CARD_PACKAGE}/{owner}"
            )

    set_owners = registered_sets(cards)
    behavior_owners = CATALOG_MODULES.copy()
    for path in sorted(behavior_dir.glob("*.rs")):
        module = path.stem
        if module in CATALOG_MODULES:
            continue
        owner = set_owners.get(module)
        if owner is None:
            raise ValueError(f"{path} has no matching set registration")
        if owner not in sources:
            raise ValueError(
                f"{path} requires Cargo test target {CARD_PACKAGE}/{owner}"
            )
        behavior_owners[module] = owner
    expected = {
        (owner, module): (behavior_dir / f"{module}.rs").resolve()
        for module, owner in behavior_owners.items()
    }
    for target, source in sorted(sources.items()):
        for module, path in behavior_mounts(source).items():
            if expected.pop((target, module), None) != path:
                raise ValueError(
                    f"{source} mounts unexpected card behavior file {path} as {module}"
                )
    if expected:
        (target, module), path = next(iter(expected.items()))
        raise ValueError(f"{sources[target]} must mount {path} as mod {module};")
    return CardTestOwnership(sources, set_owners, behavior_owners)


def nextest_tests(inventory: bytes) -> dict[str, set[str]]:
    return {
        binary: {
            name
            for name, test in suite.get("testcases", {}).items()
            if test["filter-match"]["status"] == "matches" and not test["ignored"]
        }
        for binary, suite in json.loads(inventory)["rust-suites"].items()
    }


def require_card_tests(
    tests: dict[str, set[str]], selections: tuple[CardTestSelection, ...]
) -> None:
    for select in selections:
        binary = f"{CARD_PACKAGE}::{select.target}"
        selected = tests.get(binary, set())
        if missing := sorted(set(select.required_tests) - selected):
            raise ValueError(
                f"Missing required card tests in {binary}: {', '.join(missing)}"
            )
        modules = {name.split("::", 1)[0] for name in selected if "::" in name}
        if missing := sorted(set(select.modules) - modules):
            raise ValueError(
                f"No runnable card tests in {binary} for {', '.join(missing)}"
            )
        if not selected:
            raise ValueError(f"No runnable card tests in {binary}")


def nextest_command(
    action: Literal["list", "run"],
    package: str,
    target: tuple[str, ...],
    filterset: str | None,
    *,
    features: tuple[str, ...] = (),
) -> tuple[str, ...]:
    options = (
        ("--message-format", "json")
        if action == "list"
        else ("--test-threads", "2", "--no-tests", "fail")
    )
    cargo_features = ("--features", ",".join(features)) if features else ()
    test_filter = ("-E", filterset) if filterset is not None else ()
    return (
        "cargo",
        "nextest",
        action,
        "--locked",
        *NEXTEST_CI_ARGS,
        "--cargo-profile",
        "test",
        *options,
        "--user-config-file",
        "none",
        "-p",
        package,
        *cargo_features,
        *target,
        *test_filter,
    )


def card_command(
    action: Literal["list", "run"],
    selections: tuple[CardTestSelection, ...],
) -> tuple[str, ...]:
    targets = tuple(arg for select in selections for arg in ("--test", select.target))
    return nextest_command(
        action,
        CARD_PACKAGE,
        targets,
        " | ".join(s.filterset() for s in selections),
    )


def junit_passes(report: Path) -> dict[str, set[str]]:
    return {
        suite.attrib["name"]: {
            test.attrib["name"]
            for test in suite.findall("testcase")
            if not any(
                test.find(kind) is not None for kind in ("failure", "error", "skipped")
            )
        }
        for suite in ElementTree.parse(report).iter("testsuite")
    }


def check_catalog(root: Path, report: Path | None = None) -> None:
    ownership = card_test_ownership(root)
    selections = tuple(
        CardTestSelection(target, ownership.modules(target), whole=True)
        for target in sorted(ownership.sources)
    )
    tests = (
        junit_passes(report)
        if report is not None
        else nextest_tests(
            subprocess.check_output(
                card_command("list", selections),
                cwd=root / "managym",
                env={**os.environ, "CARGO_BUILD_JOBS": "2"},
            )
        )
    )
    require_card_tests(tests, selections)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junit", type=Path, help="verify an existing nextest run")
    args = parser.parse_args()
    try:
        check_catalog(Path(__file__).resolve().parents[1], args.junit)
    except (OSError, ValueError, ElementTree.ParseError) as error:
        print(error, file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as error:
        return error.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
