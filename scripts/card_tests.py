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
    "data_format": "catalog",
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
# The files in `data/` that hold no set of cards.
SHARED_DATA = {"emblems.json", "meld_results.json", "tokens.json"}


@dataclass(frozen=True)
class CardTestOwnership:
    sources: dict[str, Path]
    behavior_owners: dict[str, str]

    def all_selections(self) -> tuple[CardTestSelection, ...]:
        return tuple(
            CardTestSelection(target, self.modules(target), whole=True)
            for target in sorted(self.sources)
        )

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
        names = "|".join(map(re.escape, map(rust_module, self.modules)))
        return f"({binary} & test(/^({names})::/))"


def rust_module(module: str) -> str:
    """Rust modules cannot start with a digit: set `5dn` mounts as `_5dn`."""
    return f"_{module}" if module[:1].isdigit() else module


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


def card_sets(cards: Path) -> tuple[str, ...]:
    return tuple(
        sorted(
            path.stem
            for path in (cards / "data").glob("*.json")
            if path.name not in SHARED_DATA
        )
    )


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
            # Rust modules cannot start with a digit: set `5dn` mounts as `_5dn`.
            if module[:1] == "_" and module[1:2].isdigit():
                module = module[1:]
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
    for module in CATALOG_MODULES:
        path = behavior_dir / f"{module}.rs"
        if not path.is_file():
            raise ValueError(f"Missing required card test {path}")

    sets = set(card_sets(cards))
    behavior_owners: dict[str, str] = {}
    for target, source in sorted(sources.items()):
        for module, path in behavior_mounts(source).items():
            if path != (behavior_dir / f"{module}.rs").resolve() or not path.is_file():
                raise ValueError(
                    f"{source} mounts unexpected card behavior file {path} as {module}"
                )
            if previous := behavior_owners.get(module):
                raise ValueError(f"{path} is mounted by both {previous} and {target}")
            behavior_owners[module] = target
    for path in sorted(behavior_dir.glob("*.rs")):
        module = path.stem
        if module not in behavior_owners:
            raise ValueError(f"{path} is not mounted by any card test target")
        if module not in sets and module not in CATALOG_MODULES:
            raise ValueError(f"{path} has no matching data/{module}.json")
    for module, target in CATALOG_MODULES.items():
        if behavior_owners.get(module, target) != target:
            raise ValueError(f"{behavior_dir / module}.rs belongs in {target}")
    return CardTestOwnership(sources, dict(sorted(behavior_owners.items())))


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
        modules = {
            name.split("::", 1)[0].removeprefix("_")
            if name[:1] == "_" and name[1:2].isdigit()
            else name.split("::", 1)[0]
            for name in selected
            if "::" in name
        }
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
    selections = card_test_ownership(root).all_selections()
    tests = (
        junit_passes(report)
        if report is not None
        else nextest_tests(
            subprocess.check_output(
                card_command("list", selections),
                cwd=root / CARGO_WORKSPACE,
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
