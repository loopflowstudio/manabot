"""Check pinned XMage and Forge test methods against the external rules ledger."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import unicodedata

if __package__:
    from .card_tests import CARD_ROOT, registered_sets
else:
    from card_tests import CARD_ROOT, registered_sets


LEDGER = Path("managym/tests/fixtures/external_scenarios.jsonl")
BASICS = {"plains", "island", "swamp", "mountain", "forest"}

# Files selected for their rules interactions, independent of the test class name.
XMAGE_SUITES = (
    "cards/abilities/keywords/DisturbTest.java",
    "cards/abilities/keywords/EarthbendTest.java",
    "cards/abilities/keywords/PrepareTest.java",
    "cards/cost/omen/OmenCardsTest.java",
    "cards/mana/WaterbendTest.java",
    "cards/planeswalker/EmpowerJaceEffectTest.java",
)
FORGE_SUITES = (
    "game/combat/CombatExplainerTest.java",
    "game/mana/ManaRefundServiceTest.java",
    "game/spellability/BeamMeUpTest.java",
    "game/spellability/GrantedCastTest.java",
    "game/trigger/SimultaneousEntryTriggerTest.java",
    "gamesimulationtests/ReplacementHandlerTest.java",
    "gamesimulationtests/comprehensiverules/ComprehensiveRulesSection104.java",
    "gamesimulationtests/priority/CancelledCastDuringResolutionTest.java",
    "gamesimulationtests/priority/CastDuringResolutionPriorityTest.java",
    "gamesimulationtests/priority/CopyOrderOnStackTest.java",
    "gamesimulationtests/priority/EndTurnCleanupPriorityTest.java",
    "gamesimulationtests/priority/TurnBasedActionCastPriorityTest.java",
    "gamesimulationtests/priority/UntapStepCastTest.java",
    "gamesimulationtests/util/PerfPatchFollowUpRulesTest.java",
    "gamesimulationtests/util/PerfPatchRulesTest.java",
)

CARD_KEY = re.compile(
    r'"(?P<set>[a-z0-9]+)\.(?P<name>[a-z0-9_]+)"\s*,\s*'
    r'(?:scryfall_id:\s*)?"[\da-f-]{36}"'
)
RUST_ITEM = re.compile(r"^\}", re.M)
BACK_NAME = re.compile(
    r'(?:\bname:\s*|\b(?:back_face|back_aura|disturbed_aura|night_face)\(\s*)"([^"]+)"'
)
JAVA_TOKEN = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/'
)
JAVA_TEST = re.compile(r"(?m)^\s*@(?:[\w.]+\.)?Test\b")
JAVA_METHOD = re.compile(
    r"(?:\s*\([^()]*\))?(?:\s*@\w+(?:\([^()]*\))?)*"
    r"\s+(?:(?:public|protected|private|static|final)\s+)*void\s+(\w+)\s*\("
)

SourceTest = tuple[str, str, str]


@dataclass(frozen=True)
class Upstream:
    engine: str
    url: str
    pin: str
    directory: str
    suites: tuple[str, ...]


XMAGE = Upstream(
    "xmage",
    "https://github.com/magefree/mage.git",
    "2fa03deedc0950efa2a41563ea01c86823962524",
    "Mage.Tests/src/test/java/org/mage/test",
    XMAGE_SUITES,
)
FORGE = Upstream(
    "forge",
    "https://github.com/Card-Forge/forge.git",
    "068513f95dba4820cd02d9c7c96581559f364fda",
    "forge-gui-desktop/src/test/java/forge",
    FORGE_SUITES,
)


def name_key(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKD", name).casefold())


def catalog_faces(root: Path) -> dict[str, str]:
    """Map each normalized non-basic face name to its card's front face."""
    cards = root / CARD_ROOT
    faces = {}
    for card_set in registered_sets(cards):
        source = (cards / "src" / f"{card_set}.rs").read_text(encoding="utf-8")
        for item in RUST_ITEM.split(source):
            keys = [
                match["name"]
                for match in CARD_KEY.finditer(item)
                if match["set"] == card_set
            ]
            if not keys:
                continue
            for key in keys:
                front = name_key(key)
                if front not in BASICS:
                    faces[front] = front
            if len(keys) != 1:
                continue
            # A back face can be inline, made with a constructor, or held in a local.
            back = item.partition("back_face: Some(Box::new(")[2]
            if back:
                variable = re.match(r"(\w+)\)\)", back)
                if variable:
                    back = item.split(f"let {variable[1]} = ", 1)[1]
            elif night := re.search(r'\bnight_face\(\s*"([^"]+)"', item):
                faces[name_key(night[1])] = name_key(keys[0])
            if back:
                name = BACK_NAME.search(back)
                if name is None:
                    raise ValueError(
                        f"Cannot read the back face of {card_set}.{keys[0]}"
                    )
                faces[name_key(name[1])] = name_key(keys[0])
    return faces


def git(path: Path, *args: str) -> str:
    return subprocess.check_output(("git", "-C", str(path), *args), text=True).strip()


def checkout(cache: Path, upstream: Upstream) -> Path:
    path = cache / upstream.engine
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temporary:
            staging = Path(temporary) / upstream.engine
            staging.mkdir()
            git(staging, "init", "-q")
            git(staging, "remote", "add", "origin", upstream.url)
            git(staging, "sparse-checkout", "set", upstream.directory)
            git(
                staging,
                "fetch",
                "--depth=1",
                "--filter=blob:none",
                "origin",
                upstream.pin,
            )
            git(
                staging,
                "-c",
                "advice.detachedHead=false",
                "checkout",
                "--detach",
                "FETCH_HEAD",
            )
            staging.rename(path)
    if git(path, "rev-parse", "HEAD") != upstream.pin:
        raise ValueError(f"{path} must be at {upstream.pin}; delete it to fetch again")
    if git(
        path, "status", "--porcelain", "--untracked-files=no", "--", upstream.directory
    ):
        raise ValueError(f"{path} has modified test sources; delete it to fetch again")
    return path


def java_tests(source: str, path: str) -> list[str]:
    # Mask comments and literals so examples inside them cannot become tests.
    code = JAVA_TOKEN.sub(lambda match: " " + "\n" * match[0].count("\n"), source)
    tests = []
    for annotation in JAVA_TEST.finditer(code):
        method = JAVA_METHOD.match(code, annotation.end())
        if method is None:
            line = code.count("\n", 0, annotation.start()) + 1
            raise ValueError(f"{path}:{line}: cannot read method after @Test")
        tests.append(method[1])
    if len(set(tests)) != len(tests):
        raise ValueError(
            f"{path}: overloaded tests cannot be identified by method name"
        )
    return tests


def census(
    root: Path, faces: dict[str, str]
) -> tuple[set[SourceTest], dict[str, str], dict[str, Path]]:
    tests = set()
    subjects = {}
    checkouts = {}
    for upstream in (XMAGE, FORGE):
        local = checkouts[upstream.engine] = checkout(
            root / ".cache/external", upstream
        )
        files = {f"{upstream.directory}/{path}" for path in upstream.suites}
        if upstream == XMAGE:
            paths = git(
                local, "ls-tree", "-r", "--name-only", "HEAD", "--", upstream.directory
            )
            for path in paths.splitlines():
                stem = Path(path).stem
                if path.endswith("Test.java") and (
                    owner := faces.get(name_key(stem[:-4]))
                ):
                    files.add(path)
                    subjects[path] = owner
        for path in sorted(files):
            methods = java_tests((local / path).read_text(encoding="utf-8"), path)
            if not methods:
                raise ValueError(f"{path}: no @Test methods in a covered file")
            tests.update((upstream.engine, path, method) for method in methods)
    return tests, subjects, checkouts


def pinned_tests(local: Path, path: str, cache: dict[str, set[str]]) -> set[str]:
    if path not in cache:
        source = local / path
        cache[path] = (
            set(java_tests(source.read_text(encoding="utf-8"), path))
            if source.is_file()
            else set()
        )
    return cache[path]


def check(root: Path) -> bool:
    faces = catalog_faces(root)
    owners = set(faces.values())
    tests, subjects, checkouts = census(root, faces)
    rows = {}
    stale = []
    sources: dict[str, set[str]] = {}
    lines = (root / LEDGER).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        try:
            row = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"{LEDGER}:{number}: {error}") from error
        key = (row["engine"], row["source_file"], row["source_test"])
        if key in rows:
            raise ValueError(f"Duplicate ledger row: {' '.join(key)}")
        rows[key] = row["status"]
        engine, path, method = key
        if engine in checkouts and method not in pinned_tests(
            checkouts[engine], path, sources
        ):
            stale.append(f"{' '.join(key)}: no such test at the pin")
        stale.extend(
            f"{' '.join(key)}: needs {slug}, now a catalog card"
            for slug in row.get("needs", ())
            if name_key(slug) in faces
        )

    files = {(engine, path) for engine, path, _ in tests}
    counts = Counter(engine for engine, _, _ in tests)
    missing = tests - rows.keys()
    statuses = Counter(rows[key] for key in tests & rows.keys())
    dedicated = set(subjects.values())
    in_scope = {
        subjects[key[1]]
        for key in tests
        if key[1] in subjects and rows.get(key) != "out-of-scope"
    }
    print(f"catalog: {len(owners)} non-basic cards")
    print(
        f"whole-file scope: {len(files)} files, {len(tests)} tests"
        f" (xmage {counts['xmage']}, forge {counts['forge']})"
    )
    print(
        f"cards with dedicated XMage files: {len(dedicated)} ({len(dedicated) / len(owners):.1%})"
    )
    print(
        f"dedicated XMage subjects with only out-of-scope rows: {len(dedicated - in_scope)}"
    )
    print(
        "whole-file ledger rows: "
        + ", ".join(f"{count} {status}" for status, count in sorted(statuses.items()))
    )
    print(f"missing ledger rows: {len(missing)}")
    for key in sorted(missing):
        print("\t".join(key))
    print(f"stale ledger rows: {len(stale)}")
    for line in stale:
        print(line)
    return not missing and not stale


def main() -> int:
    try:
        return 0 if check(Path(__file__).resolve().parents[1]) else 1
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
