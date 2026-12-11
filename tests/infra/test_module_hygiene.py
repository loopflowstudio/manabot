"""Production code must reach every library module, and shims must expire.

Two gates keep dead code and open-ended compatibility from accumulating:

- Reachability: walk imports and dotted module strings from the production
  roots (console scripts, plugin entry points, the published modules,
  runnable ``python -m`` modules, ``scripts/``, ``experiments/`` and their
  launch protocols, the engine outside Academy, Academy's frontend and CI
  workflows). A module under ``manabot/`` or ``managym/academy/`` that
  only tests import is dead weight: delete it, or name the production caller.
- Expiry: every ``DeprecationWarning``, ``@deprecated`` and ``sys.modules``
  alias sits under a ``compatibility: remove in X.Y.Z (graph)`` marker, which
  ``test_release.test_compatibility_removal_deadlines`` then holds to its date.
"""

import ast
from collections.abc import Iterable, Iterator
from pathlib import Path
import re
import subprocess
import tomllib

ROOT = Path(__file__).resolve().parents[2]
LIBRARIES = ("manabot", "managym/academy")

# Modules loaded by a computed name, so neither imports nor string literals
# name them in full.
DYNAMIC_EDGES = {
    # manabot.backends.resolve imports f"manabot.backends.{name}.<part>".
    "manabot.backends": (
        "manabot.backends.torch.checkpoint",
        "manabot.backends.mlx.checkpoint",
    ),
}

# Library modules with no production caller, each with the reason it stays.
# A module otherwise belongs to a caller or to git history.
TEST_ONLY: dict[str, str] = {
    "manabot.recipes.limited_pools": "documented nine-set Limited registry "
    "(docs/deck-building.md)",
    "manabot.reports.update_metrics": "documented report reader API "
    "(docs/experiment-metrics.md)",
    "manabot.sim.guidance": "checkpoint-guided search seats for PUCT and "
    "registered-game replays",
    "manabot.training.loops.minimal": "documented `etude train` example loop "
    "(docs/training-loop.md)",
}

MARKER = re.compile(r"^\s*(#|//) compatibility: remove in \d+\.\d+\.\d+ \([^)]+\)")
# Lines a marker may precede its shim by: the declaration and its signature.
MARKER_WINDOW = 40
SHIM = re.compile(
    r"\bDeprecationWarning\b(?!\s*[,}])|@deprecated\b|warnings\.deprecated\("
    r"|sys\.modules\[__name__\]\s*="
)
MODULE_STRING = re.compile(r"\b(?:manabot|managym)(?:\.[A-Za-z_]\w*)+")


def tracked(*patterns: str) -> list[Path]:
    listed = subprocess.run(
        ["git", "ls-files", "--", *patterns],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return [
        ROOT / name for name in listed.stdout.splitlines() if (ROOT / name).exists()
    ]


def module_name(path: Path) -> str:
    parts = list(path.relative_to(ROOT).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def is_test(path: Path) -> bool:
    parts = path.relative_to(ROOT).parts
    return (
        "tests" in parts or parts[-1].startswith("test_") or parts[-1] == "conftest.py"
    )


def library_modules() -> dict[str, Path]:
    return {
        module_name(path): path
        for path in tracked(*(f"{library}/*.py" for library in LIBRARIES))
        if not is_test(path)
    }


def references(path: Path) -> Iterator[str]:
    """Module names a file imports or spells as a dotted string."""
    source = path.read_text()
    if path.suffix == ".py":
        tree = ast.parse(source)
        package = module_name(path).rpartition(".")[0]
        if path.name == "__init__.py":
            package = module_name(path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                yield from (alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    anchor = package.split(".")
                    anchor = anchor[: len(anchor) - node.level + 1]
                    base = ".".join([*anchor, base] if base else anchor)
                yield base
                yield from (f"{base}.{alias.name}" for alias in node.names)
    yield from MODULE_STRING.findall(source)


def roots(modules: dict[str, Path]) -> Iterator[str]:
    for project in ("pyproject.toml", "managym/pyproject.toml"):
        config = tomllib.loads((ROOT / project).read_text())["project"]
        yield from (
            target.partition(":")[0] for target in config.get("scripts", {}).values()
        )
        for group in config.get("entry-points", {}).values():
            yield from (target.partition(":")[0] for target in group.values())
    public = ast.parse((ROOT / "scripts/public_api.py").read_text())
    for node in ast.walk(public):
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "PUBLIC_MODULES"
            for target in node.targets
        ):
            yield from ast.literal_eval(node.value)
    for name, path in modules.items():
        source = path.read_text()
        if path.name == "__main__.py" or 'if __name__ == "__main__":' in source:
            yield name


def production_sources() -> Iterable[Path]:
    """Files outside the walked libraries whose references count as callers."""
    sources = tracked(
        "scripts/*.py",
        "experiments/*.py",
        "experiments/protocols/*.json",
        "managym/*.py",
        ".github/workflows/*.yml",
        "academy/*.ts",
        "academy/*.svelte",
        "academy/*.json",
        "pyproject.toml",
        "managym/pyproject.toml",
    )
    academy = ROOT / "managym/academy"
    return [
        path
        for path in sources
        if not is_test(path)
        and not path.is_relative_to(academy)
        and "node_modules" not in path.parts
    ]


def owning_modules(name: str, modules: dict[str, Path]) -> Iterator[str]:
    """The module a reference names and every package above it."""
    parts = name.split(".")
    for end in range(len(parts), 0, -1):
        candidate = ".".join(parts[:end])
        if candidate in modules:
            yield candidate


def reachable(modules: dict[str, Path]) -> set[str]:
    frontier: list[str] = []
    for root in roots(modules):
        frontier.extend(owning_modules(root, modules))
    for path in production_sources():
        for name in references(path):
            frontier.extend(owning_modules(name, modules))
    seen: set[str] = set()
    while frontier:
        module = frontier.pop()
        if module in seen:
            continue
        seen.add(module)
        targets = [*references(modules[module]), *DYNAMIC_EDGES.get(module, ())]
        for name in targets:
            frontier.extend(owning_modules(name, modules))
    return seen


def test_library_modules_have_production_callers() -> None:
    modules = library_modules()
    orphans = sorted(set(modules) - reachable(modules) - set(TEST_ONLY))
    assert not orphans, (
        "Only tests reach these modules; delete them or name a production "
        "caller:\n"
        + "\n".join(f"{name} ({modules[name].relative_to(ROOT)})" for name in orphans)
    )


def test_test_only_allowlist_is_current() -> None:
    modules = library_modules()
    stale = sorted(
        name for name in TEST_ONLY if name not in modules or name in reachable(modules)
    )
    assert not stale, f"Remove stale TEST_ONLY entries: {stale}"


def unmarked_shims(lines: list[str]) -> list[int]:
    unmarked = []
    for index, line in enumerate(lines):
        if not SHIM.search(line) or line.lstrip().startswith(("#", "//", '"', "'")):
            continue
        window = lines[max(0, index - MARKER_WINDOW) : index + 1]
        if not any(MARKER.match(candidate) for candidate in window):
            unmarked.append(index + 1)
    return unmarked


def test_deprecations_and_aliases_carry_removal_markers() -> None:
    sources = tracked("manabot/*.py", "managym/*.py", "managym/*.rs")
    missing = [
        f"{path.relative_to(ROOT)}:{line}"
        for path in sources
        if not is_test(path) and "examples" not in path.parts
        for line in unmarked_shims(path.read_text().splitlines())
    ]
    assert not missing, (
        "Tag each deprecation or module alias with "
        "`# compatibility: remove in X.Y.Z (graph name)` above it:\n"
        + "\n".join(missing)
    )


def test_shim_detection_controls() -> None:
    marked = [
        "# compatibility: remove in 0.4.0 (old keyword)",
        "def old(value: int) -> None:",
        "    warnings.warn('gone', DeprecationWarning)",
    ]
    assert unmarked_shims(marked) == []
    assert unmarked_shims(marked[1:]) == [2]
    assert unmarked_shims(["sys.modules[__name__] = engine"]) == [1]
    assert (
        unmarked_shims(["    exceptions::{PyDeprecationWarning, PyValueError},"]) == []
    )
