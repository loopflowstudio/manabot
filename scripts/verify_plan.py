"""Run focused checks for a checkout diff and record a passing run."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
from shutil import copyfileobj
import stat
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import time
from typing import Literal
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True)
class RustCheck:
    package: str
    target: tuple[str, ...]
    filterset: str
    required_tests: tuple[str, ...] = ()
    required_modules: tuple[str, ...] = ()

    @property
    def needs_inventory(self) -> bool:
        return bool(self.required_tests or self.required_modules)

    def command(self, action: Literal["list", "run"] = "run") -> tuple[str, ...]:
        options = (
            ("--message-format", "json")
            if action == "list"
            else ("--test-threads", "2", "--no-tests", "fail")
        )
        return (
            "cargo",
            "nextest",
            action,
            "--locked",
            "--profile",
            "ci",
            "--cargo-profile",
            "test",
            *options,
            "--user-config-file",
            "none",
            "-p",
            self.package,
            *self.target,
            "-E",
            self.filterset,
        )


@dataclass(frozen=True)
class VerificationPlan:
    changed: tuple[str, ...]
    wider: tuple[str, ...]
    rust: tuple[RustCheck, ...]
    python: tuple[str, ...]
    notes: tuple[str, ...] = ()

    def extension_command(self) -> tuple[str, ...] | None:
        if not self.python:
            return None
        return (
            "uv",
            "run",
            "--no-sync",
            "maturin",
            "build",
            "--locked",
            "--profile",
            "dev",
            "--compatibility",
            "linux",
            "--interpreter",
            sys.executable,
            "--manifest-path",
            "managym/Cargo.toml",
            "--features",
            "python",
        )

    def python_command(self) -> tuple[str, ...]:
        return (
            sys.executable,
            "-m",
            "pytest",
            "-o",
            "addopts=",
            "-o",
            "junit_family=xunit1",
            "-q",
            *self.python,
        )


PythonOutcome = Literal["passed", "skipped", "no-tests"]


@dataclass(frozen=True)
class ExecutedChecks:
    commands: list[tuple[str, ...]]
    python_files: dict[str, PythonOutcome]


def rust_binary(name: str, package: str = "managym") -> RustCheck:
    return RustCheck(package, ("--test", name), f"binary(={name})")


def engine_tests(filterset: str, *, required_tests: tuple[str, ...] = ()) -> RustCheck:
    return RustCheck("managym-engine", ("--lib",), filterset, required_tests)


VECTOR_SLOT_TESTS = (
    "agent::vector_env::tests::slot_load_preserves_write_and_result_order",
    "agent::vector_env::tests::fresh_setups_commit_only_after_admission_and_persist_on_the_slot",
    "agent::vector_env::tests::slot_load_writer_failure_keeps_every_slot_available_for_retry",
    "agent::vector_env::tests::staged_slot_load_rejection_keeps_every_slot_available_for_retry",
)
VECTOR = engine_tests(
    "test(~agent::vector_env::tests::)",
    required_tests=VECTOR_SLOT_TESTS,
)
VECTOR_SNAPSHOTS = "tests/env/test_vector_snapshot_slots.py"
NATIVE_CAPACITIES = "tests/verify/test_native_buffer_capacities.py"
BROAD_RUST = (rust_binary("rules_tests"), rust_binary("conformance_tests"), VECTOR)
BROAD_PYTHON = (
    VECTOR_SNAPSHOTS,
    "tests/env/test_observation.py",
    "tests/infra/test_ci_selection.py",
    "tests/model/test_prepare_rows.py",
)
CARD_ROOT = Path("managym/cards")
CARD_PACKAGE = "managym-cards"
CARD_REGISTRATION = (
    "definitions::every_set_file_is_registered_and_every_card_test_file_is_mounted"
)
CARD_TEST_CONFIG = {
    "managym/Cargo.toml",
    "managym/.config/nextest.toml",
    ".cargo/config.toml",
    ".cargo/config",
    "managym/.cargo/config.toml",
    "managym/.cargo/config",
}


def mounted_modules(source: Path, prefix: str) -> tuple[str, ...]:
    # Match mounted_modules in the catalog's definitions.rs registration guard.
    opening = f'#[path = "{prefix}'
    closing = '.rs"]'
    return tuple(
        line[len(opening) : -len(closing)]
        for raw_line in source.read_text().splitlines()
        if (line := raw_line.strip()).startswith(opening) and line.endswith(closing)
    )


def card_test_sources(root: Path) -> dict[str, Path]:
    metadata = json.loads(
        subprocess.check_output(
            ("cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"),
            cwd=root / "managym",
        )
    )
    return {
        target["name"]: Path(target["src_path"])
        for package in metadata["packages"]
        if Path(package["manifest_path"]) == root / CARD_ROOT / "Cargo.toml"
        for target in package["targets"]
        if target["kind"] == ["test"]
    }


def card_checks(
    root: Path, paths: list[Path], whole_binaries: set[str], *, shared_config: bool
) -> tuple[set[RustCheck], tuple[str, ...]]:
    cards = root / CARD_ROOT
    set_owners = {
        name: source.parents[1].name
        for source in cards.glob("sets/*/src/lib.rs")
        for name in mounted_modules(source, "../../../src/")
    }
    sources = card_test_sources(root) if (cards / "Cargo.toml").is_file() else {}
    behavior_tests = cards / "tests/cards"
    test_roots = {
        target: tuple(
            mount.stem
            for name in mounted_modules(source, "")
            if (mount := (source.parent / f"{name}.rs").resolve()).parent
            == behavior_tests
        )
        for target, source in sources.items()
    }
    targets_by_source: dict[Path, set[str]] = defaultdict(set)
    for target, source in sources.items():
        targets_by_source[source].add(target)
    mounts: dict[str, set[str]] = defaultdict(set)
    for target, declarations in test_roots.items():
        for name in declarations:
            mounts[name].add(target)

    # The registration guard assigns behavior files to set crates. Keep those
    # obligations when Cargo replaces or disables a target's default source.
    expected: dict[str, str] = {}
    for test in behavior_tests.glob("*.rs"):
        name = test.stem
        if name in {"definitions", "scryfall"}:
            expected[name] = "catalog"
        elif name == "observability":
            expected[name] = name
        elif owner := set_owners.get(name):
            expected[name] = owner

    whole = whole_binaries.copy()
    modules: dict[str, set[str]] = defaultdict(set)
    all_roots = shared_config
    affected_roots: set[str] = set()
    registration = shared_config
    notes = []
    for path in paths:
        parts = path.relative_to(CARD_ROOT).parts
        name = path.stem
        is_card_test = path.suffix == ".rs" and parts[:-1] == ("tests", "cards")
        is_set_source = (
            path.suffix == ".rs" and parts[:-1] == ("src",) and name in set_owners
        )
        active_targets = targets_by_source.get(root / path)
        is_test_root = path.suffix == ".rs" and parts[:-1] == ("tests",)
        is_set_registration = parts[:1] == ("sets",) and parts[2:] == ("src", "lib.rs")
        if path.name == "Cargo.toml":
            registration = True
            if parts[:1] == ("sets",) and len(parts) == 3:
                affected_roots.add(parts[1])
            else:
                all_roots = True
        elif is_card_test or is_set_source:
            targets = mounts.get(name, set())
            owner = expected.get(name)
            if owner is not None and owner not in targets:
                registration = True
                modules[owner].add(name)
            for target in targets:
                modules[target].add(name)
            if not targets and is_card_test:
                registration = True
                hint = f" (expected Cargo target {owner})" if owner else ""
                notes.append(f"No card test target mounts {path}{hint}")
            elif not targets and owner is None:
                whole.add("catalog")
        elif active_targets or is_test_root or is_set_registration:
            registration = True
            target = parts[1] if is_set_registration else name
            if active_targets:
                affected_roots.update(active_targets)
            elif target in test_roots or target in expected.values():
                affected_roots.add(target)
            elif is_set_registration:
                whole.add("catalog")
        elif parts[:1] == ("sets",) and len(parts) >= 3:
            target = parts[1]
            whole.add(target if target in test_roots else "catalog")
        else:
            registration |= parts == ("src", "lib.rs")
            whole.add("catalog")

    if all_roots:
        affected_roots.update(test_roots)
        affected_roots.update(expected.values())
    for name, target in expected.items():
        if target in affected_roots:
            modules[target].add(name)
    for target in affected_roots:
        modules[target].update(test_roots.get(target, ()))
        if target in test_roots or modules[target]:
            whole.add(target)

    filters = {target: f"binary(={target})" for target in whole}
    for target, names in modules.items():
        if names and target not in filters:
            filters[target] = f"test(/^({'|'.join(sorted(names))})::/)"
    if registration and "catalog" not in whole:
        guard = f"test(={CARD_REGISTRATION})"
        filters["catalog"] = (
            f"{filters['catalog']} | {guard}" if "catalog" in filters else guard
        )
    checks = {
        RustCheck(
            CARD_PACKAGE,
            ("--test", target),
            filterset,
            required_tests=(
                (CARD_REGISTRATION,) if target == "catalog" and registration else ()
            ),
            required_modules=tuple(sorted(modules.get(target, ()))),
        )
        for target, filterset in filters.items()
    }
    return checks, tuple(notes)


def build_plan(root: Path, changed: tuple[str, ...]) -> VerificationPlan:
    rust: set[RustCheck] = set()
    python: set[str] = set()
    cards: list[Path] = []
    card_binaries: set[str] = set()
    wider = []
    shared_card_config = False
    for path in changed:
        file = Path(path)
        if path.startswith("scratch/") or path == "docs/development.md":
            continue
        shared_card_config |= path in CARD_TEST_CONFIG
        if file.is_relative_to(CARD_ROOT):
            cards.append(file)
        elif path in {
            "managym/src/agent/vector_env.rs",
            "managym/src/agent/vector_env/slots.rs",
            "managym/src/python/vector_env_bindings.rs",
        }:
            rust.add(VECTOR)
            python.update((VECTOR_SNAPSHOTS, NATIVE_CAPACITIES))
        elif path == "managym/src/python/bindings.rs":
            python.update((VECTOR_SNAPSHOTS, "tests/env/test_game_snapshot.py"))
        elif path.startswith("managym/src/agent/observation_"):
            rust.add(engine_tests("test(~agent::observation_)"))
            card_binaries.add("observability")
            python.update(
                ("tests/env/test_named_observation_layout.py", NATIVE_CAPACITIES)
            )
        elif path == "manabot/env/observation.py":
            python.update(
                (
                    "tests/env/test_observation.py",
                    "tests/env/test_named_observation_layout.py",
                )
            )
        elif path == "manabot/policy/prepare.py":
            python.update(
                (
                    "tests/model/test_prepare_rows.py",
                    "tests/model/test_policy_input_rejection.py",
                )
            )
        elif path.startswith("managym/tests/rules/"):
            rust.add(rust_binary("rules_tests"))
        elif re.fullmatch(r"managym/tests/\w+\.rs", path) and (root / path).is_file():
            rust.add(rust_binary(file.stem))
        elif path == "scripts/verify_plan.py":
            python.add("tests/infra/test_verify_plan.py")
        elif (
            path.startswith("tests/")
            and re.fullmatch(r"test_.*\.py", file.name)
            and (root / path).is_file()
        ):
            python.add(path)
        else:
            # Lockfiles, shared types, deleted test roots and anything without
            # a focused mapping get cross-layer checks.
            wider.append(path)

    if wider:
        rust.update(BROAD_RUST)
        python.update(BROAD_PYTHON)
    notes = ()
    if cards or card_binaries or shared_card_config:
        checks, notes = card_checks(
            root, cards, card_binaries, shared_config=shared_card_config
        )
        rust.update(checks)
    return VerificationPlan(
        changed,
        tuple(wider),
        tuple(sorted(rust, key=RustCheck.command)),
        tuple(sorted(python)),
        notes,
    )


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(("git", *args), cwd=root)


def git_paths(result: bytes) -> set[str]:
    return {os.fsdecode(path) for path in result.split(b"\0") if path}


def untracked_paths(root: Path) -> set[str]:
    return git_paths(git(root, "ls-files", "-z", "--others", "--exclude-standard"))


def resolve_revision(root: Path, revision: str) -> str:
    return (
        git(root, "rev-parse", "--verify", "--end-of-options", revision + "^{commit}")
        .decode()
        .strip()
    )


def resolve_base(root: Path, base: str | None) -> str:
    if base is None:
        return git(root, "merge-base", "HEAD", "origin/main").decode().strip()
    return resolve_revision(root, base)


def changed_paths(root: Path, base: str) -> tuple[str, ...]:
    changed = git_paths(
        git(
            root,
            "diff",
            "--name-only",
            "-z",
            "--no-renames",
            base,
            "--",
        )
    )
    return tuple(sorted(changed | untracked_paths(root)))


def checkout_changes(root: Path, head: str) -> str:
    """Detect edits to Git-visible source during a run."""
    digest = hashlib.sha256(head.encode())
    digest.update(git(root, "diff", "--binary", "--no-ext-diff", "--no-textconv", head))
    files = []
    for name in sorted(untracked_paths(root)):
        path = root / name
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            value = os.readlink(path)
        elif stat.S_ISREG(mode):
            with path.open("rb") as source:
                value = hashlib.file_digest(source, "sha256").hexdigest()
        else:
            raise ValueError(f"Cannot read checkout path {name}")
        files.append((name, mode, value))
    digest.update(json.dumps(files).encode())
    return digest.hexdigest()


def build_extension(
    root: Path, command: tuple[str, ...], env: dict[str, str]
) -> tuple[str, ...]:
    package = Path("managym")
    extension = package / f"_managym{sysconfig.get_config_var('EXT_SUFFIX')}"
    # Stage the wheel and its extension on the checkout filesystem so the
    # final rename preserves any existing process's memory-mapped extension.
    with TemporaryDirectory(
        dir=root / ".cache", prefix="verify-plan-extension-"
    ) as tmp:
        command = (*command, "--out", tmp)
        print(shlex.join(command), flush=True)
        subprocess.run(command, cwd=root, env=env, check=True)
        wheels = list(Path(tmp).glob("*.whl"))
        if len(wheels) != 1:
            raise ValueError(
                "The dev build must produce one wheel for this interpreter."
            )
        staged = Path(tmp) / extension.name
        try:
            with (
                ZipFile(wheels[0]) as wheel,
                wheel.open(extension.as_posix()) as source,
            ):
                with staged.open("wb") as target:
                    copyfileobj(source, target)
        except (BadZipFile, KeyError) as error:
            raise ValueError(f"Cannot read {extension} from the dev wheel.") from error
        staged.replace(root / extension)
    return command


def python_outcomes(report: Path, paths: tuple[str, ...]) -> dict[str, PythonOutcome]:
    outcomes: dict[str, PythonOutcome] = dict.fromkeys(paths, "no-tests")
    passed = False
    for test in ElementTree.parse(report).iter("testcase"):
        if test.find("failure") is not None or test.find("error") is not None:
            continue
        # xUnit 1 records the path for collection skips and ordinary test cases.
        path = test.get("file", "")
        if test.find("skipped") is None:
            passed = True
            if path in outcomes:
                outcomes[path] = "passed"
        elif outcomes.get(path) == "no-tests":
            outcomes[path] = "skipped"
    if not passed:
        raise ValueError("Python selection produced no passing tests")
    return outcomes


def execute_plan(
    root: Path, plan: VerificationPlan, env: dict[str, str]
) -> ExecutedChecks:
    commands = []
    for check in plan.rust:
        if check.needs_inventory:
            inventory_command = check.command("list")
            print(f"(cd managym && {shlex.join(inventory_command)})", flush=True)
            inventory = json.loads(
                subprocess.check_output(
                    inventory_command, cwd=root / "managym", env=env
                )
            )
            selected = {
                name
                for suite in inventory["rust-suites"].values()
                if check.target[0] != "--test"
                or suite["binary-name"] == check.target[1]
                for name, test in suite.get("testcases", {}).items()
                if test["filter-match"]["status"] == "matches" and not test["ignored"]
            }
            if missing := sorted(set(check.required_tests) - selected):
                raise ValueError(
                    f"Missing exact Rust tests in {check.package}: {', '.join(missing)}"
                )
            selected_modules = {
                name.split("::", 1)[0] for name in selected if "::" in name
            }
            if missing := sorted(set(check.required_modules) - selected_modules):
                raise ValueError(
                    f"No runnable card tests in {check.package}/{check.target[1]}"
                    f" for {', '.join(missing)}"
                )
            commands.append(inventory_command)
        command = check.command()
        print(f"(cd managym && {shlex.join(command)})", flush=True)
        subprocess.run(command, cwd=root / "managym", env=env, check=True)
        commands.append(command)
    python_files: dict[str, PythonOutcome] = {}
    if extension_command := plan.extension_command():
        commands.append(build_extension(root, extension_command, env))
        with TemporaryDirectory(prefix="verify-plan-") as temp:
            report = Path(temp) / "pytest.xml"
            command = (*plan.python_command(), "--junitxml", str(report))
            print(shlex.join(command), flush=True)
            subprocess.run(command, cwd=root, env=env, check=True)
            python_files = python_outcomes(report, plan.python)
        commands.append(command)
    return ExecutedChecks(commands, python_files)


def run(root: Path, base: str | None) -> None:
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    receipt = cache / "verify-plan.json"
    with (cache / "verify-plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        receipt.unlink(missing_ok=True)
        head = resolve_revision(root, "HEAD")
        base_commit = resolve_base(root, base)
        initial_changes = checkout_changes(root, head)
        plan = build_plan(root, changed_paths(root, base_commit))
        for note in plan.notes:
            print(note, flush=True)
        if not (plan.rust or plan.python):
            print("No local checks selected.")
            return

        env = {**os.environ, "CARGO_BUILD_JOBS": "2"}
        env.pop("PYTEST_ADDOPTS", None)
        executed = execute_plan(root, plan, env)
        if (
            resolve_revision(root, "HEAD") != head
            or checkout_changes(root, head) != initial_changes
        ):
            raise ValueError(
                "Verification inputs changed during the run. Run it again."
            )

        elapsed = round(time.monotonic() - started, 3)
        result = {
            "base": base_commit,
            "head": head,
            "checkout_changes": initial_changes,
            "plan": asdict(plan),
            "commands": executed.commands,
            "python_files": executed.python_files,
            "result": "passed",
            "elapsed_seconds": elapsed,
        }
        pending = receipt.with_suffix(".tmp")
        try:
            pending.write_text(json.dumps(result, indent=2) + "\n")
            pending.replace(receipt)
        finally:
            pending.unlink(missing_ok=True)
        for path, outcome in executed.python_files.items():
            if outcome != "passed":
                print(f"Python file {path} ({outcome})")
        print(f"Verified in {elapsed:.3f}s (.cache/verify-plan.json)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "run"))
    parser.add_argument(
        "--base",
        help="Git revision to compare with (default: merge base with origin/main)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.action == "plan":
            plan = build_plan(root, changed_paths(root, resolve_base(root, args.base)))
            print(
                json.dumps(
                    {
                        "changed": plan.changed,
                        "wider": plan.wider,
                        "notes": plan.notes,
                        "cargo_build_jobs": 2,
                        "build_extension": plan.extension_command(),
                        "rust": [
                            {
                                "commands": (
                                    [check.command("list"), check.command()]
                                    if check.needs_inventory
                                    else [check.command()]
                                ),
                                "required_tests": check.required_tests,
                                "required_modules": check.required_modules,
                            }
                            for check in plan.rust
                        ],
                        "python": plan.python_command() if plan.python else None,
                    },
                    indent=2,
                )
            )
        else:
            run(root, args.base)
    except subprocess.CalledProcessError as error:
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
