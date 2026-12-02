"""Run the checkout's focused Rust and Python checks and retain a local pass."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass
import fcntl
import hashlib
from importlib.machinery import PathFinder
from importlib.metadata import Distribution, distributions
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
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
from zipfile import BadZipFile, ZipFile


@dataclass(frozen=True)
class RustCheck:
    package: str
    target: tuple[str, ...]
    filterset: str
    required_tests: tuple[str, ...] = ()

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
        return (sys.executable, "-m", "pytest", "-o", "addopts=", "-q", *self.python)


def rust_binary(name: str, package: str = "managym") -> RustCheck:
    return RustCheck(package, ("--test", name), f"binary(={name})")


def engine_tests(filterset: str, *, required_tests: tuple[str, ...] = ()) -> RustCheck:
    return RustCheck("managym-engine", ("--lib",), filterset, required_tests)


VECTOR_SLOT_TESTS = (
    "agent::vector_env::tests::slot_load_adapters_preserve_write_and_result_order",
    "agent::vector_env::tests::fresh_setups_commit_only_after_admission_and_persist_on_the_slot",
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


def mounted_modules(source: Path, prefix: str) -> dict[str, str]:
    # The catalog registration test requires these explicit path attributes.
    return dict(
        re.findall(
            rf'^\s*#\[path = "{re.escape(prefix)}(\w+)\.rs"\]\s*mod (\w+);',
            source.read_text(),
            flags=re.MULTILINE,
        )
    )


def card_checks(
    root: Path, paths: list[Path]
) -> tuple[set[RustCheck], tuple[str, ...]]:
    cards = root / CARD_ROOT
    set_owners = {
        name: source.parents[1].name
        for source in cards.glob("sets/*/src/lib.rs")
        for name in mounted_modules(source, "../../../src/")
    }
    mounts: dict[str, dict[str, str]] = defaultdict(dict)
    for target in (cards / "tests").glob("*.rs"):
        for name, module in mounted_modules(target, "cards/").items():
            mounts[name][target.stem] = module

    whole: set[str] = set()
    modules: dict[str, set[str]] = defaultdict(set)
    registration = False
    notes = []
    for path in paths:
        parts = path.relative_to(CARD_ROOT).parts
        name = path.stem
        is_card_test = path.suffix == ".rs" and parts[:-1] == ("tests", "cards")
        is_set_source = (
            path.suffix == ".rs" and parts[:-1] == ("src",) and name in set_owners
        )
        if is_card_test or is_set_source:
            if name in mounts:
                for target, module in mounts[name].items():
                    modules[target].add(module)
            elif is_card_test:
                registration = True
                owner = set_owners.get(name)
                expected = f" (expected tests/{owner}.rs)" if owner else ""
                notes.append(f"No card test target mounts {path}{expected}")
            else:
                whole.add("catalog")
        elif path.suffix == ".rs" and parts[:-1] == ("tests",):
            registration = True
            if (root / path).is_file():
                whole.add(name)
        elif parts[:1] == ("sets",) and len(parts) >= 3:
            target = parts[1]
            registration |= parts[2:] == ("src", "lib.rs")
            whole.add(
                target if (cards / "tests" / f"{target}.rs").is_file() else "catalog"
            )
        else:
            registration |= parts == ("src", "lib.rs")
            whole.add("catalog")

    filters = {target: [f"binary(={target})"] for target in whole}
    for target, names in modules.items():
        if target not in whole:
            filters[target] = [f"test(/^({'|'.join(sorted(names))})::/)"]
    if registration and "catalog" not in whole:
        filters.setdefault("catalog", []).append(f"test(={CARD_REGISTRATION})")
    checks = {
        RustCheck(
            CARD_PACKAGE,
            ("--test", target),
            " | ".join(parts),
            (CARD_REGISTRATION,) if target == "catalog" and registration else (),
        )
        for target, parts in filters.items()
    }
    return checks, tuple(notes)


def build_plan(root: Path, changed: tuple[str, ...]) -> VerificationPlan:
    rust: set[RustCheck] = set()
    python: set[str] = set()
    cards: list[Path] = []
    wider = []
    for path in changed:
        file = Path(path)
        if path.startswith("scratch/") or path == "docs/development.md":
            continue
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
            rust.add(rust_binary("observability", CARD_PACKAGE))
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
    if cards:
        checks, notes = card_checks(root, cards)
        rust.update(
            check
            for check in checks
            if rust_binary(check.target[1], CARD_PACKAGE) not in rust
        )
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


def changed_paths(root: Path, base: str | None) -> tuple[str, ...]:
    if base is None:
        base = git(root, "merge-base", "HEAD", "origin/main").decode().strip()
    revision = git(root, "rev-parse", "--verify", "--end-of-options", base + "^{tree}")
    changed = git_paths(
        git(
            root,
            "diff",
            "--name-only",
            "-z",
            "--no-renames",
            revision.decode().strip(),
            "--",
        )
    )
    untracked = git_paths(git(root, "ls-files", "-z", "--others", "--exclude-standard"))
    return tuple(sorted(changed | untracked))


def file_digest(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def json_digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def tree_digest(root: Path) -> str:
    """Digest actual checkout bytes, including new files and executable modes."""
    paths = git_paths(
        git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    )
    files = []
    for name in sorted(paths):
        path = root / name
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(mode):
            value = os.readlink(path)
        elif stat.S_ISREG(mode):
            value = file_digest(path)
        else:
            raise ValueError(f"Cannot fingerprint checkout path {name}")
        files.append((name, mode, value))
    return json_digest(files)


def native_extension(root: Path) -> dict[str, str] | None:
    # pytest runs with the checkout on its import path. Locate the extension
    # without importing managym or initializing native code in the runner.
    package = PathFinder.find_spec("managym", [str(root), *sys.path])
    if package is not None and package.submodule_search_locations is not None:
        extension = PathFinder.find_spec(
            "managym._managym", package.submodule_search_locations
        )
        if extension is not None and extension.origin is not None:
            path = Path(extension.origin).resolve()
            return {"path": str(path), "sha256": file_digest(path)}
    return None


def rust_toolchain(root: Path, env: dict[str, str]) -> dict[str, object]:
    compiler = env.get("RUSTC") or env.get("CARGO_BUILD_RUSTC") or "rustc"
    cwd = root / "managym"
    versions = [
        subprocess.check_output(command, cwd=cwd, env=env, text=True).strip()
        for command in (
            ("cargo", "-vV"),
            (compiler, "-vV"),
            ("cargo", "nextest", "--version"),
        )
    ]
    cargo_home = Path(env.get("CARGO_HOME", str(Path.home() / ".cargo")))
    config_dirs = {cargo_home, *(path / ".cargo" for path in (cwd, *cwd.parents))}
    configs = {
        str(config): file_digest(config)
        for directory in sorted(config_dirs)
        for name in ("config", "config.toml")
        if (config := directory / name).is_file()
    }
    return {
        "versions": versions,
        "config_sha256": configs,
        "features": "default",
        "cargo_profile": "test",
        "nextest_profile": "ci",
    }


def editable_source(distribution: Distribution) -> Path | None:
    direct_url = distribution.read_text("direct_url.json")
    if direct_url is None:
        return None
    try:
        origin = json.loads(direct_url)
        if not origin.get("dir_info", {}).get("editable"):
            return None
        url = urlsplit(origin["url"])
    except (AttributeError, KeyError, TypeError, ValueError):
        raise ValueError("Unreadable editable install metadata") from None
    if (
        url.scheme != "file"
        or url.netloc not in {"", "localhost"}
        or not url.path.startswith("/")
    ):
        raise ValueError("Editable install does not name a local source path")
    return Path(unquote(url.path))


def outside_python_sources(
    root: Path, env: dict[str, str], packages: list[Distribution]
) -> bool:
    sources = {root / path for path in env.get("PYTHONPATH", "").split(os.pathsep)}
    try:
        sources.update(
            source for package in packages if (source := editable_source(package))
        )
    except ValueError:
        return True
    # The checkout is already on pytest's import path. Check additional roots
    # against the same Git exclusions used by tree_digest. Collapsed ignored
    # directories also cover any source root nested beneath them.
    extra = {source.resolve() for source in sources} - {root}
    if not extra:
        return False
    if any(not source.is_relative_to(root) for source in extra):
        return True
    ignored = git_paths(
        git(
            root,
            "ls-files",
            "-z",
            "--others",
            "--ignored",
            "--exclude-standard",
            "--directory",
        )
    )
    for name in ignored:
        path = root / name
        for source in extra:
            if source.is_relative_to(path):
                return True
            # Bytecode cached under an ordinary source root follows the source.
            if (
                path.is_relative_to(source)
                and "__pycache__" not in path.relative_to(source).parts
            ):
                return True
    return False


def receipt_inputs(
    root: Path, plan: VerificationPlan, env: dict[str, str]
) -> dict[str, object]:
    # Keep environment values out of receipts. Strip shell and harness
    # bookkeeping that changes even when two passes use the same runtime.
    runtime_env = {
        name: value
        for name, value in env.items()
        if name
        not in {
            "_",
            "OLDPWD",
            "PWD",
            "SHLVL",
            "OSC7577_TOKEN",
            "UV_RUN_RECURSION_DEPTH",
        }
        and not name.startswith(("CODEX_", "LF_", "LOOPFLOW_", "REX_"))
    }
    checkout = root.resolve()
    packages = list(distributions()) if plan.python else []
    outside_python = bool(plan.python) and outside_python_sources(
        checkout, env, packages
    )
    return {
        "worktree": str(checkout),
        "git_directory": os.fsdecode(
            git(root, "rev-parse", "--absolute-git-dir").rstrip(b"\n")
        ),
        "head": git(root, "rev-parse", "HEAD").decode().strip(),
        "tree_sha256": tree_digest(root),
        "plan": asdict(plan),
        "environment_sha256": json_digest(runtime_env),
        "interpreter": {
            "executable": sys.executable,
            "sha256": file_digest(Path(sys.executable)),
            "version": sys.version,
            "prefix": sys.prefix,
        },
        "packages": sorted((dist.name, dist.version) for dist in packages),
        "outside_python": outside_python,
        "extension": native_extension(root) if plan.python else None,
        "rust": rust_toolchain(root, env) if plan.rust else None,
    }


def build_extension(root: Path, command: tuple[str, ...], env: dict[str, str]) -> None:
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


def execute_plan(root: Path, plan: VerificationPlan, env: dict[str, str]) -> None:
    for check in plan.rust:
        if check.required_tests:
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
                for name, test in suite.get("testcases", {}).items()
                if test["filter-match"]["status"] == "matches"
            }
            if missing := sorted(set(check.required_tests) - selected):
                raise ValueError(
                    f"Missing exact Rust tests in {check.package}: {', '.join(missing)}"
                )
        command = check.command()
        print(f"(cd managym && {shlex.join(command)})", flush=True)
        subprocess.run(command, cwd=root / "managym", env=env, check=True)
    if plan.python:
        command = plan.python_command()
        print(shlex.join(command), flush=True)
        with TemporaryDirectory(prefix="verify-plan-") as temp:
            report = Path(temp) / "pytest.xml"
            subprocess.run(
                (*command, "--junitxml", str(report)), cwd=root, env=env, check=True
            )
            tests = ElementTree.parse(report).iter("testcase")
            if not any(
                all(test.find(tag) is None for tag in ("failure", "error", "skipped"))
                for test in tests
            ):
                raise ValueError("Python selection produced no passing tests")


def previous_key(receipt: Path) -> object:
    try:
        data = json.loads(receipt.read_text())
    except (FileNotFoundError, ValueError):
        return None
    return data.get("key") if isinstance(data, dict) else None


def run(root: Path, base: str | None) -> None:
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    receipt = cache / "verify-plan.json"
    with (cache / "verify-plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        prior_key = previous_key(receipt)
        receipt.unlink(missing_ok=True)
        plan = build_plan(root, changed_paths(root, base))
        for note in plan.notes:
            print(note, flush=True)
        if not (plan.rust or plan.python):
            print("No local checks selected.")
            return

        env = {**os.environ, "CARGO_BUILD_JOBS": "2"}
        env.pop("PYTEST_ADDOPTS", None)
        extension_command = plan.extension_command()
        if extension_command:
            tree_before_build = tree_digest(root)
            build_extension(root, extension_command, env)
        inputs = receipt_inputs(root, plan, env)
        if extension_command:
            if inputs["tree_sha256"] != tree_before_build:
                raise ValueError(
                    "Verification inputs changed during the extension build. Run it again."
                )
            if inputs["extension"] is None:
                raise ValueError(
                    "The dev build produced no importable managym extension."
                )
        key = json_digest(inputs)
        reused = prior_key == key and not inputs["outside_python"]
        if prior_key == key and not reused:
            print(
                "Running checks again because Python can import sources outside the Git inventory.",
                flush=True,
            )
        if not reused:
            execute_plan(root, plan, env)
            current = build_plan(root, changed_paths(root, base))
            if json_digest(receipt_inputs(root, current, env)) != key:
                raise ValueError(
                    "Verification inputs changed during the run. Run it again."
                )

        elapsed = round(time.monotonic() - started, 3)
        result = {
            "key": key,
            "inputs": inputs,
            "elapsed_seconds": elapsed,
            "reused": reused,
        }
        pending = receipt.with_suffix(".tmp")
        try:
            pending.write_text(json.dumps(result, indent=2) + "\n")
            pending.replace(receipt)
        finally:
            pending.unlink(missing_ok=True)
        status = "Reused pass" if reused else "Verified"
        print(f"{status} in {elapsed:.3f}s (.cache/verify-plan.json)")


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
            plan = build_plan(root, changed_paths(root, args.base))
            print(
                json.dumps(
                    {
                        "changed": plan.changed,
                        "wider": plan.wider,
                        "notes": plan.notes,
                        "cargo_build_jobs": 2,
                        "build_extension": plan.extension_command(),
                        "rust": [
                            check.command(action)
                            for check in plan.rust
                            for action in (
                                ("list", "run") if check.required_tests else ("run",)
                            )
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
