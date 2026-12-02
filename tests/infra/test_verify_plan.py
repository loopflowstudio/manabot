from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from scripts import verify_plan


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    verify_plan.git(tmp_path, "init")
    (tmp_path / ".gitignore").write_text(".cache/\n__pycache__/\n*.so\n")
    (tmp_path / "managym").mkdir()
    (tmp_path / "managym/__init__.py").touch()
    (tmp_path / "tracked.txt").write_text("committed\n")
    verify_plan.git(tmp_path, "add", ".")
    commit(tmp_path)
    verify_plan.git(tmp_path, "update-ref", "refs/remotes/origin/main", "HEAD")
    return tmp_path


def commit(root: Path) -> None:
    verify_plan.git(
        root,
        "-c",
        "core.hooksPath=/dev/null",
        "-c",
        "user.name=Fixture",
        "-c",
        "user.email=fixture@example.invalid",
        "commit",
        "-m",
        "Verification fixture",
    )


@pytest.fixture
def extension(checkout: Path) -> Path:
    path = checkout / "managym" / f"_managym{EXTENSION_SUFFIXES[0]}"
    path.write_bytes(b"prebuilt")
    return path


@pytest.fixture
def current_extension(extension: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def build(
        root: Path, command: tuple[str, ...], env: dict[str, str]
    ) -> tuple[str, ...]:
        assert extension.is_file()
        return command

    monkeypatch.setattr(verify_plan, "build_extension", build)


def test_slot_admission_selects_rust_slot_and_python_snapshot_checks(
    tmp_path: Path,
) -> None:
    plan = verify_plan.build_plan(
        tmp_path, ("managym/src/python/vector_env_bindings.rs",)
    )

    (slots,) = plan.rust
    assert slots.package == "managym-engine"
    assert slots.target == ("--lib",)
    assert slots.required_tests == verify_plan.VECTOR_SLOT_TESTS
    assert verify_plan.VECTOR_SNAPSHOTS in plan.python
    assert plan.extension_command() is not None
    assert plan.wider == ()


@pytest.mark.parametrize(
    "path",
    (
        "managym/Cargo.lock",
        "uv.lock",
        "managym/state/src/player.rs",
        "unmapped.rs",
        "tests/env/test_removed.py",
    ),
)
def test_shared_or_unmapped_changes_widen_the_plan(tmp_path: Path, path: str) -> None:
    plan = verify_plan.build_plan(tmp_path, (path,))

    assert plan.wider == (path,)
    assert any(check.filterset == "binary(=rules_tests)" for check in plan.rust)
    assert any(check.filterset == "binary(=conformance_tests)" for check in plan.rust)
    assert "tests/env/test_observation.py" in plan.python


@pytest.mark.parametrize(
    ("path", "builds_extension"),
    (
        ("managym/Cargo.lock", True),
        ("managym/state/Cargo.toml", True),
        ("managym/pyproject.toml", True),
        ("pyproject.toml", True),
        ("managym/state/src/player.rs", True),
        ("managym/tests/rules/payment.rs", False),
        ("manabot/env/observation.py", True),
    ),
)
def test_extension_build_follows_python_selection(
    tmp_path: Path, path: str, builds_extension: bool
) -> None:
    plan = verify_plan.build_plan(tmp_path, (path,))
    assert (plan.extension_command() is not None) == builds_extension


CARD_SOURCE = "managym/cards/src/lea.rs"
CARD_TEST = "managym/cards/tests/cards/lea.rs"
CARD_TARGET = "managym/cards/tests/h_l.rs"
SET_REGISTRATION = "managym/cards/sets/h_l/src/lib.rs"
CARD_MANIFEST = "managym/cards/Cargo.toml"
NEXTEST_CONFIG = "managym/.config/nextest.toml"
CATALOG_GUARD = verify_plan.RustCheck(
    "managym-cards",
    ("--test", "catalog"),
    f"test(={verify_plan.CARD_REGISTRATION})",
    (verify_plan.CARD_REGISTRATION,),
)


@pytest.fixture
def card_checkout(checkout: Path) -> Path:
    (checkout / "managym/Cargo.toml").write_text('[workspace]\nmembers = ["cards"]\n')
    manifest = checkout / CARD_MANIFEST
    manifest.parent.mkdir()
    manifest.write_text('[package]\nname = "managym-cards"\nversion = "0.1.0"\n')
    library = manifest.parent / "src/lib.rs"
    library.parent.mkdir()
    library.touch()
    verify_plan.git(checkout, "add", ".")
    commit(checkout)
    return checkout


@pytest.mark.parametrize(
    ("paths", "modules"),
    (
        ((CARD_SOURCE,), ("lea",)),
        ((CARD_TEST,), ("lea",)),
        ((CARD_SOURCE, CARD_TEST), ("lea",)),
        ((CARD_SOURCE, "managym/cards/src/ice.rs"), ("ice", "lea")),
    ),
)
def test_card_edits_run_the_mounted_target(
    paths: tuple[str, ...], modules: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1], paths
    )

    assert plan.rust == (
        verify_plan.RustCheck(
            "managym-cards",
            ("--test", "h_l"),
            f"test(/^({'|'.join(modules)})::/)",
            required_modules=modules,
        ),
    )
    assert plan.wider == plan.notes == plan.python == ()
    assert plan.extension_command() is None


@pytest.mark.parametrize(
    "paths",
    (
        (CARD_TARGET,),
        (CARD_SOURCE, CARD_TEST, CARD_TARGET),
        (SET_REGISTRATION,),
        ("managym/cards/sets/h_l/Cargo.toml",),
    ),
)
def test_card_mount_owners_run_their_binary_and_registration_guard(
    paths: tuple[str, ...],
) -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1], paths
    )

    guard, target = plan.rust
    assert guard == CATALOG_GUARD
    assert target.target == ("--test", "h_l")
    assert target.filterset == "binary(=h_l)"
    assert {"ice", "lea"} <= set(target.required_modules)
    assert plan.wider == plan.notes == plan.python == ()


@pytest.mark.parametrize("path", (CARD_MANIFEST, "managym/Cargo.toml", NEXTEST_CONFIG))
def test_shared_card_configuration_requires_all_active_roots(path: str) -> None:
    root = Path(verify_plan.__file__).resolve().parents[1]
    plan = verify_plan.build_plan(root, (path,))
    checks = {
        check.target[1]: check
        for check in plan.rust
        if check.package == "managym-cards"
    }
    assert set(checks) == verify_plan.card_test_sources(root).keys()
    assert checks["catalog"].required_tests == (verify_plan.CARD_REGISTRATION,)
    assert {"lea", "ice"} <= set(checks["h_l"].required_modules)
    assert checks["tla"].required_modules == ("tla",)
    assert checks["observability"].required_modules == ("observability",)


def test_plan_preview_shows_commands_and_rust_requirements(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkout = card_checkout
    target = checkout / CARD_TARGET
    target.parent.mkdir(parents=True)
    target.write_text('#[path = "cards/lea.rs"]\nmod lea;\n')
    rules = checkout / "managym/tests/rules_tests.rs"
    rules.parent.mkdir(parents=True)
    rules.touch()
    monkeypatch.setattr(
        verify_plan, "__file__", str(checkout / "scripts/verify_plan.py")
    )
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "plan", "--base", "HEAD"])

    assert verify_plan.main() == 0
    preview = json.loads(capsys.readouterr().out)
    rules_check, guard, card = verify_plan.build_plan(
        checkout, (CARD_TARGET, str(rules.relative_to(checkout)))
    ).rust
    assert preview["rust"] == [
        {
            "commands": [list(rules_check.command())],
            "required_tests": [],
            "required_modules": [],
        },
        {
            "commands": [list(guard.command("list")), list(guard.command())],
            "required_tests": [verify_plan.CARD_REGISTRATION],
            "required_modules": [],
        },
        {
            "commands": [list(card.command("list")), list(card.command())],
            "required_tests": [],
            "required_modules": ["lea"],
        },
    ]


def test_removing_a_card_mount_checks_registration_without_editing_the_module(
    card_checkout: Path,
) -> None:
    checkout = card_checkout
    test_module = checkout / CARD_TEST
    test_module.parent.mkdir(parents=True)
    test_module.write_text("#[test]\nfn lea_test() {}\n")
    target = checkout / CARD_TARGET
    remaining = '#[path = "cards/ice.rs"]\nmod ice;\n'
    target.write_text(remaining + '#[path = "cards/lea.rs"]\nmod lea;\n')
    verify_plan.git(checkout, "add", CARD_TEST, CARD_TARGET)
    commit(checkout)

    target.write_text(remaining)
    changed = verify_plan.changed_paths(checkout, "HEAD")
    assert changed == (CARD_TARGET,)
    assert verify_plan.build_plan(checkout, changed).rust == (
        CATALOG_GUARD,
        verify_plan.RustCheck(
            "managym-cards",
            ("--test", "h_l"),
            "binary(=h_l)",
            required_modules=("ice",),
        ),
    )


def test_removing_a_card_test_root_still_checks_registration(tmp_path: Path) -> None:
    assert verify_plan.build_plan(tmp_path, (CARD_TARGET,)).rust == (CATALOG_GUARD,)


def test_whole_catalog_requires_the_registration_guard_when_a_mount_changes() -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1],
        (CARD_TARGET, "managym/cards/src/lib.rs"),
    )
    catalog, target = plan.rust
    assert catalog == verify_plan.RustCheck(
        "managym-cards",
        ("--test", "catalog"),
        "binary(=catalog)",
        (verify_plan.CARD_REGISTRATION,),
    )
    assert "lea" in target.required_modules


def test_focused_catalog_filter_includes_the_registration_guard() -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1],
        (CARD_TARGET, "managym/cards/tests/cards/scryfall.rs"),
    )
    catalog, _ = plan.rust
    assert catalog.filterset == f"test(/^(scryfall)::/) | {CATALOG_GUARD.filterset}"
    assert catalog.required_tests == CATALOG_GUARD.required_tests
    assert catalog.required_modules == ("scryfall",)


def test_whole_observability_binary_keeps_card_module_requirement() -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1],
        (
            "managym/src/agent/observation_rows.rs",
            "managym/cards/tests/cards/observability.rs",
        ),
    )
    (observability,) = (
        check for check in plan.rust if check.package == "managym-cards"
    )
    assert observability.filterset == "binary(=observability)"
    assert observability.required_modules == ("observability",)


def test_unmounted_card_test_selects_registration(tmp_path: Path) -> None:
    path = "managym/cards/tests/cards/new_set.rs"
    test = tmp_path / path
    test.parent.mkdir(parents=True)
    test.touch()
    plan = verify_plan.build_plan(tmp_path, (path,))

    assert plan.rust == (CATALOG_GUARD,)
    assert plan.notes == (f"No card test target mounts {path}",)
    assert plan.wider == plan.python == ()


def test_state_and_card_edits_include_card_and_shared_checks() -> None:
    state = "managym/state/src/player.rs"
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1], (CARD_SOURCE, state)
    )

    assert plan.wider == (state,)
    assert {check.target for check in plan.rust} >= {
        ("--test", "h_l"),
        ("--test", "rules_tests"),
        ("--test", "conformance_tests"),
    }
    assert plan.extension_command() is not None


def test_card_printings_data_selects_catalog_without_a_python_build(
    tmp_path: Path,
) -> None:
    plan = verify_plan.build_plan(tmp_path, ("managym/cards/src/reprints.tsv",))
    assert plan.rust == (verify_plan.rust_binary("catalog", "managym-cards"),)
    assert plan.extension_command() is None


@pytest.mark.parametrize("rust_passes", (False, True))
def test_mixed_plan_checks_rust_before_building_the_extension(
    checkout: Path, monkeypatch: pytest.MonkeyPatch, rust_passes: bool
) -> None:
    path = "content/semantic/current/setups.json"
    data = checkout / path
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text("original contents\n")
    verify_plan.git(checkout, "add", path)
    commit(checkout)
    data.write_text("edited contents\n")
    assert verify_plan.changed_paths(checkout, "HEAD") == (path,)

    commands: list[tuple[str, ...]] = []
    plan = verify_plan.build_plan(checkout, (path,))
    rust_commands = [
        command
        for check in plan.rust
        for command in (
            (check.command("list"), check.command())
            if check.needs_inventory
            else (check.command(),)
        )
    ]

    def list_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str] | None = None
    ) -> bytes:
        if command[0] == "git":
            return subprocess.check_output(command, cwd=cwd)
        commands.append(command)
        return json.dumps(
            {
                "rust-suites": {
                    "engine": {
                        "testcases": {
                            name: {
                                "ignored": False,
                                "filter-match": {"status": "matches"},
                            }
                            for name in verify_plan.VECTOR_SLOT_TESTS
                        }
                    }
                }
            }
        ).encode()

    def run_check(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        commands.append(command)
        if not rust_passes:
            raise subprocess.CalledProcessError(101, command)
        if command[1:3] == ("-m", "pytest"):
            Path(command[-1]).write_text(
                '<testsuite><testcase file="tests/env/test_observation.py"/></testsuite>'
            )

    monkeypatch.setattr(
        verify_plan,
        "subprocess",
        SimpleNamespace(check_output=list_tests, run=run_check),
    )
    receipt = checkout / ".cache/verify-plan.json"
    if not rust_passes:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            verify_plan.run(checkout, "HEAD")
        assert failure.value.returncode == 101
        assert commands == rust_commands[:1]
        assert not receipt.exists()
        return

    def build(
        root: Path, command: tuple[str, ...], env: dict[str, str]
    ) -> tuple[str, ...]:
        commands.append(command)
        return command

    monkeypatch.setattr(verify_plan, "build_extension", build)
    verify_plan.run(checkout, "HEAD")
    assert commands[:-1] == [*rust_commands, plan.extension_command()]
    assert commands[-1][:-2] == plan.python_command()
    assert json.loads(receipt.read_text())["commands"] == [
        list(cmd) for cmd in commands
    ]


@pytest.mark.parametrize(
    "paths",
    (
        ("managym/src/agent/vector_env.rs",),
        ("managym/src/agent/vector_env/slots.rs",),
        (
            "managym/src/agent/vector_env.rs",
            "managym/src/agent/vector_env/slots.rs",
            "managym/state/src/player.rs",
        ),
    ),
)
@pytest.mark.parametrize("missing_slot", (False, True))
def test_required_rust_tests_are_checked_in_the_selected_inventory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    paths: tuple[str, ...],
    missing_slot: bool,
) -> None:
    (slots,) = (
        check
        for check in verify_plan.build_plan(tmp_path, paths).rust
        if check.package == "managym-engine" and check.target == ("--lib",)
    )
    plan = verify_plan.VerificationPlan(paths, (), (slots,), ())
    selected = list(verify_plan.VECTOR_SLOT_TESTS)
    missing = selected.pop() if missing_slot else None
    selected.append("agent::vector_env::tests::another_vector_test")
    commands: list[tuple[str, ...]] = []

    def list_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str]
    ) -> bytes:
        commands.append(command)
        return json.dumps(
            {
                "rust-suites": {
                    "managym-engine": {
                        "testcases": {
                            name: {
                                "ignored": False,
                                "filter-match": {"status": "matches"},
                            }
                            for name in selected
                        }
                    }
                }
            }
        ).encode()

    def run_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        commands.append(command)

    monkeypatch.setattr(subprocess, "check_output", list_tests)
    monkeypatch.setattr(subprocess, "run", run_tests)
    if missing_slot:
        with pytest.raises(ValueError, match=f"Missing exact Rust tests.*{missing}"):
            verify_plan.execute_plan(tmp_path, plan, {})
        assert commands == [slots.command("list")]
    else:
        verify_plan.execute_plan(tmp_path, plan, {})
        assert commands == [slots.command("list"), slots.command()]


@pytest.mark.parametrize(
    "edit",
    (
        "shared_filter",
        "cfg_before_path",
        "cfg_after_path",
        "comment_before_cfg",
        "registration_only",
        "manifest_remap",
    ),
)
def test_each_affected_card_module_must_have_a_runnable_test(
    card_checkout: Path, monkeypatch: pytest.MonkeyPatch, edit: str
) -> None:
    checkout = card_checkout
    whole_binary = edit != "shared_filter"
    target = checkout / CARD_TARGET
    alternate = checkout / "managym/cards/alternate.rs"
    lea = checkout / CARD_TEST
    ice = lea.with_name("ice.rs")
    lea.parent.mkdir(parents=True)
    mounts = '#[path = "cards/ice.rs"]\nmod ice;\n#[path = "cards/lea.rs"]\nmod lea;\n'
    gated_mounts = mounts.replace("mod lea;", "#[cfg(any())]\nmod lea;")
    registration = checkout / SET_REGISTRATION
    if edit == "registration_only":
        target.write_text(gated_mounts)
        registration.parent.mkdir(parents=True)
        registration.write_text('#[path = "../../../src/lea.rs"]\nmod lea;\n')
    else:
        target.write_text(mounts)
    if edit == "manifest_remap":
        registration.parent.mkdir(parents=True)
        registration.write_text('#[path = "../../../src/lea.rs"]\nmod lea;\n')
        alternate.write_text('#[path = "tests/cards/ice.rs"]\nmod ice;\n')
    lea.write_text("#[test]\nfn card_test() {}\n")
    ice.write_text(lea.read_text())
    verify_plan.git(checkout, "add", ".")
    commit(checkout)
    receipt = checkout / ".cache/verify-plan.json"
    receipt.parent.mkdir()
    receipt.write_text('{"result": "passed"}')
    if edit == "cfg_before_path":
        target.write_text(
            mounts.replace(
                '#[path = "cards/lea.rs"]', '#[cfg(any())]\n#[path = "cards/lea.rs"]'
            )
        )
    elif edit == "comment_before_cfg":
        mounts = mounts.replace("mod lea;", "// LEA behavior tests\nmod lea;")
        target.write_text(mounts.replace("mod lea;", "#[cfg(any())]\nmod lea;"))
    elif edit == "cfg_after_path":
        target.write_text(gated_mounts)
    elif edit == "registration_only":
        registration.write_text(registration.read_text() + "// edit\n")
    elif edit == "manifest_remap":
        manifest = checkout / CARD_MANIFEST
        manifest.write_text(
            manifest.read_text() + '\n[[test]]\nname = "h_l"\npath = "alternate.rs"\n'
        )
    else:
        ice.write_text(ice.read_text() + "// edit\n")
        lea.write_text("#[ignore]\n" + lea.read_text())

    def suite(binary: str, tests: dict[str, bool]) -> dict[str, object]:
        return {
            "binary-name": binary,
            "testcases": {
                name: {
                    "ignored": ignored,
                    "filter-match": {"status": "mismatch" if ignored else "matches"},
                }
                for name, ignored in tests.items()
            },
        }

    commands: list[tuple[str, ...]] = []

    def list_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str] | None = None
    ) -> bytes:
        if command[0] == "git" or command[:2] == ("cargo", "metadata"):
            return subprocess.check_output(command, cwd=cwd)
        commands.append(command)
        if command == CATALOG_GUARD.command("list"):
            suites = {
                "catalog": suite("catalog", {verify_plan.CARD_REGISTRATION: False})
            }
        else:
            tests = {"ice::card_test": False}
            source = alternate if edit == "manifest_remap" else target
            if (
                'lea.rs"' in source.read_text()
                and "#[cfg(any())]" not in source.read_text()
            ):
                tests["lea::card_test"] = "#[ignore]" in lea.read_text()
            suites = {
                "h_l": suite("h_l", tests),
                "another_binary": suite("another_binary", {"lea::card_test": False}),
            }
        return json.dumps({"rust-suites": suites}).encode()

    def run_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        commands.append(command)

    changed = verify_plan.changed_paths(checkout, "HEAD")
    if edit == "registration_only":
        assert changed == (SET_REGISTRATION,)
    if edit == "manifest_remap":
        assert changed == (CARD_MANIFEST,)
        assert verify_plan.card_test_sources(checkout)["h_l"] == alternate
        guard, directed = verify_plan.build_plan(checkout, (CARD_SOURCE,)).rust
        assert guard == CATALOG_GUARD
        assert directed.target == ("--test", "h_l")
        assert directed.required_modules == ("lea",)
    (card_check,) = (
        check
        for check in verify_plan.build_plan(checkout, changed).rust
        if check.target == ("--test", "h_l")
    )
    guard_commands = (
        [CATALOG_GUARD.command("list"), CATALOG_GUARD.command()] if whole_binary else []
    )
    monkeypatch.setattr(
        verify_plan,
        "subprocess",
        SimpleNamespace(check_output=list_tests, run=run_tests),
    )
    with pytest.raises(
        ValueError, match="No runnable card tests in managym-cards/h_l for lea"
    ):
        verify_plan.run(checkout, "HEAD")
    assert commands == [*guard_commands, card_check.command("list")]
    assert not receipt.exists()

    if edit == "manifest_remap":
        alternate.write_text(mounts.replace('"cards/', '"tests/cards/'))
    elif whole_binary:
        target.write_text(mounts + "// edit\n")
    else:
        lea.write_text(lea.read_text().removeprefix("#[ignore]\n") + "// edit\n")
    commands.clear()
    verify_plan.run(checkout, "HEAD")
    assert commands == [
        *guard_commands,
        card_check.command("list"),
        card_check.command(),
    ]
    assert json.loads(receipt.read_text())["result"] == "passed"


def test_python_only_diff_must_build_committed_native_source_before_pytest(
    checkout: Path, extension: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindings = checkout / "managym/src/python/bindings.rs"
    bindings.parent.mkdir(parents=True)
    bindings.write_text('compile_error!("broken binding");\n')
    test_dir = checkout / "tests/env"
    test_dir.mkdir(parents=True)
    test = test_dir / "test_game_snapshot.py"
    test.write_text(
        "from pathlib import Path\n\n"
        "def test_snapshot() -> None:\n"
        "    Path('.cache/pytest-ran').touch()\n"
        f"    assert Path({str(extension)!r}).read_bytes() == b'rebuilt'\n"
    )
    verify_plan.git(checkout, "add", ".")
    commit(checkout)
    test.write_text(test.read_text() + "\n# Python-only edit\n")
    assert verify_plan.changed_paths(checkout, "HEAD") == (
        "tests/env/test_game_snapshot.py",
    )

    binaries = checkout / ".cache/bin"
    binaries.mkdir(parents=True)
    with ZipFile(checkout / ".cache/managym.whl", "w") as wheel:
        wheel.writestr(f"managym/{extension.name}", b"rebuilt")
    uv = binaries / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        '[ "$1 $2 $3 $4" = "run --no-sync maturin build" ] || exit 99\n'
        'case "$(cat managym/src/python/bindings.rs)" in\n'
        "  compile_error!*) exit 101 ;;\n"
        "esac\n"
        "for output_dir do :; done\n"
        'cp .cache/managym.whl "$output_dir/"\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    receipt = checkout / ".cache/verify-plan.json"
    receipt.write_text('{"result": "passed"}')
    pytest_ran = checkout / ".cache/pytest-ran"

    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 101
    assert not pytest_ran.exists()
    assert not receipt.exists()
    assert extension.read_bytes() == b"prebuilt"

    bindings.write_text("// fixed binding\n")
    verify_plan.git(checkout, "add", str(bindings))
    commit(checkout)
    assert verify_plan.changed_paths(checkout, "HEAD") == (
        "tests/env/test_game_snapshot.py",
    )
    with extension.open("rb") as prebuilt:
        verify_plan.run(checkout, "HEAD")
        assert prebuilt.read() == b"prebuilt"
    assert pytest_ran.exists()
    result = json.loads(receipt.read_text())
    assert result["result"] == "passed"
    assert result["plan"]["python"] == ["tests/env/test_game_snapshot.py"]
    build, pytest_command = result["commands"]
    assert build[2:5] == ["--no-sync", "maturin", "build"]
    assert pytest_command[1:3] == ["-m", "pytest"]
    assert result["elapsed_seconds"] >= 0


def test_diff_includes_commits_index_worktree_and_untracked_files(
    checkout: Path,
) -> None:
    (checkout / "committed.txt").write_text("next commit")
    verify_plan.git(checkout, "add", "committed.txt")
    commit(checkout)
    (checkout / "staged.txt").touch()
    verify_plan.git(checkout, "add", "staged.txt")
    (checkout / "tracked.txt").unlink()
    (checkout / "untracked.txt").touch()
    (checkout / "artifact.so").touch()

    base = verify_plan.resolve_base(checkout, None)
    assert verify_plan.changed_paths(checkout, base) == (
        "committed.txt",
        "staged.txt",
        "tracked.txt",
        "untracked.txt",
    )
    assert verify_plan.changed_paths(checkout, "HEAD") == (
        "staged.txt",
        "tracked.txt",
        "untracked.txt",
    )


@pytest.mark.usefixtures("current_extension")
def test_receipt_records_scope_and_reports_python_files_without_a_pass(
    checkout: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for directory in ("tests/env", "tests/model"):
        (checkout / directory).mkdir(parents=True)
    passing = "tests/env/test_passing.py"
    skipped = "tests/model/test_skipped.py"
    empty = "tests/test_empty.py"
    (checkout / passing).write_text(
        "import pytest\n\n"
        "def test_pass() -> None:\n"
        "    assert True\n\n"
        "@pytest.mark.skip(reason='optional dependency')\n"
        "def test_skip() -> None:\n"
        "    pass\n"
    )
    (checkout / skipped).write_text(
        "import pytest\n\npytest.skip('optional dependency', allow_module_level=True)\n"
    )
    verify_plan.git(checkout, "add", passing, skipped)
    commit(checkout)
    (checkout / empty).touch()
    head = verify_plan.git(checkout, "rev-parse", "HEAD").decode().strip()
    base = verify_plan.git(checkout, "rev-parse", "HEAD^").decode().strip()

    verify_plan.run(checkout, "HEAD^")

    result = json.loads((checkout / ".cache/verify-plan.json").read_text())
    assert result["result"] == "passed"
    assert result["base"] == base
    assert result["head"] == head
    assert result["checkout_changes"] == verify_plan.checkout_changes(checkout, head)
    assert result["python_files"] == {
        passing: "passed",
        skipped: "skipped",
        empty: "no-tests",
    }
    output = capsys.readouterr().out
    assert f"Python file {skipped} (skipped)" in output
    assert f"Python file {empty} (no-tests)" in output


@pytest.mark.usefixtures("current_extension")
def test_ignored_fixture_change_reruns_checks_and_clears_pass(checkout: Path) -> None:
    receipt = checkout / ".cache/verify-plan.json"
    receipt.parent.mkdir()
    fixture = receipt.with_name("fixture.txt")
    fixture.write_text("1\n")

    test = checkout / "tests/test_ignored_fixture.py"
    test.parent.mkdir()
    test.write_text(
        "from pathlib import Path\n\n"
        "def test_fixture() -> None:\n"
        "    assert Path('.cache/fixture.txt').read_text().strip() == '1'\n"
    )
    assert verify_plan.changed_paths(checkout, "HEAD") == (
        "tests/test_ignored_fixture.py",
    )
    verify_plan.run(checkout, "HEAD")
    assert json.loads(receipt.read_text())["result"] == "passed"

    fixture.write_text("200\n")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 1
    assert not receipt.exists()

    fixture.write_text("1\n")
    verify_plan.run(checkout, "HEAD")
    assert json.loads(receipt.read_text())["result"] == "passed"


def test_empty_plan_leaves_no_receipt(checkout: Path) -> None:
    verify_plan.run(checkout, "HEAD")
    assert not (checkout / ".cache/verify-plan.json").exists()


@pytest.mark.usefixtures("current_extension")
@pytest.mark.parametrize(
    "error",
    (subprocess.CalledProcessError(4, "nextest"), KeyboardInterrupt()),
)
def test_failed_or_interrupted_checks_clear_previous_receipt(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
) -> None:
    (checkout / "scripts").mkdir()
    (checkout / "scripts/verify_plan.py").touch()
    receipt = checkout / ".cache/verify-plan.json"
    receipt.parent.mkdir()
    receipt.write_text('{"result": "passed"}')

    def fail(
        root: Path, plan: verify_plan.VerificationPlan, env: dict[str, str]
    ) -> None:
        raise error

    monkeypatch.setattr(verify_plan, "execute_plan", fail)
    with pytest.raises(type(error)):
        verify_plan.run(checkout, "HEAD")
    assert not receipt.exists()


@pytest.mark.usefixtures("current_extension")
def test_inputs_changed_by_a_check_leave_no_receipt(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (checkout / "scripts").mkdir()
    source = checkout / "scripts/verify_plan.py"
    source.touch()

    def edit(
        root: Path, plan: verify_plan.VerificationPlan, env: dict[str, str]
    ) -> verify_plan.ExecutedChecks:
        source.write_text("# changed during checks")
        return verify_plan.ExecutedChecks([], {})

    monkeypatch.setattr(verify_plan, "execute_plan", edit)
    with pytest.raises(ValueError, match="inputs changed"):
        verify_plan.run(checkout, "HEAD")
    assert not (checkout / ".cache/verify-plan.json").exists()
