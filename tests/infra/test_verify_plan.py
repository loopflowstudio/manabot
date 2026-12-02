from importlib.machinery import EXTENSION_SUFFIXES
from importlib.metadata import Distribution
import json
import os
from pathlib import Path
import subprocess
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
    def build(root: Path, command: tuple[str, ...], env: dict[str, str]) -> None:
        assert extension.is_file()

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
CATALOG_GUARD = verify_plan.RustCheck(
    "managym-cards",
    ("--test", "catalog"),
    f"test(={verify_plan.CARD_REGISTRATION})",
    (verify_plan.CARD_REGISTRATION,),
)


@pytest.mark.parametrize(
    ("paths", "filterset"),
    (
        ((CARD_SOURCE,), "test(/^(lea)::/)"),
        ((CARD_TEST,), "test(/^(lea)::/)"),
        ((CARD_SOURCE, CARD_TEST), "test(/^(lea)::/)"),
        ((CARD_SOURCE, "managym/cards/src/ice.rs"), "test(/^(ice|lea)::/)"),
    ),
)
def test_card_edits_run_the_mounted_target(
    paths: tuple[str, ...], filterset: str
) -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1], paths
    )

    assert plan.rust == (
        verify_plan.RustCheck("managym-cards", ("--test", "h_l"), filterset),
    )
    assert plan.wider == plan.notes == plan.python == ()
    assert plan.extension_command() is None


@pytest.mark.parametrize(
    "paths",
    (
        (CARD_TARGET,),
        (CARD_SOURCE, CARD_TEST, CARD_TARGET),
        ("managym/cards/sets/h_l/src/lib.rs",),
    ),
)
def test_card_mount_owners_run_their_binary_and_registration_guard(
    paths: tuple[str, ...],
) -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1], paths
    )

    assert set(plan.rust) == {
        verify_plan.rust_binary("h_l", "managym-cards"),
        CATALOG_GUARD,
    }
    assert plan.wider == plan.notes == plan.python == ()


def test_removing_a_card_mount_checks_registration_without_editing_the_module(
    checkout: Path,
) -> None:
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
        verify_plan.rust_binary("h_l", "managym-cards"),
    )


def test_removing_a_card_test_root_still_checks_registration(tmp_path: Path) -> None:
    assert verify_plan.build_plan(tmp_path, (CARD_TARGET,)).rust == (CATALOG_GUARD,)


def test_whole_catalog_requires_the_registration_guard_when_a_mount_changes() -> None:
    plan = verify_plan.build_plan(
        Path(verify_plan.__file__).resolve().parents[1],
        (CARD_TARGET, "managym/cards/src/lib.rs"),
    )
    assert set(plan.rust) == {
        verify_plan.RustCheck(
            "managym-cards",
            ("--test", "catalog"),
            "binary(=catalog)",
            (verify_plan.CARD_REGISTRATION,),
        ),
        verify_plan.rust_binary("h_l", "managym-cards"),
    }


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


def test_embedded_data_diff_attempts_build_before_checks(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = "content/semantic/current/setups.json"
    data = checkout / path
    data.parent.mkdir(parents=True, exist_ok=True)
    data.write_text("original contents\n")
    verify_plan.git(checkout, "add", path)
    commit(checkout)
    data.write_text("edited contents\n")
    assert verify_plan.changed_paths(checkout, "HEAD") == (path,)

    def fail_build(root: Path, command: tuple[str, ...], env: dict[str, str]) -> None:
        assert command[:5] == ("uv", "run", "--no-sync", "maturin", "build")
        raise subprocess.CalledProcessError(101, command)

    monkeypatch.setattr(verify_plan, "build_extension", fail_build)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 101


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
    first, second = verify_plan.VECTOR_SLOT_TESTS
    selected = [first] if missing_slot else [first, second]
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
                            name: {"filter-match": {"status": "matches"}}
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
        with pytest.raises(ValueError, match=f"Missing exact Rust tests.*{second}"):
            verify_plan.execute_plan(tmp_path, plan, {})
        assert commands == [slots.command("list")]
    else:
        verify_plan.execute_plan(tmp_path, plan, {})
        assert commands == [slots.command("list"), slots.command()]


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
    receipt.write_text('{"key": "previous pass"}')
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
    assert not result["reused"]
    assert result["inputs"]["extension"]["sha256"] == verify_plan.file_digest(extension)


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

    assert verify_plan.changed_paths(checkout, None) == (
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


def test_pass_reuse_requires_same_tree_and_extension(
    checkout: Path, extension: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(verify_plan, "distributions", lambda: ())
    (checkout / "scripts").mkdir()
    (checkout / "scripts/verify_plan.py").touch()
    built = b"before"
    builds = 0
    calls = 0

    def build(root: Path, command: tuple[str, ...], env: dict[str, str]) -> None:
        nonlocal builds
        extension.write_bytes(built)
        builds += 1

    def execute(
        root: Path, plan: verify_plan.VerificationPlan, env: dict[str, str]
    ) -> None:
        nonlocal calls
        assert root == checkout
        assert "tests/infra/test_verify_plan.py" in plan.python
        assert env["CARGO_BUILD_JOBS"] == "2"
        calls += 1

    monkeypatch.setattr(verify_plan, "build_extension", build)
    monkeypatch.setattr(verify_plan, "execute_plan", execute)
    receipt = checkout / ".cache/verify-plan.json"
    verify_plan.run(checkout, "HEAD")
    first = json.loads(receipt.read_text())
    assert not first["reused"]
    extension.write_bytes(b"unrelated local build")
    verify_plan.run(checkout, "HEAD")
    assert builds == 2
    assert calls == 1
    assert extension.read_bytes() == b"before"
    assert json.loads(receipt.read_text())["reused"]

    built = b"after"
    verify_plan.run(checkout, "HEAD")
    second = json.loads(receipt.read_text())
    assert calls == 2
    assert not second["reused"]
    assert second["inputs"]["tree_sha256"] == first["inputs"]["tree_sha256"]
    assert second["inputs"]["extension"] != first["inputs"]["extension"]

    (checkout / "scripts/verify_plan.py").write_text("# untracked change")
    verify_plan.run(checkout, "HEAD")
    assert calls == 3

    monkeypatch.setenv("PYTHONHASHSEED", "42")
    verify_plan.run(checkout, "HEAD")
    assert calls == 4


@pytest.mark.usefixtures("current_extension")
@pytest.mark.parametrize("ignored", (False, True))
def test_uncovered_pythonpath_reruns_pytest_after_companion_edit(
    checkout: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    ignored: bool,
) -> None:
    companion = (
        checkout / ".cache/companion"
        if ignored
        else tmp_path_factory.mktemp("verify-companion")
    )
    companion.mkdir(parents=True, exist_ok=True)
    module = companion / "verify_plan_companion.py"
    module.write_text("VALUE = 1\n")
    monkeypatch.setenv("PYTHONPATH", os.path.relpath(companion, checkout))
    monkeypatch.setattr(verify_plan, "distributions", lambda: ())

    test_dir = checkout / "tests"
    test_dir.mkdir()
    (test_dir / "test_companion.py").write_text(
        "from verify_plan_companion import VALUE\n\n"
        "def test_companion() -> None:\n"
        "    assert VALUE == 1\n"
    )
    receipt = checkout / ".cache/verify-plan.json"
    verify_plan.run(checkout, "HEAD")
    first = json.loads(receipt.read_text())
    verify_plan.run(checkout, "HEAD")
    repeat = json.loads(receipt.read_text())
    assert repeat["key"] == first["key"]
    assert repeat["inputs"]["outside_python"]
    assert not repeat["reused"]

    module.write_text("VALUE = 200\n")
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 1
    assert not receipt.exists()


@pytest.mark.usefixtures("current_extension")
@pytest.mark.parametrize(
    ("location", "outside"),
    (("covered", False), ("external", True), ("ignored", True), ("mixed", True)),
)
def test_editable_source_location_controls_reuse(
    checkout: Path,
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    outside: bool,
) -> None:
    if location == "external":
        companion = tmp_path_factory.mktemp("verify-editable")
    elif location == "ignored":
        companion = checkout / ".cache"
    else:
        companion = checkout
    source = companion / "editable source"
    source.mkdir(parents=True)
    (source / "editable.py").touch()
    if location == "mixed":
        (source / ".cache").mkdir()
        (source / ".cache/extra.py").touch()
    (checkout / "scripts").mkdir()
    (checkout / "scripts/verify_plan.py").touch()
    metadata = tmp_path_factory.mktemp("verify-site") / "companion-1.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Name: companion\nVersion: 1\n")
    (metadata / "direct_url.json").write_text(
        json.dumps({"url": source.as_uri(), "dir_info": {"editable": True}})
    )
    monkeypatch.delenv("PYTHONPATH", raising=False)
    monkeypatch.setattr(
        verify_plan, "distributions", lambda: (Distribution.at(metadata),)
    )
    calls = 0

    def execute(
        root: Path, plan: verify_plan.VerificationPlan, env: dict[str, str]
    ) -> None:
        nonlocal calls
        calls += 1

    monkeypatch.setattr(verify_plan, "execute_plan", execute)
    verify_plan.run(checkout, "HEAD")
    verify_plan.run(checkout, "HEAD")
    result = json.loads((checkout / ".cache/verify-plan.json").read_text())
    assert result["inputs"]["outside_python"] is outside
    assert result["reused"] is not outside
    assert calls == (2 if outside else 1)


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
    receipt.write_text('{"key": "previous pass"}')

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
    ) -> None:
        source.write_text("# changed during checks")

    monkeypatch.setattr(verify_plan, "execute_plan", edit)
    with pytest.raises(ValueError, match="inputs changed"):
        verify_plan.run(checkout, "HEAD")
    assert not (checkout / ".cache/verify-plan.json").exists()
