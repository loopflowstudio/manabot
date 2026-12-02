from importlib.machinery import EXTENSION_SUFFIXES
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


def test_slot_admission_selects_rust_slot_and_python_snapshot_checks(
    tmp_path: Path,
) -> None:
    plan = verify_plan.build_plan(
        tmp_path, ("managym/src/python/vector_env_bindings.rs",)
    )

    (slots,) = plan.rust
    assert slots.package == "managym-engine"
    assert slots.target == ("--lib",)
    assert "slot_load_adapters_preserve_write_and_result_order" in slots.filterset
    assert (
        "fresh_setups_commit_only_after_admission_and_persist_on_the_slot"
        in slots.filterset
    )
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
        ("manabot/env/observation.py", False),
    ),
)
def test_extension_build_requires_native_inputs_and_python_checks(
    tmp_path: Path, path: str, builds_extension: bool
) -> None:
    plan = verify_plan.build_plan(tmp_path, (path,))
    assert (plan.extension_command() is not None) == builds_extension


def test_missing_exact_rust_test_fails_even_with_one_match(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    slots = verify_plan.engine_tests(("agent::slot_exists", "agent::slot_missing"))
    plan = verify_plan.VerificationPlan((), (), (slots,), ())

    def list_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str]
    ) -> bytes:
        assert command == slots.command("list")
        assert command[-1] == slots.command()[-1]
        return json.dumps(
            {
                "rust-suites": {
                    "managym-engine": {
                        "testcases": {
                            "agent::slot_exists": {
                                "filter-match": {"status": "matches"}
                            }
                        }
                    }
                }
            }
        ).encode()

    monkeypatch.setattr(subprocess, "check_output", list_tests)
    with pytest.raises(
        ValueError, match=r"Missing exact Rust tests.*agent::slot_missing"
    ):
        verify_plan.execute_plan(tmp_path, plan, {})


def test_binding_must_build_before_pytest_can_record_a_pass(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bindings = checkout / "managym/src/python/bindings.rs"
    bindings.parent.mkdir(parents=True)
    bindings.write_text("// original binding\n")
    package = checkout / "managym"
    (package / "__init__.py").touch()
    extension = package / f"_managym{EXTENSION_SUFFIXES[0]}"
    extension.write_bytes(b"prebuilt")
    test_dir = checkout / "tests/env"
    test_dir.mkdir(parents=True)
    (test_dir / "test_vector_snapshot_slots.py").write_text(
        "from pathlib import Path\n\n"
        "def test_snapshot() -> None:\n"
        "    Path('.cache/pytest-ran').touch()\n"
        f"    assert Path({str(extension)!r}).read_bytes() == b'rebuilt'\n"
    )
    (test_dir / "test_game_snapshot.py").touch()
    verify_plan.git(checkout, "add", ".")
    commit(checkout)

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
    pytest_ran = checkout / ".cache/pytest-ran"
    bindings.write_text('compile_error!("broken binding");\n')

    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 101
    assert not pytest_ran.exists()
    assert not receipt.exists()
    assert extension.read_bytes() == b"prebuilt"

    bindings.write_text("// fixed binding\n")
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
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    (checkout / "scripts").mkdir()
    (checkout / "scripts/verify_plan.py").touch()
    package = checkout / "managym"
    package.mkdir()
    (package / "__init__.py").touch()
    extension = package / f"_managym{EXTENSION_SUFFIXES[0]}"
    extension.write_bytes(b"before")
    calls = 0

    def execute(
        root: Path, plan: verify_plan.VerificationPlan, env: dict[str, str]
    ) -> None:
        nonlocal calls
        assert root == checkout
        assert "tests/infra/test_verify_plan.py" in plan.python
        assert env["CARGO_BUILD_JOBS"] == "2"
        calls += 1

    monkeypatch.setattr(verify_plan, "execute_plan", execute)
    receipt = checkout / ".cache/verify-plan.json"
    verify_plan.run(checkout, "HEAD")
    first = json.loads(receipt.read_text())
    assert not first["reused"]
    verify_plan.run(checkout, "HEAD")
    assert calls == 1
    assert json.loads(receipt.read_text())["reused"]

    extension.write_bytes(b"after")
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


def test_empty_plan_leaves_no_receipt(checkout: Path) -> None:
    verify_plan.run(checkout, "HEAD")
    assert not (checkout / ".cache/verify-plan.json").exists()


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
