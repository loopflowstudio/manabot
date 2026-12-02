from importlib.machinery import EXTENSION_SUFFIXES
import json
from pathlib import Path
import subprocess

import pytest

from scripts import verify_plan


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    verify_plan.git(tmp_path, "init")
    (tmp_path / ".gitignore").write_text(".cache/\n*.so\n")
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
