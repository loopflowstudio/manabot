from dataclasses import replace
from pathlib import Path

import pytest

from scripts import bench_card_rebuild as bench


def test_edit_always_starts_from_committed_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def committed_text(command: list[str], *, cwd: Path) -> str:
        assert command == ["git", "show", f"HEAD:{bench.CARD_SOURCE}"]
        assert cwd == tmp_path
        return bench.CARD_TEXT

    monkeypatch.setattr(bench, "run", committed_text)
    source = tmp_path / bench.CARD_SOURCE
    source.parent.mkdir(parents=True)
    bench.edit_card(tmp_path, "edit 1")
    bench.edit_card(tmp_path, "edit 2")
    assert "cards. (edit 2)" in source.read_text()
    assert "edit 1" not in source.read_text()


@pytest.mark.parametrize("copies", [0, 2])
def test_edit_rejects_missing_or_ambiguous_card_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, copies: int
) -> None:
    def committed_text(command: list[str], *, cwd: Path) -> str:
        return "\n".join([bench.CARD_TEXT] * copies)

    monkeypatch.setattr(bench, "run", committed_text)
    with pytest.raises(RuntimeError, match="expected one Ancestral Recall text box"):
        bench.edit_card(tmp_path, "edit 1")


def test_directed_test_must_run_once() -> None:
    result = f"test {bench.CARD_TEST} ... ok\ntest result: ok. 1 passed; 0 failed"
    assert bench.test_count(result) == 1
    with pytest.raises(RuntimeError, match="counted .*0"):
        bench.test_count("test result: ok. 0 passed; 0 failed")
    with pytest.raises(RuntimeError, match="directed test"):
        bench.test_count(result.replace(bench.CARD_TEST, "lea::another_card"))


def test_engine_hit_requires_attribution_to_engine() -> None:
    artifact: bench.Artifact = {
        "manifest": "managym/src/Cargo.toml",
        "target": bench.ENGINE,
        "kinds": ["lib"],
        "features": [],
        "fresh": False,
    }
    sample = bench.Sample(
        cohort=1,
        arm="candidate",
        case="fresh_worktree_card_edit",
        command=bench.TEST,
        edit="edit 1",
        wall_seconds=3,
        load_before=(1, 1, 1),
        load_after=(1, 1, 1),
        tests_passed=1,
        cache_delta={"rust_hits": 3},
        cache_results={"managym_state": ["cache hit"]},
        cargo_artifacts=[artifact],
        cargo_units=[],
    )
    with pytest.raises(RuntimeError, match="expected an engine cache hit"):
        bench.verify_engine(sample)
    bench.verify_engine(replace(sample, cache_results={bench.ENGINE: ["cache hit"]}))

    repeat = replace(sample, case="repeat_card_edit", edit="edit 2", cache_results={})
    with pytest.raises(RuntimeError, match="expected engine freshness True"):
        bench.verify_engine(repeat)
    bench.verify_engine(replace(repeat, cargo_artifacts=[{**artifact, "fresh": True}]))
