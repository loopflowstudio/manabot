from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
import json
from pathlib import Path
import sys

import pytest

from scripts import bench_card_rebuild as bench


def test_worktree_pairs_build_the_same_state_and_card_edit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    hook = tmp_path / "hook.py"
    hook.touch()
    monkeypatch.setattr(bench, "checkout_hook", lambda _: hook)
    monkeypatch.setattr(bench, "pinned_sccache", lambda: hook)
    monkeypatch.setattr(
        bench,
        "benchmark",
        lambda *_: bench.Benchmark(
            {"source": "revision"}, "fixture", 2, "cargo", "rustc", "sccache", "", 2
        ),
    )
    usage = bench.CommandUsage(
        wall_seconds=1.0,
        cpu_seconds=1.0,
        peak_rss_bytes=100,
        load_before=(1.0, 1.0, 1.0),
        load_after=(1.0, 1.0, 1.0),
    )

    @contextmanager
    def checkout(
        repo: Path, tree: Path, revision: str, *, cold_hooks: Path | None = None
    ) -> Iterator[bench.WorktreeCheckout]:
        tree.mkdir()
        assert (cold_hooks is not None) == tree.name.endswith("-cold")
        yield bench.WorktreeCheckout(tree, tree / "managym/target", None, [], usage)

    def edit(tree: Path, path: str, label: str) -> None:
        source = tree / path
        source.parent.mkdir(parents=True, exist_ok=True)
        source.write_text(label)

    def build(
        checkout: bench.WorktreeCheckout,
        hook: Path,
        command: list[str],
        *,
        mounts: dict[str, str],
    ) -> bench.WorktreeBuild:
        cohort = checkout.tree.name.split("-")[0]
        for path in ("managym/state/src/card.rs", "managym/cards/src/tla.rs"):
            assert (
                checkout.tree / path
            ).read_text() == f"worktree benchmark {cohort} state_card"
        assert command[-5:] == [
            "--test",
            "tla",
            "--",
            "tla::aangs_iceberg_exiles_until_it_leaves_and_scries_only_if_sacrificed",
            "--exact",
        ]
        assert "--config" not in command
        return bench.WorktreeBuild(
            cargo=usage,
            target_allocated_bytes=0,
            cache_before_cargo={},
            cache_after_cargo={},
            shared_rust_cache_delta=None,
            tests_passed=1,
            cargo_artifacts={},
            local_artifacts=[],
        )

    monkeypatch.setattr(bench, "benchmark_checkout", checkout)
    monkeypatch.setattr(bench, "edit_source", edit)
    monkeypatch.setattr(bench, "worktree_build", build)
    monkeypatch.setattr(bench, "test_mounts", lambda _: {"tla": "tla"})
    receipt = tmp_path / "receipt.json"
    bench.compare_worktrees(repo, "revision", receipt)
    samples = json.loads(receipt.read_text())["samples"]
    assert [(sample["cohort"], sample["arm"]) for sample in samples] == [
        (1, "seeded"),
        (1, "cold"),
        (2, "cold"),
        (2, "seeded"),
        (3, "seeded"),
        (3, "cold"),
    ]
    assert {sample["edit"] for sample in samples} == {"state_card"}


def test_timed_command_records_cpu_and_peak_rss(tmp_path: Path) -> None:
    output, usage = bench.time_command(
        [sys.executable, "-c", "print('directed test')"], cwd=tmp_path
    )
    assert output.strip() == "directed test"
    assert usage["cpu_seconds"] >= 0
    assert usage["peak_rss_bytes"] > 0


def test_cache_delta_excludes_a_daemon_restart_during_cargo() -> None:
    absent = bench.MachineCache(True, False, None, 0, 0, None, None)
    started = bench.MachineCache(True, True, 12, 8, 2, 100, 200)
    assert bench.rust_cache_delta(absent, started) == {"hits": 8, "misses": 2}
    assert bench.rust_cache_delta(started, replace(started, pid=13)) is None


def test_workspace_sample_records_the_target_it_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = bench.Cache(tmp_path / "sccache", {}, tmp_path / "cache.log")
    cache.log.touch()
    monkeypatch.setattr(bench, "cache_counters", lambda cache: {})
    run = bench.run

    def build_workspace(
        command: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> str:
        if command != bench.SUITE:
            return run(command, cwd=cwd, env=env)
        assert cwd == tmp_path / "managym"
        assert env is not None
        target = Path(env["CARGO_TARGET_DIR"])
        assert target == tmp_path / "workspace-target"
        (target / "debug/incremental/catalog-hash").mkdir(parents=True)
        timing = target / "cargo-timings/cargo-timing.html"
        timing.parent.mkdir()
        timing.write_text("const UNIT_DATA = [];")
        return ""

    monkeypatch.setattr(bench, "run", build_workspace)
    sample = bench.measure(
        cache, tmp_path, 0, "candidate", "workspace_test_build", bench.SUITE
    )
    assert sample.debug_target is not None
    assert sample.debug_target.incremental_targets == ["catalog"]


def test_cold_workspace_build_records_compilation_without_test_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "managym/target"
    timing = target / "cargo-timings/cargo-timing.html"
    usage = bench.CommandUsage(
        wall_seconds=1.0,
        cpu_seconds=1.5,
        peak_rss_bytes=100,
        load_before=(2.0, 3.0, 4.0),
        load_after=(2.0, 3.0, 4.0),
    )
    cache = bench.MachineCache(True, True, 12, 0, 0, None, None)
    monkeypatch.setattr(bench, "machine_cache", lambda *_: cache)

    def compile_tests(
        command: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> tuple[str, bench.CommandUsage]:
        assert command == bench.SUITE
        assert cwd == tmp_path / "managym"
        assert not target.exists()
        timing.parent.mkdir(parents=True)
        timing.write_text("const UNIT_DATA = [];")
        artifact = {
            "reason": "compiler-artifact",
            "manifest_path": str(tmp_path / "managym/Cargo.toml"),
            "target": {"name": "rules", "kind": ["test"]},
            "features": [],
            "fresh": False,
        }
        return json.dumps(artifact, separators=(",", ":")), usage

    monkeypatch.setattr(bench, "time_command", compile_tests)
    checkout = bench.WorktreeCheckout(tmp_path, target, None, [], usage)
    result = bench.worktree_build(checkout, tmp_path / "hook", bench.SUITE)
    assert result["tests_passed"] is None
    assert result["cargo_artifacts"] == {"fresh": 0, "compiled": 1}


@pytest.mark.parametrize("extension", [False, True])
@pytest.mark.parametrize(
    "failure", [None, "Cargo did not report timings", "registration was not loaded"]
)
def test_registered_build_lifecycle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extension: bool,
    failure: str | None,
) -> None:
    target = tmp_path / "managym/target"
    timing = target / "cargo-timings/cargo-timing.html"
    timing.parent.mkdir(parents=True)
    timing.write_text("const UNIT_DATA = [];")
    usage = bench.CommandUsage(
        wall_seconds=1.0,
        cpu_seconds=1.5,
        peak_rss_bytes=100,
        load_before=(2.0, 3.0, 4.0),
        load_after=(2.0, 3.0, 4.0),
    )
    seed = bench.SeedRecord(target="managym/target", source="sibling", commit=None)
    hook = tmp_path / "hook"
    before = bench.MachineCache(True, False, None, 0, 0, None, None)
    after = bench.MachineCache(
        True, failure != "registration was not loaded", 12, 8, 2, 100, 200
    )
    steps: list[str] = []
    command = ["maturin", "develop"] if extension else bench.SUITE
    env = {"CARGO_BUILD_JOBS": "2"}
    units = [
        bench.TimingUnit(
            name="managym",
            version="0.3.1",
            target="lib",
            features=["python"],
            start=0.0,
            duration=1.0,
        )
    ]

    def cache(
        tree: Path, hook_path: Path, receipt: bench.SeedRecord | None
    ) -> bench.MachineCache:
        assert (tree, hook_path, receipt) == (tmp_path, hook, seed)
        if not steps:
            assert not timing.exists()
            steps.append("before")
            return before
        assert steps[-1] == "build"
        steps.append("after")
        return after

    def build(
        argv: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> tuple[str, bench.CommandUsage]:
        assert (argv, cwd, env) == (
            command,
            tmp_path / "managym",
            {"CARGO_BUILD_JOBS": "2"},
        )
        assert steps == ["before"]
        steps.append("build")
        if failure != "Cargo did not report timings":
            timing.write_text(f"const UNIT_DATA = {json.dumps(units)};")
        return "", usage

    def disk_usage(
        argv: list[str], *, cwd: Path, env: dict[str, str] | None = None
    ) -> str:
        assert (argv, cwd) == (["du", "-sk", "."], target)
        assert steps[-1] == "after"
        steps.append("size")
        return "7 ."

    monkeypatch.setattr(bench, "machine_cache", cache)
    monkeypatch.setattr(bench, "time_command", build)
    monkeypatch.setattr(bench, "run", disk_usage)
    checkout = bench.WorktreeCheckout(tmp_path, target, seed, [], usage)
    measure = bench.measure_extension if extension else bench.worktree_build
    if failure is not None:
        with pytest.raises(RuntimeError, match=failure):
            measure(checkout, hook, command, env=env)
        assert "size" not in steps
        return

    result = measure(checkout, hook, command, env=env)
    assert steps == ["before", "build", "after", "size"]
    assert result == {
        "cargo": usage,
        "target_allocated_bytes": 7 * 1024,
        "cache_before_cargo": vars(before),
        "cache_after_cargo": vars(after),
        "shared_rust_cache_delta": {"hits": 8, "misses": 2},
        **(
            {"cargo_units": units}
            if extension
            else {
                "tests_passed": None,
                "cargo_artifacts": {"fresh": 0, "compiled": 0},
                "local_artifacts": [],
            }
        ),
    }


@pytest.mark.parametrize("configured_target", [False, True])
def test_seeded_checkout_requires_cargos_target_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, configured_target: bool
) -> None:
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    monkeypatch.delenv("CARGO_BUILD_TARGET_DIR", raising=False)
    repo = tmp_path / "repo"
    workspace = repo / "managym"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src/lib.rs").touch()
    (workspace / "Cargo.toml").write_text(
        '[package]\nname = "fixture"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    if configured_target:
        config = workspace / ".cargo/config.toml"
        config.parent.mkdir()
        config.write_text('[build]\ntarget-dir = "alternate-target"\n')
    bench.run(["cargo", "generate-lockfile", "--offline"], cwd=workspace)
    bench.run(["git", "init"], cwd=repo)
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    hook = hooks / "post-checkout"
    seed = json.dumps(dict(target="managym/target", source="sibling", commit=None))
    hook.write_text(
        "#!/bin/sh\n"
        "mkdir -p managym/target\n"
        f"printf '%s\\n' '{seed}' > managym/target/.loopflow-seed\n"
    )
    hook.chmod(0o700)
    bench.run(["git", "config", "core.hooksPath", str(hooks)], cwd=repo)
    bench.run(["git", "add", "."], cwd=repo)
    bench.run(
        [
            "git",
            "-c",
            "user.name=Fixture",
            "-c",
            "user.email=fixture@example.invalid",
            "commit",
            "-m",
            "Benchmark fixture",
        ],
        cwd=repo,
    )
    tree = tmp_path / "checkout"
    if configured_target:
        with (
            pytest.raises(
                RuntimeError,
                match="seeded cohort unavailable: Cargo uses .*managym/alternate-target",
            ),
            bench.benchmark_checkout(repo, tree, "HEAD"),
        ):
            pytest.fail("benchmark started with a seed outside Cargo's target")
    else:
        with bench.benchmark_checkout(repo, tree, "HEAD") as checkout:
            assert checkout.target == tree / "managym/target"
    assert not tree.exists()


def test_edit_always_starts_from_committed_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = bench.card_source("lea")
    original = (
        '    let text_box = "Draw \\"three\\" cards.";\n'
        '    let text_box = "Another card.";'
    )

    def committed_text(command: list[str], *, cwd: Path) -> str:
        assert command == ["git", "show", f"HEAD:{path}"]
        assert cwd == tmp_path
        return original

    monkeypatch.setattr(bench, "run", committed_text)
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    bench.edit_source(tmp_path, path, "edit 1")
    bench.edit_source(tmp_path, path, "edit 2")
    assert source.read_text() == original.replace('cards."', 'cards. (edit 2)"') + "\n"


def test_state_edit_touches_the_type_declaration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = bench.STATE_SOURCE

    def committed_text(command: list[str], *, cwd: Path) -> str:
        assert command == ["git", "show", f"HEAD:{path}"]
        assert cwd == tmp_path
        return "pub enum CardType {\n    Instant,\n}"

    monkeypatch.setattr(bench, "run", committed_text)
    source = tmp_path / path
    source.parent.mkdir(parents=True)
    bench.edit_source(tmp_path, path, "state edit")
    assert source.read_text() == "// state edit\npub enum CardType {\n    Instant,\n}\n"


def test_engine_edit_changes_source_without_changing_behavior(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / bench.BINDINGS_SOURCE
    source.parent.mkdir(parents=True)

    def committed_text(command: list[str], *, cwd: Path) -> str:
        assert command == ["git", "show", f"HEAD:{bench.BINDINGS_SOURCE}"]
        assert cwd == tmp_path
        return "use crate::state;"

    monkeypatch.setattr(bench, "run", committed_text)
    bench.edit_source(tmp_path, bench.BINDINGS_SOURCE, "binding edit")
    assert source.read_text() == "use crate::state;\n\n// binding edit\n"


def test_profile_override_applies_to_cargo_before_the_test_filter() -> None:
    mounts = {"tla": "tla"}
    case = bench.TEST_EDITS[0]
    current = bench.test_profile_command(mounts, case, incremental=False)
    incremental = bench.test_profile_command(mounts, case, incremental=True)
    assert case.paths == (bench.STATE_SOURCE, bench.card_source("tla"))
    assert current == [
        *bench.TEST,
        "--test",
        "tla",
        "--",
        bench.CARD_TESTS["tla"],
        "--exact",
    ]
    assert incremental == [
        *current[:2],
        "--config",
        "profile.test.incremental=true",
        *current[2:],
    ]


def test_multi_set_targets_cover_the_same_modules(tmp_path: Path) -> None:
    roots = tmp_path / "managym/cards/tests"
    roots.mkdir(parents=True)
    split = {
        "dka": "d_g",
        "gtc": "d_g",
        "jou": "d_g",
        "pjou": "n_r",
        "lea": "h_l",
        "sos": "sos",
        "tla": "tla",
    }
    (roots / "cards.rs").write_text(
        "".join(f'#[path = "cards/{module}.rs"]\nmod {module};\n' for module in split)
    )
    monolith = bench.historical_test_mounts(tmp_path)
    assert monolith == dict.fromkeys(split, "cards")
    assert bench.multi_test(split, split) == [
        *bench.TEST,
        "--test",
        "d_g",
        "--test",
        "h_l",
        "--test",
        "sos",
    ]
    assert bench.multi_test(monolith, split) == [
        *bench.TEST,
        "--test",
        "cards",
        "--",
        "dka::",
        "gtc::",
        "jou::",
        "lea::",
        "sos::",
        "--skip",
        "pjou::",
    ]


def test_directed_test_must_run_once() -> None:
    test = bench.CARD_TESTS["lea"]
    command = bench.test_command(["h_l"], filters=[test], exact=True)
    result = f"test {test} ... ok\ntest result: ok. 1 passed; 0 failed"
    assert bench.test_count(command, result) == 1
    with pytest.raises(RuntimeError, match="counted .*0"):
        bench.test_count(command, "test result: ok. 0 passed; 0 failed")
    with pytest.raises(RuntimeError, match="directed test"):
        bench.test_count(command, result.replace(test, "lea::another_card"))


def test_multi_set_test_requires_passes_from_each_root() -> None:
    command = bench.test_command(["h_l", "sos"])
    lea_result = "test result: ok. 15 passed; 0 failed\n"
    sos_result = "test result: ok. 6 passed; 0 failed\n"
    assert bench.test_count(command, lea_result + sos_result) == 21
    with pytest.raises(RuntimeError, match="2 test roots"):
        bench.test_count(command, lea_result)


def test_rebuild_verification_checks_each_untouched_crate() -> None:
    engine = "managym_engine"
    support = "managym_test_support"
    untouched = "managym_cards_tla"
    edited = "managym_cards_h_l"
    artifacts: list[bench.Artifact] = [
        {
            "manifest": "Cargo.toml",
            "target": target,
            "kinds": ["lib"],
            "features": [],
            "fresh": False,
        }
        for target in (engine, support, untouched, edited, "managym", "h_l")
    ]
    hits = {target: ["cache hit"] for target in (engine, support, untouched)}
    sample = bench.Sample(
        cohort=1,
        arm="candidate",
        case="first_card_edit",
        command=bench.test_command(["h_l"]),
        edit="edit 1",
        edited_paths=(bench.card_source("lea"),),
        wall_seconds=3,
        load_before=(1, 1, 1),
        load_after=(1, 1, 1),
        tests_passed=1,
        cache_delta={"rust_hits": 30},
        cache_results=hits,
        cargo_artifacts=artifacts,
        cargo_units=[],
    )
    required = {engine, support, untouched}
    bench.verify_rebuild(sample, {edited}, fresh_target=True, required_targets=required)
    with pytest.raises(RuntimeError, match=f"cache hit.*{support}"):
        bench.verify_rebuild(
            replace(sample, cache_results={**hits, support: ["cache miss"]}),
            {edited},
            fresh_target=True,
            required_targets=required,
        )
    with pytest.raises(RuntimeError, match=f"did not report.*{untouched}"):
        bench.verify_rebuild(
            replace(
                sample,
                cargo_artifacts=[
                    artifact
                    for artifact in artifacts
                    if artifact["target"] != untouched
                ],
            ),
            {edited},
            fresh_target=True,
            required_targets=required,
        )

    repeat = replace(sample, case="repeat_card_edit", cache_results={})
    with pytest.raises(RuntimeError, match=f"freshness for {engine}"):
        bench.verify_rebuild(repeat, {edited}, required_targets=required)
    bench.verify_rebuild(
        replace(
            repeat,
            cargo_artifacts=[
                {**artifact, "fresh": artifact["target"] in required}
                for artifact in artifacts
            ],
        ),
        {edited},
        required_targets=required,
    )
