"""Measure a directed Ancestral Recall edit across crate layouts or test profiles.

The layout comparison seeds a private sccache per revision. The profile
comparison shares one unedited seed across three profiles on one revision.
Cargo artifacts report local freshness and the server log attributes cache
results by crate.
"""

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib
from typing import TypedDict

MANIFEST = "managym/Cargo.toml"
CARD_SOURCE = "managym/cards/src/lea.rs"
CARD_TEST = "lea::ancestral_recall_draws_three"
CARD_TEXT = (
    "fn ancestral_recall() -> CardDefinition {\n"
    '    let text_box = "Target player draws three cards.";'
)
CARGO_FLAGS = [
    "--manifest-path",
    MANIFEST,
    "--locked",
    "--timings",
    "--message-format=json",
]
TEST = [
    "cargo",
    "test",
    *CARGO_FLAGS,
    "-p",
    "managym-cards",
    "--test",
    "cards",
    CARD_TEST,
    "--",
    "--exact",
]
BUILD = ["cargo", "build", *CARGO_FLAGS]
ENGINE = "managym_engine"
CARDS = "managym_cards"
WORKSPACE_CRATES = {"managym", "managym_state", ENGINE, CARDS}
TEST_PROFILES = {
    "off": (
        "profile.test.incremental=false",
        "profile.test.package.managym-cards.incremental=false",
        "profile.test.package.managym.incremental=false",
    ),
    "whole_test": (
        "profile.test.incremental=true",
        "profile.test.package.managym-cards.incremental=true",
        "profile.test.package.managym.incremental=true",
    ),
    "cards_and_top": (
        "profile.test.incremental=false",
        "profile.test.package.managym-cards.incremental=true",
        "profile.test.package.managym.incremental=true",
    ),
}
CACHE_RESULT = re.compile(r"sccache::server\] \[(\w+)\]: compile result: ([^\r\n]+)")
TIMING_UNITS = re.compile(r"const UNIT_DATA = (\[.*?\]);", re.DOTALL)


class Artifact(TypedDict):
    manifest: str
    target: str
    kinds: list[str]
    features: list[str]
    fresh: bool


class TimingUnit(TypedDict):
    name: str
    version: str
    target: str
    features: list[str]
    start: float
    duration: float


@dataclass(frozen=True)
class Cache:
    binary: Path
    env: dict[str, str]
    log: Path


@dataclass(frozen=True)
class DebugTarget:
    allocated_kib: int
    incremental_targets: list[str]


@dataclass(frozen=True)
class Sample:
    cohort: int
    arm: str
    case: str
    command: list[str]
    edit: str | None
    wall_seconds: float
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]
    tests_passed: int | None
    cache_delta: dict[str, int]
    cache_results: dict[str, list[str]]
    cargo_artifacts: list[Artifact]
    cargo_units: list[TimingUnit]
    debug_target: DebugTarget | None = None


class Benchmark(TypedDict):
    revisions: dict[str, str]
    machine: str
    logical_cpus: int | None
    cargo: str
    rustc: str
    sccache: str
    sccache_sha256: str
    cargo_build_jobs: int
    card_source: str
    seeds: list[Sample]
    samples: list[Sample]


def run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode:
        messages: list[str] = []
        for line in result.stdout.splitlines():
            if line.startswith('{"reason":'):
                event = json.loads(line)
                if event["reason"] == "compiler-message":
                    messages.append(event["message"]["rendered"] or "")
            else:
                messages.append(line + "\n")
        raise RuntimeError(
            f"{command!r} failed ({result.returncode})\n"
            + result.stderr
            + "".join(messages)
        )
    return result.stdout.strip()


@contextmanager
def worktree(repo: Path, tree: Path, revision: str) -> Iterator[Path]:
    # Benchmark fixtures must start with an empty target and private inventory.
    git = ["git", "-c", "core.hooksPath=/dev/null", "worktree"]
    try:
        run([*git, "add", "--detach", str(tree), revision], cwd=repo)
        yield tree
    finally:
        if (tree / ".git").is_file():
            run([*git, "remove", "--force", str(tree)], cwd=repo)


def pinned_sccache() -> Path:
    config = Path(os.environ.get("CARGO_HOME", Path.home() / ".cargo")) / "config.toml"
    settings = tomllib.loads(config.read_text()) if config.is_file() else {}
    wrapper = settings.get("build", {}).get("rustc-wrapper")
    if not isinstance(wrapper, str):
        raise RuntimeError(f"{config} must name the pinned sccache as rustc-wrapper")
    binary = Path(wrapper)
    if (
        binary.name != "sccache"
        or not binary.is_absolute()
        or not os.access(binary, os.X_OK)
    ):
        raise RuntimeError(
            f"{config} must name an executable pinned sccache as rustc-wrapper"
        )
    return binary


@contextmanager
def private_cache(
    binary: Path, directory: Path, basedirs: list[Path]
) -> Iterator[Cache]:
    directory.mkdir()
    config = directory / "sccache.json"
    config.write_text(json.dumps({"basedirs": [str(path) for path in basedirs]}))
    socket = directory / "cache.sock"
    log = directory / "cache.log"
    env = {
        key: value
        for key, value in os.environ.items()
        if (key == "CARGO_HOME" or not key.startswith(("CARGO_", "SCCACHE_")))
        and key not in {"RUSTC_WRAPPER", "RUSTC_WORKSPACE_WRAPPER", "RUSTFLAGS"}
    }
    env.update(
        RUSTC_WRAPPER=str(binary),
        CARGO_BUILD_JOBS="2",
        SCCACHE_CONF=str(config),
        SCCACHE_DIR=str(directory / "objects"),
        SCCACHE_SERVER_UDS=str(socket),
        SCCACHE_ERROR_LOG=str(log),
        SCCACHE_LOG="sccache::server=debug",
        SCCACHE_CLIENT_SIDE="1",
        SCCACHE_MAX_FRAME_LENGTH="1073741824",
        SCCACHE_IGNORE_SERVER_IO_ERROR="0",
        SCCACHE_IDLE_TIMEOUT="0",
        SCCACHE_BASEDIRS_VERBATIM_ENV_DEPS="CARGO_MANIFEST_DIR,CARGO_MANIFEST_PATH",
    )
    try:
        run([str(binary), "--start-server"], cwd=directory, env=env)
        status = json.loads(
            run(
                [str(binary), "--show-stats", "--stats-format", "json"],
                cwd=directory,
                env=env,
            )
        )
        if {Path(path) for path in status.get("basedirs", [])} != set(basedirs):
            raise RuntimeError("private sccache did not register the cohort worktrees")
        yield Cache(binary, env, log)
    finally:
        if socket.exists():
            run([str(binary), "--stop-server"], cwd=directory, env=env)


def cache_counters(cache: Cache) -> dict[str, int]:
    command = [str(cache.binary), "--show-stats", "--stats-format", "json"]
    stats = json.loads(run(command, cwd=cache.log.parent, env=cache.env))["stats"]
    return {
        "rust_hits": stats["cache_hits"]["counts"].get("Rust", 0),
        "rust_misses": stats["cache_misses"]["counts"].get("Rust", 0),
        "cache_read_errors": stats["cache_read_errors"],
        "cache_write_errors": stats["cache_write_errors"],
        "non_cacheable_requests": stats["requests_not_cacheable"],
        **{
            f"not_cached/{reason}": count
            for reason, count in stats["not_cached"].items()
        },
    }


def edit_card(tree: Path, edit: str) -> None:
    original = run(["git", "show", f"HEAD:{CARD_SOURCE}"], cwd=tree)
    if original.count(CARD_TEXT) != 1:
        raise RuntimeError(
            f"expected one Ancestral Recall text box at {tree / CARD_SOURCE}"
        )
    replacement = CARD_TEXT.replace('cards."', f'cards. ({edit})"')
    (tree / CARD_SOURCE).write_text(original.replace(CARD_TEXT, replacement) + "\n")


def test_count(stdout: str) -> int:
    counts = re.findall(r"^test result: ok\. (\d+) passed\b", stdout, re.MULTILINE)
    if counts != ["1"] or f"test {CARD_TEST} ... ok" not in stdout.splitlines():
        raise RuntimeError(f"expected the directed test to pass once, counted {counts}")
    return 1


def local_artifacts(tree: Path, stdout: str) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for line in stdout.splitlines():
        if not line.startswith('{"reason":'):
            continue
        event = json.loads(line)
        if event["reason"] != "compiler-artifact":
            continue
        manifest = Path(event["manifest_path"])
        if manifest.is_relative_to(tree):
            artifacts.append(
                {
                    "manifest": str(manifest.relative_to(tree)),
                    "target": event["target"]["name"],
                    "kinds": event["target"]["kind"],
                    "features": event["features"],
                    "fresh": event["fresh"],
                }
            )
    return artifacts


def measure(
    cache: Cache,
    tree: Path,
    cohort: int,
    arm: str,
    case: str,
    command: list[str],
    edit: str | None = None,
) -> Sample:
    if edit is not None:
        edit_card(tree, edit)
    target = tree / "target"
    env = {**cache.env, "CARGO_TARGET_DIR": str(target)}
    timing = target / "cargo-timings/cargo-timing.html"
    timing.unlink(missing_ok=True)
    before = cache_counters(cache)
    with cache.log.open("rb") as log:
        log.seek(0, os.SEEK_END)
        load_before = os.getloadavg()
        start = perf_counter()
        stdout = run(command, cwd=tree, env=env)
        wall = perf_counter() - start
        load_after = os.getloadavg()
        results: dict[str, list[str]] = {}
        for crate, outcome in CACHE_RESULT.findall(log.read().decode(errors="replace")):
            if crate in WORKSPACE_CRATES:
                results.setdefault(crate, []).append(outcome)
    after = cache_counters(cache)
    delta = {
        key: value - before.get(key, 0)
        for key, value in after.items()
        if value != before.get(key, 0)
    }
    match = TIMING_UNITS.search(timing.read_text())
    if match is None:
        raise RuntimeError(f"Cargo unit timings missing from {timing}")
    units: list[TimingUnit] = json.loads(match[1])
    return Sample(
        cohort,
        arm,
        case,
        command,
        edit,
        wall,
        load_before,
        load_after,
        test_count(stdout) if command[1] == "test" else None,
        delta,
        results,
        local_artifacts(tree, stdout),
        [unit for unit in units if unit["name"].replace("-", "_") in WORKSPACE_CRATES],
    )


def verify_engine(sample: Sample, *, fresh: bool, cacheable: bool = True) -> None:
    engine = [
        artifact for artifact in sample.cargo_artifacts if artifact["target"] == ENGINE
    ]
    hits = sample.cache_results.get(ENGINE, [])
    if not engine or any(artifact["fresh"] != fresh for artifact in engine):
        raise RuntimeError(
            f"{sample.case}: expected engine freshness {fresh}, saw {engine}"
        )
    expected = [] if fresh or not cacheable else ["cache hit"] * len(engine)
    if hits != expected:
        raise RuntimeError(
            f"{sample.case}: expected engine cache results {expected}, saw {hits}"
        )


def verify_cards_rebuilt(sample: Sample) -> None:
    if not any(
        artifact["target"] == CARDS and not artifact["fresh"]
        for artifact in sample.cargo_artifacts
    ):
        raise RuntimeError(f"{sample.case}: Cargo did not rebuild managym-cards")


def benchmark(repo: Path, binary: Path, refs: dict[str, str]) -> Benchmark:
    revisions = {
        arm: run(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=repo)
        for arm, revision in refs.items()
    }
    return {
        "revisions": revisions,
        "machine": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "cargo": run(["cargo", "-Vv"], cwd=repo),
        "rustc": run(["rustc", "-Vv"], cwd=repo),
        "sccache": run([str(binary), "--version"], cwd=repo),
        "sccache_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "cargo_build_jobs": 2,
        "card_source": CARD_SOURCE,
        "seeds": [],
        "samples": [],
    }


def record_sample(
    output: Path, receipt: Benchmark, sample: Sample, *, seed: bool = False
) -> None:
    """Append a verified run to the receipt and save it atomically."""
    (receipt["seeds"] if seed else receipt["samples"]).append(sample)
    encoded = json.dumps(
        {
            **receipt,
            "seeds": [asdict(entry) for entry in receipt["seeds"]],
            "samples": [asdict(entry) for entry in receipt["samples"]],
        },
        indent=2,
    )
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(encoded + "\n")
    temporary.replace(output)
    print(
        f"{sample.cohort} {sample.arm} {sample.case}: {sample.wall_seconds:.2f}s",
        flush=True,
    )


def compare(repo: Path, base: str, candidate: str, output: Path) -> None:
    binary = pinned_sccache()
    receipt = benchmark(repo, binary, {"base": base, "candidate": candidate})
    revisions = receipt["revisions"]

    def record(sample: Sample, *, seed: bool = False) -> None:
        if not seed:
            verify_cards_rebuilt(sample)
            if sample.arm == "candidate":
                verify_engine(sample, fresh=sample.case != "fresh_worktree_card_edit")
        record_sample(output, receipt, sample, seed=seed)

    with TemporaryDirectory(prefix="card-bench-", dir="/tmp") as temporary:
        root = Path(temporary).resolve()
        with (
            private_cache(
                binary, root / "cache-base", [root / f"base-{i}" for i in range(4)]
            ) as base_cache,
            private_cache(
                binary,
                root / "cache-candidate",
                [root / f"candidate-{i}" for i in range(4)],
            ) as candidate_cache,
        ):
            caches = {"base": base_cache, "candidate": candidate_cache}
            for arm, cache in caches.items():
                with worktree(repo, root / f"{arm}-0", revisions[arm]) as tree:
                    record(measure(cache, tree, 0, arm, "seed_test", TEST), seed=True)
                    record(measure(cache, tree, 0, arm, "seed_build", BUILD), seed=True)
            for cohort in range(1, 4):
                order = ("base", "candidate") if cohort % 2 else ("candidate", "base")
                for arm in order:
                    cache = caches[arm]
                    with worktree(
                        repo, root / f"{arm}-{cohort}", revisions[arm]
                    ) as tree:
                        for case, command, edit_number in (
                            ("fresh_worktree_card_edit", TEST, 1),
                            ("repeat_card_edit", TEST, 2),
                            # Ordinary build has a different feature set.
                            ("warm_build", BUILD, None),
                            ("card_edit_build", BUILD, 3),
                        ):
                            edit = (
                                f"cohort {cohort}, edit {edit_number}"
                                if edit_number
                                else None
                            )
                            record(
                                measure(cache, tree, cohort, arm, case, command, edit),
                                seed=edit is None,
                            )


def profile_test(arm: str) -> list[str]:
    configs = [arg for setting in TEST_PROFILES[arm] for arg in ("--config", setting)]
    return [*TEST[:2], *configs, *TEST[2:]]


def debug_target(tree: Path) -> DebugTarget:
    target = tree / "target/debug"
    kib = int(run(["du", "-sk", str(target)], cwd=tree).split()[0])
    incremental = sorted(
        {path.name.split("-", 1)[0] for path in (target / "incremental").glob("*-*")}
    )
    return DebugTarget(kib, incremental)


def verify_profile(sample: Sample, target: DebugTarget) -> None:
    expected = {
        "off": set(),
        "whole_test": {"managym_state", ENGINE, CARDS, "managym", "cards"},
        "cards_and_top": {CARDS, "managym", "cards"},
    }[sample.arm]
    actual = set(target.incremental_targets)
    if actual != expected:
        raise RuntimeError(
            f"{sample.arm}: incremental targets {actual}, expected {expected}"
        )
    verify_cards_rebuilt(sample)
    verify_engine(
        sample,
        fresh=sample.case == "repeat_card_edit",
        cacheable=ENGINE not in expected,
    )


def compare_profiles(repo: Path, candidate: str, output: Path) -> None:
    binary = pinned_sccache()
    receipt = benchmark(repo, binary, {"candidate": candidate})
    revision = receipt["revisions"]["candidate"]
    arms = tuple(TEST_PROFILES)
    with TemporaryDirectory(prefix="card-bench-", dir="/tmp") as temporary:
        root = Path(temporary).resolve()
        seed_tree = root / "seed"
        cold_trees = {arm: root / f"{arm}-cold" for arm in arms}
        edit_trees = {arm: root / f"{arm}-edit" for arm in arms}
        basedirs = [seed_tree, *cold_trees.values(), *edit_trees.values()]
        with private_cache(binary, root / "cache", basedirs) as cache:
            with worktree(repo, seed_tree, revision) as tree:
                seed = measure(cache, tree, 0, "off", "seed_test", profile_test("off"))
                verify_cards_rebuilt(seed)
                record_sample(output, receipt, seed, seed=True)

            def record(
                tree: Path, arm: str, case: str, edit: str | None = None
            ) -> None:
                sample = measure(cache, tree, 1, arm, case, profile_test(arm), edit)
                target = debug_target(tree)
                verify_profile(sample, target)
                record_sample(output, receipt, replace(sample, debug_target=target))

            for arm in arms:
                with worktree(repo, cold_trees[arm], revision) as tree:
                    record(tree, arm, "fresh_worktree_unedited")
            with ExitStack() as stack:
                trees = {
                    arm: stack.enter_context(worktree(repo, edit_trees[arm], revision))
                    for arm in arms
                }
                for edit_number in range(1, 4):
                    # Rotate the order under normal shared-machine load.
                    offset = edit_number % len(arms)
                    order = arms[offset:] + arms[:offset]
                    for arm in order:
                        case = (
                            "fresh_worktree_card_edit"
                            if edit_number == 1
                            else "repeat_card_edit"
                        )
                        record(trees[arm], arm, case, f"profile edit {edit_number}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--base", help="baseline revision for a paired layout comparison")
    mode.add_argument(
        "--test-profiles",
        action="store_true",
        help="compare test profiles on the candidate",
    )
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", type=Path, required=True, help="JSON receipt path")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    if args.test_profiles:
        compare_profiles(repo, args.candidate, output)
    else:
        compare(repo, args.base, args.candidate, output)


if __name__ == "__main__":
    main()
