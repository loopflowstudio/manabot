"""Measure card and rules edits on two revisions and test profiles.

Each revision seeds a private sccache in an unedited checkout. Timed edits
run in separate targets, with Cargo artifacts recording freshness and the
sccache server log attributing hits by crate.
"""

import argparse
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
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
CARDS = "managym-cards"
STATE_SOURCE = "managym/state/src/card.rs"
CARD_TESTS = {
    "lea": "lea::ancestral_recall_draws_three",
    "vow": "scryfall::printing_tables_name_sorted_catalog_keys_and_set_codes",
    "sos": "sos::sanar_makes_treasure_after_an_instant_and_wild_idea_finds_one",
    "fra": "fra::prepared_insets_cast_from_exile",
    "fdn": "fdn::kellan_upgrades_replace_types_keep_trigger_and_pay_real_costs",
    "tla": "tla::aangs_iceberg_exiles_until_it_leaves_and_scries_only_if_sacrificed",
}
MULTI_SET = ("lea", "gtc", "sos")
CARGO_FLAGS = [
    "--manifest-path",
    MANIFEST,
    "--locked",
    "--timings",
    "--message-format=json",
]
TEST = ["cargo", "test", *CARGO_FLAGS, "-p", CARDS]
CHECK = ["cargo", "check", *CARGO_FLAGS, "-p"]
SUITE = ["cargo", "test", *CARGO_FLAGS, "--workspace", "--no-run"]
NON_INCREMENTAL = [
    "--config",
    "profile.test.package.managym-cards.incremental=false",
    "--config",
    "profile.test.package.managym.incremental=false",
]
MOUNT = re.compile(r'^#\[path = "cards/(\w+)\.rs"\]$', re.MULTILINE)
TEXT_BOX = re.compile(r'(let text_box = "(?:[^"\\]|\\.)*)"', re.DOTALL)
STATE_DECLARATION = "pub enum CardType {"
CARGO_JOBS = 2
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
    edited_paths: tuple[str, ...]
    wall_seconds: float
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]
    tests_passed: int | None
    cache_delta: dict[str, int]
    cache_results: dict[str, list[str]]
    cargo_artifacts: list[Artifact]
    cargo_units: list[TimingUnit]
    debug_target: DebugTarget | None = None


@dataclass
class Benchmark:
    revisions: dict[str, str]
    machine: str
    logical_cpus: int | None
    cargo: str
    rustc: str
    sccache: str
    sccache_sha256: str
    cargo_build_jobs: int
    seeds: list[Sample] = field(default_factory=list)
    samples: list[Sample] = field(default_factory=list)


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
        CARGO_BUILD_JOBS=str(CARGO_JOBS),
        SCCACHE_CONF=str(config),
        SCCACHE_DIR=str(directory / "objects"),
        SCCACHE_CACHE_SIZE="12G",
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


def card_source(set_code: str) -> str:
    return f"managym/cards/src/{set_code}.rs"


def edit_source(tree: Path, path: str, label: str) -> None:
    original = run(["git", "show", f"HEAD:{path}"], cwd=tree)
    if path == STATE_SOURCE:
        if original.count(STATE_DECLARATION) != 1:
            raise RuntimeError(f"expected one CardType declaration in {path}")
        edited = original.replace(STATE_DECLARATION, f"// {label}\n{STATE_DECLARATION}")
    else:
        # Ancestral Recall is the first text box in lea.rs on both revisions.
        edited, count = TEXT_BOX.subn(
            lambda match: f'{match[1]} ({label})"', original, count=1
        )
        if count != 1:
            raise RuntimeError(f"no card text box in {path}")
    (tree / path).write_text(edited + "\n")


def test_mounts(tree: Path) -> dict[str, str]:
    mounts: dict[str, str] = {}
    for root in sorted((tree / "managym/cards/tests").glob("*.rs")):
        for module in MOUNT.findall(root.read_text()):
            if module in mounts:
                raise RuntimeError(f"more than one test root mounts {module}")
            mounts[module] = root.stem
    return mounts


def test_command(
    targets: list[str], *, filters: list[str] | None = None, exact: bool = False
) -> list[str]:
    command = list(TEST)
    for target in sorted(set(targets)):
        command.extend(["--test", target])
    if filters:
        command.extend(["--", *filters])
        if exact:
            command.append("--exact")
    return command


def multi_test(mounts: dict[str, str], split_mounts: dict[str, str]) -> list[str]:
    affected_roots = {split_mounts[set_code] for set_code in MULTI_SET}
    modules = [
        module for module, root in split_mounts.items() if root in affected_roots
    ]
    targets = [mounts[module] for module in modules]
    if "cards" not in targets:
        return test_command(targets)
    # Libtest's substring filters also match suffixes such as jou:: in pjou::.
    shadowing = [
        module
        for module in sorted(mounts.keys() - set(modules))
        if module.endswith(tuple(modules))
    ]
    return [
        *test_command(targets, filters=[f"{module}::" for module in modules]),
        *(flag for module in shadowing for flag in ("--skip", f"{module}::")),
    ]


def test_count(command: list[str], stdout: str) -> int:
    counts = [
        int(count)
        for count in re.findall(
            r"^test result: ok\. (\d+) passed\b", stdout, re.MULTILINE
        )
    ]
    expected_roots = command.count("--test")
    if len(counts) != expected_roots or not all(counts):
        raise RuntimeError(
            f"expected passes from {expected_roots} test roots, counted {counts}"
        )
    if "--exact" in command:
        test = command[command.index("--") + 1]
        if counts != [1] or f"test {test} ... ok" not in stdout.splitlines():
            raise RuntimeError(
                f"expected directed test {test} to pass once, counted {counts}"
            )
    return sum(counts)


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
    paths: tuple[str, ...] = (),
    *,
    target_name: str = "target",
) -> Sample:
    if edit is not None:
        for path in paths:
            edit_source(tree, path, edit)
    target = tree / target_name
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
        artifacts = local_artifacts(tree, stdout)
        targets = {artifact["target"] for artifact in artifacts}
        results: dict[str, list[str]] = {}
        for crate, outcome in CACHE_RESULT.findall(log.read().decode(errors="replace")):
            if crate in targets:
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
    ran_tests = command[1] == "test" and "--no-run" not in command
    return Sample(
        cohort,
        arm,
        case,
        command,
        edit,
        paths,
        wall,
        load_before,
        load_after,
        test_count(command, stdout) if ran_tests else None,
        delta,
        results,
        artifacts,
        [unit for unit in units if unit["name"].replace("-", "_") in targets],
    )


def set_crate(tree: Path, set_code: str) -> str:
    pattern = f'#[path = "../../../src/{set_code}.rs"]'
    crates = [
        path.parent.parent
        for path in (tree / "managym/cards/sets").glob("*/src/lib.rs")
        if pattern in path.read_text()
    ]
    if len(crates) != 1:
        raise RuntimeError(f"expected one crate mounting {set_code}, saw {crates}")
    manifest = tomllib.loads((crates[0] / "Cargo.toml").read_text())
    return manifest["package"]["name"]


def verify_rebuild(
    sample: Sample,
    edited_crates: set[str],
    *,
    fresh_target: bool = False,
    required_targets: set[str] | None = None,
) -> None:
    edited_targets = {crate.replace("-", "_") for crate in edited_crates}
    if sample.command[1] == "test":
        edited_targets.add("managym")
        edited_targets.update(
            sample.command[index + 1]
            for index, argument in enumerate(sample.command)
            if argument == "--test"
        )
    artifacts = sample.cargo_artifacts
    targets = {artifact["target"] for artifact in artifacts}
    expected = edited_targets | (required_targets or set())
    if missing := expected - targets:
        raise RuntimeError(f"{sample.case}: Cargo did not report {sorted(missing)}")
    for artifact in artifacts:
        target = artifact["target"]
        if target in edited_targets:
            if artifact["fresh"]:
                raise RuntimeError(f"{sample.case}: {target} did not rebuild")
            continue
        if artifact["kinds"] != ["lib"] or target in {"managym", "managym_cards"}:
            continue
        if artifact["fresh"] == fresh_target:
            raise RuntimeError(f"{sample.case}: unexpected freshness for {target}")
        expected_hits = ["cache hit"] if fresh_target else []
        if sample.cache_results.get(target, []) != expected_hits:
            raise RuntimeError(
                f"{sample.case}: expected {expected_hits} for {target}, "
                f"saw {sample.cache_results.get(target, [])}"
            )


def benchmark(repo: Path, binary: Path, refs: dict[str, str]) -> Benchmark:
    revisions = {
        arm: run(["git", "rev-parse", "--verify", f"{revision}^{{commit}}"], cwd=repo)
        for arm, revision in refs.items()
    }
    return Benchmark(
        revisions=revisions,
        machine=platform.platform(),
        logical_cpus=os.cpu_count(),
        cargo=run(["cargo", "-Vv"], cwd=repo),
        rustc=run(["rustc", "-Vv"], cwd=repo),
        sccache=run([str(binary), "--version"], cwd=repo),
        sccache_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
        cargo_build_jobs=CARGO_JOBS,
    )


def record_sample(
    output: Path, receipt: Benchmark, sample: Sample, *, seed: bool = False
) -> None:
    """Append a verified run to the receipt and save it atomically."""
    (receipt.seeds if seed else receipt.samples).append(sample)
    encoded = json.dumps(asdict(receipt), indent=2)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(encoded + "\n")
    temporary.replace(output)
    print(
        f"{sample.cohort} {sample.arm} {sample.case}: {sample.wall_seconds:.2f}s",
        flush=True,
    )


def debug_target(tree: Path, target_name: str) -> DebugTarget:
    target = tree / target_name / "debug"
    kib = int(run(["du", "-sk", str(target)], cwd=tree).split()[0])
    incremental = sorted(
        {path.name.split("-", 1)[0] for path in (target / "incremental").glob("*-*")}
    )
    return DebugTarget(kib, incremental)


def seed_revision(
    cache: Cache,
    tree: Path,
    arm: str,
    mounts: dict[str, str],
    output: Path,
    receipt: Benchmark,
) -> set[str]:
    # Cargo can reuse built artifacts locally even when a different package
    # selection changes the sccache key. Seed directed targets separately.
    workspace_target = "workspace-target"
    suite = measure(
        cache, tree, 0, arm, "workspace_test_build", SUITE, target_name=workspace_target
    )
    record_sample(
        output, receipt, replace(suite, debug_target=debug_target(tree)), seed=True
    )
    roots = [mounts[test.split("::")[0]] for test in CARD_TESTS.values()]
    warm = measure(
        cache, tree, 0, arm, "seed_tests", [*test_command(roots), "--no-run"]
    )
    record_sample(output, receipt, warm, seed=True)
    # The workspace suite can unify a different set of engine features.
    command = [*test_command([mounts["lea"]]), "--no-run"]
    for profile, options in (("default", []), ("off", NON_INCREMENTAL)):
        directed = measure(
            cache, tree, 0, f"{arm}_{profile}", "seed_directed", [*command, *options]
        )
        record_sample(output, receipt, directed, seed=True)
    check = measure(cache, tree, 0, arm, "seed_check", [*CHECK, CARDS])
    record_sample(output, receipt, check, seed=True)
    targets = {
        artifact["target"]
        for artifact in directed.cargo_artifacts
        if artifact["kinds"] == ["lib"]
    }
    required = {"managym_engine", "managym_state"}
    if arm == "candidate":
        required.update({"managym_test_support", "managym_cards_tokens"})
    if missing := required - targets:
        raise RuntimeError(f"{arm}: seed missing workspace libraries {sorted(missing)}")
    return targets


def cohort_edits(
    cache: Cache,
    tree: Path,
    cohort: int,
    arm: str,
    *,
    off: bool,
    directed: list[str],
    multi: list[str],
    crates: dict[str, str],
    required: set[str],
) -> Iterator[Sample]:
    options = NON_INCREMENTAL if off else []
    profile = f"{arm}_off" if off else arm
    lea_edits = {CARDS, *([crates["lea"]] if crates else [])}
    multi_edits = {CARDS, *(crates[code] for code in MULTI_SET if code in crates)}
    cases = (
        ("first_card_edit", directed, "card edit 1", (card_source("lea"),), lea_edits),
        ("repeat_card_edit", directed, "card edit 2", (card_source("lea"),), lea_edits),
        (
            "multi_set_edit",
            multi,
            "multi-set edit",
            tuple(map(card_source, MULTI_SET)),
            multi_edits,
        ),
        (
            "state_edit",
            directed,
            "rules type edit",
            (STATE_SOURCE,),
            required | {"managym"},
        ),
    )
    for case, command, label, paths, edited in cases:
        sample = measure(
            cache,
            tree,
            cohort,
            profile,
            case,
            command[:2] + options + command[2:],
            f"cohort {cohort} profile {int(off)}: {label}",
            paths,
        )
        verify_rebuild(
            sample,
            edited,
            fresh_target=case == "first_card_edit",
            required_targets=required,
        )
        yield sample


def set_edits(
    cache: Cache,
    tree: Path,
    arm: str,
    mounts: dict[str, str],
    crates: dict[str, str],
    required: set[str],
    output: Path,
    receipt: Benchmark,
) -> None:
    roots = [mounts[test.split("::")[0]] for test in CARD_TESTS.values()]
    seed = measure(
        cache, tree, 0, arm, "warm_set_tests", [*test_command(roots), "--no-run"]
    )
    record_sample(output, receipt, seed, seed=True)
    for set_code, test in CARD_TESTS.items():
        command = test_command(
            [mounts[test.split("::")[0]]], filters=[test], exact=True
        )
        sample = measure(
            cache,
            tree,
            0,
            arm,
            f"set_{set_code}",
            command,
            f"{set_code} table edit",
            (card_source(set_code),),
        )
        edited = {CARDS, crates[set_code]} if crates else {CARDS}
        verify_rebuild(sample, edited, required_targets=required)
        record_sample(output, receipt, sample)

    check = [*CHECK, CARDS]
    seed = measure(cache, tree, 0, arm, "warm_check", check)
    record_sample(output, receipt, seed, seed=True)
    edited = {CARDS, crates["lea"]} if crates else {CARDS}
    for trial in range(1, 4):
        sample = measure(
            cache,
            tree,
            trial,
            arm,
            "check_cards",
            check,
            f"check cards {trial}",
            (card_source("lea"),),
        )
        verify_rebuild(sample, edited)
        record_sample(output, receipt, sample)
        if crates:
            single = measure(
                cache,
                tree,
                trial,
                arm,
                "check_set",
                [*CHECK, crates["lea"]],
                f"check set {trial}",
                (card_source("lea"),),
            )
            verify_rebuild(single, {crates["lea"]})
            record_sample(output, receipt, single)


def compare(repo: Path, base: str, candidate: str, output: Path) -> None:
    binary = pinned_sccache()
    receipt = benchmark(repo, binary, {"base": base, "candidate": candidate})
    with (
        TemporaryDirectory(prefix="card-bench-", dir="/tmp") as temporary,
        ExitStack() as stack,
    ):
        root = Path(temporary).resolve()
        trees = {
            arm: [root / f"{arm}-{i}" for i in range(8)] for arm in receipt.revisions
        }
        caches = {
            arm: stack.enter_context(
                private_cache(binary, root / f"cache-{arm}", paths)
            )
            for arm, paths in trees.items()
        }
        seeds = {
            arm: stack.enter_context(worktree(repo, trees[arm][0], revision))
            for arm, revision in receipt.revisions.items()
        }
        mounts = {arm: test_mounts(tree) for arm, tree in seeds.items()}
        crates = {
            "base": {},
            "candidate": {
                code: set_crate(seeds["candidate"], code)
                for code in {*CARD_TESTS, *MULTI_SET}
            },
        }
        required = {
            arm: seed_revision(caches[arm], tree, arm, mounts[arm], output, receipt)
            for arm, tree in seeds.items()
        }

        compare_edits(repo, receipt, output, trees, mounts, crates, caches, required)


def compare_edits(
    repo: Path,
    receipt: Benchmark,
    output: Path,
    trees: dict[str, list[Path]],
    mounts: dict[str, dict[str, str]],
    crates: dict[str, dict[str, str]],
    caches: dict[str, Cache],
    required: dict[str, set[str]],
) -> None:
    directs = {
        arm: test_command([mapping["lea"]], filters=[CARD_TESTS["lea"]], exact=True)
        for arm, mapping in mounts.items()
    }
    multis = {
        arm: multi_test(mapping, mounts["candidate"]) for arm, mapping in mounts.items()
    }
    # Alternate which layout and profile goes first under shared load.
    arms = [
        ("base", False),
        ("candidate", False),
        ("base", True),
        ("candidate", True),
    ]
    for cohort in range(1, 4):
        order = arms if cohort % 2 else list(reversed(arms))
        counts: set[int | None] = set()
        for arm, off in order:
            index = cohort + (3 if off else 0)
            with worktree(repo, trees[arm][index], receipt.revisions[arm]) as tree:
                for sample in cohort_edits(
                    caches[arm],
                    tree,
                    cohort,
                    arm,
                    off=off,
                    directed=directs[arm],
                    multi=multis[arm],
                    crates=crates[arm],
                    required=required[arm],
                ):
                    record_sample(output, receipt, sample)
                    if sample.case == "multi_set_edit":
                        counts.add(sample.tests_passed)
        if len(counts) != 1:
            raise RuntimeError(f"cohort {cohort} ran different tests: {counts}")

    for arm, revision in receipt.revisions.items():
        with worktree(repo, trees[arm][7], revision) as tree:
            set_edits(
                caches[arm],
                tree,
                arm,
                mounts[arm],
                crates[arm],
                required[arm],
                output,
                receipt,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base", required=True, help="baseline with a monolithic card test root"
    )
    parser.add_argument(
        "--candidate", required=True, help="revision with split card and test crates"
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON receipt path")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    compare(repo, args.base, args.candidate, output)


if __name__ == "__main__":
    main()
