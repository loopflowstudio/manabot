"""Measure Rust rebuilds across revisions, profiles and fresh worktrees.

Every comparison uses the installed checkout hook and the machine's Cargo
cache. A card edit changes one text box in a set's data file.
"""

import argparse
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import tomllib
from typing import TypedDict

if __package__:
    from . import card_tests
else:
    import card_tests

CARGO_WORKSPACE = card_tests.CARGO_WORKSPACE
CARDS = card_tests.CARD_PACKAGE
STATE_SOURCE = "managym/state/src/card.rs"
FLOW_SOURCE = "managym/src/flow/game.rs"
AGENT_SOURCE = "managym/src/agent/observation_encoder.rs"
BINDINGS_SOURCE = "managym/src/python/bindings.rs"
CARD_TESTS = {
    "lea": "lea::ancestral_recall_draws_three_for_the_target_player",
    "vow": "scryfall::every_vow_definition_is_in_the_vow_booster_pool",
    "sos": "sos::sanar_makes_treasure_after_an_instant_and_wild_idea_finds_one",
    "fra": "fra::prepared_insets_cast_from_exile",
    "fdn": "fdn::kellan_upgrades_replace_types_keep_trigger_and_pay_real_costs",
    "tla": "tla::aangs_iceberg_exiles_until_it_leaves_and_scries_only_if_sacrificed",
}
CARGO_FLAGS = [
    "--locked",
    "--timings",
    "--message-format=json",
]
TEST = ["cargo", "test", *CARGO_FLAGS, "-p", CARDS]
CHECK = ["cargo", "check", *CARGO_FLAGS, "-p"]
BUILD = ["cargo", "build", *CARGO_FLAGS, "-p", "managym", "--lib"]
SUITE = ["cargo", "test", *CARGO_FLAGS, "--workspace", "--no-run"]
TEXT_BOX = re.compile(r'("text_box": "(?:[^"\\]|\\.)*)"')
STATE_DECLARATION = "pub enum CardType {"
CARGO_JOBS = 2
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


def command_result(
    command: list[str], *, cwd: Path, env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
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
    return result


def run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> str:
    return command_result(command, cwd=cwd, env=env).stdout.strip()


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


def card_source(set_code: str) -> str:
    return f"managym/cards/data/{set_code}.json"


def edit_source(tree: Path, path: str, label: str) -> None:
    original = run(["git", "show", f"HEAD:{path}"], cwd=tree)
    if path == STATE_SOURCE:
        if original.count(STATE_DECLARATION) != 1:
            raise RuntimeError(f"expected one CardType declaration in {path}")
        edited = original.replace(STATE_DECLARATION, f"// {label}\n{STATE_DECLARATION}")
    elif path.startswith("managym/cards/data/"):
        # The first card with a text box; in lea.json that is Ancestral Recall.
        edited, count = TEXT_BOX.subn(
            lambda match: f'{match[1]} ({label})"', original, count=1
        )
        if count != 1:
            raise RuntimeError(f"no card text box in {path}")
    else:
        edited = f"{original}\n\n// {label}"
    (tree / path).write_text(edited + "\n")


def test_mounts(tree: Path) -> dict[str, str]:
    return card_tests.card_test_ownership(tree).behavior_owners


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


def verify_test_inventory(
    tree: Path, command: list[str], mounts: dict[str, str], env: dict[str, str]
) -> None:
    # Timed Cargo tests produce artifact freshness evidence. List the already
    # built tests afterward with the same profile overrides and target directory.
    targets = [value for flag, value in zip(command, command[1:]) if flag == "--test"]
    if "--exact" in command:
        module = command[command.index("--") + 1].partition("::")[0]
        selections = (card_tests.CardTestSelection(mounts[module], (module,)),)
    else:
        selections = tuple(
            card_tests.CardTestSelection(
                target,
                tuple(module for module, owner in mounts.items() if owner == target),
                whole=True,
            )
            for target in targets
        )
    config = tuple(
        arg
        for flag, value in zip(command, command[1:])
        if flag == "--config"
        for arg in (flag, value)
    )
    listing = subprocess.check_output(
        (*card_tests.card_command("list", selections), *config),
        cwd=tree / CARGO_WORKSPACE,
        env=env,
    )
    card_tests.require_card_tests(card_tests.nextest_tests(listing), selections)


def checked_test_count(
    tree: Path,
    command: list[str],
    stdout: str,
    mounts: dict[str, str] | None,
    env: dict[str, str],
) -> int | None:
    if command[1] != "test" or "--no-run" in command:
        return None
    if mounts is not None:
        verify_test_inventory(tree, command, mounts, env)
    return test_count(command, stdout)


def cargo_artifacts(
    tree: Path, stdout: str, *, local_only: bool = True
) -> list[Artifact]:
    artifacts: list[Artifact] = []
    for line in stdout.splitlines():
        if not line.startswith('{"reason":'):
            continue
        event = json.loads(line)
        if event["reason"] != "compiler-artifact":
            continue
        manifest = Path(event["manifest_path"])
        if manifest.is_relative_to(tree):
            manifest = manifest.relative_to(tree)
        elif local_only:
            continue
        artifacts.append(
            {
                "manifest": str(manifest),
                "target": event["target"]["name"],
                "kinds": event["target"]["kind"],
                "features": event["features"],
                "fresh": event["fresh"],
            }
        )
    return artifacts


def cargo_timing_units(timing: Path) -> list[TimingUnit]:
    match = TIMING_UNITS.search(timing.read_text())
    if match is None:
        raise RuntimeError(f"Cargo unit timings missing from {timing}")
    units: list[TimingUnit] = json.loads(match[1])
    return units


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


def write_receipt(output: Path, receipt: dict[str, object]) -> None:
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(output)


def incremental_targets(target: Path) -> list[str]:
    return sorted(
        {path.name.split("-", 1)[0] for path in (target / "incremental").glob("*-*")}
    )


class CommandUsage(TypedDict):
    wall_seconds: float
    cpu_seconds: float
    peak_rss_bytes: int
    load_before: tuple[float, float, float]
    load_after: tuple[float, float, float]


def time_command(
    command: list[str], *, cwd: Path, env: dict[str, str] | None = None
) -> tuple[str, CommandUsage]:
    mac = sys.platform == "darwin"
    options = ["-lp"] if mac else ["-f", "resource %U %S %M"]
    load_before = os.getloadavg()
    start = perf_counter()
    result = command_result(["/usr/bin/time", *options, *command], cwd=cwd, env=env)
    wall = perf_counter() - start
    load_after = os.getloadavg()
    pattern = (
        r"^user (\S+)\nsys (\S+)\n\s*(\d+)\s+maximum resident set size"
        if mac
        else r"^resource (\S+) (\S+) (\d+)$"
    )
    usage = re.search(pattern, result.stderr, re.MULTILINE)
    if usage is None:
        raise RuntimeError("time did not report CPU and peak RSS")
    return result.stdout, CommandUsage(
        wall_seconds=wall,
        cpu_seconds=float(usage[1]) + float(usage[2]),
        peak_rss_bytes=int(usage[3]) * (1 if mac else 1024),
        load_before=load_before,
        load_after=load_after,
    )


class SeedRecord(TypedDict):
    target: str
    source: str
    commit: str | None


@dataclass(frozen=True)
class MachineCache:
    listed: bool
    loaded: bool
    pid: int | None
    rust_hits: int
    rust_misses: int
    bytes_used: int | None
    capacity_bytes: int | None


def machine_cache(tree: Path, hook: Path, seed: SeedRecord | None) -> MachineCache:
    result = json.loads(run([sys.executable, str(hook), "status", "--json"], cwd=tree))
    if result["seed"] != seed:
        raise RuntimeError(
            "cache status and the benchmark target disagree about the seed"
        )
    stats = result["stats"] or {}
    counts = stats.get("stats", {})
    return MachineCache(
        listed=str(tree) in result["listed_roots"],
        loaded=str(tree) in result["loaded_roots"],
        pid=result["daemon"]["pid"] if result["daemon"] else None,
        rust_hits=counts.get("cache_hits", {}).get("counts", {}).get("Rust", 0),
        rust_misses=counts.get("cache_misses", {}).get("counts", {}).get("Rust", 0),
        bytes_used=stats.get("cache_size"),
        capacity_bytes=stats.get("max_cache_size"),
    )


def rust_cache_delta(
    before: MachineCache, after: MachineCache
) -> dict[str, int] | None:
    # Registration may stop the daemon. Its successor starts from zero.
    if after.pid is None or before.pid not in (None, after.pid):
        return None
    return {
        "hits": after.rust_hits - before.rust_hits,
        "misses": after.rust_misses - before.rust_misses,
    }


@dataclass(frozen=True)
class WorktreeCheckout:
    tree: Path
    target: Path
    seed: SeedRecord | None
    checkout_command: list[str]
    checkout: CommandUsage


class BuildUsage(TypedDict):
    cargo: CommandUsage
    target_allocated_bytes: int
    cache_before_cargo: dict[str, object]
    cache_after_cargo: dict[str, object]
    shared_rust_cache_delta: dict[str, int] | None


class WorktreeBuild(BuildUsage):
    tests_passed: int | None
    cargo_artifacts: dict[str, int]
    local_artifacts: list[Artifact]


@dataclass(frozen=True)
class MeasuredBuild:
    stdout: str
    timing: Path
    usage: BuildUsage


@contextmanager
def benchmark_checkout(
    repo: Path,
    tree: Path,
    revision: str,
    *,
    cold_hooks: Path | None = None,
) -> Iterator[WorktreeCheckout]:
    add = ["git", "worktree", "add", "--detach", str(tree), revision]
    if cold_hooks is not None:
        add[1:1] = ["-c", f"core.hooksPath={cold_hooks}"]
    target = tree / CARGO_WORKSPACE / "target"
    try:
        _, checkout = time_command(add, cwd=repo)
        marker = target / ".loopflow-seed"
        seed: SeedRecord | None = (
            json.loads(marker.read_text()) if marker.is_file() else None
        )
        if cold_hooks is None:
            if seed is None or seed["target"] != target.relative_to(tree).as_posix():
                raise RuntimeError(f"post-checkout did not seed {target}")
        elif target.exists():
            raise RuntimeError(f"cold checkout already has {target}")
        metadata = card_tests.cargo_metadata(tree, env=worktree_build_env())
        cargo_target = Path(metadata["target_directory"]).resolve()
        if cargo_target != target.resolve():
            arm = "seeded" if cold_hooks is None else "cold"
            raise RuntimeError(
                f"{arm} cohort unavailable: Cargo uses {cargo_target}, expected {target}"
            )
        yield WorktreeCheckout(tree, target, seed, add, checkout)
    finally:
        if (tree / ".git").is_file():
            run(["git", "worktree", "remove", "--force", str(tree)], cwd=repo)


def worktree_build_env() -> dict[str, str]:
    env = {**os.environ, "CARGO_BUILD_JOBS": str(CARGO_JOBS)}
    for name in (
        "CARGO_BUILD_BUILD_DIR",
        "CARGO_INCREMENTAL",
        "CARGO_PROFILE_TEST_INCREMENTAL",
    ):
        env.pop(name, None)
    return env


def measure_registered_build(
    checkout: WorktreeCheckout,
    hook: Path,
    command: list[str],
    *,
    env: dict[str, str],
) -> MeasuredBuild:
    tree, target, seed = checkout.tree, checkout.target, checkout.seed
    timing = target / "cargo-timings/cargo-timing.html"
    timing.unlink(missing_ok=True)
    before = machine_cache(tree, hook, seed)
    stdout, cargo = time_command(command, cwd=tree / CARGO_WORKSPACE, env=env)
    if not timing.is_file():
        raise RuntimeError(f"Cargo did not report timings in {target}")
    after = machine_cache(tree, hook, seed)
    if not before.listed or not after.loaded:
        raise RuntimeError("checkout registration was not loaded by the serving cache")
    target_kib = int(run(["du", "-sk", "."], cwd=target).split()[0])
    return MeasuredBuild(
        stdout,
        timing,
        BuildUsage(
            cargo=cargo,
            target_allocated_bytes=target_kib * 1024,
            cache_before_cargo=asdict(before),
            cache_after_cargo=asdict(after),
            shared_rust_cache_delta=rust_cache_delta(before, after),
        ),
    )


def worktree_build(
    checkout: WorktreeCheckout,
    hook: Path,
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    mounts: dict[str, str] | None = None,
) -> WorktreeBuild:
    env = worktree_build_env() if env is None else env
    build = measure_registered_build(checkout, hook, command, env=env)
    artifacts = cargo_artifacts(checkout.tree, build.stdout, local_only=False)
    fresh = sum(artifact["fresh"] for artifact in artifacts)
    return WorktreeBuild(
        **build.usage,
        tests_passed=checked_test_count(
            checkout.tree, command, build.stdout, mounts, env
        ),
        cargo_artifacts={"fresh": fresh, "compiled": len(artifacts) - fresh},
        local_artifacts=[
            artifact
            for artifact in artifacts
            if not Path(artifact["manifest"]).is_absolute()
        ],
    )


def checkout_hook(repo: Path) -> Path:
    git_dir = run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"], cwd=repo
    )
    return Path(git_dir) / "hooks/loopflow-build-cache.py"


def checkout_header(benchmark: Benchmark, hook: Path) -> dict[str, object]:
    return {
        **asdict(benchmark),
        "hook_sha256": hashlib.sha256(hook.read_bytes()).hexdigest(),
    }


def register_only_hook(hooks: Path, hook: Path) -> Path:
    hooks.mkdir()
    register = shlex.join([sys.executable, str(hook), "register"])
    post_checkout = hooks / "post-checkout"
    post_checkout.write_text(f"#!/bin/sh\nexec {register}\n")
    post_checkout.chmod(0o700)
    return hooks


def compare_worktrees(repo: Path, revision: str, output: Path) -> None:
    receipt = benchmark(repo, pinned_sccache(), {"source": revision})
    revision = receipt.revisions["source"]
    hook = checkout_hook(repo)
    edit = STATE_CARD_EDIT
    samples: list[dict[str, object]] = []
    with TemporaryDirectory(prefix="worktree-bench-", dir=repo.parent) as temporary:
        root = Path(temporary).resolve()
        # Both arms register at checkout. Only the ordinary hook seeds.
        hooks = register_only_hook(root / "cold-hooks", hook)
        for cohort in range(1, 4):
            order = ("seeded", "cold") if cohort % 2 else ("cold", "seeded")
            for arm in order:
                tree = root / f"{cohort}-{arm}"
                with benchmark_checkout(
                    repo, tree, revision, cold_hooks=hooks if arm == "cold" else None
                ) as checkout:
                    mounts = test_mounts(tree)
                    command = test_profile_command(mounts, edit, incremental=False)
                    edit_started = perf_counter()
                    for path in edit.paths:
                        edit_source(
                            tree, path, f"worktree benchmark {cohort} {edit.name}"
                        )
                    edit_wall = perf_counter() - edit_started
                    build = worktree_build(checkout, hook, command, mounts=mounts)
                    wall = (
                        checkout.checkout["wall_seconds"]
                        + edit_wall
                        + build["cargo"]["wall_seconds"]
                    )
                    samples.append(
                        {
                            "cohort": cohort,
                            "arm": arm,
                            "edit": edit.name,
                            "edited_paths": edit.paths,
                            "edit_wall_seconds": edit_wall,
                            "checkout_command": checkout.checkout_command,
                            "test_command": command,
                            "checkout": checkout.checkout,
                            **build,
                            "seed": checkout.seed,
                            "checkout_to_passing_test_seconds": wall,
                        }
                    )
                write_receipt(
                    output, {**checkout_header(receipt, hook), "samples": samples}
                )
                print(f"{cohort} {arm}: {wall:.2f}s", flush=True)


@dataclass(frozen=True)
class TestEdit:
    name: str
    set_code: str
    paths: tuple[str, ...] = ()


STATE_CARD_EDIT = TestEdit("state_card", "tla", (STATE_SOURCE, card_source("tla")))
TEST_EDITS = (
    STATE_CARD_EDIT,
    TestEdit("flow_card", "tla", (FLOW_SOURCE, card_source("tla"))),
    TestEdit("card_tla", "tla", (card_source("tla"),)),
    TestEdit("card_lea", "lea", (card_source("lea"),)),
    TestEdit("agent_python", "lea", (AGENT_SOURCE, BINDINGS_SOURCE)),
    TestEdit("unedited", "lea"),
)


def test_profile_command(
    mounts: dict[str, str], edit: TestEdit, *, incremental: bool
) -> list[str]:
    command = test_command(
        [mounts[edit.set_code]], filters=[CARD_TESTS[edit.set_code]], exact=True
    )
    if incremental:
        command[2:2] = ["--config", "profile.test.incremental=true"]
    return command


def profile_builds(
    checkout: WorktreeCheckout, hook: Path, edit: TestEdit, cohort: int, arm: str
) -> Iterator[dict[str, object]]:
    tree, target = checkout.tree, checkout.target
    incremental_dir = target / "debug/incremental"
    if incremental_dir.exists():
        raise RuntimeError(
            f"checkout already has incremental state in {incremental_dir}"
        )
    mounts = test_mounts(tree)
    command = test_profile_command(mounts, edit, incremental=arm == "incremental")
    steps = [("first_test", command)]
    if edit.name == "state_card":
        steps.append(("repeat_test", command))
    if edit.name == "unedited":
        # Match the engine features in the card test when checking artifact reuse.
        steps.append(("dev_build", [*BUILD, "--features", "fixtures"]))
    if edit.name == "agent_python":
        steps.append(
            ("python_dev_check", [*CHECK, "managym", "--lib", "--features", "python"])
        )
    for step, cargo in steps:
        if step in ("first_test", "repeat_test"):
            for path in edit.paths:
                edit_source(
                    tree, path, f"profile benchmark {cohort} {edit.name} {step}"
                )
        build = worktree_build(checkout, hook, cargo, mounts=mounts)
        targets = incremental_targets(target / "debug")
        incremental_bytes = (
            int(run(["du", "-sk", "."], cwd=incremental_dir).split()[0]) * 1024
            if incremental_dir.is_dir()
            else 0
        )
        engine_incremental = "managym_engine" in targets
        if step == "first_test" and engine_incremental != (arm == "incremental"):
            raise RuntimeError(f"{arm}: unexpected engine incremental state")
        yield {
            "cohort": cohort,
            "arm": arm,
            "edit": edit.name,
            "edited_paths": edit.paths,
            "step": step,
            "command": cargo,
            **build,
            "incremental_bytes": incremental_bytes,
            "incremental_targets": targets,
            "seed": checkout.seed,
            "checkout": checkout.checkout,
        }
        print(
            f"{edit.name} {cohort} {arm} {step}: {build['cargo']['wall_seconds']:.2f}s",
            flush=True,
        )


def compare_test_profiles(
    repo: Path, revision: str, output: Path, *, edits: tuple[TestEdit, ...] = TEST_EDITS
) -> None:
    receipt = benchmark(repo, pinned_sccache(), {"source": revision})
    revision = receipt.revisions["source"]
    hook = checkout_hook(repo)
    samples: list[dict[str, object]] = []
    header = checkout_header(receipt, hook)
    with TemporaryDirectory(prefix="test-profile-bench-", dir=repo.parent) as tmp:
        root = Path(tmp).resolve()
        for edit in edits:
            for cohort in range(1, 4):
                arms = ("current", "incremental")
                for arm in arms if cohort % 2 else reversed(arms):
                    tree = root / f"{edit.name}-{cohort}-{arm}"
                    with benchmark_checkout(repo, tree, revision) as checkout:
                        for sample in profile_builds(checkout, hook, edit, cohort, arm):
                            samples.append(sample)
                            write_receipt(output, {**header, "samples": samples})


def measure_extension(
    checkout: WorktreeCheckout, hook: Path, command: list[str], env: dict[str, str]
) -> dict[str, object]:
    build = measure_registered_build(checkout, hook, command, env=env)
    return {
        **build.usage,
        "cargo_units": cargo_timing_units(build.timing),
    }


def compare_python_split(repo: Path, base: str, candidate: str, output: Path) -> None:
    receipt = benchmark(repo, pinned_sccache(), {"base": base, "candidate": candidate})
    hook = checkout_hook(repo)
    env = worktree_build_env()
    if not env.get("VIRTUAL_ENV"):
        raise RuntimeError("activate a Python 3.13 environment with maturin")
    env["PYO3_PYTHON"] = str(Path(env["VIRTUAL_ENV"]).absolute() / "bin/python")
    check = [*CHECK, "managym", "--lib", "--features", "python"]
    develop = [
        "maturin",
        "develop",
        "--skip-install",
        "--locked",
        "--features",
        "python",
        "--timings",
    ]
    state_card = STATE_CARD_EDIT
    samples: list[dict[str, object]] = []
    header = checkout_header(receipt, hook)

    def add_sample(
        checkout: WorktreeCheckout,
        cohort: int,
        arm: str,
        step: str,
        command: list[str],
        build: Mapping[str, object],
    ) -> None:
        samples.append(
            {
                "cohort": cohort,
                "arm": arm,
                "step": step,
                "command": command,
                "seed": checkout.seed,
                "checkout": checkout.checkout,
                **build,
            }
        )
        write_receipt(output, {**header, "samples": samples})
        print(f"{cohort} {arm} {step}: {build['cargo']}", flush=True)

    with TemporaryDirectory(prefix="python-split-bench-", dir=repo.parent) as tmp:
        root = Path(tmp).resolve()
        with ExitStack() as stack:
            checkouts = {
                arm: stack.enter_context(benchmark_checkout(repo, root / arm, ref))
                for arm, ref in receipt.revisions.items()
            }
            # Cohort zero warms both commands before timing the same binding edit.
            for cohort in range(4):
                order = (
                    reversed(checkouts)
                    if cohort and cohort % 2 == 0
                    else iter(checkouts)
                )
                for arm in order:
                    checkout = checkouts[arm]
                    if cohort:
                        edit_source(
                            checkout.tree, BINDINGS_SOURCE, f"binding probe {cohort}"
                        )
                    add_sample(
                        checkout,
                        cohort,
                        arm,
                        "bindings_check" if cohort else "check_setup",
                        check,
                        worktree_build(checkout, hook, check, env=env),
                    )
                    add_sample(
                        checkout,
                        cohort,
                        arm,
                        "bindings_develop" if cohort else "develop_setup",
                        develop,
                        measure_extension(checkout, hook, develop, env),
                    )

        for cohort in range(1, 4):
            arms = receipt.revisions
            for arm in tuple(arms) if cohort % 2 else reversed(arms):
                with benchmark_checkout(
                    repo, root / f"state-{cohort}-{arm}", arms[arm]
                ) as checkout:
                    for path in state_card.paths:
                        edit_source(checkout.tree, path, f"state probe {cohort}")
                    mounts = test_mounts(checkout.tree)
                    command = test_profile_command(
                        mounts, state_card, incremental=False
                    )
                    add_sample(
                        checkout,
                        cohort,
                        arm,
                        "state_card",
                        command,
                        worktree_build(checkout, hook, command, mounts=mounts),
                    )


def compare_cold_workspace(repo: Path, base: str, candidate: str, output: Path) -> None:
    receipt = benchmark(repo, pinned_sccache(), {"base": base, "candidate": candidate})
    hook = checkout_hook(repo)
    samples: list[dict[str, object]] = []
    header = checkout_header(receipt, hook)
    with TemporaryDirectory(prefix="workspace-build-bench-", dir=repo.parent) as tmp:
        root = Path(tmp).resolve()
        hooks = register_only_hook(root / "cold-hooks", hook)
        for arm, ref in receipt.revisions.items():
            with benchmark_checkout(
                repo, root / arm, ref, cold_hooks=hooks
            ) as checkout:
                build = worktree_build(checkout, hook, SUITE)
                samples.append(
                    {
                        "arm": arm,
                        "step": "cold_workspace",
                        "command": SUITE,
                        "seed": checkout.seed,
                        "checkout": checkout.checkout,
                        **build,
                    }
                )
                print(
                    f"{arm} cold workspace: {build['cargo']['wall_seconds']:.2f}s",
                    flush=True,
                )
                write_receipt(output, {**header, "samples": samples})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", help="baseline revision")
    parser.add_argument("--candidate", help="revision compared with --base")
    parser.add_argument(
        "--worktrees", metavar="REVISION", help="compare seeded and cold checkouts"
    )
    parser.add_argument(
        "--test-profiles", metavar="REVISION", help="compare test incremental builds"
    )
    revisions_only = parser.add_mutually_exclusive_group()
    revisions_only.add_argument(
        "--python-split",
        action="store_true",
        help="compare the Python crate boundary with --base and --candidate",
    )
    revisions_only.add_argument(
        "--cold-workspace",
        action="store_true",
        help="compile workspace tests in empty targets with --base and --candidate",
    )
    parser.add_argument("--output", type=Path, required=True, help="JSON receipt path")
    args = parser.parse_args()
    modes = sum(bool(mode) for mode in (args.worktrees, args.test_profiles, args.base))
    if (
        modes != 1
        or bool(args.base) != bool(args.candidate)
        or bool(args.base) != (args.python_split or args.cold_workspace)
    ):
        parser.error(
            "pass --worktrees, --test-profiles, or --python-split or --cold-workspace "
            "with --base and --candidate"
        )
    output = args.output.resolve()
    if output.exists():
        parser.error(f"output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    repo = Path(__file__).resolve().parents[1]
    if args.worktrees:
        compare_worktrees(repo, args.worktrees, output)
    elif args.test_profiles:
        compare_test_profiles(repo, args.test_profiles, output)
    elif args.python_split:
        compare_python_split(repo, args.base, args.candidate, output)
    else:
        compare_cold_workspace(repo, args.base, args.candidate, output)


if __name__ == "__main__":
    main()
