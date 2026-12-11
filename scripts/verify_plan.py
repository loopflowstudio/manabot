"""Run focused checks for a checkout diff and record a passing run."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict, dataclass, field, replace
import fcntl
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import re
import shlex
from shutil import which
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import tomllib
from typing import Literal
from xml.etree import ElementTree

if __package__:
    from . import card_tests
    from .build_managym_extension import install_extension_from_wheel
else:
    from build_managym_extension import install_extension_from_wheel
    import card_tests


CARGO_CWD = card_tests.CARGO_WORKSPACE.as_posix()


@dataclass(frozen=True)
class Command:
    cwd: str
    argv: tuple[str, ...]

    def with_args(self, *args: str) -> Command:
        return replace(self, argv=(*self.argv, *args))


def run_command(root: Path, command: Command, env: dict[str, str]) -> None:
    argv = shlex.join(command.argv)
    print(f"(cd {shlex.quote(command.cwd)} && {argv})", flush=True)
    subprocess.run(command.argv, cwd=root / command.cwd, env=env, check=True)


@dataclass(frozen=True)
class RustCheck:
    package: str
    target: tuple[str, ...]
    filterset: str | None = None
    # An empty tuple requires a pass from the binary without naming a test.
    required_tests: dict[str, tuple[str, ...]] = field(default_factory=dict, hash=False)
    features: tuple[str, ...] = ()

    def command(self) -> Command:
        return Command(
            CARGO_CWD,
            card_tests.nextest_command(
                "run",
                self.package,
                self.target,
                self.filterset,
                features=self.features,
            ),
        )


@dataclass(frozen=True)
class CardCheck:
    selections: tuple[card_tests.CardTestSelection, ...]

    def command(self) -> Command:
        return Command(CARGO_CWD, card_tests.card_command("run", self.selections))


@dataclass(frozen=True)
class VerificationPlan:
    changed: tuple[str, ...]
    gate_jobs: dict[str, tuple[str, ...]]
    rust: tuple[RustCheck | CardCheck, ...]
    python: tuple[str, ...]
    cargo_metadata: Command | None = None

    def extension_command(self) -> Command | None:
        if PYTHON_WITHOUT_EXTENSION.issuperset(self.python):
            return None
        return Command(
            CARGO_CWD,
            (
                "uv",
                "run",
                "--no-sync",
                "--project",
                "..",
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
                "Cargo.toml",
                "--features",
                "python",
            ),
        )

    def python_command(self) -> Command:
        return Command(
            ".",
            (
                sys.executable,
                "-m",
                "pytest",
                "-o",
                "addopts=",
                "-o",
                "junit_family=xunit1",
                "-q",
                *self.python,
            ),
        )


PythonOutcome = Literal["passed", "skipped", "no-tests"]


@dataclass(frozen=True)
class ExecutedChecks:
    commands: list[Command]
    python_files: dict[str, PythonOutcome]


def rust_binary(name: str) -> RustCheck:
    return RustCheck("managym", ("--test", name), f"binary(={name})")


def rules_test(name: str) -> RustCheck:
    return RustCheck(
        "managym",
        ("--test", "rules_tests"),
        f"test(={name})",
        {"managym::rules_tests": (name,)},
    )


def engine_tests(filterset: str, *, required_tests: tuple[str, ...] = ()) -> RustCheck:
    return RustCheck(
        "managym-engine",
        ("--lib",),
        filterset,
        {"managym-engine": required_tests} if required_tests else {},
    )


ALLOCATION_TEST = "content_pack_clone_allocations_do_not_scale_with_definition_bytes"
FOOTPRINT_TEST = "tests::bank_admission_includes_both_roots_and_inline_storage"
FOOTPRINT_EXAMPLE = "bench_footprint"
CURATED_EXAMPLE_INPUTS = "managym/examples/curated"
CURATED_EXAMPLES = {"bench_search", "bench_layers"}
WORKSPACE_MANIFEST = Path(CARGO_CWD) / "Cargo.toml"


@dataclass(frozen=True)
class RustTestTarget:
    kind: Literal["test", "example"]
    target: str
    # Shared benchmark files can belong to multiple targets. Inputs with an
    # ordinary rules or Python route go in shared_inputs so both routes run.
    inputs: tuple[str, ...]
    features: tuple[str, ...]
    required_tests: tuple[str, ...] = ()
    shared_inputs: tuple[str, ...] = ()

    def binary_id(self) -> str:
        prefix = "example/" if self.kind == "example" else ""
        return f"managym::{prefix}{self.target}"


ALLOCATION_TARGET = RustTestTarget(
    "test",
    "content_pack_clone_allocations",
    inputs=("managym/tests/content_pack_clone_allocations.rs",),
    features=("benchmark",),
    required_tests=(ALLOCATION_TEST,),
    shared_inputs=(
        "managym/src/flow/game.rs",
        "managym/state/src/game_object.rs",
        "managym/src/allocator.rs",
    ),
)


def tested_examples(
    root: Path, metadata: card_tests.CargoMetadata
) -> tuple[RustTestTarget, ...]:
    examples = []
    for target in card_tests.tested_targets(
        metadata, root / WORKSPACE_MANIFEST, "example"
    ):
        name = target["name"]
        source = Path(os.path.normpath(target["src_path"])).relative_to(root)
        inputs = (source.as_posix(),)
        if name in CURATED_EXAMPLES:
            inputs += (CURATED_EXAMPLE_INPUTS,)
        examples.append(
            RustTestTarget(
                "example",
                name,
                inputs,
                tuple(target.get("required-features", ())),
                required_tests=(FOOTPRINT_TEST,) if name == FOOTPRINT_EXAMPLE else (),
            )
        )
    return tuple(examples)


def target_check(targets: tuple[RustTestTarget, ...]) -> RustCheck:
    return RustCheck(
        "managym",
        tuple(arg for target in targets for arg in (f"--{target.kind}", target.target)),
        required_tests={
            target.binary_id(): target.required_tests for target in targets
        },
        features=tuple(
            sorted({feature for target in targets for feature in target.features})
        ),
    )


def require_footprint(examples: tuple[RustTestTarget, ...]) -> None:
    if not any(example.target == FOOTPRINT_EXAMPLE for example in examples):
        raise ValueError(f"Cargo must test {FOOTPRINT_EXAMPLE} with required features")


VECTOR_SLOT_TESTS = (
    "agent::vector_env::tests::slot_load_preserves_write_and_result_order",
    "agent::vector_env::tests::fresh_setups_commit_only_after_admission_and_persist_on_the_slot",
    "agent::vector_env::tests::slot_load_writer_failure_keeps_every_slot_available_for_retry",
    "agent::vector_env::tests::staged_slot_load_rejection_keeps_every_slot_available_for_retry",
)
VECTOR = engine_tests(
    "test(~agent::vector_env::tests::)",
    required_tests=VECTOR_SLOT_TESTS,
)
REPLAY_DIVERGENCE = "agent::env::snapshot::replay::tests::checked_replay_reports_the_first_divergent_boundary"
REPLAY = engine_tests(
    f"test(={REPLAY_DIVERGENCE})", required_tests=(REPLAY_DIVERGENCE,)
)
AGENT_SOURCE = Path("managym/src/agent")
EFFECT_PROJECTION_MODULES = (
    "continuation",
    "effect_execution",
    "record_vocabulary",
    "shared_effects",
)
OBSERVATION_MODULES = (
    "decision_memory",
    "observation",
    "observation_encoder",
    "observation_extents",
    "observation_json",
    "observation_layout",
    "observation_limits",
    "observation_rows",
    "policy_history",
    *EFFECT_PROJECTION_MODULES,
)
OBSERVATION = engine_tests(f"test(/^agent::({'|'.join(OBSERVATION_MODULES)})::/)")
VECTOR_SNAPSHOTS = "tests/env/test_vector_snapshot_slots.py"
GAME_SNAPSHOTS = "tests/env/test_game_snapshot.py"
NATIVE_CAPACITIES = "tests/verify/test_native_buffer_capacities.py"
NAMED_LAYOUT = "tests/env/test_named_observation_layout.py"
OBSERVATION_PYTHON = (NAMED_LAYOUT, NATIVE_CAPACITIES)
BROAD_RUST = (rust_binary("rules_tests"), rust_binary("conformance_tests"), VECTOR)
MODULE_HYGIENE = "tests/infra/test_module_hygiene.py"
PUBLIC_API = "tests/test_public_api_contract.py"
BROAD_PYTHON = (
    VECTOR_SNAPSHOTS,
    "tests/env/test_observation.py",
    "tests/infra/test_ci_selection.py",
    MODULE_HYGIENE,
    "tests/model/test_prepare_rows.py",
    PUBLIC_API,
)
CONTEXT_DOCS = "tests/infra/test_context_docs.py"
RULINGS_CENSUS = "tests/infra/test_rulings_census.py"
EXTERNAL_CENSUS = "tests/infra/test_external_census.py"
JUDGE_QA_CENSUS = "tests/infra/test_judge_qa_census.py"
ORACLE_LEDGER = rules_test(
    "rules::oracle_rulings_ledger::oracle_rulings_ledger_is_valid"
)
ORACLE_INPUTS = {
    "managym/tests/fixtures/oracle_rulings",
    "managym/tests/rules/oracle_rulings_ledger.rs",
}
PRINTING_INPUTS = {"managym/cards/src/printings", "managym/cards/src/printings.rs"}
PRINTING_CHECK = RustCheck(
    "managym-cards",
    ("--lib",),
    "test(printings::tests::printing_records_)",
    {
        "managym-cards": (
            "printings::tests::printing_records_cover_the_catalog_and_all_shards",
        )
    },
)
MECHANIC_LEDGER = RustCheck(
    "managym",
    ("--test", "rules_tests"),
    "test(rules::mechanic_rulings_ledger::)",
    {
        "managym::rules_tests": (
            "rules::mechanic_rulings_ledger::mechanic_rulings_ledger_is_valid",
            "rules::mechanic_rulings_ledger::mechanic_rulings_reject_unknown_fields",
        )
    },
)
MECHANIC_INPUTS = {
    "managym/tests/fixtures/mechanic_rulings",
    "managym/tests/rules/mechanic_rulings_ledger.rs",
}
JUDGE_QA_LEDGER = rules_test("rules::judge_qa_ledger::judge_qa_ledger_is_valid")
CR_CITATIONS = rules_test("rules::cr_citations::cr_citations_are_valid")
ENGINE_DOC = "docs/engine.md"
SNIPPET_TEST = "data_format::engine_doc_json_snippets_parse"
ENGINE_DOC_SNIPPETS = RustCheck(
    "managym-cards",
    ("--test", "catalog"),
    f"test(={SNIPPET_TEST})",
    {"managym-cards::catalog": (SNIPPET_TEST,)},
)
PYTHON_WITHOUT_EXTENSION = {
    CONTEXT_DOCS,
    EXTERNAL_CENSUS,
    JUDGE_QA_CENSUS,
    MODULE_HYGIENE,
    RULINGS_CENSUS,
    "tests/infra/test_ci_selection.py",
    "tests/infra/test_release.py",
    "tests/infra/test_refresh_collation.py",
    "tests/infra/test_verify_plan.py",
}
SCRYFALL_CHECK = "tests/infra/test_check_scryfall.py"
COVERAGE_AUDIT = "tests/infra/test_card_coverage_audit.py"
COLLATION_REFRESH = "tests/infra/test_refresh_collation.py"
PYTHON_CHECKS = {
    "scripts/external_census.py": (EXTERNAL_CENSUS, JUDGE_QA_CENSUS, RULINGS_CENSUS),
    "scripts/judge_qa_census.py": (JUDGE_QA_CENSUS,),
    "scripts/rulings_census.py": (RULINGS_CENSUS,),
    "scripts/cards/coverage.py": (COVERAGE_AUDIT,),
    "scripts/cards/printing_records.py": (
        COVERAGE_AUDIT,
        COLLATION_REFRESH,
        RULINGS_CENSUS,
        SCRYFALL_CHECK,
    ),
    "scripts/cards/refresh_printings.py": (COVERAGE_AUDIT,),
    "scripts/cards/refresh_collation.py": (COLLATION_REFRESH,),
    "managym/cards/tests/cards/check_scryfall.py": (SCRYFALL_CHECK,),
    "managym/tests/fixtures/judge_qa_index.json": (JUDGE_QA_CENSUS,),
    "managym/tests/fixtures/scryfall_exceptions.json": (SCRYFALL_CHECK,),
    "scripts/refresh_card_fixture.py": (SCRYFALL_CHECK,),
    "managym/academy/card_faces.py": (
        SCRYFALL_CHECK,
        "tests/academy/test_card_faces.py",
    ),
    "managym/src/python/bindings.rs": (VECTOR_SNAPSHOTS, GAME_SNAPSHOTS),
    "managym/src/python/layout_bindings.rs": OBSERVATION_PYTHON,
    "manabot/env/observation.py": (
        "tests/env/test_observation.py",
        NAMED_LAYOUT,
        MODULE_HYGIENE,
        PUBLIC_API,
    ),
    "manabot/policy/prepare.py": (
        "tests/model/test_prepare_rows.py",
        "tests/model/test_policy_input_rejection.py",
        MODULE_HYGIENE,
        PUBLIC_API,
    ),
    "scripts/card_tests.py": (
        "tests/infra/test_bench_card_rebuild.py",
        "tests/infra/test_verify_plan.py",
    ),
    "scripts/build_managym_extension.py": ("tests/infra/test_verify_plan.py",),
    "scripts/bench_card_rebuild.py": ("tests/infra/test_bench_card_rebuild.py",),
    "scripts/verify_plan.py": ("tests/infra/test_verify_plan.py",),
    "scripts/release/prepare.py": ("tests/infra/test_release.py",),
    ".github/ci/select-tests.sh": ("tests/infra/test_ci_selection.py",),
}
SHARED_TEST_CONFIG = {
    "managym/Cargo.toml",
    "managym/Cargo.lock",
    "managym/src/Cargo.toml",
    "managym/.config/nextest.toml",
    ".cargo/config.toml",
    ".cargo/config",
    "managym/.cargo/config.toml",
    "managym/.cargo/config",
}


def card_check(
    root: Path,
    paths: list[Path],
    sources: dict[str, Path],
    whole_targets: set[str],
    *,
    all_targets: bool,
) -> CardCheck | None:
    if not (paths or whole_targets or all_targets):
        return None
    ownership = card_tests.card_test_ownership(root, sources)
    if all_targets:
        return CardCheck(ownership.all_selections())
    whole = whole_targets.copy()
    by_source: dict[Path, set[str]] = defaultdict(set)
    for target, source in sources.items():
        by_source[source].add(target)
    modules: dict[str, set[str]] = defaultdict(set)
    for path in paths:
        if root / path in by_source:
            whole.update(by_source[root / path])
            continue
        parts = path.relative_to(card_tests.CARD_ROOT).parts
        if parts[:1] == ("data",) and path.suffix == ".json":
            modules["catalog"].add("data_format")
            if path.name in card_tests.SHARED_DATA:
                whole.update(sources)
            elif owner := ownership.behavior_owners.get(path.stem):
                modules[owner].add(path.stem)
            else:
                whole.add("catalog")
        elif parts in {("Cargo.toml",), ("build.rs",)} or (
            parts[:-1] == ("src",) and path.suffix == ".rs"
        ):
            whole.update(sources)
        elif (
            parts[:-1] == ("tests", "cards")
            and path.suffix == ".rs"
            and (owner := ownership.behavior_owners.get(path.stem))
        ):
            modules[owner].add(path.stem)
        else:
            whole.add("catalog")
    selections = tuple(
        card_tests.CardTestSelection(
            target,
            ownership.modules(target)
            if target in whole
            else tuple(sorted(modules[target])),
            whole=target in whole,
        )
        for target in sorted(whole | modules.keys())
    )
    return CardCheck(selections) if selections else None


def is_rules_input(path: str) -> bool:
    return path.startswith("managym/state/") or (
        path.startswith("managym/src/")
        and path.endswith(".rs")
        and path != "managym/src/extension.rs"
        and not path.startswith(
            ("managym/src/python/", "managym/src/policy_input/", "managym/src/agent/")
        )
    )


def gate_jobs(root: Path, paths: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Return the full CI jobs selected for each path."""
    if not paths:
        return {}
    output = subprocess.check_output(
        ("bash", ".github/ci/select-tests.sh", "--by-path"),
        cwd=root,
        input=b"".join(os.fsencode(path) + b"\0" for path in paths),
    )
    return {
        path: tuple(line.split())
        for path, line in zip(paths, output.decode().splitlines(), strict=True)
    }


def build_plan(root: Path, changed: tuple[str, ...]) -> VerificationPlan:
    rust: set[RustCheck | CardCheck] = set()
    python: set[str] = set()
    cards: list[Path] = []
    card_binaries: set[str] = set()
    unmapped: list[str] = []
    card_sources: dict[str, Path] = {}
    cargo_metadata = None
    shared_test_config = not SHARED_TEST_CONFIG.isdisjoint(changed)
    changed_inputs: dict[str, set[str]] = {}
    for path in changed:
        file = Path(path)
        inputs = {path, *(parent.as_posix() for parent in file.parents)}
        if file.name in {"AGENTS.md", "CLAUDE.md"} or path in {
            "experiments/ledger.tsv",
            "manabot/RESEARCH.md",
        }:
            python.add(CONTEXT_DOCS)
        elif path == ENGINE_DOC:
            python.add(CONTEXT_DOCS)
            rust.add(ENGINE_DOC_SNIPPETS)
            rust.add(CR_CITATIONS)
        elif (
            path.startswith("docs/")
            and path.endswith(".md")
            and path != "docs/experiment-metrics.md"
            and not path.startswith("docs/benchmarks/")
        ) or (path.startswith("managym/") and file.name == "README.md"):
            rust.add(CR_CITATIONS)
        elif not ORACLE_INPUTS.isdisjoint(inputs):
            rust.add(ORACLE_LEDGER)
        elif not MECHANIC_INPUTS.isdisjoint(inputs):
            rust.add(MECHANIC_LEDGER)
        elif path == "managym/tests/fixtures/judge_qa.jsonl":
            rust.add(JUDGE_QA_LEDGER)
            python.add(JUDGE_QA_CENSUS)
        elif path == "managym/tests/fixtures/judge_qa_index.json":
            rust.add(CR_CITATIONS)
            python.add(JUDGE_QA_CENSUS)
        elif path == "managym/tests/rules/judge_qa_ledger.rs":
            rust.add(JUDGE_QA_LEDGER)
        else:
            changed_inputs[path] = inputs
    # Enabling benchmark compiles all of these engine modules together.
    benchmark_paths = {
        path
        for path in changed_inputs
        if re.fullmatch(r"managym/src/benchmark_[^/]*\.rs", path)
    }
    examples: tuple[RustTestTarget, ...] = ()
    if (root / WORKSPACE_MANIFEST).is_file() and (
        shared_test_config
        or any(
            path.endswith(".rs")
            or path.startswith(("managym/state/", "managym/tests/support/"))
            or CURATED_EXAMPLE_INPUTS in changed_inputs[path]
            or (
                Path(path).is_relative_to(card_tests.CARD_ROOT)
                and path not in PYTHON_CHECKS
            )
            for path in changed_inputs
            if path not in ALLOCATION_TARGET.inputs
        )
    ):
        cargo_metadata = Command(CARGO_CWD, card_tests.CARGO_METADATA_ARGS)
        metadata = card_tests.cargo_metadata(root)
        examples = tested_examples(root, metadata)
        card_sources = card_tests.card_test_sources(root, metadata=metadata)
    targets = (ALLOCATION_TARGET, *examples)
    target_inputs = {path for target in targets for path in target.inputs}
    ordinary_paths = tuple(
        path
        for path, inputs in changed_inputs.items()
        if path not in benchmark_paths and target_inputs.isdisjoint(inputs)
    )
    all_card_targets = shared_test_config or any(
        path.startswith("managym/tests/support/") or is_rules_input(path)
        for path in ordinary_paths
    )
    active_roots = set(card_sources.values())
    for path in ordinary_paths:
        file = Path(path)
        if not PRINTING_INPUTS.isdisjoint(changed_inputs[path]):
            rust.update((PRINTING_CHECK, ORACLE_LEDGER))
        if path in PYTHON_CHECKS:
            python.update(PYTHON_CHECKS[path])
        elif file.parent == Path("managym/tests/fixtures/scryfall_cards"):
            rust.add(rust_binary("conformance_tests"))
            python.add(SCRYFALL_CHECK)
        elif file.is_relative_to(card_tests.CARD_ROOT) or root / file in active_roots:
            cards.append(file)
        elif path in {
            "managym/src/agent/vector_env.rs",
            "managym/src/agent/vector_env/slots.rs",
            "managym/src/python/vector_env_bindings.rs",
        }:
            rust.add(VECTOR)
            python.update((VECTOR_SNAPSHOTS, NATIVE_CAPACITIES))
        elif path in {
            "managym/src/agent/env/snapshot.rs",
            "managym/src/agent/env/snapshot/replay.rs",
            "managym/src/python/snapshot_bindings.rs",
        }:
            rust.add(REPLAY)
            python.add(GAME_SNAPSHOTS)
        elif (
            file.parent == AGENT_SOURCE
            and file.suffix == ".rs"
            and file.stem in OBSERVATION_MODULES
        ):
            rust.add(OBSERVATION)
            card_binaries.add("observability")
            python.update(OBSERVATION_PYTHON)
            if file.stem in EFFECT_PROJECTION_MODULES:
                python.update(
                    (
                        "tests/model/test_effect_vocabulary.py",
                        "tests/model/test_admission.py",
                    )
                )
        elif path.startswith("managym/tests/rules/"):
            rust.add(rust_binary("rules_tests"))
        elif re.fullmatch(r"managym/tests/\w+\.rs", path) and (root / path).is_file():
            rust.add(rust_binary(file.stem))
        elif (
            path.startswith("tests/")
            and re.fullmatch(r"test_.*\.py", file.name)
            and (root / path).is_file()
        ):
            python.add(path)
        else:
            unmapped.append(path)

    inputs = {item for ancestors in changed_inputs.values() for item in ancestors}
    selected_targets = tuple(
        target
        for target in targets
        if shared_test_config
        or (
            benchmark_paths
            and target.kind == "example"
            and "benchmark" in target.features
        )
        or not inputs.isdisjoint(target.inputs)
        or not inputs.isdisjoint(target.shared_inputs)
    )
    if ordinary_examples := tuple(
        target for target in selected_targets if not target.features
    ):
        rust.add(target_check(ordinary_examples))
    if feature_targets := tuple(
        target for target in selected_targets if target.features
    ):
        if shared_test_config:
            require_footprint(feature_targets)
        rust.add(target_check(feature_targets))
    jobs_by_path = gate_jobs(root, changed)
    selected_jobs = {job for path in unmapped for job in jobs_by_path[path]}
    if "rust" in selected_jobs:
        rust.update(BROAD_RUST)
    if selected_jobs & {"python_unit", "integration"}:
        python.update(BROAD_PYTHON)
    elif selected_jobs & {"academy_integration", "protocol_v1"}:
        python.add(MODULE_HYGIENE)
    if check := card_check(
        root, cards, card_sources, card_binaries, all_targets=all_card_targets
    ):
        rust.add(check)
    return VerificationPlan(
        changed,
        jobs_by_path,
        tuple(sorted(rust, key=lambda check: check.command().argv)),
        tuple(sorted(python)),
        cargo_metadata,
    )


def git(root: Path, *args: str) -> bytes:
    return subprocess.check_output(("git", *args), cwd=root)


def git_paths(result: bytes) -> set[str]:
    return {os.fsdecode(path) for path in result.split(b"\0") if path}


def untracked_paths(root: Path) -> set[str]:
    return git_paths(git(root, "ls-files", "-z", "--others", "--exclude-standard"))


def resolve_revision(root: Path, revision: str) -> str:
    try:
        resolved = git(
            root,
            "rev-parse",
            "--verify",
            "--quiet",
            "--end-of-options",
            revision + "^{commit}",
        )
    except subprocess.CalledProcessError as error:
        raise ValueError(f"{revision!r} names no commit in this checkout") from error
    return resolved.decode().strip()


def resolve_base(root: Path, base: str | None) -> str:
    if base is None:
        return git(root, "merge-base", "HEAD", "origin/main").decode().strip()
    return resolve_revision(root, base)


def changed_paths(root: Path, base: str) -> tuple[str, ...]:
    changed = git_paths(
        git(
            root,
            "diff",
            "--name-only",
            "-z",
            "--no-renames",
            base,
            "--",
        )
    )
    return tuple(sorted(changed | untracked_paths(root)))


def checkout_changes(root: Path, head: str) -> str:
    """Detect edits to Git-visible source during a run."""
    digest = hashlib.sha256(head.encode())
    digest.update(git(root, "diff", "--binary", "--no-ext-diff", "--no-textconv", head))
    files = []
    for name in sorted(untracked_paths(root)):
        path = root / name
        mode = path.lstat().st_mode
        if stat.S_ISLNK(mode):
            value = os.readlink(path)
        elif stat.S_ISREG(mode):
            with path.open("rb") as source:
                value = hashlib.file_digest(source, "sha256").hexdigest()
        else:
            raise ValueError(f"Cannot read checkout path {name}")
        files.append((name, mode, value))
    digest.update(json.dumps(files).encode())
    return digest.hexdigest()


def build_extension(root: Path, command: Command, env: dict[str, str]) -> Command:
    with TemporaryDirectory(
        dir=root / ".cache", prefix="verify-plan-extension-"
    ) as tmp:
        command = command.with_args("--out", tmp)
        run_command(root, command, env)
        install_extension_from_wheel(root, Path(tmp))
    return command


def python_outcomes(report: Path, paths: tuple[str, ...]) -> dict[str, PythonOutcome]:
    outcomes: dict[str, PythonOutcome] = dict.fromkeys(paths, "no-tests")
    passed = False
    for test in ElementTree.parse(report).iter("testcase"):
        if test.find("failure") is not None or test.find("error") is not None:
            continue
        # xUnit 1 records the path for collection skips and ordinary test cases.
        path = test.get("file", "")
        if test.find("skipped") is None:
            passed = True
            if path in outcomes:
                outcomes[path] = "passed"
        elif outcomes.get(path) == "no-tests":
            outcomes[path] = "skipped"
    if not passed:
        raise ValueError("Python selection produced no passing tests")
    return outcomes


def run_nextest(
    root: Path,
    command: Command,
    env: dict[str, str],
    *,
    github_output: Path | None = None,
) -> tuple[Command, dict[str, set[str]]]:
    profile = "ci"
    workspace_config = root / CARGO_CWD / ".config/nextest.toml"
    with workspace_config.open("rb") as source:
        config_data = tomllib.load(source)
    try:
        junit_path = config_data["profile"][profile]["junit"]["path"]
    except (KeyError, TypeError) as error:
        raise ValueError(
            f"{workspace_config} must set profile.{profile}.junit.path"
        ) from error
    if not isinstance(junit_path, str) or not junit_path:
        raise ValueError(
            f"{workspace_config} must set profile.{profile}.junit.path to a file"
        )

    with TemporaryDirectory(
        prefix="verify-plan-nextest-",
        dir=env.get("RUNNER_TEMP") if github_output is not None else None,
        delete=github_output is None,
    ) as temp:
        config = Path(temp).resolve() / "nextest.toml"
        store = config.parent / "store"
        report = (store / profile / junit_path).resolve()
        if report == store or not report.is_relative_to(store):
            raise ValueError(
                f"Nextest JUnit path must be inside the fresh store: {report}"
            )
        config.write_text(
            f"[store]\ndir = {json.dumps(str(store), ensure_ascii=False)}\n"
        )
        command = command.with_args("--tool-config-file", f"manabot:{config}")
        # GitHub Actions can collect JUnit even when nextest exits nonzero.
        if github_output is not None:
            with github_output.open("a") as output:
                output.write(f"junit={report}\n")
        run_command(root, command, env)
        if not report.is_file():
            raise FileNotFoundError(f"Nextest did not write JUnit to {report}")
        return command, card_tests.junit_passes(report)


def require_rust_tests(
    tests: dict[str, set[str]], required_tests: dict[str, tuple[str, ...]]
) -> None:
    for binary, required in required_tests.items():
        passed = tests.get(binary, set())
        if missing := sorted(set(required) - passed):
            raise ValueError(
                f"Missing exact Rust tests in {binary}: {', '.join(missing)}"
            )
        if not passed:
            raise ValueError(f"No passing Rust tests in {binary}")


def execute_rust_check(
    root: Path,
    check: RustCheck | CardCheck,
    env: dict[str, str],
    *,
    github_output: Path | None = None,
) -> Command:
    command, tests = run_nextest(
        root, check.command(), env, github_output=github_output
    )
    if isinstance(check, CardCheck):
        card_tests.require_card_tests(tests, check.selections)
    else:
        require_rust_tests(tests, check.required_tests)
    return command


def run_rust_gate(root: Path, *, benchmark: bool) -> None:
    metadata = card_tests.cargo_metadata(root)
    examples = tested_examples(root, metadata)
    output = os.environ.get("GITHUB_OUTPUT")
    github_output = Path(output) if output else None
    env = dict(os.environ)
    if benchmark:
        targets = tuple(example for example in examples if example.features)
        require_footprint(targets)
        execute_rust_check(
            root,
            target_check((ALLOCATION_TARGET, *targets)),
            env,
            github_output=github_output,
        )
        return

    # The ordinary suite covers both card targets and examples without feature requirements.
    command = Command(
        CARGO_CWD, ("cargo", "nextest", "run", *card_tests.NEXTEST_CI_ARGS)
    )
    _, tests = run_nextest(root, command, env, github_output=github_output)
    require_rust_tests(
        tests, {e.binary_id(): e.required_tests for e in examples if not e.features}
    )
    sources = card_tests.card_test_sources(root, metadata=metadata)
    card_tests.require_card_tests(
        tests, card_tests.card_test_ownership(root, sources).all_selections()
    )


PYTHON_SETUP = (
    "uv sync --locked --python 3.13 --extra dev --extra artifacts --extra play "
    "--no-install-package managym"
)


def require_python_tools(*, build_native_extension: bool) -> None:
    """Name the setup command before any build when Maturin or pytest is missing."""
    missing = []
    if (
        build_native_extension
        and which("maturin", path=str(Path(sys.executable).parent)) is None
    ):
        missing.append("maturin")
    if find_spec("pytest") is None:
        missing.append("pytest")
    if missing:
        raise ValueError(
            f"Python checks need {' and '.join(missing)} in {sys.prefix}. "
            f"Prepare it with: {PYTHON_SETUP}"
        )


def execute_plan(
    root: Path, plan: VerificationPlan, env: dict[str, str]
) -> ExecutedChecks:
    commands = [execute_rust_check(root, check, env) for check in plan.rust]
    python_files: dict[str, PythonOutcome] = {}
    if extension_command := plan.extension_command():
        commands.append(build_extension(root, extension_command, env))
    if plan.python:
        with TemporaryDirectory(prefix="verify-plan-") as temp:
            report = Path(temp) / "pytest.xml"
            command = plan.python_command().with_args("--junitxml", str(report))
            run_command(root, command, env)
            python_files = python_outcomes(report, plan.python)
        commands.append(command)
    return ExecutedChecks(commands, python_files)


def run(root: Path, base: str | None) -> None:
    cache = root / ".cache"
    cache.mkdir(exist_ok=True)
    receipt = cache / "verify-plan.json"
    with (cache / "verify-plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        started = time.monotonic()
        receipt.unlink(missing_ok=True)
        head = resolve_revision(root, "HEAD")
        base_commit = resolve_base(root, base)
        initial_changes = checkout_changes(root, head)
        plan = build_plan(root, changed_paths(root, base_commit))
        if not (plan.rust or plan.python):
            print("No local checks selected.")
            for path, jobs in plan.gate_jobs.items():
                print(f"{json.dumps(path)} — CI jobs: {', '.join(jobs) or 'none'}")
            return

        if plan.python:
            require_python_tools(
                build_native_extension=plan.extension_command() is not None
            )
        env = {**os.environ, "CARGO_BUILD_JOBS": "2"}
        env.pop("PYTEST_ADDOPTS", None)
        executed = execute_plan(root, plan, env)
        if (
            resolve_revision(root, "HEAD") != head
            or checkout_changes(root, head) != initial_changes
        ):
            raise ValueError(
                "Verification inputs changed during the run. Run it again."
            )

        elapsed = round(time.monotonic() - started, 3)
        result = {
            "base": base_commit,
            "head": head,
            "checkout_changes": initial_changes,
            "plan": asdict(plan),
            "commands": [asdict(command) for command in executed.commands],
            "python_files": executed.python_files,
            "result": "passed",
            "elapsed_seconds": elapsed,
        }
        pending = receipt.with_suffix(".tmp")
        try:
            pending.write_text(json.dumps(result, indent=2) + "\n")
            pending.replace(receipt)
        finally:
            pending.unlink(missing_ok=True)
        for path, outcome in executed.python_files.items():
            if outcome != "passed":
                print(f"Python file {path} ({outcome})")
        print(f"Verified in {elapsed:.3f}s (.cache/verify-plan.json)")


def preview(plan: VerificationPlan) -> dict[str, object]:
    rust = []
    for check in plan.rust:
        entry: dict[str, object] = {"commands": [asdict(check.command())]}
        if isinstance(check, CardCheck):
            entry["card_targets"] = [
                asdict(selection) for selection in check.selections
            ]
        else:
            entry.update(features=check.features, required_tests=check.required_tests)
        rust.append(entry)

    extension = plan.extension_command()
    return {
        "changed": plan.changed,
        "gate_jobs": plan.gate_jobs,
        "cargo_build_jobs": 2,
        "cargo_metadata": asdict(plan.cargo_metadata) if plan.cargo_metadata else None,
        "build_extension": asdict(extension) if extension else None,
        "rust": rust,
        "python": asdict(plan.python_command()) if plan.python else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("plan", "run", "benchmark-check", "rust-suite")
    )
    parser.add_argument(
        "--base",
        help="Git revision to compare with (default: merge base with origin/main)",
    )
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    try:
        if args.action == "plan":
            plan = build_plan(root, changed_paths(root, resolve_base(root, args.base)))
            print(json.dumps(preview(plan), indent=2))
        elif args.action == "run":
            run(root, args.base)
        else:
            run_rust_gate(root, benchmark=args.action == "benchmark-check")
    except subprocess.CalledProcessError as error:
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except (OSError, ValueError, ElementTree.ParseError) as error:
        print(error, file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
