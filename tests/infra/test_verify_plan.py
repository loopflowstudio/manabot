from importlib.machinery import EXTENSION_SUFFIXES
import json
import os
from pathlib import Path
import shlex
from shutil import which
import subprocess
import sys
import tomllib
from types import SimpleNamespace
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from scripts import bench_card_rebuild, card_tests, verify_plan

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = ".github/ci/select-tests.sh"
VERIFIER_SCRIPTS = (
    "scripts/verify_plan.py",
    "scripts/build_managym_extension.py",
    "scripts/card_tests.py",
)
ALL_GATE_JOBS = (
    "rust",
    "python_unit",
    "integration",
    "academy_integration",
    "protocol_v1",
    "semantic_conformance",
    "frontend",
    "clean_machine_play",
    "engine_budget",
)


@pytest.fixture
def checkout(tmp_path: Path) -> Path:
    verify_plan.git(tmp_path, "init")
    (tmp_path / ".gitignore").write_text(
        ".cache/\n__pycache__/\n*.so\n/managym/target/\n"
    )
    (tmp_path / "managym").mkdir()
    (tmp_path / "managym/__init__.py").touch()
    write_source(tmp_path, SELECTOR, (ROOT / SELECTOR).read_text())
    write_source(tmp_path, NEXTEST_CONFIG, '[profile.ci.junit]\npath = "junit.xml"\n')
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


def commit_workspace(root: Path) -> None:
    subprocess.run(
        ("cargo", "generate-lockfile", "--offline"), cwd=root / "managym", check=True
    )
    verify_plan.git(root, "add", ".")
    commit(root)


@pytest.fixture
def extension(checkout: Path) -> Path:
    path = checkout / "managym" / f"_managym{EXTENSION_SUFFIXES[0]}"
    path.write_bytes(b"prebuilt")
    return path


@pytest.fixture
def current_extension(extension: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def build(
        root: Path, command: verify_plan.Command, env: dict[str, str]
    ) -> verify_plan.Command:
        assert extension.is_file()
        return command

    monkeypatch.setattr(verify_plan, "build_extension", build)


def test_slot_admission_selects_rust_slot_and_python_snapshot_checks(
    card_checkout: Path,
) -> None:
    for path in (
        "managym/src/agent/vector_env.rs",
        "managym/src/agent/vector_env/slots.rs",
        "managym/src/python/vector_env_bindings.rs",
    ):
        plan = verify_plan.build_plan(card_checkout, (path,))

        (slots,) = plan.rust
        assert slots.package == "managym-engine"
        assert slots.target == ("--lib",)
        assert slots.required_tests == {"managym-engine": verify_plan.VECTOR_SLOT_TESTS}
        assert plan.python == (
            verify_plan.VECTOR_SNAPSHOTS,
            verify_plan.NATIVE_CAPACITIES,
        )
        assert plan.extension_command() is not None
        assert plan.gate_jobs == {path: ALL_GATE_JOBS}


@pytest.mark.parametrize(
    "path",
    (
        "uv.lock",
        "managym/src/python/deck_bindings.rs",
        "content/semantic/current/setups.json",
        "unknown-new-package/code.py",
    ),
)
def test_unmapped_shared_inputs_select_both_fallbacks(
    checkout: Path, path: str
) -> None:
    plan = verify_plan.build_plan(checkout, (path,))

    assert plan.gate_jobs == {path: ALL_GATE_JOBS}
    assert set(plan.rust) == set(verify_plan.BROAD_RUST)
    assert set(plan.python) == set(verify_plan.BROAD_PYTHON)


@pytest.mark.parametrize(
    ("path", "jobs"),
    (
        ("README.md", ()),
        (".lf/skills/implement.md", ()),
        ("paper/draft.tex", ()),
        ("scratch/plan.md", ()),
        ("academy/ui/src/app.css", ("frontend",)),
        ("managym/perf/baseline.json", ("engine_budget",)),
    ),
)
def test_unmapped_paths_with_no_local_checks(
    checkout: Path, path: str, jobs: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(checkout, (path,))

    assert plan.gate_jobs == {path: jobs}
    assert plan.rust == plan.python == ()
    assert plan.cargo_metadata is plan.extension_command() is None


@pytest.mark.parametrize(
    "path",
    (
        "AGENTS.md",
        "CLAUDE.md",
        "managym/cards/tests/cards/AGENTS.md",
        "manabot/training/CLAUDE.md",
        "experiments/ledger.tsv",
        "manabot/RESEARCH.md",
    ),
)
def test_context_docs_select_a_pure_python_check(path: str) -> None:
    plan = verify_plan.build_plan(ROOT, (path,))

    assert plan.gate_jobs == {path: ("python_unit",)}
    assert plan.python == ("tests/infra/test_context_docs.py",)
    assert plan.rust == ()
    assert plan.cargo_metadata is plan.extension_command() is None


def test_context_docs_run_and_record_without_maturin(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    test = "tests/infra/test_context_docs.py"
    write_source(checkout, test, "def test_guide() -> None:\n    assert True\n")
    verify_plan.git(checkout, "add", test)
    commit(checkout)
    write_source(checkout, "AGENTS.md", "# Guide\n")
    monkeypatch.setattr(verify_plan, "which", lambda *args, **kwargs: None)

    verify_plan.run(checkout, "HEAD")

    result = json.loads((checkout / ".cache/verify-plan.json").read_text())
    assert result["python_files"] == {test: "passed"}
    assert len(result["commands"]) == 1


@pytest.mark.parametrize(
    ("path", "jobs"),
    (
        ("manabot/training/loops/self_play.py", ("integration",)),
        ("scripts/audit_rules.py", ("python_unit",)),
        ("tests/env/test_removed.py", ("integration",)),
    ),
)
def test_unmapped_python_inputs_select_only_the_python_fallback(
    checkout: Path, path: str, jobs: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(checkout, (path,))

    assert plan.gate_jobs == {path: jobs}
    assert plan.rust == ()
    assert set(plan.python) == set(verify_plan.BROAD_PYTHON)
    assert plan.extension_command() is not None


def test_measurement_example_selects_only_the_rust_fallback() -> None:
    path = "managym/examples/bench_steps.rs"
    plan = verify_plan.build_plan(ROOT, (path,))

    assert plan.gate_jobs == {path: ("rust", "engine_budget")}
    assert set(plan.rust) == set(verify_plan.BROAD_RUST)
    assert plan.python == ()
    assert plan.extension_command() is None


@pytest.mark.parametrize(
    ("path", "builds_extension"),
    (
        ("managym/pyproject.toml", True),
        ("pyproject.toml", True),
        ("managym/tests/rules/payment.rs", False),
        ("manabot/env/observation.py", True),
    ),
)
def test_extension_build_follows_python_selection(
    checkout: Path, path: str, builds_extension: bool
) -> None:
    plan = verify_plan.build_plan(checkout, (path,))
    assert (plan.extension_command() is not None) == builds_extension


CARD_SOURCE = "managym/cards/data/lea.json"
CARD_TEST = "managym/cards/tests/cards/lea.rs"
CARD_TARGET = "managym/cards/tests/h_l.rs"
DATA_TEST = "managym/cards/tests/cards/data_format.rs"
CARD_MANIFEST = "managym/cards/Cargo.toml"
NEXTEST_CONFIG = "managym/.config/nextest.toml"
CATALOG_TARGET = "managym/cards/tests/catalog.rs"
CATALOG_TEST = "managym/cards/tests/cards/definitions.rs"
SCRYFALL_TEST = "managym/cards/tests/cards/scryfall.rs"
OBSERVABILITY_TARGET = "managym/cards/tests/observability.rs"
OBSERVABILITY_TEST = "managym/cards/tests/cards/observability.rs"
EFFECT_WITNESS = "observability::every_effect_variant_reaches_the_learning_tokens"
EFFECT_WITNESS_SOURCE = f"#[test]\nfn {EFFECT_WITNESS.split('::')[1]}() {{}}\n"
EFFECT_PYTHON_CHECKS = (
    "tests/model/test_admission.py",
    "tests/model/test_effect_vocabulary.py",
)
SHARED_CARD_SOURCE = "managym/cards/src/shared.rs"
TEST_SUPPORT_SOURCE = "managym/tests/support/cards.rs"
RULES_SOURCE = "managym/src/flow/decision.rs"
GAME_SOURCE = "managym/src/flow/game.rs"
GAME_OBJECT_SOURCE = "managym/state/src/game_object.rs"
ALLOCATION_SOURCE = "managym/tests/content_pack_clone_allocations.rs"
FOOTPRINT_SOURCE = "managym/examples/bench_footprint.rs"
ALLOCATION_BINARY = "managym::content_pack_clone_allocations"
FOOTPRINT_BINARY = "managym::example/bench_footprint"
BENCHMARK_REQUIREMENTS = {
    ALLOCATION_BINARY: [verify_plan.ALLOCATION_TEST],
    FOOTPRINT_BINARY: [verify_plan.FOOTPRINT_TEST],
}
FOOTPRINT_EXAMPLE = (
    '\n[[example]]\nname = "bench_footprint"\ntest = true\n'
    'required-features = ["benchmark"]\n'
)
FOOTPRINT_HARNESS = (
    "#[cfg(test)]\nmod tests {\n"
    "    #[test]\n"
    f"    fn {verify_plan.FOOTPRINT_TEST.removeprefix('tests::')}() {{ assert_eq!(1, 1); }}\n"
    "}\n"
)
CONTINUATION_SOURCE = "managym/src/agent/continuation.rs"
ALL_CARD_SELECTIONS = (
    card_tests.CardTestSelection(
        "catalog", ("data_format", "definitions", "scryfall"), whole=True
    ),
    card_tests.CardTestSelection("h_l", ("ice", "lea"), whole=True),
    card_tests.CardTestSelection("observability", ("observability",), whole=True),
)


def write_source(root: Path, path: str, text: str) -> None:
    source = root / path
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text(text)


@pytest.fixture
def card_checkout(checkout: Path) -> Path:
    write_source(
        checkout,
        "managym/Cargo.toml",
        '[workspace]\nresolver = "2"\nmembers = ["cards"]\n',
    )
    write_source(
        checkout,
        CARD_MANIFEST,
        '[package]\nname = "managym-cards"\nversion = "0.1.0"\nedition = "2021"\n',
    )
    write_source(checkout, "managym/cards/src/lib.rs", "")
    for name in ("ice", "lea"):
        write_source(checkout, f"managym/cards/data/{name}.json", "[]\n")
    write_source(
        checkout,
        CARD_TARGET,
        "\n".join(
            f'#[path = "cards/{name}.rs"]\nmod {name};' for name in ("ice", "lea")
        ),
    )
    write_source(
        checkout,
        CATALOG_TARGET,
        '#[path = "cards/data_format.rs"]\nmod data_format;\n'
        '#[path = "cards/definitions.rs"]\nmod definitions;\n'
        '#[path = "cards/scryfall.rs"]\nmod scryfall;\n',
    )
    write_source(
        checkout,
        OBSERVABILITY_TARGET,
        '#[path = "cards/observability.rs"]\nmod observability;\n',
    )
    for path in (
        CARD_TEST,
        CARD_TEST.replace("lea", "ice"),
        CATALOG_TEST,
        DATA_TEST,
        SCRYFALL_TEST,
    ):
        write_source(checkout, path, "#[test]\nfn behavior_test() {}\n")
    write_source(checkout, OBSERVABILITY_TEST, EFFECT_WITNESS_SOURCE)
    verify_plan.git(checkout, "add", ".")
    commit(checkout)
    return checkout


@pytest.fixture
def benchmark_checkout(card_checkout: Path) -> Path:
    manifest = card_checkout / "managym/Cargo.toml"
    manifest.write_text(
        manifest.read_text()
        + 'default-members = [".", "cards"]\n'
        + '\n[package]\nname = "managym"\nversion = "0.1.0"\nedition = "2021"\n'
        "[features]\nbenchmark = []\n" + FOOTPRINT_EXAMPLE
    )
    write_source(
        card_checkout,
        ALLOCATION_SOURCE,
        f"#[test]\nfn {verify_plan.ALLOCATION_TEST}() {{}}\n",
    )
    write_source(card_checkout, FOOTPRINT_SOURCE, FOOTPRINT_HARNESS)
    verify_plan.git(card_checkout, "add", ".")
    commit(card_checkout)
    return card_checkout


def selected_cards(plan: verify_plan.VerificationPlan) -> verify_plan.CardCheck:
    (check,) = (
        check for check in plan.rust if isinstance(check, verify_plan.CardCheck)
    )
    return check


def write_card_report(root: Path, *, observability: bool = True) -> Path:
    suites = (
        '<testsuite name="managym-cards::catalog">'
        '<testcase name="data_format::behavior_test"/>'
        '<testcase name="definitions::behavior_test"/>'
        '<testcase name="scryfall::behavior_test"/></testsuite>'
        '<testsuite name="managym-cards::h_l"><testcase name="ice::behavior_test"/>'
        '<testcase name="lea::behavior_test"/></testsuite>'
    )
    if observability:
        suites += (
            '<testsuite name="managym-cards::observability">'
            f'<testcase name="{EFFECT_WITNESS}"/></testsuite>'
        )
    report = ".cache/junit.xml"
    write_source(root, report, f"<testsuites>{suites}</testsuites>")
    return root / report


def nextest_report(command: tuple[str, ...]) -> Path:
    assert command[1:3] == ("nextest", "run")
    assert command[command.index("--profile") + 1] == "ci"
    assert command.count("--ignore-default-filter") == 1
    assert command[-2] == "--tool-config-file"
    config_path = Path(command[-1].removeprefix("manabot:"))
    config = tomllib.loads(config_path.read_text())
    assert config.keys() == {"store"}
    report = Path(config["store"]["dir"]) / "ci/junit.xml"
    assert report.is_absolute() and not report.exists()
    return report


def write_nextest_report(report: Path, cases: dict[str, dict[str, bool]]) -> None:
    report.parent.mkdir(parents=True, exist_ok=True)
    suites = ElementTree.Element("testsuites")
    for binary, tests in cases.items():
        suite = ElementTree.SubElement(suites, "testsuite", name=binary)
        for name, skipped in tests.items():
            test = ElementTree.SubElement(suite, "testcase", name=name)
            if skipped:
                ElementTree.SubElement(test, "skipped")
    ElementTree.ElementTree(suites).write(report)


@pytest.fixture
def require_nextest() -> None:
    if which("cargo-nextest") is None:
        if os.environ.get("GITHUB_ACTIONS") == "true":
            pytest.fail("Python Unit must install cargo-nextest")
        pytest.skip("cargo-nextest is unavailable")


def published_junit(output: Path, runner_temp: Path, report_name: str) -> Path:
    (entry,) = output.read_text().splitlines()
    key, path = entry.split("=", 1)
    assert key == "junit"
    report = Path(path)
    assert report.is_relative_to(runner_temp)
    assert report.is_file()
    assert report.as_posix().endswith(f"/ci/{report_name}")
    return report


def workflow_command(step_name: str) -> list[str]:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    step = workflow.split(f"      - name: {step_name}\n", 1)[1]
    return shlex.split(step.split("        run: ", 1)[1].splitlines()[0])


@pytest.mark.usefixtures("require_nextest")
def test_rust_workflow_runs_filtered_replay_and_publishes_fresh_junit(
    card_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = card_checkout
    workspace = root / "managym"
    monkeypatch.setenv("CARGO_TARGET_DIR", str(workspace / "target"))
    monkeypatch.setenv("CARGO_BUILD_JOBS", "2")
    manifest = workspace / "Cargo.toml"
    manifest.write_text(
        manifest.read_text()
        + 'default-members = [".", "cards"]\n'
        + '\n[package]\nname = "managym"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    report_name = "reports/rust-checks.xml"
    write_source(
        root,
        NEXTEST_CONFIG,
        "[profile.ci]\ndefault-filter = 'not binary(=semantic_conformance_tests)'\n"
        f'[profile.ci.junit]\npath = "{report_name}"\n',
    )
    gate = workflow_command("Rust tests")
    for script in VERIFIER_SCRIPTS:
        write_source(root, script, (ROOT / script).read_text())

    output = root / "github-output"
    runner_temp = root / "runner-temp"
    runner_temp.mkdir()
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("RUNNER_TEMP", str(runner_temp))
    binary = "managym::semantic_conformance_tests"
    replay = "managym/tests/semantic_conformance_tests.rs"
    reports: list[Path] = []
    for expected, assertion in ((100, "assert_eq!(1, 2);"), (0, "")):
        write_source(
            root,
            replay,
            f"#[test]\nfn recorded_replay() {{ {assertion} }}\n",
        )
        output.unlink(missing_ok=True)
        result = subprocess.run(gate, cwd=root, check=False)
        assert result.returncode == expected
        reports.append(published_junit(output, runner_temp, report_name))

    failure, repaired = reports
    assert failure != repaired
    assert (
        ElementTree.parse(failure).find(
            f".//testsuite[@name='{binary}']/testcase[@name='recorded_replay']/failure"
        )
        is not None
    )
    assert card_tests.junit_passes(repaired)[binary] == {"recorded_replay"}
    # Nextest still succeeds when the binary contains only other passing tests.
    write_source(root, OBSERVABILITY_TEST, "#[test]\nfn another_test() {}\n")
    output.unlink()
    missing = subprocess.run(gate, cwd=root, capture_output=True, text=True)
    assert missing.returncode == 1
    assert EFFECT_WITNESS in missing.stderr
    assert published_junit(output, runner_temp, report_name) not in reports


@pytest.mark.usefixtures("require_nextest")
def test_benchmark_check_runs_selected_targets_and_requires_named_passes(
    benchmark_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    checkout = benchmark_checkout
    monkeypatch.setenv("CARGO_TARGET_DIR", str(checkout / "managym/target"))
    report_name = "reports/rust-checks.xml"
    extra_test = "extra_footprint_test"
    write_source(
        checkout,
        NEXTEST_CONFIG,
        "[profile.ci]\nfail-fast = false\n"
        f"default-filter = 'not test(={extra_test})'\n"
        f'[profile.ci.junit]\npath = "{report_name}"\n',
    )
    output = checkout / ".cache/github-output"
    runner_temp = checkout / ".cache/runner-temp"
    runner_temp.mkdir(parents=True)
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("RUNNER_TEMP", str(runner_temp))
    allocation = (checkout / ALLOCATION_SOURCE).read_text()
    subprocess.run(
        ("cargo", "generate-lockfile", "--offline"),
        cwd=checkout / "managym",
        check=True,
    )
    receipt = checkout / ".cache/verify-plan.json"
    gate = workflow_command("Run benchmark feature tests")
    second_required = "second_footprint_test"
    script = "scripts/verify_plan.py"
    verifier = (ROOT / script).read_text()
    write_source(
        checkout,
        script,
        verifier.replace("(FOOTPRINT_TEST,)", f"(FOOTPRINT_TEST, {second_required!r})"),
    )
    for helper in VERIFIER_SCRIPTS[1:]:
        write_source(checkout, helper, (ROOT / helper).read_text())
    verify_plan.git(checkout, "add", ".")
    commit(checkout)
    base = verify_plan.resolve_revision(checkout, "HEAD")

    (checkout / ALLOCATION_SOURCE).write_text(allocation + "// touched\n")
    footprint = checkout / FOOTPRINT_SOURCE
    second_harness = f"#[test]\nfn {second_required}() {{}}\n"
    extra_harness = f"#[test]\nfn {extra_test}() {{ assert_eq!(1, 2); }}\n"
    footprint.write_text(FOOTPRINT_HARNESS + second_harness + extra_harness)
    local = gate[:-1]
    local_run = [*local, "run", "--base", base]
    preview_run = subprocess.run(
        [*local, "plan", "--base", base],
        cwd=checkout,
        check=True,
        capture_output=True,
        text=True,
    )
    plan = json.loads(preview_run.stdout)
    assert plan["changed"] == [FOOTPRINT_SOURCE, ALLOCATION_SOURCE]
    (preview,) = plan["rust"]
    assert preview["features"] == ["benchmark"]
    requirements = {
        **BENCHMARK_REQUIREMENTS,
        FOOTPRINT_BINARY: [verify_plan.FOOTPRINT_TEST, second_required],
    }
    assert preview["required_tests"] == requirements
    (planned,) = preview["commands"]
    assert planned["cwd"] == "managym"
    argv = planned["argv"]
    assert argv[argv.index("--features") + 1] == "benchmark"
    assert argv.count("--test") == argv.count("--example") == 1
    assert argv[argv.index("--test") + 1] == "content_pack_clone_allocations"
    assert argv[argv.index("--example") + 1] == "bench_footprint"
    assert "-E" not in argv
    assert argv.count("--ignore-default-filter") == 1

    failed_local = subprocess.run(
        local_run, cwd=checkout, capture_output=True, text=True
    )
    assert failed_local.returncode == 100
    assert shlex.join(argv) + " " in failed_local.stdout
    assert not receipt.exists()

    assert subprocess.run(gate, cwd=checkout, check=False).returncode == 100
    failed_report = published_junit(output, runner_temp, report_name)
    required_passes = {binary: set(tests) for binary, tests in requirements.items()}
    assert card_tests.junit_passes(failed_report) == required_passes
    assert (
        ElementTree.parse(failed_report).find(
            f".//testsuite[@name='{FOOTPRINT_BINARY}']"
            f"/testcase[@name='{extra_test}']/failure"
        )
        is not None
    )

    repaired_extra = extra_harness.replace("1, 2", "1, 1")
    reports = {failed_report}
    for missing, original_harness, additional_harness in (
        (
            verify_plan.FOOTPRINT_TEST,
            FOOTPRINT_HARNESS.replace("#[test]", "#[test]\n    #[ignore]"),
            second_harness,
        ),
        (
            second_required,
            FOOTPRINT_HARNESS,
            second_harness.replace("#[test]", "#[test]\n#[ignore]"),
        ),
    ):
        footprint.write_text(original_harness + additional_harness + repaired_extra)
        rejected = subprocess.run(
            local_run, cwd=checkout, capture_output=True, text=True
        )
        error = f"Missing exact Rust tests in {FOOTPRINT_BINARY}: {missing}"
        assert rejected.returncode == 1
        assert error in rejected.stderr
        assert not receipt.exists()

        output.unlink()
        ignored = subprocess.run(gate, cwd=checkout, capture_output=True, text=True)
        assert ignored.returncode == 1
        assert error in ignored.stderr
        ignored_report = published_junit(output, runner_temp, report_name)
        assert ignored_report not in reports
        reports.add(ignored_report)
        assert card_tests.junit_passes(ignored_report) == {
            **required_passes,
            FOOTPRINT_BINARY: (required_passes[FOOTPRINT_BINARY] - {missing})
            | {extra_test},
        }

    footprint.write_text(FOOTPRINT_HARNESS + second_harness + repaired_extra)
    subprocess.run(local_run, cwd=checkout, check=True)
    output.unlink()
    ci = subprocess.run(gate, cwd=checkout, check=True, capture_output=True, text=True)
    repaired_report = published_junit(output, runner_temp, report_name)
    assert repaired_report not in reports
    assert card_tests.junit_passes(repaired_report) == {
        **required_passes,
        FOOTPRINT_BINARY: required_passes[FOOTPRINT_BINARY] | {extra_test},
    }
    passed = json.loads(receipt.read_text())
    assert passed["base"] == base
    assert passed["result"] == "passed"
    assert passed["plan"]["changed"] == [FOOTPRINT_SOURCE, ALLOCATION_SOURCE]
    (benchmark,) = passed["plan"]["rust"]
    assert benchmark["required_tests"] == requirements
    (executed,) = passed["commands"]
    assert executed["cwd"] == planned["cwd"]
    assert executed["argv"][:-2] == argv
    assert executed["argv"][-2] == "--tool-config-file"
    assert shlex.join(argv) + " " in ci.stdout
    assert executed["argv"][-1] not in failed_local.stdout
    assert executed["argv"][-1] not in ci.stdout


@pytest.mark.usefixtures("require_nextest")
def test_cargo_examples_run_locally_and_in_their_ci_suite(
    benchmark_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = benchmark_checkout
    workspace = root / "managym"
    manifest = workspace / "Cargo.toml"
    manifest.write_text(
        manifest.read_text()
        + '\n[[example]]\nname = "bench_states"\npath = "examples/state_cases.rs"\n'
        'test = true\nrequired-features = ["benchmark"]\n'
        '\n[[example]]\nname = "bench_search"\ntest = true\n'
        '\n[[example]]\nname = "bench_measure"\ntest = false\n'
        'required-features = ["benchmark"]\n'
    )
    states = "managym/examples/state_cases.rs"
    search = "managym/examples/bench_search.rs"
    measure = "managym/examples/bench_measure.rs"
    states_binary = "managym::example/bench_states"
    search_binary = "managym::example/bench_search"
    witness = "#[test]\nfn states_witness() { assert_eq!(1, 1); }\n"
    broken = witness.replace("1, 1", "1, 2")
    search_witness = "#[test]\nfn search_witness() {}\n"
    write_source(root, states, witness)
    write_source(root, search, search_witness)
    write_source(root, "managym/tests/rules_tests.rs", "#[test]\nfn rules() {}\n")
    write_source(root, measure, "#[test]\nfn measurement() { panic!(); }\n")
    commit_workspace(root)

    monkeypatch.setenv("CARGO_BUILD_JOBS", "2")
    monkeypatch.setenv("CARGO_TARGET_DIR", str(workspace / "target"))
    runner_temp = root / ".cache/runner-temp"
    runner_temp.mkdir(parents=True)
    output = root / ".cache/github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("RUNNER_TEMP", str(runner_temp))
    monkeypatch.setattr(verify_plan, "__file__", str(root / "scripts/verify_plan.py"))
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "benchmark-check"])

    receipt = root / ".cache/verify-plan.json"
    write_source(root, states, broken)
    plan = verify_plan.build_plan(root, (states,))
    assert verify_plan.changed_paths(root, "HEAD") == plan.changed == (states,)
    assert plan.gate_jobs == {states: ALL_GATE_JOBS}
    assert plan.python == ()
    (check,) = plan.rust
    assert check.target == ("--example", "bench_states")
    assert check.features == ("benchmark",)
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(root, "HEAD")
    assert failure.value.returncode == 100
    assert not receipt.exists()

    assert verify_plan.main() == 100
    failed = published_junit(output, runner_temp, "junit.xml")
    assert not card_tests.junit_passes(failed)[states_binary]
    assert not receipt.exists()

    write_source(root, states, "#[ignore]\n" + witness)
    output.unlink()
    assert verify_plan.main() == 1
    ignored = published_junit(output, runner_temp, "junit.xml")
    assert not card_tests.junit_passes(ignored).get(states_binary)

    write_source(root, states, witness + "// repaired\n")
    verify_plan.run(root, "HEAD")
    passed = json.loads(receipt.read_text())
    assert passed["plan"]["changed"] == [states]
    assert passed["plan"]["gate_jobs"] == {states: list(ALL_GATE_JOBS)}
    assert passed["result"] == "passed"
    output.unlink()
    assert verify_plan.main() == 0
    feature_report = published_junit(output, runner_temp, "junit.xml")
    assert feature_report != failed
    assert card_tests.junit_passes(feature_report) == {
        **{binary: set(tests) for binary, tests in BENCHMARK_REQUIREMENTS.items()},
        states_binary: {"states_witness"},
    }

    ordinary = verify_plan.build_plan(root, (search,))
    (check,) = ordinary.rust
    assert ordinary.gate_jobs == {search: ("rust", "engine_budget")}
    assert ordinary.python == check.features == ()
    assert check.target == ("--example", "bench_search")
    assert check.required_tests == {search_binary: ()}
    measurement = verify_plan.build_plan(root, (measure,))
    assert measurement.rust == tuple(
        sorted(verify_plan.BROAD_RUST, key=lambda check: check.command().argv)
    )
    assert measurement.python == ()
    assert measurement.gate_jobs == {measure: ("rust", "engine_budget")}
    output.unlink()
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "rust-suite"])
    write_source(root, search, "#[ignore]\n" + search_witness)
    assert verify_plan.main() == 1
    ignored = published_junit(output, runner_temp, "junit.xml")
    ignored_passes = card_tests.junit_passes(ignored)
    assert ignored_passes["managym::rules_tests"] == {"rules"}
    assert not ignored_passes.get(search_binary)

    output.unlink()
    write_source(root, search, search_witness)
    assert verify_plan.main() == 0
    ordinary_report = published_junit(output, runner_temp, "junit.xml")
    ordinary_passes = card_tests.junit_passes(ordinary_report)
    assert ordinary_passes[search_binary] == {"search_witness"}
    assert {binary for binary in ordinary_passes if "::example/" in binary} == {
        search_binary
    }


@pytest.mark.usefixtures("require_nextest")
def test_curated_edits_run_both_example_checks(
    benchmark_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = benchmark_checkout
    workspace = root / "managym"
    manifest = workspace / "Cargo.toml"
    manifest.write_text(
        manifest.read_text() + '\n[[example]]\nname = "bench_search"\ntest = true\n'
        '\n[[example]]\nname = "bench_layers"\ntest = true\n'
        'required-features = ["benchmark"]\n'
    )
    for name in ("bench_search", "bench_layers"):
        write_source(
            root,
            f"managym/examples/{name}.rs",
            '#[path = "curated/search.rs"]\nmod curated;\n'
            "#[test]\nfn curated_witness() { assert_eq!(curated::value(), 1); }\n",
        )
    shared = "managym/examples/curated/search.rs"
    repair = "pub fn value() -> u32 { 1 }\n"
    write_source(root, shared, repair)
    commit_workspace(root)

    monkeypatch.setenv("CARGO_TARGET_DIR", str(workspace / "target"))
    env = {**os.environ, "CARGO_BUILD_JOBS": "2"}
    write_source(root, shared, "pub fn value() -> u32 { 2 }\n")
    plan = verify_plan.build_plan(root, verify_plan.changed_paths(root, "HEAD"))
    assert plan.changed == (shared,)
    assert plan.gate_jobs == {shared: ("rust", "engine_budget")}
    assert plan.python == ()
    ordinary, feature = sorted(plan.rust, key=lambda check: check.features)
    assert ordinary.target == ("--example", "bench_search")
    assert ordinary.features == ()
    assert feature.target == ("--example", "bench_layers")
    assert feature.features == ("benchmark",)
    receipt = root / ".cache/verify-plan.json"
    for check in plan.rust:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            verify_plan.execute_rust_check(root, check, env)
        assert failure.value.returncode == 100
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(root, "HEAD")
    assert failure.value.returncode == 100
    assert not receipt.exists()

    write_source(root, shared, repair + "// Repaired fixture\n")
    verify_plan.run(root, "HEAD")
    passed = json.loads(receipt.read_text())
    assert passed["plan"]["changed"] == [shared]
    assert passed["result"] == "passed"
    assert len(passed["commands"]) == 2


@pytest.mark.usefixtures("require_nextest")
def test_manifest_edit_with_broken_benchmark_wiring_leaves_no_receipt(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    root = card_checkout
    monkeypatch.setenv("CARGO_TARGET_DIR", str(root / "managym/target"))
    # This workspace has a rules target and card targets, with no extension.
    rules = verify_plan.rust_binary("rules_tests")
    monkeypatch.setattr(verify_plan, "BROAD_RUST", (rules,))
    monkeypatch.setattr(verify_plan, "BROAD_PYTHON", ())
    manifest_path = "managym/Cargo.toml"
    manifest = root / manifest_path
    wired = manifest.read_text() + (
        '\n[package]\nname = "managym"\nversion = "0.1.0"\nedition = "2021"\n'
        '\n[dependencies]\nmanagym-engine = { path = "src" }\n'
        '\n[features]\nbenchmark = ["managym-engine/benchmark"]\n' + FOOTPRINT_EXAMPLE
    )
    manifest.write_text(wired)
    write_source(
        root,
        "managym/src/Cargo.toml",
        '[package]\nname = "managym-engine"\nversion = "0.1.0"\nedition = "2021"\n'
        "\n[features]\nbenchmark = []\n",
    )
    write_source(
        root,
        "managym/src/src/lib.rs",
        '#[cfg(feature = "benchmark")]\npub fn allocation_count() -> usize { 0 }\n',
    )
    write_source(root, "managym/tests/rules_tests.rs", "#[test]\nfn rules() {}\n")
    write_source(root, FOOTPRINT_SOURCE, FOOTPRINT_HARNESS)
    witness = verify_plan.ALLOCATION_TEST
    write_source(
        root,
        ALLOCATION_SOURCE,
        '#![cfg(feature = "benchmark")]\n'
        f"#[test]\nfn {witness}() {{ assert_eq!(managym_engine::allocation_count(), 0); }}\n",
    )
    commit_workspace(root)
    base = verify_plan.resolve_revision(root, "HEAD")
    receipt = root / ".cache/verify-plan.json"

    manifest.write_text(wired.replace('["managym-engine/benchmark"]', "[]"))
    assert verify_plan.changed_paths(root, base) == (manifest_path,)
    verify_plan.execute_rust_check(root, rules, {**os.environ, "CARGO_BUILD_JOBS": "2"})
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(root, base)
    assert failure.value.returncode == 101
    assert "cannot find function `allocation_count`" in capfd.readouterr().err
    assert not receipt.exists()

    manifest.write_text(wired + "# Benchmark feature wiring restored.\n")
    verify_plan.run(root, base)
    result = json.loads(receipt.read_text())
    assert result["base"] == base
    assert result["plan"]["changed"] == [manifest_path]
    assert result["result"] == "passed"
    assert any(
        check.get("required_tests") == BENCHMARK_REQUIREMENTS
        for check in result["plan"]["rust"]
    )


@pytest.mark.usefixtures("require_nextest")
def test_config_edits_apply_ci_policy_before_writing_a_receipt(
    benchmark_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = benchmark_checkout
    workspace = root / "managym"
    target = workspace / "target"
    monkeypatch.setenv("CARGO_TARGET_DIR", str(target))
    rules = verify_plan.rust_binary("rules_tests")
    monkeypatch.setattr(verify_plan, "BROAD_RUST", (rules,))
    monkeypatch.setattr(verify_plan, "BROAD_PYTHON", ())
    write_source(root, "managym/tests/rules_tests.rs", "#[test]\nfn rules() {}\n")
    witness = verify_plan.ALLOCATION_TEST
    write_source(
        root,
        ALLOCATION_SOURCE,
        f"#[test]\nfn {witness}() {{\n"
        "    std::thread::sleep(std::time::Duration::from_millis(500));\n"
        "}\n",
    )
    commit_workspace(root)
    base = verify_plan.resolve_revision(root, "HEAD")
    config = root / NEXTEST_CONFIG
    original = config.read_text()
    receipt = root / ".cache/verify-plan.json"
    env = {**os.environ, "CARGO_BUILD_JOBS": "2"}

    config.write_text(
        original
        + "\n[[profile.ci.overrides]]\n"
        + f"filter = 'test(={witness})'\n"
        + 'slow-timeout = { period = "20ms", terminate-after = 1 }\n'
    )
    assert verify_plan.changed_paths(root, base) == (NEXTEST_CONFIG,)
    verify_plan.execute_rust_check(root, rules, env)
    verify_plan.execute_rust_check(
        root, verify_plan.CardCheck(ALL_CARD_SELECTIONS), env
    )
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(root, base)
    assert failure.value.returncode == 100
    assert not receipt.exists()

    report_name = "reports/rust-checks.xml"
    renamed = original.replace("junit.xml", report_name)
    config.write_text(renamed)
    verify_plan.run(root, base)
    result = json.loads(receipt.read_text())
    assert result["base"] == base
    assert result["plan"]["changed"] == [NEXTEST_CONFIG]
    assert result["result"] == "passed"
    assert any(
        check.get("required_tests") == BENCHMARK_REQUIREMENTS
        for check in result["plan"]["rust"]
    )

    config.write_text(renamed + '\n[store]\ndir = "target/nextest"\n')
    with pytest.raises(FileNotFoundError, match=f"ci/{report_name}"):
        verify_plan.run(root, base)
    assert (
        witness
        in card_tests.junit_passes(target / "nextest" / "ci" / report_name)[
            "managym::content_pack_clone_allocations"
        ]
    )
    assert not receipt.exists()

    config.write_text(original)
    write_source(root, CARD_SOURCE, "// LEA card edit\n")
    verify_plan.run(root, base)
    result = json.loads(receipt.read_text())
    assert result["plan"]["changed"] == [CARD_SOURCE]
    assert result["result"] == "passed"
    (card,) = result["plan"]["rust"]
    assert card["selections"] == [
        {"target": target, "modules": [module], "whole": False, "required_tests": []}
        for target, module in (("catalog", "data_format"), ("h_l", "lea"))
    ]


def test_allocation_check_rejects_a_passing_report_without_its_witness(
    benchmark_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkout = benchmark_checkout
    write_source(checkout, ALLOCATION_SOURCE, "// edit\n")
    monkeypatch.setenv("CARGO_BUILD_JOBS", "7")
    build_jobs = []

    def report_other_pass(
        root: Path, command: verify_plan.Command, env: dict[str, str]
    ) -> None:
        assert root == checkout
        build_jobs.append(env["CARGO_BUILD_JOBS"])
        write_nextest_report(
            nextest_report(command.argv),
            {
                "managym::content_pack_clone_allocations": {"another_test": False},
                "managym::another_binary": {verify_plan.ALLOCATION_TEST: False},
            },
        )

    monkeypatch.setattr(verify_plan, "run_command", report_other_pass)
    with pytest.raises(ValueError, match=verify_plan.ALLOCATION_TEST):
        verify_plan.run(checkout, "HEAD")
    assert not (checkout / ".cache/verify-plan.json").exists()
    monkeypatch.setattr(
        verify_plan, "__file__", str(checkout / "scripts/verify_plan.py")
    )
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "benchmark-check"])
    assert verify_plan.main() == 1
    assert build_jobs == ["2", "7"]


@pytest.mark.parametrize(
    ("paths", "modules"),
    (
        ((CARD_SOURCE,), ("lea",)),
        ((CARD_TEST,), ("lea",)),
        ((CARD_SOURCE, CARD_TEST), ("lea",)),
        ((CARD_SOURCE, "managym/cards/data/ice.json"), ("ice", "lea")),
    ),
)
def test_card_edits_run_the_mounted_target(
    paths: tuple[str, ...], modules: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(ROOT, paths)

    data = (card_tests.CardTestSelection("catalog", ("data_format",)),)
    assert plan.rust == (
        verify_plan.CardCheck(
            (data if CARD_SOURCE in paths else ())
            + (card_tests.CardTestSelection("h_l", modules),)
        ),
    )
    assert plan.gate_jobs == {
        path: ("rust", "semantic_conformance") if path == CARD_TEST else ALL_GATE_JOBS
        for path in paths
    }
    assert plan.python == ()
    assert plan.extension_command() is None


def test_tla_and_stylesheet_edits_report_ci_jobs_for_both_paths() -> None:
    card = "managym/cards/data/tla.json"
    stylesheet = "academy/ui/src/app.css"

    plan = verify_plan.build_plan(ROOT, (card, stylesheet))

    assert plan.gate_jobs == {card: ALL_GATE_JOBS, stylesheet: ("frontend",)}
    assert plan.rust == (
        verify_plan.CardCheck(
            (
                card_tests.CardTestSelection("catalog", ("data_format",)),
                card_tests.CardTestSelection("tla", ("tla",)),
            )
        ),
    )
    assert plan.python == ()


@pytest.mark.parametrize(
    "paths",
    (
        (CARD_TARGET,),
        (CARD_TEST, CARD_TARGET),
    ),
)
def test_card_root_edits_check_the_whole_owning_binary(
    card_checkout: Path,
    paths: tuple[str, ...],
) -> None:
    plan = verify_plan.build_plan(card_checkout, paths)

    assert selected_cards(plan).selections == (
        card_tests.CardTestSelection("h_l", ("ice", "lea"), whole=True),
    )
    assert plan.gate_jobs == {
        path: ("rust", "semantic_conformance")
        if path in (CARD_TEST, CARD_TARGET)
        else ALL_GATE_JOBS
        for path in paths
    }
    assert plan.python == ()


@pytest.mark.parametrize(
    "path",
    (
        CARD_MANIFEST,
        "managym/Cargo.toml",
        NEXTEST_CONFIG,
        SHARED_CARD_SOURCE,
        "managym/cards/build.rs",
        "managym/cards/data/tokens.json",
        "managym/cards/data/emblems.json",
        "managym/cards/data/meld_results.json",
        "managym/cards/src/printings.rs",
        TEST_SUPPORT_SOURCE,
        "managym/tests/support/game.rs",
        "managym/tests/support/Cargo.toml",
    ),
)
def test_shared_card_changes_require_all_active_roots(
    benchmark_checkout: Path, path: str
) -> None:
    plan = verify_plan.build_plan(benchmark_checkout, (path,))
    assert selected_cards(plan).selections == ALL_CARD_SELECTIONS
    if path.startswith("managym/tests/support/"):
        assert set(plan.rust) == {selected_cards(plan), *verify_plan.BROAD_RUST}
        if path.endswith("/Cargo.toml"):
            assert set(plan.python) == set(verify_plan.BROAD_PYTHON)
        else:
            assert plan.python == ()


@pytest.mark.usefixtures("require_nextest")
@pytest.mark.parametrize(
    "source", (SHARED_CARD_SOURCE, TEST_SUPPORT_SOURCE, RULES_SOURCE)
)
def test_shared_regression_fails_the_card_behavior_without_a_receipt(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    source: str,
) -> None:
    root = card_checkout
    shared = root / source
    monkeypatch.setenv("CARGO_TARGET_DIR", str(root / "managym/target"))
    if source != SHARED_CARD_SOURCE:
        manifest = root / "managym/Cargo.toml"
        manifest.write_text(
            manifest.read_text()
            + '\n[package]\nname = "managym"\nversion = "0.1.0"\nedition = "2021"\n'
        )
        if source == TEST_SUPPORT_SOURCE:
            write_source(root, "managym/src/lib.rs", "")
            write_source(
                root,
                "managym/tests/support/Cargo.toml",
                '[package]\nname = "managym-test-support"\nversion = "0.1.0"\nedition = "2021"\n'
                '[lib]\npath = "cards.rs"\n',
            )
            dependency = 'managym-test-support = { path = "../tests/support" }'
            value = "managym_test_support::value()"
        else:
            write_source(
                root,
                "managym/src/lib.rs",
                '#[path = "flow/decision.rs"]\npub mod decision;\n',
            )
            dependency = 'managym = { path = ".." }'
            value = "managym::decision::value()"
        write_source(root, "managym/tests/rules_tests.rs", "#[test]\nfn rules() {}\n")
        manifest = root / CARD_MANIFEST
        manifest.write_text(
            manifest.read_text() + f"\n[dev-dependencies]\n{dependency}\n"
        )
        # The tiny workspace has one rules target and no Python extension.
        monkeypatch.setattr(
            verify_plan, "BROAD_RUST", (verify_plan.rust_binary("rules_tests"),)
        )
        monkeypatch.setattr(verify_plan, "BROAD_PYTHON", ())
    else:
        lib = root / "managym/cards/src/lib.rs"
        lib.write_text(lib.read_text() + "pub mod shared;\n")
        value = "managym_cards::shared::value()"
    write_source(root, source, "pub fn value() -> i32 { 3 }\n")
    failing_set = "ice" if source == RULES_SOURCE else "lea"
    write_source(
        root,
        f"managym/cards/tests/cards/{failing_set}.rs",
        f"#[test]\nfn shared_value() {{ assert_eq!({value}, 3); }}\n",
    )
    commit_workspace(root)

    shared.write_text("pub fn value() -> i32 { 4 }\n")
    changed = (source,)
    if source == RULES_SOURCE:
        write_source(root, CARD_SOURCE, "// LEA card edit\n")
        changed = (CARD_SOURCE, source)
    assert verify_plan.changed_paths(root, "HEAD") == changed
    receipt = root / ".cache/verify-plan.json"
    with pytest.raises(subprocess.CalledProcessError):
        verify_plan.run(root, "HEAD")
    assert any(
        "FAIL" in line and f"{failing_set}::shared_value" in line
        for line in capfd.readouterr().err.splitlines()
    )
    assert not receipt.exists()

    shared.write_text("pub fn value() -> i32 { 3 } // restored\n")
    verify_plan.run(root, "HEAD")
    result = json.loads(receipt.read_text())
    assert result["plan"]["changed"] == list(changed)
    assert len(result["commands"]) == (1 if source == SHARED_CARD_SOURCE else 2)


@pytest.mark.usefixtures("require_nextest", "current_extension")
@pytest.mark.parametrize("with_set_edit", (False, True))
def test_observability_failure_leaves_no_receipt(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    with_set_edit: bool,
) -> None:
    root = card_checkout
    monkeypatch.setenv("CARGO_TARGET_DIR", str(root / "managym/target"))
    rust_passes: dict[str, set[str]] = {}
    junit_passes = card_tests.junit_passes

    def record_passes(report: Path) -> dict[str, set[str]]:
        passed = junit_passes(report)
        rust_passes.update(passed)
        return passed

    monkeypatch.setattr(card_tests, "junit_passes", record_passes)
    manifest = root / "managym/Cargo.toml"
    manifest.write_text(
        manifest.read_text()
        + '\n[package]\nname = "managym-engine"\nversion = "0.1.0"\nedition = "2021"\n'
    )
    write_source(
        root, "managym/src/lib.rs", "pub mod agent { pub mod continuation; }\n"
    )
    write_source(
        root,
        CONTINUATION_SOURCE,
        "pub fn projected_value() -> i32 { 3 }\n"
        "#[test]\nfn builds_projection() { assert!(projected_value() > 0); }\n",
    )
    manifest = root / CARD_MANIFEST
    manifest.write_text(
        manifest.read_text()
        + '\n[dev-dependencies]\nmanagym-engine = { path = ".." }\n'
    )
    write_source(
        root,
        OBSERVABILITY_TEST,
        "use managym_engine::agent::continuation::projected_value;\n"
        "#[test]\nfn runtime_projection() { assert_eq!(projected_value(), 3); }\n"
        + EFFECT_WITNESS_SOURCE,
    )
    for test in (
        "tests/env/test_named_observation_layout.py",
        verify_plan.NATIVE_CAPACITIES,
        *EFFECT_PYTHON_CHECKS,
    ):
        write_source(root, test, "def test_observation() -> None:\n    assert True\n")
    commit_workspace(root)

    source = root / CONTINUATION_SOURCE
    original = source.read_text()
    source.write_text(original.replace("{ 3 }", "{ 4 }"))
    if with_set_edit:
        write_source(root, CARD_SOURCE, "// LEA card edit\n")
    receipt = root / ".cache/verify-plan.json"
    with pytest.raises(subprocess.CalledProcessError):
        verify_plan.run(root, "HEAD")
    assert "observability::runtime_projection" in capfd.readouterr().err
    assert not receipt.exists()

    source.write_text(original + "// projection repaired\n")
    rust_passes.clear()
    verify_plan.run(root, "HEAD")
    assert "agent::continuation::builds_projection" in rust_passes["managym-engine"]
    result = json.loads(receipt.read_text())
    assert result["result"] == "passed"
    assert len(result["commands"]) == 4
    assert all(
        result["python_files"][path] == "passed" for path in EFFECT_PYTHON_CHECKS
    )


def test_plan_preview_shows_commands_and_rust_requirements(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkout = card_checkout
    for target in (CARD_TARGET, OBSERVABILITY_TARGET):
        path = checkout / target
        path.write_text(path.read_text() + "\n")
    rules = "managym/tests/rules_tests.rs"
    write_source(checkout, rules, "")
    monkeypatch.setattr(
        verify_plan, "__file__", str(checkout / "scripts/verify_plan.py")
    )
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "plan", "--base", "HEAD"])

    assert verify_plan.main() == 0
    preview = json.loads(capsys.readouterr().out)
    assert preview["cargo_metadata"] == {
        "cwd": "managym",
        "argv": ["cargo", "metadata", "--locked", "--no-deps", "--format-version", "1"],
    }
    rules_check, card = verify_plan.build_plan(
        checkout, (CARD_TARGET, OBSERVABILITY_TARGET, rules)
    ).rust
    assert preview["rust"] == [
        {
            "commands": [{"cwd": "managym", "argv": list(rules_check.command().argv)}],
            "features": [],
            "required_tests": {},
        },
        {
            "commands": [{"cwd": "managym", "argv": list(card.command().argv)}],
            "card_targets": [
                {
                    "target": "h_l",
                    "modules": ["ice", "lea"],
                    "whole": True,
                    "required_tests": [],
                },
                {
                    "target": "observability",
                    "modules": ["observability"],
                    "whole": True,
                    "required_tests": [EFFECT_WITNESS],
                },
            ],
        },
    ]


def test_removing_a_card_mount_fails_without_editing_the_module(
    card_checkout: Path,
) -> None:
    (card_checkout / CARD_TARGET).write_text('#[path = "cards/ice.rs"]\nmod ice;\n')
    changed = verify_plan.changed_paths(card_checkout, "HEAD")
    assert changed == (CARD_TARGET,)
    with pytest.raises(ValueError, match="lea.rs is not mounted"):
        verify_plan.build_plan(card_checkout, changed)


def test_removing_a_card_test_target_fails(card_checkout: Path) -> None:
    (card_checkout / CARD_TARGET).unlink()
    with pytest.raises(ValueError, match="ice.rs is not mounted"):
        verify_plan.build_plan(card_checkout, (CARD_TARGET,))


@pytest.mark.parametrize(
    ("removed", "error"),
    (
        ((OBSERVABILITY_TEST,), r"Missing required card test .*observability\.rs"),
        (
            (OBSERVABILITY_TARGET,),
            r"observability\.rs is not mounted",
        ),
        (
            (OBSERVABILITY_TEST, OBSERVABILITY_TARGET),
            r"Missing required card test .*observability\.rs",
        ),
    ),
)
def test_required_witness_cannot_disappear(
    card_checkout: Path, removed: tuple[str, ...], error: str
) -> None:
    for path in removed:
        (card_checkout / path).unlink()
    report = write_card_report(card_checkout, observability=False)

    for junit in (report, None):
        with pytest.raises(ValueError, match=error):
            card_tests.check_catalog(card_checkout, junit)
    with pytest.raises(ValueError, match=error):
        verify_plan.run(card_checkout, "HEAD")
    assert not (card_checkout / ".cache/verify-plan.json").exists()


@pytest.mark.usefixtures("require_nextest")
@pytest.mark.parametrize("excluded", ("removed", "ignored"))
def test_exact_effect_witness_must_pass_in_local_and_ci_reports(
    card_checkout: Path, monkeypatch: pytest.MonkeyPatch, excluded: str
) -> None:
    root = card_checkout
    workspace = root / "managym"
    target = workspace / "target"
    monkeypatch.setenv("CARGO_TARGET_DIR", str(target))
    monkeypatch.setenv("CARGO_BUILD_JOBS", "2")
    source = root / OBSERVABILITY_TEST
    behavior = "#[test]\nfn other_observability_test() {}\n"
    config = root / NEXTEST_CONFIG
    config.write_text(
        f"[profile.default]\ndefault-filter = 'not test(={EFFECT_WITNESS})'\n"
        + config.read_text()
    )
    subprocess.run(
        ("cargo", "generate-lockfile", "--offline"), cwd=workspace, check=True
    )
    verify_plan.git(root, "add", "managym/Cargo.lock", NEXTEST_CONFIG)
    commit(root)
    witness = {"removed": "", "ignored": "#[ignore]\n" + EFFECT_WITNESS_SOURCE}
    source.write_text(behavior + witness[excluded])

    receipt = root / ".cache/verify-plan.json"
    write_source(root, ".cache/verify-plan.json", '{"result": "passed"}')
    error = (
        f"Missing required card tests in managym-cards::observability: {EFFECT_WITNESS}"
    )
    with pytest.raises(ValueError, match=error):
        verify_plan.run(root, "HEAD")
    assert not receipt.exists()

    command = verify_plan.CardCheck(ALL_CARD_SELECTIONS).command().argv
    report = target / "nextest/ci/junit.xml"
    subprocess.run(command, cwd=workspace, check=True)
    assert card_tests.junit_passes(report)["managym-cards::observability"] == {
        "observability::other_observability_test"
    }
    with pytest.raises(ValueError, match=error):
        card_tests.check_catalog(root, report)

    source.write_text(behavior + EFFECT_WITNESS_SOURCE)
    verify_plan.run(root, "HEAD")
    result = json.loads(receipt.read_text())
    assert result["result"] == "passed"
    assert result["plan"]["rust"] == [
        {
            "selections": [
                {
                    "target": "observability",
                    "modules": ["observability"],
                    "whole": False,
                    "required_tests": [EFFECT_WITNESS],
                },
            ],
        },
    ]
    report.unlink()
    subprocess.run(command, cwd=workspace, check=True)
    card_tests.check_catalog(root, report)
    card_tests.check_catalog(root)


def test_required_witness_may_move_with_its_cargo_target(card_checkout: Path) -> None:
    alternate = "managym/active/observability.rs"
    root = card_checkout / OBSERVABILITY_TARGET
    write_source(
        card_checkout,
        alternate,
        root.read_text().replace('"cards/', '"../cards/tests/cards/'),
    )
    root.unlink()
    manifest = card_checkout / CARD_MANIFEST
    manifest.write_text(
        manifest.read_text()
        + '\n[[test]]\nname = "observability"\npath = "../active/observability.rs"\n'
    )

    card_tests.check_catalog(card_checkout, write_card_report(card_checkout))
    plan = verify_plan.build_plan(card_checkout, (alternate,))
    assert selected_cards(plan).selections == (
        card_tests.CardTestSelection("observability", ("observability",), whole=True),
    )


def test_focused_card_and_whole_target_filters_keep_their_own_scope(
    card_checkout: Path,
) -> None:
    card = selected_cards(
        verify_plan.build_plan(card_checkout, (CARD_TARGET, CATALOG_TEST))
    )
    assert (
        card.command().argv[-1]
        == "(binary(=catalog) & test(/^(definitions)::/)) | binary(=h_l)"
    )


def test_whole_observability_binary_keeps_card_module_requirement() -> None:
    plan = verify_plan.build_plan(
        ROOT,
        (
            "managym/src/agent/observation_rows.rs",
            "managym/cards/tests/cards/observability.rs",
        ),
    )
    assert selected_cards(plan).selections == (
        card_tests.CardTestSelection("observability", ("observability",), whole=True),
    )


@pytest.mark.parametrize(
    ("path", "effect_projection"),
    (
        ("managym/src/agent/decision_memory.rs", False),
        ("managym/src/agent/observation.rs", False),
        ("managym/src/agent/observation_rows.rs", False),
        ("managym/src/agent/policy_history.rs", False),
        (CONTINUATION_SOURCE, True),
        ("managym/src/agent/shared_effects.rs", True),
        ("managym/src/agent/effect_execution.rs", True),
        ("managym/src/agent/record_vocabulary.rs", True),
    ),
)
@pytest.mark.parametrize("with_set_edit", (False, True))
def test_shared_observation_edits_select_the_card_witness(
    card_checkout: Path, path: str, effect_projection: bool, with_set_edit: bool
) -> None:
    paths = (CARD_SOURCE, path) if with_set_edit else (path,)
    plan = verify_plan.build_plan(card_checkout, paths)

    card = selected_cards(plan)
    selections = (
        card_tests.CardTestSelection("observability", ("observability",), whole=True),
    )
    if with_set_edit:
        selections = (
            card_tests.CardTestSelection("catalog", ("data_format",)),
            card_tests.CardTestSelection("h_l", ("lea",)),
            *selections,
        )
    assert card.selections == selections
    assert set(plan.rust) == {card, verify_plan.OBSERVATION}
    expected_python = {
        "tests/env/test_named_observation_layout.py",
        verify_plan.NATIVE_CAPACITIES,
    }
    if effect_projection:
        expected_python.update(EFFECT_PYTHON_CHECKS)
    assert set(plan.python) == expected_python
    assert plan.gate_jobs == dict.fromkeys(paths, ALL_GATE_JOBS)


def test_card_test_helper_selects_its_verifier_and_benchmark_consumers(
    checkout: Path,
) -> None:
    path = "scripts/card_tests.py"
    plan = verify_plan.build_plan(checkout, (path,))
    assert plan.gate_jobs == {path: ("rust", "python_unit")}
    assert plan.rust == ()
    assert plan.python == (
        "tests/infra/test_bench_card_rebuild.py",
        "tests/infra/test_verify_plan.py",
    )


@pytest.mark.parametrize(
    ("mounted", "error"),
    ((False, "is not mounted"), (True, "has no matching data/new_set.json")),
)
def test_behavior_file_needs_a_mount_and_a_data_file(
    card_checkout: Path, mounted: bool, error: str
) -> None:
    path = "managym/cards/tests/cards/new_set.rs"
    write_source(card_checkout, path, "")
    if mounted:
        target = card_checkout / CARD_TARGET
        target.write_text(
            target.read_text() + '\n#[path = "cards/new_set.rs"]\nmod new_set;\n'
        )
    with pytest.raises(ValueError, match=error):
        verify_plan.build_plan(card_checkout, (path,))


@pytest.mark.parametrize(
    "paths",
    (
        (RULES_SOURCE,),
        (CARD_SOURCE, RULES_SOURCE),
        (CARD_SOURCE, "managym/state/src/player.rs"),
        ("managym/state/Cargo.toml",),
    ),
)
def test_rules_inputs_include_all_card_targets_and_shared_checks(
    card_checkout: Path, paths: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(card_checkout, paths)

    assert plan.gate_jobs == dict.fromkeys(paths, ALL_GATE_JOBS)
    assert selected_cards(plan).selections == ALL_CARD_SELECTIONS
    assert set(plan.rust) == {selected_cards(plan), *verify_plan.BROAD_RUST}
    assert set(plan.python) == set(verify_plan.BROAD_PYTHON)


@pytest.mark.parametrize(
    "path",
    (
        GAME_SOURCE,
        GAME_OBJECT_SOURCE,
        "managym/src/allocator.rs",
        "managym/Cargo.toml",
        "managym/Cargo.lock",
        "managym/src/Cargo.toml",
        NEXTEST_CONFIG,
        ".cargo/config.toml",
        ".cargo/config",
        "managym/.cargo/config.toml",
        "managym/.cargo/config",
    ),
)
def test_clone_inputs_and_shared_config_add_the_named_benchmark_checks(
    benchmark_checkout: Path, path: str
) -> None:
    plan = verify_plan.build_plan(benchmark_checkout, (path,))

    jobs = ("rust",) if path == NEXTEST_CONFIG else ALL_GATE_JOBS
    assert plan.gate_jobs == {path: jobs}
    assert selected_cards(plan).selections == ALL_CARD_SELECTIONS
    (benchmark,) = set(plan.rust) - {selected_cards(plan), *verify_plan.BROAD_RUST}
    assert isinstance(benchmark, verify_plan.RustCheck)
    assert benchmark.features == ("benchmark",)
    expected = (
        BENCHMARK_REQUIREMENTS
        if path in verify_plan.SHARED_TEST_CONFIG
        else {ALLOCATION_BINARY: [verify_plan.ALLOCATION_TEST]}
    )
    assert benchmark.required_tests == {
        binary: tuple(tests) for binary, tests in expected.items()
    }
    assert set(plan.python) == set(
        verify_plan.BROAD_PYTHON if "integration" in jobs else ()
    )


@pytest.mark.parametrize(
    ("path", "binary", "jobs"),
    (
        (ALLOCATION_SOURCE, ALLOCATION_BINARY, ("rust", "semantic_conformance")),
        (FOOTPRINT_SOURCE, FOOTPRINT_BINARY, ("rust",)),
    ),
)
def test_benchmark_edits_select_only_the_affected_check(
    benchmark_checkout: Path, path: str, binary: str, jobs: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(benchmark_checkout, (path,))

    assert plan.gate_jobs == {path: jobs}
    assert plan.python == ()
    (benchmark,) = plan.rust
    assert isinstance(benchmark, verify_plan.RustCheck)
    assert benchmark.features == ("benchmark",)
    assert benchmark.required_tests == {binary: tuple(BENCHMARK_REQUIREMENTS[binary])}


@pytest.mark.parametrize(
    "helper",
    (
        "benchmark_footprint.rs",
        "benchmark_layers.rs",
        "benchmark_payments.rs",
        "benchmark_search.rs",
    ),
)
@pytest.mark.parametrize("with_card_edit", (False, True))
def test_benchmark_modules_select_all_feature_examples_alongside_card_checks(
    helper: str, with_card_edit: bool
) -> None:
    root = ROOT
    helper_path = f"managym/src/{helper}"
    paths = (CARD_SOURCE, helper_path) if with_card_edit else (helper_path,)
    plan = verify_plan.build_plan(root, paths)

    assert plan.gate_jobs == dict.fromkeys(paths, ALL_GATE_JOBS)
    assert plan.python == ()
    card_checks = (
        verify_plan.build_plan(root, (CARD_SOURCE,)).rust if with_card_edit else ()
    )
    examples = ("bench_footprint", "bench_layers", "bench_states")
    benchmark = verify_plan.RustCheck(
        "managym",
        tuple(arg for name in examples for arg in ("--example", name)),
        required_tests={
            FOOTPRINT_BINARY: (verify_plan.FOOTPRINT_TEST,),
            "managym::example/bench_layers": (),
            "managym::example/bench_states": (),
        },
        features=("benchmark",),
    )
    assert set(plan.rust) == {benchmark, *card_checks}


def test_benchmark_only_inputs_need_no_ordinary_route(
    card_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    harness = "managym/tests/additional_benchmark.rs"
    implementation = "managym/src/additional_benchmark.rs"
    write_source(card_checkout, harness, "#[test]\nfn required_test() {}\n")
    write_source(card_checkout, implementation, "// Feature-only implementation\n")
    target = verify_plan.RustTestTarget(
        "test",
        "additional_benchmark",
        inputs=(harness, implementation),
        features=("benchmark",),
        required_tests=("required_test",),
    )
    monkeypatch.setattr(verify_plan, "ALLOCATION_TARGET", target)

    plan = verify_plan.build_plan(card_checkout, (harness, implementation))

    assert plan.rust == (verify_plan.target_check((target,)),)
    assert plan.gate_jobs == {
        harness: ("rust", "semantic_conformance"),
        implementation: ALL_GATE_JOBS,
    }
    assert plan.python == ()
    assert plan.cargo_metadata is None


def test_binding_edit_selects_only_snapshot_checks(card_checkout: Path) -> None:
    path = "managym/src/python/bindings.rs"
    plan = verify_plan.build_plan(card_checkout, (path,))

    assert plan.gate_jobs == {path: ALL_GATE_JOBS}
    assert plan.rust == ()
    assert set(plan.python) == {
        verify_plan.VECTOR_SNAPSHOTS,
        "tests/env/test_game_snapshot.py",
    }


def test_layout_binding_edit_selects_only_named_layout_and_capacity_checks(
    card_checkout: Path,
) -> None:
    path = "managym/src/python/layout_bindings.rs"
    plan = verify_plan.build_plan(card_checkout, (path,))

    assert plan.gate_jobs == {path: ALL_GATE_JOBS}
    assert plan.rust == ()
    assert plan.python == (
        "tests/env/test_named_observation_layout.py",
        "tests/verify/test_native_buffer_capacities.py",
    )
    assert plan.extension_command() is not None


@pytest.mark.parametrize(
    "path",
    (
        "managym/src/agent/env/snapshot.rs",
        "managym/src/agent/env/snapshot/replay.rs",
        "managym/src/python/snapshot_bindings.rs",
    ),
)
def test_snapshot_edits_select_native_divergence_and_python_snapshot_checks(
    card_checkout: Path, path: str
) -> None:
    plan = verify_plan.build_plan(card_checkout, (path,))
    assert plan.gate_jobs == {path: ALL_GATE_JOBS}
    (native,) = plan.rust
    assert isinstance(native, verify_plan.RustCheck)
    witness = "agent::env::snapshot::replay::tests::checked_replay_reports_the_first_divergent_boundary"
    assert native.required_tests == {"managym-engine": (witness,)}
    assert native.command().argv[-1] == f"test(={witness})"
    assert plan.python == ("tests/env/test_game_snapshot.py",)


@pytest.mark.parametrize("name", ("msh.tsv", "sources.rs"))
def test_card_printings_data_selects_catalog_without_a_python_build(
    card_checkout: Path, name: str
) -> None:
    path = f"managym/cards/src/printings/{name}"
    plan = verify_plan.build_plan(card_checkout, (path,))
    assert selected_cards(plan).selections == (
        card_tests.CardTestSelection(
            "catalog", ("data_format", "definitions", "scryfall"), whole=True
        ),
    )
    assert verify_plan.PRINTING_CHECK in plan.rust
    assert verify_plan.ORACLE_LEDGER in plan.rust
    assert plan.gate_jobs == {path: ("rust", "integration")}
    assert plan.extension_command() is None


def test_oracle_classification_selects_the_offline_guard(
    card_checkout: Path,
) -> None:
    paths = (
        "managym/tests/fixtures/oracle_rulings/msh.jsonl",
        "managym/tests/fixtures/oracle_rulings/msh.none.txt",
    )
    plan = verify_plan.build_plan(card_checkout, paths)
    (check,) = plan.rust
    assert check.command().argv[-1] == (
        "test(=rules::oracle_rulings_ledger::oracle_rulings_ledger_is_valid)"
    )
    assert plan.gate_jobs == dict.fromkeys(paths, ("rust",))
    assert plan.cargo_metadata is None
    assert plan.extension_command() is None


def test_mechanic_rulings_shard_selects_its_offline_guard() -> None:
    path = "managym/tests/fixtures/mechanic_rulings/msh.jsonl"
    plan = verify_plan.build_plan(ROOT, (path,))
    assert plan.rust == (verify_plan.MECHANIC_LEDGER,)
    assert plan.gate_jobs == {path: ("rust",)}
    assert plan.cargo_metadata is None
    assert plan.extension_command() is None


@pytest.mark.parametrize(
    ("path", "python"),
    [
        (
            "managym/tests/fixtures/judge_qa.jsonl",
            ("tests/infra/test_judge_qa_census.py",),
        ),
        ("managym/tests/rules/judge_qa_ledger.rs", ()),
    ],
)
def test_judge_qa_ledger_selects_focused_offline_checks(path, python):
    plan = verify_plan.build_plan(ROOT, (path,))
    assert plan.rust == (verify_plan.JUDGE_QA_LEDGER,)
    assert plan.python == python
    assert plan.cargo_metadata is None
    assert plan.extension_command() is None


@pytest.mark.parametrize(
    ("path", "other_tests", "rust_checks", "jobs"),
    [
        (
            "managym/tests/fixtures/judge_qa_index.json",
            (),
            (verify_plan.CR_CITATIONS,),
            ("rust", "python_unit"),
        ),
        ("scripts/judge_qa_census.py", (), (), ("python_unit",)),
        (
            "scripts/external_census.py",
            (
                "tests/infra/test_external_census.py",
                "tests/infra/test_rulings_census.py",
            ),
            (),
            ("python_unit",),
        ),
    ],
)
def test_judge_qa_inputs_select_the_census_without_native_build(
    path, other_tests, rust_checks, jobs
):
    plan = verify_plan.build_plan(ROOT, (path,))
    assert plan.python == tuple(
        sorted(("tests/infra/test_judge_qa_census.py", *other_tests))
    )
    assert plan.rust == rust_checks
    assert plan.gate_jobs == {path: jobs}
    assert plan.extension_command() is None


@pytest.mark.parametrize(
    ("path", "academy_tests"),
    [
        ("managym/cards/tests/cards/check_scryfall.py", ()),
        ("managym/tests/fixtures/scryfall_exceptions.json", ()),
        ("scripts/refresh_card_fixture.py", ()),
        ("managym/academy/card_faces.py", ("tests/academy/test_card_faces.py",)),
    ],
)
def test_printed_face_checks_select_focused_python_tests(
    path: str, academy_tests: tuple[str, ...]
) -> None:
    plan = verify_plan.build_plan(ROOT, (path,))
    assert plan.python == (*academy_tests, "tests/infra/test_check_scryfall.py")
    assert not plan.rust
    assert plan.cargo_metadata is None
    assert plan.extension_command() is not None


def test_scryfall_snapshot_selects_both_offline_verifiers() -> None:
    path = "managym/tests/fixtures/scryfall_cards/msh.jsonl"
    plan = verify_plan.build_plan(ROOT, (path,))
    assert plan.python == ("tests/infra/test_check_scryfall.py",)
    assert plan.rust == (verify_plan.rust_binary("conformance_tests"),)
    assert plan.gate_jobs == {path: ("rust", "python_unit", "semantic_conformance")}
    assert plan.cargo_metadata is None
    assert plan.extension_command() is not None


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

    commands: list[verify_plan.Command] = []
    plan = verify_plan.build_plan(checkout, (path,))
    rust_commands = [check.command().argv for check in plan.rust]

    def run_check(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        commands.append(
            verify_plan.Command(cwd.relative_to(checkout).as_posix(), command)
        )
        if not rust_passes:
            raise subprocess.CalledProcessError(101, command)
        if command[1:3] == ("nextest", "run"):
            cases = dict.fromkeys(verify_plan.VECTOR_SLOT_TESTS, False)
            write_nextest_report(nextest_report(command), {"managym-engine": cases})
        elif command[1:3] == ("-m", "pytest"):
            Path(command[-1]).write_text(
                '<testsuite><testcase file="tests/env/test_observation.py"/></testsuite>'
            )

    monkeypatch.setattr(
        verify_plan,
        "subprocess",
        SimpleNamespace(check_output=subprocess.check_output, run=run_check),
    )
    receipt = checkout / ".cache/verify-plan.json"
    if not rust_passes:
        with pytest.raises(subprocess.CalledProcessError) as failure:
            verify_plan.run(checkout, "HEAD")
        assert failure.value.returncode == 101
        assert [command.argv[:-2] for command in commands] == rust_commands[:1]
        assert not receipt.exists()
        return

    def build(
        root: Path, command: verify_plan.Command, env: dict[str, str]
    ) -> verify_plan.Command:
        commands.append(command)
        return command

    monkeypatch.setattr(verify_plan, "build_extension", build)
    verify_plan.run(checkout, "HEAD")
    assert [command.argv[:-2] for command in commands[:-2]] == rust_commands
    assert commands[-2] == plan.extension_command()
    assert commands[-1].argv[:-2] == plan.python_command().argv
    assert [command.cwd for command in commands] == ["managym"] * (
        len(rust_commands) + 1
    ) + ["."]
    result = json.loads(receipt.read_text())
    assert result["plan"]["gate_jobs"] == {path: list(ALL_GATE_JOBS)}
    assert result["commands"] == [
        {"cwd": command.cwd, "argv": list(command.argv)} for command in commands
    ]


@pytest.mark.usefixtures("require_nextest")
def test_rust_only_fallback_fails_and_retries(
    checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CARGO_TARGET_DIR", str(checkout / "managym/target"))
    path = "managym/tests/fixtures/rules_value.rs"
    write_source(
        checkout,
        "managym/Cargo.toml",
        '[package]\nname = "managym"\nversion = "0.1.0"\nedition = "2021"\n'
        '[workspace]\nmembers = ["engine"]\n',
    )
    write_source(checkout, "managym/src/lib.rs", "")
    write_source(
        checkout,
        "managym/engine/Cargo.toml",
        '[package]\nname = "managym-engine"\nversion = "0.1.0"\nedition = "2021"\n',
    )
    names = (test.rsplit("::", 1)[1] for test in verify_plan.VECTOR_SLOT_TESTS)
    write_source(
        checkout,
        "managym/engine/src/lib.rs",
        "#[cfg(test)]\nmod agent { mod vector_env { mod tests {\n"
        + "".join(f"#[test]\nfn {name}() {{}}\n" for name in names)
        + "} } }\n",
    )
    write_source(
        checkout,
        "managym/tests/rules_tests.rs",
        'include!("fixtures/rules_value.rs");\n'
        "#[test]\nfn rules() { assert_eq!(VALUE, 1); }\n",
    )
    write_source(
        checkout, "managym/tests/conformance_tests.rs", "#[test]\nfn conformance() {}\n"
    )
    write_source(checkout, path, "const VALUE: i32 = 1;\n")
    commit_workspace(checkout)

    write_source(checkout, path, "const VALUE: i32 = 2;\n")
    receipt = checkout / ".cache/verify-plan.json"
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 100
    assert not receipt.exists()

    write_source(checkout, path, "const VALUE: i32 = 1; // repaired\n")
    verify_plan.run(checkout, "HEAD")
    result = json.loads(receipt.read_text())
    assert result["plan"]["gate_jobs"] == {path: ["rust", "semantic_conformance"]}
    assert result["plan"]["python"] == []
    assert {entry["argv"][0] for entry in result["commands"]} == {"cargo"}


@pytest.mark.usefixtures("current_extension")
def test_python_only_fallback_fails_and_retries(checkout: Path) -> None:
    path = "manabot/training/loops/self_play.py"
    write_source(checkout, path, "VALUE = 1\n")
    for test_file in verify_plan.BROAD_PYTHON:
        write_source(
            checkout,
            test_file,
            "from runpy import run_path\n\n"
            f"def test_value() -> None:\n    assert run_path({path!r})['VALUE'] == 1\n",
        )
    verify_plan.git(checkout, "add", ".")
    commit(checkout)

    write_source(checkout, path, "VALUE = 2\n")
    receipt = checkout / ".cache/verify-plan.json"
    with pytest.raises(subprocess.CalledProcessError) as failure:
        verify_plan.run(checkout, "HEAD")
    assert failure.value.returncode == 1
    assert not receipt.exists()

    write_source(checkout, path, "VALUE = 1  # repaired\n")
    verify_plan.run(checkout, "HEAD")
    result = json.loads(receipt.read_text())
    assert result["plan"]["gate_jobs"] == {path: ["integration"]}
    assert result["plan"]["rust"] == []
    assert result["python_files"] == dict.fromkeys(verify_plan.BROAD_PYTHON, "passed")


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
@pytest.mark.parametrize("witness", ("passed", "missing", "skipped"))
def test_required_rust_tests_must_pass_in_the_selected_run(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    paths: tuple[str, ...],
    witness: str,
) -> None:
    (slots,) = (
        check
        for check in verify_plan.build_plan(card_checkout, paths).rust
        if isinstance(check, verify_plan.RustCheck)
        and check.package == "managym-engine"
    )
    plan = verify_plan.VerificationPlan(paths, {}, (slots,), ())
    selected = dict.fromkeys(verify_plan.VECTOR_SLOT_TESTS, False)
    required = verify_plan.VECTOR_SLOT_TESTS[-1]
    if witness == "missing":
        del selected[required]
    elif witness == "skipped":
        selected[required] = True
    selected["agent::vector_env::tests::another_vector_test"] = False
    commands: list[tuple[str, ...]] = []

    def run_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        commands.append(command)
        write_nextest_report(nextest_report(command), {"managym-engine": selected})

    monkeypatch.setattr(
        verify_plan,
        "subprocess",
        SimpleNamespace(check_output=subprocess.check_output, run=run_tests),
    )
    monkeypatch.setattr(verify_plan, "build_plan", lambda root, changed: plan)
    write_source(card_checkout, ".cache/verify-plan.json", '{"result": "passed"}')
    receipt = card_checkout / ".cache/verify-plan.json"
    if witness == "passed":
        verify_plan.run(card_checkout, "HEAD")
        assert json.loads(receipt.read_text())["result"] == "passed"
    else:
        with pytest.raises(ValueError, match=f"Missing exact Rust tests.*{required}"):
            verify_plan.run(card_checkout, "HEAD")
        assert not receipt.exists()
    assert [command[:-2] for command in commands] == [slots.command().argv]


@pytest.mark.parametrize(
    ("replacement", "error"),
    (
        (None, None),
        ("mod lea { #[test] fn unrelated() {} }", "require unconditional"),
        ('#[path = "elsewhere/lea.rs"]\nmod lea;', "mounts unexpected"),
        ('#[cfg(any())]\n#[path = "cards/lea.rs"]\nmod lea;', "require unconditional"),
        (
            '#[path = "cards/lea.rs"]\n// comment\n#[cfg(any())]\nmod lea;',
            "require unconditional",
        ),
    ),
)
def test_catalog_and_verifier_agree_on_relocated_root(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement: str | None,
    error: str | None,
) -> None:
    checkout = card_checkout
    target = checkout / CARD_TARGET
    alternate = "managym/active/h_l.rs"
    mounts = (
        target.read_text()
        .replace(
            '#[path = "cards/lea.rs"]\nmod lea;',
            replacement
            if replacement is not None
            else '#[path = "cards/lea.rs"]\nmod lea;',
        )
        .replace('"cards/', '"../cards/tests/cards/')
    )
    write_source(checkout, alternate, mounts)
    target.unlink()
    manifest = checkout / CARD_MANIFEST
    manifest.write_text(
        manifest.read_text() + '\n[[test]]\nname = "h_l"\npath = "../active/h_l.rs"\n'
    )
    write_source(checkout, ".cache/verify-plan.json", '{"result": "passed"}')
    receipt = checkout / ".cache/verify-plan.json"
    report = write_card_report(checkout)
    if error is not None:
        with pytest.raises(ValueError, match=error):
            card_tests.check_catalog(checkout, report)
        with pytest.raises(ValueError, match=error):
            bench_card_rebuild.test_mounts(checkout)
        with pytest.raises(ValueError, match=error):
            verify_plan.run(checkout, "HEAD")
        assert not receipt.exists()
        return

    assert not target.exists()
    assert card_tests.card_test_sources(checkout)["h_l"] == checkout / alternate
    assert bench_card_rebuild.test_mounts(checkout)["lea"] == "h_l"
    card_tests.check_catalog(checkout, report)
    assert selected_cards(
        verify_plan.build_plan(checkout, (alternate,))
    ).selections == (card_tests.CardTestSelection("h_l", ("ice", "lea"), whole=True),)
    card = selected_cards(
        verify_plan.build_plan(checkout, verify_plan.changed_paths(checkout, "HEAD"))
    )
    commands = stub_card_nextest(
        monkeypatch,
        card,
        {
            "catalog": {
                "data_format::behavior_test": False,
                "definitions::behavior_test": False,
                "scryfall::behavior_test": False,
            },
            "h_l": {"ice::behavior_test": False, "lea::behavior_test": False},
            "observability": {EFFECT_WITNESS: False},
        },
    )
    verify_plan.run(checkout, "HEAD")
    assert [command[:-2] for command in commands] == [card.command().argv]
    assert json.loads(receipt.read_text())["result"] == "passed"


def stub_card_nextest(
    monkeypatch: pytest.MonkeyPatch,
    card: verify_plan.CardCheck,
    tests: dict[str, dict[str, bool]] | None,
) -> list[tuple[str, ...]]:
    commands: list[tuple[str, ...]] = []

    def run_tests(
        command: tuple[str, ...], *, cwd: Path, env: dict[str, str], check: bool
    ) -> None:
        assert command[:-2] == card.command().argv
        commands.append(command)
        report = nextest_report(command)
        if tests is not None:
            write_nextest_report(
                report,
                {f"managym-cards::{binary}": cases for binary, cases in tests.items()},
            )

    monkeypatch.setattr(
        verify_plan,
        "subprocess",
        SimpleNamespace(check_output=subprocess.check_output, run=run_tests),
    )
    return commands


@pytest.mark.parametrize("witness", ("passed", "missing", "skipped"))
def test_batched_card_run_requires_a_pass_in_each_owning_binary(
    card_checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    witness: str,
) -> None:
    for path in (CARD_TEST, CATALOG_TEST):
        source = card_checkout / path
        source.write_text(source.read_text() + "// edit\n")
    plan = verify_plan.build_plan(
        card_checkout, verify_plan.changed_paths(card_checkout, "HEAD")
    )
    card = selected_cards(plan)
    assert card.command().argv[-1] == (
        "(binary(=catalog) & test(/^(definitions)::/)) | (binary(=h_l) & test(/^(lea)::/))"
    )
    commands = stub_card_nextest(
        monkeypatch,
        card,
        {
            "catalog": {
                "definitions::behavior_test": False,
                "lea::behavior_test": False,
            },
            "h_l": {}
            if witness == "missing"
            else {"lea::behavior_test": witness == "skipped"},
        },
    )
    if witness != "passed":
        with pytest.raises(
            ValueError, match="No runnable card tests in managym-cards::h_l for lea"
        ):
            verify_plan.run(card_checkout, "HEAD")
        assert not (card_checkout / ".cache/verify-plan.json").exists()
    else:
        verify_plan.run(card_checkout, "HEAD")
    assert len(commands) == 1


def test_stale_nextest_report_leaves_no_receipt(
    card_checkout: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = card_checkout
    write_source(root, CARD_SOURCE, "// LEA edit\n")
    card = selected_cards(verify_plan.build_plan(root, (CARD_SOURCE,)))
    stub_card_nextest(
        monkeypatch,
        card,
        {
            "catalog": {"data_format::behavior_test": False},
            "h_l": {"lea::behavior_test": False},
        },
    )
    verify_plan.run(root, "HEAD")
    receipt = root / ".cache/verify-plan.json"
    (previous_command,) = json.loads(receipt.read_text())["commands"]
    assert not Path(previous_command["argv"][-1].removeprefix("manabot:")).exists()
    report = write_card_report(root)
    stale = root / "managym/target/nextest/ci/junit.xml"
    stale.parent.mkdir(parents=True)
    stale.write_bytes(report.read_bytes())

    commands = stub_card_nextest(monkeypatch, card, None)
    with pytest.raises(FileNotFoundError, match="junit.xml"):
        verify_plan.run(root, "HEAD")
    (command,) = commands
    assert command[-1] != previous_command["argv"][-1]
    assert not receipt.exists()


def test_python_only_diff_must_build_committed_native_source_before_pytest(
    checkout: Path,
    extension: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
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
        '[ "$1 $2 $3 $4 $5 $6" = "run --no-sync --project .. maturin build" ] || exit 99\n'
        '[ "$(basename "$PWD")" = managym ] || exit 98\n'
        'case "$(cat src/python/bindings.rs)" in\n'
        "  compile_error!*) exit 101 ;;\n"
        "esac\n"
        "for output_dir do :; done\n"
        'cp ../.cache/managym.whl "$output_dir/"\n'
    )
    uv.chmod(0o755)
    monkeypatch.setenv("PATH", str(binaries) + os.pathsep + os.environ["PATH"])
    receipt = checkout / ".cache/verify-plan.json"
    receipt.write_text('{"result": "passed"}')
    pytest_ran = checkout / ".cache/pytest-ran"
    monkeypatch.setattr(
        verify_plan, "__file__", str(checkout / "scripts/verify_plan.py")
    )
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "plan", "--base", "HEAD"])
    assert verify_plan.main() == 0
    preview = json.loads(capsys.readouterr().out)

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
    assert build["cwd"] == preview["build_extension"]["cwd"] == "managym"
    assert build["argv"][:-2] == preview["build_extension"]["argv"]
    assert build["argv"][2:7] == ["--no-sync", "--project", "..", "maturin", "build"]
    assert build["argv"][build["argv"].index("--interpreter") + 1] == sys.executable
    assert pytest_command["cwd"] == preview["python"]["cwd"] == "."
    assert pytest_command["argv"][:-2] == preview["python"]["argv"]
    assert pytest_command["argv"][1:3] == ["-m", "pytest"]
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


@pytest.mark.parametrize("path", ("README.md", "academy/ui/src/app.css"))
def test_no_local_checks_prints_gate_jobs_and_clears_receipt(
    checkout: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    path: str,
) -> None:
    write_source(checkout, path, "edited\n")
    write_source(checkout, ".cache/verify-plan.json", '{"result": "passed"}')
    monkeypatch.setattr(
        verify_plan, "__file__", str(checkout / "scripts/verify_plan.py")
    )
    monkeypatch.setattr(sys, "argv", ["verify_plan.py", "plan", "--base", "HEAD"])
    assert verify_plan.main() == 0
    jobs = ["frontend"] if path.endswith(".css") else []
    preview = json.loads(capsys.readouterr().out)
    assert preview["gate_jobs"] == {path: jobs}
    assert preview["rust"] == [] and preview["python"] is None

    verify_plan.run(checkout, "HEAD")
    assert capsys.readouterr().out.splitlines() == [
        "No local checks selected.",
        f'"{path}" — CI jobs: {", ".join(jobs) or "none"}',
    ]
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


def test_missing_python_tools_name_the_setup_before_any_build(
    checkout: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_source(checkout, "manabot/env/observation.py", "# Native consumer\n")
    empty_environment = tmp_path / "empty/bin"
    empty_environment.mkdir(parents=True)
    monkeypatch.setattr(sys, "executable", str(empty_environment / "python3"))

    def build(
        root: Path, plan: verify_plan.VerificationPlan, env: dict[str, str]
    ) -> verify_plan.ExecutedChecks:
        raise AssertionError("checks started without Maturin")

    monkeypatch.setattr(verify_plan, "execute_plan", build)
    with pytest.raises(ValueError, match="--extra play"):
        verify_plan.run(checkout, "HEAD")
    assert not (checkout / ".cache/verify-plan.json").exists()


def test_unknown_base_names_the_revision() -> None:
    result = subprocess.run(
        [sys.executable, "scripts/verify_plan.py", "plan", "--base", "no-such-rev"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "'no-such-rev' names no commit" in result.stderr


def test_build_managym_extension_falls_back_to_uv_extra_play(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from scripts import build_managym_extension

    monkeypatch.setattr(build_managym_extension, "which", lambda _: None)
    macos_cmd = build_managym_extension.maturin_command(
        tmp_path, tmp_path / "wheels", platform="darwin"
    )
    assert macos_cmd[:6] == [
        "uv",
        "run",
        "--project",
        str(tmp_path),
        "--extra",
        "play",
    ]
    assert macos_cmd[6] == "maturin"
    assert "--compatibility" not in macos_cmd

    linux_cmd = build_managym_extension.maturin_command(
        tmp_path, tmp_path / "wheels", platform="linux", maturin="/venv/bin/maturin"
    )
    assert linux_cmd[0] == "/venv/bin/maturin"
    assert "--compatibility" in linux_cmd


def test_engine_doc_selects_its_snippet_and_table_guards() -> None:
    plan = verify_plan.build_plan(ROOT, ("docs/engine.md",))

    assert set(plan.rust) == {verify_plan.ENGINE_DOC_SNIPPETS, verify_plan.CR_CITATIONS}
    assert plan.python == (verify_plan.CONTEXT_DOCS,)
    assert plan.extension_command() is None


@pytest.mark.parametrize("path", ("docs/development.md", "managym/README.md"))
def test_cr_citation_docs_select_focused_rust_guard(path: str) -> None:
    plan = verify_plan.build_plan(ROOT, (path,))

    assert plan.rust == (verify_plan.CR_CITATIONS,)
    assert plan.python == ()
    assert plan.gate_jobs == {path: ("rust",)}
    assert plan.extension_command() is None


def test_library_module_edits_select_hygiene_and_public_api_guards(
    checkout: Path,
) -> None:
    manabot_plan = verify_plan.build_plan(
        checkout, ("manabot/recipes/limited_pools.py",)
    )
    assert {verify_plan.MODULE_HYGIENE, verify_plan.PUBLIC_API} <= set(
        manabot_plan.python
    )

    academy_plan = verify_plan.build_plan(checkout, ("managym/academy/server.py",))
    assert academy_plan.python == (verify_plan.MODULE_HYGIENE,)
    assert academy_plan.rust == ()
    assert academy_plan.extension_command() is None


def test_card_test_filterset_maps_digit_leading_sets_to_rust_modules() -> None:
    selection = card_tests.CardTestSelection("a_g", ("5dn", "lea"))
    assert "_5dn" in selection.filterset()
    assert "|5dn" not in selection.filterset()
