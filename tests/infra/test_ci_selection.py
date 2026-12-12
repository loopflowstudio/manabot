"""CI selection must isolate packages without silently skipping dependencies."""

import json
import os
from pathlib import Path
import re
import subprocess

import pytest

from scripts import card_tests, verify_plan

ROOT = Path(__file__).resolve().parents[2]
SELECTOR = ROOT / ".github/ci/select-tests.sh"
JOBS = {
    "rust",
    "python_unit",
    "integration",
    "academy_integration",
    "protocol_v1",
    "semantic_conformance",
    "frontend",
    "clean_machine_play",
    "engine_budget",
}


def parse_selected(lines: list[str]) -> set[str]:
    outputs = dict(line.split("=", 1) for line in lines)
    assert set(outputs) == JOBS
    assert set(outputs.values()) <= {"true", "false"}
    return {job for job, value in outputs.items() if value == "true"}


def selected(
    paths: list[str], *, full: bool = False, only: list[str] | None = None
) -> set[str]:
    flags = ["--all"] if full else ["--only", *only] if only else []
    result = subprocess.run(
        ["bash", str(SELECTOR), *flags],
        input="".join(path + "\0" for path in paths),
        text=True,
        capture_output=True,
        check=True,
    )
    return parse_selected(result.stdout.splitlines())


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("docs/design.md", {"rust"}),
        ("docs/engine.md", {"rust", "python_unit"}),
        ("AGENTS.md", {"python_unit"}),
        ("CLAUDE.md", {"python_unit"}),
        ("managym/academy/AGENTS.md", {"python_unit"}),
        ("manabot/training/CLAUDE.md", {"python_unit"}),
        ("experiments/ledger.tsv", {"python_unit"}),
        ("manabot/RESEARCH.md", {"python_unit"}),
        ("scripts/audit_rules.py", {"python_unit"}),
        ("scripts/external_census.py", {"python_unit"}),
        ("scripts/judge_qa_census.py", {"python_unit"}),
        ("scripts/rulings_census.py", {"python_unit"}),
        ("managym/cards/src/printings/msh.tsv", {"rust", "integration"}),
        ("managym/cards/src/printings/sources.rs", {"rust", "integration"}),
        ("managym/tests/fixtures/oracle_rulings/msh.jsonl", {"rust"}),
        ("managym/tests/fixtures/oracle_rulings/msh.none.txt", {"rust"}),
        ("managym/tests/fixtures/mechanic_rulings/msh.jsonl", {"rust"}),
        ("scripts/cards/coverage.py", {"python_unit"}),
        ("scripts/cards/limited_sheets.py", {"python_unit"}),
        ("scripts/cards/refresh_printings.py", {"python_unit"}),
        ("managym/cards/tests/cards/check_scryfall.py", {"python_unit"}),
        ("managym/tests/fixtures/scryfall_exceptions.json", {"python_unit"}),
        ("managym/tests/fixtures/judge_qa.jsonl", {"rust", "python_unit"}),
        ("managym/tests/fixtures/judge_qa_index.json", {"rust", "python_unit"}),
        ("scripts/refresh_card_fixture.py", {"python_unit"}),
        (
            "managym/tests/fixtures/scryfall_cards/msh.jsonl",
            {"rust", "python_unit", "semantic_conformance"},
        ),
        (
            "managym/academy/card_faces.py",
            {"python_unit", "academy_integration", "protocol_v1"},
        ),
        (".lf/wave/coverage/targets.tsv", {"python_unit"}),
        (".lf/wave/coverage/targets/sos-spg.tsv", {"python_unit"}),
        (".lf/wave/coverage/review.jsonl", {"python_unit"}),
        (".lf/wave/coverage/research/standard-2026-11/sets/fdn.jsonl", set()),
        ("tests/semantic/fixtures/elemental/decks.json", {"academy_integration"}),
        ("academy/README.md", set()),
        ("manabot/README.md", {"integration"}),
        ("scratch/notes.md", set()),
        ("website/app.py", {"python_unit"}),
        ("tests/infra/test_ci_selection.py", {"python_unit"}),
        ("tests/infra/test_external_consumer.py", {"python_unit", "integration"}),
        ("tests/fixtures/trophy_pool_cards/hob.json", {"python_unit", "integration"}),
        ("experiments/data.manifest.json", {"python_unit", "integration"}),
        ("tests/config/test_load.py", {"integration"}),
        ("tests/academy/test_qwen_policy.py", {"integration"}),
        (
            "tests/academy/test_play_launcher.py",
            {"python_unit", "protocol_v1", "clean_machine_play"},
        ),
        (
            "tests/academy/test_clean_machine_verifier.py",
            {"python_unit", "clean_machine_play"},
        ),
        ("tests/model/test_world.py", {"academy_integration"}),
        ("tests/semantic/test_elemental_world.py", {"academy_integration"}),
        ("tests/semantic/test_decklist_import.py", {"academy_integration"}),
        ("tests/test_public_api_contract.py", {"integration"}),
        ("tests/public_api.json", {"integration"}),
        ("scripts/public_api.py", {"integration"}),
        ("academy/ui/src/lib/components/Card.svelte", {"frontend"}),
        ("academy/ui/src/lib/components/a card.svelte", {"frontend"}),
        ("academy/ui/package-lock.json", {"frontend", "clean_machine_play"}),
        ("manabot/training/updates/ppo.py", {"integration"}),
        ("manabot/experiment/setup.py", {"integration"}),
        ("experiments/protocols/recipe.md", {"integration"}),
        ("docs/experiment-metrics.md", {"integration"}),
        ("manabot/semantic/learning.py", {"integration"}),
        (
            "managym/academy/server.py",
            {"academy_integration", "protocol_v1", "frontend"},
        ),
        ("managym/academy/recording.py", {"academy_integration", "protocol_v1"}),
        ("scripts/play.py", {"python_unit", "protocol_v1", "clean_machine_play"}),
        ("managym/src/flow/decision.rs", JOBS),
        ("managym/src/Cargo.toml", JOBS),
        ("managym/src/extension.rs", JOBS),
        ("managym/state/Cargo.toml", JOBS),
        ("managym/cards/Cargo.toml", JOBS),
        ("managym/cards/build.rs", JOBS),
        ("managym/cards/data/tokens.json", JOBS),
        ("managym/state/src/card.rs", JOBS),
        ("managym/cards/data/tla.json", JOBS),
        ("managym/cards/tests/cards/tla.rs", {"rust", "semantic_conformance"}),
        ("managym/cards/tests/fixtures/rust_literals.txt", {"rust", "python_unit"}),
        ("managym/cards/tests/fixtures/rust_literals.json", {"rust", "python_unit"}),
        ("managym/.config/nextest.toml", {"rust"}),
        ("content/semantic/current/setups.json", JOBS),
        ("uv.lock", JOBS),
        ("pyproject.toml", JOBS),
        (".github/workflows/ci.yml", JOBS),
        (".github/ci/select-tests.sh", JOBS),
        (".github/workflows/manabot-integration.yml", {"python_unit", "integration"}),
        (
            ".github/workflows/academy-integration.yml",
            {"python_unit", "academy_integration"},
        ),
        (".github/workflows/engine-budget.yml", {"python_unit", "engine_budget"}),
        (".github/workflows/stress-states-nightly.yml", {"python_unit"}),
        (".github/workflows/ability-coverage-nightly.yml", {"python_unit"}),
        (".github/workflows/macos-nightly.yml", {"python_unit"}),
        (".github/workflows/baseline.yml", {"python_unit"}),
        ("managym/examples/bench_search.rs", {"rust", "engine_budget"}),
        ("managym/examples/bench_footprint.rs", {"rust"}),
        ("managym/examples/bench_states.rs", {"rust"}),
        ("managym/examples/bench_states/msh_history.rs", {"rust"}),
        ("managym/examples/bench_steps.rs", {"rust", "engine_budget"}),
        ("managym/examples/curated/mod.rs", {"rust", "engine_budget"}),
        ("managym/examples/curated/search.rs", {"rust", "engine_budget"}),
        ("managym/perf/baseline.json", {"engine_budget"}),
        ("managym/perf/stress_states.json", {"python_unit"}),
        ("managym/examples/export_experience_protocol.rs", JOBS),
        ("scripts/engine_budget.py", {"python_unit", "engine_budget"}),
        ("scripts/stress_states.py", {"python_unit"}),
        ("scripts/nightly_report.py", {"python_unit"}),
        ("scripts/build_managym_extension.py", {"rust", "python_unit"}),
        ("scripts/card_tests.py", {"rust", "python_unit"}),
        ("scripts/verify_plan.py", {"rust", "python_unit"}),
        ("scripts/bench_card_rebuild.py", {"python_unit"}),
        ("unknown-new-package/code.py", JOBS),
    ],
)
def test_dependency_selection(path: str, expected: set[str]) -> None:
    assert selected([path]) == expected


def test_every_cargo_tested_example_selects_rust_tests() -> None:
    metadata = card_tests.cargo_metadata(ROOT)
    examples = card_tests.tested_targets(
        metadata, ROOT / "managym/Cargo.toml", "example"
    )
    assert examples
    for example in examples:
        source = Path(example["src_path"]).relative_to(ROOT).as_posix()
        assert "rust" in selected([source]), source


def test_packaged_academy_selection() -> None:
    assert selected(["managym/academy/extensions.py"]) == {
        "academy_integration",
        "protocol_v1",
    }
    assert selected(["manabot/sim/table_bots.py"]) == {
        "integration",
        "academy_integration",
        "protocol_v1",
        "frontend",
    }
    assert "clean_machine_play" in selected(
        ["managym/academy/packs/elemental-world/v2/manifest.json"]
    )


def test_renames_and_mixed_changes_select_both_consumers() -> None:
    # git diff --no-renames reports deleted and added paths separately.
    assert selected(["manabot/model/old.py", "academy/ui/src/new.ts"]) == {
        "integration",
        "frontend",
    }
    assert selected(["docs/notes.md", "website/app.py"]) == {"rust", "python_unit"}


def test_empty_diff_and_manual_dispatch_run_all_jobs() -> None:
    assert selected([]) == JOBS
    assert selected(["docs/notes.md"], full=True) == JOBS


def test_measurement_dispatch_selects_only_the_engine_budget() -> None:
    assert selected(["managym/src/flow/decision.rs"], only=["engine_budget"]) == {
        "engine_budget"
    }
    with pytest.raises(subprocess.CalledProcessError):
        selected([], only=["no_such_job"])


@pytest.mark.parametrize(
    ("changes", "choice", "result", "passes"),
    [
        ("success", "true", "success", True),
        ("success", "true", "failure", False),
        ("success", "true", "skipped", False),
        ("success", "true", "cancelled", False),
        ("success", "false", "skipped", True),
        ("success", "false", "failure", False),
        ("success", "", "skipped", False),
        ("failure", "false", "skipped", False),
    ],
)
def test_aggregate_rejects_unexpected_skips_and_missing_selection(
    changes: str,
    choice: str,
    result: str,
    passes: bool,
) -> None:
    workflow = (ROOT / ".github/workflows/ci.yml").read_text()
    body = workflow.split("      - name: Check all jobs\n", 1)[1].split(
        "        run: |\n", 1
    )[1]
    script = "\n".join(line[10:] for line in body.splitlines())
    completed = subprocess.run(
        ["bash", "-eo", "pipefail", "-c", script],
        env={
            **os.environ,
            "CHANGES": changes,
            "SELECTED": json.dumps({"frontend": choice}),
            "RESULTS": f"frontend={result}",
        },
        capture_output=True,
        text=True,
    )
    assert (completed.returncode == 0) == passes, completed.stdout + completed.stderr


def test_workflow_test_files_exist() -> None:
    """A renamed test must not prevent an entire CI shard from collecting."""
    missing = []
    for workflow in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for path in re.findall(
            r"(?<![/\w.-])tests/(?:[\w.-]+/)*[\w.-]+\.py\b", workflow.read_text()
        ):
            if not (ROOT / path).is_file():
                missing.append(f"{workflow.name}: {path}")
    assert not missing, "\n".join(missing)


def test_per_path_selection_matches_single_path_gate() -> None:
    paths = (
        "README.md",
        "academy/ui/src/lib/components/a\ncard.svelte",
        "unknown-new-package/code.py",
        "scratch/notes.md",
        "managym/perf/baseline.json",
        "docs/development.md",
    )
    assert {
        path: set(jobs) for path, jobs in verify_plan.gate_jobs(ROOT, paths).items()
    } == {path: selected([path]) for path in paths}


def pytest_covered_files(workflow_text: str, all_tests: set[str]) -> set[str]:
    """Return every `tests/**/test_*.py` file run in full by a workflow's pytest commands."""
    # Collapse YAML shell continuations so multi-line pytest commands parse together.
    normalized = re.sub(r"\\\n[ \t]*", " ", workflow_text)
    covered: set[str] = set()
    for line in normalized.splitlines():
        if "pytest" not in line or line.lstrip().startswith("#"):
            continue
        # `-k` filters run only a subset of a file's tests and do not own the file.
        if re.search(r"(?:^|\s)-k\b", line):
            continue
        files: set[str] = set()
        dirs: set[str] = set()
        ignored: set[str] = set()
        for match in re.finditer(
            r"(?<![/\w.-])(--ignore=)?(tests/(?:[\w.-]+/)*[\w.-]+\.py(?!::)|tests/(?:[\w.-]+/)*(?=\s|$))",
            line,
        ):
            prefix, path = match.group(1), match.group(2)
            if prefix:
                ignored.add(path)
            elif path.endswith(".py"):
                files.add(path)
            else:
                dirs.add(path)
        covered |= files
        if dirs:
            dir_prefixes = tuple(dirs)
            ignored_dirs = tuple(p for p in ignored if p.endswith("/"))
            covered |= {
                test_path
                for test_path in all_tests
                if test_path.startswith(dir_prefixes)
                and test_path not in ignored
                and not test_path.startswith(ignored_dirs)
            }
    return covered


def workflow_job_blocks(workflow_text: str) -> dict[str, str]:
    """Split a GitHub Actions workflow's `jobs:` section into raw per-job blocks."""
    blocks: dict[str, list[str]] = {}
    in_jobs = False
    current: str | None = None
    for line in workflow_text.splitlines():
        if not in_jobs:
            if line == "jobs:":
                in_jobs = True
            continue
        if line and not line[0].isspace() and not line.startswith("#"):
            break
        match = re.match(r"^  ([a-z0-9-]+):\s*$", line)
        if match:
            current = match.group(1)
            blocks[current] = [line]
        elif current is not None:
            blocks[current].append(line)
    return {job: "\n".join(lines) for job, lines in blocks.items()}


def test_rust_job_runs_clippy_before_the_suite() -> None:
    rust = workflow_job_blocks((ROOT / ".github/workflows/ci.yml").read_text())["rust"]
    before_suite, _ = rust.split("      - name: Rust tests\n")
    setup, clippy = before_suite.split("      - name: Check Rust clippy\n")
    assert "components: rustfmt, clippy" in setup
    assert "      - name: Check Rust formatting\n" in setup
    assert (
        "        run: cargo clippy --manifest-path managym/Cargo.toml "
        "--workspace --all-targets --all-features"
    ) in clippy


def test_rust_job_checks_suite_junit_and_uploads_both_reports() -> None:
    rust = workflow_job_blocks((ROOT / ".github/workflows/ci.yml").read_text())["rust"]
    producer, uploads = rust.split("      - name: Upload Rust test timings\n")
    suite_upload, benchmark_upload = uploads.split(
        "      - name: Upload Rust benchmark test results\n"
    )
    suite, benchmark = producer.split("      - name: Run benchmark feature tests\n")
    assert "id: rust-tests" in suite
    assert "scripts/verify_plan.py rust-suite" in suite
    assert "id: rust-benchmark" in benchmark
    assert "scripts/verify_plan.py benchmark-check" in benchmark
    for step, artifact, block in (
        ("rust-tests", "rust-test-junit", suite_upload),
        ("rust-benchmark", "rust-benchmark-junit", benchmark_upload),
    ):
        report = f"steps.{step}.outputs.junit"
        assert f"if: ${{{{ always() && {report} != '' }}}}" in block
        assert "uses: actions/upload-artifact@v4" in block
        assert f"name: {artifact}" in block
        assert f"path: ${{{{ {report} }}}}" in block
        assert "if-no-files-found: ignore" in block


def test_python_unit_provisions_nextest_for_the_verifier_fixture() -> None:
    unit = workflow_job_blocks((ROOT / ".github/workflows/ci.yml").read_text())[
        "python-unit"
    ]
    setup, tests = unit.split("      - name: Run unit tests\n")
    assert "uses: dtolnay/rust-toolchain@" in setup
    assert "uses: taiki-e/install-action@" in setup
    assert "tool: nextest" in setup
    assert "pytest tests/infra/" in tests


def pr_job_coverage(all_tests: set[str]) -> dict[str, set[str]]:
    ci_jobs = workflow_job_blocks((ROOT / ".github/workflows/ci.yml").read_text())
    coverage: dict[str, set[str]] = {}
    for job_id, block in ci_jobs.items():
        key = job_id.replace("-", "_")
        if key not in JOBS:
            continue
        called = re.search(
            r"^\s+uses:\s+\./\.github/workflows/([\w.-]+\.yml)\s*$",
            block,
            re.MULTILINE,
        )
        text = (
            (ROOT / ".github/workflows" / called.group(1)).read_text()
            if called
            else block
        )
        coverage[key] = pytest_covered_files(text, all_tests)
    return coverage


def test_academy_drift_gates_cover_server_browser_and_protocol_changes() -> None:
    gate = "tests/academy/test_academy_drift_gates.py"
    coverage = pr_job_coverage({gate})
    assert all(
        gate in coverage[job]
        for job in ("academy_integration", "protocol_v1", "frontend")
    )
    for path in (
        "managym/academy/server.py",
        "managym/academy/play_protocol.py",
        "academy/ui/src/lib/socket.svelte.ts",
        "protocol/experience-v1.schema.json",
        gate,
    ):
        assert any(gate in coverage[job] for job in selected([path])), path


def test_all_test_files_are_covered_by_ci_workflows() -> None:
    """Every non-nightly Python test file must be owned by a PR job that selects it."""
    all_tests = {
        p.relative_to(ROOT).as_posix() for p in ROOT.glob("tests/**/test_*.py")
    }
    nightly_only = {
        # Runs in baseline.yml on a release extension (3+ min on debug).
        "tests/verify/test_learning_regression.py",
    }
    nightly_covered = pytest_covered_files(
        (ROOT / ".github/workflows/baseline.yml").read_text(), all_tests
    )
    assert nightly_only <= nightly_covered, sorted(nightly_only - nightly_covered)

    job_coverage = pr_job_coverage(all_tests)
    assert set(job_coverage) == JOBS
    # Filtered `-k` runs (like protocol_v1's test_server.py subset) do not own the file.
    assert "tests/academy/test_server.py" not in job_coverage["protocol_v1"]

    pr_tests = sorted(all_tests - nightly_only)
    selected_jobs = verify_plan.gate_jobs(ROOT, tuple(pr_tests))
    uncovered: list[str] = []
    unselected: list[str] = []
    for path in pr_tests:
        owners = {job for job, files in job_coverage.items() if path in files}
        if not owners:
            uncovered.append(path)
            continue
        chosen = set(selected_jobs[path])
        if not (chosen & owners):
            unselected.append(
                f"{path}: selected={sorted(chosen)}, owners={sorted(owners)}"
            )
    assert not uncovered, "Test files not covered by any PR CI job:\n" + "\n".join(
        uncovered
    )
    assert not unselected, (
        "Test files whose selected CI jobs do not include an owning job:\n"
        + "\n".join(unselected)
    )
