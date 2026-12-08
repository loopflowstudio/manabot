"""The nightly discovers the Rust registry and keeps evidence from failed states."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys

import pytest
import yaml

from scripts import stress_states


@pytest.fixture
def config(tmp_path, monkeypatch):
    config = json.loads(stress_states.CONFIG.read_text())
    path = tmp_path / "limits.json"
    monkeypatch.setattr(stress_states, "CONFIG", path)

    def write(**overrides):
        settings = config | overrides
        path.write_text(json.dumps(settings))
        return settings["ceilings"]

    write(known_heavy={})
    return write


@pytest.fixture
def benchmark(tmp_path):
    def fake(catalog, cases):
        source = tmp_path / "bench.py"
        source.write_text(
            f"""
import json
import sys
import time

catalog = {catalog!r}
cases = {cases!r}
if sys.argv[1:] == ["--list-json"]:
    for name, suite in catalog:
        print(json.dumps({{"state": name, "suite": suite}}))
else:
    name, *options = sys.argv[1:]
    case = cases[name]
    assert options == case.get("options", []), options
    for row in case["rows"]:
        print(json.dumps(row), flush=True)
    if case.get("panic"):
        print("thread 'main' panicked at an authored checkpoint", file=sys.stderr)
        sys.exit(101)
    if case.get("sleep"):
        time.sleep(10)
    if not case.get("no_digest"):
        print(json.dumps({{"digest": "digest-for-" + name}}))
"""
        )
        binary = tmp_path / "bench_states"
        binary.write_text(
            f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(source))} "$@"\n'
        )
        binary.chmod(0o755)
        return binary

    return fake


def row(state, ceilings, *, size=4, ms=2, counts=None, search=None):
    return {
        "state": state,
        "size": size,
        "checkpoint": "priority",
        "layer": "search",
        "ms": ms,
        "work": dict.fromkeys(ceilings, 0) | (counts or {}) | {"output": search or {}},
    }


def run(binary, artifact, *args):
    return stress_states.main(
        ["--binary", str(binary), "--artifact", str(artifact), *args]
    )


def summary(artifact):
    return json.loads((artifact / "summary.json").read_text())


def test_report_preserves_rows_and_aggregates_peaks(
    benchmark, config, tmp_path, capsys
):
    ceilings = config(known_heavy={})
    first = row(
        "alpha",
        ceilings,
        ms=3,
        counts={"calls": 60},
        search={"simulations": 32, "cap_hits": 15},
    )
    slowest = row("alpha", ceilings, size=8, ms=7.5, counts={"calls": 10})
    other = row("bravo", ceilings, ms=1, counts={"boards": 12})
    binary = benchmark(
        [("alpha", "core"), ("bravo", "core"), ("charlie", "vow")],
        {
            "alpha": {"rows": [first, slowest]},
            "bravo": {"rows": [other]},
            "charlie": {"rows": [row("charlie", ceilings)]},
        },
    )
    artifact = tmp_path / "artifact"

    assert run(binary, artifact) == 0
    assert "3 states across 2 suites, 0 failed" in capsys.readouterr().out
    report = summary(artifact)
    suite = report["suites"]["core"]
    assert suite["states"] == 2
    assert suite["worst_cell"] == "alpha[8]/priority/search"
    assert suite["max_ms"] == 7.5
    assert suite["work"]["boards"] == {"value": 12, "cell": "bravo[4]/priority/search"}
    alpha = report["states"][0]
    assert alpha["wall_s"] > 0
    assert alpha["cpu_s"] >= 0
    assert alpha["peak_rss_bytes"] > 0
    assert alpha["digest"] == "digest-for-alpha"
    assert alpha["work"]["calls"] == {"value": 60, "cell": "alpha[4]/priority/search"}
    assert alpha["work"]["simulations"]["value"] == 32
    assert alpha["work"]["cap_hits"]["value"] == 15
    rows = [
        json.loads(line) for line in (artifact / "rows.jsonl").read_text().splitlines()
    ]
    assert rows[:3] == [first, slowest, other]
    md = (artifact / "summary.md").read_text()
    assert f"Commit `{report['commit']}`" in md
    assert "| core | 2/2 |" in md
    assert "| core | alpha | ok |" in md
    assert not (artifact / "failures.json").exists()


def test_ceiling_breaches_report_measurement_and_cell(benchmark, config, tmp_path):
    ceilings = config(known_heavy={})
    over = {metric: value + 1 for metric, value in ceilings.items()}
    binary = benchmark(
        [("alpha", "core")],
        {
            "alpha": {
                "rows": [
                    row("alpha", ceilings, counts=ceilings),
                    row("alpha", ceilings, size=8, counts=over),
                ]
            }
        },
    )
    artifact = tmp_path / "artifact"

    assert run(binary, artifact) == 1
    assert summary(artifact)["failed_states"] == 1
    failures = json.loads((artifact / "failures.json").read_text())
    assert len(failures) == len(ceilings)
    assert {failure["metric"]: failure["ceiling"] for failure in failures} == ceilings
    assert {failure["metric"]: failure["observed"] for failure in failures} == over
    assert {failure["cell"] for failure in failures} == {"alpha[8]/priority/search"}


def test_overrides_and_filtered_selection(benchmark, config, tmp_path):
    ceilings = config(
        ceilings={"calls": 10},
        known_heavy={"alpha": {"calls": 20}, "retired": {"calls": 30}},
    )
    options = ["--sizes", "8", "--layers", "search"]
    binary = benchmark(
        [("alpha", "core"), ("bravo", "vow"), ("charlie", "core")],
        {
            "alpha": {
                "options": options,
                "rows": [row("alpha", ceilings, size=8, counts={"calls": 20})],
            }
        },
    )
    artifact = tmp_path / "artifact"

    assert run(binary, artifact) == 1
    assert (
        "unknown known_heavy states: retired"
        in summary(artifact)["failures"][0]["message"]
    )
    assert (
        run(binary, artifact, "--states", "alpha,bravo", "--suites", "core", *options)
        == 0
    )
    report = summary(artifact)
    assert [state["state"] for state in report["states"]] == ["alpha"]
    assert report["states"][0]["work"]["calls"]["value"] == 20
    assert not (artifact / "failures.json").exists()


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--states", "typo"), "unknown states: typo"),
        (("--suites", "typo"), "unknown suites: typo"),
        (("--states", "alpha", "--suites", "vow"), "no states match"),
    ],
)
def test_bad_filters_produce_failure_artifacts(
    benchmark, config, tmp_path, args, message
):
    binary = benchmark([("alpha", "core"), ("bravo", "vow")], {})
    artifact = tmp_path / "artifact"

    assert run(binary, artifact, *args) == 1
    assert message in summary(artifact)["failures"][0]["message"]
    assert (artifact / "rows.jsonl").read_text() == ""


def test_timeout_and_panic_keep_partial_rows_and_continue(benchmark, config, tmp_path):
    ceilings = config(timeout_s=1, known_heavy={})
    binary = benchmark(
        [("slow", "core"), ("broken", "core"), ("next", "vow")],
        {
            "slow": {"sleep": True, "rows": [row("slow", ceilings)]},
            "broken": {"panic": True, "rows": [row("broken", ceilings)]},
            "next": {"rows": [row("next", ceilings)]},
        },
    )
    artifact = tmp_path / "artifact"

    assert run(binary, artifact) == 1
    report = summary(artifact)
    assert report["failed_states"] == 2
    timeout, panic = report["failures"]
    assert (timeout["state"], timeout["kind"]) == ("slow", "timeout")
    assert (panic["state"], panic["kind"]) == ("broken", "exit")
    assert "panicked at an authored checkpoint" in panic["stderr"]
    assert report["states"][-1]["digest"] == "digest-for-next"
    rows = [
        json.loads(line) for line in (artifact / "rows.jsonl").read_text().splitlines()
    ]
    assert [row["state"] for row in rows] == ["slow", "broken", "next"]


def test_missing_digest_is_a_failure_even_after_valid_rows(benchmark, config, tmp_path):
    ceilings = config(known_heavy={})
    binary = benchmark(
        [("alpha", "core")],
        {"alpha": {"rows": [row("alpha", ceilings)], "no_digest": True}},
    )
    artifact = tmp_path / "artifact"
    assert run(binary, artifact) == 1
    assert summary(artifact)["failures"][0]["kind"] == "output"


def test_macos_time_output():
    stderr = (
        "        0.02 real         0.01 user         0.00 sys\n"
        "            12845056  maximum resident set size\n"
        "            53764801  instructions retired\n"
        "            30975815  cycles elapsed\n"
    )
    assert stress_states.mac_time_counter(stderr, "instructions retired") == 53_764_801
    assert (
        stress_states.mac_time_counter(stderr, "maximum resident set size")
        == 12_845_056
    )
    assert (
        stress_states.mac_time_counter("PMU disabled\n", "instructions retired") is None
    )


def test_nightly_workflow_keeps_reports_on_failure(benchmark, config, tmp_path):
    workflow = yaml.load(
        (
            stress_states.ROOT / ".github/workflows/stress-states-nightly.yml"
        ).read_text(),
        Loader=yaml.BaseLoader,
    )
    events = workflow["on"]
    assert set(events) == {"schedule", "workflow_dispatch"}
    assert events["schedule"] == [{"cron": "11 9 * * *"}]
    inputs = events["workflow_dispatch"]["inputs"]
    assert set(inputs) == {"states", "suites", "sizes", "layers"}
    assert all(
        value["type"] == "string" and "required" not in value
        for value in inputs.values()
    )

    job = workflow["jobs"]["stress-states"]
    assert job["timeout-minutes"] == "30"
    steps = {step["name"]: step for step in job["steps"] if "name" in step}
    build = shlex.split(steps["Build bench_states"]["run"])
    assert "--release" in build and "--locked" in build
    assert build[build.index("--features") + 1] == "benchmark"
    assert build[build.index("--example") + 1] == "bench_states"

    sweep = steps["Run stress states"]
    publish = steps["Publish the stress states summary"]
    upload = steps["Upload the stress states report"]
    assert publish["if"] == upload["if"] == "always()"
    assert upload["with"]["path"] == "${{ env.STRESS_ARTIFACT }}"
    assert "${{" not in sweep["run"]
    assert sweep["env"] == {
        f"STRESS_{name.upper()}": "${{ inputs." + name + " || '' }}" for name in inputs
    }

    ceilings = config(known_heavy={})
    binary = benchmark(
        [("skip", "core"), ("crowded board", "vow")],
        {
            "crowded board": {
                "options": ["--sizes", "4", "--layers", "search"],
                "rows": [row("crowded board", ceilings)],
                "panic": True,
            },
        },
    )
    examples = tmp_path / "managym/target/release/examples"
    examples.mkdir(parents=True)
    (examples / "bench_states").symlink_to(binary)
    (tmp_path / "managym/perf").mkdir()
    (tmp_path / "managym/perf/stress_states.json").write_bytes(
        stress_states.CONFIG.read_bytes()
    )
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/stress_states.py").write_bytes(
        (stress_states.ROOT / "scripts/stress_states.py").read_bytes()
    )
    step_summary = tmp_path / "job-summary.md"
    env = {
        **os.environ,
        **job["env"],
        "STRESS_STATES": "crowded board",
        "STRESS_SUITES": "vow",
        "STRESS_SIZES": "4",
        "STRESS_LAYERS": "search",
        "GITHUB_STEP_SUMMARY": str(step_summary),
    }
    shell = [job["defaults"]["run"]["shell"], "-eo", "pipefail", "-c"]
    failed = subprocess.run(
        [*shell, sweep["run"]],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert failed.returncode == 1, failed.stderr
    artifact = tmp_path / env["STRESS_ARTIFACT"]
    failures = json.loads((artifact / "failures.json").read_text())
    assert [(failure["state"], failure["kind"]) for failure in failures] == [
        ("crowded board", "exit")
    ]
    assert "panicked at an authored checkpoint" in failures[0]["stderr"]
    subprocess.run(
        [*shell, publish["run"]], cwd=tmp_path, env=env, check=True, timeout=5
    )
    assert step_summary.read_text() == (artifact / "summary.md").read_text()
    assert "| vow | crowded board | exit |" in step_summary.read_text()
