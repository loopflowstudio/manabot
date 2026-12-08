"""Exercise nightly reports and issue changes without contacting GitHub."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from scripts import nightly_report

ROOT = Path(__file__).resolve().parents[2]
REPO = "repos/example/manabot"
STRESS = "stress-states-nightly.yml"
ABILITY = "ability-coverage-nightly.yml"
MACOS = "macos-nightly.yml"
BASELINE = "baseline.yml"
RUN = "https://github.com/example/manabot/actions/runs/3"
MARKER = f"<!-- nightly-alert:{STRESS} -->"
JOBS = f"{REPO}/actions/runs/3/jobs?filter=latest&per_page=100"


def commit(message, login="alice", kind="User"):
    return {
        "sha": "f" * 40,
        "commit": {"message": message},
        "author": None if login is None else {"login": login, "type": kind},
    }


def comparison(commits, total=None):
    return {
        "commits": commits,
        "total_commits": len(commits) if total is None else total,
        "html_url": "https://github.com/example/manabot/compare/green...head",
    }


def run_job(job_id, name, conclusion, *steps):
    return {"id": job_id, "name": name, "conclusion": conclusion, "steps": steps}


def step(number, name, conclusion="failure"):
    return {"number": number, "name": name, "conclusion": conclusion}


def runs(workflow, **params):
    query = "&".join(f"{key}={value}" for key, value in params.items())
    return (
        f"{REPO}/actions/workflows/{workflow}/runs?branch=main&event=schedule&{query}"
    )


ISSUES = f"{REPO}/issues?state=open&labels=nightly-failure&per_page=100"


@pytest.fixture
def github(tmp_path, monkeypatch):
    fixtures = tmp_path / "github.json"
    calls = tmp_path / "calls.jsonl"
    gh = tmp_path / "gh"
    gh.write_text(
        f"""#!{sys.executable}
import json
from pathlib import Path
import sys

_, api, flag, method, endpoint, *args = sys.argv
assert (api, flag) == ("api", "--method")
assert args == (["--input", "-"] if method != "GET" else [])
payload = json.load(sys.stdin) if args else None
with Path({str(calls)!r}).open("a") as log:
    log.write(json.dumps([method, endpoint, payload]) + "\\n")
response = json.loads(Path({str(fixtures)!r}).read_text())[method + " " + endpoint]
if isinstance(response, int):
    print(f"gh: secret-token do not report (HTTP {{response}})", file=sys.stderr)
    sys.exit(1)
print(json.dumps(response))
"""
    )
    gh.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/manabot")
    monkeypatch.setenv("GITHUB_SERVER_URL", "https://github.com")
    monkeypatch.setenv("GITHUB_SHA", "head")
    monkeypatch.setenv("GITHUB_RUN_ID", "3")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "schedule")
    monkeypatch.setenv("GITHUB_TRIGGERING_ACTOR", "nightly-owner")
    monkeypatch.delenv("NIGHTLY_ALERT_OWNERS", raising=False)
    monkeypatch.setenv("NIGHTLY_JOB_STATUS", "failure")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "step-summary.md"))

    def configure(workflow=STRESS, *, greens=None, issues=(), jobs=(), **responses):
        if greens is None:
            greens = [{"id": 2, "head_sha": "green"}]
        fixtures.write_text(
            json.dumps(
                {
                    f"GET {runs(workflow, status='success', per_page=5)}": {
                        "workflow_runs": greens
                    },
                    f"GET {REPO}/compare/green...head": comparison(
                        [commit("Add a card")]
                    ),
                    f"GET {JOBS}": {"total_count": len(jobs), "jobs": jobs},
                    f"GET {ISSUES}": list(issues),
                    f"POST {REPO}/labels": 422,
                    f"GET {REPO}/labels/nightly-failure": {},
                    f"POST {REPO}/issues": {},
                    f"PATCH {REPO}/issues/42": {},
                    f"POST {REPO}/issues/42/comments": {},
                }
                | responses
            )
        )
        calls.write_text("")

    def requests(*, writes=False):
        return [
            (method, endpoint, body)
            for line in calls.read_text().splitlines()
            for method, endpoint, body in [json.loads(line)]
            if not writes or method != "GET"
        ]

    return configure, requests


def publish(tmp_path, *flags):
    summary = tmp_path / "summary.md"
    args = [
        "--workflow",
        STRESS,
        "--title",
        "Stress States",
        "--summary-md",
        str(summary),
    ]
    assert nightly_report.main([*args, *flags]) == 0
    return summary.read_text()


def load_workflow(workflow_file):
    return yaml.load(
        (ROOT / ".github/workflows" / workflow_file).read_text(), Loader=yaml.BaseLoader
    )


@pytest.mark.parametrize(
    ("status", "issue", "previous", "action"),
    [
        ("failure", None, None, "create"),
        ("failure", 42, "head", "refresh"),
        ("failure", 42, None, "refresh"),
        ("failure", 42, "previous", "comment"),
        ("success", 42, None, "close"),
        ("success", None, None, "none"),
    ],
)
def test_issue_actions(status, issue, previous, action):
    assert nightly_report.decide(status, issue, "head", previous) == action


@pytest.mark.parametrize(
    ("results", "status"),
    [
        ({"failure"}, "failure"),
        ({"success", "failure"}, "failure"),
        ({"cancelled", "failure"}, "failure"),
        ({"failure", "skipped"}, "failure"),
        ({"success"}, "success"),
        ({"cancelled", "skipped"}, "cancelled"),
        ({"success", "skipped"}, "cancelled"),
        ({"success", "cancelled"}, "cancelled"),
    ],
)
def test_job_status(results, status):
    assert nightly_report.job_status(results) == status


def test_failing_jobs_orders_jobs_and_steps_and_reports_partial_page():
    jobs = [
        {"id": 3, "name": "Timeout", "conclusion": "timed_out"},
        run_job(2, "Cell `sim`\nextra", "failure", step(1, "Install")),
        run_job(
            1,
            "Cell `sim`\nextra",
            "failure",
            step(4, "Collect `logs`\nnow"),
            step(3, "Skip", "skipped"),
            step(2, "Run tests", "timed_out"),
        ),
        *(run_job(job_id, "Passed", "success") for job_id in range(4, 101)),
    ]
    assert nightly_report.failing_jobs({"jobs": jobs, "total_count": 102}, RUN) == (
        "## Failing jobs\n\n"
        f"- [`` Cell `sim` extra ``]({RUN}/job/1): `Run tests`, `` Collect `logs` now ``\n"
        f"- [`` Cell `sim` extra ``]({RUN}/job/2): `Install`\n"
        f"- [`Timeout`]({RUN}/job/3): `timed_out`\n\n"
        "Showing the first 100 of 102 jobs."
    )


@pytest.mark.parametrize(
    ("event", "status"), [("workflow_dispatch", "failure"), ("schedule", "cancelled")]
)
def test_range_caps_rows_with_exact_count_and_safely_renders_subject(
    github, tmp_path, monkeypatch, event, status
):
    configure, requests = github
    commits = [commit(f"Change {index}") for index in range(249)]
    commits += [commit("Ticks `` @other #5 <img>\nsome body\n")]
    configure(
        greens=[{"id": 3, "head_sha": "head"}, {"id": 2, "head_sha": "green"}],
        jobs=[run_job(10, "stress-states", None, step(5, "Run stress states"))],
        **{f"GET {REPO}/compare/green...head": comparison(commits, total=290)},
    )
    monkeypatch.setenv("GITHUB_EVENT_NAME", event)
    monkeypatch.setenv("NIGHTLY_JOB_STATUS", status)
    summary = publish(tmp_path)
    assert "# Stress States\n\nStress States failed before writing a report." in summary
    assert "[290 commits" in summary
    assert "GitHub returned 250 of the 290 commits" in summary
    assert summary.count("- `ffffffffffff`") == 50
    assert "``` Ticks `` @other #5 <img> ```" in summary
    assert "some body" not in summary
    endpoints = [
        runs(STRESS, status="success", per_page=5),
        f"{REPO}/compare/green...head",
    ]
    if status == "failure":
        endpoints.append(JOBS)
        assert (
            f"## Failing jobs\n\n- [`stress-states`]({RUN}/job/10): `Run stress states`\n\n"
            "## Commits since last green run" in summary
        )
    else:
        assert "## Failing jobs" not in summary
    assert [endpoint for _, endpoint, _ in requests()] == endpoints


def test_owner_resolution(monkeypatch):
    monkeypatch.setenv("GITHUB_TRIGGERING_ACTOR", "actor")
    monkeypatch.setenv(
        "NIGHTLY_ALERT_OWNERS", " @Bob, Sue bob @invalid/out release[bot]"
    )
    changes = nightly_report.CommitRange(
        "green",
        commits=[
            commit("", "alice"),
            commit("", "Alice"),
            commit("", "robot", "Bot"),
            commit("", "other[bot]"),
            commit("", None),
            commit("", "someone\nelse"),
        ],
    )
    assert changes.owners() == ["alice"]
    assert nightly_report.CommitRange(None).owners() == ["Bob", "Sue"]
    monkeypatch.setenv("NIGHTLY_ALERT_OWNERS", "invalid/login @")
    assert nightly_report.CommitRange(None).owners() == ["actor"]


@pytest.mark.parametrize(
    ("greens", "detail"),
    [
        ([], "No prior successful scheduled run"),
        ([{"id": 2, "head_sha": "head"}], "No commits since `head`"),
    ],
)
def test_create_issue_with_fallback_and_a_bounded_body(
    github, tmp_path, greens, detail
):
    configure, requests = github
    configure(
        greens=greens, issues=[{"number": 10, "body": MARKER, "pull_request": {}}]
    )
    (tmp_path / "summary.md").write_text("# Stress States\n\n" + "Rows\n" * 14_000)
    summary = publish(tmp_path)
    assert detail in summary
    assert "## Failing jobs" not in summary
    assert len(summary) > 60_000
    label, issue = requests(writes=True)
    assert label == (
        "POST",
        f"{REPO}/labels",
        {"name": "nightly-failure", "color": "b60205"},
    )
    assert issue[:2] == ("POST", f"{REPO}/issues")
    assert issue[2]["title"] == "Nightly failure: Stress States"
    assert issue[2]["labels"] == ["nightly-failure"]
    body = issue[2]["body"]
    assert body.startswith(f"{MARKER}\nRun: {RUN}\nOwners: @nightly-owner")
    assert detail in body and "full producer report" in body
    assert len(body) <= 60_000
    assert all("/compare/" not in endpoint for _, endpoint, _ in requests())


@pytest.mark.parametrize("changed", [False, True])
def test_existing_issue_refreshes_and_comments_only_for_new_commits(
    github, tmp_path, changed
):
    configure, requests = github
    configure(
        issues=[{"number": 42, "body": f"{MARKER}\nOld failure"}],
        jobs=[run_job(10, "stress-states", None, step(5, "Run stress states"))],
        **{
            f"GET {runs(STRESS, per_page=10)}": {
                "workflow_runs": [
                    {"id": 3, "head_sha": "head", "conclusion": "failure"},
                    {"id": 2, "head_sha": "ignored", "conclusion": "cancelled"},
                    {
                        "id": 1,
                        "head_sha": "previous" if changed else "head",
                        "conclusion": "timed_out",
                    },
                ]
            },
            f"GET {REPO}/compare/previous...head": comparison(
                [commit("Fix a rule", "bob")]
            ),
        },
    )
    publish(tmp_path)
    patch, *comments = requests(writes=True)
    assert patch[:2] == ("PATCH", f"{REPO}/issues/42")
    assert f"Run: {RUN}" in patch[2]["body"]
    assert "Owners: `@alice`" in patch[2]["body"]
    assert f"- [`stress-states`]({RUN}/job/10): `Run stress states`" in patch[2]["body"]
    if changed:
        (comment,) = comments
        assert comment[:2] == ("POST", f"{REPO}/issues/42/comments")
        assert "Owners: @bob" in comment[2]["body"]
        assert (
            "Fix a rule" in comment[2]["body"]
            and "Add a card" not in comment[2]["body"]
        )
    else:
        assert not comments


@pytest.mark.parametrize("job_flags", [(), ("--job", "Job=success")])
def test_dry_run_preview_replaces_range_without_writing(
    github, tmp_path, capsys, job_flags
):
    configure, requests = github
    configure()
    (tmp_path / "summary.md").write_text("Producer evidence\n")
    assert "Add a card" in publish(tmp_path, "--dry-run", *job_flags)
    configure(
        **{f"GET {REPO}/compare/green...head": comparison([commit("Change a rule")])}
    )
    summary = publish(tmp_path, "--dry-run", *job_flags)
    assert "Add a card" not in summary
    assert summary.count("## Commits since last green run") == 1
    assert "Change a rule" in summary
    assert summary.count("Producer evidence") == 1
    preview = capsys.readouterr().out
    if job_flags:
        assert summary.count("- Job: success") == 1
        assert "action: none" in preview
    else:
        assert "action: create" in preview
    assert not requests(writes=True)


def test_api_errors_warn_without_leaking_stderr(github, tmp_path, capsys):
    configure, requests = github
    configure(
        **{
            f"GET {REPO}/compare/green...head": 502,
            f"GET {ISSUES}": 403,
        }
    )
    summary = publish(tmp_path)
    output = capsys.readouterr().out
    assert "Commit range unavailable." in summary
    assert "GitHub API GET: HTTP 502" in summary
    assert "::warning::GitHub API GET: HTTP 403" in output
    assert "secret-token" not in summary + output
    assert not requests(writes=True)


def test_jobs_api_error_still_publishes_failure(github, tmp_path, capsys):
    configure, requests = github
    configure(**{f"GET {JOBS}": 403})
    summary = publish(tmp_path)
    output = capsys.readouterr().out
    issue = requests(writes=True)[-1]
    assert issue[:2] == ("POST", f"{REPO}/issues")
    fallback = "## Failing jobs\n\nFailing job details unavailable."
    assert fallback in issue[2]["body"] and fallback in summary
    warning = "Could not read failing jobs. GitHub API GET: HTTP 403"
    assert f"::warning::{warning}" in output and warning in summary
    assert "secret-token" not in summary + output + issue[2]["body"]


def test_rerunning_an_old_scheduled_run_leaves_the_current_alert_alone(
    github, tmp_path, monkeypatch
):
    configure, requests = github
    configure(
        issues=[{"number": 42, "body": MARKER}],
        **{
            f"GET {runs(STRESS, per_page=10)}": {
                "workflow_runs": [{"id": 4}, {"id": 3}]
            }
        },
    )
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    monkeypatch.setenv("NIGHTLY_JOB_STATUS", "success")
    assert "Add a card" in publish(tmp_path)
    assert not requests(writes=True)


@pytest.mark.parametrize(
    ("workflow_file", "job_name", "report_path", "title"),
    [
        (STRESS, "stress-states", "target/stress-states/summary.md", "Stress States"),
        (
            ABILITY,
            "full-catalog",
            "target/semantic-conformance/summary.md",
            "Ability Coverage",
        ),
    ],
)
def test_workflow_publish_step_opens_and_closes_issue(
    workflow_file, job_name, report_path, title, github, tmp_path, monkeypatch
):
    configure, requests = github
    workflow = load_workflow(workflow_file)
    assert workflow["permissions"] == {
        "contents": "read",
        "actions": "read",
        "issues": "write",
    }
    job = workflow["jobs"][job_name]
    steps = job["steps"]
    assert steps[0]["with"]["persist-credentials"] == "false"
    (publish_step,) = [step for step in steps if "GH_TOKEN" in step.get("env", {})]
    assert publish_step["if"] == "always()"
    assert publish_step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "NIGHTLY_JOB_STATUS": "${{ job.status }}",
        "NIGHTLY_ALERT_OWNERS": "${{ vars.NIGHTLY_ALERT_OWNERS }}",
    }
    upload = steps[steps.index(publish_step) + 1]
    assert upload["if"] == "always()"
    if workflow_file == ABILITY:
        (producer_step,) = [
            step for step in steps if "semantic_conformance --" in step.get("run", "")
        ]
        assert f"--summary-md {report_path}" in producer_step["run"]
        assert report_path in upload["with"]["path"]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "nightly_report.py").symlink_to(ROOT / "scripts/nightly_report.py")
    summary = tmp_path / report_path
    summary.parent.mkdir(parents=True)
    evidence = "- `timeout <!-- nightly-report:start --> replay proof.json`"
    summary.write_text(f"# {title}\n\n{evidence}\n")

    def run_step():
        subprocess.run(
            [
                job["defaults"]["run"]["shell"],
                "-eo",
                "pipefail",
                "-c",
                publish_step["run"],
            ],
            cwd=tmp_path,
            env=os.environ | job.get("env", {}),
            check=True,
            timeout=15,
        )

    configure(workflow_file)
    run_step()
    issue = requests(writes=True)[-1][2]
    assert issue["title"] == f"Nightly failure: {title}"
    assert evidence in issue["body"] and "Owners: @alice" in issue["body"]
    assert evidence in summary.read_text()
    assert "Add a card" in summary.read_text()
    assert "Owners: `@alice`" in summary.read_text()
    step_summary = Path(os.environ["GITHUB_STEP_SUMMARY"])
    assert step_summary.read_text() == summary.read_text()

    monkeypatch.setenv("NIGHTLY_JOB_STATUS", "success")
    configure(workflow_file, issues=[{"number": 42, "body": issue["body"]}])
    run_step()
    assert requests(writes=True) == [
        ("POST", f"{REPO}/issues/42/comments", {"body": f"Nightly recovered: {RUN}"}),
        (
            "PATCH",
            f"{REPO}/issues/42",
            {"state": "closed", "state_reason": "completed"},
        ),
    ]
    assert summary.read_text().count("## Commits since last green run") == 1
    assert evidence in summary.read_text()
    assert all(endpoint != JOBS for _, endpoint, _ in requests())


@pytest.mark.parametrize(
    ("workflow_file", "job_name"),
    [
        (STRESS, "stress-states"),
        (ABILITY, "full-catalog"),
        (MACOS, "report"),
        (BASELINE, "train"),
        (BASELINE, "evidence"),
        (BASELINE, "report"),
        ("manabot-integration.yml", "integration"),
        ("academy-integration.yml", "academy-integration"),
    ],
)
def test_step_timeouts_fit_each_job(workflow_file, job_name):
    job = load_workflow(workflow_file)["jobs"][job_name]
    limit = int(job["timeout-minutes"])
    steps = job["steps"]
    for step in steps:
        if "run" in step:
            assert 0 < int(step["timeout-minutes"]) < limit, step["name"]
            assert "${{" not in step["run"], step["name"]

    groups = job.get("strategy", {}).get("matrix", {}).get("group", [None])
    for group in groups:
        other_groups = {
            f"matrix.group == '{other}'" for other in groups if other != group
        }
        assert (
            sum(
                int(step.get("timeout-minutes", 0))
                for step in steps
                if step.get("if") not in other_groups
            )
            < limit
        ), group


@pytest.mark.parametrize(
    ("workflow_file", "with_producer"),
    [(MACOS, False), (BASELINE, False), (BASELINE, True)],
)
def test_tail_job_publishes_upstream_results(
    workflow_file, with_producer, github, tmp_path, monkeypatch
):
    configure, requests = github
    if workflow_file == BASELINE:
        title = "Baseline Learning"
        report_path = ".runs/result/report.md"
        results = {"train": "failure", "evidence": "success"}
        job_lines = "- Train: failure\n- Evidence: success"
        failed_name = "train (419)"
        failed_step = "Ordinary baseline training and frozen evaluation"
        passing_name = "train (197)"
        cancelled_name = "train (281)"
    else:
        title = "macOS Integration"
        report_path = "target/macos-nightly/summary.md"
        results = {"integration": "failure", "academy-integration": "success"}
        job_lines = "- Integration: failure\n- Academy Integration: success"
        failed_name = "Integration / Integration (macos-latest, sim)"
        failed_step = "Simulation, belief and semantic tests"
        passing_name = "Integration / Integration (macos-latest, model)"
        cancelled_name = "Integration / Integration (macos-latest, training)"

    workflow = load_workflow(workflow_file)
    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["report"]
    assert set(job["needs"]) == results.keys()
    assert job["if"] == "always()"
    assert job["runs-on"] == "ubuntu-latest"
    assert job["permissions"] == {
        "contents": "read",
        "actions": "read",
        "issues": "write",
    }
    steps = job["steps"]
    assert steps[0]["uses"].startswith("actions/checkout@")
    assert steps[0]["with"]["persist-credentials"] == "false"
    (publish_step,) = [step for step in steps if "GH_TOKEN" in step.get("env", {})]
    assert publish_step == steps[-1]
    for upstream in results:
        upstream_job = workflow["jobs"][upstream]
        assert upstream_job.get("permissions", workflow["permissions"]) == {
            "contents": "read"
        }
        assert all(
            "GH_TOKEN" not in step.get("env", {})
            for step in upstream_job.get("steps", [])
        )
    if workflow_file == BASELINE:
        (download,) = [
            step
            for step in steps[:-1]
            if step.get("uses", "").startswith("actions/download-artifact@")
        ]
        assert download["continue-on-error"] == "true"
        assert download["with"] == {"name": "baseline-result", "path": ".runs/result"}

    values = {
        f"${{{{ needs.{job_id}.result }}}}": result for job_id, result in results.items()
    }
    bindings = publish_step["env"].copy()
    assert bindings.pop("GH_TOKEN") == "${{ github.token }}"
    assert bindings.pop("NIGHTLY_ALERT_OWNERS") == "${{ vars.NIGHTLY_ALERT_OWNERS }}"
    assert set(bindings.values()) == values.keys()
    env = {key: values[expression] for key, expression in bindings.items()}
    env.update(GH_TOKEN="stub-token", NIGHTLY_ALERT_OWNERS="")
    (tmp_path / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    summary = tmp_path / report_path
    if with_producer:
        summary.parent.mkdir(parents=True)
        summary.write_text(
            "# Paired learning evidence\n\n" + "Cohort incomplete\n" * 4_000
        )

    monkeypatch.delenv("NIGHTLY_JOB_STATUS")
    configure(
        workflow_file,
        jobs=[
            run_job(10, failed_name, "failure", step(5, failed_step)),
            run_job(11, passing_name, "success", step(5, "Passed", "success")),
            run_job(
                12, cancelled_name, "cancelled", step(5, "Interrupted", "cancelled")
            ),
            run_job(13, "report", None, step(4, "Publish summary", None)),
        ],
    )
    subprocess.run(
        ["bash", "-e", "-c", publish_step["run"]],
        cwd=tmp_path,
        env=os.environ | env,
        check=True,
        timeout=15,
    )
    label, issue = requests(writes=True)
    assert label[:2] == ("POST", f"{REPO}/labels")
    assert issue[:2] == ("POST", f"{REPO}/issues")
    assert issue[2]["title"] == f"Nightly failure: {title}"
    body = issue[2]["body"]
    assert body.startswith(
        f"<!-- nightly-alert:{workflow_file} -->\nRun: {RUN}\nOwners: @alice"
    )
    assert f"# {title}\n\n{job_lines}\n\n" in body
    assert "failed before writing a report" not in body
    assert "Add a card" in body
    assert ("Cohort incomplete" in body) == with_producer
    if with_producer:
        assert body.index(job_lines) < body.index("# Paired learning evidence")
        assert len(body) <= 60_000 and "full producer report" in body
    step_summary = Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text()
    assert step_summary == summary.read_text() and job_lines in step_summary
    failing_section = (
        f"## Failing jobs\n\n- [`{failed_name}`]({RUN}/job/10): `{failed_step}`\n\n"
        "## Commits since last green run"
    )
    assert failing_section in body and failing_section in step_summary
    assert sum(endpoint == JOBS for _, endpoint, _ in requests()) == 1
