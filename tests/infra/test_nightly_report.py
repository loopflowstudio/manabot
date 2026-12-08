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

    def configure(workflow=STRESS, *, greens=None, issues=(), **responses):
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
    ("results", "action"),
    [
        (["failure"], "create"),
        (["failure", "failure"], "create"),
        (["success", "failure"], "create"),
        (["cancelled", "failure"], "create"),
        (["failure", "skipped"], "create"),
        (["success", "success"], "close"),
        (["cancelled", "skipped"], "none"),
        (["success", "skipped"], "none"),
        (["success", "cancelled"], "none"),
    ],
)
def test_job_results_control_issue_action(
    github, tmp_path, monkeypatch, results, action
):
    configure, requests = github
    configure(issues=[] if action == "create" else [{"number": 42, "body": MARKER}])
    monkeypatch.setenv(
        "NIGHTLY_JOB_STATUS", "success" if action == "create" else "failure"
    )
    flags = [
        flag
        for index, result in enumerate(results)
        for flag in ("--job", f"Job {index}={result}")
    ]

    publish(tmp_path, *flags)

    expected = {
        "create": [("POST", f"{REPO}/labels"), ("POST", f"{REPO}/issues")],
        "close": [
            ("POST", f"{REPO}/issues/42/comments"),
            ("PATCH", f"{REPO}/issues/42"),
        ],
        "none": [],
    }
    assert [(method, path) for method, path, _ in requests(writes=True)] == expected[
        action
    ]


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
    assert [endpoint for _, endpoint, _ in requests()] == [
        runs(STRESS, status="success", per_page=5),
        f"{REPO}/compare/green...head",
    ]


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


@pytest.mark.parametrize("job_flags", [(), ("--job", "Job=failure")])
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
    if job_flags:
        assert summary.count("- Job: failure") == 1
    assert "action: create" in capsys.readouterr().out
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
    assert all("${{" not in step.get("run", "") for step in steps)
    (publish_step,) = [step for step in steps if "GH_TOKEN" in step.get("env", {})]
    assert publish_step["if"] == "always()"
    for step in steps[: steps.index(publish_step) + 1]:
        if "run" in step:
            assert int(step.get("timeout-minutes", 0)) > 0, step["name"]
    assert sum(int(step.get("timeout-minutes", 0)) for step in steps) < int(
        job["timeout-minutes"]
    )
    assert publish_step["env"] == {
        "GH_TOKEN": "${{ github.token }}",
        "NIGHTLY_JOB_STATUS": "${{ job.status }}",
        "NIGHTLY_ALERT_OWNERS": "${{ vars.NIGHTLY_ALERT_OWNERS }}",
    }
    upload = steps[steps.index(publish_step) + 1]
    assert upload["if"] == "always()"
    if workflow_file == ABILITY:
        assert report_path in upload["with"]["path"]
    scripts = tmp_path / "scripts"
    scripts.mkdir()
    (scripts / "nightly_report.py").symlink_to(ROOT / "scripts/nightly_report.py")
    summary = tmp_path / report_path
    summary.parent.mkdir(parents=True)
    if workflow_file == STRESS:
        summary.write_text(
            "# Stress States\n\n- crowded board exceeded its work ceiling\n"
        )
        evidence = "crowded board exceeded its work ceiling"
    else:
        (summary.parent / "ability-coverage-nightly.json").write_text(
            json.dumps(
                {
                    "cases": 1,
                    "commands": 10,
                    "elapsed_ms": 500,
                    "totals": {"activated": {"resolved": 1}},
                    "failures": [
                        {"error": "timeout", "receipt": "coverage-failures/proof.json"}
                    ],
                }
            )
        )
        evidence = "replay coverage-failures/proof.json"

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


@pytest.mark.parametrize(
    ("workflow_file", "job_name"),
    [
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
    ("workflow_file", "title", "results", "report_path", "with_producer"),
    [
        (
            MACOS,
            "macOS Integration",
            {
                "integration": "Integration=failure",
                "academy-integration": "Academy Integration=success",
            },
            "target/macos-nightly/summary.md",
            False,
        ),
        *[
            (
                BASELINE,
                "Baseline Learning",
                {"train": "Train=cancelled", "evidence": "Evidence=failure"},
                ".runs/result/report.md",
                with_producer,
            )
            for with_producer in (False, True)
        ],
    ],
)
def test_tail_job_publishes_upstream_results(
    workflow_file,
    title,
    results,
    report_path,
    with_producer,
    github,
    tmp_path,
    monkeypatch,
):
    configure, requests = github
    workflow = load_workflow(workflow_file)
    assert set(workflow["on"]) == {"schedule", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["report"]
    assert job["needs"] == list(results)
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
        "${{ github.token }}": "stub-token",
        "${{ vars.NIGHTLY_ALERT_OWNERS }}": "",
        **{
            f"${{{{ needs.{job_id}.result }}}}": pair.split("=")[1]
            for job_id, pair in results.items()
        },
    }
    assert set(publish_step["env"].values()) == set(values)
    env = {key: values[value] for key, value in publish_step["env"].items()}
    (tmp_path / "scripts").symlink_to(ROOT / "scripts", target_is_directory=True)
    summary = tmp_path / report_path
    if with_producer:
        summary.parent.mkdir(parents=True)
        summary.write_text(
            "# Paired learning evidence\n\n" + "Cohort incomplete\n" * 4_000
        )

    monkeypatch.delenv("NIGHTLY_JOB_STATUS")
    configure(workflow_file)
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
    job_lines = "\n".join("- " + pair.replace("=", ": ") for pair in results.values())
    assert f"# {title}\n\n{job_lines}\n\n" in body
    assert "failed before writing a report" not in body
    assert "Add a card" in body
    assert ("Cohort incomplete" in body) == with_producer
    if with_producer:
        assert body.index(job_lines) < body.index("# Paired learning evidence")
        assert len(body) <= 60_000 and "full producer report" in body
    step_summary = Path(os.environ["GITHUB_STEP_SUMMARY"]).read_text()
    assert step_summary == summary.read_text() and job_lines in step_summary
