"""Publish a nightly commit range and maintain the workflow's failure issue."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
import subprocess
from typing import Any, Literal
from urllib.parse import urlencode

LABEL = "nightly-failure"
PRODUCER_START = "<!-- nightly-report:producer -->"
REPORT_START = "<!-- nightly-report:start -->"
REPORT_END = "<!-- nightly-report:end -->"
BODY_LIMIT = 60_000
FAILURE_CONCLUSIONS = {"failure", "timed_out"}
LOGIN = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")
Action = Literal["none", "create", "refresh", "comment", "close"]


class GitHubError(Exception):
    def __init__(self, method: str, problem: str, status: int | None = None):
        super().__init__(f"GitHub API {method}: {problem}")
        self.status = status


def gh(method: str, endpoint: str, body: dict[str, Any] | None = None) -> Any:
    command = ["gh", "api", "--method", method, endpoint]
    if body is not None:
        command += ["--input", "-"]
    try:
        result = subprocess.run(
            command,
            input=json.dumps(body) if body is not None else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        )
    except subprocess.TimeoutExpired:
        raise GitHubError(method, "request timed out") from None
    except OSError:
        raise GitHubError(method, "could not run gh") from None
    if result.returncode:
        match = re.search(r"\(HTTP ([0-9]{3})\)", result.stderr[-4096:])
        status = int(match[1]) if match else None
        raise GitHubError(
            method, f"HTTP {status}" if status else "request failed", status
        )
    try:
        return json.loads(result.stdout) if result.stdout else None
    except json.JSONDecodeError:
        raise GitHubError(method, "invalid JSON response") from None


def code_span(text: str) -> str:
    line = " ".join(text.splitlines())
    fence = "`" * (1 + max(map(len, re.findall(r"`+", line)), default=0))
    if fence != "`" or line.startswith(" ") or line.endswith(" "):
        return f"{fence} {line} {fence}"
    return f"`{line}`"


def failing_jobs(page: dict, run_url: str) -> str:
    jobs = page["jobs"]
    rows = []
    for job in sorted(jobs, key=lambda job: (job["name"], job["id"])):
        conclusion = job["conclusion"]
        if conclusion is not None and conclusion not in FAILURE_CONCLUSIONS:
            continue
        failed_steps = [
            step
            for step in job.get("steps", [])
            if step["conclusion"] in FAILURE_CONCLUSIONS
        ]
        if conclusion is None and not failed_steps:
            continue
        names = [
            step["name"]
            for step in sorted(failed_steps, key=lambda step: step["number"])
        ]
        details = ", ".join(map(code_span, names or [conclusion]))
        rows.append(
            f"- [{code_span(job['name'])}]({run_url}/job/{job['id']}): {details}"
        )
    if not rows:
        return ""
    if page["total_count"] > len(jobs):
        rows += ["", f"Showing the first {len(jobs)} of {page['total_count']} jobs."]
    return "\n".join(["## Failing jobs", "", *rows])


def scheduled_runs(repo: str, workflow: str, **filters: str | int) -> list[dict]:
    query = urlencode({"branch": "main", "event": "schedule", **filters})
    return gh("GET", f"{repo}/actions/workflows/{workflow}/runs?{query}")[
        "workflow_runs"
    ]


def valid_logins(values: list[str]) -> list[str]:
    logins = {}
    for value in values:
        login = value.removeprefix("@")
        if LOGIN.fullmatch(login):
            logins.setdefault(login.lower(), login)
    return list(logins.values())


def format_owners(logins: list[str], *, mention: bool) -> str:
    pattern = "@{}" if mention else "`@{}`"
    return ", ".join(map(pattern.format, logins)) or "Unresolved"


@dataclass(frozen=True)
class CommitRange:
    base: str | None
    total: int = 0
    commits: list[dict] = field(default_factory=list)
    url: str | None = None

    def owners(self) -> list[str]:
        authors = [
            author["login"]
            for commit in self.commits
            if (author := commit.get("author")) and author.get("type") != "Bot"
        ]
        return (
            valid_logins(authors)
            or valid_logins(re.split(r"[,\s]+", os.getenv("NIGHTLY_ALERT_OWNERS", "")))
            or valid_logins([os.getenv("GITHUB_TRIGGERING_ACTOR", "")])
        )

    def markdown(self) -> str:
        if not self.base:
            return "No prior successful scheduled run on `main`."
        if not self.total:
            return f"No commits since `{self.base[:12]}`."
        count = f"{self.total} commit{'s' if self.total != 1 else ''}"
        lines = [f"[{count} since `{self.base[:12]}`]({self.url})", ""]
        for commit in reversed(self.commits[-50:]):
            subject = commit["commit"]["message"].split("\n", 1)[0].strip()
            if len(subject) > 180:
                subject = subject[:179] + "…"
            lines.append(
                f"- `{commit['sha'][:12]}` {code_span(subject or '(no subject)')}"
            )
        if self.total > min(50, len(self.commits)):
            lines += ["", "See the comparison for the remaining commits."]
        if self.total > len(self.commits):
            lines.append(
                f"GitHub returned {len(self.commits)} of the {self.total} commits."
            )
        return "\n".join(lines)


def compare(repo: str, base: str | None, head: str) -> CommitRange:
    if not base or base == head:
        return CommitRange(base)
    result = gh("GET", f"{repo}/compare/{base}...{head}")
    return CommitRange(
        base, result["total_commits"], result["commits"], result["html_url"]
    )


def decide(
    status: str,
    issue: int | None,
    head: str,
    previous_failed_sha: str | None,
) -> Action:
    if status == "success":
        return "close" if issue else "none"
    if not issue:
        return "create"
    return (
        "comment" if previous_failed_sha and previous_failed_sha != head else "refresh"
    )


def issue_number(repo: str, marker: str) -> int | None:
    issues = gh("GET", f"{repo}/issues?state=open&labels={LABEL}&per_page=100")
    for issue in issues:
        if "pull_request" not in issue and marker in (issue["body"] or "").splitlines():
            return issue["number"]
    return None


def issue_body(header: str, report: str, tail: str) -> str:
    available = BODY_LIMIT - len(header) - len(tail) - 4
    if len(report) > available:
        ending = "\n\n… See the run artifact for the full producer report."
        report = report[: available - len(ending)].rpartition("\n")[0] + ending
    return f"{header}\n\n{report}\n\n{tail}"


def ensure_label(repo: str) -> None:
    try:
        gh("POST", f"{repo}/labels", {"name": LABEL, "color": "b60205"})
    except GitHubError as exc:
        if exc.status != 422:
            raise
        gh("GET", f"{repo}/labels/{LABEL}")


def maintain_issue(
    args: argparse.Namespace,
    repo: str,
    head: str,
    run_id: str,
    run_url: str,
    status: str,
    producer: str,
    owners: list[str],
    section: str,
) -> None:
    event = os.environ["GITHUB_EVENT_NAME"]
    if event != "schedule" or status not in {"failure", "success"}:
        return
    history = None
    if os.getenv("GITHUB_RUN_ATTEMPT", "1") != "1":
        history = scheduled_runs(repo, args.workflow, per_page=10)
        if history and str(history[0]["id"]) != run_id:
            return
    marker = f"<!-- nightly-alert:{args.workflow} -->"
    issue = issue_number(repo, marker)
    previous = None
    if issue and status == "failure":
        if history is None:
            history = scheduled_runs(repo, args.workflow, per_page=10)
        previous = next(
            (
                run["head_sha"]
                for run in history
                if str(run["id"]) != run_id and run["conclusion"] in FAILURE_CONCLUSIONS
            ),
            None,
        )
    action = decide(status, issue, head, previous)
    if args.dry_run:
        print(f"action: {action}")
    if action == "none":
        return

    issue_path = f"{repo}/issues/{issue}"
    if action == "close":
        comment = f"Nightly recovered: {run_url}"
        if args.dry_run:
            print(f"comment: {comment}")
        else:
            gh("POST", f"{issue_path}/comments", {"body": comment})
            gh("PATCH", issue_path, {"state": "closed", "state_reason": "completed"})
        return

    mentions = format_owners(owners, mention=action == "create")
    header = f"{marker}\nRun: {run_url}\nOwners: {mentions}"
    body = issue_body(header, producer, section)
    if action == "create":
        title = f"Nightly failure: {args.title}"
        if args.dry_run:
            print(f"title: {title}\nbody:\n{body}")
        else:
            ensure_label(repo)
            payload = {"title": title, "body": body, "labels": [LABEL]}
            gh("POST", f"{repo}/issues", payload)
        return

    if args.dry_run:
        print(f"body:\n{body}")
    else:
        gh("PATCH", issue_path, {"body": body})
    if action == "comment":
        recent = compare(repo, previous, head)
        if recent.total:
            mentions = format_owners(recent.owners(), mention=True)
            comment = (
                f"Nightly is still failing: {run_url}\nOwners: {mentions}\n\n{recent.markdown()}"
            )[:BODY_LIMIT]
            if args.dry_run:
                print(f"comment:\n{comment}")
            else:
                gh("POST", f"{issue_path}/comments", {"body": comment})


def parse_job(value: str) -> tuple[str, str]:
    name, _, result = value.partition("=")
    if not name.strip() or result not in {"success", "failure", "cancelled", "skipped"}:
        raise argparse.ArgumentTypeError(
            "expected NAME=RESULT with a result of success, failure, cancelled or skipped"
        )
    return name.strip(), result


def job_status(results: set[str]) -> str:
    if "failure" in results:
        return "failure"
    if results == {"success"}:
        return "success"
    return "cancelled"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--summary-md", required=True, type=Path)
    parser.add_argument(
        "--job",
        action="append",
        type=parse_job,
        metavar="NAME=RESULT",
        help="upstream job result, one flag per job",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    repository = os.environ["GITHUB_REPOSITORY"]
    repo = f"repos/{repository}"
    head = os.environ["GITHUB_SHA"]
    run_id = os.environ["GITHUB_RUN_ID"]
    run_url = (
        f"{os.getenv('GITHUB_SERVER_URL', 'https://github.com')}/"
        f"{repository}/actions/runs/{run_id}"
    )
    warnings = []

    producer = None
    try:
        if args.summary_md.is_file():
            saved = args.summary_md.read_text().split(f"\n{PRODUCER_START}\n", 1)[-1]
            producer = saved.split(f"\n{REPORT_START}\n", 1)[0].rstrip()
    except (OSError, UnicodeDecodeError):
        warnings.append("Could not read the producer report.")

    if args.job:
        status = job_status({result for _, result in args.job})
        job_lines = "\n".join(f"- {name}: {result}" for name, result in args.job)
        heading = f"# {args.title}\n\n{job_lines}"
        producer = producer or ""
        summary_producer = f"{heading}\n\n{PRODUCER_START}\n{producer}".rstrip()
        producer = f"{heading}\n\n{producer}".rstrip()
    else:
        status = os.environ["NIGHTLY_JOB_STATUS"]
        if producer is None:
            producer = f"# {args.title}\n\n{args.title} failed before writing a report."
        summary_producer = producer

    changes = CommitRange(None)
    try:
        greens = scheduled_runs(repo, args.workflow, status="success", per_page=5)
        base = next(
            (run["head_sha"] for run in greens if str(run["id"]) != run_id), None
        )
        changes = compare(repo, base, head)
        commits = changes.markdown()
    except GitHubError as exc:
        warnings.append(str(exc))
        commits = "Commit range unavailable."
    section = f"## Commits since last green run\n\n{commits}"
    if status == "failure":
        try:
            page = gh(
                "GET", f"{repo}/actions/runs/{run_id}/jobs?filter=latest&per_page=100"
            )
            failures = failing_jobs(page, run_url)
        except GitHubError as exc:
            warnings.append(f"Could not read failing jobs. {exc}")
            failures = "## Failing jobs\n\nFailing job details unavailable."
        if failures:
            section = f"{failures}\n\n{section}"

    owners = changes.owners() if status == "failure" else []
    try:
        maintain_issue(
            args, repo, head, run_id, run_url, status, producer, owners, section
        )
    except GitHubError as exc:
        warnings.append(str(exc))

    report = f"{summary_producer}\n\n{REPORT_START}\n{section}\n"
    if owners:
        report += f"\nOwners: {format_owners(owners, mention=False)}\n"
    for warning in dict.fromkeys(warnings):
        print(f"::warning::{warning}")
        report += f"\n{warning}\n"
    report += f"{REPORT_END}\n"
    args.summary_md.parent.mkdir(parents=True, exist_ok=True)
    args.summary_md.write_text(report)
    if step_summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with Path(step_summary).open("a") as output:
            output.write(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
