"""Run the bench_states registry sequentially and report deterministic work peaks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext, suppress
from dataclasses import dataclass
import json
import math
from operator import itemgetter
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any, NoReturn, TextIO, TypedDict

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "managym/perf/stress_states.json"


@dataclass(frozen=True)
class ProcessResult:
    stdout: str
    stderr: str
    returncode: int
    timed_out: bool
    wall_s: float
    cpu_s: float
    peak_rss_bytes: int
    instructions_retired: int | None


class Peak(TypedDict):
    value: int | float
    cell: str


def mac_time_counter(stderr: str, label: str) -> int | None:
    match = re.search(rf"^ *([0-9]+)  +{label}$", stderr, flags=re.MULTILINE)
    return int(match[1]) if match else None


def kill_group(pid: int) -> None:
    with suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def run_bounded(
    command: list[str], timeout_s: float, *, measure: bool
) -> ProcessResult:
    macos = sys.platform == "darwin"
    use_time = macos and measure
    if use_time:
        command = ["/usr/bin/time", "-l", *command]
    start = time.monotonic()
    timed_out = False
    # Files leave both streams drainable even after killing the whole process group.
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stdout,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8", errors="replace") as stderr,
        subprocess.Popen(
            command, stdout=stdout, stderr=stderr, start_new_session=True
        ) as child,
    ):
        try:
            while True:
                pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                if pid:
                    break
                remaining = timeout_s - (time.monotonic() - start)
                if remaining <= 0:
                    timed_out = True
                    kill_group(child.pid)
                    _, status, usage = os.wait4(child.pid, 0)
                    break
                time.sleep(min(remaining, 0.01))
            child.returncode = os.waitstatus_to_exitcode(status)
        finally:
            if child.returncode is None:
                kill_group(child.pid)
                child.wait()
        wall_s = time.monotonic() - start
        stdout.seek(0)
        stderr.seek(0)
        output, errors = stdout.read(), stderr.read()
    rss = usage.ru_maxrss * (1 if macos else 1024)
    return ProcessResult(
        output,
        errors,
        child.returncode,
        timed_out,
        wall_s,
        usage.ru_utime + usage.ru_stime,
        (mac_time_counter(errors, "maximum resident set size") or rss)
        if use_time
        else rss,
        mac_time_counter(errors, "instructions retired") if use_time else None,
    )


def read_catalog(binary: str, timeout_s: float) -> dict[str, str]:
    run = run_bounded([binary, "--list-json"], timeout_s, measure=False)
    if run.timed_out:
        raise ValueError(f"bench_states --list-json timed out after {timeout_s:g} s")
    if run.returncode:
        raise ValueError(
            f"bench_states --list-json exited {run.returncode}: {run.stderr.strip()}"
        )
    catalog = {}
    for line in run.stdout.splitlines():
        entry = json.loads(line)
        name = entry["state"]
        if name in catalog:
            raise ValueError(f"duplicate benchmark state: {name}")
        catalog[name] = entry["suite"]
    if not catalog:
        raise ValueError("bench_states --list-json returned no states")
    return catalog


def select_states(catalog: dict[str, str], states: str, suites: str) -> list[str]:
    def requested(value: str, choices: set[str], label: str) -> set[str]:
        names = {name.strip() for name in value.split(",") if name.strip()}
        if unknown := names - choices:
            raise ValueError(f"unknown {label}: {', '.join(sorted(unknown))}")
        return names or choices

    names = requested(states, set(catalog), "states")
    groups = requested(suites, set(catalog.values()), "suites")
    selected = [
        name for name, suite in catalog.items() if name in names and suite in groups
    ]
    if not selected:
        raise ValueError("no states match the requested filters")
    return selected


def higher_peak(previous: Peak | None, value: int | float, cell: str) -> Peak:
    if previous is None or value > previous["value"]:
        return Peak(value=value, cell=cell)
    return previous


def state_report(
    state: str,
    result: ProcessResult,
    timeout_s: float,
    ceilings: dict[str, int],
    rows: TextIO | None,
    *,
    filtered_layers: bool,
) -> dict[str, Any]:
    failures = []
    if result.timed_out:
        failures.append({"kind": "timeout", "message": f"exceeded {timeout_s:g} s"})
    elif result.returncode:
        failures.append({"kind": "exit", "message": f"exited {result.returncode}"})
    if failures:
        failures[0]["stderr"] = result.stderr.strip()

    digest = None
    peak_ms = None
    work: dict[str, Peak] = {}
    row_count = 0
    try:
        for line_number, line in enumerate(result.stdout.splitlines(), start=1):
            row = json.loads(line)
            if digest is not None:
                raise ValueError("output follows the final digest")
            if set(row) == {"digest"}:
                if not isinstance(row["digest"], str) or not row["digest"]:
                    raise ValueError("expected a digest string")
                digest = row["digest"]
                continue
            if row["state"] != state:
                raise ValueError(f"row belongs to {row['state']}")
            cell = f"{state}[{row['size']}]/{row['checkpoint']}/{row['layer']}"
            counts = {metric: row["work"][metric] for metric in ceilings}
            output = row["work"]["output"]
            counts.update(
                simulations=output.get("simulations", 0),
                cap_hits=output.get("cap_hits", 0),
            )
            if any(type(count) is not int or count < 0 for count in counts.values()):
                raise ValueError("expected nonnegative integer work counts")
            ms = row["ms"]
            if not math.isfinite(ms) or ms < 0:
                raise ValueError("expected finite nonnegative ms")
            peak_ms = higher_peak(peak_ms, ms, cell)
            for metric, count in counts.items():
                work[metric] = higher_peak(work.get(metric), count, cell)
            if rows is not None:
                rows.write(line + "\n")
            row_count += 1
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        failures.append({"kind": "output", "message": f"line {line_number}: {exc}"})
    if not failures and (digest is None or (not row_count and not filtered_layers)):
        failures.append(
            {"kind": "output", "message": "missing benchmark rows or digest"}
        )

    for metric, ceiling in ceilings.items():
        peak = work.get(metric)
        if peak is not None and peak["value"] > ceiling:
            failures.append(
                {
                    "kind": "ceiling",
                    "message": f"{peak['cell']}: {metric} {peak['value']} exceeds {ceiling}",
                    "metric": metric,
                    "observed": peak["value"],
                    "ceiling": ceiling,
                    "cell": peak["cell"],
                }
            )
    return {
        "rows": row_count,
        "digest": digest,
        "wall_s": result.wall_s,
        "cpu_s": result.cpu_s,
        "peak_rss_bytes": result.peak_rss_bytes,
        "instructions_retired": result.instructions_retired,
        "max_ms": peak_ms["value"] if peak_ms else None,
        "worst_cell": peak_ms["cell"] if peak_ms else None,
        "work": work,
        "failures": failures,
    }


def roll_up_suites(states: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for state in states:
        grouped.setdefault(state["suite"], []).append(state)
    suites = {}
    for name, members in sorted(grouped.items()):
        timed = [state for state in members if state["max_ms"] is not None]
        slowest = max(timed, key=itemgetter("max_ms")) if timed else members[0]
        work = {}
        for state in members:
            for metric, peak in state["work"].items():
                work[metric] = higher_peak(
                    work.get(metric), peak["value"], peak["cell"]
                )
        suites[name] = {
            "states": len(members),
            "failed": sum(bool(state["failures"]) for state in members),
            "wall_s": sum(state["wall_s"] for state in members),
            "max_ms": slowest["max_ms"],
            "worst_cell": slowest["worst_cell"],
            "work": work,
        }
    return suites


def timing(report: dict[str, Any]) -> str:
    if report["max_ms"] is None:
        return "—"
    return f"{report['max_ms']:.2f} ({report['worst_cell']})"


def work_peaks(report: dict[str, Any]) -> str:
    return (
        ", ".join(
            f"{metric}={peak['value']}"
            for metric, peak in report["work"].items()
            if peak["value"]
        )
        or "—"
    )


def markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Stress States",
        "",
        f"Commit `{summary['commit']}`",
        "",
        f"{len(summary['states'])} states across {len(summary['suites'])} suites, "
        f"{summary['failed_states']} failed",
        "",
        "Work counts are the cross-machine measure. Timing is in seconds per run "
        "and milliseconds per benchmark cell.",
    ]
    failures = summary["failures"]
    if failures:
        lines += ["", "## Failures", ""]
        for failure in failures:
            state = failure.get("state")
            lines.append(f"- {state or 'Runner'} · {failure['message']}")
            if state:
                lines.append(
                    "  Reproduce with `uv run --no-project --python 3.13 python "
                    f"scripts/stress_states.py --states {shlex.quote(state)}`."
                )
    lines += [
        "",
        "## Suites",
        "",
        "| Suite | Passed | Wall s | Max ms (cell) | Work peaks |",
        "| --- | ---: | ---: | --- | --- |",
    ]
    for name, suite in summary["suites"].items():
        lines.append(
            f"| {name} | {suite['states'] - suite['failed']}/{suite['states']} | "
            f"{suite['wall_s']:.3f} | {timing(suite)} | {work_peaks(suite)} |"
        )
    show_instructions = sys.platform == "darwin"
    instructions_header = " Instructions retired |" if show_instructions else ""
    instructions_rule = " ---: |" if show_instructions else ""
    lines += [
        "",
        "## States",
        "",
        "| Suite | State | Result | Wall s | Max ms (cell) | Work peaks |"
        + instructions_header,
        "| --- | --- | --- | ---: | --- | --- |" + instructions_rule,
    ]
    for state in summary["states"]:
        result = ", ".join(sorted({f["kind"] for f in state["failures"]})) or "ok"
        instructions = state["instructions_retired"]
        lines.append(
            f"| {state['suite']} | {state['state']} | {result} | {state['wall_s']:.3f} | "
            f"{timing(state)} | {work_peaks(state)} |"
            + (
                f" {instructions if instructions is not None else '—'} |"
                if show_instructions
                else ""
            )
        )
    return "\n".join(lines) + "\n"


def current_commit() -> str:
    with suppress(OSError, subprocess.SubprocessError):
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    return "unknown"


def write_artifacts(artifact: Path, summary: dict[str, Any]) -> None:
    (artifact / "summary.md").write_text(markdown(summary), encoding="utf-8")
    (artifact / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    failure_path = artifact / "failures.json"
    if summary["failures"]:
        failure_path.write_text(
            json.dumps(summary["failures"], indent=2) + "\n", encoding="utf-8"
        )
    else:
        failure_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--binary",
        type=Path,
        default=ROOT / "managym/target/release/examples/bench_states",
    )
    parser.add_argument("--artifact", type=Path)
    parser.add_argument("--states", default="", help="comma-separated state names")
    parser.add_argument("--suites", default="", help="comma-separated suite names")
    parser.add_argument("--sizes", default="", help="comma-separated board sizes")
    parser.add_argument("--layers", default="", help="comma-separated benchmark layers")
    args = parser.parse_args(argv)

    states = []
    failures = []
    try:
        if args.artifact is not None:
            args.artifact.mkdir(parents=True, exist_ok=True)
        with (
            (args.artifact / "rows.jsonl").open("w", encoding="utf-8")
            if args.artifact is not None
            else nullcontext()
        ) as rows:
            config = json.loads(CONFIG.read_text(encoding="utf-8"))
            timeout_s = config["timeout_s"]
            if not math.isfinite(timeout_s) or timeout_s <= 0:
                raise ValueError("timeout_s must be positive and finite")
            binary = str(args.binary.resolve())
            catalog = read_catalog(binary, timeout_s)
            if not any((args.states, args.suites, args.sizes, args.layers)):
                unknown = set(config["known_heavy"]) - catalog.keys()
                if unknown:
                    raise ValueError(
                        f"unknown known_heavy states: {', '.join(sorted(unknown))}"
                    )
            options = []
            if args.sizes:
                options.extend(("--sizes", args.sizes))
            if args.layers:
                options.extend(("--layers", args.layers))
            for state in select_states(catalog, args.states, args.suites):
                identity = {"state": state, "suite": catalog[state]}
                result = run_bounded([binary, state, *options], timeout_s, measure=True)
                report = state_report(
                    state,
                    result,
                    timeout_s,
                    config["ceilings"] | config["known_heavy"].get(state, {}),
                    rows,
                    filtered_layers=bool(args.layers),
                )
                states.append(identity | report)
                failures.extend(identity | failure for failure in report["failures"])
    except (KeyError, OSError, TypeError, ValueError) as exc:
        failures.append({"kind": "runner", "message": str(exc)})

    suites = roll_up_suites(states)
    failed_states = sum(bool(state["failures"]) for state in states)
    summary = {
        "commit": current_commit(),
        "states": states,
        "suites": suites,
        "failed_states": failed_states,
        "failures": failures,
    }
    print(
        f"Stress States ({len(states)} states across {len(suites)} suites, {failed_states} failed)"
    )
    for name, suite in suites.items():
        print(
            f"  {name}  {suite['states'] - suite['failed']}/{suite['states']} ok  "
            f"max_ms={timing(suite)}  {work_peaks(suite)}"
        )
    for failure in failures:
        print(
            f"{failure.get('state', 'Runner')}: {failure['message']}", file=sys.stderr
        )
        if failure.get("stderr"):
            print(failure["stderr"], file=sys.stderr)
    if args.artifact is not None:
        try:
            write_artifacts(args.artifact, summary)
        except OSError as exc:
            print(f"Runner: {exc}", file=sys.stderr)
            return 1
    return int(bool(failures))


def exit_on_term(signum: int, _frame: object) -> NoReturn:
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, exit_on_term)
    raise SystemExit(main())
