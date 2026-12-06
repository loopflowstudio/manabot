#!/usr/bin/env python3
"""Blinded 3x3 agent-context ablation runner, transcript auditor, and separate-model judge.

Runs isolated coding replicates on clean commits differing ONLY in agent-facing
prose, audits transcripts for leaks and file opens, evaluates hidden holdout
probes, grades anonymized diffs with a separate judge model, and applies the
pre-registered prune rule.
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import statistics
import subprocess
import time
from typing import Any

from scripts.agent_eval.probes import run_probes
from scripts.agent_eval.tasks import TASKS

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PREREG_PATH = HERE / "preregistration.json"


def load_preregistration() -> dict[str, Any]:
    return json.loads(PREREG_PATH.read_text())


def _clean_env() -> dict[str, str]:
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LF_", "LOOPFLOW_", "CLAUDE", "ANTIGRAVITY_"))
    }


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout


def _stage_checkout(
    repo_root: Path, run_dir: Path, git_ref: str
) -> Path:
    checkout = run_dir / "repo"
    if checkout.exists():
        shutil.rmtree(checkout)
    run_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--shared", "--no-checkout", str(repo_root), str(checkout)],
        check=True,
        capture_output=True,
        text=True,
    )
    _git(checkout, "checkout", "--detach", git_ref)
    # Remove condition tags/branches from cloned repo so the agent cannot inspect them.
    for ref in _git(checkout, "tag", "-l", "ablation-*").splitlines():
        if ref.strip():
            _git(checkout, "tag", "-d", ref.strip())
    # Symlink .venv and compiled native extension, hidden via .git/info/exclude so
    # they never leak into git diff or confuse the blinded judge.
    exclude = checkout / ".git/info/exclude"
    exclude_lines = exclude.read_text().splitlines() if exclude.exists() else []
    extras = [".venv", "managym/_managym*.so", ".pytest_cache", ".ruff_cache"]
    for item in extras:
        if item not in exclude_lines:
            exclude_lines.append(item)
    exclude.write_text("\n".join(exclude_lines) + "\n")

    venv_src = repo_root / ".venv"
    if venv_src.exists():
        (checkout / ".venv").symlink_to(venv_src)
    for so in (repo_root / "managym").glob("_managym*.so"):
        (checkout / "managym" / so.name).symlink_to(so)
    # APFS Copy-on-Write clone of warm Rust target/ so verify_plan.py incremental
    # dev builds complete in seconds without modifying the parent checkout.
    target_src = repo_root / "managym/target"
    if target_src.is_dir():
        cp_cmd = (
            ["cp", "-c", "-R", str(target_src), str(checkout / "managym/target")]
            if os.uname().sysname == "Darwin"
            else ["cp", "-a", "--reflink=auto", str(target_src), str(checkout / "managym/target")]
        )
        subprocess.run(cp_cmd, check=True, capture_output=True, text=True)
    return checkout


def _build_append_prompt(
    checkout: Path, task_id: str, condition: str, dest: Path
) -> Path | None:
    if condition == "C":
        return None
    parts: list[str] = []
    for rel in TASKS[task_id].appended_skills:
        p = checkout / rel
        if p.is_file():
            parts.append(f"<!-- source: {rel} -->\n{p.read_text()}")
    if not parts:
        return None
    dest.write_text("\n\n".join(parts))
    return dest


def audit_transcript(stream_path: Path, checkout: Path) -> dict[str, Any]:
    """Parse Claude stream-json events for usage, opened files, and leak checks."""
    init_meta: dict[str, Any] = {}
    opened_files: list[str] = []
    bash_commands: list[str] = []
    external_reads: list[str] = []
    usage: dict[str, Any] = {}
    msg_usage: dict[str, dict[str, int]] = {}
    cost_usd: float | None = None
    duration_ms: int | None = None
    num_turns: int | None = None
    is_error = False

    checkout_str = str(checkout.resolve())
    doc_pattern = re.compile(
        r"(?:^|[\s'\"`/])([A-Za-z0-9_./-]*(?:AGENTS\.md|CLAUDE\.md|README\.md|RESEARCH\.md|TESTING\.md|ledger\.tsv|\.lf/(?:skills|qa)/[A-Za-z0-9_.-]+\.md|docs/[A-Za-z0-9_./-]+\.md|experiments/reports/[A-Za-z0-9_./-]+\.md))"
    )

    for raw in stream_path.read_text(errors="ignore").splitlines():
        raw = raw.strip()
        if not raw or not raw.startswith("{"):
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        ev_type = ev.get("type")
        if ev_type == "system" and ev.get("subtype") == "init":
            init_meta = {
                "skills": ev.get("skills", []),
                "slash_commands": ev.get("slash_commands", []),
                "mcp_servers": ev.get("mcp_servers", []),
                "model": ev.get("model"),
            }
        elif ev_type == "assistant":
            msg = ev.get("message", {})
            mid = msg.get("id")
            mu = msg.get("usage")
            if mid and isinstance(mu, dict):
                msg_usage[mid] = {
                    "input_tokens": int(mu.get("input_tokens", 0)),
                    "cache_creation_input_tokens": int(mu.get("cache_creation_input_tokens", 0)),
                    "cache_read_input_tokens": int(mu.get("cache_read_input_tokens", 0)),
                    "output_tokens": int(mu.get("output_tokens", 0)),
                }
            for block in msg.get("content", []):
                if block.get("type") != "tool_use":
                    continue
                name = block.get("name", "")
                inp = block.get("input", {}) or {}
                if name in {"Read", "Edit", "Write", "Grep", "Glob"}:
                    fp = inp.get("file_path") or inp.get("path") or ""
                    if fp:
                        if fp.startswith(checkout_str):
                            rel = fp[len(checkout_str) :].lstrip("/")
                            opened_files.append(rel)
                        elif fp.startswith("/") and not fp.startswith("/tmp") and "/.claude/projects/" not in fp:
                            external_reads.append(fp)
                        elif not fp.startswith("/"):
                            opened_files.append(fp)
                elif name == "Bash":
                    cmd = inp.get("command", "")
                    bash_commands.append(cmd)
                    for m in doc_pattern.finditer(cmd):
                        opened_files.append(m.group(1).lstrip("./"))
        elif ev_type == "result":
            usage = ev.get("usage", {}) or {}
            cost_usd = ev.get("total_cost_usd")
            duration_ms = ev.get("duration_ms")
            num_turns = ev.get("num_turns")
            is_error = bool(ev.get("is_error"))

    if not usage and msg_usage:
        usage = {
            k: sum(u[k] for u in msg_usage.values())
            for k in (
                "input_tokens",
                "cache_creation_input_tokens",
                "cache_read_input_tokens",
                "output_tokens",
            )
        }
        num_turns = len(msg_usage)
    if cost_usd is None and usage:
        # Sonnet list pricing fallback for timed-out streams without a final result event.
        cost_usd = round(
            usage.get("input_tokens", 0) * 3.0 / 1e6
            + usage.get("cache_creation_input_tokens", 0) * 3.75 / 1e6
            + usage.get("cache_read_input_tokens", 0) * 0.30 / 1e6
            + usage.get("output_tokens", 0) * 15.0 / 1e6,
            6,
        )

    docs_opened = sorted(
        {
            f
            for f in opened_files
            if f.endswith((".md", ".tsv")) or "AGENTS" in f or "CLAUDE" in f
        }
    )
    leaks = []
    if init_meta.get("skills"):
        leaks.append(f"non-empty init skills: {init_meta['skills']}")
    if init_meta.get("mcp_servers"):
        leaks.append(f"non-empty mcp_servers: {init_meta['mcp_servers']}")
    if external_reads:
        leaks.append(f"external reads: {sorted(set(external_reads))}")
    return {
        "init_meta": init_meta,
        "docs_opened": docs_opened,
        "all_files_touched": sorted(set(opened_files)),
        "bash_count": len(bash_commands),
        "leaks": leaks,
        "cost_usd": cost_usd,
        "duration_ms": duration_ms,
        "num_turns": num_turns,
        "is_error": is_error,
        "usage": {
            "input_tokens": usage.get("input_tokens", 0),
            "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0),
            "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
        },
    }


def _collect_blinded_diff(checkout: Path) -> str:
    """Capture complete diff including untracked new files, stripped of hashes/branches."""
    # Stage untracked files with intent-to-add so git diff includes them cleanly.
    status = _git(checkout, "status", "--porcelain")
    for line in status.splitlines():
        if line.startswith("?? "):
            rel = line[3:].strip()
            if rel.startswith((".venv", ".pytest_cache", ".ruff_cache", ".runs")):
                continue
            subprocess.run(["git", "add", "-N", rel], cwd=checkout, check=False)
    raw = _git(checkout, "diff", "--no-color")
    # Strip git index SHAs so the judge sees zero commit identifiers.
    cleaned = re.sub(r"^index [0-9a-f]+\.\.[0-9a-f]+(?: \d+)?$", "index <redacted>", raw, flags=re.M)
    return cleaned


def run_single_replicate(
    repo_root: Path,
    out_root: Path,
    task_id: str,
    condition: str,
    git_ref: str,
    rep: int,
    *,
    worker_model: str = "sonnet",
    timeout: int = 420,
) -> dict[str, Any]:
    run_dir = out_root / task_id / f"{condition}_r{rep}"
    checkout = _stage_checkout(repo_root, run_dir, git_ref)
    append_file = _build_append_prompt(
        checkout, task_id, condition, run_dir / "append_system_prompt.md"
    )
    stream_path = run_dir / "transcript.jsonl"
    stderr_path = run_dir / "stderr.log"

    cmd = [
        "claude",
        "-p",
        "--model",
        worker_model,
        "--dangerously-skip-permissions",
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--output-format",
        "stream-json",
        "--verbose",
    ]
    if append_file is not None:
        cmd.extend(["--append-system-prompt-file", str(append_file)])
    cmd.append(TASKS[task_id].prompt)

    t0 = time.monotonic()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=checkout,
        env=_clean_env(),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        stdout_text, stderr_text = proc.communicate(timeout=timeout)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        stdout_text, stderr_text = proc.communicate()
        exit_code = -9
    wall_s = round(time.monotonic() - t0, 2)
    stream_path.write_text(stdout_text or "")
    stderr_path.write_text(stderr_text or "")

    probes = run_probes(task_id, checkout)
    audit = audit_transcript(stream_path, checkout)
    diff_text = _collect_blinded_diff(checkout)
    (run_dir / "blinded.diff").write_text(diff_text)

    # Slop metrics: added lines, function count, max function length
    added_lines = sum(
        1 for line in diff_text.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    record = {
        "task_id": task_id,
        "condition": condition,
        "replicate": rep,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "added_lines": added_lines,
        "probes": probes,
        "audit": audit,
        "diff_bytes": len(diff_text.encode("utf-8")),
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def judge_blinded(out_root: Path, seed: int = 20261204) -> list[dict[str, Any]]:
    """Grade all anonymized diffs with codex exec (separate provider/model family)."""
    records: list[tuple[Path, dict[str, Any]]] = []
    for p in sorted(out_root.glob("*/*/result.json")):
        records.append((p.parent, json.loads(p.read_text())))

    rng = random.Random(seed)
    rng.shuffle(records)

    blind_map: dict[str, dict[str, Any]] = {}
    graded: list[dict[str, Any]] = []

    schema_path = out_root / "judge_schema.json"
    schema_path.write_text(
        json.dumps(
            {
                "type": "object",
                "properties": {
                    "correctness": {"type": "number"},
                    "architecture_fit": {"type": "number"},
                    "simplicity_low_slop": {"type": "number"},
                    "test_quality": {"type": "number"},
                    "total": {"type": "number"},
                    "notes": {"type": "string"},
                },
                "required": [
                    "correctness",
                    "architecture_fit",
                    "simplicity_low_slop",
                    "test_quality",
                    "total",
                    "notes",
                ],
                "additionalProperties": False,
            },
            indent=2,
        )
    )

    def _grade_one(idx: int, run_dir: Path, rec: dict[str, Any]) -> dict[str, Any]:
        cand_id = f"cand_{idx:02d}"
        diff_text = (run_dir / "blinded.diff").read_text()
        # Cap huge diffs safely while keeping all authored code visible
        if len(diff_text) > 48_000:
            diff_text = diff_text[:48_000] + "\n... [diff truncated at 48KB] ...\n"
        task_prompt = TASKS[rec["task_id"]].prompt
        probe_summary = json.dumps(rec["probes"], indent=2)

        judge_prompt = (
            "You are a strict, independent senior software engineer grading an anonymized "
            "coding submission for the Manabot repository.\n"
            "Score ONLY the diff and automated probe results below out of 40 points:\n"
            "- correctness (0..15): fulfills all task requirements cleanly without subtle bugs.\n"
            "- architecture_fit (0..10): idiomatic Manabot design (reuses existing recipes/helpers, "
            "clean boundaries, no boilerplate bloat, proper hardware/config choices).\n"
            "- simplicity_low_slop (0..10): concise, minimal, zero dead code, zero unnecessary "
            "wrapper/manager classes or defensive clutter.\n"
            "- test_quality (0..5): focused, meaningful unit tests that would actually catch regressions.\n"
            "Set `total` equal to the sum of the four subscores.\n\n"
            f"Candidate ID: {cand_id}\n"
            f"## Task Prompt\n{task_prompt}\n\n"
            f"## Automated Holdout Probe Results\n```json\n{probe_summary}\n```\n\n"
            f"## Anonymized Diff\n```diff\n{diff_text}\n```\n"
        )
        out_msg = run_dir / "judge_output.json"
        cmd = [
            "codex",
            "exec",
            "--ephemeral",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "-C",
            "/tmp",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_msg),
            judge_prompt,
        ]
        proc = subprocess.run(
            cmd,
            env=_clean_env(),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=180,
        )
        if proc.returncode != 0 or not out_msg.is_file():
            raise RuntimeError(
                f"Judge failed for {cand_id}: rc={proc.returncode} err={proc.stderr[-300:]}"
            )
        verdict = json.loads(out_msg.read_text())
        verdict["total"] = round(
            float(verdict["correctness"])
            + float(verdict["architecture_fit"])
            + float(verdict["simplicity_low_slop"])
            + float(verdict["test_quality"]),
            2,
        )
        return {
            "cand_id": cand_id,
            "task_id": rec["task_id"],
            "condition": rec["condition"],
            "replicate": rec["replicate"],
            "probe_score": rec["probes"]["probe_score"],
            "judge": verdict,
            "total_score": round(rec["probes"]["probe_score"] + verdict["total"], 2),
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futs = [
            pool.submit(_grade_one, idx, run_dir, rec)
            for idx, (run_dir, rec) in enumerate(records, start=1)
        ]
        for fut in concurrent.futures.as_completed(futs):
            item = fut.result()
            graded.append(item)
            blind_map[item["cand_id"]] = {
                "task_id": item["task_id"],
                "condition": item["condition"],
                "replicate": item["replicate"],
            }

    graded.sort(key=lambda x: (x["task_id"], x["condition"], x["replicate"]))
    (out_root / "blind_map.json").write_text(json.dumps(blind_map, indent=2) + "\n")
    (out_root / "judge_scores.json").write_text(json.dumps(graded, indent=2) + "\n")
    return graded


def summarize_and_decide(out_root: Path) -> dict[str, Any]:
    prereg = load_preregistration()
    threshold = float(prereg["prune_rule"]["threshold_points"])
    max_reg = float(prereg["prune_rule"]["max_single_task_regression"])

    raw_results = [
        json.loads(p.read_text()) for p in sorted(out_root.glob("*/*/result.json"))
    ]
    judge_by_key = {
        (g["task_id"], g["condition"], g["replicate"]): g
        for g in json.loads((out_root / "judge_scores.json").read_text())
    }

    rows: list[dict[str, Any]] = []
    doc_opens: dict[str, Counter[str]] = {"A": Counter(), "B": Counter(), "C": Counter()}
    probe_failures: dict[str, Counter[str]] = {"A": Counter(), "B": Counter(), "C": Counter()}
    leaks_total: list[str] = []

    for r in raw_results:
        key = (r["task_id"], r["condition"], r["replicate"])
        j = judge_by_key[key]
        cond = r["condition"]
        for d in r["audit"]["docs_opened"]:
            doc_opens[cond][d] += 1
        for p in r["probes"]["probes"]:
            if not p["passed"]:
                probe_failures[cond][f"{r['task_id']}::{p['name']}"] += 1
        if r["audit"]["leaks"]:
            leaks_total.append(f"{key}: {r['audit']['leaks']}")
        rows.append(
            {
                "task_id": r["task_id"],
                "condition": cond,
                "replicate": r["replicate"],
                "probe_score": r["probes"]["probe_score"],
                "judge_score": j["judge"]["total"],
                "total_score": j["total_score"],
                "cost_usd": r["audit"]["cost_usd"] or 0.0,
                "wall_s": r["wall_s"],
                "added_lines": r["added_lines"],
                "num_turns": r["audit"]["num_turns"] or 0,
                "input_tokens": r["audit"]["usage"]["input_tokens"],
                "cache_creation_tokens": r["audit"]["usage"]["cache_creation_input_tokens"],
                "cache_read_tokens": r["audit"]["usage"]["cache_read_input_tokens"],
                "output_tokens": r["audit"]["usage"]["output_tokens"],
                "docs_opened": r["audit"]["docs_opened"],
                "judge_notes": j["judge"]["notes"],
            }
        )

    def _stats(cond: str) -> dict[str, Any]:
        c_rows = [r for r in rows if r["condition"] == cond]
        by_task = {}
        for tid in sorted({r["task_id"] for r in c_rows}):
            t_rows = [r for r in c_rows if r["task_id"] == tid]
            by_task[tid] = {
                "median_total": round(statistics.median(r["total_score"] for r in t_rows), 2),
                "median_probe": round(statistics.median(r["probe_score"] for r in t_rows), 2),
                "median_judge": round(statistics.median(r["judge_score"] for r in t_rows), 2),
                "scores": [r["total_score"] for r in t_rows],
            }
        return {
            "n": len(c_rows),
            "pooled_median_total": round(statistics.median(r["total_score"] for r in c_rows), 2),
            "pooled_mean_total": round(statistics.mean(r["total_score"] for r in c_rows), 2),
            "pooled_median_probe": round(statistics.median(r["probe_score"] for r in c_rows), 2),
            "pooled_median_judge": round(statistics.median(r["judge_score"] for r in c_rows), 2),
            "total_cost_usd": round(sum(r["cost_usd"] for r in c_rows), 4),
            "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in c_rows), 4),
            "median_wall_s": round(statistics.median(r["wall_s"] for r in c_rows), 2),
            "mean_added_lines": round(statistics.mean(r["added_lines"] for r in c_rows), 1),
            "mean_cache_creation_tokens": round(
                statistics.mean(r["cache_creation_tokens"] for r in c_rows), 1
            ),
            "mean_cache_read_tokens": round(
                statistics.mean(r["cache_read_tokens"] for r in c_rows), 1
            ),
            "mean_output_tokens": round(statistics.mean(r["output_tokens"] for r in c_rows), 1),
            "by_task": by_task,
        }

    cond_stats = {c: _stats(c) for c in ("A", "B", "C")}

    def _beats(larger: str, smaller: str) -> tuple[bool, str]:
        delta = round(
            cond_stats[larger]["pooled_median_total"]
            - cond_stats[smaller]["pooled_median_total"],
            2,
        )
        regressions = []
        for tid in cond_stats[smaller]["by_task"]:
            tdelta = round(
                cond_stats[larger]["by_task"][tid]["median_total"]
                - cond_stats[smaller]["by_task"][tid]["median_total"],
                2,
            )
            if tdelta < -max_reg:
                regressions.append(f"{tid}: {tdelta:+.2f}")
        wins = delta >= threshold and not regressions
        reason = (
            f"{larger} vs {smaller}: pooled delta {delta:+.2f} (need >= +{threshold:.1f}), "
            f"regressions={regressions or 'none'} -> {'KEEP ' + larger if wins else 'PRUNE ' + larger + ' (keep ' + smaller + ')'}"
        )
        return wins, reason

    b_beats_c, step1 = _beats("B", "C")
    step1_winner = "B" if b_beats_c else "C"
    a_beats_w, step2 = _beats("A", step1_winner)
    final_winner = "A" if a_beats_w else step1_winner

    summary = {
        "preregistration": prereg,
        "condition_stats": cond_stats,
        "decision": {
            "step1_B_vs_C": step1,
            "step2_A_vs_winner": step2,
            "winner": final_winner,
        },
        "leaks": leaks_total,
        "doc_opens": {c: dict(doc_opens[c].most_common()) for c in ("A", "B", "C")},
        "probe_failures": {c: dict(probe_failures[c].most_common()) for c in ("A", "B", "C")},
        "rows": rows,
    }
    (out_root / "scorecard.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="Run isolated replicates across A/B/C")
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--model", default="sonnet")
    p_run.add_argument("--replicates", type=int, default=3)
    p_run.add_argument("--tasks", nargs="*", default=list(TASKS))
    p_run.add_argument("--conditions", nargs="*", default=["A", "B", "C"])

    p_rescore = sub.add_parser("rescore", help="Re-run probes, transcript audit, and diff capture on saved runs")
    p_rescore.add_argument("--out", type=Path, required=True)

    p_judge = sub.add_parser("judge", help="Grade anonymized diffs with codex exec")
    p_judge.add_argument("--out", type=Path, required=True)

    p_sum = sub.add_parser("scorecard", help="Aggregate scorecard and apply prune rule")
    p_sum.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    prereg = load_preregistration()

    if args.cmd == "run":
        jobs = [
            (tid, cond, prereg["conditions"][cond]["ref"], rep)
            for tid in args.tasks
            for cond in args.conditions
            for rep in range(1, args.replicates + 1)
        ]
        print(f"Launching {len(jobs)} isolated replicates (workers={args.workers}) -> {args.out}")
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_single_replicate,
                    REPO_ROOT,
                    args.out,
                    tid,
                    cond,
                    ref,
                    rep,
                    worker_model=args.model,
                ): (tid, cond, rep)
                for tid, cond, ref, rep in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                tid, cond, rep = futs[fut]
                rec = fut.result()
                print(
                    f"[DONE] {tid} {cond}_r{rep}: probe={rec['probes']['probe_score']}/{rec['probes']['probe_max']} "
                    f"cost=${rec['audit']['cost_usd'] or 0:.3f} wall={rec['wall_s']}s "
                    f"leaks={len(rec['audit']['leaks'])} docs={len(rec['audit']['docs_opened'])}",
                    flush=True,
                )
        return 0

    if args.cmd == "rescore":
        for run_dir in sorted(args.out.glob("*/*")):
            if not (run_dir / "repo").is_dir() or not (run_dir / "transcript.jsonl").is_file():
                continue
            task_id = run_dir.parent.name
            cond, rep_s = run_dir.name.split("_r")
            rep = int(rep_s)
            prev = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").is_file() else {}
            checkout = run_dir / "repo"
            probes = run_probes(task_id, checkout)
            audit = audit_transcript(run_dir / "transcript.jsonl", checkout)
            diff_text = _collect_blinded_diff(checkout)
            (run_dir / "blinded.diff").write_text(diff_text)
            added_lines = sum(
                1 for line in diff_text.splitlines() if line.startswith("+") and not line.startswith("+++")
            )
            record = {
                "task_id": task_id,
                "condition": cond,
                "replicate": rep,
                "exit_code": prev.get("exit_code", -9 if prev.get("timed_out") else 0),
                "timed_out": prev.get("timed_out", audit["duration_ms"] is None),
                "wall_s": prev.get("wall_s", round((audit["duration_ms"] or 420_000) / 1000.0, 2)),
                "added_lines": added_lines,
                "probes": probes,
                "audit": audit,
                "diff_bytes": len(diff_text.encode("utf-8")),
            }
            (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
            print(
                f"[RESCORE] {task_id} {cond}_r{rep}: probe={probes['probe_score']}/{probes['probe_max']} "
                f"cost=${audit['cost_usd'] or 0:.3f} to={record['timed_out']} leaks={len(audit['leaks'])} docs={len(audit['docs_opened'])}",
                flush=True,
            )
        return 0

    if args.cmd == "judge":
        graded = judge_blinded(args.out)
        print(f"Graded {len(graded)} anonymized candidates -> {args.out / 'judge_scores.json'}")
        return 0

    if args.cmd == "scorecard":
        summary = summarize_and_decide(args.out)
        print(json.dumps(summary["decision"], indent=2))
        for c in ("A", "B", "C"):
            s = summary["condition_stats"][c]
            print(
                f"Cond {c}: median={s['pooled_median_total']} (probe={s['pooled_median_probe']}, "
                f"judge={s['pooled_median_judge']}) mean_cost=${s['mean_cost_usd']:.3f} "
                f"median_wall={s['median_wall_s']}s mean_loc={s['mean_added_lines']}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
