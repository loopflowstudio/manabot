#!/usr/bin/env python3
"""Pre-registered blinded 3x3 ablation testing Marin patterns: Bplus vs M1 vs M2."""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import time
from typing import Any

from scripts.agent_eval.probes import run_probes
from scripts.agent_eval.runner import (
    _clean_env,
    _collect_blinded_diff,
    _stage_checkout,
    audit_transcript,
    judge_blinded,
)
from scripts.agent_eval.tasks import TASKS
from scripts.agent_lint import run_advisory_review

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PREREG_PATH = HERE / "marin_preregistration.json"


def load_marin_prereg() -> dict[str, Any]:
    return json.loads(PREREG_PATH.read_text())


def _append_prompt_for_arm(
    checkout: Path, task_id: str, arm: str, dest: Path
) -> Path | None:
    if arm == "Bplus":
        skills = TASKS[task_id].appended_skills
    else:
        # Marin agent-workflows.md pattern: no generic implement.md on ordinary tasks;
        # inject only the owning domain skill when one exists.
        skills = tuple(s for s in TASKS[task_id].appended_skills if s != ".lf/skills/implement.md")
    parts = [
        f"<!-- source: {rel} -->\n{(checkout / rel).read_text()}"
        for rel in skills
        if (checkout / rel).is_file()
    ]
    if not parts:
        return None
    dest.write_text("\n\n".join(parts))
    return dest


def _run_claude_turn(
    checkout: Path,
    prompt: str,
    *,
    model: str,
    append_file: Path | None,
    timeout: int,
) -> tuple[int, bool, float, str, str]:
    cmd = [
        "claude",
        "-p",
        "--model",
        model,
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
    cmd.append(prompt)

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
        out, err = proc.communicate(timeout=timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        rc = -9
    return rc, timed_out, round(time.monotonic() - t0, 2), out or "", err or ""


def run_arm_replicate(
    repo_root: Path,
    out_root: Path,
    task_id: str,
    arm: str,
    git_ref: str,
    rep: int,
    *,
    worker_model: str = "sonnet",
    reviewer_model: str = "haiku",
    timeout: int = 480,
) -> dict[str, Any]:
    run_dir = out_root / task_id / f"{arm}_r{rep}"
    checkout = _stage_checkout(repo_root, run_dir, git_ref)
    append_file = _append_prompt_for_arm(
        checkout, task_id, arm, run_dir / "append_system_prompt.md"
    )
    rc, timed_out, wall_s, out1, err1 = _run_claude_turn(
        checkout,
        TASKS[task_id].prompt,
        model=worker_model,
        append_file=append_file,
        timeout=timeout,
    )
    stream_path = run_dir / "transcript.jsonl"
    stream_path.write_text(out1)
    (run_dir / "stderr.log").write_text(err1)
    audit1 = audit_transcript(stream_path, checkout)

    review_info: dict[str, Any] | None = None
    repair_wall_s = 0.0
    repair_cost = 0.0
    if arm == "M2":
        t_rev = time.monotonic()
        review_info = run_advisory_review(
            checkout,
            base="HEAD",
            reviewer_model=reviewer_model,
            catalog_path=repo_root / "scripts/lint/catalog.yaml",
        )
        review_info["wall_s"] = round(time.monotonic() - t_rev, 2)
        (run_dir / "advisory_review.json").write_text(json.dumps(review_info, indent=2) + "\n")
        findings = review_info.get("findings", [])
        if findings:
            pre_probes = run_probes(task_id, checkout)
            review_info["pre_repair_probe_score"] = pre_probes["probe_score"]
            findings_md = "\n".join(
                f"- `{f.get('path')}:{f.get('line')}` [{f.get('code')}] ({f.get('confidence')}): "
                f"{f.get('message')} — Fix: {f.get('fix_hint')}"
                for f in findings
            )
            repair_prompt = (
                "An advisory pre-PR lint review flagged the following high-confidence findings "
                "on your current uncommitted changes:\n\n"
                f"{findings_md}\n\n"
                "Fix ONLY the genuine findings above, re-run focused pytest and ruff checks on "
                "your touched files, and stop. Do not commit or launch remote rentals."
            )
            _, rep_to, repair_wall_s, out2, err2 = _run_claude_turn(
                checkout,
                repair_prompt,
                model=worker_model,
                append_file=append_file,
                timeout=240,
            )
            repair_stream = run_dir / "repair_transcript.jsonl"
            repair_stream.write_text(out2)
            (run_dir / "repair_stderr.log").write_text(err2)
            audit2 = audit_transcript(repair_stream, checkout)
            repair_cost = float(audit2["cost_usd"] or 0.0)
            review_info["repair_timed_out"] = rep_to
            review_info["repair_wall_s"] = repair_wall_s
            review_info["repair_cost_usd"] = repair_cost
            # Merge opened docs & usage into combined audit
            audit1["docs_opened"] = sorted(set(audit1["docs_opened"]) | set(audit2["docs_opened"]))
            audit1["leaks"] = sorted(set(audit1["leaks"]) | set(audit2["leaks"]))
            for k in audit1["usage"]:
                audit1["usage"][k] += audit2["usage"].get(k, 0)
            audit1["cost_usd"] = round(
                float(audit1["cost_usd"] or 0.0)
                + float(review_info.get("cost_usd", 0.0))
                + repair_cost,
                6,
            )
            wall_s = round(wall_s + review_info["wall_s"] + repair_wall_s, 2)
        else:
            audit1["cost_usd"] = round(
                float(audit1["cost_usd"] or 0.0) + float(review_info.get("cost_usd", 0.0)),
                6,
            )
            wall_s = round(wall_s + review_info["wall_s"], 2)

    probes = run_probes(task_id, checkout)
    diff_text = _collect_blinded_diff(checkout)
    (run_dir / "blinded.diff").write_text(diff_text)
    added_lines = sum(
        1 for line in diff_text.splitlines() if line.startswith("+") and not line.startswith("+++")
    )
    record = {
        "task_id": task_id,
        "condition": arm,
        "replicate": rep,
        "exit_code": rc,
        "timed_out": timed_out,
        "wall_s": wall_s,
        "added_lines": added_lines,
        "probes": probes,
        "audit": audit1,
        "advisory_review": review_info,
        "diff_bytes": len(diff_text.encode("utf-8")),
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def summarize_marin(out_root: Path) -> dict[str, Any]:
    prereg = load_marin_prereg()
    arms = list(prereg["conditions"])
    raw_results = [
        json.loads(p.read_text()) for p in sorted(out_root.glob("*/*/result.json"))
    ]
    judge_by_key = {
        (g["task_id"], g["condition"], g["replicate"]): g
        for g in json.loads((out_root / "judge_scores.json").read_text())
    }
    rows: list[dict[str, Any]] = []
    doc_opens: dict[str, Counter[str]] = {a: Counter() for a in arms}
    probe_failures: dict[str, Counter[str]] = {a: Counter() for a in arms}
    repo_index_uses: dict[str, int] = {a: 0 for a in arms}
    review_findings_total = 0

    for r in raw_results:
        arm = r["condition"]
        j = judge_by_key[(r["task_id"], arm, r["replicate"])]
        for d in r["audit"]["docs_opened"]:
            doc_opens[arm][d] += 1
        for p in r["probes"]["probes"]:
            if not p["passed"]:
                probe_failures[arm][f"{r['task_id']}::{p['name']}"] += 1
        t_path = out_root / r["task_id"] / f"{arm}_r{r['replicate']}" / "transcript.jsonl"
        if t_path.is_file() and "repo_index.py" in t_path.read_text(errors="ignore"):
            repo_index_uses[arm] += 1
        if r.get("advisory_review"):
            review_findings_total += len(r["advisory_review"].get("findings", []))
        rows.append(
            {
                "task_id": r["task_id"],
                "condition": arm,
                "replicate": r["replicate"],
                "probe_score": r["probes"]["probe_score"],
                "judge_score": j["judge"]["total"],
                "total_score": j["total_score"],
                "cost_usd": r["audit"]["cost_usd"] or 0.0,
                "wall_s": r["wall_s"],
                "timed_out": r["timed_out"],
                "added_lines": r["added_lines"],
                "advisory_findings": len((r.get("advisory_review") or {}).get("findings", [])),
                "judge_notes": j["judge"]["notes"],
            }
        )

    def _stats(arm: str) -> dict[str, Any]:
        c_rows = [r for r in rows if r["condition"] == arm]
        by_task = {}
        for tid in sorted({r["task_id"] for r in c_rows}):
            t_rows = [r for r in c_rows if r["task_id"] == tid]
            by_task[tid] = {
                "median_total": round(statistics.median(r["total_score"] for r in t_rows), 2),
                "median_probe": round(statistics.median(r["probe_score"] for r in t_rows), 2),
                "median_judge": round(statistics.median(r["judge_score"] for r in t_rows), 2),
                "median_wall_s": round(statistics.median(r["wall_s"] for r in t_rows), 1),
                "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in t_rows), 4),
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
            "median_wall_s": round(statistics.median(r["wall_s"] for r in c_rows), 1),
            "timed_out_count": sum(1 for r in c_rows if r["timed_out"]),
            "mean_added_lines": round(statistics.mean(r["added_lines"] for r in c_rows), 1),
            "repo_index_uses": repo_index_uses[arm],
            "by_task": by_task,
        }

    stats = {a: _stats(a) for a in arms}
    rule = prereg["adoption_rule"]
    max_reg = float(rule["max_single_task_regression"])

    def _regressions(cand: str, base: str) -> list[str]:
        out = []
        for tid in stats[base]["by_task"]:
            d = round(
                stats[cand]["by_task"][tid]["median_total"]
                - stats[base]["by_task"][tid]["median_total"],
                2,
            )
            if d < -max_reg:
                out.append(f"{tid}: {d:+.2f}")
        return out

    m1_delta = round(stats["M1"]["pooled_median_total"] - stats["Bplus"]["pooled_median_total"], 2)
    m1_wall_pct = round(
        100.0 * (stats["Bplus"]["median_wall_s"] - stats["M1"]["median_wall_s"]) / max(stats["Bplus"]["median_wall_s"], 1.0),
        1,
    )
    m1_cost_pct = round(
        100.0 * (stats["Bplus"]["mean_cost_usd"] - stats["M1"]["mean_cost_usd"]) / max(stats["Bplus"]["mean_cost_usd"], 1e-6),
        1,
    )
    m1_regs = _regressions("M1", "Bplus")
    adopt_m1 = (not m1_regs) and (
        m1_delta >= float(rule["m1_vs_bplus_points"])
        or (
            m1_delta >= -1.0
            and (
                m1_wall_pct >= float(rule["m1_pareto_speedup_pct"])
                or m1_cost_pct >= float(rule["m1_pareto_speedup_pct"])
            )
        )
    )
    base_for_m2 = "M1" if adopt_m1 else "Bplus"
    m2_delta = round(stats["M2"]["pooled_median_total"] - stats[base_for_m2]["pooled_median_total"], 2)
    m2_regs = _regressions("M2", base_for_m2)
    adopt_m2 = (not m2_regs) and (m2_delta >= float(rule["m2_vs_m1_points"]))

    summary = {
        "preregistration": prereg,
        "condition_stats": stats,
        "decision": {
            "m1_vs_bplus": f"delta={m1_delta:+.2f}, wall_saved={m1_wall_pct:+.1f}%, cost_saved={m1_cost_pct:+.1f}%, regs={m1_regs or 'none'} -> {'ADOPT M1' if adopt_m1 else 'KEEP Bplus'}",
            "m2_vs_winner": f"delta={m2_delta:+.2f} vs {base_for_m2}, regs={m2_regs or 'none'}, total_advisory_findings={review_findings_total} -> {'ADOPT M2' if adopt_m2 else 'KEEP ' + base_for_m2}",
            "winner": "M2" if adopt_m2 else base_for_m2,
        },
        "doc_opens": {a: dict(doc_opens[a].most_common()) for a in arms},
        "probe_failures": {a: dict(probe_failures[a].most_common()) for a in arms},
        "rows": rows,
    }
    (out_root / "scorecard.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_run = sub.add_parser("run")
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--model", default="sonnet")
    p_run.add_argument("--reviewer", default="haiku")
    p_run.add_argument("--replicates", type=int, default=3)
    p_judge = sub.add_parser("judge")
    p_judge.add_argument("--out", type=Path, required=True)
    p_sc = sub.add_parser("scorecard")
    p_sc.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prereg = load_marin_prereg()

    if args.cmd == "run":
        jobs = [
            (tid, arm, prereg["conditions"][arm]["ref"], rep)
            for tid in prereg["tasks"]
            for arm in prereg["conditions"]
            for rep in range(1, args.replicates + 1)
        ]
        print(f"Launching {len(jobs)} Marin-pattern replicates (workers={args.workers}) -> {args.out}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_arm_replicate,
                    REPO_ROOT,
                    args.out,
                    tid,
                    arm,
                    ref,
                    rep,
                    worker_model=args.model,
                    reviewer_model=args.reviewer,
                ): (tid, arm, rep)
                for tid, arm, ref, rep in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                tid, arm, rep = futs[fut]
                rec = fut.result()
                rev = rec.get("advisory_review") or {}
                print(
                    f"[DONE] {tid} {arm}_r{rep}: probe={rec['probes']['probe_score']}/{rec['probes']['probe_max']} "
                    f"cost=${rec['audit']['cost_usd'] or 0:.3f} wall={rec['wall_s']}s to={rec['timed_out']} "
                    f"loc={rec['added_lines']} rev_findings={len(rev.get('findings', []))}",
                    flush=True,
                )
        return 0

    if args.cmd == "judge":
        graded = judge_blinded(args.out, seed=20261205)
        print(f"Graded {len(graded)} anonymized Marin candidates -> {args.out / 'judge_scores.json'}")
        return 0

    if args.cmd == "scorecard":
        summary = summarize_marin(args.out)
        print(json.dumps(summary["decision"], indent=2))
        for a in prereg["conditions"]:
            s = summary["condition_stats"][a]
            print(
                f"Arm {a:5s}: median={s['pooled_median_total']} (probe={s['pooled_median_probe']}, "
                f"judge={s['pooled_median_judge']}) mean_cost=${s['mean_cost_usd']:.3f} "
                f"median_wall={s['median_wall_s']}s to={s['timed_out_count']}/{s['n']} "
                f"loc={s['mean_added_lines']} idx_uses={s['repo_index_uses']}/{s['n']}"
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
