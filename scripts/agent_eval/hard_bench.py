#!/usr/bin/env python3
"""Reusable hard-task benchmark comparing skill shrinking vs graph simplification.

Subcommands:
  audit     - Verify every grader separates Base (low) from Gold reference (high)
  run       - Run isolated replicates across arms & tasks (default: sonnet, 900s, UV_NO_SYNC=1)
  judge     - Run separate blinded codex exec judge with domain concept-review rubrics
  scorecard - Summarize per-arm, per-task quality, differentiation, cost, wall time & repair delta
"""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import tempfile
import time
from typing import Any

from scripts.agent_eval.hard_probes import _find_sccache, run_hard_probes
from scripts.agent_eval.hard_tasks import HARD_TASKS
from scripts.agent_eval.runner import (
    _clean_env,
    _collect_blinded_diff,
    _stage_checkout,
    audit_transcript,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
PREREG_PATH = HERE / "hard_preregistration.json"
BUILTIN_IMPLEMENT = Path("/Users/jack/.agents/skills/implement/SKILL.md")
LF_2094_ROOT = Path("/Users/jack/src/loopflow/rust/loopflow-definitions/src/builtins")
LF_2094_SOUL = LF_2094_ROOT / "SOUL.md"
LF_2094_IMPLEMENT = LF_2094_ROOT / "task/skill/implement.md"
LF_2094_CONCEPT_REVIEW = LF_2094_ROOT / "task/skill/concept-review.md"
LF_2094_COMPRESS = LF_2094_ROOT / "task/skill/compress.md"

THIN_CORE_IMPLEMENT = """## Core implementation rules
- Start with the riskiest join or data contract; build end to end rather than sketching stubs.
- Finish the rule across every caller and delete what you replace (no dead flags, wildcard fallbacks, or parallel adapters).
- Write focused tests covering the sharpest counterexample, parity check, or privacy/stress case.
- Run ONLY the narrowest focused tests and linter for the files you touched—never whole-package or `verify_plan.py` sweeps.
- Always pass `--no-sync` with `uv run` (or use `.venv/bin/python`) so workspace sync never stalls.
"""

CONCEPT_AUDIT_PROMPT = """You are running Step 2 of a 2-step build graph: **Concept-Audit & Fix**.
Inspect your current uncommitted diff (`git status`, `git diff`) against the original task and its hard domain invariants:

1. **Finish the rule:** Did you leave any wildcard catch-all, half-migrated caller, dual-path leak, or speculative unused field?
2. **Prove the sharpest counterexample / parity / privacy case:** Does a real test falsify hidden-info leakage, numerical/legality drift, legacy checkpoint loading, or stress-board stalls?
3. **Fix genuine defects now:** Make focused repairs for any real architectural, correctness, boundary, or test gap you found, re-run the narrowest focused tests + linter (`ruff` or `cargo fmt --check`), and stop. Do not commit or launch remote rentals.
"""


def _norm_probe(probes: dict[str, Any]) -> float:
    if "score" in probes:
        return round(float(probes["score"]), 4)
    pmax = float(probes.get("probe_max") or 60.0)
    return round(float(probes.get("probe_score") or 0.0) / max(pmax, 1e-9), 4)


def _combined_score(probe_norm: float, judge_norm: float) -> float:
    return round(0.60 * probe_norm + 0.40 * judge_norm, 4)


def load_hard_prereg() -> dict[str, Any]:
    return json.loads(PREREG_PATH.read_text())


def _clean_env_no_sync() -> dict[str, str]:
    env = _clean_env()
    env["UV_NO_SYNC"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    sccache = _find_sccache()
    if sccache:
        env["RUSTC_WRAPPER"] = sccache
    return env


def _build_append_prompt(checkout: Path, task_id: str, arm: str, dest: Path) -> Path:
    task = HARD_TASKS[task_id]
    parts: list[str] = []
    if arm == "Current":
        if BUILTIN_IMPLEMENT.is_file():
            parts.append(f"<!-- source: builtin/implement -->\n{BUILTIN_IMPLEMENT.read_text()}")
        for rel in (".lf/skills/implement.md", task.current_domain_skill):
            p = checkout / rel
            if p.is_file():
                parts.append(f"<!-- source: {rel} -->\n{p.read_text()}")
    elif arm == "CeremonyFreeGraph":
        # Real Loopflow #2094 SOUL.md + 35-line implement.md + Manabot domain skill
        # (dropping Manabot's verify_plan.py override in .lf/skills/implement.md).
        if LF_2094_SOUL.is_file():
            parts.append(f"<lf:soul>\n{LF_2094_SOUL.read_text().strip()}\n</lf:soul>")
        if LF_2094_IMPLEMENT.is_file():
            parts.append(f"<!-- source: loopflow-2094/implement.md -->\n{LF_2094_IMPLEMENT.read_text()}")
        dom = checkout / task.current_domain_skill
        if dom.is_file():
            parts.append(f"<!-- source: {task.current_domain_skill} -->\n{dom.read_text()}")
        parts.append(
            "<!-- source: ceremony-free-override -->\n"
            "Do not run `scripts/verify_plan.py run` or write `.lf/scratch/tour.yaml` during build passes; "
            "run only the narrowest focused pytest + ruff checks for touched files, always pass `--no-sync` with `uv run`, and do not commit."
        )
    else:
        parts.append(f"<!-- source: thin-core-implement -->\n{THIN_CORE_IMPLEMENT}")
        parts.append(f"<!-- source: thin-domain/{task.domain} -->\n{task.thin_domain_invariants}")
    dest.write_text("\n\n".join(parts))
    return dest


def _extract_review_json(stream_jsonl: str) -> dict[str, Any]:
    """Extract final assistant result text from claude stream-json and parse review decision JSON."""
    final_text = ""
    for line in stream_jsonl.splitlines():
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("type") == "result" and isinstance(ev.get("result"), str):
            final_text = ev["result"]
    start = final_text.find("{")
    end = final_text.rfind("}")
    if start != -1 and end != -1:
        try:
            data = json.loads(final_text[start : end + 1])
            if isinstance(data, dict) and data.get("decision") in ("advance", "iterate"):
                return data
        except json.JSONDecodeError:
            pass
    return {"decision": "advance", "findings": [], "raw_tail": final_text[-240:]}


def _run_claude_turn(
    checkout: Path,
    prompt: str,
    *,
    model: str,
    append_file: Path,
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
        "--append-system-prompt-file",
        str(append_file),
        prompt,
    ]
    t0 = time.monotonic()
    timed_out = False
    proc = subprocess.Popen(
        cmd,
        cwd=checkout,
        env=_clean_env_no_sync(),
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


def _filter_benign_leaks(audit: dict[str, Any]) -> None:
    """Ignore Claude Code's own spilled background-bash task output under /private/tmp/claude-*."""
    cleaned = []
    for leak in audit.get("leaks", []):
        if "/private/tmp/claude-" in leak or "/tmp/claude-" in leak:
            continue
        cleaned.append(leak)
    audit["leaks"] = cleaned


def run_hard_replicate(
    repo_root: Path,
    out_root: Path,
    task_id: str,
    arm: str,
    git_ref: str,
    rep: int,
    *,
    model: str = "sonnet",
    timeout: int = 900,
) -> dict[str, Any]:
    run_dir = out_root / task_id / f"{arm}_r{rep}"
    checkout = _stage_checkout(repo_root, run_dir, git_ref)
    append_file = _build_append_prompt(
        checkout, task_id, arm, run_dir / "append_system_prompt.md"
    )
    task = HARD_TASKS[task_id]

    step1_timeout = int(timeout * 2 / 3) if arm == "SimpleGraph" else timeout
    step2_timeout = timeout - step1_timeout

    rc, timed_out, wall_s, out1, err1 = _run_claude_turn(
        checkout,
        task.prompt,
        model=model,
        append_file=append_file,
        timeout=step1_timeout,
    )
    stream_path = run_dir / "transcript.jsonl"
    stream_path.write_text(out1)
    (run_dir / "stderr.log").write_text(err1)
    audit1 = audit_transcript(stream_path, checkout)
    _filter_benign_leaks(audit1)

    step2_info: dict[str, Any] | None = None
    if arm == "CeremonyFreeGraph":
        pre_probes = run_hard_probes(
            task_id,
            checkout,
            run_meta={
                "wall_s": wall_s,
                "timed_out": timed_out,
                "cost_usd": audit1.get("cost_usd"),
                "usage": audit1.get("usage"),
            },
        )
        loc_before = sum(
            1
            for line in _collect_blinded_diff(checkout).splitlines()
            if line.startswith("+") and not line.startswith("+++")
        )
        # Step 2: Read-only #2094 concept-review returning advance|iterate JSON directly
        # (zero standalone realign turn, zero HTML page build, zero tour.yaml refresh).
        rev_append = run_dir / "concept_review_prompt.md"
        rev_parts: list[str] = []
        if LF_2094_CONCEPT_REVIEW.is_file():
            rev_parts.append(LF_2094_CONCEPT_REVIEW.read_text())
        repo_cr = checkout / ".lf/skills/concept-review.md"
        if repo_cr.is_file():
            rev_parts.append(repo_cr.read_text())
        rev_append.write_text("\n\n".join(rev_parts))
        review_prompt = (
            "Run a read-only concept review of the current uncommitted changes (`git status`, `git diff`) "
            "against the task and surrounding codebase. Do NOT edit files, build HTML pages, or write scratch files.\n"
            "Return ONLY a JSON object matching:\n"
            '{"decision": "advance" | "iterate", "findings": ["concrete high-signal concept/invariant/bug finding to fix now"]}\n'
            'Use `"advance"` if concepts align and no genuine invariant/correctness defect remains; '
            'use `"iterate"` ONLY if there is a real conceptual split, broken invariant, missing parity/privacy check, or failing test.\n\n'
            f"## Original task\n{task.prompt}\n"
        )
        rc_rev, to_rev, wall_rev, out_rev, err_rev = _run_claude_turn(
            checkout,
            review_prompt,
            model=model,
            append_file=rev_append,
            timeout=180,
        )
        rev_stream = run_dir / "step2_review_transcript.jsonl"
        rev_stream.write_text(out_rev)
        (run_dir / "step2_review_stderr.log").write_text(err_rev)
        audit_rev = audit_transcript(rev_stream, checkout)
        _filter_benign_leaks(audit_rev)
        review_verdict = _extract_review_json(out_rev)
        decision = review_verdict.get("decision", "advance")
        findings = [str(f) for f in review_verdict.get("findings", []) if str(f).strip()]

        # Step 3: Conditional Fix + #2094 compress (if iterate) OR light #2094 compress (if advance)
        comp_append = run_dir / "compress_prompt.md"
        comp_parts = [append_file.read_text()]
        if LF_2094_COMPRESS.is_file():
            comp_parts.append(f"<!-- source: loopflow-2094/compress.md -->\n{LF_2094_COMPRESS.read_text()}")
        comp_append.write_text("\n\n".join(comp_parts))
        if decision == "iterate" and findings:
            findings_md = "\n".join(f"- {f}" for f in findings)
            s3_prompt = (
                "Concept review returned `iterate` with these concrete findings:\n\n"
                f"{findings_md}\n\n"
                "Fix these findings directly, then apply `compress` to simplify what your diff touches "
                "(remove dead paths/duplication without sacrificing required behavior). "
                "Re-run ONLY the narrowest focused pytest + ruff checks on touched files (always `--no-sync`), and stop. "
                "Do not write `tour.yaml` or commit."
            )
            s3_timeout = 300
        else:
            s3_prompt = (
                "Concept review returned `advance` (no open concept defects). "
                "Run a focused `compress` pass on the current uncommitted diff: cut dead code, simplify indirection "
                "or duplication while preserving behavior, re-run narrow focused pytest + ruff only if you edit anything, "
                "and stop immediately if nothing needs reducing. Do not write `tour.yaml` or commit."
            )
            s3_timeout = 180
        rc3, to3, wall3, out3, err3 = _run_claude_turn(
            checkout,
            s3_prompt,
            model=model,
            append_file=comp_append,
            timeout=s3_timeout,
        )
        s3_stream = run_dir / "step3_compress_transcript.jsonl"
        s3_stream.write_text(out3)
        (run_dir / "step3_compress_stderr.log").write_text(err3)
        audit3 = audit_transcript(s3_stream, checkout)
        _filter_benign_leaks(audit3)

        step2_info = {
            "pre_audit_probe_score": pre_probes["probe_score"],
            "review_decision": decision,
            "review_findings": findings,
            "review_wall_s": wall_rev,
            "review_cost_usd": float(audit_rev["cost_usd"] or 0.0),
            "step3_wall_s": wall3,
            "step3_cost_usd": float(audit3["cost_usd"] or 0.0),
            "loc_before_review": loc_before,
            "exit_code": rc3,
            "timed_out": to_rev or to3,
            "wall_s": round(wall_rev + wall3, 2),
            "cost_usd": round(float(audit_rev["cost_usd"] or 0.0) + float(audit3["cost_usd"] or 0.0), 6),
        }
        for extra in (audit_rev, audit3):
            audit1["docs_opened"] = sorted(set(audit1["docs_opened"]) | set(extra["docs_opened"]))
            audit1["leaks"] = sorted(set(audit1["leaks"]) | set(extra["leaks"]))
            for k in audit1["usage"]:
                audit1["usage"][k] += extra["usage"].get(k, 0)
        audit1["cost_usd"] = round(
            float(audit1["cost_usd"] or 0.0)
            + float(audit_rev["cost_usd"] or 0.0)
            + float(audit3["cost_usd"] or 0.0),
            6,
        )
        wall_s = round(wall_s + wall_rev + wall3, 2)
        timed_out = timed_out or to_rev or to3
    elif arm == "SimpleGraph":
        pre_probes = run_hard_probes(task_id, checkout)
        step2_prompt = (
            f"{CONCEPT_AUDIT_PROMPT}\n\n## Original task\n{task.prompt}\n"
        )
        rc2, to2, wall2, out2, err2 = _run_claude_turn(
            checkout,
            step2_prompt,
            model=model,
            append_file=append_file,
            timeout=step2_timeout,
        )
        s2_path = run_dir / "step2_transcript.jsonl"
        s2_path.write_text(out2)
        (run_dir / "step2_stderr.log").write_text(err2)
        audit2 = audit_transcript(s2_path, checkout)
        _filter_benign_leaks(audit2)
        step2_info = {
            "pre_audit_probe_score": pre_probes["probe_score"],
            "exit_code": rc2,
            "timed_out": to2,
            "wall_s": wall2,
            "cost_usd": float(audit2["cost_usd"] or 0.0),
        }
        audit1["docs_opened"] = sorted(set(audit1["docs_opened"]) | set(audit2["docs_opened"]))
        audit1["leaks"] = sorted(set(audit1["leaks"]) | set(audit2["leaks"]))
        for k in audit1["usage"]:
            audit1["usage"][k] += audit2["usage"].get(k, 0)
        audit1["cost_usd"] = round(
            float(audit1["cost_usd"] or 0.0) + float(audit2["cost_usd"] or 0.0), 6
        )
        wall_s = round(wall_s + wall2, 2)
        timed_out = timed_out or to2

    probes = run_hard_probes(
        task_id,
        checkout,
        run_meta={
            "wall_s": wall_s,
            "timed_out": timed_out,
            "cost_usd": audit1.get("cost_usd"),
            "usage": audit1.get("usage"),
        },
    )
    if step2_info is not None:
        step2_info["pre_audit_score"] = round(
            step2_info["pre_audit_probe_score"] / max(float(probes.get("probe_max") or 60.0), 1e-9),
            4,
        )
        step2_info["post_audit_score"] = _norm_probe(probes)
        step2_info["post_audit_probe_score"] = probes["probe_score"]
        step2_info["score_delta"] = round(
            step2_info["post_audit_score"] - step2_info["pre_audit_score"], 4
        )
        step2_info["probe_delta"] = round(
            probes["probe_score"] - step2_info["pre_audit_probe_score"], 2
        )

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
        "step2_audit": step2_info,
        "diff_bytes": len(diff_text.encode("utf-8")),
    }
    (run_dir / "result.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def audit_graders(repo_root: Path, tasks: list[str]) -> int:
    """Marin audit-grader pattern: verify Base fails and Gold passes on every task."""
    print("=== Auditing Hard-Task Graders (Base vs Gold) ===", flush=True)
    all_ok = True
    with tempfile.TemporaryDirectory(prefix="hard-grader-audit-") as td:
        tmp = Path(td)
        for tid in tasks:
            task = HARD_TASKS[tid]
            # 1. Base check on staged marin-cond-bplus checkout
            base_dir = _stage_checkout(repo_root, tmp / f"{tid}_base", "marin-cond-bplus")
            base_res = run_hard_probes(tid, base_dir)
            base_s = _norm_probe(base_res)
            print(
                f"  [BASE] {tid:30s}: {base_s:.3f} "
                + ", ".join(f"{p['name']}={p['points']/max(p['max_points'],1):.2f}" for p in base_res["probes"]),
                flush=True,
            )

            # 2. Gold check: either an existing worktree path or a git commit ref
            gold_path = Path(task.gold_ref)
            if gold_path.is_dir():
                gold_res = run_hard_probes(tid, gold_path, base_ref="origin/main")
            else:
                gold_dir = _stage_checkout(repo_root, tmp / f"{tid}_gold", task.gold_ref)
                gold_res = run_hard_probes(tid, gold_dir, base_ref=task.base_ref)
            gold_s = _norm_probe(gold_res)
            print(
                f"  [GOLD] {tid:30s}: {gold_s:.3f} "
                + ", ".join(f"{p['name']}={p['points']/max(p['max_points'],1):.2f}" for p in gold_res["probes"]),
                flush=True,
            )
            for p in gold_res["probes"]:
                if not p["passed"]:
                    print(f"     GOLD MISS {p['name']}: {p['detail']}", flush=True)
            sep = round(gold_s - base_s, 4)
            ok = base_s <= 0.50 and gold_s >= 0.83 and sep >= 0.40
            print(f"  [AUDIT] {tid}: separation={sep:+.3f} -> {'PASS' if ok else 'FAIL'}", flush=True)
            if not ok:
                all_ok = False
    return 0 if all_ok else 1


def judge_hard_blinded(out_root: Path, *, seed: int = 20261206) -> list[dict[str, Any]]:
    """Grade all anonymized diffs with separate provider (codex exec) and domain rubrics."""
    results = sorted(out_root.glob("*/*/result.json"))
    candidates = []
    for res_path in results:
        rec = json.loads(res_path.read_text())
        diff = (res_path.parent / "blinded.diff").read_text(errors="ignore")
        candidates.append((rec, diff))
    rng = random.Random(seed)
    rng.shuffle(candidates)

    schema = {
        "type": "object",
        "properties": {
            "conceptual_completeness": {"type": "integer", "minimum": 0, "maximum": 15},
            "domain_fidelity": {"type": "integer", "minimum": 0, "maximum": 10},
            "architecture_and_simplicity": {"type": "integer", "minimum": 0, "maximum": 10},
            "test_quality": {"type": "integer", "minimum": 0, "maximum": 5},
            "total": {"type": "integer", "minimum": 0, "maximum": 40},
            "notes": {"type": "string"},
        },
        "required": [
            "conceptual_completeness",
            "domain_fidelity",
            "architecture_and_simplicity",
            "test_quality",
            "total",
            "notes",
        ],
        "additionalProperties": False,
    }
    schema_path = out_root / "hard_judge_schema.json"
    schema_path.write_text(json.dumps(schema, indent=2))
    judge_dir = out_root / "judge_work"
    if judge_dir.exists():
        shutil.rmtree(judge_dir)
    judge_dir.mkdir(parents=True)

    def _grade_one(idx: int, rec: dict[str, Any], diff: str) -> dict[str, Any]:
        cid = f"cand_{idx:02d}"
        task = HARD_TASKS[rec["task_id"]]
        snippet = diff[:36_000] + ("\n... [diff truncated at 36KB] ...\n" if len(diff) > 36_000 else "")
        prompt = (
            "You are a blinded principal reviewer grading a hard engineering change.\n"
            "You do not know which prompt, skill stack, or graph produced this diff.\n\n"
            f"## Task Prompt\n{task.prompt}\n\n"
            f"## Domain Concept-Review Rubric (40 pts total)\n{task.judge_rubric}\n\n"
            f"## Automated Probe Summary ({rec['probes']['probe_score']}/{rec['probes']['probe_max']})\n"
            f"{json.dumps(rec['probes']['probes'], indent=2)}\n\n"
            f"## Anonymized Git Diff ({cid})\n```diff\n{snippet or '[EMPTY DIFF]'}\n```\n\n"
            "Return JSON strictly matching the output schema. `total` must equal the sum of the 4 sub-scores."
        )
        out_file = judge_dir / f"{cid}.json"
        cmd = [
            "codex",
            "exec",
            "--skip-git-repo-check",
            "--sandbox",
            "read-only",
            "--output-schema",
            str(schema_path),
            "-o",
            str(out_file),
            prompt,
        ]
        subprocess.run(cmd, cwd=judge_dir, env=_clean_env(), check=True, capture_output=True, text=True, timeout=180)
        verdict = json.loads(out_file.read_text())
        verdict["total"] = (
            verdict["conceptual_completeness"]
            + verdict["domain_fidelity"]
            + verdict["architecture_and_simplicity"]
            + verdict["test_quality"]
        )
        probe_norm = _norm_probe(rec["probes"])
        judge_norm = round(verdict["total"] / 40.0, 4)
        verdict["score"] = judge_norm
        return {
            "candidate_id": cid,
            "task_id": rec["task_id"],
            "condition": rec["condition"],
            "replicate": rec["replicate"],
            "probe_score": probe_norm,
            "judge_score": judge_norm,
            "judge": verdict,
            "total_score": _combined_score(probe_norm, judge_norm),
        }

    graded = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_grade_one, i, rec, diff) for i, (rec, diff) in enumerate(candidates, 1)]
        for fut in concurrent.futures.as_completed(futs):
            graded.append(fut.result())
    graded.sort(key=lambda r: (r["task_id"], r["condition"], r["replicate"]))
    (out_root / "judge_scores.json").write_text(json.dumps(graded, indent=2) + "\n")
    return graded


def summarize_hard(out_root: Path) -> dict[str, Any]:
    prereg = load_hard_prereg()
    raw_results = [json.loads(p.read_text()) for p in sorted(out_root.glob("*/*/result.json"))]
    arms = [a for a in prereg["arms"] if any(r["condition"] == a for r in raw_results)]
    judge_by_key = {
        (g["task_id"], g["condition"], g["replicate"]): g
        for g in json.loads((out_root / "judge_scores.json").read_text())
    }
    rows: list[dict[str, Any]] = []
    probe_failures: dict[str, Counter[str]] = {a: Counter() for a in arms}
    step2_deltas: list[float] = []

    for r in raw_results:
        arm = r["condition"]
        j = judge_by_key[(r["task_id"], arm, r["replicate"])]
        for p in r["probes"]["probes"]:
            if not p["passed"]:
                probe_failures[arm][f"{r['task_id']}::{p['name']}"] += 1
        s2 = r.get("step2_audit")
        if s2 is not None:
            pmax = max(float(r["probes"].get("probe_max") or 60.0), 1e-9)
            s2_delta = float(
                s2.get("score_delta")
                if "score_delta" in s2
                else round(float(s2.get("probe_delta") or 0.0) / pmax, 4)
            )
            step2_deltas.append(s2_delta)
        else:
            s2_delta = None
        probe_norm = _norm_probe(r["probes"])
        judge_norm = round(float(j["judge"]["total"]) / 40.0, 4)
        total_norm = _combined_score(probe_norm, judge_norm)
        rows.append(
            {
                "task_id": r["task_id"],
                "condition": arm,
                "replicate": r["replicate"],
                "probe_score": probe_norm,
                "judge_score": judge_norm,
                "total_score": total_norm,
                "cost_usd": r["audit"]["cost_usd"] or 0.0,
                "wall_s": r["wall_s"],
                "timed_out": r["timed_out"],
                "added_lines": r["added_lines"],
                "step2_delta": s2_delta,
                "leaks": len(r["audit"]["leaks"]),
                "judge_notes": j["judge"]["notes"],
            }
        )

    def _stats(arm: str) -> dict[str, Any]:
        c_rows = [r for r in rows if r["condition"] == arm]
        by_task = {}
        for tid in sorted({r["task_id"] for r in c_rows}):
            t_rows = [r for r in c_rows if r["task_id"] == tid]
            by_task[tid] = {
                "mean_total": round(statistics.mean(r["total_score"] for r in t_rows), 4),
                "median_total": round(statistics.median(r["total_score"] for r in t_rows), 4),
                "median_probe": round(statistics.median(r["probe_score"] for r in t_rows), 4),
                "median_judge": round(statistics.median(r["judge_score"] for r in t_rows), 4),
                "median_wall_s": round(statistics.median(r["wall_s"] for r in t_rows), 1),
                "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in t_rows), 4),
                "scores": [round(r["total_score"], 3) for r in t_rows],
            }
        return {
            "n": len(c_rows),
            "pooled_median_total": round(statistics.median(r["total_score"] for r in c_rows), 4),
            "pooled_mean_total": round(statistics.mean(r["total_score"] for r in c_rows), 4),
            "pooled_median_probe": round(statistics.median(r["probe_score"] for r in c_rows), 4),
            "pooled_median_judge": round(statistics.median(r["judge_score"] for r in c_rows), 4),
            "mean_cost_usd": round(statistics.mean(r["cost_usd"] for r in c_rows), 4),
            "total_cost_usd": round(sum(r["cost_usd"] for r in c_rows), 4),
            "median_wall_s": round(statistics.median(r["wall_s"] for r in c_rows), 1),
            "timed_out_count": sum(1 for r in c_rows if r["timed_out"]),
            "mean_added_lines": round(statistics.mean(r["added_lines"] for r in c_rows), 1),
            "by_task": by_task,
        }

    stats = {a: _stats(a) for a in arms}
    all_totals = [r["total_score"] for r in rows]
    summary = {
        "preregistration": prereg,
        "score_scale": "0..1 (0.60 * probe + 0.40 * judge)",
        "condition_stats": stats,
        "benchmark_health": {
            "score_min": round(min(all_totals), 4) if all_totals else 0.0,
            "score_max": round(max(all_totals), 4) if all_totals else 0.0,
            "score_stdev": round(statistics.stdev(all_totals), 4) if len(all_totals) > 1 else 0.0,
            "simple_graph_step2_deltas": step2_deltas,
            "total_leaks": sum(r["leaks"] for r in rows),
        },
        "probe_failures": {a: dict(probe_failures[a].most_common()) for a in arms},
        "rows": rows,
    }
    (out_root / "scorecard.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_aud = sub.add_parser("audit")
    p_aud.add_argument("--tasks", nargs="+", default=list(HARD_TASKS))

    p_run = sub.add_parser("run")
    p_run.add_argument("--out", type=Path, required=True)
    p_run.add_argument("--tasks", nargs="+", default=None)
    p_run.add_argument("--arms", nargs="+", default=None)
    p_run.add_argument("--workers", type=int, default=3)
    p_run.add_argument("--model", default="sonnet")
    p_run.add_argument("--replicates", type=int, default=2)
    p_run.add_argument("--timeout", type=int, default=900)

    p_rescore = sub.add_parser("rescore")
    p_rescore.add_argument("--out", type=Path, required=True)
    p_rescore.add_argument("--tasks", nargs="+", default=None)

    p_judge = sub.add_parser("judge")
    p_judge.add_argument("--out", type=Path, required=True)

    p_sc = sub.add_parser("scorecard")
    p_sc.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    prereg = load_hard_prereg()

    if args.cmd == "audit":
        return audit_graders(REPO_ROOT, args.tasks)

    if args.cmd == "run":
        tasks = args.tasks or list(prereg["tasks"])
        arms = args.arms or list(prereg["arms"])
        jobs = [
            (tid, arm, prereg["arms"][arm]["ref"], rep)
            for tid in tasks
            for arm in arms
            for rep in range(1, args.replicates + 1)
        ]
        print(
            f"Launching {len(jobs)} hard-task replicates (model={args.model}, workers={args.workers}, timeout={args.timeout}s) -> {args.out}",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futs = {
                pool.submit(
                    run_hard_replicate,
                    REPO_ROOT,
                    args.out,
                    tid,
                    arm,
                    ref,
                    rep,
                    model=args.model,
                    timeout=args.timeout,
                ): (tid, arm, rep)
                for tid, arm, ref, rep in jobs
            }
            for fut in concurrent.futures.as_completed(futs):
                tid, arm, rep = futs[fut]
                rec = fut.result()
                s2 = rec.get("step2_audit")
                s2_str = "" if s2 is None else f" step2_delta={s2.get('score_delta', 0.0):+.3f}"
                print(
                    f"[DONE] {tid:30s} {arm:11s}_r{rep}: probe={_norm_probe(rec['probes']):.3f} "
                    f"cost=${rec['audit']['cost_usd'] or 0:.3f} wall={rec['wall_s']:5.1f}s "
                    f"to={rec['timed_out']} loc={rec['added_lines']}{s2_str}",
                    flush=True,
                )
        return 0

    if args.cmd == "rescore":
        filter_tasks = set(args.tasks) if args.tasks else None
        for res_path in sorted(args.out.glob("*/*/result.json")):
            rec = json.loads(res_path.read_text())
            if filter_tasks and rec["task_id"] not in filter_tasks:
                continue
            checkout = res_path.parent / "repo"
            if not checkout.is_dir():
                continue
            old_score = _norm_probe(rec["probes"])
            rec["probes"] = run_hard_probes(
                rec["task_id"],
                checkout,
                run_meta={
                    "wall_s": rec["wall_s"],
                    "timed_out": rec["timed_out"],
                    "cost_usd": rec["audit"].get("cost_usd"),
                    "usage": rec["audit"].get("usage"),
                },
            )
            res_path.write_text(json.dumps(rec, indent=2) + "\n")
            print(
                f"[RESCORE] {rec['task_id']:30s} {rec['condition']:11s}_r{rec['replicate']}: "
                f"{old_score:.3f} -> {_norm_probe(rec['probes']):.3f}",
                flush=True,
            )
        return 0

    if args.cmd == "judge":
        graded = judge_hard_blinded(args.out)
        print(f"Graded {len(graded)} hard-task candidates -> {args.out / 'judge_scores.json'}")
        return 0

    if args.cmd == "scorecard":
        summary = summarize_hard(args.out)
        print("Health:", json.dumps(summary["benchmark_health"]))
        for arm, st in summary["condition_stats"].items():
            print(
                f"Arm {arm:11s}: mean={st['pooled_mean_total']:.3f} med={st['pooled_median_total']:.3f} "
                f"(probe={st['pooled_median_probe']:.3f}, judge={st['pooled_median_judge']:.3f}) "
                f"cost=${st['mean_cost_usd']:.3f} wall={st['median_wall_s']:5.1f}s "
                f"to={st['timed_out_count']}/{st['n']} loc={st['mean_added_lines']}"
            )
            for tid, ts in st["by_task"].items():
                print(
                    f"   {tid:30s}: mean={ts['mean_total']:.3f} scores={ts['scores']} wall={ts['median_wall_s']:5.1f}s cost=${ts['mean_cost_usd']:.3f}"
                )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
