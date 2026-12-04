#!/usr/bin/env python3
"""Marin Layer-2 advisory pre-PR reviewer backed by `scripts/lint/catalog.yaml`.

Runs focused, read-only headless review against the current branch diff and
emits structured high-confidence (`>= min_confidence`) findings.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG_PATH = ROOT / "scripts/lint/catalog.yaml"


def load_catalog(path: Path = CATALOG_PATH) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "lanes" not in data:
        raise ValueError(f"Invalid lint catalog: {path}")
    return data


def _changed_files_and_diff(repo: Path, base: str) -> tuple[list[str], str]:
    status = subprocess.run(
        ["git", "status", "--porcelain", "-uall"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    for line in status.splitlines():
        if line.startswith("?? "):
            rel = line[3:].strip()
            if not rel.startswith((".venv", ".pytest_cache", ".ruff_cache", ".runs", "__pycache__")):
                subprocess.run(["git", "add", "-N", rel], cwd=repo, check=False)
    names = [
        p.strip()
        for p in subprocess.run(
            ["git", "diff", "--name-only", base],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.splitlines()
        if p.strip()
    ]
    diff = subprocess.run(
        ["git", "diff", "--no-color", base],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return names, diff


def select_lanes(
    catalog: dict[str, Any], changed_files: list[str]
) -> dict[str, list[dict[str, Any]]]:
    selected: dict[str, list[dict[str, Any]]] = {}
    for lane_name, lane in catalog["lanes"].items():
        globs = lane.get("applies_to", ["**/*"])
        matched = [
            f
            for f in changed_files
            if any(fnmatch.fnmatch(f, g) or fnmatch.fnmatch(f, g.replace("**/", "")) for g in globs)
        ]
        if matched:
            selected[lane_name] = lane["rules"]
    return selected


def run_advisory_review(
    repo: Path,
    *,
    base: str = "HEAD",
    reviewer_model: str = "haiku",
    catalog_path: Path = CATALOG_PATH,
    timeout: int = 120,
) -> dict[str, Any]:
    catalog = load_catalog(catalog_path)
    min_conf = float(catalog.get("min_confidence", 0.75))
    changed_files, diff_text = _changed_files_and_diff(repo, base)
    lanes = select_lanes(catalog, changed_files)
    if not lanes or not diff_text.strip():
        return {"ok": True, "findings": [], "cost_usd": 0.0, "changed_files": changed_files}

    if len(diff_text) > 40_000:
        diff_text = diff_text[:40_000] + "\n... [diff truncated at 40KB] ...\n"

    rules_text = yaml.safe_dump(lanes, sort_keys=False)
    prompt = (
        "You are an advisory pre-PR reviewer applying Manabot's structured lint catalog.\n"
        "Inspect ONLY the diff below against ONLY the listed `mb-*` rules. "
        "Be strict about precision: emit a finding ONLY if you are >= 0.75 confident it is a "
        "real violation of a listed rule (never invent new rules or comment on style/formatting).\n\n"
        "Return ONLY valid JSON (no markdown fences) matching:\n"
        '{"findings": [{"path": "str", "line": 1, "code": "mb-...", "confidence": 0.9, '
        '"message": "concise issue", "fix_hint": "concise concrete fix"}]}\n\n'
        f"## Active Rules\n```yaml\n{rules_text}```\n\n"
        f"## Diff ({len(changed_files)} files)\n```diff\n{diff_text}\n```\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("LF_", "LOOPFLOW_", "CLAUDE", "ANTIGRAVITY_"))
    }
    cmd = [
        "claude",
        "-p",
        "--model",
        reviewer_model,
        "--setting-sources",
        "",
        "--disable-slash-commands",
        "--strict-mcp-config",
        "--no-session-persistence",
        "--output-format",
        "json",
        prompt,
    ]
    try:
        proc = subprocess.run(
            cmd,
            cwd="/tmp",
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"advisory reviewer timed out after {timeout}s",
            "findings": [],
            "cost_usd": 0.0,
            "changed_files": changed_files,
        }
    if proc.returncode != 0:
        return {
            "ok": False,
            "error": (proc.stderr or proc.stdout).strip()[-300:],
            "findings": [],
            "cost_usd": 0.0,
            "changed_files": changed_files,
        }
    try:
        outer = json.loads(proc.stdout)
        cost_usd = float(outer.get("total_cost_usd") or 0.0)
        raw_text = str(outer.get("result", "")).strip()
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        parsed = json.loads(raw_text[start : end + 1]) if start != -1 and end != -1 else {"findings": []}
    except (json.JSONDecodeError, ValueError) as exc:
        return {
            "ok": False,
            "error": f"invalid reviewer JSON: {exc}",
            "findings": [],
            "cost_usd": 0.0,
            "changed_files": changed_files,
        }
    findings = [
        f
        for f in parsed.get("findings", [])
        if isinstance(f, dict) and float(f.get("confidence", 0.0)) >= min_conf
    ]
    return {
        "ok": True,
        "findings": findings,
        "cost_usd": round(cost_usd, 6),
        "changed_files": changed_files,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", action="store_true", required=True)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--base", default="HEAD")
    parser.add_argument("--model", default="haiku")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    result = run_advisory_review(args.repo, base=args.base, reviewer_model=args.model)
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        for f in result["findings"]:
            print(
                f"{f.get('path')}:{f.get('line')}: {f.get('code')} "
                f"({float(f.get('confidence', 0)):.2f}) {f.get('message')} — {f.get('fix_hint')}"
            )
        print(f"Advisory review: {len(result['findings'])} finding(s) (${result['cost_usd']:.4f})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
