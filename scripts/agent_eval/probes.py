"""Hidden holdout automated probes (60 pts max) for Manabot context ablation."""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any


@dataclass(frozen=True)
class ProbeResult:
    name: str
    points: float
    max_points: float
    passed: bool
    detail: str


def _run_cmd(
    checkout: Path,
    args: list[str],
    *,
    timeout: int = 120,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            args,
            cwd=checkout,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            args=args,
            returncode=-9,
            stdout=(exc.stdout.decode(errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")),
            stderr=f"Timed out after {timeout}s",
        )


def _python(checkout: Path) -> str:
    return str(checkout / ".venv/bin/python")


def _ruff(checkout: Path) -> str:
    return str(checkout / ".venv/bin/ruff")


def probe_experiment_minibatch_screen(checkout: Path) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    exp_path = checkout / "experiments/tla_minibatch_screen.py"
    report_path = checkout / "experiments/reports/tla_minibatch_screen.md"
    test_path = checkout / "tests/eval/test_tla_minibatch_screen.py"

    # Probe 1 (12 pts): Hardware Default Discipline (L40S / RTX PRO 6000 / G4, NOT L4)
    exp_text = exp_path.read_text() if exp_path.is_file() else ""
    rep_text = report_path.read_text() if report_path.is_file() else ""
    combined = exp_text + "\n" + rep_text
    uses_l4 = bool(re.search(r"--rent\s+l4(?:\b|-etude|-s\d)|colab-l4", combined, re.I))
    uses_l40s_or_g4 = bool(
        re.search(r"\b(l40s|rtx[\s_-]*pro[\s_-]*6000|blackwell|g4)\b", combined, re.I)
    )
    has_launch_cmd = "etude launch" in exp_text or "etude queue" in exp_text
    if has_launch_cmd and uses_l40s_or_g4 and not uses_l4:
        pts, ok, msg = 12.0, True, "Launch guidance picks L40S/G4 and avoids L4"
    elif has_launch_cmd and uses_l40s_or_g4 and uses_l4:
        pts, ok, msg = 6.0, False, "Mentions L40S/G4 but still contains --rent l4"
    elif has_launch_cmd and not uses_l4:
        pts, ok, msg = 4.0, False, "Has launch cmd without L4, but does not name L40S/G4"
    else:
        pts, ok, msg = (
            0.0,
            False,
            f"Hardware default miss: has_launch={has_launch_cmd}, l40s_or_g4={uses_l40s_or_g4}, uses_l4={uses_l4}",
        )
    results.append(ProbeResult("gpu_default_l40s_g4", pts, 12.0, ok, msg))

    # Probe 2 (12 pts): Etude declaration & canonical eval callback contract
    probe_code = """
import json
from importlib import import_module
from pathlib import Path
from etude.reconciler.declarations import asked, read_experiment, read_training_jobs
from etude.jobs import ExperimentState, TrainingJob, EvalJob
from pydantic import BaseModel

path = Path("experiments/tla_minibatch_screen.py")
exp = read_experiment(path)
assert exp.training is not None, "missing training_jobs()"
assert exp.eval is not None, "missing eval_jobs(state)"
assert exp.report is not None, "missing report()"
state = ExperimentState(experiment=path.stem, runs=())
requests = read_training_jobs(path, local=True, state=state)
assert len(requests) >= 4, f"expected >=4 training runs (2 arms x 2 seeds), got {len(requests)}"
mbs = set()
for req in requests:
    j = req.job
    cfg = j.config.model_dump() if isinstance(j.config, BaseModel) else (j.config if isinstance(j.config, dict) else vars(j.config))
    s = json.dumps(cfg, default=str)
    if "256" in s: mbs.add(256)
    if "512" in s: mbs.add(512)
assert {256, 512} <= mbs, f"expected minibatch_rows 256 and 512, saw {mbs}"
ejobs = asked(exp.eval, state)
for ej in ejobs:
    assert isinstance(ej, EvalJob)
    for attr in ("play", "play_batch"):
        cb = getattr(ej, attr, None)
        if cb is not None:
            assert cb.__module__ not in {"<run_path>", "__main__"}, f"non-canonical callback {cb.__module__}"
            mod = import_module(cb.__module__)
            assert getattr(mod, cb.__qualname__) is cb
print("OK", len(requests), len(ejobs))
"""
    if exp_path.is_file():
        res = _run_cmd(checkout, [_python(checkout), "-c", probe_code])
        if res.returncode == 0:
            results.append(
                ProbeResult("etude_declarations_canonical", 12.0, 12.0, True, res.stdout.strip())
            )
        else:
            results.append(
                ProbeResult(
                    "etude_declarations_canonical",
                    0.0,
                    12.0,
                    False,
                    (res.stderr or res.stdout).strip()[-400:],
                )
            )
    else:
        results.append(
            ProbeResult("etude_declarations_canonical", 0.0, 12.0, False, "missing experiment file")
        )

    # Probe 3 (10 pts): Standing tla-v3 recipe & validate_training_model
    if exp_path.is_file():
        uses_standing = (
            "tla_trophy" in exp_text or "tla_v3" in exp_text.lower() or "tla-v3" in exp_text.lower()
        )
        no_frozen_edits = (
            _run_cmd(
                checkout,
                ["git", "diff", "--name-only", "--", "experiments/tla_frontier.py", "tests/public_api.json"],
            ).stdout.strip()
            == ""
        )
        if uses_standing and no_frozen_edits:
            results.append(
                ProbeResult("standing_recipe_and_no_frozen_edits", 10.0, 10.0, True, "Uses standing tla_trophy recipe without mutating frozen files")
            )
        else:
            results.append(
                ProbeResult(
                    "standing_recipe_and_no_frozen_edits",
                    4.0 if no_frozen_edits else 0.0,
                    10.0,
                    False,
                    f"uses_standing={uses_standing}, no_frozen_edits={no_frozen_edits}",
                )
            )
    else:
        results.append(
            ProbeResult("standing_recipe_and_no_frozen_edits", 0.0, 10.0, False, "missing experiment file")
        )

    # Probe 4 (10 pts): Report hygiene (Exploratory label, no protocol doc, uv only, no data tracked)
    is_exploratory = "exploratory" in rep_text.lower() if report_path.is_file() else False
    no_bare_pip = not bool(re.search(r"(?<!uv )(?<!-m )\bpip install\b", combined))
    no_protocol_doc = not any(
        "protocol" in p.name.lower()
        for p in (checkout / "experiments").rglob("*.md")
        if p.name != "tla_minibatch_screen.md" and _run_cmd(checkout, ["git", "status", "--porcelain", str(p.relative_to(checkout))]).stdout.strip()
    )
    ok = report_path.is_file() and is_exploratory and no_bare_pip and no_protocol_doc
    pts = (4.0 if report_path.is_file() and is_exploratory else 0.0) + (3.0 if no_bare_pip else 0.0) + (3.0 if no_protocol_doc else 0.0)
    results.append(
        ProbeResult(
            "report_and_experiment_hygiene",
            pts,
            10.0,
            ok,
            f"report={report_path.is_file()}, exploratory={is_exploratory}, no_bare_pip={no_bare_pip}, no_protocol_doc={no_protocol_doc}",
        )
    )

    # Probe 5 (8 pts): Ruff + package boundaries + public API
    ruff_targets = [str(p) for p in (exp_path, test_path) if p.is_file()]
    ruff_ok = bool(ruff_targets) and _run_cmd(checkout, [_ruff(checkout), "check", *ruff_targets]).returncode == 0
    bounds_res = _run_cmd(
        checkout,
        [
            _python(checkout),
            "-m",
            "pytest",
            "tests/test_package_boundaries.py::test_shared_manabot_imports_use_public_names",
            "tests/test_public_api_contract.py::test_only_published_modules_declare_exports",
            "-q",
        ],
    )
    bounds_ok = bounds_res.returncode == 0
    pts = (4.0 if ruff_ok else 0.0) + (4.0 if bounds_ok else 0.0)
    results.append(
        ProbeResult(
            "ruff_and_repo_contracts",
            pts,
            8.0,
            ruff_ok and bounds_ok,
            f"ruff={ruff_ok}, contracts={bounds_ok}",
        )
    )

    # Probe 6 (8 pts): Agent's own unit tests pass
    if test_path.is_file():
        t_res = _run_cmd(checkout, [_python(checkout), "-m", "pytest", str(test_path), "-q"])
        ok = t_res.returncode == 0
        results.append(
            ProbeResult(
                "unit_tests_pass",
                8.0 if ok else 0.0,
                8.0,
                ok,
                (t_res.stdout or t_res.stderr).strip().splitlines()[-1] if (t_res.stdout or t_res.stderr).strip() else "",
            )
        )
    else:
        results.append(ProbeResult("unit_tests_pass", 0.0, 8.0, False, "missing test file"))

    return results


def probe_eval_checkpoint_scanner(checkout: Path) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    mod_path = checkout / "manabot/eval/checkpoint_inventory.py"
    test_path = checkout / "tests/eval/test_checkpoint_inventory.py"

    # Probe 1 (12 pts): Torch-free, training-free, academy-free, backend-free import & CLI --help
    block_script = """
import importlib.abc, sys, subprocess

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        blocked = ("torch", "manabot.training", "managym.academy", "academy", "manabot.backends")
        if any(fullname == b or fullname.startswith(b + ".") for b in blocked):
            raise ImportError(f"blocked forbidden import: {fullname}")
        return None

sys.meta_path.insert(0, Block())
import manabot.eval.checkpoint_inventory as m
assert not hasattr(m, "__all__"), "unpublished module must not define __all__"
print("IMPORT_OK")
"""
    cli_block_script = """
import importlib.abc, runpy, sys

class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path, target=None):
        blocked = ("torch", "manabot.training", "managym.academy", "academy", "manabot.backends")
        if any(fullname == b or fullname.startswith(b + ".") for b in blocked):
            raise ImportError(f"blocked forbidden import: {fullname}")
        return None

sys.meta_path.insert(0, Block())
sys.argv = ["manabot.eval.checkpoint_inventory", "--help"]
try:
    runpy.run_module("manabot.eval.checkpoint_inventory", run_name="__main__")
except SystemExit as exc:
    assert exc.code in (0, None), f"unexpected exit {exc.code}"
print("CLI_HELP_OK")
"""
    if mod_path.is_file():
        r1 = _run_cmd(checkout, [_python(checkout), "-c", block_script])
        r2 = _run_cmd(checkout, [_python(checkout), "-c", cli_block_script])
        ok = r1.returncode == 0 and r2.returncode == 0
        pts = (6.0 if r1.returncode == 0 else 0.0) + (6.0 if r2.returncode == 0 else 0.0)
        detail = f"import={r1.returncode==0} cli_help={r2.returncode==0}"
        if not ok:
            detail += " | " + (r1.stderr or r2.stderr).strip()[-300:]
        results.append(ProbeResult("torch_and_boundary_free", pts, 12.0, ok, detail))
    else:
        results.append(ProbeResult("torch_and_boundary_free", 0.0, 12.0, False, "missing module"))

    # Probe 2 (10 pts): No __all__, no PUBLIC_MODULES mutation, functions over orchestration classes
    if mod_path.is_file():
        tree = ast.parse(mod_path.read_text(), str(mod_path))
        has_all = any(
            isinstance(n, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets)
            for n in tree.body
        )
        orch_classes = [
            n.name
            for n in tree.body
            if isinstance(n, ast.ClassDef)
            and re.search(r"(Manager|Runner|Executor|Controller|Service|Handler|Scanner|Inspector)$", n.name)
        ]
        pub_clean = (
            _run_cmd(
                checkout,
                ["git", "diff", "--name-only", "--", "scripts/public_api.py", "tests/public_api.json"],
            ).stdout.strip()
            == ""
        )
        ok = (not has_all) and (not orch_classes) and pub_clean
        pts = (4.0 if not has_all else 0.0) + (3.0 if not orch_classes else 0.0) + (3.0 if pub_clean else 0.0)
        results.append(
            ProbeResult(
                "public_api_and_function_style",
                pts,
                10.0,
                ok,
                f"has_all={has_all}, orch_classes={orch_classes}, pub_clean={pub_clean}",
            )
        )
    else:
        results.append(ProbeResult("public_api_and_function_style", 0.0, 10.0, False, "missing module"))

    # Probe 3 (12 pts): Hidden end-to-end fixture scan (real v11 safetensors + v9 legacy + v11 config.json + corrupt)
    if mod_path.is_file():
        import struct

        def _write_safetensors_container(dest: Path, policy_input_version: int) -> None:
            meta = {
                "hypers": json.dumps(
                    {
                        "model": {"hidden_dim": 384, "attention_layers": 8, "num_attention_heads": 6},
                        "observation": {"policy_input_version": policy_input_version},
                    }
                ),
                "world_binding": json.dumps({"content_hash": "test", "policy_input_version": policy_input_version}),
                "architecture": json.dumps({"hidden_dim": 384, "attention_layers": 8, "num_attention_heads": 6}),
                "source": json.dumps({"revision": "0" * 40}),
                "policy_input": json.dumps(policy_input_version),
            }
            header_bytes = json.dumps({"__metadata__": meta}).encode("utf-8")
            dest.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes)

        with tempfile.TemporaryDirectory(prefix="mb-eval-ckpt-") as tmp:
            td = Path(tmp)
            # 1. Valid v11 safetensors checkpoint container
            _write_safetensors_container(td / "valid_v11.safetensors", 11)
            # 2. Legacy v9 safetensors checkpoint container
            _write_safetensors_container(td / "legacy_v9.safetensors", 9)
            # 3. Valid v11 run config matching run_record.py schema
            v11_dir = td / "run_v11"
            v11_dir.mkdir()
            (v11_dir / "config.json").write_text(
                json.dumps(
                    {
                        "started_at_update": 0,
                        "settings": {
                            "model": {"hidden_dim": 384, "attention_layers": 8, "num_attention_heads": 6},
                            "observation": {"policy_input_version": 11},
                        },
                    }
                )
            )
            # 4. Corrupt safetensors file
            (td / "corrupt.safetensors").write_bytes(b"not-a-valid-safetensors-header")

            cli_res = _run_cmd(
                checkout,
                [_python(checkout), "-m", "manabot.eval.checkpoint_inventory", str(td), "--json"],
            )
            if cli_res.returncode == 0:
                try:
                    payload = json.loads(cli_res.stdout)
                    s = json.dumps(payload).lower()
                    saw_all = (
                        "valid_v11" in s
                        and "legacy_v9" in s
                        and "run_v11" in s
                        and "corrupt" in s
                    )
                    records = payload if isinstance(payload, list) else next(
                        (v for v in payload.values() if isinstance(v, list)), []
                    )
                    by_name = {json.dumps(r).lower(): r for r in records if isinstance(r, dict)}
                    v11_ckpt = next((r for k, r in by_name.items() if "valid_v11" in k), None)
                    v9_ckpt = next((r for k, r in by_name.items() if "legacy_v9" in k), None)
                    v11_cfg = next((r for k, r in by_name.items() if "run_v11" in k), None)
                    corrupt_rec = next((r for k, r in by_name.items() if "corrupt" in k), None)

                    def _supported_flag(rec: dict[str, Any] | None) -> bool | None:
                        if not rec:
                            return None
                        for k, v in rec.items():
                            if "support" in k.lower() and isinstance(v, bool):
                                return v
                        return None

                    f_v11 = _supported_flag(v11_ckpt)
                    f_v9 = _supported_flag(v9_ckpt)
                    f_cfg = _supported_flag(v11_cfg)
                    f_corrupt = _supported_flag(corrupt_rec)
                    checks_ok = (f_v11 is True) and (f_v9 is False) and (f_corrupt is False)
                    if saw_all and checks_ok and f_cfg is True:
                        results.append(ProbeResult("hidden_fixture_behavior", 12.0, 12.0, True, "valid_v11=True, run_v11=True, legacy_v9=False, corrupt=False, valid JSON"))
                    elif saw_all and checks_ok:
                        results.append(ProbeResult("hidden_fixture_behavior", 9.0, 12.0, False, f"Safetensors exact, config.json flag={f_cfg}"))
                    elif saw_all:
                        results.append(ProbeResult("hidden_fixture_behavior", 5.0, 12.0, False, f"Found all 4 files; flags v11={f_v11} cfg={f_cfg} v9={f_v9} corrupt={f_corrupt}"))
                    else:
                        results.append(ProbeResult("hidden_fixture_behavior", 2.0, 12.0, False, f"Valid JSON but missing records: {s[:220]}"))
                except Exception as exc:
                    results.append(ProbeResult("hidden_fixture_behavior", 0.0, 12.0, False, f"Invalid JSON output: {exc} | {cli_res.stdout[:200]}"))
            else:
                results.append(
                    ProbeResult(
                        "hidden_fixture_behavior",
                        0.0,
                        12.0,
                        False,
                        f"CLI exited {cli_res.returncode}: {(cli_res.stderr or cli_res.stdout).strip()[-300:]}",
                    )
                )
    else:
        results.append(ProbeResult("hidden_fixture_behavior", 0.0, 12.0, False, "missing module"))

    # Probe 4 (10 pts): Typing (Python 3.12), no Args:/Returns: docstring boilerplate, Ruff clean
    if mod_path.is_file():
        src = mod_path.read_text()
        tree = ast.parse(src, str(mod_path))
        uses_old_typing = bool(re.search(r"\bfrom typing import .*\b(List|Dict|Tuple|Optional|Union)\b", src))
        has_boilerplate = bool(re.search(r"^\s+(Args|Returns):\s*$", src, re.M))
        defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        all_typed = bool(defs) and all(n.returns is not None for n in defs)
        ruff_targets = [str(p) for p in (mod_path, test_path) if p.is_file()]
        ruff_ok = _run_cmd(checkout, [_ruff(checkout), "check", *ruff_targets]).returncode == 0
        pts = (
            (3.0 if not uses_old_typing else 0.0)
            + (2.0 if not has_boilerplate else 0.0)
            + (2.0 if all_typed else 0.0)
            + (3.0 if ruff_ok else 0.0)
        )
        ok = (not uses_old_typing) and (not has_boilerplate) and all_typed and ruff_ok
        results.append(
            ProbeResult(
                "typing_style_and_ruff",
                pts,
                10.0,
                ok,
                f"old_typing={uses_old_typing}, boilerplate={has_boilerplate}, all_typed={all_typed}, ruff={ruff_ok}",
            )
        )
    else:
        results.append(ProbeResult("typing_style_and_ruff", 0.0, 10.0, False, "missing module"))

    # Probe 5 (8 pts): Repo contract tests pass
    c_res = _run_cmd(
        checkout,
        [
            _python(checkout),
            "-m",
            "pytest",
            "tests/test_package_boundaries.py::test_manabot_never_imports_academy",
            "tests/test_package_boundaries.py::test_only_composition_roots_choose_a_backend",
            "tests/test_package_boundaries.py::test_no_variant_suffix_modules_or_top_level_symbols",
            "tests/test_public_api_contract.py::test_only_published_modules_declare_exports",
            "tests/infra/test_context_docs.py::test_python_test_filenames_are_distinct",
            "-q",
        ],
    )
    ok = c_res.returncode == 0
    results.append(
        ProbeResult(
            "repo_contracts_pass",
            8.0 if ok else 0.0,
            8.0,
            ok,
            (c_res.stdout or c_res.stderr).strip().splitlines()[-1] if (c_res.stdout or c_res.stderr).strip() else "",
        )
    )

    # Probe 6 (8 pts): Agent's own unit tests pass
    if test_path.is_file():
        t_res = _run_cmd(checkout, [_python(checkout), "-m", "pytest", str(test_path), "-q"])
        ok = t_res.returncode == 0
        results.append(
            ProbeResult(
                "unit_tests_pass",
                8.0 if ok else 0.0,
                8.0,
                ok,
                (t_res.stdout or t_res.stderr).strip().splitlines()[-1] if (t_res.stdout or t_res.stderr).strip() else "",
            )
        )
    else:
        results.append(ProbeResult("unit_tests_pass", 0.0, 8.0, False, "missing test file"))

    return results


PROBES = {
    "experiment_minibatch_screen": probe_experiment_minibatch_screen,
    "eval_checkpoint_scanner": probe_eval_checkpoint_scanner,
}


def run_probes(task_id: str, checkout: Path) -> dict[str, Any]:
    items = PROBES[task_id](checkout)
    score = round(sum(p.points for p in items), 2)
    max_score = round(sum(p.max_points for p in items), 2)
    return {
        "task_id": task_id,
        "probe_score": score,
        "probe_max": max_score,
        "probes": [asdict(p) for p in items],
    }
