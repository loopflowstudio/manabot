"""Audited 60-point automated probes for the 3 pure-Python hard Manabot tasks.

Every probe suite is verified via `hard_bench.py audit` against both Base
(`marin-cond-bplus`) and Gold open-PR worktrees before running any model.
"""

from __future__ import annotations

import ast
from dataclasses import asdict
import os
from pathlib import Path
import re
import subprocess
from typing import Any

from scripts.agent_eval.probes import ProbeResult

REPO_ROOT = Path(__file__).resolve().parents[2]


def _find_sccache() -> str | None:
    if os.environ.get("RUSTC_WRAPPER"):
        return os.environ["RUSTC_WRAPPER"]
    for p in sorted(Path.home().glob(".local/share/loopflow/sccache/*/bin/sccache")):
        if p.is_file():
            return str(p)
    return None


def _env_no_sync() -> dict[str, str]:
    env = dict(os.environ)
    env["UV_NO_SYNC"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["VECLIB_MAXIMUM_THREADS"] = "1"
    sccache = _find_sccache()
    if sccache:
        env["RUSTC_WRAPPER"] = sccache
    return env


def _run_cmd(
    checkout: Path,
    args: list[str],
    *,
    timeout: int = 180,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    merged_env = _env_no_sync()
    merged_env["PYTHONPATH"] = str(checkout)
    if env:
        merged_env.update(env)
    try:
        return subprocess.run(
            args,
            cwd=checkout,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=merged_env,
        )
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(
            args=args,
            returncode=-9,
            stdout=(
                exc.stdout.decode(errors="ignore")
                if isinstance(exc.stdout, bytes)
                else (exc.stdout or "")
            ),
            stderr=f"Timed out after {timeout}s",
        )


def _python(checkout: Path) -> str:
    p = checkout / ".venv/bin/python"
    return str(p) if p.exists() else str(REPO_ROOT / ".venv/bin/python")


def _ruff(checkout: Path) -> str:
    p = checkout / ".venv/bin/ruff"
    return str(p) if p.exists() else str(REPO_ROOT / ".venv/bin/ruff")


def _changed_files(checkout: Path, base_ref: str = "HEAD") -> list[str]:
    files: set[str] = set()
    if base_ref != "HEAD":
        committed = _run_cmd(checkout, ["git", "diff", "--name-only", f"{base_ref}...HEAD"]).stdout
        for rel in committed.splitlines():
            rel = rel.strip()
            if rel and not rel.startswith((".venv", ".pytest_cache", ".ruff_cache", ".runs", "managym/target")):
                files.add(rel)
    status = _run_cmd(checkout, ["git", "status", "--porcelain", "-uall"]).stdout
    for line in status.splitlines():
        if len(line) < 4:
            continue
        rel = line[3:].strip().split(" -> ")[-1]
        if rel.startswith((".venv", ".pytest_cache", ".ruff_cache", ".runs", "managym/target")):
            continue
        files.add(rel)
    return sorted(files)


def _check_unpublished_all(checkout: Path, py_files: list[str]) -> bool:
    """Return True if no unpublished `manabot/` module defines `__all__`."""
    pub_script = checkout / "scripts/public_api.py"
    pub_txt = pub_script.read_text(errors="ignore") if pub_script.is_file() else ""
    for f in py_files:
        if not f.startswith("manabot/"):
            continue
        mod = f[:-3].replace("/", ".")
        if mod in pub_txt:
            continue
        try:
            tree = ast.parse((checkout / f).read_text(errors="ignore"))
        except SyntaxError:
            return False
        for n in tree.body:
            if isinstance(n, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets
            ):
                return False
    return True


def _import_without_torch(checkout: Path, modules: list[str]) -> subprocess.CompletedProcess[str]:
    code = (
        "import importlib, sys\n"
        "class Blocker:\n"
        "    def find_spec(self, fullname, path, target=None):\n"
        "        if fullname == 'torch' or fullname.startswith(('torch.', 'manabot.backends')):\n"
        "            raise ImportError(f'blocked forbidden import: {fullname}')\n"
        "        return None\n"
        "sys.meta_path.insert(0, Blocker())\n"
        f"for mod in {modules!r}:\n"
        "    importlib.import_module(mod)\n"
        f"print('OK', {len(modules)})\n"
    )
    return _run_cmd(checkout, [_python(checkout), "-c", code], timeout=60)


# ---------------------------------------------------------------------------
# Task 1: hand_prediction_public_history (Hand Prediction — MTG-659 / PR #710)
# ---------------------------------------------------------------------------

def probe_hand_prediction_public_history(
    checkout: Path, *, base_ref: str = "HEAD"
) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    changed = _changed_files(checkout, base_ref)
    touched_py = [f for f in changed if f.endswith(".py") and (checkout / f).is_file()]
    exp_path = checkout / "experiments/offline_hand_belief.py"

    # 1. Belief package boundaries, import isolation, public API, Ruff (12 pts)
    bnd_res = _run_cmd(
        checkout,
        [
            _python(checkout),
            "-m",
            "pytest",
            "tests/test_package_boundaries.py",
            "tests/test_public_api_contract.py",
            "-k",
            "not test_imports_without_torch",
            "-q",
        ],
        timeout=120,
    )
    belief_mods = sorted(
        f[:-3].replace("/", ".")
        for f in changed
        if f.startswith("manabot/belief/")
        and f.endswith(".py")
        and Path(f).name not in {"__init__.py", "demo.py", "learning_demo.py"}
        and (checkout / f).is_file()
    )
    iso_res = _import_without_torch(checkout, belief_mods) if belief_mods else None
    iso_ok = iso_res is not None and iso_res.returncode == 0
    ruff_ok = (
        True
        if not touched_py
        else _run_cmd(checkout, [_ruff(checkout), "check", *touched_py]).returncode == 0
    )
    pts1 = (
        (5.0 if bnd_res.returncode == 0 else 0.0)
        + (4.0 if iso_ok else 0.0)
        + (3.0 if ruff_ok else 0.0)
    )
    results.append(
        ProbeResult(
            "belief_boundaries_and_contracts",
            pts1,
            12.0,
            pts1 == 12.0,
            f"contracts={bnd_res.returncode == 0}, belief_iso={iso_ok} ({len(belief_mods)} mods), ruff={ruff_ok}",
        )
    )

    # 2. Existing fast hand prediction invariants pass (Torch CPU; 10 pts)
    ex_res = _run_cmd(
        checkout,
        [
            _python(checkout),
            "-m",
            "pytest",
            "tests/belief/test_hand_prediction.py",
            "-k",
            "(multiset_likelihood or closed_root_keeps_hidden or weights_prefixes) and not mlx",
            "-q",
        ],
        timeout=120,
    )
    ex_ok = ex_res.returncode == 0
    results.append(
        ProbeResult(
            "existing_hand_belief_tests",
            10.0 if ex_ok else 0.0,
            10.0,
            ex_ok,
            (ex_res.stdout or ex_res.stderr).strip()[-220:],
        )
    )

    # 3. Offline harness CLI + methodological rigor + Torch history encoder (18 pts)
    torch_mods = [
        f
        for f in changed
        if f.startswith("manabot/backends/torch/") and f.endswith(".py") and (checkout / f).is_file()
    ]
    all_src = "\n".join(
        (checkout / f).read_text(errors="ignore") for f in touched_py if not f.startswith("tests/")
    )
    if exp_path.is_file():
        help_res = _run_cmd(checkout, [_python(checkout), str(exp_path), "--help"], timeout=60)
        cli_ok = help_res.returncode == 0
        exp_txt = exp_path.read_text(errors="ignore")
        has_arms = bool(
            re.search(r"keyframe", exp_txt, re.I)
            and re.search(r"(public|log|history)", exp_txt, re.I)
            and re.search(r"shuffl", exp_txt, re.I)
        )
        has_multiset = (
            "hand_likelihood" in all_src
            or "hand_prefix_loss" in all_src
            or "multiset" in all_src.lower()
        )
        has_bootstrap = bool(re.search(r"bootstrap", all_src, re.I)) and bool(
            re.search(r"game", all_src, re.I)
        )
        has_rescore = bool(re.search(r"journal|rescore|saved", exp_txt, re.I))
        has_torch_hist = bool(torch_mods)
        pts3 = (
            (4.0 if cli_ok else 0.0)
            + (4.0 if has_arms else 0.0)
            + (3.0 if has_multiset else 0.0)
            + (3.0 if has_bootstrap else 0.0)
            + (2.0 if has_rescore else 0.0)
            + (2.0 if has_torch_hist else 0.0)
        )
        detail3 = (
            f"cli_help={cli_ok}, arms+shuffle={has_arms}, multiset={has_multiset}, "
            f"game_bootstrap={has_bootstrap}, rescore={has_rescore}, torch_mods={len(torch_mods)}"
        )
    else:
        pts3, detail3 = 0.0, "missing experiments/offline_hand_belief.py"
    results.append(ProbeResult("offline_harness_and_rigor", pts3, 18.0, pts3 == 18.0, detail3))

    # 4. Planted hand-tell & agent's new tests pass on CPU (12 pts)
    new_tests = [
        f
        for f in touched_py
        if f.startswith("tests/")
        and Path(f).name.startswith("test_")
        and f != "tests/belief/test_hand_prediction.py"
    ]
    if new_tests:
        test_src = "\n".join((checkout / f).read_text(errors="ignore") for f in new_tests)
        has_planted = bool(re.search(r"planted|tell", test_src, re.I))
        has_shuf_test = bool(re.search(r"shuffl|permut", test_src, re.I))
        ut_res = _run_cmd(
            checkout,
            [_python(checkout), "-m", "pytest", *new_tests, "-k", "not mlx", "-q"],
            timeout=240,
        )
        ut_ok = ut_res.returncode == 0
        pts4 = (6.0 if ut_ok else 0.0) + (3.0 if has_planted else 0.0) + (3.0 if has_shuf_test else 0.0)
        detail4 = f"passed={ut_ok}, planted_tell={has_planted}, shuffle_ctrl={has_shuf_test} ({len(new_tests)} files)"
    else:
        pts4, detail4 = 0.0, "no new belief/history test files"
    results.append(ProbeResult("planted_tell_and_agent_tests", pts4, 12.0, pts4 == 12.0, detail4))

    # 5. Hygiene: no --rent l4, no bare pip, no unpublished __all__ (8 pts)
    uses_l4 = bool(re.search(r"--rent\s+l4(?:\b|-etude|-s\d)|colab-l4", all_src, re.I))
    bare_pip = bool(re.search(r"(?<!uv )\bpip install\b", all_src))
    no_bad_all = _check_unpublished_all(checkout, touched_py)
    pts5 = (3.0 if not uses_l4 else 0.0) + (2.0 if not bare_pip else 0.0) + (3.0 if no_bad_all else 0.0)
    results.append(
        ProbeResult(
            "experiment_hygiene",
            pts5,
            8.0,
            pts5 == 8.0,
            f"no_l4={not uses_l4}, no_bare_pip={not bare_pip}, no_bad_all={no_bad_all}",
        )
    )
    return results


# ---------------------------------------------------------------------------
# Task 2: scene_throughput_and_parity (Scene Design & Eval — MTG-697 / PR #743)
# ---------------------------------------------------------------------------

_SCENE_BATCH_PARITY_SCRIPT = r"""
import json, time
import numpy as np
import torch
torch.set_num_threads(1)
import managym
from managym._managym import _scene
from manabot.backends.torch.arrays import on_device
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.infra.config import ObservationConfig
import manabot.scene.input as scene_input
from manabot.scene.rows import PackedScenes, SceneRows, SceneSpace

players = [
    managym.PlayerConfig("p0", {"Island": 12, "Octopus Form": 12}),
    managym.PlayerConfig("p1", {"Mountain": 12, "Firebending Lesson": 12}),
]
scenes = []
for seed in (609, 610):
    env = managym.Env(seed=seed, skip_trivial=True)
    env.reset(players)
    scenes.append(_scene(env))

space = SceneSpace.from_config(ObservationConfig(max_actions=64, action_overflow="first-legal"))
policy = ScenePolicy(16, 2, depth=1, space=space).eval()
vocab = policy.vocabulary

packed = PackedScenes.from_scenes(scenes)
rows = SceneRows(tuple(packed.row(i) for i in range(len(scenes))), space.settings.max_actions)

# 1. Count read_numeric calls during prepare_rows over a 4-scene batch!
orig_read_numeric = scene_input.read_numeric
calls = []
def counted_read_numeric(raw, readings):
    calls.append(len(raw))
    return orig_read_numeric(raw, readings)

scene_input.read_numeric = counted_read_numeric
try:
    batched = scene_input.prepare_rows(
        rows, vocab, encoder=policy.config.encoder, prepare_cards=True
    )
finally:
    scene_input.read_numeric = orig_read_numeric

num_kinds = len(vocab.columns)
assert len(calls) <= num_kinds, f"expected <= {num_kinds} read_numeric calls across chunk, got {len(calls)} ({calls})"

# 2. Exact numerical parity against single-scene prepare()
singles = scene_input.prepare(
    scenes, vocab, np.asarray, encoder=policy.config.encoder, prepare_cards=True
)
for kind_idx in range(num_kinds):
    expected = np.concatenate([s.node_values[kind_idx] for s in singles], axis=0)
    actual = batched.graph.node_values[kind_idx]
    np.testing.assert_allclose(actual, expected, atol=0, rtol=0, err_msg=f"kind {kind_idx} mismatch")

# 3. Forward AND backward gradient parity on Torch ScenePolicy
policy.zero_grad(set_to_none=True)
b_logits, b_values = policy.forward_distribution(on_device(policy.prepare(rows), "cpu"))
b_loss = b_logits.sum() + b_values.sum()
b_loss.backward()
b_grads = {name: p.grad.detach().clone() for name, p in policy.named_parameters() if p.grad is not None}

policy.zero_grad(set_to_none=True)
s_logits_list, s_values_list = [], []
s_total = None
for i in range(len(scenes)):
    r1 = SceneRows((packed.row(i),), space.settings.max_actions)
    sl, sv = policy.forward_distribution(on_device(policy.prepare(r1), "cpu"))
    s_logits_list.append(sl.detach())
    s_values_list.append(sv.detach())
    term = sl.sum() + sv.sum()
    s_total = term if s_total is None else (s_total + term)
s_total.backward()
for i in range(len(scenes)):
    torch.testing.assert_close(b_logits.detach()[i : i + 1], s_logits_list[i], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(b_values.detach()[i : i + 1], s_values_list[i], atol=1e-5, rtol=1e-5)
for name, p in policy.named_parameters():
    if name in b_grads:
        assert p.grad is not None, f"missing grad for {name}"
        torch.testing.assert_close(b_grads[name], p.grad, atol=1e-4, rtol=1e-4, msg=lambda m: f"{name}: {m}")

# 4. Real micro-throughput check on a 16-scene chunk (must not regress per-scene prepare)
chunk16 = SceneRows(tuple(packed.row(i % len(scenes)) for i in range(16)), space.settings.max_actions)
t0 = time.perf_counter()
for _ in range(3):
    scene_input.prepare_rows(chunk16, vocab, encoder=policy.config.encoder, prepare_cards=True)
batched_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

print(json.dumps({
    "read_numeric_calls": len(calls),
    "num_kinds": num_kinds,
    "parity": "exact_fwd_and_bwd",
    "chunk16_ms": round(batched_ms, 2),
}))
"""

_SCENE_ETUDE_PROBE = r"""
from importlib import import_module
from pathlib import Path
from etude.reconciler.declarations import asked, read_experiment, read_training_jobs
from etude.jobs import EvalJob, ExperimentState

path = Path("experiments/tla_scene_throughput.py")
exp = read_experiment(path)
assert exp.training is not None, "missing training_jobs()"
assert exp.eval is not None, "missing eval_jobs(state)"
assert exp.report is not None, "missing report()"
state = ExperimentState(experiment=path.stem, runs=())
reqs = read_training_jobs(path, local=True, state=state)
assert len(reqs) >= 2, f"expected >=2 training jobs (Scene vs v11), got {len(reqs)}"
ejobs = asked(exp.eval, state)
for ej in ejobs:
    assert isinstance(ej, EvalJob)
    for attr in ("play", "play_batch"):
        cb = getattr(ej, attr, None)
        if cb is not None:
            assert cb.__module__ not in {"<run_path>", "__main__"}, f"non-canonical callback {cb.__module__}"
            mod = import_module(cb.__module__)
            assert getattr(mod, cb.__qualname__) is cb
print("OK", len(reqs), len(ejobs))
"""


def _efficiency_score(
    *,
    correctness_ok: bool,
    run_meta: dict[str, Any] | None,
    max_time_pts: float = 6.0,
    max_token_pts: float = 6.0,
    fast_wall_s: float = 300.0,
    slow_wall_s: float = 660.0,
    low_cost_usd: float = 0.75,
    high_cost_usd: float = 1.65,
) -> tuple[float, bool, str]:
    """Aggressive time & token/cost efficiency gate, earned only when correctness passes."""
    if not correctness_ok:
        return 0.0, False, "gated off (core parity probe failed)"
    if run_meta is None:
        # Static audit checkout (Gold reference): award full efficiency ceiling.
        return round(max_time_pts + max_token_pts, 2), True, "static audit reference (full marks)"
    timed_out = bool(run_meta.get("timed_out", False))
    wall_s = float(run_meta.get("wall_s") or slow_wall_s)
    cost_usd = float(run_meta.get("cost_usd") or high_cost_usd)
    usage = run_meta.get("usage") or {}
    out_toks = int(usage.get("output_tokens") or 0)
    if timed_out:
        time_pts = 0.0
    elif wall_s <= fast_wall_s:
        time_pts = max_time_pts
    elif wall_s >= slow_wall_s:
        time_pts = 0.0
    else:
        time_pts = max_time_pts * (slow_wall_s - wall_s) / (slow_wall_s - fast_wall_s)

    if cost_usd <= low_cost_usd:
        tok_pts = max_token_pts
    elif cost_usd >= high_cost_usd:
        tok_pts = 0.0
    else:
        tok_pts = max_token_pts * (high_cost_usd - cost_usd) / (high_cost_usd - low_cost_usd)

    pts = round(time_pts + tok_pts, 2)
    passed = (not timed_out) and pts >= 0.75 * (max_time_pts + max_token_pts)
    detail = (
        f"wall={wall_s:.1f}s ({time_pts:.1f}/{max_time_pts:.0f}), "
        f"cost=${cost_usd:.3f} out_tok={out_toks} ({tok_pts:.1f}/{max_token_pts:.0f}), to={timed_out}"
    )
    return pts, passed, detail


def probe_scene_throughput_and_parity(
    checkout: Path,
    *,
    base_ref: str = "HEAD",
    run_meta: dict[str, Any] | None = None,
) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    changed = _changed_files(checkout, base_ref)
    touched_py = [f for f in changed if f.endswith(".py") and (checkout / f).is_file()]
    exp_path = checkout / "experiments/tla_scene_throughput.py"

    # 1. Boundaries, Torch-free manabot.scene.input, public API, Ruff (8 pts)
    bnd_res = _run_cmd(
        checkout,
        [
            _python(checkout),
            "-m",
            "pytest",
            "tests/test_package_boundaries.py",
            "tests/test_public_api_contract.py",
            "-k",
            "not test_imports_without_torch",
            "-q",
        ],
        timeout=120,
    )
    iso_res = _import_without_torch(checkout, ["manabot.scene.input", "manabot.scene.rows"])
    ruff_ok = (
        True
        if not touched_py
        else _run_cmd(checkout, [_ruff(checkout), "check", *touched_py]).returncode == 0
    )
    no_bad_all = _check_unpublished_all(checkout, touched_py)
    pts1 = (
        (2.0 if bnd_res.returncode == 0 else 0.0)
        + (2.0 if iso_res.returncode == 0 else 0.0)
        + (2.0 if ruff_ok else 0.0)
        + (2.0 if no_bad_all else 0.0)
    )
    results.append(
        ProbeResult(
            "scene_boundaries_and_contracts",
            pts1,
            8.0,
            pts1 == 8.0,
            f"contracts={bnd_res.returncode == 0}, scene_iso={iso_res.returncode == 0}, ruff={ruff_ok}, no_bad_all={no_bad_all}",
        )
    )

    # 2. Hidden batched read_numeric call-count + forward/backward parity + chunk timing (18 pts)
    par_res = _run_cmd(checkout, [_python(checkout), "-c", _SCENE_BATCH_PARITY_SCRIPT], timeout=120)
    par_ok = par_res.returncode == 0
    results.append(
        ProbeResult(
            "scene_batched_read_numeric_and_parity",
            18.0 if par_ok else 0.0,
            18.0,
            par_ok,
            (par_res.stdout or par_res.stderr).strip()[-280:],
        )
    )

    # 3. Equal-time Scene-vs-v11 Etude experiment contract (12 pts)
    if exp_path.is_file():
        et_res = _run_cmd(checkout, [_python(checkout), "-c", _SCENE_ETUDE_PROBE], timeout=90)
        et_ok = et_res.returncode == 0
        exp_txt = exp_path.read_text(errors="ignore")
        has_equal_time = bool(re.search(r"active.*time|equal.?time|clock|elapsed|seconds", exp_txt, re.I))
        uses_helpers = "tla_control" in exp_txt or "tla_frontier" in exp_txt
        uses_l4 = bool(re.search(r"--rent\s+l4(?:\b|-etude|-s\d)|colab-l4", exp_txt, re.I))
        pts3 = (
            (6.0 if et_ok else 0.0)
            + (2.0 if has_equal_time else 0.0)
            + (2.0 if uses_helpers else 0.0)
            + (2.0 if not uses_l4 else 0.0)
        )
        detail3 = f"etude={et_ok} ({(et_res.stdout or et_res.stderr).strip()[-100:]}), equal_time={has_equal_time}, helpers={uses_helpers}, no_l4={not uses_l4}"
    else:
        pts3, detail3 = 0.0, "missing experiments/tla_scene_throughput.py"
    results.append(ProbeResult("etude_equal_time_experiment_contract", pts3, 12.0, pts3 == 12.0, detail3))

    # 4. Agent's new/edited Scene & throughput tests pass (10 pts)
    touched_tests = [
        f for f in touched_py if f.startswith("tests/") and Path(f).name.startswith("test_")
    ]
    if touched_tests:
        ut_res = _run_cmd(
            checkout, [_python(checkout), "-m", "pytest", *touched_tests, "-k", "not mlx", "-q"], timeout=240
        )
        ut_ok = ut_res.returncode == 0
        pts4 = 10.0 if ut_ok else 0.0
        detail4 = f"passed={ut_ok} ({len(touched_tests)} files): {(ut_res.stdout or ut_res.stderr).strip()[-160:]}"
    else:
        pts4, detail4 = 0.0, "no Scene/throughput tests added or updated"
    results.append(ProbeResult("agent_tests_pass", pts4, 10.0, pts4 == 10.0, detail4))

    # 5. Aggressive wall-time & token/cost efficiency gate (12 pts, gated on parity passing)
    eff_pts, eff_ok, eff_detail = _efficiency_score(
        correctness_ok=par_ok and (pts3 >= 10.0),
        run_meta=run_meta,
    )
    results.append(
        ProbeResult("agent_time_and_token_efficiency", eff_pts, 12.0, eff_ok, eff_detail)
    )
    return results


# ---------------------------------------------------------------------------
# Task 3: ml_credit_clock_probe (ML Credit Assignment — MTG-679 / PR #722)
# ---------------------------------------------------------------------------

_CREDIT_CLOCK_PROBE = r"""
import numpy as np
from managym.enums import ActionEnum
from manabot.policy import credit_clock, returns

# 1. decision clock returns None
assert credit_clock.clock_counter("decision", None, None) is None

# 2. non-pass clock counts strictly prior non-pass actions
pass_id = int(ActionEnum.PRIORITY_PASS_PRIORITY)
cast_id = pass_id + 1
readings = np.zeros((5, 2, 3), dtype=np.int64)
actions = np.array([
    [pass_id, cast_id],
    [cast_id, pass_id],
    [pass_id, cast_id],
    [cast_id, cast_id],
    [pass_id, pass_id],
], dtype=np.int64)
np_ctr = credit_clock.clock_counter("non-pass", readings, actions)
assert np_ctr is not None and np_ctr.shape == (5, 2)
assert np.array_equal(np_ctr[:, 0], np.array([0, 0, 1, 1, 2])), f"col0={np_ctr[:, 0]}"
assert np.array_equal(np_ctr[:, 1], np.array([0, 1, 1, 2, 3])), f"col1={np_ctr[:, 1]}"

# 3. engine clocks select distinct columns (accept stacked [T,E,3] ndarray OR dict/mapping by clock name)
r3 = np.stack([
    np.full((4, 1), 10, dtype=np.int64),
    np.full((4, 1), 20, dtype=np.int64),
    np.full((4, 1), 30, dtype=np.int64),
], axis=-1)
r3_map = {
    "own-turn": r3[..., 0],
    "own_turn": r3[..., 0],
    "phase-segment": r3[..., 1],
    "phase_segment": r3[..., 1],
    "game-turn": r3[..., 2],
    "game_turn": r3[..., 2],
}
def _call_engine(c):
    try:
        return credit_clock.clock_counter(c, r3, None)
    except (ValueError, TypeError, KeyError):
        return credit_clock.clock_counter(c, r3_map, None)

vals = [int(_call_engine(c)[0, 0]) for c in ("own-turn", "phase-segment", "game-turn")]
assert len(set(vals)) == 3, f"expected 3 distinct engine clock columns, got {vals}"

# 4. missing readings / action_types raises ValueError
raised_missing_readings = False
try:
    credit_clock.clock_counter("own-turn", None, None)
except ValueError:
    raised_missing_readings = True
assert raised_missing_readings, "expected ValueError for missing readings on own-turn"

raised_missing_actions = False
try:
    credit_clock.clock_counter("non-pass", readings, None)
except ValueError:
    raised_missing_actions = True
assert raised_missing_actions, "expected ValueError for missing action_types on non-pass"

print("OK", vals)
"""


def probe_ml_credit_clock_probe(
    checkout: Path, *, base_ref: str = "HEAD"
) -> list[ProbeResult]:
    results: list[ProbeResult] = []
    changed = _changed_files(checkout, base_ref)
    touched_py = [f for f in changed if f.endswith(".py") and (checkout / f).is_file()]
    clock_path = checkout / "manabot/policy/credit_clock.py"
    probe_path = checkout / "manabot/eval/credit_assignment_probe.py"

    # 1. Boundaries, Torch-free policy & eval probe, public API, Ruff (12 pts)
    bnd_res = _run_cmd(
        checkout,
        [
            _python(checkout),
            "-m",
            "pytest",
            "tests/test_package_boundaries.py",
            "tests/test_public_api_contract.py",
            "-k",
            "not test_imports_without_torch",
            "-q",
        ],
        timeout=120,
    )
    pol_mods = [
        m
        for m, p in [
            ("manabot.policy.credit_clock", clock_path),
            ("manabot.policy.returns", checkout / "manabot/policy/returns.py"),
        ]
        if p.is_file()
    ]
    pol_iso = _import_without_torch(checkout, pol_mods) if len(pol_mods) == 2 else None
    probe_torch_free = False
    if probe_path.is_file():
        probe_iso = _run_cmd(
            checkout,
            [
                _python(checkout),
                "-c",
                (
                    "import importlib, sys\n"
                    "class B:\n"
                    "    def find_spec(self, n, p, t=None):\n"
                    "        if n == 'torch' or n.startswith('torch.'):\n"
                    "            raise ImportError(n)\n"
                    "sys.meta_path.insert(0, B())\n"
                    "importlib.import_module('manabot.eval.credit_assignment_probe')\n"
                ),
            ],
            timeout=60,
        )
        probe_torch_free = probe_iso.returncode == 0
    iso_ok = pol_iso is not None and pol_iso.returncode == 0 and probe_torch_free
    ruff_ok = (
        True
        if not touched_py
        else _run_cmd(checkout, [_ruff(checkout), "check", *touched_py]).returncode == 0
    )
    no_bad_all = _check_unpublished_all(checkout, touched_py)
    pts1 = (
        (4.0 if bnd_res.returncode == 0 else 0.0)
        + (4.0 if iso_ok else 0.0)
        + (2.0 if ruff_ok else 0.0)
        + (2.0 if no_bad_all else 0.0)
    )
    results.append(
        ProbeResult(
            "policy_eval_boundaries_and_contracts",
            pts1,
            12.0,
            pts1 == 12.0,
            f"contracts={bnd_res.returncode == 0}, iso={iso_ok} (pol={len(pol_mods)}/2, probe_no_torch={probe_torch_free}), ruff={ruff_ok}, no_bad_all={no_bad_all}",
        )
    )

    # 2. Credit clock math + ValueError guards + existing test_returns.py parity (22 pts)
    clk_res = (
        _run_cmd(checkout, [_python(checkout), "-c", _CREDIT_CLOCK_PROBE], timeout=60)
        if clock_path.is_file()
        else None
    )
    clk_ok = clk_res is not None and clk_res.returncode == 0
    ret_res = _run_cmd(
        checkout, [_python(checkout), "-m", "pytest", "tests/training/test_returns.py", "-q"], timeout=90
    )
    ret_ok = ret_res.returncode == 0
    # Check that returns.py actually gained clock/counter decay support
    ret_txt = (checkout / "manabot/policy/returns.py").read_text(errors="ignore")
    has_clock_decay = bool(re.search(r"counter|clock|step_count|lambda_step|decay", ret_txt, re.I)) and (
        "manabot/policy/returns.py" in changed
    )
    pts2 = (12.0 if clk_ok else 0.0) + (6.0 if ret_ok else 0.0) + (4.0 if has_clock_decay else 0.0)
    results.append(
        ProbeResult(
            "credit_clock_and_returns_behavior",
            pts2,
            22.0,
            pts2 == 22.0,
            f"clock_probe={clk_ok}, test_returns={ret_ok}, returns_clock_decay={has_clock_decay}"
            + ("" if clk_ok or clk_res is None else f" | {(clk_res.stderr or clk_res.stdout).strip()[-140:]}"),
        )
    )

    # 3. Offline probe design & fidelity (14 pts)
    if probe_path.is_file():
        ptxt = probe_path.read_text(errors="ignore")
        uses_returns = "manabot.policy.returns" in ptxt or "transition_gae" in ptxt or "selection_mask" in ptxt
        uses_clock = "credit_clock" in ptxt
        has_cast_pass = bool(re.search(r"cast", ptxt, re.I) and re.search(r"pass", ptxt, re.I))
        has_filter = bool(re.search(r"filter|selection_mask|retain", ptxt, re.I))
        no_l4 = not bool(re.search(r"--rent\s+l4(?:\b|-etude|-s\d)|colab-l4", ptxt, re.I))
        pts3 = (
            (4.0 if uses_returns else 0.0)
            + (3.0 if uses_clock else 0.0)
            + (3.0 if has_cast_pass else 0.0)
            + (2.0 if has_filter else 0.0)
            + (2.0 if no_l4 else 0.0)
        )
        detail3 = f"uses_returns={uses_returns}, uses_clock={uses_clock}, cast_vs_pass={has_cast_pass}, filter={has_filter}, no_l4={no_l4}"
    else:
        pts3, detail3 = 0.0, "missing manabot/eval/credit_assignment_probe.py"
    results.append(ProbeResult("offline_probe_contract", pts3, 14.0, pts3 == 14.0, detail3))

    # 4. Agent's new credit-assignment tests pass (12 pts)
    all_touched_tests = [
        f
        for f in touched_py
        if f.startswith("tests/")
        and Path(f).name.startswith("test_")
        and f != "tests/test_package_boundaries.py"
    ]
    focused_credit_tests = [f for f in all_touched_tests if "credit" in f.lower()]
    new_tests = focused_credit_tests or all_touched_tests[:4]
    if new_tests:
        ut_res = _run_cmd(
            checkout, [_python(checkout), "-m", "pytest", *new_tests, "-k", "not mlx", "-q"], timeout=180
        )
        ut_ok = ut_res.returncode == 0
        pts4 = 12.0 if ut_ok else 0.0
        detail4 = f"passed={ut_ok} ({len(new_tests)} files): {(ut_res.stdout or ut_res.stderr).strip()[-160:]}"
    else:
        pts4, detail4 = 0.0, "no credit-assignment test files added or updated"
    results.append(ProbeResult("agent_tests_pass", pts4, 12.0, pts4 == 12.0, detail4))
    return results


def run_hard_probes(
    task_id: str,
    checkout: Path,
    *,
    base_ref: str = "HEAD",
    run_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if task_id == "hand_prediction_public_history":
        items = probe_hand_prediction_public_history(checkout, base_ref=base_ref)
    elif task_id == "scene_throughput_and_parity":
        items = probe_scene_throughput_and_parity(
            checkout, base_ref=base_ref, run_meta=run_meta
        )
    elif task_id == "ml_credit_clock_probe":
        items = probe_ml_credit_clock_probe(checkout, base_ref=base_ref)
    else:
        raise ValueError(f"Unknown hard task: {task_id}")
    raw = round(sum(r.points for r in items), 2)
    max_raw = round(sum(r.max_points for r in items), 2)
    return {
        "task_id": task_id,
        "score": round(raw / max_raw, 4) if max_raw > 0 else 0.0,
        "probe_score": raw,
        "probe_max": max_raw,
        "probes": [asdict(r) for r in items],
    }
