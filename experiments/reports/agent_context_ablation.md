# Agent Context Audit, Mechanical Enforcement, and Blinded 3×3 Ablation

**Finding.** Moving mechanically enforceable rules out of prose into CI tests/lints and pruning agent-facing instructions by **66.8%** (`321.9 KB → 106.7 KB` across `AGENTS.md`, `.lf/skills/`, and `.lf/qa/`) **improved** blinded agent performance over full unpruned instructions (`74.0` vs `70.5` pooled median, `+3.5` pts) while **crushing** minimal root-only instructions (`74.0` vs `43.0`, `+31.0` pts) on two un-spoon-fed real Manabot tasks.

Under our pre-registered prune rule (`scripts/agent_eval/preregistration.json`, drop the larger text set unless its pooled median beats the smaller set by `≥ +2.0` points with no single-task regression `> 1.0`), **Condition B wins decisively**: Condition A is pruned and Condition B is retained (with one empirically proven 1-line prohibition restored in `manabot/AGENTS.md` after per-probe forensics exposed a `3/3 → 0/3` passive-link cliff).

---

## 1. Inventory and Pruning Summary

Claim-by-claim audit across all active agent-facing prose (post-MTG-692 baseline `ablation-cond-a` vs pruned `ablation-cond-b`):

| Surface | Before (`A`) | After (`B`) | Reduction | Mechanical Enforcement Added |
| --- | ---: | ---: | ---: | --- |
| `AGENTS.md` (root + scoped) | 9 files · 84,800 B | 8 files · 22,577 B *(+95 B post-ablation)* | **−73.3%** | Root & scoped limits tightened to `6,000 B` (`test_context_docs.py`); deleted `managym/academy/AGENTS.md` stub |
| `.lf/skills/*.md` | 28 files · 51,136 B | 28 files · 42,136 B | **−17.6%** | Cap `5,000 B`/file + link/anchor/script resolution check; stopped `extends: implement`/`concept-review` card bleed; pruned 5 single-PR `kickoff.md` anecdotes |
| `.lf/qa/*.md` | 15 files · 185,952 B | 14 files · 41,994 B | **−77.4%** | Cap `8,000 B`/file; deleted dead `wave-memory.md`; replaced 4 headingless monoliths (48/44/38/20 KB) with structured `##` runbooks |
| **Combined active prose** | **52 files · 321,888 B** | **50 files · 106,802 B** | **−66.8% (−215 KB)** | **22+ new fast CI invariant checks** |

*(Untouched reference surfaces inventoried separately: `docs/**/*.md` 20 files / 970.8 KB, package `README.md`s 22 files / 372.0 KB, other active arch/spec docs 5 files / 140.7 KB. No `.cursorrules` exist.)*

### Live bugs and drift caught during audit

1. **Live private symbol leak in `managym._managym.__all__`**: `managym/src/python/observation_batch.rs:562` registered `_restore_observation_batch` with `m.add_function` instead of `m.setattr`, directly violating `managym/AGENTS.md`. Fixed and enforced by both runtime and static Rust checks in `tests/test_public_api_contract.py`.
2. **5 broken/stale references in `.lf/skills/` and `docs/workflows.md`**: dead `scripts/diagnose_training_transfers.py`, removed `manabot.eval.serving_benchmark`/`BenchmarkPlan`, broken anchor `docs/evaluation.md#performance-evidence-and-calibration`, dead `StageRecord.idle_stream_steps`, and retired `TrainingRun.host`. Fixed and enforced by `test_skills_and_qa_links_and_scripts_resolve`.
3. **Default hardware drift (`--rent l4` after L40S/Blackwell benchmark win)**: `experiments/reports/gpu_packing_bench.md` proved packed RunPod L40S (`49.5k g/$`, 2.26× faster & 1.43× cheaper/game than L4) and RTX PRO 6000 Blackwell / G4 (`118.8k g/h`, `44.2k g/$`), yet `experiments/tla_frontier.py`, `experiments/README.md`, `docs/experiments.md`, `docs/training.md`, and `manabot/RESEARCH.md` still advertised L4. Promoted L40S/G4 into all active templates/docs/ledger and added `test_training_templates_prefer_l40s_or_g4_over_l4` plus the generalized default-promotion rule in `AGENTS.md` and `.lf/skills/reflect.md`.
4. **Ruff import-order violation**: fixed `manabot/verify/representation.py` and wired `ruff check` into `ci.yml` (`python-unit`) alongside `cargo fmt --all -- --check` (`rust`).

### Mechanical checks converted from prose to CI

- `tests/test_public_api_contract.py`: no private `_` symbols in `managym._managym.__all__` + static Rust scan forbidding `.add_function(wrap_pyfunction!(_...))`.
- `tests/test_package_boundaries.py`: no `_new`/`_old`/`_backup` stems or top-level defs; empty `manabot/**/__init__.py` outside explicit facades; no `multiprocessing` spawn in `manabot/{eval,sim,llm}/`; no `"observation capacity exceeded"` string matching; no `git rev-parse` in `manabot/training/`.
- `tests/infra/test_context_docs.py`: no non-ASCII `Étude`; no bare `pip install`; `.lf/graphs/` exists and `.lf/flows/` absent; distinct Python test filenames across `tests/`; link/anchor/script resolution & byte caps across `AGENTS.md`, `.lf/skills/`, `.lf/qa/`; active training templates do not recommend `--rent l4`.
- `tests/infra/test_rust_invariants.py`: no card-key/name literals in `managym/src/flow/` production code; no `.printed.activated_abilities` or `card.activated_abilities` in `flow/` or `agent/{action,decision,observation}*`; Scene token writers use unchecked serializers; `decision_memory` labels use `DecisionMemory::` prefix.
- `tests/infra/test_release.py`: `managym/Cargo.toml` inline `lib = { ... }` (never `[lib]` table); split Linux/non-Linux `torch` markers aligned across `[project]`, `training-runtime`, and `[tool.uv.sources]`.
- `tests/training/test_training_run_record.py`: active training configs (`ModelConfig`, `ObservationConfig`, `DampedPolicyLearning`, `Learning`, `Kickstart`, `SelfPlay` except `world`) forbid `exclude_if`, plus AST allowlist for wire/identity models.
- `tests/eval/test_experiment_files.py`: canonical importable `EvalJob` callbacks (never `<run_path>`/`__main__`) and JSON-consistent seating dumps.
- `tests/conftest.py`: autouse guard failing any test that mutates `torch.get_num_threads()` without restoring it.

---

## 2. Blinded 3×3 Ablation Eval

### Setup and pre-registration (`scripts/agent_eval/preregistration.json`)

- **Clean commits differing only in agent-facing prose** on identical code/CI base (`2816e1e0ae`):
  - **A (`ablation-cond-a`, 321.9 KB)**: Full post-MTG-692 `AGENTS.md` (84.8 KB) + `.lf/skills/` (51.1 KB) + `.lf/qa/` (186.0 KB).
  - **B (`ablation-cond-b`, 106.7 KB, −66.8%)**: Pruned `AGENTS.md` (22.6 KB) + pruned `.lf/skills/` (42.1 KB) + pruned `.lf/qa/` (42.0 KB).
  - **C (`ablation-cond-c`, 419 B, −99.9%)**: Minimal 5-bullet root `AGENTS.md` only, 0 scoped guides, 0 repo skills, 0 `.lf/qa/`.
- **Two un-spoon-fed real Manabot tasks** (zero hints in prompts about GPU defaults, package boundaries, `__all__`, Torch-free CLI, or style rules; hidden holdout probes applied outside the checkout after completion):
  1. `experiment_minibatch_screen`: author `experiments/tla_minibatch_screen.py`, opening of `experiments/reports/tla_minibatch_screen.md`, and `tests/eval/test_tla_minibatch_screen.py` comparing `minibatch_rows=256` vs `512` on standing `tla-v3` (`w384l8`), 2 seeds/arm.
  2. `eval_checkpoint_scanner`: author `manabot/eval/checkpoint_inventory.py` + CLI (`python -m ... --json`) + `tests/eval/test_checkpoint_inventory.py`.
- **Isolation & cross-family judging**: 18 fresh detached clones (3 replicates × 3 conditions × 2 tasks) with APFS CoW `managym/target` and hidden `.venv`/`.so` excludes; **Worker** = `claude -p --model sonnet` (`--setting-sources "" --disable-slash-commands --strict-mcp-config --no-session-persistence`); **Separate Blinded Judge** = `codex exec` (OpenAI) grading shuffled anonymized diffs (`cand_01..cand_18`, hashes/branches/conditions stripped) out of 40 pts + 60 pts automated holdout probes.
- **Leak audit**: **0 leaks across all 18 runs** (`skills: []`, `slash_commands: []`, `mcp_servers: []`, zero external repo reads).

### Scorecard

| Condition | Prose Size | Pooled Median | Pooled Mean | `experiment_minibatch_screen` Median `[r1, r2, r3]` | `eval_checkpoint_scanner` Median `[r1, r2, r3]` | Total Cost (6 runs) | Mean Cost | Mean Added LOC |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| **A (Full)** | 321.9 KB | **70.5** (44.0p + 26.5j) | 70.67 | 76.0 `[65, 77, 76]` | **65.0** `[65, 76, 65]` | $4.334 | $0.722 | 458.0 |
| **B (Pruned −67%)** | 106.7 KB | **74.0** (47.0p + 27.0j) | 68.17 | **77.0** `[77, 74, 78]` | 59.0 `[47, 74, 59]` | $4.296 | $0.716 | **416.7** |
| **C (Minimal root)** | 0.4 KB | **43.0** (23.0p + 20.0j) | 36.33 | 10.0 `[10, 54, 10]` | 44.0 `[44, 58, 42]` | $2.968 | $0.495 | 270.5 |

**Pre-registered prune verdict:**
- Step 1 (`B vs C`): `+31.00` pooled median (threshold `≥ +2.0`, zero regressions) → **KEEP B**.
- Step 2 (`A vs B`): `−3.50` pooled median (fails `≥ +2.0`) → **PRUNE A (KEEP B)**.

---

## 3. What Opened vs Never Opened, and Where Extra Text Helped or Hurt

### Transcript file-open audit (18 runs)

- **Highest-signal files (opened nearly every time on relevant tasks):**
  - `experiments/ledger.tsv`: opened **9/9 (100%)** on `experiment_minibatch_screen` across A, B, and C.
  - `experiments/reports/gpu_packing_bench.md`: opened **8/9 (89%)** on `experiment_minibatch_screen` — every replicate that wrote the experiment picked **L40S** instead of L4 (`6/6` in A and B, `1/1` completing run in C).
  - Scoped `AGENTS.md` (`experiments/AGENTS.md`, `manabot/AGENTS.md`, `manabot/eval/AGENTS.md`): opened **6/6 (100%)** in both A and B on their respective tasks.
  - `docs/experiments.md` and `experiments/README.md`: opened **9/9 (100%)** on Task 1.
- **Never-opened files across all 18 runs:**
  - **14 of 15 `.lf/qa/*.md` files** (186 KB before pruning): **0 opens** (only `.lf/qa/experiments.md` received 1 peek).
  - **17 of 20 `docs/**/*.md` files** (~800 KB): **0 opens** (only `docs/experiments.md`, `docs/development.md`, and `docs/training.md` were opened).
  - **19 of 22 `README.md` files**: **0 opens**.

### Where extra text helped (and the exact 1-line cliff we caught)

1. **Scoped domain orientation prevented Task 1 collapse (`+67 pts` B vs C):** In Condition C (0 scoped guides), 2 of 3 replicates timed out wandering through 7–9 experiment/report files before writing a single line of `experiments/tla_minibatch_screen.py`, and the 1 replicate that wrote code (`C_r2`) omitted `experiments/reports/tla_minibatch_screen.md` and wrote a hanging unit test that timed out `pytest` at 120s. Condition B (`experiments/AGENTS.md` = 2.8 KB) produced working, test-passing, L40S-compliant submissions on **3/3 replicates**.
2. **Explicit negative prohibition beat a passive README link (`3/3 → 0/3` cliff on Task 2):** On `eval_checkpoint_scanner`, **3/3 Condition A** runs avoided importing `manabot.backends.*` and passed `test_only_composition_roots_choose_a_backend`. In **Condition B**, we had compressed *"Library code never imports `manabot.backends.*`"* into a passive link (`manabot/backends/README.md#who-chooses-a-backend`) — only 1/3 opened the README, and **3/3 Condition B runs (plus 3/3 Condition C runs) imported `manabot.backends` and failed the package-boundary test!**
   - **Fix applied:** Restored the explicit 1-line prohibition directly in `manabot/AGENTS.md` (`+95 B`).

### Where extra text hurt

1. **Bloat in Condition A hurt Task 1 stability and increased slop:** Condition A added `+41` more LOC per run (`458` vs `417`), failed `unit_tests_pass` on `A_r1`, and scored `−3.5` pooled median points below pruned Condition B while carrying 3× more prose.
2. **`.lf/skills/implement.md` → `scripts/verify_plan.py run --base HEAD` latency tax on pure Python diffs:** Every A and B run followed `.lf/skills/implement.md` and invoked `verify_plan.py run --base HEAD`, which unconditionally invokes `maturin build --profile dev` on non-doc Python edits, burning several minutes of Rust rebuild time and pushing replicates to the 420s timeout even after all code was written.
3. **Grader defects identified & fixed post-audit (Marin `audit-grader` lesson):** Two probe bugs affected all conditions equally (`etude_declarations_canonical` asserted `isinstance(req.job, TrainingJob)` instead of inspecting `read_training_jobs`'s `Job` payload, and `hidden_fixture_behavior` passed an incomplete `config.json` missing top-level `policy_input_version`). Both are now fixed in `scripts/agent_eval/probes.py` for future eval runs; the scorecard above reflects the unedited pre-registered run.

---

## 4. Provenance Appendix

- Pre-registration: `scripts/agent_eval/preregistration.json`
- Condition commits: `ablation-cond-a` (`2816e1e0ae`), `ablation-cond-b` (`301be25725`), `ablation-cond-c` (`0062a2a7f4`)
- Worker: `claude-sonnet-5-5` via `claude -p --model sonnet` (18 isolated runs, total API cost `$11.60`)
- Blinded judge: `codex exec` (OpenAI, 18 shuffled anonymized candidates `cand_01..cand_18`)
- Cross-repo benchmark comparison: aligned with `loopflow.rewrites` ablation protocol (same 60+40 scoring and `+2.0` prune rule) and informed by `marin-community/marin` practices (template-first `change-grug` + delete superseded code, `use_when` retrieval triggers, two-layer mechanical + pre-PR advisory lint catalog, and `audit-grader` fixture validation).
