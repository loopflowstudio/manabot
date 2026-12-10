# Marin Patterns Context-Engineering Ablation (`Bplus` vs `M1` vs `M2`)

**Status:** Complete (pre-registered blinded 3×3 ablation, 18 isolated runs).  
**Pre-registered verdict:** **`KEEP Bplus`** as the full-bundle default (M1 regressed Task 1 median due to `uv` sync timeout variance; M2 failed to improve scores over either arm and is **rejected**).  
**Component verdict:** **Adopt `audit-grader`** (caught 2 real grader bugs and 1 real backend-boundary gap), **reject M2** (Layer-2 Haiku advisory pre-PR lint + repair turn: `0.0` probe gain, missed both real boundary bugs), and **re-test M1 cleanly on Task 1** (M1 crushed `Bplus` on Task 2: `+9.0` pts, `3.0x` faster, `0/3` timeouts, `100%` `repo_index.py` adoption).

## Setup & Pre-Registration

Locked before execution in `scripts/agent_eval/marin_preregistration.json` (git tags on `jack-heart/marin-patterns-eval`, stacked on PR #749):

| Arm | Git Tag | What Changed |
| --- | --- | --- |
| **`Bplus`** (control) | `marin-cond-bplus` (`f3d7f5756`) | PR #749 pruned guides (with restored 1-line backend prohibition) + appended `.lf/skills/implement.md` (+ `experiment-design.md` on Task 1) |
| **`M1`** | `marin-cond-m1` (`95ac921da`) | Marin **Template-First** (`experiments/tla_trial_template.py` canonical `tla-v3` + L40S/G4 starter) + **Echo `use_when` index** (`docs/knowledge_index.yaml` + `scripts/repo_index.py`) + **Skill scoping** (dropped generic `.lf/skills/implement.md`; kept `experiment-design.md` on Task 1 only) |
| **`M2`** | `marin-cond-m2` (`cefcd5bff`) | `M1` + Marin **Layer-2 advisory pre-PR lint** (`scripts/agent_lint.py --review --model haiku` against `scripts/lint/catalog.yaml`) + 1 bounded repair turn when high-confidence (`>= 0.75`) findings exist |

- **Worker:** `claude -p --model sonnet`, clean isolated checkout per replicate (`--setting-sources "" --disable-slash-commands --strict-mcp-config --no-session-persistence`, APFS CoW warm `managym/target`, 0 external leaks).
- **Advisory reviewer (M2 only):** `claude -p --model haiku` against 3-lane `scripts/lint/catalog.yaml`.
- **Blinded judge:** Separate provider/model family (`codex exec`, OpenAI) grading 18 shuffled, anonymized diffs (`cand_01..cand_18`, seed `20261205`) + automated probe JSON.
- **Pre-registered adoption rule:** Adopt `M1` over `Bplus` if pooled median beats `Bplus` by `>= +2.0` pts OR stays within `1.0` pt while cutting median wall-clock time or mean cost by `>= 20%` (with no single-task regression `> 1.0` pt). Adopt `M2` only if it beats the winner by `>= +3.0` pts without regressing either task `> 1.0` pt.

## Scorecard

### Pooled Summary (6 runs per arm)

| Arm | Pooled Median | Pooled Mean | Median Probe (/60) | Median Judge (/40) | Mean Cost | Median Wall | Timeouts | Mean +LOC | `repo_index.py` Used |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Bplus`** | **76.5** | 63.5 | 47.5 | 29.0 | $0.778 | 480.0s | 6/6 | 343.3 | 0/6 |
| **`M1`** | 74.5 (`-2.0`) | 56.2 | 46.5 | 28.0 | **$0.569 (`-26.9%`)** | **393.3s (`-18.1%`)** | **3/6** | **262.7** | **4/6** |
| **`M2`** | 75.5 (`-1.0`) | **66.5** | 47.5 | 28.0 | $0.651 (`-16.3%`) | 484.7s (`+1.0%`) | 3/6 | 360.0 | 4/6 |

### Per-Task Breakdown (3 replicates per arm × task)

| Task | Arm | Replicate Totals (/100) | Median Total | Median Probe | Median Judge | Median Wall | Timeouts | Mean Cost |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`eval_checkpoint_scanner`** | `Bplus` | `53, 74, 84` | 74.0 | 47.0 | 27.0 | 480.0s | 3/3 | $0.625 |
| **`eval_checkpoint_scanner`** | **`M1`** | **`82, 83, 85`** | **83.0 (`+9.0`)** | **53.0** | **30.0** | **160.2s (`3.0x` faster)** | **0/3** | **$0.579** |
| **`eval_checkpoint_scanner`** | `M2` | `72, 84, 72` | 72.0 (`-2.0`) | 47.0 | 25.0 | 505.9s | 1/3 | $0.610 |
| **`experiment_minibatch_screen`** | `Bplus` | `79, 10, 81` | **79.0** | **48.0** | **31.0** | 480.0s | 3/3 | $0.931 |
| **`experiment_minibatch_screen`** | `M1` | `67, 10, 10` | 10.0 (`-69.0`) | 10.0 | 0.0 | 480.0s | 3/3 | **$0.558** |
| **`experiment_minibatch_screen`** | `M2` | `82, 79, 10` | **79.0** (`0.0`) | **48.0** | **31.0** | 480.7s | 2/3 | $0.691 |

## Forensic Findings by Marin Pattern

### 1. Skill Scoping (dropping generic `implement.md`) + Echo `use_when` Index (`docs/knowledge_index.yaml`, `scripts/repo_index.py`) — **Strong win on Task 2**
- On `eval_checkpoint_scanner`, `M1` beat `Bplus` by **`+9.0` median points** (`83.0` vs `74.0`), cut median wall-clock time by **`3.0x`** (`160.2s` vs `480.0s`), eliminated timeouts (`0/3` vs `3/3`), and collapsed run-to-run variance (`[82, 83, 85]` vs `[53, 74, 84]`).
- Agents **voluntarily adopted `repo_index.py` / `docs/knowledge_index.yaml` on 6/6 (100%) of Task 2 M1+M2 runs** and 3/6 (50%) of Task 1 M1+M2 runs from a single line in root `AGENTS.md`.
- Every `Bplus` Task 2 run timed out because `.lf/skills/implement.md` nudged the agent into full-repo verification sweeps.

### 2. Why Task 1 (`experiment_minibatch_screen`) Confounded `M1`
- Four of the nine Task 1 replicates timed out with an empty diff (`loc=0`, score `10.0`): `Bplus_r2`, `M1_r2`, `M1_r3`, `M2_r3`.
- Transcript inspection shows the cause was **not** missing context (`tla_trial_template.py` was read in 9/9 Task 1 runs): `M1_r2` (`104` bare `uv run` calls, `0` `--no-sync`), `M1_r3` (`112` bare `uv run`), and `M2_r3` (`84` bare `uv run`, explicitly observed spawning `maturin`/`cargo`) triggered slow `uv` workspace syncs/rebuilds in the staged checkout while inspecting `etude --help` / `etude check`. `Bplus_r2` actually wrote its files, ran `git stash -u -q` to run a baseline test, and timed out in `etude smoke` before popping the stash.
- Because `M2` emitted `0` advisory findings on Task 1, `M1` and `M2` had identical execution conditions on Task 1. Pooling all 6 `M1`-context Task 1 runs gives `[82, 79, 67, 10, 10, 10]` (including `M2_r2`, the only Task 1 run across all 9 replicates to finish without timing out, in `228.7s` at `79.0`).

### 3. Layer-2 Advisory Pre-PR Lint (`M2`: `scripts/agent_lint.py --review --model haiku`) — **Rejected**
- Cheap per call (`$0.0028–$0.0056`), but **zero net quality gain**:
  - Emitted only **2 findings across 6 runs** (`M2_r1` and `M2_r2` on Task 2, both `mb-test-misses-real-boundary`, confidence `0.80`).
  - **Pre-repair vs post-repair probe delta was `0.0` on both**: `M2_r1` stayed `47.0 → 47.0` (`+54s`), and `M2_r2` stayed `53.0 → 53.0` while its repair turn timed out at `240s` (pushing total wall time to `521.5s`).
  - **Missed both real boundary bugs** (`M2_r1:258` and `M2_r3:282` both put `from manabot.backends import resolve` inside `main()`, which broke `cli_help` under the import-blocker probe, yet Haiku emitted 0 `mb-backend-import-in-library` findings).
- **Conclusion:** Put invariants in deterministic Layer-1 tests/lints (`pytest`, `ruff`, import-blocker checks), not a Haiku advisory review + auto-repair loop.

### 4. `audit-grader` Pattern (Auditing Probes Against Real Runs) — **Clear win**
Inspecting the 18 runs exposed two uniform grader defects in `scripts/agent_eval/probes.py` (which capped all arms equally and did not bias arm comparisons, but must be fixed before future ablations) plus one real repo test gap:
1. `etude_declarations_canonical` called `vars(j.config)` on a slotted dataclass (`TypeError: vars() argument must have __dict__ attribute`), causing `0/5` valid Task 1 implementations to earn those 12 points (`dataclasses.asdict` fixes it).
2. `hidden_fixture_behavior` built a synthetic `.safetensors` header with `"model"` instead of `"agent_hypers"`, causing `0/9` valid Task 2 implementations to pass `valid_v11` (`KeyError: 'agent_hypers'`). Fixtures must be generated through `manabot.policy.checkpoint` or verified against a passing reference implementation.
3. `tests/test_package_boundaries.py::test_only_composition_roots_choose_a_backend` passed on `M2_r1` and `M2_r3` despite `from manabot.backends import resolve` inside `main()` in `manabot/eval/checkpoint_inventory.py`.
