# Hard-Task Benchmark: Shrunk `implement` Skills vs Simplified Graph (`[0, 1]` Scale)

**Status:** Complete (18 isolated runs on `claude -p --model sonnet`, separate blinded `codex exec` architectural judge, `0` external leaks).  
**Headline result:** **`ThinSkill` won overall (`0.865` median / `0.857` mean)** over `Current` (`0.828`) and `SimpleGraph` (`0.805`), cutting timeouts from `5/6 → 2/6`, LOC by `-15%`, and Scene wall time nearly `2×`. Simultaneously, **`SimpleGraph` earned the highest blinded architectural judge median (`0.825` vs `0.812` vs `0.800`) and won `ml_credit_clock_probe` (`0.805`)**—matching our retroactive commit analysis of 6 flagship PRs showing that fresh-context `concept-review` genuinely raises architectural quality when it doesn't starve the build pass or incur 62–69% `scratch`-only ceremony.

## Benchmark Design & Grader Audit

Three pure-Python hard tasks anchored to real open Manabot PRs (zero Rust recompile contention; `UV_NO_SYNC=1`, `OMP_NUM_THREADS=1`), all normalized to **`[0, 1]`** (`0.60 × probe + 0.40 × judge`):

| Task | Real Open PR | Base Audit | Gold Audit | Separation |
| --- | --- | ---: | ---: | ---: |
| **`hand_prediction_public_history`** | PR #710 (`MTG-659`) | `0.433` | `0.950` | **`+0.517` PASS** |
| **`scene_throughput_and_parity`** | PR #743 (`MTG-697`) | `0.167` | `1.000` | **`+0.833` PASS** |
| **`ml_credit_clock_probe`** | PR #722 (`MTG-679`) | `0.233` | `1.000` | **`+0.767` PASS** |

- `scene_throughput_and_parity` includes aggressive **forward + backward gradient parity**, 16-scene chunk throughput, and a **time + token/cost efficiency gate** (`0.20` of probe weight, strictly gated on passing parity + Etude contracts).
- **Benchmark health (18 Sonnet runs):** `min=0.743`, `max=0.937`, `stdev=0.061`, `total_leaks=0` — cleanly non-saturated with strong arm differentiation.

## Scorecard (`[0, 1]` Scale, 3 Tasks × 2 Replicates = 6 Runs per Arm)

### Pooled Summary

| Arm | Pooled Mean | Pooled Median | Median Probe | Median Judge (`codex exec`) | Mean Cost | Median Wall | Timeouts | Mean +LOC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ThinSkill`** (12-line core + 6-line domain + `use_when` index) | **0.857** | **0.865** | **0.903** | 0.800 | **$1.065** | **579.5s** | **2/6** | **725.3** |
| **`Current`** (108-line builtin + `.lf/skills/implement.md` + domain skill) | 0.828 | 0.828 | 0.814 | 0.812 | $1.099 | 720.1s | 5/6 | 852.3 |
| **`SimpleGraph`** (2-step: 480s `ThinSkill` → 240s `Concept-Audit & Fix`) | 0.812 | 0.805 | 0.800 | **0.825** | $1.306 | 572.9s | 3/6 | 777.8 |

### Per-Task Breakdown

| Task | `Current` | `ThinSkill` | `SimpleGraph` |
| --- | --- | --- | --- |
| **`hand_prediction_public_history`** | **0.870** `[0.920, 0.820]` · `720s` · `$1.08` | 0.865 `[0.830, 0.900]` · `720s` · `$1.07` | 0.815 `[0.870, 0.760]` · `659s` · `$1.50` |
| **`scene_throughput_and_parity`** | 0.849 `[0.860, 0.837]` · `674s` · `$1.26` | **0.920** `[0.904, 0.936]` · **`366s`** · **`$1.11`** | 0.817 `[0.891, 0.743]` · `517s` · `$1.46` |
| **`ml_credit_clock_probe`** | 0.765 `[0.760, 0.770]` · `720s` · `$0.96` | 0.785 `[0.780, 0.790]` · `580s` · `$1.02` | **0.805** `[0.800, 0.810]` · `634s` · `$0.97` |

## Retroactive Analysis of 6 Real Flagship Hard PRs

Commit-by-commit code-LOC analysis of PRs `#744` (`TargetSpec`), `#710` (`Hand Pred`), `#722` (`Credit Clocks`), `#743` (`Scene L4`), `#736` (`Shared Eval`), and `#712` (`Arena Watch`) showed two complementary truths:
1. **`concept-review` and `compress` drove real breakthroughs:** Post-review passes caught major conceptual and scientific bugs (advantage scale measured off training distribution in `#722`, split public stream in `#710`, `is_battlefield_only` leakage in `#744`, guard-vs-classifier split in `#746`, missing empty zones & opponent hands in `#712`), and `lf compress` delivered net `-86` to `-251` LOC simplifications per PR.
2. **62–69% of non-merge commits were `scratch`-only (`+0 / -0` code LOC) handoff ceremony** (`21/34` on `#744`, `70/101` on `#710`, `55/81` on `#722`, `202/328` on `#743`, `73/131` on `#736`, `16/24` on `#712`)—repeating `tour.yaml` refreshes, standalone `realign` copy turns, and `targets met` confirmation turns, plus `15–37` inner-loop `cmd: sync` merge commits per PR.

## Actionable Next Experiments on This Benchmark
1. **Drop Manabot's `.lf/skills/implement.md` `verify_plan.py` override** and test Loopflow PR #2094's new 35-line `implement.md` + Manabot's crisp domain invariants vs our 12-line `ThinSkill`.
2. **Test a non-starved, ceremony-free graph:** Uninterrupted `ThinSkill` build pass → Loopflow's new 26-line `concept-review` (returning `advance` directly when clean, or concrete targets into one fix pass without standalone `realign` or mid-branch `tour.yaml` churn) → `compress`.
3. **Grader refinement for v2:** Allow `clock_counter` in `ml_credit_clock_probe` to accept either stacked `np.ndarray[..., 3]` or `Mapping[str, np.ndarray]` (all 6 Sonnet runs chose `Mapping` while Gold used stacked `ndarray`, uniformly deducting 12/60 pts with zero arm bias).
