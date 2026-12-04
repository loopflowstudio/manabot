# Categorical WDL vs. scalar value head on 50/50 TLA+FDN

## Question

**Finding design.** Does a categorical win/draw/loss (WDL) critic improve play and value calibration over the scalar critic at value λ = 0.80 on the 50/50 TLA+FDN recipe? Train both heads from scratch on independent seeds 66901 and 66902, pairing arms within seed. Compare their raw policies at update 400 on the same 32 held-out trophy deals per set, crossing seats and decks four ways. Use update 200 as the end-of-kickstart diagnostic. Complete-game batches can produce different numbers of learner decisions at the same update, making exposure the strongest confound. Record those counts and training seconds at both milestones. Promote WDL only if its head-to-head and calibration gains repeat on both seeds at comparable exposure and its measured decision throughput holds up. Otherwise retain scalar. Colab training and retries share a hard **$6.00** cap. All scoring runs on owned `mini-r2` at $0 rental cost.

**Prediction.** At update 400 I expect WDL to score 52% head-to-head averaged equally over sets and seeds, with an absolute Brier improvement under 0.005. A score at or below 50% refutes the predicted playing advantage. This small predicted effect may leave the choice unresolved.

## Method

Both arms are declared in [`experiments/tla_fdn_value_head.py`](../tla_fdn_value_head.py) and share the standing `tla-v3` `w384l8` model (`QK-RMSNorm`, logit z-loss `0.0001`, value λ = `0.80`, policy λ = `0.50`, unselected-row teacher skip, and identical filtered actor/critic rows). The only architectural and loss difference between arms is the critic head: the incumbent scalar head versus a three-class categorical win/draw/loss (WDL) head.

| Training arm | Value head | Set mix per seat | Policy kickstart (u1 → u200) | Paired seeds | Planned updates |
| --- | --- | --- | --- | --- | ---: |
| Scalar (incumbent) | Scalar `V` | 50% Foundations / 50% TLA | Joint `fdn-tla` u800 (`0.2 → 0.0`, policy only) | 66901, 66902 | 400 |
| Categorical WDL (candidate) | 3-class WDL | 50% Foundations / 50% TLA | Joint `fdn-tla` u800 (`0.2 → 0.0`, policy only) | 66901, 66902 | 400 |

Each seat independently draws Foundations (FDN) or Avatar (TLA) with equal probability, then draws a uniform playable closed-decklist trophy pool from that set; in expectation, half of training games are cross-set and one quarter each are same-set Foundations or TLA. Both arms train from scratch on the same 2,000-update learning-rate schedule, stopping at update 400 with raw checkpoints saved every 100 updates.

**Separating learned skill, deck strength, rules, exposure, and search:**

- **Policy-only evaluation:** Every strength and calibration game plays raw sampled checkpoints with no search (policy-only compute), on owned `mini-r2` at `$0.00` rental cost.
- **Deck strength and play/draw:** Each held-out set uses 32 paired trophy deals crossed four ways across decks and seats (`128` games per matchup, set, seed, and milestone), cancelling deck strength and play/draw advantage within whole deals. At updates 200 and 400, five pairings per set and seed—WDL vs. scalar head-to-head, plus each arm against the `native-v4` heuristic and against the joint teacher—schedule `5,120` held-out strength games (`2,560` Foundations and `2,560` TLA).
- **Rules and exposure:** Both arms run on the same frozen commit, engine build, and observation schema. Because complete-game batches can yield different learner-decision counts at the same update, exposure is checked directly per seed (requiring learner decisions within 5% at update 400) alongside active training time and learner decisions per second on matched hardware and concurrent load.
- **Calibration diagnostic:** A separate policy-only diagnostic plays each update-200 and update-400 checkpoint against `native-v4` on the same 32 crossed deals per set (`2,048` scheduled games total across 8 checkpoints × 2 sets × 128 games). At each acting decision, it compares the expected game score—scalar `(1 + V)/2` clipped to `[0, 1]`, or WDL `P(win) + P(draw)/2`—against the realized game score (`1` win, `½` draw, `0` loss), reporting Brier score and 20-bin equal-width ECE separately for Foundations and TLA on each policy's own play.
- **Replication, uncertainty, and missing games:** Independent training seeds (`66901` and `66902`) are the unit of replication. Within each seed, whole-deal paired bootstrap resampling (carrying all four legs, decision rows, and both arms together) produces 95% intervals averaged equally over Foundations and TLA. Missing games stay in the denominator as missing—never zero, never dropped.

## Results

### 1. Does categorical WDL beat scalar on held-out Foundations and TLA play?

**No playing-strength difference was observed because no training run acquired a GPU and no evaluation game was played.** Across both planned seeds, both held-out sets, and both milestones, all `5,120` scheduled strength games remain missing (`0` completed, `5,120` missing out of `5,120`). Neither the predicted 52% head-to-head score at update 400 nor its refutation (≤50%) could be tested.

| Planned benchmark slice (32 crossed deals × 5 pairings each) | Completed / scheduled games | Missing games | WDL vs. scalar H2H | WDL vs. heuristic | Scalar vs. heuristic |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 66901, Foundations (u200 & u400) | `0 / 1,280` | `1,280` | — (missing) | — (missing) | — (missing) |
| Seed 66901, TLA (u200 & u400) | `0 / 1,280` | `1,280` | — (missing) | — (missing) | — (missing) |
| Seed 66902, Foundations (u200 & u400) | `0 / 1,280` | `1,280` | — (missing) | — (missing) | — (missing) |
| Seed 66902, TLA (u200 & u400) | `0 / 1,280` | `1,280` | — (missing) | — (missing) | — (missing) |
| **All planned strength evaluations** | **`0 / 5,120`** | **`5,120`** | **— (missing)** | **— (missing)** | **— (missing)** |

### 2. Does categorical WDL improve critic calibration (Brier score and ECE)?

**No calibration difference was observed because no checkpoints were produced and no calibration games ran.** All `2,048` scheduled calibration games against `native-v4` across both arms, seeds, sets, and milestones remain missing (`0` completed, `2,048` missing out of `2,048`).

| Planned calibration slice (32 crossed deals vs. `native-v4` per arm) | Completed / scheduled games | Missing games | Brier (WDL vs. scalar) | 20-bin ECE (WDL vs. scalar) |
| --- | ---: | ---: | ---: | ---: |
| Seed 66901, Foundations & TLA (u200 & u400) | `0 / 1,024` | `1,024` | — (missing) | — (missing) |
| Seed 66902, Foundations & TLA (u200 & u400) | `0 / 1,024` | `1,024` | — (missing) | — (missing) |
| **All planned calibration diagnostics** | **`0 / 2,048`** | **`2,048`** | **— (missing)** | **— (missing)** |

### 3. What did training cost in speed and spend?

**Training throughput is unmeasured and actual spend is `$0.00`.** Colab refused every L4 and G4 allocation request with HTTP 503, so no machine booted and zero updates ran. Seed `66901` (`scalar` and `wdl`) sits queued in Etude with `$3.00` committed against the `$6.00` experiment cap (`$1.50` allowance per run) and `$0.00` billed; seed `66902` was held back so a third learner would not change GPU contention midway through the first pair.

| Training arm & seed | Updates completed | Learner decisions / s | Games / hour | Active training hours | Billed cost | Committed allowance |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar, seed 66901 | `0 / 400` | — (not started) | — (not started) | `0.00 h` | `$0.00` | `$1.50` |
| Categorical WDL, seed 66901 | `0 / 400` | — (not started) | — (not started) | `0.00 h` | `$0.00` | `$1.50` |
| Scalar, seed 66902 | `0 / 400` | — (not started) | — (not started) | `0.00 h` | `$0.00` | `$0.00` |
| Categorical WDL, seed 66902 | `0 / 400` | — (not started) | — (not started) | `0.00 h` | `$0.00` | `$0.00` |
| **Total** | **`0 / 1,600`** | — | — | **`0.00 h`** | **`$0.00`** | **`$3.00` of `$6.00`** |

## What they support

- **Inconclusive on the finding question:** These runs provide zero evidence for or against promoting categorical WDL over the incumbent scalar value head at `value_lambda = 0.80` on 50/50 TLA+FDN. Neither the playing-strength prediction (`52%` head-to-head at update 400), its refutation (`≤50%`), the Brier/ECE calibration comparison, nor throughput parity could be measured.
- **Operational finding only:** On 2026-12-04 UTC, Colab refused both L4 and G4 allocations with HTTP 503 even though Etude's availability probe reported available quota (`1 of 4` L4 and `0 of 1` G4 in use, `1,580.38 CU` balance) while `tla_fdn_champion` held one active Colab L4.
- **What these runs cannot settle:** Playing strength, value calibration, exposure matching, seed-to-seed variance, and training throughput for WDL versus scalar all remain completely open.

## Recommendation

1. **Retain the incumbent scalar value head.** With zero completed training updates and zero scored games, there is no evidence that categorical WDL improves play or calibration enough to justify replacing scalar or risking any throughput penalty.
2. **Iterate on the missing training and evaluation runs once GPU capacity is available.** Keep the pre-committed finding design and `$6.00` ceiling intact:
   - Wait for Colab L4 capacity to clear (for example, once `tla_fdn_champion` releases its Colab slot) so the queued `66901` pair can complete, or decide during `experiment-review` whether to cancel the Colab queue and authorize an alternative provider (such as RunPod L4) within the same `$6.00` cap.
   - Run seed `66902` on the same hardware class after seed `66901` completes, then execute the `$0.00` owned `mini-r2` strength and calibration evaluations and update this report with the paired results.
3. **What would change this recommendation:** Completing both paired seeds (`66901` and `66902`) to update 400 at matched exposure (learner decisions within 5% per seed) on comparable hardware and observing repeatable head-to-head gains (95% whole-deal interval above 50% on each seed), lower Brier and ECE, and no throughput drop would support promoting categorical WDL. Completing both seeds with head-to-head at or below 50%, worse calibration, or lower throughput would settle the question in favor of keeping scalar permanently.

## Caveats

- **100% missingness due to provider refusal:** All `1,600` planned training updates, `5,120` scheduled strength games, and `2,048` scheduled calibration games are missing because Colab returned HTTP 503 on every allocation attempt. Every missing game stays in its denominator as missing; no fallback hardware outside the task's Colab-only constraint was rented.
- **Strongest design confound remains unmeasured:** Complete-game batches can accumulate different numbers of learner decisions across arms at update 400. Exposure parity (within 5% per seed) and matched concurrent GPU load must be verified once training completes.
- **Unobserved Colab CU rate while queued:** Because no Colab VM has been assigned to `tla_fdn_value_head`, Etude warns `CU rate unobserved: max_usd not enforced` on the queued runs, even though the `$6.00` experiment limit (`$3.00` committed) is recorded.
- **Live queue state at report time:** At `2026-12-04 04:22 UTC`, `tla_fdn_value_head/scalar@66901` and `tla_fdn_value_head/wdl@66901` remain queued in Etude's retry loop (`launch 04664203e9b9`). No new run was started while writing this report.

---

## Appendix: runs, execution commands, receipts, and dated change log

### Frozen inputs and code identity

- **Frozen commit:** `0c2590dd62201186b45606f6e008ee0dbcfb3ed3` (`experiments/tla_fdn_value_head.py`, branch `jack/mtg-669-test-categorical-wdl-vs-scalar-value-head-on`, base `fe19db9248e360449ffc257373bfc5feb96bc140`).
- **Frozen teacher checkpoint:** `r2://manabot/jobs/fdn_vs_fdn_tla/fdn-tla@40902/out/policies/00000800-raw.safetensors` (`33,978,802` bytes, SHA-256 `3a8d8221a500f9232875de9c60bfeb88478a3ca19f7a938e7c9a24eb4001e177`).
- **Frozen corpora:** `experiments/data/mtg409/pools-v2/corpus.json` (TLA) and `experiments/data/mtg540/pools-v1/corpus.json` (FDN).
- **Calibration diagnostic pin:** `git show 1a9d996c4e:experiments/value_calibration.py`.
- **Experiment limit:** `tla_fdn_value_head`: `$3.00` of `$6.00` committed (`$0.00` billed).

### Run and admission ledger

| Etude run or launch ID | Commit | Target | State at 2026-12-04 04:22 UTC | Work completed | Launcher cost |
| --- | --- | --- | --- | --- | ---: |
| `launch 16030c581c7c` | `0c2590dd6220` | `colab-l4-4x-s3` (seed `66901`) | Admission failed (`session 1a25d7e529ea`, HTTP 503) | No run recorded | `$0.00` |
| `launch e1f339d7e9bb` | `0c2590dd6220` | `colab-g4-s8` (seed `66901`) | Admission failed (`session a0b27a5dfb60`, HTTP 503) | No run recorded | `$0.00` |
| `tla_fdn_value_head/scalar@66901` (`launch 04664203e9b9`) | `0c2590dd6220` | `colab-l4-4x-s3` | Queued / retrying after 6 HTTP 503 refusals | `0` updates, `0` checkpoints | `$0.00` |
| `tla_fdn_value_head/wdl@66901` (`launch 04664203e9b9`) | `0c2590dd6220` | `colab-l4-4x-s3` | Queued / retrying after 6 HTTP 503 refusals | `0` updates, `0` checkpoints | `$0.00` |
| `tla_fdn_value_head/scalar@66902` | — | `colab-l4-4x-s3` | Not submitted (awaits seed `66901` / capacity) | `0` updates, `0` checkpoints | `$0.00` |
| `tla_fdn_value_head/wdl@66902` | — | `colab-l4-4x-s3` | Not submitted (awaits seed `66901` / capacity) | `0` updates, `0` checkpoints | `$0.00` |
| `mini-r2` evaluations & calibration | — | `mini-r2` (owned) | Not launched (no checkpoints in R2) | `0 / 5,120` strength, `0 / 2,048` calibration | `$0.00` |

Refused machine-create attempts on admitted launch `04664203e9b9` (all `Refused: Colab has no L4 capacity right now (HTTP 503)`, no machine acquired):
- `04:15:03 UTC` (`session=67ba3c3c3c40`)
- `04:15:52 UTC` (`session=e0320d282eaa`)
- `04:18:18 UTC` (`session=5c5b370532ea`)
- `04:19:29 UTC` (`session=74fd9808c07f`)
- `04:20:46 UTC` (`session=caa430b7143d`)
- `04:21:52 UTC` (`session=0115a48c8899`)
- Next retry (`session=bf5fe703850a`, `colab-l4-4x-s3-bf5fe703850a`) was in flight at `04:22:44 UTC` with no output received.

At `2026-12-04 04:21 UTC`, `etude availability` reported `colab-l4-4x-s3` as `available, 1 of 4 in use` and `colab-g4-s8` as `available, 0 of 1 in use` (`1580.38 CU balance, 1 active`: `colab-l4-4x-s2-363f41ff6841` running `tla_fdn_champion/w384l8@65501`), confirming the 503s reflect upstream Colab capacity refusal rather than local quota exhaustion.

### Execution and diagnostic commands

Fetch the two manifest corpora and set the experiment ceiling before launching. Use Etude SDK 0.5.3 for the launcher. Submit paired arms to `--rent colab-l4-4x-s3` when a Colab VM slot is available (or `colab-g4-s8` if the quote fits the same ceiling), keeping both arms of a seed on the same hardware class. Each run declares a `$1.50` allowance and a five-hour window. Run first with `SEED=66901`, then with `SEED=66902` when capacity permits:

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json experiments/data/mtg540/pools-v1/corpus.json
uv run --with 'etude-sdk==0.5.3' etude limit set tla_fdn_value_head --max-usd 6
uv run --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED" --quote
uv run --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED"
uv run --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --stage evaluate --pool mini-r2
```

On `mini-r2`, fetch the same two corpora and run the calibration diagnostic for each raw u200 and u400 checkpoint and set (`CHECKPOINT`, `SET` in `fdn` or `tla`, and a distinct `OUTPUT` directory):

```sh
diagnostic_dir=$(mktemp -d)
git show 1a9d996c4e:experiments/value_calibration.py > "$diagnostic_dir/value_calibration.py"
PYTHONPATH="$diagnostic_dir" uv run --extra mlx python -m experiments.tla_fdn_value_head "$CHECKPOINT" "$SET" "$OUTPUT"
```

### Dated change log

- **2026-12-04 03:51 UTC (`0c2590dd62`):** Committed the finding design, prediction, refuting condition, `$6.00` cap, and `experiments/tla_fdn_value_head.py` before any run.
- **2026-12-04 UTC (`e2a1131f43`):** Colab refused both immediate placements for seed `66901` with HTTP 503. Etude recorded L4 launch `16030c581c7c` (`03:56 UTC`) and G4 launch `e1f339d7e9bb` (`04:10 UTC`) as failed admissions; neither acquired a machine or started training.
- **2026-12-04 04:14 UTC (`e2a1131f43`):** Etude admitted launch `04664203e9b9`, queueing `tla_fdn_value_head/scalar@66901` and `tla_fdn_value_head/wdl@66901` on `colab-l4-4x-s3` at commit `0c2590dd62201186b45606f6e008ee0dbcfb3ed3` (`$0.00` billed; `$3.00` of `$6.00` committed). Through `04:18 UTC`, Colab refused three further L4 assignments (`67ba3c3c3c40`, `e0320d282eaa`, `5c5b370532ea`).
- **2026-12-04 04:22 UTC:** Verified three additional Colab L4 HTTP 503 refusals (`74fd9808c07f`, `caa430b7143d`, `0115a48c8899`), zero checkpoints in R2, `$0.00` billed spend, and zero completed updates or games. Wrote the reader-first inconclusive report retaining the incumbent scalar value head pending GPU capacity and `experiment-review` direction.
