# Categorical WDL vs. scalar value head on 50/50 TLA+FDN

## Question

**Finding design.** Does a categorical win/draw/loss (WDL) critic improve play and value calibration over the scalar critic at value λ = 0.80 on the 50/50 TLA+FDN recipe? Train both heads from scratch on independent seeds 66901 and 66902, pairing arms within seed. Compare their raw policies at update 400 on the same 32 held-out trophy deals per set, crossing seats and decks four ways. Use update 200 as the end-of-kickstart diagnostic. Complete-game batches can produce different numbers of learner decisions at the same update, making exposure the strongest confound. Record those counts and training seconds at both milestones. Promote WDL only if its head-to-head and calibration gains repeat on both seeds at comparable exposure and its measured decision throughput holds up. Otherwise retain scalar. Colab training and retries share a hard **$6.00** cap. All scoring runs on owned `mini-r2` at $0 rental cost.

**Prediction.** At update 400 I expect WDL to score 52% head-to-head averaged equally over sets and seeds, with an absolute Brier improvement under 0.005. A score at or below 50% refutes the predicted playing advantage. This small predicted effect may leave the choice unresolved.

## Method

Both arms are declared in [`experiments/tla_fdn_value_head.py`](../tla_fdn_value_head.py) on frozen commit `0c2590dd62201186b45606f6e008ee0dbcfb3ed3` and share the standing `tla-v3` `w384l8` model (`QK-RMSNorm`, logit z-loss `0.0001`, value λ = `0.80`, policy λ = `0.50`, unselected-row teacher skip, and identical filtered actor/critic rows). The only architectural and loss difference between arms is the critic head: the incumbent scalar head versus a three-class categorical win/draw/loss (WDL) head (+770 trainable parameters).

| Training arm | Value head | Trainable parameters | Set mix per seat | Policy kickstart (updates 1–200) | Paired seeds | Target updates |
| --- | --- | ---: | --- | --- | --- | ---: |
| Scalar (incumbent) | Scalar `V` | 25,348,226 | 50% Foundations / 50% Avatar | Joint Foundations+Avatar teacher (`0.2 → 0.0`, policy only) | 66901, 66902 | 400 |
| Categorical WDL (candidate) | 3-class WDL | 25,348,996 | 50% Foundations / 50% Avatar | Joint Foundations+Avatar teacher (`0.2 → 0.0`, policy only) | 66901, 66902 | 400 |

Each seat independently draws Foundations (FDN) or Avatar (TLA) with equal probability, then draws a uniform playable closed-decklist trophy pool from that set; in expectation, half of training games are cross-set and one quarter each are same-set Foundations or Avatar. Both arms train from scratch on the same 2,000-update learning-rate schedule, stopping at update 400 with raw checkpoints saved every 100 updates.

**Separating learned skill, deck strength, rules, exposure, and search:**

- **Policy-only compute:** Every strength and calibration game evaluates raw sampled checkpoints with no search (policy-only compute), on owned `mini-r2` at $0.00 rental cost. Search-assisted compute is not tested.
- **Deck strength and play/draw:** Each held-out set uses 32 paired trophy deals crossed four ways across decks and seats (128 games per matchup, set, seed, and milestone), cancelling deck strength and play/draw advantage within whole deals. At updates 200 and 400, five pairings per set and seed—WDL vs. scalar head-to-head, plus each arm against the `native-v4` heuristic and against the joint teacher—schedule 5,120 held-out strength games (2,560 Foundations and 2,560 Avatar).
- **Rules and exposure:** Both arms share one frozen commit, engine build, and observation schema, eliminating rules drift. Because complete-game batches can yield different learner-decision counts at the same update, exposure is tracked directly in learner decisions and completed games alongside active training time and plain-unit throughput (milliseconds per decision and games per hour) on matched hardware and concurrent load.
- **Critic calibration:** A separate policy-only diagnostic plays each update-200 and update-400 checkpoint against `native-v4` on the same 32 crossed deals per set (2,048 scheduled games across 8 checkpoints × 2 sets × 128 games). At each acting decision, it compares the expected game score—scalar `(1 + V)/2` clipped to `[0, 1]`, or WDL `P(win) + P(draw)/2`—against the realized game score (`1` win, `½` draw, `0` loss), reporting Brier score and 20-bin equal-width ECE separately for Foundations and Avatar on each policy's own play.
- **Replication, uncertainty, and missing games:** Independent training seeds (`66901` and `66902`) are the unit of replication. Within each seed, whole-deal paired bootstrap resampling (carrying all four legs, decision rows, and both arms together) produces 95% intervals averaged equally over Foundations and Avatar. Missing games remain in the denominator as missing—never zero, never dropped.

## Interim results through 23:36 UTC on December 4

**Retain scalar.** At u200 on seed 66901, WDL scored 52.3% against scalar (95% whole-deal interval 46.9–57.4%). Its Brier score was 0.0221 higher, indicating worse calibration (95% interval −0.0002 to +0.0445). Only WDL on seed 66901 delivered u400. Seed 66902 stopped for budget before u200 in both arms. The registered u400 prediction and its replication remain untested.

### Playing strength

All 1,280 scheduled u200 games on seed 66901 scored and passed replay. Each row comprises 32 four-leg deals per set. WDL won 68 of 128 head-to-head games on Foundations and 66 of 128 on Avatar. All 1,280 games ended in a win or loss. The other 3,840 games in the 5,120-game design require raw checkpoint pairs that have yet to arrive.

| Seed 66901, u200 | Foundations score | Avatar score | Equal-set score (95% whole-deal CI) |
| --- | ---: | ---: | ---: |
| WDL vs. scalar | 53.1% | 51.6% | 52.3% (46.9–57.4%) |
| Scalar vs. native-v4 | 46.9% | 38.3% | 42.6% (37.5–47.7%) |
| WDL vs. native-v4 | 50.8% | 40.6% | 45.7% (39.8–51.6%) |
| Scalar vs. joint teacher | 30.5% | 34.4% | 32.4% (28.5–36.3%) |
| WDL vs. joint teacher | 39.1% | 35.2% | 37.1% (32.4–41.8%) |

On the same deals, WDL gained 3.1 percentage points against native-v4 (paired 95% interval −2.7 to +9.0) and 4.7 against the teacher (−0.4 to +10.2). These intervals reflect the 64 held-out deals on one training seed.

### Critic calibration

The six available checkpoint-by-set panels attempted 768 games. Of those, 766 completed and two hit observation capacity. The other 1,280 of 2,048 planned games require unavailable checkpoints. Both failures were leg 1 of Foundations seed 54008 at u200. The Commands reproduce the permanent limit at decision 109 for scalar (114 permanents) and decision 72 for WDL (139). The other three legs of that deal remain in the decision files. The paired analysis covers 31 of 32 Foundations deals and all 32 Avatar deals. [Permanent capacity defect (MTG-548)](loopflow://manabot/task/MTG-548)

| Seed 66901 | Paired deals | Scalar Brier | WDL Brier | WDL − scalar Brier (95% CI) | Scalar / WDL ECE | WDL − scalar ECE (95% CI, pp) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| u200 Foundations | 31/32 | 0.1454 | 0.1480 | +0.0026 (−0.0305, +0.0338) | 4.02% / 5.12% | +1.10 (−2.88, +5.62) |
| u200 Avatar | 32/32 | 0.1476 | 0.1893 | +0.0416 (+0.0102, +0.0715) | 6.52% / 7.18% | +0.66 (−4.94, +7.38) |
| u200 equal-set mean | 63/64 | 0.1465 | 0.1686 | +0.0221 (−0.0002, +0.0445) | 5.27% / 6.15% | +0.88 (−2.60, +4.83) |
| u400 Foundations | WDL only, 32/32 | — | 0.1290 | Pending scalar | — / 6.70% | — |
| u400 Avatar | WDL only, 32/32 | — | 0.1632 | Pending scalar | — / 8.56% | — |

At u200 the paired estimates use 9,504 scalar and 8,685 WDL decision rows on Foundations and 11,823 scalar and 11,423 WDL rows on Avatar. Each bootstrap draw resamples complete paired deals within set, carries every acting decision in all four legs for both arms, and weights the two sets equally (10,000 draws, RNG seed 66900). The intervals describe variation across observed deals on one training seed. The u400 WDL estimates use 10,472 and 14,228 decisions, respectively.

### Training exposure and throughput

| Seed | Arm | Update | Learner decisions | Completed games | Active hours | ms / decision | Games / hour |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 66901 | Scalar | 200 | 8,299,982 | 54,612 | 5.706 | 2.475 | 9,570 |
| 66901 | WDL | 200 | 8,505,277 | 54,501 | 5.836 | 2.470 | 9,339 |
| 66901 | Scalar | 393 | 16,934,494 | 106,806 | 9.825 | 2.089 | 10,871 |
| 66901 | WDL | 400 | 16,955,871 | 109,015 | 9.766 | 2.074 | 11,162 |
| 66902 | Scalar | 152 | 6,403,506 | 41,660 | 1.965 | 1.105 | 21,205 |
| 66902 | WDL | 166 | 7,004,268 | 45,377 | 2.117 | 1.088 | 21,437 |

At the matched u200 checkpoint, WDL processed 2.47% more learner decisions and 0.2% more decisions per second on the shared L4. Complete-game batches gave WDL 156.1 decisions per game and scalar 152.0. Their u393 and u400 readings are at different updates. A third run briefly shared the L4 during kickstarting, and seed 66902 combines shared Blackwell and G4 time. Its two endpoint rates cover different update ranges. The promotion criterion requires head-to-head and calibration gains on both independent u400 seeds at comparable exposure (about 5%) and without a material throughput penalty.

## Appendix: Runs, costs, ledgers, and receipts

### Run inventory and costs

Etude reported the following states and cumulative costs at 23:36 UTC on December 4. Every training attempt used commit `0c2590dd62201186b45606f6e008ee0dbcfb3ed3`.

| Etude run ID | Released updates in R2 metrics | Latest rolling save | Raw updates in R2 | Launcher cost |
| --- | ---: | ---: | --- | ---: |
| `tla_fdn_value_head/scalar@66901` | 393 | 393 | 0, 100, 200, 300 | ~$1.43 |
| `tla_fdn_value_head/wdl@66901` | 400 | 400 | 0, 100, 200, 300, 400 | ~$1.42 |
| `tla_fdn_value_head/scalar@66902` | 152 | 150 | 0, 100 | ~$1.58 |
| `tla_fdn_value_head/wdl@66902` | 166 | 166 | 0, 100 | ~$1.32 |

The launcher showed **~$5.76 committed against $6.00**. WDL on seed 66901 succeeded. Both seed 66902 runs finished with Etude outcome `over_budget`. The launcher reported u153 for scalar, R2 delivered numerical telemetry through u152, and its recoverable save is u150. The launcher charged scalar on seed 66902 above its $1.50 per-run setting. The unpriced L4 queue for scalar on seed 66901 was withdrawn with four attempts used and about $0.07 left. Fresh Colab requests report an unknown price until assignment. A RunPod quote refused the requested time at the remaining dollars. Owned evaluation on `mini-r2` cost $0 in rentals. [Cumulative budget enforcement (EXP-63)](loopflow://etude/task/EXP-63)

Etude confirmed deletion of all three study L4 allocations and the G4. The Blackwell workers for this study also stopped. The pre-existing Blackwell rental still served other experiments at the time of this snapshot.

### Dated change log

- **2026-12-04 03:51 UTC.** Committed the finding design before scoring (`0c2590dd62201186b45606f6e008ee0dbcfb3ed3`). The declared teacher is joint `fdn-tla@40902` raw u800. The calibration collector comes from commit `1a9d996c4eec333ce17bed6cb7974303554e804c`.
- **2026-12-04 04:30 UTC.** After HTTP 503 refusals on L4 and G4 (launches `16030c581c7c` and `e1f339d7e9bb`), queued launch `04664203e9b9` obtained L4 `24309869120d` for both seed 66901 arms.
- **2026-12-04 12:43 UTC.** Etude placed both explicit seed 66901 resumes together on L4 `3ea93a3c5d94`. Each retained its run ID, frozen revision, target, and cumulative dollar limit. Increased the job time allowance to 12 hours after both runs reached the first five-hour limit at update 169.
- **2026-12-04 12:44 UTC.** G4 refused immediate placement of seed 66902 (launch `ff058a4946e7`, HTTP 503). Neither run started on that placement.
- **2026-12-04 12:53 UTC.** After Etude declined immediate L4 launch `e0a9183fb63c` as busy, it queued both seed 66902 arms on the frozen commit. Both seed 66901 arms reported the restored u169 clock. Etude showed $6.00 committed against the $6.00 cap. A pass of `etude eval` on `mini-r2` found zero eligible evaluations.
- **2026-12-04 12:56 UTC.** Queue admission `924d97f82c79` put `scalar@66902` in the third slot alongside seed 66901. Colab refused both attempts to allocate `wdl@66902` a separate L4. Requested a stop for `scalar@66902` and cancelled the `wdl@66902` queue so the replicate can use a shared L4 after seed 66901. The brief third-slot allocation affects both seed 66901 arms.
- **2026-12-04 14:05 UTC.** Both u200 raw checkpoint records were available for seed 66901. The owned evaluator started `value-head-fdn-66901-u200` and `value-head-tla-66901-u200` (320 deal matches, 1,280 games). Its SSH connection dropped after reporting 2/160 FDN deal matches, and both its LAN address and the Etude server on the same machine became unreachable. R2 still showed the Colab trainers advancing.
- **2026-12-04 15:11 UTC.** Colab confirmed both rentals had ended. R2 held the seed 66901 rolling saves at u233 and u225 and zero evaluation runs. Both LAN and Tailscale access to the Etude server and owned evaluator remained unavailable.
- **2026-12-04 18:46 UTC.** Etude again showed seed 66901 on shared L4 `colab-l4-4x-s3-09a2e876db02`, at u350 for scalar and u354 for WDL. R2 held both raw u300 checkpoints. The $6 experiment ceiling and $1.50 cumulative allowance per run still apply to seed 66902 on the existing RunPod Blackwell rental.
- **2026-12-04 18:50 UTC.** On `mini-r2`, Etude recovered two FDN u200 deal records, synced them to R2, and scheduled the remaining 318 of 320 deal matches across the two sets. The resumed scoring pass uses one worker and one four-leg deal per assignment on the shared 16 GiB host.
- **2026-12-04 18:55 UTC.** After direct admission on Blackwell encountered a missing launcher credential, a busy supply lock, and a refusal to fund the full 5.9-hour window, Etude's queue placed `scalar@66902` and `wdl@66902` together on the existing `rp-pro6000-s8-5c12f36fe9e7` rental. Both were setting up on the frozen revision, sharing the machine with five other runs.
- **2026-12-04 19:24 UTC.** The shared Blackwell ran the first eight updates in 648 active seconds for scalar and 673 for WDL. Etude stopped scalar's first Blackwell attempt after 21 reported updates and automatically allocated its third of four attempts. Requested cancellation of the pair to preserve the final scalar attempt and the remaining budget for Colab. The worker cancelled the third scalar attempt before setup. Its courier needed the run address from the existing assignment to deliver that cancellation receipt. [Etude cancellation defect](loopflow://etude/task/f141f9)

- **2026-12-04 19:47 UTC.** WDL on seed 66901 finished u400 with 16,955,871 learner decisions and 109,015 completed games in 35,159 active seconds. Scalar saved u393 when its fourth attempt ended. Queued a fifth attempt for its last seven updates with an 11.85-hour cumulative time allowance and the original dollar cap. Both seed 66902 arms entered the G4 queue together after the Blackwell cancellation receipts arrived. Colab declined immediate admission to both the L4 and G4.
- **2026-12-04 19:54 UTC.** Etude sealed 126 four-leg u200 deal matches on `mini-r2`. All 504 games passed replay. The scalar–heuristic matchup finished both sets. Scalar scored 46.9% on Foundations and 38.3% on Avatar, or 42.6% averaged equally (whole-deal 95% interval 37.5–47.7%). Head-to-head play and calibration are pending.

- **2026-12-04 20:07 UTC.** During the first u400 calibration pass, a slot switch paused live strength deal 54005 (FDN, seed 66901 u200, WDL versus teacher). Leg 0 exhausted its 120-second game clock. Its 269-Command prefix passed replay. The original trace is in `strength-interruption/`. Subsequent diagnostics take a slot between strength passes. The same four legs are scheduled for one uninterrupted recovery on the owned Mini.
- **2026-12-04 20:10 UTC.** On Foundations deal 54008 the archived calibration collector retried healthy games after an observation-capacity error. In the reproducer a healthy sibling advanced from revision 1 to 3 in the raising call, then to 6 on retry. Replayed both affected u200 panels with native per-slot recovery, preserving the original results in `calibration-recovery/`. The same game remained missing in both arms, and both failure Commands reproduced on the frozen engine. [Calibration collector defect (MTG-742)](loopflow://manabot/task/MTG-742)

- **2026-12-04 20:49 UTC.** Etude reran all four legs of Foundations deal 54005 in `value-head-fdn-66901-u200-interrupted`. All scored and replayed, including the interrupted leg, which completed in 21.2 seconds. The recovery supersedes that deal's first attempt for scoring.
- **2026-12-04 22:40 UTC.** Etude confirmed deletion of G4 `colab-g4-s8-874ed3c5c0bd`, which ran the paired seed 66902 resumes. Both jobs stopped for budget with only u0 and u100 raw policies. No further seed 66902 run was requested.
- **2026-12-04 23:07 UTC.** After SSH disconnected, the evaluator resumed the remaining 53 Foundations and 64 Avatar deals from durable Etude records. All 320 u200 deal matches are accounted for across `value-head-fdn-66901-u200-{60f1732c60dc,079697022c24,1136ffcf477b,interrupted}` and `value-head-tla-66901-u200-{be44e525cf17,21fd556cbacf}`.
- **2026-12-04 23:36 UTC.** With the seed 66902 scalar cost above its configured limit, withdrew the seed 66901 scalar queue before it acquired an unpriced fifth rental. Both slots on each priced L4 were occupied.

### Training ledgers, numerical health, failed-game replays, and action cutoffs

All five numerical health counters were zero on every delivered update for each arm. Coverage was 393 and 400 rows for scalar and WDL on seed 66901, and 152 and 166 rows on seed 66902. The counters cover nonfinite values, rejected steps, skipped steps, legal-action underflow, and empty actor batches.

Across 11 training ledger segments, 306,588 game attempts completed and 85 hit an observation capacity (0.028% of 306,673 attempts). All 85 failed attempts replayed on the frozen source with matching action binding, failure decision, and error. The artifact store holds the seed, matchup, original action prefix, final frame, and reconstructed Commands. Attempt counts include a scalar seed 66902 game that recurred after training restarted from initialization.

| Run | Completed attempts by segment | Capacity failures by segment | Failures reproduced |
| --- | --- | --- | ---: |
| `scalar@66901` | 46,148 / 18,465 / 43,213 | 17 / 6 / 1 | 24 |
| `wdl@66901` | 46,107 / 16,301 / 47,691 | 15 / 5 / 2 | 22 |
| `scalar@66902` | 258 / 5,706 / 36,080 | 1 / 2 / 15 | 18 |
| `wdl@66902` | 6,675 / 39,944 | 3 / 18 | 21 |

In 75 failed attempts one side exceeded 96 permanents. The remaining ten exceeded 32 stack objects. The original WDL segment on seed 66901 logged an HTTP 400 during final transfer, but the R2 ledger included all 46,107 completed games plus the 15 failures. [Permanent limit (MTG-548)](loopflow://manabot/task/MTG-548) · [Stack limit (MTG-584)](loopflow://manabot/task/MTG-584)

**First-legal action cutoffs:**

| Run | Retained cutoff file | Window (s) | Decisions | Overflows | Dropped actions | Overflow kinds |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `scalar@66901` | `action-cutoff-4f25e5af88174deea4ae6844734a3d6e.json` | 17,552.7 | 7,020,211 | 1 | 4 | ChooseTarget (1) |
| `scalar@66901` | `action-cutoff-3f1363dc29744759b6f19260de1e1e92.json` | 67.8 | 41,904 | 32 | 123 | Priority (28), LookAndSelect (3), ChooseTarget (1) |
| `wdl@66901` | `action-cutoff-3daa7413cb4a437db247affec7630ce7.json` | 17,694.6 | 7,116,103 | 2 | 9 | DeclareBlocker (2) |
| `scalar@66901` | `action-cutoff-0d6ab3e21164465e9b70bf2c89439d13.json` | 12,819.8 | 7,282,360 | 0 | 0 | — |
| `wdl@66901` | `action-cutoff-d804d0a6d71e452a9606f436b724eebf.json` | 12,551.4 | 7,408,766 | 0 | 0 | — |
| `scalar@66902` | `action-cutoff-81e1376c6b884847a9e3b1fe0444431a.json` | 1,491.7 | 865,751 | 0 | 0 | — |
| `scalar@66902` | `action-cutoff-b1197fa67a1b434da54023ce590de176.json` | 588.0 | 618,586 | 1 | 62 | Modal (1) |
| `wdl@66902` | `action-cutoff-d201fa8eeb9743189a6ab005d71b6bd3.json` | 6,305.0 | 6,215,983 | 0 | 0 | — |

Across the eight retained windows, 36 of 36,569,664 first-legal decisions exceeded the action limit and dropped 198 actions.

### Published artifacts and checkpoint digests

The published result files under `experiments/data/tla_fdn_value_head/` are uploaded to the artifact store and verified against [`experiments/data.manifest.json`](../data.manifest.json). Fetch them with:

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/tla_fdn_value_head
```

| Artifact | Trainable params / architecture identity | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `scalar@66901/00000200-raw.safetensors` | `25,348,226` / `6cbf5c0078dd...` | 113,208,466 | `8582b54e459a267fa4888f7f5d3a3544a3bc5e434eba28b9c79fd4873a288115` |
| `wdl@66901/00000200-raw.safetensors` | `25,348,996` / `90c847e32025...` | 113,211,554 | `49f97a20410bb0487e0af5dd5fb43f56f5423ed3e83a794096cbe6a9f56d7c74` |

### Recovery and diagnostic commands

Inspect the current evaluation and local Etude records on `mini-r2` before retrying matches or launching additional rentals. Fetch the two manifest corpora and set the experiment ceiling before launching with Etude SDK 0.5.3. Submit paired arms to `--rent colab-l4-4x-s3` (or `colab-g4-s8` if quoted within the same ceiling), keeping both arms of a seed on the same hardware class and each run within its $1.50 cumulative allowance.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json experiments/data/mtg540/pools-v1/corpus.json
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude limit set tla_fdn_value_head --max-usd 6
revision=0c2590dd62201186b45606f6e008ee0dbcfb3ed3
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED" --revision "$revision" --hours "$HOURS" --quote
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED" --revision "$revision" --hours "$HOURS"
# Resume an existing run only after the launcher reconciles its cost and state.
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude queue experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --job "$ARM" --seed "$SEED" --revision "$revision" --hours 12 --resume
# From the frozen source on mini-r2, reconcile and play undelivered matches.
uv run --extra artifacts --extra mlx --extra evaluation --with 'etude-sdk==0.5.3' etude eval experiments/tla_fdn_value_head.py --source r2
```

On `mini-r2`, fetch the same two corpora and run the calibration diagnostic for each raw u200 and u400 checkpoint and set (`CHECKPOINT`, `SET` in `fdn` or `tla`, and a distinct `OUTPUT` directory):

```sh
diagnostic_dir=$(mktemp -d)
diagnostic_commit=1a9d996c4eec333ce17bed6cb7974303554e804c
git fetch origin "$diagnostic_commit"
git show "$diagnostic_commit:experiments/value_calibration.py" > "$diagnostic_dir/value_calibration.py"
patch -s "$diagnostic_dir/value_calibration.py" < experiments/data/tla_fdn_value_head/calibration-collector.patch
CALIBRATION_OUTPUT="$OUTPUT" PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$diagnostic_dir" uv run --extra mlx python -m experiments.tla_fdn_value_head "$CHECKPOINT" "$SET" "$OUTPUT"
rm "$diagnostic_dir/value_calibration.py"
rmdir "$diagnostic_dir"
```
