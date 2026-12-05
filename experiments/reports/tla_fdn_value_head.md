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

## Results

**Inconclusive — retain scalar.** Only one of the two planned training seeds (`66901`) reached the update-200 and update-400 checkpoints; seed `66902` stopped for budget at updates 152 (scalar) and 166 (WDL), leaving 2,560 of 5,120 scheduled strength games (50.0%) and 1,026 of 2,048 scheduled calibration games (50.1%) missing from the experiment denominator. On seed `66901` at the primary update-400 endpoint, WDL nudged ahead by **+2.0 percentage points** head-to-head (`52.0%`, 133/256 wins, whole-deal 95% CI `47.3–56.6%`) at essentially identical training cost and speed (**2.07 vs. 2.08 ms/decision**, **11,162 vs. 10,905 games/hour**, **~$1.42 vs. ~$1.45** on shared Colab L4). WDL lowered equal-set Brier by **−0.0102** (95% CI `−0.0278` to `+0.0068`) while raising expected calibration error by **+1.08 percentage points** (95% CI `−3.25` to `+4.71` pp). Every endpoint difference interval crosses parity or zero, and with a single completed seed, between-seed training variance is unmeasured.

### Playing strength and training cost

On seed `66901` at update 400 (policy-only play, 32 four-leg deals per set, no search), WDL won 133 of 256 direct head-to-head games (**52.0%**, `+2.0` pp over parity, 95% CI `47.3–56.6%`), matching the 52% pre-scoring expectation on this seed (`51.6%` on Foundations, `52.3%` on Avatar). Against common anchors at update 400, WDL scored **+2.0 percentage points** higher against the `native-v4` heuristic (paired 95% CI `−3.9` to `+7.4` pp) and **+5.5 percentage points** higher against the joint update-800 teacher (paired 95% CI `−0.4` to `+11.3` pp). WDL's anchor edge appeared mainly on Foundations (`+6.2` pp vs. heuristic, `+6.2` pp vs. teacher) and narrowed or disappeared on Avatar (`−2.3` pp vs. heuristic, `+4.7` pp vs. teacher). At the update-200 end-of-kickstarting diagnostic, WDL similarly led by **+2.3 percentage points** head-to-head (`52.3%`, 134/256, 95% CI `46.9–57.4%`), `+3.1` pp vs. the heuristic (`−2.7` to `+9.0` pp), and `+4.7` pp vs. the teacher (`−0.4` to `+10.2` pp). This small directional nudge came at zero speed penalty (`2.074` vs. `2.082` ms/decision and `11,162` vs. `10,905` games/hour at update 400; `~$1.42` vs. `~$1.45` in Colab rentals; `$0` rental for owned `mini-r2` scoring).

All 2,560 scheduled strength games on seed `66901` scored and passed replay with zero missing games and zero draws. Seed `66902` produced `0 / 2,560` scored games (`2,560` missing), leaving `2,560 / 5,120` scheduled strength games complete across the two-seed design.

| Milestone & matchup (policy-only, 32 crossed deals/set) | Scored / scheduled | Foundations (WDL / scalar) | Avatar (WDL / scalar) | Equal-set score (WDL / scalar) | Paired WDL − scalar (95% whole-deal CI) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 66901 · Update 400 · Direct head-to-head | 256 / 256 | 51.6% (66/128) | 52.3% (67/128) | 52.0% (47.3–56.6%) | +2.0 pp (−2.7 to +6.6) |
| Seed 66901 · Update 400 · vs. heuristic (`native-v4`) | 512 / 512 | 54.7% / 48.4% | 46.1% / 48.4% | 50.4% / 48.4% | +2.0 pp (−3.9 to +7.4) |
| Seed 66901 · Update 400 · vs. joint teacher (u800) | 512 / 512 | 44.5% / 38.3% | 40.6% / 35.9% | 42.6% / 37.1% | +5.5 pp (−0.4 to +11.3) |
| Seed 66901 · Update 200 · Direct head-to-head | 256 / 256 | 53.1% (68/128) | 51.6% (66/128) | 52.3% (46.9–57.4%) | +2.3 pp (−3.1 to +7.4) |
| Seed 66901 · Update 200 · vs. heuristic (`native-v4`) | 512 / 512 | 50.8% / 46.9% | 40.6% / 38.3% | 45.7% / 42.6% | +3.1 pp (−2.7 to +9.0) |
| Seed 66901 · Update 200 · vs. joint teacher (u800) | 512 / 512 | 39.1% / 30.5% | 35.2% / 34.4% | 37.1% / 32.4% | +4.7 pp (−0.4 to +10.2) |
| Seed 66902 · Updates 200 & 400 · All matchups | 0 / 2,560 | 0 / 1,280 (missing) | 0 / 1,280 (missing) | Missing (stopped at u152 / u166) | Unmeasured |

Individual equal-set 95% whole-deal intervals at update 400 were `42.6–54.3%` (scalar) and `44.9–56.2%` (WDL) against the heuristic, and `32.8–41.4%` (scalar) and `37.1–48.0%` (WDL) against the joint teacher (at update 200: `37.5–47.7%` and `39.8–51.6%` vs. heuristic; `28.5–36.3%` and `32.4–41.8%` vs. teacher). All intervals measure deal variation within one training seed.

### Critic calibration

At update 400 on seed `66901` (all 512 of 512 calibration games completed), WDL lowered equal-set Brier by **−0.0102** (95% CI `−0.0278` to `+0.0068`) while raising 20-bin equal-width ECE by **+1.08 percentage points** (`7.63%` vs. `6.55%`, 95% CI `−3.25` to `+4.71` pp). The Brier advantage appeared entirely on Foundations (`−0.0206`, 95% CI `−0.0404` to `−0.0019`, with higher resolution `0.1211` vs. `0.1061` and AUC `0.9049` vs. `0.8740`) and vanished on Avatar (`+0.0002`, 95% CI `−0.0295` to `+0.0282`, where WDL ECE rose to `8.56%` vs. `6.43%`).

At the update-200 end-of-kickstarting diagnostic (`510 / 512` games completed, `2` missing), the direction was reversed: WDL calibrated **worse** than scalar by **+0.0221** Brier overall (95% CI `−0.0002` to `+0.0445`) and **+0.88 percentage points** ECE (`−2.60` to `+4.83` pp). That regression was concentrated on Avatar (`+0.0416` Brier, 95% CI `+0.0102` to `+0.0715`, resolution `0.0646` vs. `0.1087`, AUC `0.7833` vs. `0.8758`), refuting an early-kickstart calibration gain for WDL on this seed. Structurally, WDL eliminated scalar's small out-of-range forecasts (`0.00%` overshoot outside `[0, 1]` on every panel vs. `0.02%–0.92%` for scalar). Across both planned seeds, `1,022 / 2,048` calibration games completed and `1,026 / 2,048` are missing (`2` permanent-cap failures on seed `66901` update 200 Foundations plus `1,024` unrun games from seed `66902`).

| Milestone & set (vs. heuristic, policy-only) | Scored / scheduled games (paired deals) | Scalar / WDL Brier | WDL − scalar Brier (95% CI) | Scalar / WDL ECE | WDL − scalar ECE (95% CI, pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 66901 · Update 400 · Foundations | 256 / 256 (32/32) | 0.1496 / 0.1290 | −0.0206 (−0.0404, −0.0019) | 6.66% / 6.70% | +0.03 (−6.09, +4.78) |
| Seed 66901 · Update 400 · Avatar | 256 / 256 (32/32) | 0.1630 / 0.1632 | +0.0002 (−0.0295, +0.0282) | 6.43% / 8.56% | +2.13 (−3.89, +8.13) |
| Seed 66901 · Update 400 · Equal-set mean | 512 / 512 (64/64) | 0.1563 / 0.1461 | −0.0102 (−0.0278, +0.0068) | 6.55% / 7.63% | +1.08 (−3.25, +4.71) |
| Seed 66901 · Update 200 · Foundations | 254 / 256 (31/32) | 0.1454 / 0.1480 | +0.0026 (−0.0305, +0.0338) | 4.02% / 5.12% | +1.10 (−2.88, +5.62) |
| Seed 66901 · Update 200 · Avatar | 256 / 256 (32/32) | 0.1476 / 0.1893 | +0.0416 (+0.0102, +0.0715) | 6.52% / 7.18% | +0.66 (−4.94, +7.38) |
| Seed 66901 · Update 200 · Equal-set mean | 510 / 512 (63/64) | 0.1465 / 0.1686 | +0.0221 (−0.0002, +0.0445) | 5.27% / 6.15% | +0.88 (−2.60, +4.83) |
| Seed 66902 · Updates 200 & 400 · Both sets | 0 / 1,024 (0/128) | Missing | Unmeasured | Missing | Unmeasured |

Both missing seed `66901` games occurred on leg 1 of Foundations deal `54008` at update 200, where both arms hit the 96-permanent observation limit—at decision 109 (114 permanents) for scalar and decision 72 (139 permanents) for WDL ([permanent capacity defect (MTG-548)](loopflow://manabot/task/MTG-548)). The other three legs of deal `54008` remain in the retained decision files, while the paired bootstrap uses the 31 complete Foundations deals (`9,504` scalar and `8,685` WDL decisions) and 32 Avatar deals (`11,823` scalar and `11,423` WDL decisions) at update 200, and all 32 deals per set at update 400 (`10,632` scalar and `10,472` WDL decisions on Foundations; `12,439` scalar and `14,228` WDL decisions on Avatar). Each bootstrap draw resamples complete paired deals within set, carries every acting decision in all four legs for both arms, and weights the two sets equally (`10,000` draws, RNG seed `66900`).

### Training exposure and throughput

WDL imposed no throughput penalty and kept learner exposure within 2.5% of scalar across both milestones on seed `66901`. At update 400, WDL trained on **1.6% fewer learner decisions** (`16,955,871` vs. `17,234,725`; `155.5` vs. `158.5` decisions per game) and processed **0.4% more decisions per active second** (`2.074` vs. `2.082` ms/decision; `11,162` vs. `10,905` games/hour) at nearly identical launcher cost (`~$1.42` vs. `~$1.45`). At update 200, WDL processed **2.5% more learner decisions** (`8,505,277` vs. `8,299,982`; `156.1` vs. `152.0` decisions per game) and **0.2% more decisions per active second** (`2.470` vs. `2.475` ms/decision; `9,339` vs. `9,570` games/hour). On seed `66902`, both arms combined shared Blackwell and Colab G4 time before stopping over budget at updates 152 and 166; because their endpoints span different update counts and hardware mixes, those rates are diagnostic only.

| Seed | Arm | Update | Learner decisions | Completed games | Active hours | ms / decision | Games / hour | Launcher cost |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 66901 | Scalar (incumbent) | 200 | 8,299,982 | 54,612 | 5.706 | 2.475 | 9,570 | — |
| 66901 | Categorical WDL | 200 | 8,505,277 | 54,501 | 5.836 | 2.470 | 9,339 | — |
| 66901 | Scalar (incumbent) | 400 | 17,234,725 | 108,710 | 9.969 | 2.082 | 10,905 | ~$1.45 |
| 66901 | Categorical WDL | 400 | 16,955,871 | 109,015 | 9.766 | 2.074 | 11,162 | ~$1.42 |
| 66902 | Scalar (incumbent) | 152 | 6,403,506 | 41,660 | 1.965 | 1.105 | 21,205 | ~$1.64 |
| 66902 | Categorical WDL | 166 | 7,004,268 | 45,377 | 2.117 | 1.088 | 21,437 | ~$1.36 |

A third run briefly shared the seed `66901` L4 during kickstarting, and scalar finished its final seven updates (`u394–u400`) on a second shared L4.

## What they support

**What the numbers establish:**

- **WDL adds no training-speed or stability cost on `w384l8` bf16.** The three-class head (+770 trainable parameters, +0.003%) matched scalar decision throughput on shared Colab L4 (`2.074` vs. `2.082` ms/decision at update 400) and recorded zero nonfinite values, zero rejected steps, and zero skipped steps across all 400 updates on seed `66901` and 166 updates on seed `66902`.
- **WDL did not improve early-kickstart calibration (refuted at update 200 on seed `66901`).** At the end of policy-only kickstarting, WDL calibrated significantly worse than scalar on Avatar (`+0.0416` Brier, 95% CI `+0.0102` to `+0.0715`), losing value resolution (`0.0646` vs. `0.1087`) before recovering during pure self-play between updates 200 and 400.
- **Exposure was well matched on seed `66901`.** Total learner decisions stayed within `−1.6%` at update 400 (`+2.5%` at update 200), ruling out a large training-exposure confound on the completed seed.

**What the numbers cannot settle:**

- **Whether WDL improves policy-only playing strength.** At 64 paired deals (32 per set), the single-seed deal noise floor has a 95% half-width of `±4.7` percentage points head-to-head and `±5.7` to `±5.9` points against common anchors. A `+2.0` pp head-to-head point estimate lies well inside that noise floor, and with `0 / 2,560` games from seed `66902`, between-seed training variance is completely unmeasured.
- **Whether WDL improves endpoint calibration overall.** At update 400, WDL's Brier improvement appeared only on Foundations (`−0.0206`, CI `−0.0404` to `−0.0019`), disappeared on Avatar (`+0.0002`), and coincided with `+1.08` pp worse equal-set ECE (`7.63%` vs. `6.55%`, CI `−3.25` to `+4.71` pp). One seed cannot distinguish a real set-specific effect from seed or policy-trajectory variance.
- **Behavior past update 400 or under search.** Both arms stopped at 20% of the 2,000-update schedule and played without search. Whether eliminating scalar's value overshoots (`0.00%` vs. `0.02%–0.92%`) or improving Foundations resolution pays off at `u800–u2000` or inside PUCT tree search remains untested.

## Recommendation

**Retain the scalar value head as the default in `tla-v3`, and keep `categorical_wdl` as an opt-in switch.**

Against the scalar incumbent, WDL is nearly free at runtime (`+770` parameters, `2.074` vs. `2.082` ms/decision), but changing the default critic head carries real integration cost: it breaks checkpoint compatibility with existing scalar controls and prevents value kickstarting from scalar teachers (`value_weight > 0` requires a matching WDL teacher). On the evidence in hand—one completed seed with a `+2.0` pp head-to-head edge inside the `±4.7` pp deal noise floor, mixed update-400 calibration (`−0.0102` Brier, `+1.08` pp worse ECE), an update-200 Avatar Brier regression, and no second seed—WDL does not justify replacing the default.

**What would change this recommendation:**

- **To adopt WDL as default:** At least two (ideally three) independent paired training seeds completing update 400 or later on matched hardware at comparable exposure, showing a consistent head-to-head gain across seeds without regressing critic calibration (or a clear, replicated calibration gain with non-regressing play) and matched decision throughput. Because a `~2` pp policy-only effect sits below the 32-deal/set single-seed noise floor, a decisive follow-up should widen held-out evaluation (e.g., 128–160 deals per set), train farther along the 2,000-update horizon, or evaluate under search-assisted play (PUCT) where critic calibration directly drives move selection.
- **To drop `categorical_wdl`:** Replicated paired seeds showing negative head-to-head strength or persistent Brier/ECE regression across both sets at update 400+.

## Caveats

- **Missing second training seed (primary limitation).** Seed `66902` stopped for budget before update 200 on both arms (`u152` scalar, `u166` WDL), leaving `2,560 / 5,120` scheduled strength games (`50.0%`) and `1,024 / 2,048` calibration games (`50.0%`) unplayed. Every interval reported above measures deal variation within seed `66901` only, not training-seed variation.
- **Exposure and hardware sharing (strongest confound).** Complete-game batches produced slightly different learner-decision counts (`−1.6%` for WDL at update 400, `+2.5%` at update 200 on seed `66901`). In addition, a third run briefly shared the seed `66901` L4 during kickstarting, and scalar ran its last seven updates (`u394–u400`) on a different shared L4.
- **Policy-dependent calibration states.** Each calibration panel scores a policy's critic on games generated by that policy against `native-v4`, producing different state distributions and decision counts (`10,632` vs. `10,472` Foundations decisions and `12,439` vs. `14,228` Avatar decisions at update 400). Calibration differences therefore combine critic accuracy with any shift in reached positions.
- **Observation-capacity limits.** Two calibration games at update 200 Foundations (leg 1 of deal `54008` in both arms) hit the 96-permanent cap (`2 / 1,024` seed-66901 calibration games missing; [MTG-548](loopflow://manabot/task/MTG-548)), and `85 / 308,577` (`0.028%`) training game attempts hit permanent or stack limits ([MTG-548](loopflow://manabot/task/MTG-548), [MTG-584](loopflow://manabot/task/MTG-584)). All 85 training failures and both calibration failures reproduced identically on the frozen engine.
- **Budget enforcement and evaluation recovery.** Etude charged `scalar@66902` `~$1.64` against its `$1.50` per-run setting ([cumulative budget enforcement (EXP-63)](loopflow://etude/task/EXP-63)). During scoring, a slot switch paused one update-200 strength deal (Foundations deal `54005`, leg 0), which was replayed cleanly in `value-head-fdn-66901-u200-interrupted` while retaining the interrupted trace in the artifact store.
- **Scope limits.** All scored games used policy-only raw checkpoints (no search) at updates 200 and 400 under policy-only kickstarting; results do not speak to search-assisted play, value kickstarting, or `u800–u2000` convergence.

## Appendix: Runs, costs, ledgers, and receipts

### Run inventory and costs

Etude reported the following states and cumulative costs at 02:25 UTC on December 5. Every training attempt used frozen commit `0c2590dd62201186b45606f6e008ee0dbcfb3ed3`.

| Etude run ID | Commit | Outcome | Released updates in R2 metrics | Latest rolling save | Raw updates in R2 | Launcher cost |
| --- | --- | --- | ---: | ---: | --- | ---: |
| `tla_fdn_value_head/scalar@66901` | `0c2590dd62` | Succeeded | 400 | 400 | 0, 100, 200, 300, 400 | ~$1.45 |
| `tla_fdn_value_head/wdl@66901` | `0c2590dd62` | Succeeded | 400 | 400 | 0, 100, 200, 300, 400 | ~$1.42 |
| `tla_fdn_value_head/scalar@66902` | `0c2590dd62` | Over budget | 152 | 150 | 0, 100 | ~$1.64 |
| `tla_fdn_value_head/wdl@66902` | `0c2590dd62` | Over budget | 166 | 166 | 0, 100 | ~$1.36 |

The launcher showed **~$5.87 committed against $6.00**. Both runs on seed 66901 succeeded. Both seed 66902 runs finished with Etude outcome `over_budget`. The launcher reported u153 for scalar, R2 delivered numerical telemetry through u152, and its recoverable save is u150. The launcher charged scalar on seed 66902 above its $1.50 per-run setting. Scalar on seed 66901 finished on its fifth attempt, which joined an already priced L4. Owned evaluation on `mini-r2` cost $0 in rentals. [Cumulative budget enforcement (EXP-63)](loopflow://etude/task/EXP-63)

Etude confirmed deletion of the three earlier L4 allocations, the G4, and the shared Blackwell. All four study runs have ended. The L4 used for the final scalar resume is still serving other experiments.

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
- **2026-12-05 00:04 UTC.** Etude resumed scalar seed 66901 from the u393 save on an existing two-slot L4, `colab-l4-4x-s2-04298059f100`. Two direct admissions encountered a busy supply lock before starting a worker. The fifth attempt used the original spending limits and an 11.88-hour cumulative time limit.
- **2026-12-05 00:25 UTC.** Both raw u400 policies from seed 66901 arrived. The two final scalar calibration panels completed all 256 games on the Mini. Etude started the paired endpoint strength evaluation.
- **2026-12-05 02:25 UTC.** Etude completed `value-head-fdn-66901-u400-0b402cb45fff` and `value-head-tla-66901-u400-a2173d576ad0` on the Mini. Both tournaments delivered all 160 four-leg matches. All 1,280 endpoint games scored and passed replay.

### Training ledgers, numerical health, failed-game replays, and action cutoffs

All five numerical health counters were zero on every delivered update for each arm. Coverage was 400 rows for each arm on seed 66901, and 152 and 166 rows on seed 66902. The counters cover nonfinite values, rejected steps, skipped steps, legal-action underflow, and empty actor batches.

Across 12 training ledger segments, 308,492 game attempts completed and 85 hit an observation capacity (0.028% of 308,577 attempts). All 85 failed attempts replayed on the frozen source with matching action binding, failure decision, and error. The artifact store holds the seed, matchup, original action prefix, final frame, and reconstructed Commands. Attempt counts include a scalar seed 66902 game that recurred after training restarted from initialization.

| Run | Completed attempts by segment | Capacity failures by segment | Failures reproduced |
| --- | --- | --- | ---: |
| `scalar@66901` | 46,148 / 18,465 / 43,213 / 1,904 | 17 / 6 / 1 / 0 | 24 |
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
| `scalar@66901` | `action-cutoff-667836093c7b4c48902e59483182bb27.json` | 537.3 | 300,231 | 0 | 0 | — |

Across the nine retained windows, 36 of 36,869,895 first-legal decisions exceeded the action limit and dropped 198 actions.

### Published artifacts

The published result files under `experiments/data/tla_fdn_value_head/` are uploaded to the artifact store and verified against [`experiments/data.manifest.json`](../data.manifest.json). Fetch them with:

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/tla_fdn_value_head
```

The run directories contain the delivered raw milestone policies, training clocks, numerical counters, game-attempt ledgers, and replayed failure Commands. Within each `strength/<seed>/<milestone>/` directory, `deals.json` identifies the Etude run, four leg scores, and replay receipts for every deal. The corresponding calibration directories contain decision rows, bin summaries, and the paired bootstrap results.

### Reproducing the evaluation

Inspect the four run addresses, the experiment limit, and the published checkpoint inventory before selecting an evaluation. The following commands read the launcher state and run eligible paired checkpoints on the owned Mini.

```sh
uv run --with 'etude-sdk==0.5.3' etude status --experiment tla_fdn_value_head scalar@66901 wdl@66901 scalar@66902 wdl@66902
uv run --with 'etude-sdk==0.5.3' etude limits
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json experiments/data/mtg540/pools-v1/corpus.json
uv run --extra artifacts --extra mlx --extra evaluation --with 'etude-sdk==0.5.3' etude eval experiments/tla_fdn_value_head.py --source r2://manabot/jobs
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
