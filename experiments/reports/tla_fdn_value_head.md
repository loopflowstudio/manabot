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

Both seed 66901 arms delivered raw update-200 checkpoints. Scalar reached that milestone after 8,299,982 learner decisions in 5.71 active hours (404.0 decisions/s). WDL used 8,505,277 decisions in 5.84 active hours (404.8/s), 2.47% more exposure. The arms completed 54,612 and 54,501 games respectively. Across all 200 recorded updates per arm, nonfinite counts, rejected and skipped steps, legal underflows, and empty actor batches all summed to zero. Both raw update-200 policies and their milestone summaries are in the data manifest. This measures the end of kickstarting. The primary decision uses update 400 on both seeds.

At 14:05 UTC on December 4, held-out scores were unavailable. On mini-r2, Etude scheduled 320 deal matches (1,280 strength games) across the two sets for seed 66901 at u200. The evaluator last reported two FDN deal matches played before connectivity was lost. The delivered legs, results, and replay checks for those matches still require verification. The full experiment denominators are 5,120 strength games and 2,048 calibration games.

### Training through the first rental

The table uses each run's saved counters at update 169. Decision throughput is learner transitions divided by active training seconds. Both runs shared the same L4 for this interval.

| Seed 66901 | Updates | Learner decisions | Active hours | Decisions/s | Completed games | Failed games |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Scalar | 169 | 7,015,616 | 4.82 | 404.1 | 46,148 | 17 |
| WDL | 169 | 7,112,591 | 4.86 | 406.5 | 46,107 | 15 |

WDL accumulated 1.38% more decisions at this interim update. Both arms recorded zero nonfinite counts, rejected or skipped optimizer steps, legal-probability underflows, and empty actor batches on all 169 updates. These observations precede the end of kickstarting.

The retained game receipts identify 29 permanent-capacity failures (more than 96 permanents on one side) and three stack-capacity failures (33 stack objects with 32 slots). All 32 reproduced on the frozen source on owned mini-r2 with matching final binding and error. The published receipts retain the seeds, matchups and original action prefixes. Replays also retain the revision-bound Commands reconstructed on that source. The sampled first-legal action cutoffs are separate diagnostics. The previously filed defects are [MTG-548](loopflow://manabot/task/MTG-548) and [MTG-584](loopflow://manabot/task/MTG-584).

The published files under `experiments/data/tla_fdn_value_head/{scalar,wdl}@66901/` include the failed receipts, reconstructed Commands, action-cutoff samples and numerical counters. Fetch them with `python -m manabot.data fetch experiments/data/tla_fdn_value_head`.

## Decision

Retain scalar pending the paired update-400 comparison. Promotion requires a whole-deal 95% head-to-head interval above 50%, lower Brier and ECE, and at least scalar's learner decisions per active training second on each seed. Compare within 5% learner-decision exposure and at comparable GPU type and concurrent load. Use deals complete for both arms in the calibration comparison.

## Runs and costs

The experiment freeze is commit `0c2590dd62201186b45606f6e008ee0dbcfb3ed3` and the Etude run IDs below. Costs are Etude estimates. The first shared L4 rental ended and its final output was collected by 09:35 UTC.

| Etude run ID | State at 14:05 UTC | First rental cost |
| --- | --- | ---: |
| `tla_fdn_value_head/scalar@66901` | Resumed from u169, delivered raw u200 | ~$0.69 |
| `tla_fdn_value_head/wdl@66901` | Resumed from u169, delivered raw u200 | ~$0.69 |
| `tla_fdn_value_head/scalar@66902` | Stopped at u1 after split placement | — |
| `tla_fdn_value_head/wdl@66902` | Cancelled before machine assignment | — |

The retained WDL log contains an HTTP 400 during final transfer of the game-attempt ledger. Its R2 object was readable in full and contained 46,107 completed games, matching the saved game counter, plus 15 failures.

### Execution log

- **2026-12-04 03:51 UTC.** Committed the finding design before scoring. The declared teacher is joint `fdn-tla@40902` raw u800. The calibration collector comes from commit `1a9d996c4eec333ce17bed6cb7974303554e804c`.
- **04:30 UTC.** After HTTP 503 refusals on L4 and G4 (launches `16030c581c7c` and `e1f339d7e9bb`), queued launch `04664203e9b9` obtained L4 `24309869120d` for both seed 66901 arms.
- **12:43 UTC.** Etude placed both explicit seed 66901 resumes together on L4 `3ea93a3c5d94`. Each retained its run ID, frozen revision, target, and cumulative dollar limit. Increased the job time allowance to 12 hours after both runs reached the first five-hour limit.
- **12:44 UTC.** G4 refused immediate placement of seed 66902 (launch `ff058a4946e7`, HTTP 503). Neither run started on that placement.
- **12:53 UTC.** After Etude declined immediate L4 launch `e0a9183fb63c` as busy, it queued both seed 66902 arms on the frozen commit. Both seed 66901 arms reported the restored u169 clock. Etude showed $6.00 committed against the $6.00 cap. A pass of `etude eval` on mini-r2 found zero eligible evaluations.

- **12:56 UTC.** Queue admission `924d97f82c79` put scalar 66902 in the third slot alongside seed 66901. Colab refused both attempts to allocate WDL 66902 a separate L4. Requested a stop for scalar and cancelled the WDL queue so the replicate can use a shared L4 after seed 66901. The brief third-slot allocation affects both seed 66901 arms.

- **14:05 UTC.** Both u200 raw checkpoint records were available for seed 66901. The owned evaluator started `value-head-fdn-66901-u200` and `value-head-tla-66901-u200`. Its SSH connection dropped, and both its LAN address and the Etude server on the same machine became unreachable. R2 still showed the Colab trainers advancing.

### Execution and diagnostic commands

Fetch the two manifest corpora and set the experiment ceiling before launching. Use Etude SDK 0.5.3 for the launcher. Submit paired arms to `--rent colab-l4-4x-s3` when a Colab VM slot is available (or `colab-g4-s8` if the quote fits the same ceiling), keeping both arms of a seed on the same hardware class. Each run has a cumulative $1.50 allowance. The first pair used a five-hour window initially. Its explicit resumes use twelve cumulative hours. The second pair requested eleven hours.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json experiments/data/mtg540/pools-v1/corpus.json
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude limit set tla_fdn_value_head --max-usd 6
revision=0c2590dd62201186b45606f6e008ee0dbcfb3ed3
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED" --revision "$revision" --hours "$HOURS" --quote
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --rent colab-l4-4x-s3 --seed "$SEED" --revision "$revision" --hours "$HOURS"
uv run --extra artifacts --with 'etude-sdk==0.5.3' etude launch experiments/tla_fdn_value_head.py --source r2 --stage evaluate --pool mini-r2
```

On `mini-r2`, fetch the same two corpora and run the calibration diagnostic for each raw u200 and u400 checkpoint and set (`CHECKPOINT`, `SET` in `fdn` or `tla`, and a distinct `OUTPUT` directory):

```sh
diagnostic_dir=$(mktemp -d)
diagnostic_commit=1a9d996c4eec333ce17bed6cb7974303554e804c
git fetch origin "$diagnostic_commit"
git show "$diagnostic_commit:experiments/value_calibration.py" > "$diagnostic_dir/value_calibration.py"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$diagnostic_dir" uv run --extra mlx python -m experiments.tla_fdn_value_head "$CHECKPOINT" "$SET" "$OUTPUT"
rm "$diagnostic_dir/value_calibration.py"
rmdir "$diagnostic_dir"
```
