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

### Playing strength and critic calibration (policy-only)

**Inconclusive — no playing-strength or calibration result was verified.** Across the full design, **0 of 5,120 scheduled held-out strength games** and **0 of 2,048 scheduled calibration games** have verified outcomes (100% missing in both denominators). Seed 66901 completed kickstarting and produced both raw update-200 policies, and the owned evaluator started their 1,280 update-200 strength games (reporting 2 Foundations deal matches in progress before disconnecting), but the host went offline before any scores or replay checks reached R2. Neither seed reached update 400, and calibration never started. With zero verified games, the predicted 52% head-to-head score and sub-0.005 Brier improvement are neither confirmed nor refuted.

| Evaluation slice (policy-only, 32 crossed deals per set) | Scheduled games | Verified games | Missing games | Observed effect (95% CI) |
| --- | ---: | ---: | ---: | --- |
| Update 200 strength — Foundations & Avatar, seed 66901 | 1,280 | 0 | 1,280 (100%) | Unscored (missing) |
| Update 400 strength — Foundations & Avatar, seed 66901 | 1,280 | 0 | 1,280 (100%) | Unscored (missing) |
| Updates 200 & 400 strength — Foundations & Avatar, seed 66902 | 2,560 | 0 | 2,560 (100%) | Unscored (missing) |
| **All held-out strength games** | **5,120** | **0** | **5,120 (100%)** | **Unscored (missing)** |
| **Critic calibration vs. heuristic (8 checkpoints, both sets)** | **2,048** | **0** | **2,048 (100%)** | **Unscored (missing)** |

### Training exposure, throughput, and stability (seed 66901)

On the one seed that trained through kickstarting (seed 66901, paired on a shared Colab L4), **categorical WDL matched scalar's per-decision speed through update 200 (2.47 ms vs. 2.48 ms per learner decision; +0.2% decisions/s) while playing slightly longer games (156.1 vs. 152.0 decisions per game), which resulted in +2.47% more learner decisions and 2.4% fewer games per hour (9,339 vs. 9,570 games/h).** Both arms finished the initial five-hour rental at update 169 with virtually identical throughput (2.46 vs. 2.47 ms/decision; +1.38% learner decisions for WDL). Once kickstarting ended at update 200 and teacher forwards turned off, both arms accelerated sharply; over the partial post-kickstart window to each arm's last rolling save, scalar averaged **1.60 ms per decision (14,911 games/h)** across updates 200–233 while WDL averaged **1.70 ms per decision (13,898 games/h)** across updates 200–225 (5.5% fewer decisions/s, 6.8% fewer games/h on this single seed). Numerical health was completely clean for both arms through every delivered update (update 235 for scalar, update 228 for WDL), with zero nonfinite values, skipped or rejected optimizer steps, empty actor batches, or legal-probability underflows.

| Seed 66901 milestone (shared Colab L4) | Arm | ms per decision | Games per hour | Learner decisions | Active hours | Held-out strength |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Before resume (update 169) | Scalar | 2.47 | 9,570 | 7,015,616 | 4.82 | Not scheduled |
| Before resume (update 169) | WDL | 2.46 | 9,486 | 7,112,591 (+1.38%) | 4.86 | Not scheduled |
| End of kickstarting (update 200) | Scalar | 2.48 | 9,570 | 8,299,982 | 5.71 | 0 / 1,280 verified |
| End of kickstarting (update 200) | WDL | 2.47 | 9,339 | 8,505,277 (+2.47%) | 5.84 | 0 / 1,280 verified |
| Post-kickstart (updates 200–233) | Scalar | 1.60 | 14,911 | 1,352,564 | 0.60 | Not scheduled |
| Post-kickstart (updates 200–225) | WDL | 1.70 | 13,898 | 1,042,175 | 0.49 | Not scheduled |
| Last rolling save (update 233) | Scalar | 2.35 | 10,080 | 9,652,546 | 6.31 | Not scheduled |
| Last rolling save (update 225) | WDL | 2.39 | 9,693 | 9,547,452 | 6.33 | Not scheduled |

## What the results support

- **Supported:**
  1. Categorical WDL runs cleanly without numerical instability in the stabilized `tla-v3` `w384l8` 50/50 Foundations+Avatar recipe (zero faults through update 228 on seed 66901).
  2. During kickstarting (updates 1–200) on one shared Colab L4 seed, WDL's per-decision cost is indistinguishable from scalar (2.47 vs. 2.48 ms/decision), while game length and learner-decision exposure stay within 2.5% of scalar.
  3. All 44 failed training games across 127,323 attempts (0.035%) were deterministic engine observation-capacity hits (38 exceeding 96 permanents on one side, 6 exceeding 32 stack objects), already tracked in [MTG-548](loopflow://manabot/task/MTG-548) and [MTG-584](loopflow://manabot/task/MTG-584); none were caused by the WDL value head.
- **Not supported (what the numbers cannot settle):**
  1. Whether categorical WDL improves held-out playing strength on Foundations or Avatar (0 of 5,120 games verified).
  2. Whether categorical WDL improves critic Brier score or 20-bin ECE (0 of 2,048 games verified).
  3. Whether the small post-kickstart throughput gap on seed 66901 (1.70 vs. 1.60 ms/decision across u200→u225/u233) reflects true WDL overhead or single-seed trajectory and host variance.
  4. Cross-seed repeatability, since seed 66902 never completed paired training.
  5. **Noise floor:** The predicted +2 percentage point head-to-head advantage (52%) sits close to the single-seed paired deal noise floor for 32 crossed deals per set (128 games per matchup/set), meaning even a scored single seed would not settle a small edge without independent replication on seed 66902.

## Recommendation

**Retain the incumbent scalar value head.**

Against what runs today, categorical WDL has zero verified playing-strength or calibration evidence, shows no speed advantage (per-decision parity through update 200 and 5.5% fewer decisions/s post-kickstart on the single partial seed), and lacks both update-400 endpoints and the second independent seed. Keeping scalar carries zero regression risk and requires no code or default changes.

**What would change this recommendation:** Bring `mini-r2` and the Etude server back online, reconcile the partial update-200 evaluation and final Colab rental spend against the $6.00 cap, and complete the frozen comparison:

1. Score the already-published seed 66901 update-200 raw checkpoints on `mini-r2` ($0.00 rental cost) for an immediate end-of-kickstart strength and calibration readout before committing further Colab spend.
2. Resume seed 66901 from its rolling saves (u233 / u225) to update 400 and run seed 66902 as a matched shared-GPU pair to update 400 within the remaining budget.
3. Promote WDL only if both independent seeds deliver repeatable paired whole-deal head-to-head and Brier/ECE improvements at update 400, within ~5% learner-decision exposure and without a material throughput penalty.

## Caveats

- **Exposure (strongest scientific confound):** Complete-game batches produced +2.47% more learner decisions for WDL than scalar by update 200 on seed 66901 (156.1 vs. 152.0 decisions/game) at the same update count. Any future endpoint comparison must verify exposure balance directly rather than assuming equal updates mean equal experience.
- **Complete missingness on primary outcomes:** 100% of scheduled strength games (5,120/5,120) and calibration games (2,048/2,048) are missing, and independent seed 66902 has no paired checkpoints.
- **Offline infrastructure and unreconciled spend:** Colab confirmed zero active assignments at 15:11 UTC on December 4 (last R2 output at 14:26 UTC), while the Etude server and owned evaluator (`mini-r2`) were unreachable over both LAN and Tailscale. The cause of the resumed rental termination, final launcher costs, remaining allowance under the $6.00 cap, and the two unverified Foundations deal matches started on `mini-r2` remain unknown until that host recovers.
- **Brief third-slot contention on seed 66901:** During the resume window (between updates 169 and 200), Etude briefly placed `scalar@66902` in the third L4 slot alongside both seed 66901 arms before it was stopped. That brief load affected both seed 66901 arms simultaneously, while the update 169 reading reflects uncontended two-slot execution.
- **Policy-only scope:** All planned evaluations test raw sampled policy-only play; whether a WDL critic behaves differently inside search-assisted compute is out of scope here.
- **Engine capacity failures and rare action cutoffs:** 44 training games hit observation-capacity limits (0.035% of attempts) and 35 decisions hit first-legal action cutoffs across 14.18M recorded decisions (0.00025%). Both occurred in both arms and are audited in the appendix.

## Appendix: Runs, costs, ledgers, and receipts

### Run inventory and costs

Freeze commit: `0c2590dd62201186b45606f6e008ee0dbcfb3ed3`. All delivered evidence—both update-200 raw policies, exposure and health summaries, game-attempt ledgers, 44 deterministic replay reproductions, and action-cutoff samples—is published in the artifact store and tracked in [`experiments/data.manifest.json`](../data.manifest.json).

| Etude run ID | Frozen commit | Last observed update | Latest rolling save in R2 | Raw checkpoints in R2 | Last launcher cost shown |
| --- | --- | --- | --- | --- | --- |
| `tla_fdn_value_head/scalar@66901` | `0c2590dd6220` | 235 (metrics) | 233 (`save-00000067`) | 0, 100, 200 | ~$0.80, before rental end |
| `tla_fdn_value_head/wdl@66901` | `0c2590dd6220` | 228 (metrics) | 225 (`save-00000067`) | 0, 100, 200 | ~$0.80, before rental end |
| `tla_fdn_value_head/scalar@66902` | `0c2590dd6220` | 1 (launcher) | None delivered | 0 | ~$0.01, cancelled |
| `tla_fdn_value_head/wdl@66902` | `0c2590dd6220` | Not started | None | None | No machine acquired |

Etude's Colab provider confirmed at 15:11 UTC on December 4 that neither training rental was assigned and the account had zero active assignments. The last R2 session output arrived at 14:26 UTC. Final launcher costs and the exact remaining balance under the $6.00 experiment ceiling are unknown while the Etude server on `mini-r2` is offline. Owned evaluation on `mini-r2` has $0.00 rental cost.

### Dated change log

- **2026-12-04 03:51 UTC.** Committed the finding design before scoring (`0c2590dd62201186b45606f6e008ee0dbcfb3ed3`). The declared teacher is joint `fdn-tla@40902` raw u800. The calibration collector comes from commit `1a9d996c4eec333ce17bed6cb7974303554e804c`.
- **2026-12-04 04:30 UTC.** After HTTP 503 refusals on L4 and G4 (launches `16030c581c7c` and `e1f339d7e9bb`), queued launch `04664203e9b9` obtained L4 `24309869120d` for both seed 66901 arms.
- **2026-12-04 12:43 UTC.** Etude placed both explicit seed 66901 resumes together on L4 `3ea93a3c5d94`. Each retained its run ID, frozen revision, target, and cumulative dollar limit. Increased the job time allowance to 12 hours after both runs reached the first five-hour limit at update 169.
- **2026-12-04 12:44 UTC.** G4 refused immediate placement of seed 66902 (launch `ff058a4946e7`, HTTP 503). Neither run started on that placement.
- **2026-12-04 12:53 UTC.** After Etude declined immediate L4 launch `e0a9183fb63c` as busy, it queued both seed 66902 arms on the frozen commit. Both seed 66901 arms reported the restored u169 clock. Etude showed $6.00 committed against the $6.00 cap. A pass of `etude eval` on `mini-r2` found zero eligible evaluations.
- **2026-12-04 12:56 UTC.** Queue admission `924d97f82c79` put `scalar@66902` in the third slot alongside seed 66901. Colab refused both attempts to allocate `wdl@66902` a separate L4. Requested a stop for `scalar@66902` and cancelled the `wdl@66902` queue so the replicate can use a shared L4 after seed 66901. The brief third-slot allocation affects both seed 66901 arms.
- **2026-12-04 14:05 UTC.** Both u200 raw checkpoint records were available for seed 66901. The owned evaluator started `value-head-fdn-66901-u200` and `value-head-tla-66901-u200` (320 deal matches, 1,280 games). Its SSH connection dropped after reporting 2/160 FDN deal matches, and both its LAN address and the Etude server on the same machine became unreachable. R2 still showed the Colab trainers advancing.
- **2026-12-04 15:11 UTC.** Colab confirmed both rentals had ended. R2 held the seed 66901 rolling saves at u233 and u225 and zero evaluation runs. Both LAN and Tailscale access to the Etude server and owned evaluator remained unavailable.

### Training ledgers, numerical health, failed-game replays, and action cutoffs

**Numerical health:** Every delivered update row on seed 66901 (updates 1–235 for `scalar@66901`, updates 1–228 for `wdl@66901`) reported `0.0` across `numerical/nonfinite_count`, `numerical/rejected_steps`, `numerical/skipped_steps`, `numerical/legal_underflow_count`, and `numerical/empty_actor_batch`. `scalar@66902` delivered no numerical-health rows. Both seed 66901 runs recorded `stored_outcome.state = "stopped"` with `dropped = 0`, `incomplete = 0`.

**Game-attempt ledgers and deterministic replays:** Across all five delivered attempt ledgers, **127,279 games completed** and **44 failed with `resource_limit`** (0.035%):

| Run | Ledger segment | Completed games | Resource-limit failures | Replays matched (binding, decision, error) |
| --- | --- | ---: | ---: | ---: |
| `scalar@66901` | Initial rental (`u0 → u169`) | 46,148 | 17 | 17 / 17 |
| `scalar@66901` | Resume (`attempts-0001`) | 18,465 | 6 | 6 / 6 |
| `wdl@66901` | Initial rental (`u0 → u169`) | 46,107 | 15 | 15 / 15 |
| `wdl@66901` | Resume (`attempts-0001`) | 16,301 | 5 | 5 / 5 |
| `scalar@66902` | Cancelled third-slot attempt (`attempts-0000`) | 258 | 1 | 1 / 1 |
| **Total** | | **127,279** | **44** | **44 / 44** |

- Failure causes: **38** exceeded 96 permanents on one side (`agent_permanents` or `opponent_permanents > 96`, tracked in [MTG-548](loopflow://manabot/task/MTG-548)) and **6** exceeded 32 stack objects (`stack 33 > 32`, tracked in [MTG-584](loopflow://manabot/task/MTG-584)).
- All 44 reproduced deterministically on the frozen source (`matches_binding`, `at_retained_failure`, and `matches_error` all `true`); the first 32 were replayed on `mini-r2` and the remaining 12 locally after `mini-r2` went offline. Published files retain each seed, matchup, original action prefix, final frame, and reconstructed revision-bound Commands.
- The original `wdl@66901` log recorded an HTTP 400 during final transfer of its first game-attempt ledger, but the R2 object was readable in full and contained 46,107 completed games (matching the saved game counter exactly) plus 15 failures.

**First-legal action cutoffs:**

| Run | Retained cutoff file | Window (s) | Decisions | Overflows | Dropped actions | Overflow kinds |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `scalar@66901` | `action-cutoff-4f25e5af88174deea4ae6844734a3d6e.json` | 17,552.7 | 7,020,211 | 1 | 4 | ChooseTarget (1) |
| `scalar@66901` | `action-cutoff-3f1363dc29744759b6f19260de1e1e92.json` | 67.8 | 41,904 | 32 | 123 | Priority (28), LookAndSelect (3), ChooseTarget (1) |
| `wdl@66901` | `action-cutoff-3daa7413cb4a437db247affec7630ce7.json` | 17,694.6 | 7,116,103 | 2 | 9 | DeclareBlocker (2) |

### Published artifacts and checkpoint digests

All 22 result files under `experiments/data/tla_fdn_value_head/` are uploaded to the artifact store and verified against [`experiments/data.manifest.json`](../data.manifest.json). Fetch them with:

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/tla_fdn_value_head
```

| Artifact | Trainable params / architecture identity | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `scalar@66901/00000200-raw.safetensors` | `25,348,226` / `6cbf5c0078dd...` | 113,208,466 | `8582b54e459a267fa4888f7f5d3a3544a3bc5e434eba28b9c79fd4873a288115` |
| `wdl@66901/00000200-raw.safetensors` | `25,348,996` / `90c847e32025...` | 113,211,554 | `49f97a20410bb0487e0af5dd5fb43f56f5423ed3e83a794096cbe6a9f56d7c74` |

### Recovery and diagnostic commands

When `mini-r2` recovers, inspect its existing evaluation process and local Etude records under `/var/folders/9y/l3mpfvy16wg4yfxlrv7l72000000gp/T/mtg669-eval.ogTWy41BXd` before retrying matches or launching additional rentals. Fetch the two manifest corpora and set the experiment ceiling before launching with Etude SDK 0.5.3. Submit paired arms to `--rent colab-l4-4x-s3` (or `colab-g4-s8` if quoted within the same ceiling), keeping both arms of a seed on the same hardware class and each run within its $1.50 cumulative allowance.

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
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$diagnostic_dir" uv run --extra mlx python -m experiments.tla_fdn_value_head "$CHECKPOINT" "$SET" "$OUTPUT"
rm "$diagnostic_dir/value_calibration.py"
rmdir "$diagnostic_dir"
```
