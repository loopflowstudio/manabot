# Does exact-quota self-play learn more in the same training time?

**Finding design.** Should the standing stabilized `tla-v3` recipe switch from `complete-games` to `exact-quota` at its current 64 transitions? Train fresh policies with each closure on independent seeds 40901 and 40902, pairing arms within seed. Measure policy-only game outcomes head to head at matched active training time and at update 800, and against `native-v4` on the same 160 held-out deals per set with both seats and decks crossed. The main confound is exposure. At 256 streams, exact quota always collects 16,384 learner decisions per update, whereas the control finishes its games after reaching the floor. This also changes Adam steps per update and the number of terminal rewards available to the critic. The whole experiment has a $25 ceiling including retries, with evaluation on owned `mini-r2`.

**Prediction.** I expect exact quota to reach u800 at least 25% sooner, score about 48% head to head at u800 and about 53% at matched active time. A pooled equal-time score at or below 50% would refute the predicted strength advantage. The prior error-free L4 measurement found 1,260 versus 1,078 collection decisions/s at this width. It used a quota of 186 and measured five updates from fresh weights. [Collection throughput report](collection_overlap.md)

## Training and clocks

Both arms use the standing w384l8, bf16 CUDA, one epoch, 256-row minibatches, 2,048 facts and 4,000-update rate schedule. Each seat independently chooses TLA or FDN with probability ½ and draws uniformly from the playable training pools in that set (7,859 TLA and 14,899 FDN). Both start with fresh weights, synchronous resets and the standing recipe’s unassisted self-play. Only the closure setting differs. The two MEDIUM seeds per arm run to u800 and save raw policies every 100 updates. Each seed has a $6 training cap.

For each seed, use the shorter arm’s u800 `training_seconds` (active collection plus learning) and the nearest positive checkpoint on the other arm, choosing the earlier save on a tie. Show both updates, seconds and the relative mismatch. The standing 15% tolerance bounds the checkpoint spacing. A missing clock, an unmatched endpoint, or a material difference in GPU class or packing leaves that seed without a decision-grade time comparison. Read both seeds even when one contradicts the other. Show cumulative learner decisions, completed games and Adam steps at each endpoint, with rows/second and the launcher's cost.

## Game outcomes and training diagnostics

- At u100, play both arms against `native-v4` on the first 32 held-out deals of each set. At both final clocks, play the paired arms against each other and each policy against `native-v4` on deals 1–160 in each set. Reuse identical checkpoint matchups across clocks. The deal worker crosses the two decks and play/draw in four games. Show TLA and FDN separately, with one score per training seed, plus an equally weighted mean over seeds and sets.
- Score wins as 1, draws as ½ and losses as 0. Report wins/draws/losses, scheduled and complete four-game deals, and missing legs. Estimate uncertainty conditional on these two trained seed pairs by resampling whole deal indices within each set, keeping the same draw across seeds and arms. Report both seed estimates to show training variation. Evaluate all scheduled deals on the same owned backend/device before publishing.
- Compare u1 with u2–10 and u11–50 for each seed. Record completed games, the fraction of seat trajectories ending in a bootstrap, value-target spread, value loss and rejected/nonfinite steps. Initial cuts are expected with synchronized openings. A near-total reliance on bootstraps at u1 followed by normal target spread and losses in both seeds would suggest a transient. Persistent critic instability or weak u100 play in both seeds would justify a separate staggered-reset comparison. This run measures the symptom and cannot establish the effect of staggering.
- Use the existing two-offer attack and block probes every five updates. Over u751–800 report each kind’s sampled positions, gap, saturation (absolute declare/decline log odds above 9.2) and gap shifts when friendly creatures become 0/1 or 9/9 or opposing creatures become tapped 0/1 or untapped 9/9. Compare with the paired control and the standing numerical and memory guards. [Standing guards](../../docs/experiments.md#objective-and-guards)

A clean equal-time advantage on both seeds, with the pooled deal interval above even and compatible strength on each holdout, favors promotion. Check the equal-update matchup, native-v4 scores, critic behavior and combat probes for regressions. Faster collection alone, a loss on one set or seed, or an apparent advantage plausibly explained by clock mismatch favors keeping complete games. An inconclusive screen leaves the choice open.

## Placement

Use `colab-g4-s8` if available, then `colab-l4-4x-s2` with at most two concurrent runs per L4. Open slots on an already-rented `rp-pro6000-s8` are also eligible. Match hardware and occupancy within seed pairs and record changes over their active windows. Set the aggregate Etude limit to $25. Select the training jobs by name for GPU launches, using `--hours` to fit a rental window within the per-seed cap, and use `--stage evaluate --pool mini-r2` for scoring. Finish the evaluations before publishing the report.

## Run log

- 2026-12-04 UTC — The shared Etude database requires launcher 0.5.3. Used that version for submission with the $25 experiment limit and training revision `089437cc159e003258597bbe0aafb55b57c08b4d`. [Locked launcher compatibility](loopflow://manabot/task/6122bc)
- 2026-12-04 UTC — Colab refused the G4 allocation (HTTP 503). Etude confirmed no machine was acquired. Used the two-slot L4 queue with a 30-hour requested window and the original $6 cap per learner.

Etude admitted these four run IDs at the revision above. At 19:02 UTC, two had reached setup and two were waiting for Colab capacity.

| Etude run ID | Initial placement |
| --- | --- |
| `tla_batch_closure/exact-quota@40901` | L4 `colab-l4-4x-s2-04298059f100` |
| `tla_batch_closure/complete-games@40902` | Same L4, after the second slot opened |
| `tla_batch_closure/exact-quota@40902` | Queued |
| `tla_batch_closure/complete-games@40901` | Queued |

- 2026-12-04 UTC — At the first u100 checkpoint, Etude 0.5.3 rejected the duplicate tournament name in `_eval_job` before scoring. Removed the redundant argument. Both SDK versions declared the same 32 TLA and 32 FDN deals for `exact-quota@40901`. [Launcher compatibility Task](loopflow://manabot/task/6122bc)
- 2026-12-04 UTC — Etude queued `tla_batch_closure/evals-35552c5bc0b9` on owned `mini-r2` from scoring revision `e0c68a6a2e`. Seed 40902's exact-quota learner started on two-slot L4 `colab-l4-4x-s2-b9eb8d249180`, sharing with `tla_fdn_champion/w384l8@65501`.
- 2026-12-04 UTC — Released each u800 policy's two 160-deal native-v4 evaluations when that policy is saved. An offline comparison found identical tournament declarations once both arms were available, including the matched-time matchup.

At u1 each exact-quota seed completed four games. The bootstrap fractions were 98.46% (40901) and 98.46% (40902), with value-target standard deviations of 0.100 and 0.093, respectively. The first complete-games seed to reach u1 (40902) completed 259 games, with a zero bootstrap fraction and a target standard deviation of 0.189. The u100 held-out scores appear below.

- 2026-12-04 UTC — Colab returned HTTP 500 during creation of session `3ae718653764` for `complete-games@40901`. Etude retained the unconfirmed allocation without a worker or observed CU rate. On Dec 5, requested cancellation and cleanup of this allocation. Etude still held the claim at 00:05 UTC. [Etude rental safeguards](loopflow://etude/task/1921b4)

- 2026-12-05 UTC — Released equal-time scoring once one arm finishes and the other has delivered every scheduled save through its first checkpoint at or past that clock. At that point the nearest checkpoint and the 15% tolerance have the same result as at run end. Equal-update scoring still uses both u800 policies.

- 2026-12-05 UTC — Etude queued both u800 policies against native-v4 on `mini-r2`: `tla_batch_closure/evals-9ee65aacf224` at `4514c85dfd12` for seed 40901 and `tla_batch_closure/evals-c71703a2937e` at `ee265926b8b5` for seed 40902. Each schedules 160 TLA and 160 FDN deals.

- 2026-12-05 05:50 UTC — Colab's assignment lookup on the Etude controller found no runtime for the cancelled 40901 control request `3ae718653764`. The same lookup found the live 40902 control on `04298059f100`. Etude still held the 40901 attempt with a December 6 05:49 UTC rental deadline. Its launcher cost is unknown. [Etude rental safeguards](loopflow://etude/task/1921b4)

- 2026-12-05 11:40 UTC — `complete-games@40902` reached u800. Etude queued the equal-update matchup and the control's two u800 native-v4 evaluations on `mini-r2` as `tla_batch_closure/evals-d13e35cc0f99` at `bc650b2e748b`, with 160 TLA and 160 FDN deals each. The control's L4 slot was released; the machine stays rented for `tla_ema_warmup/w384l8@40902`.

- 2026-12-05 14:10 UTC — Asked Etude to cancel `complete-games@40901` again and to terminate `colab-l4-4x-s2-3ae718653764`, so the control could resume on the free slot of `colab-l4-4x-s2-04298059f100`. Etude refused termination while the run holds the machine and refused the resume because the attempt is still allocated. Etude 0.5.3 releases an unconfirmed rental only at its deadline (December 6 05:49 UTC). Committed spending was ~$9.26 of $25. [Etude rental safeguards](loopflow://etude/task/1921b4)

## Completed runs

Run IDs below have the prefix `tla_batch_closure/`. Each u100 evaluation used Torch/MPS float32 on owned `mini-r2`. Each set contributed 32 complete four-game deals with zero draws or missing legs. The six published u100 score files under `experiments/data/mtg691/evaluations/` retain one row per game with its deal, score and execution receipt. [Data manifest](../data.manifest.json)

| Run ID | Revision | Outcome | Launcher cost |
| --- | --- | --- | ---: |
| `exact-quota@40901` | `089437cc159e` | u800 in 16,975.82 active seconds, 13,107,200 learner decisions, 86,565 completed games, 12,918 Adam steps | ~$0.47 as of 00:05 UTC on Dec 5 |
| `exact-quota@40902` | `089437cc159e` | u800 in 15,286.39 active seconds, 13,107,200 learner decisions, 84,958 completed games, 12,941 Adam steps. Etude confirmed its shared L4 ended at 01:33 UTC on Dec 5 | ~$0.73 |
| `complete-games@40902` | `089437cc159e` | u800 in 58,668.88 active seconds, 34,224,771 learner decisions, 216,132 completed games, 33,817 Adam steps | ~$1.13 |
| `evals-35552c5bc0b9` | `e0c68a6a2e57` | Exact quota 40901 u100 vs native-v4. TLA 14 wins / 114 losses, FDN 22 / 106 | $0.00 |
| `evals-a8bb569daceb` | `25e25309dc7b` | Exact quota 40902 u100 vs native-v4. TLA 22 wins / 106 losses, FDN 20 / 108 | $0.00 |
| `evals-c71703a2937e` | `ee265926b8b5` | Exact quota 40902 u800 vs native-v4. TLA 243 wins / 397 losses, FDN 278 / 362 | $0.00 |
| `evals-9ee65aacf224` | `4514c85dfd12` | Exact quota 40901 u800 vs native-v4. TLA 270 wins / 370 losses, FDN 288 / 351 and one unscored leg | $0.00 |
| `evals-dfe9abc56429` | `25e25309dc7b` | Complete games 40902 u100 vs native-v4. TLA 28 wins / 100 losses, FDN 34 / 94 | $0.00 |
| `evals-4cacefcbb257` | `cde53cbc9a12` | Seed 40902 matched-time head-to-head and u200 control vs native-v4. All 640 four-game deals completed | $0.00 |

Exact-quota seed 40901 recorded zero rejected, skipped or nonfinite steps in all 800 updates. Seven games reached an observation-capacity limit. Two exceeded 96 permanents and five exceeded 32 stack objects. Together they had contributed 2,122 learner rows before failure, and the collector discarded another 183 rows. A local macOS diagnostic replay reproduced all seven recorded failure frames and errors using both the original positional action prefixes and their translated semantic Commands. The training ledgers, replay results and update metrics are in `experiments/data/mtg691/exact-quota-40901/`. [Data manifest](../data.manifest.json) · [Permanent capacity](loopflow://manabot/task/MTG-548) · [Stack capacity](loopflow://manabot/task/MTG-584)

Seed 40902 had three failed games. Two reached the permanent limit and one reached the stack limit. Those games had contributed 826 learner rows, with 142 discarded. Both replay methods reproduced the retained error and frame in all three. The published metrics and reproductions are under `experiments/data/mtg691/exact-quota-40902/`. [Data manifest](../data.manifest.json)

Across its 216,132 completed games, the 40902 complete-games control had 16 games that reached an observation-capacity limit: 15 exceeded 96 permanents and one exceeded 32 stack objects. The control discarded all 4,080 learner rows from those games. Both positional replay and replay of the 4,080 translated Commands reproduced each error at its recorded frame. The game seeds, action prefixes, Commands, update metrics and u800 policy are in `experiments/data/mtg691/complete-games-40902/`. [Data manifest](../data.manifest.json) · [Permanent capacity](loopflow://manabot/task/MTG-548) · [Stack capacity](loopflow://manabot/task/MTG-584)

The scored u100 policies and both exact-quota u800 policies are also published under the corresponding arm and seed in `experiments/data/mtg691/`. [Data manifest](../data.manifest.json)

### Opening updates

Games are totals within each window. The remaining columns are means over its updates. Both exact-quota learners completed few games on the opening update. By u11–50, the target standard deviation was approximately 0.45 on each seed and about three quarters of seat trajectories still ended in a bootstrap.

| Arm | Seed | Updates | Games | Bootstrap fraction | Target SD | Value loss |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Exact quota | 40901 | 1 | 4 | 98.46% | 0.100 | 0.056 |
| Exact quota | 40901 | 2–10 | 696 | 77.68% | 0.203 | 0.145 |
| Exact quota | 40901 | 11–50 | 3,802 | 74.01% | 0.450 | 0.079 |
| Exact quota | 40902 | 1 | 4 | 98.46% | 0.093 | 0.027 |
| Exact quota | 40902 | 2–10 | 717 | 77.22% | 0.210 | 0.054 |
| Exact quota | 40902 | 11–50 | 3,706 | 74.53% | 0.453 | 0.055 |
| Complete games | 40902 | 1 | 259 | 0% | 0.189 | 0.120 |
| Complete games | 40902 | 2–10 | 2,326 | 0% | 0.332 | 0.083 |
| Complete games | 40902 | 11–50 | 10,854 | 0% | 0.557 | 0.087 |


At u100, seed 40902's exact-quota policy scored 17.19% against native-v4 on TLA versus 21.88% for complete games. On FDN the scores were 15.63% and 26.56%. Resampling the 32 complete four-game deals within each set 10,000 times gave a paired exact-quota difference of −4.69 percentage points on TLA (95% interval −13.28 to +3.91) and −10.94 points on FDN (−18.75 to −3.13). These intervals describe deal variation for one trained pair. The second u100 control is pending.

### Final combat and numerical guards

Each combat row pools 2,560 positions from ten probes in u751–800. The gap is the declare-versus-decline log-odds difference. Each intervention column gives the change in that gap over positions where the edit applied.

| Arm | Seed | Probe | Gap | Saturation | Friendly 0/1 | Friendly 9/9 | Opposing tapped 0/1 | Opposing untapped 9/9 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact quota | 40901 | Attack | 1.27 | 1.13% | −2.60 | +4.78 | +3.76 | −2.67 |
| Exact quota | 40901 | Block | 0.65 | 3.83% | −1.82 | +2.97 | +2.02 | +1.24 |
| Exact quota | 40902 | Attack | 5.45 | 21.72% | −4.03 | +5.10 | +2.67 | −4.61 |
| Exact quota | 40902 | Block | 0.00 | 13.13% | −2.32 | +7.28 | +3.18 | +3.01 |
| Complete games | 40902 | Attack | 3.94 | 14.26% | −3.84 | +5.98 | +3.05 | −3.05 |
| Complete games | 40902 | Block | 0.32 | 5.82% | −1.90 | +5.42 | +3.26 | +1.97 |

Exact-quota seed 40902 exceeded both standing saturation references (9.3% attack and 4.6% block for v2, 15.1% and 11.1% for v1). Seed 40901 passed both. Across all 800 updates, both seeds had zero skipped, rejected or nonfinite steps. Peak RSS was 3.43 and 3.44 GiB, and peak reserved VRAM was 7.38 and 7.51 GiB, in seed order. The largest selected-action absolute log ratio was 0.0625 and 0.0683 against a 0.2 limit. The all-action means were 0.00194 and 0.00189, with maxima of 0.147 and 0.156. [Standing guards](../../docs/experiments.md#objective-and-guards)

The 40902 complete-games control reached u800 after 58,668.88 active seconds, 3.84 times its exact-quota pair's clock. At the end it reached 14.26% attack and 5.82% block saturation, above the v2 references and below the v1 references. Across all 800 updates it had zero skipped, rejected or nonfinite steps. Peak RSS was 3.79 GiB and peak reserved VRAM 7.63 GiB. The largest selected-action absolute log ratio was 0.0622, the all-action mean 0.00205 and the maximum 0.174.

Seed 40901 collected 772 learner decisions per active second through u800 and seed 40902 collected 857. Seed 40901 shared its L4 with the 40902 control from 19:01 to 23:54 UTC, starting 95 seconds before that control. Seed 40902 shared its L4 with the FDN champion throughout its run. On the control’s L4 the second slot was free for 11 minutes after 23:54, then filled by `tla_fdn_value_head/scalar@66901`.

### Matched active training time

Exact quota won 60.00% head to head against complete games for seed 40902, averaging TLA and FDN equally (95% deal-bootstrap interval 57.89–62.11%). All 320 deals finished on `mini-r2`. Exact quota trained 1,082 seconds longer, or 7.08% of its active time. The interval describes uncertainty over held-out deals for this trained pair. Seed 40901's control has yet to start.

| Holdout | Exact quota wins | Draws | Complete games wins | Complete deals | Exact quota score (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLA | 388 | 0 | 252 | 160/160 | 60.63% (57.81–63.59%) |
| FDN | 380 | 0 | 260 | 160/160 | 59.38% (56.41–62.34%) |

For seed 40902 the complete-games u300 checkpoint bracketed the exact-quota final clock. Its nearest control was u200, which ended 1,081.74 seconds earlier, a 7.08% difference relative to the longer clock. Both windows had two active learners per L4. Etude queued the head-to-head and control-versus-native evaluations in `tla_batch_closure/evals-4cacefcbb257` at `cde53cbc9a12` on owned `mini-r2`, with 160 four-game deals per set and matchup.

| Seed | Arm and update | Active seconds | Learner decisions | Completed games | Adam steps | Decisions/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 40902 | Exact quota u800 | 15,286.39 | 13,107,200 | 84,958 | 12,941 | 857.44 |
| 40902 | Complete games u200 | 14,204.65 | 7,989,637 | 54,500 | 7,900 | 562.47 |
| 40902 | Complete games u800 | 58,668.88 | 34,224,771 | 216,132 | 33,817 | 583.35 |

Against native-v4 at those clocks, exact quota scored 6.41 percentage points higher on TLA and 9.38 points higher on FDN. Each policy finished all four games on all 160 deals per set. The intervals below resample whole deals, pairing each policy's result on the same deal, and apply to seed 40902 only.

| Holdout | Exact quota u800 W/D/L | Complete games u200 W/D/L | Exact quota score | Complete games score | Paired difference (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLA | 243/0/397 | 202/0/438 | 37.97% | 31.56% | +6.41 points (+2.66 to +10.16) |
| FDN | 278/0/362 | 218/0/422 | 43.44% | 34.06% | +9.38 points (+6.09 to +12.81) |

Etude's worker on `mini-r2` retained the 1,280 u200 control game rows. All passed replay verification. The stored rows include the set, deal, match ID and game seeds in `experiments/data/mtg691/evaluations/evals-4cacefcbb257-control-u200-native-rows.json.gz`. All four matched-time tournaments have published per-game scores and Torch/MPS float32 execution receipts. [Data manifest](../data.manifest.json)

### Endpoint deal coverage

Seed 40901’s u800 policy scored 42.19% against native-v4 over 160/160 complete TLA deals. On FDN it scored 44.97% over 159/160 complete deals. The win/loss counts above include all valid legs and there were no draws. FDN deal 102, leg 2, stopped when the policy observation contained 110 permanents against its saved capacity of 96. The other three legs scored. Positional and semantic diagnostic replays reproduced the recorded frame and capacity error at action index 199. The original game journal, deal rows and 200 translated Commands are in `experiments/data/mtg691/evaluations/failures/evals-9ee65aacf224/fdn-102/`. [Data manifest](../data.manifest.json) · [Permanent capacity](loopflow://manabot/task/MTG-548)

Seed 40902’s u800 policy scored 37.97% on TLA and 43.44% on FDN against native-v4. All 160 deals in each set were complete, with zero draws and no missing legs.
