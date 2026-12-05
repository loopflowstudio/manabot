# Jace S2 versus magnetic-mirror search on open-deck TLA

Does Jace S2 improve replay-verified game score over Quick flat mirror and the confidence-skipped full mirror tree on the same frozen policy, first at their default allocations and then at equal mean wall seconds per decision? This finding compares both searches directly and against the sampled raw policy. The strongest confound is that a search changes which decisions it reaches and skips. Time every arm on identical positions before the duel, then report mean, median, p95 and whole-game time on the trajectories each actually plays. The primary checkpoint is width 64, training seed 40902, update 1000, fp32. Width 384 uses seed 65501, update 800, compact CUDA bf16. Each width has one training seed. The interval measures uncertainty across deals for that checkpoint. All stages, starts and retries share **one USD 20 Etude ceiling**.

## Predictions and decision

- On the fixed width-64 roots, vector S2 will use at most 75% of serial S2's mean wall time, with identical root choices, probe expansions and simulated Command counts. A larger time ratio misses the speed prediction. A choice or work mismatch invalidates a pure stepping-speed interpretation. Inspect per-offer values, world seeds, and the first divergent ply on a mismatch.
- At default allocations, vector S2 will score at least 55% against Quick. At equal decision time I predict the full mirror tree will score at least 55% against S2. An observed score below its prediction misses it. A whole-deal 95% upper bound below 55% rules that advantage out for these deals.
- Prefer the candidate for this checkpoint if its fresh matched-time direct interval clears 50%, its score against raw supports the same direction, and its p95 and whole-game time fit the incumbent's measured cost. A win only at the larger default allocation buys strength at the reported additional seconds per game. An interval spanning parity, a failed time match or contradictory raw results leaves the standing recipe in place. Widths are reported independently.

The original mirror result found +12.5 to +17.4 points against sampled play on w13 as world count increased. On the hosted TLA checkpoint loose beta scored 70.8% against raw and beta 1 scored 62.5%, with the paired difference spanning zero. MTG-720's unfiltered tree then beat flat directly at 28/48 and scored 25/48 against raw. These observations motivate separate direct and common-opponent readouts. [Mirror study](search-mirror.md) · [TLA budget sweep](search_sweep.md) · [MTG-720 results at their frozen revision](https://github.com/loopflowstudio/manabot/blob/ac57a0f62278e96536a9421ea9163c60a7641bc4/experiments/reports/search_filtering.md)

## Search settings

Every seat uses its checkpoint's acting-view policy and critic. Both decks are disclosed. Every searched offer gets the same equally weighted physical worlds drawn from the chooser's information. Native forced choices are skipped. Terminal wins, draws and losses take precedence over cutoff values. The S2 comparison transfers the algorithm onto Manabot's policy and world sampler. Its reference is [Jace PR 45](https://github.com/RyanSaxe/jace/pull/45/files/47c5021c3b70149e9ffe7649f403459fb645a4fc).

| Arm | Allocation and decision |
|---|---|
| Raw | One forward and a seeded policy sample. |
| Quick flat | 16 worlds per retained offer, 1% root prior floor, horizon 12, stochastic policy tail, signed critic, α = 0.02, β = 1 and sampled mirror target. |
| Full mirror | MTG-720's two worlds, 114-Command confirmation allocation, depth limit 24, complete sibling groups, per-world mirror backups and sampled root. Add the same ≥0.98 confidence skip as S2. |
| S2 | Skip at max prior ≥0.98. Otherwise search every legal root offer. Two internal split plies, four leaves per (world, root offer), strict p > 0.5/N with argmax retained. At a split cap keep highest priors first, execute survivors in native order. Reuse the parent for the first child and advance single survivors in place. Argmax tail to Command 24 including the root. Back up max at hero nodes and opponent-prior-weighted mean at opponent nodes. Average worlds in hero win-probability units. Choose the maximum Q + α log p, α = 0, breaking ties by prior then native index. |
| S2 probe | Default first four of 16 worlds. Add the remaining worlds if the provisional move changes policy top-1, max prior <0.90, or the top-two Q gap is <0.05 in win-probability units. Keep the first four in the final mean. |

Serial S2 steps individual native environments with exact snapshot restores and batches the live policy rows per ply. Vector S2 uses native vector slots and the same split order, reseeding, policies, backup and stopping rule. Both use the same compact evaluator on each host. A failed branch or replay invalidates the match and retains its evidence.

## Timing, screening and confirmation

1. On mini-r2 use held-out deal indices 28–31 for width-64 calibration and screening. Use the same indices for champion CUDA timing. Play raw against raw for calibration. On every sixteenth decision in each leg run all four default searches on the same position with the same seed, rotating their order. Warm inference before timing. Include root inference, skips, sampling, stepping, backups and root selection. Record per-root timings, work and S2 values. Report skip rate, total simulated Commands per decision-second, rows per forward call, and replay-verified games per elapsed worker hour (four games divided by each match’s wall time) in actual games against raw. Show host and precision for each table.
2. Screen on those four deals. Play both S2 executors, Quick and full mirror against raw. In separate width-64 games change one setting at a time. For flat, move from β = 1 to 0.02, then from sampling to root argmax, then from sampled to argmax tail. For S2, compare two split plies to a straight argmax tail at identical horizon and probe, minimax opponent backup, mirror backups at each chooser versus expectimax with the probe disabled in both arms, light α = 0.02, min-p (0.1 of maximum), nucleus (0.95 mass), and probe off. Pair each diagnostic with its immediate control. These are exploratory explanations. The S2-minus-no-split contrast measures the contribution of selective splitting plus backup under fixed tail and root settings.
3. Predefine rare roots as at least three legal offers, max prior <0.98 and at least one offer below 0.01. Report counts, sub-1% action selection and policy-top-1 overrides there alongside overall game score. Report terminal game score for legs encountering such a root with the denominator and the trajectory-selection caveat. An empty bucket supplies no estimate.
4. Freeze the best Manabot opponent by mean direct screen score against default S2 among Quick, loose-beta flat and full mirror, ties favoring full mirror then Quick. Keep default S2 for confirmation. For matched cost, hold the selected opponent fixed and time S2 with different whole world counts on the same raw positions. Try 1, 2, 4, 8, 16 initially. If needed, double above 16 or increase the opponent's allocation when one S2 world already exceeds the target. Refine by interpolation between measured points and retime. Select the closest measured mean-time ratio inside [0.90, 1.10], breaking ties toward less work. Record both allocations and host before opening fresh outcomes. Recalibrate on each hardware/width; a missed band is an unequal-cost result.
5. Use 24 fresh held-out deals (indices 64–87), each with both decks crossed with both seats, **96 games per duel**. Run default S2 against Quick and the selected opponent, matched S2 against the selected opponent, and both matched arms against raw. Collapse identical settings. The primary estimate is the mean of the 24 matched direct deal scores (win 1, draw ½, loss 0). Use 10,000 bootstrap resamples of whole four-leg deals (seed 756), sharing indices for paired differences against raw. Report wins/draws/losses, completed and scheduled blocks, the realized decision-time ratio and game time including replay. Retain failed deals and withhold the planned complete-panel claim if any block is missing. Width-384 timing comes first on shared RunPod CUDA; repeat the headline matched duel on the same 24 indices only if measured throughput and remaining launcher funds cover it. No training or post-score extension.

## Etude declaration

Use `experiments/jace_vs_manabot_search.py` at the committed revision. The declaration starts with `JACE_PHASE=timing`, `JACE_WIDTH=64`, and `JACE_BACKEND=mlx` on mini-r2. Set the phase to `screen` for the four-deal game comparisons. For `calibration`, set `JACE_OPPONENT` to the selected `tree`, `quick` or `loose` and `JACE_WORLDS` to the comma-separated S2 world counts to time. An opponent suffix such as `tree@160` sets a tree Command allocation; a flat suffix sets worlds per retained offer. For `confirmation`, supply one measured S2 world count and the matched opponent. A host change requires another timing and calibration pass on that host. Use `JACE_WIDTH=384 JACE_BACKEND=cuda` for the champion. Both widths use compact eager inference to keep compilation outside the comparison. Launch each phase with the same experiment-wide `--max-usd 20`. Each result carries the per-decision readings and four native game records.

Before scoring, a one-world width-64 check on the seed-42 turn-three fixture gave matching serial and vector values on all four offers (absolute tolerance 1e-5), the same selected offer, two splits and 142 Commands apiece. With uniform priors the same fixture exercised nine splits and 367 Commands in both executors. At one split ply an independent scalar traversal matched both expectimax and minimax values. Four short basic-land fixture legs passed native capture and replay. These are implementation checks.

## Run record

| Stage | Frozen revision | Etude run | Placement | Coverage |
|---|---|---|---|---|
| Width-64 common-position timing | `807d5bde42b0e77f2a976056ec52d57a9725aa58` | `jace_vs_manabot_search/evals-2e687ef85508` | owned mini-r2, MLX fp32 | 4 deals scheduled (seeds 40928–40931), 4 crossed games each |
| Width-384 common-position timing | `807d5bde42b0e77f2a976056ec52d57a9725aa58` | `jace_vs_manabot_search/evals-84291e8ae0f5` | shared RunPod L40S, CUDA bf16 | Same 4 deals and seatings |
| Width-384 searches against raw | `807d5bde42b0e77f2a976056ec52d57a9725aa58` | `jace_vs_manabot_search/evals-9ca1f024ea80` | shared RunPod L40S, CUDA bf16 | 4 search arms × 4 deals × 4 games scheduled |
| Width-64 screening | `627908dfb3caa7f6355f2e9c8c589c7e6d024413` | `jace_vs_manabot_search/evals-8ec0a7341d0e` | owned mini-r2, MLX fp32 | 17 pairings × 4 deals × 4 games scheduled after timing |
| Width-64 mirror-backup retry | `72fad6a4786c1387a2d39e421d19e0802ce1186d` | `jace_vs_manabot_search/evals-e865289d38c8` | owned mini-r2, MLX fp32 | Only mirror-backup versus no-probe, seed 40931; cancelled before start |
| Width-64 mirror-backup retry | `d6fd661dcaf6a30d7c9ef1bce58df65067d29c04` | `jace_vs_manabot_search/evals-e1a8eaa717ce` | owned mini-r2, MLX fp32 | Mirror-backup versus no-probe; only seed 40930 played |
| Width-64 mirror-backup retry | `577a54681351a20d495e838545a6c8834288f214` | `jace_vs_manabot_search/evals-e865289d38c8-2` | owned mini-r2, MLX fp32 | Mirror-backup versus no-probe, seed 40931 |
| Width-64 calibration against loose flat | `e10ef1ea37d512d228298e5a56ace6e7fc543e66` | `jace_vs_manabot_search/evals-7a3e01cc60e2` | owned mini-r2, MLX fp32 | Raw vs raw on deals 28–31; loose and S2 at 1, 2, 4, 8, 16 worlds timed |

2026-12-05 05:55 UTC — Etude admitted the timing run under the stored USD 20 experiment limit. The launcher reported it queued for mini-r2. Both checkpoint objects were present in R2 at their declared sizes before submission.

2026-12-05 06:17 UTC — Etude admitted width-384 timing on `rp-l40s-s6-83c21c387e3f` while the Mini was occupied. The worker verified the 106,746,778-byte update-800 checkpoint and the 17,321,701-byte pool corpus before setup.

2026-12-05 — Width-64 screening retained a failed mirror-backup decision on seed 40931 after 246 Commands. Replaying the prefix with chooser 1, search seed 7275429957265654409 and 16 worlds reproduced a hero win probability of 1.0000000000000002. Dividing by the sum of the floating-point mirror weights during backup gave Q = [1, 1] on the same root, with 32 splits and 864 simulated Commands. The finite and range checks still apply. The corrected declaration can select the failed seating with `JACE_RETRY_SEATINGS='mirror-backup vs no-probe deal 31'`. The original Command record is in `experiments/data/jace_vs_manabot_search/failures/40931-mirror-backup.jsonl`. [Implementation and reproducer](loopflow://manabot/task/MTG-756)

2026-12-05 10:00 UTC — The width-64 screen also failed mirror-backup versus no-probe on seed 40930 with the same out-of-range S2 value. Etude removed the attempt directory before its Command record was copied, so only the 40931 record is retained. The queued seed-40931 retry was cancelled before it started and both seatings were requeued together from a revision with the same scoring sources as the fix.

### Width-64 common-position timing

On mini-r2 (Apple M1, MLX fp32), vector S2 reduced mean decision time by **10.1%**, missing the predicted 25% reduction. The serial and vector searches agreed on all 178 choices, probe sizes, split counts and simulated Command counts. Their largest absolute Q difference across 206 paired offers was 5.96 × 10⁻⁸. Default vector S2 took 4.25 times Quick's mean decision time and 11.00 times the full tree's.

| Search | Mean s | Median s | p95 s | Skipped / 178 | Simulated Commands/s | Forward rows/call |
|---|---:|---:|---:|---:|---:|---:|
| Serial S2 | 0.270 | 0.0039 | 1.137 | 112 | 3,235 | 47.6 |
| Vector S2 | 0.243 | 0.0038 | 0.985 | 112 | 3,597 | 47.6 |
| Quick flat | 0.057 | 0.0039 | 0.174 | 106 | 3,116 | 31.0 |
| Full mirror | 0.022 | 0.0039 | 0.072 | 112 | 1,909 | 17.4 |

The width-64 timing run finished all four deals and 16 replay-verified games for **USD 0.00** on the owned Mini. All 712 timed choices and 2,702 played decisions had finite latency and prior readings. All replay digests matched the archived bytes. Fetch the measurements and game records with `uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-2e687ef85508.zip`.

### Width-384 common-position timing

The four scheduled deals produced 16 replay-verified raw-versus-raw games and 190 common timing roots on the L40S. Vector S2 took 95.3% of serial S2's mean decision time. They agreed on every selected offer, probe size, split count and simulated Command count. All 278 paired offer values agreed exactly. Default vector S2 took 3.08 times Quick's mean time and 7.09 times the full tree's. These roots measure decision cost. The games against raw measure strength and throughput separately.

| Search | Mean s | Median s | p95 s | Skipped / 190 | Simulated Commands/s | Forward rows/call |
|---|---:|---:|---:|---:|---:|---:|
| Serial S2 | 0.665 | 0.030 | 2.281 | 118 | 1,201 | 45.5 |
| Vector S2 | 0.633 | 0.030 | 1.986 | 118 | 1,260 | 45.5 |
| Quick flat | 0.206 | 0.030 | 0.502 | 112 | 1,072 | 38.1 |
| Full mirror | 0.089 | 0.030 | 0.232 | 118 | 470 | 17.7 |

All 760 timed choices and 2,876 played decisions had finite latency and prior readings. The 16 retained replay digests match both seats' result rows and the archived game bytes. Etude reported **approximately USD 0.16** for the run and confirmed deletion of its rental at 06:26 UTC. Fetch the measurements, schedule and native replays with `uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-84291e8ae0f5.zip`.

### Width-384 screening against raw

At default allocations on the four screening deals, Quick won 11/16 games, full mirror won 9/16 and both S2 executors won 8/16. Vector and serial S2 agreed on all 1,493 search decisions. Vector S2 selected a sub-1% offer on 76 of 301 rare roots and overrode policy top-1 on 174. Quick's 1% root floor excluded those offers. The fresh direct duel is the test of comparative strength.

| Search | W/D/L | Mean / median / p95 s per search decision | Skipped / decisions | Commands/s | Rows/call | Mean s/game incl. replay | Verified games/worker h |
|---|---|---|---:|---:|---:|---:|---:|
| Serial S2 | 8/0/8 | 0.812 / 0.030 / 2.059 | 772/1,493 | 1,128 | 40.3 | 78.83 | 45.4 |
| Vector S2 | 8/0/8 | 0.802 / 0.031 / 1.950 | 772/1,493 | 1,143 | 40.3 | 77.90 | 45.9 |
| Quick flat | 11/0/5 | 0.219 / 0.030 / 0.476 | 791/1,478 | 970 | 32.8 | 23.02 | 150.2 |
| Full mirror | 9/0/7 | 0.099 / 0.031 / 0.225 | 778/1,367 | 491 | 18.4 | 11.36 | 304.6 |

Quick overrode policy top-1 on 50/274 rare roots and chose a sub-1% offer on 0/274. Full mirror did so on 49/252 and 1/252 respectively. Each arm encountered a rare root in all 16 of its games, so score conditional on encountering one equals its overall screening score here. These counts describe the trajectories each arm reached.

All 16 scheduled four-game blocks finished at the declared update-800 checkpoint. All 64 replays matched their digests and all decision times and prior readings were finite. The launcher reported **approximately USD 0.97** for the screen. Rental `rp-l40s-s6-3f1fb04f233a` ended at 07:22 UTC. Fetch the game records and per-decision tables with `uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-9ca1f024ea80.zip`.

### Width-64 screening

On the four screening deals, default S2 won 13/16 against raw, Quick and the full mirror tree, and 9/16 against loose-beta flat. Quick won 9/16 against raw and the full tree won 8/16. Loose flat scored best against S2 among the three mirror searches (7/16 compared with 3/16 for Quick and the tree), so it is the matched-cost opponent for calibration and confirmation. These 16-game screens choose the opponent and do not estimate strength.

| Pairing (row seat first) | W/D/L | Row mean s/decision | Opponent mean s/decision | Mean s/game incl. replay |
|---|---|---:|---:|---:|
| Serial S2 vs raw | 13/0/3 | 0.335 | 0.004 | 29.0 |
| Vector S2 vs raw | 13/0/3 | 0.297 | 0.004 | 25.5 |
| Quick vs raw | 9/0/7 | 0.069 | 0.004 | 6.0 |
| Full tree vs raw | 8/0/8 | 0.027 | 0.004 | 2.5 |
| S2 vs Quick | 13/0/3 | 0.285 | 0.069 | 32.2 |
| S2 vs loose flat | 9/0/7 | 0.345 | 0.074 | 32.2 |
| S2 vs full tree | 13/0/3 | 0.304 | 0.028 | 29.3 |

Diagnostics paired with their immediate controls, scored for the row arm. These are exploratory explanations from 16 games each.

| Contrast | Row W/D/L |
|---|---|
| S2 vs straight argmax tail (no splits) | 8/0/8 |
| S2 vs minimax opponent backup | 11/0/5 |
| S2 vs light α = 0.02 | 8/0/8 |
| S2 vs min-p 0.1 | 10/0/6 |
| S2 vs nucleus 0.95 | 7/0/9 |
| S2 vs probe off | 8/0/8 |
| Loose β = 0.02 vs Quick β = 1 | 9/0/7 |
| Root argmax vs loose sampled root | 8/0/8 |
| Argmax tail vs root argmax | 7/0/9 |
| Mirror backups vs expectimax, probe off | 6/0/6 on 12 games; deal 31 in retry |

On rare roots, S2 selected a sub-1% offer on 90 of 254 against raw and overrode policy top-1 on 164; Quick and the tree selected sub-1% offers on 0/194 and 1/206. Every leg reached a rare root, so conditional rare-root score equals the overall score.

66 of 68 scheduled blocks finished at update 1000. All 264 replays matched their digests, and every decision time and prior reading was finite. The run cost **USD 0.00** on the owned Mini. Fetch the game records and per-decision tables with `uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-8ec0a7341d0e.zip`.

2026-12-05 14:00 UTC — Retry `evals-e1a8eaa717ce` played only the seed-40930 seating: mirror backups won 3/4, all four replays verified, 0.207 s mean decision time, USD 0.00. The seed-40931 seating was requeued alone. Fetch with `uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-e1a8eaa717ce.zip`.
