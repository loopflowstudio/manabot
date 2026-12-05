# Jace S2 versus magnetic-mirror search on open-deck TLA

**Vectorizing S2 saved less time than predicted.** Vectorizing Jace S2's selective-search frontier saved **10.1%** mean decision time on width-64 MLX (`0.243 s` vs `0.270 s`) and **4.7%** on width-384 eager CUDA (`0.633 s` vs `0.665 s`), missing the preregistered 25% cut and leaving too small a gain to justify a second executor. At default allocations, vector Jace S2 cost **4.25×** incumbent Quick flat mirror (`0.057 s`) and **11.00×** the 98%-skipped full mirror tree (`0.022 s`) on width 64, and **3.08×** Quick (`0.206 s`) and **7.09×** the full tree (`0.089 s`) on width 384.

**Loose flat mirror has already won the matched-time champion duel; keep flat mirror as the default.** On a shared Blackwell GPU (Colab G4), one-world Jace S2 matched 32-world loose flat within ±10% on common calibration positions at both widths (`1.054×` width 64, `0.977×` width 384). On fresh deals, one-world S2 lost to 32-world loose flat on the width-384 champion by **17 wins, 51 losses, and 28 missing games out of 96 scheduled** (`25.0% [17.6%, 33.8%]` on the 17 delivered deals, `−25.0` points below parity; full-panel bounds **17.7%–46.9%**, so loose flat has already won even if S2 won every missing game) at `1.255×` realized decision time (`112.2` games/worker-hour). On width 64, matched S2 scored **12 wins, 32 losses, and 52 missing out of 96** (`27.3% [15.9%, 38.6%]` on 11 deals; full-panel bounds `12.5%–66.7%`, `1.040×` realized decision time, `158.1` games/worker-hour). Even at default 16 worlds and `3.93×` latency, width-64 S2 trailed 16-world loose flat (`17–23`, 56 missing; `42.5% [27.5%, 60.0%]`), while beating incumbent Quick (`β = 1.0`) `30–10` (56 missing; `75.0% [62.5%, 87.5%]`) at `3.66×` latency. Keep Quick flat mirror as the standing search default and test `β = 0.02` vs `β = 1.0` directly in flat mirror next.

**Exploratory four-deal screens (16 games per pairing; not strength findings):** on width 64, default Jace S2 scored `13/16` against sampled play, Quick, and the full tree, and `9/16` against loose flat (`β = 0.02`). On width 384 against a common sampled opponent, Quick scored `11/16` (`150 games/h`), the full tree scored `9/16` (`305 games/h`), and both Jace S2 executors scored `8/16` (`45–46 games/h`).

## Question

Does Jace S2 improve replay-verified game score over Quick flat mirror and the confidence-skipped full mirror tree on the same frozen policy, first at their default allocations and then at equal mean wall seconds per decision? This preregistered study (`d836434e0a`) compares both searches directly and against the sampled raw policy under a **USD 20.00** cumulative Etude ceiling across all stages, starts, and retries.

The preregistration committed three predictions and decision rules before any scored run:

- **Executor speed and parity:** On fixed width-64 roots, vector Jace S2 will use at most **75%** of serial Jace S2's mean wall time (≥25% reduction) with identical root choices, probe expansions, and simulated Command counts. A larger time ratio misses the speed prediction; a choice or work mismatch invalidates a pure stepping-speed interpretation.
- **Comparative strength:** At default allocations, vector Jace S2 will score at least **55%** against Quick. At equal mean decision time, the full mirror tree will score at least **55%** against Jace S2. An observed score below its prediction misses it, and a whole-deal 95% upper bound below 55% rules that advantage out on those deals.
- **Decision rule:** Prefer a candidate for its checkpoint only if its fresh 24-deal matched-time direct 95% interval clears 50%, its score against sampled play supports the same direction, and its p95 and whole-game time fit the incumbent's measured cost. A win only at a larger default allocation buys strength at the reported additional seconds per game; an interval spanning parity, a failed time match, or contradictory scores against sampled play leaves the standing default in place. Widths are judged independently.

Prior results motivated separate direct and common-opponent readouts: the original mirror study gained `+12.5` to `+17.4` points over sampled play on w13 ([Mirror study](search-mirror.md)); on the hosted width-64 TLA policy, loose flat (`β = 0.02`) scored `70.8%` vs sampled play and Quick (`β = 1`) scored `62.5%` with the paired difference spanning zero ([TLA budget sweep](search_sweep.md)); and MTG-720's unfiltered mirror tree beat flat directly at `28/48` while scoring `25/48` against sampled play ([MTG-720 results](https://github.com/loopflowstudio/manabot/blob/ac57a0f62278e96536a9421ea9163c60a7641bc4/experiments/reports/search_filtering.md)).

## Method

All comparisons run through [`experiments/jace_vs_manabot_search.py`](../jace_vs_manabot_search.py) on two frozen open-deck TLA checkpoints, one training seed per width:

- **Width 64 (`float32`, MLX on owned `mini-r2`):** `tla_trophies_floor/tau-x2@40902`, update 1,000.
- **Width 384 champion (`bf16`, compact eager CUDA on shared RunPod L40S):** `tla_fdn_champion/w384l8@65501`, update 800.

Both seats in every match share the exact same frozen checkpoint, open decklists, native forced-decision skipping (`skip_trivial=True`), and physical-deal world sampler from the chooser's information set. Terminal wins (`1`), draws (`0.5`), and losses (`0`) take precedence over critic cutoffs. Every completed game is captured and replayed through native semantic Commands before entering the score; a failed branch or replay invalidates that deal block and retains its evidence. The Jace S2 implementation transfers [Jace PR 45](https://github.com/RyanSaxe/jace/pull/45/files/47c5021c3b70149e9ffe7649f403459fb645a4fc) onto Manabot's policy evaluator and physical world sampler, keeping all exploratory search code off the published API.

| Search arm | Allocation and decision rule |
| --- | --- |
| Sampled policy (baseline) | One policy forward and a seeded sample; zero search compute. |
| Quick flat mirror (incumbent) | 16 worlds per retained offer, 1% root prior floor, horizon 12, stochastic policy tail, signed critic, `α = 0.02`, `β = 1.0`, sampled mirror root. |
| Loose flat mirror (`β = 0.02`) | Same as Quick flat mirror with `β = 0.02`. |
| Full mirror tree (98% skip) | MTG-720's 2 worlds, 114-Command confirmation budget, depth 24, complete sibling groups, per-world mirror backups, sampled root, plus the same `≥ 0.98` root confidence skip as Jace S2. |
| Vector Jace S2 (default) | Skip at max prior `≥ 0.98`; otherwise search every legal root offer. Four-of-16 world probe (expand to 16 if provisional move flips policy top-1, max prior `< 0.90`, or top-two Q gap `< 0.05` in `[0, 1]` win probability). Two internal split plies (`p > 0.5 / N`, argmax kept, max 4 leaves per world-offer, single survivors advance in place), argmax tail to Command 24, max hero / prior-weighted expectimax opponent backup, greedy root `argmax Q` (`α = 0`). Stepped in native `VectorEnv` slots. |
| Serial Jace S2 | Identical algorithm, world seeds, split order, and per-ply batched policy forwards as Vector Jace S2, stepped with individual `managym.Env` instances and exact snapshot restores. |

### Four-stage protocol and experimental controls

1. **Common-position timing (deals 28–31, 4 deals / 16 games per width):** Play sampled policy against sampled policy and run all four default searches (Serial S2, Vector S2, Quick flat, Full mirror tree) on every sixteenth decision with rotated order and identical search seeds after warmup. Clocks cover root inference, skips, world sampling, stepping, backups, and root selection.
2. **Exploratory four-deal screening and ablations (deals 28–31, 16 games per pairing):** Play the four default searches against sampled play on both widths, plus direct duels and single-factor width-64 ablations (splitting on vs off, expectimax vs minimax vs mirror backup, probe on vs off, `α = 0.02` vs `0`, `min_p` and nucleus filters, and flat mirror `β = 0.02` → greedy root → greedy tail). Select the matched-cost mirror opponent by highest direct screen score against default Jace S2 among Quick, loose flat, and full mirror tree. Predefine *rare roots* as decisions with `≥ 3` legal offers, max prior `< 0.98`, and at least one offer `< 0.01`.
3. **Matched-cost calibration (deals 28–31):** Hold the selected mirror opponent fixed and time Jace S2 at `1, 2, 4, 8, 16` worlds on the common raw positions to pick the whole world count with mean decision time inside `[0.90, 1.10]` of the opponent. The original preregistration allows increasing the selected opponent’s allocation if even one S2 world exceeds the target, and retiming interpolated allocations on the same roots.
4. **Fresh confirmation (deals 64–87, 24 deals / 96 games per duel):** Run default S2 vs Quick and vs the selected opponent, matched S2 vs the selected opponent, and both matched arms vs sampled play, using 10,000 whole-deal bootstrap resamples (seed 756) for 95% intervals.

The width-384 screen played only against sampled policy, so it did not rank mirror opponents head-to-head. The width-384 confirmation used loose flat, the opponent selected on width 64, for one matched-cost direct duel. It does not replicate the full width-64 confirmation panel.

- **Learned skill vs deck strength and seat order:** Both seats use the exact same frozen checkpoint weights, and every deal crosses both held-out TLA decks across both seats in four legs.
- **Rules changes and exposure:** Within each run, all compared arms share the same engine sources, pool corpus, and frozen checkpoint; no training occurred.
- **Policy-only vs search-assisted compute:** Sampled policy uses one forward pass per decision (`0.004 s` width 64; `0.028–0.029 s` width 384). Every search arm is reported with its mean, median, and p95 decision latency, simulated Commands per second, and verified games per worker-hour beside its game score.
- **Missing games:** Unfinished, failed, or unrun deals remain in the denominator as missing — never scored as zero and never dropped.

## Results

### 1. Does vectorizing Jace S2 cut wall time by at least 25% without changing decisions?

**No — the speed prediction missed on both checkpoints.** On identical width-64 roots (`mini-r2`, MLX `float32`, 178 roots across 4 deals), Vector Jace S2 averaged **0.243 s/decision** versus Serial Jace S2's **0.270 s/decision**, a **10.1% reduction** (ratio **0.899**, per-deal cut **8.7%–11.4%** across deals 28–31, missing the preregistered `≤ 0.75` target). On width-384 roots (RunPod L40S, compact eager CUDA `bf16`, 190 roots across 4 deals), Vector Jace S2 averaged **0.633 s/decision** versus **0.665 s/decision**, a **4.7% reduction** (ratio **0.953**, per-deal cut **0.3%–7.6%** across deals 28–31). Both executors already batch live policy rows per ply (`47.6` rows/call on width 64; `45.5` on width 384), so the comparison measures the gain from changing executors while keeping batched inference. It does not profile the time spent inside inference versus stepping.

On all common timing roots, Serial and Vector Jace S2 matched on every selected offer, probe expansion, split count, and simulated Command count: `0` flips across 178 width-64 roots (max offer Q delta `5.96 × 10⁻⁸` across 206 paired offers) and `0` flips across 190 width-384 roots (`0.0` delta across all 278 paired offers). At default allocations, Vector Jace S2 was **4.25× slower** than Quick flat and **11.00× slower** than the 98%-skipped full mirror tree on width 64, and **3.08×** and **7.09× slower** on width 384.

| Checkpoint and host | Search arm | Mean s/dec | Median s/dec | p95 s/dec | Skipped roots | Simulated Commands/s | Forward rows/call |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Width 64, MLX `fp32` (`mini-r2`, 178 roots) | Serial Jace S2 | 0.270 | 0.0039 | 1.137 | 112 / 178 (62.9%) | 3,235 | 47.6 |
| Width 64, MLX `fp32` (`mini-r2`, 178 roots) | Vector Jace S2 | 0.243 | 0.0038 | 0.985 | 112 / 178 (62.9%) | 3,597 | 47.6 |
| Width 64, MLX `fp32` (`mini-r2`, 178 roots) | Quick flat mirror | 0.057 | 0.0039 | 0.174 | 106 / 178 (59.6%) | 3,116 | 31.0 |
| Width 64, MLX `fp32` (`mini-r2`, 178 roots) | Full mirror tree (98% skip) | 0.022 | 0.0039 | 0.072 | 112 / 178 (62.9%) | 1,909 | 17.4 |
| Width 384, CUDA `bf16` (L40S, 190 roots) | Serial Jace S2 | 0.665 | 0.030 | 2.281 | 118 / 190 (62.1%) | 1,201 | 45.5 |
| Width 384, CUDA `bf16` (L40S, 190 roots) | Vector Jace S2 | 0.633 | 0.030 | 1.986 | 118 / 190 (62.1%) | 1,260 | 45.5 |
| Width 384, CUDA `bf16` (L40S, 190 roots) | Quick flat mirror | 0.206 | 0.030 | 0.502 | 112 / 190 (58.9%) | 1,072 | 38.1 |
| Width 384, CUDA `bf16` (L40S, 190 roots) | Full mirror tree (98% skip) | 0.089 | 0.030 | 0.232 | 118 / 190 (62.1%) | 470 | 17.7 |

### 2. How does default Jace S2 compare against mirror search on the width-384 champion? (Exploratory, 4 deals)

**Exploratory (not a strength finding).** Across the four screening deals (16 replay-verified games per arm against sampled play on RunPod L40S, compact eager CUDA `bf16`), Quick flat mirror won **11/16** (`68.8%`) at **150.2 games/hour**, the 98%-skipped full mirror tree won **9/16** (`56.2%`) at **304.6 games/hour**, and both Jace S2 executors won **8/16** (`50.0%`) at **45.4–45.9 games/hour**. On these four deals, Vector Jace S2 trailed Quick flat by **−18.8 percentage points** paired (per-deal differences `−1, −2, 0, 0` out of 4 games) and trailed the full mirror tree by **−6.2 points** (`0, 0, 0, −1`) while spending **3.7×** Quick's and **8.1×** the full tree's mean decision time.

Serial and Vector Jace S2 agreed on all **1,493 of 1,493** search decisions across all 16 games. On rare roots, Vector Jace S2 overrode policy top-1 on **174 of 301** (`57.8%`) and chose a sub-1% offer on **76 of 301** (`25.2%`), compared with Quick's `50/274` overrides and `0/274` sub-1% picks and the full tree's `49/252` overrides and `1/252` sub-1% picks. Every arm encountered at least one rare root in all 16 legs, so conditional rare-root score equals overall screen score.

| Search arm vs sampled policy (L40S, `bf16`) | Score (W–D–L / 16) | Mean / median / p95 s/dec | Skipped / decisions | Commands/s | Rows/call | Mean s/game incl. replay | Verified games/worker-h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Serial Jace S2 | 50.0% (8–0–8) | 0.812 / 0.030 / 2.059 | 772 / 1,493 | 1,128 | 40.3 | 78.8 | 45.4 |
| Vector Jace S2 | 50.0% (8–0–8) | 0.802 / 0.031 / 1.950 | 772 / 1,493 | 1,143 | 40.3 | 77.9 | 45.9 |
| Quick flat mirror | 68.8% (11–0–5) | 0.219 / 0.030 / 0.476 | 791 / 1,478 | 970 | 32.8 | 23.0 | 150.2 |
| Full mirror tree (98% skip) | 56.2% (9–0–7) | 0.099 / 0.031 / 0.225 | 778 / 1,367 | 491 | 18.4 | 11.4 | 304.6 |

### 3. How does default Jace S2 compare against mirror search on width 64, and which opponent advances? (Exploratory, 4 deals)

**Exploratory (opponent selection only; not a strength finding).** On the four width-64 screening deals (`mini-r2`, MLX `float32`, 16 games per pairing), default Vector Jace S2 scored **13/16 (`81.2%`)** against sampled play, Quick flat mirror, and the 98%-skipped full mirror tree, and **9/16 (`56.2%`)** against loose flat mirror (`β = 0.02`). Against sampled play, Quick scored **9/16 (`56.2%`)** at **585.2 games/hour** and the full mirror tree scored **8/16 (`50.0%`)** at **1,355.6 games/hour**, while Vector Jace S2 ran at **140.8 games/hour** (`4.2×` slower than Quick, `9.6×` slower than the full tree). Among the three mirror searches, **loose flat mirror (`β = 0.02`)** scored highest directly against default Jace S2 (`7/16` vs `3/16` each for Quick and full mirror tree) and was frozen as the matched-cost opponent for calibration and confirmation.

Unlike width-384 CUDA (where serial and vector Jace S2 agreed on all 1,493 decisions), the MLX `float32` executors chose different offers in **9 of 16** width-64 games against sampled play, consistent with near ties under unregularized `argmax Q`; at the first divergent root in all 9 games, worlds, splits, and simulated Commands were identical, and both executors still finished with identical per-deal scores (`3, 3, 3, 4` → `13/16` each). On rare roots against sampled play, Vector Jace S2 chose a sub-1% offer on `90/254` (`35.4%`) and overrode policy top-1 on `164/254` (`64.6%`), versus `0/194` and `1/206` sub-1% picks for Quick and the full tree.

| Pairing (row arm first; `mini-r2`, MLX `fp32`) | Row score (W–D–L / 16) | Row mean (p95) s/dec | Opponent mean (p95) s/dec | Mean s/game incl. replay | Verified games/worker-h |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial Jace S2 vs sampled policy | 81.2% (13–0–3) | 0.335 (1.197) | 0.004 (0.006) | 29.0 | 123.7 |
| Vector Jace S2 vs sampled policy | 81.2% (13–0–3) | 0.297 (0.979) | 0.004 (0.005) | 25.5 | 140.8 |
| Quick flat mirror vs sampled policy | 56.2% (9–0–7) | 0.069 (0.211) | 0.004 (0.006) | 6.0 | 585.2 |
| Full mirror tree (98% skip) vs sampled policy | 50.0% (8–0–8) | 0.027 (0.071) | 0.004 (0.004) | 2.5 | 1,355.6 |
| Vector Jace S2 vs Quick flat mirror | 81.2% (13–0–3) | 0.285 (0.975) | 0.069 (0.199) | 32.2 | 111.3 |
| Vector Jace S2 vs loose flat mirror (`β = 0.02`) | 56.2% (9–0–7) | 0.345 (1.265) | 0.074 (0.205) | 32.2 | 111.4 |
| Vector Jace S2 vs full mirror tree (98% skip) | 81.2% (13–0–3) | 0.304 (1.037) | 0.028 (0.079) | 29.3 | 122.3 |

### 4. Which components drive Jace S2 and flat mirror behavior on width 64? (Exploratory, 4 deals)

**Exploratory (16 games per contrast; not strength findings).** Single-factor ablations on the four width-64 screening deals isolate three structural behaviors:

1. **Selective two-ply splitting added 66% latency for a tie (`8/16`) on the screening deals.** Default Vector Jace S2 tied a straight argmax rollout tail (0 splits, same 24-ply horizon and probe) at **8/16 (`50.0%`)** while taking `0.309 s/decision` (`p95 1.099 s`) versus `0.186 s/decision` (`p95 0.559 s`).
2. **Turning off the 4-of-16 two-stage probe cut realized decision time by 14% in the head-to-head screen, which tied at `8/16`.** Across both widths, the probe almost never stopped at 4 worlds — expanding to all 16 worlds on **66/66 (100%)** searched width-64 timing roots, **606/641 (94.5%)** searched width-64 screen roots vs sampled play, **68/72 (94.4%)** searched width-384 timing roots, and **678/721 (94.0%)** searched width-384 screen roots. The two-stage arm had almost half the average batch width (`44.2` vs `81.4` rows/call) and higher mean latency (`0.348` vs `0.300 s/decision`) on its realized trajectory. The duel did not time that contrast on identical roots.
3. **Backup and prior choices shifted action distribution strongly.** Expectimax beat minimax **11/16 (`68.8%`)**. Adding light prior regularization (`α = 0.02`) tied unregularized `α = 0` at **8/16 (`50.0%`)** while slashing rare-root sub-1% selections from `76/263` (`28.9%`) to `3/246` (`1.2%`) and top-1 overrides from `173/263` to `51/246`. With the probe off for both arms, mirror backup tied expectimax at **8/16**. Mirror backup won 1, 2, 3 and 2 games on deals 28–31. The last two deals used the corrected floating-point normalization.

| Single-factor contrast (row arm vs control; width 64, MLX `fp32`) | Row score (W–D–L / 16) | Row mean s/dec | Control mean s/dec | Verified games/worker-h |
| --- | ---: | ---: | ---: | ---: |
| Vector Jace S2 vs straight argmax tail (0 split plies) | 50.0% (8–0–8) | 0.309 | 0.186 | 92.4 |
| Vector Jace S2 vs minimax opponent backup | 68.8% (11–0–5) | 0.322 | 0.395 | 65.8 |
| Vector Jace S2 vs light prior (`α = 0.02`) | 50.0% (8–0–8) | 0.326 | 0.294 | 72.4 |
| Vector Jace S2 vs min-p filter (`0.1 × max`) | 62.5% (10–0–6) | 0.331 | 0.402 | 65.6 |
| Vector Jace S2 vs nucleus filter (`0.95` mass) | 43.8% (7–0–9) | 0.343 | 0.426 | 59.4 |
| Vector Jace S2 vs probe off (all 16 worlds at once) | 50.0% (8–0–8) | 0.348 | 0.300 | 64.1 |
| Mirror backup vs expectimax (both probe off) | 50.0% (8–0–8) | 0.245 | 0.267 | 80.8 |
| Loose flat (`β = 0.02`) vs Quick flat (`β = 1.0`) | 56.2% (9–0–7) | 0.074 | 0.067 | 309.4 |
| Greedy root flat (`β = 0.02`) vs sampled loose flat | 50.0% (8–0–8) | 0.067 | 0.071 | 352.0 |
| Greedy tail + root flat vs greedy root flat | 43.8% (7–0–9) | 0.071 | 0.064 | 380.6 |

### 5. Does Jace S2 beat flat mirror at matched decision time on fresh deals?

**No — matched-time Jace S2 lost decisively to loose flat on the champion, trailed on width 64, and even default 16-world S2 trailed 16-world loose flat at nearly 4× the latency.** Before opening fresh deals (deals 64–87, 96 scheduled games per duel), both widths were independently calibrated on common positions from deals 28–31 on a shared Blackwell GPU (Colab G4): because even 1-world S2 exceeded 16-world loose flat on Blackwell, both widths matched **1-world Jace S2 against 32-world loose flat** within ±10% (`0.133 s` vs `0.126 s`, ratio `1.054` on width 64 `fp32`; `0.213 s` vs `0.218 s`, ratio `0.977` on width 384 `bf16`; full calibration tables, including the MLX width-64 match of 2-world S2 vs 16-world loose flat at `1.059×`, are in the Appendix).

- **Width-384 champion (`bf16`), matched time:** One-world Jace S2 lost to 32-world loose flat by **17 wins, 51 losses, and 28 missing games out of 96 scheduled** (`25.0% [17.6%, 33.8%]` across the 17 delivered deals, `−25.0` points below parity; **full-panel bounds `17.7%–46.9%`**). Because 51 verified losses already exceed half of the 96 scheduled games, loose flat has won the champion duel regardless of the missing 7 deals. S2 also took `1.255×` flat's realized decision time (`0.234 s` vs `0.186 s`, `112.2` verified games/worker-hour).
- **Width 64 (`fp32`), matched time:** One-world Jace S2 scored **12 wins, 32 losses, and 52 missing games out of 96** against 32-world loose flat (`27.3% [15.9%, 38.6%]` across 11 delivered deals, `−22.7` points below parity; full-panel bounds `12.5%–66.7%`, realized latency `1.040×`, `158.1` games/worker-hour). Against sampled play, 1-world S2 scored `20–24` with 52 missing (`45.5% [31.8%, 59.1%]`) while 32-world loose flat scored `32–16` with 48 missing (`66.7% [56.2%, 77.1%]`); on the five fresh deals delivered for both controls (deals 69, 73, 76, 77, and 82), loose flat beat S2 on every deal (**13/20 vs 6/20**, paired difference **−35.0 points**: `−50, −25, −25, −25, −50` points).
- **Width 64 (`fp32`), default allocations:** At its full 16-world budget, default Jace S2 beat incumbent Quick (`β = 1.0`) by **30 wins, 10 losses, and 56 missing out of 96** (`75.0% [62.5%, 87.5%]`, full-panel bounds `31.2%–89.6%`) while costing **3.66×** Quick's mean decision time (`0.375 s` vs `0.103 s`, `86.3` games/worker-hour). Against 16-world loose flat (`β = 0.02`, which ran at virtually Quick's speed: `0.110 s` vs `0.103 s`), default S2 scored **17 wins, 23 losses, and 56 missing out of 96** (`42.5% [27.5%, 60.0%]`, full-panel bounds `17.7%–76.0%`) despite spending **3.93×** loose flat's latency (`0.432 s` vs `0.110 s`, `74.2` games/worker-hour).

Two mechanisms explain the gap. First, matching wall time on Blackwell forces S2 down to one world, starving GPU batch width (`5.7–6.1` rows/call vs `68.7–69.1` rows/call for 32-world loose flat) and cutting simulated throughput by **6.2×–8.1×** (`547` vs `3,410` Commands/s on width 64; `293` vs `2,376` Commands/s on width 384) while evaluating only one hidden-hand determinization against 32. Second, because default 16-world S2 still trailed 16-world loose flat (`17–23`) on width 64 while beating Quick (`30–10`) at nearly identical opponent latency, **Quick's `β = 1.0` sampling** — rather than selective splitting over flat mirror — accounts for S2's advantage over Quick.

| Fresh duel (row arm first; shared Blackwell, 96 scheduled games) | Row W–L–missing (/ 96) | Delivered score [95% CI] | Full-panel bounds (/ 96) | Mean (p95) s/dec, row vs opp | Verified games/worker-h (s/game) |
| --- | ---: | ---: | ---: | --- | ---: |
| Width 384 (`bf16`): 1-world Jace S2 vs 32-world loose flat | 17–51–28 | 25.0% [17.6, 33.8] | 17.7–46.9% | 0.234 (0.567) vs 0.186 (0.500) | 112.2 (31.65) |
| Width 64 (`fp32`): 1-world Jace S2 vs 32-world loose flat | 12–32–52 | 27.3% [15.9, 38.6] | 12.5–66.7% | 0.142 (0.365) vs 0.136 (0.390) | 158.1 (22.47) |
| Width 64 (`fp32`): Default 16-world Jace S2 vs Quick flat | 30–10–56 | 75.0% [62.5, 87.5] | 31.2–89.6% | 0.375 (1.159) vs 0.103 (0.287) | 86.3 (41.41) |
| Width 64 (`fp32`): Default 16-world Jace S2 vs 16-world loose flat | 17–23–56 | 42.5% [27.5, 60.0] | 17.7–76.0% | 0.432 (1.346) vs 0.110 (0.324) | 74.2 (48.09) |
| Width 64 (`fp32`): 1-world Jace S2 vs sampled policy | 20–24–52 | 45.5% [31.8, 59.1] | 20.8–75.0% | 0.126 (0.372) vs 0.011 (0.016) | 328.0 (10.65) |
| Width 64 (`fp32`): 32-world loose flat vs sampled policy | 32–16–48 | 66.7% [56.2, 77.1] | 33.3–83.3% | 0.114 (0.333) vs 0.009 (0.015) | 362.4 (9.63) |

*(No draws occurred in any delivered game. The 95% confidence interval resamples only delivered whole deals 10,000 times with seed 756; full-panel bounds count every missing game first as a loss and then as a win. Exact missing deal indices and partial-delivery receipts are in the Appendix.)*

## What they support

- **Settled findings (speed, throughput, and champion matched-time strength):**
  - **Champion matched-time strength:** On the width-384 champion (Blackwell CUDA `bf16`), 1-world Jace S2 cannot beat 32-world loose flat on the 24-deal schedule: loose flat already holds **51 verified wins out of 96 scheduled games** (S2 `17–51`, 28 missing; max possible S2 score `45/96 = 46.9%`), while S2 ran `1.255×` slower on realized trajectories.
  - **Vectorized frontier:** Vectorizing Jace S2's frontier saved only **10.1%** on width-64 MLX `fp32` (`0.243` vs `0.270 s/dec`) and **4.7%** on width-384 eager CUDA `bf16` (`0.633` vs `0.665 s/dec`) with identical per-ply batch sizes and simulated work — missing the preregistered 25% cut and too small a gain to justify a second executor.
  - **Default allocation cost:** Default Jace S2 is **4.25×** slower than Quick flat and **11.00×** slower than the 98%-skipped full mirror tree on width 64, and **3.08×** and **7.09×** slower on width 384 (yielding `45.9` vs `150.2` and `304.6` verified games/hour against sampled play on L40S).
  - **Two-stage probe:** Jace's 4-of-16 probe expanded to all 16 worlds on **94%–100%** of searched roots across both widths, roughly halving forward batch width (`44` vs `81` rows/call on width 64) and spending more time per decision (`0.348` vs `0.300 s/dec` in the head-to-head screen, `8/16`).
  - **GPU batching asymmetry:** On Blackwell, scaling S2 to 1 world drops batch width to `5.7–6.1` rows/call (`293–547` Commands/s) against `68.7–69.1` rows/call (`2,376–3,410` Commands/s) for 32-world loose flat. In calibration on width 384, raising S2 from 1 to 4 worlds added only `6.5%` mean latency (`0.231` vs `0.217 s`) while quadrupling worlds and throughput (`760` vs `200` Commands/s).
  - **Executor parity:** Serial and Vector Jace S2 agreed on all tested CUDA positions (`0` flips across 1,493 width-384 screen decisions; `0.0` max Q delta on 190 timing roots), while width-64 MLX screen trajectories diverged on 9/16 games despite matching on common timing roots (`~6 × 10⁻⁸` max Q delta), consistent with near ties under unregularized `argmax Q`.
- **Directional signals (partial fresh deals and 4-deal screens; not complete findings):**
  - On delivered fresh width-64 deals, default 16-world S2 beat Quick (`β = 1.0`) `30–10` (`75.0% [62.5%, 87.5%]`, 10/24 deals) at `3.66×` latency, but trailed 16-world loose flat (`β = 0.02`) `17–23` (`42.5% [27.5%, 60.0%]`, 10/24 deals) at `3.93×` latency — pointing to Quick's `β = 1.0` sampling rather than flat mirror itself as the gap between Quick and S2.
  - On width-64 four-deal screens, removing selective 2-ply splitting saved 40% decision time at `8/16`, while adding light prior regularization (`α = 0.02`) tied `α = 0` at `8/16` and cut sub-1% rare-root picks from `28.9%` to `1.2%`. On width-384 four-deal screens vs sampled play, default S2 scored `8/16` against Quick's `11/16`, choosing sub-1% offers on `25%` of rare roots.
- **What the numbers cannot settle:**
  - Complete 24-deal intervals at either width, and the full-panel winner on width 64 (52–56 of 96 games missing per pairing).
  - Whether a batch-friendly S2 variant (probe off, 4 worlds on GPU, and `α = 0.02` prior regularization) or compiled CUDA narrows the gap against matched loose flat on width 384.
  - Whether 16-world or 32-world loose flat (`β = 0.02`) beats incumbent Quick (`β = 1.0`) directly on fresh deals at equal cost.
  - Training-seed variance (only one training seed per width was evaluated).
  - The isolated effect of the 98% confidence skip on the full mirror tree (no skip-off control ran).

## Recommendation

**Keep Quick flat mirror (16 worlds, 1% prior floor, depth 12, `α = 0.02`, `β = 1.0`) as the standing search default**, and do not promote Jace S2, its vectorized frontier, or its 4-of-16 two-stage probe into `manabot/`.

Against the flat-mirror family, Jace S2 did not justify its latency or code complexity: it costs `3.1×–4.3×` Quick at default settings, lost the champion matched-time duel before the last 7 deals even ran (`17–51`, max possible `46.9%`), trailed 16-world loose flat even at 16 worlds and `3.93×` latency on width 64 (`17–23`), and its 4.7%–10.1% vectorization speedup and always-expanding probe do not pay for themselves.

The sharpest follow-up lever surfaced by these runs is within flat mirror itself: **test loose flat (`β = 0.02`) directly against incumbent Quick (`β = 1.0`) at the same 16-world cost**, since loosening `β` flipped default S2 from `30–10` down to `17–23` on delivered width-64 deals at nearly identical latency (`0.110 s` vs `0.103 s`).

**What would change the Jace S2 recommendation:** fresh multi-seed evidence showing that a batch-friendly S2 setup (probe disabled, 4+ worlds on GPU, light prior regularization `α = 0.02`) beats matched-time loose flat with acceptable p95 and whole-game latency.

## Caveats

- **Strongest confound — trajectory and skip-rate shifts:** Search changes which states and skip rates a player reaches. Common-position timing on identical raw trajectories isolates per-root cost, while realized-trajectory timings (`0.297–0.345 s` vs `0.243 s` on width 64; `0.802 s` vs `0.633 s` on width 384) reflect different reached states and lower skip rates (`49%–56%` vs `59%–63%`).
- **Incomplete fresh coverage:** Both Blackwell confirmation runs stopped before all 24 four-leg deals finished (54/120 width-64 blocks and 17/24 champion blocks delivered). Full-panel bounds keep every missing game in the 96-game denominator, and final settled billing for the interrupted shared rentals is unavailable while the launcher host is offline.
- **GPU batching asymmetry at 1 world:** Matching 1-world S2 against 32-world loose flat on Blackwell placed S2 in its lowest-throughput regime (`5.2–6.1` rows/call vs `62–74` rows/call). On width-384 Blackwell calibration, 4-world S2 cost only 6.5% more than 1-world S2 (`0.231 s` vs `0.217 s`) while quadrupling worlds and throughput (`760` vs `200` Commands/s) — though on width 64, even 16-world S2 trailed 16-world loose flat (`17–23`).
- **Four-deal screening noise floor:** The screening and ablation tables have only 4 deals (16 crossed games) per pairing; they have wide deal-level uncertainty and support opponent selection and diagnostic hypotheses only, not strength claims.
- **Single training seed per width:** Both checkpoints represent one training seed (`40902` for width 64, `65501` for width 384).
- **Eager inference and MLX float32 sensitivity:** Both widths used compact eager inference (`compiled=False`) to keep compilation out of timing; Inductor compilation on CUDA could shift relative GPU/CPU shares between flat and tree search. On MLX `float32`, small Q differences (`~6 × 10⁻⁸`) under `α = 0` are enough to flip near-tied offers.
- **Open-deck physical worlds:** All games used disclosed decklists and uniform physical-deal sampling. This transfers the S2 search logic, not Jace's opponent belief model or environment. A search branch failure invalidates a deal here instead of backing up only the valid children.

## Appendix

### Matched-cost calibration and partial-delivery audit

On width-64 MLX (`mini-r2`, `evals-7a3e01cc60e2`), loose flat averaged `0.05630 s/decision` (`p95 0.17674 s`) across the 178 common roots from deals 28–31, while S2 at `1, 2, 4, 8, 16` worlds averaged `0.04427, 0.05962, 0.08515, 0.16681, 0.24033 s/decision`; only `2` worlds met the ±10% target (`1.059×`, `p95 0.22675 s`). All 16 replay hashes matched and all 1,068 timing rows had finite, nonnegative latency and finite priors.

On the shared Blackwell G4 host (`cadbcc95923b` on `colab-g4-s8-1fbbb017ce74`), the first calibration pass found 1-world S2 already exceeded 16-world loose flat on both widths (`0.13967 s` vs `0.10744 s` on width 64; `0.21654 s` vs `0.16931 s` on width 384). Notably, on width 384, S2 at `1, 2, 4, 8, 16` worlds averaged `0.21654, 0.21895, 0.23072, 0.42329, 0.49728 s/decision` (`5.2, 10.2, 20.5, 22.2, 43.6` rows/call), showing flat wall time through 4 worlds before the 4-of-16 probe split the pass in two at 8+ worlds. Holding S2 at 1 world and sweeping loose flat across `16, 24, 32, 48, 64, 96` worlds on the same roots selected 1-world S2 vs 32-world loose flat on both widths before fresh deals opened:

| Frozen checkpoint (Blackwell host `cadbcc95923b`) | Common roots | S2 / loose flat worlds | Mean s/decision, S2 / flat | Mean ratio | p95 s/decision, S2 / flat |
| --- | ---: | ---: | ---: | ---: | ---: |
| Width 64, update 1000, `fp32` | 178 | 1 / 32 | 0.13301 / 0.12620 | 1.054 | 0.41271 / 0.37139 |
| Width 384, update 800, `bf16` | 226 | 1 / 32 | 0.21292 / 0.21804 | 0.977 | 0.66431 / 0.67080 |

**Partial-delivery audit (fresh Blackwell confirmations):** R2 retained 54 of 120 scheduled width-64 deal blocks (`evals-f933d05929ba`) and 17 of 24 champion blocks (`evals-80d79eed443f-2`). Every delivered block has four crossed games, complementary seat scores, and matching replay SHA-256 digests, and all recorded latencies and priors passed finite checks. The last worker tallies were `56/120` and `19/24`, both with zero failed blocks; each tally includes two in-flight blocks without delivered game rows. All missing blocks remain in the 96-game denominator as missing, and both partial archives retain the full seatings and original attempt receipts so missing blocks can be resumed by match key.

| Width | Pairing (condition key) | Fresh deal indices without delivered games (of 64–87) |
| ---: | --- | --- |
| 64 | 32-world loose flat vs sampled policy (`loose@32` vs `raw`) | 64, 68, 70–71, 79–81, 83–87 |
| 64 | Default 16-world Jace S2 vs 16-world loose flat (`s2` vs `loose`) | 64, 68–72, 74, 76, 79–81, 83–85 |
| 64 | Default 16-world Jace S2 vs Quick flat (`s2` vs `quick`) | 65, 67, 70, 73–76, 79–80, 82–84, 86–87 |
| 64 | 1-world Jace S2 vs 32-world loose flat (`s2@1` vs `loose@32`) | 64–65, 69–72, 74–75, 77–78, 83, 85–86 |
| 64 | 1-world Jace S2 vs sampled policy (`s2@1` vs `raw`) | 64–68, 71–72, 74–75, 78, 81, 83–84 |
| 384 | 1-world Jace S2 vs 32-world loose flat (`s2@1` vs `loose@32`) | 69–70, 72, 82, 84–85, 87 |

### Run ledger

The last available launcher limit reading at 21:23 UTC was **approximately USD 18.10 committed against the USD 20 ceiling**, including active job commitments. Final settlement is unavailable. The G4 costs below with a tilde are dated launcher estimates during the shared rentals. Owned `mini-r2` runs incurred USD 0.00 rental cost; both RunPod L40S rentals were confirmed deleted on completion.

| Stage | Frozen commit | Etude run ID | Placement (device, precision) | Coverage and state | Launcher cost (USD) |
| --- | --- | --- | --- | --- | ---: |
| Width-64 common-position timing | `807d5bde42` | `jace_vs_manabot_search/evals-2e687ef85508` | `mini-r2` (`mini-heart.local`, MLX `fp32`) | Succeeded: 4/4 deals, 16 games, 178 roots | 0.00 |
| Width-384 common-position timing | `807d5bde42` | `jace_vs_manabot_search/evals-84291e8ae0f5` | `rp-l40s-s6-83c21c387e3f` (L40S, CUDA `bf16`) | Succeeded: 4/4 deals, 16 games, 190 roots | 0.16 |
| Width-384 screen vs sampled play | `807d5bde42` | `jace_vs_manabot_search/evals-9ca1f024ea80` | `rp-l40s-s6-3f1fb04f233a` (L40S, CUDA `bf16`) | Succeeded: 16/16 deals, 64 games | 0.96 |
| Width-64 screen and ablations | `627908dfb3` | `jace_vs_manabot_search/evals-8ec0a7341d0e` | `mini-r2` (`mini-heart.local`, MLX `fp32`) | Failed (partial): 66/68 deals, 264 games; 2 mirror-backup deals failed | 0.00 |
| Width-64 mirror-backup retry (1st) | `72fad6a478` | `jace_vs_manabot_search/evals-e865289d38c8` | `mini-r2` (MLX `fp32`) | Cancelled before start (seed 40931) | 0.00 |
| Width-64 mirror-backup retry (2nd) | `d6fd661dca` | `jace_vs_manabot_search/evals-e1a8eaa717ce` | `mini-r2` (`mini-heart.local`, MLX `fp32`) | Succeeded: 1/1 deal (seed 40930), 4 games | 0.00 |
| Width-64 calibration vs loose flat | `e10ef1ea37` | `jace_vs_manabot_search/evals-7a3e01cc60e2` | `mini-r2` (MLX `fp32`) | Succeeded: 4/4 deals, 16 games, 178 common roots | 0.00 |
| Width-64 mirror-backup retry (3rd) | `577a546813` | `jace_vs_manabot_search/evals-e865289d38c8-2` | `mini-r2` (MLX `fp32`) | Succeeded: 1/1 deal (seed 40931), 4 games | 0.00 |
| Width-64 & width-384 CUDA calibration vs loose flat | `a95282eee5` | Not admitted | Colab L4 (`colab-l4-4x-s2`, CUDA) | Unadmitted (no open L4 slots; unpriced new-rental quotes): 0/4 deals per width | 0.00 |
| Width-64 G4 calibration vs loose flat | `911d9163f9` | `jace_vs_manabot_search/evals-6e74ce70f591` | `colab-g4-s8-1fbbb017ce74`, CUDA `fp32` | Succeeded: 4/4 deals, 16 games, 178 roots | ~0.02 at run completion |
| Width-384 G4 calibration vs loose flat | `911d9163f9` | `jace_vs_manabot_search/evals-d81cf970155e` | `colab-g4-s8`, CUDA `bf16` | Succeeded: 4/4 deals, 16 games, 226 roots | ~0.03 after completion |
| Width-64 G4 expanded loose-flat calibration | `5a17bc3c44` | `jace_vs_manabot_search/evals-df2a5684ea4b` | `colab-g4-s8`, CUDA `fp32` | Succeeded: 4/4 deals, 16 games, 178 roots | ~0.02 at run completion |
| Width-384 G4 expanded loose-flat calibration | `7ac9e8eebe` | `jace_vs_manabot_search/evals-c458224e8c18` | `colab-g4-s8`, CUDA `bf16` | Succeeded: 4/4 deals, 16 games, 226 roots | ~0.02 at run completion |
| Width-64 G4 fresh confirmation | `3566a0cf53` | `jace_vs_manabot_search/evals-f933d05929ba` | `colab-g4-s8`, CUDA `fp32` | Interrupted: 54/120 blocks delivered, 216 verified games | ~0.11 at 21:23 UTC |
| Width-384 G4 fresh confirmation | `126310783e` | `jace_vs_manabot_search/evals-80d79eed443f` | `colab-g4-s8`, CUDA `bf16` | Wrong host: all 24 blocks stopped before the first Command, 0 games | ~0.24 at 21:01 UTC |
| Width-384 G4 fresh confirmation retry | `0c479d309b` | `jace_vs_manabot_search/evals-80d79eed443f-2` | `colab-g4-s8`, CUDA `bf16` | Interrupted: 17/24 blocks delivered, 68 verified games | ~0.02 at 21:23 UTC |

### Pinned commits, checkpoints and inputs

- **Preregistration commit:** `d836434e0a63a0a804fccf22a70b3dc051b939b5`
- **Declaration commit:** `807d5bde42b0e77f2a976056ec52d57a9725aa58`
- **Mirror-backup weight normalization fix:** `72fad6a4786c1387a2d39e421d19e0802ce1186d`
- **Width-64 screen & opponent freeze commit:** `e10ef1ea37d512d228298e5a56ace6e7fc543e66`
- **Width-64 checkpoint:** `r2://manabot/jobs/tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (`5,671,666` bytes, SHA-256 `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`)
- **Width-384 checkpoint:** `r2://manabot/jobs/tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (`106,746,778` bytes, SHA-256 `07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`)
- **TLA trophy deck corpus:** `experiments/data/mtg409/pools-v2/corpus.json` (`17,321,701` bytes, SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`)
- **Pre-scoring implementation checks:** A one-world width-64 check on the seed-42 turn-three fixture gave matching serial and vector values on all four offers (absolute tolerance `1e-5`), the same selected offer, two splits, and 142 Commands apiece. With uniform priors the same fixture exercised nine splits and 367 Commands in both executors. At one split ply an independent scalar traversal matched both expectimax and minimax values. Four short basic-land fixture legs passed native capture and replay.

### Artifacts and reproduction

The completed-run archives, two partial confirmations, and retained mirror-backup failure Command trace are published to the artifact store and indexed in [`experiments/data.manifest.json`](../data.manifest.json) (732 replay-verified games including completed blocks of the partial screen; every replay SHA-256 matched its archived game bytes, and all latency and prior readings were finite):

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-2e687ef85508.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-84291e8ae0f5.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-9ca1f024ea80.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-8ec0a7341d0e.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-e1a8eaa717ce.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-7a3e01cc60e2.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-6e74ce70f591.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-d81cf970155e.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-df2a5684ea4b.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-e865289d38c8-2.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-c458224e8c18.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-80d79eed443f.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-f933d05929ba-partial.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/evals-80d79eed443f-2-partial.zip
uv run --extra artifacts python -m manabot.data fetch experiments/data/jace_vs_manabot_search/failures/40931-mirror-backup.jsonl
```

The Etude declaration in `experiments/jace_vs_manabot_search.py` selects stages with `JACE_PHASE` (`timing`, `screen`, `calibration`, `confirmation`), `JACE_WIDTH` (`64` or `384`), `JACE_BACKEND` (`mlx` or `cuda`), `JACE_OPPONENT` (`quick`, `loose`, `tree`, with optional `@allocation` suffix), `JACE_WORLDS`, and `JACE_RETRY_SEATINGS`, all sharing `--max-usd 20`.

### Dated change log

- **2026-12-05 05:55 UTC** — Etude admitted the width-64 timing run (`evals-2e687ef85508`) under the stored USD 20 experiment limit and queued it for `mini-r2`. Both checkpoint objects were present in R2 at their declared sizes before submission.
- **2026-12-05 06:17 UTC** — Etude admitted width-384 timing (`evals-84291e8ae0f5`) on `rp-l40s-s6-83c21c387e3f` while `mini-r2` was occupied. The worker verified the 106,746,778-byte update-800 checkpoint and the 17,321,701-byte pool corpus before setup. Rental confirmed deleted at 06:26 UTC (USD 0.16).
- **2026-12-05 07:22 UTC** — Width-384 default-allocation screen against sampled play (`evals-9ca1f024ea80`) completed 16/16 blocks (64 replay-verified games) on `rp-l40s-s6-3f1fb04f233a`, rental confirmed deleted (USD 0.96).
- **2026-12-05** — Width-64 screening (`evals-8ec0a7341d0e`) retained a failed mirror-backup decision on seed 40931 after 246 Commands. Replaying the prefix with chooser 1, search seed `7275429957265654409`, and 16 worlds reproduced a hero win probability of `1.0000000000000002`. Dividing by the sum of the floating-point mirror weights during backup (`72fad6a478`) gave `Q = [1, 1]` on the same root, with 32 splits and 864 simulated Commands while keeping finite and range checks in place. The original Command record is in `experiments/data/jace_vs_manabot_search/failures/40931-mirror-backup.jsonl`. [Implementation and reproducer](loopflow://manabot/task/MTG-756)
- **2026-12-05 10:00 UTC** — Width-64 screening also failed mirror-backup versus no-probe on seed 40930 with the same out-of-range S2 value; Etude removed the attempt directory before its Command record was copied, so only the seed-40931 record is retained. The queued seed-40931 retry (`evals-e865289d38c8`) was cancelled before it started and both seatings were requeued together from `d6fd661dca`.
- **2026-12-05 14:00 UTC** — Retry `evals-e1a8eaa717ce` played only the seed-40930 seating: mirror backup won 3/4, all four replays verified, `0.207 s` mean decision time, USD 0.00. The seed-40931 seating was requeued alone (`evals-e865289d38c8-2`), and width-64 calibration against loose flat (`evals-7a3e01cc60e2`) was queued on `mini-r2`.
- **2026-12-05 14:30 UTC** — Report closed out without launching new runs while `evals-7a3e01cc60e2` and `evals-e865289d38c8-2` remained queued behind other work on shared `mini-r2` (USD 1.12 of USD 20.00 committed, 0/24 fresh confirmation deals completed).
- **2026-12-05 16:21 UTC** — Etude found four missing CUDA calibration deals per width against loose flat. Both Colab L4 quotes requested a new rental at a CU rate unknown until assignment. Of the two advertised VMs, `colab-l4-4x-s2-04298059f100` had left the active inventory and both slots on `colab-l4-4x-s2-30219489a35d` were occupied. No L4 run was admitted. Both existing MLX runs were still queued and fresh coverage remained 0/24 deals per width.

- **2026-12-05 19:21 UTC** — Etude admitted both G4 calibrations from `911d9163f9` with one worker, one native search thread and one Torch CPU thread. Width 64 entered setup on the shared Blackwell. Width 384 stayed queued after Colab declined another G4 with HTTP 503. Each width measures the five S2 allocations and loose flat on deals 28–31.

- **2026-12-05 19:27 UTC** — Width-64 G4 calibration completed on 178 common positions. Loose flat averaged 0.10744 s/decision (p95 0.33555 s). S2 at 1, 2, 4, 8 and 16 worlds took 1.300×, 1.416×, 1.574×, 3.044× and 3.586× its mean time. All 16 replay hashes verified. Keep S2 at one world and time loose flat at 16, 24, 32, 48, 64 and 96 worlds on the same deals. Width 384 entered setup on the same shared G4.

- **2026-12-05 19:40 UTC** — Width-384 G4 calibration completed on 226 common positions. Loose flat averaged 0.16931 s/decision (p95 0.47471 s). S2 at 1, 2, 4, 8 and 16 worlds took 1.279×, 1.293×, 1.363×, 2.500× and 2.937× its mean time. All 16 replay hashes verified. Etude admitted the same 16–96-world mirror calibration at this width.

- **2026-12-05 19:46 UTC** — Freeze the width-64 CUDA confirmation at one-world S2 versus 32-world loose flat. On the same 178 roots the means were 0.13301 and 0.12620 s (ratio 1.054) and p95s were 0.41271 and 0.37139 s. Loose flat at 16, 24, 48, 64 and 96 worlds gave ratios of 1.302, 1.170, 0.898, 0.780 and 0.629. All four calibration deals replayed. Fresh duels require calibration host `cadbcc95923b` on `colab-g4-s8-1fbbb017ce74`.

- **2026-12-05 19:53 UTC** — Seed-40931 diagnostic retry completed on owned MLX. Both backup rules won two of the four crossed legs. All four replay hashes verified and all recorded latencies and priors were finite.

- **2026-12-05 19:58 UTC** — Freeze the champion direct duel at one-world S2 versus 32-world loose flat on the same G4 host. On 226 roots their means were 0.21292 and 0.21804 s (ratio 0.977) and p95s were 0.66431 and 0.67080 s. The ratios against 16, 24, 48, 64 and 96 mirror worlds were 1.259, 1.101, 0.805, 0.687 and 0.521. All 16 replay hashes verified.

- **2026-12-05 20:40 UTC** — Etude assigned the champion confirmation to G4 `colab-g4-s8-5424c0e0f69b` (host `2dcc70cfe61d`). All 24 failed receipts retain the seed and the same host mismatch. No game started and there were no Commands or outcomes. Retry the frozen allocation on the calibrated G4 when a slot opens. The second G4 was still serving another experiment after this attempt ended.

- **2026-12-05 21:03 UTC** — Etude admitted the 24-deal champion retry after quoting the calibrated G4. The champion’s single pairing has a four-hour window. Its checkpoint, deal seeds, allocations, host check and scoring are unchanged.

- **2026-12-05 22:42 UTC** — The Etude launcher on mini-heart went offline at 21:27 UTC. The last width-64 and champion attempt receipts arrived in R2 at 21:46 and 21:48 UTC. The locally configured Colab provider listed zero assignments and neither rental receipt’s endpoint was active. No terminal receipt or final launcher cost was available for either interrupted run. The two partial archives preserve 284 replay-verified games. A replacement G4 needs its own calibration before resuming the missing deals under the shared limit.
