# Which decisions deserve more mirror search?

On held-out open-deck TLA, does a short mirror tree win more games at the same mean seconds per live decision when it follows critic leaves with a policy rollout, shares interior hero decisions across possible hands, or spends more on uncertain roots? Duel the hybrid against both critic-only tree and flat rollout controls, then isolate pooling and adaptive allocation against the same fixed-budget per-world tree. The strongest confound is that each policy reaches a different mix of easy and expensive positions. Calibrate without outcomes on common roots, then measure the clock, total decision time per game and p95 again in replay-verified games with decks and seats crossed. This is a finding about the frozen checkpoints tested. The cumulative Etude ceiling is **USD 15**, including calibration, confirmation, retries and any replication.

## Method

### Predictions and decisions

| Direct duel | Prediction at matched time | Decision the duel informs |
| --- | --- | --- |
| Hybrid vs critic tree and hybrid vs flat | Hybrid scores at least 55% against each. | Pay for the eight-step continuation if it beats both ways to spend that time. |
| Belief-pooled vs per-world critic tree | Pooling scores at least 53%. | Pay for grouping and fewer sampled hands if one shared hero policy improves game outcomes. |
| Adaptive vs fixed per-world critic tree | Adaptive scores at least 53%, with p95 at most 1.25 times fixed. | Reallocate work if uncertain roots gain enough to improve game outcomes within the game and tail-latency budgets. |

A point estimate below its prediction misses it. An upper confidence bound below the predicted score rules out that size of gain at this clock. For adoption require the predicted score, a lower bound above 50%, a p95 ratio at most 1.25 and matched mean latency in each required duel. Require adaptive's average total decision seconds per game to match as well. Favor the comparator when the interval rules out the worthwhile gain or the latency premium exceeds the limit. Leave overlapping, underpowered or unmatched results unresolved. Four comparisons share a control method. Report whole-deal intervals simultaneous across those four scores (Bonferroni, two-sided 98.75% per comparison).

### Controls and candidates

The earlier mirror study found a 12.5-point gain against the frozen w13 sampled policy at four uniform-hand shuffles. Its 13.2-point advantage over PUCT came from a shared opponent. Here the arms play one another directly. Use MTG-720's confirmed interior filter for every tree, with the same high-confidence treatment throughout. Freeze the filter, its source revision, the flat incumbent and the root rule before timing. If MTG-720 retains its incumbent, use that decision. An incomplete confirmation leaves the filter unresolved. [Mirror search results](search-mirror.md)

| Arm | Search after the common root decision |
| --- | --- |
| Flat | Use the standing flat mirror settings after MTG-720. The pre-confirmation reference uses 32 total rollout target, depth 12, beta 1, alpha 0.02 and a 1% root floor. Retain its gate and floor in the incumbent comparison. |
| Critic tree | Cover every legal action in every world on searched roots. Expand three tree plies, including the root Command. Use acting-view signed critic cutoffs and exact terminal outcomes. Each interior chooser backs up its own mirror policy. |
| Hybrid | Same per-world tree. At each live cutoff, sample one eight-Command trajectory from the policy, using each chooser's view. Use the native outcome on early termination or the acting-view critic at the final cutoff. |
| Belief-pooled | Same critic tree. At an interior hero information set, combine the per-action Qs of compatible histories, update once and apply that policy in each member world. Opponent decisions retain their world-specific policies. |
| Adaptive | Same per-world critic tree and binary skip as the fixed tree. On a searched root use half the nominal world count for normalized policy entropy below 0.5 and twice the count otherwise. Round half up, minimum one whole world. |

Start the critic tree at four equally weighted physical determinizations per root. Every tree uses alpha 0.02, beta 1, a uniform reference and the same binary root skip (maximum prior at least 0.98). Calibrate the number of whole worlds for each arm. Preserve at least two in the pooled arm. Changing worlds buys or sells compute while preserving each treatment's horizon. A large decision may exhaust the available time even at minimum width. Count and expose that failure. Use batched native stepping and observation rows in every arm. Report the flat control's support and skip rate separately if the standing settings differ.

For pooling, begin with equal masses for sampled physical worlds. Carry the product of the opponent's retained, normalized acting-view action probabilities forward along each history. This fixes the likelihood model before backup. Combine paths with identical hero-visible histories and aligned legal actions, adding the masses of indistinguishable paths. Include the hero's own choices and visible reveals in the history. Private opponent choices that look identical to the hero must stay pooled. Normalize within the information set. Back up each world's child values under the shared hero policy so the root still integrates each physical world exactly once. Record the fraction of expanded hero decisions with more than one distinct world and their effective sample sizes. A singleton-only run supplies no evidence about removing strategy fusion.

### Deals, clock and scope

1. **Calibrate on mini-r2.** Use the frozen width-64 raw policy at update 1,000 from training seed 40902 (float32). On held-out TLA deal indices 28–31 collect nonforced roots from both seats of raw-policy games. Time all five arms on the same roots and seeds, including gate, sampling, inference, transfer, backup and selection. Warm once outside the clock, interleave arm order and use one worker. The standing flat mean is the target. Scale world counts by target/measured mean, round half up and retime, at most twice. Ignore all game outcomes here. Freeze allocations before scoring.
2. **Confirm on fresh deals.** Use indices 32–63, all four registered duels per deal, four crossed legs per duel (128 blocks, 512 games). Use the same shuffle and policy-sampling seed convention across arms. Count wins as 1, draws as 0.5 and losses as 0. Admit only complete blocks whose four Command streams replay to the recorded winners. Publish missing blocks, timeouts and reasons. Report the four scores and intervals from 10,000 resamples of whole deal indices with seed 740, reusing draws across comparisons. Give the per-deal results and completion denominator. An incomplete panel is descriptive. At 128 games per duel even an independent-game calculation at parity gives a roughly 11-point half-width at 98.75%. The actual interval comes from paired deals. This panel can resolve a large gain and can easily leave a three- to five-point gain open.
3. **Match the observed clock.** A candidate/control ratio in [0.90, 1.10] counts as matched. Include skipped nonforced roots in the denominator. Record mean, p50, p95, search seconds per game, worlds, tree and tail Commands, batch rows per forward, forwards per decision, inference seconds and rows per inference second. Break out high- and low-entropy budgets. Report paired GPU throughput on one CUDA device with compact defaults and the same precision if rental capacity permits. A CPU or MLX timing cannot establish CUDA efficiency.
4. **Placement and replication.** Use mini-r2 for free w64 screening/calibration. Choose one confirmation device from measured throughput and the remaining cap before opening the fresh-deal outcomes. Recalibrate on that device and measure all its arms there. If the projected confirmation cannot fit, report the shortfall without ranking partially played arms. Only a qualifying w64 candidate can advance to the existing width-384 champion (seed 65501, update 800, bf16) at the same cap. Use fresh indices 64–95 and that device's own calibration. These checkpoints have one training seed each and different recipes. Their deal intervals quantify evaluation noise only. No new training is required.

Predefine tactical opportunities as nonforced blocker declarations, or priority decisions with a nonempty stack and at least two legal offers. Report occurrence, root action changes from the paired raw draw, and game score among legs in which the seat encountered at least one such decision. Count a leg once per stratum. Separately report those quantities for roots in each entropy band. The conditional game scores describe reached positions. Overall game outcomes decide each duel.

### Experimental controls

- *Learned skill vs deck strength, rules, and exposure:* All five arms wrap the same frozen checkpoint (`w64`, seed 40902, update 1,000, float32) on the same engine and open-deck held-out TLA pools, with both decks and both seats crossed on every four-leg deal.
- *Policy-only vs search-assisted compute:* Every arm logs the paired raw-policy draw alongside its searched action on every nonforced root, separating baseline policy behavior from search-driven move changes and wall-clock cost.

## Results

**None of the three mirror-tree architectures beat its comparator at matched decision time on the frozen w64 checkpoint.** Across 125 admitted confirmation blocks (500 replay-verified games, 86,206 decisions on eager float32 NVIDIA L4; 3 blocks missing at the 512-fact limit), every duel stayed within three percentage points of even. Belief pooling and adaptive entropy allocation each completed all 32 deals (128 games) at matched clock (`1.05×` and `1.02×` mean decision time) and landed at **49.2%** (`−0.8 pts`, 98.75% CI **46.9–50.0%**) and **50.8%** (`+0.8 pts`, **50.0–53.1%**). The hybrid tree with an 8-Command rollout tail ran **20% slower per decision** than both controls even after two calibration retimings (`0.140–0.142 s` vs `0.116–0.119 s`) and **52% slower at p95** than flat rollouts (`0.434 s` vs `0.286 s`), while scoring **48.4%** against flat rollouts on 31 complete deals (full 32-deal bounds **46.9–50.0%**, outer 98.75% CI **39.8–57.0%**) and **52.5%** against the critic tree on 30 complete deals (full 32-deal bounds **49.2–55.5%**, outer 98.75% CI **41.4–63.3%**). Because no w64 candidate qualified, the width-384 replication did not run.

### 1. Did any candidate beat its comparator at matched decision time?

**No candidate achieved its expected gain or cleared the adoption bar.** On the two complete 32-deal duels (zero missing games), belief pooling lost one net game (**63.0 / 128 = 49.2%**, upper 98.75% bound **50.0%**), ruling out its predicted 53% mark at this clock; adaptive entropy allocation won one net game (**65.0 / 128 = 50.8%**, interval **50.0–53.1%**), touching parity at one end and the 53% mark at the other. On the two hybrid duels, keeping missing blocks in the 128-game denominator as missing bounds hybrid against flat rollouts at **46.9–50.0%** (**60.0 / 124 = 48.4%** observed across 31 complete deals; 98.75% CI **41.9–54.0%** on complete deals, outer **39.8–57.0%**): even winning all four missing games would leave hybrid at parity while costing 20% more mean latency and 52% more tail latency. Against the critic tree, hybrid scored **63.0 / 120 = 52.5%** across 30 complete deals (full-schedule bounds **49.2–55.5%**, complete-deal CI **47.5–58.3%**, outer **41.4–63.3%**), leaving strength open while failing the `[0.90, 1.10]` latency match (`1.20×` mean, `1.24×` search seconds per game).

| Direct duel | Complete deals (games) | Observed score (full-32 bounds) | 98.75% whole-deal interval (outer full-32) | Mean latency: cand / comp (ratio) | p95 latency: cand / comp (ratio) | Duel pace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid tree + 8-step tail vs critic tree | 30 / 32 (120 / 128) | 52.5% (49.2–55.5%) | 47.5–58.3% (41.4–63.3%) | 0.140 / 0.116 s (1.20×) | 0.432 / 0.425 s (1.02×) | 166 games/h |
| Hybrid tree + 8-step tail vs flat rollouts | 31 / 32 (124 / 128) | 48.4% (46.9–50.0%) | 41.9–54.0% (39.8–57.0%) | 0.142 / 0.119 s (1.20×) | 0.434 / 0.286 s (1.52×) | 161 games/h |
| Belief-pooled vs per-world critic tree | 32 / 32 (128 / 128) | 49.2% (49.2%) | 46.9–50.0% | 0.140 / 0.133 s (1.05×) | 0.515 / 0.486 s (1.06×) | 151 games/h |
| Adaptive entropy vs fixed critic tree | 32 / 32 (128 / 128) | 50.8% (50.8%) | 50.0–53.1% | 0.140 / 0.137 s (1.02×) | 0.507 / 0.487 s (1.04×) | 150 games/h |

*All 500 admitted games were decisive (251 seat-0 wins, 249 losses, 0 draws) and replayed to their recorded winners on eager float32 NVIDIA L4. Intervals resample whole deals (10,000 draws, seed 740, simultaneous two-sided 98.75% across the four comparisons). Outer full-32 intervals set missing blocks to 0 for the lower bound and 1 for the upper bound rather than dropping them. On the 30 deals complete in all four duels (`w64-confirmation.json`), hybrid vs flat scored 47.5% (40.8–53.3%) because deal 40951 (3–1 for hybrid) was omitted from the intersection; the other three scores were unchanged within 0.1 points.*

**Missing blocks (3 of 128 blocks, 12 of 512 games).** Every missing block failed with `ObservationCapacity` at the frozen w64 checkpoint's 512-fact limit, and all three occurred in hybrid duels: deal **40951**, leg 3 in **hybrid vs critic tree** (223 Commands, 514 > 512 facts), and deal **40962**, leg 2 in both **hybrid vs flat** and **hybrid vs critic tree** (139 and 141 Commands, 516 > 512 facts). Belief-pooled vs critic tree and adaptive vs critic tree had zero capacity failures. Evaluation has no supported way to expand fact capacity on a frozen checkpoint without changing its input contract; failure prefixes and receipts are stored in `experiments/data/search_tree_architecture/w64-confirmation.zip`. [Capacity Task](loopflow://manabot/task/89f710)

### 2. Why were the four duels so close to even?

**At `beta = 1.0` and a `0.98` confidence gate, this frozen w64 checkpoint rarely let search change its move.** Every arm skipped **57.0–60.2%** of nonforced decisions at the root gate. Even on the ~40% of decisions that were actually searched, the regularized mirror update diverged from the paired raw-policy draw on only **1.62–2.97%** of searched roots (**0.78–1.27%** of all nonforced decisions). Because belief-pooled, adaptive, and fixed critic trees all share the same 3-ply horizon, critic cutoffs, `beta = 1.0` damping, and common random numbers, **62 of 64 crossed leg pairs (96.9%) in belief-pooled vs critic tree** and **52 of 64 (81.2%) in adaptive vs critic tree** played the exact same Command sequence from start to finish. Only one deal differed from a 2–2 split in each duel (deal 40949 at 1–3 for pooling; deal 40950 at 3–1 for adaptive). By contrast, adding the 8-Command rollout tail genuinely changed trajectories — diverging in **71.7%** of crossed leg pairs against the critic tree and **77.4%** against flat rollouts — yet those changed lines broke nearly evenly (5 deals 3–1 vs 2 deals 1–3 against critic; 3 deals 3–1 vs 3 deals 1–3 and 1 deal 0–4 against flat).

| Direct duel | Skipped roots (cand / comp) | Changed moves, all roots (cand / comp) | Changed moves, searched roots (cand / comp) | Identical crossed leg pairs | Deals split 2–2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid tree + 8-step tail vs critic tree | 60.2% / 60.1% | 1.27% / 0.90% | 2.97% / 2.02% | 17 / 60 (28.3%) | 23 / 30 |
| Hybrid tree + 8-step tail vs flat rollouts | 59.0% / 57.0% | 1.19% / 0.78% | 2.57% / 1.62% | 14 / 62 (22.6%) | 24 / 31 |
| Belief-pooled vs per-world critic tree | 59.2% / 59.2% | 1.01% / 0.99% | 2.18% / 2.15% | 62 / 64 (96.9%) | 31 / 32 |
| Adaptive entropy vs fixed critic tree | 59.6% / 58.8% | 1.02% / 1.04% | 2.18% / 2.24% | 52 / 64 (81.2%) | 31 / 32 |

*Crossed leg pairs compare leg 0 vs leg 1 and leg 2 vs leg 3 within each deal (same decks and play/draw order, with seats swapped). A skipped root can still show `changed` (~0.14–0.23%) when the paired raw draw sampled an action outside the ≥98% argmax.*

### 3. How did wall time and GPU batching compare across architectures?

**Pure 3-ply critic trees delivered 2.5–2.9× higher GPU inference throughput than flat rollouts on eager NVIDIA L4, whereas 8-step rollout tails broke that batching advantage.** In confirmation, flat rollouts averaged **26.8 rows per forward** across **6.08 forwards per decision** (**1,776 rows/inference s**, with **77.3%** of decision time spent in model inference). Pure 3-ply critic trees batched **79.1–95.1 rows per forward** across only **2.64–2.86 forwards per decision**, reaching **4,363–5,073 rows/inference s** and cutting inference to **34–41%** of decision time (the rest in native stepping and world sampling). Appending an 8-Command rollout tail cut batch width to **51.7–53.2 rows/forward**, doubled forward calls to **5.36–5.49/decision**, and dropped throughput to **3,111–3,192 rows/inference s**. Even after calibration cut hybrid down to 2 worlds (the minimum for multi-world averaging), it still spent **11.9–12.0 s/game per seat** vs **9.7–10.4 s/game** for its comparators, while adaptive (**12.1 s/game**, `1.03×` vs critic's `11.8 s/game`) and belief pooling (**12.2 s/game**, `1.05×` vs critic's `11.6 s/game`) stayed cleanly inside the budget.

| Arm (confirmation duel, widths) | Mean / p50 / p95 (s/decision) | Search time per seat (s/game) | Worlds per searched root | Commands / decision (tree / rollout) | Batch width (forwards / decision) | GPU throughput (inference share) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Flat rollouts (vs hybrid, 32 rollouts × 12) | 0.119 / 0.015 / 0.286 s | 10.45 s | 13.9 | 0 / 162.6 | 26.8 rows (6.08) | 1,776 rows/s (77.3%) |
| Critic tree (vs hybrid, 11 worlds) | 0.116 / 0.014 / 0.425 s | 9.72 s | 11.0 | 220.6 / 0 | 83.6 rows (2.64) | 4,614 rows/s (41.2%) |
| Critic tree (vs pooled, 11 worlds) | 0.133 / 0.015 / 0.486 s | 11.60 s | 11.0 | 254.6 / 0 | 91.3 rows (2.79) | 4,878 rows/s (39.2%) |
| Critic tree (vs adaptive, 11 worlds) | 0.137 / 0.015 / 0.487 s | 11.83 s | 11.0 | 263.1 / 0 | 93.0 rows (2.83) | 4,941 rows/s (38.7%) |
| Hybrid tree + 8-step tail (vs critic, 2 worlds) | 0.140 / 0.014 / 0.432 s | 12.02 s | 2.0 | 42.6 / 242.7 | 53.2 rows (5.36) | 3,192 rows/s (64.0%) |
| Hybrid tree + 8-step tail (vs flat, 2 worlds) | 0.142 / 0.015 / 0.434 s | 11.92 s | 2.0 | 42.8 / 241.9 | 51.7 rows (5.49) | 3,111 rows/s (64.5%) |
| Belief-pooled critic tree (vs critic, 9 worlds) | 0.140 / 0.015 / 0.515 s | 12.19 s | 9.0 | 208.6 / 0 | 79.1 rows (2.64) | 4,363 rows/s (34.1%) |
| Adaptive critic tree (vs critic, 5 / 20 worlds) | 0.140 / 0.015 / 0.507 s | 12.12 s | 12.8 | 272.3 / 0 | 95.1 rows (2.86) | 5,073 rows/s (38.4%) |

*Common-root calibration (final retiming pass, 2,702 shared roots on deals 28–31) showed the same GPU ordering: flat 1,717 rows/inference s (`117.5 ms`), hybrid 2,503 (`121.5 ms`), belief-pooled 3,621 (`100.2 ms`), critic 4,108 (`94.9 ms`), and adaptive 4,430 (`102.3 ms`). Notice that the critic tree itself ran faster against hybrid (`115.9 ms`) than against pooled or adaptive (`133.1–137.3 ms`), showing the reached-position confound directly.*

### 4. How did search behave on tactical opportunities, entropy bands, and pooled hero sets?

**Both belief pooling and adaptive reallocation executed as designed, but neither produced a tactical or high-entropy score separation.**

- **Belief-pooled hero sets:** In confirmation, **58.6%** of the pooled arm's expanded interior hero information sets merged multiple physical worlds, averaging **5.35 effective worlds** per hero set (against 9 sampled worlds). The largest prior difference between pooled members sharing identical hero policy inputs was **1.77e-5** (CUDA batch-position rounding, zero input mismatches). This confirms the experiment genuinely exercised information-set pooling rather than a singleton-only degenerate case.
- **Adaptive entropy reallocation:** On high-entropy roots (`H ≥ 0.5`, 0% skipped, ~21% of decisions), adaptive allocated **20.0 worlds** (**0.454 s/decision**) vs critic's **11.0 worlds** (**0.290 s/decision**), while cutting low-entropy roots (`H < 0.5`, ~75% skipped) to **1.23 mean worlds** (5 on searched roots, **0.056 s/decision**) vs critic's **2.81 mean worlds** (**0.097 s/decision**). Despite spending 1.8× more worlds on high-entropy roots, adaptive changed moves on **2.66%** of high-entropy roots vs critic's **2.58%**.
- **Tactical opportunities:** Nonforced blocker declarations and nonempty-stack priority decisions made up **14.4–14.5%** of all nonforced roots (~1,455–1,611 per arm across 107–115 legs per seat), yet **66.3–71.3%** were skipped by the confidence gate and only **0.44–0.81%** changed from the raw draw (**0.94–1.99%** of searched tactical roots). Conditional leg scores among legs with at least one tactical opportunity tracked overall duel scores within a point.

| Stratum and duel (candidate vs comparator) | Opportunities (cand / comp) | Action changes (cand / comp) | Mean latency (cand / comp) | Legs with stratum (cand / comp) | Conditional leg score (cand / comp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Tactical:** Hybrid vs critic tree | 1,487 / 1,455 | 0.61% / 0.48% | 0.106 / 0.090 s | 107 / 109 | 53.3% / 47.7% |
| **Tactical:** Hybrid vs flat rollouts | 1,507 / 1,574 | 0.66% / 0.44% | 0.107 / 0.095 s | 111 / 112 | 48.6% / 51.8% |
| **Tactical:** Belief-pooled vs critic tree | 1,606 / 1,611 | 0.75% / 0.74% | 0.107 / 0.101 s | 115 / 115 | 49.6% / 51.3% |
| **Tactical:** Adaptive vs critic tree | 1,594 / 1,607 | 0.75% / 0.81% | 0.092 / 0.103 s | 115 / 115 | 51.3% / 49.6% |
| **High entropy (`H ≥ 0.5`):** Hybrid vs critic tree | 2,100 / 2,062 | 4.05% / 2.67% | 0.308 / 0.238 s | 120 / 120 | 52.5% / 47.5% |
| **High entropy (`H ≥ 0.5`):** Hybrid vs flat rollouts | 2,222 / 2,202 | 3.33% / 2.45% | 0.304 / 0.258 s | 124 / 124 | 48.4% / 51.6% |
| **High entropy (`H ≥ 0.5`):** Belief-pooled vs critic tree | 2,331 / 2,329 | 2.57% / 2.53% | 0.293 / 0.280 s | 128 / 128 | 49.2% / 50.8% |
| **High entropy (`H ≥ 0.5`):** Adaptive vs critic tree | 2,327 / 2,323 | 2.66% / 2.58% | 0.454 / 0.290 s | 128 / 128 | 50.8% / 49.2% |
| **Low entropy (`H < 0.5`):** Hybrid vs critic tree | 8,239 / 8,002 | 0.56% / 0.45% | 0.097 / 0.085 s | 120 / 120 | 52.5% / 47.5% |
| **Low entropy (`H < 0.5`):** Hybrid vs flat rollouts | 8,211 / 8,725 | 0.61% / 0.36% | 0.098 / 0.084 s | 124 / 124 | 48.4% / 51.6% |
| **Low entropy (`H < 0.5`):** Belief-pooled vs critic tree | 8,808 / 8,831 | 0.59% / 0.59% | 0.100 / 0.094 s | 128 / 128 | 49.2% / 50.8% |
| **Low entropy (`H < 0.5`):** Adaptive vs critic tree | 8,791 / 8,703 | 0.58% / 0.63% | 0.056 / 0.097 s | 128 / 128 | 50.8% / 49.2% |

*Each leg is counted once per stratum in which the seat faced at least one qualifying decision. Every completed leg had both high- and low-entropy roots, so those two conditional scores equal the complete-deal duel scores.*

## What they support

- **Belief pooling does not buy strength on w64 at `beta = 1.0`.** With 32/32 complete deals at matched clock (`1.05×` mean, `1.06×` p95) and genuine pooling (58.6% shared hero sets, 5.35 effective worlds), belief pooling scored **49.2% [46.9%, 50.0%]** and played identically to the per-world critic tree on **96.9%** of crossed leg pairs.
- **Short 8-Command rollout tails fail the cost-strength trade against flat rollouts at this budget.** Dropping to 2 worlds to pay for the tail cut GPU batch width by ~40% vs critic trees, doubled forward calls, still ran **20% slower per decision** and **52% slower at p95** than flat rollouts, and scored **48.4%** on 31/32 deals (**46.9–50.0%** across all 32 deals). Even best-case fill-in of its one missing block leaves it no better than even at higher latency.
- **Pure 3-ply critic trees are substantially more GPU-efficient than flat rollouts on eager L4.** Batching all legal children across 9–11 worlds yielded **4,363–5,073 rows/inference s** vs **1,776** for flat rollouts (`2.5–2.9×`), shifting the bottleneck out of GPU forward passes (`34–41%` inference share vs `77%` for flat) and into native stepping and world sampling.
- **Adaptive entropy world allocation hits its latency and tail-latency targets cleanly.** Halving worlds below `H = 0.5` and doubling at/above `0.5` kept mean latency (`1.02×`), p95 (`1.04×`), and search seconds per game (`1.03×`) matched to the fixed critic tree while concentrating 20 worlds on uncertain roots — even though `beta = 1.0` prevented those extra worlds from changing moves (`81.2%` identical crossed games, `50.8% [50.0%, 53.1%]`).
- **What the numbers cannot settle:**
  - **Looser regularization (`beta ≪ 1`), larger budgets, or stronger checkpoints (`w384`).** Because `beta = 1.0` damped search updates to ~2% move changes on searched roots, this study cannot settle whether pooling, rollout tails, or adaptive budgets help once search actually overrides the policy prior frequently.
  - **Hybrid vs critic strength at matched latency.** Observed **52.5%** (full-32 bounds **49.2–55.5%**, outer CI **41.4–63.3%**) remains open, confounded by hybrid's 20% extra mean latency and two missing blocks.
  - **Training-seed variance.** Only one frozen w64 training seed (`40902`) was evaluated; whole-deal intervals quantify deal-level evaluation noise only.
  - **Compiled CUDA or `bf16` hardware ratios.** All runs used eager float32 on NVIDIA L4 (`compiled=False` due to `Task e30a63`); compiled forwards could change the relative cost of tree vs rollout-tail batch shapes.

## Recommendation

**Keep the standing flat mirror search defaults from MTG-720 unchanged** (`plain` interior, `0.01` floor gate, 32 rollouts, depth 12, `alpha = 0.02`, `beta = 1.0`), and do not promote hybrid tails, belief pooling, or adaptive entropy worlds to any default. Keep the belief-pooling and leaf-value hooks in [`manabot/sim/search/mirror_tree.py`](../../manabot/sim/search/mirror_tree.py) internal and opt-in rather than exposing them on the published API. Do not spend further budget replicating these `beta = 1.0` settings on the `w384` champion.

**What would change this recommendation:** First identify a search regime (looser `beta` or a stronger `max_facts = 2048` checkpoint such as `w384`) where mirror search diverges meaningfully from the raw policy on searched roots (well above 2%), and resolve compiled CUDA evaluation ([Task e30a63](loopflow://manabot/task/e30a63)). In such a regime, adaptive entropy allocation is the cheapest lever to retest because it already matches mean, p95, and per-game latency cleanly; belief pooling is only worth retesting if per-world trees exhibit measurable strategy-fusion divergence across worlds rather than 96.9% identical play.

## Caveats

- **Strongest confound (reached-position mix):** Different search policies steer games into different mixtures of cheap and expensive decisions. This surfaced directly in confirmation: the identical 11-world critic tree averaged **115.9 ms/decision** against hybrid vs **133.1–137.3 ms/decision** against pooled and adaptive, and hybrid hit the 512-fact observation ceiling on three blocks where critic, pooled, and adaptive stayed below 512 facts on every deal.
- **Incomplete panel (125 / 128 blocks, 500 / 512 games):** By the pre-registered rule, the three `ObservationCapacity` failures make the overall four-duel panel descriptive, although belief-pooled vs critic tree and adaptive vs critic tree each completed 32/32 deals. All missing games stay in the full-32 denominator as missing bounds rather than being zeroed or dropped.
- **Unmatched hybrid latency:** Two calibration retimings left hybrid at its 2-world floor (`121.5 ms` vs critic `94.9 ms` in calibration; `139.5–141.7 ms` vs `115.9–118.6 ms` in confirmation). Cutting to 1 world would eliminate multi-world averaging.
- **Single training seed and eager CUDA float32:** Results cover one frozen w64 seed (`40902`, update 1,000) on eager float32 RunPod L4 (~USD 3.02 across six L4 runs, ~USD 3.1 committed under the USD 15 cap). No width-384 or multi-seed replication ran.
- **Refutations and draft corrections kept on the record:** All four pre-registered score predictions (≥55% for hybrid vs each control, ≥53% for belief pooling and adaptive) were missed. This finalized report corrects two reporting errors from the initial confirmation summary commit (`89766a5512`): deal **40951** failed in **hybrid vs critic tree** (not hybrid vs flat, where deal 40951 completed 3–1 for hybrid), and the earlier summary table restricted all four duels to the 30-deal intersection (reporting `47.5% [40.8–53.3%]` for hybrid vs flat and dropping two complete deals each from belief-pooled and adaptive). Both the full-schedule bounds and the 30-deal intersection note are retained here.

## Appendix: Run record

Registration preceded scoring. The upstream choices, calibration progression, and run receipts are recorded below. Per-deal scores, full decision-level timings, and replay Command streams are archived in `experiments/data/search_tree_architecture/w64-confirmation.zip` (summary in `w64-confirmation.json`; calibration archives in `cuda-{initial,retime1,retime2}.{json,zip}`, fetchable via `uv run --extra artifacts python -m manabot.data fetch <path>`).

### Calibration progression (eager NVIDIA L4, float32, 2,702 shared roots on deals 28–31)

| Pass | Flat (32 × 12) | Critic tree (worlds, mean) | Hybrid + 8-step tail (worlds, mean) | Belief-pooled tree (worlds, mean) | Adaptive tree (nominal worlds, mean) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial | 116.4 ms | 4w · 56.8 ms | 4w · 162.0 ms | 4w · 65.3 ms | 4w · 62.0 ms |
| Retime 1 | 112.5 ms | 8w · 79.0 ms | 3w · 139.0 ms | 7w · 87.1 ms | 8w · 90.3 ms |
| Retime 2 (frozen) | 117.5 ms | 11w · 94.9 ms | 2w · 121.5 ms | 9w · 100.2 ms | 10w · 102.3 ms |

### Non-even confirmation deals (all other complete deals split 2–2)

- **Hybrid vs critic tree (30 / 32 complete; missing 40951, 40962):** candidate 3–1 on deals `40932`, `40949`, `40954`, `40957`, `40958`; comparator 3–1 on deals `40934`, `40945`.
- **Hybrid vs flat rollouts (31 / 32 complete; missing 40962):** candidate 3–1 on deals `40951`, `40958`, `40959`; comparator 3–1 on deals `40932`, `40934`, `40944`, and 4–0 on deal `40945`.
- **Belief-pooled vs critic tree (32 / 32 complete):** comparator 3–1 on deal `40949`.
- **Adaptive vs critic tree (32 / 32 complete):** candidate 3–1 on deal `40950`.

### Declaration and run ledger

The Etude declaration takes the confirmed settings in `MANABOT_TREE_SETTINGS` as a JSON object. Set `tree_filter` to `plain` or `top2` and record the flat incumbent's `flat_filter`, `flat_gate`, `flat_floor`, `flat_rollouts` and `flat_depth`. The integer fields `critic`, `hybrid`, `pooled` and `adaptive` set world counts and default to four. For each retiming pass multiply each tree width by the flat mean divided by its own mean, round half up and apply the arm's minimum. The flat control keeps its allocation. Use `MANABOT_TREE_PHASE` values `initial`, `retime1`, `retime2` and `confirm` so repeated measurements have separate match identities. `MANABOT_TREE_MACHINE` labels the selected Etude placement and defaults to `mini-r2`. For champion replication set `MANABOT_TREE_CHECKPOINT=w384` and list the qualifying candidate names in `MANABOT_TREE_FINALISTS`, comma-separated. Submit against the remaining cumulative allowance on each launch. [Etude experiment](../search_tree_architecture.py)

| Item | Commit / source | Run ID / PR | State | Cost |
| --- | --- | --- | --- | --- |
| Initial w64 calibration, deals 28–31 | `02f1672df630` | `search_tree_architecture/evals-9ae8d5fe431c` | Cancelled while queued, 0 / 4 blocks, no worker started | USD 0.00 |
| Initial w64 calibration, rerun after opening fix | `fdb92ba08dfa` | `search_tree_architecture/evals-9ae8d5fe431c-2` | Failed during result delivery on `mini-r2`, 0 / 4 blocks admitted | USD 0.00 |
| Initial w64 calibration, rerun after table delivery fix | `b164c113665d` | `search_tree_architecture/evals-9ae8d5fe431c-3` | Cancelled while queued after CUDA became the confirmation device | USD 0.00 |
| Initial w64 CUDA calibration, deals 28–31 | `d4121c35f79c` | `search_tree_architecture/evals-7d95d7b03c23` | Failed at first CUDA forward on all four deals, 0 / 4 blocks | ~USD 0.21 |
| Initial w64 CUDA calibration, eager evaluator | `50fa71481645` | `search_tree_architecture/evals-7d95d7b03c23-2` | Completed, four deals and 16 replayed games, slot released | ~USD 0.15 |
| w64 cuda retime1 calibration | `c723bb18b47f` | `search_tree_architecture/evals-1fba752a0a0f` | Completed, four deals and 16 replayed games, slot released | ~USD 0.08 |
| w64 CUDA retime2 calibration | `c36cb2563425` | `search_tree_architecture/evals-45500658350b` | Failed, 3 of 4 deals; pooled-hero rounding check on deal 29 | ~USD 0.18 |
| w64 cuda retime2 calibration | `1f6bfaa28af0` | `search_tree_architecture/evals-45500658350b-2` | Completed, four deals and 16 replayed games, slot released | ~USD 0.14 |
| w64 CUDA confirmation, deals 32–63 | `09c128997726` | `search_tree_architecture/evals-8fc661177c1f` | Done, 125 / 128 blocks; 3 failed on the 512-fact capacity; rental ended 13:31 UTC | ~USD 2.26 |
| Upstream filter confirmation (MTG-720) | `ac57a0f622` | `search_filtering/evals-eff5bb33773f` · [PR #745](https://github.com/loopflowstudio/manabot/pull/745) | Completed (1,008 games); confirmed `tree_filter="plain"` (beat top-2 26/48, beat flat 28/48 = 58.3%) and standing flat incumbent (`plain`, `floor`, 0.01, 32 rollouts, depth 12, alpha 0.02, beta 1.0) | $0.00 |
| Upstream batched rollouts (MTG-677) | Merged on `main` | [PR #723](https://github.com/loopflowstudio/manabot/pull/723) | Merged; supplies `rollout_values`, `Root.from_physical_worlds`, and `experiments.search_sweep` | — |
| Upstream compact inference (MTG-693) | Merged on `main` | [PR #736](https://github.com/loopflowstudio/manabot/pull/736) | Merged; unified `load_evaluator` (`InferenceLayout.fastest`) and `PolicyEvaluator.prepare` | — |

2026-12-04, before scoring. The registration is commit `35f1f5de68`. The shared hero backup and batched cutoff evaluator landed on main at `712cb51d8b`. A one-root fixture exercised all five choices against the pending batched rollout API. Etude expanded the w64 declaration to four calibration blocks and 128 distinct confirmation blocks. The launcher recorded a USD 15.00 limit and USD 0.00 committed. No tournament has launched. The compact inference PRs remain open and the MTG-720 filter confirmation is in progress. [Search software PR #754](https://github.com/loopflowstudio/manabot/pull/754)

2026-12-04, launch check. Etude showed 25 of 108 blocks delivered for MTG-720’s confirmation on deals 16–27 (`search_filtering/evals-eff5bb33773f`, source `839106001b76`). The tree filter and flat incumbent for calibration await the completed comparison. Both compact inference PRs were still open. Etude listed zero runs for this study, with USD 0.00 of USD 15.00 committed and no rental started. [MTG-720 comparison](https://github.com/loopflowstudio/manabot/pull/745) · [MTG-677](https://github.com/loopflowstudio/manabot/pull/723) · [MTG-693](https://github.com/loopflowstudio/manabot/pull/736)

2026-12-04, report check. Etude still listed zero runs for `search_tree_architecture` (USD 0.00 of USD 15.00 committed, zero rentals started) and showed 31 of 108 matches delivered for MTG-720 (`search_filtering/evals-eff5bb33773f`, source `839106001b76`, ~22 matches/hour, ~3.5 hours remaining on `mini-r2`). PRs #745, #723 and #736 remained open. No new run was started, no result artifacts were produced, and no rows were added to `experiments/ledger.tsv`.

2026-12-04, prerequisites resolved and frozen before scoring. Synced onto `main` (`5660c4d58a`, merge `6d4f809d51`) incorporating PR #723 (MTG-677) and PR #736 (MTG-693), and updated `experiments/search_tree_architecture.py` to use `main`'s unified `load_evaluator(..., device=device)` (`InferenceLayout.fastest`) and `PolicyEvaluator.prepare(batch)`. MTG-720 ([PR #745](https://github.com/loopflowstudio/manabot/pull/745), source `ac57a0f622`) completed all 1,008 games and froze `tree_filter="plain"` (unfiltered tree beat top-2 26/48 and beat flat 28/48 = 58.3%) and the standing flat incumbent (`flat_filter="plain"`, `flat_gate="floor"`, `flat_floor=0.01`, `flat_rollouts=32`, `flat_depth=12`, `alpha=0.02`, `beta=1.0`). Frozen initial `MANABOT_TREE_SETTINGS`: `{"tree_filter":"plain","flat_filter":"plain","flat_gate":"floor","flat_floor":0.01,"flat_rollouts":32,"flat_depth":12,"critic":4,"hybrid":4,"pooled":4,"adaptive":4}`.

2026-12-04, calibration repair. Deal 28 (game seed 40928, leg 0, zero Commands played, decision seed 74806863669752470) reproduced a pooling error before the first worker started. The search merged the opponent’s public keep and mulligan branches while the hero chose a card to bottom. Their board and seven offers agreed, but their visible continuation rows and finite priors differed. The grouping now includes the viewer’s continuation. The same four-world checkpoint fixture completes and still shares a hero decision across worlds. The replay is available with `uv run --extra artifacts python -m manabot.data fetch experiments/data/search_tree_architecture/pooled-opening-40928.jsonl`. [MTG-740](loopflow://manabot/task/MTG-740)

2026-12-04, calibration delivery repair. Etude rejected deal 28 (seed 40928) after the four legs replayed because `decisions.effective_worlds_sum` was a NumPy float64. The worker now returns a Python float. Etude’s table validator accepted all five arms on the opening fixture. The failed block receipt is in `experiments/data/search_tree_architecture/initial-failure.zip`. Etude retained no Command blobs for this rejected delivery. [MTG-740](loopflow://manabot/task/MTG-740)

2026-12-04, CUDA timing placement. The first Mac block reached delivery in under four minutes of the evaluation phase. While the repaired Mac job waits for its worker, the same four w64 calibration deals can use an open slot on a shared RunPod L4. Set `MANABOT_TREE_HOURS=1` for this timing job. Etude quoted USD 0.34 for the bounded window. The measured arm times on each device will determine its own allocations.

2026-12-04, CUDA execution repair. The L4 compiled evaluator failed at the first forward on seeds 40928–40931. Torch Dynamo rejected the dispatch keys of `obs.bucket_needs`. All four zero-Command prefixes and the Etude failure receipts are published in `experiments/data/search_tree_architecture/cuda-initial-failure.zip`. The retry uses eager CUDA for every arm with the same checkpoint, precision and compact batched layout. Etude released the study’s slot, and the existing rental continued serving its other run. [Compiled CUDA evaluator defect](loopflow://manabot/task/e30a63)

2026-12-04, CUDA admission. Etude declined the full-balance request before queuing while the prior run's cost estimate updated. The retry requests at most USD 0.50 for the quoted one-hour window under the same USD 15 experiment limit.

2026-12-05, initial CUDA calibration. All five arms saw the same 2,702 roots on deals 28–31. Mean milliseconds per decision were 116.4 flat, 56.8 critic, 162.0 hybrid, 65.3 pooled and 62.0 adaptive. The first retiming uses 8 critic worlds, 3 hybrid, 7 pooled and 8 adaptive. At four worlds, 67.9% of expanded hero information sets in the pooled arm included multiple worlds. The archive and per-arm throughput are in `experiments/data/search_tree_architecture/cuda-initial.{zip,json}`.

2026-12-05, cuda retime1. All five arms measured 2,702 common roots. Mean milliseconds per decision were flat 112.5, critic 79.0, hybrid 139.0, pooled 87.1, adaptive 90.3. Next retiming widths are critic 11, hybrid 2, pooled 9, adaptive 10. Etude stored all 16 Command streams. The archive and per-arm timing are in `experiments/data/search_tree_architecture/cuda-retime1.{zip,json}`.

Etude recorded the end of shared rental `rp-l4-s2-b95bf264d82a` at 08:47 UTC on December 5. The run table uses the launcher’s per-run cost estimates after closure. The second retiming used the next shared L4, `rp-l4-s2-b3b9cb1fda1b`.

2026-12-05, retime2 repair. Deal 29 (game seed 40929, leg 0, 102 Commands played, decision seed 16881414841081946556) failed in the pooled arm on the L4. Two worlds grouped as one hero decision had priors that differed beyond `np.allclose`. Replayed on CPU, the same decision completes with identical priors and identical hero policy input, so the gap came from batch position in the CUDA forward. The pooled check now compares the hero's encoded policy input when priors differ and fails only if that input differs. Each decision row records the largest gap as `shared_prior_delta`. The partial run is in `experiments/data/search_tree_architecture/cuda-retime2-partial.zip`. Retime2 reruns with the same widths. [MTG-740](loopflow://manabot/task/MTG-740)

2026-12-05, cuda retime2. All five arms measured 2,702 common roots. Mean milliseconds per decision were flat 117.5, critic 94.9, hybrid 121.5, pooled 100.2, adaptive 102.3. Last tested widths are critic 11, hybrid 2, pooled 9, adaptive 10. Etude stored all 16 Command streams. The archive and per-arm timing are in `experiments/data/search_tree_architecture/cuda-retime2.{zip,json}`.

2026-12-05, allocations frozen before scoring. Calibration used both permitted retimings, so the retime2 widths stand: `{"tree_filter":"plain","flat_filter":"plain","flat_gate":"floor","flat_floor":0.01,"flat_rollouts":32,"flat_depth":12,"critic":11,"hybrid":2,"pooled":9,"adaptive":10}`. The means are not matched. Critic (94.9 ms) runs 19% under flat (117.5 ms) and 22% under hybrid (121.5 ms). The pooled and adaptive arms are within 8% of critic. The confirmation duels therefore check latency matching from their own clocks before applying the adoption rule. Across 566 pooled CUDA decisions, the largest prior gap between members with the same hero input was 3e-6. Confirmation plays deals 32–63 on the shared L4 with eager CUDA.

2026-12-05, confirmation. Etude admitted 125 of 128 blocks. Three failed on the checkpoint's 512-fact observation capacity. Raising capacity would change the frozen checkpoint's input contract, and the evaluator has no supported override, so the panel stays incomplete and descriptive. Shared rental `rp-l4-s2-2060bd75b91c` ended at 13:31 UTC. The queued Mac calibration was cancelled. The study committed about USD 3.1 of its USD 15 limit. [Capacity Task](loopflow://manabot/task/89f710)

2026-12-05, report finalized. Verified raw parquet and failure receipts in `w64-confirmation.zip`, added full-schedule missing-block bounds, GPU throughput and strata readouts, crossed-leg action-identity accounting, and the `What they support`, `Recommendation`, and `Caveats` sections. Corrected deal 40951's failure attribution (`hybrid vs critic`, not `hybrid vs flat`) and updated `experiments/ledger.tsv` to use full per-duel counts and full-32 bounds. No new run was started and no search default was changed.
