# Root and interior filtering in magnetic-mirror search

## Question

On held-out open-deck TLA, does a multi-ply magnetic-mirror tree win more games than the best flat mirror rollout and the incumbent flat search at the same mean wall seconds per live decision? The incumbent uses a 1% root floor, a 32-rollout target and depth 12. The strongest confound is that changing the search changes the positions reached. A policy that skips easy roots can have the same mean latency while making hard decisions much slower. Compare replay-verified four-game deals with decks and seats crossed, time the entire choice including skips, and report the p95 alongside the mean. The total Etude cap for screening, calibration, confirmation, retries and any replication is **USD 15**.

**Prediction (finding, committed before play, 2026-12-04).** At matched time, the filtered tree will reach at least one more ply on average than the full tree, measured by the deepest Command per searched decision. I predict the selected tree will score at least 55% in **each** direct duel against the flat finalist and the incumbent. A shallower depth gain or either score below 55% misses the respective prediction. Prefer the tree only if both duels score at least 55%, each whole-deal 95% interval lies above parity, and its p95 decision time is at most 1.25 times its opponent's in each duel. Use the same score and latency criteria for the flat finalist against the incumbent. If a candidate's upper interval rules out 55% or its p95 exceeds the limit, retain its comparator. Otherwise the decision stays open. An observed mean-time ratio outside 0.90–1.10 disqualifies that duel from a matched-time claim.

The earlier MTG-183 mirror search scored 13.2 percentage points above PUCT on 478 shared deals against a common opponent, with a 95% interval of +9.1 to +17.3 points and lower latency. All search arms here use magnetic-mirror updates. [Earlier report](search-mirror.md)

## Method

Every match pairs two search configurations over the **same frozen checkpoint**, the same engine rules, open decklists, and crossed four-game blocks. Each block plays four legs on one held-out TLA deal with shared shuffles and paired draw seeds (by deal seed, native seat, and decision count), swapping both decks and first/second seat across legs. Because no model is trained and decks, seats, and weights are crossed within every block, deck strength, seat order, rules, and learned weights cancel; score differences isolate search-assisted compute from policy-only play (`raw`).

The primary study used the frozen width-64 policy from training seed 40902 at update 1,000 in float32. The optional wider check used the width-384 policy from seed 65501 at update 800 in bf16 (a separate training recipe, also one seed). All search arms draw physical worlds consistent with the root viewer's hidden information, evaluate acting-view policy and signed outcome estimates, and apply magnetic-mirror updates with α = 0.02, β = 1, and a uniform reference.

| Search family | Root rule | Interior rule | Initial allocation |
| --- | --- | --- | --- |
| Flat root controls | Cross 1% floor gate (skip if ≤1 offer ≥ 1%) and 98% max-prior gate with 1% or zero root floor | Sample the prior | 32 rollout target, depth 12 |
| Flat rollout filters | 98% max-prior skip; keep every legal root offer | Unchanged, 1% floor, top two, smallest 95%-mass prefix, or temperature 0.5 | 32 rollout target, depths 12 and 24 |
| Full mirror tree | Search every nonforced decision and every root offer | Expand every legal offer at each expanded node | 2 worlds, 128 native Commands, depth limit 24 |
| Filtered mirror tree | Same as full tree | Keep top offer if prior ≥ 98%, else top two offers | Same as full tree |

Flat arms round their rollout target up to whole worlds shared across root offers. Trees advance a native vector frontier one level at a time, always covering all root offers in both worlds and then expanding complete retained sibling groups that fit the Command budget in seeded random node order. Cutoffs use the acting player's critic estimate; terminals use the native winner. Each interior node backs up its mirror policy's expected value; the root averages offer values across both worlds, updates once, and samples. Interior nodes therefore condition on lines within a single physical world, a limitation shared by both trees.

The study ran in three stages on one owned Apple M1 mini (MLX, one worker, same backend and precision per checkpoint):

1. **Screen (deals 12–15, 60 blocks, 240 games).** All 15 search arms played the raw policy to select finalists only: the best full-root flat arm (plain flat, depth 12: 8/16, fastest tied arm at 0.087 s/decision), the best flat interior filter (95%-mass prefix, depth 12: 8/16, fastest tied filter at 0.087 s/decision), and the better tree (full mirror tree: 10/16 vs 8/16 for the filtered tree).
2. **Budget calibration (deals 12–15, two passes of 28 blocks / 112 games each).** Keeping the incumbent at 32 rollouts, budgets were scaled by incumbent-to-arm mean time and retimed against raw. Final confirmation budgets froze at 34 rollouts for depth-12 flat arms, 13 rollouts for depth-24 flat arms, 114 Commands for the full mirror tree, and 107 Commands for the top-2 filtered tree. Host load drifted during pass 2, so matched-time eligibility rests on the mean times measured inside each direct confirmation duel.
3. **Fresh-deal confirmation (deals 16–27, 108 blocks, 432 games).** Nine pairings per deal played direct duels among finalists and diagnostic pairs plus three common-opponent pairings against raw. Blocks were admitted only when all four legs replayed to the native terminal winner (100% admitted, zero draws, zero missing blocks). Uncertainty uses 2,000 whole-deal bootstrap resamples (seed 720), shared across arms for paired differences.

## Results

All **252 scheduled blocks** across the five Etude runs replayed cleanly (**1,008 verified games**, **169,215 decisions**, zero missing or failed blocks, zero draws, zero retries, total launcher cost **USD 0.00**). Confirmation delivered all 108 scheduled blocks (432 games, 76,716 decisions).

### 1. Full mirror tree versus flat search (direct duels, width 64)

**The full magnetic-mirror tree beat both the incumbent and the plain open-root flat finalist by +8.3 percentage points (28/48, 58.3%; 95% interval +2.1 to +14.6 points), at slightly lower overall mean time and less than half the p95 latency.** In both duels it won 4 of 12 deals 3–1, split 8 deals 2–2, and lost zero deals. Both overall mean-time ratios fell inside the registered 0.90–1.10 band (0.942 vs incumbent, 0.951 vs plain flat), and p95 latency fell by more than half (0.257 s vs 0.629 s against the incumbent; 0.246 s vs 0.581 s against plain flat). Both duels cleared every preregistered width-64 score and latency threshold.

**By contrast, changing the flat root gate or adding flat interior filtering produced zero net score separation (+0.0 points, 24/48, 95% interval +0.0 to +0.0) across all three flat-versus-flat duels.** Every deal split 2–2. **Top-2 interior tree pruning lost to the full tree by −4.2 points (22/48, 45.8%; 95% interval −10.4 to +0.0 points)** while taking **10.5% longer** per decision.

| Direct duel (12 fresh deals, 48 games each) | Score | Effect vs parity (95% CI) | Mean s/decision (ratio) | p95 s/decision (ratio) | Verified games/hr |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full mirror tree vs incumbent flat search | 28/48 (58.3%) | +8.3 pp (+2.1 to +14.6) | 0.139 vs 0.147 (0.942) | 0.257 vs 0.629 (0.409) | 144.0 |
| Full mirror tree vs plain open-root flat, depth 12 | 28/48 (58.3%) | +8.3 pp (+2.1 to +14.6) | 0.131 vs 0.138 (0.951) | 0.246 vs 0.581 (0.423) | 152.0 |
| Plain open-root flat, depth 12 vs incumbent flat search | 24/48 (50.0%) | +0.0 pp (+0.0 to +0.0) | 0.148 vs 0.150 (0.991) | 0.683 vs 0.661 (1.033) | 136.6 |
| Top-2 filtered tree vs full mirror tree | 22/48 (45.8%) | −4.2 pp (−10.4 to +0.0) | 0.171 vs 0.155 (1.105) | 0.285 vs 0.257 (1.109) | 122.1 |
| 95%-mass filter vs plain flat, depth 12 | 24/48 (50.0%) | +0.0 pp (+0.0 to +0.0) | 0.168 vs 0.166 (1.013) | 0.720 vs 0.715 (1.006) | 120.5 |
| 95%-mass filter vs plain flat, depth 24 | 24/48 (50.0%) | +0.0 pp (+0.0 to +0.0) | 0.209 vs 0.207 (1.009) | 0.905 vs 0.896 (1.010) | 86.8 |

### 2. Common-opponent check against the raw policy

**Against the raw policy on the same 12 deals, the full tree's head-to-head edge disappeared and the ordering reversed within the noise floor.** The incumbent gained **+6.2 percentage points** over raw (27/48, 56.2%; 95% interval +0.0 to +12.5), plain depth-12 flat gained **+4.2 points** (26/48, 54.2%; −4.2 to +12.5), and the full tree gained **+2.1 points** (25/48, 52.1%; −4.2 to +8.3). Using shared deal resamples, the full tree trailed the incumbent against raw by **−4.2 percentage points (95% interval −12.5 to +4.2)** and plain flat by **−2.1 points (−8.3 to +4.2)**; plain flat trailed the incumbent by **−2.1 points (−6.2 to +0.0)**.

All three search arms spent roughly **20× raw policy-only compute** in mean decision time (0.139–0.198 s vs 0.007–0.010 s), because raw evaluates one forward pass per decision. However, the tree kept its p95 tail to **13.9× raw** (0.249 s) while flat search spiked to **35× raw** (0.563–0.767 s).

| Search arm versus raw policy (12 fresh deals, 48 games each) | Score | Effect vs raw (95% CI) | Mean s/decision (vs raw) | p95 s/decision (vs raw) | Verified games/hr |
| --- | ---: | ---: | ---: | ---: | ---: |
| Incumbent flat search | 27/48 (56.2%) | +6.2 pp (+0.0 to +12.5) | 0.150 vs 0.008 (19.8×) | 0.563 vs 0.016 (34.9×) | 245.7 |
| Plain open-root flat, depth 12 | 26/48 (54.2%) | +4.2 pp (−4.2 to +12.5) | 0.198 vs 0.010 (19.7×) | 0.767 vs 0.022 (35.5×) | 181.7 |
| Full mirror tree | 25/48 (52.1%) | +2.1 pp (−4.2 to +8.3) | 0.139 vs 0.007 (19.6×) | 0.249 vs 0.018 (13.9×) | 271.7 |

### 3. Why root-floor decoupling and flat interior filtering had no effect

**Under α = 0.02 and β = 1, flat root and interior tweaks rarely changed a single move, and open-root search almost never picked a sub-1% offer.** Replay inspection shows that in swapped seat-pair legs on the same deck matchup, **18 of 24** pairs in plain depth-12 flat versus incumbent, **22 of 24** in 95%-mass versus plain flat at depth 12, and **19 of 24** in 95%-mass versus plain flat at depth 24 played the **exact same action sequence** from start to finish. Across pairings, the full tree versus plain flat and the full tree versus incumbent played **40 of 48 identical games** and produced the exact same per-deal scores.

Blind-spot opportunities (≥3 legal offers, max prior < 98%, min prior < 1%) arose on **13.5–13.9%** of confirmation decisions and in all **48 of 48** legs for every arm. Yet open-root flat arms chose a sub-1% offer on **0 of 574** opportunities against the incumbent, **0 of 620** against raw, and **1 of 651 (0.15%)** at depth 24. The full tree chose a sub-1% offer on **0 of 548–599** opportunities in three pairings and **2 of 587 (0.34%)** against the filtered tree. Play/draw asymmetry (the second seat won 14–15 of 24 games in the flat duels) cancelled exactly across crossed legs.

### 4. Interior top-2 tree pruning: deeper lookahead, higher per-Command cost, weaker play

**Top-2 interior tree pruning increased mean deepest ply by +3.14 plies (7.36 vs 4.22; deal-mean difference +3.12 plies, 95% interval +2.80 to +3.44) and mean leaf ply by +3.05 plies (6.82 vs 3.77), yet lost 22/48 (−4.2 points, 95% interval −10.4 to +0.0) while running 10.5% slower.** Because its mean-time ratio (1.105) missed the 0.90–1.10 band by 0.005, the preregistered matched-time depth test is formally unresolved. Mechanistically, however, the result is clear: even though the filtered tree executed *fewer* native Commands per decision (105.5 vs 113.1), pruning interior branching spread those Commands across nearly twice as many sequential ply levels (15.5 vs 27.6 Commands per ply). Each level launches a `VectorEnv` batch and neural forward pass, raising cost per Command from **1.37 ms to 1.62 ms** (+18%). Trimming its budget by ~10% to hit matched time would reduce depth and Commands further on an arm whose upper 95% score bound (50.0%) already rules out the 55% threshold.

| Tree arm in direct duel (48 games) | Deepest ply mean | Deepest ply p5 / p25 / med / p75 / p95 / max | Mean leaf ply | Commands / decision | Commands / ply | ms / Command |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full mirror tree (114 budget) | 4.22 | 3 / 4 / 4 / 5 / 5 / 6 | 3.77 | 113.1 | 27.6 | 1.37 |
| Top-2 filtered tree (107 budget) | 7.36 | 5 / 6 / 7 / 8 / 12 / 22 | 6.82 | 105.5 | 15.5 | 1.62 |

### 5. Host contention and skip-rate split in confirmation latency

**Five of the twelve confirmation blocks ran under heavy host contention on the shared M1 mini, which favored the tree's mean-time ratio; on the seven quiet blocks, the no-skip full tree took 1.13–1.21× the mean time of flat search while keeping its p95 at 0.54–0.64×.** When the host was contended (skipped flat decisions jumped from 3.3 ms to 8.9–17.5 ms), multi-threaded flat rollouts (~377–409 Commands per searched move) slowed down ~2.7–3.2× while the tree (~113 Commands per move) slowed ~2.1×. On the seven quiet blocks, the incumbent skipped **62.5%** of decisions against the full tree (reaching 72.1% on deal 40926) whereas the tree searched 100% of nonforced moves (0% skip). Measured strictly on searched moves in the quiet incumbent duel, one full-tree search took **0.085–0.100 s** versus **0.179–0.206 s** for one incumbent flat search (ratio **0.43–0.49×**).

| Confirmation duel subset | Blocks | Full tree mean | Flat opponent mean | Mean ratio | p95 ratio | Flat skip rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full tree vs incumbent — quiet blocks | 7 | 0.092 s | 0.076 s | 1.211 | 0.539 | 62.5% |
| Full tree vs incumbent — contended blocks | 5 | 0.195 s | 0.244 s | 0.797 | 0.378 | 53.9% |
| Full tree vs plain flat, depth 12 — quiet blocks | 7 | 0.098 s | 0.086 s | 1.134 | 0.639 | 64.1% |
| Full tree vs plain flat, depth 12 — contended blocks | 5 | 0.189 s | 0.223 s | 0.845 | 0.375 | 59.1% |

### 6. Width-384 initial throughput check (why replication stopped)

**At width 384 in bf16 on deals 12–15 (28 blocks, 112 verified games), the full mirror tree was 23% faster than the incumbent at initial allocations (0.699 s vs 0.907 s per decision; p95 0.956 s vs 2.292 s, ratio 0.417), but overall M1 mini throughput was only 37.4 verified games/hour—too slow to run confirmation.** Confirming 432 games inside the four-hour Etude job ceiling requires 108 games/hour. Using the incumbent-versus-raw means (0.907 s for incumbent, 0.0135 s for raw) with width-64 confirmation decision counts (65,003 search and 11,713 raw decisions) projects **16.4 hours** of decision time alone (assuming similar game lengths and matched calibration). Replication therefore stopped after initial timing, leaving width-384 playing strength unmeasured on fresh deals.

| Width-384 initial timing arm vs raw (4 deals, 16 games each; timing only) | Mean s/decision | Ratio to incumbent | Median s | p95 s | Verified games/hr | Skip rate | 4-deal score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full mirror tree (128 Commands) | 0.699 | 0.770 | 0.753 | 0.956 | 60.4 | 0.0% | 9/16 (56.2%) |
| Top-2 filtered tree (128 Commands) | 0.742 | 0.818 | 0.775 | 0.977 | 49.8 | 0.0% | 8/16 (50.0%) |
| Plain open-root flat, depth 12 (32 rollouts) | 0.810 | 0.893 | 0.026 | 2.288 | 50.8 | 52.0% | 8/16 (50.0%) |
| 95%-mass flat, depth 12 (32 rollouts) | 0.901 | 0.993 | 0.029 | 2.444 | 45.7 | 52.0% | 8/16 (50.0%) |
| Incumbent flat search (32 rollouts) | 0.907 | 1.000 | 1.098 | 2.292 | 46.7 | 47.0% | 8/16 (50.0%) |
| Plain open-root flat, depth 24 (32 rollouts) | 1.742 | 1.920 | 0.028 | 4.836 | 23.0 | 52.5% | 8/16 (50.0%) |
| 95%-mass flat, depth 24 (32 rollouts) | 1.759 | 1.939 | 0.030 | 4.819 | 23.0 | 51.5% | 8/16 (50.0%) |

Raw policy-only compute across all seven width-384 pairings averaged **0.015 s/decision** (median 0.014 s, p95 0.026 s), so search-assisted compute ran **47–120×** raw on the M1 mini.

## What they support

- **Supported — multi-ply full mirror tree beats flat rollouts directly at width 64 with much tighter tail latency.** Searching two worlds to ~4 plies with full sibling backup beat both the incumbent and plain open-root depth-12 flat search by +8.3 pp (+2.1 to +14.6 pp) while cutting p95 latency by 36–59% (0.41–0.42× overall, 0.54–0.64× when uncontended).
- **Supported — hard top-2 interior tree pruning hurts both strength and speed.** Pruning interior nodes to top-2 (or top-1 at ≥98% prior) added +3.14 plies of depth, but dropped score to 45.8% (upper 95% bound 50.0%, ruling out 55%) and raised latency by 10.5% due to narrower per-ply batches.
- **Supported — decoupled 98%-skip/open-root flat search and 95%-mass flat interior filtering add no measurable value under α = 0.02, β = 1.** All three flat-versus-flat duels split 24/48 on every deal, 75–92% of swapped game pairs followed identical trajectories, and sub-1% root offers were selected on ≤0.15% of blind-spot opportunities.
- **Not settled — common-opponent gain, uncontended mean-time parity without skipping, and multi-seed / width-384 generalization.** Against raw, the full tree trailed the incumbent by −4.2 pp (−12.5 to +4.2 pp), entirely inside the 12-deal noise floor (~±6–8 pp). Quiet-host mean time for the no-skip full tree was 1.21× the incumbent's because the tree searched every nonforced move while the incumbent skipped 62.5%. Confirmation covered one width-64 training seed only; width-384 strength was not measured.

## Recommendation

1. **Reject all tested filtering variants — do not ship decoupled 98%-skip/open-root flat search, 95%-mass flat interior filtering, or top-2 interior tree pruning.** Retain the incumbent flat search over the flat variants, and retain the full mirror tree over top-2 interior tree pruning. Keep exploratory filtering parameters off the published API.
2. **Keep the incumbent flat search as Academy's deployed default for now, and advance the unfiltered full magnetic-mirror tree as the leading candidate for one focused GPU confirmation.** Even though the full tree passed the preregistered width-64 direct-duel gates, swapping Academy's default immediately is premature on one width-64 seed when the tree did not beat the incumbent against raw (−4.2 pp, unresolved), averaged 1.21× incumbent mean time on quiet blocks due to having no skip gate, and has no fresh-deal strength measurement at width 384.
3. **What would change this recommendation:**
   - **Promote the full mirror tree to Academy's default** if an uncontended GPU confirmation across multiple training seeds and the width-384 champion over a larger fresh deal set (24–32 deals) confirms gains against **both** the incumbent and the raw policy (whole-deal 95% intervals above parity) at ≤1.0× uncontended mean time and ≤1.0× p95 latency. Include a **confidence-skipped full mirror tree** arm (e.g., 98% max-prior skip): skipping easy roots should cut the tree's quiet mean time roughly in half while preserving its flat p95 tail.
   - **Reopen interior or root filtering** only if future work relaxes mirror regularization (`beta < 1`) so value backups materially move the sampled policy, or if a softer interior filter (e.g., probability floor or high-mass prefix) avoids pruning defensive replies without multiplying small per-ply kernel launches.

## Caveats

- **Host contention on the owned M1 mini (strongest measurement confound).** Five of twelve confirmation blocks ran under heavy background load, slowing multi-threaded flat rollouts more than the tree (contended ratio 0.797–0.845 vs quiet ratio 1.134–1.211). Both seats shared the same games and load within each block, so score outcomes were unaffected, but uncontended mean-time parity for the no-skip tree is not established.
- **Position shift and skip-rate interaction.** Changing the search changes the positions reached; flat arms skipped 37–77% of decisions depending on deal difficulty, whereas both trees searched 100% of nonforced moves. That asymmetry widens the per-deal mean-time ratio from 0.73× (low-skip deal) to 1.67× (high-skip deal) even when the host is quiet.
- **Single training seed at confirmation and unmeasured width-384 strength.** Width-64 confirmation reflects deal-sampling variance for one checkpoint (seed 40902, update 1,000), not independent training-seed replication. Width-384 (seed 65501) stopped after initial timing on throughput grounds.
- **12-deal noise floor and direct-duel versus raw-opponent divergence.** With 12 whole deals (48 games), one flipped leg is 2.1 pp and intervals span 12–17 pp. Why the full tree beat both flat arms by +8.3 pp directly yet scored +2.1 pp against raw (vs incumbent's +6.2 pp) cannot be separated from small-sample noise or opponent-specific interaction on 12 deals.
- **Strong mirror regularization (α = 0.02, β = 1).** Tight anchoring to the prior muted behavioral differences across flat arms and suppressed low-prior root selection even when the 1% floor was removed.
- **Single-world interior conditioning.** Tree backups allow interior nodes to condition on the sampled hidden hand within each of the two determinizations, while the root pools across worlds.
- **Engine trivial-decision skipping.** Because `managym.Env(..., skip_trivial=True)` resolves single-offer forced moves before `choose()`, recorded forced decision counts are 0 across all five runs.

## Appendix: run ledger, diagnostics, and receipts

### Etude runs and dated changes

The earlier December 4 attempt ended before submission at zero games and USD 0.00. The redesigned comparison above was specified before any scored run. Etude confirmed the shared USD 15 ceiling with USD 0.00 committed. The reusable batched tree landed on main at `b394e5e27` before this registration. [Software PR #750](https://github.com/loopflowstudio/manabot/pull/750)

| Stage | Source commit | Etude run | Tournament | Backend & hardware | Verified / scheduled blocks | Games | Decisions | Launcher cost |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Width-64 screen, deals 12–15 | `80b31aeb0363` | `search_filtering/evals-685ccbd71c3c` | `tla-search-filtering` | MLX float32, Apple M1 (mini-r2) | 60 / 60 | 240 | 37,555 | USD 0.00 |
| Width-64 calibration 1, deals 12–15 | `ccfb7788c43d` | `search_filtering/evals-749846a42650` | `tla-search-filtering-width64-calibration-1` | MLX float32, Apple M1 (mini-r2) | 28 / 28 | 112 | 17,991 | USD 0.00 |
| Width-64 calibration 2, deals 12–15 | `37d00cf7475f` | `search_filtering/evals-a779cc626637` | `tla-search-filtering-width64-calibration-2` | MLX float32, Apple M1 (mini-r2) | 28 / 28 | 112 | 17,972 | USD 0.00 |
| Width-64 confirmation, deals 16–27 | `839106001b76` | `search_filtering/evals-eff5bb33773f` | `tla-search-filtering-width64-confirmation-0` | MLX float32, Apple M1 (mini-r2) | 108 / 108 | 432 | 76,716 | USD 0.00 |
| Width-384 initial timings, deals 12–15 | `e709bdd22941` | `search_filtering/evals-4ab911358edc` | `tla-search-filtering-champion-initial-0` | MLX bf16, Apple M1 (mini-r2) | 28 / 28 | 112 | 18,981 | USD 0.00 |
| **Total** | — | — | — | — | **252 / 252** | **1,008** | **169,215** | **USD 0.00** |

All 252 blocks completed on first attempt (`retry=False`, `state=done`, `invalid=0`, `draws=0`), with finite timing, selected-prior, and leaf-depth readings across all 169,215 decisions. Total match play time was 2,295.6 s (screen), 958.7 s (calibration 1), 1,187.0 s (calibration 2), 10,732.0 s (confirmation), and 10,740.8 s (width-384 initial). No machine was rented.

- **2026-12-04** — Before calibration, assembling the screen and first timing pass in Etude raised `seating_conflict` for the same pairing on deal 12. Each subsequent checkpoint and pass now has its own tournament name. The deals, allocations and scorer are unchanged. [Study Task MTG-720](loopflow://manabot/task/MTG-720)
- **2026-12-04** — The full tree qualifies for the conditional width-384 comparison. Its initial timing panel uses the same seven arms against raw on deals 12–15, with 32 flat rollouts or 128 tree Commands. It retains the width-64 finalists and measures allocations anew in bf16 on the owned mini.

### Width-64 calibration passes (deals 12–15)

| Metric | Plain flat, depth 12 | Plain flat, depth 24 | 95%-mass, depth 12 | 95%-mass, depth 24 | Full mirror tree | Top-2 filtered tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pass 1 allocation (rollouts or Commands) | 34 | 18 | 34 | 18 | 114 | 107 |
| Pass 1 mean time / incumbent (incumbent 0.092 s) | 0.974 | 1.361 | 0.978 | 1.380 | 1.019 | 1.036 |
| Pass 2 allocation (frozen for confirmation) | 34 | 13 | 34 | 13 | 114 | 107 |
| Pass 2 mean time / incumbent (incumbent 0.117 s) | 1.151 | 1.189 | 0.847 | 1.327 | 0.820 | 1.268 |

### Full confirmation arm diagnostics (deals 16–27)

Forced decision count was `0` for every panel (`skip_trivial=True`). Every seat had at least one blind-spot opportunity in all `48/48` legs, so descriptive qualifying-leg score equals the overall pairing score for every row.

| Arm (opponent) | Decisions (searched / skipped) | Deal skip-rate range | Mean / med / p95 s | Branches / Commands | Deepest / mean leaf ply | Blind-spot opp. rate | Sub-1% chosen (rate) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full tree (incumbent) | 4,048 (4,048 / 0) | 0.0–0.0% | 0.139 / 0.112 / 0.257 | 5.6 / 113.0 | 4.23 / 3.78 | 13.5% (548) | 0 (0.00%) |
| Incumbent (full tree) | 4,261 (1,753 / 2,508) | 37.3–72.1% | 0.147 / 0.013 / 0.629 | 32.4 / 376.6 | 11.77 / 11.64 | 13.5% (575) | 0 (0.00%) |
| Full tree (plain flat, d12) | 4,091 (4,091 / 0) | 0.0–0.0% | 0.131 / 0.107 / 0.246 | 5.7 / 113.0 | 4.23 / 3.78 | 13.6% (555) | 0 (0.00%) |
| Plain flat, d12 (full tree) | 4,270 (1,613 / 2,657) | 42.4–74.2% | 0.138 / 0.012 / 0.581 | 35.2 / 407.8 | 11.74 / 11.59 | 13.3% (570) | 0 (0.00%) |
| Plain flat, d12 (incumbent) | 4,195 (1,596 / 2,599) | 43.6–74.1% | 0.148 / 0.015 / 0.683 | 35.2 / 409.0 | 11.80 / 11.62 | 13.7% (574) | 0 (0.00%) |
| Incumbent (plain flat, d12) | 4,210 (1,741 / 2,469) | 38.5–71.7% | 0.150 / 0.016 / 0.661 | 32.4 / 377.4 | 11.81 / 11.67 | 13.7% (578) | 0 (0.00%) |
| Top-2 tree (full tree) | 4,304 (4,304 / 0) | 0.0–0.0% | 0.171 / 0.175 / 0.285 | 5.7 / 105.5 | 7.36 / 6.82 | 14.7% (633) | 0 (0.00%) |
| Full tree (top-2 tree) | 4,326 (4,326 / 0) | 0.0–0.0% | 0.155 / 0.156 / 0.257 | 5.7 / 113.1 | 4.22 / 3.77 | 13.6% (587) | 2 (0.34%) |
| 95%-mass, d12 (plain, d12) | 4,259 (1,613 / 2,646) | 43.6–74.4% | 0.168 / 0.014 / 0.720 | 35.2 / 409.4 | 11.79 / 11.63 | 13.7% (584) | 0 (0.00%) |
| Plain, d12 (95%-mass, d12) | 4,275 (1,618 / 2,657) | 43.6–74.1% | 0.166 / 0.014 / 0.715 | 35.2 / 409.5 | 11.80 / 11.64 | 13.7% (585) | 0 (0.00%) |
| 95%-mass, d24 (plain, d24) | 4,763 (1,728 / 3,035) | 56.5–73.4% | 0.209 / 0.017 / 0.905 | 15.0 / 340.0 | 23.25 / 22.72 | 13.7% (651) | 1 (0.15%) |
| Plain, d24 (95%-mass, d24) | 4,742 (1,721 / 3,021) | 56.4–74.1% | 0.207 / 0.017 / 0.896 | 15.0 / 340.2 | 23.28 / 22.74 | 13.7% (651) | 1 (0.15%) |
| Incumbent (raw) | 4,421 (1,822 / 2,599) | 38.4–74.7% | 0.150 / 0.014 / 0.563 | 32.4 / 376.7 | 11.78 / 11.64 | 13.8% (611) | 0 (0.00%) |
| Plain flat, d12 (raw) | 4,530 (1,706 / 2,824) | 43.0–77.2% | 0.198 / 0.016 / 0.767 | 35.2 / 409.3 | 11.78 / 11.63 | 13.7% (620) | 0 (0.00%) |
| Full tree (raw) | 4,308 (4,308 / 0) | 0.0–0.0% | 0.139 / 0.110 / 0.249 | 5.7 / 113.1 | 4.21 / 3.75 | 13.9% (599) | 0 (0.00%) |

### Width-64 screen summary (deals 12–15, candidate selection only)

| Arm vs raw (16 games each) | Score | Mean / med / p95 ms | Verified games/hr | Skip rate (deal range) | Branches / Commands | Deepest / mean leaf ply | Sub-1% chosen / opp. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full mirror tree (`mirror-full`) | 10/16 (62.5%) | 103.9 / 102.7 / 134.0 | 389.3 | 0.0% (0.0–0.0%) | 6.3 / 127.4 | 4.12 / 3.67 | 0 / 247 |
| 98% skip, 1% root floor (`confidence-pruned`) | 8/16 (50.0%) | 84.6 / 4.0 / 217.8 | 514.7 | 58.8% (52.0–66.7%) | 32.5 / 382.6 | 11.84 / 11.76 | 0 / 245 |
| Plain flat, depth 12 (`flat-plain-12`) | 8/16 (50.0%) | 86.5 / 4.1 / 223.1 | 503.2 | 58.7% (52.0–66.5%) | 33.2 / 390.4 | 11.84 / 11.76 | 1 / 245 |
| 95%-mass flat, depth 12 (`flat-mass95-12`) | 8/16 (50.0%) | 86.9 / 3.9 / 221.5 | 502.5 | 58.7% (52.0–66.5%) | 33.2 / 390.4 | 11.84 / 11.76 | 1 / 245 |
| 1%-floor interior flat, depth 12 (`flat-floor-12`) | 8/16 (50.0%) | 87.0 / 4.0 / 222.1 | 501.5 | 58.7% (52.0–66.5%) | 33.2 / 390.4 | 11.84 / 11.76 | 1 / 245 |
| Incumbent (`incumbent`) | 8/16 (50.0%) | 92.4 / 4.3 / 218.9 | 472.9 | 55.0% (45.7–64.0%) | 32.5 / 381.9 | 11.84 / 11.75 | 0 / 245 |
| Floor gate, open root (`floor-gate-open`) | 8/16 (50.0%) | 93.4 / 4.3 / 221.4 | 468.4 | 55.0% (45.7–64.0%) | 33.1 / 389.3 | 11.84 / 11.75 | 1 / 245 |
| Top-2 filtered tree (`mirror-top2`) | 8/16 (50.0%) | 111.0 / 109.5 / 153.0 | 403.7 | 0.0% (0.0–0.0%) | 6.3 / 125.6 | 7.95 / 7.45 | 1 / 240 |
| Plain flat, depth 24 (`flat-plain-24`) | 8/16 (50.0%) | 165.0 / 4.2 / 433.8 | 271.0 | 58.6% (51.8–66.5%) | 33.2 / 750.7 | 23.38 / 22.61 | 1 / 247 |
| 95%-mass flat, depth 24 (`flat-mass95-24`) | 8/16 (50.0%) | 166.9 / 3.9 / 437.5 | 267.7 | 58.4% (50.7–66.5%) | 33.2 / 750.7 | 23.34 / 22.61 | 1 / 249 |
| 1%-floor interior flat, depth 24 (`flat-floor-24`) | 8/16 (50.0%) | 167.2 / 4.0 / 439.4 | 267.2 | 58.4% (50.7–66.5%) | 33.2 / 750.8 | 23.37 / 22.62 | 1 / 249 |
| Temperature 0.5 flat, depth 12 (`flat-sharp-12`) | 7/16 (43.8%) | 91.9 / 4.2 / 221.4 | 512.3 | 55.8% (52.0–60.4%) | 33.3 / 391.2 | 11.84 / 11.76 | 1 / 234 |
| Top-2 interior flat, depth 12 (`flat-top2-12`) | 7/16 (43.8%) | 93.6 / 4.1 / 223.2 | 496.1 | 55.6% (51.8–60.4%) | 33.2 / 390.9 | 11.84 / 11.76 | 1 / 238 |
| Temperature 0.5 flat, depth 24 (`flat-sharp-24`) | 7/16 (43.8%) | 176.8 / 4.4 / 436.5 | 270.3 | 55.4% (50.7–60.4%) | 33.2 / 751.7 | 23.19 / 22.60 | 1 / 245 |
| Top-2 interior flat, depth 24 (`flat-top2-24`) | 7/16 (43.8%) | 179.3 / 4.1 / 438.5 | 262.4 | 55.4% (51.8–60.4%) | 33.2 / 753.7 | 23.40 / 22.69 | 2 / 245 |

### Identities, artifacts, and Etude declaration

- **Width-64 checkpoint:** `tla_trophies_floor/tau-x2@40902/out/policies/00001000-raw.safetensors` (`sha256: e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd`, 5,671,666 bytes)
- **Width-384 checkpoint:** `tla_fdn_champion/w384l8@65501/out/policies/00000800-raw.safetensors` (`sha256: 07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b`, 106,746,778 bytes)
- **Held-out pool corpus:** `experiments/data/mtg409/pools-v2/corpus.json` (`sha256: fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`, 17,321,701 bytes)
- **Result archives:** Fetch with `uv run --extra artifacts python -m manabot.data fetch experiments/data/search_filtering` (manifest entries in `experiments/data.manifest.json`). Each ZIP holds the Etude schedule, players, seats, match records, game scores, decision logs, blob index, and verified native replays; each JSON summarizes every matchup.
  - `screen.json` (`ed206a9fb955…`, 39,578 B) & `screen.zip` (`d41e58c65150…`, 12,899,685 B)
  - `calibration-1.json` (`17f18e1f48c8…`, 18,440 B) & `calibration-1.zip` (`22194c3144b3…`, 6,100,228 B)
  - `calibration-2.json` (`b58d5307ce9a…`, 18,434 B) & `calibration-2.zip` (`070cda8edc9b…`, 6,097,789 B)
  - `confirmation.json` (`e5232013a665…`, 32,669 B) & `confirmation.zip` (`a67ddc198eaa…`, 24,256,190 B)
  - `champion-initial.json` (`c7f702d6b766…`, 18,351 B) & `champion-initial.zip` (`96bd062dd3cd…`, 6,182,955 B)
- **Etude declaration:** The default declaration screens width 64. For calibration and confirmation set `MANABOT_FILTER_BUDGETS` to a JSON object with `flat` (the winning full-root flat arm), `tree` (`mirror-full` or `mirror-top2`), `interior` (the selected flat filter), and `budgets` mapping every distinct comparison arm except raw and incumbent to its integer allocation. Flat keys are `flat-{plain,floor,top2,mass95,sharp}-{12,24}`. Set `MANABOT_FILTER_CALIBRATE` to `1` or `2` for the respective timing pass and unset it for fresh-deal confirmation. Each pass has its own match keys, including when a budget stays fixed. For conditional replication use `MANABOT_FILTER_CHECKPOINT=champion`; its initial against-raw timings set `MANABOT_FILTER_CALIBRATE=initial` with the selected arms at their original allocations. [Etude experiment](../search_filtering.py)
