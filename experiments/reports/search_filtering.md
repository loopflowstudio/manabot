# Root and interior filtering in magnetic-mirror search

On held-out open-deck TLA, does a multi-ply magnetic-mirror tree win more games than the best flat mirror rollout and the incumbent flat search at the same mean wall seconds per live decision? The incumbent uses a 1% root floor, a 32-rollout target and depth 12. The strongest confound is that changing the search changes the positions reached. A policy that skips easy roots can have the same mean latency while making hard decisions much slower. Compare replay-verified four-game deals with decks and seats crossed, time the entire choice including skips, and report the p95 alongside the mean. The total Etude cap for screening, calibration, confirmation, retries and any replication is **USD 15**.

**Prediction (finding, committed before play, 2026-12-04).** At matched time, the filtered tree will reach at least one more ply on average than the full tree, measured by the deepest Command per searched decision. I predict the selected tree will score at least 55% in **each** direct duel against the flat finalist and the incumbent. A shallower depth gain or either score below 55% misses the respective prediction. Prefer the tree only if both duels score at least 55%, each whole-deal 95% interval lies above parity, and its p95 decision time is at most 1.25 times its opponent's in each duel. Use the same score and latency criteria for the flat finalist against the incumbent. If a candidate's upper interval rules out 55% or its p95 exceeds the limit, retain its comparator. Otherwise the decision stays open. An observed mean-time ratio outside 0.90–1.10 disqualifies that duel from a matched-time claim.

The earlier MTG-183 mirror search scored 13.2 percentage points above PUCT on 478 shared deals against a common opponent, with a 95% interval of +9.1 to +17.3 points and lower latency. All search arms here use magnetic-mirror updates. [Earlier report](search-mirror.md)

## What plays

Both seats use the same frozen width-64 policy from training seed 40902 at update 1,000, in float32. Raw samples the checkpoint's policy. Search draws physical worlds consistent with the root viewer and uses acting-view policy and signed outcome estimates. All mirror updates use alpha 0.02, beta 1 and a uniform reference. No model is trained. The deal intervals apply to this checkpoint. The optional width-384 check uses seed 65501 at update 800 in bf16, a separate training recipe with one seed.

| Family | Root decision | Interior | Initial allocation |
| --- | --- | --- | --- |
| Flat root controls | Cross the incumbent gate (at most one offer reaches 1%) and the 98% maximum-prior gate with a 1% or zero root floor | Sample the prior | 32 rollout target, depth 12 |
| Flat rollout filters | 98% skip, every legal offer on searched roots | Unchanged, 1% floor, top two, smallest prefix with 95% mass, or temperature 0.5 | 32 rollout target at depths 12 and 24 |
| Full mirror tree | Search every nonforced decision and every root offer | Expand every legal offer at an expanded node | Two worlds, 128 native Commands, depth limit 24 |
| Filtered mirror tree | Same as full tree | Expand the highest-prior offer if its mass reaches 98%, otherwise the top two | Same as full tree |

Flat arms round the allocation up to whole worlds shared across offers. The trees advance a native vector frontier one Command at a time and infer live rows together. The Command budget always covers every root offer in both worlds, even if this exceeds the requested allocation. Subsequent levels expand complete retained sibling groups that fit, in seeded random node order. Each cutoff takes the critic's value for the acting player and each terminal takes the native winner. Each interior chooser updates its retained prior against child values signed for that chooser and backs up the resulting expected outcome. The root averages each offer's value across worlds, updates once and samples. Internal policies can thus condition on lines within one determinization, a limitation shared by both tree arms.

## Deals and comparisons

1. **Screen.** On held-out deal indices 12–15, play the 15 distinct search arms against raw, for 60 blocks or 240 games. Rank the ten full-root flat arms, the two trees, and the eight filtered flat arms separately by game score against raw. Break ties by lower mean seconds per decision, then arm name. The third ranking selects one flat filter to test at both horizons. Four deals select candidates only.
2. **Calibrate.** Keep the incumbent at 32. For each distinct contender or diagnostic arm, multiply its budget by incumbent mean time divided by its own mean time, round to the nearest integer (half up, minimum one), then retime against raw on deals 12–15. If any mean ratio falls outside 0.90–1.10, repeat once with revised budgets for the unmatched arms. Ignore calibration outcomes. Keep one worker and the same hardware, backend and precision across stages for a checkpoint. Mark comparisons that still miss the clock.
3. **Confirm.** Freeze the finalists and allocations. On fresh deals 16–27, play nine pairings per deal (108 blocks, 432 games). The incumbent, best flat, and best tree each play raw. Play tree versus best flat, tree versus incumbent, best flat versus incumbent, filtered versus full tree, and the selected versus plain flat interior at both depths. Report actual mean ratios in the duels. If a width-64 candidate passes the adoption criteria and the remaining cap and measured throughput suffice, recalibrate on the width-384 checkpoint and repeat with the same selected arms. Its calibration starts from that checkpoint's own initial allocation timings.

Each block plays all four legs with shared shuffles and pairs policy draws by deal seed, native seat and decision count. Wins count 1, draws ½, losses 0. Admit a block only when all four records replay to the native terminal winner. Report scheduled and missing blocks and reasons. Selection and adoption require their complete panels. Use 2,000 whole-deal bootstrap resamples (seed 720) for 95% percentile intervals on scores and paired differences; share each resample across arms. Use fresh direct duels for adoption. With 12 independent deals even a five-point difference may remain unresolved.

For each arm report mean, median and p95 wall seconds per decision, verified games per hour, forced and skipped decisions separately, per-deal skip rates, and root branches and simulated Commands per searched decision. For each tree report the distribution of deepest ply and the mean leaf ply, so one unusually deep branch is visible. Predefine a blind-spot opportunity as a live root with at least three legal offers, maximum prior below 98% and a positive prior below 1%. Report opportunity frequency, how often the arm selects a sub-1% offer there, and game score among legs containing such an opportunity for that seat. Count each qualifying leg once. Conditioning on positions reached makes this last score descriptive.

## Run record

The earlier December 4 attempt ended before submission at zero games and USD 0.00. The redesigned comparison above was specified before any scored run. Etude confirmed the shared USD 15 ceiling with USD 0.00 committed. The reusable batched tree landed on main at `b394e5e27` before this registration. [Software PR #750](https://github.com/loopflowstudio/manabot/pull/750)

| Stage | Source commit | Etude run | Machine | Launcher cost |
| --- | --- | --- | --- | ---: |
| Width-64 screen, deals 12–15 | `80b31aeb0363` | `search_filtering/evals-685ccbd71c3c` | mini-r2 (owned) | USD 0.00 |
| Width-64 calibration 1, deals 12–15 | `ccfb7788c43d` | `search_filtering/evals-749846a42650` | mini-r2 (owned) | USD 0.00 |
| Width-64 calibration 2, deals 12–15 | `37d00cf7475f` | `search_filtering/evals-a779cc626637` | mini-r2 (owned) | USD 0.00 |
| Width-64 confirmation, deals 16–27 | `839106001b76` | `search_filtering/evals-eff5bb33773f` | mini-r2 (owned) | USD 0.00 |
| Width-384 initial timings, deals 12–15 | `e709bdd22941` | `search_filtering/evals-4ab911358edc` | mini-r2 (owned) | USD 0.00 |

2026-12-04 — Before calibration, assembling the screen and first timing pass in Etude raised `seating_conflict` for the same pairing on deal 12. Each subsequent checkpoint and pass now has its own tournament name. The deals, allocations and scorer are unchanged. [Study Task MTG-720](loopflow://manabot/task/MTG-720)

The screen delivered all 60 blocks (240 games) on Apple M1, MLX float32. Against raw, the full tree scored 10/16 and the filtered tree 8/16. Six full-root flat arms tied at 8/16. Plain depth 12 was fastest (86.52 ms/decision), while the 95%-mass prefix at depth 12 was the fastest tied filtered arm (86.89 ms). The incumbent averaged 92.44 ms. These four deals select candidates only.

| Width-64 calibration | Plain depth 12 | Plain depth 24 | Mass 95% depth 12 | Mass 95% depth 24 | Full tree | Filtered tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Allocated rollouts (flat) or Commands (tree) | 34 | 18 | 34 | 18 | 114 | 107 |
| Pass 1 mean time / incumbent | 0.974 | 1.361 | 0.978 | 1.380 | 1.019 | 1.036 |
| Pass 2 allocation | 34 | 13 | 34 | 13 | 114 | 107 |
| Pass 2 mean time / incumbent | 1.151 | 1.189 | 0.847 | 1.327 | 0.820 | 1.269 |

All 28 blocks replayed in each timing pass (112 games each). Only the two depth-24 flat arms missed the registered timing band in pass 1. Pass 2 reduced both rollout targets to 13. On remeasurement, all six contenders missed the timing band against raw relative to the incumbent against raw. Confirmation uses the pass 2 allocations above, with the incumbent fixed at 32 rollouts. Eligibility for a matched-time finding depends on the mean times measured in each direct duel.

Fetch the run data with `uv run --extra artifacts python -m manabot.data fetch experiments/data/search_filtering`. Each ZIP contains the Etude schedule, recorded players, seats, match outcomes, game scores, decision measurements, blob index and native replays. The accompanying JSON summarizes each matchup, including per-deal skip rates, depth distributions and low-prior opportunities.

### Width-64 confirmation

The full tree beat each flat opponent on the 12 fresh deals, meeting the registered strength and latency criteria in both duels. All 108 blocks replayed (432 games), with zero invalid timing or probability readings across 76,716 decisions. Each row below covers 48 games. The interval resamples the 12 whole deals.

| Candidate versus opponent | Score | Whole-deal 95% interval | Mean time ratio | p95 time ratio |
| --- | ---: | ---: | ---: | ---: |
| Full tree versus plain flat, depth 12 | 28/48 (58.3%) | 52.1–64.6% | 0.951 | 0.423 |
| Full tree versus incumbent | 28/48 (58.3%) | 52.1–64.6% | 0.942 | 0.409 |
| Plain flat, depth 12 versus incumbent | 24/48 (50.0%) | 50.0–50.0% | 0.991 | 1.033 |
| Filtered tree versus full tree | 22/48 (45.8%) | 39.6–50.0% | 1.105 | 1.109 |

Filtering reached a mean deepest ply of 7.36 versus 4.22 for the full tree. Mean leaf ply was 6.82 versus 3.77. The filtered tree took 10.47% longer per decision in this duel, just outside the registered band, so the matched-time depth prediction remains unresolved. For the plain flat arm versus the incumbent, every deal split two games each. The zero-width empirical bootstrap interval describes those 12 identical deal scores.

The 95%-mass flat filter split every deal against the plain rollout at each horizon (24/48 at depth 12 and 24/48 at depth 24). Mean time ratios were 1.013 and 1.009, respectively. Against raw, the incumbent scored 27/48, the plain flat finalist 26/48 and the full tree 25/48. Those common-opponent games ranked the arms differently from the direct duels.

2026-12-04 — The full tree qualifies for the conditional width-384 comparison. Its initial timing panel uses the same seven arms against raw on deals 12–15, with 32 flat rollouts or 128 tree Commands. It retains the width-64 finalists and measures allocations anew in bf16 on the owned mini.

### Width-384 throughput

The wider checkpoint completed all 28 initial timing blocks (112 verified games) in 10,782 seconds of Etude match play, or 37.4 games/hour against raw. Confirmation would require 108 games/hour to play 432 games inside its declared four-hour job. In the incumbent-versus-raw games, the incumbent averaged 907.4 ms per decision and raw averaged 13.5 ms. At those means, the 65,003 search decisions and 11,713 raw decisions seen in width-64 confirmation would take **16.4 hours** in decision time alone. This projection assumes comparable decision counts and successful matching to the wider incumbent. Wider policies can reach different positions. The optional replication stopped after initial timing on throughput grounds. Playing strength at width 384 remains unmeasured on the fresh deals.

Etude completed all five submitted runs on the owned mini on their first attempts. Across the two checkpoints, all 252 scheduled blocks replayed (1,008 games), with zero failed or missing blocks and finite timing, selected-prior and leaf-depth readings for all 169,215 decisions. No machine was rented.

## Etude declaration

The default declaration screens width 64. For calibration and confirmation set `MANABOT_FILTER_BUDGETS` to a JSON object with `flat` (the winning full-root flat arm), `tree` (`mirror-full` or `mirror-top2`), `interior` (the selected flat filter), and `budgets` mapping every distinct comparison arm except raw and incumbent to its integer allocation. Flat keys are `flat-{plain,floor,top2,mass95,sharp}-{12,24}`. Set `MANABOT_FILTER_CALIBRATE` to 1 or 2 for the respective timing pass and unset it for fresh-deal confirmation. Each pass has its own match keys, including when a budget stays fixed. For conditional replication use `MANABOT_FILTER_CHECKPOINT=champion`. Its initial against-raw timings set `MANABOT_FILTER_CALIBRATE=initial` with the selected arms at their original allocations. [Etude experiment](../search_filtering.py)
