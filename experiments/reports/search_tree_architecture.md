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

## Results

No calibration or confirmation games have run yet, so all four registered duels remain unmeasured. Zero of 4 calibration deals and zero of 128 confirmation blocks (0 of 512 games) have been played, with USD 0.00 of the USD 15.00 Etude ceiling committed. Calibration is blocked on three upstream prerequisites: MTG-720's interior-filter and flat-incumbent confirmation is still running on `mini-r2` (31 of 108 matches delivered, roughly 22 matches/hour and 3.5 hours remaining), and both compact batched-search PRs (MTG-677 and MTG-693) remain open.

| Comparison | Completed blocks | Paired score (98.75% CI) | Mean seconds / decision | Status |
| --- | --- | --- | --- | --- |
| Hybrid tree + 8-step rollout vs. critic-only tree | 0 / 32 (0 / 128 games) | Not yet measured | Not yet timed | Blocked on upstream |
| Hybrid tree + 8-step rollout vs. flat rollouts | 0 / 32 (0 / 128 games) | Not yet measured | Not yet timed | Blocked on upstream |
| Belief-pooled hero nodes vs. per-world critic tree | 0 / 32 (0 / 128 games) | Not yet measured | Not yet timed | Blocked on upstream |
| Adaptive entropy budget vs. fixed per-world critic tree | 0 / 32 (0 / 128 games) | Not yet measured | Not yet timed | Blocked on upstream |

Calibration on held-out TLA deals 28–31 (`w64` update 1,000, seed 40902, float32) also stands at 0 of 4 deals; world counts for the four tree arms remain at their uncalibrated placeholder of 4 worlds until the flat incumbent is frozen.

## What the results support

These runs support no empirical claim yet about playing strength, decision latency, belief pooling, or entropy-adaptive world budgets. Because zero games have been played, no rows were added to the [experiment ledger](../ledger.tsv) (unrun protocols carry no verdicts).

Two reusable software pieces are in place ahead of scoring:

- **Batched mirror-tree search on `main` (`712cb51d8b`):** level-wise `mirror_tree` with reach-weighted belief-pooled hero backups and batched cutoff leaf evaluation landed in [PR #754](https://github.com/loopflowstudio/manabot/pull/754) and passes scalar-equivalence and pooling unit checks ([`tests/sim/test_mirror_tree.py`](../../tests/sim/test_mirror_tree.py)).
- **Paired calibration and duel harness:** [`experiments/search_tree_architecture.py`](../search_tree_architecture.py) is registered for Etude discovery, keeps replay uploads outside timed decision windows (`788f94c9d8`), and honors the remaining cumulative dollar ceiling (`99cc157799`).

## Recommendation

**Hold launch and leave all search defaults unchanged.** No architecture lever has been measured yet, so no default or ledger change is warranted.

What changes this recommendation: once MTG-720 finishes ([PR #745](https://github.com/loopflowstudio/manabot/pull/745)) and freezes the interior filter (`plain` or `top2`) and standing flat incumbent, and both compact inference PRs ([PR #723](https://github.com/loopflowstudio/manabot/pull/723), [PR #736](https://github.com/loopflowstudio/manabot/pull/736)) merge to `main`:

1. Sync this branch with `main` (`lf sync main`) so the harness imports the merged rollout and evaluator APIs.
2. Record the frozen MTG-720 filter, flat incumbent, and source revision as a dated line in the appendix and populate `MANABOT_TREE_SETTINGS`.
3. Run free `mini-r2` calibration passes (`initial`, then up to `retime1` and `retime2`) on deals 28–31 to match each tree arm's mean seconds per live decision to the flat incumbent.
4. Select one confirmation device within the USD 15.00 cap, recalibrate on that device if moving off `mini-r2`, and complete the 128-block confirmation on deals 32–63 before updating this report and the ledger.

## Caveats

- **Zero scored games:** all four duels are 0 / 32 blocks (0 / 128 games); missing blocks stay in the denominator and no comparison is resolved.
- **Pending runtime APIs on `main`:** `experiments/search_tree_architecture.py` imports `experiments.search_sweep` checkpoint pins and `managym.search` batched rollout helpers (`rollout_values`, `Root.from_physical_worlds`) from PR #723, and calls `load_evaluator(..., bucketed_shapes=True, live_tokens=True)` from PR #736; live games cannot run until both PRs land.
- **Position-distribution confound:** each search arm reaches a different mix of easy and expensive decisions, so common-root calibration alone does not guarantee matched game clocks; confirmation must verify mean seconds per decision, total decision seconds per game, and p95 latency on replay-verified games.
- **Checkpoint and hardware scope:** when run, the study evaluates open-deck TLA on one frozen training seed per checkpoint (`w64` seed 40902 update 1,000, plus optional `w384` seed 65501 update 800 for qualifying finalists). Deal intervals quantify evaluation noise only, not training-seed variance; search-assisted compute remains separate from policy-only compute; and `mini-r2` timings cannot establish CUDA efficiency.

## Appendix: Run record

Registered before scoring. MTG-677 and MTG-693 supply the compact batched inference path, and MTG-720 supplies the confirmed filter. Sync main after both infrastructure changes land and record the upstream filter decision before calibration.

The Etude declaration takes the confirmed settings in `MANABOT_TREE_SETTINGS` as a JSON object. Set `tree_filter` to `plain` or `top2` and record the flat incumbent's `flat_filter`, `flat_gate`, `flat_floor`, `flat_rollouts` and `flat_depth`. The integer fields `critic`, `hybrid`, `pooled` and `adaptive` set world counts and default to four. For each retiming pass multiply each tree width by the flat mean divided by its own mean, round half up and apply the arm's minimum. The flat control keeps its allocation. Use `MANABOT_TREE_PHASE` values `initial`, `retime1`, `retime2` and `confirm` so repeated measurements have separate match identities. `MANABOT_TREE_MACHINE` labels the selected Etude placement and defaults to `mini-r2`. For champion replication set `MANABOT_TREE_CHECKPOINT=w384` and list the qualifying candidate names in `MANABOT_TREE_FINALISTS`, comma-separated. Submit against the remaining cumulative allowance on each launch. [Etude experiment](../search_tree_architecture.py)

| Item | Commit / source | Run ID / PR | State | Cost |
| --- | --- | --- | --- | --- |
| Registration & harness (`search_tree_architecture`) | `35f1f5de68` (reg.), `712cb51d8b` (main), `6d4f809d51` (synced `main` `5660c4d58a`) | None launched | Ready for calibration; 0 / 4 calibration deals; 0 / 128 confirmation blocks | $0.00 / $15.00 cap |
| Upstream filter confirmation (MTG-720) | `ac57a0f622` | `search_filtering/evals-eff5bb33773f` · [PR #745](https://github.com/loopflowstudio/manabot/pull/745) | Completed (1,008 games); confirmed `tree_filter="plain"` (beat top-2 26/48, beat flat 28/48 = 58.3%) and standing flat incumbent (`plain`, `floor`, 0.01, 32 rollouts, depth 12, alpha 0.02, beta 1.0) | $0.00 |
| Upstream batched rollouts (MTG-677) | Merged on `main` | [PR #723](https://github.com/loopflowstudio/manabot/pull/723) | Merged; supplies `rollout_values`, `Root.from_physical_worlds`, and `experiments.search_sweep` | — |
| Upstream compact inference (MTG-693) | Merged on `main` | [PR #736](https://github.com/loopflowstudio/manabot/pull/736) | Merged; unified `load_evaluator` (`InferenceLayout.fastest`) and `PolicyEvaluator.prepare` | — |

2026-12-04, before scoring. The registration is commit `35f1f5de68`. The shared hero backup and batched cutoff evaluator landed on main at `712cb51d8b`. A one-root fixture exercised all five choices against the pending batched rollout API. Etude expanded the w64 declaration to four calibration blocks and 128 distinct confirmation blocks. The launcher recorded a USD 15.00 limit and USD 0.00 committed. No tournament has launched. The compact inference PRs remain open and the MTG-720 filter confirmation is in progress. [Search software PR #754](https://github.com/loopflowstudio/manabot/pull/754)

2026-12-04, launch check. Etude showed 25 of 108 blocks delivered for MTG-720’s confirmation on deals 16–27 (`search_filtering/evals-eff5bb33773f`, source `839106001b76`). The tree filter and flat incumbent for calibration await the completed comparison. Both compact inference PRs were still open. Etude listed zero runs for this study, with USD 0.00 of USD 15.00 committed and no rental started. [MTG-720 comparison](https://github.com/loopflowstudio/manabot/pull/745) · [MTG-677](https://github.com/loopflowstudio/manabot/pull/723) · [MTG-693](https://github.com/loopflowstudio/manabot/pull/736)

2026-12-04, report check. Etude still listed zero runs for `search_tree_architecture` (USD 0.00 of USD 15.00 committed, zero rentals started) and showed 31 of 108 matches delivered for MTG-720 (`search_filtering/evals-eff5bb33773f`, source `839106001b76`, ~22 matches/hour, ~3.5 hours remaining on `mini-r2`). PRs #745, #723 and #736 remained open. No new run was started, no result artifacts were produced, and no rows were added to `experiments/ledger.tsv`.

2026-12-04, prerequisites resolved and frozen before scoring. Synced onto `main` (`5660c4d58a`, merge `6d4f809d51`) incorporating PR #723 (MTG-677) and PR #736 (MTG-693), and updated `experiments/search_tree_architecture.py` to use `main`'s unified `load_evaluator(..., device=device)` (`InferenceLayout.fastest`) and `PolicyEvaluator.prepare(batch)`. MTG-720 ([PR #745](https://github.com/loopflowstudio/manabot/pull/745), source `ac57a0f622`) completed all 1,008 games and froze `tree_filter="plain"` (unfiltered tree beat top-2 26/48 and beat flat 28/48 = 58.3%) and the standing flat incumbent (`flat_filter="plain"`, `flat_gate="floor"`, `flat_floor=0.01`, `flat_rollouts=32`, `flat_depth=12`, `alpha=0.02`, `beta=1.0`). Frozen initial `MANABOT_TREE_SETTINGS`: `{"tree_filter":"plain","flat_filter":"plain","flat_gate":"floor","flat_floor":0.01,"flat_rollouts":32,"flat_depth":12,"critic":4,"hybrid":4,"pooled":4,"adaptive":4}`.
