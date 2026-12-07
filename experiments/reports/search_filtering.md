# Pruning sent mirror search deeper, but didn't make it better

The unfiltered two-world mirror tree beat both flat controls **28–20**
on 12 fresh width-64 TLA deals and had a much shorter latency tail.
It did not show the same edge against raw policy, and on quiet blocks
it took longer per decision than flat. Keep flat search for Academy.
Of the trees tested here, keep full sibling expansion over top-two pruning.

## What we changed

The incumbent used flat rollouts with a 1% root floor, a target of 32
rollouts, and depth 12. We tried separating confidence skipping from
root pruning, filtering which moves the rollout policy could sample,
and replacing rollouts with a multi-ply tree. Both trees expanded all
root offers in two sampled worlds. The pruned tree kept only the top
two interior offers, or just the top one at 98% confidence.
All search used `alpha = 0.02` and `beta = 1`.

Screening and calibration used a separate set of four deals. Confirmation
used one frozen width-64 checkpoint, open decklists, and four games per
deal with decks and seats crossed. These are 95% whole-deal intervals.

| Direct duel | Score [95% CI] | Mean s, first / second | p95 s, first / second |
| --- | ---: | ---: | ---: |
| Full tree vs incumbent flat | **58.3%** [52.1, 64.6] | 0.139 / 0.147 | 0.257 / 0.629 |
| Full tree vs plain open-root flat | **58.3%** [52.1, 64.6] | 0.131 / 0.138 | 0.246 / 0.581 |
| Plain open-root flat vs incumbent | 50.0% [50.0, 50.0] | 0.148 / 0.150 | 0.683 / 0.661 |
| Top-two tree vs full tree | 45.8% [39.6, 50.0] | 0.171 / 0.155 | 0.285 / 0.257 |
| 95%-mass vs plain flat, depth 12 | 50.0% [50.0, 50.0] | 0.168 / 0.166 | 0.720 / 0.715 |
| 95%-mass vs plain flat, depth 24 | 50.0% [50.0, 50.0] | 0.209 / 0.207 | 0.905 / 0.896 |

Each full-tree win over flat was four 3–1 deals and eight 2–2 splits.
Against the same raw policy, incumbent flat scored 56.2%, open-root
flat 54.2%, and the full tree 52.1%. The tree trailed the incumbent
by **4.2 points** on that common opponent [−12.5, +4.2] for tree minus
incumbent. The direct duels favor the tree, but 12 deals can't tell us
whether the reversal reflects the opponent or deal noise.

## More depth wasn't free, and more offers barely mattered

Top-two pruning lifted the deepest ply from **4.22 to 7.36** on average
(deal-mean gain 3.12 plies [2.80, 3.44]). It took fewer Commands per
decision (105.5 vs 113.1) but squeezed them into narrower batches
(15.5 vs 27.6 Commands per ply). Each sequential ply needs another
native batch and neural forward, so cost rose from 1.37 to 1.62 ms per
Command. The deeper tree still lost 22–26 and ran 10.5% slower.

All three flat-vs-flat duels split every deal 2–2. **75–92%** of the
swapped-seat game pairs replayed the exact same moves. Opening up the
root did not make the policy adventurous. On 574 chances against the
incumbent, open-root flat chose **zero** offers below a 1% prior, and
the depth-24 flat arm chose only one on 651 opportunities. A chance
here means at least three legal offers, a top prior under 98%, and
at least one offer under 1%. Strong beta damping is a plausible reason
the extra options went unused.

## The tree's short tail held up better than its mean

The full tree searched every nonforced root. On quieter blocks against the
incumbent, flat skipped **62.5%** of decisions, so the tree's cheaper
searched moves still added up to **1.21×** the mean decision time.
Across the two flat duels the quiet-block mean ratios were 1.13–1.21×,
but the tree retained a p95 of **0.54–0.64×** flat. Flat slowed more
than the tree on the contended blocks, making the overall means look
better for the tree than they did on a quiet host.

The width-384 check on the M1 mini measured time only. The full tree
averaged 0.699 s/decision vs 0.907 s for flat at the initial budgets,
but the panel delivered only 37.4 verified games/hour. Wider fresh-deal
strength remained unmeasured.

## What to keep and what to retest

Keep the root floor and plain rollouts. For a tree follow-up, give the
unfiltered tree a confidence skip and compare both head-to-head and
against raw on a quiet GPU, with a wider checkpoint and more training
seeds. Check mean and p95 on the live games before switching defaults.
Reopen filtering when looser beta actually uses the newly available moves,
or a softer interior filter can retain defensive replies without making
every ply a small batch. The [later beta study](search_beta_and_heuristic.md)
tested a confidence-skipped full tree on the width-384 champion. It lost
to loose flat and ran slower in play.

## Evidence

The [experiment declaration](../search_filtering.py) and
[artifact manifest](../data.manifest.json) retain the schedules, timings,
and replays. All 1,008 measured games, including 432 confirmation games,
verified without missing blocks. Launcher cost was USD 0.00.
