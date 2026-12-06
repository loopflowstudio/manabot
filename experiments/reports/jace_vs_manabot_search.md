# Flat mirror spent the GPU budget better than Jace S2

On the width-384 champion, loose flat mirror beat one-world Jace S2
**51–17** after matching their budgets in calibration. Even if S2 won all
28 undelivered games, it could reach only **46.9%** of the planned panel.
It was also slower in the games that ran. Width 64 pointed the same way
at those budgets, but too many games were missing to call that duel.
Keep flat search as the default.

## What we compared

Jace S2 skips a root at 98% top prior, otherwise trying every legal
root offer. Its default starts with a four-world probe, can expand to
16, splits selectively for two interior plies, then follows greedy
moves out to Command 24. It backs up opponent choices with expectimax
and picks the root move greedily. Flat mirror spends more of the budget
on independent hidden-world samples, with a depth-12 sampled policy
tail and a regularized root choice. Quick used 16 worlds and
`beta = 1.0`; loose flat used `beta = 0.02`.

Both searches used the same frozen policy and physical-deal sampler
on open-deck TLA, not Jace's belief model. Each deal crossed both decks
and seats. Width 64 ran in float32 and the width-384 champion in bf16,
one seed each. The fresh comparison used eager CUDA on shared Blackwell.

## Fresh-deal results

On shared calibration positions, one-world S2 took **1.054×** the mean
time of 32-world loose flat on width 64 and **0.977×** on width 384.
Live games changed the position mix. The champion duel cost S2 **1.255×**
flat's realized mean, so the observed win is not a live equal-time result.

| Fresh duel (96 games scheduled) | First arm wins–losses–missing | Delivered score [95% CI] | Score bounds with missing | Mean (p95) s, first / second |
| --- | ---: | ---: | ---: | ---: |
| w384 one-world S2 vs 32-world loose flat | **17–51–28** | 25.0% [17.6, 33.8] | 17.7–46.9% | 0.234 (0.567) / 0.186 (0.500) |
| w64 one-world S2 vs 32-world loose flat | 12–32–52 | 27.3% [15.9, 38.6] | 12.5–66.7% | 0.142 (0.365) / 0.136 (0.390) |
| w64 default S2 vs Quick | 30–10–56 | 75.0% [62.5, 87.5] | 31.2–89.6% | 0.375 (1.159) / 0.103 (0.287) |
| w64 default S2 vs 16-world loose flat | 17–23–56 | 42.5% [27.5, 60.0] | 17.7–76.0% | 0.432 (1.346) / 0.110 (0.324) |

Intervals resample only delivered deals. Bounds count missing games
first as losses and then as wins. Against raw play on the five fresh
width-64 deals common to both controls, 32-world loose flat scored
13/20 and one-world S2 scored 6/20. The partial default S2 duels
suggest beta mattered, but their delivered deal sets differ, so they
cannot isolate the effect. No fresh calibrated duel against the
confidence-skipped full mirror tree ran.

## Why S2's extra work didn't pay here

**One world bought little GPU parallelism.** At the calibrated live
budget S2 averaged **5.7–6.1** rows per forward versus **68.7–69.1**
for loose flat. On width 384 this meant 293 vs 2,376 simulated
Commands/s and one sampled hidden hand against 32. Calibration showed
that four S2 worlds cost only 6.5% more than one (0.231 vs 0.217 s) while
raising throughput from 200 to 760 Commands/s. Matching the clock with
a single world put S2 in an especially inefficient part of its curve.

**The probe rarely saved a second pass.** It expanded to all 16 worlds
on 94–100% of searched roots. In the four-deal width-64 screen, disabling
it increased forward width from 44.2 to 81.4 rows, reduced mean time
from 0.348 to 0.300 s, and tied 8–8. Selective splitting also tied the
straight greedy tail 8–8 while costing 0.309 vs 0.186 s. Those screens
are useful diagnostics, not strength findings.

**S2 reached for moves flat search mostly ignored.** In the width-384
screen it chose sub-1%-prior offers on **76/301** rare roots, versus
**0/274** for Quick. Rare roots had at least three legal offers, no
98% favorite, and at least one offer below 1%. On width 64, light prior
regularization cut S2's rare-root picks from 28.9% to 1.2% without
separating the game scores on four deals. Greedy choice can swing a
line on near-tied values, including tiny numerical differences.

## Vectorizing the frontier helped a little

Both executors already batched policy inference per ply. Replacing
serial stepping with native vector slots cut mean time from 0.270 to
0.243 s on width-64 MLX (**10.1%**) and 0.665 to 0.633 s on width-384
L40S (**4.7%**). There were zero choice flips on the 178 and 190 common
timing roots, respectively. In live width-64 MLX screening, near ties
still yielded different offers in 9/16 games with identical per-deal
scores. CUDA executors agreed on all 1,493 width-384 screen decisions.
Default vector S2 still took 4.25× Quick's time on width 64 and 3.08×
on width 384 in common-position timing.

## What to keep and what to retest

Keep flat mirror and don't ship the S2 executor or the two-stage probe.
The obvious next comparison was loose versus incumbent flat with
the same world count. The [later beta study](search_beta_and_heuristic.md)
tested that directly. Revisit S2 if a batch-friendly variant with the
probe off, at least four GPU worlds, and light prior regularization can
beat loose flat on fresh multi-seed deals at comparable mean, p95, and
whole-game cost.

## Evidence

The [declaration](../jace_vs_manabot_search.py) and
[artifact manifest](../data.manifest.json) retain the Etude schedules,
replays, and partial deliveries. The last launcher reading showed
about USD 18.10 committed, including active jobs. Final cost is unknown.
