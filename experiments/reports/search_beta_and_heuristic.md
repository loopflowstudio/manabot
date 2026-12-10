# Looser mirror search wins without adding latency

Academy's Quick and Thorough presets moved from `beta = 1.0` to `0.02`.
At the same world count, loose flat search won all four fresh head-to-head
comparisons, with mean decision time within 3% of the old setting. Against
the native heuristic, the old Quick preset barely improved on raw play.
Loose 32-world search added **12.5 percentage points**.

## Turn down the anchor, keep the budget

The question was whether mirror search needed more rollouts or just more
freedom to act on them. We screened four lower beta values at 32 worlds on
12 open-deck TLA deals. On width 384, `0.02`, `0.05`, and `0.1` scored
56–58% against `1.0`, while `0.25` scored 48%. Only `0.02` went on to fresh
deals, so the study shows it beats `1.0`, not that it is the best loose value.

The four confirmation duels crossed decks and seats on 32 fresh deals per
duel, with no missing games. All used flat search at depth 12, `alpha = 0.02`,
and a 1% prior floor. Intervals resample whole deals at 95%.

| Checkpoint | Worlds | Loose score [95% CI] | Mean s/decision, loose / old | p95 s, loose / old |
| --- | ---: | ---: | ---: | ---: |
| Width 384 | 16 (Quick) | 79/128 · **61.7%** [55.5, 68.0] | 0.227 / 0.231 | 0.59 / 0.59 |
| Width 384 | 32 | 74/128 · **57.8%** [52.3, 63.3] | 0.282 / 0.279 | 0.72 / 0.73 |
| Width 64 | 16 (Quick) | 81/128 · **63.3%** [56.3, 70.3] | 0.104 / 0.108 | 0.30 / 0.30 |
| Width 64 | 32 | 90/128 · **70.3%** [63.3, 77.3] | 0.145 / 0.146 | 0.43 / 0.43 |

On contested roots (at least two retained offers and top prior below 0.85),
raw policy already sampled something other than its top offer 37% of the
time. At `beta = 1.0`, search did so 35–38% of the time. At `0.02`, it did so
50–52%. Loose search also scored 56–69% in legs containing rare-offer roots.
That is consistent with useful overrides, though those legs don't tell us
which individual move earned the win.

## What it buys against native-v4

The width-384 champion also played the viewer-safe `native-v4` heuristic on
40 fresh deals. The heuristic runs in roughly 4.4 microseconds per move.
Search sees both decklists, so the absolute scores measure open-deck
model-plus-search strength, not compute-matched policy skill. The lifts
compare the same champion and heuristic on the same deals.

| Champion setup | Score | Win rate [95% CI] | Lift over raw [95% CI], pp | Mean / p95 s per decision |
| --- | ---: | ---: | ---: | ---: |
| Raw | 90/160 | 56.3% [49.4, 63.8] | — | 0.034 / 0.036 |
| Old Quick, 16 worlds at `beta = 1.0` | 93/160 | 58.1% [50.6, 65.6] | +1.9 [−1.9, +5.6] | 0.270 / 0.65 |
| Loose, 32 worlds | 110/160 | **68.8%** [62.5, 74.4] | **+12.5** [+5.0, +20.0] | 0.309 / 0.74 |
| Loose, 224 worlds | 115/160, 4 missing | 71.9–74.4% with missing | +17.3 [+9.6, +25.6] on 39 deals | 1.214 / 3.89 |

Loose 32-world search beat old Quick by **10.6 points** [3.8, 18.1].
The 224-world arm scored 73.7% [66.7, 80.8] on the 39 deals it finished,
adding **5.1 points** [0.0, 10.9] over 32 worlds on those same deals. An
engine error stopped one deal. The full-schedule range counts all four
missing games first as losses and then as wins.

## The tree still isn't the better buy

On the 12-deal width-384 screen, the 98%-confidence-skipped loose tree
scored 54.2% [43.8, 64.6] against its `beta = 1.0` counterpart and 52.1%
[45.8, 58.3] against raw. Directly against loose 32-world flat it scored
**41.7%** [31.3, 52.1], at 0.382 vs 0.320 s mean and 1.09 vs 0.82 s p95.
The four-world tree with a 1,536-Command budget was 1.05× flat time on raw
calibration trajectories. It skipped 71% of roots there but only 55–61%
in live search duels. The apparent time match didn't carry over.

## What to keep and what to retest

Keep Academy at **16 worlds for Quick and 128 for Thorough**, both with
`beta = 0.02`, and keep flat search. The 16-world beta change was measured
directly. The 32-world heuristic result does not say how much stronger 32
worlds is than 16 loose worlds, and the 224-world result is not a direct
test of the 128-world preset. Leave the library's `beta = 1.0` default
alone for untested uses such as depth-1 and teacher searches.

Revisit if the loose setting loses at the actual 128-world Thorough budget
or stops improving on raw policy with closed decklists. There was one
training seed per width, so the intervals cover deals, not seed variance.
All timing was on eager CUDA under shared six-slot L40S load. Live search
skipped fewer roots than raw calibration and ran 10–30% slower.

## Evidence

The [experiment declaration](../search_beta_and_heuristic.py) names the
checkpoints and deal splits. The [artifact manifest](../data.manifest.json)
indexes the summary and replay failure records. The 48 runs cost about
USD 5.81.
