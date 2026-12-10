# A second pass teaches more per game, not per L4 hour

On the float32 `w160l8` trophy recipe, two learner passes over the top
quarter of advantage rows beat one pass at the same number of updates.
But the extra optimizer steps took long enough to erase the lead at
matched active time. Keeping half the rows was nearly free and kept
combat choices open. Keeping every row made learning slower and play weaker.

## More rows or another pass?

An update collected roughly 45,000 learner transitions from both seats.
The control trained once on the quarter with the largest absolute
advantages. The trial compared wider batches with another pass over the
same selected rows. Two independent seeds per arm trained to update 400
on two-slot Colab L4s, collecting about 17.3–18.5 million transitions per
run.

| Arm | Rows retained per update | Rows per optimizer step | Steps per update |
| --- | ---: | ---: | ---: |
| Top 25%, one epoch | ~11.1k | ~64 | ~174 |
| Top 50%, one epoch | ~21.8k | ~128 | ~171 |
| All rows, one epoch | ~44.2k | ~256 | ~173 |
| Top 25%, two epochs | ~11.3k | ~64 | ~355 |

## The budget changes the winner

| Arm | Active time to update 400 | Games/h | vs heuristic at update 400 | vs control at update 400 | vs control at ~10.2 h |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top 25%, one epoch | 10.23 h | 10,430 | 75.94% ± 2.58 | — | — |
| Top 50%, one epoch | 10.56 h | 10,132 | 75.16% ± 2.52 | 51.41% ± 1.57 | 49.90% ± 2.70 |
| All rows, one epoch | 12.27 h | 8,567 | 73.52% ± 2.83 | 49.77% ± 1.70 | 41.72% ± 3.41 |
| Top 25%, two epochs | 15.58 h | 6,850 | 80.08% ± 2.49 | 55.43% ± 1.76 | 48.44% ± 3.15 |

The update-400 panel used 160 held-out deals with seats and decks crossed.
The equal-update head-to-head scores pool 2,560 games per comparison.
Intervals are 95% across deals, not across training seeds. Equal-time
pairings used the closest saved checkpoint, leaving time differences of
up to 0.72 h. The two-epoch score is about 49–50% at exact equal time by
interpolation. No primary comparison had missing games.

The second pass opened an 11.7-point lead against the heuristic by update
50. At update 400 it still led by 4.14 ± 2.27 points on paired heuristic
deals and beat the control in all four seed pairings. Keeping all rows did
almost catch up by update 400, but at matched time it lost at every milestone.

The control spent 42.5 of its 92.1 seconds per update learning. Widening the
batches from about 64 to 128 rows barely moved that cost (42.5 to 45.9 s).
Running twice as many steps raised it to 88.1 s and added 52.3% to active
time. The steady-state cost was about $0.99 per control run and $1.51 per
two-epoch run. The difference is how often the optimizer runs, even though
both the wider batch and the extra pass expose it to roughly twice as many
rows.

## Keeping options open can mean different things

| Behavior | Control | Top half | All rows | Two epochs |
| --- | ---: | ---: | ---: | ---: |
| Late probe attacks saturated, by seed | 6.4% / 15.1% | 0.12% / 0.04% | 0.0% / 0.1% | 2.7% / 1.8% |
| Held-out attackers declared at update 400 | 83.5% | 81.4% | 70.6% | 77.6% |
| Chump attacks | 5.5% | 5.5% | 6.6% | 3.7% |
| Land drops when offered | 99.6% | 97.6% | 96.0% | 98.0% |

Keeping every row raised late policy entropy from about 0.36 to 0.65 and
cut mean gradient norm before clipping from 1.08 to 0.44, without improving
critic explained variance. It also weakened the attack response to a
friendly 9/9 (+1.1 versus +4.1 log-odds). Those are signs that low-signal
rows diluted the update, not that higher entropy made for better play.

Keeping the top half nearly removed probe attack saturation without the
same drop in strength. Two epochs cut chump attacks and improved late
mana use (75.0% versus 73.8%). Its collection KL stayed at 0.0175–0.0258
late in training, below the 0.10 guard. All arms made it through 3,200
updates combined without rejected optimizer steps or non-finite values.

## When to pay for the second pass

Keep one epoch and the top quarter for float32 `w160l8` on L4. Leave
`epochs=2` available when games are the binding budget or the learner is
cheaper. Test it with wider batches or a faster learner at equal time
and dollar cost. The [aligned bf16 screen](tla_aligned_bf16.md) follows
that lead. Keep the top-half variant available for further testing if
combat saturation becomes important, but don't drop the filter.

The launcher estimated about $13.27 for training, with no rental cost
for evaluation. [Strength curves](../data/tla_learning_utilization/strength_by_updates_and_time.svg) ·
[Timing breakdown](../data/tla_learning_utilization/cost_and_utilization_breakdown.svg) ·
[Combat and training diagnostics](../data/tla_learning_utilization/training_health_and_combat.svg)
