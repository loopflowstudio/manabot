# Better-batched mirror trees barely changed the moves

Three-ply critic trees processed **2.5–2.9×** as many rows per inference
second as flat rollouts on an eager L4. That did not establish a strength
gain. Pooling hero decisions across worlds and reallocating worlds to
uncertain roots both worked as designed, but **96.9%** and **81.2%** of
their swapped-seat game pairs, respectively, played the same moves as the
fixed critic tree. Adding a rollout tail changed more games and cost more
time without beating flat search.

## How the trees spent their time

This was open-deck TLA on one width-64 checkpoint at update 1,000,
float32, with `alpha = 0.02` and `beta = 1.0`. The flat control used 32
rollouts at depth 12 with a 1% root floor. Trees skipped roots with
top prior at least 98% and expanded every legal offer at searched nodes.
World counts were calibrated on common positions, then timed again in
fresh games with decks and seats crossed.

| Arm | What it spends search on |
| --- | --- |
| Fixed critic tree | 11 worlds with three plies of full sibling expansion and critic cutoffs |
| Hybrid | 2 worlds with the same tree plus an 8-Command policy rollout after each live cutoff |
| Belief-pooled | 9 worlds, sharing a hero policy where the visible history and legal offers agree |
| Adaptive | 5 worlds when normalized root entropy is below 0.5, 20 otherwise, on searched roots |

## The four duels

Pooling and adaptive allocation stayed close to the fixed tree's mean and
p95. Hybrid was **20% slower on average** than either control and **52%
slower at p95** than flat. The same fixed critic tree took 115.9 ms per
decision against hybrid and 133.1–137.3 ms against pooling and adaptive.
Calibration alone didn't capture the cost of the positions reached in play.

| Candidate vs control | Deals complete | Score [98.75% CI] | Mean s, candidate / control | p95 s, candidate / control |
| --- | ---: | ---: | ---: | ---: |
| Hybrid vs critic tree | 30/32 | 52.5% [47.5, 58.3] | 0.140 / 0.116 | 0.432 / 0.425 |
| Hybrid vs flat | 31/32 | 48.4% [41.9, 54.0] | 0.142 / 0.119 | 0.434 / 0.286 |
| Belief-pooled vs critic tree | 32/32 | 49.2% [46.9, 50.0] | 0.140 / 0.133 | 0.515 / 0.486 |
| Adaptive vs critic tree | 32/32 | 50.8% [50.0, 53.1] | 0.140 / 0.137 | 0.507 / 0.487 |

Intervals resample completed whole deals with a correction for the four
comparisons. Three hybrid blocks hit the checkpoint's 512-fact observation
limit, leaving 500 of 512 games replay-verified. Counting missing games
first as losses and then as wins puts hybrid at **49.2–55.5%** against
critic (outer interval 41.4–63.3%) and **46.9–50.0%** against flat
(outer interval 39.8–57.0%). Even the best fill-in against flat gives a
tie at higher cost. No width-384 replication ran.

## Why the play barely changed

- **Strong damping made most of the extra search invisible.** The arms
  skipped 57.0–60.2% of nonforced roots and overrode the paired raw draw
  on only 1.62–2.97% of searched roots. Tactical opportunities such as
  blocks and nonempty-stack responses made up about 14.5% of decisions.
  Only 0.44–0.81% of those moves changed.
- **Pooling really did share decisions.** It merged multiple worlds in
  58.6% of expanded hero information sets, averaging 5.35 effective
  worlds per set. Even so, 62 of 64 swapped-seat game pairs played the
  exact same Command sequence as the per-world control.
- **Uncertain roots got a wider budget without much more influence.**
  Adaptive allocation gave high-entropy roots 20 worlds instead of 11,
  but changed 2.66% of those moves versus 2.58%. Overall it used 1.02× the
  mean time, 1.04× the p95, and 1.03× the search seconds per game.
- **The tail broke up the batches.** Critic trees processed 79.1–95.1
  rows per forward at 4,363–5,073 rows per inference second, versus 26.8
  rows and 1,776 rows/s for flat. The hybrid dropped to 51.7–53.2 rows
  and nearly doubled the tree's forward calls per decision. It changed
  71.7% of swapped-seat game pairs against critic and 77.4% against flat,
  but the changed games did not yield a clear win at that cost.

## What to keep and what to retest

Keep flat rollouts as the default and leave pooling and leaf-value hooks
internal. There is little reason to repeat these `beta = 1.0` trials on a
wider checkpoint unchanged. Try adaptive allocation first in a regime that
changes the paired raw draw more often, such as looser beta, and check mean,
p95, and whole-game cost again. Revisit pooling when per-world decisions
show measurable divergence at the same hero information set. Compiled CUDA
could also change the relative cost of tree and tail batch shapes.

## Evidence

The [experiment declaration](../search_tree_architecture.py) and
`experiments/data/search_tree_architecture/w64-confirmation.zip` retain
the budgets, decision timings, and replay traces. Eager L4 runs cost
about USD 3.02.
