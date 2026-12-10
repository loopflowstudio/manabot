# Uniform set expansion pulls ahead after consolidation

Training on FDN first and adding VOW, FRA, and TLA in equal proportions
beat training on all four sets from the start. At update 600, uniform
expansion scored **51.29% against native-v4**, compared with 47.13% for joint
training. The matched gain was **4.19 percentage points** (95% paired-deal
interval 2.92 to 5.50), with gains in all four formats and both training
seeds. The direct head-to-head scored 51.76% for uniform expansion and its
interval included an even match.

Joint training led at update 400. The ranking reversed over the next 200
updates on the same held-out deals. Give an expansion curriculum a shared
consolidation phase before choosing a winner.

## Held-out trajectory

![Uniform expansion overtakes joint training between u500 and u600 on the base deals. A separate 160-deal endpoint confirms the ordering. Four lower panels show the trajectory for each format.](four_set_curriculum_trajectory.svg)

The trajectories follow the same 32 deals per format and seed through u600.
The endpoint uses 160 deals per format and seed, including those 32. Whiskers
are 95% whole-deal intervals.

## What the schedules changed

E1 trained six continuous w384l8 self-play runs: three schedules with the same
two seed labels, 40901 and 40902. Both players drew decks from the same
format in each game. Training used the train pools, and every checkpoint was
tested on held-out pools in all four formats, including formats that had
yet to enter its training mix.

| Schedule | Training mix before u400 | Training mix from u400 to u600 |
| --- | --- | --- |
| Joint (`joint-4set`) | 25% each throughout | 25% each |
| Uniform (`uniform-expanding`) | Equal weight among sets seen so far | 25% each |
| 75% newest (`asymmetric-75-25`) | 75% to the newest set, 25% shared across earlier sets after FDN | 25% each |

The first expansion stage used only FDN. VOW, FRA, and TLA entered at u100,
u200, and u300, with ten-update blends at mix changes. The learner, Adam
state, and learning-rate schedule continued across the edges. Uniform
expansion already targeted a 25% mix in its TLA stage. At u400 the 75%-newest
arm switched to that mix and all three arms had 200 updates left.

## The ranking reversed on the same deals

| Schedule | u400 | u500 | u600, base 32 | Paired u600 − u400 (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 41.08% | 44.73% | 48.73% | +7.65 pp [4.69, 10.69] |
| 75% newest | 43.16% | 46.97% | 47.27% | +4.10 pp [1.07, 7.13] |
| Joint | 45.70% | 46.88% | 43.75% | −1.95 pp [−5.08, 1.07] |

The joint lead at u400 was real for these checkpoints. On matched deals
uniform trailed by 4.69 pp [−7.72, −1.66]. Uniform's biggest base-panel
recovery from u400 to u600 was on TLA (32.42% to 44.92%), followed by FRA
(42.58% to 50.78%). Joint's u500 rise faded, with VOW and TLA falling below
their u400 scores. The extra u600 deals lifted all three endpoint scores
relative to the base panel. The matched trajectory isolates the change over
training from that change in evaluation mix.

## Full u600 endpoint against native-v4

Each cell gives the mean and its 95% whole-deal interval. Four-set scores
weight each format and seed equally. The per-format rows pool both seeds,
and the per-seed rows pool all four formats.

| Format or seed | Uniform | 75% newest | Joint |
| --- | ---: | ---: | ---: |
| **Four-set** | **51.29% [50.08, 52.48]** | **49.73% [48.53, 50.96]** | **47.13% [45.93, 48.34]** |
| FDN | 49.54% [47.19, 52.04] | 48.44% [46.09, 50.78] | 44.91% [42.48, 47.34] |
| VOW | 52.97% [50.78, 55.23] | 52.19% [49.77, 54.69] | 48.98% [46.48, 51.48] |
| FRA | 55.47% [52.97, 57.97] | 54.22% [51.79, 56.64] | 53.28% [50.62, 55.78] |
| TLA | 47.19% [44.77, 49.61] | 44.06% [41.72, 46.41] | 41.33% [38.91, 43.75] |
| Seed 40901 | 52.39% [50.70, 54.07] | 50.90% [49.30, 52.66] | 48.43% [46.63, 50.19] |
| Seed 40902 | 50.20% [48.44, 51.88] | 48.55% [46.88, 50.27] | 45.82% [44.26, 47.42] |

The four-set game-pooled Wilson intervals are [49.92%, 52.66%] for uniform,
[48.36%, 51.10%] for 75% newest, and [45.76%, 48.50%] for joint. They treat
game legs as independent. Use the whole-deal intervals for inference.

| Matched u600 contrast | Gain (95% paired CI) | Shared complete deals / 1,280 |
| --- | ---: | ---: |
| Uniform − joint | +4.19 pp [2.92, 5.50] | 1,278 |
| 75% newest − joint | +2.60 pp [1.25, 3.93] | 1,279 |
| Uniform − 75% newest | +1.58 pp [0.34, 2.87] | 1,279 |

The paired gains come from deals with complete deliveries in both arms, so
they differ slightly from subtracting the displayed means. TLA, the last
set added, had the largest raw gain for uniform over joint, about 5.9 pp.

## Direct play and seed calibration

Each cross-arm head-to-head pairs like training seeds across all four formats,
with 256 complete deals (1,024 games) per row. Scores are for the first arm
listed.

| u600 head-to-head | Score (95% whole-deal CI) | 95% game-pooled Wilson |
| --- | ---: | ---: |
| Uniform vs joint | 51.76% [49.61, 53.91] | [48.70%, 54.81%] |
| 75% newest vs joint | 51.95% [49.51, 54.20] | [48.89%, 55.00%] |
| Uniform vs 75% newest | 49.80% [47.56, 52.15] | [46.75%, 52.86%] |

The paired native-v4 seed gaps (40902 minus 40901) were −2.19 pp for uniform
[−4.11, −0.35], −2.34 pp for 75% newest [−4.30, −0.51], and −2.58 pp for joint
[−4.46, −0.71]. In same-arm play, seed 40901 scored 52.54% for uniform
[49.22, 55.66], 49.61% for 75% newest [46.88, 52.15], and 51.37% for joint
[48.63, 54.10], on 128 complete deals per arm. Uniform's advantage against
native-v4 clears the largest observed seed gap even at the lower bound of
its deal interval. The two contrasts involving 75% newest overlap the scale
of the observed seed gaps. All direct cross-arm intervals include 50%.
The strongest result is uniform over joint against the common opponent at
u600. Generalization to other training seeds and opponents remains open.

## What changed in play

These are candidate-seat rates from complete u600 deals against native-v4.
Each rate pools its logged opportunities across formats and seeds.

| Measure | Uniform | 75% newest | Joint |
| --- | ---: | ---: | ---: |
| Attacker declared when offered | 68.2% | 71.2% | 73.0% |
| Blocker declared when offered | 55.7% | 55.5% | 64.7% |
| Chump attacks among committed attackers | 8.2% | 8.2% | 8.6% |
| Chump blocks among committed blockers | 30.0% | 34.6% | 38.7% |
| Land played when able | 96.0% | 98.4% | 94.3% |
| Spell cast when able | 94.6% | 94.5% | 91.4% |
| Share of mana spent, turns 1–3 / 4–6 / 7+ | 53.8% / 80.9% / 65.8% | 54.3% / 80.9% / 67.3% | 51.0% / 78.6% / 64.2% |
| Turns per game | 19.81 | 19.67 | 19.73 |

Uniform chump-blocked less than both rivals in all four formats. On TLA,
where the strength separation was largest, uniform chump-blocked 33.4% of
committed blockers versus 39.8% for 75% newest and 40.9% for joint. On the
base deals from u400 to u600, uniform's block rate fell from 60.1% to 57.2%
while joint's attack rate rose from 63.0% to 74.1% and its chump-block share
rose from 29.8% to 38.7%. The arms ended with similar game lengths.
The opportunity mix can change with board state, so these rates describe
how games played out. They cannot establish which individual decisions
caused the score gains.

## Training health

All six CUDA training runs reached u600. Across 3,600 logged updates,
all five counters stayed at zero: nonfinite values, rejected steps, skipped
steps, legal-action underflow, and empty actor batches. The largest first-step
collection-to-learner log-ratio was 0.156 nats across legal actions and
0.109 nats across sampled actions. Both maxima occurred in the joint arm.
These log-ratios are diagnostics and have no rejection threshold.

| Schedule | Active hours per seed | Games per seed | Environment decisions per seed | u600 saturated attack / block probes |
| --- | ---: | ---: | ---: | ---: |
| Uniform | 7.84–8.04 | 162,324–162,760 | 25.27M–25.88M | 8.2–12.1% / 0.8–5.5% |
| 75% newest | 7.89–8.06 | 161,695–163,018 | 25.51M–26.66M | 10.2–18.0% / 2.7–3.1% |
| Joint | 7.88–8.05 | 161,891–162,094 | 25.10M–26.04M | 7.0–19.1% / 0.4–3.5% |

The [combat probes](../../docs/experiment-metrics.md#combat-probe) count
near-deterministic choices from sampled two-offer positions. The overlapping
ranges leave room for seed variation. The u600 checkpoints total 48.69 running
hours across the six learners. Settled launcher spend was unavailable.

## What to carry forward

Starting on fewer formats plausibly gave the learner a more consistent
early signal. In both expansion arms the scores on newly added formats
rose after exposure. Uniform kept giving earlier formats a substantial
share as the mix widened and had the strongest late TLA recovery, even
though 75% newest allocated more of its first TLA stage to TLA. The
schedule changes both the order and cumulative allocation of experience,
and the arms can finish different numbers of games and decisions at the
same update. E1 cannot isolate rehearsal, transfer, or training exposure
as the mechanism.

Use uniform expansion as the set-only candidate in the
[E3 set × guild study](curriculum_2x2.md) and carry both the stage-edge and
consolidated checkpoints on a matched evaluation panel. Keep joint as the
control. Revisit a standing multi-set default when E3's set-expansion
contrast clears the observed seed spread through consolidation, or when
additional matched seeds and opponents establish the size of the gain.
Keep the 75%-newest result inconclusive pending a separation from the
seed spread. The standing single-format TLA recipe has no set mix.

## Interactive archive

The interactive Etude report leads with TLA and shows the other three
formats here. Each curve uses the format's stored game rows, including
the extra deals at u600. The matched panels and paired estimates above
come from the stored-score readout.

<!-- etude:other-format-curves -->

## Provenance

- The original `four_set_curriculum` store ended early. The December 6
  rerun from `f9511b17092af50e0f7441f7bb262dd07ea49aab` completed in
  `r2://manabot/jobs/four_set_curriculum_v2/`.
- The readout reconciles the three grouped launches `evals-91c66e5159b6`,
  `evals-39681a59431c`, and `evals-c01a5be2ae56` with standalone deliveries.
  No checkpoint SHA-256, scoring-environment, or complete-score conflicts
  were found. The held-out games used Torch MPS fp32 where audited in the
  u400 and u600 native-v4 panels.
- **8,827 complete / 8,832 delivered / 8,832 scheduled** across the ladder,
  endpoint top-up, direct cross-arm play, and same-arm cross-seed play.
  The complete deals contain 35,308 replay-verified game legs. Five
  native-v4 deals each had a truncated leg and were excluded as whole deals.
  At the full u600 endpoint uniform and joint each scored 1,279 deals
  (5,116 legs) and 75% newest scored 1,280 deals (5,120 legs).
- Intervals resample whole four-leg deals within format and seed, with
  2,000 replicates. Paired contrasts resample the difference on each shared
  complete deal. The intervals measure deal variation conditional on the
  trained checkpoints. Seed comparisons above give a separate calibration
  from two observed training seeds.
- Reproduce the full per-update, per-format, and per-seed tables with the
  [stored-score readout command](../README.md#four-set-curriculum-experiment).
