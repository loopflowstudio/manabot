# Held-out TLA deck belief

**Question.** Does a learned conditional completer predict held-out trophy
decks better than a 64-archetype mixture, given the cards a viewer has seen,
and does training on real game snapshots beat training on uniform reveals?
**Prediction.** At 12 known cards on uniform reveals the completer scores at
most 3.45 nats per draw against the mixture's 3.74, and its 80% interval for
basic-land total covers 75–85% of held-out decks. **Refuted if** it scores
above 3.60, or worse than the mixture at K = 0. **Cost cap.** USD 10.

## Result

EM (64) remains the closed-decklist belief for search. It had the lowest
loss in all 21 surface and K combinations. The prediction was refuted on
both density criteria. At K = 12 on uniform reveals, mix led the learned
arms at **3.841 nats per draw** against **3.733** for EM (64), a paired
difference of +0.107 [95% interval +0.099 to +0.116]. At K = 0 the best
learned arm, trajectory, scored 3.917 against 3.800. At uniform K = 12,
mix's nominal 80% basic-land interval covered 93.2% of true decks. All four learned arms covered 90.5–95.4%, above the predicted
75–85% range.

Training on real snapshots improved pooled closed-game loss by about
0.011 nats per draw over uniform-only training under each behaviour policy.
On uniform reveals it increased pooled loss by 0.008. Mix led the learned
arms on pooled loss across all three surfaces. It still trailed EM (64)
by 0.118–0.119 nats per draw. The frozen encoder cut uniform fit time to
about 27 seconds per seed and had the highest loss throughout.

All 240,320 native world attempts materialized. The retained roots
contained zero hidden-exile sightings, so this feasibility result covers
ordinary closed roots.

## Evidence

The finding paragraph was committed as `52a7c35eb` before the held-out run.
The scorer ran from `f1eb94db3`. The 12 learned fits ran locally in Etude
from `7d95be3d1` under
`deck-belief/{uniform,trajectory,mix,uniform-frozen}@{0,1,2}`. All used 3,000
updates and selected weights on validation. Scratch arms used 7,073 fit pools
and 786 validation pools. EM (64) used the original 7,859 train
pools under its established recipe. The frozen arm reused the encoder from
`tla_trophies_floor/tau-x2@40902` update 800. [Scoring source](../deck_belief.py)

Every held-out pool supplied one seed-0 physical shuffle. Closed games paired
the 873 held-out pools in corpus order at the same game seeds under both
policies. The last pool borrowed the first pool as an opponent and supplied
only its own target seat in that extra game. The native heuristic chose both
seats in one surface. The same frozen w64 checkpoint chose both seats in the
other, taking its highest-scored action within its saved 64 policy slots.
Both policies acted from viewer-scoped observations. The evaluator used the
target's true deck to score the residual and check proven counts.

Fetch the scored data and source artifacts.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/deck_belief
```

`scores.json` contains per-seed losses, all paired intervals, calibration
bins, rank histograms, timings and checkpoint digests. The manifest lists
the content digests of the downloadable files. [Artifact manifest](../data.manifest.json)

## Held-out density

Each belief cell shows nats per unknown card / total multiset negative
log-likelihood. Ordered loss adds the log number of distinct residual
orders to the multiset loss. Nats per draw divides the total ordered loss
by the number of residual cards. Learned rows average the three fits'
losses. Uniform reveals use exact K. Closed-game density uses every distinct state without
a hidden-exile sighting and groups K from the displayed value up to the next
one, with the last bucket taking K ≥ 28. Fully revealed decks contribute
zero loss and zero residual cards.

### Uniform reveals

| K | Pools | States | EM (64) | uniform | trajectory | mix | uniform-frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 873 | 873 | 3.800 / 55,575 | 3.937 / 60,368 | 3.917 / 59,672 | 3.919 / 59,737 | 4.882 / 93,400 |
| 4 | 873 | 873 | 3.753 / 50,524 | 3.880 / 54,527 | 3.882 / 54,574 | 3.869 / 54,164 | 4.837 / 84,637 |
| 8 | 873 | 873 | 3.740 / 46,583 | 3.854 / 49,782 | 3.857 / 49,873 | 3.848 / 49,603 | 4.786 / 75,872 |
| 12 | 873 | 873 | 3.733 / 42,653 | 3.843 / 45,337 | 3.850 / 45,504 | 3.841 / 45,284 | 4.749 / 67,538 |
| 16 | 873 | 873 | 3.729 / 38,485 | 3.841 / 40,822 | 3.855 / 41,115 | 3.843 / 40,870 | 4.721 / 59,321 |
| 20 | 873 | 873 | 3.734 / 34,170 | 3.849 / 36,180 | 3.877 / 36,668 | 3.857 / 36,314 | 4.706 / 51,178 |
| 28 | 873 | 873 | 3.747 / 24,160 | 3.894 / 25,715 | 3.983 / 26,650 | 3.923 / 26,019 | 4.680 / 33,986 |
| All | 873 | 6,111 | 3.753 / 292,150 | 3.875 / 312,731 | 3.883 / 314,056 | 3.871 / 311,990 | 4.787 / 465,934 |

### Heuristic closed games

| K | Pools | States | EM (64) | uniform | trajectory | mix | uniform-frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 873 | 2,564 | 3.820 / 160,139 | 3.975 / 175,572 | 3.942 / 172,289 | 3.946 / 172,674 | 4.940 / 271,672 |
| 4 | 849 | 1,791 | 3.820 / 102,710 | 3.952 / 110,847 | 3.937 / 109,919 | 3.936 / 109,844 | 4.938 / 171,761 |
| 8 | 849 | 1,892 | 3.825 / 100,498 | 3.941 / 107,208 | 3.934 / 106,809 | 3.931 / 106,621 | 4.909 / 163,145 |
| 12 | 765 | 1,825 | 3.801 / 87,849 | 3.916 / 93,434 | 3.914 / 93,377 | 3.910 / 93,136 | 4.854 / 139,018 |
| 16 | 531 | 1,248 | 3.805 / 54,259 | 3.922 / 57,565 | 3.932 / 57,871 | 3.923 / 57,603 | 4.830 / 83,333 |
| 20 | 288 | 1,107 | 3.839 / 40,659 | 3.955 / 42,865 | 3.982 / 43,389 | 3.963 / 43,031 | 4.794 / 58,932 |
| 28 | 97 | 452 | 3.873 / 9,785 | 4.030 / 10,378 | 4.124 / 10,731 | 4.058 / 10,482 | 4.738 / 13,051 |
| All | 873 | 10,879 | 3.818 / 555,900 | 3.950 / 597,869 | 3.939 / 594,385 | 3.936 / 593,390 | 4.900 / 900,911 |

### w64 closed games

| K | Pools | States | EM (64) | uniform | trajectory | mix | uniform-frozen |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 873 | 2,526 | 3.812 / 157,435 | 3.969 / 172,819 | 3.937 / 169,634 | 3.941 / 170,042 | 4.938 / 267,916 |
| 4 | 844 | 1,727 | 3.829 / 99,475 | 3.960 / 107,279 | 3.946 / 106,407 | 3.945 / 106,333 | 4.951 / 166,338 |
| 8 | 843 | 1,764 | 3.834 / 94,084 | 3.954 / 100,572 | 3.947 / 100,201 | 3.944 / 100,011 | 4.928 / 153,123 |
| 12 | 743 | 1,704 | 3.805 / 82,089 | 3.924 / 87,484 | 3.925 / 87,500 | 3.919 / 87,220 | 4.877 / 130,630 |
| 16 | 555 | 1,307 | 3.806 / 56,861 | 3.920 / 60,226 | 3.930 / 60,532 | 3.919 / 60,210 | 4.827 / 87,163 |
| 20 | 339 | 1,028 | 3.802 / 37,603 | 3.921 / 39,749 | 3.956 / 40,381 | 3.932 / 39,948 | 4.767 / 55,028 |
| 28 | 65 | 236 | 3.836 / 5,173 | 3.990 / 5,486 | 4.117 / 5,745 | 4.031 / 5,571 | 4.708 / 6,950 |
| All | 873 | 10,292 | 3.817 / 532,720 | 3.951 / 573,616 | 3.940 / 570,401 | 3.937 / 569,335 | 4.907 / 867,148 |

### Paired differences from EM (64)

Each cell gives learned minus EM nats per draw and its 95% interval from
2,000 paired bootstrap resamples of held-out pools. Resampling keeps all
states of a pool together and holds the trained seeds fixed.

| Surface | K | uniform | trajectory | mix | uniform-frozen |
| --- | --- | --- | --- | --- | --- |
| Uniform reveals | 12 | +0.110 [+0.101, +0.118] | +0.116 [+0.108, +0.125] | +0.107 [+0.099, +0.116] | +1.016 [+0.997, +1.035] |
| Uniform reveals | All | +0.123 [+0.115, +0.130] | +0.130 [+0.123, +0.138] | +0.118 [+0.110, +0.126] | +1.034 [+1.017, +1.052] |
| Heuristic closed games | 12 | +0.115 [+0.105, +0.125] | +0.114 [+0.103, +0.124] | +0.109 [+0.098, +0.120] | +1.053 [+1.030, +1.076] |
| Heuristic closed games | All | +0.132 [+0.124, +0.140] | +0.121 [+0.113, +0.129] | +0.118 [+0.109, +0.126] | +1.081 [+1.063, +1.099] |
| w64 closed games | 12 | +0.119 [+0.109, +0.129] | +0.119 [+0.109, +0.130] | +0.113 [+0.103, +0.124] | +1.071 [+1.048, +1.094] |
| w64 closed games | All | +0.133 [+0.126, +0.141] | +0.123 [+0.115, +0.130] | +0.119 [+0.112, +0.127] | +1.090 [+1.072, +1.108] |

## Inclusion calibration and deck statistics

At exact K = 0 and 12, each target pool contributes its first eligible
state. Each belief draws 128 proposals per root. Learned calibration uses
seed 0. The inclusion columns give Brier score / expected calibration error
for unknown main-deck copies, pooled over all format names and over the
fixed 20-card interaction and bomb list.

Coverage is the fraction of true decks in the empirical central 80%
interval for basic-land total, mean printed mana value across all main-deck
copies and creature count.
The colour pair uses the two most represented printed colours among
nonland copies, with WUBRG breaking count ties. Its 80% set includes all
categories tied at the cutoff. The scored data gives ten-bin rank
histograms and calibration bins for every cohort.

### Uniform reveals

| K | Belief | Roots | Overall | Named cards | Basics | Colour pair | Mean mana value | Creatures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | EM (64) | 873 | 0.0562 / 0.0050 | 0.0769 / 0.0083 | 99.2% | 83.4% | 97.0% | 95.8% |
| 0 | uniform | 873 | 0.0572 / 0.0134 | 0.0783 / 0.0186 | 75.9% | 72.5% | 91.9% | 89.5% |
| 0 | trajectory | 873 | 0.0572 / 0.0134 | 0.0776 / 0.0142 | 91.6% | 69.8% | 93.2% | 92.7% |
| 0 | mix | 873 | 0.0568 / 0.0104 | 0.0770 / 0.0085 | 83.5% | 71.4% | 89.3% | 93.7% |
| 0 | uniform-frozen | 873 | 0.0683 / 0.0584 | 0.0922 / 0.0916 | 80.9% | 16.4% | 0.9% | 7.2% |
| 12 | EM (64) | 873 | 0.0350 / 0.0021 | 0.0484 / 0.0031 | 96.9% | 95.8% | 92.6% | 94.5% |
| 12 | uniform | 873 | 0.0376 / 0.0048 | 0.0503 / 0.0098 | 95.4% | 97.9% | 93.6% | 93.7% |
| 12 | trajectory | 873 | 0.0377 / 0.0036 | 0.0505 / 0.0116 | 90.5% | 98.4% | 93.2% | 91.9% |
| 12 | mix | 873 | 0.0376 / 0.0037 | 0.0505 / 0.0108 | 93.2% | 98.3% | 91.2% | 93.4% |
| 12 | uniform-frozen | 873 | 0.0516 / 0.0420 | 0.0692 / 0.0671 | 94.6% | 54.2% | 13.3% | 52.5% |

### Heuristic closed games

| K | Belief | Roots | Overall | Named cards | Basics | Colour pair | Mean mana value | Creatures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | EM (64) | 873 | 0.0561 / 0.0048 | 0.0763 / 0.0035 | 99.3% | 80.2% | 96.4% | 96.6% |
| 0 | uniform | 873 | 0.0571 / 0.0139 | 0.0782 / 0.0191 | 77.3% | 73.3% | 91.9% | 88.4% |
| 0 | trajectory | 873 | 0.0572 / 0.0138 | 0.0778 / 0.0158 | 91.3% | 70.3% | 93.6% | 93.5% |
| 0 | mix | 873 | 0.0568 / 0.0105 | 0.0770 / 0.0079 | 84.4% | 71.5% | 89.9% | 93.8% |
| 0 | uniform-frozen | 873 | 0.0683 / 0.0584 | 0.0922 / 0.0917 | 80.0% | 16.6% | 0.6% | 6.5% |
| 12 | EM (64) | 472 | 0.0358 / 0.0027 | 0.0497 / 0.0085 | 98.3% | 94.5% | 93.4% | 96.0% |
| 12 | uniform | 472 | 0.0384 / 0.0047 | 0.0510 / 0.0099 | 94.7% | 97.7% | 92.6% | 95.3% |
| 12 | trajectory | 472 | 0.0384 / 0.0034 | 0.0509 / 0.0119 | 95.3% | 97.9% | 93.0% | 94.5% |
| 12 | mix | 472 | 0.0384 / 0.0033 | 0.0507 / 0.0105 | 96.8% | 98.5% | 92.6% | 95.1% |
| 12 | uniform-frozen | 472 | 0.0530 / 0.0431 | 0.0705 / 0.0675 | 95.6% | 47.9% | 15.0% | 51.1% |

### w64 closed games

| K | Belief | Roots | Overall | Named cards | Basics | Colour pair | Mean mana value | Creatures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | EM (64) | 873 | 0.0561 / 0.0048 | 0.0763 / 0.0035 | 99.3% | 80.2% | 96.4% | 96.6% |
| 0 | uniform | 873 | 0.0571 / 0.0139 | 0.0782 / 0.0191 | 77.3% | 73.3% | 91.9% | 88.4% |
| 0 | trajectory | 873 | 0.0572 / 0.0138 | 0.0778 / 0.0158 | 91.3% | 70.3% | 93.6% | 93.5% |
| 0 | mix | 873 | 0.0568 / 0.0105 | 0.0770 / 0.0079 | 84.4% | 71.5% | 89.9% | 93.8% |
| 0 | uniform-frozen | 873 | 0.0683 / 0.0584 | 0.0922 / 0.0917 | 80.0% | 16.6% | 0.6% | 6.5% |
| 12 | EM (64) | 436 | 0.0359 / 0.0028 | 0.0469 / 0.0045 | 98.4% | 95.6% | 93.6% | 97.0% |
| 12 | uniform | 436 | 0.0385 / 0.0055 | 0.0488 / 0.0089 | 94.0% | 96.8% | 91.7% | 95.2% |
| 12 | trajectory | 436 | 0.0386 / 0.0039 | 0.0486 / 0.0119 | 94.7% | 97.2% | 92.2% | 94.0% |
| 12 | mix | 436 | 0.0384 / 0.0040 | 0.0484 / 0.0123 | 94.7% | 97.7% | 92.7% | 96.3% |
| 12 | uniform-frozen | 436 | 0.0531 / 0.0433 | 0.0669 / 0.0644 | 93.8% | 47.0% | 14.9% | 47.7% |

## Native world feasibility

Each closed game contributes up to four roots, one per band starting at
K = 0, 4, 12 and 20. A band's first hidden-exile sighting takes precedence
if present. Each belief attempts 16 proposals per root with seed 0 fit
weights for the learned beliefs. Exhaustion counts proposals that used all
four deal attempts.

| Surface | Roots | Proposals per belief | Infeasible per belief | Exhausted per belief | Feasible |
| --- | ---: | ---: | ---: | ---: | ---: |
| Heuristic closed games | 1,487 | 23,792 | 0 | 0 | 100% |
| w64 closed games | 1,517 | 24,272 | 0 | 0 | 100% |

## Wall-clock cost

Uniform reveal training generated examples during fitting. Trajectory
and mix shared the same 97,872 snapshots, collected in 284.7 s on fit
pools and 32.4 s on validation pools. The 3,930 training-data games had
zero errors and zero step caps. Fit times are measured for each job and
include its validation checks. Several fits ran concurrently on local CPU.

| Belief | Seed 0 (s) | Seed 1 (s) | Seed 2 (s) | Rental (USD) |
| --- | --- | --- | --- | --- |
| EM (64) | 0.5 | — | — | 0 |
| uniform | 537.4 | 559.7 | 547.4 | 0 |
| trajectory | 555.5 | 558.1 | 531.1 | 0 |
| mix | 559.6 | 560.2 | 531.4 | 0 |
| uniform-frozen | 26.8 | 26.5 | 26.7 | 0 |

Held-out game collection and world checks were measured separately.

| Surface | Games | Pools | Snapshots | Hidden exile | Errors | Capped | Games (s) | World checks (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Heuristic closed games | 437 | 873 | 10,879 | 0 | 0 | 0 | 30.6 | 74.8 |
| w64 closed games | 437 | 873 | 10,292 | 0 | 0 | 0 | 140.8 | 78.9 |
