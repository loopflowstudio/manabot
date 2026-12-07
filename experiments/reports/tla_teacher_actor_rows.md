# The TLA teacher only needs to see actor rows

**Forwarding the teacher only where the actor learns cut time to update 40
by 32.8% and 40.5% on two `w384l8` seeds.** The actor-row students were
roughly even with dense at equal updates and ahead at the nearest saved
wall times. The extra updates are the reason to use actor rows. Two seeds
do not establish a better policy at the same update.

## Time to a checkpoint

The two arms trained the same kickstarted student with the same frozen
`w160l8` u2000 teacher and one learning epoch on a dedicated RunPod L4.
The dense arm forwards the teacher on all rows. The selective arm skips
rows that do not contribute to the actor update. Teacher time is part of
learner time.

| Seed | Dense time to u40 | Actor time to u40 | Time saved | Teacher time, dense → actor | Dense checkpoint nearest actor u40 |
| --- | ---: | ---: | ---: | ---: | --- |
| 40901 | 102.94 min | 69.22 min | 32.8% | 51.80 → 13.59 min | u28, 73.10 min |
| 40902 | 104.09 min | 61.90 min | 40.5% | 52.35 → 12.72 min | u24, 57.79 min |

Both arms used on-policy rollouts, so they did not train on identical
rows. The measured gain came from the teacher forward, not from making
collection cheaper. For seed 40901, actor collection took 18.15 minutes
against 15.12 for dense, while learning fell from 87.15 to 50.44 minutes.

## What the students learned

Each endpoint played head-to-head and against the versioned trophy
heuristic on the same held-out deals at float32 evaluation precision.
Each deal crosses decks and seats. Scores are shown with 95% intervals
from resampling whole deals within each training seed.

| Seed | Matchup | Equal updates | Nearest elapsed time |
| --- | --- | --- | --- |
| 40901 | Actor vs. dense | 53.2% [45.2–62.1] | 67.2% [61.7–73.4] |
| 40901 | Actor vs. heuristic | 36.3% [29.0–43.5] | 37.5% [29.7–45.3] |
| 40901 | Dense vs. heuristic | 38.7% [31.5–46.0] | 33.6% [25.0–42.2] |
| 40902 | Actor vs. dense | 51.6% [45.3–58.6] | 57.8% [52.3–64.1] |
| 40902 | Actor vs. heuristic | 44.5% [37.5–51.6] | 44.5% [37.5–51.6] |
| 40902 | Dense vs. heuristic | 39.1% [31.2–46.9] | 30.5% [24.2–36.7] |

At equal updates, each seed's head-to-head interval spans parity and the
heuristic favors a different arm on each seed. At matched time, actor rows
score higher against both opponents on both seeds, despite the dense
checkpoint being about four minutes later for one seed and earlier for
the other. One truncated leg was excluded along with its whole deal
across all three matchups at the seed 40901 equal-update endpoint (31
deals there, 32 elsewhere). The run retained 1,279 valid games. The
intervals give deal uncertainty, not uncertainty across training seeds.

## How close were the teacher targets?

On a shared rollout, eight chunks contained 1,988 dense rows and 449
selected actor rows. A dense re-chunking control measured the numerical
effect of changing batch shapes without dropping rows.

| Compared with dense at the same precision | Mean absolute log delta | Mean per-row KL | Matching argmax |
| --- | ---: | ---: | ---: |
| Float32 actor rows | 1.31e-6 | −9.18e-10 | 449/449 |
| BF16 actor rows | 0.01900 | 4.64e-5 | 445/449 |
| BF16 dense re-chunked | 0.02025 | 4.59e-5 | 448/449 |

Float32 agreed to the tested tolerance. The small negative KL is rounding.
The largest BF16 actor-row log delta landed on an action with dense
probability 1.22e-16. KL was comparable to dense re-chunking, but four
argmaxes still changed. The selective teacher is close, not bitwise
identical.

## Recommendation

Use actor-row teacher forwarding for the kickstart recipe. Repeat the
strength comparison at later checkpoints and across more seeds if the
teacher, precision or retained actor fraction changes materially.

## Evidence

The [paired recipe](../tla_teacher_actor_rows.py) and
`.runs/mtg-575/strength/cohort-records/` preserve endpoints and replay
receipts. The main rental recorded $3.8794 billed plus $0.2443 estimated.
