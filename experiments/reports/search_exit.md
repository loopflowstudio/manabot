# Can search teach the warm policy faster than self-play?

No playing-strength result yet. The CPU fixtures verified checkpoint selection,
four crossed legs per deal, and calibration against a shared set of closed-deck
roots. They did not measure GPU throughput, CUDA numerical health, or strength.
Keep the standing self-play recipe in place while the cheaper throughput probe
tests whether the search labels are worth buying.

## What we expect

All three arms restart from the same warm `w384l8` weights with fresh Adam and a
constant `5e-5` learning rate after warmup. The comparison gives continued RL a
live learning rate and charges ExIt for search, game play, and optimization.
`exit-pure` distills action distributions and learns from search values blended
with completed-game outcomes. `exit-hybrid` alternates policy distillation with
on-policy RL and leaves its critic to the RL update.

The hybrid is our best guess for a raw-strength gain. It can learn from a better
action before sampling it in a live game, without giving up self-play rewards or
feeding a search-policy value into RL advantages. Pure ExIt has the most to gain
from reliable search labels and the most to lose when those labels are noisy or
cost more than the on-policy experience they replace. The original [Expert
Iteration trial](exp-07-expert-iteration.md) lost 26–74 to its previous student
at the affordable rollout budget. The new trial starts from a stronger teacher,
uses regularized targets with temperature set by measured noise, and refreshes
the teacher online. We expect larger gains from either search-trained policy in
the search screen than in raw play if the critic improves but the actor has not
yet absorbed the same decisions.

The throughput probe searches through complete games at each probability.
Read roots per game and mean root position alongside split-half agreement and
gap noise when choosing an operating point. A fast opening-only sample would
not tell us the cost or reliability of labels across a match.

## How to read the comparison

- **Raw strength is primary.** At 4,500 and 9,000 active seconds, each matched
  seed plays 64 held-out closed-deck TLA deals, four crossed legs per deal. Count
  a deal only if all four legs score. The pooled 95% interval resamples whole
  deals, keeping the two seed scores for each deal together. An ordering with
  opposite signs across seeds is preliminary. Report the actual checkpoint
  times, and compare at equal wall time if the ratio of wall to active time
  differs by more than 5% across arms.
- **Value Lens separates critic error from continuation noise.** Warm self-play
  supplies the same 128 stratified closed-deck TLA roots to every checkpoint.
  Sixteen independent warm rollouts fix the contested slice. Two independent
  halves of 16 score signed GapMSE on that slice, especially turns 2–7. The
  parent mode uses the same warm continuations for every critic. The self mode
  reruns just the scoring halves with each raw endpoint, keeping the warm pilot
  and continuation seeds. The two warm modes coincide. Read the root counts,
  uncertainty, and censored rollouts alongside GapMSE. The pure ExIt critic
  partly targets a search-mixed policy, so disagreement with raw play is not by
  itself a critic failure. Continuations hold the hidden hand fixed.
- **Search strength is a screen.** Seed `79101` and warm each play open-deck
  `flat_mirror` against their own raw policy and `native-v4` on deals 192–207
  (budget 32, depth 12, beta 0.02). These 16 deals test search lift when full
  decklists are available, not closed-deck strength. The training teacher also
  sees the opponent's true decklist for determinization, unlike the student.
  Hidden hands and libraries are not given to the student or teacher.

The score tables come from the exact held tournaments. Pass the physical
member folders relative to the source, including the launch prefix for grouped
deliveries, so retries cannot silently change the sample. The readout shows
pending comparisons without an interval if any required deal is missing. It
also shows the realized active seconds and SHA-256 of the seated checkpoints.

```sh
uv run --no-sync python -m experiments.search_exit --source "$STORE" \
  "$RAW_MIDPOINT_SEED_1" "$RAW_MIDPOINT_SEED_2" \
  "$RAW_ENDPOINT_SEED_1" "$RAW_ENDPOINT_SEED_2" \
  "$LENS_MEMBER" "${SEARCH_SCREEN_MEMBERS[@]}"
uv run --no-sync etude report experiments/search_exit.py --source "$STORE"
```

The Etude page shows the training and wall-time curves. The Lens delivery stores
the RootPack as an evidence blob, with its digest on every calibration row.
Keep the pack in the private run store because it contains both seats' replays.

## Results and cost

Raw strength, Value Lens, and the search screen are pending. Once scored, lead
with the paired raw result, then check whether gameplay changes and critic or
search results support the same recommendation. A tight raw result is still
useful if the search lift replicates and the training cost is practical.

| Stage | Paid cap | Settled so far |
| --- | ---: | ---: |
| GPU throughput and numerical health probe | USD 2.00 | USD 0.00 |
| Matched training | USD 11.00 | USD 0.00 |
| Raw and search evaluations | USD 5.00 | USD 0.00 |
| Value Lens | USD 1.00 | USD 0.00 |
| Reserve | USD 6.00 | USD 0.00 |
| Total | USD 25.00 | USD 0.00 |

The Lens budgets 30,720 continuations before counting its opening games. Check
the placement quote and estimate its runtime before launch. The USD 1 limit is
an admission cap, not a measured cost. Do not launch a reduced Lens and call it
the same study if the full pack cannot fit.
