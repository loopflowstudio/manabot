# Search compute-scaling ladder

How much does flat mirror search gain as decision time increases, and does a
mirror tree improve on it at the same time budget? The earlier
[MTG-183 study](search-mirror.md) found diminishing returns from additional
world draws. For each of the two TLA deployments, the prediction is that flat
mirror at 2.0 s will score at least five percentage points higher against raw
than flat mirror at 0.1 s. A second prediction is that the mirror tree will
score at least 55% in its direct 0.5 s duel with flat mirror. A paired 95%
interval entirely below the corresponding threshold rules out that predicted
gain on the panel. An interval spanning the threshold leaves the prediction
unresolved. The cumulative Etude rental cap is **USD 20** for probes,
calibration, confirmation, and retries.

## Deployments

| Deployment | Frozen raw checkpoint | Inference | Placement |
| --- | --- | --- | --- |
| w64 | `tla_trophies_floor/tau-x2@40902`, update 1,000 | float32, compact CUDA | Shared Colab L4 |
| w384l8 | `tla_fdn_champion/w384l8@65501`, update 800 | bf16, compact CUDA | Shared Colab L4 |

The curves describe two deployments. Checkpoint, training seed, update and
precision vary together. Changing search also changes
the positions a match reaches. Record the time distribution, skip rate,
effective depth, and simulated Commands alongside scores to show where each arm
spends its decision budget.

## Method

Calibrate integer budgets on 16 open-deck TLA deals (indices 192–207), using
the raw decision time as the intercept. Keep worker count, placement, backend,
precision, and layout fixed from calibration through confirmation. Freeze the
closest measured budget for each arm before confirming on fresh deals
208–271. Each deal crosses both decks with both seats. Each deployment also
seats raw against the versioned trophy heuristic as a strength anchor. Deals
272–435 are reserved for future challengers designed with access to this
leaderboard.

MTG-739 also uses screen deals 200–203 for calibration and has declared a
conditional confirmation on 240–271 or 240–263. On December 5 at 16:29 UTC,
its delivery store had four completed calibration blocks and one failed
calibration block. No confirmation blocks were delivered. Record exposure again
before scoring and use the reserve panel for any later promotion based on both
studies.

Time each decision from before root preparation through legal action selection,
including skips, world draws, and synchronous leaf inference. Replay each of
the four Command records independently of that clock. A deal enters an estimate
when all four legs replay to their recorded outcome. Pair arms on common
complete deals and use 2,000 whole-deal bootstrap resamples with seed 738 for
95% intervals. Report missing deals and their reasons, and label any 48-deal
confirmation preliminary.

Report the observed decision mean, median, and p95 at each rung. A rung meets its
target when the mean is within 90–110% of target and p95 is at most 125% of
target. Keep missed rungs at their observed latency and show the
candidate-to-incumbent mean ratio in the direct duel.

## Leaderboard

| Comparison | Target mean decision time | w64 | w384l8 |
| --- | ---: | --- | --- |
| Raw vs trophy heuristic | — | Awaiting confirmation | Awaiting confirmation |
| Flat mirror vs raw | 0.10 s | Awaiting calibration | Awaiting calibration |
| Flat mirror vs raw | 0.50 s | Awaiting calibration | Awaiting calibration |
| Flat mirror vs raw | 2.00 s | Awaiting calibration | Awaiting calibration |
| Mirror tree vs flat mirror | 0.50 s | Awaiting calibration | Awaiting calibration |

The offline implementation exercises the worker, calibration and replay paths
with a small fixture. On December 5 the live w64 screen resolved all 48
scheduled deal blocks, and Etude declined placement because the `mini-r2`
pool had no free machine. The `search_ladder` delivery store held zero runs.
No budget had been frozen and there was no ladder spend or deployment score.

On December 5 at 16:18 UTC, placement changed to `colab-l4-4x-s2` for both
deployments before any delivery. Both use one evaluator worker per job. The
w64 checkpoint keeps fp32 and moves from MLX to CUDA. Neither existing lease
had a usable slot by submission. The immediate w64 launch hit the scheduler
lock, so both screens were submitted to Etude's queue at `2d3a0973f2`.

| Screen | Etude run | Job window | Reservation |
| --- | --- | ---: | ---: |
| w64 | `search_ladder/evals-5e5d7c7ea8e3` | 6 h | USD 3.00 |
| w384l8 | `search_ladder/evals-367e8a369d4a` | 9 h | USD 4.50 |

At 16:32 UTC, w64 was requesting a machine after Colab refused its first
assignment with HTTP 503. w384l8 was queued for a slot. Neither run had
delivered a deal. Etude showed USD 7.50 committed against USD 20. These
reservations do not establish final spend. Calibration and confirmation must
use the same placement class and worker count.

Both runs acquired the same Colab L4 at 16:44 UTC. All 48 deal blocks per
deployment failed on their first leg. Torch 2.15 Dynamo could not guard
`bucket_needs` under inference mode, even in raw-vs-raw. Neither screen
produced a replay-verified deal, so there is no latency calibration or strength
estimate. Etude deleted the shared rental and showed approximately USD 0.05
committed of USD 20 after cleanup. The next screen needs a successful bounded
CUDA replay probe at the repaired revision first. The repair in `7777f9dcf6`
passes a scalar layout to the compiled forward and keeps `bucket_needs` on the
host for collection telemetry. The CPU Dynamo regression now matches eager
predictions. CUDA timing and replay after the repair remain unverified.

## Research roadmap

| Question | Task |
| --- | --- |
| Which root and interior filters spend the budget on the strongest alternatives? | [MTG-720](loopflow://manabot/task/MTG-720) |
| Do world weights, hand deduplication, or library-order randomization improve estimates? | [MTG-739](loopflow://manabot/task/MTG-739) |
| Do rollout tails, belief-pooled hero nodes, or adaptive budgets strengthen the tree? | [MTG-740](loopflow://manabot/task/MTG-740) |
| How much search strength carries over when opponent decklists are hidden? | [MTG-641](loopflow://manabot/task/MTG-641) |
