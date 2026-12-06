# Search compute-scaling ladder

How much does flat mirror search gain as decision time increases, and does a
mirror tree improve on it at the same time budget? The earlier
[MTG-183 study](search-mirror.md) found diminishing returns from additional
world draws. Measure the gain against raw and native-v4 and compare flat and
tree head-to-head at matched time. Choose a default from the observed effect,
uncertainty and cost. The cumulative Etude rental cap is **USD 20** for probes,
calibration, confirmation, and retries.

## Deployments

| Deployment | Frozen raw checkpoint | Inference |
| --- | --- | --- |
| w64 | `tla_trophies_floor/tau-x2@40902`, update 1,000 | float32, compact CUDA |
| w384l8 | `tla_fdn_champion/w384l8@65501`, update 800 | bf16, compact CUDA |

The curves describe two deployments. Checkpoint, training seed, update and
precision vary together. Changing search also changes
the positions a match reaches. Record the time distribution, skip rate,
effective depth, and simulated Commands alongside scores to show where each arm
spends its decision budget.

## Method

Calibrate integer budgets on 16 open-deck TLA deals (indices 192–207), using
the raw-vs-raw decision time as the intercept. Keep worker count, placement
class, native search threads, backend, precision, and layout fixed from
calibration through confirmation. Freeze the
closest measured budget for each arm before confirming on fresh deals
208–271. Each deal crosses both decks with both seats. Every standard ladder
candidate, including raw, faces both raw and native-v4 on the same panel.
Report the two win rates on their shared complete four-leg deals. Raw-opponent
timings alone set the latency budget. Deals 272–435 are reserved for future
challengers designed with access to this leaderboard.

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

### Shared Colab L4

| Comparison | Target mean decision time | w64 | w384l8 |
| --- | ---: | --- | --- |
| Raw vs trophy heuristic | — | Awaiting confirmation | Awaiting confirmation |
| Flat mirror vs raw | 0.10 s | Flat-32 frozen by mean, 0.1048 s mean / 0.2268 s p95 (tail miss), `evals-dd2becd563ac`. Confirmation pending. | Unfrozen, flat-20 screen incomplete |
| Flat mirror vs raw | 0.50 s | Awaiting calibration | Awaiting calibration |
| Flat mirror vs raw | 2.00 s | Awaiting calibration | Awaiting calibration |
| Mirror tree vs flat mirror | 0.50 s | Awaiting calibration | Awaiting calibration |

### Shared Colab G4

Both one-deal probes completed on December 6 UTC, on scorer `f701db935c66`.
Each readback verified all 24 legs across six matchups. The probes ran
compiled with one evaluator worker and one native search thread. The w384l8
flat-20 probe replayed all four legs against raw on seed 41104, where the L4
member had failed. Torch hit its recompilation limit on a w384l8 input shape
(MTG-759). These are new-placement replay checks, not a fix to the L4 run.

| Deployment / Etude launch | Elapsed | Raw vs raw mean / median / p95 (s) | Flat vs raw mean / median / p95 (s) | Tree-128 vs raw mean / median / p95 (s) | Peak RSS / CUDA reserved (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| w64 `evals-fbb46d19b6af`, deal 41092 | 354 s | 0.0319 / 0.0074 / 0.0109 | Flat-32: 0.1420 / 0.0076 / 0.1647 | 0.0892 / 0.0890 / 0.1250 | 2.03 / 0.38 |
| w384l8 `evals-a407fb4a0444`, deal 41104 | 504 s | 0.1826 / 0.0068 / 0.0110 | Flat-20: 0.1317 / 0.0110 / 0.2720 | 0.1123 / 0.1124 / 0.1506 | 2.76 / 1.29 |

The raw means exceed their p95s on both probes. A few slow decisions dominate
the average, so neither raw mean is a reliable calibration intercept.
Search matchups delivered 122–444 verified legs per observed job hour,
depending on the opponent and budget. At those rates, a 64-leg matchup would
take about 9–32 minutes on G4, before changing hardware, compile mode or
budget. Neither probe estimates playing strength from more than one deal.
With both complete and no pending ladder runs, Etude reported USD 1.42 of
USD 20 committed. Each G4 group's listed usage was approximately USD 0.29.

### RunPod L40S, eager CUDA

Fresh screens use only `rp-l40s-s6`. They keep one evaluator worker, one
native search thread, and one OpenMP and MKL thread per shard. The eager run
gets a fresh raw baseline. Neither compiled G4 nor L4 times can calibrate it.

First ask whether flat and tree can reach the 0.50 s rung without a long
tail on the w384l8 deployment. Start flat at 96 and tree at 256, using
the L4 budgets and replay rates only to size the first pass. Screen both
alongside raw over deals 192–207, each against both anchors. Expect mean
decision times between 0.15 and 0.55 s for the two search arms. An observed
mean outside that range calls for revising the budget or the sizing estimate,
not a strength verdict. Quote six independent shards with two hours and
USD 2.50 each. The first stage adds at most USD 15 to the USD 1.42 already
committed. Reprice the w64 stage and confirmation once that commitment
clears. Neither deployment has a frozen L40S budget.

## L4 run history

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
predictions. The held-run reader recovers all 96 original exceptions without
reconstructing their scorer or catalog identity.

### CUDA replay probes

At `8f40c2038e`, both deployments completed deal 192 for raw vs raw, flat
mirror (budget 32) vs raw, and mirror tree (budget 128) vs raw. Each comparison
retained four replay-verified legs, for 24 legs total. Both workers used
compiled Torch on an L4 with bucketed shapes, live-token attention, and padded
facts. The observed precisions were float32 for w64 and bf16 for w384l8. No
root or simulated offer truncations occurred on this deal.

| Deployment and Etude launch | Comparison | Mean / median / p95 (s) | Verified legs / job h | Peak RSS / CUDA reserved (GiB) |
| --- | --- | ---: | ---: | ---: |
| w64 · `evals-b4c6c4cceb52` | Raw | 0.0588 / 0.0089 / 0.0104 | 73 | 1.61 / 0.24 |
| | Flat mirror | 0.2193 / 0.0096 / 0.2275 | 87 | 1.81 / 0.25 |
| | Mirror tree | 0.1205 / 0.1208 / 0.1674 | 152 | 1.89 / 0.25 |
| w384l8 · `evals-cbc8abfa78cf` | Raw | 0.3102 / 0.0127 / 0.0147 | 49 | 1.94 / 1.26 |
| | Flat mirror | 0.4574 / 0.0151 / 0.2816 | 79 | 2.15 / 1.27 |
| | Mirror tree | 0.1233 / 0.1223 / 0.1603 | 244 | 2.25 / 1.27 |

The two jobs occupied both slots on `colab-l4-4x-s2-2c34f3aaa07b`, one
worker in each. Their measured windows overlapped for about 7m 34s. w64 verified
94.4 legs per observed job hour across its three arms (7m 37s), and w384l8
verified 81.2 (8m 52s). These windows include in-worker startup but exclude
machine provisioning and teardown. Etude deleted the lease at 17:56 UTC on
December 5 and reported approximately USD 0.07 for the machine, with USD 0.12
committed across the study against the USD 20 cap.

Multiplying the observed job windows by 16 gives planning estimates of
2.03 job hours for w64 and 2.36 for w384l8 at these starting budgets.
Quote a three-hour grouped window per width for the first full screens. The
cold raw and flat means can exceed their own p95s, so use the complete screens
to calibrate rather than treating the probe as steady-state evidence. At the
2.0 s target, the observed search-seat decision counts imply roughly
5.6–6.0 hours for a w64 16-deal pass and 3.3–3.4 hours for a w384l8 pass from
candidate time alone. Reprice that rung after calibration. These are
single-deal timing and deployment checks, with no strength conclusion.

On December 5, Etude quoted the first full screens from `77fb122dfa`. Each
width resolves 48 new deal blocks (16 each for raw vs raw, flat-32 vs raw,
and tree-128 vs raw) in one three-hour group, with a USD 1.50 rental
budget. Colab's actual rate is unknown until assignment. Neither group was
submitted, and Etude still showed USD 0.12 committed against the study cap.

### First full calibration screens

Etude accepted both groups on December 5 from `bd32393fa3` on the shared
`colab-l4-4x-s2` template, with one worker per group. Each group holds 16
deals per comparison (48 blocks, up to 192 replay-verified legs).

| Deployment | Etude launch | Job window | Rental cap |
| --- | --- | ---: | ---: |
| w64 | `search_ladder/evals-dd2becd563ac` | 3 h | USD 1.50 |
| w384l8 | `search_ladder/evals-e13eba5198d3` | 3 h | USD 1.50 |

Etude showed approximately USD 3.12 committed against USD 20 at admission.
This includes both reservations and is not the settled spend. No budget was
calibrated or frozen at submission.

Both groups completed all 48 blocks and delivered 384 replay-verified legs
between them. They shared L4 lease `colab-l4-4x-s2-de80c12f1fc2`. The w64
worker recorded 192 legs in 33m 51s (340 legs/job h) and the w384l8 worker
recorded 192 in 40m 02s (288 legs/job h), from first callback to last
delivery. Both read back as compiled Torch with live-token attention and
bucketed padded facts. The w64 peak worker RSS / CUDA reserved memory was
2.07 / 0.25 GiB, and w384l8 peaked at 2.51 / 1.27 GiB. No root or simulated
offers were truncated. Etude deleted the lease at 18:59 UTC and reported
approximately USD 0.21 for the machine and USD 0.32 committed for the study.

| Deployment | Raw mean / median / p95 (s) | Flat-32 mean / median / p95 (s) | Tree-128 mean / median / p95 (s) |
| --- | ---: | ---: | ---: |
| w64 | 0.0168 / 0.0080 / 0.0099 | 0.1048 / 0.0104 / 0.2268 | 0.1139 / 0.1138 / 0.1534 |
| w384l8 | 0.0222 / 0.0112 / 0.0139 | 0.1472 / 0.0146 / 0.3434 | 0.1444 / 0.1424 / 0.1911 |

`calibrate` used the exact 16 held deals for each comparison. On w64 the
0.10 s flat rung freezes at budget 32 by the mean rule, but its p95 exceeds
the 0.125 s tail target. Flat skipped 56% of candidate decisions on both
deployments. That explains why its median stays near raw while more expensive
searches raise the mean and p95. The screen does not establish playing strength.

| Deployment | Flat at 0.10 s | Flat at 0.50 s | Flat at 2.00 s | Tree at 0.50 s |
| --- | ---: | ---: | ---: | ---: |
| w64 | 32, freeze by mean | Measure 128 | Measure 128 | Measure 512 |
| w384l8 | Measure 20 | Measure 122 | Measure 128 | Measure 500 |

#### Repricing the 2.0-second rung

The full flat-32 screen averaged 366 candidate decisions per crossed deal on
w64 and 330 on w384l8. The w64 probe's 634–672 was not representative. Holding
screen decision counts and observed non-candidate time fixed, replacing the
candidate clock with 2.0 s per decision gives the following first sizing
estimate. It includes opponent play, game stepping and replay, but excludes
machine setup and teardown. A larger budget can change game lengths and
compilation, so recheck these estimates once that budget is measured.

| Deployment | Flat screen decisions (range per deal) | Hours, 16 deals | Hours, 48 deals | Hours, 64 deals | 64-deal cost at observed whole-machine rate | 64-deal allowance at USD 0.50/h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| w64 | 5,854 (194–678) | 3.30 | 9.90 | 13.20 | USD 3.60 | USD 6.60 |
| w384l8 | 5,274 (132–623) | 2.98 | 8.94 | 11.91 | USD 3.25 | USD 5.96 |

Etude observed 2.73 CU/h (USD 0.273/h) for the two-slot machine. The
whole-machine column prices each run as if it occupied the lease alone.
It is a projection, not a quote or a bill. A 64-deal high rung on each
deployment looks plausible within USD 20 at that rate. Even at the current
reservation allowance those two rungs account for about USD 12.56 before
buffer. Quote the confirmation arms together after the budgets are frozen,
then reduce a panel only if the full schedule no longer fits the cap.

### Second calibration screens

After sync, a rule citation changed the local scoring-source fingerprint.
Etude recovered the original scorer at `bd32393fa3`. Both new declarations
matched the first screens' held environment identities exactly, and the
second screens were submitted on the same shared L4 template with one
worker per width.

| Deployment | Etude launch | Deal blocks | Job window | Rental cap |
| --- | --- | ---: | ---: | ---: |
| w64 | `search_ladder/evals-6ec07af45d4b` | 32 | 2.5 h | USD 1.30 |
| w384l8 | `search_ladder/evals-9d3be3b31347` | 64 | 4 h | USD 2.00 |

The w64 flat-128 member informs both remaining flat targets. The affine
estimates are 1.36 and 2.58 job hours for the two widths, before provisioning.
Etude showed approximately USD 3.62 committed against USD 20 at admission,
including both reservations. The provider sets the actual rate on
assignment. No confirmation has been quoted or launched.

At 19:27 UTC, w64 was running on L4 lease
`colab-l4-4x-s2-c305e490e8c3` with no delivery yet. w384l8 stayed in the
queue after Colab refused allocation on capacity. Etude will retry the
queued allocation. Neither launch has supplied a calibration result yet.

At 19:50 UTC, w64 flat-128 had delivered all 16 screen deals (64 verified
legs) in 23m 39s from first callback to last delivery. Mean / median / p95
decision time was 0.2125 / 0.0108 / 0.4691 s, with 55.5% skips and no offer
truncation. The held raw and flat histories match execution settings.
`calibrate` proposes budget 316 for the 0.50 s rung and 512 for the 2.00 s
rung. The latter is the fourfold step limit, not a prediction that budget
512 will reach 2.00 s. Neither budget is frozen. Holding the observed
5,615 candidate decisions and 226 s of other job time fixed gives 0.84 h
for a 0.50 s screen and 1.31 h for a screen at the extrapolated 0.80 s mean
of budget 512, before provisioning. These are sizing estimates, not quotes.
Etude quoted both new flat screens from the held scorer as one 32-block
L4 group with a 3 h window and a USD 1.50 cap. The rate is still unknown
until assignment. Nothing was rented for the quote.

The w64 launch finished all 32 blocks (128 verified legs). Tree-512
averaged 0.2796 s per decision (median 0.2803, p95 0.3814), with no
offer truncation, at 138 verified legs per observed job hour. The exact
16-deal history proposes budget 941 at the 0.50 s target. The tree and
flat screens have different observed latencies and do not answer the
matched-time strength question. Budget 941 joins 316 and 512 in the next
w64 screen declaration. Etude quoted those 48 blocks from `bd32393fa3`
under proposal `evals-57ddc50a9c6d` (4.5 h / USD 2.25 cap). The provider
rate is unknown until assignment. The quote did not reserve a slot or
submit a run.

After repeated provider capacity refusals, Etude attached the existing
w384l8 launch to shared L4 `colab-l4-4x-s2-30219489a35d` at 19:50 UTC. It
was not resubmitted. Only complete 16-deal members enter calibration.
The held flat-20 member recorded a deadline failure on seed 41104, leg 0.
`calibrate` rejected the incomplete member. The completed deliveries cannot
freeze this budget without a successful replay of that deal.

The worker exit receipt for `evals-9d3be3b31347` is terminal at 21:35 UTC.
The group failed on the flat-20 deadline but delivered 63 of 64 complete
deals (252 verified legs). The other three members completed their screens.

| w384l8 comparison | Complete deals | Mean / median / p95 (s) | Verified legs / observed job h |
| --- | ---: | ---: | ---: |
| Flat-20 vs raw | 15/16 | 0.1480 / 0.0169 / 0.2616 | 238 |
| Flat-122 vs raw | 16/16 | 0.2348 / 0.0170 / 0.6263 | 160 |
| Flat-128 vs raw | 16/16 | 0.2421 / 0.0170 / 0.6418 | 156 |
| Tree-500 vs raw | 16/16 | 0.3488 / 0.3483 / 0.4528 | 110 |

The held blocks show no root or simulated offer truncation for these arms.
Peak RSS was 2.80 GiB and peak CUDA reserved was 1.27 GiB across the group.
These times describe the original L4 series only. The exit was read from the
bucket after the launcher connection timed out, so final billed spend was
not available.

New evaluations run on rented CUDA GPUs only. `mini-heart` hosts the Etude
controller and does not run evaluations. The held CUDA L4 timings do not
calibrate Colab G4 or RunPod. Keep the L4 measurements as deployment
evidence and use a fresh single-placement screen before freezing any
replacement budgets. No confirmation has
been quoted or scored. MTG-739's first confirmation on indices 240–271
scored 0 of 32 deals, and its retry is queued. Check that delivery again
before labeling the shared panel fresh.

## Research roadmap

| Question | Task |
| --- | --- |
| Which root and interior filters spend the budget on the strongest alternatives? | [MTG-720](loopflow://manabot/task/MTG-720) |
| Do world weights, hand deduplication, or library-order randomization improve estimates? | [MTG-739](loopflow://manabot/task/MTG-739) |
| Do rollout tails, belief-pooled hero nodes, or adaptive budgets strengthen the tree? | [MTG-740](loopflow://manabot/task/MTG-740) |
| How much search strength carries over when opponent decklists are hidden? | [MTG-641](loopflow://manabot/task/MTG-641) |
