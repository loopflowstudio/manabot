# Can search teach the warm policy faster than self-play?

The warm `u1600` GPU probe did not clear the gate for matched training. All 14
teachers that cleared the held-out quality threshold used end-of-turn search at
β = 0.02. The timing stage tested β = 0.05 finalists, and the fastest of them
produced 0.472 reproducible overrides per second against the incumbent's 0.558.
Keep the incumbent teacher and standing self-play recipe while the β = 0.02
candidates await an affordable timing quote. The six matched runs are on hold.

## What the GPU probe found

Stage A scored 84 teachers on 372 common roots from 64 closed-deck games.
The incumbent gained 0.00828 in expected signed Q over its raw prior on the
end-of-turn judge. The highest-scoring teacher used 32 total rollouts, β = 0.02,
and no mana-payment exclusion. It gained a further 0.00342 (game-clustered SE
0.00086). All 14 teachers that cleared the two-SE threshold scored lower than
the incumbent on the depth-12 judge, by 0.00641 to 0.00703. The measured label
gain therefore depends on where the critic judges the continuation.

| Stage B teacher | Root sampling | Streams | Seconds per cohort | Reproducible overrides/s | Stage A paired end-of-turn gain (SE) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 12, 64 rollouts, β = 0.02 | 25% | 64 | 263.4 | 0.558 | 0 (control) |
| End of turn, 16 worlds per offer, β = 0.05 | 25% | 64 | 178.1 | 0.410 | 0.00033 (0.00092) |
| End of turn, 16 worlds per offer, β = 0.05 | 50% | 64 | 317.7 | 0.472 | 0.00033 (0.00092) |
| End of turn, 32 worlds per offer, β = 0.05 | 25% | 64 | 347.0 | 0.251 | 0.00033 (0.00092) |
| End of turn, 32 worlds per offer, β = 0.05 | 50% | 64 | 498.0 | 0.325 | 0.00033 (0.00092) |
| End of turn, 64 rollouts, β = 0.05 | 50% | 64 | 433.0 | 0.312 | 0.00038 (0.00093) |
| End of turn, 16 worlds per offer, β = 0.05 | 50% | 32 | 176.7 | 0.351 | 0.00033 (0.00092) |

Every timed end-of-turn teacher skipped mana-payment decisions. For the
16-world, 50% cell, the 64-stream cohort produced 150 reproducible overrides on
1,999 labels. Halving the stream count lowered the override rate by 26%. The
timed cells peaked at 6.46 GiB process-tree RAM and 7.79 GiB reserved CUDA
memory, below the probe thresholds, and finished without a CUDA numerical
error or action-prefix overflow.

Forward evaluation took 44–53% of the measured 64-stream cell time and shared
GPU utilization averaged 11–14%. The forward timer includes observation
preparation and result transfer. The follow-up records both phases separately,
along with host model dispatch and validation and the CUDA model interval.

`throughput-finalists` takes the best end-of-turn quality qualifier for each
mana-payment gate from the held `probe/quality` table. Both use 32 total
rollouts at β = 0.02 with a 48-ply cap. The follow-up would compare them with
the incumbent at 64 streams and 25% root sampling.

| Finalist gate | Paired end-of-turn Q gain (SE) | Paired depth-12 Q gain (SE) |
| --- | ---: | ---: |
| All roots | +0.00342 (0.00086) | −0.00684 (0.00167) |
| Skip mana payment | +0.00322 (0.00088) | −0.00703 (0.00167) |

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

The two-stage GPU probe separates teacher quality from packed throughput in one
rental before matched training runs. Stage A evaluates candidate `SearchTeacher`
settings (`rollouts` vs `worlds`, `beta`, pre-determinization `gate`, and
depth-only vs end-of-turn horizon) on shared closed-deck warm `u1600` roots and
disjoint fit/judge world blocks, ranking by game-clustered paired
`held_out_q_gain` against the incumbent (gated roots score `0` and stay in the
denominator). Stage B times finalists through real `search_exit_step` at fixed
64-stream packing alongside per-cell process-tree RAM, CUDA peak VRAM, GPU
utilization, and phase timings. Matched training launches only if the winning
teacher beats the incumbent on both Stage B reproducible overrides per wall
second and Stage A paired `held_out_q_gain > 2 × SE`, within the packed resource
envelope. The timing follow-up uses the original Stage A artifact.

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
  `flat_mirror` against their own raw policy and `native-v4` on deals 192–207,
  built directly from the promoted `Config.teacher` settings (budget/worlds,
  depth, turn horizon, gate, and `beta`) so teacher and evaluator cannot drift.
  These 16 deals test search lift when full decklists are available, not
  closed-deck strength. The training teacher also sees the opponent's true
  decklist for determinization, unlike the student. Hidden hands and libraries
  are not given to the student or teacher.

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

Raw strength, Value Lens, and the search screen depend on the matched training
runs. The CPU fixtures verified checkpoint selection, four crossed legs per
deal, and calibration against a shared set of closed-deck roots.

The December 7 hosted quote for `throughput-probe@79101` planned USD 2.45 on
an L40S at USD 1.09/hour, within the USD 3.50 probe cap.
The first two L40S allocations ended before Manabot started because the Etude
bootstrap guardian failed to start. Etude confirmed both machines were deleted
and showed USD 0.04 committed before resubmission.

On December 8 UTC, after Etude deployed its RunPod offer refresh and guardian
startup fixes, a fresh quote again planned USD 2.45. Etude resumed the same run
on `rp-l40s-s6` at commit `90133a2cbb`, delivered the quality table and all eight
timing cells, and deleted the rental. Etude showed about USD 1.14 committed for
the probe across all three attempts.
[Etude run](https://server.etude.gg/runs/854f59385f354783af3cfe5790de0966)

The hosted follow-up quote rejected the USD 2.35 job cap at USD 1.09/hour
for L40S, which had quoted USD 2.45 for the two-hour job window with rental
overhead. The RTX PRO 6000 pool was at its machine limit. No follow-up
rental was started. Finalist throughput and CUDA phase timing remain pending.

| Stage | Paid cap | Recorded spend |
| --- | ---: | ---: |
| GPU two-stage probe (quality + packed timing) | USD 3.50 | ~USD 1.14 |
| Matched training | USD 11.00 | USD 0.00 |
| Raw and search evaluations | USD 5.00 | USD 0.00 |
| Value Lens | USD 1.00 | USD 0.00 |
| Reserve | USD 4.50 | USD 0.00 |
| Total | USD 25.00 | ~USD 1.14 |

The Lens budgets 30,720 continuations before counting its opening games. Check
the placement quote and estimate its runtime before launch. The USD 1 limit is
an admission cap, not a measured cost. Do not launch a reduced Lens and call it
the same study if the full pack cannot fit.
