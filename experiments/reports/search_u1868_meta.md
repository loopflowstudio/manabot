# Where search helps the u1868 policy

## Fresh confirmation

End-of-turn search with **β = 0.05 and 32 worlds per retained offer** scored
60.9% against sampled u1868 and 73.8% against native-v4.
That is a paired gain of 12.5 percentage points over sampled u1868 against
native-v4, with gains in both sets. The core comparison used 32 fresh deals
per set on a shared L40S. Intervals bootstrap whole deals.

| Candidate | Opponent | TLA (preliminary) | FDN (preliminary) | Pooled score [95% CI] | Paired gain [95% CI], pp |
| --- | --- | ---: | ---: | ---: | ---: |
| Sampled u1868 | Native-v4 | 63.3% | 59.4% | 61.3% [55.9, 66.8] | — |
| Greedy u1868 | Native-v4 | 71.9% | 62.5% | 67.2% [62.1, 72.3] | +5.9 [+0.8, +11.3] |
| 96 total rollouts, β = 0.02 | Native-v4 | 68.0% | 69.5% | 68.8% [64.1, 73.4] | +7.4 [+2.3, +12.9] |
| 32 worlds, β = 0.02 | Native-v4 | 70.3% | 69.5% | 69.9% [64.8, 74.6] | +8.6 [+3.5, +14.1] |
| End-of-turn | Native-v4 | 75.0% | 72.7% | 73.8% [68.8, 78.9] | +12.5 [+6.6, +18.8] |

Against native-v4, end-of-turn averaged 0.186 s per decision with a p95 of
0.752 s. Sampled u1868 averaged 0.020 s with a p95 of 0.023 s.

Greedy u1868 recovered about half of the lift against native-v4 at 0.029 s
mean decision time. End-of-turn gained another 6.6 pp [1.6, 12.1] against the
same opponent. It led the 96-rollout and 32-world β = 0.02 controls by
5.1 pp [0.4, 10.2] and 3.9 pp [−1.6, 9.0], respectively. Those fixed-depth
controls averaged 0.304 s and 0.284 s, with p95 of 0.722 s and 0.718 s. Their
L40S rental ran more search shards concurrently than the original confirmation.

### Against sampled u1868

On the same 64 deals, end-of-turn led greedy by 6.6 pp [0.4, 12.5], the
96-rollout arm by 0.8 pp [−5.1, 6.6], and the 32-world β = 0.02 arm by
3.1 pp [−3.9, 9.8]. FDN favored both fixed-depth search arms. The
end-of-turn candidate remains the benchmark reference on the strength of its
lead against native-v4 and similar head-to-head score to the 96-rollout arm.
On the allocation screen's shared rental, end-of-turn and depth 12 averaged
0.183 s and 0.179 s per decision. End-of-turn had a 56% higher p95 (0.748 s vs
0.479 s).

| Candidate | TLA (preliminary) | FDN (preliminary) | Pooled score [95% CI] | Mean / p95 decision s |
| --- | ---: | ---: | ---: | ---: |
| Greedy u1868 | 54.7% | 53.9% | 54.3% [50.8, 57.8] | 0.029 / 0.031 |
| 96 total rollouts, β = 0.02 | 59.4% | 60.9% | 60.2% [56.2, 64.1] | 0.303 / 0.705 |
| 32 worlds, β = 0.02 | 57.0% | 58.6% | 57.8% [53.9, 61.7] | 0.287 / 0.714 |
| End-of-turn | 65.6% | 56.2% | 60.9% [56.6, 65.6] | 0.177 / 0.701 |

## Where the trajectories split

Early and midgame main sequencing contained the first differing action for
29 improved and 10 regressive legs against native-v4. Late mana payments used
13–16% of the decision clock per set for about +0.001 in held-out value per
eligible root. The flip counts describe where paired trajectories separated.
The selective gates test the effect of enabling search in those situations.

| Set | Turn and decision | Roots | Skipped | Decision time | Override | Held-out Q lift | Split agreement | Live leaf horizon (full turns) | First divergence (+ / −) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TLA | T1–3 main | 819 | 27.7% | 3.1% | 11.0% | +0.011 | 96.8% | 0.502 | 10 / 4 |
| FDN | T1–3 main | 855 | 28.7% | 6.0% | 12.0% | +0.023 | 98.4% | 0.502 | 9 / 3 |
| TLA | T4–6 main | 1,042 | 39.8% | 8.2% | 14.2% | +0.016 | 93.3% | 0.500 | 6 / 3 |
| FDN | T4–6 main | 898 | 39.3% | 10.2% | 13.0% | +0.017 | 94.5% | 0.500 | 4 / 0 |
| TLA | T7+ mana payment | 799 | 12.8% | 16.2% | 14.1% | +0.001 | 89.0% | 0.495 | 0 / 0 |
| FDN | T7+ mana payment | 446 | 7.4% | 12.7% | 15.0% | +0.001 | 89.1% | 0.500 | 0 / 0 |

Overrides use the action sampled from the raw prior with the same draw.
The `attribute` reader emits every observed bucket, overrides versus argmax,
eligible Q-lift counts, terminal fraction, and realized plies by turn phase.
Use the four native-v4 run IDs in `Core confirmation` below to
reproduce the table with [the documented command](../README.md#strong-policy-search-meta-sweep-and-attribution).

At fixed depth 12 with 32 worlds and β = 0.02, early main sequencing was
the first differing action in 29 improved and 14 regressive legs. The arm
overrode the sampled prior at 29–31% of searched early main roots, with
66–71% split agreement. The end-of-turn arm overrode at 11–12% with 97–98%
agreement. Late mana payments at depth 12 showed +0.033 to +0.042 in held-out
value and no first-divergence flips. Their live leaves averaged 0.26–0.36 full
turns past the root. The decision to skip mana search comes from the
matched end-of-turn gate, since changing β and the cutoff changes the
rollout estimates.

## Selective search

Skipping mana-payment searches saved 17% of mean decision time and 11% at
p95 on the matched Blackwell panel, with a paired score difference of
+1.0 pp [−1.6, +3.6] against sampled u1868. TLA improved by two wins and FDN
tied its all-search reference. The turn-four gate saved 6% of the mean clock
and about 1% at p95. Keeping only main sequencing gave up 10.9 pp even though
main sequencing contained the most first divergences against native-v4.

Each arm used the same 24 fresh deals per set and the same Blackwell rental.
The ungated reference used end-of-turn at β = 0.05 with 32 worlds per offer.
The table is preliminary, with intervals bootstrapped over 48 deals. The
contested-or-wide and turn-four jobs joined as slots freed, so concurrency
varied within the rental.

| Searched decisions | TLA | FDN | Pooled score [95% CI] | Paired difference [95% CI], pp | Mean / p95 decision s |
| --- | ---: | ---: | ---: | ---: | ---: |
| All eligible | 63.5% | 54.2% | 58.9% [54.2, 63.5] | — | 0.208 / 0.839 |
| All except mana payments | 65.6% | 54.2% | 59.9% [54.7, 65.1] | +1.0 [−1.6, +3.6] | 0.173 / 0.747 |
| Turn 4 onward | 61.5% | 57.3% | 59.4% [54.7, 64.1] | +0.5 [−3.6, +4.7] | 0.195 / 0.826 |
| Contested or wide roots | 64.6% | 52.1% | 58.3% [53.1, 63.5] | −0.5 [−3.6, +2.1] | 0.178 / 0.760 |
| Main sequencing only | 51.0% | 44.8% | 47.9% [43.8, 52.1] | −10.9 [−15.1, −6.8] | 0.080 / 0.442 |
| Combat and stack only | 54.2% | 51.0% | 52.6% [49.5, 56.2] | −6.2 [−11.5, −1.5] | 0.063 / 0.344 |

The gates overlap. A difference measures turning search off outside that
gate as a whole. Gated-off decisions sample the prior, so the measured
differences include lost sharpening (greedy alone gained 5.9 pp against
native-v4 and 4.3 pp against sampled u1868).

The mana gate scored **72.3% [67.6, 77.3]** against native-v4 on the original
64 L40S deals. Its paired gain over sampled u1868 was +10.9 pp [5.5, 16.8].
It trailed all-search by 1.6 pp [−3.9, +0.8] and averaged 0.233 s per decision
with a p95 of 1.024 s. All-search averaged 0.186 s with a p95 of 0.752 s on
its L40S rental. The two rentals had different concurrent workloads. Keep
all-search as the u1868 benchmark default and use the mana gate as an opt-in
when optimizing decision time against sampled u1868.

## Beta screen

Carry **β = 0.05** into the allocation and depth comparisons. With 32 worlds
per retained offer and depth 12, it won 80 of 128 games against sampled u1868
across 16 TLA and 16 FDN deals. Its paired lead over β = 0.02 was 2.3 percentage
points [−3.1, +7.8], and its lead over greedy u1868 was 7.8 points [+0.8, +15.6].
TLA favored β = 0.05 and FDN favored β = 0.02. The preliminary pooled result
selected the setting to carry forward to fresh deals.

| Candidate vs sampled u1868 | TLA | FDN | Pooled win rate [95% whole-deal CI] |
| --- | ---: | ---: | ---: |
| β = 0.02 | 54.7% | 65.6% | 60.2% [53.9, 66.4] |
| β = 0.05 | 65.6% | 59.4% | 62.5% [57.0, 68.0] |
| β = 0.10 | 54.7% | 57.8% | 56.2% [49.2, 63.3] |
| β = 0.25 | 51.6% | 60.9% | 56.2% [50.0, 62.5] |
| β = 0.50 | 54.7% | 57.8% | 56.2% [51.6, 60.9] |
| Greedy u1868 | 53.1% | 56.2% | 54.7% [46.9, 61.7] |

On the same 2,380 TLA and 2,063 FDN searched roots played at β = 0.02,
replaying β = 0.05 reduced common-draw overrides from 30.2% to 18.7% on
TLA and from 29.4% to 18.9% on FDN. Agreement between world halves rose
from 79.1% to 86.3% on TLA and from 79.7% to 87.1% on FDN. The corresponding
held-out Q lift went from +0.036 to +0.029 and from +0.038 to +0.032 in signed
value units. The higher beta retains most of the measured rollout gain while
changing fewer of the strong policy's choices.

Roots with five or more retained offers accounted for 3.9% to 5.7% of pooled
search time across the five betas. Carry the fixed allocation comparisons
forward and leave successive halving out of this sweep.

## Allocation and horizons

Carry **end-of-turn at β = 0.05 and 32 worlds per retained offer** into fresh
confirmation. It beat sampled u1868 in 84 of 128 games, five more wins than
fixed depth 12 on the same 32 deals, with nearly equal mean decision time.
The gain came from FDN, and the pooled paired interval still spans zero.
Depth 24 scored highest, with three more wins than end-of-turn and 1.80× its
mean decision time. End-of-turn still raised p95 latency by 56% over depth 12,
which matters for an interactive preset.

All arms use β = 0.05 and play sampled u1868 on 16 deals per set. Intervals
bootstrap whole deals. These are preliminary screen results.

| Arm | TLA | FDN | Pooled win rate [95% CI] | Paired lift vs depth 12 [95% CI], pp | Mean / p95 decision s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 worlds, depth 12 | 64.1% | 59.4% | 61.7% [56.2, 67.2] | — | 0.179 / 0.479 |
| 96 total rollouts, depth 12 | 62.5% | 57.8% | 60.2% [55.5, 64.8] | −1.6 [−6.2, +3.1] | 0.194 / 0.516 |
| 128 worlds, depth 12 | 67.2% | 59.4% | 63.3% [57.8, 68.8] | +1.6 [−4.7, +7.8] | 0.366 / 1.107 |
| 32 worlds, depth 6 | 56.2% | 57.8% | 57.0% [51.6, 63.3] | −4.7 [−11.7, +2.3] | 0.112 / 0.273 |
| 32 worlds, depth 24 | 67.2% | 68.8% | 68.0% [61.7, 73.4] | +6.2 [−0.8, +13.3] | 0.329 / 0.915 |
| 32 worlds, end-of-turn | 64.1% | 67.2% | 65.6% [60.9, 70.3] | +3.9 [−3.1, +10.9] | 0.183 / 0.748 |
| 32 worlds, full-turn-cycle | 59.4% | 67.2% | 63.3% [57.0, 69.5] | +1.6 [−7.0, +10.2] | 0.390 / 1.424 |
| Mirror tree, 1,536 Commands | 59.4% | 59.4% | 59.4% [51.6, 66.4] | −2.3 [−10.9, +6.2] | 0.325 / 0.964 |

Against the common sampled-policy opponent, end-of-turn was 2.3 pp behind
depth 24 [−9.4, +4.7] and full-turn-cycle was 4.7 pp behind [−11.7, +2.3].
The tree calibration ran at 1.81× mean and 2.01× p95 latency relative to depth
12. Raising the world count from 32 to 128 cost 2.04× mean latency for two
more wins.

The preliminary direct duels use the same 32 screen deals with both seats
searching.
End-of-turn beat depth 12 at slightly lower mean latency and 1.40× p95.
Against depth 24 it scored 47.7% at roughly half the mean latency. The
full-turn cycle took 2.22× the mean latency of depth 12 and scored 51.6% in
that duel. On this screen, one turn gave the better strength and cost tradeoff.

| Cutoff | Opponent | TLA | FDN | Pooled cutoff score [95% CI] | Cutoff mean / p95 s | Opponent mean / p95 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| End-of-turn | Depth 12 | 56.2% | 57.8% | 57.0% [51.6, 62.5] | 0.169 / 0.687 | 0.178 / 0.492 |
| End-of-turn | Depth 24 | 43.8% | 51.6% | 47.7% [42.2, 53.1] | 0.159 / 0.665 | 0.330 / 0.911 |
| Full-turn-cycle | Depth 12 | 51.6% | 51.6% | 51.6% [47.7, 56.2] | 0.371 / 1.402 | 0.167 / 0.460 |
| Full-turn-cycle | Depth 24 | 43.8% | 50.0% | 46.9% [40.6, 52.3] | 0.366 / 1.371 | 0.305 / 0.854 |

Both turn cutoffs used more plies late than early.
At fixed depth 12, early roots averaged 12 plies in both sets and late roots
averaged 11.04 on TLA and 11.31 on FDN.

| Set | Cutoff | Early plies | Mid plies | Late plies | Mean / p95 decision s |
| --- | --- | ---: | ---: | ---: | ---: |
| TLA | End-of-turn | 2.75 | 8.70 | 11.69 | 0.174 / 0.725 |
| FDN | End-of-turn | 3.18 | 7.86 | 9.47 | 0.193 / 0.780 |
| TLA | Full-turn-cycle | 7.24 | 21.11 | 23.54 | 0.370 / 1.341 |
| FDN | Full-turn-cycle | 8.10 | 18.50 | 20.74 | 0.412 / 1.541 |

At end-of-turn, the independent halves agreed on 94.5% of searched TLA
roots and 96.1% of searched FDN roots, up from 85.4% and 85.5% at depth 12.
End-of-turn spent 14.7% and 14.3% of decision time on late main sequencing.
Late combat averaged +0.042 and +0.038 in held-out signed value lift per
eligible root at 6.8% and 9.3% of decision time.

## Settings for the follow-up benchmarks

Use `END_OF_TURN_SEARCH` from `manabot.eval.search_benchmark` as the candidate
in the clean Forge benchmark (`d65f06`). It searches every eligible root with
β = 0.05, 32 worlds per retained offer and a 48-ply cap. Keep sampled u1868 as
the matched control. The original 96-rollout, β = 0.02 arm provides continuity
with the first Forge comparison.
Measure the candidate on the same live and rebuilt native-v4 controls to
account for the reconstruction gap. For interactive play, compare presets
under a p95 latency budget before adopting the end-of-turn cutoff.

For optimistic turn-plan reuse (`374c5e`), start a fresh search at precombat
main after the draw, at combat declarations, and after an opponent adds
something to the stack. Test reuse between those points when the public
state and next Command match a high-agreement continuation. Late mana
payments are the first reuse target because they take a large share of the
decision clock and have low held-out value. Keep early main eligible for fresh
search. The turn-four gate offered little latency savings. Use end-of-turn
at every eligible root as the matched-time reference.

## Study design

We expect fixed worlds per offer to improve search on wide combat and sequencing
decisions, and a higher beta to preserve more of u1868's stronger prior. We will
compare rollout allocation, beta, depth and tree search against sampled u1868 on
matched open-deck TLA and FDN deals, then check the leading settings and the
incumbent against native-v4 on fresh deals. Greedy u1868 isolates the effect of
sharpening the policy. First-divergence buckets describe where trajectories split,
and matched selective gates test whether those decision groups earn their cost.
The total Etude spend cap is USD 20.

The allocation and depth screen holds β at 0.05 and repeats the 32-world,
depth-12 reference alongside the challengers on the same 16 deals per set.
We expect the 128-world arm to cost more with diminishing strength gains.
The tree's realized latency may differ from its earlier calibration on u800.
The end-of-turn and full-turn-cycle arms stop after one and two native turn
advances, respectively, with caps of 48 and 64 plies. We expect the longer
arm to see more opponent replies, especially in combat, with higher tail
latency on turns with many decisions. A strength gain may come from more
plies overall. Read it alongside the fixed depth-24 arm, realized mean and
p95 latency, and realized plies by root turn phase. Each arm plays sampled
u1868. The paired comparison holds deal, checkpoint and rollout precision
fixed.

The direct horizon duels ask whether either cutoff wins when the opposing
u1868 also searches. Each cutoff meets fixed depths 12 and 24 at the same
beta and 32 worlds per retained offer, on the 16 screen deals per set.
We expect end-of-turn to stay closer to depth 12 in latency and a longer
turn cycle to cost more on late turns. The panels reuse the allocation
screen deals. Per-shard caps allow up to USD 8.40 on Blackwell within the
USD 20 study cap.

Fresh confirmation holds β = 0.05, 32 worlds per retained offer and the
end-of-turn cutoff with a 48-ply cap. It covers 32 new deals per set
(TLA `404..435`, FDN `224..255`) and uses sampled u1868 and native-v4 as
anchors. Greedy u1868, 96 total rollouts at β = 0.02, and 32 worlds at
β = 0.02 play both anchors. Sampled u1868 also plays native-v4 to measure
paired lift and first-divergence buckets. We expect end-of-turn to improve
over sampled u1868. The most uncertain comparison is against the two
β = 0.02 controls because the screen chose the winner on only 32 deals.
Pool the fresh sets for the headline and show both set scores. The study
cap remains USD 20. The first six-shard L40S pack has a USD 3.00 cap.

If skipping mana payments preserves strength in the gate panel, compare
that gate with all-search against native-v4 on the original 32 confirmation
deals per set on L40S. We expect the timing gain to carry over and the
paired score to stay close. Different opponent play could make mana
choices more consequential. This comparison shares the USD 20 study cap.

## Run notes

- The beta screen reserves six slots per population. RunPod reported no L40S
  capacity on December 7, 2026. Etude quoted USD 6.05 for a six-slot Blackwell
  pack with two hours and startup allowance. The six shards each reserve up to
  USD 1.05 on Blackwell, for up to USD 12.60 across both populations. Later
  waves are budgeted from settled launcher spend under the USD 20 cap.
- Both packs used eager CUDA bf16, one evaluator worker and one native search
  thread per shard, with scoring revision `dfa6e29340`. TLA launch
  `7b27def423df` covered deals `380..395`. FDN launch `7192dd93bfd3` covered
  deals `200..215`. All 192 arm-deals delivered 768 replay-verified legs with
  zero truncations. Offline attribution reproduced every stored search choice
  at its played beta across 21,389 searched roots. Etude reported approximately
  USD 1.70 for the completed screen, with both rentals released.
- On December 7, hosted Etude quoted USD 2.45 for a six-shard L40S allocation
  pack. The provisioner had last run at 23:02 UTC on December 6. All 12
  queued shards for revision `c711596668` were canceled at zero attempts and
  USD 0.00. The hosted ceiling was USD 18.25, reserving room for the beta
  screen under the USD 20 study cap.
- On December 7 the mini-heart controller showed USD 1.68 committed
  against the USD 20 study cap and parsed all 16 allocation requests from revision
  `dcc5e4d57d`. The source archive retained the 0.7.0 worker lock, and
  the controller preserved the exact placement of all 12 completed beta
  shards by run and attempt. RunPod reported no available machines for
  either eight-shard Blackwell pack or a six-shard L40S fallback. Both
  Blackwell packs have a combined cap of USD 16.80. The preflight ended
  with zero submissions and zero new spend.
- Later on December 7, mini-heart quoted both eight-shard Blackwell packs at
  USD 6.05 each before admission. It admitted TLA from `a959e53cb7`, which
  carries the same evaluation code and worker lock as `dcc5e4d57d`. All
  eight shards started on `rp-pro6000-s8-8b858b74537c`, and the 0.7.0 reader
  resolved all eight run and attempt pairs to `rp-pro6000-s8`. The controller
  refused the FDN re-quote while TLA held the template's single rental.
- TLA delivered 512/512 replay-verified legs with zero failures or truncations.
  Etude confirmed rental release and reported an estimated USD 1.91 for the
  finished pack. The controller showed approximately USD 3.60 committed for
  the study before quoting FDN again at USD 6.05. FDN started on
  `rp-pro6000-s8-d4bb18e1cd0e` from `bd91470caa`, with an identical scoring
  tree and worker lock. The 0.7.0 reader resolved placement for all eight FDN
  run and attempt pairs.
- FDN also delivered 512/512 replay-verified legs with zero failures or
  truncations. Etude confirmed rental release and reported an estimated
  USD 1.86 for the finished pack. After both releases, Etude showed USD 5.46
  estimated for the study to date, with zero reserved of the USD 20 cap.
- The direct horizon duels used frozen revision `b40fdc55bb` on a shared
  Blackwell at a USD 6.05 quote. All 512 legs replay-verified with zero
  truncations. Etude confirmed rental release.
- The six core confirmation shards used the same scoring revision on L40S
  at a USD 2.45 quote. All 768 legs replay-verified with zero truncations.
  After both rentals released, Etude showed an estimated USD 9.05 for the
  study with zero reserved. RunPod reported no L40S capacity for the next
  pack at admission. No control shard started.
- The five selective gates and their all-search references used one shared
  Blackwell with scoring revision `b40fdc55bb`. All 1,152 legs replay-verified.
  Etude confirmed rental release.
- The fresh controls used the same scoring revision on L40S. Warm greedy
  runs replaced two cold attempts that reached their elapsed limits.
  The TLA β = 0.02 attempts retained 22 and 27 verified deals. Their
  same-rental retries filled the remaining 10 and five deals. All
  1,280 legs in the final native-v4 panel replay-verified.
- The 96-rollout TLA head-to-head attempt retained 23 valid deals. A follow-up
  L40S delivery filled the nine missing deals. All 1,024 legs in the final
  panel against sampled u1868 replay-verified.
- The mana-gate native-v4 confirmation replay-verified all 256 legs on the
  follow-up L40S. Etude confirmed all rentals were deleted and estimated
  USD 11.76 for the study, with zero reserved against the USD 20 cap.

| Candidate | TLA held run | FDN held run |
| --- | --- | --- |
| β = 0.02 | `evals-811127fda593` | `evals-76c4fac0a5ab` |
| β = 0.05 | `evals-1754cf3af3e8` | `evals-557529c3368f` |
| β = 0.10 | `evals-d1e0dedda913` | `evals-6e630d095400` |
| β = 0.25 | `evals-6b614d176b3e` | `evals-497983d84c93` |
| β = 0.50 | `evals-3048a93d08d1` | `evals-5d0a1b7c970f` |
| Greedy u1868 | `evals-a0b877df51a8` | `evals-d2f312a0068b` |

| Allocation screen arm | TLA held run | FDN held run |
| --- | --- | --- |
| 32 worlds, depth 12 | `evals-bf31a28af486` | `evals-e6daa24d6257` |
| 96 total rollouts | `evals-c4271a5343f6` | `evals-ed7842d7718d` |
| 128 worlds | `evals-90a024e26428` | `evals-159dc502872b` |
| Depth 6 | `evals-f50ca1517c71` | `evals-c6b52462d5a8` |
| Depth 24 | `evals-a16ebcc5f883` | `evals-58400d506a99` |
| End of turn | `evals-6c0685f32458` | `evals-8b7a63234b87` |
| Full turn cycle | `evals-37ac7a317dbf` | `evals-fa0549bb99e2` |
| Mirror tree | `evals-805997e473a0` | `evals-f1c8b065cdf9` |

| Direct horizon duel | TLA held run | FDN held run |
| --- | --- | --- |
| End of turn vs depth 12 | `evals-205e7885d827` | `evals-54a85b31c692` |
| End of turn vs depth 24 | `evals-76cf572b772f` | `evals-187740e31cb0` |
| Full turn cycle vs depth 12 | `evals-14720a8a302a` | `evals-61345acdbb00` |
| Full turn cycle vs depth 24 | `evals-92793a7d80f0` | `evals-1b3ad87d5225` |

| Core confirmation arm | TLA held run | FDN held run |
| --- | --- | --- |
| Sampled u1868 vs native-v4 | `evals-2384632fc3ea` | `evals-3599cadf9557` |
| End-of-turn vs sampled u1868 | `evals-eb37f382e1bb` | `evals-fe8c5ed3f228` |
| End-of-turn vs native-v4 | `evals-91faed1ae7de` | `evals-973a891ece99` |

| Fresh control vs native-v4 | TLA held runs | FDN held runs |
| --- | --- | --- |
| Greedy u1868 | `evals-b8b0e32a0a3d-2` | `evals-22587f1c6edd-2` |
| 96 total rollouts, β = 0.02 | `evals-ba6609a8047a`, `evals-28ea6c4c3076` | `evals-c181da56abac` |
| 32 worlds, β = 0.02 | `evals-f851aff1de43`, `evals-9d9444935207` | `evals-c97bbe7a1a0d` |
| End-of-turn except mana payments | `evals-79252a72ad2b` | `evals-d15526d3a72b` |

| Fresh control vs sampled u1868 | TLA held runs | FDN held runs |
| --- | --- | --- |
| Greedy u1868 | `evals-560e1eabbe53` | `evals-5737bf7dec0c` |
| 96 total rollouts, β = 0.02 | `evals-8831d07c07b2`, `evals-c4f778b98988` | `evals-4ffa075b9476` |
| 32 worlds, β = 0.02 | `evals-4ccc843d6bb0` | `evals-427baf5ff9e2` |

| Selective screen vs sampled u1868 | TLA held run | FDN held run |
| --- | --- | --- |
| All eligible | `evals-53ba01034b32` | `evals-21b2c2874d5c` |
| All except mana payments | `evals-27cde3e0109f` | `evals-47d9884319e2` |
| Turn 4 onward | `evals-5e49a36215c2` | `evals-a4e527837b26` |
| Contested or wide roots | `evals-1a0d3673f207` | `evals-cfe563b88850` |
| Main sequencing only | `evals-765cc204469b` | `evals-710fbbc18fed` |
| Combat and stack only | `evals-e1c6603469cf` | `evals-e68220174428` |
