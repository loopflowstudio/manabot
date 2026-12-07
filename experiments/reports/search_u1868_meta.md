# Where search helps the u1868 policy

## Beta screen

Carry **β = 0.05** into the allocation and depth comparisons. With 32 worlds
per retained offer and depth 12, it won 80 of 128 games against sampled u1868
across 16 TLA and 16 FDN deals. Its paired lead over β = 0.02 was 2.3 percentage
points [−3.1, +7.8], and its lead over greedy u1868 was 7.8 points [+0.8, +15.6].
TLA favored β = 0.05 and FDN favored β = 0.02, so the pooled result selects a
setting to carry forward to fresh deals.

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

## Allocation and horizons on TLA

On 16 TLA deals, 32 worlds at depth 12 and end-of-turn each scored 64.1%
against sampled u1868. End-of-turn used 0.174 s mean and 0.725 s p95 per
decision, versus 0.169 s and 0.456 s for depth 12. The cutoff spent 2.75 plies
per searched early root and 11.69 per late root. Full-turn-cycle used 7.24
and 23.54 plies, respectively, and scored 59.4% with 0.370 s mean and
1.341 s p95. The mean plies in midgame were 8.70 for end-of-turn and 21.11
for full-turn-cycle.

At depth 24, the score rose to 67.2% with 1.80× the depth-12 mean latency.
Against sampled u1868 on matched deals, end-of-turn was 3.1 percentage
points behind depth 24 [−15.6, +9.4] and full-turn-cycle was 7.8 points
behind [−20.3, +3.2]. Direct games between the horizon arms and the fixed
depths are pending, as is the FDN screen.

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
screen deals, so strength still needs fresh confirmation. Per-shard caps
allow up to USD 8.40 on Blackwell within the USD 20 study cap.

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
  USD 0.00. Allocation, depth, tree latency, and fresh confirmation are
  pending. The hosted ceiling is USD 18.25, reserving room for the beta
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
