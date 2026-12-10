# Native heuristic v4 on TLA trophy decks

**Keep the per-clause native selector as a fast opponent.** The pre-review
v4 beat v3 in 105 of 128 games, but the final per-clause version scored only
33.9% against trained `w160l8` over 640 held-out games. On the M4 Max it
selected an action in 4.37 µs on average and finished a 128-game self-play
panel in 0.74 seconds.

## What changed in play

The selector sees the acting player's view under closed decklists and
considers the first 64 legal choices. The matchup used the sampled
float32 update-2000 `w160l8` policy on MLX. Each held-out trophy deal crosses
both deck assignments and both seats. Intervals resample whole deals.

| Held-out deals | Games | Wins–losses | Invalid | v4 score (95% interval) |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 128 | 48–80 | 0 | 37.5% (28.9–46.1%) |
| 160 | 640 | 217–423 | 0 | 33.9% (30.5–37.3%) |

The full panel reproduced all 128 screen outcomes and replay-checked
143,994 decisions. Neither panel had a draw.

| Behavior over 640 games | Native v4 | Trained `w160l8` |
| --- | ---: | ---: |
| Played a land on an eligible turn | 100.0% | 98.7% |
| Cast a spell on an eligible turn | 91.3% | 94.8% |
| Declared an offered attacker | 44.1% | 59.4% |
| Declared an offered blocker | 60.4% | 60.0% |
| Lost a committed attacker without a trade | 2.1% | 3.3% |

The heuristic gave up attackers less often, but it also attacked much
less often. That does not show that more attacks alone would close the
strength gap. On the training replay sample, priority choices accounted
for 80.1% of positive one-step critic loss, with main priority alone at
45.8%. That makes priority a better place to investigate than the nearly
identical block rate. The critic ranks immediate alternatives, not
counterfactual game outcomes.

Prompt and payment fixes changed 27 of 514 target choices and two of 148
Waterbend choices at identical replayed positions, while agreeing on all
42 resolution payments and 14 ChooseObject decisions. Audit fixes and
priority tuning lifted the score from 17.2% to 29.7% on 64 matched training
deals (+12.5 points, 95% interval 6.6–18.8). On held-out deals, the
per-clause change also altered the source digest used to seed checkpoint
sampling, so its score change cannot be attributed to targeting alone.
A later refactor reproduced all 77,634 heuristic choices on the retained
games.

## The speed result

| M4 Max self-play panel | Wall for 128 games | Mean selector | p99 | Maximum wall |
| --- | ---: | ---: | ---: | ---: |
| Per-clause, held-out deals | 0.74 s | 4.37 µs | 41.77 µs | 515 µs |
| Earlier selector, training-deal repeat | 1.34 s | 7.11 µs | 54.53 µs | 1.67 ms |

The held-out timing covered 34,792 calls through the Python binding.
The training-deal wall outlier used 294 µs of thread CPU. The largest
thread CPU sample was 571 µs on an attack declaration with 47 permanents.
Typical selection is cheap, but the samples do not establish a universal
wall-time ceiling.

## What to try next

Use v4 for a cheap, versioned evaluation opponent and keep the learned
checkpoint as the stronger comparison. Revisit after a priority change
can be isolated on matched positions and rescored on paired held-out
deals. Remeasure latency tails on wide boards if the selector moves onto
a latency-critical path.

## Evidence

The per-clause scoring revision was `adabd641c`. The v3 head-to-head
used pre-review `83cf2c76e`. The [driver](../native_heuristic_v4.py) reads
the [trophy corpus and checkpoint](eval_throughput.md#reproduce). The
local runs in `.runs/mtg529/held-out-{32,160}-pass6/` retain scores and
replay records. No compute was rented.
