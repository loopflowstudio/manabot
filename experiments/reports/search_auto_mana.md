# Automatic mana payment in live play and search

The automatic payer saved **6.7 decisions per game** against native-v4, about
**7%** of the manual matchup's 94.3 decisions. The same `u1868` checkpoint
scored **48.8% [45.9%, 52.0%]** with auto in the direct duel. Against
native-v4, switching to auto changed its score by **−1.0 percentage point
[−3.9, +2.0]**. The results leave room for a modest strength penalty.

I'd run a small, equal-wall-time training comparison. Auto removes some
payment choices from the action space, and the frozen policy kept most of
its strength after switching. The observed **2.8%** gain in evaluation
games/s is a modest starting point. The training trial would test whether
learning with auto recovers any strength loss and improves held-out strength
per hour.

In the preliminary TLA rollout screen, **end-of-turn** had the highest score
among the auto arms and used **9% fewer policy forward rows per searched root**
than the held manual arm. It reached roughly the same turn boundary. The FDN
screen and the matched confirmation duel are pending.

## Live payment

Scores include half credit for a draw. Intervals resample whole four-game
deals. The experiment pairs the auto and manual arms by deal within each set.

| Matchup | TLA score [95% CI] | FDN score [95% CI] | Pooled score [95% CI] |
| --- | ---: | ---: | ---: |
| Auto vs manual | 46.9% [42.2, 51.6] | 50.8% [46.9, 54.7] | 48.8% [45.9, 52.0] |
| Auto vs native-v4 | 69.9% [64.5, 75.0] | 69.1% [64.1, 73.8] | 69.5% [65.8, 73.0] |
| Manual vs native-v4 | 70.3% [64.8, 75.8] | 70.7% [66.0, 75.8] | 70.5% [66.8, 74.2] |
| Paired auto − manual vs native-v4, pp | −0.4 [−5.1, +3.9] | −1.6 [−5.1, +2.0] | −1.0 [−3.9, +2.0] |

| Matchup | TLA decisions/game | FDN decisions/game | Pooled decisions/game [95% CI] | TLA games/s | FDN games/s | Pooled games/s per worker |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Auto vs manual | 182.5 | 161.4 | 172.0 [161.3, 182.5] | 3.53 | 4.37 | 3.90 |
| Auto vs native-v4 | 96.7 | 78.4 | 87.6 [82.4, 93.2] | 5.66 | 7.14 | 6.31 |
| Manual vs native-v4 | 105.5 | 83.1 | 94.3 [88.6, 100.1] | 5.56 | 6.86 | 6.14 |
| Paired auto − manual vs native-v4 | −8.8 | −4.7 | −6.7 [−10.3, −3.4] | | | |

The direct duel combines both payment modes in each game. Changing the
checkpoint's mode against a fixed opponent estimates the change in decisions
per game. Manual payment already folds forced mana sources. Game lengths and
other choices can also change when the payer picks different sources. The
throughput clocks cover complete vector batches on a shared GPU, including
replay verification. They describe the observed evaluator throughput.

## Rollout screens

The TLA and FDN screens play the three auto-rollout horizons against sampled
`u1868`, on the same open-deck deals as the held [manual allocation
screen](search_u1868_meta.md#allocation-and-horizons). Auto should let depth
12 reach further in turns and let the turn cutoffs reach the same turn with
fewer policy forwards. Every auto arm skips search on committed payment
decisions. The historical manual arms search those roots, and they ran at a
different revision and shared load. A fresh duel at the selected horizon
holds the gate and search settings fixed to isolate the rollout payer.

### TLA preliminary results

Each arm played 16 matched deals against sampled `u1868`. Scores use
half credit for draws and intervals resample whole four-game deals.

| Horizon | Gated auto score [95% CI] | Held manual score [95% CI] | Paired difference, pp [95% CI] |
| --- | ---: | ---: | ---: |
| Depth 12 | 53.1% [43.8, 60.9] | 64.1% [56.2, 71.9] | −10.9 [−23.4, +1.6] |
| End of turn | 62.5% [56.2, 70.3] | 64.1% [56.2, 71.9] | −1.6 [−9.4, +4.7] |
| Full turn cycle | 57.8% [48.4, 67.2] | 59.4% [50.0, 68.8] | −1.6 [−10.9, +7.8] |

| Horizon and payment | Mean / p95 decision latency, ms | Commands / forward rows per searched root | Early plies / turns | Mid plies / turns | Late plies / turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 12, auto | 125.6 / 357.9 | 904.8 / 898.1 | 12.00 / 2.90 | 11.92 / 1.05 | 11.07 / 0.73 |
| Depth 12, manual | 168.5 / 456.4 | 967.3 / 960.8 | 12.00 / 2.82 | 11.95 / 0.94 | 11.04 / 0.66 |
| End of turn, auto | 127.5 / 561.4 | 664.1 / 654.7 | 2.67 / 1.00 | 8.17 / 1.00 | 11.08 / 0.98 |
| End of turn, manual | 173.7 / 724.7 | 732.2 / 722.4 | 2.75 / 1.00 | 8.70 / 1.00 | 11.69 / 1.00 |
| Full turn cycle, auto | 272.3 / 1050.2 | 1367.0 / 1352.9 | 6.97 / 2.00 | 19.30 / 2.00 | 19.30 / 2.00 |
| Full turn cycle, manual | 370.2 / 1340.9 | 1717.5 / 1703.7 | 7.24 / 2.00 | 21.11 / 2.00 | 23.54 / 1.98 |

Turn advances average over nonterminal leaves. The auto arms shared the GPU
across three shards. The held manual arms shared across eight. The depth-12
horizon gained only 0.07 to 0.11 turns across phases. Full-turn-cycle used 21%
fewer forward rows per searched root and kept a p95 above one second. End of
turn is the leading confirmation candidate from TLA.

## Methods and receipts

Closed-deck sampled `u1868` played both seat and deck assignments on 64 TLA
and 64 FDN held-out deals per matchup (indices `0..63`). Each game used
the payment mode assigned to its seat. All 384 four-leg deals delivered,
for **1,536 replay-verified games**, with zero truncations and engine
failures. Each matchup timed 512 games. The checkpoint trained with
`mana_payment="manual"`, `mana_floats="off"`, and
`decision_memory_include_own=False`. It has policy history version 0.

The reserved checkpoint was
`g4_champion_credit/champion-u4000@65501/out/policies/00000200-raw.safetensors`
with SHA-256
`c827da827a485f2965bbdbeddf2f554bd9b64f154842acef62daee502eaf05ef`.
The scoring revision was `e4d0ade886`. Six CUDA bf16 workers shared
`rp-pro6000-s8-a9bbaf565a89` with two other shards. After both Blackwells
were deleted, Etude attributed an estimated USD 0.35 to the parity wave,
including about USD 0.08 for the hosted Blackwell whose bootstrap failed
before scoring. RunPod refused the initial L40S requests and Etude recorded
USD 0.00 for those shards.

| Matchup | TLA held run | FDN held run |
| --- | --- | --- |
| Auto vs manual | `evals-61e3a6940e04-mini-heart` | `evals-71aa4f1c2856-mini-heart` |
| Auto vs native-v4 | `evals-e42c689506df-mini-heart` | `evals-c6fece7a9f28-mini-heart` |
| Manual vs native-v4 | `evals-38f054f63d81-mini-heart` | `evals-90ba698c698e-mini-heart` |

The TLA rollout screen scored deals `380..395` on revision `ede2bc3be2`.
All 192 new games replayed with zero truncations and engine failures. Etude
recorded the shared Blackwell `rp-pro6000-s8-a72dc67ac0b8` as deleted and
estimated the rental cost at USD 1.26.

| Horizon | TLA auto held run | TLA manual held run in `search_u1868_meta` |
| --- | --- | --- |
| Depth 12 | `evals-838aaeabecc1-mini-heart` | `evals-bf31a28af486` |
| End of turn | `evals-a45d4249e295-mini-heart` | `evals-6c0685f32458` |
| Full turn cycle | `evals-a10038b90413-mini-heart` | `evals-37ac7a317dbf` |
