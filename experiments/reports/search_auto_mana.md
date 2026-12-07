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
per hour. The rollout-only search measurements are pending.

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

## Rollout screen design

The TLA and FDN screens play the three auto-rollout horizons against sampled
`u1868`, on the same open-deck deals as the held [manual allocation
screen](search_u1868_meta.md#allocation-and-horizons). Auto should let depth
12 reach further in turns and let the turn cutoffs reach the same turn with
fewer policy forwards. Every auto arm skips search on committed payment
decisions. The historical manual arms search those roots, and they ran at a
different revision and shared load. A fresh duel at the selected horizon
holds the gate and search settings fixed to isolate the rollout payer.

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
