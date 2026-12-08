# Automatic mana payment in live play and search

Use automatic payment inside `flat_mirror` rollouts and skip committed
payment roots. In the matched end-of-turn duel, auto scored **50.4%
[48.8%, 52.3%]**, used **9% fewer policy forward rows per searched root**,
and cut p95 decision latency from **696 to 628 ms**. Auto end-of-turn search
also gained **11.7 pp [+5.9, +18.0]** over sampled `u1868` against native-v4.

The automatic payer saved **6.7 decisions per game** against native-v4, about
**7%** of the manual matchup's 94.3 decisions. The same `u1868` checkpoint
scored **48.8% [45.9%, 52.0%]** with auto in the direct duel. Against
native-v4, switching to auto changed its score by **−1.0 percentage point
[−3.9, +2.0]**. The results leave room for a modest strength penalty.

Run a small, equal-wall-time training comparison. Auto removes some payment
choices from the action space, and the frozen policy kept most of its
strength after switching. The observed **2.8%** gain in evaluation games/s
is a modest starting point. The trial would test whether learning with auto
recovers any strength loss and improves held-out strength per hour.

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
Live auto can omit payment prompts from the history seen by a checkpoint
that includes its own decisions. `u1868` excluded own decisions at training.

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
fewer forward rows per searched root and kept a p95 above one second.

### FDN preliminary results

| Horizon | Gated auto score [95% CI] | Held manual score [95% CI] | Paired difference, pp [95% CI] |
| --- | ---: | ---: | ---: |
| Depth 12 | 59.4% [51.6, 68.8] | 59.4% [51.6, 68.8] | 0.0 [−4.7, +4.7] |
| End of turn | 65.6% [59.4, 71.9] | 67.2% [60.9, 73.4] | −1.6 [−4.7, 0.0] |
| Full turn cycle | 60.9% [54.7, 68.8] | 67.2% [60.9, 73.4] | −6.2 [−12.5, −1.6] |

| Horizon and payment | Mean / p95 decision latency, ms | Commands / forward rows per searched root | Early plies / turns | Mid plies / turns | Late plies / turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| Depth 12, auto | 108.5 / 308.2 | 859.2 / 853.2 | 12.00 / 2.82 | 11.78 / 1.32 | 11.23 / 0.90 |
| Depth 12, manual | 190.9 / 488.3 | 901.4 / 895.2 | 12.00 / 2.72 | 11.78 / 1.20 | 11.31 / 0.82 |
| End of turn, auto | 93.8 / 412.6 | 519.6 / 512.7 | 3.09 / 1.00 | 6.97 / 1.00 | 8.85 / 1.00 |
| End of turn, manual | 192.5 / 780.0 | 603.7 / 596.4 | 3.18 / 1.00 | 7.86 / 1.00 | 9.47 / 1.00 |
| Full turn cycle, auto | 205.6 / 823.1 | 1190.7 / 1178.8 | 7.89 / 2.01 | 16.97 / 2.00 | 18.61 / 2.00 |
| Full turn cycle, manual | 412.4 / 1540.6 | 1378.0 / 1366.5 | 8.10 / 2.01 | 18.50 / 2.00 | 20.74 / 2.00 |

### Horizon selection

The pooled screen has 32 paired deals per horizon. Both sets showed a
small extension at depth 12, between 0.07 and 0.12 turns across phases.
Full turn cycle saved 14% of forward rows per searched root on FDN and 21%
on TLA. Its FDN score fell by 6.2 pp against held manual, and it had the
highest auto mean and p95 latency in both sets. End of turn scored highest
in both sets and reached the expected boundary in 7 to 11 plies at mid and
late roots. It used 11% fewer forward rows per searched root than held manual
and went forward to the fresh matched duel.

| Horizon | Gated auto score [95% CI] | Held manual score [95% CI] | Paired difference, pp [95% CI] |
| --- | ---: | ---: | ---: |
| Depth 12 | 56.2% [50.0, 62.5] | 61.7% [56.2, 67.2] | −5.5 [−11.7, +1.6] |
| End of turn | 64.1% [59.4, 69.5] | 65.6% [60.9, 70.3] | −1.6 [−5.5, +2.3] |
| Full turn cycle | 59.4% [53.9, 65.6] | 63.3% [57.0, 69.5] | −3.9 [−9.4, +1.6] |

## Matched confirmation

The confirmation uses fresh open-deck TLA and FDN deals with manual payment
in the live games. Both sides of the direct duel search to the next turn
boundary with a cap of 48 plies, β = 0.05, and 32 worlds per retained offer.
Both skip committed mana-payment roots and freeze decision memory at the
root. The simulated payer is the only setting that differs. The separate
policy-history stream can still vary during a rollout for checkpoints that
enable it. `u1868` uses policy history version 0.

The strength interval around 50.4% spans parity. Auto saved work on both
sets and reached roughly one turn ahead with fewer plies, especially at
late roots. Manual already folds forced payments, so the savings come from
payments with choices still exposed to the policy. Together with the live
parity result, the duel supports making auto and the payment-root gate the
defaults for the benchmark chooser. For Academy, test the same payer and
root gate together in its own chooser and preset, measuring matched strength
and tail latency before changing the interactive default.

The native-v4 panel plays auto end-of-turn search and raw sampled `u1868`
against the same opponent on the same 64 deals. Search gained **11.7 pp
[+5.9, +18.0]**. Its pooled mean and p95 decision latencies were 170.3 and
737.2 ms, with 620.3 Commands and 611.9 forward rows per searched root.
The paired lift measures the complete search setup.

| Matchup | TLA score [95% CI] | FDN score [95% CI] | Pooled score [95% CI] |
| --- | ---: | ---: | ---: |
| Auto vs matched manual | 51.6% [50.0, 53.9] | 49.2% [46.1, 51.6] | 50.4% [48.8, 52.3] |
| Auto vs native-v4 | 71.9% [64.8, 78.9] | 72.7% [64.8, 80.5] | 72.3% [67.2, 77.3] |
| Raw vs native-v4 | 61.7% [53.9, 70.3] | 59.4% [50.8, 67.2] | 60.5% [55.1, 66.4] |
| Paired auto − raw vs native-v4, pp | +10.2 [+1.6, +19.5] | +13.3 [+5.5, +21.1] | +11.7 [+5.9, +18.0] |

Each set contributes 32 deals per matchup. The per-set estimates are
preliminary. The direct-duel work and timing use all verified deals, including
the eight TLA deals recovered on a second Blackwell. Each deal compares both
payers under the same GPU sharing, and the pooled latency quantiles use the
individual decision clocks.

| Set and rollout payer | Mean / p95 decision latency, ms | Commands / forward rows per searched root | Early plies / turns | Mid plies / turns | Late plies / turns |
| --- | ---: | ---: | ---: | ---: | ---: |
| TLA auto | 147.4 / 650.6 | 565.3 / 558.6 | 2.92 / 1.00 | 7.19 / 1.00 | 9.23 / 1.00 |
| TLA manual | 164.2 / 726.0 | 630.6 / 624.6 | 3.02 / 1.00 | 7.72 / 1.00 | 10.37 / 1.00 |
| FDN auto | 144.8 / 608.8 | 499.2 / 492.8 | 3.53 / 1.00 | 6.70 / 1.00 | 7.96 / 1.00 |
| FDN manual | 154.4 / 653.8 | 534.8 / 528.2 | 3.61 / 1.00 | 7.00 / 1.00 | 8.76 / 1.00 |
| Pooled auto | 146.2 / 627.9 | 535.1 / 528.5 | | | |
| Pooled manual | 159.7 / 696.3 | 587.1 / 580.8 | | | |

## Methods and receipts

Scoring revisions `e4d0ade886` and `ede2bc3be2` both lacked the
face-down permanent reveal fix in `b547b40dbe`. Both arms of each live
parity and confirmation comparison used the same scoring source. The
preliminary screens pair new auto runs with held manual runs from earlier
revisions that also lacked the fix. The engine fix was restored after
scoring, and there were no new scoring runs.

The `mana_payment` bucket also includes `MANA_SPEND` and payment-time
`MANA_CHOICE` in this study. The [earlier search sweep](search_u1868_meta.md)
used the narrower bucket.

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
before scoring. The hosted controller later settled at USD 0.05. RunPod
refused the initial L40S requests and Etude recorded USD 0.00 for those shards.

| Matchup | TLA held run | FDN held run |
| --- | --- | --- |
| Auto vs manual | `evals-61e3a6940e04-mini-heart` | `evals-71aa4f1c2856-mini-heart` |
| Auto vs native-v4 | `evals-e42c689506df-mini-heart` | `evals-c6fece7a9f28-mini-heart` |
| Manual vs native-v4 | `evals-38f054f63d81-mini-heart` | `evals-90ba698c698e-mini-heart` |

The rollout screen scored TLA deals `380..395` and FDN deals `200..215` on
revision `ede2bc3be2`. All 384 new games replayed with zero truncations and
engine failures. Etude recorded both shared Blackwells as deleted. Estimated
rental costs were USD 1.26 for TLA (`rp-pro6000-s8-a72dc67ac0b8`) and USD
0.94 for FDN (`rp-pro6000-s8-77dbc1b6b270`). RunPod refused the initial FDN
Blackwell request before acquisition and the L40S template was full. The
three FDN shards ran together on the next available Blackwell.

| Horizon | TLA auto | FDN auto | TLA manual | FDN manual |
| --- | --- | --- | --- | --- |
| Depth 12 | `evals-838aaeabecc1-mini-heart` | `evals-310a2c12cd77-mini-heart` | `evals-bf31a28af486` | `evals-e6daa24d6257` |
| End of turn | `evals-a45d4249e295-mini-heart` | `evals-6cd2e0fc21d6-mini-heart` | `evals-6c0685f32458` | `evals-8b7a63234b87` |
| Full turn cycle | `evals-a10038b90413-mini-heart` | `evals-d77059443407-mini-heart` | `evals-37ac7a317dbf` | `evals-fa0549bb99e2` |

The held manual runs are under `search_u1868_meta`.

Confirmation used the same scoring revision as the screen and scheduled 32
deals per set and matchup, TLA `404..435` and FDN `224..255`. All six shards
shared `rp-pro6000-s8-aec2b53db1ea`. The TLA direct duel hit its time limit.
Etude reported 27 completed matches, and the artifact store contained 24
four-leg replay-verified deliveries. The retry used the same frozen revision
and benchmark settings for the eight missing TLA deals. All **768 games**
replayed with zero truncations and zero engine failures. Etude confirmed
both rentals deleted and recorded about USD 0.59 for the first rental and
USD 0.56 for the retry (`rp-pro6000-s8-bb74bd3deb67`). The controller totals
were about USD 2.66 via mini-heart and USD 0.05 via hosted, with zero USD
reserved against the USD 15 experiment cap.

| Confirmation matchup | TLA held run | FDN held run |
| --- | --- | --- |
| Auto vs matched manual | `evals-b6fc570db2b6-mini-heart` | `evals-a827e2b4a35a-mini-heart` |
| Auto vs native-v4 | `evals-2796d08dcb7e-mini-heart` | `evals-a87e886e432e-mini-heart` |
| Raw vs native-v4 | `evals-d6eed02d29d3-mini-heart` | `evals-74ce5cd883c1-mini-heart` |
| Auto vs matched manual, missing deals | `evals-6749637e47fa-mini-heart` | |
