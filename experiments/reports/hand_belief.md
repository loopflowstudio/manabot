# Conditional opponent hand prediction on closed TLA games

Exploratory local CPU run at `f93f655f2`, with no rental cost. Both seats used
the heuristic policy. Training and evaluation drew from disjoint trophy-pool
splits and reproduced the earlier `75b2ce7a4` journals byte for byte. The fit
used the true opponent deck and viewer-safe pre-action observations, with each
prefix weighted by the root's original hidden hand size. Both held-out controls
kept the true deck, known cards, and physical availability fixed. The shuffled
control substituted an observation from a different game in the same turn
bucket, using another bucket only when there was no eligible observation in
the current one.

The score is multiset negative log likelihood in nats per unknown hand card.
The physical arm uses the multivariate hypergeometric probability. The
predictor sums the mass of all orders with sub-multiset dynamic programming
up to 512 states. The run reports the number of exact roots and bootstraps
paired differences by resampling games.

```sh
uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
uv run python -m experiments.hand_belief live --games 1200 --policy heuristic --steps 2000 --device cpu --held-out-games 96 --seed 0 --out /tmp/hand-belief-pilot
```

## Held-out likelihood

The fit used 18,545 roots from 1,200 completed games and ran 2,000 updates.
The 96 held-out games supplied 1,478 roots and 4,683 unknown hand cards.
Every likelihood was exact. All 1,478 sampled hands materialized and matched
the resulting branch's native hand.

| Turns | Unknown cards | Physical | Predictor | Shuffled | Predictor minus physical (95% interval) |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 4,683 | 2.2233 | 1.9866 | 2.0003 | −0.2367 [−0.2867, −0.1839] |
| 1–3 | 454 | 1.7173 | 1.7324 | 1.7338 | +0.0151 [−0.0025, +0.0333] |
| 4–6 | 619 | 2.0456 | 1.9892 | 2.0045 | −0.0564 [−0.1215, +0.0017] |
| 7+ | 3,610 | 2.3174 | 2.0181 | 2.0331 | −0.2993 [−0.3513, −0.2410] |

The predictor beat shuffled observations by 0.0138 nats per card overall
(paired 95% interval for predictor minus shuffled [−0.0211, −0.0077]).
Most of the improvement over the physical deal survived shuffling within turn
buckets. The paired intervals versus both controls spanned zero in each of
the first two turn buckets. Turn seven onward accounted for 3,610 of the 4,683 hidden
cards and had lower loss than either control.

## Fixed-world demo

```sh
uv run python -m experiments.hand_belief demo --seed 7 --checkpoint /tmp/hand-belief-pilot/opponent-hand-predictor.safetensors
```

The authored TLA opening at seed 7 materialized all three predicted hands.
Each arm ran two playouts per deck and action with a 120-step cap.

| Action | Physical | Predictor |
| --- | ---: | ---: |
| Play land Plains | 0.583 | 0.583 |
| Play land Forest | 0.500 | 0.500 |
| Pass priority | 0.500 | 0.667 |

## Checks and limitations

- The 64-game CPU smoke scored 2.1079 nats per hidden card for the predictor,
  2.2327 for the physical deal and 2.1099 for shuffled observations. All 362
  likelihoods were exact and all 362 sampled hands materialized.
- The full pilot skipped two training roots that exceeded observation capacity
  and encountered none in held-out scoring. It used one training seed,
  heuristic play and an observation space without decision memory.
- Focused tests exercised both decision-memory capture modes, cross-backend
  checkpoint loading and continuation, viewer-safe search and the pinned policy.
