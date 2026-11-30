# Conditional opponent hand prediction on closed TLA games

Exploratory local run at `75b2ce7a4`, with no rental cost. Both seats used the
heuristic policy. Training and evaluation drew from disjoint trophy-pool
splits. The fit used the real opponent deck and viewer-safe pre-action
observations from the game journals. The held-out controls kept the true deck,
known cards, and physical availability fixed. The shuffled control substituted
an observation from a different game in the same turn bucket, using another
bucket only when there was no eligible observation in the current one.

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
| All | 4,683 | 2.2233 | 1.9925 | 2.0033 | −0.2308 [−0.2784, −0.1812] |
| 1–3 | 454 | 1.7173 | 1.7285 | 1.7277 | +0.0112 [−0.0070, +0.0292] |
| 4–6 | 619 | 2.0456 | 1.9906 | 1.9961 | −0.0550 [−0.1056, −0.0114] |
| 7+ | 3,610 | 2.3174 | 2.0260 | 2.0392 | −0.2913 [−0.3443, −0.2348] |

The predictor beat shuffled observations by 0.0108 nats per card overall
(paired 95% interval for predictor minus shuffled [−0.0182, −0.0035]).
Most of the improvement over the physical deal survived shuffling within
turn buckets. The contribution from the original observations was clearest
at turn seven and later. Turns one through three showed no clear gain over
either control.

## Checks and limitations

- The 64-game CPU smoke scored 362 held-out roots with exact likelihoods and
  materialized 362/362 sampled hands. The 4-game MPS smoke materialized 48/48.
  At zero-initialization the predictor's likelihood matched the physical
  deal in tests for ordinary rows and rows carrying decision memory.
- The earlier probe's two `TypeError` instances came from summing the
  mixed integers and strings in the `source_observation` JSON object while
  printing its diagnostics. The same native materializer accepted NumPy and
  Python integer counts in a direct probe.
- The first full attempt reached 66 continuation-relation rows against a
  native limit of 64. The retry skipped two over-capacity training roots and
  encountered none in held-out scoring. The pilot used one training seed
  and the heuristic's sequence of choices.
