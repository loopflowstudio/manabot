# Scene program encoder × card frames on Blackwell

At width 160, depth 8 and five 32-wide heads, how do the packed rotary program
Transformer and explicit card frames change TLA playing strength, zero-shot FDN
transfer, and self-play throughput? The four arms cross GRU and Transformer
with frames off and on. Each arm trains on the same 7,859 closed-decklist TLA
trophy pools with seeds 73701 and 73702. Each uses CUDA BF16, fused Adam,
32 streams, 64-row learner and optimizer batches, and a common 2,000-update
damping horizon referenced to 10,000 updates. Raw weights are published every
50 updates. The candidate endpoint is update 400. Paid smoke and training
together have a USD 20 cap on the shared `rp-pro6000-s8` template.

## Predictions

- For each frame layout, the Transformer will take 1.0–1.2× the GRU's warm
  seconds per update and milliseconds per learner row. A ratio above 1.2 on
  either measure misses the throughput prediction.
- At the common time budget, the Transformer will score 53–58% against its
  frame-matched GRU on TLA. At the equal-update endpoint it will score at least
  2 points higher against `native-v4` on FDN. A TLA score at or below 50% or a
  zero or negative FDN delta refutes the corresponding direction.
- At update 200, frames will add at least 3 points against `native-v4` on TLA
  in both encoder families. A zero or negative per-family delta refutes that
  direction. The endpoint interaction is an estimate with no directional prediction.

Two training seeds give limited evidence about seed variability. Report both
seeds and use whole-deal intervals conditional on those seeds. Shared GPU
occupancy can vary between arms and during their tails. Record placement,
occupancy, elapsed training and warm phases with the equal-update and
equal-time results. The Transformer changes parameter count, receptive field,
initialization, positions and normalization together. The experiment estimates
the effect of the complete encoder.

## Scoring and default decision

The primary result is held-out TLA head-to-head at one active training budget
per seed. Take the shortest endpoint `training_seconds` of the four arms and
use each arm's latest checkpoint at or before that budget. Record its update,
training seconds and unused seconds. TLA uses 64 matched held-out deals.
Early update 200, equal-update endpoint and each endpoint against its own
update 50 provide supporting comparisons. The own-update-50 panel uses the
first 16 deals. FDN zero-shot uses 64 deals from the first 128 playable held-out
pools. Each deal has four crossed seat and deck legs. Count draws as half a
win. Record missing legs, invalid games and failed Command replays by identity
and withhold any affected primary verdict.

Resample whole deals 2,000 times with seed 73792001, sharing the resampled
indices across cells and seeds. Average each deal's four legs before averaging
seeds. Use 95% intervals for reported estimates. At equal update, estimate the
frames interaction against `native-v4` as the Transformer frames delta minus
the GRU frames delta. For FDN, report both card names absent from TLA training
decks and embedding keys rebound to zero at scoring.

The incumbent is GRU with frames off. A challenger must beat it in both seeds
with a pooled paired lower bound above 50% after Bonferroni correction for
three challengers (98.33% intervals). It must have zero numerical rejections
and nonfinite counts, maximum selected behavior log-ratio below 0.2, an
unreadable-game rate below 1%, and complete valid primary replays. Its FDN
endpoint score against `native-v4` must be within 3 points of the incumbent or
higher. If several qualify, use the highest pooled score, choosing the cheaper
per-row arm if their intervals overlap. Otherwise retain the incumbent.

## Packed-cost gate

Time ten updates for both encoders with frames on and verify CUDA BF16 parity
in all four layouts before queueing the training grid. Use the packed rate
or an explicit contention allowance. The earlier RTX PRO 6000 benchmark reached
62.4 seconds per update at eight slots and 22.9 seconds solo at USD 2.69/hour
on a different recipe. At that hourly rate and 400 updates, the USD 15
projection threshold allows at most 50.2 warm seconds per update before setup,
smoke and any partial-packing overhead. If the projection exceeds USD 15,
shorten all arms together to 300 updates before changing batch sizes.
[GPU packing benchmark](gpu_packing_bench.md)
