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

**2026-12-04 scoring correction.** The equal-time panel also pairs each arm
against `native-v4` using the same checkpoint as its duels. TLA uses the
`tla-trophy-standing` arena for the Etude environment and player seed
derivation. FDN has its own arena and uses the historical study's
digest-verified pool selection. Both scoring callbacks select Torch CPU with
float32 and a 120-second deadline per leg. Etude uses one scoring process,
with two replay threads, matching the deadline check below. To score locally
after training, run from a study-specific `ETUDE_TRACK_DIR`.

```sh
uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/mtg409/pools-v2/corpus.json \
  experiments/data/mtg540/pools-v1/corpus.json
MANABOT_EVAL_DEVICE=cpu uv run etude eval experiments/tla_scene_encoder_2x2.py \
  --source r2://manabot/jobs
```

## Packed-cost gate

Time ten updates for both encoders with frames on and verify CUDA BF16 parity
in all four layouts before queueing the training grid. Etude makes the eight
full runs available once both finished smoke checkpoints match the digests
recorded after the parity and cost review. Use the packed rate
or an explicit contention allowance. The earlier RTX PRO 6000 benchmark reached
62.4 seconds per update at eight slots and 22.9 seconds solo at USD 2.69/hour
on a different recipe. At that hourly rate and 400 updates, the USD 15
projection threshold allows at most 50.2 warm seconds per update before setup,
smoke and any partial-packing overhead. If the projection exceeds USD 15,
shorten all arms together to 300 updates before changing batch sizes.
[GPU packing benchmark](gpu_packing_bench.md)

## Local admission and replay

The two encoders have 154,560 (GRU) and 413,440 (Transformer and final
LayerNorm) program encoder parameters. The complete policies have 5,062,562
and 5,321,442 parameters with frames off. Frames add 4,320 parameters to each.

The frames-on Transformer smoke used two CPU streams and float32, then
published the raw update 1 checkpoint
`fa6090bae3c432cc6056b6510087c137a732b5cef6b3f7e116b4bc78042539c3`.
It took 74.48 seconds of active training for 407 learner transitions
and 134.11 seconds including setup and publication. Reopening it on a
training deal produced four valid crossed legs and 175 decisions. Command
replay passed all four legs with zero mismatches. The timing fixture had a
240-second cap per leg. No held-out scores inform the predictions.

**2026-12-04 deadline check.** The same checkpoint reopened on training deal
73701 under `tla-trophy-standing` with the production deadline. The Torch/CPU
receipt covered four valid legs in 25.47 seconds end to end. Command replay
verified 174 decisions with zero mismatches. The batch used 64 available game
slots and two replay workers, with four legs active for the single deal.

## Blackwell smoke

Both attempts ran on `rp-pro6000-s8-5c12f36fe9e7` from source
`63a8799333d1` with Torch 2.15.0+cu132. Etude reported six sharing
runs in the completed placements. Both study slots are released.
At the last check, Etude estimated USD 0.53 in total. Final attribution
is pending while the shared rental serves other runs.

The forced FlashAttention gate ran four BF16 cases with five 32-wide heads.
Both Transformer layouts had zero observed log-probability and value
differences before and after fused Adam. GRU with frames on passed with
maximum differences of 0.00003076 for log probabilities and 0.001953125 for
values. GRU with frames off had an initial maximum log-probability difference
of 0.00002038 and a value difference of 0.0026245117, above the 0.002 bound.
That case stopped before Adam. The failed gate ended `tf-frames-smoke@73701`
during setup, before it produced Transformer timing or memory measurements.

`gru-frames-smoke@73701` completed ten updates and 65,576 learner transitions.
Its raw update 10 checkpoint was
`7d2acca2ab887d5563115a4689e7ca4f6c830caca1ea9c67f57d3a08d2adb285`.
Total active training was 182.15 seconds. Warm medians over updates 3–10
were 17.29 seconds per update and 2.72 milliseconds per learner row.
Median collection and learning times were 14.76 and 2.57 seconds. Within
collection, environment stepping and encoding took 0.60 seconds, observation
preparation 2.60 seconds, and policy inference and action selection
10.69 seconds. Maximum sampled RSS was 2.83 GiB and peak Torch-reserved
VRAM was 0.78 GiB. The run recorded zero rejected optimizer steps and
zero nonfinite values. Maximum selected behavior log-ratio was 0.0014603.
The digest-verified game-attempt ledger contains 323 completed attempts and
zero unreadable attempts. On the next Etude check, both runs were still listed
as complete and the study had an estimated USD 0.56 committed. The rental
remained available to other studies, with final attribution pending.

Applying the benchmark's eight-to-six slot timing ratio of 62.4/48.5 to this
GRU smoke yields 22.25 seconds per update using billed sharing as the occupancy
estimate. Eight GRU-speed runs on one
fully packed Blackwell would cost about USD 6.65 for 400 updates, or USD 7.85
with a 15-minute allowance for setup and partial packing and the current
smoke estimate. The Transformer timing and memory measurements are required
for a study-wide projection. The eight-run grid awaits a passing parity gate.

**2026-12-04 GRU precision diagnosis.** The seed-609 diagnostic ran on the same
Blackwell from `3c4fe97d8f` and the pre-change GRU writer `b36ba3779c`
as `scene_gru_diagnostic/stacked@0` and `scene_gru_diagnostic/previous@0`.
At width 160 with frames off and cuDNN TF32 enabled, collection returned
0.015563965 for the worst row and the learner returned 0.012939453 in BF16.
The warm FP32 printing vector for definition 873 differed from the full
learner bank by 0.00001234. A cold bank matched within 0.00000012. Feeding
the warm vectors to the learner reproduced the collection value exactly.
With either bank fixed, the remaining board differences stayed within the
0.002 gate. The first large difference came from BF16 rounding after the
printing vectors entered the board attention projections.

Disabling cuDNN TF32 reduced the warm-to-full printing difference to
0.00000012 or less and gave zero pre-Adam value error for both frame layouts
on both writers at width 160. The BF16 training stage now disables cuDNN
TF32 so packed GRUs run their FP32 recurrence at that precision. A
width-64 control on the stacked writer still differed by one BF16 step
(0.00390625) with TF32 off. The full four-arm gate remains at width 160 and
0.002. Etude estimated USD 0.05 for the two diagnostic runs.

**2026-12-04 Blackwell recheck.** Both timing runs completed ten updates
from `021d2f163827` on `rp-pro6000-s8-2983f5f40590` with two sharing
runs. The Transformer setup passed all four forced-FlashAttention BF16
cases before and after fused Adam in 8.19 seconds. The maximum legal
log-probability error was 0.00001544 and the maximum value error was zero.
Both study slots were released and Etude removed the rental.

| Frames-on encoder | Active training (s) | Learner rows | Warm s/update | Warm ms/row | Warm collection / learner (s) | Peak RSS / VRAM (GiB) | Completed / unreadable games | Max selected log-ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU recheck | 194.80 | 69,276 | 18.47 | 2.68 | 15.42 / 2.93 | 2.85 / 0.66 | 321 / 0 | 0.001257 |
| Transformer | 188.55 | 65,003 | 18.53 | 2.85 | 15.69 / 2.77 | 2.67 / 0.89 | 322 / 0 | 0.002569 |

Warm medians use updates 3–10. Within collection, GRU median environment
stepping and encoding, observation preparation, and policy inference and
selection took 0.77, 2.92, and 10.67 seconds. Transformer took 0.67, 2.39,
and 11.71 seconds. Both runs had zero rejected steps and nonfinite counts.
Completed and unreadable counts come from digest-verified game-attempt ledgers.
The update 10 raw checkpoints are
`3a0910d384264a22d674820d248cb69972633c644953d25041d62c3bf1ae3e02`
for `gru-frames-smoke-recheck@73701` and
`61b964362701453d8c650dae98bba1f11d0e583049cf12f3bbcba530780c149f`
for `tf-frames-smoke@73701`.

**2026-12-04 endpoint decision.** Applying the packing benchmark's
eight-to-two slot ratio (62.4 / 25.0) to the slower warm median gives
46.25 seconds per update. At USD 2.69 per hour, with 15 minutes for setup
and partial packing plus Etude's USD 0.86 estimate for prior smokes and
diagnostics, the eight-run projection is USD 15.36 at update 400 and
USD 11.90 at update 300. The solo-to-eight ratio would project USD 12.85
and 4.46 machine hours including setup at update 300. All arms now end at
update 300 with the same five-hour ceiling. Etude showed zero outstanding
smoke and diagnostic reservations after cleanup.

**2026-12-04 post-merge CUDA gate.** `cuda-gate@73701` ran on
`rp-pro6000-s8-bc6e3604bde7` from `63774dfb3c4d` after PR #742 landed.
All four forced-FlashAttention BF16 cases passed in 6.18 seconds, with a
maximum legal log-probability error of 0.00006193 and a maximum value error
of 0.00097656 before or after fused Adam. The fixture checked a finite
gradient norm, a finite nonzero program gradient and a change in embedding
weights. The run then completed one update in 12.17 seconds of active
training and published raw checkpoint
`bba3029abada7de087613f166e608afd4b1fac921dedeb4aed7c0d5c220a5c72`.
Etude confirmed rental deletion. The admission check uses the two ten-update
timing checkpoint digests above.

**2026-12-04 grid launch.** Etude admitted all eight 300-update runs from
`67a7280ce893` as launch `d750269f1bf1`. Etude reported all eight running on
the same Blackwell, `rp-pro6000-s8-d114a49fa368`. The launcher showed approximately
USD 17.16 committed against the USD 20 cap, including the earlier smokes
and the post-merge gate. Training and billing are in progress.
