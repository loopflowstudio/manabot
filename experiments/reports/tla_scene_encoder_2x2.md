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

The completed study used update 300 and cost USD 5.31. For the scores and
the decision to default to the Transformer with frames off, see the
[endpoint readout](#endpoint-readout) and [interpretation](#what-the-results-support).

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

## Preregistered scoring and historical switch rule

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
with two replay threads, matching the deadline check below. To score these
checkpoints locally, use the engine and catalog built from training revision
`67a7280ce8` and a study-specific `ETUDE_TRACK_DIR`. The later Hobbit catalog
uses different card and token identities.

```sh
uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/mtg409/pools-v2/corpus.json \
  experiments/data/mtg540/pools-v1/corpus.json
export ETUDE_TRACK_DIR="$PWD/.runs/tla-scene-encoder-2x2/track"
export ETUDE_OUTPUT_DIR="$PWD/.runs/tla-scene-encoder-2x2/out"
mkdir -p "$ETUDE_TRACK_DIR" "$ETUDE_OUTPUT_DIR"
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
and the post-merge gate.

**2026-12-05 attempt deadline.** The launcher assigned each queued arm 2,609
seconds including setup. The eight attempts shared one Blackwell, and Etude
sized each attempt at the full USD 2.69/hour rate against its USD 1.95 ceiling.
The worker deadline was 05:38:40 UTC. The rental window ran through 10:09 UTC.
The measured warm rates made 300 updates infeasible in the worker window.
A local call to Etude's group placement
planner with the same eight declarations, price and 15-minute startup allowance
assigned five hours to each arm at USD 1.77 per arm. That calculation models
admission for a single packed submission. It incurred no rental spend.

Etude confirmed deletion of the eight-slot rental at 05:42 UTC on December 5.
The launcher estimated USD 2.13 for the rental and USD 3.42 committed under
the study's USD 20 limit. The separate GRU diagnostic was billed at USD 0.05.
RunPod's final grid charge is pending Etude's billing reconciliation.

## Partial training results

Six runs stopped at the worker deadline. `gru-frames@73701` and
`tf-base@73701` failed with two unreadable games in the latest 100 settled
attempts. Both failures report `unsupported offer PriorityCastSpell` at
`managym/src/scene/choices.rs:2057` on the training revision. That branch
rejects an explicitly routed cast when Scene has no matching exile grant.
The launcher progress count includes the failing step in those two runs.
The table uses completed updates with stored metrics and digest-verified
game-attempt ledgers. Every recorded update has zero rejected steps and
zero nonfinite values. Each arm's lifetime unreadable rate was under 1%,
and the two rolling-window violations still ended their runs.

Both terminal receipts offer `Cast Fire Nation Attacks with granted flashback`.
The digest-verified ledgers are `out/game-attempts/0000.jsonl` in each run's
Etude output. Replaying line 3700 for `gru-frames@73701` (game seed 87460)
and line 2222 for `tf-base@73701` (game seed 85879) reaches the identical
retained decision frame and reproduces the recorded error. This was a
diagnostic replay on the later local engine, with the runtime identity
override. All nine unreadable receipts in those two ledgers contain a
granted-flashback offer and report the same projection error.

| Run | Updates | Active training (s) | Warm s/update | Warm ms/row | Peak RSS / VRAM (GiB) | Completed / unreadable games | Max selected log-ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gru-base@73701` | 143 | 2337.88 | 15.65 | 2.95 | 2.95 / 1.13 | 4,768 / 1 | 0.033699 |
| `gru-base@73702` | 120 | 2339.43 | 19.36 | 3.22 | 2.89 / 0.82 | 3,969 / 3 | 0.031055 |
| `gru-frames@73701` | 110 | 1548.60 | 13.85 | 2.82 | 2.95 / 1.01 | 3,696 / 4 | 0.030730 |
| `gru-frames@73702` | 145 | 2326.77 | 15.57 | 3.06 | 2.95 / 0.91 | 4,881 / 6 | 0.030525 |
| `tf-base@73701` | 67 | 1108.50 | 16.18 | 3.03 | 2.81 / 1.37 | 2,217 / 5 | 0.016146 |
| `tf-base@73702` | 124 | 2330.85 | 18.11 | 3.30 | 2.76 / 1.18 | 4,121 / 6 | 0.031774 |
| `tf-frames@73701` | 123 | 2327.88 | 18.29 | 3.26 | 2.81 / 1.37 | 4,075 / 5 | 0.016697 |
| `tf-frames@73702` | 137 | 2354.99 | 16.78 | 3.14 | 2.77 / 1.22 | 4,562 / 2 | 0.017852 |

Warm timings use updates 3 through each run's last completed update. The
Transformer took 0.94–1.32× GRU seconds per update across matched seeds and
frame layouts, and 1.02–1.16× milliseconds per learner row. Frames-on seed
73701 exceeded the 1.2× seconds-per-update prediction on these partial runs.
The arms reached different updates and spent part of their runs at different
occupancies.

| Run | Decisions/update | Learner rows/update | Optimizer exposures/update | Warm collection / learner (s) | Warm stepping and encoding / preparation / inference and selection (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gru-base@73701` | 5,415 | 5,415 | 1,354 | 12.90 / 2.64 | 0.55 / 2.26 / 9.35 |
| `gru-base@73702` | 6,023 | 6,020 | 1,505 | 16.18 / 2.94 | 0.64 / 2.71 / 11.70 |
| `gru-frames@73701` | 4,920 | 4,916 | 1,229 | 11.51 / 2.35 | 0.46 / 2.15 / 8.02 |
| `gru-frames@73702` | 5,194 | 5,189 | 1,298 | 13.10 / 2.59 | 0.53 / 2.46 / 9.31 |
| `tf-base@73701` | 5,438 | 5,432 | 1,358 | 13.47 / 2.61 | 0.49 / 1.96 / 10.35 |
| `tf-base@73702` | 5,634 | 5,628 | 1,407 | 15.19 / 2.93 | 0.53 / 2.23 / 11.57 |
| `tf-frames@73701` | 5,777 | 5,770 | 1,443 | 15.40 / 2.93 | 0.55 / 2.42 / 11.62 |
| `tf-frames@73702` | 5,321 | 5,320 | 1,330 | 13.92 / 2.73 | 0.51 / 2.24 / 10.40 |

### Retained raw checkpoints

Each run delivered update 50, and seven delivered update 100. The archived
Etude checkpoint records supply the active training clock and SHA-256 pins.
Both seeds lack the update-200 and update-300 panels required by the scoring
declaration. The prespecified equal-time budget also requires the four update-300
checkpoints for each seed. TLA and FDN strength, bootstrap intervals, and the
default decision therefore remain pending.

| Run | Update | Active training (s) | Raw checkpoint SHA-256 |
| --- | ---: | ---: | --- |
| `gru-base@73701` | 50 | 756.03 | `73602277a11881d3fd0427fca8cf4057c64858e86778b266319f61ca0f759539` |
| `gru-base@73701` | 100 | 1709.98 | `a513affa049be12318f3f2dd5279db13406026ab24de94fed3a6ce045b62d8bf` |
| `gru-base@73702` | 50 | 809.38 | `82b389ab73d8ca9031c01c086c4ac02b5f39a0b3c8e8d9cd2d438f26d1209f25` |
| `gru-base@73702` | 100 | 1909.68 | `2eab7ce0c74219424ad8dfc26dbaa7f4b53c81ec941d2f78724fb7791f7da51f` |
| `gru-frames@73701` | 50 | 704.83 | `3a8a977d93d3e5429d6dce88e0aead1bd7b8172920ec376435603d874c35196b` |
| `gru-frames@73701` | 100 | 1389.10 | `84626ed8eb0a138d399893cf65ef65bed8cbb291508c8d8dfade9cb107404c85` |
| `gru-frames@73702` | 50 | 770.88 | `8436c9dccb1e1291d36833f4e30e2886e8721f4e31b602d10c9ec597419e40e9` |
| `gru-frames@73702` | 100 | 1607.32 | `dcb2edb79216f30d966a583df2575e1534234266cc738b31f67d4d091a506619` |
| `tf-base@73701` | 50 | 848.66 | `68ad94b46a5a8a9d5117db497dc9ae1c5e30add3748ec1639d1d73369aa71366` |
| `tf-base@73702` | 50 | 906.15 | `09c4a349dcb991912d855fbc0edc1e79018a2f397c6dcbe6c50aeec2127bcb5e` |
| `tf-base@73702` | 100 | 1918.22 | `2b3cea4c6572460da2aa5400d276f6021338a33fc60c7a4887b8bf3fd0d2f3f7` |
| `tf-frames@73701` | 50 | 915.14 | `6824083921342198050b73a31738c959db4b70ee3e6308cbc4977ae30ae42ffe` |
| `tf-frames@73701` | 100 | 1856.60 | `b31f5ee6150c5cd39ec58450e199cef757a8bfba0e8d130f4e3e1b7ea4cf366b` |
| `tf-frames@73702` | 50 | 855.16 | `a49678e59529ba795b6e50eff06b35871972ff27d471a245ca57bcaab8f0ddc0` |
| `tf-frames@73702` | 100 | 1707.95 | `2a6a33231f9a46f383cdc11766800f4632bfdc6f457b25d09dca990bb7d09ece` |

Etude retained a rolling save for each arm, including optimizer and sampling
state. The save for `tf-base@73701` precedes its last completed update by
12 updates. The two failed runs also retain their game-attempt histories,
which seed the unreadable guard when a run resumes.

| Run | Saved update | State manifest SHA-256 |
| --- | ---: | --- |
| `gru-base@73701` | 143 | `8acc4b5ee6a01e876c95a2efdc04125e69f8fccbe9bb5a26e0923e24ead58dfc` |
| `gru-base@73702` | 120 | `11b9e9c9dd4f25bf912cec92552c5e32b9f7f16fafcd635ff1fdb7ea0f421098` |
| `gru-frames@73701` | 110 | `976ee9b8ac34030bd19ac4a42613da2822fe2f46097830e7d19e6e992796d033` |
| `gru-frames@73702` | 145 | `015066fdb7dde6373408a938f806ea4228078360aadb0b9941b286275646b090` |
| `tf-base@73701` | 55 | `a1ac778b21cff8d0fb69a935e6fa1cb94d2d917e1302adf3537a412002305e2d` |
| `tf-base@73702` | 124 | `bd9089c49b84fb9dc06e4bc5022b0a381b7ddb77a78c319c6c37da36c29ebf25` |
| `tf-frames@73701` | 123 | `21eb800c5c4fe406c6dce0d5912de1bf040fa0b932b561e52a4ad9ce5b9afcf4` |
| `tf-frames@73702` | 137 | `1104d19b0c3bbcf73b859bbe849b69923307ba1e7997b9716f2bc6bf429c2e4d` |

## Corrected cohort

The original eight ledgers contain 32 unreadable receipts. All eight ledger
digests were checked against Etude. In 31 frames the native decision offered
granted flashback. The remaining frame, `gru-base@73701` line 193 (game
seed 83899), offered two cards for an exile-from-hand payment and lacked the
Scene token for that obligation. The repaired writer prices the chosen cast
route and recognizes the exile payment. The new jobs use a `cast-pricing`
suffix under the same experiment ceiling. Scoring selects those job names
and uses the original arm labels in the frozen panels.

On the synced engine, 26 prefixes reached their exact retained frame and
projected every native offer in both layouts. Six prefixes diverged at an
earlier native action index, so their original failure classification comes
from the stored frame. The three targeted receipts at seeds 83899, 85879 and
87460 reached their exact frames and agreed on the next-state digest for both
offers through native stepping and Command. Across all matching appearances
of those seeds, 24 native and Command branch pairs agreed. The Iroh oracle
projected both Inspiration from Beyond prices and one Revenge of the Rats
price in both layouts.

Etude's settled study total is USD 2.40, and the original grid rental
`rp-pro6000-s8-d114a49fa368` is deleted with USD 1.0434 billed. The separate
diagnostic settled at USD 0.05. A read-only group quote for the corrected
cohort's placement settings offered one eight-slot Blackwell at USD 2.69/h,
USD 1.7653125 per worker for the five-hour budget plus setup, with no waiting
workers. A separate quote packed both timing smokes on the same template for
USD 2.69 total. The depth-8 gate runs in each timing smoke's setup and measures
legal log-probabilities and critic values across cold, partial and warm caches,
with the same 16 rows and a regrouped five-row learner batch before and after
fused Adam.

Launch `96bae50f6d8d` ran both smokes from `b04e36250e`. Both workers passed the
four Blackwell cases and reported identical maxima across the 12 comparisons
per arm. The largest critic difference came from the frames-off Transformer
after fused Adam with the five-row learner group.

| Arm | Max legal log-probability difference | Max critic difference |
| --- | ---: | ---: |
| GRU, frames off | 0.00003564 | 0.00065398 |
| GRU, frames on | 0.00004041 | 0.00069094 |
| Transformer, frames off | 0.00007391 | 0.00185013 |
| Transformer, frames on | 0.00004601 | 0.00023365 |

| Frames-on encoder | Active training (s) | Learner rows | Warm s/update | Warm ms/row | Warm collection / learner (s) | Peak RSS / VRAM (GiB) | Completed / unreadable | Max selected log-ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GRU | 123.50 | 68,517 | 11.37 | 1.77 | 9.39 / 2.00 | 2.82 / 0.67 | 323 / 0 | 0.003090 |
| Transformer | 121.46 | 65,287 | 10.98 | 1.70 | 9.07 / 1.88 | 2.83 / 0.76 | 320 / 0 | 0.000613 |

Both smokes completed ten updates with zero rejected steps and nonfinite
values. Warm medians use updates 3–10 while two workers share the GPU. The
original eight-slot runs reached up to 19.36 warm seconds per update. That
rate calls for 5,808 seconds of active training at 300 updates, which fits
the five-hour worker allocation with room for setup and delivery.

The GRU's warm collection medians for environment stepping and encoding,
observation preparation, and inference and selection were 0.34, 1.34 and
7.18 seconds. The Transformer's corresponding medians were 0.32, 1.13 and
6.98 seconds. The smoke ledgers have SHA-256 prefixes `271727bfc130` and
`6879942a893d` in that order.

The downloaded raw update-10 checkpoints matched their Etude SHA-256 records.

| Job | SHA-256 |
| --- | --- |
| `gru-frames-cast-pricing-smoke` | `d258a741d7d91cbb18a17b8bdb7d4103d951ed7c836d300c9ee9d145624a8a28` |
| `tf-frames-cast-pricing-smoke` | `0f3a91dc4f02d52c07c0105c3166c22da29ab1a6fa72c1e17ab4e931f5164b6d` |

Etude confirmed deletion of `rp-pro6000-s8-11a1035a1b89` at 07:02 UTC on
December 5 and estimated USD 0.21 for the rental. The longest quoted corrected
grid costs USD 14.1225 at USD 2.69/h. This plus the entire USD 2.69 smoke
quote and USD 2.45 settled prior spend fits the USD 20 study ceiling.

The first corrected grid submission, `61ba1f6a01fe`, expired during its
five-minute preparation reservation while Etude was freezing the same Git
revision for eight jobs. It incurred no rental spend. The retry froze the
common source before reserving placement. The live quote put every job with
seven peers and no waiting jobs at USD 1.7653125 each.

Launch `f7dfdce6a9a8` admitted both seeds of all four arms from `4a110290c2`
on `rp-pro6000-s8-2d0e0fe71f86`. The launcher allocated 18,000 seconds per
worker at 07:17:23 UTC on December 5. The worker deadlines fall between
12:17:32 and 12:17:41 UTC, five hours after each worker started.
At 07:28 UTC all eight workers were still running and had reported updates
20–29. Etude estimated USD 18.18 committed against the USD 20 limit. R2 had
delivered update 0 for every arm and seed, and Etude's scoring discovery
found zero eligible panels and zero eval runs. Updates 200 and 300 and the
settled bill are pending.

For these checkpoints, score with the engine and catalog from `4a110290c2`.
The preflight used card digest
`cabcaa824d239809b672dc89a264a8cbca038598be0c3f1d9fcf560c8d7e75ae`.
Both corpus files matched the artifact manifest. The runtime admitted 64
held-out deals in each format, and 257 of 262 FDN main-deck card names were
absent from the TLA training mains. The number of embedding keys rebound to
zero is measured when the scoring checkpoints open.

Once the checkpoints arrive, use the locked Etude SDK for the zero-cost CPU
scorer. Give it its own Etude home so it can read the R2 deliveries without
opening the shared launcher's newer database.

```sh
study_dir="$PWD/.runs/tla-scene-encoder-2x2"
mkdir -p "$study_dir/track" "$study_dir/out"
doppler run --project manabot --config prd -- env \
  ETUDE_HOME="$study_dir/etude-home" \
  ETUDE_TRACK_DIR="$study_dir/track" \
  ETUDE_OUTPUT_DIR="$study_dir/out" \
  MANABOT_EVAL_DEVICE=cpu \
  uv run --no-sync etude eval experiments/tla_scene_encoder_2x2.py \
    --source r2://manabot/jobs
```

In the 07:44 UTC R2 readout, all eight corrected workers had delivered raw
update 100. The delivered metric histories reached updates 106–130 with zero
rejected steps and nonfinite values. The largest selected behavior log-ratio
was 0.0311. Warm collection and learning took 9.10–10.84 seconds per update
across the eight workers. Final unreadable rates and settled spend still
require terminal deliveries. No update-200 or update-300 panel was eligible
at this observation.

The corrected update-10 checkpoints also reopened in Torch CPU float32. A
Transformer versus GRU TLA deal replayed 582 Command decisions over four
valid legs. A Transformer versus `native-v4` FDN deal replayed 175 decisions
over four valid legs. Both were scorer checks in a separate Etude track using
the pinned timing artifacts.

Local verification started at `4552a25ca8` and included the synced `0.3.2`
engine. The dev extension rebuilt in 248 seconds. Seven native Scene tests
and the TLA Iroh oracle passed. The retained-frame replay took 15.10 seconds.
The CPU collection, update, checkpoint resume and replay checks passed six
cases in 43.07 seconds. The public API matched, and 52 package-boundary tests
passed in 85.92 seconds. The Scene model checks passed 58 cases after the
Smaug fixture was updated to assert the explicit cast price. All three
cohort and scoring declaration tests passed in 70.16 seconds. The scoped
diff verifier reached the engine fixtures and was stopped before the broad
card and rules suites. All 16 selected engine fixture cases passed across
that run and the directed rerun. CI covers the remaining verifier selection.

## Corrected training endpoint

All eight `cast-pricing` workers finished update 300 on the shared Blackwell.
The terminal metric histories contain every update from 1 through 300, zero
rejected optimizer steps and zero nonfinite counts. The largest selected
behavior log-ratio was 0.039094, below the 0.2 guard. The eight game-attempt
ledgers matched their Etude SHA-256 receipts and contain 80,360 completed
games with zero unreadable attempts.

The Transformer's ratio of seed-mean warm medians to GRU's was 1.045× in
seconds per update and 1.056× in milliseconds per learner row with frames
off. With frames on, it was 1.075× and 1.086× respectively. Both layouts met
the 1.0–1.2× prediction. The placement started with eight workers sharing
one GPU. As workers finished, occupancy fell for the remaining workers.

Warm medians use updates 3–300. Active seconds at update 300 are the
cumulative collection and learning clock. The three collection phases are
environment stepping and encoding, observation preparation, and inference
and action selection. Memory columns are peak RSS and Torch-reserved VRAM.

| Arm and seed | Active s | Learner rows | Warm s/update | Warm ms/row | Collection / learning s | Collection phases s | RSS / VRAM GiB | Completed games | Max log-ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gru-base@73701` | 3,061.11 | 1,587,221 | 9.92 | 1.906 | 8.08 / 1.86 | 0.32 / 1.12 / 6.14 | 2.99 / 1.17 | 10,034 | 0.039094 |
| `gru-base@73702` | 2,937.18 | 1,523,186 | 9.57 | 1.898 | 7.75 / 1.82 | 0.31 / 1.10 / 5.85 | 2.97 / 0.80 | 10,040 | 0.031789 |
| `gru-frames@73701` | 3,337.30 | 1,670,834 | 10.57 | 1.968 | 8.57 / 1.97 | 0.34 / 1.16 / 6.45 | 3.07 / 1.04 | 10,031 | 0.034766 |
| `gru-frames@73702` | 2,776.34 | 1,505,743 | 9.09 | 1.838 | 7.37 / 1.73 | 0.29 / 1.06 / 5.56 | 2.98 / 0.89 | 10,065 | 0.034619 |
| `tf-base@73701` | 3,181.04 | 1,512,221 | 10.31 | 2.069 | 8.55 / 1.77 | 0.32 / 0.98 / 6.74 | 2.98 / 1.61 | 10,104 | 0.032950 |
| `tf-base@73702` | 3,123.23 | 1,579,795 | 10.06 | 1.948 | 8.30 / 1.78 | 0.33 / 0.99 / 6.49 | 2.96 / 1.24 | 10,015 | 0.027457 |
| `tf-frames@73701` | 3,113.85 | 1,487,955 | 10.19 | 2.067 | 8.37 / 1.80 | 0.31 / 0.95 / 6.62 | 3.00 / 1.34 | 10,062 | 0.030052 |
| `tf-frames@73702` | 3,347.76 | 1,603,638 | 10.94 | 2.066 | 9.07 / 1.86 | 0.33 / 1.06 / 7.14 | 2.99 / 1.05 | 10,009 | 0.030042 |

Etude confirmed deletion of `rp-pro6000-s8-2d0e0fe71f86` at 08:19 UTC on
December 5 and reported USD 2.7570 billed for that rental. At 15:32 UTC,
Etude reported USD 5.31 settled for the study against the USD 20 cap, with
no outstanding estimate or reservation. The CPU scoring panels add no
rental spend.

| Arm and seed | Raw u200 SHA-256 | Raw u300 SHA-256 |
| --- | --- | --- |
| `gru-base@73701` | `704e377a0812db3226f425fa3775b1f530f5decfaed340cf7d0e5db809d73ac7` | `88978d0f12ca7298b4540cecf683401949b6d2f4c4a301fcd38d66c457078677` |
| `gru-base@73702` | `f58abb80499845a26e354beac72a6681d186b7bdb6eacb5da50e2d5c27fa7cfd` | `5690e69c5df96b2aea59a6e9a3b13e639851a2b2008935e49174885030a69944` |
| `gru-frames@73701` | `a96ba076a4bd4da5bf24ecdc82c9ef2b4004695921194e8a5e577c36eeef884c` | `9a8cadf326a3b119a20751ddbf8713ebc2ffe02af2b10def2de67026a337ff20` |
| `gru-frames@73702` | `d7badc00f1de074b63749c11f1ba89abb68ba7df71b1d86cc6696687b4774d6a` | `d241bad7edf78017764ff0c4ba0e4944874b6d93c2123ff399ab44a7a09c1926` |
| `tf-base@73701` | `98e2dd807c3ae1da96dfd7b4fb709e27b0721eae15e0ee2c2979e1448c818cd3` | `822d0857adefa6f2ac1fbc2e565d68d5cced8c646d3d800351893a06cb32696b` |
| `tf-base@73702` | `465a48228a1812797b22b63aeeab5b91b53c0cea47886ee4d935cb12e617070d` | `7d6b7416c63c3207e3c62d76e585b71e41e07a59a49a24a4d117b52916832123` |
| `tf-frames@73701` | `c37dc5c472474920adfc45c80da3cd5d13d0769570e090eb5545ce57f56309bb` | `f0d53e2a2b31626efab727ad8151fcf071d09b71ffa8f1b8981a3db9d6e977fa` |
| `tf-frames@73702` | `a56f4cafba17c650df742dec0175c6ce7a9b576efe8fbe945ed4cb41ada51222` | `20c611d98a63a93248d4e2603613aa480f9a797399ee9383b113bad8ff25990b` |

### Equal-time checkpoint selection

The two common budgets are 3,061.11 seconds for seed 73701 and 2,776.34
seconds for seed 73702. The latest raw checkpoint at or before each budget
is used for every equal-time pairing. All eight endpoint policies have
zero vocabulary keys rebound to zero for FDN scoring.

| Arm and seed | Update | Active s | Unused s |
| --- | ---: | ---: | ---: |
| `gru-base@73701` | 300 | 3,061.11 | 0.00 |
| `gru-frames@73701` | 250 | 2,648.74 | 412.37 |
| `tf-base@73701` | 250 | 2,684.17 | 376.94 |
| `tf-frames@73701` | 250 | 2,583.55 | 477.57 |
| `gru-base@73702` | 250 | 2,459.80 | 316.53 |
| `gru-frames@73702` | 300 | 2,776.34 | 0.00 |
| `tf-base@73702` | 250 | 2,635.23 | 141.11 |
| `tf-frames@73702` | 250 | 2,743.65 | 32.69 |

## Held-out TLA at update 200

Frames fell short of the predicted 3-point gain against `native-v4` for
both encoders. The pooled change was −0.20 points for GRU and +0.98 points
for Transformer. Each interval includes zero and the predicted 3-point gain.
The Transformer scored about 49% against its frame-matched GRU in both
layouts at this update. The primary equal-time comparisons use the later
checkpoints selected above.

The earlier w64l2 GRU trial also kept frames opt-in. It found an early gain
against the frames-off layout that did not persist at its endpoint.
[Earlier Scene card-frames study](tla-scene-object-stats.md)

The two Etude deliveries `tla-scene-encoder-2x2-early-df1e60650869` and
`tla-scene-encoder-2x2-early-54219367100f` together cover all 1,024 scheduled
deals and 4,096 valid Command-replayed legs. The first pass sealed 52 deals
with one worker. The second pass reused those deals and played the remaining
972 with four workers in 3,472 seconds. Both deliveries record Torch CPU.
Score columns give percentages for the first listed policy, with 95%
whole-deal intervals in brackets. Frames deltas are in percentage points.

| Comparison | Seed 73701 | Seed 73702 | Pooled |
| --- | ---: | ---: | ---: |
| Transformer vs GRU, frames off | 47.27 [43.36, 51.56] | 50.78 [46.08, 55.47] | 49.02 [45.90, 52.15] |
| Transformer vs GRU, frames on | 48.44 [42.97, 53.91] | 50.39 [44.92, 55.48] | 49.41 [45.70, 52.93] |
| GRU frames on vs off | 51.95 [47.27, 57.03] | 48.83 [44.14, 53.92] | 50.39 [46.88, 54.10] |
| Transformer frames on vs off | 47.27 [41.80, 51.95] | 47.66 [42.97, 52.74] | 47.46 [43.75, 51.37] |
| GRU frames off vs `native-v4` | 16.80 [12.50, 21.48] | 18.36 [14.06, 22.66] | 17.58 [13.67, 21.48] |
| GRU frames on vs `native-v4` | 17.19 [11.72, 22.66] | 17.58 [13.28, 22.27] | 17.38 [12.89, 22.07] |
| Transformer frames off vs `native-v4` | 19.53 [14.84, 24.22] | 14.84 [10.55, 19.14] | 17.19 [13.48, 21.29] |
| Transformer frames on vs `native-v4` | 17.19 [13.28, 21.48] | 19.14 [14.45, 24.22] | 18.16 [14.45, 22.07] |
| GRU frames delta vs `native-v4` | +0.39 [−5.08, 5.86] | −0.78 [−5.08, 3.12] | −0.20 [−3.91, 3.71] |
| Transformer frames delta vs `native-v4` | −2.34 [−7.03, 2.34] | +4.30 [−0.39, 8.98] | +0.98 [−2.54, 4.49] |

## Endpoint scoring stopped at the frozen deadline

The equal-time panel scored 1,022 of 1,280 scheduled deals. Another 257 were
undelivered and one delivered deal had no valid score. TLA deal 40939, leg 2,
of `gru-frames@73702` versus
`native-v4` reached the 120-second per-leg deadline without finishing. The
same match (`96a7555e0ac4b662823a01316c9727a279279c52b2f5d655c33e7b12fa1af67f`)
supplies both equal-time and equal-update at this checkpoint. The other
three legs finished in every attempt. Command replay verified all four legs
each time, including the interrupted prefix. Each retry matched the original
action indices and native digests for every shared decision.

| Etude delivery | Scoring execution | Leg 2 seconds | Decisions before timeout |
| --- | --- | ---: | ---: |
| `tla-scene-encoder-2x2-equal-time-82b67eed88b7` | Four endpoint workers | 121.22 | 526 |
| `tla-scene-encoder-2x2-recovery-tla-40939` | Single-deal retry during endpoint scoring | 121.27 | 415 |
| `tla-scene-encoder-2x2-recovery-tla-40939-alone` | Single-deal retry after stopping the endpoint workers | 124.36 | 531 |

Scoring stopped with the deadline, arena, checkpoint and deal unchanged.
The remaining equal-time, equal-update and own-update-50 TLA scores and the
FDN panel were incomplete at that stop. The readout counted one invalid deal
in two panels and 2,689 missing scheduled entries. The frozen rule withheld promotion at
this readout. The study had established training health and packed throughput
but had not settled the endpoint strength or transfer claims.

**2026-12-05 scoring amendment, before resumed play.** Remaining TLA
endpoint, FDN and own-update-50 deals have a 300-second per-leg limit in a
separate Etude environment for each arena. The original 120-second scores
remain in use only for complete, replay-verified four-leg deals. The
amendment keeps the writer engine and catalog, the original checkpoint and
deal identities, crossed seats, player seeds, Torch CPU float32 and the
Command cap. A 300-second timeout remains an unscored deal, not a draw.

### The 300-second probe also timed out

Deal 40939 used the same checkpoint, player seeds, Command cap and native
engine bytes in Etude run `tla-scene-encoder-2x2-equal-time-300s-4a2b5e2131c6`.
Three legs finished. Leg 2 timed out at 309.34 measured gameplay seconds
after 527 decisions. Every shared action index and state digest matched the
531-decision prefix from the last 120-second attempt. Command replay verified
all four recordings, including the interrupted leg, with 772 decisions and
zero mismatches. The valid replay of an interrupted game does not score it.

The amended TLA environment is
`fd38c3ffea09b2affffd854d76134eb9400e9d0fb4b4190850c13519706c7e96`.
The two TLA occurrences of 40939 stay unscored. The affected
`gru-frames@73702` cells against `native-v4` and any paired contrasts
that depend on them, including the pooled equal-update frames interaction,
are unavailable. The same match key in FDN is a separate arena and does
not inherit the timeout. Accepting the TLA exception remains a ship-review
decision. No additional GPU was rented.

## Endpoint readout

The Etude page shows training curves only. The strength tables here come
from the study's [complete-deal reader](../../.lf/scratch/mtg-737/read_comparison.py).
An entry is one scheduled deal in one comparison and seed. It counts only
after all four legs score and pass Command replay. One delivered deal can
supply more than one panel in the same arena. The readout records its Etude
run and environment for each scored entry in `score_deliveries` and the leg
failures for unscored entries in `unscored_deals`. Fetch the sealed JSON from
the repository root with the [team's R2 credentials](../README.md#data).

```sh
uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/tla-scene-encoder-2x2/readout-300s.json
```

A comparison with an unscored deal has no estimate for that seed, and pooling
requires both seeds. Scores are percentages for the first policy, with 95%
whole-deal intervals unless marked otherwise. Contrasts are in percentage
points.

| Panel | Scored / scheduled entries | Supplying environment (entry count) |
| --- | ---: | --- |
| TLA at update 200 | 1,024/1,024 | `2d1de77aca35d292bada7a1386db1c6766bd2e962133182a1fa6ca007863ace7` (1,024) |
| TLA at equal training time | 1,279/1,280 | `2d1de77aca35d292bada7a1386db1c6766bd2e962133182a1fa6ca007863ace7` (1,022)<br>`fd38c3ffea09b2affffd854d76134eb9400e9d0fb4b4190850c13519706c7e96` (257) |
| TLA at update 300 | 1,279/1,280 | `2d1de77aca35d292bada7a1386db1c6766bd2e962133182a1fa6ca007863ace7` (127)<br>`fd38c3ffea09b2affffd854d76134eb9400e9d0fb4b4190850c13519706c7e96` (1,152) |
| FDN zero-shot at update 300 | 1,152/1,152 | `37398876753b9c1ab4321d2864e07729ab80c91f395b13bd3913b00f7d77c9ed` (1,152) |
| TLA at update 300 vs own update 50 | 128/128 | `fd38c3ffea09b2affffd854d76134eb9400e9d0fb4b4190850c13519706c7e96` (128) |

### TLA at equal training time

| Comparison | Seed 73701 | Seed 73702 | Pooled |
| --- | ---: | ---: | ---: |
| `tf-frames` vs `tf-base` | 48.83 [44.52, 53.12] | 46.09 [42.19, 50.00] | 47.46 [44.53, 50.40] |
| `tf-frames` vs `gru-frames` | 51.17 [46.09, 56.25] | 54.69 [49.61, 59.38] | 52.93 [49.41, 56.45] |
| `tf-frames` vs `gru-base` | 51.17 [46.48, 55.87] | 47.66 [43.36, 51.95] | 49.41 [45.90, 52.93] |
| `tf-base` vs `gru-frames` | 53.12 [48.83, 57.81] | 52.73 [48.44, 57.03] | 52.93 [49.41, 56.45] |
| `tf-base` vs `gru-base` | 50.39 [45.70, 55.08] | 48.83 [43.75, 53.52] | 49.61 [46.48, 52.54] |
| `gru-frames` vs `gru-base` | 46.88 [42.19, 51.95] | 46.48 [41.80, 51.17] | 46.68 [43.16, 50.00] |
| `gru-base` vs `native-v4` | 18.36 [14.06, 23.05] | 17.58 [13.28, 22.27] | 17.97 [14.06, 22.07] |
| `gru-frames` vs `native-v4` | 17.58 [13.67, 21.88] | Unavailable (63/64) | Unavailable |
| `tf-base` vs `native-v4` | 23.83 [18.75, 29.30] | 19.14 [14.06, 24.22] | 21.48 [16.99, 26.37] |
| `tf-frames` vs `native-v4` | 19.53 [14.84, 24.22] | 19.53 [14.84, 24.61] | 19.53 [15.62, 24.02] |
| Transformer − GRU vs native-v4, frames off (pp) | +5.47 [0.00, 10.56] | +1.56 [−3.12, 6.25] | +3.52 [−0.20, 7.43] |
| Transformer − GRU vs native-v4, frames on (pp) | +1.95 [−3.12, 6.64] | Unavailable | Unavailable |

### TLA at update 300

| Comparison | Seed 73701 | Seed 73702 | Pooled |
| --- | ---: | ---: | ---: |
| `tf-frames` vs `tf-base` | 44.53 [39.84, 49.22] | 48.44 [43.36, 53.52] | 46.48 [42.97, 49.80] |
| `tf-frames` vs `gru-frames` | 46.88 [42.58, 50.78] | 49.22 [44.14, 54.30] | 48.05 [44.92, 51.17] |
| `tf-frames` vs `gru-base` | 53.12 [48.44, 57.81] | 52.34 [47.66, 56.64] | 52.73 [49.02, 56.05] |
| `tf-base` vs `gru-frames` | 51.95 [47.27, 56.64] | 49.22 [44.53, 53.91] | 50.59 [47.26, 53.91] |
| `tf-base` vs `gru-base` | 50.78 [46.88, 55.08] | 52.73 [48.05, 57.42] | 51.76 [48.44, 54.88] |
| `gru-frames` vs `gru-base` | 53.91 [48.05, 59.77] | 49.61 [44.14, 55.08] | 51.76 [48.05, 55.86] |
| `gru-base` vs `native-v4` | 18.36 [14.06, 23.05] | 18.75 [14.06, 23.44] | 18.55 [14.65, 22.66] |
| `gru-frames` vs `native-v4` | 24.61 [19.91, 29.69] | Unavailable (63/64) | Unavailable |
| `tf-base` vs `native-v4` | 23.44 [18.75, 28.52] | 19.92 [15.23, 25.00] | 21.68 [17.77, 25.59] |
| `tf-frames` vs `native-v4` | 21.88 [16.80, 26.95] | 20.31 [15.23, 25.78] | 21.09 [16.80, 25.59] |
| Frames × Transformer vs native-v4 (pp) | −7.81 [−14.84, −1.56] | Unavailable | Unavailable |

### FDN zero-shot at update 300

| Comparison | Seed 73701 | Seed 73702 | Pooled |
| --- | ---: | ---: | ---: |
| `tf-base` vs `gru-base` | 53.12 [48.83, 57.81] | 51.95 [47.26, 56.64] | 52.54 [49.02, 56.05] |
| `tf-frames` vs `gru-frames` | 47.27 [42.97, 51.57] | 46.48 [42.19, 50.78] | 46.88 [43.75, 50.00] |
| `gru-frames` vs `gru-base` | 49.22 [44.92, 53.52] | 53.52 [48.83, 57.82] | 51.37 [48.24, 54.49] |
| `tf-frames` vs `tf-base` | 50.39 [45.70, 54.69] | 49.02 [44.14, 53.71] | 49.71 [46.48, 52.83] |
| `tf-frames` vs `gru-base` | 49.22 [44.92, 53.52] | 48.44 [43.75, 52.73] | 48.83 [45.51, 52.15] |
| `gru-base` vs `native-v4` | 22.27 [17.19, 26.95] | 23.83 [18.75, 29.30] | 23.05 [18.95, 26.95] |
| `gru-frames` vs `native-v4` | 26.56 [21.48, 31.64] | 28.12 [23.44, 32.81] | 27.34 [23.24, 31.25] |
| `tf-base` vs `native-v4` | 25.39 [20.70, 29.69] | 25.39 [20.70, 30.08] | 25.39 [21.48, 29.30] |
| `tf-frames` vs `native-v4` | 20.70 [16.02, 25.39] | 23.44 [18.75, 27.73] | 22.07 [18.36, 25.98] |
| Transformer − GRU vs native-v4, frames off (pp) | +3.12 [−1.95, 8.20] | +1.56 [−4.69, 7.81] | +2.34 [−1.56, 6.05] |
| Transformer − GRU vs native-v4, frames on (pp) | −5.86 [−11.72, 0.39] | −4.69 [−10.16, 0.78] | −5.27 [−9.18, −1.56] |

### TLA at update 300 vs own update 50

| Comparison | Seed 73701 | Seed 73702 | Pooled |
| --- | ---: | ---: | ---: |
| `gru-base` | 64.06 [56.25, 71.88] | 81.25 [68.75, 92.19] | 72.66 [64.84, 79.69] |
| `gru-frames` | 65.62 [53.12, 78.12] | 73.44 [62.50, 82.81] | 69.53 [61.72, 77.34] |
| `tf-base` | 64.06 [53.12, 75.00] | 73.44 [62.50, 82.81] | 68.75 [60.16, 76.56] |
| `tf-frames` | 67.19 [57.81, 76.56] | 57.81 [43.75, 73.44] | 62.50 [53.12, 72.66] |

Every arm's update-300 checkpoint scored above 50% against its own update-50
checkpoint in both seeds. Pooled scores ranged from 62.50% to 72.66%, and all
four pooled intervals were above 50%. The interval for `tf-frames@73702`
still includes 50%. This is a training-progress check on 16 deals per seed,
with a different early opponent for each arm. It neither ranks the arms nor
establishes a gain against `native-v4`.

### Historical comparison against GRU with frames off

| Arm | Pooled TLA equal-time duel (98.33% interval) | FDN delta vs native-v4 (pp) |
| --- | ---: | ---: |
| `gru-frames` | 46.68 [42.77, 50.98] | +4.30 [0.39, 8.01] |
| `tf-base` | 49.61 [45.70, 53.32] | +2.34 [−1.56, 6.05] |
| `tf-frames` | 49.41 [44.92, 53.58] | −0.98 [−4.88, 2.93] |

### What the results support

The frame-matched duels point in different directions. At equal time, the
Transformer scored 49.61% [46.48, 52.54] against GRU with frames off
and 52.93% [49.41, 56.45] with frames on. The former misses the predicted
53–58% and its point estimate is on the wrong side of 50%. The latter
favors the Transformer in both seeds, just short of the predicted range.
Both intervals span an even score. Against the common opponent, the
frames-off Transformer scored 21.48% versus the GRU's 17.97%, a paired
+3.52 points [−0.20, 7.43]. Its point estimate was higher in both seeds.
These are different comparisons against different opponents.

At equal update on TLA, the frames-off Transformer scored 51.76%
[48.44, 54.88] against the frames-off GRU, ahead in both seed point
estimates. The frames-on Transformer scored 48.05% [44.92, 51.17] against
its matched GRU, behind in both. With the Transformer held fixed, frames
scored 46.48% [42.97, 49.80] against frames off. Against `native-v4`, the
frames interaction was −7.81 points [−14.84, −1.56] in seed 73701. The
pooled interaction remains unavailable because of deal 40939. The GRU's
direct frames-on duel was 51.76% [48.05, 55.86] at equal update, reversing
the equal-time point estimate but leaving the direction uncertain.

On FDN at equal update, the frames-off Transformer scored 52.54%
[49.02, 56.05] against the frames-off GRU and gained +2.34 points
[−1.56, 6.05] against `native-v4`. Both seed point estimates favor the
Transformer in both comparisons. The common-opponent point estimate meets
the predicted two-point gain, but the interval leaves its direction
uncertain. With frames on, the Transformer scored 46.88% [43.75, 50.00]
against its matched GRU and lost 5.27 points [−9.18, −1.56] against
`native-v4`. The transfer result depends on the frame layout.

The historical switch rule would have retained the frames-off GRU. Every
challenger lost to it in at least one equal-time seed, and all three
98.33% lower bounds were below 50%. Training guards passed, but no FDN
result could reverse those TLA conditions. The reader reports those
measurements without selecting a winner.

Fresh `SceneConfig` and `ScenePolicy` instances use the directed modernized
Transformer default with `card_frames=False`. Comparable throughput and
the common-opponent lead make it a reasonable choice alongside the earlier
MTG-699 Scene study. With frames off, it used 4.5% more warm seconds per
update and 5.6% more milliseconds per learner row, and reserved
1.24–1.61 GiB of VRAM versus 0.80–1.17 GiB for the GRU. Two seeds and a
near-even direct duel do not establish a general strength win. Keep frames opt-in.
Frames on lost the corresponding equal-time duels in both seeds for both
encoders, and the earlier u200 effects against `native-v4` were mixed.
Existing GRU checkpoints still reopen.

The equal-time panel sealed 257 additional four-leg deals in Etude run
`tla-scene-encoder-2x2-equal-time-300s-4dd734f608e5`. Apart from the
40939 exception, the panel is complete. FDN sealed its first 231 deals in
`tla-scene-encoder-2x2-fdn-300s-a284008f3f7c`, including its independent
40939. Run `tla-scene-encoder-2x2-fdn-300s-906b9146b267` scored the
remaining 921 deals (3,684 replay-verified legs) in 2,821 scoring seconds
on the pinned CPU writer.

The same pinned CPU writer (Etude writer revision `20f24bbd8a`) sealed
1,152 remaining equal-update deals (4,608 replay-verified legs) in
`tla-scene-encoder-2x2-equal-update-300s-ab2c84d7f832` and all 128 own-u50
deals (512 replay-verified legs) in
`tla-scene-encoder-2x2-own-u50-300s-2d3e17d3c2f9`. Across the five panels,
4,862 of 4,864 scheduled entries scored. The two unscored entries are the
same TLA deal 40939 in two panels. There were zero failed Command replays.
