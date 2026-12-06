# Scaling Scene on TLA and comparing Transformer vs packed GRU program encoders

**Use the Transformer program encoder for Scene.** At u300, Transformer scored
52.25% against packed GRU across both seeds and all four seed pairings (95%
whole-deal interval 50.00–54.49%), at 2.1–2.2 GiB of reserved VRAM against the
GRU's 13.48 GiB spike. The frozen switch bar (at least 55% with a lower bound
above 50%) was missed, but the control is no more established than the trial:
the best guess from the score, memory, ceiling and speed favors Transformer.
Seven writers shared the Blackwell allocation, so the equal-time comparison
was ineligible. MTG-737 (PR #800) modernizes the Transformer encoder to GRU
speed and flips the default.

All four Scene writers trailed `native-v4` at u300. The earlier checkpoints
and archived opponents still have 2,175 outstanding deal pairings. GRU seed
40902 exceeded the 11 GiB VRAM guard, which ruled out launching the wide and depth-contrast runs. [Training pace](#four-writer-pace-probe) ·
[Encoder scores](#encoder-strength-at-u300) · [Control scores and coverage](#strength-against-the-controls)

## Frozen u400 prediction

Can scaling the private Torch Scene policy from `w64l2` to `w160l8` (`5×32`
heads, depth 8) and `w384l8` (`6×64` heads, depth 8) produce verified
playing-strength gains on held-out TLA trophy deals at declared cost, and at
`w160l8` is the sinusoidal Transformer program encoder (`5.31M` parameters)
stronger per unit active training time than the packed GRU encoder (`5.05M`
parameters)? Both `w160l8` encoders train for two seeds (`40901`, `40902`) to
400 updates on the 7,859-pool TLA trophy split and are scored head-to-head
across all four seed pairings on 64 held-out deals (`held_out_deal(0..63)`,
256 crossed games per seed pair, 1,024 games total) in Torch `float32` with
Command replay at equal eligible active training time and at `u400`, alongside
`w384l8` and one bench-selected shallower contrast arm (`w160l4` or `w384l4`)
against `Scene w160l8`, `native-v4`, and the archived `v11` recipe benchmarks
(`screen-ep1`, `screen-ep2`, `w384l8-qk`, and the `w160l8@u2000` anchor on
deals `160..191`). Expect both `w160l8` encoders to reach `u400` cleanly with
zero nonfinite gradients or rejected steps, and expect `Scene w384l8` to beat
`Scene w160l8` at equal updates. To choose one encoder for the `w384l8` and
contrast runs within budget, Pass 3 switches from `gru` to `transformer` only
if `transformer`'s primary equal-time score on `held_out_deal(0..63)` (averaged
over the four crossed legs and four seed pairings per deal, then 95%
whole-deal bootstrapped) has a point estimate `≥ 55%` and a 95% lower bound
`> 50%`; otherwise Pass 3 keeps `gru` (claiming `gru` superiority only if `gru`
clears the same bar). A run stopping before `u400`, any
`numerical/rejected_steps > 0` or `numerical/nonfinite_count > 0`, failed L4
CUDA `bf16` collection/learner parity, or lower held-out scores refutes the
corresponding expectation; final default recommendations wait for the full
strength, throughput, and cost evidence. Strongest confounds: `SceneBlock.mlp`
fixes feedforward width to `heads * width` (`800` at `w160l8`, `2,304` at
`w384l8`), so width changes move attention and MLP capacity together; archived
`v11` checkpoints differ in stabilizers, epoch counts, and FFN widths, so
Scene-vs-v11 scores compare whole recipes rather than isolating the Scene
representation; two seeds per encoder provide two independent training runs;
and the v11 combat-saturation probe cannot read Scene inputs and stays
unmeasured. Paid training cap: **USD 24.00** total (up to USD 3.00 for the
Pass 1 L4 scaling bench, USD 12.00 for the four `w160l8` runs, and USD 9.00
for `w384l8` and the contrast arm), with local Torch `float32` evaluation at
USD 0.00.

## Validate and inspect

Fetch the TLA trophy pool corpus once per worktree. Check the u300 jobs and
the three historical L4 bench stages offline, then run the Scene parity and smoke tests.

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
ETUDE_HOME=$(mktemp -d) uv run --no-sync etude check experiments/tla_scene_scale.py
ETUDE_HOME=$(mktemp -d) uv run --no-sync etude check experiments/tla_scene_scale.py --stage bench-a
ETUDE_HOME=$(mktemp -d) uv run --no-sync etude check experiments/tla_scene_scale.py --stage bench-b
ETUDE_HOME=$(mktemp -d) uv run --no-sync etude check experiments/tla_scene_scale.py --stage bench-encoder-rows
uv run --no-sync python -m pytest -qs \
  tests/training/test_scene_self_play.py tests/model/test_scene_checkpoint.py \
  -k "train_mode_collection_and_learner_agree or tla_scene_scale or scene_checkpoint"
```

To reopen the raw checkpoints in the evaluator, run the declared smoke
configs with the local trainer. The eval step fetches the pinned v11 opponent,
plays four crossed legs per encoder, and renders a local report.

```sh
scene_smoke=$(mktemp -d)
export ETUDE_HOME="$scene_smoke/home" ETUDE_TRACK_DIR="$scene_smoke/track"
export ETUDE_OUTPUT_DIR="$scene_smoke/eval-out" MANABOT_EVAL_DEVICE=cpu
mkdir -p "$ETUDE_OUTPUT_DIR"
uv run --no-sync python -c 'from experiments.tla_scene_scale import training_jobs; print(*(job.name for job in training_jobs()), sep="\n")' > "$scene_smoke/jobs"
while IFS= read -r job; do
  config=$(uv run --no-sync python -c 'import sys; from experiments.tla_scene_scale import training_jobs; print(next(job.smoke.model_dump_json() for job in training_jobs() if job.name == sys.argv[1]))' "$job")
  uv run --no-sync etude train experiments/tla_scene_scale.py --job "$job" --seed 40901 --config "$config"
done < "$scene_smoke/jobs"
doppler run -p manabot -c prd -- uv run --no-sync etude smoke experiments/tla_scene_scale.py \
  --step eval --step report --source "$ETUDE_TRACK_DIR" --keep
```

### Local gate on 2026-12-03

Both w160l8 recipes finished one Torch float32 CPU update at seed 40901.
Each used 345 collected rows, retained 87, and took one optimizer step with
zero nonfinite values, rejected steps, unreadable games, and action drops.
Each checkpoint reopened, and its four legs against the pinned
`screen-ep2@40901` checkpoint passed Command replay with zero mismatches.
Etude recorded Torch on CPU for both deals.

| Encoder | Collection s | Learning s | Max selected behavior log-ratio | Raw checkpoint SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Packed GRU | 2.45 | 0.87 | 1.19e-7 | `8cca144033032ea0043f8b022fd9743ff960da0bfc09f96021cbf671e4e8f9ce` |
| Transformer | 2.95 | 0.87 | 5.96e-8 | `b344d1dc6ad42c5956af31f525bbf42e874c9ac458293be126bd5804ae64aa6c` |

These two-stream CPU timings cover the smoke workload. The CUDA parity,
memory and cost gates use the 256-stream L4 workload below.

## Training design

[The experiment module](../tla_scene_scale.py) uses the standing trophy roster
and learning schedule with its own `SelfPlay.scene` (`SceneConfig`) on
the 7,859-pool TLA trophy training split (`experiments/data/mtg409/pools-v2/corpus.json`).
All Scene arms share one frozen implementation and learning schedule:

- **Rollout & schedule:** `streams=256`, `transitions=64`, `workers=4`,
  `threads=2`, `schedule_steps=2000`, `tau_scale=0.1`,
  `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`,
  `epochs=1`, `logit_z_loss=1e-4`, `checkpoint_every=50`,
  `checkpoint_weights="raw"`, CUDA `bf16` with fused Adam.
- **Scene execution settings:** `checkpoint_learner=False`,
  `run_settings=RunSettings(combat_probe_every=0)`, `bucketed_shapes=False`,
  `live_tokens=False`, `unreadable_threshold=0.01` (`recover_capacity=True`),
  from scratch (`pretrained=None`, `teacher=None`). Every `SceneBlock`
  includes `qk_rms_norm(q, k, 1.3)`.
- **Chunk sizing:** Pass 1 tunes only physical execution chunk sizes
  (`collection_rows` / `learner_rows`, 64 vs 256). `streams=256` and the
  64-transition floor stay fixed so experience per update and per schedule
  step never change; any arm that exceeds the budget at `streams=256` is
  shortened or reported unaffordable rather than run with fewer streams.

### Candidate architectures

Measured against `managym.WORLD_SETUP`, with archived `v11` recipe benchmarks
listed for parameter-scale reference (`SceneConfig` and `SceneBlock` keep
their existing schema with `MLP hidden = heads * width`):

| Architecture | `w` | `h` | `d` | `head_dim` → jagged pad | MLP hidden | Params (`gru`) | Params (`transformer`) |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| `Scene w160l8` | 160 | 5 | 8 | 32 → 40 | 800 (5×) | 5.05M | 5.31M |
| `Scene w160l4` | 160 | 5 | 4 | 32 → 40 | 800 (5×) | 3.09M | — |
| `Scene w256l8` | 256 | 4 | 8 | 64 → 72 | 1,024 (4×) | 11.21M | — |
| `Scene w384l4` | 384 | 6 | 4 | 64 → 72 | 2,304 (6×) | 16.69M | — |
| `Scene w384l8` | 384 | 6 | 8 | 64 → 72 | 2,304 (6×) | 29.11M | 30.59M |
| `v11 w160l8` (`tla-v2` archive) | 160 | 5 | 8 | 32 | 1,280 | 6.87M | — |
| `v11 w384l8` (`tla-v3` archive) | 384 | 6 | 8 | 64 | 1,536 | 25.35M | — |

### Staged execution & placement

1. **Pass 1 (L4 parity gate & scaling bench, cap USD 3.00):** Stage A runs
   `w160l8-gru` and `w160l8-transformer` side by side on the two slots of one
   L4 for 8 updates, running the CUDA `bf16` collection/learner
   parity test and SDPA dispatch receipt during setup. If parity fails for
   either encoder, the setup isolates grad mode from printing-cache grouping
   and identifies the differing stage (program encoder vs jagged trunk) before
   any precision or math fix. Stage A's measured per-row phase timings,
   allocator-reserved peak VRAM, RSS, and launcher quote inform Stage B.
   Stage B puts the `w384l8` GRU row limits (64 and 256) on one L4 and
   measures the other width and depth candidates. The
   `bench-encoder-rows` pair measures both `w160l8` encoders at 256 physical
   rows if the wide bench supports the higher limit and the USD 3.00 bench
   ceiling has room. Measure that pair before pricing the encoder runs.
2. **Pass 2 (`w160l8` encoder comparison, fresh cohort cap USD 12.00):**
   The [corrected launch](#corrected-u300-launch) packed both encoders at
   seeds 40901 and 40902 on one four-slot Blackwell for the u300 comparison.
   The original L4 trial used one two-slot allocation per seed.
3. **Pass 3 (`w384l8` & width/depth contrast, cap USD 9.00):** Trains
   `w384l8` (using the Pass 2 encoder; second seed if budget allows) and the
   chosen contrast arm to 300 updates on the same placement. Single-seed arms
   are labelled exploratory.

Equal-time comparisons against the archived `v11` runs require matching
machine class and process packing (2-slot Colab L4). If provider capacity
requires a different machine class or packing (for example RunPod L4 or L40S),
the change is logged here with its date, equal-time comparisons against the
Colab `v11` archives are marked void, and equal-update comparisons plus
same-placement Scene-vs-Scene equal-time comparisons still stand.

### Stage A placement on 2026-12-04 UTC

Colab quoted two slots on one L4, then refused allocation due to active-session
or capacity limits. Launch `2fe74b57437b` acquired no machine and started no
job. Etude quoted both arms together on `rp-l4-s2` at USD 0.72 for one L4.
Revision `1a2bc0427` gives each arm 48 minutes within the existing USD 0.75
pair cap, allowing for the 15-minute RunPod startup reserve. Each arm still
targets eight updates at 256 streams and 64 physical rows. Launch
`6d7f46eb017b` placed both seed-40901 arms on `rp-l4-s2-ffb62e8d27e9`.
The scoped local verifier passed 233 tests and skipped seven CUDA cases in
36.74 seconds. Both bench declarations passed `etude check`.

The setup fixture ran Torch CUDA BF16 with both models in train mode and a
`0.002` absolute tolerance on legal log-probabilities and critic values.

| Encoder | SDPA dispatch in the fixture | Max legal log-probability error | Max critic value error | Gate |
| --- | --- | ---: | ---: | --- |
| Packed GRU | Flash attention | `4.60e-5` | `9.77e-4` | Passed before and after fused Adam |
| Transformer | Flash and memory-efficient attention | `3.05e-5` | `7.8125e-3` | Failed before fused Adam |

For the Transformer, same-preparation no-grad and warm-printing collection
both produced the maximum value error. Cold-printing collection agreed on
values in this fixture. The program vectors differed by `7.15e-7` between
grad modes and by `4.77e-7` after warming a printing. With program vectors
held fixed, the trunk's grad-mode delta was zero. The fixture did not measure
how the trunk and readout amplify the program-vector differences. The
Transformer attempt stopped in setup with zero measured updates. The GRU
trained after its co-tenant exited, so its timings describe a solo L4.

### Stage A GRU throughput and memory

The GRU finished eight updates with 399,447 rollout rows, 2,065 completed
games, and 393 optimizer steps. That is 49,931 rows, 258 games, and 49.1 steps
per update on average. The table uses all eight updates and divides each
phase's total by the total rollout rows. Observation preparation and policy
inference are part of collection. Forward and loss are part of learning.

| Phase | Mean seconds per update | Milliseconds per rollout row |
| --- | ---: | ---: |
| Active training | 107.93 | 2.161 |
| Collection | 77.47 | 1.552 |
| Observation preparation | 26.30 | 0.527 |
| Policy inference and sampling | 42.72 | 0.856 |
| Learning | 30.46 | 0.610 |
| Forward and loss | 17.21 | 0.345 |

Active updates ranged from 80.63 to 126.64 seconds. Rollout rows fell from
59,744 at update 1 to 39,562 at update 8. Peak allocator-reserved VRAM was
0.814 GiB and peak sampled RSS was 2.764 GiB. Etude recorded zero rejected
steps and nonfinite values. The maximum over updates of the selected-action
absolute log-ratio was `0.003129`. The all-action maximum was `0.003439`, and
the largest per-update all-action mean was `0.0002423`. Separate encoder and
trunk timings were unavailable. The raw update-8 checkpoint SHA-256 is
`9e289592b4503f99716fb68e4761577e10c6b680ce00d886e45d9f6a95159bab`.
It reopened through the Torch backend on CPU and produced finite legal
logits and critic values on a native Scene decision.

Etude confirmed the rental's deletion and recorded a final machine bill of
**USD 0.0868**.

At the measured solo pace, 400 updates would take about 12 active hours.
Two seed-pair rentals at the quoted RunPod price would cost about USD 16.55
before startup if both pairs ran at that pace, above the USD 12.00 Pass 2 cap.
The estimate uses early GRU trajectories and cannot price a paired encoder
run. Compare physical chunk sizes at 256 streams before committing to the
400-update schedule.

A local MPS BF16 probe kept the fixture and policy path fixed and ran the
final critic MLP in float32. The same fixture's maximum value error dropped
from `0.0078125` to `0.0014534`, and its parity checks passed before and after
fused Adam. This makes the critic MLP a candidate for the CUDA retest. CUDA
needs its own confirmation, including both encoders under the same precision
policy. The Transformer throughput and memory, paired timings, and wide
variants remain unmeasured.

### Stage A critic precision on 2026-12-04 UTC

Both encoders now run the final critic MLP in float32. The local MPS BF16
fixture passed with maximum critic errors of `0.0018878` for GRU and
`0.0014632` for Transformer across cold and warm printings and before and
after fused Adam. The fixture asserts float32 critic output and retains the
`0.002` parity tolerance for both scores.

The bench job names include `fp32-critic` so Etude starts both arms at fresh
addresses within the existing experiment spending limit. The earlier Stage A
addresses still identify the original runs.

On revision `46b3dcad00d2`, the scoped verifier passed 233 tests and skipped
seven CUDA cases in 33.72 seconds. Both scene checkpoint tests passed, the
public API snapshot matched, and the package-boundary suite passed 51 tests
with one skip. Both CPU training smokes reopened their raw checkpoints and
passed four Command-replayed legs per encoder against `screen-ep2@40901`.
Both bench declarations passed offline validation.

Colab launch `b2a1b6033a09` acquired no machine. RunPod launch `c1f5c022cea2`
placed both arms on `rp-l4-s2-9db18e63e675` at seed 40901. Etude quoted
USD 0.72 for the shared rental window at USD 0.69/hour.

Both encoders passed CUDA BF16 parity on that L4 in train mode before and
after fused Adam, including cold and warm printing batches.

| Encoder | SDPA dispatch in the fixture | Max legal log-probability error | Max critic value error |
| --- | --- | ---: | ---: |
| Packed GRU | Flash attention | `5.08e-5` | `1.9904e-3` |
| Transformer | Flash and memory-efficient attention | `1.22e-4` | `7.7868e-4` |

The largest GRU error was in the same-preparation no-grad forward before
Adam, close to the `0.002` tolerance. GRU cold and warm collection both
stayed within `3.53e-4` of the learner's values.

#### Throughput while both jobs were active

The first five updates of each arm fell within the shared training window.
GRU collected 259,137 rollout rows and Transformer collected 274,422. Phase
times divide total seconds by five updates or by each arm's rollout rows.

| Phase | GRU s/update | Transformer s/update | GRU ms/row | Transformer ms/row |
| --- | ---: | ---: | ---: | ---: |
| Active training | 110.22 | 142.21 | 2.127 | 2.591 |
| Collection | 77.50 | 99.83 | 1.495 | 1.819 |
| Observation preparation | 27.40 | 29.21 | 0.529 | 0.532 |
| Policy inference and sampling | 42.14 | 60.48 | 0.813 | 1.102 |
| Learning | 32.73 | 42.38 | 0.631 | 0.772 |
| Forward and loss | 18.43 | 22.01 | 0.356 | 0.401 |

In the shared window, Transformer took about 22% more active time per row,
with the largest difference in collection inference and sampling. At the
paired Transformer's early rate, 400 updates would take 15.8 active hours.
At the quoted RunPod rate, two seed-pair rentals with the 15-minute startup
allowance each project to USD 22.15. The USD 12 Pass 2 cap would require
at most 76 seconds per update on that template. This projection uses five
early updates and prices the slower arm for the full shared window. Keep 256
streams and test larger physical chunks before setting the production update
target.

#### Complete eight-update runs

GRU finished while Transformer was in update 6. Transformer's last two
updates ran solo. Both runs reached update 8 with zero rejected optimizer
steps and zero nonfinite values.

| Metric | GRU | Transformer |
| --- | ---: | ---: |
| Active seconds per update | 101.57 | 145.06 |
| Active milliseconds per rollout row | 2.117 | 2.729 |
| Rollout rows | 383,785 | 425,303 |
| Completed games | 2,073 | 2,059 |
| Optimizer steps | 378 | 420 |
| Peak reserved VRAM (GiB) | 0.680 | 1.291 |
| Peak sampled RSS (GiB) | 2.761 | 2.867 |
| Max selected-action absolute log-ratio | 0.006510 | 0.001802 |
| Max all-action absolute log-ratio | 0.006926 | 0.001802 |
| Largest per-update all-action p99 | 0.003200 | 0.001281 |
| Largest per-update all-action mean | 0.0003561 | 0.0001568 |

The raw update-8 checkpoint digests are
`2ad67247c3ef581e02e38c0dcea8b3ba8529c3ab69f98fbc3020576cb60ed640` (GRU)
and `cd49542a8c76da4abbf6a93ca8ab540de1d2708edfa7ec17a5e29f43b8e7548a`
(Transformer). Both verified against their Etude receipts, reopened on CPU,
and produced finite legal scores and critic values on a native decision.
Etude confirmed rental deletion and recorded a machine bill of
**USD 0.1175** as of 07:54 UTC.

### Stage B wide GRU row limits on 2026-12-04 UTC

Launch `1e866becb9e4` placed both `w384l8` GRU jobs on
`rp-l4-s2-b8dc52aa0391` at revision `5111efa74963`. Etude quoted USD 0.72
for both slots on one L4 at USD 0.69/hour. Both jobs used seed 40901 and 256
streams. They changed only the physical collection and learner row limits.

Both CUDA BF16 fixtures dispatched flash SDPA and passed before and after
fused Adam. At 64 rows, the maximum value error was `0.0019985` and the
maximum legal log-probability error was `3.59e-5`. At 256 rows, the
corresponding errors were `0.0011697` and `2.93e-5`. The fixture uses
the same small batch for both jobs. The update metrics below measure the
configured row limits on TLA.

The first five updates of each job ran while the two shared the L4. The
64-row job collected 272,900 rollout rows and took 270 optimizer steps.
The 256-row job collected 265,891 rows and took 262 steps. Each finished
1,285 games in those five updates.

| Phase | 64 rows s/update | 256 rows s/update | 64 rows ms/row | 256 rows ms/row |
| --- | ---: | ---: | ---: | ---: |
| Active training | 113.73 | 75.22 | 2.084 | 1.414 |
| Collection | 79.78 | 55.98 | 1.462 | 1.053 |
| Observation preparation | 27.62 | 25.72 | 0.506 | 0.484 |
| Policy inference and sampling | 43.57 | 20.37 | 0.798 | 0.383 |
| Learning | 33.95 | 19.24 | 0.622 | 0.362 |
| Forward and loss | 18.66 | 10.19 | 0.342 | 0.192 |

The 256-row limit cut active time per rollout row by 32%, with the largest
saving in collection inference and sampling. It used 4.27 GiB peak reserved
VRAM across those updates, versus 2.07 GiB at 64 rows. Both processes were
below 2.8 GiB sampled RSS.

The 256-row job finished during update 6 of the 64-row job. Updates 7 and
8 of the 64-row job ran solo. Across all eight updates, the 64-row job
averaged 105.62 seconds per update and the 256-row job averaged 72.04.

| Complete run | 64 rows | 256 rows |
| --- | ---: | ---: |
| Rollout rows | 406,434 | 405,224 |
| Completed games | 2,067 | 2,058 |
| Optimizer steps | 402 | 400 |
| Rejected steps and nonfinite values | 0 | 0 |
| Max selected-action absolute log-ratio | 0.002899 | 0.002876 |
| Max all-action absolute log-ratio | 0.006443 | 0.003590 |
| Largest per-update all-action p99 | 0.001991 | 0.002788 |
| Largest per-update all-action mean | 0.000315 | 0.000226 |

The raw update-8 checkpoint digests are
`b89d015d00f81d5ed6f9d7cd85fc094a5c2d983956c7b66fe2519e7b86bc994f`
(64 rows) and
`8a46d60a9861a06c02dae3a4ec6deb00cdb329048ba5287af0bcbe88c589f2a0`
(256 rows). Both verified against their Etude receipts, reopened on CPU,
and produced finite legal scores and values on a native decision. Etude
confirmed rental deletion and recorded a machine bill of **USD 0.0026**
as of 07:54 UTC.

### Paired encoder benchmark at 256 physical rows on 2026-12-04 UTC

The wide GRU results supported testing both `w160l8` encoders at 256
physical rows. Revision `9664b272d592` declares the pair in
`bench-encoder-rows` and keeps the Stage A rollout and learning settings.
The scoped verifier passed 233 tests and skipped seven CUDA cases in
32.69 seconds. The public API matched its snapshot, the package-boundary
suite passed 51 tests with one skip, and Etude checked the new declaration.

Colab launch `8f725224143d` acquired no machine and started neither job.
Etude quoted both jobs on one RunPod L4 at USD 0.69/hour for a shared
window of USD 0.72. Launch `797676b2d07c` placed both seed-40901 jobs on
`rp-l4-s2-3bdaa5f26fef`.

Both CUDA BF16 fixtures passed before and after fused Adam. The GRU
dispatched flash SDPA and reached a maximum legal log-probability error of
`6.12e-5` and critic value error of `0.0008283`. The Transformer dispatched
flash and memory-efficient SDPA with maximum errors of `6.12e-5` and
`0.0014203`.

The table uses updates 1–5 for both jobs while they shared the L4. GRU
collected 257,947 rollout rows, finished 1,292 games, and stepped 253 times.
Transformer collected 267,797 rows, finished 1,287 games, and stepped 265
times.

| Phase | GRU s/update | Transformer s/update | GRU ms/row | Transformer ms/row |
| --- | ---: | ---: | ---: | ---: |
| Active training | 68.25 | 97.01 | 1.323 | 1.811 |
| Collection | 53.47 | 79.48 | 1.036 | 1.484 |
| Observation preparation | 25.00 | 27.84 | 0.485 | 0.520 |
| Policy inference and sampling | 20.68 | 37.00 | 0.401 | 0.691 |
| Learning | 14.78 | 17.53 | 0.286 | 0.327 |
| Forward and loss | 10.03 | 11.28 | 0.194 | 0.211 |

Transformer update 5 took 144.22 seconds, with 127.04 seconds in collection.
Learning took 17.18 seconds, within the range of the first four updates.
Its mean over the first four updates was 85.20 seconds per update.

GRU finished during Transformer update 6. The Transformer's last two
updates ran solo. Both jobs reached update 8.

| Complete run | GRU | Transformer |
| --- | ---: | ---: |
| Active s/update | 65.39 | 83.96 |
| Rollout rows | 391,372 | 397,443 |
| Completed games | 2,074 | 2,070 |
| Optimizer steps | 385 | 393 |
| Peak reserved VRAM (GiB) | 1.926 | 2.551 |
| Peak sampled RSS (GiB) | 2.762 | 2.828 |
| Rejected steps and nonfinite values | 0 | 0 |
| Max selected-action absolute log-ratio | 0.002966 | 0.003046 |
| Max all-action absolute log-ratio | 0.006434 | 0.003374 |
| Largest per-update all-action p99 | 0.002948 | 0.003062 |
| Largest per-update all-action mean | 0.000279 | 0.000298 |

The raw update-8 checkpoint digests are
`8e53884fc79f694ace99a94ac9f32e989e8ec215507d7c35271f9efaa6dcaefc`
(GRU) and
`c0b37acc0781eee0f9957d57da59aeb0985e381522680d76e725cd8d93228b7e`
(Transformer). Both verified against their Etude receipts, reopened on
CPU, and produced finite legal scores and values on a native decision.
Etude confirmed rental deletion and showed **USD 0.0565 billed plus
USD 0.0364 estimated** at 07:54 UTC.

At 256 rows, the two seed-pair rentals for Pass 2 project to **USD 15.22**
at 97.01 seconds per update for the slower job, USD 0.69/hour, and 15
minutes of startup per machine. This is down from USD 22.15 at 64 rows
and still exceeds the USD 12.00 cap. The first four shared Transformer
updates alone project to USD 13.41. At the full shared-window pace the
400-update target would require a rate of at most USD 0.54/hour, or the
current price could cover about 313 updates per seed. These projections
use early updates and include startup. Colab capacity for the
archive-compatible placement is unverified.

### Stage B width and depth candidates on 2026-12-04 UTC

Launch `c48a59287c8a` placed the `w160l4` and `w256l8` GRU jobs on
`rp-l4-s2-7e790c07551a`. Both used 64 physical rows, seed 40901, 256 streams,
and revision `5111efa74963`. Etude quoted USD 0.72 for one shared L4 at
USD 0.69/hour.

Both fixtures dispatched flash SDPA and passed CUDA BF16 parity before and
after fused Adam. The maximum legal log-probability and value errors were
`2.03e-5` and `0.0006903` for `w160l4`, and `2.03e-5` and
`0.0011654` for `w256l8`.

The first six updates of each job ran while both shared the L4. Each cell
shows seconds per update and milliseconds per rollout row. The shallow job
finished during update 7 of `w256l8`, whose last update ran solo.

| GRU job | Rollout rows | Active | Collection | Prep | Inference and sampling | Learning | Forward and loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w160l4` | 323,277 | 89.20 / 1.656 | 61.36 / 1.139 | 27.92 / 0.518 | 25.39 / 0.471 | 27.84 / 0.517 | 15.34 / 0.285 |
| `w256l8` | 305,266 | 107.66 / 2.116 | 76.26 / 1.499 | 26.66 / 0.524 | 41.59 / 0.818 | 31.40 / 0.617 | 17.55 / 0.345 |

| Complete run | `w160l4` | `w256l8` |
| --- | ---: | ---: |
| Active s/update | 87.58 | 103.34 |
| Rollout rows | 419,779 | 389,117 |
| Completed games | 2,056 | 2,073 |
| Optimizer steps | 414 | 384 |
| Peak reserved VRAM (GiB) | 0.480 | 1.078 |
| Peak sampled RSS (GiB) | 2.764 | 2.748 |
| Rejected steps and nonfinite values | 0 | 0 |
| Max selected-action absolute log-ratio | 0.001499 | 0.003494 |
| Max all-action absolute log-ratio | 0.001900 | 0.007980 |
| Largest per-update all-action p99 | 0.001319 | 0.003412 |
| Largest per-update all-action mean | 0.000141 | 0.000425 |

The update-8 raw digests are
`273fb585d2e58dc17073555cfee642ad40832e9235e94530d68195ae40223603`
(`w160l4`) and
`0c9bb07f19f5d2da34538f6d0f249ad2e58eabf65bb2b122a02e0d7671a809c9`
(`w256l8`). Both verified against their Etude receipts and reopened on
CPU with finite legal scores and values on a native decision.
Etude confirmed rental deletion and recorded an estimated machine cost
of **USD 0.21** at 07:25 UTC.

Launch `14f9ad86cc30` placed `w384l4` GRU and `w384l8` Transformer on
`rp-l4-s2-56174a18c719` under the same settings and quote. The GRU dispatched
flash SDPA and failed the `0.002` critic tolerance with warm printings before
its first fused Adam step. The maximum value error was `0.002025843` with
warm printings, `0.001142263` with cold printings, and `0.001080036` with
identical preparation across grad modes. The maximum legal log-probability
error was `3.05e-5`. Program vectors differed by `1.19e-7` across grad modes
and by `1.75e-5` across cache groupings. With program vectors held fixed the
trunk's grad-mode delta was zero. Setup stopped the job before any update or
checkpoint, so its training throughput and memory are unavailable.

The Transformer dispatched flash and memory-efficient SDPA and passed
CUDA BF16 parity before and after fused Adam, with maximum legal
log-probability and critic value errors of `8.09e-5` and `0.0013831`.
It trained after the GRU exited, so its measured updates describe a solo L4.

| Phase | Seconds per update | Milliseconds per rollout row |
| --- | ---: | ---: |
| Active training | 124.80 | 2.420 |
| Collection | 85.66 | 1.661 |
| Observation preparation | 26.33 | 0.511 |
| Policy inference and sampling | 50.43 | 0.978 |
| Learning | 39.15 | 0.759 |
| Forward and loss | 20.31 | 0.394 |

The six completed updates collected 309,475 rollout rows, finished 1,548
games, and took 305 optimizer steps. Peak reserved VRAM was 2.080 GiB and
peak sampled RSS was 2.779 GiB. These updates had zero rejected steps and
nonfinite values. Maximum selected-action and all-action absolute
log-ratios were `0.002568` and `0.002957`, and the largest all-action
per-update p99 and mean were `0.001355` and `0.000187`. The attempt ledger
recorded one recovered unreadable game with an unsupported
`PriorityCastSpell` offer.

Collection for update 7 stopped progressing inside
`step_isolated_into_buffers`. After 600 seconds, the watchdog saved the
stack and a 256-slot vector snapshot with the step outcome unknown.
Under `tla_scene_scale/bench-w384l8-transformer-r64-fp32-critic@40901`,
Etude retained `out/game-journals/{operation.json,escalations.jsonl,stacks.txt,vector-0.snapshot.json}`.
The launcher showed update 7, while the durable metrics and rolling save
both end at update 6. The benchmark has its initial raw policy and no
update-8 milestone. The final remote action remains unknown.

On the same native source as the rental, replay stream 56 (seed 52493)
from the retained snapshot with a one-slot vector, outcomes-only step
buffers, the recorded player setups, and `skip_trivial=true`. Action 235
(zero-based raw index 1, `DeclineChoice` in `LookAndSelect`) took 47.44 s
in gameplay. A native stack sample three seconds into the call found
`Game::priority_action_space` checking activation affordability through
`CoupledPayment::plan` and recursive `CoupledSearch::visit` / `after`.
The sampled branch was evaluating the layered board for mana triggers in
`Game::produce_tap`. This is a slow action in the acknowledged prefix.
The engine follow-up is MTG-701.

The stalled run was cancelled and Etude confirmed rental deletion. The
launcher estimated **USD 0.32** for the shared machine and showed **USD
0.80 of USD 3.00 committed** for the experiment at 07:54 UTC.

### Depth contrast and production budget

Use 256 physical rows for the `w160l8` encoder comparison and for the
`w384l8` GRU candidate. Select `w160l4` for the depth contrast. Its tested
GRU uses 64 rows and changes depth at the same width as the `w160l8`
baseline. A `w384l4` run needs a resolved parity gate.

If GRU carries into Pass 3, co-locating one `w384l8` seed at 256 rows and
one `w160l4` seed at 64 rows projects to **USD 7.01** at the quoted
RunPod rate. This uses the slower early shared-window pace (89.20
seconds per update for the shallow arm), 400 updates, and the 15-minute
startup allowance. The two measured rates came from different co-tenants.
A repeat pair at the same rate exceeds the USD 9.00 Pass 3 cap. A
Transformer selection needs a paired timing at the intended row limits
before pricing. Its solo 64-row run provides parity and six memory readings.
Investigate the native collection stall before relying on that configuration
for full training.

Playing strength and encoder selection await held-out games.

## Endpoint amendment, 2026-12-04

The two-seed encoder comparison ends at **u300**. The original u400
objective remains unmet. At the measured shared RunPod L4 pace, u400
projects to USD 15.22 against the USD 12 allocation. Two paired u300
windows project to USD 11.50, including startup. The 2,000-step learning
schedule, 256 streams, 256 physical rows, raw saves every 50 updates and the
64 primary deals stay fixed.

Colab refused the paired allocation. On the selected RunPod L4 placement,
equal time against the Colab v11 archives is void. The Scene equal-time
endpoint requires verified two-process training windows for both seed pairs
and four comparable saved active clocks within 15%. The u400 archives remain
strength anchors on the primary deals. Pass 3 compares depth at 256 rows
for both w160l4 and w160l8. w384l4 is excluded after its critic parity failure.

The u300 recipe's local GRU smoke logged an 800-wide trunk FFN and
5,043,202 trainable parameters from the loaded Scene architecture. Its
raw u1 checkpoint (`810af9ffea92836215b72d8be7d26dd48e536f12b11c7a2ea6b85944c428f9a0`)
reopened and delivered four valid Command-replayed legs against the
pinned screen-ep2 control on Torch CPU. This smoke checks the serving path.

### Two-seed encoder launch on 2026-12-04 UTC

Both seed pairs use frozen revision `06dc2acf6d65`. Etude quoted USD 5.90
per pair at USD 0.69/hour, including startup, against USD 6.00 in job caps
per pair. The settled bench used USD 0.64. The shared experiment ledger
allows USD 13.00 and the four training jobs retain their USD 3.00 caps.

| Seed | Etude launch | Two-slot RunPod L4 |
| --- | --- | --- |
| 40901 | `3e2e39e04e1a` | `rp-l4-s2-933bcf91e1e2` |
| 40902 | `e80cf52d1a1a` | `mtg699-rp-l4-s2-5337d2132820` |

Each launch includes `scene-w160l8-gru` and `scene-w160l8-transformer`
at its listed seed. The second rental template matches the first in
GPU, CPU and memory minimums, disk, image, storage and slot count. All four
attempts passed the train-mode CUDA BF16 fixture before training and reached
at least u1. The maxima span cold and warm printings and fixed prepared
inputs, before and after a fused Adam step. The absolute tolerance is `0.002`.

| Seed | Encoder | Max legal log-prob error | Max critic error | SDPA |
| --- | --- | ---: | ---: | --- |
| 40901 | GRU | `0.000071168` | `0.0015834` | Flash |
| 40901 | Transformer | `0.000081182` | `0.0009415` | Flash, memory-efficient |
| 40902 | GRU | `0.000051022` | `0.0019941` | Flash |
| 40902 | Transformer | `0.000101328` | `0.0013831` | Flash, memory-efficient |

### Equal-time eligibility at startup

The 40901 Transformer wrote its initial raw checkpoint at 08:43:56.696 UTC.
The GRU writer on the same pod started at 08:44:10.035 UTC, 13.339 seconds
later, and saved u0 at 08:44:14.011 UTC. Both 40902 initial saves followed
the later writer start, by 5.635 seconds for GRU and 4.727 seconds for
Transformer. The 40901 Transformer u0 falls outside the verified shared
window, making the pooled within-Scene equal-time result unavailable under
the frozen admission rule. The u300 comparisons can use both policies when
the endpoint saves arrive.

**2026-12-04, before endpoint scoring.** If all four runs finish, clear the
five numerical and resource guards, and deliver the replay-complete u300
encoder grid, carry the packed GRU into a separately priced w160l4 and w384l8
scaling comparison at 256 rows. Record the decision as “incumbent retained,
equal-time endpoint unavailable.” The frozen switch bar still applies to an
eligible two-seed equal-time endpoint. This trial leaves the strength
comparison at equal time open. The scaling pair must fit the USD 9 allocation.

### Both seed 40902 runs stopped during collection

On 2026-12-04 Etude marked the `40902` GRU failed at u11 and the Transformer
failed at u19 on frozen revision `06dc2acf6d65`. Both retained logs report
`unreadable_game_rate_exceeded (2/100 > 0.01)` on a `PriorityCastSpell` offer.
At `managym/src/scene/choices.rs:2074` the projection rejects a supplied
route when it cannot bind it to an exile grant. The GRU ledger records routed
offers in streams 72 and 108, seeds 53534 and 53570, in
`game-attempts/0000.jsonl` (SHA-256 `acfba75262ba1873`). The retained ledgers
count three unreadable games for GRU and five for Transformer. The cutoff
reports count 598 and 250,337 dropped actions, respectively, across their
retained play. Both used their sole attempts, and Etude confirmed their
shared L4 rental ended. The four-run u300 grid is unavailable under the
current launches, and the condition for the scaling comparison is unmet.

### Frozen trial closed on 2026-12-04 UTC

All four runs on `06dc2acf6d65` used their sole attempts and stopped when
the second unreadable game in a 100-game window exceeded the 1% allowance.
The four Etude ledgers passed SHA-256 verification. CPU replay reproduced
each retained failure at its original native decision. Across the ledgers,
21 failures were flashback routes that Scene could not read, and five were
Force of Negation payments whose exile-from-hand term failed word admission.

| Seed | Encoder | Last update | Flashback | Exile payment | First-64 action drops | Ledger SHA-256 prefix |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 40901 | Packed GRU | 48 | 9 | 2 | 4,417 | `dcf096d3b95c6069` |
| 40901 | Transformer | 49 | 6 | 1 | 12 | `89e9bf65fbc63364` |
| 40902 | Packed GRU | 11 | 2 | 1 | 598 | `acfba75262ba1873` |
| 40902 | Transformer | 19 | 4 | 1 | 250,337 | `7777e2e97b9fb93c` |

The frozen comparison produced 0 of 4 u300 policies and 0 of 1,024
planned encoder endpoint games. It establishes that this revision could
not sustain the TLA workload at the 1% allowance. Encoder strength and
scaling remain unmeasured. The launcher marked both rentals deleted.
The seed 40902 window ended at 09:08 UTC with about USD 0.28 in launcher
spend, and 40901 at 09:17 with about USD 0.41. The experiment ledger showed
about USD 1.31 committed of USD 13.00, including the bench.

### Fresh encoder comparison amendment, 2026-12-04 UTC

Start both encoders from fresh weights on one corrected revision, with
seeds 40901 and 40902 and a u300 endpoint. The repair adds the selected
flashback price to the offer, records the exile consequence on the
announced and stacked spell, and admits the exile-from-hand payment word.

To replay the retained failure prefixes and verify the repair, run the replay
command in a checkout of `e7b6dc71b` with its matching `managym` extension.
Exact frame and next-state digests depend on the engine revision. Eight of
the historical prefixes already diverged during the later `PlayTerms` sync.
The directed native Scene tests exercise the flashback and exile-payment
projection on the current engine.

```sh
doppler run -p manabot -c prd -- uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  python -m experiments.replay_scene_scale_failures /tmp/scene-scale-ledgers --source r2://manabot/jobs
```

The rebuilt extension read all 26 prefixes with byte-identical native frames
and the same next-state digest across 132 native action branches and 90
Command branches (`b60121ffc85909ea5516b7395b582c798757d5afd95924fe83439a57254a61bd`).
On these inputs, both w160l8 encoders matched train-mode collection to the
learner before and after one fused Adam step in Torch float32 on CPU. The
largest legal log-probability difference was `2.38e-7`. Critic differences
peaked at `4.77e-7` for GRU and `9.54e-7` for Transformer. Reloaded
checkpoints reproduced logits and values exactly.

Both trophy recipes completed a fresh CPU update without nonfinite values
or rejected steps. Etude reopened each raw checkpoint and delivered four
valid Command-replayed legs against the pinned `screen-ep2@40901` control,
with zero mismatches, then rendered the smoke report.

After syncing the Crimson Vow catalog in `5dfee00ce`, the three directed
native Scene tests passed. All 26 retained Scene prefixes still read, with
byte-identical decision frames. The driver exercised 132 native branches and
90 Command branches. The next-state SHA-256 is now
`b7601f713389c920273e0487cb6caf1aa17f397290858f7d1330c05c3478adc1`.
Native state hashes include the whole catalog, whose digest changed from
`bbbace27406c` to `79289fca66c6`. The replay verifier selects the frozen
next-state digest by the installed catalog's full SHA-256 and checks all
26 frames and 222 branches on each supported catalog.

| Encoder | Collection s | Learning s | Max selected behavior log-ratio | Raw u1 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Packed GRU | 5.15 | 1.19 | `1.19e-7` | `8a190fb79e8ef0253174926f2718f9c276a590f2cd11eebab501034f89c62a5e` |
| Transformer | 6.78 | 2.26 | `5.96e-8` | `18db7805d6f8a6fb9dff87d9357dce2038a76c23337ffa920481d15c17b7ef6d` |

The first fresh launch declared `scene-w160l8-paired-gru` and
`scene-w160l8-paired-transformer`. Its two-slot L4 setup required each job
to pass CUDA BF16 parity and wait for its peer writer before saving u0.
It kept the 1% unreadable allowance and the equal-time switch bar of at
least 55% with a 95% whole-deal lower bound above 50%, the same 64 held-out
deals and the archived controls.

#### Fresh pair admission on 2026-12-04 UTC

Etude priced each seed pair on corrected revision `aab088c24295` at
USD 5.90 for one shared RunPod L4, including startup. Both RunPod
submissions and the Colab fallback stopped before a writer opened.

| Seed | Etude submission | Rental | Admission result |
| --- | --- | --- | --- |
| 40901 | `4ac70775b09e` | `rp-l4-s2` | RunPod refused the allocation across its data centers |
| 40902 | `7152949e64f5` | `mtg699-rp-l4-s2` | RunPod reported no available machine |
| 40901 | `d5215610a668` | `colab-l4-4x-s2` | Colab returned HTTP 503 for L4 capacity |

The six-vCPU RunPod L4 template also reported no availability. Etude
rejected the L40S quote because the job caps did not cover the rental
window. The three submissions added USD 0.00 to the launcher ledger and
left no rentals or queued runs. They yielded no fresh CUDA parity or
playing-strength evidence.

#### Four-run placement amendment on 2026-12-04 UTC

The repaired comparison submits both encoders and both seeds in one launch on
`rp-pro6000-s4` (RTX PRO 6000 Blackwell), with `rp-l40s-s6` as the fallback.
The [packing bench](gpu_packing_bench.md) measured 36.6 seconds per update for
four v11 writers on Blackwell and 72.8 on L40S. Those measurements inform
placement. Scene's four-run pace still needs a measurement. Each job has seven
hours and a USD 5.00 cap. The Blackwell template's hourly ceiling of USD 2.75
leaves room for 15 minutes of startup inside the USD 20.00 comparison cap.
The USD 21.31 ledger ceiling rounds up the comparison cap plus prior settled
spend. Etude quoted USD 19.50 for the four jobs on one Blackwell at USD
2.69/hour, including startup. Pass 3 retains up to USD 9.00 within the
remaining study budget and requires a completed Pass 2e comparison.

Every job runs its CUDA BF16 collection/learner gate before opening its writer.
All four writers on the same allocation and revision must start before any
initial save. Equal-time scoring excludes saves after the first u300
save on that allocation and still requires four active clocks within 15%.
Equal-update scoring still seats all four seed pairings at u300 on the same
64 held-out deals. Archived Colab comparisons use equal updates and the
declared strength anchors.

#### Blackwell admission on 2026-12-04 UTC

Etude submission `090ec9c6778e` expired while the client was preparing source.
It acquired no machine and added USD 0.00. Freezing the shared revision before
starting the reservation let submission `6890f1ef6208` admit all four runs
on `rp-pro6000-s4-4185bf5438f8`. The frozen revision is `04b6fe460e74`.

#### Blackwell CUDA BF16 gate

All four jobs ran the same 16-decision fixture on Torch 2.15.0+cu132,
with a fixed initialization seed and a 0.002 absolute tolerance for legal
log-probabilities and critic values. GRU dispatched flash attention.
Transformer dispatched flash and memory-efficient attention.

| Job | Max legal log-probability difference | Max critic difference | Gate |
| --- | ---: | ---: | --- |
| Packed GRU, 40901 | `4.08e-5` | `0.0017392` | Passed before and after fused Adam |
| Packed GRU, 40902 | `4.08e-5` | `0.0021746` | Failed before fused Adam |
| Transformer, 40901 | `7.87e-5` | `0.0014044` | Passed before and after fused Adam |
| Transformer, 40902 | `8.86e-5` | `0.0010611` | Passed before and after fused Adam |

The failing GRU test first exceeded tolerance in the no-grad forward with
the same prepared input. Cold collection exceeded it by a similar amount.
The follow-up probe measured a program-vector delta of `1.19e-7` across
grad modes and zero trunk difference with fixed program vectors. A separate
warm/cold probe measured a `2.03e-5` program-vector difference, rising to
`0.00877` in block 1 and `0.02295` in block 7 before pooling. Running only
the critic node projection in float32 left that warm/cold difference at the
final value near `0.00147` (compared with `0.00144`). The two GRU replicas
disagreed despite using the same fixture initialization. The source of the intermittent difference remains open.

GRU 40902 failed in setup before opening a writer. The other three opened
writers and were cancelled at the four-writer rendezvous. R2 retained zero
checkpoints across all four runs. Etude confirmed the rental was deleted
at 13:20 UTC and reported USD 0.38 estimated for the rental. RunPod reported
no L40S available at 13:18 UTC. The trial produced no equal-time or
equal-update scores. Pass 3 awaits a comparison that clears the CUDA gate.

### Four-writer Blackwell parity probe

The `encoder-parity` stage runs the w160l8 CUDA BF16 fixture in four Etude
writers on one Blackwell at the same two seed labels per encoder. It saves
no training checkpoints. The gate retains the 0.002 tolerance and the
fixture's fixed weight initialization. Trace receipts identify the
prepared inputs, weights, worst critic row and first differing operation
in the original forwards before and after fused Adam. Repeated forwards
measure variation within each mode. A control fixes the program vectors
across grad modes, while separate cold and warm collection passes keep
exercising the printing cache.

Quote one four-slot allocation with no more than USD 1.00 in job caps for
the first probe. The investigation allows about USD 2.00 across probes.

```sh
uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  etude launch experiments/tla_scene_scale.py --stage encoder-parity \
  --revision COMMIT --rent rp-pro6000-s4 --quote
```

Submission `516e95df5ae9` ran `6e97d308e` on
`rp-pro6000-s4-6bfc07236f50`. The four writers cleared 0.002 on the original
forwards before and after fused Adam. The largest legal log-probability delta
was `4.58e-5`. The largest critic delta was `0.0019024` for warm printing
collection. Etude deleted the rental at 15:23 UTC with an estimated rental
cost of USD 0.13.

Every original pair first differed in the runtime program pool, where
`index_add` used CUDA atomic additions on repeated row destinations.
The largest within-mode critic variation was `0.0016249` with weights and
prepared inputs held fixed. Supplying the same program vectors to both grad
modes reduced the critic gap to at most `4.77e-7`. The largest same-preparation
gap was on row 1 for Transformer 40901 before Adam, `-0.5287869` and
`-0.5304117`. Its prepared and weight digests begin `d1f89aeee51d` and
`a334f8a295c2`. The Etude job logs retain the full stage, row and digest
receipts for every forward pair.

The correction gives runtime and printing program spans explicit offsets
and pools each span in token order through the same Torch operation. The
short-program sum, contextual-span mean and empty rows retain their existing
semantics.

Submission `40b1fd6a2e7c` repeated the probe on `6bc44f390` under
`tla_scene_scale_parity_ordered`, preserving the first probe's run addresses.
Both replicas per encoder passed before and after fused Adam on
`rp-pro6000-s4-d6f24972d241`. The runtime and printing pools agreed exactly
on the same token states. The maximum same-preparation critic delta was
`2.38e-7`, first observed in block 1 after Adam. The within-mode and
fixed-program controls each stayed within that bound. The post-Adam weights
also matched between replicas of each encoder.

| Encoder | Warm collection critic delta before Adam | Warm collection critic delta after Adam |
| --- | ---: | ---: |
| Packed GRU | `0.00064582` | `0.00125790` |
| Transformer | `0.00124294` | `0.00177455` |

The largest legal log-probability delta across all paths was `8.11e-5`.
Etude deleted the second rental at 15:35 UTC with an estimated rental cost
of USD 0.14. Both probe stages exercised the parity fixture and produced
zero w160l8 u300 policies. The strength comparison remains open.

### Corrected u300 launch

The fresh cohort uses the ordered program pool and catalog
`5d818e86266e4226f02e22337dddbe9653643443612754cdae9425d85d65a8fe`.
After the target-clause sync (`525e8cd8a`), the rebuilt extension replayed
all 26 retained decision frames byte for byte and read all 132 native and
90 Command branches. The catalog-bound next-state SHA-256 is
`d89dd21e3f58e047c5169052cd0b337c5f9704b59e141d295e59dc646bb4a7a8`.
The four jobs start from fresh weights in the same Etude study.
The frozen training source is `e93dd021f423cec0c2b8a9a998ae9c6973d741f9`.

| Encoder | Etude run addresses |
| --- | --- |
| Packed GRU | `tla_scene_scale/scene-w160l8-u300-gru@40901`, `tla_scene_scale/scene-w160l8-u300-gru@40902` |
| Transformer | `tla_scene_scale/scene-w160l8-u300-transformer@40901`, `tla_scene_scale/scene-w160l8-u300-transformer@40902` |

The launch quoted the four jobs together at the full committed revision using the
shared launcher that owns the study ledger. The jobs allow 4.1 hours and
USD 3.00 each. At the Blackwell template's USD 2.75 hourly ceiling the joint
window and 15-minute startup allowance total USD 11.9625. Completion
requires about 49 active seconds per update within this window. The
four-writer packing bench measured v11, so Scene's pace remains unmeasured.
The shared SSH launcher needs provider and storage credentials in its
request process. See [experiment QA](../../.lf/qa/experiments.md).

```sh
doppler run -p etude -c prd -- doppler run -p manabot -c prd --preserve-env=RUNPOD_API_KEY -- \
  uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  etude launch experiments/tla_scene_scale.py --stage encoders --revision COMMIT \
  --rent rp-pro6000-s4 --source r2://manabot/jobs --quote
```

The placement rule requires one allocation for all four jobs within the
cohort cap. `rp-l40s-s6` is the capacity fallback. Every writer
must pass CUDA BF16 parity and join the four-writer rendezvous before any
u0 save. The first u300 save ends the shared window for equal-time
checkpoints. Scoring follows review and uses local CPU.

The local Torch CPU smoke on the synced catalog saved both raw u1 policies
and reopened them for one crossed deal per encoder against the pinned
`screen-ep2@40901` policy. Each completed four valid Command-replayed legs.
Both training updates had zero nonfinite readings and rejected steps.

| Encoder | Collection s | Learning s | Max selected behavior log-ratio | Raw u1 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Packed GRU | 13.595 | 2.123 | `1.19e-7` | `26a42c0b7e542c516f9f2628208bfec83c2bc9868dec28e2df635e2bfe8b8236` |
| Transformer | 8.910 | 3.028 | `1.19e-7` | `2b801a61c7b02f26873a1908a5fce3a49e86d7848f5f512f4dd1a4b4c0b39d8e` |

The shared launcher quoted USD 11.70 for all four jobs on one Blackwell
at USD 2.69/hour under the USD 12.00 cohort cap. The quote rented nothing.
Submission `7b189c41d53b` admitted all four jobs at 16:21 UTC on
`rp-pro6000-s4-94a2d412b7f2`. The four launcher attempts, in seed order,
are `c5de8bad9d58` and `aa7f4442c379` for GRU and `80686772b9ec` and
`fc8ba04e48b8` for Transformer.

All four attempts stopped in setup on the synced catalog. The warm
printing-cache collection path exceeded the 0.002 absolute critic gate
at the same Adam step for both replicas of each encoder.

| Encoder | Warm critic delta before Adam | Warm critic delta after Adam | Peak legal log-probability delta |
| --- | ---: | ---: | ---: |
| Packed GRU | 0.00111294 | **0.00251484** | `4.07e-5` |
| Transformer | **0.00209719** | unavailable | `2.04e-5` |

The same-preparation and cold-printing critic deltas stayed at or below
`2.38e-7`. The runtime and printing pools agreed across grad modes on the
same preparation. The first same-input difference appeared in trunk block 1
after Adam for GRU, with a `2.38e-7` critic difference. These traces
localize the gate failure to the warm collection path. The first differing
operation within that path still needs a measurement.

Etude confirmed rental deletion at 16:24:49 UTC and reported about
USD 0.14 in estimated spend. The four attempts produced zero policies and
zero scored deals. Further training and wide-run selection await review of
this parity failure.

### Printing-independent CUDA gate

Each printing now packs and pools its own programs. The collection scope
keeps the resulting vectors at fixed weights. The learner shares the input
layouts and recomputes every vector with gradients. The CUDA gate compares
cold, partial and full printing-cache hits against the learner before and
after fused Adam with the original 0.002 tolerance. It also checks the two
encoders' printing vectors and gradients against individual forwards.

The four-writer `encoder-pace` probe uses the 256-stream recipe for four
updates per writer, with a USD 1.80 cap. Every worker passes the CUDA gate
before entering the shared training window. The pace and endpoint cohorts have
separate readiness directories even at the same revision. Pace uses complete
intervals after the first update, from the previous logged update boundary to
the current one. Both boundaries must fall after the last u0 save and no later
than the first final update across the four writers. A missing sample for
either encoder leaves the endpoint unpriced. The grouped and per-printing
forwards use the same printings from held-out deal 0 and the same weights and
device for each encoder. One writer measures both layouts while its three
peers wait on the same allocation.

The Reality Fracture sync adds catalog `224bb26ef7cd`. The replay check
matched the 26 frozen decision frames and all 132 native and 90 Command
branches. The catalog's next-state digest is `25db46c5208663e03567b80dd3b04c958b853a94054a048ecaa99f101f31c649`.

The CPU smokes each completed a training update with zero nonfinite
readings and zero rejected steps. Each raw policy reopened and completed
four Command-replayed legs against pinned `screen-ep2@40901` with zero
command or state mismatches. The report rendered from those same receipts.

| Encoder | Collection s | Learning s | Max selected behavior log-ratio | Raw u1 SHA-256 |
| --- | ---: | ---: | ---: | --- |
| Packed GRU | 10.043 | 4.563 | `1.19e-7` | `18d54d84070b3b875dedb20c5cd20ee9cf459c11782ee9ffc5427aff5594de00` |
| Transformer | 8.844 | 2.575 | `5.96e-8` | `8e6b8ce2eb0f1ecb2b1e08b6d8c57a11bfc6ddb973c1207be9250c236cfddc83` |

Etude submission `6ccc9a430e57` ran revision `012b023fa8f6` on
`rp-pro6000-s4-9d02ee85a396` at a quoted USD 1.75 under the USD 1.80
probe cap. Both GRU replicas stopped in the gradient comparison. Both
Transformer replicas stopped in the printing-token comparison. Every
attempt stopped before Adam and before the training writer opened.

| Encoder | Etude attempts, seeds 40901 and 40902 | Pre-Adam CUDA BF16 evidence |
| --- | --- | --- |
| Packed GRU | `c521d8b8f566`, `8ab826a34ac6` | Cold, partial and full cache paths matched the learner exactly through the critic. Reversing the printing order in the gradient comparison produced a `6.10e-5` number-projection gradient delta. |
| Transformer | `c72e64a80643`, `087f6232cea6` | Partial and full cache paths matched the learner exactly. The cold path ran under inference mode and diverged at printing token encoding by `0.005859375`, with a critic delta of `0.001450807`. |

For each encoder the same-preparation trace and fixed-program injection
agreed exactly across grad modes. The prepared-input and weight digest
prefixes were `52e608895ffa` and `bfa1f14d33a4` for GRU, and `b0f47e5c6194`
and `8d565ef090be` for Transformer. The launcher's deletion receipt is
17:00:09 UTC, with about USD 0.09 estimated spend. The probe yielded zero
training updates and no Blackwell pace to compare with the original L4
measurements.

The fixture now runs each cache pattern through the same collection mode,
checks vector order independently, and compares gradients in the same
printing order. CPU float32 and MPS BF16 both passed these controls for
both encoders before and after Adam. The CUDA critic threshold remains
0.002. The original grouped path's first differing CUDA operation still
has no direct trace.

### Four-writer pace probe

Submission `c8a567c61719` ran revision `9a01641f0621` with four writers on
`rp-pro6000-s4-af6ff618db2d`. The joint quote was USD 1.75 under the
USD 1.80 probe cap. Both replicas per encoder passed the CUDA BF16 gate
in all cache patterns before and after fused Adam. Legal log-probability,
printing order, printing vectors and reference-gradient deltas were zero.
The largest deltas across the two replicas follow.

| Encoder | Critic before Adam | Critic after Adam | After Adam with fixed program vectors | SDPA dispatch |
| --- | ---: | ---: | ---: | --- |
| Packed GRU | 0 | `2.38e-7` | `2.38e-7` | Flash |
| Transformer | 0 | `4.77e-7` | `4.77e-7` | Efficient and Flash |

On Blackwell BF16 the two main decks in held-out deal 0 supplied 45 distinct
printings and 102 program references. One process timed both layouts with
three allocated peers waiting. Each median covers six synchronized
forwards of the prepared printing layouts, with the same weights per encoder
and the input digest `981f400e4789`. The measurement covers the printing
encoder forward and pooling.

| Encoder | Grouped median ms | Per-printing median ms | Per-printing / grouped |
| --- | ---: | ---: | ---: |
| Packed GRU | 1.406 | 37.213 | 26.5× |
| Transformer | 4.431 | 70.807 | 16.0× |

Before admission both local CPU smokes saved and reopened u1 policies at the
probe revision. The archived `screen-ep2@40901` matchup delivered four valid
Command-replayed legs for each encoder in Torch CPU float32.

| CPU smoke | Raw u1 SHA-256 |
| --- | --- |
| Packed GRU | `d670267d7112ff0c75385d7fbece96c9461a8cbcd32d5f85d18e873e9bbbe21d` |
| Transformer | `5b44743d38da58f2aea1d8aed9741a8563d5e41f2b445827c5773a4236f459c7` |

The last u0 save and first u4 update bound the shared training window from
17:31:22.764 to 17:35:46.078 UTC. These are all the complete post-warm-up
intervals inside that window. A row is a learner transition.

| Writer | Update | Rows | Collection s | Learning s | Wall s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Packed GRU 40901 | 2 | 54,389 | 33.82 | 28.65 | 62.50 |
| Packed GRU 40901 | 3 | 53,056 | 34.82 | 26.89 | 61.74 |
| Packed GRU 40902 | 2 | 57,051 | 39.22 | 29.52 | 68.77 |
| Packed GRU 40902 | 3 | 52,372 | 32.53 | 26.05 | 58.61 |
| Packed GRU 40902 | 4 | 48,999 | 31.08 | 28.04 | 59.14 |
| Transformer 40901 | 2 | 51,753 | 36.31 | 44.76 | 81.10 |
| Transformer 40901 | 3 | 48,916 | 37.10 | 43.25 | 80.38 |
| Transformer 40902 | 2 | 56,951 | 39.76 | 47.18 | 86.97 |
| Transformer 40902 | 3 | 52,051 | 38.10 | 44.67 | 82.80 |

| Encoder | Updates | Rows | Collection s | Learning s | Wall s | Wall s/update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Packed GRU | 5 | 265,867 | 171.47 | 139.15 | 310.75 | 62.15 |
| Transformer | 4 | 209,671 | 151.27 | 179.87 | 331.24 | 82.81 |

All four writers completed u4 with zero nonfinite readings and rejected
steps. Peak selected behavior log-ratio was 0.001527, peak RSS was
3.19 GiB, and peak allocator-reserved VRAM was 2.00 GiB. Etude confirmed
deletion at 17:38:52 UTC, with USD 0.39 estimated spend for the allocation.

| Writer | Etude attempt | Raw u4 SHA-256 |
| --- | --- | --- |
| Packed GRU 40901 | `9abf677bf45d` | `d8f6943dca02ae7b472f7f06421c6f8d1ae1d1b9062d17668ad9fbd84ba0695b` |
| Packed GRU 40902 | `8a2832e4d5d9` | `acb74f218c94fd817136d1546e7fcb19f706daada0a4ac5ecd4b59e428001e5e` |
| Transformer 40901 | `d38fd49c2d0d` | `1608b70662f094b57e284e62e81601ada0f03a57475c3e789b66cf3bf197ed74` |
| Transformer 40902 | `ac7ebf3beafe` | `dd1e8da510749e0a374989d8b6da69a5b4adeeaf1f42a12d094c0047d7568329` |

The pace readout is available through the score reader's `--pace` option.

### Fresh u300 window

The measured Transformer mean of 82.811 wall seconds per update projects
6.90 hours for 300 updates. The fresh `scene-w160l8-printings-u300` cohort
declares seven hours and USD 5 per job. At USD 2.75/hour for one allocation the
15-minute startup allowance brings the ceiling to USD 19.94. The study cap
is USD 24.00, with approximately USD 2.19 committed before this comparison.
The seven-hour window leaves about six minutes over the projection for setup
and variation. The highest observed shared Transformer interval was 86.97 s.
Additional load from shared slots can reduce the number of updates completed
within the window.

Etude quoted USD 19.50 at USD 2.69/hour including startup for the four fresh
jobs on one shared `rp-pro6000-s8` allocation. The eight-slot template makes
the other slots available to the research wave. The u300 held-out comparison
uses all four seed pairings at equal updates.

Submission `3d82fb618dae` admitted the four runs at 17:43:43 UTC on
`rp-pro6000-s8-5c12f36fe9e7` from revision `c8e1da94f5ad`. All four
attempts were in setup at the admission check.

| Run in `tla_scene_scale` | Etude attempt |
| --- | --- |
| `scene-w160l8-printings-u300-gru@40901` | `251f2aa324c5` |
| `scene-w160l8-printings-u300-gru@40902` | `d9922cca71c8` |
| `scene-w160l8-printings-u300-transformer@40901` | `3f2667dcf0aa` |
| `scene-w160l8-printings-u300-transformer@40902` | `fb50ddd0884a` |

#### Training outcome, 2026-12-05

All four writers finished u300 on their first attempt with Torch CUDA BF16.
The launcher recorded peak occupancy of seven runs on the shared Blackwell,
which makes the encoder equal-time comparison ineligible. Etude confirmed
deletion of `rp-pro6000-s8-5c12f36fe9e7` at 00:21 UTC. The settled launcher
record charges **USD 3.59 per writer** and shows **USD 16.56 committed**
against the study's USD 24.00 ceiling.

| Writer | Active s | Learner transitions | Raw bytes | Raw checkpoint SHA-256 |
| --- | ---: | ---: | ---: | --- |
| GRU 40901 | 18,281.15 | 14,409,469 | 20,358,528 | `52d08954f16399b84f428a3dcd524d5fdb39f7ff9e6426c3db4d77bf59eb232e` |
| GRU 40902 | 20,977.55 | 15,434,303 | 20,358,528 | `621a5ac48d9d0495725d0bfdaf3ea6e6f2371d338d9163043bf8cf0ec8528fc3` |
| Transformer 40901 | 23,655.95 | 13,805,964 | 21,394,816 | `ba63cc37d34ac806a306a53cfa450e1afb5e362b3e6e123ddd1c267a17444f4e` |
| Transformer 40902 | 23,387.63 | 13,914,421 | 21,394,808 | `89e8efb0f898157d38e8076aa85c8881c0d7a673d788b1f09a85384e1e9e57da` |

Each writer had zero nonfinite gradients, rejected steps and unreadable
games. GRU 40902 peaked at **13.48 GiB of allocator-reserved VRAM**, above
the frozen 11 GiB cap. This blocks wide-run eligibility. The Scene combat
attack and block saturation readings were unmeasured.

| Writer | Peak selected log-ratio | Peak all-action log-ratio | Mean update all-action log-ratio | RSS GiB | Reserved VRAM GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| GRU 40901 | 0.03761 | 0.08117 | 0.00157 | 4.01 | 4.13 |
| GRU 40902 | 0.04370 | 0.12500 | 0.00182 | 4.42 | **13.48** |
| Transformer 40901 | 0.06175 | 0.09375 | 0.00153 | 3.54 | 2.23 |
| Transformer 40902 | 0.04576 | 0.13210 | 0.00169 | 3.41 | 2.10 |

The retained cutoff receipts count each decision whose legal menu exceeded
64 once. They also count every alternative removed by the cap.

| Writer | Decisions over 64 | Total decisions | Alternatives dropped |
| --- | ---: | ---: | ---: |
| GRU 40901 | 1,250 | 14,409,469 | 81,037 |
| GRU 40902 | 8,639 | 15,434,303 | 2,368,929 |
| Transformer 40901 | 2 | 13,805,964 | 2 |
| Transformer 40902 | 376 | 13,914,421 | 14,369 |

GRU 40902 first crossed 11 GiB at u166, when it reached its 13.48 GiB
peak. Across training, 0.056% of its decisions exceeded 64 choices. The
cutoff receipts aggregate whole runs, so they provide no update-level
alignment with that allocator reading.

#### Encoder strength at u300

All 256 scheduled deal pairings on held-out indices 0–63 had a Torch CPU
float32 receipt and four valid Command-replayed legs. The first evaluation
delivered 214 pairings. The resumed evaluation delivered the remaining 42
at USD 0 in 846 seconds end to end. Both deliveries recorded engine source
`e1ba4a9169f0` and extension `5470f623411d`.

| Transformer seed | Packed GRU seed | Deals | Replayed games | Transformer score | 95% whole-deal interval |
| --- | --- | ---: | ---: | ---: | ---: |
| 40901 | 40901 | 64 | 256 | 53.12% | 48.83–57.42% |
| 40901 | 40902 | 64 | 256 | 50.00% | 45.70–54.30% |
| 40902 | 40901 | 64 | 256 | 55.47% | 51.17–60.16% |
| 40902 | 40902 | 64 | 256 | 50.39% | 46.48–54.30% |
| Pooled | Pooled | 64 | 1,024 | **52.25%** | **50.00–54.49%** |

The pooled interval averages the four seed pairings before resampling the 64
deal indices. It describes these four trained policies. The pooled score falls
below 55% and its lower bound equals 50%, so the study keeps the incumbent
encoder. The VRAM guard blocks any wide or contrast launch under this plan.

#### Strength against the controls

Every scored pairing below has 64 held-out deals and 256 valid Command-replayed
games in Torch CPU float32. Intervals resample whole deals.

| Scene u300 writer | Control | Scene score | 95% whole-deal interval |
| --- | --- | ---: | ---: |
| GRU 40901 | `native-v4` | 41.02% | 35.55–46.48% |
| GRU 40902 | `native-v4` | 41.80% | 36.72–46.48% |
| Transformer 40901 | `native-v4` | 36.33% | 30.86–41.80% |
| Transformer 40902 | `native-v4` | 40.23% | 34.38–46.09% |
| GRU 40901 | `screen-ep1@40901` u300 | 42.58% | 37.89–47.27% |

The local control pass stopped after 24 minutes when laptop free memory
fell below the 16 GiB reserve for larger runs. Etude retained 80 new deals.
A one-worker CPU recovery delivered the final 25 `native-v4` deals in 604
seconds and completed the full four-writer comparison. The recovery kept
the original match keys and used a fresh tournament name.

The frozen scorer's declared comparison grid had 2,178 outstanding pairings
before the latest recovery. `scene-cpu-recovery-pass2k-02` had delivered one
encoder u100 pairing. `scene-cpu-recovery-pass2l-01` delivered three more in
40 seconds on one laptop worker. All 12 games passed Command replay, and the
original match keys dropped out of the pending list.

The [recovery listing](#recover-outstanding-deals-on-cpu) and frozen score
reader agreed on every outstanding key. An outstanding count above zero marks
an incomplete panel. The scorer withholds intervals for incomplete pairings.

| Panel | Admitted | Scheduled | Outstanding |
| --- | ---: | ---: | ---: |
| `encoder-u100` | 77 | 128 | 51 |
| `encoder-u200` | 25 | 128 | 103 |
| `encoder-u300` | 256 | 256 | 0 |
| `native-v4-u100` | 34 | 128 | 94 |
| `native-v4-u200` | 69 | 128 | 59 |
| `native-v4-u300` | 256 | 256 | 0 |
| `screen-ep1-u300` | 167 | 512 | 345 |
| `screen-ep1-u400` | 141 | 512 | 371 |
| `screen-ep2-u300` | 0 | 512 | 512 |
| `screen-ep2-u400` | 0 | 512 | 512 |
| `anchor-u2000` | 0 | 128 | 128 |
| **Total** | **1,025** | **3,200** | **2,175** |

Mini-r2 had an active evaluation and a queue. The laptop ran the bounded
chunk above, and the earlier three-worker sweep crossed its memory reserve.
The shared Etude launcher's frozen-source quote failed on the experiment
module's `train_paired` entry point. The remaining grid awaits sustained CPU
capacity with the verified runtime.

### Wide critic diagnostic

With a fixed forward mode at w384l4, both printings paths use the same
graph and differ only in their program vectors. On MPS BF16, cache
grouping changed program vectors by `1.19e-7`. The first appreciable
amplification was at trunk block 2 (max delta `0.00195`). It reached
`0.015625` at the BF16 `value_node` projection, then `0.00368` after
pooling and `0.000130` at the final critic. Running only `value_node`
in float32 changed that final delta to `0.000184`, within the original
`0.002` tolerance but larger on this device. CPU float32 stayed within
`5.97e-7`. The L4 evidence identifies warm printing-group differences
as the input to the failing critic. Its intermediate-stage measurement
and float32 projection probe still require CUDA. Shared forward arithmetic
stays fixed, and w384l4 remains excluded.

## Scoring & guards

**Endpoint amendment, 2026-12-04.** The fresh cohort's primary comparison
uses equal updates at u300. Apply the frozen Pass 3 switch bar to this
score. Equal active time is a secondary result when the recorded
allocation contains exactly the four writers and their clocks qualify.
The shared GPU template can serve additional jobs, so occupancy determines
whether an equal-time result is available.

The study keeps seeds 40901 and 40902, saves every 50 updates, and uses the
2,000-step learning schedule submitted with the four u300 runs.

All primary evaluations run locally on Torch CPU `float32` (USD 0.00) using
vectorized paired play (`manabot.eval.tla_trophy_deals.play_batch`) with
Command replay over all four crossed deck/seat legs per deal:

- **Primary endpoints (64 deals, `held_out_deal(0..63)`):**
  - `w160l8-transformer` vs `w160l8-gru` across all four seed pairings (1,024
    crossed games) at `u300`. Equal-time scoring for the fresh cohort requires four verified writer
    starts on the same supported GPU allocation.
  - Each trained arm vs `native-v4` (fresh Torch `float32` games; archived
    heuristic curves stay out of primary tables).
  - `w160l8` arms vs archived `v11 w160l8` (`screen-ep1@4090{1,2}` and
    `screen-ep2@4090{1,2}`) at `u300`, and against the same runs’ `u400` strength anchors.
  - `w384l8` and the contrast arm vs `Scene w160l8`, archived `w384l8-qk`,
    `screen-ep2`, and `native-v4`.
- **Progress milestones (32 deals, `held_out_deal(0..31)`):** `u100` and `u200`.
- **Champion anchor (32 deals, `held_out_deal(160..191)`):** each endpoint vs
  archived `tla_trophies_colab_500k_v2/w160l8@40902` at `u2000`.
- **Uncertainty & appendices:** Count a draw as `0.5`, average the four
  crossed legs (and seed-pair scores where pooled) within each deal, and
  resample the 64 deal indices for 95% bootstrap intervals; report individual
  seed pairings alongside pooled intervals. Any score-triggered extension past
  64 deals (up to 160 deals) is reported only as an exploratory appendix.
- **Five training guards:**
  - `numerical/rejected_steps == 0` and `numerical/nonfinite_count == 0`
  - `behavior_log_ratio_selected_abs_max < 0.2`
  - Per-process memory guardrails carried forward from the L4 bench: `coordinates/rss_bytes <= 24 GiB` and
    allocator-reserved peak VRAM `coordinates/vram_peak_bytes <= 11 GiB`
- **Descriptive diagnostics:**
  - The peak all-action `behavior_log_ratio_abs_max` and the mean of the
    per-update `behavior_log_ratio_abs_mean` across u1–u300 for each Scene run.
  - Deal completeness (`scheduled`, `delivered`, `complete` with 4 valid
    Command-replayed legs), configured evaluation precision and the recorded
    backend, device and any precision receipt.
  - Unreadable games from the settled attempt ledgers. Stored training cutoff
    reports give the total decisions, decisions over 64 and dropped
    alternatives. Absent receipts appear in `missing_readings` and their
    counts are null.
  - Combat-probe saturation (`combat/attack/saturated`,
    `combat/block/saturated`) explicitly marked **unmeasured** for Scene

### Read the frozen scores

In a checkout at `e7b6dc71b` with the matching `managym` extension, run the
read-only score command below. The scoring environment is
`52122c1c97a923ccab1cb5157590c9045bc0558eb48625fa3dcf1e53fb3ecb20`.
The reader matches the recorded writer configurations and computes the
environment from the checkout. The shared launcher uses Etude SDK 0.5.3.

```sh
doppler run -p manabot -c prd -- uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  python -c 'from experiments.tla_scene_scale import main; main()' \
  --source r2://manabot/jobs > scene-scores.json
```

The JSON readout includes verified checkpoints, active clocks, execution
receipts, incomplete deal indices and guard readings. `training_diagnostics`
joins to the scored Scene checkpoints by line. If the launcher is
unreachable, `launcher_unavailable` marks placement and terminal cause as
unavailable while the readout retains stored checkpoints, metrics and
scores supported by the stored records. `equal_time` distinguishes pending
evidence from a known ineligible comparison. The [four-writer placement
rule](#corrected-u300-launch) defines the equal-time window.

`encoder_choice` shows the encoder selected by the equal-update u300 score.
`encoder_for_wide_run` reports readiness after all four writers pass the guards
and the u300 head-to-head, native-v4 and archive deliveries are
replay-complete, including the strength anchors. The readout lists missing
checkpoint pairings and incomplete deliveries. The scorer withholds pooled
scores until all four seed pairings have all four valid legs and a Torch CPU
float32 execution receipt on every deal. The Etude HTML curves show raw game
results. Use the JSON readout for admitted intervals and encoder selection.

`rejected_deals` lists delivered scores whose receipt failed admission, with
their raw score, match key and supplying run.

### Recover outstanding deals on CPU

From the same `e7b6dc71b` checkout, set `scene_recovery` to the absolute path
of [the recovery script](../recover_scene_scale_deals.py) in the current
checkout. The script validates the four writer roots and the frozen environment
identity. Without a run name it lists the comparison, deal index and exact
outstanding match key from the full declared grid on each line. Panel counts
and checkpoint gaps go to standard error.

```sh
doppler run -p manabot -c prd -- uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  python - --source r2://manabot/jobs < "$scene_recovery" > scene-outstanding.tsv
```

To deliver the pending keys, fetch the pinned corpus into the frozen checkout,
then use a fresh run name and a local directory for replay receipts. Write
runs require the recorded engine source `e1ba4a9169f0` and extension
`5470f623411d` digests. Use `--limit` to bound a recovery chunk. Etude preserves
the original deliveries and the score reader checks replacements for four
valid legs and Torch CPU float32 execution.

```sh
doppler run -p manabot -c prd -- uv run --extra artifacts python -m manabot.data fetch \
  experiments/data/mtg409/pools-v2/corpus.json
doppler run -p manabot -c prd -- uv run --no-sync --with 'etude-sdk[eval,s3]==0.5.3' \
  python - --source r2://manabot/jobs --run scene-cpu-recovery-01 \
  --directory ./scene-cpu-recovery-01 < "$scene_recovery"
```

At the previous one-worker control rate, the remaining grid is roughly 15
worker-hours.
Use `--workers` to match the host's CPU and memory budget. A one-worker
recovery peaked at 0.88 GiB RSS and took 604 seconds for 25 deals. The
three-worker laptop sweep stopped at 12.4 GiB free, below the 16 GiB reserve.
Allow at most one worker on the laptop within that reserve.

### Archived v11 recipe benchmarks

Each archived opponent is pinned by full SHA-256 digest, byte count, and
recorded `training_seconds` from its Etude milestone, and seated as a whole
recipe benchmark:

| Benchmark | Run address | Seed | Active s | SHA-256 prefix | Recipe notes |
| --- | --- | ---: | ---: | --- | --- |
| `screen-ep1 u300` | `tla_aligned_bf16/screen-ep1@40901` | 40901 | 18,712 | `6897cd27dc9c` | 33,978,842 bytes |
| `screen-ep1 u300` | `tla_aligned_bf16/screen-ep1@40902` | 40902 | 19,799 | `faa1dd2625d9` | 33,978,842 bytes |
| `screen-ep2 u300` | `tla_aligned_bf16/screen-ep2@40901` | 40901 | 22,912 | `33ff427c1484` | 33,978,842 bytes |
| `screen-ep2 u300` | `tla_aligned_bf16/screen-ep2@40902` | 40902 | 23,856 | `f78dde4b91ee` | 33,978,842 bytes |
| `screen-ep1 u400` | `tla_aligned_bf16/screen-ep1@40901` | 40901 | 25,462 | `f7a23886b03b` | `v11 w160l8` `5×32`, FFN 1,280, 1 ep, no QK norm / z-loss |
| `screen-ep1 u400` | `tla_aligned_bf16/screen-ep1@40902` | 40902 | 26,027 | `ae53acd268c6` | `v11 w160l8` `5×32`, FFN 1,280, 1 ep, no QK norm / z-loss |
| `screen-ep2 u400` | `tla_aligned_bf16/screen-ep2@40901` | 40901 | 31,286 | `c4c90b1b86aa` | `v11 w160l8` `5×32`, FFN 1,280, 2 ep, no QK norm / z-loss (`tla-v2`) |
| `screen-ep2 u400` | `tla_aligned_bf16/screen-ep2@40902` | 40902 | 32,458 | `270fe6f64875` | `v11 w160l8` `5×32`, FFN 1,280, 2 ep, no QK norm / z-loss (`tla-v2`) |
| `w384l8-qk u400` | `tla_w384l8_promotion/w384l8-qk@40901` | 40901 | 26,674 | `d69f44914b3e` | `v11 w384l8` `6×64`, FFN 1,536, 1 ep, QK norm + z-loss, 2-slot Colab L4 |
| `w384l8-qk u400` | `tla_w384l8_promotion/w384l8-qk@40902` | 40902 | 27,509 | `6eea03deb735` | `v11 w384l8` `6×64`, FFN 1,536, 1 ep, QK norm + z-loss, 2-slot Colab L4 |
| `u2000` anchor | `tla_trophies_colab_500k_v2/w160l8@40902` | 40902 | 206,866 | `26ff27b76cff` | `v11 w160l8` `8×20`, `float32`, anchor on deals `160..191` |
