# MLX backend (Apple Silicon)

`manabot.backends.mlx` runs every `ActorCritic` configuration the PyTorch policy
builds, both maintained updates (`damped_policy` and `ppo`), live-token
attention, and autoregressive belief sampling and fitting in
[MLX](https://ml-explore.github.io/mlx/) on Apple Silicon. It loads
the portable policy files training writes
([policy checkpoints](README.md#policy-checkpoints)), writes and loads portable
`belief.safetensors` samplers, and uses PyTorch as its numerical reference
([parity check](README.md#parity-check)). The ordinary pilot gates timing on
those checks. The [MPS retest](../../experiments/reports/mps_retest.md) explicitly
measures approximate half-precision arms too; it reports failing tolerances
alongside timing and does not treat execution as numerical equivalence. Local
evaluation and baseline verification can also run through MLX in explicit CPU
float32 without importing PyTorch. The shared evaluation loader selects MLX on
Apple Silicon when the extra and Metal are available.
[Etude evaluation](../../docs/evaluation.md#etude-evaluation)

```python
from manabot.backends import resolve

backend = resolve("mlx")
policy, obs_space = backend.load_policy(".runs/example/self-play-raw.safetensors")
policy.cache_programs()  # inference with fixed weights: encode the catalog once
logits, values = policy.evaluate(policy.prepare(observation, inference=True))
```

`observation` is a native `ObservationBatch` or an `ObservationSelection` over it.
`prepare` checks it as the PyTorch policy does and builds the same `Prepared`
batch (`manabot.policy.prepare`): every integer lookup (definition rows, record
vocabulary, legal actions, packed GRU schedules, shared-effect routes, belief
rows, recent events, decision-memory prefixes and live-token coordinates) happens
on the host, so the MLX graph holds only gathers, scatters and arithmetic.
`inference=True` drops the object and fact
columns no row uses, exactly as PyTorch CPU inference does. `evaluate` returns
NumPy logits `[B,A]` (-1e8 off the legal support) and values `[B]`, like the
PyTorch policy. Calling `policy(batch)` returns MLX arrays with logits `[B,A]`
and values `[B]` (signed expected outcome `P(win) - P(loss)` for
`categorical_wdl`, scalar `[B]` otherwise); `policy.forward_distribution(batch)`
returns the raw critic output (`[B,1]` or `[B,3]` logits).

`backend.load_policy` reads the container and returns a policy in evaluation
mode. An older `.pt` policy raises
`NotAContainer`, saying to
[convert it](README.md#convert-an-older-pt-checkpoint) first:

```sh
uv run python -m manabot.backends.convert .runs/example/checkpoint.pt
```

## Install

The `mlx` extra is optional and installs only on macOS with Apple Silicon:

```sh
uv sync --extra mlx
```

Importing `manabot.backends.mlx` without it raises `ImportError` naming the
extra. It is the only package that imports MLX, and no other manabot module
imports it, eagerly or lazily (`tests/test_package_boundaries.py` enforces this).

## What the backend covers

MLX supports every `ModelConfig` the Torch `ActorCritic` builds: catalog and
hashed record vocabularies (`world="world"` and `world=None`), scalar and
`categorical_wdl` critics, every `value_aggregation` mode (`masked_mean`,
`historical_mean`, `value_token`, `attention_readout`), table attention on or
off (`attention_on`), QK-RMSNorm and exclusive self-attention
(`attention_qk_norm`, `attention_exclusive`), stream normalization, focus and
policy FiLM,
`recent_events`, belief rows (`BeliefPolicy.admit_belief`), and whole-game
`decision_memory` (`gru` and `transformer`, 1 or 4 summaries, including
`pretrained_memory_branch` warm starts). Policy input v11 uses the same
saved column readings as Torch. Collection and learning support both updates
(`damped_policy` and `ppo`), bucketed shapes, bounded execution chunks, and
live-token layouts on both `mps` and `cpu`. All five shipped recipes (`local`,
`baseline`, `elemental`, `belief_policy` and `belief_sampler`) accept
`backend="mlx"`.

Run one fresh baseline iteration on Apple Silicon with the recipe’s model,
learning rule and both-seat routing. Self-play pads to bucketed shapes; live
tokens are a direct `MLXActorCritic` option that self-play enables only on
CUDA. Give each run a new output directory.

```python
from pathlib import Path

from manabot.backends import resolve
from manabot.recipes.baseline import BaselineConfig, settings
from manabot.training.loops.self_play import fresh_iteration

recipe = settings(BaselineConfig(device="mps")).model_copy(
    update={"streams": 2, "games_per_stream": 1}
)
result = fresh_iteration(
    recipe, backend=resolve("mlx"), seed=19,
    out=Path(".runs/mlx-baseline"),
)
print(result.checkpoint, result.counts.learner_transitions)
```

The ordinary self-play loop and `fresh_iteration` share policy creation,
collection, learning, EMA and milestone export. The output directory holds
`policies/00000001-raw.safetensors` and, when averaging is enabled,
`policies/00000001-ema.safetensors`. Both readers can load either file.
The returned policies are the live sources of those exports. Frozen-choice inspection
reads them on MLX using the NumPy corpus and its offer and object permutations.

### Tracked training and recovery

Run the bounded local recipe through one update on MLX, then continue the same
run from its saved update boundary:

```sh
uv run --extra mlx etude train manabot/recipes/local.py --config '{"backend":"mlx","device":"mps"}' --until updates=1
uv run --extra mlx etude train manabot/recipes/local.py --resume --until updates=2
```

Each attempt writes raw and EMA policy exports under `out/policies/`
(`00000001-raw.safetensors`, `00000001-ema.safetensors`, and after resume
`00000002-raw.safetensors`, `00000002-ema.safetensors`) and commits an atomic
update save selected by `out/state/current.json`. A stop before the first update
saves update 0. Both backends write the following files under
`out/state/save-NNNNNNNN/`.

```text
out/state/save-00000001/
  state.json            Etude clocks, seed, commit, file inventory and Counts
  continuation.json     framework-free host state (stream roots/prefixes, host and minibatch RNGs)
  learner.safetensors   canonical float32 raw/EMA weights, Adam state and integrity manifest
  sampling.safetensors  backend sampling RNG arrays keyed by sampling_domain
```

- `continuation.json` (framework-free host state, schema 2): global-slot stream
  state (0-action roots for `complete-games`, committed action prefixes for
  `exact-quota`, opened fresh roots for snapshot collectors), `learned_game_rows`,
  the opponent RNG when `behavior="random"`, the minibatch RNG, and Python/NumPy
  RNGs;
- `learner.safetensors` (`schema="canonical-v1"`): canonical float32 raw and
  optional EMA weights, Adam `step` and moments, per-parameter `param_steps`,
  `precision`, `has_ema`, observation config, admitted setup with input readings
  and lookup-buffer digests,
  and SHA-256 digests binding `Counts`, `continuation.json` and
  `sampling.safetensors`;
- `sampling.safetensors`: backend sampling RNG arrays (`rng.collector`,
  `rng.mlx` for `sampling_domain="mlx"`; `rng.collector`, `rng.torch.cpu`, and
  optional `rng.torch.cuda` / `rng.torch.mps` for Torch domains).

Because both backends write this layout, a launched Torch run can continue on
MLX when the model and precision match and the parent's worker pool can run
MLX on the requested device.

```sh
uv run --extra mlx etude continue --run RUN --until updates=4 --config '{"backend":"mlx","device":"mps"}'
```

Before mutating weights or opening native streams, resume validates model
settings, saved column readings, precision, EMA presence, lookup-buffer digests,
schema, the `Counts`/`continuation.json`/`sampling.safetensors` digests,
parameter and Adam names, dtypes, shapes, finiteness and `param_steps` bounds.
It restores weights, EMA and Adam state, reopens streams directly into their
committed roots or replayed action prefixes (verifying every slot's native state
digest, chooser and decision-memory cursors, including across changed worker
counts), and installs host RNGs. Prefix replay rebuilds native game statistics
and preserves any recorded policy probabilities and values. Policy cutoff counts
and durable game records resume with live play.

Within the same `sampling_domain` (`"mlx"` across CPU/MPS), `sampling.safetensors`
restores collector and MLX RNGs too: on CPU float32, stopping between updates
(via `--until` or `ETUDE_STOP_FILE`) and resuming reproduces the next update's
native decisions, work counters, weights, EMA and Adam arrays identically. Each
attempt measures its own elapsed time. On Metal, stream keys, slots, action
traces, state digests and restored arrays match
identically, while subsequent GPU arithmetic follows Metal's float32/bf16
repeatability.

Across sampling domains (Torch → MLX or MLX → Torch), resume still verifies
`sampling_sha256` (tampering fails closed), ignores the incompatible generator
arrays, reseeds sampling deterministically from `(run.seed, counts.updates)`,
and logs `run/sampling_reseeded=1` on the first resumed update. On Torch → MLX,
a conditional parameter can have fewer Adam updates than the global step.
MLX restores its original moments and uses its own update count for bias
correction, including on its first gradient. The first resumed update reports
the number of these parameters in `run/adam_steps_aligned`.

Legacy Torch saves (`learner.pt`) are refused on both backends before
model/reading diffing or tensor loading with a message pointing to manabot
0.2.5 or warm-starting a new run from the run's published policy.
Pre-unification MLX `training.safetensors` saves are refused explicitly on both
backends. A missing file, digest mismatch or
nonfinite Adam state fails admission before the loop installs learner tensors.
A corrupt action prefix or incompatible stream geometry fails during collector
reconstruction, before the loop can update `state/current.json` or publish a
milestone. Portable policy exports under `out/policies/`
remain separate and can start a fresh learner on either backend.

A numerical failure ends the attempt. Under `numerical-incident/`, the JSON
record names the invariant (`nonfinite_gradients` before Adam,
`nonfinite_parameters_after_step` after Adam), attempted update and last policy
exports. `tensors.safetensors` retains bounded evidence from up to 16 rollout
rows within 32 MiB. `state.safetensors` holds the failure-time model, Adam, EMA
and RNG state when their tensors fit within 512 MiB.

### Local evaluation and baseline verification

Score an exported policy against an anchor or another policy through MLX on CPU
without importing PyTorch:

```sh
uv run --extra mlx python -m manabot.eval.local \
  --backend mlx \
  --checkpoint ~/.etude/track/local/out/policies/00000002-ema.safetensors \
  --opponent heuristic --deal-seed 101 --out .runs/local-mlx-check --seconds 300
```

```text
completed: 1/1 complete deals; 4/4 games; evidence: .runs/local-mlx-check/panel
score: 0.500 (1 deal block; uncertainty unavailable from a single deal); local-check-not-admission
```

In Python, `manabot.eval.evaluation.evaluate_local(..., backend_name="mlx")`
runs the same scalar CPU game children through MLX, and
`manabot.recipes.baseline.evaluate` uses `config.backend`:

```python
from pathlib import Path

from manabot.recipes.baseline import BaselineConfig, evaluate

report = evaluate(
    BaselineConfig(backend="mlx", device="mps", updates=2),
    Path("~/.etude/track/baseline/out").expanduser(),
    seed=0,
)
print(report.learning.verdict, report.learning.gain)
```

Both resolve MLX with explicit `precision="float32"` for CPU verification
at every checkpoint width. `backend_name` is execution-only and does not enter
`EvaluationRequest` or `EvaluationKey`, so registration digests and existing
evaluation directories stay unchanged.

### PPO and belief sampling

Train one Gray Ogre PPO update, then fit the sampler from the registered final
policy. Use the same fresh experiment label on both commands so Etude delivers
the policy checkpoint as the sampler job's `start` input.

```sh
uv run --extra mlx etude train experiments/belief.py --experiment belief-mlx --job policy --config '{"backend":"mlx","device":"mps"}'
uv run --extra mlx etude train experiments/belief.py --experiment belief-mlx --job sampler --config '{"backend":"mlx"}'
```

The sampler job writes `histories.json` with the policy's SHA-256, fits the
autoregressive sampler on the training games, and registers
`belief.safetensors` at step 4. Its output directory is
`~/.etude/track/belief-mlx/sampler@0/out/`.

Both Torch and MLX write `belief.safetensors` in one portable container holding
float32 parameters under canonical names alongside the format, schema, dataset,
policy, world, hyperparameter and metric metadata. `load_belief_sampler` checks
exact bytes and every binding identity, so a sampler trained on MLX loads in
Torch (and vice versa) with matching `log_prob`. Both backends accept only
`belief.safetensors` and refuse legacy `.pt` archives or other non-safetensors
payloads with a `ValueError` naming "unknown sampler checkpoint format", which
says to fit the sampler again or read it with manabot 0.2.5.

### Conditional opponent hands

`resolve("mlx").hand_prediction.load_hand_predictor(path, device=...)` loads a
hand predictor trained by either backend. The predictor runs in float32 on CPU
by default. Pass `device="mps"` to score on Metal. It encodes the viewer's
observation using cached catalog programs, then scores each proposed deck
and partial hand on its own card axis.

Set `SelfPlay.hand_belief` with MLX self-play to fit the predictor from recorded
closed games on the configured device. Switching between Torch and MLX on
resume carries over the predictor weights, AdamW moments and parameter update
counts, journal cursor, replay buffer, and private NumPy RNG.
[Closed-decklist search and co-training](../README.md#learned-opponent-hand-predictor)

### Architecture mirror and execution

Both backends use the input versions admitted by `ObservationConfig`. Each MLX
parameter path names the corresponding component in the Torch state dict.

- object embeddings, perspective vector and optional belief rows;
- the catalog GRU or `card_definitions` embedding, and catalog or hashed fact
  and shared-effect encoders;
- optional `recent_events` and `decision_memory` (`gru` or `transformer`)
  encoders;
- the optional attention stack. Under a live-token layout, projections, norms,
  memory gating and the MLP operate on `[L, D]` packed objects. Fused
  `mx.fast.scaled_dot_product_attention` uses `[B, H, max_live, d]` Q/K/V.
  Each forward reuses the compact batch and slot coordinates and additive
  key mask stored in `Prepared`.
- action heads, name candidates and the scalar or `categorical_wdl` critic with
  every `value_aggregation` mode.

The MLX learner encodes the catalog definitions referenced by each prepared
batch. With bucketed shapes it selects those definitions after trimming the
observation. For attention it sorts observations by live object count and packs
equal groups separately when that saves dense slots: two groups below 192 rows,
three below 256 and four from 256. Otherwise it uses the object columns present
anywhere in the batch. It restores the
bucket's object coordinates before the critic and action focus lookups.
Bucketed learner batches also encode only live fact rows, scattering each into
its own observation's objects.
For fixed-weight inference, `policy.prepare_inference()` enters evaluation mode,
casts weights once to the selected compute dtype and caches the full encoded
catalog. `cache_programs()` requires evaluation mode. Attention runs eagerly.
`clear_cache()`, a device change via `to(device)`, and a precision change via
`set_precision(...)` invalidate the cached catalog encodings. Clear the cache
before evaluating with updated weights.

The clipped surrogate computes its likelihood ratio in float32 on MLX and
float64 on PyTorch. The Apple GPU lacks float64. Ordinary ratios can differ
by rounding, and the numerical checks reject a float32 ratio that overflows.

## Layout mapping

`checkpoint.py` maps the container's canonical parameters to MLX's layout:

- **Attention.** Canonical packed in-projections (`mha.qkv_weight` /
  `mha.qkv_bias` on board attention and `self_attn.qkv_weight` /
  `self_attn.qkv_bias` on the decision-memory transformer, `[3·d, d]` / `[3·d]`)
  split, in that order, into `query_proj`, `key_proj` and `value_proj` of MLX's
  `MultiHeadAttention`.
- **GRU.** `PackedGRU` holds `Wx`, `Wh`, `input_bias` and `hidden_bias`, with
  gates ordered reset, update, new. All four tensors copy unchanged. Keeping
  both biases preserves their independent Adam moments and their separate
  contributions to the global gradient norm used for clipping.
- **Containers.** `nn.Sequential` children `N` become `layers.N`.

Every canonical parameter maps to MLX arrays, or loading fails naming the key.

## Learner

Both updates use the shared training objectives. `manabot.backends.mlx.rl` implements the
full `RL` surface (`UpdateBackend`), including scalar and categorical WDL critic
terms (`categorical_lambda_returns`, `categorical_value_loss`,
`outcome_probabilities`, `expected_outcome`) and PPO standardization
(`standardized_advantages`). `manabot.backends.mlx.learner.Learner`
differentiates the loss closure an update hands it, clips the global gradient
norm and applies bias-corrected Adam with epsilon 1e-5. Both maintained
updates run on MLX. PPO prefetches one host batch ahead in `AdmittedRows`.
Each logical optimizer step reads its execution chunks' policy and objective
checks together with the diagnostic scalars. A rejection rebuilds the first
failing chunk's observation and keeps the current master weights and Adam
state.

```python
import numpy as np

import manabot.backends.mlx as backend
from manabot.recipes.builders import move_learning
from manabot.training.learning import Learning
from manabot.training.updates.damped_policy import update_damped_iteration
from manabot.training.updates.ppo import update_iteration

learner = backend.learner.Learner(policy, minibatch_rows=64)
damped = update_damped_iteration(
    backend, learner, batch, move_learning(), iteration=1
)
ppo = update_iteration(
    backend, learner, batch, Learning(), progress=0.0, rng=np.random.default_rng(0)
)
```

`batch` is a `RolloutBatch` as either backend's collection writes it. Check
diagnostics against the torch backend on the intended batch, weights and
precision using the parity command below. Host return recursions
(`transition_gae`, `categorical_lambda_returns`) and advantage selection live
once in `manabot.policy.returns` in NumPy, and the surrogate ratio is float32
([what differs](README.md#algorithms-are-written-once)).

`Learner.step(..., recorder=observer)` accepts the shared `StepRecorder`
protocol (`manabot.training.updates.health.StepRecorder`). On sampled steps (the
first step of iteration 1 and every 25th iteration under `OptimizerHealth`),
MLX retains zero-copy pre-step parameter references, computes per-leaf squared
sums on device in float32 after the gradient finiteness check, and reduces them
in host float64. The sample includes global pre/post-clip gradient norms,
pre-clip gradient and pre-step parameter norms by module, critic readout
(`value_head.`, `value_readout.`) and optional `value_token` gradient norms,
and missing/zero/nonzero/frozen tensor counts. After a finite optimizer step,
the sample includes absolute and relative L2 parameter displacement. MLX returns
zero gradients for unused trainable leaves, which count as zero tensors. A
missing tensor means the gradient tree has no entry for a trainable parameter.
The recorder keeps the pre-step sample if Adam produces a nonfinite parameter.
Unsampled steps skip the measurement reductions and weight snapshots.
Disabling sampling preserves the collected actions and learned weights.

The forward, backward and gradient-clipping stages run eagerly: packed GRU
schedules and legal-action counts change with every batch, so a compiled graph
would retrace per call. Only the GRU cell, its reverse, and the Adam optimizer
step are compiled (`mx.compile`). Each `PackedGRU` gathers and projects its
tokens once, and its recurrence is an `mx.custom_function` with a hand-written
VJP: autograd never traces the per-step slices, whose whole-input zero
cotangents would make the backward quadratic in the number of steps.
Collection samples once per group across execution chunks.

`Adam` compiles each leaf's moment update and parameter step into one fused
kernel by default. MLX reuses the trace for the same gradient paths, moment
layout, and array shapes and dtypes. A restore with lagged leaves can add a
trace. The optimizer passes the learning rate as a float32 array, so rate
changes reuse the trace. `Adam.state` is a flat dictionary keyed by MLX tree
path (`step`, `learning_rate`, `<leaf>.m`, `<leaf>.v` and, for a leaf restored
behind the global step, `<leaf>.lag`); the lags enter the step read-only. The
parity tests require exact agreement on CPU and
exact moments and step counts on Metal. Metal weights use `rtol=1e-6` and
`atol=1e-7` to allow for fused rounding. For eager parity checks or debugging,
replace the optimizer before setting the learning rate, loading saved state,
or stepping.

```python
from manabot.backends.mlx.learner import Learner
from manabot.backends.mlx.optimizer import Adam

learner = Learner(policy, minibatch_rows=64)
learner.optimizer = Adam(compiled=False)
```

Portable exports contain the policy’s float32 parameters and lookup buffers.

### Profile captured learner minibatches

Replay the learner arrays and initial policy from a Torch capture (`CAPTURE`, a
`torch.capture` directory) on the Apple GPU.
The first minibatch warms the path. Each subsequent batch contributes one sample
to the reported medians.

```sh
uv run --extra mlx python -m scripts.profile_mlx_learner CAPTURE --bucketed --precision bfloat16 --out profile.json
```

Omit `--bucketed` for padded shapes. Precision defaults to float32. The output
records admission and host preparation, full loss and gradients, and clipping
plus Adam. Two controls replay the same loss at the same weights. The first
reuses the catalog table. The second also reuses the attention and MLP outputs,
passing gradients through to the object inputs. Differences between controls
estimate the cost of the skipped work. Each sample records its maximum control
loss difference. Repeated bfloat16 forwards can vary at fixed weights, so the
bfloat16 controls use the existing 1% relative loss tolerance. Only the full
gradient advances Adam.

Results, machine and cost are in
[the MLX pilot report](../../experiments/reports/mlx_pilot.md).

## Compute precision

A policy built without a precision uses bfloat16 at `hidden_dim >= 160` and
float32 below it (`manabot.backends.mlx.arrays.default_precision`). The
automatic evaluation probe uses the same width floor and checks Metal support.
Managed evaluations declare a precision in the experiment.
([Etude evaluation](../../docs/evaluation.md#etude-evaluation))

Fresh and tracked self-play use `SelfPlay.precision`,
including when starting from a portable checkpoint. An explicit precision on
`resolve("mlx", precision=...)` must agree with the recipe. Resuming any tracked
run requires the precision recorded in `learner.safetensors`.

```python
from manabot.backends import resolve
from manabot.backends.mlx.learner import Learner

backend = resolve("mlx", precision="bfloat16")
policy, obs_space = backend.load_policy(".runs/example/checkpoint.safetensors")
learner = Learner(policy, minibatch_rows=64)  # inherits the policy's precision
# Alternatively: Learner(policy, minibatch_rows=64, precision="float32")
```

`MLXActorCritic` and `assemble` accept `precision="float32"` or
`precision="bfloat16"`. An omitted precision follows the model width.
`runtime.create_policy` also accepts the training spelling `bf16`. The parity command always names its precision (float32 unless
`--precision` says otherwise). It is an execution option, not a change
to the checkpoint's stored float32 weights. `policy.set_precision(...)` changes
the compute dtype for inference and learning. It raises after an in-place
bfloat16 `prepare_inference()`.

Weights and floating activations use the selected compute dtype inside the
forward; gradients return through those casts to float32 master weights.
Loss arithmetic, global clipping and Adam state remain float32; bfloat16 keeps
float32's exponent range, so no loss scaling is used. A nonfinite objective or
gradient refuses the step before changing parameters or Adam state; it never
silently skips a step. Logits, values, log-softmax and sampled action log probabilities
are float32 for both behavior and learner evaluation. Both paths promote before
the same masked log-softmax and use `rl.action_logs` to read the selected log.

Public forwards select precision automatically. Collection holds
`policy.forward_precision()` across all draws from the frozen policy and
reuses its encoded catalog. Each draw evaluates its actions, values, policy logs
and numerical check in one readback, including WDL probabilities when enabled.
When a group spans multiple chunks, Metal finishes each forward before launching
the next so intermediate activations fit the execution row limit. A failed check
keeps the sampling key and reruns the rejected chunk for the numerical incident.
Leaving collection restores the master weights and clears the catalog before
learning. Custom inference loops can use the same context manager while their
weights are fixed.

Check a checkpoint and real capture with the selected dtype (add `--bucketed`,
`--device` or `--threads` as needed; `--backend torch --device mps --precision bfloat16`
uses the same half-precision gates, see [parity check](README.md#parity-check)):

```sh
uv run --extra mlx python -m manabot.backends.parity capture/initial.pt --capture capture --backend mlx --precision bfloat16 --bucketed
```

| Precision | Legal logits, max absolute | Values, max absolute | Loss arithmetic | Full-gradient error |
|---|---:|---:|---:|---:|
| bfloat16 | 0.001 | 0.01 | 0.1% | ≤ 0.15 |

The gradient error is the full gradient's error norm divided by the larger of
the minibatch's reference norm and the median reference norm over the checked
minibatches. A minibatch whose reference gradient nearly cancels has an
unstable direction, so its cosine is reported rather than gated; its error is
judged against a typical step instead.

Loss differences are relative to the reference's policy plus critic term
magnitudes. Loss arithmetic feeds the backend's own forward outputs through
the float32 reference objective, so it catches a loss that reads padding or
normalizes over the wrong rows while ignoring forward rounding. The
end-to-end loss difference is reported, not gated, in bfloat16: on unchanged
padded layouts, bfloat16 critic outputs within the 0.01 value gate move the
critic term by up to 22% and the loss by up to 4% of the term magnitudes
([MLX bfloat16 learner loss](../../experiments/reports/eval_throughput.md#mlx-bfloat16-learner-loss-mtg-693)).

`MLXBackend.load` accepts optional `device` and `precision` (defaulting to
`mps` and the backend's configured precision) and places
the policy on that device with no silent fallback.

The bound was calibrated on the retained real-input w384/w768 checks in
the [MPS retest](../../experiments/reports/mps_retest.md), source `140eec28d`. It
remains a numerical gate; passing those cases does not establish general
equivalence or equivalent optimization trajectories.
Half still requires a finite clipped Adam step and reports the minimum
per-tensor cosine and the maximum post-step parameter difference. It does not
apply float32's 1e-6 post-step bound: the retained half deltas exceed it.
Float32 keeps its existing per-tensor cosine and post-step gates unchanged.

Run this preflight on the intended weights and inputs: half support, default
or explicit, means the API executes that dtype, not that an input passes its
gate or trains equivalently. Float32 passed each real-capture check below. Half did not:

- Two-row captures: bfloat16 failed once at 1.07% relative loss
  difference against 1%, and passed on one later capture.
- Four 8-row minibatches at w64l2 and w384l8: bfloat16 at w64 reached a
  full-gradient cosine of 0.9315 against ≥ 0.99; bfloat16 at w384 failed only
  the relative-loss gate, on near-zero losses.

The [report's QA table](../../experiments/reports/mps_retest.md#later-small-capture-qa-2026-11-13)
has each measurement. Both loss failures came from the end-to-end loss gate
that loss arithmetic has since replaced.
