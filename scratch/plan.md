# MTG-536 — Per-module health norms and GameObjectAttention stabilization switches

## Outcome

Two things change for someone training a manabot:

1. Every sampled health step (iteration 1 and every 25th) logs one pre-step
   parameter norm and one pre-clip gradient norm per policy module, with each
   object-attention layer its own module, so a collapse in `policy_head` or in
   one layer of an 8-layer stack shows even when the global norm barely moves.
   The `ML` report panels plot them.
2. Three default-off switches exist: QK-RMSNorm and exclusive self-attention
   (XSA) on `GameObjectAttention` (`ModelConfig`), and a policy-logit z-loss on
   the damped policy objective (`DampedPolicyLearning`). With all three off,
   parameters, initialization draws, checkpoints, serialized configs and
   numerics are unchanged.

The GPU screen of the switches (`experiments/tla_attention_stability.py` on
MTG-534's `tla-v1` recipe) is no longer in this Task; see Deferred findings.
This follows concept-review question 4's recommended option (4a), taken in a
headless run: MTG-534 was still at `build · concept-review` with no code on
2026-11-30, and passes 1–2 are useful without it.

## Demo / acceptance check

```bash
uv run python -m pytest tests/training/test_numerical_health.py \
  tests/model/test_attention_stabilization.py \
  tests/training/test_ataraxos_gradients.py tests/model/test_pinned_pilot.py \
  tests/model/test_mlx_backend.py tests/training/test_update_backends.py -q
uv run python scripts/public_api.py check
```

- A one-update CPU self-play run's metrics contain
  `numerical/module_parameter_norm/policy_head`,
  `numerical/module_gradient_norm/attention_0` … `attention_<n-1>` and every
  other top-level module; module gradient squares sum to
  `gradient_norm_before²` and module parameter squares to the pre-step total.
- A default `ModelConfig` and `DampedPolicyLearning` dump none of the new
  fields; the pinned pilot passes without `scripts/pinned_pilot.py record`.
- A one-update CPU run with each switch on (torch, and MLX where installed)
  finishes with finite health.

## Findings that shape the design

- **Cited sources, read 2026-11-30.** Marin issue #8073 shows `output_proj`
  norm falling 150.73 → 21.41 in one step with clean loss and gradient; the
  cause was an XLA mis-lowered norm inside MuonH, fixed in the optimizer, not
  by QK-norm, XSA or z-loss (those are Grug recipe defaults,
  `experiments/grug/moe/model.py`). The "0.24%" figure and Mochi/32B link were
  not found there. What transfers: per-module norms see what the global norm
  hides, and the three switches are candidates. Docs make no claim that Marin
  found they fix a collapse.
- **QK-norm (Marin's form):** `q = rms_norm(q) * scale; k = rms_norm(k)`,
  non-parametric `rms_norm(x) = x * rsqrt(mean(x², -1) + 1e-6)` over the head
  dimension, `1/sqrt(d)` kept. Logit = `scale · sqrt(d) · cos(q, k)`. No
  parameter.
- **XSA (Zhai, arXiv:2603.09078):** per head, before `out_proj`,
  `z = y − (y·v̂) v̂`, `v̂ = normalize(v)`. A token attending only to itself
  outputs zero. Marin's learned per-head gate is left out. Read Algorithm 1
  for the exact epsilon placement (clamp vs additive) before writing it; the
  lines here came through a summarizing fetch.
- **z-loss (PaLM, 1e-4):** `c · logsumexp(logits)²` per row.
- **Both attention switches fit padded and jagged paths without parameters.**
  A CPU probe (torch 2.15, not kept) computing q, k, v with
  `F.linear(x, mha.in_proj_weight, mha.in_proj_bias)` showed: the manual
  padded path equals `nn.MultiheadAttention` at live slots with switches off;
  padded and jagged outputs agree to 1e-5 under QK-norm, XSA and both, with
  finite gradients; one-object XSA returns exactly `out_proj.bias`. Not shown:
  CUDA flash/memory-efficient kernels and bf16.
- **`nn.MultiheadAttention` cannot take a norm between projection and
  attention**, so a switched-on layer uses the manual path; a switched-off
  layer keeps `self.mha(...)`, so default numerics are bit-identical.
- **Grouping by first name component hides the stack.** `ActorCritic` keeps
  layer 0 as `attention` and layers 1–7 as `extra_attention.<i>`; a 7× drop in
  one of layers 1–7 moves the lumped `extra_attention` norm about 7%.
- **`etude.report.Series` takes exact keys only** (verified:
  `Series(title, keys: tuple[str, ...], unit, scale)`; only `Flame` has
  `prefix=`), and `Report(other_metrics=False)` drops unlisted metrics. Panels
  therefore list keys.
- **Health keys must match across backends**
  (`tests/model/test_mlx_backend.py:835`); MLX top-level module names match
  torch's (`manabot/backends/mlx/policy.py:348`).
- **`damped_policy_loss` wraps every added term in `rl.float64_operand`**
  (`objective.py:120–131`); a bare term breaks Torch MPS.
- **`ModelConfig` is in `tests/public_api.json`**, so
  `scripts/public_api.py record` (plain, non-breaking) is required.
- **Sampled steps already clone every parameter** (`learner.py:97`).

## Design

### 1. Per-module norms

- `manabot/training/updates/health.py`: `health_module_of(name) -> str`
  returns the first dotted component, except `attention.*` → `attention_0`
  and `extra_attention.<i>.*` → `attention_<i+1>`. `ArchitectureReceipt.components`
  (`architecture.py`) keeps its own first-component split; checkpoints are
  untouched. One helper `module_norms(squares_by_name) -> dict[str, float]`
  serves both backends.
- `StepSample` gains typed fields `module_gradient_norm: dict[str, float]`
  and `module_parameter_norm: dict[str, float]`; existing `metric_row()`
  flattening produces `numerical/module_gradient_norm/<module>`. Gradient
  modules are seeded from all parameters, so a module whose tensors have
  `grad is None` reports 0.0.
- Both learners compute per-tensor pre-clip gradient squares and pre-step
  parameter squares once, after the gradient finiteness check and before the
  optimizer step, and record both in the pre-step sample. So a
  `nonfinite_parameters_after_step` incident carries the same pre-step module
  norms from torch and MLX. `parameter_movement` reuses the pre-step total as
  its scale instead of re-summing `before`.
- Torch: the per-tensor gradient pass replaces `critic_gradient_norms`;
  `gradient_norm_critic_readout` and `gradient_norm_value_token` keep their
  keys, derived from the same squares. MLX: `gradient_health` already holds
  per-leaf squares; add the grouping and one stacked parameter read.
- `NumericalError.health` is annotated with the health type that holds the
  nested dicts, not `dict[str, int | float]`.
- `manabot/training/panels.py`: log-scale parameter and gradient charts for
  heads and readouts, object and record encoders, and attention layers 0–7.
  The `logit_z_loss` chart also uses a log scale. Additional modules are
  available in run metrics. See Deferred findings for `Series(prefix=...)`.

### 2. Switches

- `ModelConfig` (`manabot/infra/config.py`), concept-review option 2a:
  `attention_qk_norm: bool = False`,
  `attention_qk_norm_scale: float = 1.3` (`gt=0`, `allow_inf_nan=False`,
  `exclude_if` default; a non-default scale without `attention_qk_norm` is a
  `ValueError`, as with `decision_memory_gate_scale`), and
  `attention_exclusive: bool = False` (`exclude_if` default). Both switches
  require `attention_on`. Omission is the historical layer.
- Torch: two pure per-head helpers, `qk_rms_norm(q, k, scale)` and
  `exclusive_projection(y, v)`, in the attention module (not
  `live_tokens.py`, which owns packed layout). `GameObjectAttention.forward`
  (padded) and `LiveTokens.self_attention` (jagged) call them when a switch is
  on. Reductions (RMS variance, `v` norm, `y·v̂`) run in float32 and cast back,
  so bf16 autocast and MLX bfloat16 agree. `ActorCritic` passes the fields to
  `attention` and every `extra_attention` layer. `AttentionReadout` and
  `DecisionMemory` are untouched.
- MLX `ObjectAttention` (including `_attend_groups`) and `attend_live` mirror
  the helpers.
- `DampedPolicyLearning.logit_z_loss: float = 0` (`ge=0`, `exclude_if` 0),
  option 3a: policy logits only, name kept; the field docstring and
  `docs/learning.md` say `categorical_wdl` value logits are excluded and state
  the term as a departure from the source objective.
  `LossTerms.policy_logs_and_partition(logits, valid)` returns the normalized
  logs `[B,A]` and legal log-partition `[B]` from one input admission in each
  backend. `damped_policy_loss` adds
  `logit_z_loss * rl.float64_operand(log_partition²)` per actor row;
  `minibatch_objective`, `damped_policy.py`, `policy/protocol.py`,
  `backends/parity.py` and `backends/torch/capture.py` carry the coefficient.
  The update logs `logit_z_loss` (mean squared log-partition, reduced with
  `actor_term` like `reference_forward_kl`, logged whether or not the term is
  on) and `logit_z_loss_coefficient`.
- Softmax is shift-invariant, so the term pins only the additive gauge of the
  legal logits.

## Choices made for review

- **Per-layer attention modules (`attention_0..n`), option 1a.** Passed over:
  raw first component (hides a single-layer collapse) and a fixed rollup
  (hides individual heads).
- **`attention_qk_norm: bool` + `attention_qk_norm_scale: float = 1.3`,
  option 2a.** Irreversible once a checkpoint ships these keys. Passed over:
  one `float | None` field (bool coerces silently to 1.0).
- **Scale on q only, `1/sqrt(d)` kept** (Marin). Passed over: learned per-head
  gain, dropping `1/sqrt(d)`.
- **XSA without Marin's learned gate**, so no parameter. Toggling it still
  changes `architecture_identity`; it is not checkpoint-compatible across the
  switch, only tensor names and shapes are unchanged.
- **z-loss on legal logsumexp, policy only, named `logit_z_loss`**, option 3a.
  Passed over: rename to `policy_logit_z_loss`, applying it to WDL logits.
- **MLX implements the switches** instead of rejecting them.
- **Screen split out**, option 4a.

## Absent and error states

- A switch with `attention_on=False`, or a non-default
  `attention_qk_norm_scale` without `attention_qk_norm`: `ValueError` at
  construction.
- A checkpoint written with a switch on records it in `agent_hypers`; a reader
  without this change rejects the unknown field (`extra="forbid"`).
- `logit_z_loss < 0`: rejected by the field and by `damped_policy_loss`.
- Zero value vector under XSA: clamped denominator; projection removes nothing.
- Nonfinite gradients: raised before the sample is recorded, so no NaN reaches
  `incident.json`.

## Operational boundary

- Unsampled steps skip the new reductions and reads. Torch uses its existing
  float64 diagnostic arithmetic, including host transfers on MPS. MLX reduces
  weights and gradients on device and reads per-leaf scalars. CUDA and Torch
  MPS overhead for the new sampling is unmeasured.
- No test over five minutes; new tests are CPU fixtures at `hidden_dim` 16–32.

## Exclusions

MuonH or any optimizer change; learned QK gain; XSA gate; `AttentionReadout`,
`DecisionMemory` attention; PPO's objective; WDL value-logit z-loss; the GPU
screen and report; the behavior log-ratio metric (MTG-509).

## What goes

- `critic_gradient_norms` in `manabot/backends/torch/learner.py`; its two
  metric keys survive.
- Must survive unchanged: every checkpoint and `agent_hypers` dump,
  `tests/model/test_pinned_pilot.py`, default-config initialization draws,
  torch/MLX `numerical` key equality, frozen experiment files.

## Docs

User-facing docs written before implementation (2026-11-30):

- `docs/training.md` (`#numerical-health`: per-module parameter/gradient norm keys, naming, example readout, `ML` panel split, pre-step incident parity)
- `docs/observation-and-model.md` (`#attention-stabilization`: `attention_qk_norm`, `attention_qk_norm_scale`, `attention_exclusive` semantics, constraints, checkpoint identity)
- `docs/learning.md` (`#bounding-the-policy-logit-scale-z-loss`, `#4-update`, `#fidelity-to-the-sources`: `logit_z_loss` on policy logits only, departure from source, metrics)
- `docs/training-loop.md` (`damped_policy_loss`, `policy_logs_and_partition`, `OptimizerHealth`)
- `docs/experiment-metrics.md` (`logit_z_loss` and `logit_z_loss_coefficient` in last-minibatch sampling)
- `manabot/README.md` (summary of `attention_qk_norm` and `attention_exclusive`)
- `manabot/backends/mlx.md` (MLX coverage of `attention_qk_norm` and `attention_exclusive`)

## Passes

1. **Per-module norms, both backends** — `0a22202cd`. Nineteen focused checks passed (stored Etude metrics, incident samples, backend parity, Torch relative movement within 1e-12 of float64).
2. **Switches, both backends** — `85744d053`. Thirty-one focused checks passed, public API check and unchanged pinned pilot. Three CUDA cases skipped.
3. **Post-implementation review fixes** — `0ea9e7ca9`. Report coverage and rendering, paired policy validation, independent incident snapshots, zero-value projection gradients, MLX live-attention backward, and CPU-bfloat16 parity passed. Actor-filtered penalties, stored metrics, the pinned pilot, and the public API check passed.
4. **Ship.** Acceptance check, `rm -r scratch/`, PR. No implementation work
   remains: the post-Pass-3 concept review (`341e39caf`, at `0ad27985b`)
   found every domain concept aligned and no fix-here findings; its two
   separate outcomes are the Deferred findings below.

## Review notes (post-Pass-3, 341e39caf)

- All four findings of `fffd756c0` closed by `0ea9e7ca9` (paired partition,
  full panel coverage, `NumericalHealth` typing with deep-copied incidents,
  zero-value XSA / MLX `attend_live` backward / bf16 parity tests).
- For ship-review: Q1 confirm irreversible field spelling (1a: as built,
  no XSA gate); Q2 deferred screen z-loss coefficient (2a: 1e-4); Q3 the
  unfound "0.24%"/Mochi citation and MLX switch coverage
  (`scratch/questions.md`). CUDA jagged/bf16 kernels remain unverified until
  the deferred screen.

Pass 3 timed the paired diagnostic primitive on synthetic 256 × 64 logits
with roughly 25% legal entries. Median of three 100-call measurements went
from 116 to 92 μs on single-thread Torch CPU and from 1,043 to 573 μs on the
local Apple GPU with MLX. These timings exclude the rest of a training update.

## Deferred findings

- **GPU screen of the switches** (separate Task once MTG-534's `tla-v1`
  recipe, presets and `control_evaluations` exist): `experiments/tla_attention_stability.py`,
  three single-factor arms (`attention_qk_norm=True`;
  `attention_exclusive=True`; `logit_z_loss=1e-4`) × seeds 40901/40902 on
  `medium` against frozen controls `tla_learning_utilization/control@40901`
  and `@40902` (u400, about USD 1.24 each at USD 0.194/h per two-slot Colab
  L4). Gate each arm at `small` first: `rejected_steps == 0`,
  `nonfinite_count == 0`, seconds/update within 5% of control (a new number),
  CUDA jagged kernel and bf16 working. Medium under `--max-usd 10` (expected
  USD 6–7.5), eval on `mini-r2`, report H2H at equal updates and equal L4
  hours, module norms arm-to-arm, `combat/*/saturated`, and
  `behavior_log_ratio_abs_max` if MTG-509 lands. Report opens exploratory.
- **Etude `Series(prefix=...)`** in `loopflowstudio/etude`, so panels
  discover optional modules (`decision_memory`, `value_readout`, `belief_*`)
  without a key list. Small Etude PR.
- **Etude log-scale zeros** (QA, 2026-11-30): a log-scale chart whose key has
  only 0.0 values says "Nothing recorded for this selection", so an unused
  module (or a gradient that collapsed to exactly zero) reads as missing data
  in the `ML` module panels. The value is in the run's metrics. Fix in Etude's
  renderer (mark zeros, or say "all values are 0"), same PR as `prefix=`.
