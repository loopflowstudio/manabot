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
- `manabot/training/panels.py`: log-scale `Series` panels split for
  readability — heads/encoders (parameter and gradient) and attention layers
  `attention_0..attention_7` (parameter and gradient) — plus `logit_z_loss`.
  Optional modules not listed are still logged; see Deferred findings for
  `Series(prefix=...)`. `docs/training.md#numerical-health` gains the key
  families.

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
  `LossTerms.legal_log_partition(logits, valid) -> [B]` in torch and MLX `rl`,
  with the same shape, nonempty-support and finiteness checks as
  `policy_logs`. `damped_policy_loss` adds
  `logit_z_loss * rl.float64_operand(legal_log_partition²)` per actor row;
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
- `docs/training-loop.md` (`damped_policy_loss`, `legal_log_partition`, `OptimizerHealth`)
- `docs/experiment-metrics.md` (`logit_z_loss` and `logit_z_loss_coefficient` in last-minibatch sampling)
- `manabot/README.md` (summary of `attention_qk_norm` and `attention_exclusive`)
- `manabot/backends/mlx.md` (MLX coverage of `attention_qk_norm` and `attention_exclusive`)

## Passes

1. **Per-module norms, both backends** — `0a22202cd`. Nineteen focused checks passed (stored Etude metrics, incident samples, backend parity, Torch relative movement within 1e-12 of float64).
2. **Switches, both backends** — `85744d053`. Thirty-one focused checks passed, public API check and unchanged pinned pilot. Three CUDA cases skipped.
3. **Post-implementation review fixes** (next; review `fffd756c0`, answers taken headless as 1a, 2a, 3a — open for ship-review). Claims checked against the code 2026-11-30.
   - **Panels cover every standing module (1a).** `manabot/training/panels.py`
     lists only 7 non-attention modules; under `Report(other_metrics=False)`
     ten always-present encoders/links (`action_embedding`, `card_embedding`,
     `perm_embedding`, `player_embedding`, `stack_embedding`, `stack_source`,
     `name_candidates`, `link_from_target`, `link_to_target`,
     `card_definitions`) and w160l8's `policy_film`, `focus_film`,
     `value_readout`, `stream_norms`, `final_norm` never reach `ML`. Split into
     three log-scale pairs: head and readout; object and record encoder;
     attention layer 0–7. Add a test that the module set of a default
     `ModelConfig` and a w160l8 config (`stream_norm`, `policy_film`,
     `focus_film`, `value_aggregation="attention_readout"`, 8 layers) is a
     subset of the plotted keys — derive the module names from a built
     `ActorCritic` through `health_module_of`, not a hand list.
     `Series("Policy logit z-loss")` gets `scale="log"` (spans 1e-4..1e4).
     Fix `docs/training.md:1149` ("Optional modules not listed") to name what
     the panels cover and what stays metrics-only.
   - **One normalization pass for logs and partition (2a).** Add
     `policy_logs_and_partition(logits, valid) -> (logs, partition)` to
     `LossTerms` and both `rl` modules: one `masked_policy_logits` validation,
     one finiteness check; Torch keeps `masked.log_softmax(-1)`, MLX reuses its
     single `mx.logsumexp`. Use it in `damped_policy_loss`
     (`objective.py:135`) and the diagnostics block
     (`damped_policy.py:406,426`), replacing the second validated call. Keep
     `legal_log_partition` only if a caller remains; otherwise delete it.
     Skipping diagnostics on non-last minibatches (2b) is out of scope.
   - **Incident typing and copy.** `NumericalIncident.health`
     (`manabot/training/state/backend.py:33`) → `NumericalHealth` under
     `TYPE_CHECKING`; `OptimizerHealth.rejecting()` (`health.py:238`) copies
     the nested module dicts, not a shallow `.copy()`.
   - **Missing tests for documented invariants.** In
     `tests/model/test_attention_stabilization.py` and
     `tests/model/test_mlx_backend.py`: `exclusive_projection` forward and
     finite backward at `v == 0` (Torch, MLX); MLX `attend_live` backward with
     both switches on; Torch CPU bf16 autocast vs MLX bf16 with
     `stream_norm=True` and both switches (review probe: within 2.2e-5).
   Teaches: whether the paired primitive keeps the actor-filtered loss and
   metric parity checks from pass 2 green.
4. **Ship.** Acceptance check, `rm -r scratch/`, PR.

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
