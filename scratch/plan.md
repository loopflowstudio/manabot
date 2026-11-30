# MTG-536 — Per-module health norms and GameObjectAttention stabilization switches

## Outcome

Three things change for someone training a manabot:

1. Every sampled health step (iteration 1 and every 25th) logs one parameter
   norm and one pre-clip gradient norm per top-level policy module, so a
   collapse in `policy_head` shows even when the global norm barely moves. The
   `ML` report panel plots them.
2. Three default-off switches exist: QK-RMSNorm and exclusive self-attention
   on `GameObjectAttention` (`ModelConfig`), and a logit z-loss on the damped
   policy objective (`DampedPolicyLearning`). With all three off, parameters,
   initialization draws, checkpoints, serialized configs and numerics are
   unchanged.
3. `experiments/tla_attention_stability.py` screens each switch alone on the
   standing `medium` preset against the frozen `tla-v1` controls, and
   `experiments/reports/tla_attention_stability.md` reads the result.

One PR carries the code, the experiment file and the report, as PR #653 did
for MTG-498.

## Demo / acceptance check

```bash
uv run python -m pytest tests/training/test_numerical_health.py \
  tests/model/test_attention_stabilization.py \
  tests/training/test_ataraxos_gradients.py tests/model/test_pinned_pilot.py \
  tests/model/test_mlx_backend.py tests/training/test_update_backends.py -q
uv run python scripts/public_api.py check
uv run etude check experiments/tla_attention_stability.py
```

- A one-update CPU self-play run's metrics contain
  `numerical/module_parameter_norm/policy_head`,
  `numerical/module_gradient_norm/policy_head` and the same for every other
  top-level module; the squares of the module gradient norms sum to
  `gradient_norm_before` squared.
- A default `ModelConfig` and `DampedPolicyLearning` dump none of the new
  fields; the pinned pilot passes without `scripts/pinned_pilot.py record`.
- `etude check` prints `ok` and six runs (`qk-norm`, `xsa`, `z-loss` at seeds
  40901 and 40902) and no control run.

## Findings that shape the design

- **The cited sources, read on 2026-11-30.** Marin issue #8073 ("Debug GPU
  Numerical Instability Issues") shows `output_proj` norm falling 150.73 →
  21.41 in one step with clean loss and gradient on that step. Its cause was
  an XLA mis-lowered norm inside the MuonH hyperball projection, not an
  optimization instability, and its fix was not QK-norm, XSA or z-loss; those
  are standing defaults of Marin's Grug recipe
  (`experiments/grug/moe/model.py`, `README.md`). The "0.24% of total norm"
  figure and the Mochi/32B link were not found in #8073. What transfers is the
  diagnostic lesson (a per-module norm sees what the global norm hides) and
  the three switches as candidates. The report says this plainly and makes no
  claim that Marin found these switches fix a collapse.
- **QK-norm, as Marin writes it:** `q = rms_norm(q); k = rms_norm(k);
  q = q * qk_mult`, with a non-parametric `rms_norm(x) = x *
  rsqrt(mean(x², -1) + 1e-6)` over the head dimension, and the `1/sqrt(d)`
  attention scale kept. The logit is `qk_mult · sqrt(d) · cos(q, k)`. Default
  1.3, fixed. No parameter is added.
- **XSA (Zhai, arXiv:2603.09078):** after attention, per head and before the
  output projection, `z = y − (y·v̂) v̂` with `v̂ = normalize(v)`. A token
  attending only to itself outputs zero, which is the no-op path. Marin adds a
  learned per-head sigmoid gate after it; this change leaves the gate out so
  no parameter is added. The build reads Algorithm 1 in the paper before
  copying the two lines (the lines above came through a summarizing fetch).
- **z-loss (PaLM, 1e-4):** `c · logsumexp(logits)²` per row.
- **Both switches fit both attention paths without new parameters.** A CPU
  probe (torch 2.15, `/tmp/mtg536/probe.py`, not kept) computed q, k, v with
  `F.linear(x, mha.in_proj_weight, mha.in_proj_bias)` and showed: the manual
  padded path equals `nn.MultiheadAttention` at live slots with both switches
  off; padded and jagged (`nested_tensor_from_jagged`) outputs agree to 1e-5
  for QK-norm, XSA and both together, with finite gradients; a single-object
  observation under XSA returns exactly `out_proj.bias`. RMS-norm and the
  projection are elementwise on packed `[L,H,d]` rows, so they sit outside the
  jagged kernel. Not yet shown: the CUDA flash/memory-efficient kernels and
  bf16; the `small` gate covers that.
- **`nn.MultiheadAttention` cannot take a norm between projection and
  attention**, so a switched-on layer uses the manual path
  (`LiveTokens.self_attention` already is one). A switched-off layer keeps the
  `self.mha(...)` module call, so default numerics are bit-identical.
- **Health keys must match across backends.**
  `tests/model/test_mlx_backend.py:835` asserts the torch and MLX
  `numerical` key sets are equal. MLX's top-level module names match torch's
  (`policy_head`, `value_head`, `attention`, `extra_attention`,
  `action_layer`, `semantic_cards`, …; `manabot/backends/mlx/policy.py:348`),
  so one name-grouping function serves both learners.
- **Sampled steps already clone every parameter** (`learner.py:97`), so
  per-module sums of squares on those steps cost nothing measurable.
- **The screen's two dependencies are not on `main`.** MTG-534 (the `tla-v1`
  recipe, `small`/`medium` presets, pinned controls, `control_evaluations`)
  has a plan commit and no code. `behavior_log_ratio_abs_max` (MTG-509) is on
  no branch. The frozen medium controls are
  `tla_learning_utilization/control@40901` and `@40902` (u400 at 10.5 h and
  9.97 h; about USD 1.24 each at USD 0.194/h per two-slot Colab L4,
  `experiments/reports/tla_learning_utilization.md`).

## Design

### 1. Per-module norms

- `manabot/training/updates/health.py`: `module_of(name: str) -> str` returns
  a parameter name's first dotted component (`extra_attention.0.mha…` →
  `extra_attention`; a bare `value_token` is its own module). `StepSample`
  and `NumericalHealth` stay typed for the fixed keys; the per-module values
  are flat keys `module_gradient_norm/<module>` and
  `module_parameter_norm/<module>` built by one helper
  `module_norms(prefix, squares_by_name) -> dict[str, float]` shared by both
  backends. Grouping by first component needs no table and follows new
  modules automatically.
- Torch (`learner.py`): on a sampled step, pre-clip gradient squares per
  tensor are read where `critic_gradient_norms` runs now (one stacked host
  read), and parameter squares come from the `before` clones. The existing
  `gradient_norm_critic_readout` and `gradient_norm_value_token` keep their
  keys and are derived from the same per-tensor squares, replacing the
  separate `critic_gradient_norms` pass.
- MLX (`learner.py`): `gradient_health` already holds per-leaf squares; it
  adds the grouped keys and one stacked parameter-squares read.
- Parameter norm is of the pre-step weights, the same instant as the gradient.
- `manabot/training/panels.py`: two log-scale `Series` panels, "Module
  parameter norm" and "Module gradient norm", listing the standing recipe's
  modules. `docs/training.md#numerical-health` gains the two key families.
- Absent means not sampled; a module with no gradient reports 0.0 for the
  gradient and still reports its parameter norm.

### 2. Switches

- `ModelConfig` (`manabot/infra/config.py`):
  `attention_qk_norm: float | None = None` (the fixed multiplier, `gt=0`) and
  `attention_exclusive: bool = False`, both `exclude_if` default and both
  requiring `attention_on`. Omission is the historical layer, so frozen
  recipes and checkpoints keep their identity and `from_checkpoint` needs no
  rule.
- Torch `GameObjectAttention` takes `qk_norm` and `exclusive`. One function in
  `live_tokens.py` owns the per-head math for both layouts: project once, RMS
  norm and scale q and k, attend (masked padded or jagged), project y off v̂,
  merge heads, `out_proj`. `forward` and `forward_live` call it when either
  switch is on. `ActorCritic` passes the two fields to `attention` and every
  `extra_attention` layer. `AttentionReadout` and `DecisionMemory` are
  untouched.
- MLX `ObjectAttention` and `attend_live` get the same two arguments and the
  same math, so a switched checkpoint runs on both backends and the existing
  parity fixtures cover it.
- `DampedPolicyLearning.logit_z_loss: float = 0` (`ge=0`, `exclude_if` 0),
  beside `reference_forward_kl` and threaded the same way: `LossTerms` gains
  `legal_log_partition(logits, valid) -> Array` ([B], logsumexp over legal
  offers) in torch and MLX `rl`; `damped_policy_loss` adds
  `logit_z_loss * legal_log_partition²` per actor row; `minibatch_objective`,
  `damped_policy.py`, `policy/protocol.py`, `backends/parity.py` and
  `backends/torch/capture.py` carry the coefficient. The update logs
  `logit_z_loss` (the mean squared log-partition, logged whether or not the
  coefficient is on, so controls show the drift the term would act on) and
  `logit_z_loss_coefficient`. `docs/learning.md` states the term as a
  departure from the source objective.
- Softmax is shift-invariant, so the term only pins the free additive gauge of
  the legal logits; it does not change which policy is optimal.

### 3. Screen

`experiments/tla_attention_stability.py`, written on MTG-534's template: the
`tla-v1` recipe, `MEDIUM` preset, three single-factor jobs
(`attention_qk_norm=1.3`; `attention_exclusive=True`; `logit_z_loss=1e-4`),
seeds 40901 and 40902, `eval_jobs` from `control_evaluations`. It trains no
control. The report opens as exploratory: question, method, confound, cost
cap, no numeric verdict fixed in advance.

- **Gate:** each arm at `small` (10 updates) on the L4 first:
  `rejected_steps == 0`, `nonfinite_count == 0`, seconds per update within 5%
  of the control's first ten, and (when MTG-509's key exists) the behavior
  log-ratio at float noise. An arm that fails the gate does not go to
  `medium`.
- **Medium:** 3 arms × 2 seeds, both seeds of an arm on one two-slot L4,
  launched under `--max-usd 10`. Expected about USD 6–7.5 from the controls'
  bills. No combined arm: it does not fit the cap and is the rc step of
  MTG-534's promotion rules.
- **Read:** H2H against the controls at equal updates and equal active time,
  the per-module norm series against a control's (controls predate the keys,
  so module norms compare arm to arm and to one `small` control run),
  `combat/*/saturated`, and `behavior_log_ratio_abs_max` if present. Eval
  runs on `mini-r2` at USD 0.
- Results publish to the artifact store
  (`manabot.data publish experiments/data/tla_attention_stability`); the wave
  `MEMORY.md` gets a dated entry.

## Choices made for review

- **The multiplier scales q only and `1/sqrt(d)` stays**, exactly Marin's
  form. Passed over: a learnable per-head gain (adds parameters; Marin issue
  #5373 tried it) and dropping `1/sqrt(d)`.
- **XSA without Marin's learned gate.** Parameter-free keeps the switch
  checkpoint-compatible in both directions.
- **z-loss on the logsumexp of legal logits, per actor row.** Passed over:
  penalizing the mean legal logit.
- **Modules are the first name component, discovered, not listed.** Passed
  over: a fixed table of five groups, which would hide a new module.
- **MLX implements the switches** instead of rejecting them, keeping the two
  backends matched.
- **Three single-factor arms, no stack**, to stay under USD 10.
- **The screen is built on MTG-534**, not on a private copy of the control
  settings and H2H seating.

## Absent and error states

- `attention_qk_norm` or `attention_exclusive` with `attention_on=False`:
  `ValueError` at config construction.
- A checkpoint written with a switch on records it in `agent_hypers`; a reader
  without this change rejects the unknown field rather than running the wrong
  attention.
- `logit_z_loss < 0`: rejected by the field and by `damped_policy_loss`.
- A zero value vector under XSA: `normalize` clamps the denominator, so the
  projection removes nothing and stays finite.
- No MTG-534 recipe at build time: see Passes.

## Operational boundary

- Default-off overhead is zero on unsampled steps. On sampled steps the added
  work is two stacked scalar reads.
- Switched-on attention must stay within 5% seconds per update of the control
  on the L4 (the gate); the fused jagged kernel is still the one used.
- No test over five minutes; the new tests are CPU fixtures at `hidden_dim`
  16–32.

## Security

No credentials, telemetry or untrusted input change. R2 and Colab access come
from Doppler at the command line. No `lf security-review`.

## Exclusions

- MuonH, any optimizer change, a learned QK gain, an XSA gate.
- `AttentionReadout`, `DecisionMemory` attention, PPO's objective.
- A stacked `tla-v2` candidate, any promotion, any new control seed.
- The behavior log-ratio metric itself (MTG-509).
- No published API change beyond the non-breaking config fields
  (`scripts/public_api.py record` only if the snapshot covers them).

## What goes

- `critic_gradient_norms` in `manabot/backends/torch/learner.py`, folded into
  the per-tensor pass. Its two metric keys survive.
- Must survive unchanged: every existing checkpoint and `agent_hypers` dump,
  `tests/model/test_pinned_pilot.py`, default-config initialization draws,
  the torch/MLX `numerical` key equality, frozen experiment files.

## Passes

1. **Per-module norms, both backends.** `health.py`, both learners, panels,
   docs. Tests in `tests/training/test_numerical_health.py`: keys present on
   a sampled step and absent otherwise; module gradient squares sum to
   `gradient_norm_before²`; scaling `policy_head` by 1/7 moves its module norm
   by 7 and the total by under 1% (the failure this exists to show); MLX key
   equality still holds.
2. **Switches.** Config fields, torch and MLX attention, `legal_log_partition`
   and the objective. `tests/model/test_attention_stabilization.py`: default
   config dumps and state-dict names unchanged and outputs bit-equal to
   `main`'s path; padded equals live at present slots for each switch;
   a one-object observation under XSA gets zero attention contribution; QK
   logits bounded by `qk_mult · sqrt(d)` when inputs are scaled 100×; torch
   equals MLX. Objective tests beside `reference_forward_kl`'s: the z-loss
   gradient is the same for every legal logit's shift direction and zero on
   padding; coefficient 0 is the unchanged loss. Pinned pilot passes
   unrecorded. This is the pass that could prove the plan wrong: if the CUDA
   jagged path or bf16 rejects the switched math, the switch moves inside a
   padded-only path and the screen runs without live tokens.
3. **Trial file and `small` gate.** `lf sync MTG-534` once its recipe and
   helper are built, then the experiment file, its entry in
   `tests/eval/test_experiment_files.py`, `etude check`, and the three `small`
   runs. If MTG-534 has no built recipe when this pass starts, the build ends
   after pass 2 and says so; it does not copy the control settings.
4. **Medium screen and report.** Launch under `--max-usd 10`, evaluate on
   `mini-r2`, write the report, publish data, wave memory entry, remove
   `scratch/`.

## Done when

- A training run's report shows per-module parameter and gradient norms, and
  a shrunken `policy_head` is visible there while the global norm is flat.
- Turning on any one switch in a recipe trains on torch CUDA with live tokens
  and on MLX, and leaving them off changes nothing a stored checkpoint or
  pinned pilot can detect.
- The report states, for each switch, its H2H against the `tla-v1` controls at
  equal updates and equal active L4 hours, its module norms and combat
  saturation, and what the screen cost.
