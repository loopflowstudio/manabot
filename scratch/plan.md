# MTG-555: compile the MLX Adam step by default

## Outcome

Every MLX training update applies Adam as one compiled graph: each parameter
leaf's moment update and step run as one fused Metal kernel instead of about
eight elementwise dispatches. Training results, resume, lagged leaves, rate
changes and numerical refusals behave as before. No public API, checkpoint or
saved-state format changes. No experiment is run.

Status: Pass 1 landed (`51cf79eb1`, 196 tests passed, no skips). Post-build
concept review (`scratch/concept-review.html`, 16:20) found two in-scope
fixes; Pass 2 makes them.

## Design (revised after scratch/concept-review.html)

All edits are inside `manabot/backends/mlx/learner.py` (the `Adam` class and
a module-level step function) plus docstrings. `Learner.step` is not touched:
`self.optimizer.update(self.agent, clipped)` stays as is, where open PR #659
(MTG-526) inserts `learning_rate` handling one line above.

1. **Standalone `Adam`, not an `optim.Optimizer` subclass.** Callers use only
   `optimizer.state` (read and assigned by `load_adam`, read by `adam_state`,
   `training_arrays`, `Learner.step`'s `mx.eval`), `optimizer.learning_rate`
   (set by `Learner.set_learning_rate`, read by `load_adam`), `optimizer.step`
   and `optimizer.update(module, gradients)` (`tests/training/test_portable_adam.py:36`).
   Nothing checks `isinstance(..., optim.Optimizer)` or uses schedulers.
   Subclassing would mean deleting `apply_single`, writing private
   `self._state` past the `state` setter and depending on `_initialized`.
   The new class keeps exactly that surface:
   - `state: dict` — same shape as today: `step` (uint64 `mx.array`),
     `learning_rate` (float32 `mx.array`), then each leaf's `{m, v[, lag]}`
     nested like the parameter tree. Plain attribute, assignable.
   - `step` / `learning_rate` properties over `state`; the rate setter stores
     `mx.array(rate, dtype=mx.float32)` so an int rate (0) is not int32 and
     does not retrace.
   - `apply_gradients(gradients, parameters)` and `update(model, gradients)`.
2. **Pure step with isomorphic trees.**
   `adam_step(step, learning_rate, gradients, parameters, moments) ->
   (next_step, parameters, moments)`; `gradients`, `parameters`, `moments`
   match leaf for leaf. Same formulas as today: beta 0.9/0.999, eps 1e-5,
   bias correction on `next_step - lag` per leaf (non-lagged leaves may share
   one rate/correction computation). `_compiled_adam_step =
   mx.compile(adam_step)` at module level, like `manabot/backends/mlx/gru.py`.
3. **One walk in `apply_gradients`** over the gradient tree: pick the matching
   parameters (`Learner.step` passes the whole Module, a superset), create
   zero `m`/`v` for a leaf with no state (on demand, so a leaf appearing on a
   later step works; no `_initialized` flag), call the step, set
   `state["step"]`, and merge returned moments into `state` so leaves absent
   from this gradient tree survive (a partial call must not drop them).
4. **Opt-out:** `Adam(compiled: bool = True)`; parity tests and debugging
   assign `learner.optimizer = Adam(compiled=False)` before the first step.
   No `Learner` keyword. *For review:* alternative was a `compiled_adam`
   keyword on `Learner`; passed over as a second switch with no caller.
5. **Docs.** `manabot/backends/mlx.md` is updated in place (Learner Adam
   sentence, eager-vs-compiled paragraph, retracing/ULP notes, and
   `Adam(compiled=False)` opt-out example); `manabot/backends/mlx/learner.py`
   opening docstring and `Adam` docstring remain for Pass 1.

Why explicit arguments: `load_adam` (`manabot/backends/mlx/state.py:102`)
replaces `optimizer.state` with a new dict, so a closure-captured state
(`mx.compile(..., inputs=state, outputs=state)`) would keep stepping old
moments. Passing state in and writing results back captures nothing.

## Facts from probes (MLX 0.32.4, Apple Silicon; throwaway scripts)

- Synthetic 97 leaves: Adam 27.9 → 3.0 ms (9.2×). One trace per tree
  structure; a lagged tree adds one; returning to a seen structure adds none;
  rate changes add none when the rate is a float32 array.
- Compiled vs eager: `m`, `v`, `step` bit-equal; CPU bit-equal. GPU params
  differ by 1 float32 ULP of |p| from step ~5 (the fused kernel rounds
  `1 - 0.999**step` differently): 2.384e-7 on N(0,1) weights (review §6),
  ~3e-8 on small Linear weights. The bound is ULP-of-|p|, not a multiple of lr.
- Real w384l8 `MLXActorCritic` (211 leaves, 40.3M params), review §5: eager
  `Learner.step` ~51 ms; with compiled Adam ~16–26 ms, of which eager
  `all_finite` is ~6.9 ms and clip scaling ~1.2 ms (see Deferred findings).

## Tests

New `tests/training/test_mlx_compiled_adam.py` (`importorskip("mlx.core")`).
Compare `Adam()` with `Adam(compiled=False)` from identical weights and
gradients, using both small Linear-scale and unit-scale (N(0,1)) weights:

- **Multi-step with rate changes** (including an int rate): `m`, `v`, `step`
  equal exactly; parameters within rtol 1e-6 / atol 1e-7 (the
  `test_portable_adam.py` tolerance). Exact equality on the CPU device.
- **Resume with lagged leaves:** `adam_state` → `load_adam` round trip with
  some leaves behind, into a fresh learner and into one that already stepped
  (a stale capture would continue from pre-load moments); then more steps.
- **Partial and growing gradient trees:** a step whose gradients cover only
  some leaves keeps the others' moments unchanged; a leaf first appearing on
  a later step is initialized, not a `KeyError`.
- **Nonfinite gradients:** `Learner.step` raises `NumericalError`; params and
  optimizer state byte-identical; next finite step advances `step` by one.
- **Trace count:** a counting step function compiled in the test (or the
  module attribute patched before `Adam()` is built) traces once over N steps
  with rate changes; a lagged `load_adam` adds at most one. Fails if the
  default stops compiling or a Python scalar leaks into the arguments.

Existing consumers stay green unchanged: `test_portable_adam.py`,
`test_mlx_continuation.py`, `test_cross_backend_continuation.py`,
`test_numerical_health.py`, `tests/model/test_mlx_backend.py`. A failing
tolerance there is a finding to report with its measured difference.

## Acceptance check

```
uv run --extra dev --extra mlx python -m pytest \
  tests/training/test_mlx_compiled_adam.py tests/training/test_portable_adam.py \
  tests/training/test_mlx_continuation.py tests/training/test_cross_backend_continuation.py \
  tests/training/test_numerical_health.py tests/model/test_mlx_backend.py \
  tests/test_package_boundaries.py tests/test_public_api_contract.py -q
uv run python scripts/public_api.py check
```

All pass with MLX cases executed (not skipped). The default `uv run` env has
no MLX; use `--extra mlx`.

## Pass 1

Implemented Design 1–5 and removed `apply_single` and `init_single` with
the subclass. The compiled call uses MLX tree paths to match the gradient,
parameter and moment leaves. The optimizer still exposes the nested state
tree to checkpoint readers. All five new cases passed on Apple Silicon
with MLX 0.32.4. A changing rate reused the dense trace, and loading lagged
leaves into a fresh and a previously stepped learner added one shared trace.
The full acceptance command passed 196 tests with no skips. The public API
matched the saved snapshot.

## Pass 2 (next): flat state, separate lags

From the post-build review (§4, Q1 1a and Q2 2a, both recommended, taken
headless; reversible, internal modules, no on-disk change):

1. **`Adam.state` is a flat `dict[str, mx.array]`** keyed by MLX tree path
   (`step`, `learning_rate`, `<leaf>.m`, `<leaf>.v`, `<leaf>.lag`). Drop
   `tree_flatten`/`tree_unflatten` from `Adam.apply_gradients` (build a new
   dict and assign it whole) and the `cast`s in the `step`/`learning_rate`
   properties. In `manabot/backends/mlx/state.py`, `adam_state` reads
   `learner.optimizer.state` directly and `load_adam` assigns its flat dict
   without `tree_unflatten`. `training_arrays` keys are unchanged (review
   verified `adam.layers.0.weight.m` either way). Nested readers: none
   (`git grep optimizer.state`; MLX tests use `flat_numpy`/`tree_flatten`).
   Review measured w384l8 Python enqueue 7.5–8.8 → 3.7–4.2 ms.
   *Passed over:* keeping `optim.Optimizer`'s nested layout; nothing reads it.
2. **`adam_step(..., moments, lags)`**: `AdamMoments` holds only `m`, `v`;
   read-only `lags: dict[str, mx.array]` is a separate argument and is not
   returned. Trace count stays 1 unlagged + 1 lagged.
3. Update the `Adam` docstring and `manabot/backends/mlx.md` where they
   describe the state shape. The existing test file should pass unchanged
   except where it constructs `AdamMoments` or calls `adam_step` directly;
   rerun the acceptance check.

Teaches: whether the flat state keeps every consumer (incident capture,
continuation, cross-backend) green without format change.

## Exclusions

- `belief_fit.py` (`optim.Adam`) and `deck_hypothesis_fit.py` (`optim.AdamW`)
  keep MLX's stock optimizers.
- Clipping, finiteness checks, `update_ema`, health sampling stay uncompiled.
- No benchmark, Etude run or report.
- The Torch `fused=True` change (MTG-533) is not in this base; no dependency.

## Deferred findings

- **Fuse `all_finite` and unsampled clip scaling into the compiled step**
  (review §5). On w384l8, eager `all_finite` (~6.9 ms, 211 dispatches
  re-reading 161 MiB) costs more than compiled Adam (~4.5 ms); fusing it adds
  ~0.2 ms. Takes: after PR #659 lands, a compiled path in `Learner.step` that
  fuses `all_finite` always and gradient scaling when `recorder.sampling()`
  is off (keeping `step_health`'s clipped-gradient measurement on sampled
  steps), plus parity and a w384l8 timing check. Held out of MTG-555 to keep
  `Learner.step` conflict-free with #659 (still unmerged on origin/main
  `c20901af4` at review time); file as its own Task (review Q3, 3a).
