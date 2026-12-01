# Questions and assumptions (MTG-555)

- **Opt-out lives on `Adam(compiled=False)` only**, no `Learner` keyword.
  Reversible by adding the keyword.
- **`Adam` drops `optim.Optimizer` inheritance** (concept review Q1, option
  1a taken). Reversible: module is internal and the state dict shape is
  unchanged. Alternative 1b: keep the subclass and patch leaf merging and the
  float32 rate around base-class internals.
- **GPU parity is 1-ULP-of-|p|, tested with rtol 1e-6 / atol 1e-7** (Q3, 3a).
  Exact GPU equality (3b) would need the bias-correction scalars computed
  outside the kernel.
- **`all_finite`/clip fusion deferred to its own Task** (Q2, 2a); #659 has since merged.
- The compiled call uses flat maps keyed by MLX tree paths. The optimizer
  rebuilds the nested state for existing readers after merging updated moments.
- **Flat `Adam.state` and separate `lags` argument** (post-build review Q1
  1a, Q2 2a). Reversible: internal modules, flattened keys unchanged.
  Alternatives: keep the nested tree (per-step unflatten, ~4 ms on w384l8);
  keep `lag` in `AdamMoments` and just stop returning it.
