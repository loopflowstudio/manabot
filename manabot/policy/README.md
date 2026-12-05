# manabot.policy

This package defines the policy contract shared by every backend. It prepares
host inputs with NumPy and managym. `tests/test_package_boundaries.py` checks
that it stays independent of PyTorch, MLX and JAX.

```python
import managym
from manabot.backends import resolve

backend = resolve("torch")
policy, space = backend.load_policy("policy.safetensors")
obs_batch = managym.encode_observation_batch([obs], space.layout)
batch = policy.prepare(obs_batch, inference=True)  # admitted and indexed on the host
logits, values = policy.evaluate(batch)            # NumPy: logits [B,A], values [B]
```

Every backend's forward reads a `Prepared` batch produced from a native
`managym.ObservationBatch` or an `ObservationSelection` (with optional
`RetainedMemory`). Belief-enabled policies pass explicit
`belief=belief_view.rows()` alongside `obs_batch`. With bucketed shapes, Torch
reads exact per-axis counts from the batch's CSR offsets before
admission. Host preparation uses those extents to translate object joins and
restore the full action width.

- `admission.py` binds each checkpoint's observation layout, vocabulary and
  readings in a cached native plan. It also validates explicit belief rows
  and retained decision memory on the host. Each `ObservationBatch`
  certifies its v11 row offsets, capacities and joins when the encoder or
  `ObservationBatch.from_bytes` builds it. Invalid input raises `ValueError`.
- `spans.py` defines `PolicyObservation` as an `ObservationBatch` or an
  `ObservationSelection`. A selection references rows across batches and can
  carry retained decision memory. Use `.project(key)` to inspect a field.
- `buckets.py` sizes variable axes from CSR offsets. `object_map` translates
  joins into the trimmed object table.
- `prepare.py` admits and prepares packed game rows in one Rust call without
  holding the GIL. Rust writes three contiguous slabs (`float32`, `int64`,
  and `bool`) and `Prepared` exposes NumPy views over them. Torch
  copies each occupied slab once and rebuilds the views on the device.
  Python-owned catalog programs, decision-memory features and belief rows
  use one additional grouped copy per occupied dtype. Definition selection
  stays outside the transfer slabs.
  Each native float view starts at a 64-byte boundary, with padding included
  in the float slab's transfer size. Torch CPU shares the writable slab views
  and copies misaligned external float arrays into aligned storage during
  transfer so an arena batch and its deserialized copy produce the same logits.
  Belief rows extend object validity, ownership, and attention alongside the
  game rows.

  Torch collection keeps numerical health flags and categorical critic
  outcomes on the device through sampling. CUDA queues the result copies
  and waits once at readback. A failed chunk is prepared again to capture its
  numerical diagnostics.

  Backends translate their device and purpose (`inference=True` vs learning)
  into two explicit layout parameters on `prepare(spans, plan, *, attention="padded", facts="padded", belief=None, ...)`.
  The bound plan carries the tables and native projection together.

  ```python
  from manabot.policy.prepare import prepare

  batch = prepare(
      spans, spec.packed_input,
      attention="bucketed_columns", facts="padded",
  )
  batch.attention_columns  # sorted column indices of power-of-two length (>= 8), or None if dense
  ```

  - `attention: AttentionLayout`: `"padded"` (default, full object table; also
    used by MLX Metal evaluation),
    `"used_columns"` (columns valid in at least one row; Torch CPU inference
    and direct MLX policy preparation with `inference=True`),
    `"bucketed_columns"` (used columns padded with empty columns
    via `buckets.bucket` to a power of two; Torch MPS inference),
    or `"live_tokens"` (flat `live_index` / `live_offsets` for Torch CUDA).
    When `belief` is present,
    all attention-compaction modes include belief rows and the belief global
    token.
  - `facts: FactLayout`: `"padded"` (default; also used by MLX Metal
    evaluation), `"used_columns"` (columns valid
    in at least one row for unbucketed Torch CPU inference and direct MLX
    policy preparation with `inference=True`), or
    `"bucketed_live_rows"`
    (live facts padded to a power of two of at least 64 for Torch MPS).

  Unknown layouts raise `ValueError`. See [inference column compaction](../../docs/observation-and-model.md#inference-column-compaction).
  Optional groups are `None` when unused: a fact
  table's `programs` holds its indexes together, and each `Packed` schedule
  owns the original sequence lengths. The batch records the
  model and observation configuration it was prepared for, and a forward
  refuses a batch prepared for another.
  `reference_distribution(obs, kind)` is the magnet a reverse KL pulls toward,
  `[B,A]` float32 computed directly from CSR `actions` spans and `action_counts`.
  `Layout` holds the reading of every column of every buffer the model
  reads: `as_is`, `log`, `rank`, `gather`, `lookup`, `mask`, `fact_value`,
  `fact_id`, `duration`, `own` (decoded by the buffer's own preparation), or
  one of the sized readings `one_hot:n` (n + 1 flags) and `steps:n` (the value
  and n threshold flags), and for stored checkpoints only `fact_value_raw` and
  `duration_two`. A reading states how many inputs its column becomes, and a
  buffer's numeric width is the sum over its columns. A fresh
  model derives them from the kinds `managym.observation_layout()` declares; a
  loaded one takes them from its checkpoint's `input_readings`, or
  `legacy_readings(space)` when the checkpoint predates the record. `prepare`
  skips all-zero card, permanent and stack rows when applying numeric readings.
  It reads relation features at valid slots and restores the original row
  coordinates for every backend. The host applies the readings once. Admission
  keys include them, so two models that differ in one reading never share a
  prepared batch. A column whose kind has no reading raises when the layout
  is built; joins and ids never reach a projection. A
  reading may write more than one input (`duration`: four flags), so
  projection widths come from `Layout` (`numeric_width`, `fact_width`)
  ([how the network reads a column](../../docs/observation-and-model.md#how-the-network-reads-a-column)).
- `checkpoint.py` is the checkpoint container: one safetensors file of
  canonical float32 parameters, lookup buffers and the checkpoint's
  configuration, world binding and source record, for every configuration
  the torch policy runs. `read_container` validates the model interface and
  binds world policies through `binding.py`. Stored card programs keep their
  learned tokens while new definitions read the running catalog. The loader
  refuses files that are not containers (`NotAContainer`); `read_metadata`
  reads only the header. `UnsupportedPolicy` is what a backend raises for a
  configuration it does not implement.
- `returns.py` holds `TrajectoryBoundaries`, the return estimators
  (`transition_gae`, `categorical_lambda_returns`) and advantage-selection
  helpers (`selection_mask`, `quantile`) over host NumPy `[T, E]` rows.

  ```python
  import numpy as np
  from manabot.policy.returns import TrajectoryBoundaries, transition_gae

  # One packed column: a two-row win followed by a one-row horizon cut.
  boundaries = TrajectoryBoundaries(
      terminals=np.array([[False], [True], [False]]),
      bootstrap_indexes=np.array([[-1], [-1], [0]]),
  )
  rewards = np.array([[0.0], [1.0], [0.0]], np.float32)
  values = np.array([[0.125], [0.5], [0.25]], np.float32)
  next_value = np.array([0.5], np.float32)

  advantages, returns = transition_gae(
      rewards, values, boundaries, next_value, gamma=1.0, lam=0.5
  )
  # advantages: [[0.625], [0.5], [0.25]], returns: [[0.75], [1.0], [0.5]]
  # boundaries.terminal_distances(): [[1], [0], [-1]]
  # boundaries.bootstrapped_tail_fraction: 0.5
  ```

  `TrajectoryBoundaries(terminals, bootstrap_indexes)` is the single boundary
  representation for scalar GAE, categorical WDL returns, snapshot sibling
  returns, terminal-distance diagnostics and offline credit probes. `terminals` is nonempty 2D bool;
  `bootstrap_indexes` is a same-shaped signed integer array indexing frozen
  bootstrap rows (`next_value` / `bootstrap`) at cuts and `-1` elsewhere.
  Construction validates that no row is both terminal and cut and that every
  column's final row is one or the other, then derives `cuts`, `last` and
  `last_step`. `terminal_distances()` returns transitions to an observed
  terminal (`0` on terminals, `-1` on cut trajectories), `reverse_waves()`
  yields `(steps, columns)` from trajectory endpoints backward, and
  `bootstrapped_tail_fraction` is `cuts / (cuts + terminals)`. Both estimators
  accept an optional `counter` array from `credit_clock.clock_counter` for
  non-decision trace decay.

  Use `trajectory_boundaries(batch)` (`manabot.training.rollout.collection`)
  to resolve a `RolloutBatch` once in its original `[T, E]` row order across
  rectangular and packed `TrajectorySpan` layouts; `compute_batch_targets`
  stores it on `BatchTargets.boundaries` and skips the bootstrap critic
  forward pass when `not boundaries.cuts.any()`. For standalone column-wise
  trajectories, `TrajectoryBoundaries.of_columns(terminals)` maps each open
  column's final row to cut `e`. `categorical_lambda_returns` assigns the
  exact bootstrap distribution at every cut row. Torch's `rl.transition_gae`
  and `rl.categorical_lambda_returns` wrap these estimators via `of_columns`;
  Torch's device-side advantage selection matches `quantile` and `selection_mask`
  bit for bit.
- `protocol.py` defines host policy inference, checkpoint readers and loaders,
  and backend contracts (`Backend`, `BackendPolicy`, `PolicyLoader`,
  `CheckpointReader`, `SimulationBackend`, `SeededPolicyLoader`). Values are `[B]`.

Two type aliases name the host inputs and parameter mappings that cross this
boundary: `PolicyObservation` (`manabot.policy.spans`, a native
`managym.ObservationBatch` or `ObservationSelection`) and `ParameterArrays`
(`manabot.policy.checkpoint`, named parameters or gradients in canonical or
backend layout).

What stays in a backend's graph is every float operation whose rounding
differs between NumPy and the framework. `prepare` does integer bookkeeping,
masks, casts and the column readings; `Prepared` carries raw known-card
counts and signed program integers, so the product with a count and the
`log1p` of a program number are computed by the backend. How those counts
are scaled and pooled belongs to the model (`ModelConfig.stream_norm`), not to
a reading.

Backends live in [`manabot/backends/`](../backends/README.md), which also
covers [saving and loading a container](../backends/README.md#policy-checkpoints).

`decision_memory.py` validates native decision-memory CSR tables and interned
`RetainedMemory` prefixes through record-aligned chunks and a five-integer
predecessor cursor. Retained prefixes reuse these content-bound certificates
and vocabulary-bound immutable feature fragments. Record features are
prefix-independent; preparation adds sequence coordinates and batch routes
without gathering dense history. The cache owns no trainable output;
unreachable game nodes release their features.
