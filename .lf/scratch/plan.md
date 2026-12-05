# MTG-731: Use one trajectory boundary representation for learner credit

Direction: Resolve same-viewer trajectory boundaries and viewer bootstrap indexes once at learner admission in original `[T, E]` decision row order, then drive scalar GAE, categorical returns, terminal-distance diagnostics, snapshot sibling credit, and offline credit-assignment probes from that single representation while deleting duplicate shape-dependent bootstrap and tail paths from the learner.

Note: MTG-733 (`8dff6fcdab`) merged on `main`, so Torch is the sole training backend and MLX is inference-only. MTG-691 separately owns whether exact quota earns promotion.

## User-visible outcome

- **Learner and credit-clock contributors** work with one internal boundary object (`TrajectoryBoundaries`) resolved once per batch at learner admission (`AdmittedRows.boundaries`). Adding a credit clock, return estimator, or trajectory diagnostic requires no branching on rectangular `[T, E]` vs packed `[N, 1]` `TrajectorySpan` layouts.
- **Public library consumers and transport callers** see zero breaking changes: `RolloutBatch` (`as_trajectories`, `trajectory_spans`, `concatenate`, `bootstrap_indexes`, `segment_ends`, `bootstrapped_tail_fraction`) and `AdmittedRollout` (`admit_rows`, `rows`, `minibatches`, `next_observation`, `next_observations`, `bootstrap_inputs`, `legal`, `evidence`) retain their exact `0.3.x` contracts, shapes, indexing, and floating-point behavior.
- **Complete-game training updates** skip the previously wasted critic forward pass on the unused reset observation in `next_obs` when no trajectory ends at a cut.

## Demo and acceptance check

Headless acceptance command (runs public API contract, external consumer, package boundaries, all affected training/eval suites, new cross-mode parity and bounded optimizer update tests, and verifies strictly smaller production code):

```sh
uv run --no-sync python scripts/public_api.py check && \
uv run --no-sync python -m pytest \
  tests/test_public_api_contract.py \
  tests/infra/test_external_consumer.py \
  tests/test_package_boundaries.py \
  tests/training/test_returns.py \
  tests/training/test_trajectory_boundaries.py \
  tests/training/test_rollout_transport.py \
  tests/training/test_batch_closure.py \
  tests/training/test_two_seat_learning.py \
  tests/training/test_credit_assignment.py \
  tests/training/test_snapshot_rollouts.py \
  tests/training/test_rl_objectives.py \
  tests/training/test_ataraxos_gradients.py \
  tests/training/test_learning_pieces.py \
  tests/training/test_memory_execution_rows.py \
  tests/training/test_memory_prefix_storage.py \
  tests/training/test_learner_readback.py \
  tests/training/test_collection.py \
  tests/training/test_game_errors.py \
  tests/eval/test_credit_assignment_probe.py -q && \
uv run --no-sync ruff check manabot/ tests/ scripts/ && \
git diff --stat origin/main -- manabot/
```

Expected result:
- `public API matches tests/public_api.json` (zero diff in `tests/public_api.json`).
- All tests pass, including decision-aligned parity (targets, selected rows, `selection_groups`, `bootstrapped_tail_fraction`, `value_scale`, credit clocks, RNG draw order, minibatches) and one bounded optimizer update for complete games, one-seat exact quota (rectangular vs `.as_trajectories()`), two-seat exact quota, and snapshot cuts (including sibling root groups), across scalar (PPO + damped) and categorical WDL (damped) value heads.
- `git diff --stat origin/main -- manabot/` shows a net negative line count (production code strictly smaller).

## Source of truth

`TrajectoryBoundaries` in `manabot/policy/returns.py` (pure NumPy, framework-free), constructed once per rollout batch by `resolve_boundaries(batch)` in `manabot/training/rollout/admission.py` and attached as `AdmittedRows.boundaries`.

```python
@dataclass(frozen=True)
class TrajectoryBoundaries:
    ends: NDArray[np.bool_]             # [T, E] real terminal flags (batch.dones)
    bootstrap_indexes: NDArray[np.intp] # [T, E] >= 0 at cuts (indexes batch.next_obs), -1 elsewhere
    cuts: NDArray[np.bool_]             # [T, E] bootstrap_indexes >= 0
    boundaries: NDArray[np.bool_]       # [T, E] ends | cuts (boundaries[-1] is always all True)
    end_steps: NDArray[np.int64]        # [T, E] nearest row >= t with boundaries[row, e] == True
```

Invariants enforced once by `trajectory_boundaries(ends, bootstrap_indexes=None, *, bootstrap_count=None)`:
- `ends` is nonempty 2D `[T, E]` boolean.
- When `bootstrap_indexes is None`, implied rectangular cuts place `bootstrap_indexes[-1, e] = e` on every column where `not ends[-1, e]` and `-1` everywhere else.
- When `bootstrap_indexes` is provided, it has shape `[T, E]`, signed integer dtype, and values `>= -1`.
- No row is both terminal and cut: `not (ends & cuts).any()`.
- Every column's final row ends a trajectory: `(ends[-1] | cuts[-1]).all()`.
- When `bootstrap_count` is provided, `not cuts.any() or (bootstrap_indexes[cuts] < bootstrap_count).all()`.
- `end_steps` is computed once by reverse running minimum over `boundaries`, giving every consumer:
  - `terminal_distances()`: `np.where(np.take_along_axis(ends, end_steps, axis=0), end_steps - steps, -1)` (0 on terminals, positive distance to observed terminal, -1 on censored/cut trajectories).
  - `reverse_waves()`: `(end_steps - steps).ravel()` sorted stably into waves from trajectory ends backward.
  - `bootstrapped_tail_fraction`: `cuts_count / (cuts_count + ends_count)`.
  - Snapshot sibling root endpoint lookup for row `start` in col `0`: `end = int(end_steps[start, 0])`, `cut = int(bootstrap_indexes[end, 0])`.

### De-risking findings informing this design

1. **Float32 parity in `categorical_lambda_returns` (`manabot/policy/returns.py:194-195`, `tests/training/test_returns.py:112`)**:
   A direct probe confirmed that for `trace_lambda = 0.8` in float32, `(1 - lam) * p + lam * p` differs from `p` by `2.98e-8` (1 ULP) on 4 of the 5 `TRAJECTORIES` fixtures, and `test_outcome_targets_are_bit_identical_to_the_row_recursion` requires exact `torch.equal`. Using the single formula `targets[cuts] = (1 - trace_lambda) * prediction + trace_lambda * prediction` uniformly for every cut preserves bit-identical parity on rectangular batches and makes packed and rectangular cuts produce bit-identical targets without branching.
2. **Public API contract (`scripts/public_api.py:169-199`, `tests/public_api.json:198-246,860-1007`)**:
   - `RolloutBatch` publishes `bootstrap_indexes()`, `segment_ends()`, `bootstrapped_tail_fraction()`, `as_trajectories()`, `trajectory_spans`, and `concatenate()`. All remain intact on `RolloutBatch`; `segment_ends()` and `bootstrapped_tail_fraction()` delegate to `trajectory_boundaries(...)` with no behavior change.
   - `scripts/public_api.py` walks `vars(base)` along `AdmittedRollout.__mro__` (including `AdmittedRows`). Non-underscore methods/properties would alter `tests/public_api.json`, whereas plain instance attributes set in `AdmittedRows.__init__` (like `self.agent`, `self.batch`, and now `self.boundaries`) do not. Keeping `self.boundaries` as an instance attribute keeps `tests/public_api.json` unchanged on `0.3.x`.
3. **Package boundary enforcement (`tests/test_package_boundaries.py`)**:
   - `manabot/policy/returns.py` is pure NumPy (framework-free) and is already in `_GENERIC_ALLOWED` for `manabot/backends/torch/rl.py`.
   - `manabot/training/rollout/` and `manabot/eval/credit_assignment_probe.py` must import without Torch; importing `TrajectoryBoundaries` from `manabot.policy.returns` preserves both boundaries.
   - Cross-module imports in `manabot/` cannot start with `_` (`test_shared_manabot_imports_use_public_names`); all exported helpers (`TrajectoryBoundaries`, `trajectory_boundaries`, `resolve_boundaries`) use public names.
4. **Bootstrap test fixtures (`tests/training/test_memory_execution_rows.py:104-127`, `tests/training/test_memory_prefix_storage.py:249-254`, `tests/training/test_rl_objectives.py:27-59`)**:
   - `test_memory_execution_rows.py` calls `bootstrap_predictions` with `dones = [[True, True, False, True, True]]` (1 live column out of 5) and `bootstrap_rows=2` to verify chunking over `next_obs`. Keeping `bootstrap_indexes` indexing directly into `batch.next_obs` (no compaction) preserves `bootstrap_rows` chunking and external `next_observations()` indexing.
   - `test_memory_prefix_storage.py` constructs a terminal-only batch (`dones[-1] == True`) with `len(next_done) == 3` for a 1-column batch. Validating `bootstrap_indexes[cuts] < len(next_done)` only where `cuts` is True admits this cleanly without special cases.
   - `test_rl_objectives.py` uses `TinyPolicy` (which has no `.config` attribute) and `TinyRollout` (a fake `AdmittedRollout`) on an all-terminal batch. `bootstrap_predictions` must resolve critic width safely (`getattr(getattr(policy, "config", None), "value_kind", None) == "categorical_wdl"`) when short-circuiting on `not admitted.boundaries.cuts.any()`, and `TinyRollout.__init__` sets `self.boundaries = resolve_boundaries(batch)`.
5. **Snapshot sibling root identity validation (`tests/training/test_snapshot_rollouts.py:827`)**:
   `test_grouped_ppo_discounts_root_viewer_cuts_and_validates_identity` mutates `span.seat` on `batch.trajectories` without changing observations and expects `ValueError("...snapshot ID and seat")`. `grouped_roots(batch)` therefore keeps validating `(snapshot_id, span.seat)` against `batch.trajectories`, while returning `list[list[int]]` (root row indexes) so `replace_root_targets` reads endpoints and cut indexes solely from `TrajectoryBoundaries`.

### Choices made for review (headless kickoff)

1. **`AdmittedRows.boundaries` instance attribute** (passed over: adding a public `@property` or method on `AdmittedRollout`, which would add to `tests/public_api.json` on the `0.3.x` patch line).
2. **Remove `bootstrap_indexes=` from internal `transition_gae` / `categorical_lambda_returns` and `segment_ends=` from `terminal_distances` / `selection_diagnostics`**, accepting `ends: ArrayLike | TrajectoryBoundaries` (or `Tensor | TrajectoryBoundaries` in `rl.py`) so simple rectangular callers (`minimal.py`, docs, unit tests) keep working unchanged while all cut-aware callers pass `TrajectoryBoundaries` (passed over: retaining both `TrajectoryBoundaries` and `bootstrap_indexes=`/`segment_ends=` side by side).
3. **Uniform `(1 - trace_lambda) * p + trace_lambda * p` on all cuts in `categorical_lambda_returns`** (passed over: keeping a separate `if rectangular` branch for a 1-ULP difference).
4. **Skip `bootstrap_predictions` only when `not admitted.boundaries.cuts.any()`** without compacting rectangular `next_obs` when cuts exist (passed over: adding a separate compacted live-bootstrap iterator on `AdmittedRows`, which would introduce a second `next_obs` coordinate space and break `test_memory_execution_rows.py`'s `bootstrap_rows=2` chunking coverage).

## Affected surfaces and consumers

- **`manabot/policy/returns.py`**: Owns `TrajectoryBoundaries`, `trajectory_boundaries`, `_resolve_boundaries`, single-path `terminal_distances`, `reverse_waves`, `transition_gae`, `categorical_lambda_returns`, `counter_decay`.
- **`manabot/backends/torch/rl.py`**: `transition_gae` and `categorical_lambda_returns` accept `ends: Tensor | TrajectoryBoundaries` (dropping `bootstrap_indexes` and avoiding GPU round-trips for `dones` when given `TrajectoryBoundaries`).
- **`manabot/training/rollout/admission.py`**: Adds `resolve_boundaries(batch)` and sets `self.boundaries = resolve_boundaries(batch)` in `AdmittedRows.__init__`.
- **`manabot/training/rollout/collection.py`**: Retains all published `RolloutBatch` methods and fields; delegates `segment_ends()` and `bootstrapped_tail_fraction()` to `trajectory_boundaries(...)`.
- **`manabot/training/updates/bootstrap.py`**: Short-circuits on `not admitted.boundaries.cuts.any()`.
- **`manabot/training/updates/targets.py`**: Uses `admitted.boundaries` for scalar GAE, categorical returns, and `replace_root_targets`; `grouped_roots` returns `list[list[int]]`.
- **`manabot/training/updates/selection.py`**: `selection_diagnostics` drops `segment_ends` and accepts `ends: ArrayLike | TrajectoryBoundaries`.
- **`manabot/training/updates/ppo.py` & `manabot/training/updates/damped_policy.py`**: Pass `admitted.boundaries` to `selection_diagnostics` and read `admitted.boundaries.bootstrapped_tail_fraction`.
- **`manabot/eval/credit_assignment_probe.py` & `scripts/credit_assignment_probe.py`**: `CreditRows` carries `boundaries: TrajectoryBoundaries` instead of separate `dones` + `bootstrap_indexes`, and `filter_replay` reads `boundaries.boundaries`, `boundaries.terminal_distances()`, and `boundaries.bootstrapped_tail_fraction`.
- **Unchanged public surfaces**: `manabot/backends/torch/rollout.py` (`AdmittedRollout` public methods), `manabot/training/loops/minimal.py`, `tests/public_api.json`, `manabot/backends/mlx/*`.

## Absent and error states

- **No cuts (`not boundaries.cuts.any()`, e.g., complete games or all-terminal snapshot spans)**: `bootstrap_predictions` returns empty `(0, width)` tensor on `learner.device`; `transition_gae` and `categorical_lambda_returns` index empty `cuts` safely; `bootstrapped_tail_fraction` is `0.0`; all `terminal_distances()` are `>= 0`.
- **All cuts (`not boundaries.ends.any()`, e.g., horizon-cut snapshot batch)**: `bootstrapped_tail_fraction` is `1.0`; all `terminal_distances()` are `-1` (`"censored"`).
- **Invalid boundary arrays**: `trajectory_boundaries` raises `ValueError` on non-2D or empty `ends`, mismatched `bootstrap_indexes` shape or non-signed-integer dtype, index `< -1` or `>= bootstrap_count`, a row marked both terminal and cut, or a column whose final row is neither terminal nor cut.
- **Invalid rectangular `next_value` / `bootstrap` length**: Direct callers passing raw `ends` ndarray with `next_value.size != E` or `bootstrap.shape != (E, 3)` still raise `ValueError`.
- **Invalid branch groups**: `grouped_roots` still raises `ValueError` if explicit `trajectories`, `is_root_decision`, or `snapshot_id` are missing, if a group has no root, or if sibling roots disagree on `(snapshot_id, seat)`.

## Operational boundary

- **No added compute or memory**: `end_steps` is computed once per batch at admission (`O(T * E)` vectorized NumPy reverse accumulate) instead of being recomputed 3–5 times per update across GAE, categorical returns, and selection diagnostics.
- **No GPU syncs or round-trips**: `batch.dones` is no longer transferred to device and copied back to host in `targets.py` -> `rl.py`; all boundary arrays stay on host CPU.
- **Local testing stays bounded**: all verification runs small CPU fixtures (`<= 4` streams, small `hidden_dim=8/16`), well under laptop RAM and CI time limits.

## Exclusions

- No changes to collection scheduling, RNG draw order, minibatch ordering, credit-clock definitions, or exact-quota promotion policy (MTG-691).
- No changes to MLX inference (`manabot/backends/mlx/`).
- No changes to the `0.3.x` published API (`tests/public_api.json`) or `RolloutBatch` transport/serialization layout.
- No GPU experiments or Etude training runs (pure learner refactoring).

## What goes

- `bootstrap_cuts` in `manabot/policy/returns.py`.
- Duplicate `if bootstrap_indexes is None:` / `else:` branches and `bootstrap_indexes` parameter in `manabot/policy/returns.py` (`transition_gae`, `categorical_lambda_returns`) and `manabot/backends/torch/rl.py`.
- Duplicate `if segment_ends is None:` branching and `segment_ends` parameter in `manabot/policy/returns.py` (`terminal_distances`) and `manabot/training/updates/selection.py` (`selection_diagnostics`).
- Duplicate shape-dependent `batch.bootstrap_indexes()`, `batch.segment_ends()`, `batch.bootstrapped_tail_fraction()` calls and `from_numpy(batch.dones, device)` round-trip in `manabot/training/updates/{targets,ppo,damped_policy}.py`.
- Duplicate `TrajectorySpan` endpoint/bootstrap-index traversal in `manabot/training/updates/targets.py` (`replace_root_targets`).
- Duplicate `cuts` / `bootstrapped_tail_fraction` reconstruction in `manabot/eval/credit_assignment_probe.py`.
- Duplicate shape-branching loops in `RolloutBatch.segment_ends()` and `RolloutBatch.bootstrapped_tail_fraction()`.
- Stale "both backends" / "either learner" docstrings in touched files.

Surviving behavior and data: all `RolloutBatch` / `AdmittedRollout` published methods, exact float32 return and GAE numerics, credit-clock decay, RLOO sibling root targets, `TinyRollout` rule tests, `bootstrap_rows` chunking, and `tests/public_api.json`.

## Passes

### Pass 1 — Unified `TrajectoryBoundaries` in `returns.py`, `rl.py`, `admission.py`, and `collection.py` (de-risks float parity & API contracts)
- Add `TrajectoryBoundaries`, `trajectory_boundaries`, and `_resolve_boundaries` in `manabot/policy/returns.py`; delete `bootstrap_cuts` and the dual rectangular/explicit branches in `terminal_distances`, `reverse_waves`, `transition_gae`, and `categorical_lambda_returns`.
- Update `manabot/backends/torch/rl.py` to accept `ends: Tensor | TrajectoryBoundaries` and drop `bootstrap_indexes`.
- Add `resolve_boundaries(batch)` and `self.boundaries` in `manabot/training/rollout/admission.py`; delegate `RolloutBatch.segment_ends()` and `RolloutBatch.bootstrapped_tail_fraction()` in `manabot/training/rollout/collection.py`.
- Update direct boundary callers in `tests/training/test_returns.py` and `tests/training/test_rollout_transport.py`.
- **Shows**: bit-identical float32 row-recursion parity (`test_returns.py`), intact `0.3.x` public API (`scripts/public_api.py check`), and Torch-free rollout/policy boundaries (`test_package_boundaries.py`).

### Pass 2 — Migrate learner updates (`bootstrap`, `targets`, `selection`, `ppo`, `damped_policy`) and `credit_assignment_probe`
- Short-circuit `bootstrap_predictions` on `not admitted.boundaries.cuts.any()`.
- Switch `targets.py` (scalar GAE, categorical returns, `grouped_roots`, `replace_root_targets`), `selection.py` (`selection_diagnostics`), `ppo.py`, `damped_policy.py`, and `credit_assignment_probe.py` (`CreditRows`, `filter_replay`, `scripts/credit_assignment_probe.py`) to consume `TrajectoryBoundaries` directly; delete `segment_ends` and duplicate tail/cut code.
- Update affected unit test helpers (`TinyRollout` in `test_rl_objectives.py`, `grouped_roots` assertion in `test_rollout_transport.py`, `CreditRows` calls in `test_credit_assignment_probe.py`).
- **Shows**: all existing training, snapshot, two-seat, exact-quota, memory-execution, external-consumer, and credit-probe tests pass with zero shape-dependent learner branches left.

### Pass 3 — Cross-mode parity & bounded optimizer verification, docs cleanup, and diff check
- Add `tests/training/test_trajectory_boundaries.py` verifying:
  - `TrajectoryBoundaries` validation and layout invariance (rectangular vs `.as_trajectories()` packed).
  - Decision-aligned targets, selected rows, `selection_groups`, `bootstrapped_tail_fraction`, `value_scale`, credit clocks, RNG draw order, minibatches, and one bounded optimizer update for complete games, one-seat exact quota, two-seat exact quota, and snapshot cuts (including sibling root groups), for both scalar (PPO + damped) and categorical WDL (damped) value heads.
  - Complete-game bootstrap forward skip and `bootstrap_rows` chunking retention.
- Update concise references in `manabot/policy/README.md`, run `ruff check`, `scripts/public_api.py check`, the full acceptance pytest suite, and verify `git diff --stat origin/main -- manabot/` is net negative.

## Done when

- Learner targets, bootstrap prediction, selection diagnostics, snapshot sibling credit, and credit-assignment probes all consume `TrajectoryBoundaries` resolved once at admission in original `[T, E]` decision order.
- Duplicate shape-dependent bootstrap and tail paths are deleted from the learner and host return estimators, and the net production diff under `manabot/` is smaller than before.
- Decision-aligned targets, selected rows, metrics, credit-clock behavior, RNG draw order, minibatches, and one bounded optimizer update are verified for complete games, one- and two-seat exact quotas, and snapshot cuts with both scalar and categorical WDL value heads.
- Public API (`scripts/public_api.py check`), external consumer (`tests/infra/test_external_consumer.py`), rollout transport (`tests/training/test_rollout_transport.py`), and package boundary (`tests/test_package_boundaries.py`) checks all pass cleanly.
