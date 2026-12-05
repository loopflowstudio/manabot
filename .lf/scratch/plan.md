MTG-705 — `1a659e8388` finished the [Bolg upfront payment pass](../../scratch/plan.md#bolg-upfront-payment). Source visits after the last sacrifice fell to zero, saving another 12.73% of instructions on the three Bolg boards and preserving all 28 outcomes and witnesses.

# MTG-731: Use one trajectory boundary representation for learner credit

Direction: Resolve same-viewer trajectory boundaries and viewer bootstrap indexes once at learner admission in original `[T, E]` decision row order, then drive scalar GAE, categorical returns, terminal-distance diagnostics, snapshot sibling credit, and offline credit-assignment probes from that single representation while deleting duplicate shape-dependent bootstrap and tail paths from the learner.

MTG-733 (`8dff6fcdab`) is on `main`: Torch is the sole training backend, MLX is inference-only. MTG-691 owns whether exact quota earns promotion.

## User-visible outcome

- **Learner and credit-clock contributors** work with one internal `TrajectoryBoundaries` record per rollout, computed once in `compute_batch_targets` and carried on `BatchTargets`. Adding a credit clock, return estimator or trajectory diagnostic needs no branch on rectangular `[T, E]` vs packed `TrajectorySpan` layouts and no second calling convention.
- **Public library consumers** see no break: `RolloutBatch` and `AdmittedRollout` keep their `0.3.x` contracts and `tests/public_api.json` does not change. `docs/training-loop.md` and `minimal.py` keep calling `rl.transition_gae(rewards, values, ends, next_value, gamma, lam)` and `rl.categorical_lambda_returns(...)` unchanged.
- **Complete-game updates** skip the critic forward pass on the unread reset observation in `next_obs`.
- Packed (two-seat, snapshot, exact-quota) batches keep bit-identical targets. Fixed-horizon categorical targets take the frozen distribution directly at the cut. The rounding change can propagate through earlier returns.

## Source of truth

```python
# manabot/policy/returns.py (pure NumPy)
@dataclass(frozen=True)
class TrajectoryBoundaries:
    terminals: NDArray[np.bool_]                       # [T,E] the game ended on this row
    bootstrap_indexes: NDArray[np.intp]                # [T,E] index into next_obs at a cut, else -1
    cuts: NDArray[np.bool_] = field(init=False)        # bootstrap_indexes >= 0
    last: NDArray[np.bool_] = field(init=False)        # terminals | cuts
    last_step: NDArray[np.int64] = field(init=False)   # row of this trajectory's last row (reverse running min)

    def __post_init__(self): ...      # validates invariants below, derives the three fields
    @classmethod
    def of_columns(cls, terminals): ...  # each column's open final row is cut e
    def terminal_distances(self): ...    # 0 on terminals, >0 to observed terminal, -1 censored
    def reverse_waves(self): ...
    @property
    def bootstrapped_tail_fraction(self): ...  # cuts / (cuts + terminals)

# manabot/training/rollout/collection.py, module function outside __all__
def trajectory_boundaries(batch: RolloutBatch) -> TrajectoryBoundaries: ...
```

Invariants (in `__post_init__`): `terminals` nonempty 2D bool; `bootstrap_indexes` same shape, signed integer, `>= -1`; no row both terminal and cut; every column's final row is terminal or cut. Span index range is already checked by `validate_rollout_metadata`, so no `bootstrap_count`. `RolloutBatch.segment_ends()` / `bootstrapped_tail_fraction()` delegate to `trajectory_boundaries(batch)` with unchanged results.

Consumers:
- `manabot.policy.returns.transition_gae`, `categorical_lambda_returns` and `selection_diagnostics` take `boundaries: TrajectoryBoundaries` (no union, no `bootstrap_indexes=` / `segment_ends=`). `terminal_distances` / `reverse_waves` become methods; `bootstrap_cuts` goes.
- `manabot.backends.torch.rl.transition_gae` / `categorical_lambda_returns` keep the documented `ends` signatures, drop `bootstrap_indexes=` and `counter=`, and build `TrajectoryBoundaries.of_columns(ends)`. Not in `tests/public_api.json`.
- `compute_batch_targets` builds `boundaries = trajectory_boundaries(admitted.batch)`, calls the host estimators on `batch.rewards` / `batch.values` directly (no host→device→host round trip), runs `bootstrap_predictions` only when `boundaries.cuts.any()` (else `torch.empty((0, width))` using the width it already knows), and stores `boundaries` on `BatchTargets`.
- `ppo.py` / `damped_policy.py` read `targets.boundaries.bootstrapped_tail_fraction` and pass `targets.boundaries` to `selection_diagnostics`.
- `credit_assignment_probe.py`: `CreditRows.boundaries` replaces `dones` + `bootstrap_indexes`; calls `trajectory_boundaries(batch)` itself.
- Categorical cut rows: `targets[cuts] = p` for every layout; `_row_by_row_outcomes` in `tests/training/test_returns.py` starts its tail from `p`.

### Decisions marked for ship-review

1. **Boundaries live on `BatchTargets`** (concept review finding 1). `AdmittedRollout` is policy × batch and is built 2–3 times per snapshot update. `BatchTargets` is already the once-per-rollout credit record checked against its batch. This reads the direction's "once at learner admission" as "once, before learning, in original row order". Admission and bootstrap prediction do not carry a boundary record.
2. **Snapshot sibling credit keeps the plan's split** (finding 5, fence kept): `grouped_roots` still validates `(snapshot_id, seat)` on spans; `replace_root_targets` reads endpoint and cut from `boundaries.last_step[start, 0]` / `bootstrap_indexes[end, 0]`. The review recommends leaving sibling credit wholly on spans (same lookup, no branch deleted, one source) or moving it wholly onto boundaries (needs a non-span seat check). The Task direction names sibling credit as a consumer, so the split stays; **ship-review should decide** whether to drop the direction's sibling-credit clause. The built review (finding 3) again recommends restoring the span reads (`span.bootstrap_index`, `span.stop`) and removing sibling credit from `manabot/policy/README.md` and `manabot/model/training.md`; targets are identical either way. Fence kept; open as question 1 on the review page.
3. **Exact `p` at every categorical cut.** The paired run moved rectangular WDL targets by at most `2.98e-8`; packed targets matched exactly. Kept as built; alternative is the interpolated form for rectangular batches (built review question 2).

## Review targets

The post-cleanup review (`concept-review.page.html`, at `ecb1b3e6cc`) met all four targets below; none remain open for this Task. Later checks keep them true:

1. `bootstrap_predictions` is the chunk loop only; `compute_batch_targets` owns the empty width.
2. In `returns.py` and `credit_assignment_probe.py`, `boundaries` names only a `TrajectoryBoundaries`.
3. `docs/training-loop.md` describes `rl.transition_gae` by `ends` only.
4. No admission/bootstrap boundaries, no `| TrajectoryBoundaries` unions, packed targets bit-identical, `scripts/public_api.py check` passes with the snapshot unchanged.

Open for ship-review (no code change in this loop): decision 2 (sibling credit: restore span reads vs keep the split; targets identical either way, fence kept) and decision 3 (exact `p` at cuts). The review's notes (redundant `raw.shape[-1]` check, hand-built `BatchTargets` pairing, `reverse_waves` cost) need no action.

## Passes

- **Passes 1 and 2 are implemented in `d9b692199c`.** The boundary type, estimators, learner updates, sibling credit, probe and transport readers share the representation.
- **Pass 3 is implemented in `e6039e4ffb`.** Boundary validation, decision-aligned packing, diagnostics, bootstrap chunking and minibatch order are exercised through bounded PPO and damped updates.
- **Pass 4 is implemented in `084ed8652b`.** The learning rule owns the empty bootstrap width, and the estimators and probe distinguish terminal rows from trajectory endpoints in their names. Reviewed at `ecb1b3e6cc`: all targets met; production Python diff under `manabot/` is +207/−216.
- **Compress pass.** Snapshot grouping validates identity and hands root row indexes to scoring. WDL siblings read their frozen endpoint targets directly. Both estimators walk backward from endpoints without sorting rows by distance. The 127 focused return, rollout transport, learner and snapshot tests passed in 29.40 seconds.
- **Next: ship-review.** Decide questions 1 and 2 on `concept-review.page.html`; no further implementation pass planned.

### Evidence from passes 1 and 2

- The verifier used `9482494c0c47c56381237a3d99f5192f3750826c` as its base and passed 347 tests in 45.150 seconds after the final fix. The first run took 122.071 seconds with the dev engine build. The API snapshot check, changed-file Ruff check and framework import checks passed.
- Against the same base, the seeded 2,000-row packed fixture matched scalar GAE and WDL bit for bit over five lambdas, decision and elapsed counters, and two discounts for GAE. The 17-by-128 rectangular WDL fixture exposed the rounding propagation recorded above.
- The terminal-only test covers both packed batches and batches retaining a reset row. Scalar and WDL both skip forwarding that row. The wider run caught a critic config lookup on the skipped path, so the empty width now comes from the learning rule and all 70 PPO objective and snapshot retests passed in 16.63 seconds. The combined Python diff under `manabot/` removes four net lines.

### Evidence from pass 3

- The verifier used `2c6a2b61a06678e70b786395fe1d3ba7be03160f` as its base. All 22 focused tests passed in 2.21 seconds, and the verifier took 52.312 seconds including the dev build. Acceptance passed with 428 tests in 143.54 seconds and two CUDA skips. The API snapshot, Ruff and the documented NumPy example passed.
- The paired CPU comparison ran the same fixtures and native engine with the Python source from `9482494c0c` and the candidate. Weights and the collector used seed 17, the snapshot replay used seed 42, collection sampling used session seed 0, and PPO shuffling used seed 54. The five layouts were complete games, rectangular and packed one-seat exact quota, two-seat exact quota, and snapshot cuts with sibling roots. Scalar PPO, scalar damped and WDL damped produced 15 paired updates, with 180 decisions, 96 collection draws and 40 Adam steps per revision.
- Collection actions and RNG state after each draw, clock counters, retained decision indexes, minibatch order, PPO RNG state, optimizer exposures, policy parameters and Adam state matched exactly. Rectangular WDL targets, residuals and diagnostic floats moved by at most `2.98e-8`. Targets, selection groups, tail fraction and value scale matched exactly in all other cases.

### Evidence from pass 4

- The verifier used `2453948fd71684c29c3e2adc4e98823f0f7fd151` as its base. All 234 selected tests passed in 10.57 seconds, and the verifier took 12.938 seconds including the dev wheel build.
- All 131 focused tests passed in 37.98 seconds across returns, trajectory boundaries, memory execution and prefix storage, RL objectives, the offline credit probe, and terminal-only scalar and WDL targets with and without reset rows. Ruff and the public API check passed. The API snapshot matches the Task base. The paired return and optimizer evidence from Pass 3 still applies to the estimator paths.

### Publication verification

- After syncing to `0bd39f924b`, the diff verifier rebuilt the native extension
  and passed 371 tests. A separate run passed 116 public API, external consumer,
  package boundary, learning helper and decision-memory tests. Ruff passed on
  changed Python files, and the API snapshot matches the synced base.
- The paired CPU training comparisons used the earlier base `879aee0a37` and
  held the native engine constant. The rectangular one-seat WDL arm's weights
  changed by at most `1.19e-7`. The other five arms' weights matched exactly.

## Docs

Realign after the built review dropped the `of_columns` and maintained-updates sentences from the `transition_gae` row of `docs/training-loop.md` (finding 4): `manabot.policy.returns` is unpublished. Keep in sync:
- `manabot/policy/README.md`
- `docs/training-loop.md`

## Demo and acceptance check

```sh
uv run --no-sync python scripts/public_api.py check && \
uv run --no-sync python -m pytest \
  tests/test_public_api_contract.py tests/infra/test_external_consumer.py tests/test_package_boundaries.py \
  tests/training/test_returns.py tests/training/test_trajectory_boundaries.py \
  tests/training/test_rollout_transport.py tests/training/test_batch_closure.py \
  tests/training/test_two_seat_learning.py tests/training/test_credit_assignment.py \
  tests/training/test_snapshot_rollouts.py tests/training/test_rl_objectives.py \
  tests/training/test_ataraxos_gradients.py tests/training/test_learning_pieces.py \
  tests/training/test_memory_execution_rows.py tests/training/test_memory_prefix_storage.py \
  tests/training/test_learner_readback.py tests/training/test_collection.py \
  tests/training/test_game_errors.py tests/eval/test_credit_assignment_probe.py -q && \
uv run --no-sync ruff check manabot/ tests/ scripts/ && \
git diff --stat origin/main -- manabot/
```

Expect a smaller production diff under `manabot/` (a goal, not a gate on names or tests).

## Constraints and known fixtures

- `test_memory_execution_rows.py` chunks `bootstrap_predictions` with `bootstrap_rows=2` over un-compacted `next_obs`; keep one `next_obs` coordinate space (no live-column compaction).
- `test_memory_prefix_storage.py` admits a terminal-only batch with `len(next_done) == 3` for one column; validation only checks indexes where cuts exist.
- `test_snapshot_rollouts.py:827` mutates `span.seat` and expects `ValueError("...snapshot ID and seat")`.
- Cross-module imports in `manabot/` use public names; `returns.py` stays framework-free.

## Exclusions

Collection scheduling, RNG order, minibatch order, credit-clock definitions, exact-quota promotion (MTG-691), MLX, `RolloutBatch` transport layout, GPU runs.

## Deferred findings

- **File Task (0.4.0): one published batch-boundary reader** (finding 6). `RolloutBatch.bootstrap_indexes()` / `segment_ends()` return `None` without explicit spans, so outside callers still branch on layout, and nothing in the repo calls them after this work. Publish one reader (the `trajectory_boundaries` function or a `RolloutBatch` method) and deprecate the two methods. Waits because it adds a published name and the type should settle internally first.
- **Drop: remove the reset observation from complete-game `next_obs`.** Transport layout change; the skipped forward pass already removes its cost.
- **Drop: compact dead fixed-horizon bootstrap columns.** Adds a second `next_obs` coordinate space for a layout current recipes do not use.
- **Drop: cache `reverse_waves`.** The backward walk keeps only the current wave.
