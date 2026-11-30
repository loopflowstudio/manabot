# MTG-526: native policy-input preparation, an asynchronous Torch forward, and two-cohort collection

Branch state: includes PR #651 (MTG-523) and PR #612 (0.3.0 removals).
The latter removed dense observation transport after the first two passes.

## Outcome

Every caller (serial collection, the learner's prefetch thread, MLX, Academy
and evaluation inference) gets the same `Prepared` arrays several times faster
from one GIL-free native call with four-slab transfer; both Torch CUDA and MLX
defer collection and learner-minibatch numerical syncs to one readback per
step; two-cohort collection overlap (`collection_pipeline`) is stripped before
shipping (recorded as evaluated in `experiments/reports/collection_overlap.md`);
and the two QA CLI rough edges (`manabot sim` uncached card GRU and
`managym academy opponents --policy`) are fixed.

## What the kickoff probes found

Both probes are in `scratch/` and run on the laptop with the `w160l8` frontier
model, TLA corpus decks, v11 input and the frontier capacities.

**Preparation holds the GIL for its whole duration, and two threads are slower
than running them one after the other** (`scratch/probe_prepare.py`, 256 rows,
bucketed, inference layout):

| | ms |
| --- | ---: |
| `observation_spans` | 0.08 |
| `admit_native` | 0.94 |
| admit + `prepare` | 18.0 |
| `PolicyInference.prepare` (check + admit + prepare + CPU "transfer") | 15–24 |
| 1 thread, per prepare | 15.4 |
| 2 threads, per round of 2 | 41.3 (serial would be 30.8) |
| 4 threads, per round of 4 | 114.3 (serial would be 61.6) |

One prepare makes about 13,100 Python-level calls. By cumulative time:
`RowSpans.scatter` 31% (`np.full` alone 20%), `RowSpans.features` 18%,
`ReadingPlan.read` 11–13%, `_facts` 10%, `transfer`'s dataclass walk 7%,
`PolicyInference.check` (`named_modules`, parameter versions) 5%, `_effects`
4%. Admission is 4%.

This is MTG-496's failure reproduced without a GPU: preparation grew from 3.8 s
to 10 s per update there, 2.6×; here two contending threads cost 2.7×. The
work is padding, float projection and integer joins over packed rows, which a
single native pass does without allocation churn. So the first cause of the
failed overlap is preparation's GIL hold, not the device reads.

**The forward's host reads are fewer than the task brief's 23, and nobody has
counted them at HEAD.** The MTG-318 table names `buckets.py:306`,
`facts.py:84`, `actor_critic.py:706`, which no longer exist: `Prepared` moved
that indexing to the host. What a read of `manabot/backends/torch/` finds
today: four `bool(condition.all())` reads per chunk after the forward
(`rl.require` three times in `policy_logs`, once for values in
`CollectionScope.sample`), `records.new_tensor(rows.lengths)` in
`decision_memory.py:173`, the per-chunk `outcomes.cpu()` for WDL, and the four
result copies. A blocking read on the inference thread releases the GIL while
it waits, so these are a smaller problem than the forward's ~680 kernel
launches, each a Python call that needs the GIL. The count has to be taken
with `torch.cuda.set_sync_debug_mode` on an L4; there is no CUDA here.

**Python's dense path equals its native path bit for bit**
(`scratch/probe_dense_parity.py`): 64 mid-game rows, bucketed and not,
inference and learner layouts, 89–90 arrays each, zero differing. Dense
`prepare` over `ObservationSelection.export()` is therefore an independent
oracle for the port until 0.3.0 removes it.

**A `Prepared` row is 80–363 KiB** (80 learner-bucketed, 121
inference-bucketed, 363 unbucketed). An exact-quota update has 47,616 rows:
3.6 GiB at the smallest layout, and the learner needs a different layout
(`select_programs`, per-minibatch buckets) from collection anyway.

## Decisions

Made here, for review. Items marked *(review)* came from the 2026-11-29
concept review (`scratch/concept-review.page.html`) and were taken in this
headless run as recommended.

1. **Prepared buffers stay ephemeral.** Collection prepares, infers and drops;
   the learner prepares its own minibatches. Passed over: retaining collection's
   `Prepared` (3.6–16 GiB per update, wrong layout) and a per-row cache.
2. **One GIL-free native call admits and prepares a native batch** *(review)*.
   The review measured that leaving `observation_spans` + `admit_native`
   (~1 ms), `PolicyInference.check`/`_admission_spec` (~1 ms) and `transfer`'s
   90-leaf walk (~1.3 ms) in Python keeps ~3.3 ms GIL-held per call: about
   1.7× under two threads, failing pass 1's own 1.2× gate. So Rust also runs
   admission's bounds checks and vocabulary lookups (it repeats them anyway),
   raising `ValueError` with today's messages; `admit_native` stays as the
   API that `eval/agents.py` and the backends call, backed by an admit-only
   native entry. Decision memory (`prepare_memory`, prefix interning) stays in
   Python and its `MemoryRows` attach to the result. Passed over: the draft's
   Python admission (keeps the duplicate lookups and the GIL hold).
3. **Native output is four contiguous per-dtype slabs** (f32, i64, i32, bool)
   *(review)*, with `Prepared` leaves as views into them, so `transfer` moves
   four blocks instead of walking 90 fields twice and `torch.cat`-ing into
   pinned memory; CPU and MLX read the views zero-copy. Passed over: 90
   separate arrays with a faster Python `transfer`.
4. **The native code is private and outside the rules engine** *(review)*.
   `managym/__init__.py` does `from ._managym import *`. Register
   `_policy_input` on `_managym` with `setattr` because PyO3's
   `add_function` appends even underscore names to `__all__`. Put the Rust in
   `managym/src/policy_input/` plus `managym/src/python/policy_input_bindings.rs`,
   not `src/agent/`. It stays out of `__init__.pyi`. Passed over: publishing it.
5. **Torch's catalog order stays in Python** *(review)*. `ActorCritic` passes
   `order_lengths=_catalog_order` (`backends/torch/policy.py:128,489`), an
   unstable descending sort, into `catalog_programs` and `_fact_programs`. Rust
   returns the referenced definitions and fact-program lengths; the ~10-element
   `FactPrograms.schedule` sort runs in Python when `order_lengths` is set, so
   `array_equal` against dense holds. Passed over: switching both paths to a
   stable sort (changes dense output; would need the pinned pilot re-checked).
6. **`PolicyInference.check` becomes a flat cached check** *(review)*: snapshot
   `(tensor, version)` and `(module, training)` tuples at scope entry, cache
   `Spec` and the compiled plan there, call `cache_programs()` eagerly on entry
   (as MLX does), and drop `forward_distribution`'s third
   `_parameter_versions()` walk when the guard already ran.
7. **`ObservationBatch.gather` releases the GIL** (`py.allow_threads`,
   `managym/src/python/observation_batch.rs:79`) for the learner prefetch.
8. **Rust is the only preparation path.** Pass 1 moved packed preparation to
   Rust. PR #612 subsequently removed dense preparation.
9. **Two cohorts are interleaved even/odd slots** *(review)*. `VectorEnv`
   dispatches fixed contiguous `SlotRanges` (`vector_env.rs:997`) and skips
   chunks with no active slot, so contiguous halves would idle half the
   threads. Even/odd masks keep every chunk busy, keep packed rows in slot
   order and stay balanced across curricula. Passed over: repartitioning
   `SlotRanges` per active mask.
10. **Exact quota under cohorts uses `_pool_quota_active` minus in-flight
    rows** (`training/rollout/collection.py:2704`) *(review)*, so the batch
    hits `num_envs × num_steps` exactly and the 2026-11-26 failure-tail fix
    survives. Passed over: the prototype's per-stream `_exact_quota_active`.
11. **`CollectorSnapshot` gains no `cohorts` field** *(review; irreversible
    if shipped)*. Paused `VectorEnv` state is the same for both modes, so a
    snapshot resumes with `collection_pipeline` toggled either way. The
    prototype's `cohorts: Literal[1, 2]` and cross-mode refusal are dropped.
12. **Two cohorts otherwise return as the removed prototype**
    (`baed2815e1`, `e9a1128dfc`, removed in `9c51e12886`): the
    `collection_pipeline` setting, the `prepare_step` split, recovery and
    worker-independence tests. Opt-in, as exact quota is.
13. **MTG-496's keep rule stands**: at least +15% collection decisions per
    second at both sizes against a paired serial exact-quota run, or the cohorts
    are deleted again. Native preparation and the forward changes are judged on
    serial collection and stay if they pay there.

## Source of truth

`Prepared` (`manabot/policy/prepare.py`) is the one policy input in every
backend. Its meaning is fixed by the checkpoint's `Tables` and `Readings`; the
native code reads a plan compiled once from them and never consults the running
engine's catalog. Pass 1 checked parity against Python's dense `prepare` before
PR #612 removed it. Current checks use packed fixtures and pinned pilots.

## Design

### Native preparation

`Spec` binds its checkpoint `Tables` once in a frozen native plan, including the
column operations of its `ReadingPlan` (copy, log, rank, one-hot, steps,
fact-value by kind), the definition-row lookup, the sorted record name and
token keys, fact divisors, link and join columns, and the kind sets
(`ORDINAL_ID_KINDS`, `NAMED_DETAIL_KINDS`, `PROGRAM_KINDS`,
`PROGRAM_TOKEN_KIND`). Python keeps each constant in one place and hands it
over; the Rust side defines none of its own.

One call takes the `ObservationBatch`, the bucketed capacities and object
remap, and the layout choices (`attention`, `facts`, `value_token`,
`select_programs`), releases the GIL, admits, and returns the four slabs plus
the offsets that `Prepared`, `FactRoutes`, `FactPrograms`, `EffectRoutes`,
`EventRows`, `PackedAttention` and `CompactAttention` view. No new crate unless
the buffer protocol proves insufficient.

Float parity: integer arrays are exact. Floats built from IEEE basic
operations are exact. `signed_log` is computed in float64 and rounded to
float32 as Python does; where a column's stored values are integers the plan
carries a NumPy-computed table, so those are exact too. Tests require
`array_equal` on the fixture corpus; the documented contract is 1e-6.

A changed Rust type or field here feeds no token hash, so `token_renames.rs`
and the pinned pilot are untouched; `tests/model/test_pinned_pilot.py` passing
unchanged is the proof.

### Asynchronous forward

Counted first on the L4, then removed in order of count. End state for one
collection policy call: no synchronizing read between the transfer and the
result copy. In `CollectionScope.sample` (`backends/torch/collection.py`)
*(review)*: legal support is checked on the host from `obs.legal_support`, not
GPU `valid.any(-1)`; WDL outcomes stay on device until the final readback; the
finite checks fold into one device `ok` flag read with the results; sampling
uses `torch.where(ok, probs, safe_uniform)` so NaN never reaches
`torch.multinomial` as a device-side assert; on `not ok` a cold path re-runs the
strict `policy_logs`/`require` on the failing chunk (re-preparing it if the call
was chunked) so `NumericalError` keeps its logits and `observation/*` tensors
while chunk memory stays bounded. Host lengths (`rows.lengths`) travel with the
transfer.

MLX serial collection evaluates the policy, values, numerical flags, private
draw and optional WDL outcomes together. Split groups finish each Metal forward
before launching the next. A rejected chunk leaves the sampling key in place
and reruns strict diagnostics from uncached history.

### Two cohorts

Even and odd slots alternate. While the inference thread runs one cohort's
forward and sampling, the main thread commits, steps, encodes, retains and
prepares the other, almost all of it in native code with the GIL released.
Weights change only between updates, so each row's behavior log-probability is
the update's own policy at that row's observation; a test recomputes it. Each
cohort is its own row group with one sampling call, so a pipelined run draws a
different action stream from a serial run with the same seed.
`collection_pipeline=False` stays bit-identical to today. All game mutation
stays on the main thread; an inference-thread error joins the executor before
propagating.

`VectorEnv` uses `std::thread::scope` slot threads.

## Acceptance check

```sh
uv run python scripts/bench_policy_input.py
```

prints, for the 256-row TLA batch, milliseconds per preparation and the
1/2/4-thread scaling. Expected on the M4 Max: at most 5 ms per preparation
(from 15–24), and two threads within 1.2× of one thread's wall time (from
2.7×).

On the L4, `experiments/collection_overlap.py` gains arms and
`experiments/reports/collection_overlap.md` a dated section with one table per
size: serial at `5a8da0cba`, serial with native preparation, then deferred
readback. Measure the persistent pool in serial and then add two cohorts.
Compare each pair on solo L4s over matching error-free updates u2–u4 and
record the synchronizing-read count before and after deferred readback.

## Affected surfaces

- `manabot/policy/prepare.py`, `spans.py`, `admission.py`: packed preparation
  and admission call Rust. `RowSpans` retains the field projections used to
  inspect packed observations.
- `managym/src/policy_input/`, `managym/src/python/policy_input_bindings.rs`,
  `managym/src/python/observation_batch.rs` (`gather` releases the GIL).
- `manabot/backends/torch/policy.py`, `collection.py`, `rl.py`,
  `decision_memory.py`, `arrays.py`; `manabot/backends/mlx/policy.py` uses
  the shared `prepare`. MLX `collection.py` and `rl.py` defer collection checks.
- `manabot/training/rollout/collection.py`, `numerics.py`, `admission.py`
  (the learner's `ppo-prepare` prefetch thread speeds up with no edit),
  `manabot/training/loops/self_play.py` and its settings.
- `managym/src/agent/vector_env.rs` and `vector_env/slots.rs`.
- Every other `prepare` caller keeps working unchanged: `manabot/eval`,
  `manabot/belief`, `manabot/verify`, Academy's policy provider,
  `manabot/backends/parity.py`.
- `tests/public_api.json`: `collection_pipeline` on the collector and settings
  is an addition (`scripts/public_api.py record`, no `--allow-break`).

## Absent and error states

- A layout the plan does not cover raises `ValueError` naming it. There is no
  silent fallback to Python for a native batch.
- A lookup miss cannot occur after admission; the native code still bounds
  every index and raises `ValueError` instead of reading out of range, so an
  unadmitted batch fails loudly.
- An empty batch, a batch with no facts, no effects or no legal action returns
  the same empty shapes and `legal_support=False` as today.
- `SelfPlay` refuses `collection_pipeline` with odd streams, one learning seat
  or complete games. Runtime admission requires Torch on CPU or CUDA before
  policy construction or resume.
- A numerical failure in the inference thread reaches the collector as the same
  `NumericalError` with the same tensors; a game failure in one cohort refills
  as in serial collection.

## Operational boundary

Preparation is single-threaded native code: it runs beside the forward and the
stepping pool, so it takes one core. No test induces load; the thread-scaling
reading comes from the benchmark script, not a test. L4 runs launch under
`--max-usd 10` for the whole experiment (MTG-496's eight rentals cost $0.80).

## Exclusions

- Decision-memory assembly in Rust.
- Legacy observation transport and v9/v10 support removed in PR #612.
- Two-cohort collection overlap (`collection_pipeline`, stripped in Pass 8 per ship-review `1b`), Torch MPS, CUDA graphs or `torch.compile`.
- Cross-process inference, shared-memory rings, policy lag, free-threaded
  Python.
- Changing a recipe's default closure.

## What goes

- The `ObservationSpans` branches inside `prepare`, `_facts`, `_effects` and
  `_referenced_definitions` (`native is not None`), and `full_word` call sites
  that only they used.
- The per-call `named_modules` walk in `PolicyInference.check` and the third
  `_parameter_versions()` walk in `forward_distribution`.
- `admit_native`'s Python body for native batches, and `transfer`'s per-leaf
  walk for native `Prepared`.
- `SlotWorkers`, `PyVectorEnv._stop_workers` and `rayon-core` (pass 5, F1).
- Python vocabulary admission in `manabot/policy/admission.py` (F3).
- `scratch/` before landing; the two probes become
  `scripts/bench_policy_input.py` and the parity test.

Must survive: bit-identical `Prepared` for packed callers, the pinned pilot,
serial collection's sampling stream and `NumericalError` evidence.

## Passes

**1a. Packed checkpoint admission and GIL-free batch gathering** committed as `f9681d4ba`.

**1b. Fused native preparation, slab transfer and cached Torch inference** committed as `a531894b6`.

On the M4 Max, the default 60-round release benchmark for 256 TLA rows
measured 2.39 / 2.74 / 3.44 ms per round at 1 / 2 / 4 workers. Two workers
took 1.15× the single-worker wall time. Three other 60-round trials measured
2.54–3.01 ms at one worker and 1.05–1.10× at two. The 20-round release
trial measured 2.42 / 2.96 / 3.37 ms and narrowly missed the two-worker gate
at 1.22×. The last admission-only measurement was 0.16 ms with bucket
selection. The preceding pass recorded 2.04 ms for admission and 23.70 ms
for full preparation at one worker.

The layout matrix passed exact leaf parity, including the TLA sample, saved
fact limits, empty batches, shared effects and history. Focused MLX and Torch
checks, Torch MPS slab copies, collector memory and admission, both bundled
pinned pilot replays, Etude replay, public API and package boundaries passed.
The optional frontier replay requires its checkpoint. The full Rust suite
is deferred to CI. Formatting passed for touched Rust files.

**2. Deferred CUDA readback** completed in `7e8cb18de`. Both sizes went from eight waits per call to one and all nine L4 regressions passed. Readback improved serial collection by 7.4% at `w160l8` over one matched update and 6.6% at `w384l8` over two. [Serial L4 results](../experiments/reports/collection_overlap.md#2026-11-29-native-preparation-and-cuda-result-readback-mtg-526)

**3a. Persistent `VectorEnv` workers** completed in `ba6ceb95c` and `f364102ba`. The serial pool measured −7.9% at `w160l8` and +0.8% at `w384l8`. All 34 focused Rust checks, six Python slot checks and five exact-quota checks passed. The u5 combat probe exposed a slab-transfer error fixed by `25f5921a3` and verified on MPS. [L4 results](../experiments/reports/collection_overlap.md#2026-11-29-persistent-workers-in-serial-collection-mtg-526)

**3b. Two cohorts** built in `b40d69e85`. Local checks passed for exact quota,
failure recovery and replay, snapshot toggling, worker shutdown and recomputed
policy likelihoods with and without GRU decision memory.

**3c. First paired cohort comparison** used `b40d69e85`, seed 40902.
`w160l8` cleared the gate at +27.7% over u2–u4. At `w384l8` every
comparison ordinal had a refill in at least one arm, leaving no eligible pair.
Pipelined native stepping took 105 s in u4 and 280 s in u5 without a refill.
All four CUDA combat probes completed.
[L4 results](../experiments/reports/collection_overlap.md#2026-11-29-interleaved-two-cohort-collection-mtg-526)

**3d. Wide-model repeat** recorded in `68d004dd9`. `w384l8` cleared the gate at +20.4% on the sole eligible pair (40903 u4). The initial native stepping stalls did not recur. [L4 results](../experiments/reports/collection_overlap.md#2026-11-29-wide-model-throughput-repeat-mtg-526)

**3e. Learning comparison and keep decision** recorded in `4b26949f2`. Four 30-update L4 runs and 384 paired matches put the pipelined curve 0.39 points below serial, within the 0.52-point serial seed spread. Keep the option opt-in. [Learning results](../experiments/reports/collection_overlap.md#two-cohort-learning-comparison-mtg-526)

**4. MLX impact** recorded in `4b08afbbf`. Preparation fell 59% and 64%. Pool stepping saved 0.6% and 1.2% of serial collection time, so F1 returns to scoped threads. `mx.eval` releases the GIL and fully hiding the measured host work would add about 12% and 8%, so MLX stays serial. [MLX results](../experiments/reports/collection_overlap.md#2026-11-29-native-preparation-and-persistent-workers-on-mlx-mtg-526)

**5. Concept-review fixes F1–F4** completed in `3148dc2e0`, `58d7123a6` and `3682a1178`. Scoped workers, Rust vocabulary admission tests, uncached GRU diagnostics and early backend admission passed focused local checks. CUDA-only tests and pipelined L4 throughput with scoped workers remain deferred.

**6. Concept-review fixes F5–F7** completed in `8f8c2dfd7`, `306d550a0` and `9d4ec38de`. The bound plan, native fixtures, batched transformer memory, transfer byte counts, MLX parity, pinned pilot, public API and package boundaries passed. The release benchmark measured 2.15 / 2.50 / 3.24 ms per 256-row round at 1 / 2 / 4 workers (1.16× at two). Rust and CUDA suites go to CI.

**Concept review of `d57a89d20`** (`scratch/concept-review.page.html`): F5–F7 verified fixed; no findings remain in scope. Its two follow-ups are the deferred findings below.

**7. Deferred MLX collection readback** completed in `113abc376`. Both M4 Max model sizes now read each group once. Pooled collection gained 3.9% and 3.0% at `w160l8` and `w384l8`, with active training at −1.0% and +8.7%. The wide reverse-order pair was flat in collection and its training rates reflect different host loads. Exact scalar and WDL draws, numerical evidence and RNG recovery passed on Metal. [M4 Max results](../experiments/reports/collection_overlap.md#2026-11-30-deferred-mlx-collection-readback-mtg-526)

Pass 7 answered the ship-review request ("lets at least try it", `scratch/ship-review-notes.md`): +3.9% / +3.0% collection on the M4 Max, kept because it is fewer syncs with identical draws. Ship review (2026-11-30, verbatim in `scratch/ship-review-notes.md`) selected: `1b` (strip two-cohort overlap), `3a` (confirm private `_policy_input` and unchanged `CollectorSnapshot`), `F1: Fix here` (fold learner minibatch syncs on Torch + MLX), `F2: Drop`, and `F3: Fix here` (fix `manabot sim` uncached card GRU and `managym academy opponents --policy`). Three passes remain:

**8. Strip two-cohort overlap (`collection_pipeline`) (next — ship-review `1b`, `3a`).**
- Delete two-cohort orchestration and public/internal surface added for `collection_pipeline`:
  - `manabot/training/rollout/collection.py`: remove `_collect_cohorts`, `_prepare_cohort`, `_finish_inference`, `_commit_cohort`, `CohortDecision`, `collection_pipeline` parameter/field on `open_collector` and `Collector`, and unused `reserved` parameter on `_pool_quota_active` if serial doesn't use it.
  - `manabot/training/rollout/numerics.py` and `manabot/backends/torch/collection.py`: remove `PipelinedScope`, `InferredChunk`, `CollectionSession._supports_pipeline`, `prepare_step`, `second_cohort_memory`, while **keeping** deferred CUDA readback, `CollectionScope.sample`, safe `torch.where` multinomial, and clean GRU `NumericalError` diagnostics.
  - `manabot/training/loops/self_play.py`, `manabot/backends/torch/runtime.py`, `manabot/backends/mlx/runtime.py`, `manabot/training/state/backend.py`: remove `collection_pipeline` setting, validation, `learner_digest` exclusion, `supports_collection_pipeline`, and `admit_execution(..., collection_pipeline=...)`.
  - `tests/public_api.json`: remove `collection_pipeline` from `open_collector` so the published API has zero breaking or unnecessary additions (`scripts/public_api.py check` passes).
  - Docs: remove the `collection_pipeline` / overlapping two-seat exact-quota paragraphs from `docs/training.md`, `docs/training-loop.md`, `manabot/README.md`, and remove cohort-only tests from `tests/training/test_batch_closure.py`, `tests/training/test_collection_readback.py`, `tests/verify/test_continuation_input.py` (keeping all serial exact-quota, deferred-readback, numerical-failure, and native-prep tests).
  - `experiments/reports/collection_overlap.md`: keep the recorded L4 and MLX measurements intact (never rewrite frozen evidence) and add a brief dated note stating two-cohort overlap was stripped before shipping because fast Rust stepping + native prep already shrank host work to ~4.5–5.3 s/update (shrinking overlap toward ~3% whole-update on larger models). Clean up any broken references in `experiments/collection_overlap.py` so imports/tests stay green.
  - Note: also check `tests/eval/test_eval_precision_profile.py::test_capture_replays_arena_logits_and_builds_grid` (failed by 1 ULP, `2.3e-10`, on Ubuntu CI) if touched or reproducible.

**9. Fold learner minibatch `rl.policy_logs` syncs per optimizer step on Torch + MLX (ship-review `F1: Fix here`).**
- Across `manabot/backends/torch/rl.py`, `manabot/backends/mlx/rl.py`, and `manabot/training/updates/` (PPO / damped-policy / any minibatch accumulation loop calling `rl.policy_logs` or per-minibatch `require`):
  - Fold the three per-minibatch `rl.require` syncs (legal support, finite logits, finite logs — plus any value/ratio/loss finite checks inside minibatch accumulation) into a device `health` flag checked once per optimizer step (before applying gradients / stepping the optimizer).
  - Preserve exact `NumericalError` diagnostics and invariants on failure by re-running the failing minibatch with strict checks without corrupting model/optimizer weights.
  - Add focused tests on both Torch (including CUDA sync-debug check if applicable, plus CPU parity & numerical-failure rollback) and MLX (exact parity, numerical failure, zero weight mutation on failure).
  - Measure learner and whole-update throughput before vs after on M4 Max MLX (serial, one MLX process at a time) and on solo L4 CUDA if within budget, recording results in `experiments/reports/collection_overlap.md`.

**10. Fix pre-existing QA CLI rough edges (ship-review `F3: Fix here`).**
- `manabot sim`: open `PolicyInference` (or reuse the cached inference scope) so decisions don't re-run the card-program GRU on every step (~88 ms → ~3 ms); verify with a focused test.
- `managym academy opponents`: accept and honor `--policy` (shared policy/opponent options) so registered specs appear in the listing; verify with a focused test.
- Keep package boundaries clean (`tests/test_package_boundaries.py`, `scripts/public_api.py check`).

## Done when

- `scripts/bench_policy_input.py` shows preparation ≤ 5 ms per 256 rows and
  flat under two threads on the M4 Max.
- Parity, pinned pilot, public API and package-boundary checks pass.
- Two-cohort overlap (`collection_pipeline`) is cleanly removed from code,
  docs, tests, and `tests/public_api.json`, with the closeout decision noted in
  `experiments/reports/collection_overlap.md`.
- Collection and learner minibatch numerical syncs are folded on both Torch and
  MLX, with tests verifying parity, strict `NumericalError` recovery, and
  measured CUDA + MLX impact recorded in
  `experiments/reports/collection_overlap.md`.
- Both QA CLI fixes (`manabot sim` cached `PolicyInference` and
  `managym academy opponents --policy`) land with focused tests.

## Deferred findings

None. (F1 and F3 pulled into Passes 9–10; F2 dropped with `collection_pipeline`.)

## User-facing docs

- `docs/training.md`, `docs/training-loop.md`, `manabot/README.md`: remove `collection_pipeline` / overlapping two-seat exact-quota paragraphs in Pass 8.
- `manabot/policy/README.md` (GIL-free native v11 admission/preparation, four-slab `Prepared` views, float contract)
- `managym/README.md` (`VectorEnv` scoped workers, GIL-free `ObservationBatch.gather`)
- `manabot/backends/mlx.md` (deferred MLX collection/learner syncs and chunk limits)
