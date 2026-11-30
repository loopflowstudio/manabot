# Questions and assumptions (MTG-526 kickoff)

- Assumed "unchanged learning trajectories" means the same distribution and a
  learning curve inside seed spread, not the same sampled actions: two cohorts
  are two row groups with one sampling call each, so a pipelined run cannot
  reproduce a serial run's action stream. Serial collection stays bit-identical.
- Assumed the native entry stays private as `managym._managym._policy_input`
  (concept review 4a). Publishing it needs a name and a `public_api.py record`.
- Irreversible once shipped, decided by omission: `CollectorSnapshot` gets no
  `cohorts` field (concept review). Taken headless; plan decision 11.
- Assumed L4 spending for this Task is capped at USD 10 under `--max-usd`.
- The brief's "23 synchronizing host calls" describes code that has since moved
  into `Prepared`. The current count is unmeasured; pass 2 measures it first.
- Local `main` in `/Users/jack/src/manabot` is behind `origin/main`
  (`726a68e87` vs `5a8da0cba`), so `lf sync main` did not bring in PR #651; this
  branch merged `origin/main` directly.
- Idea not in the plan: have the native call take coordinates across several
  batches, folding `ObservationBatch.gather` into preparation for learner
  minibatches.
- Split the native pass after checkpoint admission and batch gathering so the
  immutable Rust boundary could be verified through existing policy callers.
  The preparation gate applies after projection and transfer use that boundary.

- Set the benchmark default to 60 rounds per worker count. The first 20-round
  release trial measured 1.22× at two workers. Four 60-round trials measured
  1.05–1.15× on the same 256-row workload.

- Counted the first real 256-row policy call at each size. Torch warns when
  enabling sync debug mode, so the operation count excludes that notice.

- Main landed #612 before this sync. Kept its packed-only policy interface and
  explicit belief rows. Belief validity and ownership extend the Rust object
  layout so flat joins and compact attention use the same stride.

- Use a fresh serial L4 baseline after #612 for measuring the persistent
  worker pool. The earlier forward-stage runs predate the packed-only sync.

- Use Rayon Core for scoped, borrowed jobs on the persistent workers. Keep
  the first active range on the caller and retain join handles so dropping
  the vector reaps every worker.

- Classify `collection_pipeline` as an execution setting for continuation
  identity. Direction changes keep the same native snapshot and private RNG
  state. The next update samples the restored RNG in its newly selected grouping.

- When the global quota tail selects only slots in the in-flight parity,
  drain the current group before picking again. Count an idle stream against
  a whole even/odd round so healthy updates still report zero idle slots.

- The first cohort launch stopped before renting when Etude's single PUT
  to R2 returned no reply. Staged the identical 67,205,120-byte tar from
  `b40d69e85` with multipart upload. Its SHA-256 is
  `da3a0ba22dabc2f6b2dda2d54c944faffee9b3009e0bc171365161eab038a722`.

- Read learning at updates 10, 20 and 30 on the existing 32 held-out trophy
  deals. Use each serial seed's three-point mean to define seed spread. Use
  an $8 cap for the distinct learning launch label, leaving $2 for the
  earlier throughput launches.

- Post-implementation concept review (2026-11-29), taken headless as
  recommended: revert the persistent `VectorEnv` pool to scoped threads (F1,
  1a) after pass 4 reads the pool on MLX; land F2 and F3 here (3a); make
  `supports_pipeline` internal and admit `collection_pipeline` in
  `admit_execution` (F4, 2a). Irreversible once 0.3.x ships: whether
  `CollectionSession.supports_pipeline` is public. Chosen: not public.

- For the local MLX comparison, keep the L4 recipe's 256 streams, four native
  workers and model-specific execution row limits. Shorten exact quota to
  32 transitions per stream and discard update 1 as warmup. The 64-transition
  pilot took 112 seconds for its first update under a host load above 100.
  Compare `cbd5e9b40`
  with `eb96cc30b` for native preparation on packed-only v11 and use
  `a531894b6` as a separate historical reading across the transport cleanup.
- Use the first run's completed MLX rows recovered from the session log after
  the restart. For the four-arm wide comparison, all arms have u2 and the
  Python baseline has no u3. Stop the repeat after the baseline completed
  under heavy swapping. Keep MLX serial and use scoped workers in pass 5.

- Use an empty inference cache for the rejected chunk's diagnostic forward.
  Successful groups keep their existing GRU retention schedule.

- Concept review of `75e9066f0`, taken headless as recommended: one bound
  plan passed to `prepare` (1a, over two arguments) and slab copies plus
  grouped extras copies in `transfer` (2a, over one combined buffer). Both
  are internal; `prepare`'s signature is not in `PUBLIC_MODULES`' snapshot
  unless `public_api.py check` says otherwise.

- Applied the transfer slab rule to MLX's compact-attention metadata as
  well as catalog definition selection. The live-token layout put this
  metadata in Torch's float32 and int64 copies even though Torch uses only
  the flat indexes and offsets.

- Kept NumPy numeric readings for diagnostic feature edits and independent
  parity checks. Rust owns the compiled readings used during policy preparation.

- QA (2026-11-29) found two pre-existing rough edges outside this change:
  `manabot sim` never opens `PolicyInference`, so each decision re-runs the
  card-program GRU (~88 ms vs 2.9 ms on Academy's cached path, same on
  `origin/main`); and `managym academy opponents` ignores `--policy`, so a
  registered spec never appears in the listing.

- For Pass 7, repeat the previous scalar-critic MLX workload in both arm orders.
  Reuse the same native wheel and checkout for all runs. The baseline in repeat
  runs loads `CollectionScope.sample` from `34ee02069`; the candidate uses the
  working implementation. Cover WDL and chunked collection separately on Metal.

- Preserve the MLX execution row limit with one asynchronous forward in flight.
  Evaluate the final chunk with the draw and commit the split key after validation.
- Link the historical MLX benchmark and Metal probe at their recorded commits.

- Keep the historical evaluation curve in the report declaration and link
  its launch and evaluation recipe at `c5e453ae8`. Current benchmark
  declarations launch the serial arms.

- For Pass 9, replay strict checks over the rejected chunk's stored outputs
  and reprepare only its observation. This preserves evidence when Metal
  scatter or a model forward could produce different values on a second run.
- Read chunk metrics with the policy flags, then apply the existing chunk
  weights in host precision. Apply the new learning rate only after admission
  and gradient clipping so a rejected first step preserves the optimizer rate.
- Use exact eager/deferred comparison on CPU for both frameworks and exact
  failed-step preservation on Metal. Metal scatter varied at the float32
  rounding level across independent runs with identical weights.
- For Pass 10, share one warmed catalog per distinct backend policy across
  simulation workers and retain the backend's scalar sampler. Compare 24 fixed
  native observations with the earlier QA update-12 checkpoint and a fixed Torch
  seed. Use a command-local registry for explicit Academy catalog options.

- Concept review of `7afc1f724`, taken headless as recommended: fix Pass 9's
  F1–F3 here (1a, over 1b/1c) and drop F4 (2a, over binding `InferenceScope`
  on `ModelPlayer`). All reversible and internal.

- For Pass 11, guard CUDA from readback construction through `finish`.
  Optimizer finite checks run after that boundary. Reuse pinned asynchronous
  Torch transfers and reduce the actor mask at fixed shape. Torch's blocking
  copy and boolean indexing both call `memcpy_and_sync`.
  [Copy kernel](https://raw.githubusercontent.com/pytorch/pytorch/v2.11.0/aten/src/ATen/native/cuda/Copy.cu)
  [Nonzero kernel](https://raw.githubusercontent.com/pytorch/pytorch/v2.11.0/aten/src/ATen/native/cuda/Nonzero.cu)

- Count a simulated game as complete for progress and ETA when its worker
  appends the game record. Workers can claim their next game before it finishes.

- Headless ship review left MTG-553 in the Infrastructure backlog (review
  question 1a). QA's local Torch thread override remains documented because the
  timing difference came from one loaded host.

- Keep the backend parity recorder on the learner's bounded chunk boundary.
  `MinibatchReadback.add` exposes the same rows and objective the old
  optimizer health hook recorded. The parity receipt and training path can
  keep their current interfaces.

- Align inputs at the Torch CPU feature and fact projections. Shared transfer
  alignment restored exact replay on hosted Ubuntu but broke storage sharing
  for writable NumPy views. The projections can copy their misaligned input
  where the kernel depends on it and reuse inputs Torch already aligned.

## CPU float alignment placement (2026-11-30, headless realign)

Concept review of `40408b966` F1: took 1a (64-byte-aligned Rust float slab +
`cpu_input` at Torch CPU transfer; remove `projection_input` from layers).
Alternatives 1b (keep HEAD) and 1c (aligned slab, layer-side check) passed
over. Reversible; no serialized or public API change.

The float slab exports complete blocks, including initialized padding. Transfer
counts track accelerator traffic. The CPU regression counts `Tensor.clone`
calls during transfer and the forward.

## Slab reservation (2026-11-30, headless realign)

Concept review of `efdfe1e57` F1: took 1a (reserve `ceil(elements/16) +
arrays` blocks and include `belief_width`). Passed over 1b (accept
reallocations on small, opening and belief batches). Internal and
reversible; exported slab length and transfer bytes are unchanged.

For Pass 15, bound compact fact storage from the packed row count and apply
the same minimum and power-of-two rounding as projection. Saved fact kinds
can remove rows, so the packed count is a safe upper bound without another
scan. The benchmark swaps only the release extension between arms and keeps
the Python code, interpreter and workload fixed.

For this compress pass, reserve one rounded block count per projected float
array. Keep the packed fact count as an upper bound so sizing adds no scan
for facts a checkpoint omits.
