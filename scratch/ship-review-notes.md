# Ship review notes (2026-11-30)

## What Jack Heart said (word for word)

> so why are thte second two columns not relevant for mac

> MTG-526 explicitly excluded MLX forward changes
>
> Why

> • But Metal forward dominates M4 Max collection (~90% of collection time: 2.67 s policy vs 0.27 s all host work at w160l8; 7.91 s vs 0.51 s at w384l8).
>   • All host work combined (prepare + Rust stepping + encoding + bookkeeping) is only 10.6% of collection at w160l8 and 7.1% at w384l8. Even 100% perfect overlap with zero batch-
>   halving penalty caps out at +12% / +8% — below the +15% keep gate (unlike the L4, where a faster GPU makes host work ~35–45% of collection).}
>
> are you saying we think it makes it slower, or just not much faster

> • Send MTG-526 back to build to fold the MLX collection require syncs (~40 lines in manabot/backends/mlx/collection.py:120-151) and measure the M4 Max delta before landing.
>
> lets at least try it

## Reading and next step

- Outcome for this ship-review pass: **go back to `build`** (Pass 7 in `scratch/plan.md`) to fold the mid-chunk `require` syncs and per-chunk `to_numpy(outcomes)` readback in `manabot/backends/mlx/collection.py` into the single final `mx.eval(...)`, matching Torch Pass 2's deferred-health and cold-diagnostic-retry pattern, and measure the M4 Max collection/training delta at `w160l8` and `w384l8` in `experiments/reports/collection_overlap.md`.
- Ship-review questions 1–3 (`collection_pipeline` keep/strip, Findings F1–F3, irreversible contract choices) remain open for Jack Heart's final call when `build` returns to `ship-review`.

## Ship review decisions (2026-11-30, post-Pass 7)

### What Jack Heart said (word for word)

> epxlain the questions

> /ship-review

> (1) `scratch/ship-review.html` § F1: Fold learner minibatch rl.policy_logs syncs per optimizer step (Torch + MLX): Fix here (2) `scratch/ship-review.html` § F2: Re-verify pipelined L4 throughput with restored scoped VectorEnv workers: Drop (3) `scratch/ship-review.html` § F3: Pre-existing CLI rough edges from QA (manabot sim uncached card GRU & managym academy opponents --policy): Fix here (4) `scratch/ship-review.html` § 1. Keep or strip two-cohort overlap (collection_pipeline)?: 1b (5) `scratch/ship-review.html` § 3. Irreversible contract choices made headless: 3a

### Reading and next step

- Outcome: **go back to `build`** (Passes 8–10 in `scratch/plan.md`). No follow-up Tasks filed (F1 and F3 are Fix here; F2 is Drop).
- Pass 8 (`1b` + `3a`): Strip two-cohort overlap (`collection_pipeline` and its cohort machinery/docs/public API addition); keep native Rust preparation, 4-slab transfer, cached `PolicyInference.check`, and deferred CUDA + MLX collection readback; keep `managym._managym._policy_input` private and `CollectorSnapshot` unchanged.
- Pass 9 (`F1: Fix here`): Fold learner minibatch `rl.policy_logs` / `require` syncs per optimizer step across both Torch and MLX, preserving strict `NumericalError` diagnostics without mutating weights on failure, and measure the CUDA + MLX impact in `experiments/reports/collection_overlap.md`.
- Pass 10 (`F3: Fix here`): Fix `manabot sim` to use `PolicyInference` (cached card-program GRU) and wire `--policy` in `managym academy opponents`.

## Headless delivery decision (2026-11-30)

Passes 8–12 implemented the earlier choices above. QA resumed local Torch
training, exercised serial MLX exact quota, produced the expected numerical
incident on both learners, and verified both CLI fixes. The bench measured
4.48 ms for 256 rows and 1.07× wall time with two workers under host load.
Full CUDA sync-debug verification, resume from a main-written save and the
Academy browser UI were outside that run.

Parallel simulation reproducibility is filed as MTG-553 in Infrastructure.
QA's identical-input two-worker runs produced 2/4 and 1/5 win splits, and the
CLI defaults to four workers. Game-scoped randomness belongs in its own Task.
The documented Torch thread override addresses the one loaded-host measurement
without a default change. The open priority choice is left in the backlog
(1a in the updated page).

Keep the prior overlap decision. The historical wide L4 comparison had no
eligible pair in its initial run and one in its repeat. The whole-update gain
was estimated to shrink toward 3% with wider models, so the serial path and
the measured preparation and readback improvements are the release scope.

Return to build for exact evaluation capture replay. PR head 1bf3eceb0
failed on Linux in tests/eval/test_eval_precision_profile.py at the exact
captured-logit assertion (3 of 192 logits, maximum difference 4.656613e-10).
The prior published run at 5b8ef35fb had the same failure at 6.9849193e-10.
The latest main Linux evaluation job and the focused branch macOS test
passed. The repair should isolate the live Rust slab and deserialized array
paths on Linux and preserve the exact check. Run the model, training and
evaluation integrations on the new head. The separate timing assertion
needed the expected Minibatch readback phase, which is fixed here.

## Headless decision pass 2 (2026-11-30)

Advance to delivery. The previous pass asked for exact CPU evaluation replay.
The repair found alignment-sensitive rounding in Torch's AVX-512 linear kernel.
The exact assertion passed on hosted Ubuntu with the repair and again with
zero-copy aligned native slabs at `e5a5a180`. After the slab reservation and
capture changes, QA verified exact branch-local CPU resume, shared float views,
and backend parity capture on Torch and MLX. The release preparation benchmark
met its M4 Max target at 2.42 ms for one worker and 2.41 ms for two. The final
Torch rejection change clears invalid recurrent state before the diagnostic
retry. The focused regression, the evaluation precision profile and the backend
capture checks passed locally on the published code revision.

Final Ubuntu evaluation replay and full Rust coverage belong to CI run
46538043218. CUDA sync-debug still needs a CUDA runner. A save written by main
with the same card content and Academy's browser UI are unverified. The QA save
that crossed main's Hare Apparent change was rejected by the existing content
compatibility checks. The last available paired Engine Budget artifact has
matching trajectories, game and simulation counts. Main already showed the same
direction of timing movement against the recorded reference, and the benchmark
build excludes the Python-feature paths this change touches.

The original overlap decision still holds. The wide prototype's 20.4% gain
came from one eligible collection update, with estimated whole-update gains
shrinking toward 3% as model size grows. MTG-553 remains in the Infrastructure
backlog (question 1a). No new person response or priority change was recorded.
