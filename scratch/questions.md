# Questions and assumptions (MTG-527)

- **Standalone eval pool kept.** `manabot/eval/workers.py`'s `eval_workers`
  pool stays as `eval_throughput --runner vector`. Etude's pool now runs every
  production eval, so the pool could be deleted. Kept as the smoke's reference
  arm and for its VRAM-aware CUDA sizing. Delete it once Etude's pool matches
  it on M4 Max and L4?
- **31,000 games/hour target vs the merged pool.** The 33,000 figure is the
  pre-`--workers` independent-process sweep; the merged pool's release panel
  measured 27,181–27,584 end to end for the same checkpoint on a loaded host.
  Assumed: a managed result under 31,000 is judged against one same-hour
  `--runner vector --workers 2` run, not against 33,000 alone.
- **`--max-batch` removed** from `eval_throughput` with no replacement.
- **Scalar evals** now load one checkpoint copy per worker and lose
  cross-process forward batching. Not measured in this Task.
- **Concept review 2026-11-29, headless picks (recommended options):** clean
  `Logits` + `agents.py`-owned `PolicyCache` in pass 1 (1a); managed runner
  writes per-wave `BatchReport`s via `play_sweep` (2a); `MANABOT_EVAL_DEVICE`
  exported only for an explicit `--device`, demo omits it (3a).
- **Etude branch head moved** `afe64c66` → `ae1444ff` (docs only); lock the
  head and record the SHA in the PR.
- **Etude PR #161 feedback candidates:** the 64-deal wave drains the vector at
  each boundary on tournaments above `64 × workers` deals; CUDA worker sizing
  ignores VRAM.
- `.github/workflows/release.yml:202` pins `etude-sdk[eval,s3]==0.5.0` from
  PyPI; it moves to 0.5.1 with the pin flip, not on this branch.

- **Smoke artifact recovery.** The MTG-523 checkout path was absent. The
  retained checkpoint was recovered from Etude's content cache and its
  SHA-256 verified. Both arms used those same bytes.
- **Offline execution probe.** Etude requires an allowance in
  `experiments/etude_execution.py`; set one hour for its three-update job.
  Validation used offline checks only.
- **Throughput comparison.** The managed and standalone runners use their
  existing arena identities, which derive distinct game seeds from the same
  held-out pool pairs. The same-hour runs had markedly different load
  averages. Both missed 31,000 games/hour.

- **Built-code review 2026-11-29, headless picks:** land F1–F4 on this branch
  (1a); `--runner managed` rejects cross-lane `--device` everywhere (2a)
  rather than mapping `--device cpu` to `CUDA_VISIBLE_DEVICES=""` on CUDA.
- **Shared probe identities.** Scalar and standalone vector now put the
  resolved precision in the scheduled match config, matching managed. The
  paired arena derives common game seeds across precisions. Exact action
  parity across the two bf16 worker pools remains an open measurement.

- **Post-pass-4 review 2026-11-29, headless pick:** 1a, open the unmerged
  PR as-is; 1b (quiet-host float32 parity + bf16 re-check before PR #161
  review) remains available if the reviewer wants it.

- **Compress pass.** Kept the documented direct `play_batch` entry point and
  its duplicate-key check for callers supplying pre-resolved deals.
