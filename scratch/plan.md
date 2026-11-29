# MTG-514: overlap vector stepping with GPU forwards and tune steady-state evaluation batching

## Outcome

Keep the host and accelerator busy during managed checkpoint evaluation.
Report games per hour, agent forward and queue-wait shares, whole-run and
steady-state batch rows, replay verification, and host load for at least 128
held-out TLA trophy deals on an L4 and a quiet M4 Max. On L4, seeded `w384l8`
bf16 should beat the 64-slot, 32-row reference with prior optimizations
enabled in both arms. The managed queue-wait target is under 15% of wall.
Change production defaults only after measuring a wall-time improvement over
2% or removing a replay stall.

## Completed

- Managed benchmark, worker-sized vectors and game-counted replay backpressure landed in `ed9c9f017`, with the CLI docs drafted in `f87ac0d07d`.

Managed CPU (production callback) and MPS (sweep callback, two slots, 128
max-batch, one replay thread) each completed two deals with Etude 0.5.0.
All eight float32 legs agreed on actions, pre-decision digests, endings and
winners. Both replayed 389 decisions with no mismatches. Receipts are
`/tmp/mtg514-managed-cpu-02/summary.json` and
`/tmp/mtg514-managed-mps-smoke/summary.json`. MPS read a real shared-agent
batch log and reported 213 forwards, 1.83 rows per forward overall and 2.13
inside its first-to-last peak window. The smoke arms ran on a heavily loaded
M4 Max and cannot select defaults or decide whether to build waves. Focused
loader, vector and receipt tests, Ruff, and the public API check passed.

## Next pass — measure managed steady state and select defaults

1. Run one L4 panel with sealed results on 128 held-out deals, one shared
   checkpoint and the published Etude SDK. Use
   `experiments/eval_throughput.py --runner managed --device cuda --deals 128
   --precision bf16`. Start at 64 slots, max-batch 32, two replay workers.
   Repeat matched arms with larger coalescing ceilings, smaller vector slots,
   and one versus two replay workers. Select and repeat the fastest arm under
   comparable host load. Keep the seeded `w384l8` file fixed across arms.
2. The generic `l4` offer was over its template's hourly ceiling on Nov 28.
   Etude offered rentable L4s through `exp73-layout-gpu` (16 vCPUs) and
   `mtg324-l4-ab` (6 vCPUs) at $0.69/hour. Check the quote again and use a
   single window under `--max-usd 5`. The working CLI credential invocation is
   `doppler run -p etude -c prd -- doppler run -p manabot -c prd
   --preserve-env=RUNPOD_API_KEY -- uv run --no-sync etude availability exp73-layout-gpu`.
   See MTG-506's working fresh-host setup in
   `/tmp/mtg506-l4.8QOC64/run-panel.sh`. Use the locked SDK for MTG-514 and a
   release engine built from the measured checkout. Retain summaries, batch
   and worker receipts and replay check results, record the launcher's cost
   once, and confirm rental deletion. No rental has started for MTG-514.
3. Run matched M4 Max managed MLX/MPS arms if the host is quiet. Otherwise
   report Apple steady-state timings pending. The existing macOS smoke
   extension was copied from MTG-506 and only used for functional checks.
   `ETUDE_INPUTS_DIR=/tmp/mtg497-probe/inputs` supplies the corpus locally.
   The seeded benchmark checkpoint used in smoke is
   `/tmp/mtg514-managed-cpu-01/w384l8.safetensors`.
4. Profile retention on the same workload. The eval path writes two
   uncompressed JSONL trace files per single-deal pairing, each fsynced
   (`manabot/eval/match.py`). Card-evidence compression is a separate gzip
   call (`manabot/sim/card_evidence.py`). Change storage only if the matched
   wall-time comparison clears 2%. Lowering gzip level changes new compressed
   blob SHA-256 values. Retained blobs still verify by their stored digest.
5. Apply measured winners to `experiments/tla_trophies.py`,
   `manabot/eval/vector.py` and the benchmark as applicable. Keep scalar
   `AGENTS*` at 32. Verify the winning arm's replay receipts. Use managed
   accelerator `queue_wait_share` to choose whether to proceed to two waves.

The review in `scratch/concept-review.html` established that Etude already
overlaps game work and inference across processes. Earlier MTG-506
single-process and 32-deal results did not test that scheduler. Etude 0.5.0
allocates game processes from CPU and memory and does not expose a worker
count on `EvalJob`. Its `max_batch` limits coalescing concurrent requests and
also caps match concurrency. It does not split an oversized pre-collated
`Prepared`. GPU queue wait in `batches.json` measures time selecting for
requests before recorded forwards. It does not account for wall time after
the last forward. 873 playable held-out pools give 436 disjoint pairs.

## Conditional pass — overlap two waves only if queue wait stays above 15%

Also justified if a supported single-process target shows exposed host time
above 15%. No engine or Etude SDK change is planned.

- Use one vector with `slot % waves` assigning waves and `waves=1` serving as
  parity reference. Open a round to prepare and dispatch, then close that
  round to sample, run code seats and step exactly its slots. One in-flight
  round per wave. Etude's same-tick coalescer joins requests, so dispatch the
  second request after the first has flushed.
- Backfill only unlocked slots. If a forward failure drops a match with a
  slot in the other wave, keep that slot unloaded until its round closes.
  Skip a slot if its state is no longer the state the round opened with.
- Charge `(open host seconds + max forward seconds + close host seconds) /
  players` to that round's games. Other-wave work, backfill awaits and delivery
  yields cost no game time. On close, cancel and await open rounds, drain
  replays, then close the vector.
- Keep `local_forward` synchronous within its awaitable adapter. If needed
  for single-process overlap benchmarks, scope a threaded forward separately.
  Pin `experiments/eval_precision_profile.py` to one wave.
- Focused vector tests must prove the second wave steps while the first
  forward is suspended, match float32 traces/digests/scores between wave
  settings, and keep unrelated matches and slots isolated on forward failure.
  Retain replay verification for every game. Keep all existing error,
  truncation and early-close behavior.

## Final pass — report and ship review

Write the MTG-514 panel in `experiments/reports/eval_throughput.md` with the
measured defaults, replay counts and the decision on two waves. Update
`docs/evaluation.md`, `.lf/qa/evaluation.md` and Infrastructure Wave memory
with the measured workflow. Mark any deferred host arm with its reason.

Exploratory calibration only. BF16 strength and broad engine or SDK changes
stay outside this Task. Splitting Etude's coalescing row ceiling from its
per-worker match concurrency would take an Etude PR and release. Consider
that only if this panel shows the current controls cannot reach the needed
throughput.
