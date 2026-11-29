# Questions and assumptions (MTG-523)

Kickoff ran headless; these were decided without anyone to ask.

- "local evaluation" in the brief is read as the library runner and
  `experiments/eval_throughput.py`. `manabot.eval.local` (CPU, deadline-bounded,
  compute envelope `policy-cpu-one-thread-one-pass`) is left alone. If
  `--workers` was meant for that CLI, it is a follow-up that needs a new
  compute envelope name.
- The L4 `w160l8` recipe row has no K-worker measurement. A rental under USD 3
  would fill it; the brief says "Do not run extra paid cloud rentals unless
  needed", so the row is labelled unmeasured.
- Mini (M1) and L4 `w384l8` rows reuse the brief's numbers, which came from
  plain independent processes before `--workers` existed. No summaries for them
  were found on this machine. The Mini commands use 64 deals within the
  brief's 32–64-deal range. Its per-model deal counts and RSS aggregation
  were unavailable.
- CUDA worker default `min(4, cpus // 3, VRAM // 3 GiB)` (VRAM from `nvidia-smi`, not a parent CUDA context): the 3 GiB per
  worker budget is a guess above the measured 1.89 GB RSS; VRAM per worker was
  not in the brief.
- MPS default K=1 rests on exp-07 ("MPS … doesn't multiplex processes"), not on
  a K sweep.
- Idea not planned: a pull queue instead of locality shards, if tail
  imbalance shows up in the M4 Max end-to-end numbers.
- Concept review (2026-11-29) questions answered headless with its
  recommended options 1a–6a; see the plan's "Choices made for review".
- Model residency is a hard cache bound. Each unsettled deal reserves its
  checkpoint and precision keys. Bind forwards after vector host admission
  so setup failures skip weight loading and load time stays outside gameplay.
- Worker sizing applies a lower cgroup CPU quota even when affinity is
  present. CUDA sizing queries the first entry in `CUDA_VISIBLE_DEVICES`, or
  GPU 0 when unset. Explicit worker counts cap the pool at the number of valid
  deals to avoid starting empty children.
- Post-build concept review (2026-11-29 10:40) questions answered headless
  with its recommended options 1a–5a; see the plan's Pass 4.
- Post-Pass 4 concept review (2026-11-29 10:56): answered headless with 1a
  (advance; three nits left for compress/cleanup, listed in the plan).
- A smaller vector keeps the verified host entries already in its cache.
  Its next cold read can replace the oldest entry. Model residency still
  uses the configured policy capacity.

- Pass 5 uses scoped Rust threads over balanced slot ranges. In one local
  128-stream packed benchmark, 1, 2 and 4 threads produced the same digest
  at 27.0k, 44.3k and 67.6k steps/s. The command times buffered engine calls
  and slot refills without policy inference.

- Pass 6 keeps the 0.2.7 one-seat exact-quota arrays and learner row IDs
  time-major. Its compatibility view maps those IDs into the canonical
  trajectory order. The packed view from `as_trajectories()` uses identity
  observation indexes like the other packed batches.

- Passes 5–6 concept review (2026-11-29): answered headless with 1a, 2a,
  3a; the persistent thread pool goes to MTG-526. Question 4 (other `jace`
  requirements) is unanswered; Pass 7 keeps `concatenate` and batch pickling.

- Pass 7 records the old dataclass fields as deprecated in the API snapshot.
  They remain plain fields so standard dataclass operations stay silent.
  The `RecordedObservations` constructor warns on direct use and recognizes
  reconstruction by `dataclasses.replace` on CPython 3.12 and 3.13.

- Post-Pass 7 concept review (2026-11-29): answered headless with 1a
  (advance). Its question 2 (other `jace` or 0.2.7 consumer requirements)
  is unanswered.

- Compression kept the benchmark command at `scripts/bench_sharded_collection.py`
  because the published allocator measurements cite that path.

- Ship review added the persistent vector pool to MTG-526 and the
  arbitrary-matchup fast local path to MTG-452. MTG-527 already covers the
  Etude adapter. No additional Task was filed or started.
