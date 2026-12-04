---
extends: implement
---
## Training and evaluation performance

Read `experiments/AGENTS.md` and the applicable guides under `manabot/` before planning.

**One profile-backed slice per session.** Implement only improvements backed by
the profile in `scratch/plan.md`. Preserve observation capacities and loss
denominators. Changes to precision, policy lag or batch composition need
separate learning evidence.

**Preserve architecture boundaries.** Library code receives a framework backend
and never imports `manabot.backends.*` outside composition roots; `Prepared`
remains the sole policy input across backends; keep `manabot` free of
`managym.academy` imports and keep evaluation children Torch-free.

**Measure on the same machine with matched workloads.** Re-run the exact
declared benchmark (`scripts/bench_training_update.py` or the plan's matched
workload, writing to ignored `.runs/` paths) with identical recipe, seed,
device and capacities, checking behavior digests and per-phase timings
(separating single-seed latency from packed throughput). Require matching
digests for deterministic runs. If determinism is uncertain, repeat the
baseline. For a batch-shape change, compare outputs on the same rows in
float32 and measure how much regrouping baseline rows shifts them at training
precision. Fix correctness failures. Revert changes that miss the target
metric and record negative results in `scratch/plan.md`.
