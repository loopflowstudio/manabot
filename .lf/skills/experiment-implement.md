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

**Measure on the same machine.** Re-run the planned benchmark with matched
recipe, seed, device and capacities. Save phase timings in ignored `.runs/`
paths and distinguish single-seed latency from packed throughput. Require
matching behavior digests for deterministic runs. Repeat an uncertain baseline.

For batch-shape changes, compare the same rows in float32 and measure baseline
drift when regrouping them at training precision. If rounding explains a parity
failure, test the replacement check on the clean capture and inject a plausible
bug in the quantity it measures. The clean capture must pass and the bug must fail.
Fix correctness failures. Revert changes that miss the target metric and record
negative results in `scratch/plan.md`.
