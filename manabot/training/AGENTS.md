# Training agent guide

- **Promote proven wins to defaults** at the deepest config layer (`ModelConfig`, `DampedPolicyLearning`, standing recipes); reproduce old recipes from their commit rather than keeping stale defaults on `main`.
- For Scene training, keep encoded printing vectors on the fixed inference owner and close the collection scope before stepping the optimizer (fused Adam updates weights without advancing PyTorch version counters).
- If a direct launch on the shared Etude server lacks provider keys, check capacity with the provider's Doppler environment, submit via `etude queue` on the same server, and confirm placement in `etude status`.
- Match a launched job's experiment label to its recipe/stage tracking label (including subprocesses) or Etude rejects with `experiment_differs_from_launch`.
- Etude preserves checkpoint suffixes; wait for registered checkpoints through the SDK rather than assuming `.pt`.
- Supply every declared clock on each Etude row, table, and checkpoint — a missing checkpoint clock silently skips recording, so verify the recorded checkpoint rather than file existence.
- `etude continue` queues children in the parent's rental pool, so any backend/device override must be runnable there.
