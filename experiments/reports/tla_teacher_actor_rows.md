# Actor-only teacher forwarding on TLA trophy decks

Can forwarding the frozen teacher only on rows selected for the actor save
training time while preserving the playing strength of the w384l8 kickstart
recipe? On two paired training seeds at u40, the prediction is at least 20%
lower elapsed training time, a held-out head-to-head score of at least 0.48 at
equal updates, and a score above 0.50 at equal wall time. A result under 20%
time saved, under 0.48 at equal updates, or at most 0.50 at equal wall time
refutes the corresponding prediction. The cost cap is USD25
including the diagnostic rentals. Held-out strength scoring is pending.

## Fixed-rollout characterization

The pinned dense and candidate teacher forwards read a shared CUDA rollout
from the w384l8, one-epoch, actor-filter benchmark at seed 40902. The probe
sampled eight mixed chunks across 58,052 decisions, with 1,988 dense rows
and 449 selected actor rows. The noise-floor arm forwarded every dense
row in four smaller calls per chunk, then compared the same selected rows.
Statistics below are in nats except argmax agreement.

| Compared with dense at the same precision | Mean / median absolute log delta | Max log delta | Mean / p95 per-row KL | Argmax agreement |
| --- | ---: | ---: | ---: | ---: |
| Float32 actor rows | 1.31e-6 / 4.77e-7 | 2.29e-5 | -9.18e-10 / 6.74e-8 | 449/449 |
| BF16 actor rows | 0.01900 / 0.00120 | 0.34365 | 4.64e-5 / 1.09e-4 | 445/449 |
| BF16 dense re-chunked | 0.02025 / 0.00138 | 0.49999 | 4.59e-5 / 1.76e-4 | 448/449 |

Float32 passed `rtol=1e-5, atol=2e-6` on legal log probabilities.
The slightly negative float32 KL mean comes from using the rounded
float32 log probabilities. The largest BF16 actor-row change was on an
action with dense probability 1.22e-16. The largest twelve log deltas
occurred on actions with dense probability at most 1.40e-4. The actor
comparison and the re-chunking control produced similar KL magnitudes.
Four BF16 argmaxes still changed with actor selection. This check
measures target perturbations on one rollout. Playing strength is unmeasured.

Reproduce with `.runs/mtg-575/epochs/characterize_actor.py`,
`actor_benchmark.py` (the original one-epoch adapter), and
`actor_damped_policy.py` (the candidate module). Run from the pinned CUDA
base with the shared environment and input files. The receipt
`actor-characterization.json` holds the per-row KLs and the probabilities
for the largest deltas. The CUDA module under test matches `ebd2155cc`.
