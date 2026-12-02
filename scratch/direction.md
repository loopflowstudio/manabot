# Direction for MTG-575

- Jack Heart, 2026-12-01, in the Task conversation: "you can rent an l4 on vast/runpod/whatever to run the experimentas as necessar"
  Renting an L4 from any provider for this Task's CUDA measurements is approved. Launch under `--max-usd`
  within the USD25 exploratory cap and terminate the rental when the measurement is done.
- Jack Heart, 2026-12-01, in the Task conversation: "ythough you can also start with mlx or mps on my m4 locally if you think thats good enough"
  Local MLX or MPS on the M4 is an acceptable first measurement; the L4 rental stays available when a CUDA number is needed.
- Jack Heart, 2026-12-01, in the Task conversation: "um yo lets not do this on the mac"
  This replaces the local MLX/MPS option above: run no timing or training measurements on the Mac.
  Measure on the rented L4 (CUDA). Stop any local benchmark attempts in flight.
- Jack Heart, 2026-12-01, in the Task conversation, on the rejected actor-rows change: "so we decided actor only isnt good enoigh? how sure are we that this divergence is actually a problem"
  The rejection is not settled. One max-delta number (0.34 nats) and a hash do not show the target change matters,
  and diverged training is no evidence when two uncached baselines also diverge. Characterize it on the fixed
  rollout before deciding: (a) float32 teacher, dense versus actor rows; (b) bf16 dense rows re-chunked or
  re-ordered without dropping any, to size ordinary batch-shape noise; (c) per-row KL(dense || actor), mean and
  median absolute log-probability delta, argmax agreement, and whether the largest deltas sit on low-probability
  actions. If float32 agrees to tolerance and the bf16 shift is the size of (b), the change is float noise and
  the actor-rows path is reinstated. A float32 mismatch is a bug to find.
- Jack Heart, 2026-12-01, in the Task conversation: "yeahbi think we need to judge it by player strength"
  The actor-rows teacher path is judged by playing strength, not by bit-equivalent targets or matching
  training digests. Reinstate it as the candidate. Compare candidate and dense-teacher training on the
  kickstart recipe with paired seeds, then held-out paired-deal head-to-head at equal updates and at equal
  wall time, on rented GPU under --max-usd within the USD25 cap; ask before exceeding it. The fixed-rollout
  float32 / noise-floor characterization stays as a cheap bug check, not as the gate. Adoption is decided at
  review from the strength result and the time saved.
- Jack Heart, 2026-12-01, in the Task conversation, on the strength test: "both h2h and against heuritic"
  Evaluate both ways: candidate versus dense-teacher head-to-head, and each arm against the heuristic
  opponent, on the same held-out paired deals, at equal updates and at equal wall time.
- Jack Heart, 2026-12-01, in the Task conversation, on reading at equal updates and at equal wall time: "i think tis is worth looking at, though exactly how we might value each is tbd"
  Report both readings side by side. Do not fix in advance how they are weighed or declare a pass/fail rule
  between them; that is decided at review from the data.

## Ship review, 2026-12-02 (Jack Heart's answers on scratch/ship-review.html)

- "Your host-memory note was removed from AGENTS.md: Fix here" — restored with the approved wording (one eighth of RAM headroom). Keep it in this PR; no later step may shorten or remove it.
- "Cache frozen teacher targets across epochs: Fix here" — the epoch target cache is now part of this PR.
- "Reuse the student's prepared inputs for the teacher: Drop"
- "Identical CUDA learners diverge at the second optimizer step: Drop"
- "One held-out game ended 'environment or observation truncated': Drop"
- "scratch/ is tracked in the PR: Drop"
- Question 1 (automatic versus opt-in flag) was not answered; actor-row forwarding stays automatic as built.
- Jack Heart, 2026-12-02: "with those changes this isnapproved to ship" — approved to ship once the restored AGENTS.md note and the epoch target cache are in.
- Jack Heart, 2026-12-02: "dont worry about tunning another experimebt w the cache on" — no L4 timing or other experiment for the cache; the exact-target fixtures on Torch and MLX are its check.
