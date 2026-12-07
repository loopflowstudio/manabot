# Where search helps the u1868 policy

We expect fixed worlds per offer to improve search on wide combat and sequencing
decisions, and a higher beta to preserve more of u1868's stronger prior. We will
compare rollout allocation, beta, depth and tree search against sampled u1868 on
matched open-deck TLA and FDN deals, then check the leading settings and the
incumbent against native-v4 on fresh deals. Greedy u1868 isolates the effect of
sharpening the policy. First-divergence buckets describe where trajectories split,
and matched selective gates test whether those decision groups earn their cost.
The total Etude spend cap is USD 20.

## Run notes

- The beta screen reserves six slots per population. RunPod reported no L40S
  capacity on December 7, 2026. Etude quoted USD 6.05 for a six-slot Blackwell
  pack with two hours and startup allowance. The six shards each reserve up to
  USD 1.05 on Blackwell, for up to USD 12.60 across both populations. Later
  waves are budgeted from settled launcher spend under the USD 20 cap.
