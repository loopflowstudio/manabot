I used the hosted tau-x2 raw u1000 for the brief's “width-64 tla_trophies checkpoint.” Its bytes match MTG-677's parity and timing receipts. I chose the current vector benchmark, the four-worker L4 incumbent and a single capped rental after both arms exist so the two checkpoint comparisons can share one host. The training measurements describe the two producing runs independently.

The published MTG-677 branch lacked its two measured inference commits, so the comparison base includes their source changes locally and takes MTG-681's scoped admission changes. The two timed arms use the same comparison build with explicit profiles so their clocks and backend implementation match. The pinned pre-change revision remains available to verify the padded reference's traces.

I used a two-update Gray Ogre recipe with a width-64 WDL critic, EMA and one-row Torch CPU chunks for a deterministic local state check. The frozen L4 command keeps the full TLA roster and CUDA recipe.

I extended the same Gray Ogre recipe and seed to 24 iterations, with full game recording and a copy of each ordinary Etude save before rolling retention removed it. Both arms used the same locked environment and an isolated Etude home because the shared launcher database requires a newer Etude.

I kept the padded layout for caller-supplied logits functions. Those functions receive prepared rows and carry no execution profile.

I rebuilt the PR branch on MTG-677’s published head. It carries the measured search implementation and the checkpoint-admission prerequisite from MTG-681. The original comparison commits and catalog remain available in the local `archive/mtg-693-comparison` branch for reproducing the recorded results.

I chose the RunPod RTX 4090 as the first fallback because its configured template preserves the L4 request's CPU and RAM minimums and cost less than the quoted L40S. Both timing arms must use the same rental.

For the MTG-677 sync, I kept the benchmark's serialized shape switches and resolved them to the shared inference profile when opening each arm. The benchmark still reports the rollout's forward time from the same profiler that supplies its Flame phases.

I used Etude's job relay on the existing L4 after its mapped SSH port refused connections. The staged archive binds the synced evaluator and the pinned incumbent by commit, and both timed profiles use the synced checkout.

I chose `padded` and `device_default` for the two layouts previously named for callers. New receipts use the layout names. The parser accepts the original labels so the frozen benchmark commands still run.

I kept Scene checkpoints on the parent’s Torch inference path while syncing. Mixed evaluation batches v11 and Scene decisions by policy. Torch collection shares the profiled model dispatch for both families.

I split the layout work at the fixed-weight boundary so the live policy and
learner migration can be verified as one training trajectory. Precision
capture keeps an explicit padded layout because it joins separately prepared
rows when replaying a different grid size.

For the `13cf89d42` sync I kept this task's plan and reading order. The
search task's working notes remain in its own revision. Search benchmark
arms use the shared layout and record the session's resolved identity.

Self-play shapes come from `self_play_shapes(device)`, not
`InferenceLayout.fastest`: training batches keep bucketed shapes on every
device (every recipe chose them, and the CPU reference trajectory used them),
while single-row CPU evaluation measured faster unbucketed. MLX training gets
bucketed shapes without live tokens pending captured-row parity. Frozen
experiments that had chosen other shapes (`tla_frontier` unbucketed,
`mana_taps` without live tokens, CPU smokes of `opponent_memory` and
`seat_comparison` unbucketed) now train with the derived shapes; reproduce
their old behavior from their commits. `BaselineConfig.padded_shapes` is gone
with them.

For the MTG-677 sync at `ade0ca784c`, keep the shared-inference plan and
reading order here. Search notes have dedicated `scratch/search-sweep-*`
paths, and the Crimson Vow notes remain at the incoming revision. The CPU
parity test uses MTG-677's prior and seed through the shared evaluator to
keep its distinct argmax and sampled action across platforms.

Pass 5 (`ab087a7ae`): the table keys bucketing by expected rows per forward,
but evaluators (`load_evaluator`, Academy's runner identity) still bind the
one-row entry, so batched CPU, MPS and MLX vector evaluation stays unbucketed
as before. No recorded measurement favors bucketed rows there; switching them
needs a matched local timing. A prepare call without a layout uses the
model device's one-row entry, which on CUDA now means bucketed live tokens
(fast by default) where an unflagged model used to pad. A v11 layout passed
to a Scene policy is ignored; Scene rows have one layout.

Pass 6: the bf16 full-gradient cosine gate stays as it was, although it
fails on low-signal minibatches for every layout (w160 minibatch 44:
reference norm 0.022, 24× below median, cosine 0.21–0.55). The default
eight minibatches pass. A replacement would gate error norm against the
capture's median gradient norm, but that changes the gradient gate, which
pass 6 did not set out to do. It needs its own decision.
