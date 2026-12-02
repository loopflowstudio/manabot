# MTG-575 · Kickstarting teacher forward

## Current experiment

Jack Heart reopened actor-only forwarding on 2026-12-01 with the direction
“yeahbi think we need to judge it by player strength”. The candidate returns
in `ebd2155cc` with separate teacher admission, the existing loss weights
and denominators, and focused Torch and MLX functional coverage. It forwards
only the selected rows when the teacher supplies policy targets and the critic
still trains on every row. The full candidate diff is against the dense
control `0602bc78d5c2d8c4449e337df2babd80e7bb61cd`. Five teacher fixtures
passed and the public API snapshot matched. The experiment uses playing
strength and time saved for review.

The L4 float32 probe passed tolerance and the BF16 mean KL was close to
the dense re-chunking control. Four of 449 BF16 argmaxes changed. The
[experiment report](../experiments/reports/tla_teacher_actor_rows.md)
records the diagnostics and the pre-score prediction.

Strength experiment and both endpoint schedules frozen in `3d54aac70`. The paired one-update L4 preflight published raw checkpoints and replayed all 12 training-deal games.

The frozen L4 cohort reached u40 on both paired seeds. Etude scored all 320
four-leg matches on the sealed checkpoint times after the metric reader fix
in `8cf9a690a`. The [report](../experiments/reports/tla_teacher_actor_rows.md)
gives both endpoint readings, residual time gaps and the excluded deal.
Review weighs equal updates and equal time.

### Performance review of the strength trial

The four sealed runs identify writer host `b791b9481025`. The host receipt
records an EPYC 9554 with a 15.3-core quota, one L4 and the shared native
build. Within each paired seed, the raw u0 tensor bytes match. The u40 tensor
bytes differ. The tensor layout, model and training settings, observation
capacities, world binding, vocabulary, columns and readings match between
arms at both endpoints. Re-reading the 44 checkpoint files, sealed clocks
and held-out scores reproduced `cohort-results.json` byte for byte.

The table uses medians over the same post-warmup ordinals (u2–u40).
Runs executed serially in the order shown, reversing arm order on seed
40902. Wall time is the difference between consecutive end-of-step clocks.
Teacher forward is included in learner time.

| Run | Wall s (range) | Collection s | Native step / encode s | Inference + selection s | Learner / teacher s | Decisions / games per update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense 40901 | 151.17 (131–184) | 21.50 | 1.99 / 0.43 | 15.07 | 129.71 / 76.98 | 47,428 / 265 |
| Actor 40901 | 99.58 (82–221) | 23.41 | 2.09 / 0.47 | 16.08 | 74.39 / 20.14 | 49,120 / 267 |
| Actor 40902 | 92.03 (78–118) | 20.90 | 1.98 / 0.43 | 14.56 | 69.75 / 19.00 | 46,577 / 268 |
| Dense 40902 | 147.87 (118–199) | 22.07 | 1.98 / 0.43 | 15.76 | 127.37 / 75.32 | 46,913 / 266 |

All four runs recorded zero skipped or rejected optimizer steps. The cohort
omits collection inference call counts and rows per call. The earlier u2
adapter receipts below supply those measurements for a different run.
Actor 40901 includes a 124.64 s native-stepping outlier. Time to u40
includes it. The result measures time to train on each arm's own games.

All 320 replay receipts passed, including the truncated leg. They account
for 163,887 decisions with zero missing decisions or mismatches. The 320
`performance.json` files attribute 125.50 of 132.73 summed cell seconds
(94.6%) to replay and 0.94 s to output retention. These files cover cell
finalization. The successful held-out scoring job took 635 s, about 3.0%
of the four timed training runs plus that scoring job. It ran after training.

At u40, both head-to-head deal intervals include 50%, and the heuristic
comparison favors a different arm on each seed. At matched time, both
head-to-head intervals exceed 50% and both heuristic comparisons favor
actor rows. The dense checkpoints were 3.88 min later and 4.11 min earlier,
respectively. The [report](../experiments/reports/tla_teacher_actor_rows.md)
gives each score and interval. Adoption goes to human review on this
single-epoch w384l8 workload. The two-epoch cache remains unqualified,
and the pinned teacher and student require separate preparation. Other
model sizes and full-size MLX performance remain unmeasured. The evaluation
and learner fixtures passed (19 tests), with two CUDA-only checks deferred
to CI. The public API snapshot matched.

## Frozen-target cache comparison

The candidate uses the first row in each stable execution chunk to look up
detached teacher log-policy and optional value targets on later epochs of the
same update. The first epoch runs the dense, separately admitted frozen
teacher and the existing legality and numerical checks. The cache stores no
prepared rows or teacher activations. It holds one float32 row of masked
action log-probabilities when policy distillation is active, plus a scalar
or three-outcome target when value distillation is active. The
one-epoch and inactive-teacher paths allocate no cache.

The two-epoch workload uses the retained adapter with the profiled e2 run's
actor-and-critic filter, two Torch threads and six producers. Both arms use
the prior CUDA pin `9187912abdf70ab362b119a8ee2c5ef0067d0d84`, whose
`damped_policy.py` matched the original dense control byte for byte. The only
candidate change to that source tree is `epochs/cache.patch`, SHA-256
`f1abef391c136daa816b50ae52b9e9298461f29de9d432920eea4f5418bdd4ae`.
The ABBA attempts use one dedicated RunPod L4, seed 40902, the pinned inputs
and capacities below, and two updates per fresh run. Update 1 warms the path.

The rental is `exp73-layout-gpu-c7aebfeefba0` (`--hours 2 --max-usd 4`).
The host receipt records GPU UUID `GPU-2d251d47-948e-5f2d-8934-70c358d46191`,
driver 595.112.07, writer `bf676c022eae`, AMD EPYC 7542, CPython 3.13.7 and
Torch 2.15.0+cu132. Linux reported 128 allowed CPUs and a cgroup quota of
1,360,000 µs per 100,000 µs period. The shared native extension SHA-256 is
`cc982cc16d5af02100be6deb259955ee68c9e4be9d2fdf4a04ce0eea4dd9b893`.
The settings SHA-256 was
`8561e6f67d948200c815689743aef3a5112632052b1e1c61ea35af56ff027fa1`
for all four attempts. The lock and input file hashes match the previous comparison.
Host records, raw logs, summaries and the adapted runner are under
`.runs/mtg-575/epochs/`.
Etude recorded the rental deleted at 20:27 UTC with an estimated cost of
$0.49. RunPod confirmed deletion with HTTP 404.

To reproduce the cache comparison, use `epochs/l4-setup.sh` with the
retained base pack and input files, then run `epochs/l4-run.sh` in
`base-1 candidate-1 candidate-2 base-2` order on that host. The reader saves
the sealed timings and the behavior and parameter digests. The original
fixed-rollout target probe, now at `epochs/verify_targets-original.py`,
runs from the candidate source with the same inputs and shared environment.
It compares both learners on one rollout and records the legal teacher
targets used in each epoch.

| Sealed u2 metric | Base 1 | Cache 1 | Cache 2 | Base 2 |
| --- | ---: | ---: | ---: | ---: |
| Collection + learner | 200.75 s | 177.87 s | 178.39 s | 200.83 s |
| Collection | 33.31 s | 36.26 s | 44.09 s | 32.69 s |
| Learner | 167.43 s | 141.61 s | 134.30 s | 168.14 s |
| Teacher forward | 70.03 s | 37.60 s | 35.69 s | 69.79 s |
| Teacher rows / calls | 27,802 / 436 | 14,596 / 229 | 14,207 / 222 | 28,520 / 446 |
| Actor and critic exposures per head | 27,802 | 29,192 | 28,414 | 28,520 |
| Optimizer steps | 436 | 458 | 444 | 446 |
| Collection rows / calls | 55,601 / 550 | 58,379 / 609 | 56,828 / 828 | 57,039 / 550 |
| Games / idle stream steps | 258 / 85,199 | 258 / 97,525 | 257 / 155,140 | 257 / 83,761 |
| Peak CUDA allocated / reserved | 3.167 / 3.566 GiB | 3.353 / 3.570 GiB | 3.215 / 3.570 GiB | 3.349 / 3.566 GiB |
| End-of-update process RSS | 3.213 GiB | 3.253 GiB | 3.217 GiB | 3.227 GiB |

Both warmup controls forwarded 29,026 rows in 454 calls. Both warmup
cache attempts forwarded 14,513 rows in 227 calls. All four collected
58,052 warmup decisions in 1,026 calls. The cache arms again forwarded
exactly one epoch of the teacher in u2. Every u2 receipt had a different
cumulative sampled-choice digest, game-outcome digest, raw weights, EMA and
Adam state. The control repeat alone differed by 1,438 u2 decisions and ten
optimizer steps. Its maximum absolute saved differences were 0.02547 in the
raw weights and 0.00003210 in the EMA. The ordinary runs failed the matched
behavior gate. Their timing difference cannot establish an equivalent-work speedup.

The untimed fixed-rollout probe used 58,052 collected decisions and 14,513
retained rows. Both learners took 454 optimizer steps. The legal teacher
log-probabilities matched exactly on all 227 chunks in both epochs
(SHA-256 `a54990c1dc34e6df65a5d9a9bcbd5ca36d9c5371ec9a8c79f75cdc7fa0965524`).
Caching cut teacher calls from 454 to 227 and rows from 29,026 to 14,513.
Raw student parameters and both Adam moments still differed. The fixed
rollout had one learner per arm, so its optimizer-state difference has no
same-rollout repeat control. The ordinary uncached repeat shows that this
CUDA setup can diverge before a cache is introduced.

The cache, its docs and its tests were removed after the behavior gate
failed. The runnable delta with tests is retained as
`.runs/mtg-575/epochs/cache-with-tests.patch`. The stable teacher targets
isolate the saved-state discrepancy downstream of the targets. A repeatable
CUDA learner comparison is needed before this cache can be qualified.

The small functional teacher fixtures passed on Torch CPU and MLX CPU,
including exact student weights and Adam state against two uncached passes
with fixed rollout targets and a first-epoch teacher numerical incident. The
public API snapshot matched. Full-size MLX verification remains deferred.

### Review of the cache timings

The four sealed receipts agree on the host, build and settings. Their u2
collection clocks show how much the workload varied within this one model size.

| u2 collection metric | Base 1 | Cache 1 | Cache 2 | Base 2 |
| --- | ---: | ---: | ---: | ---: |
| Native stepping (s) | 3.30 | 3.92 | 3.54 | 3.38 |
| Observation encoding (s) | 0.68 | 0.72 | 0.71 | 0.67 |
| Inference and action selection (s) | 20.62 | 23.60 | 30.99 | 20.68 |
| Mean collection rows per inference call | 101.1 | 95.9 | 68.6 | 103.7 |

The learner-only adapter ran no evaluation and emitted no `performance.json`.
The uncached arms already differed in reported u1 loss (0.63375 and 0.55996)
at identical decision, exposure and step counts. Only cumulative u2 action
and outcome digests were retained, so the first differing choice is unknown.

### Uncached fixed-rollout repeat

On a fresh shared rollout of 58,052 decisions with 14,513 retained rows,
the two uncached learners restored matching student, Adam and host and
device RNG state. Step 1 matched exactly. The first difference was step 2.
The legal teacher targets, student policy and value logits, loss, pre-clip
norm, and updated student weights matched. The pre-clip gradient bytes
and both Adam moments differed. The reference completed 454 steps with
zero skips. The repeat stopped after accepting step 2. This localizes
the first difference to the backward calculation before Adam and leaves
the responsible kernel unidentified. The cache candidate and end-to-end
timing were deferred.

Run `.runs/mtg-575/epochs/repeat-run.sh` on the pinned CUDA setup to
invoke the extended `verify_targets.py`. The retained
`epoch-repeat.json`, `repeat-host.txt` and `repeat-probe.log` contain the
step hashes, environment and run output. Both December 1 probes used
RunPod lease `exp73-layout-gpu-5b53aa5ed52a` (`--hours 2 --max-usd 4`),
GPU UUID `GPU-2566d6e4-b9fc-268b-47e3-076af3699eeb`, Torch 2.15.0+cu132,
and the same native extension with SHA-256
`8b97112f188550f0aa9b346a3c7491845162bf4d8187edac6458fcc06ec3207b`.
The probes synchronize for hashing and produce no timing claims. Etude
recorded the L4 deleted at 20:52 UTC for about USD0.25. RunPod confirmed
deletion with HTTP 404.

## Earlier actor-only performance review

The first performance review retained the dense teacher forward. On the
same L4, the two sealed u2 receipts
give 5.22 / 4.81 s in native stepping and 1.18 / 1.23 s in observation
encoding (baseline / candidate). Collection inference and action selection
took 26.56 / 27.36 s at 77.9 / 82.5 rows per call. Each arm completed 259
games. The different decision counts and saved-state digests below prevent
crediting the 248.24 / 151.96 s update times as an equivalent-work speedup.
The fixed-rollout probe reproduces different targets before a student update.
The adapter ran no evaluation and produced no `performance.json`.
The current strength trial pairs training seeds and held-out deals to
measure whether those target changes affect play at equal updates and
equal time.

**Frozen targets across epochs.** At u2–u6 the existing
`w384l8-ks-e2@40902` rows show 65.72–89.49 s/update in teacher forward
(median 75.45 s, within a median 151.47 s learner). The loop visits the
same execution chunks in the same order each epoch. That profile motivated
the cache above. Prepared sharing needs a separate pair with matching saved
input contracts. The prior MLX candidate has only a warmup.

On 2026-12-01, both listed Colab L4s were occupied by
`l4_depth_stabilizers`. Etude rented a dedicated RunPod L4
(`exp73-layout-gpu-72c8b1ac55b9`) for the comparison with
`--hours 2 --max-usd 4`. The first access job was cancelled during setup.
A shell job installed OpenSSH with the RunPod account's keys, then the
matched workload ran on the pod through the retained Etude adapter.

Jack Heart: "um yo lets not do this on the mac". Earlier work left one sealed
MLX baseline and one candidate warmup. The local teacher probe reached
102.8 GiB in `JetsamEvent-2026-12-01-104315.ips` before the machine reset at
10:47 PST. No benchmark, probe, or full training update ran on the Mac during
this step.

## Retained CUDA attribution

Etude recordings for `rp_value_lambda/vl080-{a,ac}@40902` are in
`r2://manabot/jobs/rp_value_lambda/`. Local copies of the run declarations,
Update time rows and launcher logs are under `.runs/mtg-575/historical/`.
The launcher identifies `rp-pro6000-s4-2512d6ce21c6` (RTX PRO 6000 Blackwell
Server Edition), four concurrent runs, and dirty source based on
`9b310c196f4da7208012c6bc6f5f8acb209b2b10`. The cancelled attempts lack a
`TrainingRun.host` CPU receipt and `g4_vl_runtime.json`. Read sealed u2–u6
rows, the shared post-warmup ordinals, and difference cumulative coordinates
against the preceding row.

| Median per update | Actor filter `vl080-a` | Actor and critic filter `vl080-ac` |
| --- | ---: | ---: |
| Collection + learner | 239.19 s | 97.82 s |
| Collection | 35.15 s | 27.74 s |
| Native step / encoding | 3.29 / 0.64 s | 2.66 / 0.56 s |
| Observation retention / preparation | 0.16 / 3.46 s | 0.15 / 3.15 s |
| Policy inference and action selection | 24.66 s | 19.43 s |
| Rollout recording / assembly | 0.38 / 0.08 s | 0.32 / 0.08 s |
| Learner | 205.62 s | 69.91 s |
| Minibatch forward and loss | 176.46 s | 47.22 s |
| Teacher forward, nested in forward and loss | 161.85 s | 37.06 s |
| Backward and clipping / optimizer step | 26.18 / 1.13 s | 19.59 / 1.01 s |
| Actor / critic exposures | 14,988 / 59,952 | 14,043 / 14,043 |
| Environment decisions / games | 59,952 / 257 | 56,170 / 258 |
| Idle stream steps | 187,041 | 137,383 |

The actor-filter arm spent 231.06–248.73 s/update. At u2 its teacher timer
accounted for 155.31 of 235.79 s (65.9%), with 14.38 s in forward and loss
outside that timer. The other actor-filter arms' median teacher clocks were
152.77–157.21 s. The nested clock includes teacher preparation and does not
isolate CUDA kernels. The frozen teacher has eight 20-wide heads and the
student has six 64-wide heads. Attention dispatch for the teacher remains a
possible contributor. The retained comparison changes learning scope and
observes concurrent jobs on the same host, so it supports attribution only.

The rows lack collection forward call counts and rows per call. Idle stream
steps count complete-game tail waits and cannot establish a serving limit.
End-to-end evaluation is outside this learner-only workload. The comparison
below targets one seed's update latency. The retained four-job attribution
has no matched solo arm from which to infer a packing gain.

Earlier MLX receipts remain in `.runs/mtg-575/base-1.json` and
`.runs/mtg-575/candidate-1.log`. On warmup u1, both arms collected 57,001
decisions in 860 sample calls (66.3 rows/call). Both called the teacher 223
times, forwarding 57,001 baseline rows and 14,251 candidate rows. The base
u2 took 182.37 s (41.39 s collection, 140.99 s learner), with 56,114
decisions, 578 sample calls (97.1 rows/call), 220 teacher calls and 91,854 idle
stream steps. The baseline receipt includes raw, EMA, Adam and sampled game
digests. The candidate lacks a post-warmup row and matching saved state. MLX
also evaluates lazy arrays outside the teacher timer. This gives a direct
work count for the warmup and leaves the speed and behavior comparison open.

## RunPod L4 comparison

Both source trees resolved the same GPU UUID
`GPU-78890b90-04f2-9d1d-9dc7-f262fe61161c`, driver 595.112.07, writer
hostname `9a9773ff0cf6`, AMD EPYC 7702 with affinity CPUs 0–127, and
cgroup v1 CPU quota 1,360,000 µs per 100,000 µs period. CPython 3.13.7
and Torch 2.15.0+cu132 came from the same locked environment. The native
extension was built once with Rust 1.98.1 and SHA-256
`141eb6a6bec19d679376f2051fa8742ed5183f5a7d09a744125c54b2a2816085`.
The `uv.lock` SHA-256 was
`dfd264b3e4bb9e79daec8fd5fcba7d37a41b4b805b380040d6958446b4794516`.
All three attempts recorded the same resolved settings SHA-256,
`9758f81d33ba02bc9f4ec3ea2fc43e697b2571c4bfa91fc5abd8ee811a96685a`.
Those settings resolved 7,859 training decks. The receipts and host
records are in `.runs/mtg-575/l4-receipts/`.

| Sealed u2 metric | Base 1 | Candidate 1 |
| --- | ---: | ---: |
| Collection + learner | 248.24 s | 151.96 s |
| Collection | 41.93 s | 41.44 s |
| Learner | 206.31 s | 110.53 s |
| Teacher forward | 139.94 s | 37.81 s |
| Teacher rows / calls | 56,017 / 219 | 15,277 / 239 |
| Mean teacher rows per call | 255.8 | 63.9 |
| Collection rows / calls | 56,017 / 719 | 61,108 / 741 |
| Actor / critic exposures | 14,005 / 56,017 | 15,277 / 61,108 |
| Games / idle stream steps | 259 / 128,047 | 259 / 128,588 |
| Learner RSS / peak VRAM | 3.24 / 6.00 GiB | 3.28 / 6.00 GiB |

The first candidate forwarded 14,513 of the 58,052 warmup rows and
spent 36.04 s in teacher forward versus 144.37 s for the baseline.
Collection calls and row counts agreed in the warmup. The u2 sampled-choice,
game-outcome, raw, EMA and Adam digests differed. The u2 timings describe
diverged training trajectories. The candidate recorded zero shared teacher
updates with one learning epoch.

Before repeating the timing attempts, both teacher paths read identical
native rollout rows under the same frozen weights and BF16 autocast.
Eight mixed execution chunks forwarded 1,988 dense rows or 449 selected
actor rows. The dense arms took 4.89 and 4.90 s. The actor-only arms
took 1.18 and 1.16 s, including explicit CUDA synchronization. Legal
log-probability hashes matched within each arm and differed across arms.
The maximum absolute change was 0.343651. This probe
(`.runs/mtg-575/l4-receipts/l4-targets.json`) isolates the target change to
the teacher invocation on selected rows. Kernel attribution remains open.

Candidate 2 repeated the 58,052-row warmup with 14,513 teacher rows
and 35.73 s of teacher forward. During u2 it hit
`observation capacity exceeded: stack 33 > 32`. The comparison stopped
at the declared capacity. Candidate 2 has no sealed u2 and Base 2 was
never started. The full ABBA comparison and baseline repeat drift
therefore remain unmeasured.

Etude recorded the rental deleted at 19:40 UTC with an estimated cost
of $0.44. RunPod confirmed deletion with HTTP 404.

## Matched comparison setup

Use a dedicated L4 host for all four attempts. Record the host
receipt for each attempt, including the Etude writer hostname, CPU model,
affinity and quota (`TrainingRun.host` in the older receipt format). Match GPU
UUID, driver, Torch/CUDA, CPython 3.13, locked dependencies and the SHA-256 of
the same release native extension. The current Etude logger writes the
hostname in its writer record. The retained adapter records the accompanying
CPU and runtime details in `host.json`. Verify the L4 is dedicated to this
test for its duration and keep the order base/candidate/candidate/base to
expose drift.

Use base `9187912abdf70ab362b119a8ee2c5ef0067d0d84` and apply
`.runs/mtg-575/candidate.patch` to that same revision for the candidate.
Its SHA-256 is
`f219b192f7935f213c6641ef03e7e47c9f96fc072f106c40c2f69ac9a89c4043`.
Record the source and build hashes for every trial. The patch includes
Prepared sharing and epoch caching. For this pinned checkpoint pair with
differing preparation contracts and one epoch, both paths should be inactive.
Confirm that in the candidate receipt before attributing its timing to row
selection.

Both arms use Torch/CUDA bf16 (same autocast for student and frozen teacher),
seed 40902, the w384l8 student (6 × 64 attention heads, 8 layers, 1536-wide
feedforward, focus FiLM, stream norm), catalog record vocabulary, bucketed
shapes and live tokens. Keep the TLA trophy training pool and closed
decklists, v11, 512 facts, 128 cards and 96 permanents per player, 64 actions
with the existing first-legal policy, two focus objects and 32 events. Use
256 streams, four producers, one learner thread, 64 transitions/stream,
complete games, 512 bootstrap and learner execution rows, and one epoch.
Use actor-only advantage filtering at quantile 0.75, value lambda 0.8 and
tau scale 0.1. The teacher KL weight is 0.2 with a 200-update linear fade
and teacher value weight zero. Use the pinned source's fused CUDA Adam
default in both arms. The adapter validated the aligned student model and
resolved 7,859 eligible decks locally without opening a training run.
Record its resolved settings and deck identities on CUDA.

Pin the corpus and the frozen w160l8 u2000 teacher by file content. Copy the
bytes behind the local input symlinks when staging to the CUDA host.

| Input | SHA-256 |
| --- | --- |
| `pools.json` | `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb` |
| `teacher.safetensors` | `26ff27b76cffd9a1076d5224b81886560262ee48a575c9cde5b9026520951f37` |

Warm up with u1 and read u2 from each fresh attempt. Compare paired u2 learner
and whole-update time, the teacher subphase and its forwarded rows/call, all
collection phases, RSS and peak VRAM. Require lower learner and update time
in both pairs, with a reduction larger than baseline repeat drift and
matched behavior evidence, before calling this a speedup. Compare forwarded
row counts with each update's actor and critic exposures. Stop on capacity
failure and keep the declared workload.

## Candidate and focused checks

The original candidate forwarded selected actor rows with actor-only
filtering and zero effective teacher value weight. It skipped chunks with no
actor rows, kept the student work and loss denominators, and used independent
teacher admission for the pinned checkpoint pair. The original fixed-rollout probe measured a BF16 difference. The
characterization above compares it with ordinary re-chunking noise. The
original version remains reproducible from the retained patch.

- Prepared reuse stays outside the candidate slice. The retained student
  and teacher differ in saved columns and readings across ten buffers
  including `actions` and `player_turn_state`, despite matching v11
  capacities. Shared preparation therefore cannot remove work for this pair.
- The separate epoch profiles motivated the cache comparison above. Matched
  post-warmup ordinals u2–u6 from
  `.runs/mtg-575/historical/w384l8-ks-e{1,2}@40902/epoch-rows.json`
  on `colab-g4-s4-2f2d27bcc897` (`3e8074acbd2d`) show 39.92 s for
  12,184 actor exposures at one epoch and 75.45 s for 23,442 at two.
  These filtered-critic arms trained on separate rollouts.

The earlier focused float32 fixtures covered empty, mixed and all-actor
chunks, positive teacher value weight, saved inputs, padding beyond legal
support, and logical loss weighting. They used the dense teacher on the
identical rollout as the reference, with `rtol=1e-5` and `atol=2e-6` for
learned parameters and `1e-6` absolute for logged loss terms. The full
CUDA attempts compare raw weights, EMA weights, and Adam tensors and step
counters separately in key order. The behavior gate requires exact sampled
choices and game outcomes. BF16 outcome and weight tolerances remain open.

```sh
uv run --no-sync pytest -q tests/training/test_learner_readback.py
uv run --no-sync python scripts/public_api.py check
```

The existing working patch passed 21 small fixtures (2 skipped) and the
public API check on this Mac. After the revert, 13 focused fixtures passed
and the public API check matched the snapshot. The two CUDA-only fixture
variants are deferred to CI. These are functional checks.

## Actor-only reproduction commands

On the prepared CUDA host, stage the recipe, receipt reader, inputs and
patch under the absolute `data` directory. Set `data` to that directory and
`src` to the prepared base or candidate tree for each arm. Record the
hostname, GPU UUID and driver for each trial with
`hostname` and `nvidia-smi --query-gpu=uuid,name,driver_version --format=csv`.
Check that both code trees resolve the same platform extension and library
versions. Then use the maintained benchmark from `src` on the fixed host.
Use distinct output names in ABBA order (`base-1`, `candidate-1`,
`candidate-2`, `base-2`).

```sh
cd "$src"
{
  hostname
  nvidia-smi --query-gpu=uuid,name,driver_version --format=csv
  sha256sum managym/_managym.cpython-313-*.so uv.lock
} > "$data/l4-$label-host.txt"
MTG575_INPUTS="$data/inputs" PYTHONPATH="$data:$PWD" \
  uv run --no-sync python scripts/bench_training_update.py \
  --recipe teacher_benchmark:recipe --seed 40902 --device cuda \
  --streams 256 --workers 4 --updates 2 --json "$data/l4-$label.json"
```

The maintained CLI uses a 240-second child limit and a temporary run home.
If the limit prevents the reading, or when collecting the retained behavior
and call-count evidence, run the adapter for both arms in ABBA order. It
uses the same self-play loop and logs through Etude, with a 20-minute
per-attempt ceiling. Reserve a fresh receipt directory for each invocation.
Compare complete retained pairs and keep CLI and adapter results in their
respective groups.

```sh
cd "$src"
{
  hostname
  nvidia-smi --query-gpu=uuid,name,driver_version --format=csv
  sha256sum managym/_managym.cpython-313-*.so uv.lock
} > "$data/l4-retained-$label-host.txt"
MTG575_INPUTS="$data/inputs" ETUDE_HOME="$data/l4-retained-$label" \
  PYTHONPATH="$data:$PWD" uv run --no-sync etude train \
  "$data/teacher_benchmark.py" --seed 40902 --seconds 1200
PYTHONPATH="$data:$PWD" uv run --no-sync python \
  "$data/read_teacher_measurement.py" "$data/l4-retained-$label"
```

The retained adapter supplied the timing and behavior receipts on the
rented L4. If a dispatch diagnostic is needed later, use the maintained
`--device cuda --cuda-counts "$data/l4-$label-counts.json"` option in a
separate invocation. Those counts cover the whole run and are excluded
from throughput readings.
