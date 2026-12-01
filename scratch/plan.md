# MTG-575 · Kickstarting teacher forward

## Measurement status

The frozen teacher dominates the retained CUDA learner profile. Actor-only
teacher forwarding reduced the work but changed the teacher targets on the
same rollout and diverged in training. The candidate fails the behavior gate
and was removed from the learner in `e6d137308`. Prepared sharing and
multi-epoch caching were inactive in this experiment and remain unqualified.

## Performance review and next pass

Keep the dense teacher forward. On the same L4, the two sealed u2 receipts
give 5.22 / 4.81 s in native stepping and 1.18 / 1.23 s in observation
encoding (baseline / candidate). Collection inference and action selection
took 26.56 / 27.36 s at 77.9 / 82.5 rows per call. Each arm completed 259
games. The different decision counts and saved-state digests below prevent
crediting the 248.24 / 151.96 s update times as an equivalent-work speedup.
The fixed-rollout probe reproduces different targets before a student update.
The adapter ran no evaluation and produced no `performance.json`.
Reconsidering the changed targets as a learning method would require
matched multi-seed training and held-out paired-deal evaluation at equal
updates and equal time, followed by a human adoption decision.

**Iterate on frozen targets across epochs.** At u2–u6 the existing
`w384l8-ks-e2@40902` rows show 65.72–89.49 s/update in teacher forward
(median 75.45 s, within a median 151.47 s learner). The loop visits the
same execution chunks in the same order each epoch. Use
`manabot/training/updates/damped_policy.py` to isolate reuse of detached
first-epoch targets within one update. Preserve dense batch composition,
precision, independent teacher admission and all first-epoch checks.
Keep the one-epoch path free of cache storage. Prepared sharing needs a
separate pair with matching saved input contracts.

Compare caching on and off in the same two-epoch workload on one CUDA host.
Use the adapter and receipt reader listed below. Check exact teacher target
digests on identical chunks, one teacher pass for two learner epochs,
unchanged optimizer steps, sampled actions, game outcomes and saved state.
Record peak memory and interleaved post-warmup learner and update times.
Keep model-size claims at w384l8. Full-size MLX parity and throughput
remain deferred. The prior MLX candidate has only a warmup.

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

The rejected candidate forwarded selected actor rows with actor-only
filtering and zero effective teacher value weight. It skipped chunks with no
actor rows, kept the student work and loss denominators, and used independent
teacher admission for the pinned checkpoint pair. The fixed-rollout probe
refutes the assumption that the compact teacher input preserves BF16 policy
targets. The candidate remains reproducible from the retained patch.

- Prepared reuse stays outside the candidate slice. The retained student
  and teacher differ in saved columns and readings across ten buffers
  including `actions` and `player_turn_state`, despite matching v11
  capacities. Shared preparation therefore cannot remove work for this pair.
- Multi-epoch reuse has a separate open measurement question. Matched
  post-warmup ordinals u2–u6 from
  `.runs/mtg-575/historical/w384l8-ks-e{1,2}@40902/epoch-rows.json`
  on `colab-g4-s4-2f2d27bcc897` (`3e8074acbd2d`) show 39.92 s for
  12,184 actor exposures at one epoch and 75.45 s for 23,442 at two.
  These filtered-critic arms trained on separate rollouts. An epoch cache
  needs its own matched two-epoch test with the same teacher row selection
  in both arms and bounded peak memory.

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

## Reproduction commands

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
