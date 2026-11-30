# Collection closure and host/GPU overlap on an L4 (MTG-496)

Exploratory throughput run (no prediction or protocol).

**Question.** In two-seat self-play, how much collection throughput comes from
filling every stream for the whole update (`batch_closure="exact-quota"`)
instead of waiting for each stream's game to end (`complete-games`)? After that,
does overlapping one cohort's host work with the other cohort's GPU inference
add at least 15% more collection decisions per second?

**Answer.** Exact quota removes idle stream slots. On error-free updates it
collects 1.38× as many decisions per second at `w160l8` (2,597 vs 1,885) and
1.17× as many at `w384l8` (1,260 vs 1,078). Each update makes 186 full-width
policy calls, where complete-games makes about 640–740 mostly empty ones.
Overlap with two cohorts gave +25% at `w384l8` and nothing at `w160l8`. It
failed the keep rule and was removed. Exact quota stays opt-in, and the
frontier recipe keeps `complete-games`. Moving the default needs a learning
comparison.

## Setup

`experiments/collection_overlap.py` defines four arms. Each runs on one
RunPod L4 with 256 streams, 4 native workers, 2 Torch threads, the TLA trophy
corpus, seed 40902 and 5 updates. Exact-quota arms use `transitions=186`
(47,616 learner rows per update), matching complete-games' ~47.7k rows from a
late-training run (`tla_trophies_colab_500k_v2/w160l8`, about 186 decisions
per game). Both sizes ran with fresh weights. The u2000 `w160l8` checkpoint
comes from `v0.2.4+10`, and its vocabulary (`token_embedding` 4634 vs 4603,
`facts.kind` 15 vs 21) no longer loads strictly on HEAD.

Update 1 includes warm-up and is excluded. Rates are total collection
decisions over total collection time across the listed updates.

## Closure: complete-games vs exact quota

Pass 1, at `468b79e88a`:

| Arm | Updates | Collection dec/s | Idle stream-steps / update | Collection s / update | Learning s / update | Inference share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `w160l8` complete-games | u2–u4 | 1,885 | 118,768 | 31.3 | 27.0 | 51% |
| `w160l8` exact quota | u2–u4 | **2,597** | 0 | 18.3 | 22.1 | 43% |
| `w384l8` complete-games | u2–u3 | 1,078 | 152,470 | 54.6 | 54.3 | 67% |
| `w384l8` exact quota | u2–u3 | **1,260** | 0 | 37.8 | 44.6 | 69% |

All four arms had no game failures on these updates. Counting the updates with
one recovered failure (u2–u5 for every arm), the rates are 1,972 vs 2,417
(1.23×) at `w160l8` and 1,121 vs 1,185 (1.06×) at `w384l8`. After a failure,
the failed stream stepped alone until it reached its quota. That added 46,665
idle stream-steps (`w160l8` u5) and 38,760 (`w384l8` u4).

2026-11-26: after these measurements, two-seat exact quota moved to a
pool-total row target. Every stream steps while at least `streams` rows
remain, so a failure's tail is now under one round (fewer than `streams` idle
stream-steps). Error-free updates are unchanged; the failure updates above were
not rerun.

At `w160l8`, an exact-quota update spends its collection time as follows:
inference 45.7%, environment step and encoding 23.6%, observation preparation
20.1%, bookkeeping and refill 4.4%, recording 1.9%, retention 0.7% and cut
bootstrap 0.3% (u2–u5). At `w384l8`, inference is 67.1%, and host plus
environment work is 31.1%.

Learning time also falls. Learning operates on 47,616 rows per update, where
complete-games produces ~57k. A whole update (collection plus learning) took
40.4 s instead of 58.3 s at `w160l8`, and 82.4 s instead of 108.9 s at
`w384l8`.

The waiting seat's viewer-read bootstrap at each cut differed from that seat's
next own-decision value by `mean_abs` 0.13–0.39 at `w160l8` and 0.11–0.22 at
`w384l8`, over 241–251 cut rows per update. With fresh weights this says
nothing about bias in a trained critic, and the gap also includes the opponent's
moves and the weight update between the two reads. The metric was removed
afterwards. A same-state, same-weight comparison belongs with the learning
comparison.

## Overlap: two cohorts (built, then removed)

The prototype was built at `baed2815e1` and `e9a1128dfc` and removed in
`9c51e12886`. It split the streams into two cohorts that shared one producer
pool and ran preparation and stepping on the main thread while an inference
thread ran the other cohort's forward. Each arm was paired with a fresh serial
exact-quota run on its own L4:

| Size | Updates | Serial dec/s | Pipelined dec/s | Change |
| --- | --- | ---: | ---: | ---: |
| `w160l8` | u2–u4 | 2,425 | 2,434 | +0% |
| `w384l8` | u2–u3 | 1,312 | 1,640 | +25% |

At `w160l8` the threads competed instead of overlapping. Inference time per
update grew from ~7.9 s to ~16.8 s, and observation preparation grew from ~3.8 s to
~10 s. The two cohorts' halves took as long as one serial step did. At
`w384l8`, where the forward is larger, part of the host work hid behind it.

Pass 1's split had left headroom at both sizes: the ceiling was +97% at
`w160l8` and +49% at `w384l8`. The +15% keep rule had to hold at both sizes.
`w160l8` missed it, so the cohorts, the `prepare_step`/`infer_step` split and
the `collection_pipeline` setting were deleted. A future attempt should start
by removing the forward's ~20 small CUDA host reads, which hold the GIL and
synchronize the device. The deferred finding lists them in
[collection_tail_graphs.md](collection_tail_graphs.md).

## Cost

Eight L4 rentals at about $0.10 each: four arms in pass 1 (~$0.45) and four in
the overlap check (~$0.35), $0.80 in total, under the $10 cap.

## Limits

- One run per arm, on solo L4s with whatever host CPU each rental had.
  Repeated serial exact-quota runs at `w384l8` u2–u3 differ by 4% (1,260 and
  1,312), so differences below about 5% are noise.
- Five updates with fresh weights. Game lengths come from an untrained policy
  at both sizes, not the late-training ~186-decision games the `transitions`
  setting was sized for. At these lengths a complete-games update still
  produces ~57k rows.
- At most one recovered failure per arm. A higher failure rate makes the
  refill tail matter more.
- Throughput only. The change in what the critic learns, which now bootstraps
  across update boundaries, has not been measured. A learning comparison
  stays outside this run.

<details>
<summary>Per-update readings</summary>

Collection decisions/s by update (u1 is warm-up):

| Run | u1 | u2 | u3 | u4 | u5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| pass 1 `w160l8` complete | 2,055 | 1,816 | 1,832 | 2,013 | 2,273 |
| pass 1 `w160l8` exact | 3,058 | 2,545 | 2,605 | 2,641 | 2,002* |
| pass 1 `w384l8` complete | 980 | 1,070 | 1,086 | 1,160 | 1,181 |
| pass 1 `w384l8` exact | 1,590 | 1,258 | 1,261 | 1,019* | 1,242 |
| overlap check `w160l8` serial | 3,090 | 2,189 | 2,472 | 2,661 | 2,360 |
| overlap check `w160l8` pipelined | 2,886 | 2,429 | 2,508 | 2,370 | 2,034* |
| overlap check `w384l8` serial | 1,556 | 1,284 | 1,342 | — | — |
| overlap check `w384l8` pipelined | 1,901 | 1,624 | 1,656 | 1,431* | 1,428* |

\* An update with a recovered game failure and its refill tail. The serial
`w384l8` run in the overlap check stopped after u3.

</details>

## 2026-11-29: native preparation and CUDA result readback (MTG-526)

The `mtg526-collection` runs use the same 256-stream exact-quota workload,
four native workers, two Torch threads, seed 40902, fresh weights and five
updates on solo RunPod L4s. The reference uses `5a8da0cba`. The native arms at
`3a4603a0e` use the preparation changes from `a531894b6`. The forward arms at
`7e8cb18de` add deferred CUDA readback. Each update targets 47,616 learner rows.

The first 256-row collection call at each size ran under Torch's CUDA
synchronization warning mode. The native-only arms emitted four warnings at
`rl.require` (legal support, finite logits, finite logs and finite values),
then four at the action, selected log, value and full-log result copies. The
forward arms emitted zero operation warnings. Both revisions emitted Torch's
one-time notice when the debug mode was enabled. The forward queues the result
copies and waits on one CUDA event. Its L4 regression passed with error mode
enabled through sampling on a packed, chunked batch with live-token attention,
transformer decision memory and a categorical critic. The same job passed all
eight numerical-failure cases across CPU and CUDA.

Rates use total collection decisions divided by total collection time over
matching ordinals in u2–u4. The compared updates each made 47,616 environment
decisions and retained all 47,616 learner rows. Each pair excludes an ordinal
if either run made extra decisions to refill discarded rows.

### `w160l8`

| Change | Paired updates | Before dec/s | After dec/s | Change in rate |
| --- | --- | ---: | ---: | ---: |
| Native preparation | u2–u3 | 3,124 | 3,507 | +12.2% |
| Deferred CUDA readback | u2 | 3,420 | 3,674 | +7.4% |

Preparation fell from 3.79 to 1.92 s per update in the reference/native pair.
The forward arm refilled discarded rows in u3 and the native-only arm did so
in u4. The forward comparison uses one matching update and includes host
variation between rentals.

### `w384l8`

| Change | Paired updates | Before dec/s | After dec/s | Change in rate |
| --- | --- | ---: | ---: | ---: |
| Native preparation | u3–u4 | 1,322 | 1,233 | −6.8% |
| Deferred CUDA readback | u3–u4 | 1,233 | 1,314 | +6.6% |

All three arms refilled discarded rows in u2. Preparation fell from 4.53 to
2.19 s per update in the reference/native pair. Collection in the native arm
took 33.90 s in u3 and 43.37 s in u4. The forward arm ended within 0.6% of the
reference over the pair. The single rentals leave host variability in these
rates.

The first `w384l8-exact@40902` reference attempt rejected the added
`sync_probe=False` field at `5a8da0cba`. `w384l8-reference@40902` ran the same
revision and workload with that field omitted.

Each of the three successful `w160l8` runs cost about $0.06 and each successful
`w384l8` run about $0.10, as reported by the launcher. The rejected attempt
cost about $0.02. The launches shared the $10 experiment cap.

## 2026-11-29: persistent workers in serial collection (MTG-526)

The `--serial scoped` runs used `eb96cc30b` and the `--serial pool` runs used
`ba6ceb95c`. Both revisions use packed-only v11 observations, native policy
preparation and deferred CUDA readback. The workload stayed at 256 streams,
four native threads, two Torch threads and seed 40902 on separate solo L4s.
Each arm kept 47,616 learner rows per measured update. The comparison includes
updates u2–u4 where both runs made exactly 47,616 environment decisions.

| Size | Paired updates | Scoped dec/s | Pool dec/s | Change |
| --- | --- | ---: | ---: | ---: |
| `w160l8` | u2–u4 | 3,508 | 3,232 | −7.9% |
| `w384l8` | u3 | 1,337 | 1,348 | +0.8% |

At `w160l8`, mean native stepping time rose from 1.68 to 2.48 s per update,
and mean encoding time rose from 0.36 to 0.62 s. At `w384l8`, both arms
refilled discarded rows in u2, and the scoped arm also refilled in u4. The
measurements use one rental per arm, so they include differences between
hosts. They show no consistent serial collection gain from the pool.

All four runs returned exit 1 in the u5 combat probe. The probe replaced a
prepared permanents array, and the CUDA transfer looked for that array in
the original slabs. The failure came after the measured updates. Commit
`25f5921a3` transfers edited arrays alongside the surviving slab views.
The transfer regression and the full probe passed on MPS. The corrected
probe still needs to run on CUDA in the next paired L4 jobs.

Etude reported about $0.06 for each `w160l8` run and $0.10 for each `w384l8`
run under the shared $10 cap. This comparison measures serial collection.
The two-cohort throughput and learning comparisons are pending.

## 2026-11-29: interleaved two-cohort collection (MTG-526)

Four solo L4 runs at `b40d69e85` used seed 40902, 256 streams, four
native workers, two Torch threads and 47,616 learner rows per update.
Both arms use the persistent worker pool and deferred CUDA readback.
The pipelined arm alternates even and odd slots, preparing and committing
one cohort while the other runs policy inference on one worker.

| Size | Paired error-free updates | Serial decisions/s | Pipelined decisions/s | Change |
| --- | --- | ---: | ---: | ---: |
| `w160l8` | u2–u4 | 3,189 | 4,074 | +27.7% |
| `w384l8` | None in u2–u4 | — | — | — |

At `w160l8`, mean collection time fell from 14.93 to 11.69 s per update.
Mean host preparation in the pipelined arm was 2.03 s. The worker spent
11.34 s in transfer, forward and sampling while the collector spent 3.57 s
waiting for it. Those timers overlap with the main thread's work.

At `w384l8`, serial needed 14 extra decisions to refill in u2 and 100 in
u4. Pipelined needed 182 extra decisions in u3. Both retained exactly
47,616 learner rows in each update. The predeclared measurement window
has zero matching error-free updates, so it gives no paired throughput
estimate for this size. The +15% keep rule is unresolved at `w384l8`.
The learning comparison remains pending.

The pipelined `w384l8` arm spent 105.02 s in native stepping in u4 and
279.97 s in u5, compared with 2.68–3.89 s across its first three updates.
Both slow updates reached quota without a refill. The cause of the stalls
remains unknown. Update five falls outside the comparison window.

Local checks covered exact quota, failure recovery and replay, recomputed
likelihoods under the frozen policy with and without GRU decision memory,
snapshot toggling in both directions, and worker shutdown on native failure.
All 18 readback checks passed on the `w160l8` pipelined L4, including
CUDA sync-debug coverage for both collection modes.

All four runs completed five updates and recorded the CUDA combat probe at
u5. Etude reported about $0.40 total under the shared $10 cap.

## 2026-11-29: wide-model throughput repeat (MTG-526)

`mtg526-collection` repeated `w384l8-serial` and `w384l8-pipelined` at
seeds 40903 and 40904 on four solo L4s. The repeat used `b40d69e85`,
256 streams, four native workers, two Torch threads and five updates, as in
the first comparison. Every update retained 47,616 learner rows. The gate
pools decisions and collection seconds over u2–u4 within each seed, keeping
an update only when both modes reached quota without a refill.

| Seed | Mode | Extra decisions u2 | u3 | u4 |
| --- | --- | ---: | ---: | ---: |
| 40903 | Serial | 195 | 14 | 0 |
| 40903 | Pipelined | 44 | 0 | 0 |
| 40904 | Serial | 0 | 17 | 202 |
| 40904 | Pipelined | 161 | 169 | 0 |

Seed 40903 u4 was the only eligible pair across the two repeat seeds.
Collection took 33.90 s serial and 28.15 s pipelined. The initial wide-model
seed 40902 also supplied zero eligible pairs.

| Size | Eligible updates | Serial decisions/s | Pipelined decisions/s | Change |
| --- | --- | ---: | ---: | ---: |
| `w160l8` | 40902 u2–u4 | 3,189 | 4,074 | +27.7% |
| `w384l8` | 40903 u4 | 1,405 | 1,691 | +20.4% |

Both sizes clear the +15% throughput gate. The wide-model estimate comes
from one update on two hosts. The opt-in keep decision still depends on
the 30-update `w160l8` learning comparison with two seeds per mode.

| Seed | Mode | Native stepping u1 (s) | u2 | u3 | u4 | u5 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 40903 | Serial | 2.39 | 2.60 | 2.93 | 2.64 | 2.57 |
| 40903 | Pipelined | 2.93 | 3.26 | 3.32 | 3.37 | 2.89 |
| 40904 | Serial | 2.34 | 4.15 | 2.76 | 2.55 | 2.50 |
| 40904 | Pipelined | 3.08 | 3.31 | 3.40 | 2.98 | 3.04 |

Native stepping stayed under 4.2 s in every repeat update. The 105 s and
280 s stalls from the first pipelined wide-model run did not recur, and
their cause remains unknown. All four repeat runs completed five updates
and recorded the u5 CUDA combat probe. Etude reported about $0.40 for the
repeat under the shared $10 cap.

## Two-cohort learning comparison (MTG-526)

Does pipelined collection change early playing strength relative to serial
exact quota? Train both modes for 30 updates on solo L4s at `w160l8`, matching
seeds 40903 and 40904, then score updates 10, 20 and 30 on the same 32
held-out trophy deals against the heuristic, crossing both decks and seats.
Predict a zero percentage-point mean difference across the three checkpoints
and two seeds. A pipelined mean deficit larger than the difference between the
two serial seeds' mean scores over those checkpoints refutes comparability for
the opt-in keep decision. Two training seeds and finite held-out deals limit
what this comparison can resolve, and matching seeds cannot match the actions
sampled in different row groups. The learning comparison has an $8 launcher
cap within the Task's shared $10 cap.

2026-11-29. The first evaluation, `evals-44e179bd88d1`, stopped before
scoring. The retained trophy benchmark default omitted the heuristic version,
which current evaluator admission requires. Etude reported about $0.03 for
that attempt. The retry binds `native-v3` under its own tournament name and
uses the same checkpoints and held-out deals.

The four `mtg526-collection-learning/w160l8-{serial,pipelined}@{40903,40904}`
runs froze training at `306c39449`. Every run completed 30 updates and
retained 1,428,480 learner transitions. The versioned evaluation
`mtg526-collection-learning/evals-a887493c3816` ran at `c5e453ae8` and
delivered all 384 matches with no failures or invalid games. Each checkpoint
played the same 32 deals with four deck and seat assignments per deal. The
update columns give score points out of 128 games.

| Mode | Seed | u10 | u20 | u30 | Mean score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Serial | 40903 | 20 | 43 | 61 | 32.29% |
| Serial | 40904 | 20 | 46 | 60 | 32.81% |
| Pipelined | 40903 | 18 | 48 | 60 | 32.81% |
| Pipelined | 40904 | 20 | 46 | 55 | 31.51% |

**Keep `collection_pipeline` opt-in.** The pipelined mean was 32.16%
against 32.55% serial, a 0.39 percentage-point deficit within the 0.52-point
spread between the serial seeds. The matched differences were +0.52 and
−1.30 points. At u30 alone, pipelined scored 2.34 points lower across the
two seeds. The three-checkpoint comparison supports the keep decision over
this window. Longer runs and additional seeds would be needed to estimate a
later strength difference. The `w384l8` throughput gain still rests on one
eligible matched update.

After cleanup, Etude reported $0.09–$0.10 per training run and $0.08 for
the completed evaluation. The launcher confirmed delivery and released
every L4 rental.

## 2026-11-29: native preparation and persistent workers on MLX (MTG-526)

The local runs use MLX 0.32.4 in float32 on the M4 Max, with fresh seed 40902
weights, bucketed live tokens, and the L4 recipe's TLA trophy decks, 256 streams,
four native workers, and execution row limits. The quota is 32 transitions per
stream, or 8,192 learner rows per update. A 64-transition pilot took 112 seconds
for its first `w160l8` update during heavy shared-host load. The shorter runs
keep the full stream batch and target three updates. Update 1 warms up each
run. Each revision runs in its own CPython 3.13 environment with its own
release native wheel. Both scripts are archived at `e631db989`.
[Recipe](https://github.com/loopflowstudio/manabot/blob/e631db989b172d5b0d9bd18c46bb95b7fea36f25/scratch/bench_collection_mlx.py) · [Metal probe](https://github.com/loopflowstudio/manabot/blob/e631db989b172d5b0d9bd18c46bb95b7fea36f25/scratch/probe_mlx_eval_gil.py)

The shorter quota samples early training and leaves the absolute rates on a
different basis from the 47,616-row L4 runs above.

`cbd5e9b40` and `eb96cc30b` share the packed-only v11 engine and scoped worker
dispatch. That pair measures native admission and preparation on the current
transport. The original native-preparation revision `a531894b6` precedes the
packed-only cleanup, so it supplies a historical reading. `f364102ba` changes
scoped dispatch to persistent workers on the same packed-only code.

The collection and training rates divide matched decisions by total collection
time and total collection-plus-learning time, respectively. Updates with
refills are excluded from the matched rates. Setup, checkpoints and exports
are outside active update time. The policy timer covers the full sample call
minus observation preparation, including the final MLX draw and readback that
fall outside the ordinary forward profiler track.

### `w160l8`

| Revision | Collection dec/s | Training dec/s | Update s | Prepare s | Policy s | Native step s | Encode s | Mean 1-min load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python, scoped `cbd5e9b40` | 2,562 | 692 | 11.83 | 0.274 | 2.607 | 0.122 | 0.040 | 11.6 |
| Original native, scoped `a531894b6` | 2,504 | 644 | 12.72 | 0.131 | 2.760 | 0.125 | 0.040 | 6.8 |
| Packed-only native, scoped `eb96cc30b` | 2,627 | 702 | 11.67 | 0.113 | 2.672 | 0.122 | 0.035 | 10.6 |
| Packed-only native, pool `f364102ba` | 2,848 | 702 | 11.66 | 0.112 | 2.434 | 0.102 | 0.034 | 7.3 |

Over u2–u3, native preparation took 59% less time in the packed-only pair.
Collection throughput rose 2.5% and active training throughput rose 1.4%.
The first worker comparison showed 8.4% more collection decisions per second
and essentially equal training throughput. Native stepping saved 20 ms per
update, alongside a 238 ms decrease in the policy phase and a decline in the
host's mean one-minute load from 10.6 to 7.3.

### `w384l8`

The first comparison uses u2 across all four revisions. The host restarted
before the Python baseline finished u3. Host load and learner wall time
varied substantially across the arms.

| Revision | Collection dec/s | Training dec/s | Update s | Prepare s | Policy s | Native step s | Encode s | Mean 1-min load |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python, scoped `cbd5e9b40` | 890 | 128 | 64.22 | 0.558 | 7.851 | 0.308 | 0.084 | 21.3 |
| Original native, scoped `a531894b6` | 1,120 | 368 | 22.24 | 0.107 | 6.744 | 0.118 | 0.031 | 5.6 |
| Packed-only native, scoped `eb96cc30b` | 930 | 236 | 34.64 | 0.200 | 7.911 | 0.238 | 0.067 | 14.5 |
| Packed-only native, pool `f364102ba` | 1,098 | 285 | 28.77 | 0.102 | 6.959 | 0.089 | 0.030 | 5.1 |

Native preparation took 64% less time in the packed-only pair. Collection
rose 4.4% and active training rose 85%, with the native run on a less busy
host. Across u2–u3 where both worker arms finished, the pool collected
1,001 versus 920 decisions/s (+8.7%) and trained at 331 versus 272
decisions/s (+21.7%). Policy time fell 377 ms per update and native stepping
fell 104 ms, with load falling from 14.0 to 5.3.

A wide-model baseline repeat completed u2–u3 in 184 and 149 seconds of
active update time, with about 56 GiB of system swap in use near the end.
The remaining repeat arms were stopped under that load, including the
reverse-order narrow worker comparison.

The collector uses scoped workers. The MLX pool trials saved 20 and 104 ms of native
stepping, or 0.6% and 1.2% of total serial collection time at the two sizes.
The larger throughput changes coincided with shifts in policy time and host
load. On solo L4s the pool gave −7.9% and +0.8% serial collection throughput.
The pipelined L4 measurements above used the pool. Pipelined throughput with
scoped workers remains unmeasured.

### Metal GIL probe

A second Python thread ran during all 10 `mx.eval` calls on a prepared,
256-row `w160l8` policy batch. The controls used a sleep of the same requested
duration with and without the GIL. The worker ran in 0/10 PyDLL sleeps and
10/10 Python sleeps. The median `mx.eval` wait was 81 ms on the shared host.
Python graph construction and the other synchronization sites in collection
have their own costs.

On the first packed-only scoped runs, preparation, native step and encoding,
retention and stream bookkeeping made up 10.6% (`w160l8`) and 7.1% (`w384l8`)
of serial collection time over u2–u3. If all of that work overlapped and
policy time stayed fixed, collection throughput could rise by about 12% and
8%, respectively. Both are below the 15% gain used to keep CUDA cohorts.
MLX stays serial. Measuring actual cohorts would also have to account for
the change in policy time from using smaller batches.

## 2026-11-30: deferred MLX collection readback (MTG-526)

The M4 Max comparison uses the same Python 3.13.15 environment, MLX 0.32.4,
and release `managym` wheel across all runs. The wheel's SHA-256 is
`71d703d93c56377b2d11daa8098e0f179adf393c3ba421c5d6ffceac7efe63e8`.
The baseline samples with the serial collector from `34ee02069`. The
candidate (`113abc376`) defers the numerical checks and WDL readback to the sampling
evaluation. Runs use seed 40902, 256 streams, four scoped native workers,
float32, and the TLA trophy decks. [Benchmark recipe](https://github.com/loopflowstudio/manabot/blob/42523f9066200b2c81dfac6c83d128f9ce9c5482/scratch/bench_collection_mlx.py)
The recipe uses a scalar critic, one forward chunk per sampling group,
and learner and bootstrap row limits of 512 at `w160l8` and 128 at `w384l8`.

The baseline did four synchronizing checks per chunk, an additional outcome
materialization per WDL chunk, and a final evaluation per group. Deferred
readback evaluates the numerical flags, actions, selected logs, values,
policy logs and optional outcomes together. A one-chunk group goes from five
synchronization points to one for scalar and from six to one for WDL.
For a split group, the final implementation runs each earlier chunk
asynchronously during host preparation and drains it before launching the
next. The last chunk evaluates with the draw. Metal regressions verify exact
draws and outputs for scalar and WDL critics with whole and split groups.
Rejected chunks preserve the strict diagnostics and leave the sampling key
at its original position.

Each size ran both arm orders with one MLX process at a time. Update 1 warmed
up each run. Every reported update (u2–u3) collected 8,192 learner decisions
with no extra decisions. Rates divide decisions by total time across the
reported updates. Phase times and one-minute host load are per-update means.
Policy time is the full sample call minus observation preparation.
Training time covers active collection and learning.

| Size | Run | Collection dec/s | Training dec/s | Prepare s | Policy s | Native step s | Encode s | Mean 1-min load |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `w160l8` | Baseline `mlx-sync-a1` | 2,644 | 586 | 0.183 | 2.309 | 0.279 | 0.072 | 9.8 |
| `w160l8` | Deferred `mlx-sync-b1` | 2,781 | 572 | 0.194 | 2.177 | 0.257 | 0.073 | 8.4 |
| `w160l8` | Deferred `mlx-sync-b2` | 2,963 | 617 | 0.208 | 1.905 | 0.299 | 0.084 | 14.6 |
| `w160l8` | Baseline `mlx-sync-a2` | 2,893 | 614 | 0.193 | 1.994 | 0.297 | 0.070 | 12.3 |
| `w384l8` | Deferred `mlx-sync-b1` | 1,224 | 389 | 0.167 | 5.820 | 0.211 | 0.065 | 7.7 |
| `w384l8` | Baseline `mlx-sync-a1` | 1,153 | 351 | 0.211 | 6.214 | 0.254 | 0.077 | 12.0 |
| `w384l8` | Baseline `mlx-sync-a2` | 1,272 | 364 | 0.175 | 5.559 | 0.235 | 0.068 | 11.7 |
| `w384l8` | Deferred `mlx-sync-b2` | 1,268 | 388 | 0.195 | 5.534 | 0.277 | 0.079 | 9.6 |

| Size | Collection change by pair | Pooled collection dec/s | Pooled training dec/s | Mean policy time |
| --- | --- | --- | --- | --- |
| `w160l8` | +5.2%, +2.4% | 2,763 → 2,869 (+3.9%) | 600 → 594 (−1.0%) | 2.152 → 2.041 s |
| `w384l8` | +6.2%, −0.3% | 1,210 → 1,246 (+3.0%) | 357 → 388 (+8.7%) | 5.887 → 5.677 s |

Keep deferred readback. The policy phase was faster in both arm orders at both
sizes. The wide-model second pair was effectively flat in total collection, and
the deferred runs at that size had lower host load in both pairs. Most of the
wide-model training gain occurred during learning. WDL and chunked throughput
were outside the timed workload.

## 2026-11-30: two-cohort overlap removed before shipping

Scoped Rust stepping and native observation preparation reduced host work to
about 4.5–5.3 seconds per update on the L4. Ship review estimated that the
whole-update benefit of overlap would shrink toward 3% as model size grows on
that GPU. The collector ships one serial path, with deferred numerical
readback on Torch and MLX. The measurements above describe the tested
revisions. The [frozen cohort recipe at `c5e453ae8`](https://github.com/loopflowstudio/manabot/blob/c5e453ae83f2add4d2458453d28a937d552e9d1f/experiments/collection_overlap.py)
defines the paired runs and their held-out evaluation.

## 2026-11-30: deferred learner readback (MTG-526)

PPO and damped policy pack each logical minibatch's policy checks, objective
check and diagnostic scalars into one pre-Adam readback across execution
chunks. The gradient and updated-parameter checks keep their own optimizer
boundaries. If a chunk fails, the learner repeats the strict checks over its
original detached outputs and prepares that chunk again for the incident.
CPU tests compare the eager and deferred paths exactly on both frameworks.
Metal tests verify that rejecting a middle chunk keeps weights, Adam moments,
step counts and learning rate exactly and allows a clean retry.

The M4 Max comparison used the same scalar-critic workload, wheel and
environment as the collection comparison above. The baseline
(`mlx-learner-base`, `d186c3fe9`) ran first, then the deferred implementation
(`mlx-learner-packed`, code committed as `9b847623c` with an added profiler
section). A second `w160l8` pair reversed the order. The reverse baseline
loaded the changed Python modules from `d186c3fe9` in the same checkout.
One MLX process ran at a time. Both arms used 256 streams, seed
40902, and float32. Each measured arm completed 16,384 learner decisions and
64 optimizer steps over updates 2 and 3. The logical minibatch had 256 rows
at both sizes, with execution limits of 512 at `w160l8` and 128 at
`w384l8`. Update 1 warmed up the policy and Adam. Rates divide learner
decisions by total learner or active update time.

| Size and order | Eager learner dec/s | Deferred learner dec/s | Eager update dec/s | Deferred update dec/s | Mean 1-min load, eager → deferred |
| --- | ---: | ---: | ---: | ---: | ---: |
| `w160l8`, eager first | 404 | 509 (+25.8%) | 297 | 421 (+41.7%) | 22.2 → 22.7 |
| `w160l8`, deferred first | 587 | 191 (−67.5%) | 479 | 176 (−63.2%) | 23.0 → 83.6 |
| `w384l8`, eager first | 211 | 351 (+66.1%) | 170 | 241 (+41.9%) | 43.0 → 33.8 |

Collection time varied between arms even at similar mean load. The reverse
pair's deferred run coincided with heavy host load, and the wide pair had
higher load in the eager arm. The M4 Max rates are inconclusive about the
size and direction of the throughput effect.

The solo L4 pair used `w160l8`, float32, 256 streams, four native workers,
two Torch threads, and seed 40902. The three-update exact-quota arms used the
same recipe and runtime settings. Etude run
`mtg526-learner-readback/w160l8-reference@40902` used `d186c3fe9`, and
`mtg526-learner-readback/w160l8-scoped@40902` used `9b847623c`. Each
processed 95,232 learner decisions in 372 optimizer steps over updates 2
and 3.

| L4 arm | Learn s | Collection s | Active update s | Learner dec/s | Update dec/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Eager | 43.966 | 27.494 | 71.460 | 2,166 | 1,333 |
| Deferred | 43.639 | 28.142 | 71.782 | 2,182 | 1,327 |
| Change in rate | | | | +0.75% | −0.45% |

Both L4 rates were within 1% in the pooled updates. The deferred arm took
88 additional environment decisions in update 3 to reach the same learner
quota. In update 2, where both arms took exactly 47,616 environment
decisions, learner throughput changed by −0.51% and active update throughput
by −1.53%. Mean one-minute host load across updates 2 and 3 was 23.8 in
the eager arm and 5.1 in the deferred arm.
Etude reported about $0.05 per arm under the $1 experiment cap and released
both rentals. The two CUDA sync-debug regressions require a CUDA test runner.

## 2026-11-30: aligned float slab reservation (MTG-526)

Rust preparation reserves space for each float array's alignment padding,
belief validity, and the selected fact layout before writing any leaves.
The Rust regression kept the initial slab capacity for a one-row opening,
an unbucketed 255-row opening, a three-row belief batch, and a compact fact
bucket. Prepared arrays, including the compact attention arrays, matched
the pre-alignment extension byte for byte across 40 combinations of object
bucketing, attention layout, and fact layout on a 16-row TLA sample.

Four back-to-back pairs on the 16-core M4 Max alternated the pre-alignment
release extension (`40408b966`) and the aligned release extension with
reservation (`3fb7b75ea`). Each arm ran in a fresh process with the same
checkout's Python code and CPython 3.13.15. `scripts/bench_policy_input.py`
used 256 mid-game TLA rows, the bucketed CPU `w160l8` policy, and 60 rounds
with one preparation call per worker per round. The load column records the
one-minute load before and after each timed worker count in order.

| Pair | Extension | 1 worker ms | 2 workers ms | 4 workers ms | 2 / 1 wall time | 1-min load for 1 / 2 / 4 workers |
| ---: | --- | ---: | ---: | ---: | ---: | --- |
| 1 | Pre-alignment | 10.56 | 12.49 | 19.89 | 1.18× | 39.62 / 39.62 / 39.62 |
| 1 | Aligned | 8.41 | 8.91 | 15.90 | 1.06× | 47.03 / 47.03 / 47.03 |
| 2 | Pre-alignment | 11.14 | 14.43 | 29.21 | 1.30× | 59.19 / 59.19 / 59.19–63.02 |
| 2 | Aligned | 7.38 | 9.38 | 12.18 | 1.27× | 61.29 / 61.29 / 61.29 |
| 3 | Pre-alignment | 10.64 | 10.10 | 17.15 | 0.95× | 63.81 / 63.81 / 63.81 |
| 3 | Aligned | 7.61 | 6.94 | 12.60 | 0.91× | 59.32 / 59.32 / 59.32 |
| 4 | Pre-alignment | 8.97 | 10.45 | 20.01 | 1.16× | 57.78 / 57.78 / 57.78 |
| 4 | Aligned | 7.68 | 7.54 | 11.25 | 0.98× | 56.58 / 56.58 / 56.58–58.45 |

The aligned extension took less wall time at every measured worker count in
all four pairs. Median single-worker time fell from 10.60 to 7.65 ms per
round, and the median two-worker ratio fell from 1.17× to 1.02×. The shared
host load ranged from 39.62 to 63.81 during timing, so the size of the gain is
uncertain. Every arm missed the absolute 5 ms target under this load. Pass 6
previously met the target at 2.15 ms and 1.16×.

On the same M4 Max after host load fell below the core count, the release
extension at `4667403ea` took 2.42 ms per round with one worker, 2.41 ms with
two, and 3.65 ms with four. That run met the ≤5 ms and ≤1.2× two-worker targets.
