# Share policy inference across evaluation, search, Academy and collection

**Decision.** CUDA evaluation and Academy search default to compact rows.
The matched L4 trial measured a 2.487× median gain on the champion with a
316–0–196 aggregate in both arms. Four of 512 individual winners changed.
Width-64 Commands matched across all pairs. [Matched CUDA results](../experiments/reports/eval_throughput.md#trained-tla-checkpoints-on-runpod-l4-mtg-693)

## Measurements

**Search, width 64.** On one RunPod L4 (`rp-l4-s2-e08a8696787c`, Torch 2.15.0+cu132, fp32, source `541a5bb89`), five alternating pairs per position used the same process, checkpoint, seed 42 and depth 40. Each decision needed 40 forwards of 1,000 or 1,002 rows. Median forward seconds fell from 13.79 to 0.956 on turn 3, 13.88 to 1.002 on turn 6, and 13.98 to 1.062 on turn 9. Whole-decision paired speedups were 6.12×, 5.99× and 5.08×. About 19.9 GB crossed to CUDA per decision with padding versus 2.38–2.53 GB compact. Trace digests matched for all 120,080 commands across the three parity traces. Maximum leaf-value difference was 1.84e-6 or less. The two separate jobs' Flame totals used different rentals. Use the alternating pairs for the comparison.

The receipts belong to MTG-677: `search_sweep/ataraxos-w64-compact@42`, output `matched-comparison.json` (SHA-256 `2ac0b72602bea84badfcc5c558f114d2e90aa29a3edfefcfefdabc244c7385f3`), and `search_sweep/ataraxos-w64@42`, output `cuda-profile-receipt.json`. Local copies live under `../manabot.mtg-677-build-high-throughput/.runs/search-profile/{l4-compact,l4-baseline}/`. The padded 1,000-row ablation measured 493.3 MB and 270.9 ms of GPU work per call. The parent report records host preparation, transfer, model dispatch, synchronization, readback and masking separately. Synchronization includes outstanding device work.

**Arena, one observed row.** The evaluator at Task base `6e4efc10a8` calls `native_rows(..., bucketed=False)`. I checked actual checkpoint admission and the opening observation of held-out deal 40900, leg 0, on MTG-681 revision `08edc89179`. With either checkpoint the same 24 live objects occupied 482 padded or 90 bucketed slots. Relation capacity fell from 256 to 8 and all 64 legal-mask bits matched. This identifies the repeated work on the arena path before any change to sampling.

[Raw host-preparation samples](arena-preparation.json) cover this row only. Both arms called `prepare(native_rows(batch, spec, bucketed=arm), spec.packed_input, include_programs=False, binding=spec.binding)` with padded attention and identical saved readings. Five warmups per arm preceded eight alternating pairs of eight calls. Median µs/call (padded, bucketed) were (483, 1,881) at w64 and (481, 591) at w384. The M4 Max's observed one-minute load averaged about 119–122 at the endpoints. These timings cover host projection only, with neither a forward nor an accelerator transfer. There is no latency case here for enabling compaction in single-row Academy play.

**Arena, full games on a different w384 checkpoint.** The earlier L4 vector-64 bf16 receipt at `966e8ff296` spent 12.6 of 117.9 seconds in forward, 63.6 in other arena work and 41.7 in replay. It served 6,712 rows at 9.91 rows/call (maximum 54) on an EPYC 9254. The model used seeded weights and the older replay schedule. This is evidence about the size of arena calls and costs outside inference. The trained champion needs its own end-to-end reading. [RunPod L4 receipts](../experiments/reports/eval_throughput.md#runpod-l4)

**Training, per-update seconds.** The table uses the original producing runs' Update time series. Each phase is its own median over updates 2–11 from the initial writer. Active s/update and idle slots/update are deltas of cumulative coordinates over the same ten updates. The phase medians need not add to the mean. The stepping and encoding columns are inside the environment clock.

| Seed / model | Active s/update | Collection | Environment (native step / encode) | Prepare | Inference + selection | Record | Assemble | Learn | Idle slots/update |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 40902, w64 | 48.73 | 33.38 | 9.48 (6.42 / 1.07) | 12.53 | 6.48 | 1.75 | 0.43 | 16.09 | 112,240 |
| 65501, w384l8 | 115.52 | 49.10 | 4.01 (2.79 / 0.74) | 5.47 | 36.81 | 0.47 | 0.10 | 67.03 | 102,415 |

[Per-update readings](training-updates.tsv) include update 1 to reproduce the deltas. Under `r2://manabot/jobs/` the source blocks are `tla_trophies_floor/tau-x2@40902/metrics/2-00000000-00000032-26f637c92a0d.blk` and `tla_fdn_champion/w384l8@65501/metrics/2-00000000-00000031-ed5fe9e6d103.blk`. The adjacent writer JSON records identify hosts `c0abfcefc3bd` (revision `bfe79bd164`) and `47f5110e5369` (`0625cde56f`). Both recipes enabled bucketed shapes and live tokens on CUDA. These runs have multiple writers. Using individual rows avoids the last attempt's timer reset. The rows have an explicit idle counter, averaging 55,594 and 47,525 environment decisions/update respectively alongside the idle slots. Neither writer recorded forward call count or rows/call. Small training batches cannot be attributed to serving from these clocks. The wide run spent 41.57 s/update in teacher forward inside learner work. Both jobs used 256 streams. Their different hosts, recipes and precisions make the rows descriptive, not a model-size comparison.

## Implementation and decision

1. Comparison base `5888c4fa2f56e5fc07385a9b1673197bd12d8d06` includes the measured MTG-677 CUDA search path and MTG-681 checkpoint admission. The original w384l8 u800 file admitted at 2,048 facts on the combined engine.
2. `616a3943dbd8dcd3ca79cc6e7b8617835dde1020` routes scalar and vector evaluation, pooled search and Academy through one checkpoint evaluator. The w64 CPU CLI smoke replayed all four legs and 775 decisions, with 312 profiled forwards. The arena retains its padded default pending matched CUDA results.
3. `2292aec2788` routes Torch and MLX live collection through the checkpoint backends' forward, records the effective collection profile on each attempt, and exercises the shared dispatch from the real arena, Academy and collector entry points.

The bounded smoke wrote `.runs/mtg693/arena-cpu-smoke/{summary,performance}.json` and the ordinary arena evidence. Its 261.52 s ran under shared-host load and serves only as a replay and instrumentation check. Targeted arena/search tests passed (4 in 31.67 s), Academy tests passed (7 in 76.58 s), and throughput/architecture checks passed (72 in 38.54 s, one skipped). The public API and Loopflow checks passed. The scoped verifier passed in 1,097.788 s with 301 tests passed and six skipped. CUDA and device-wide matched timings remain open.

Pass 2 started at `19cb98ef2f87133721983ead9dc70544b7d3e547`. The scoped verifier passed in 707.524 s (283 passed, two skipped). The focused Torch readback, memory, timing and package-boundary checks passed in 155.90 s (72 passed, six skipped). Running with locked MLX 0.32.4 passed all 12 collection readback cases in 13.46 s and the Academy bfloat16 checkpoint case in 15.94 s. Pinned-pilot replay and vector accounting passed in 6.69 s. Ruff, the public API check and `git diff --check` passed.

The earlier two-batch receipt at `.runs/mtg693/deterministic/parity.json` matched 64 decisions and all saved tensors per arm, with zero completed games and zero optimizer steps. The longer run below supersedes it.

### Performance review

**The deterministic training trajectory matched.** Clean `5888c4fa2f` and `f71c8bc37` ran the same Gray Ogre recipe and seed 40902 for 24 iterations on Torch 2.15.0 CPU, with the same native extension (`5da14795ef06`) and lockfile (`987d796224f0`). Both completed their first two games at update 7 and took four Adam steps. Raw and EMA weights both changed from initialization. Update 8 collected 32 further decisions with the updated raw weights. Every matched save had byte-identical raw and EMA arrays, Adam moments and step tensors, per-parameter steps, host continuation and sampling RNG tensors. Across each run, all 768 sampled commands and their recorded state digests and annotations matched. The native walker verified all seven completed games and the two unfinished prefixes per arm. Final counts were 20 Adam steps and 32 optimizer exposures. A separate run of each arm also matched its own final tensors and RNGs.

The [comparison receipt](../.runs/mtg693/deterministic/trajectory/parity.json) identifies the source commits and all 24 save pairs by update and digest. From the repository root, `PYTHONPATH="$PWD" .venv/bin/python .runs/mtg693/deterministic/trajectory/compare.py` reads the retained saves and replays both arms. The retained-arm runs took 18.06 and 15.62 seconds, with peak RSS below 580 MB per arm. The comparison and replay took 16.02 seconds. These local runs measured deterministic behavior. Matched CUDA arena throughput, CUDA training update time, and playing strength remain unmeasured.

The verifier scoped to `f71c8bc37` selected no automated checks for the two scratch notes. `git diff --check` and the deferred L4 script's Bash syntax check passed.

The MTG-677 search receipt gives five whole-decision ratios per turn. Medians and ranges were 6.12× (5.90–6.67) on turn 3, 5.99× (5.55–6.20) on turn 6 and 5.08× (4.99–6.34) on turn 9. All three trace digest pairs matched. These measurements cover the earlier w64 search build. The single-arm CPU arena trace also matched its stored SHA-256 and replayed four games without mismatches. Its worker `performance.json` recorded 61.03 s of forward work over 312 calls, 23.3% of the 261.52 s wall time, with 2.48 rows/call. The deal's replay measurement was 60.50 s and overlaps play. Single-row host preparation had higher bucketed medians at both widths.

The original training metric blocks record 258.4 and 263.5 completed games/update on average over updates 2–11 at w64 and w384. Individual updates ranged from 38.69–57.27 s and 85.76–134.89 s respectively. The writers ran different builds on different hosts. Neither has an interleaved comparison arm. No paired training-seed strength results exist at equal updates or equal wall time.

Both staged checkpoint digests and the corpus digest match the frozen inputs. The L4 results directory contains only the rental-start listing. Keep arena execution padded at both widths pending the same-host trials below. For those trials, omit `--profile-inference` from timed repetitions and collect a separate diagnostic run per profile. The flag creates CUDA events and synchronizes the device on every forward. Use the ordinary replay-verified games/hour for adoption and the separately profiled worker clocks and transfer counts for attribution.

The implementation protects one arena optimization. Changes to learner math, scheduling, sampling distributions, precision, packing, and engine stepping have no supporting comparison here. If a checkpoint fails the arena correctness or throughput gate, retain its incumbent and record the result. A shared resource by itself earns no throughput claim.

**Decision pass 2 — advance with padded arena defaults.** Replaying the retained saves reproduced the full comparison receipt byte for byte, including the command and state trace digest `5971176e480122af4bb0764a1f3e73ad15e02ddfacea114cb684865d58f3ec22`. Both writer records identify the same host. The pinned-pilot replay and vector forward-accounting tests passed again. This closes pass 1's question about collection after an optimizer step for the w64 CPU reference. No local profile supports another implementation pass. The previous w64 CUDA search measurement stands on its own.

Hardware review still needs matched w64 and w384 arena runs, captured-row parity and interleaved w64 CUDA training updates. Use the frozen schedule below with the verified inputs under `.runs/mtg693/l4-stage/inputs/`. The staged `run.sh` still enables `--profile-inference` in timed arms. Use the plan's unprofiled timing loop and collect CUDA diagnostics separately. MLX compact parity remains deferred before adoption there. Paired-seed held-out strength comparisons at equal updates and equal wall time are both absent.

### Checkpoint projection review

Frozen evaluators bind the admitted layout once and reuse the device catalog for all profiles. The arena precision capture derives each singleton through the same resident projection as its recorded batch. On held-out deal 40900, leg 0, the w64 u1000 and w384 u800 compact host projections each had 90 object slots. Legal masks, live-token indexes and offsets, fp32 Torch CPU logits and critic values matched the backend preparation with the full catalog attached. This check covered one opening observation per checkpoint. The earlier transfer and timing receipts identify their original builds. Pin the current build separately for a new hardware comparison.

Seventeen distinct focused tests passed across arena capture and replay, resident cache eviction, pooled search, Torch collection, MLX bf16 inference and checkpoint compatibility. The public API snapshot and Ruff checks on the changed Python files passed.

### Publication review

The updated MTG-677 base includes the measured search path and the MTG-681 checkpoint-admission prerequisite. The PR applies shared inference on top of that base. The original comparison branch keeps the source used for the recorded measurements. [MTG-677 search measurements](../experiments/reports/search_sweep.md#cuda-forward-breakdown-and-compaction)

The parent's evaluation job failed because its experiment list omitted `search_sweep`. The candidate's discovery test passed, alongside the search-sweep and package boundary checks (58 passed, one skipped).

On a fresh native build of the initial publication stack, 21 focused tests passed across vector evaluation, Academy search, Torch and MLX collection, training run records and checkpoint compatibility. After syncing the updated parent, 14 focused tests passed with the retained extension for that engine source. The production arena loader opened both frozen checkpoints at their saved widths on each stack. The matched L4 runs remain deferred after the rental capacity failure.

MTG-677's champion search comparison used 256 rows per forward in both arms. The three sampled root offers matched and 476 of 120,080 simulated Command indices differed (0.396%). The sync retains that benchmark, its optional Command tracing and its published receipts. Its results describe search rollouts. [Champion search timings and traces](../experiments/reports/search_sweep.md#cuda-forward-breakdown-and-compaction)

## Fast device defaults (direction 2026-12-04)

Jack Heart asked for the simplest system that is fast by default, including
training, and to "fix your stuff and then see how 677s changes line up".
The earlier review decisions are in `scratch/direction.md` and the latest
direction is in steer `34f52a21-5d6a-4f0a-b2ec-de487bd2c6f9`. No new
rentals are needed.

**Pass 3 · `0b9815155`.** Fixed weights use one evaluator and device layout for scalar and vector evaluation, pooled search, and Academy, with explicit padded parity runs, signed critic clipping, and a boundary test.

Ten targeted checks passed in 25.78 s, covering device defaults, compact vs
padded Torch on CPU, retained effect rows, Scene in Academy, MLX bf16, search
and the shared forward boundary. Five more cases covering cache eviction,
vector counters, pooled search, and training attempt records passed in
244.25 s. The public API snapshot and Ruff passed. The mixed Scene/v11 test hit the test harness's 300 s limit during replay.
The scoped verifier from `d758d7de3` was interrupted after about six minutes
in the native rebuild under heavy shared-host load. The full replay and scoped
verification remain for CI. The current build has no new CUDA timings.

**Pass 4 · `93f99a668`.** Self-play derives its shapes from the device
(`self_play_shapes`: bucketed everywhere, live tokens on CUDA); `SelfPlay`
lost `bucketed_shapes`/`live_tokens` with a 0.4.0 reader that ignores them in
saved settings; attempts record `InferenceLayout.self_play`;
`admit_execution(device)` refuses an unavailable device before a run opens.
The saved `5888c4fa2f` reference no longer controls this build: the merged
engine (extension `d1ce1106fe66`, was `5da14795ef06`) grew the catalog, so
initial weights differ. Against a pre-pass arm (`379a0272f` archive, same
extension and lockfile `987d796224f0`), the 24-iteration CPU trajectory
matched byte for byte: all 24 saves' raw/EMA/Adam tensors, sampling RNG and
host continuation, 768 Commands (trace `d399da69bc69`), 7 replay-verified
games, 20 Adam steps (`.runs/mtg693/deterministic/trajectory/parity-c.json`,
`compare_c.py`). Public API check and package boundaries (53 in 336.8 s)
passed. Internal loader flags (`load_policy`, `create_policy`) remain: the
loop passes the derived shapes; fixed-weight inference never reads them.
PR #736's body still needs the live-path description at publication.

The MTG-677 sync at `13cf89d42` brings in per-decision rollout targets,
budget rounding after pruning and native step and encode timings from the
rollout profiler. Benchmark receipts bind the actual session layout and use
the same evaluator as regular Academy search. The parent report retains
search evidence and the parent's scratch plan remains at that revision.

## Pass 5: one table, no model flags, MLX compaction (direction 2026-12-04)

Jack Heart: "do mlx and everything else here".

1–2. **Built · `ab087a7ae`.** One table, `InferenceLayout.fastest(device, attention_on, rows=...)` (CUDA: bucketed + live tokens at every size; elsewhere bucketed iff `rows > 1`). `self_play_shapes`, `InferenceLayout.self_play` and the model flags are gone: `prepare`/`prepare_admitted`/`check_observation`/inference scopes take a layout (default: the device's one-row entry); the collection session carries the batched entry, `RolloutBatch.layout` records it, and learners, bootstrap and the combat probe prepare under it. `ActorCritic`/`load_checkpoint` keep deprecated, ignored keywords until 0.4.0. Parity takes the tested layout against an explicit PADDED reference. Evaluators still bind the one-row entry (no CPU batched-eval measurement; see questions). The 24-iteration CPU trajectory matched a same-extension `HEAD` archive byte for byte (24 saves, 768 commands, trace `b852096a0cc5`; `.runs/mtg693/deterministic/trajectory/parity-d.json`, `compare_d.py`, arms H/D). The pass-4 arm C no longer matches initial weights: the Crimson Vow merge grew the catalog. Focused checks passed (≈190 tests across layout table, live tokens, buckets, decision memory, combat probe, MLX, boundaries); `test_policy_architecture_matches_torch_forward_gradients_and_step[attention-off]` fails at fixture `ModelConfig` validation (qk-norm requires attention), before any preparation.
   Scoped verifier from `ac22863a9`: 620 passed, 10 skipped, 8 failed in 37.5 min. Six `test_decision_memory` binding cases call `NameCandidateEncoder.public_definitions` without its required `bucketed` keyword (pre-existing; neither file changed here), the attention-off fixture above, and `test_mlx_local_evaluation_and_verification[256]` hit its 240 s subprocess timeout under host load.
3. **MLX compaction: measured, table unchanged.** MLX already had live-token attention (`CompactAttention`) and bucketed shapes; only the table entry was open. On captured self-play rows (w64 and w160, one attention layer, ≤16-row collection, 64-row learner; peak RSS 1.3 GB) every layout passed float32 parity against PADDED, and live tokens were within ±6% of the batched entry with no consistent direction (both 2.2–4.1× faster than padded). The MLX entry keeps trimmed columns. Numbers: `experiments/reports/eval_throughput.md#mlx-layouts-on-m4-max-mtg-693`; scripts and receipts `.runs/mtg693/mlx-compact/`. Untested: recipe-size MLX (l8, hundreds of streams). Finding outside this pass: in bf16 at w160 the bucketed learner loss (table batched entry and live tokens alike) misses the 0.01 parity gate at 0.031, while unbucketed passes at 0.0083; logits and values pass everywhere. The parity CLI test asserts no failures only in float32.
4. **PR #736 body: written** at `scratch/pr-body.md` and applied to the PR.

### Compiled CUDA evaluation (steer from MTG-689, 2026-12-04)

MTG-689 (PR #738, open) compiles `ActorCritic._forward_distribution_body` with Inductor (`dynamic=True`) for CUDA training: 2.3–2.7× L4 inference at w64l4–w512l12; cold compile ~150–200 s. For CUDA evaluation, keep short single-checkpoint runs, MPS and CPU eager. For multi-checkpoint tournaments and large (25M+) evaluations, `PolicyEvaluator` should reuse one compiled shell per architecture, swapping weights in place (`load_policy_arrays` plus program recache) and/or sharing `TORCHINDUCTOR_CACHE_DIR`, for an expected ~1.7–2× CUDA evaluation gain. Blocked on #738 landing (no `manabot/backends/torch/compile.py` here); build it as a follow-up on the shared evaluator, not in this PR.

5. **Compiled Torch is one switch (see direction.md).** Training and evaluation share the compiled forward, so turning on `torch.compile` for evaluation means setting one bit (`compiled: bool` on `InferenceExecution`/`load_evaluator`, default off). The bit uses the same compile helper as training (MTG-689's `manabot/backends/torch/compile.py`, PR #738) and does not grow a second wrapper. Whichever of #736 and #738 lands second wires it up. #738 also adds a two-tier portable Inductor cache (`manabot/backends/torch/compile_cache.py`, R2 then `~/.cache/manabot/torch-compile/`) behind `ActorCritic._compile_forward`; the evaluation bit calls that same entry so every CUDA inference path shares the cache. Large Etude evaluations of big runs set it. Keep the design open to reusing one compiled model per architecture across checkpoints.

## Pass 6: MLX bf16 bucketed loss gap (direction 2026-12-04)

**Built · `aab60a701`.** Verifier from `2c4666368`: 242 passed in 33.7 s. The gap was not a bug. Over 48 w160 minibatches the bf16 padded layout misses the old 0.01 gate by more (0.154) than the batched entry does (0.052). All of the difference is in the critic term (bf16 outputs within the value gate); the policy term agrees to 1e-4. Loss arithmetic (MLX's loss against the float32 objective on MLX's own outputs) is ≤1.8e-5. Parity now divides loss differences by |policy|+|critic| and gates loss arithmetic at 0.1% in both dtypes. Bf16 reports the end-to-end loss. Finding outside this pass: the bf16 full-gradient cosine fails on near-zero-gradient minibatches for every layout (see questions). Report: `eval_throughput.md#mlx-bfloat16-learner-loss-mtg-693`; receipts `.runs/mtg693/mlx-bf16-loss/`.

## Pass 7: gradient gate, then deliver (direction 2026-12-04)

1. **Built · `7aaf24010`.** Bf16 gates each minibatch's full-gradient error norm at 0.15 of max(own, median reference norm); cosines are reported. On w160 minibatches 0–44, the clean run passes (worst 0.090, minibatch 44 at 0.020/0.022). Scaling MLX's objective-input gradients by 0.8 fails 26 of 45 minibatches, with logits, values and arithmetic passing. The padded-leak injection is a no-op because the forward puts padded logits 1e8 below the legal maximum. A policy-only scale is too small to see next to the critic term. Report: `eval_throughput.md#mlx-bfloat16-learner-loss-mtg-693`; receipts `.runs/mtg693/mlx-grad-gate/`.
2. **Deferred to #738** (still open; no compile helper on this branch). Compiled Torch is on by default for CUDA evaluation, now that MTG-689 shares the compile cache. MTG-689's helper is not on this branch: leave a `compiled` bit on `load_evaluator`/`InferenceExecution` only if that is trivial here, and otherwise #738 wires it at `load_evaluator`, defaulting to on for CUDA, after #736 lands.
3. Then deliver.

## Pass 8: land on main with compile on (2026-12-04)

**Built · `bcc93a4b2` + merge `7732689c1`.** Synced onto main (#723, #738 merged). `load_evaluator(compiled=True)` turns on `ActorCritic._compile_forward` (shared compile cache, no second wrapper) on CUDA only and records it in `InferenceExecution.compiled`; `agent_loader` keeps no separate compile path. `tests/model/test_torch_compile_cache.py` + `test_torch_compile.py` pass (13 in 91 s, including CPU-off and simulated-CUDA selection); public API and Ruff pass.

**Decision pass 1 (after pass 8) — advance.** All planned passes are built. Deferred to CI/review: full suites, matched CUDA training updates, recipe-size MLX, paired-seed strength.

## Delete — do not maintain

- The arena-only padded projection in `manabot/eval/agents.py` and per-caller reconstruction of an already admitted policy's execution settings.
- Duplicated transfer/forward/mask/timing code in search, arena and training where the resource supplies it. Preserve existing fast logits-only execution and training's single grouped readback in the replacement.
- Ad hoc internal shape and attention switches when `InferenceLayout` supplies the choices. Preserve the published entry points and the spelling of frozen settings.

## Frozen L4 comparison

Before timing, checkpoint admission and the incumbent game traces must agree between the pinned pre-change revision and the comparison build's arena profile. Time A with that arena profile and B with the compact profile on the same instrumented build. Freeze both source SHAs, the shared Rust release extension SHA, lockfile, Python/Torch/CUDA/driver versions, device UUID and engine catalog/column identities. Use one rental for the original trace control and both timed profiles. Capture the host fields corresponding to `TrainingRun.host` (CPU model, affinity/schedulable CPUs, quota and RAM), machine ID, host load and worker RSS. If L4 capacity fails, run the complete comparison on one fallback CUDA host. A cold startup, cache hit or a different rental cannot replace a matched arm.

| Checkpoint | Original writer and bytes (SHA-256) | CUDA precision | Saved input |
|---|---|---|---|
| `tla_trophies_floor/tau-x2@40902`, raw u1000, w64l2, 4×16 | `91c601eb30` · `e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd` | float32 | v11, catalog, 512 facts |
| `tla_fdn_champion/w384l8@65501`, raw u800, w384l8, 6×64 | `0625cde56f` · `07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b` | bf16 | v11, catalog, 2,048 facts |

For both: 128 cards/player, 96 permanents/player, 64 policy slots with first-legal overflow, 2 focus objects and 32 events. The saved checkpoint digest binds its exact naming vocabulary, columns, readings and arrays. Held-out trophy corpus SHA-256 is `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`. Use the same heuristic revision, first 128 disjoint pool pairs (seeds 40900–41027), four crossed legs each, 512 replay-verified games per arm. No packed seeds. Use four independent vector workers, 64 slots, two replay threads each and one Torch thread. This is the fastest recorded L4 w384 vector configuration (29,945 games/hour on seeded weights, 16 vCPUs). The report has no measured incumbent worker optimum on either of these exact checkpoint files. Its w160 number times a different policy and excludes load. Neither historical number is a control. See [evaluation throughput](../experiments/reports/eval_throughput.md).

Use the maintained `experiments.eval_throughput` entry point named in the Task. `manabot.eval.serving_benchmark` and `BenchmarkPlan` were removed in `e1f5bb94ed`. The table and command here predeclare the equivalent comparison. Ordinary arena receipts include replay evidence; retain each arm's full output directory, including `summary.json`, `rows.json`, `performance.json` where emitted, traces and both Flame panels. The vector CLI emits worker-local `time/*` phases and transfer counters in `performance.json` with `--profile-inference`. Preserve worker clocks in the Flame panels so they are interpreted as overlapping intervals.

**L4 attempt, 2026-12-04.** The verified checkpoints and corpus, the two pinned sources (`5888c4fa2f` and `2292aec27`), and the comparison commands were staged under `.runs/mtg693/l4-stage/` and on the Etude controller. The controller quoted an L4 with 16 vCPUs and 32 GB at USD 0.69/hour at 00:52 UTC. The one-hour request used `--max-usd 2.99`. Etude lists `exp73-layout-gpu-101d6f4068f4` as unavailable with nothing rented. Etude's session journal identifies a missing controller `R2_API_TOKEN`. Storage preparation stopped before RunPod received a rental request, deferring both arena arms, their captured-row CUDA parity, and matched training timings. Padded arena execution is the default.

**CUDA arena retry, 2026-12-04.** The preceding pass (`38a547726`) verified checkpoint admission after syncing the search base. Its CUDA evidence still ends at the unsuccessful rental. Both staged checkpoint files and the corpus match the frozen hashes. At 03:52 UTC Etude quoted the RunPod L4 at USD 0.69/hour and the RTX 4090 at USD 0.89/hour, both with at least 16 vCPUs and 32 GB RAM. Use `exp73-layout-gpu-4090` if `exp73-layout-gpu` cannot allocate. The command-scoped controller environment needs the Doppler `R2_API_TOKEN` for Etude's storage grant. The read-only quote used `doppler run -p etude -c prd -- doppler run -p manabot -c prd -- python3 .runs/mtg693/l4-stage/controller.py availability <template> --timeout 15`.

After sync at `ea4d92452`, the verified checkpoint and corpus files matched again. Five requests made before correcting the controller handoff ended in Etude storage preparation with nothing rented. With the token passed from Doppler, `exp73-layout-gpu-2f2363ddc1c4` acquired an L4, but the mapped SSH port refused connections. Etude delivered the digest-verified staged archive through its job relay. That job (`mtg693/l4-vector-profiles@0`) stopped at host capture because the worker lacked cgroup v2's `cpu.max`; no games ran. Etude confirmed the rental deleted at 04:22 UTC, with estimated cost USD 0.09. The retry reads CPU quota files from either cgroup hierarchy.

Run the arena schedule below under `etude rent <template> --hours 1 --max-usd 3`, keeping cumulative Task spend within USD 3. Run `etude terminate "$MACHINE"` after the job and verify release with `etude machines` even on failure. Use the staged runner for setup and replace its timed loop and comparison gates with this schedule. Finish and retain the arena comparison before considering the deferred CUDA training checks.

On the prepared worker, set `BASE` and `CANDIDATE` to absolute paths to those locked source environments, and `INPUTS` and `RESULTS` to absolute directories. Stage both policies in `INPUTS` under the filenames below and the verified corpus at each checkout's manifest path. Execute in Bash:

```bash
set -eu
cd "$INPUTS"
sha256sum -c <<'SHA'
e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd  00001000-raw.safetensors
07581df36235ce7ce25735521ae7c09be7d709f84ec38f9413eb55bbaf1b929b  00000800-raw.safetensors
SHA
mkdir -p "$RESULTS"
for arm in "$BASE" "$CANDIDATE"; do
  (cd "$arm" && git rev-parse HEAD && sha256sum uv.lock &&
    uv run --no-sync python -c 'import hashlib, managym._managym as m; print(hashlib.file_digest(open(m.__file__, "rb"), "sha256").hexdigest())')
done > "$RESULTS/builds.txt"
(
  lscpu
  taskset -pc $$
  cat /proc/meminfo
  for file in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu/cpu.cfs_{quota,period}_us; do
    if [ -f "$file" ]; then
      printf '%s\n' "$file"
      cat "$file"
    fi
  done
  nvidia-smi -q
) > "$RESULTS/host.txt"

probe() {
  local arm=$1 size=$2 order=$3
  shift 3
  local profile=arena checkpoint=00001000-raw.safetensors precision=float32
  if [ "$arm" = B ]; then profile=compact; fi
  if [ "$size" = w384 ]; then checkpoint=00000800-raw.safetensors; precision=bf16; fi
  (cd "$CANDIDATE" && OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --no-sync python -m experiments.eval_throughput \
    --device cuda --runner vector --slots 64 --replay-workers 2 --workers 4 \
    --inference-profile "$profile" "$@" \
    --deals 128 --precision "$precision" --checkpoint "$INPUTS/$checkpoint" \
    --output-dir "$RESULTS/$size-$order-$arm")
}
for size in w64 w384; do
  probe A "$size" warm
  probe B "$size" warm
  order=0
  for arm in A B B A A B; do
    order=$((order + 1))
    probe "$arm" "$size" "$order"
  done
done
for size in w64 w384; do
  probe A "$size" diagnostic --profile-inference
  probe B "$size" diagnostic --profile-inference
done
```

Before timing, run the same deal schedule from `BASE` with the original CLI and compare its retained commands with the warm arena run. Warm runs prime the host and are excluded. Each invocation opens fresh workers, so reported end-to-end seconds still include worker startup and loading. Pair samples (1,2), (3,4), (5,6), reversing the second pair. For each model report all three paired ratios and their median, absolute games/hour, play-only rate and load time. Use the separate diagnostic runs for calls/rows per forward and their distribution, prepared/transfer bytes and the nested forward clocks. For correctness, join every replay-verified leg by deal seed, deck order and seat. Record Command digests and the first divergence. Give the Command mismatch rate with its denominator on aligned decisions, the fraction of games with divergent Commands and the fraction with different outcomes. Once a game's states diverge, report the rest of that game as divergent rather than counting Commands at unrelated states as direct comparisons. Repeat A if decisions diverge and report the paired change in win, draw and loss outcomes by deal alongside A/A variation. Use captured real rows for legal logits and critic values with the existing parity gates (max absolute differences 1e-4 / 1e-4 at fp32, 1e-3 / 1e-2 at bf16). Complete both timing arms even if bf16 produces Command differences. Promote the compact CUDA arena profile only if replay verifies, its throughput gain separates from drift and paired outcomes agree within the measured variation. Record the resolved profile in results.

### Completed CUDA evaluation comparison

The [evaluation throughput report](../experiments/reports/eval_throughput.md#trained-tla-checkpoints-on-runpod-l4-mtg-693)
holds the timings, paired outcomes, precision controls, Flame panels, Etude
addresses and archive digests. Verified archives and recalculated comparisons
are under `.runs/mtg693/l4-relay-results/` and `.runs/mtg693/l4-relay-diagnostics/`.

All 1,536 timed deal traces matched their recorded SHA-256. Joining by seed,
recorded leg, ordered decks, seat and player sampling seeds reproduced
`comparison-recheck.json` byte for byte. The stream number identifies a
worker slot and can differ across runs. All 6,144 timed games reached a
terminal result and passed replay. Within each width, all six timed arms
matched on checkpoint registration, heuristic, observation capacities, native
build and execution limits. Both Etude archive digests verified, both SVG
panels parsed, and the trace analysis checked matching and divergent prefixes.

The timed per-deal `performance.json` replay spans covered a median 66.4%
of w64 padded wall time and 71.7% compact. Champion coverage was 30.1%
padded and 63.7% compact. These are unions of same-host intervals during
which at least one replay was active. Replay overlaps play. This evaluation
benchmark supplies no evaluation share of a training update. Interleaved
CUDA training updates, MLX compact parity and paired-seed strength at
equal updates and equal wall time remain unmeasured.

The compression pass checked all 60 combinations of recorded profile, backend,
device and attention setting against `fc4a576fe9`. All resolved layouts
matched. Focused checks passed for vector replay and counters, mixed-precision
batching, CPU search parity, rollout timing, and training attempt metadata.
The MLX bf16 Academy forward and the one-row WDL collection check passed
with locked MLX 0.32.4.

The publication sync brought in MTG-677's Scene base at `4866b0d8f`. Mixed
Scene and v11 matches passed scalar/vector Command replay parity. The Torch
Scene collector passed its update and resume checks, and MLX bf16 Academy
inference and grouped collection passed with MLX 0.32.4. Both recorded CUDA
benchmark checkpoints admitted on CPU at their saved widths. The L4 timings
and trace comparisons describe the pinned build in the report.

## Focused checks

```bash
uv run pytest -q tests/eval/test_eval_throughput.py tests/eval/test_vector_eval.py \
  tests/academy/test_search_baseline.py tests/semantic/test_policy_search.py \
  tests/training/test_collection.py tests/training/test_collection_readback.py \
  tests/model/test_pinned_pilot.py tests/test_package_boundaries.py
uv run python scripts/public_api.py check
uv run --extra mlx python -m manabot.backends.parity "$CHECKPOINT" --capture "$CAPTURE" \
  --backend mlx --device gpu --precision "$PARITY_PRECISION" --bucketed \
  --minibatches 1 --collection 1 --json "$RESULTS/mlx-$SIZE.json"
```

Use task-width captures and `PARITY_PRECISION=float32` for w64 or `bfloat16` for w384. Compare the production compact path on those same observations as well: the existing parity CLI's bucket flag alone does not prove a new resource was exercised. Keep laptop checks bounded to small captures.

For the collection conversion, run a fixed w64 check on the same CUDA host with a zero-argument recipe adapter (the benchmark requires one). Materialize the existing `experiments.tla_trophies.settings` for `Config(updates=3, threads=2, streams=256, rows=512, checkpoint_every=1, device="cuda")`, and apply the tau-x2 recipe's recorded `reference_forward_kl=0.0, tau_scale=0.1` to its learning config. Freeze that fully resolved recipe and roster once for both arms under module `mtg693_recipe`, callable `build`. This checks the collection change on a declared workload; the historical checkpoint writers remain frozen. Generate the shared input on A once after verifying the corpus, then use it from each revision:

```bash
(cd "$BASE" && uv run --no-sync python - "$INPUTS/settings.json" <<'PYTHON'
from pathlib import Path
import sys
from experiments.tla_trophies import Config, settings

base = settings(Config(updates=3, threads=2, streams=256, rows=512,
                       checkpoint_every=1, device="cuda"))
learning = base.learning.model_copy(update={"reference_forward_kl": 0.0, "tau_scale": 0.1})
Path(sys.argv[1]).write_text(base.model_copy(update={"learning": learning}).model_dump_json())
PYTHON
)
cat > "$INPUTS/mtg693_recipe.py" <<'PYTHON'
from pathlib import Path
from manabot.training.loops.self_play import SelfPlay

def build() -> SelfPlay:
    return SelfPlay.model_validate_json(Path(__file__).with_name("settings.json").read_bytes())
PYTHON
```

In each prepared revision use:

```bash
PYTHONPATH="$INPUTS:${PYTHONPATH:-}" uv run --no-sync python scripts/bench_training_update.py \
  --recipe mtg693_recipe:build --seed 40902 --streams 256 --device cuda --updates 3 \
  --json "$RESULTS/training-$ARM-$REPEAT.json"
```

Use update 1 for warmup and compare 2–3 at matched ordinals in alternating A/B, B/A order if budget permits. The bench deletes its temporary Etude run, so capture raw/EMA states, Adam tensors, RNG and sampled-game digests before cleanup or use the same settings in a retained `etude train` for the behavioral check. Preserve raw and EMA comparisons regardless of which weights the recipe publishes. Read deltas of idle slots, actual forward calls and rows/call, and separate collection and learner clocks. Require exact digests on a deterministic reference; if CUDA repeats diverge, retain A/A variation and the deterministic check before claiming preservation. No new training throughput, change in learning quality or MLX speedup is established here.

**Decision pass 1 (after pass 5) — iterate.** Pass 5's "pre-existing" verifier
failures are this branch's: it made `NameCandidateEncoder.public_definitions`
take a required `bucketed` keyword (`manabot/backends/torch/name_candidates.py`)
without converting test callers (`tests/model/test_decision_memory.py:502,638`,
`tests/belief/test_hand_prediction.py:235`, `tests/env/test_library_knowledge_rows.py:158`,
`tests/model/test_stream_balance.py:82`), and the attention-off case of
`tests/model/test_mlx_backend.py::test_policy_architecture_matches_torch_forward_gradients_and_step`
sits in a file this branch rewrote. Next pass: fix those callers and the
fixture, rerun the five files, and rerun the MLX 256-row evaluation test alone.
No new rentals.

**Decision pass 2 — advance.** Test callers now pass `bucketed=<prepared>.bucket_needs is not None`
and the MLX attention-off fixture sets `attention_qk_norm=False`; the five files pass
(168 passed, 351 s). Public API check passes. `test_mlx_local_evaluation_and_verification[256]`
alone hit its 240 s deadline again at load average ~30 (it printed its score before the
deadline); deferred to CI rather than raising the deadline. PR #738 is still open, so the
compiled-evaluation bit (item 5) waits for whichever PR lands second.

**Decision pass 1 (after pass 7) — advance.** Pass 7 set out to gate bf16 gradients, wire the compiled bit if trivial, then deliver. The error-norm gate landed (`7aaf24010`) and was checked against clean (worst 0.090 < 0.15) and injected-bug runs (0.8 gradient scale fails 26 of 45 minibatches); `tests/training/test_update_backends.py` passes (16 in 54.5 s). PR #738 is still open, so the compiled-evaluation bit stays with whichever PR lands second. No profile names another local bottleneck. Deferred: matched CUDA training updates, recipe-size MLX, paired-seed strength, and the narrow bf16 gradient margin (questions.md).
