# MTG-677: High-Throughput Batched Neural Search & Ataraxos Parameter Sweep

## Performance pass (2026-12-03)

The active comparison measures latency for one completed search decision on
the developer M4 Max. It uses the existing search sweep and the hosted TLA
Trophies w64l2 checkpoint at update 1000 (`e99899b91d7a20a86…`), with its saved
v11 layout, catalog and readings. The training update-time receipts cover
different recipes and hosts. They supply comparison guidance but cannot
attribute this search's phases. This workload has no learner or collection
idle-stream clock. The old `manabot.eval.serving_benchmark` was removed in
`e1f5bb94e`. The maintained search-sweep entry points exercise the actual
Academy evaluator and native rollout for this measurement.

`317efd796`, release engine built from that checkout (`2cdf2ce53a8b…`),
host `777ef3ad3790` (Mac16,5, 16 CPU cores, 128 GiB, macOS 26.7.4),
MLX 0.32.4 float32, NumPy 2.4.2, eight native threads, 1,024 rows per
forward. Fixed open-deck UR Lessons versus GW Allies deal 42, first decision
with 2–8 offers on turns 3, 6 and 9 (4, 2 and 3 offers respectively), all
legal offers, depth 12. One excluded 2-world, 2-ply warmup per position,
then budget orders 16/128/512, 512/128/16 and 128/16/512, yielding nine
timings at each budget. One-minute host load was 10.81 → 9.13 without
induced load. The small reading peaked at 0.57 GiB RSS. The largest
historical local reading (512 worlds, depth 40) peaked at 6.29 GiB and the
host had about 47 GiB free before running this depth-12 panel. This panel
peaked at 3.11 GiB RSS.

| Worlds | Root rollouts | Wall median (range), ms | Buffered step / load | Encoding | Preparation and checks | Synchronized forward | Other rollout | Forwards × mean rows (median) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 32–64 | 68 (58–84) | 6.5 | 1.2 | 7.7 | 48.9 | 5.0 | 12 × 48 |
| 128 | 256–512 | 329 (218–425) | 26.7 | 8.9 | 46.1 | 211.7 | 34.5 | 12 × 384 |
| 512 | 1,024–2,048 | 1,253 (827–1,624) | 63.2 | 33.7 | 173.6 | 820.4 | 155.0 | 24 × 1,024 |

Each phase column has its own median. The
buffered encoding timer estimates parallel wall time from per-writer time.
The step/load column includes native observation construction, publication and
packing outside that estimate. Preparation subtracts the nested synchronous
forward from evaluator time. Forward includes MLX graph construction,
synchronization, result readback and masking. Other includes branch setup,
Python scheduling, packed gathers, normalization, sampling and tape writes.
World materialization is outside rollout wall (median 1.9, 13.8 and 54.0 ms),
as is the root policy read. The forward accounts for 66–70% of median matched
rollout time, and preparation plus checks for 11–14%. Repeated float32 leaf
tapes differed by at most `5.1e-7`; each run verified the live root was
unchanged. This measures one deal and three positions and supplies no CUDA
latency, training-throughput or strength estimate.

The separate turn-6, 128-world Python profile assigns 113 ms of 272 ms to
`MLXActorCritic.evaluate` self time, 32 ms to native `_PolicyInput.prepare`,
24 ms to MLX feature conversions and 11 ms cumulative to legal softmax.
The synchronized forward is the largest measured phase. Its GPU kernel
breakdown remains unknown. In an ABBA probe, precomputing the normalized
definition table and base name cumulative sums left all nine sampled Command
traces identical. The forward timing changed direction across positions; the
large turn-9 difference was isolated. Reject this cache as a speed slice. A
second probe hit `Cannot import a CPU array without a copy` on the real
prepared fact mask when replacing MLX feature conversion with DLPack
`copy=False`. It stopped during warmup and yielded no comparable timing.

Receipts in this checkout are `.runs/search-profile/performance.json`,
`performance.prof`, `small.json` and `cache-probe.json` in the same directory.
The first keeps the release extension and vocabulary digests, forward row
counts and per-position value digests. The retained incumbent sweep is
`experiments/data/search_sweep/laptop-throughput.jsonl`. It uses an earlier
engine build and only times the whole evaluator, so use it for context.

### One software slice

Batch the legal softmax in `managym.search.policy_probabilities` by native
legal-offer count. Compute the same float64 operations within each row and
scatter back in frontier order, keeping the existing per-branch RNG draws.
On identical captured MLX logits, the probe matched every probability bit
and took less time in all 36 paired normalization readings. Median totals
over the depth-12 frontiers were 4.38 → 1.08 ms at 16 worlds,
49.73 → 3.39 ms at 128 and 300.16 → 14.41 ms at 512. The isolated replay
ran under elevated host load. Its absolute values cannot be subtracted
from the earlier rollout wall times. See `softmax-replay.json`.

With the same checkpoint, worlds, plies and forward composition, the
end-to-end prototype matched all nine sampled Command traces. The maximum
leaf-tape difference was `5.1e-7`, within the repeated baseline's observed
variation. Across six matched pairs per budget, median time savings were
9.8%, 4.6% and 8.9%, respectively, with pairs favoring both arms at each
budget on the shared host. The 128- and 512-world pairs consistently saved
time outside the timed native and evaluator phases. See `softmax-probe.json`.
The paired elapsed times support a candidate slice and need a fresh
whole-rollout comparison before adoption. Recheck at least three interleaved
repeats per budget and position on the same laptop, aiming for a repeatable
rollout median improvement of at least 3% at 128 and 512 worlds with no more
than 3% regression at 16. Revert the slice if a clean comparison misses that
bar. Leave GPU layer changes unplanned pending a narrower forward profile.

**Delete — do not maintain**

- Replace the per-row normalization loop in `policy_probabilities` with one
  normalization path for scalar roots and batched frontiers.

**Focused checks**

- Compare probability arrays bitwise with the original for mixed legal counts,
  one legal action, legal `-inf`, masked suffixes and smaller but otherwise
  identical frontiers. Reject rows without support, invalid legal counts, NaN and
  positive infinity with the existing errors. Preserve exact CPU rollouts and
  native action order. For matched MLX frontiers require identical Command
  traces and maximum signed-leaf absolute difference at most `1e-6`.
- Hold the checkpoint, v11 capacities, precision, sampler, legal action sets,
  forward shapes and branch RNG fixed. When rerunning after sync, build and
  remeasure the post-sync reference before the candidate if engine or policy
  source changed. Retain separate receipts and compare paired samples.

```sh
checkpoint="$HOME/.cache/manabot/sha256/e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd.safetensors"
VIRTUAL_ENV="$PWD/.venv" UV_NO_SYNC=1 uv run maturin develop --release \
  --manifest-path managym/Cargo.toml --features python
MANABOT_EVAL_DEVICE=mlx .venv/bin/python .runs/search-profile/measure.py \
  "$checkpoint" .runs/search-profile/performance.json --profile
MANABOT_EVAL_DEVICE=mlx .venv/bin/python .runs/search-profile/probe.py \
  "$checkpoint" .runs/search-profile/softmax-probe.json --probe softmax
MANABOT_EVAL_DEVICE=mlx .venv/bin/python .runs/search-profile/softmax_replay.py \
  "$checkpoint" .runs/search-profile/softmax-replay.json
.venv/bin/python -m pytest -q tests/sim/test_rollout_values.py \
  tests/semantic/test_policy_search.py tests/eval/test_search_sweep.py \
  tests/eval/test_vector_eval.py::test_local_update_pools_waiting_paired_legs \
  tests/academy/test_search_baseline.py
```

The local drivers compose `experiments.search_sweep` and keep the captured data
in `.runs/`. The maintained command below reproduces the phase timings if the
local drivers are unavailable. The drivers add trace and host metadata.

```sh
MANABOT_EVAL_DEVICE=mlx .venv/bin/python -m experiments.search_sweep throughput \
  --checkpoint "$checkpoint" --seeds 42 --turns 3 6 9 --depth 12 --threads 8 \
  --worlds 16 128 512 512 128 16 128 16 512
```

## User-visible outcome

Neural local search scales from 4–16 single-threaded CPU worlds (0.9–3.5 s/decision in [`experiments/reports/search-mirror.md`](../experiments/reports/search-mirror.md)) to 64–1,000+ worlds through **one** framework-free rollout loop: parallel Rust branch stepping (`VectorEnv`) plus one batched MLX bf16 / CUDA bf16 forward per ply. Academy and the arena search call the same loop. People see:
- **Academy Play / Watch (and MTG-373's Belief Lab):** on the M4 Max, search computes a 16-world probe in `<1.0 s` and a refined 64–128-world answer in `~2–4 s`; Academy shows the final stage, and the probe stands if the deadline hits after it (streaming both stages is MTG-373).
- **Paired-deal evaluation:** search seats run inside Etude's existing `play_pairings` arena, pooling every waiting search root into one forward per ply.
- **Speed-strength frontier:** [`experiments/reports/search_sweep.md`](../experiments/reports/search_sweep.md) measures laptop latency, scores every smaller budget offline from one largest-budget pass, plays paired deals for two or three finalists on a rented GPU, recommends the Academy laptop preset and a high-budget GPU preset, and answers whether Academy needs remote GPU serving.

## Done when

From [`.lf/wave/belief-and-search/GOAL.md`](../.lf/wave/belief-and-search/GOAL.md) and the MTG-677 brief, corrected by the concept review (2026-12-03):
1. `managym.search.rollout_values` is the only search rollout loop: parallel `VectorEnv` stepping, one packed `ObservationBatch` and one `evaluate` call per ply, per-ply hashing off the hot path. `search_decision` (Academy) and `LocalUpdateTeacher.search` compact evidence both call it; the scalar `evaluate(view)`/`fork` loop and manabot's copy of `regularized_update` are gone. v3 full-evidence receipts keep `SelectedBranchRuntime(audit=True)` as the one deliberate second path.
2. Budgeting is `prior_floor` (one action left → play it, no rollouts) and staged worlds (probe, then the rest), as internal function arguments with measured defaults. Each stage yields a complete `SearchDecision`; a deadline after the probe keeps the last finished stage, a deadline before it fails as today. Deterministic tests cover both, and threads=1 vs threads=8 identity.
3. Worlds go in: the loop takes worlds plus weights from any existing sampler (`determinize`, `materialize_sampled_hand`, `BeliefSpace.materialize`, `hypothesized_worlds` with `DeckSample.weight`). A test feeds `hypothesized_worlds` output through `rollout_values`. A closed-decklist search player kind (`manabot/sim/registration.py:402` refuses it) is MTG-641's outcome, not this Task's.
4. `BaselineSession` loads on the best device/precision once (MLX bf16 / CUDA bf16 / CPU f32, `MANABOT_EVAL_DEVICE` honoured) and its recorded identity names backend and precision (`runner_identity` today says `torch/<version>` unconditionally). Receipts carry the searched action set, so Watch can show "not searched" for a pruned action.
5. Cross-game pooling: a search seat in `manabot.eval.vector.play_pairings` passes every waiting root to one `rollout_values` call per ply; paired legs, replay verification and intervals stay Etude's.
6. `experiments/reports/search_sweep.md` publishes laptop latency/throughput, CUDA throughput, the offline prefix scoring, finalists' paired-deal strength (question, prediction, refutation and cost cap committed before scoring), both presets and the remote-serving answer.

## Demo

```bash
uv run --extra mlx python -m experiments.search_sweep demo \
  --checkpoint ~/.cache/manabot/sha256/e99899b91d7a20a86ff69645dc094eb475894afb491b9eee5d08f84506a20bbd.safetensors \
  --probe-worlds 16 --worlds 128 --depth 12 --prior-floor 0.01
# probe stage: actions, prior, Q ± paired SE, target, elapsed <1 s
# refined stage: same at 128 worlds, steps/s, phase timings
# live Env state_digest unchanged; exact thread parity checked on CPU
```

## Acceptance check

```bash
uv run --extra mlx pytest tests/sim/test_rollout_values.py tests/sim/test_local_update.py \
  tests/semantic/test_policy_search.py tests/academy/test_search_baseline.py \
  tests/academy/test_policy_search_play.py tests/env/test_vector_snapshot_slots.py \
  tests/eval/test_vector_eval.py::test_local_update_pools_waiting_paired_legs \
  tests/test_package_boundaries.py tests/test_public_api_contract.py -q
uv run python scripts/public_api.py check
```

---

## De-risking findings (measured on M4 Max before coding)

1. **`managym.VectorEnv` already achieves 130k–271k parallel steps/sec with `std::thread::scope` + `PackedWriters` — no `rayon` crate needed.**
   Probed on this 16-core M4 Max on a real turn-3 TLA game (`ur_lessons` vs `gw_allies`, 4 actions) via `SlotLoad.snapshot` + `RestoreOptions.determinize(..., forced_first_action=...)` + 10 plies of `step_into_buffers`:
   - `B = 64, threads = 8`: load `1.00 ms`, 10-ply step+encode `4.96 ms` (**129,151 steps/s**)
   - `B = 256, threads = 8`: load `3.50 ms`, 10-ply step+encode `14.34 ms` (**178,564 steps/s**)
   - `B = 512, threads = 12`: load `6.41 ms`, 10-ply step+encode `18.87 ms` (**271,279 steps/s**)
   - `B = 1024, threads = 8`: load `13.50 ms`, 10-ply step+encode `48.56 ms` (**210,880 steps/s**)
   Slot ordering and packed payloads are already deterministic across thread counts (`tests/env/test_vector_snapshot_slots.py:test_threaded_packed_vector_preserves_slot_order_and_payload`).

2. **Three tiny `VectorEnv` / `GameSnapshot` gaps found by probing:**
   - Calling `load_slots_into_buffers` on a fresh `VectorEnv` without a prior `reset_all` currently fails with `"vector env must be reset before step"` (`managym/src/agent/vector_env/slots.rs:237` -> `validate_ready_for_step()`). Fix: allow pure `SlotLoad::Snapshot` loads without `player_configs`, checking per-slot `SlotState` in `validate_step` instead of requiring `player_configs` when every stepped slot is `Playing`.
   - Reading terminal winners from `VectorEnv` currently requires `get_last_info()` (allocating `N` Python dicts per ply). Fix: add `VectorEnv.winner_indices() -> list[int]` (`-1` when unset/non-terminal/draw, `0`/`1` when winner), mirroring `current_agent_indices()`.
   - `GameSnapshot.compatible()` (`managym/src/agent/env/snapshot.rs:302`) requires exact `(skip_trivial, decision_memory_enabled, decision_memory_include_own)` match, but `PyGameSnapshot` (`managym/src/python/snapshot_bindings.rs`) does not yet expose those booleans. Fix: expose those three read-only getters on `PyGameSnapshot` so the search pool auto-configures a matching `VectorEnv`.

3. **MLX bf16 `evaluate` (logits + critic values) already runs at 4.3k–19.4k rows/s on M4 Max and matches Torch f32 to `1e-7`.**
   Probed on this M4 Max (`mlx 0.32.4`, `Device(gpu, 0)`), including Rust `prepare()` + MLX `evaluate()` + host readback:
   - `w64` (cached trained `tla-trophies-tau-x2-1000`, MLX f32): `B=64` `4.87 ms` (13.1k rows/s); `B=512` `26.34 ms` (**19.4k rows/s**). Parity vs Torch CPU f32: max logit diff `9.5e-7`, value diff `8.9e-8`.
   - `w160l8` 5×32 (MLX bf16): `B=64` `8.67 ms` (7.4k rows/s); `B=256` `25.71 ms` (10.0k rows/s); `B=512` `44.17 ms` (**11.6k rows/s**).
   - `w384l8` 8×48 (MLX bf16): `B=64` `18.32 ms` (3.5k rows/s); `B=256` `62.25 ms` (4.1k rows/s); `B=512` `120.53 ms` (**4.25k rows/s**).
   Projection for interactive M4 Max search (4 pruned actions, mid-game tokens ~1.5–2× turn-3): 16w probe depth 12 takes **~0.2–0.4 s**; 64–128w depth 12–20 takes **~1.0–4.0 s** — well inside the Academy Belief Lab target.

4. **Value head admission & CUDA bf16 alignment:**
   - Every checkpoint exported by `manabot/training/loops/self_play.py:707` writes `bc.value_semantic = "signed_outcome"`, `recent_events = False`, `decision_memory = "none"`, so all standing TLA trophy checkpoints (`tla-trophies-tau-x2-1000` w64, `tla_trophies_colab_500k_v2/w160l8`, `tla_aligned_bf16/screen-ep2`, `tla-v3` `w384l8`) are already search-admissible.
   - `manabot/eval/agent_loader.py` (`load_with_precision`) currently drops critic `values`, and `ActorCritic.evaluate()` (`manabot/backends/torch/policy.py:614`) runs float32 only without `torch_forward_context(precision, device)`. Both must be paired with a precision-aware `(logits, values)` evaluator.
   - `tla_trophies_colab_500k_v2/w160l8@40902` has unaligned `8×20` heads (fast on MLX bf16, slow math-SDPA on CUDA bf16 per `experiments/reports/eval_throughput.md`). CUDA bf16 benchmarks must use an 8-aligned trained checkpoint (`tla_aligned_bf16/screen-ep2@40901` 5×32 and/or `w384l8` 6×64).

5. **Package boundary constraints verified in [`tests/test_package_boundaries.py`](../tests/test_package_boundaries.py):**
   - `manabot/sim/**` must never import `manabot.eval`, `manabot.training`, `manabot.experiment`, or `manabot.reports` (`test_simulation_never_imports_training`).
   - Library modules in `manabot/sim/search/` must never import `manabot.backends`, `torch`, or `mlx` (`test_only_composition_roots_choose_a_backend`).
   - `manabot/sim/policy_provider.py` IS in `_BACKEND_ROOTS` and may call `manabot.backends.resolve("mlx" | "torch")` without importing `torch`, `mlx`, or `manabot.eval`.
   - `managym/search.py` and `managym/policy.py` must never import `manabot`, `torch`, `mlx`, or `etude` (`test_engine_has_no_training_imports`).

---

## Design (after concept review, 2026-12-03)

The review ([`scratch/concept-review.html`](concept-review.html)) found the original plan added a third search engine (`BatchedSearchPool`), a third config (`BatchedSearchConfig`), a `WorldSampler` protocol over four samplers that already return worlds, an optional `evaluate_batch` capability whose fallback only test fakes reach, a second arena (`arena.py`) beside `play_pairings`, and an uncosted seven-parameter paired-deal grid. All six findings were `Fix here`; this plan adopts them.

- **One loop in `managym/search.py`** (framework-free; manabot → managym is the allowed arrow). Sketch:
  `rollout_values(roots: Sequence[Root], evaluate: Callable[[ObservationBatch], tuple[logits, values]], layout, *, depth, threads, check) -> list[RolloutValues]`, where `Root(viewer, worlds, weights, actions, rollout_seeds)` carries a seed per world and searched action. Academy passes one root and the arena pools many. The full matrix and per-depth leaf values let the sweep score prefixes.
- **Search contract is batched only:** `SearchPolicySession` exposes `observation_layout()` + `evaluate(ObservationBatch)`; `evaluate(view)`+`fork(seed)` search path and its isolation check go. *For review:* the alternative was keeping the scalar contract for providers that may come (an LLM session cannot score an `ObservationBatch`); passed over because none exists (Qwen is search-disabled, `managym.policy` is outside `tests/public_api.json`) and the scalar loop would let a lifted `worlds ≤ 1024` cap request ~10 min of batch-1 forwards.
- **Rust additions unchanged:** `VectorEnv.winner_indices()`, `GameSnapshot.{skip_trivial, decision_memory_enabled, decision_memory_include_own}`, snapshot-only `load_slots_into_buffers` without a prior reset (`managym/src/agent/vector_env/slots.rs:237`). Additive; plain `scripts/public_api.py record`.
- **`regularized_update`:** manabot imports it from `managym.search`; the copy in `manabot/sim/search/local_update_receipt.py:85` and the equality test go.
- **Pruning:** actions with prior ≥ `prior_floor` are searched; off-set actions get exact zero weight in the restricted simplex (no synthesized `Q = V_root`). *For review:* brief's separate jace `max(prior) ≥ 0.98` gate, `max_actions`, `sequential_halving` and keep-top-2 are not built; a floor of 0.01 already leaves at most one rival at prior 0.98. Add only if the sweep shows a need.
- **Stages:** a generator yields one `SearchDecision` per stage (no `on_progress` callback). *For review:* revises today's "deadline discards all estimates" so a finished probe stands; alternative (fail and discard) passed over because it throws away a valid answer exactly where staging exists.
- **Config surface:** `SearchConfig` stays `worlds / depth / decision_seconds / alpha / beta`; `worlds` cap lifts 64 → 1024 in `managym/search.py`, `academy/ui/src/lib/search.ts`, `SearchControl.svelte`. Floor and probe size become function defaults from the sweep.
- **Identity:** backend and precision chosen once where `BaselineSession` loads, and recorded in its runner identity.
- **Kept:** the per-world `mirror_world_mismatch` check (once per world, not per ply); `cheap_worlds`/`full_probability` (a different two-stage budget — docs must not call both "adaptive"); `RolloutPool` (published on 0.3.x).
- **Sweep shape:** one recorded pass at the largest budget (512w, depth 40) over fixed real decision positions contains every smaller `(worlds, depth, floor, probe, alpha, beta)` setting as a prefix; score them offline for agreement and paired SE, then play paired deals for 2–3 finalists only. Forward cost from measured rows/s (w160l8 MLX bf16): 16w×4×12 ≈ 0.1 s; 128w×4×12 ≈ 0.5 s; 512w×4×40 ≈ 7 s (≈ 19 s w384l8). Cross-game pooling helps only ≤ 16-world arms (≤ 1.6×).
- **Hosts:** laptop measures Academy latency only; paired-deal strength runs on a rented GPU under `--max-usd`. *For review:* passed over a bounded laptop strength run if the launcher stays unreachable (`~/.etude/server` → `mini-heart.local` failed at kickoff); if no GPU is reachable, Pass 4 publishes latency + offline scoring and marks strength pending.

## Boundaries and errors

- `manabot/sim/**` never imports `manabot.eval`/`training`/`backends`/`torch`/`mlx`; `managym` never imports `manabot`/`torch`/`mlx`/`etude`; `policy_provider.py` is a backend root (`tests/test_package_boundaries.py`).
- Non-search-capable checkpoints rejected at admission; rollout truncation or nonfinite outputs raise (`mirror_rollout_truncated` / `mirror_numerical_failure`), never fabricate outcomes; empty deck support propagates; the live `Env` is never loaded into the pool.
- Memory: forwards chunk at a row bound (~1024) so 512w × 6 actions stays under ~2 GiB RSS on the laptop. Laptop local runs follow the RSS rule in CLAUDE.md (measure small first).
- Exclusions: no Belief Lab UI or streaming wire protocol (MTG-373); no closed-deck search player kind or belief training (MTG-641); no remote GPU server.

## Passes

1. **One rollout loop.** Complete in `c979f8a22` (verify_plan 277 s green; 16×12 0.08–0.10 s, 128×12 0.43–0.48 s on w64 MLX f32; threads 1/8 byte-identical rows, CPU receipts exact, MLX critic varies ≤3.3e-7).
2. **Search seats in `play_pairings`.** Complete in `f7fd7d815` (8 legs replay-identical at 1 and 8 slots; MLX 8 slots 156 forwards vs 792).
3. **Sweep and report.** Complete in `6691508d5`/`03d56cf5f`, prediction and USD 5 cap frozen in `b9e6081c0`. Laptop: 16×12 p95 0.247 s, 128×12 p95 1.738 s (w64 MLX f32); 1,008 prefix cells from one 512×40 tape per position (6.29 GiB RSS, above the 2 GiB estimate). GPU run blocked: `screen-ep2@40901` and `tla_turn_lambda/value-050@40902` fail admission on record-token key `5219941014`; `l4_ceiling_s2/w384l8@40902` on ambiguous learned row `1480` → runtime `563`. Etude accepted the 24-match declaration and quoted an L4; no rental started.
4. **Align Academy and the paired arena.** Complete in `3ec9cf3de` from `5a5aa960e`. The 2,240-cell rescore supports Quick 16×12 and Thorough 128×12 at α 0.02, β 1. The locked Play runtime selected MLX float32 and measured p95 0.260 s and 1.777 s on the hosted checkpoint. The arena shares Academy's physical draws, `prior_floor` lives in `LocalSearchConfig`, and analysis reads next choosers in one batch. Scoped verification passed in 125.929 s (325 Python and 332 Rust tests). Four frontend tests, 70 semantic, boundary and artifact tests, Ruff and the public API check passed.
5. **Name the arena sampler and verify Academy parity.** Complete in `f31ff15f9` from `3eea79521`. Pooled registrations require `physical_deal`; the teacher keeps the `compatible_prior` receipt digest. CPU Quick matched worlds, branch seeds, searched offers and sampled action exactly, with targets within float32 tolerance. Scoped verification passed all 262 Python tests in 90.463 s including the dev-extension build. Six focused checks passed in 11.93 s. Ruff and the public API check passed.

## Review targets

Concept review 4 (at `2ae72c761`) found both pass-5 targets met (4 tests passed in 3.46 s) and the pass-4 targets still holding. Ship review sent the Task back for a phase profile and remeasurement, an Ataraxos-budget comparison, and paired strength on the hosted w64 checkpoint. The software performance comparison is at the top of this plan. Keep `sampling: "physical_deal"` as recorded (questions 20, 24).

## Deferred findings

- **Pass 6, Ataraxos-budget comparison and paired strength.** The laptop software comparison above keeps the original depth-12 workload. Separately, measure approximately 1,000 total rollouts per decision at depth 40 on the M4 Max and rented CUDA, report native offer counts and the actual rollout budget, and benchmark the authorized w64 checkpoint at its admitted precision. Use the same held-out deals for paired strength, include beta 0.02 beside beta 1, and retain the USD 5 inclusive cap. The current sweep's CUDA entry point requires bf16, so it needs an explicit float32 arm for the hosted w64 policy. MTG-681 covers admission of the aligned wide checkpoints (record-token key `5219941014` or ambiguous row `1480`→`563`). Wide checkpoints are optional for this sweep. Report the strength and rollout-budget comparisons in `experiments/reports/search_sweep.md` after they run.
- **File Task — built-in "Search 16/64/256" opponents** are random-playout bots that share a name with neural Search; separate outcome (picker, captions, docs, fixtures), filed as MTG-682 (`d6e1ed`), not started.
- **Drop — teacher refuses `prior_floor`:** honouring it means teaching v3/v4 receipt validators a restricted support nobody uses.
- **Watch on rental — arena wall-clock deadline:** a timeout drops that deal's four legs; check here first if the rental reports dropped deals. Also `local_world_count` and branch seeds share `seed ^ 0x98BCDA` (unused at `full_probability=1`).
- **Drop — arena seat keeps no search evidence:** replay-verified Commands suffice for a strength number.
- **Drop — `:auto` precision in hosted descriptors:** deliberate (questions 9); `SearchSummary.evaluator` records the loaded one.
- **Drop — MLX receipts not bit-reproducible:** no verifier ships; any future receipt check runs on CPU.
- **File Task if a preset passes 128 worlds — tape memory:** 512×40 peaked at 6.29 GiB vs 2 GiB estimate; `FORWARD_ROWS=1024`, `threads=8` are constants. Untraced.

## Docs written ahead of implementation

- `docs/academy.md` (`#search`, `#independent-python-policies`) — lifted `worlds` range `1–1024`, prior-floor pruning and **not searched** Watch labels, staged probe-then-refine deadline rule, batched `SearchPolicySession` (`observation_layout()` + `evaluate(batch)`), and baseline provider device/precision identity.
- `managym/academy/README.md` — aligned the Search summary paragraph with the batched contract, prior-floor pruning, and staged deadline behavior.
- `manabot/README.md` (`#local-update-search`) — single `managym.search.rollout_values` + `regularized_update` owner, weighted-world `Root` example, `VectorEnv` compact vs `SelectedBranchRuntime` full evidence split, and `cheap_worlds`/`full_probability` distinction from staged probe-then-refine.
- `docs/engine-python.md` (`#save-and-restore-game-positions`, `#batched-slot-loading-and-snapshots`) — `GameSnapshot.{skip_trivial, decision_memory_enabled, decision_memory_include_own}`, snapshot-only `load_slots_into_buffers` without a prior reset, and `VectorEnv.winner_indices()`.
- `docs/evaluation.md` (`#in-process-batched-evaluation`) — cross-game root pooling for `local_update` seats in `play_pairings` and the companion precision-aware `(logits, values)` evaluator.
