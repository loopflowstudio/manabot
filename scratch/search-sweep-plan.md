# MTG-677: High-Throughput Batched Neural Search & Ataraxos Parameter Sweep

## User-visible outcome

Neural local search scales from 4–16 single-threaded CPU worlds (0.9–3.5 s/decision in [`experiments/reports/search-mirror.md`](../experiments/reports/search-mirror.md)) to 64–1,000+ worlds through **one** framework-free rollout loop: parallel Rust branch stepping (`VectorEnv`) plus batched forwards at the checkpoint's admitted precision. Academy and the arena search call the same loop. People see:
- **Academy Play / Watch (and MTG-373's Belief Lab):** on the M4 Max, search computes a 16-world probe in `<1.0 s` and a refined 64–128-world answer in `~2–4 s`; Academy shows the final stage, and the probe stands if the deadline hits after it (streaming both stages is MTG-373).
- **Paired-deal evaluation:** search seats run inside Etude's existing `play_pairings` arena, pooling every waiting search root into one forward per ply.
- **Speed-strength frontier:** [`experiments/reports/search_sweep.md`](../experiments/reports/search_sweep.md) measures laptop latency, scores every smaller budget offline from one largest-budget pass, plays paired deals for two or three finalists on a rented GPU, recommends the Academy laptop preset and a high-budget GPU preset, and answers whether Academy needs remote GPU serving.

## Done when

From [`.lf/wave/ml-research/GOAL.md`](../.lf/wave/ml-research/GOAL.md) and the MTG-677 brief, corrected by the concept review (2026-12-03):
1. `managym.search.rollout_values` is the only search rollout loop: parallel `VectorEnv` stepping, one packed `ObservationBatch` and one `evaluate` call per ply, per-ply hashing off the hot path. `search_decision` (Academy) and `LocalUpdateTeacher.search` compact evidence both call it; the scalar `evaluate(view)`/`fork` loop and manabot's copy of `regularized_update` are gone. v3 full-evidence receipts keep `SelectedBranchRuntime(audit=True)` as the one deliberate second path.
2. Search configs choose rollouts per offer or a per-decision target that rounds up to whole worlds after pruning. Academy binds the configured `prior_floor` and plays the sole surviving action without rollouts. A completed probe stands when the refinement times out. Deterministic tests cover deadlines and thread identity.
3. Worlds go in: the loop takes worlds plus weights from any existing sampler (`determinize`, `materialize_sampled_hand`, `BeliefSpace.materialize`, `hypothesized_worlds` with `DeckSample.weight`). A test feeds `hypothesized_worlds` output through `rollout_values`. A closed-decklist search player kind (`manabot/sim/registration.py:402` refuses it) is MTG-641's outcome, not this Task's.
4. `BaselineSession` loads the selected device and precision once and records them with the active CUDA compaction. Academy and pooled search use the same signed-outcome evaluator. Receipts carry the searched action set for Watch.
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
- **Config surface:** `SearchConfig` and `LocalSearchConfig` both accept a `rollouts` target or `worlds` per offer. Academy retains the 1024 cap on explicit worlds and records the configured prior floor. The probe size stays internal.
- **Identity:** Academy's `BaselineSession` records backend, precision and CUDA compaction. Teacher receipts keep the original backend value and serialized world-budget fields.
- **Kept:** the per-world `mirror_world_mismatch` check (once per world, not per ply); `cheap_worlds`/`full_probability` (a different two-stage budget — docs must not call both "adaptive"); `RolloutPool` (published on 0.3.x).
- **Sweep shape:** one recorded pass at the largest budget (512w, depth 40) over fixed real decision positions contains every smaller `(worlds, depth, floor, probe, alpha, beta)` setting as a prefix; score them offline for agreement and paired SE, then play paired deals for 2–3 finalists only. Forward cost from measured rows/s (w160l8 MLX bf16): 16w×4×12 ≈ 0.1 s; 128w×4×12 ≈ 0.5 s; 512w×4×40 ≈ 7 s (≈ 19 s w384l8). Cross-game pooling helps only ≤ 16-world arms (≤ 1.6×).
- **Hosts:** laptop measures Academy latency only; paired-deal strength runs on a rented GPU under `--max-usd`. *For review:* passed over a bounded laptop strength run if the launcher stays unreachable (`~/.etude/server` → `mini-heart.local` failed at kickoff); if no GPU is reachable, Pass 4 publishes latency + offline scoring and marks strength pending.

## Boundaries and errors

- `manabot/sim/**` never imports `manabot.eval`/`training`/`backends`/`torch`/`mlx`; `managym` never imports `manabot`/`torch`/`mlx`/`etude`; `policy_provider.py` is a backend root (`tests/test_package_boundaries.py`).
- Non-search-capable checkpoints rejected at admission; rollout truncation or nonfinite outputs raise (`mirror_rollout_truncated` / `mirror_numerical_failure`), never fabricate outcomes; empty deck support propagates; the live `Env` is never loaded into the pool.
- Memory: forwards chunk at 1,024 rows. The largest measured laptop run (512 worlds at depth 40) peaked at 6.29 GiB RSS. Measure small first according to AGENTS.md.
- Exclusions: no Belief Lab UI or streaming wire protocol (MTG-373); no closed-deck search player kind or belief training (MTG-641); no remote GPU server.

## Passes

1. **One rollout loop.** Complete in `c979f8a22` (verify_plan 277 s green; 16×12 0.08–0.10 s, 128×12 0.43–0.48 s on w64 MLX f32; threads 1/8 byte-identical rows, CPU receipts exact, MLX critic varies ≤3.3e-7).
2. **Search seats in `play_pairings`.** Complete in `f7fd7d815` (8 legs replay-identical at 1 and 8 slots; MLX 8 slots 156 forwards vs 792).
3. **Sweep and report.** Complete in `6691508d5`/`03d56cf5f`, prediction and USD 5 cap frozen in `b9e6081c0`. Laptop: 16×12 p95 0.247 s, 128×12 p95 1.738 s (w64 MLX f32); 1,008 prefix cells from one 512×40 tape per position (6.29 GiB RSS, above the 2 GiB estimate). GPU run blocked: `screen-ep2@40901` and `tla_turn_lambda/value-050@40902` fail admission on record-token key `5219941014`; `l4_ceiling_s2/w384l8@40902` on ambiguous learned row `1480` → runtime `563`. Etude accepted the 24-match declaration and quoted an L4; no rental started.
4. **Align Academy and the paired arena.** Complete in `3ec9cf3de` from `5a5aa960e`. The 2,240-cell rescore supports Quick 16×12 and Thorough 128×12 at α 0.02, β 1. The locked Play runtime selected MLX float32 and measured p95 0.260 s and 1.777 s on the hosted checkpoint. The arena shares Academy's physical draws, `prior_floor` lives in `LocalSearchConfig`, and analysis reads next choosers in one batch. Scoped verification passed in 125.929 s (325 Python and 332 Rust tests). Four frontend tests, 70 semantic, boundary and artifact tests, Ruff and the public API check passed.
5. **Name the arena sampler and verify Academy parity.** Complete in `f31ff15f9` from `3eea79521`. Pooled registrations require `physical_deal`; the teacher keeps the `compatible_prior` receipt digest. CPU Quick matched worlds, branch seeds, searched offers and sampled action exactly, with targets within float32 tolerance. Scoped verification passed all 262 Python tests in 90.463 s including the dev-extension build. Six focused checks passed in 11.93 s. Ruff and the public API check passed.

6. **Profile rollouts and test batched legal softmax.** Complete in `afdf287d0` from `de8406fe8`, using the profile in `b5d070d7f`. Forward accounted for 66–70% of rollout time. The candidate matched all nine Command traces, but the 128-world median improved only 0.5%, so it was reverted. Candidate checks passed (12 rollout tests in 0.47 s, 33 downstream tests in 59.39 s, Ruff). The scoped runner selected a dev-extension rebuild for the report-only diff, so that build was stopped and its checks were left to CI. Benchmark receipts are in `.runs/search-profile/`.

7. **Ataraxos budget and paired beta scores.** Complete in `fa8cdb70c` from `23f00f523`. Academy shows root rollout totals. At depth 40 and 1,000–1,002 rollouts, the hosted width-64 float32 checkpoint averaged 22.13 s on M4 Max and 16.79 s on L4. Etude finished all 24 matches and confirmed rental cleanup under the USD 5 cap. Beta 0.02 scored 70.8% against raw, beta 1 scored 62.5%, and the paired interval spans zero. The scoped verifier passed 224 Python tests in 13.473 s. All 36 focused Academy tests, Ruff, and the artifact tracking check passed.

8. **Select the Academy Quick finalist by settings.** Complete in `45de7662e` from `4c1775f86`. Quick parity, sweep and rollout checks passed (9 tests in 10.05 s). The scoped verifier passed all 23 vector evaluation tests in 509.721 s including the dev-extension build. Ruff and the diff check passed.

9. **Profile and fix CUDA search forward.** Complete in `127b6bbf6` / `541a5bb89`. Added nested `Profiler` `time/search/...` timers and CUDA event counters across `managym/search.py`, `manabot/backends/torch/placement.py`, `manabot/backends/inference.py`, `manabot/sim/policy_provider.py`, and `experiments/search_sweep.py`, with Etude `TrainingJob`s (`BENCH_CHECKPOINTS`, ready for `w384l8` once MTG-681 lands) and `Flame()` panels in `report()`. On RunPod L4 (`search_sweep/ataraxos-w64@42`, ~$0.09), the 13.9 s padded forward was caused by unbucketed dense CUDA inference (482 object slots vs 14 live, 512 fact slots vs 0 live, 493 MB H2D/ply = 19.95 GB/decision, 151.6 ms/ply in padded `aten::_native_multi_head_attention`, 270.9 ms/ply total GPU compute). Enabling `bucketed_shapes=True, live_tokens=True` on CUDA `BaselineSession` cut forward 13.2–14.4× (`13.8–14.0 s` → `0.96–1.06 s`), prepare 4.4–8.2×, H2D 7.9–8.4× (`19.95 GB` → `2.38–2.53 GB`), and total 1,000×40 decision time 5.1–6.1× (`20.9–24.9 s` → `3.77–4.18 s`) across 5 alternating matched pairs per position (`search_sweep/ataraxos-w64-compact@42`, ~$0.14), matching all 120,080 simulated Commands bit-for-bit (max target diff `1.4×10⁻⁹`). Both L4 rentals were confirmed deleted (~$0.23 total). Remaining limiters at ~4 s/decision are host-side: `forward` dispatch+H2D (`0.99 s`), `sample` (`0.96 s`), `prepare` (`0.85 s`), and `step+encode` (`0.85 s`).

10. **Compare the TLA champion on L4.** Complete in `fae9b28fa` from `482a2734a`. After the full padded frontier ran out of memory and the five-pair retry reached its deadline, the three-pair comparison finished with a 256-row cap in both arms. The champion's bf16 decision medians fell from 98.90–100.94 s to 9.15–9.71 s, with all three sampled root offers unchanged and 476 of 120,080 simulated Command indices differing. Compact full-frontier medians were 6.99–8.48 s. Etude showed about USD 0.91 committed under USD 3 and confirmed rental deletion. Compared with the pass start, scoped verification passed 228 Python and 336 Rust tests in 465.665 s. The receipt changes passed 225 Python tests in 24.982 s. The focused checks, CPU champion smoke and public API check passed. See the [report](../experiments/reports/search_sweep.md#cuda-forward-breakdown-and-compaction) and [data manifest](../experiments/data.manifest.json).

11. **Apply the search concept review.** Complete in `8372646b8` from `4866b0d8f`. CUDA runner IDs bind compaction, Academy and the arena share signed-value clipping, and benchmark native clocks come from the rollout profiler. Both configs accept a total rollout target and Academy binds the prior floor. CPU parity rounded 31 requested rollouts to 32 after pruning to two offers. The hosted MLX smoke rounded 255 to 256, matched the equivalent per-offer run's selected offer, and differed by at most `6.60e-10` in target probability. Both left the live game digest intact. The scoped verifier passed 336 Rust and 305 Python tests in 848.350 s, including a dev-extension build. The Play/Watch replay check, 57 frontend tests (6.01 s), Svelte checking, public API snapshot and Ruff passed. CUDA identity was verified with a CPU-backed fixture. Use the existing L4 evidence and carry this change through review and publication for PR #723.

## Review targets

Concept review 4 (at `2ae72c761`) found both pass-5 targets met (4 tests passed in 3.46 s) and the pass-4 targets still holding. Keep `sampling: "physical_deal"` as recorded (questions 20, 24). Review the matched depth-40 workload, retained softmax and paired beta evidence in [the report](../experiments/reports/search_sweep.md). MTG-681 covers optional wider checkpoint admission.

### Performance review at `7df7cb2cc`

Selecting the first sweep finalist compared beta 0.02 with Academy Quick's beta 1. Two runs had identical worlds, branch seeds and searched offers, then differed by 0.207664 on the first offer. Pass 8 selects the beta-1 finalist by its full settings and passes every original assertion at the `1e-7` tolerance.

All six sweep artifacts matched the data manifest. At depth 40 both machines made 40 frontier calls per decision, with 1,000 or 1,002 rows per call. All nine pairs matched root viewer hash, simulated Command count and sampled offer. Targets differed by at most `1.21e-6`. Different builds, backends and hosts limit the 22.13 s M4 Max and 16.79 s L4 means to deployment latency. The depth-40 files contain no per-branch Command digests.

In `.runs/search-profile/performance.json`, evaluation occupied 81.4%, 79.2% and 79.9% of depth-12 rollout time at 16, 128 and 512 worlds. Forward and readback are inside that clock. The same-process softmax comparison in `softmax-matched.json` used the same native binary and checkpoint, matched all nine traces and won five of nine timing pairs at each budget. Median paired savings were 9.5%, 0.5% and 11.5%, with regressions at each size. The 128-world result missed the 3% threshold. The data manifest currently exposes the depth-40 timings but omits these two review receipts.

Etude's per-game rows gave 34/48 and 30/48 wins against the raw update-1000 policy on the same 12 held-out deals, each crossed over seats and decks. The paired deal bootstrap gave +8.3 percentage points for beta 0.02, with a 95% interval of −6.25 to +25.0. These results cover one checkpoint and Quick's search budget. The sweep has no direct beta-versus-beta or heuristic matches, larger-budget strength scores, independent training seeds or equal-wall-time comparison. Wider bf16 measurements await MTG-681.

### Performance review decision, pass 2

Advance to ship-review after compression and publication. The preceding pass changed the Quick fixture's finalist selection in `tests/eval/test_vector_eval.py`. It now selects the unique full Quick configuration independent of declaration order. All nine Quick, rollout and sweep checks passed again on this checkout. The CPU test compared world digests, branch seeds, weights, retained offers, sampled action and live-state digest exactly, with the original absolute target tolerance of `1e-7`.

The depth-12 profile records 12 forward calls per decision at 16 and 128 worlds, with 32–64 and 256–512 rows per call respectively. At 512 worlds the three positions required 12–24 calls, averaging 768–1,024 rows per call. The interleaved softmax arms matched frontier shapes and Command counts on all 27 timing pairs. The nine trace comparisons matched and the largest leaf difference was `4.77e-7`. The retained softmax and beta 1 remain justified by the timing spread and paired interval above. These are fixed-checkpoint inference runs, with no learner or training-update timing.

For reproduction, Etude's match-table run key is `ataraxos-search-sweep-7f32b71805e9`. Its 24 completed matches yielded four valid games per arm on each deal 40900–40911. The score query reproduced the 34 and 30 wins and the paired interval above. Ship-review should use `experiments/reports/search_sweep.md` with those limits. The laptop profile and softmax comparison remain checkout-local under `.runs/search-profile/`.

The compression pass compared all 24 serialized seatings before and after simplifying the declaration. Both had SHA-256 `ccbc3ee77345a164ba1e81a05cd87dfc195597ec049b5e4665030c50d181984c` over the sorted-key JSON list. Seven sweep and arena tests and ten Academy component tests passed. Two consecutive CPU recordings excluded the root forward from their rollout counts, and demo counts included the root and both stages. At opening 42 and one world, compact/full and main/current comparisons reported zero maximum base, value and target error.

### Performance review of the champion comparison

The earlier interruption left no completed review. All 12 sweep artifacts match their manifest SHA-256. The completed champion comparison supplies the evidence missing after the 1,000-row padded OOM and the five-pair timeout. Both arms in each comparison used the same process, build, checkpoint, eight-thread rollout and full legal support. Etude's writer records identify host `c70362e4c503` at `541a5bb89` for width 64 and `a108c129fd27` at `fae9b28fa` for width 384. The standalone padded width-64 Flame came from host `1359d64bad82` at `127b6bbf6`. Only the interleaved pairs establish software speedups.

| L4 checkpoint | Timed pairs | Search forwards per decision | Paired speedup by turn (3 / 6 / 9) | Across all pairs | Untimed Command traces |
| --- | ---: | --- | --- | --- | --- |
| Width 64, float32 | 15 | 40 × 1,000–1,002 rows | 6.12× / 5.99× / 5.08× | 4.99–6.67× | All three SHA-256 digests matched |
| Width 384, bf16 | 9 | 160, averaging 250–250.5 rows | 10.84× / 10.32× / 10.81× | 10.25–10.93× | All three differed, 476 of 120,080 indices |

In the matched receipts, width-64 median step times across positions ranged from 1.03–1.97 s padded and 0.68–0.77 s compact. Encoding ranged from 0.18–0.24 s padded and 0.17–0.23 s compact. At width 384, stepping ranged from 0.66–1.07 s padded and 0.58–0.71 s compact, with encoding at 0.18–0.24 s and 0.18–0.23 s respectively. The champion's forward wall time fell from 88.99–89.67 s to 6.08–6.27 s at the shared cap. CUDA-event timings and transfer bytes in the report describe work inside these clocks.

At width 384 the largest first-ply value difference was 0.00391, the largest leaf difference was 1.058 and the largest root-target difference was 0.000892. All three sampled root offers agreed. These traces leave trajectory and strength equivalence unproved. The full-frontier compact champion's three position medians were 6.99–8.48 s. The 256-row cap applies to the matched ratios. Timing ratios across model widths would also mix different viewer hashes and precision.

On the M4 Max, the median evaluation shares of rollout time were 81.4%, 79.2% and 79.9% at 16, 128 and 512 worlds in `.runs/search-profile/performance.json`. The previous grouped-softmax candidate missed the 3% threshold at 128 worlds. The CUDA probe's TF32 ablation gave the same 18.5 ms full-forward median as compact float32 with higher logit error. The fixed-checkpoint search runs have no learner or training-update clocks.

The Etude game rows reproduce 34/48 and 30/48 wins against the raw width-64 checkpoint, each arm crossing seats and decks on deals 40900–40911. The paired difference was +8.3 percentage points (95% interval −6.25 to +25.0). Earlier strength limits still apply. Ten focused sweep, rollout and CPU Quick parity tests passed on the reviewed checkout.

Advance to compression and publication with the host correction and parity limits in `experiments/reports/search_sweep.md`. Shared arena inference belongs to MTG-693. Width-160 CUDA, wider-checkpoint laptop latency and champion playing strength remain unmeasured.

## Deferred findings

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

### Compression of the CUDA comparison

A before-and-after CPU run on the hosted width-64 checkpoint (seed 42, turn 3,
two worlds, depth 3, three rows per forward) matched every prior, depth value,
Command index and forward chunk size. Its trace SHA-256 was
`d6e61dbe1292200646c824f64a9198360d13a8e61cfe61661802ff8bae6b62d2`.
All three Etude benchmark configs serialized identically. A two-pair CPU smoke
reproduced the matched receipt fields and alternating arm order. The four
stored CUDA decision files loaded with the same field sets. Seventeen focused
sweep, rollout, transfer and evaluator tests passed locally.

### Publication verification

The sync to `d33f5d548a` kept Scene seats on their existing Torch path and
kept pooled search on v11 inputs. After rebuilding the native extension,
164 focused Python tests passed, including mixed Scene and v11 replay,
Academy Quick parity, and warm-fork training. The public API snapshot and
Ruff passed. All 53 focused Academy UI tests passed and all 12 sweep
artifacts matched the manifest. On the synced build, the hosted checkpoint
completed the seed-42 turn-3 MLX probe in 0.35 s and refinement in 1.71 s
with the live state digest unchanged.

### Performance review after the search configuration changes

Advance to compression and publication for PR #723. Pass 11 bound CUDA
compaction and the pruning floor to search identity, aligned signed-value
clipping, and made total rollout budgets and profiler clocks testable through
the benchmark. Seventeen focused checks passed at `caad5f786`, including
CPU Quick parity, budget rounding after pruning, the historical receipt
config digest, and load/step/encode accounting. The public API snapshot
matched. The hosted MLX smoke recorded a 0.75 s probe and 3.91 s cumulative
refinement on one turn. This pass produced no new paired latency series.

All 12 manifest digests matched. The Etude writer records confirm the hosts
and builds in the champion comparison above. The interleaved L4 pairs still
support the width-64 speedup with exact sampled Commands. The width-384
result supports lower latency at a common 256-row cap, with different
trajectories in all three traces. The M4 Max profile and rejected softmax
trial give no further measured change to adopt here.

Etude's 24 completed matches reproduce the 34/48 and 30/48 wins and the
paired interval reported above. Those games predate the shared clipping
change. Strength after clipping, direct and heuristic matches, equal-wall-time
play, and champion strength remain unmeasured. Carry these limits with
`experiments/reports/search_sweep.md` into ship-review. The current CUDA
identity check used a CPU fixture. Wider laptop bf16 and width-160 CUDA
latency remain deferred.

### Compression after the search configuration changes

The focused CPU checks covered seeded cheap/full world allocation, Academy
and arena parity, the historical receipt digest, critic clipping and native
phase totals. All 23 passed. Seven checks then exercised the original
positional Academy constructor, total budgets in Play and Watch, arena parity
and receipt registration after making `rollouts` keyword-only. All 17 game
store tests passed. This pass collected no new latency or strength measurements.
