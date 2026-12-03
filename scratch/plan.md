# MTG-677: High-Throughput Batched Neural Search & Ataraxos Parameter Sweep

## User-visible outcome

Neural local search scales from 4–16 single-threaded CPU worlds (0.9–3.5 s/decision in [`experiments/reports/search-mirror.md`](../experiments/reports/search-mirror.md)) to 64–1,000+ worlds through **one** framework-free rollout loop: parallel Rust branch stepping (`VectorEnv`) plus one batched MLX bf16 / CUDA bf16 forward per ply. Academy and the arena search call the same loop. People see:
- **Academy Play / Watch (and MTG-373's Belief Lab):** on the M4 Max, search yields a complete 16-world answer in `<1.0 s`, then a refined 64–128-world answer in `~2–4 s`.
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
  `rollout_values(roots: Sequence[Root], evaluate: Callable[[ObservationBatch], tuple[logits, values]], layout, *, depth, threads, check) -> list[ndarray[worlds, actions]]`, where `Root(viewer, worlds, weights, actions, seed)`. One root = Academy; many roots = cross-game pooling. Returns the full matrix and per-depth leaf values so the sweep can score prefixes.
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

1. **One rollout loop.** Complete in `c979f8a22`.
2. **Search seats in `play_pairings`.** Complete in `f7fd7d815`.
3. **Sweep and report.** Implemented in `6691508d5`, with the report prediction and USD 5 cap frozen in `b9e6081c0`. Laptop timings and offline scoring are complete. Both planned GPU checkpoints failed admission, so CUDA throughput and paired strength go to realign and ship-review.


### Pass 1 verification

- `verify_plan.py run --base a5579b45f10d391264399b5cae4a2656ce07c321` passed in 277.193 s with 333 Rust and 525 Python tests passing. Two CUDA-dependent Python checks skipped. The two targeted Academy UI files passed 33 tests in 0.64 s. The public API snapshot check passed in 1.10 s.
- On one turn-three TLA position with four legal actions and two above the floor, the trained w64 checkpoint on M4 Max MLX float32 completed 16 worlds at depth 12 in 0.08–0.10 s and 128 worlds in 0.43–0.48 s with eight native threads. A bounded 128-world run peaked at 803 MB RSS. This is a latency smoke for the planned sweep.
- Thread counts 1 and 8 produced byte-identical packed observations and the same choices. CPU receipts matched exactly. Repeated MLX float32 forwards on identical packed inputs differed by up to `3.3e-7` in critic values, including two runs at the same thread count. The resulting receipt hashes varied. The sweep should measure accelerator latency and use the CPU reference for exact receipt parity.
- World and per-offer branch RNGs have separate streams, so changing the prior floor preserves the sampled worlds and the RNGs for retained actions. Pass 2 can pool roots under the same loaded evaluator without creating a parallel arena.

### Pass 2 verification

- `uv run --no-sync python scripts/verify_plan.py run --base 2cfb2e717f4b46c9ea6d2154544154c4d32a7e8f` passed in 92.619 s with 333 Rust and 277 Python tests passing. The focused search, belief, loader and package boundary checks passed 15 tests in 6.10 s. The public API snapshot matched.
- On CPU, all eight paired legs completed with identical Command choices, state digests and outcomes at one and eight concurrent slots. Native heuristic and checkpoint opponents both replayed, and the ordinary and search seats shared one checkpoint load.
- On M4 Max MLX float32 with the trained w64 checkpoint, eight TLA legs capped at 12 Commands each used 16 worlds, depth 12 and a 0.01 prior floor. One slot took 10.973 s with 792 forwards of up to 80 rows. Eight slots took 9.576 s with 156 forwards of up to 288 rows. Both evaluated 27,552 rows and produced replay-checked results. Total forward time fell from 7.218 s to 6.558 s. This opening-game throughput smoke leaves CUDA and playing strength for the sweep.
- To seat a finalist, set the Etude checkpoint player's `config["local_update"]` to the chosen `LocalSearchConfig` settings and set its `config["prior_floor"]` explicitly. The arena plays the completed budget with compact compatible-prior sampling. The Academy probe deadline is a separate latency measurement.

### Pass 3 findings

- `uv run --no-sync python scripts/verify_plan.py run --base 3603b32d82632715eb279b18c11cbdbb1214bae0` passed in 40.921 s at `03d56cf5f`, with 332 Rust and 224 Python tests passing. The focused rollout, sweep and staged-search checks passed 22 tests in 0.82 s. The public API snapshot matched. The default demo showed both stages in 0.123 s and 0.558 s, cumulative. The demo prints per-offer values and stage timing. The offline score reports paired standard errors.

- The hosted w64 checkpoint ran at MLX float32. The M4 Max completed 16×12 at p95 0.247 s and 128×12 at p95 1.738 s across four searched positions, three repeats each. Eight of twelve positions skipped at the 0.01 floor. Scoring 1,008 cells from a single 512×40 recording per position supported retaining the 16-world Academy probe and 0.01 floor. The tape peaked at 6.29 GiB RSS.
- The completed GPU declaration compares 16×12 and 64×12 to their base checkpoint across the same 12 open-deck deals, pooling eight legs and rejecting a deal from the score if any leg fails. Etude accepted all 24 match declarations and quoted an L4. No rental started.
- **Counterexample to the GPU premise.** The `screen-ep2@40901` u400 candidate failed admission on unexplained record-token key `5219941014`. The `l4_ceiling_s2/w384l8@40902` u800 alternative failed on ambiguous learned token row `1480` for runtime row `563`. A recently trained `tla_turn_lambda/value-050@40902` u100 also failed on `5219941014`. Realign first needs an admitted aligned checkpoint or a verified compatibility repair. Then run `experiments/search_sweep.py` under the USD 5 cap using the frozen question and same deals. GPU throughput, strength, and the final GPU preset remain unverified.

## Review targets

What the next concept-review must find true:
1. Exactly one Python function steps search branches for compact evidence (`rollout_values`); `rg "def regularized_update"` returns one hit; no `BatchedSearchPool`, `BatchedSearchConfig`, `WorldSampler`, `arena.py` or `on_progress` exists.
2. `search_decision` yields a probe decision then a refined one; a deadline injected after the probe returns the probe's decision, before it raises `mirror_deadline_exceeded`.
3. A test passes `hypothesized_worlds` worlds and weights into `rollout_values` and checks pooled values equal `weights @ values`.
4. A `BaselineSession` loaded on MLX bf16 records an identity naming MLX and bf16; a search receipt distinguishes a pruned action from a zero-prior one.
5. The same seed gives identical packed rows at threads=1 and threads=8, with exact receipt parity on CPU. On MLX, compare choices and record float variation. `SearchConfig(worlds=1024)` is accepted in Python and TS.

## Deferred findings

None yet; all six concept-review findings (F1–F6) are scheduled above.

## Docs written ahead of implementation

- `docs/academy.md` (`#search`, `#independent-python-policies`) — lifted `worlds` range `1–1024`, prior-floor pruning and **not searched** Watch labels, staged probe-then-refine deadline rule, batched `SearchPolicySession` (`observation_layout()` + `evaluate(batch)`), and baseline provider device/precision identity.
- `managym/academy/README.md` — aligned the Search summary paragraph with the batched contract, prior-floor pruning, and staged deadline behavior.
- `manabot/README.md` (`#local-update-search`) — single `managym.search.rollout_values` + `regularized_update` owner, weighted-world `Root` example, `VectorEnv` compact vs `SelectedBranchRuntime` full evidence split, and `cheap_worlds`/`full_probability` distinction from staged probe-then-refine.
- `docs/engine-python.md` (`#save-and-restore-game-positions`, `#batched-slot-loading-and-snapshots`) — `GameSnapshot.{skip_trivial, decision_memory_enabled, decision_memory_include_own}`, snapshot-only `load_slots_into_buffers` without a prior reset, and `VectorEnv.winner_indices()`.
- `docs/evaluation.md` (`#in-process-batched-evaluation`) — cross-game root pooling for `local_update` seats in `play_pairings` and the companion precision-aware `(logits, values)` evaluator.
