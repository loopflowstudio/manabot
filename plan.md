# Plan: Optimize ExIt throughput and run 6h L40S ExIt vs pure-RL trial on u400 and u1600

## Outcome & demo

1. **Throughput optimization (Part 1):** Speed up Search Expert Iteration (ExIt) collection on RunPod L40S from 8264ec's `6.29` retained labels/wall-s (`11–14%` GPU utilization, `~11` updates/hr) by **2–3×** (`>= 13–18` retained labels/wall-s) with zero nonfinite steps and bounded memory (`<= 13 GiB` VRAM, `<= 14 GiB` RAM per worker so 3 arms pack onto one 12-vCPU L40S).
2. **6-hour equal-wall-time trial (Part 2):** Run matched 6-hour (`21,600 s` active) L40S training cohorts comparing `pure-rl`, `exit-hybrid`, and `exit-pure` starting from:
   - **Cohort A (mid-ramp, pure-TLA `u400`):** `r2://manabot/jobs/tla_w384l8_promotion/w384l8-qk@40902/out/policies/00000400-raw.safetensors` (`sha256=6eea03deb735348435628c6739cb8029d751e2e3df5d5d74dae221964c248394`, `106,311,770` bytes — verified pure-TLA v11 `w384l8`, zero column mismatches against HEAD).
   - **Cohort B (late-stage plateau, `u1600`):** `r2://manabot/jobs/g4_champion_credit/champion-u4000@65501/out/policies/00001600-raw.safetensors` (`sha256=71c317f6796c133c38cc3b9107aa528200661f24fd9af5060ba53478ae9cdbba`, `121,280,178` bytes — existing `WARM` pin from `experiments/search_exit.py` and 8264ec's probe baseline).
3. **Evaluation & report:** Score hourly (`0h -> 6h`) checkpoints from both cohorts on 64 held-out closed-deck TLA deals (`256` games/pair vs `native-v4` and H2H across arms) on hosted L40S within **$25.00 total** (including the `$0.98` already committed on `search_exit`), promote verified throughput defaults into code, and publish the decision-ready report in `experiments/reports/search_exit.md` + `experiments/ledger.tsv`.

**First end-to-end headless demo (Pass 1):**
```sh
CARGO_BUILD_JOBS=2 uv run --project . --extra play maturin build --release -i .venv/bin/python -m managym/Cargo.toml -o managym/target/wheels
# (extract .so atomically into managym/)
uv run --no-sync python -m pytest tests/training/test_search_exit.py tests/sim/test_rollout_values.py tests/eval/test_search_exit_eval.py tests/test_public_api_contract.py
```
Plus the local CPU fixture micro-profile verifying:
- bit-identical determinized worlds between native `VectorEnv._sample_closed_deck_worlds` and Python `physical_search_worlds`,
- bit-identical rollout Q-values between reused persistent `RolloutVectorCache` and fresh `VectorEnv`,
- `determinization` and `load/encode` host time drop sharply on CPU, and `scripts/public_api.py check` passes with zero public API diffs.

**Hosted GPU acceptance check (Pass 2):**
```sh
doppler run -p manabot -c prd -- uv run --no-sync etude launch experiments/search_exit.py --rent rp-l40s-s6 --quote --probe
```
followed by running the short (~15 min, `~$0.60`) L40S `throughput-opt` probe confirming `>= 2×` retained labels/wall-s over `6.29`, zero nonfinite steps, zero post-warmup `torch.compile` recompiles, and peak RAM `<= 14 GiB` / VRAM `<= 13 GiB`.

---

## Source of truth & affected surfaces

### Teacher lock (settled)
- `flat_mirror`, end-of-turn horizon (`turn_horizon=1`, `depth=48` cap), `beta=0.05`, `alpha=0.02`, `prior_floor=0.01`, shared CRN worlds, `gate="no_mana_payment"`, `rollout_mana_payment="auto"`, `worlds=16`, `search_probability=0.50`, student `target_beta=0.10`.

### Canonical code paths & changes

1. **Native Rust bindings (`managym/src/python/vector_env_bindings.rs`, `managym/src/agent/vector_env/slots.rs`, `managym/src/agent/vector_env.rs`):**
   - Keep all new methods `_`-prefixed on `PyVectorEnv` so `managym/__init__.pyi` and `tests/public_api.json` stay 100% patch-clean (`scripts/public_api.py check` ignores `_`-prefixed methods).
   - **`PyVectorEnv._load_slots_unencoded(requests)`:** Calls `load_slots_staged` with a `skip_encode` flag in `SlotLoadContext::prepare` so `SlotLoad::Snapshot` restores snapshots in parallel across `self.threads` WITHOUT computing `env.observation_for_player(...)` or serially encoding/freezing a discarded `ObservationBatch`. (In our local profile, `load/encode` was 23% of `load`, 100% wasted because `rollout_values` immediately calls `step_into_buffers` on ply 0.)
   - **`PyVectorEnv._active_observation_rows(active)`:** Returns `Vec<Option<(Py<ObservationBatch>, usize)>>` reading only `active[slot] == true` entries from `self.packed.slots` (returns `None` for unloaded/inactive slots instead of raising `ValueError("vector has no encoded observation")`).
   - **`PyVectorEnv._sample_closed_deck_worlds(requests)`:** Takes `Vec<(usize, PyDeck, u64, Vec<u64>)>` (`(slot, opponent_deck, hypothesis_seed, world_seeds)`), releases the GIL (`py.allow_threads`), and runs across `self.threads` via existing `map_chunks` (`std::thread::scope`):
     - Reads `&self.envs[slot]` directly (eliminates `snapshot_slots` + `snapshot.restore()` round-trip).
     - Calls `env.hypothesize_decklist(&env.known_decklist(viewer)?, &opp_deck, hypothesis_seed)`.
     - Verifies `live_frame.actor == viewer && live_frame.offers == hidden_frame.offers` directly on Rust structs (zero `serde_json` + Python `DecisionFrame.from_json`).
     - Computes `viewer_hash = hidden.semantic_viewer_state_hash(viewer)` once.
     - For each `world_seed`: clones `hidden`, runs `determinize_checked(viewer, world_seed)`, verifies `semantic_viewer_state_hash(viewer) == viewer_hash` and `semantic_decision_frame().offers == hidden_frame.offers` directly in Rust, and snapshots `world.snapshot()`.
     - Returns `Vec<Option<(usize, usize, Vec<PyGameSnapshot>)>>` (`None` on `InfeasibleHypothesis` / `SamplingExhausted` / `AgentError` / offer mismatch — exact fallback semantics as before).
     - (In our local CPU profile, serial Python `determinization` was **29.5% of all host CPU time**, running 18 JSON round-trips and 34 clones per root on 1 thread.)

2. **Batched rollout engine (`managym/search.py`):**
   - Add internal `_RolloutVectorCache` (not on `PUBLIC_MODULES`) keyed by `(skip_trivial, include_own, id(layout), action_overflow, threads)` storing `(vector, outcomes, capacity)`.
   - Accept optional `_vector_cache: _RolloutVectorCache | None = None` in `rollout_values(...)`:
     - Reuses the cached `VectorEnv`, growing capacity geometrically (`max(256, next_pow2(count))`) only on high-water marks.
     - Distributes `count` branches evenly across `SlotRanges`'s `threads` partitions (`partition p = i % threads`, `slot = part_start[p] + i // threads`) so all worker threads stay balanced even when `count << capacity`.
     - Stores `(physical_slot, branch_index)` sorted in ascending `physical_slot` order so `step_into_buffers`'s packed `ObservationBatch` aligns 1:1 with `rows`, avoiding `batch.gather(chunk)` whenever `len(rows) <= forward_rows`.
     - Uses `_load_slots_unencoded` when loading rollout roots and `_active_observation_rows(pool.active)` when reading stepped frontiers.
     - Initializes `RolloutSlots.native_seconds` from `vector.buffered_call_timings()` at wave entry so per-wave `step`/`encode` profiler deltas stay accurate on reused vectors.
   - Vectorize `policy_probabilities(logits, counts)` in float64 NumPy across `[B, A]` (masked max, exp, normalize; preserves exact zero weights for `-inf` legal logits and identical `SearchError` validation).

3. **ExIt training loop (`manabot/training/loops/search_exit.py`) & time-based checkpointing (`manabot/training/loops/self_play.py`):**
   - `SearchTeacher`: add `rollout_mana_payment: managym.ManaPayment | None = "auto"`.
   - `SearchExit`: add `forward_rows: int = Field(default=1024, ge=1)` (replacing hardcoded `512` in `score_search_roots`).
   - `score_search_roots`: pass `_rollout_mana_payment=teacher.rollout_mana_payment`, `forward_rows=settings.forward_rows`, and `_vector_cache=vector_cache` into `rollout_values`.
   - `collect_search_targets`: own a `_RolloutVectorCache` for the generation (released before Adam backward so rollout vectors don't sit in RAM during optimizer steps).
   - `determinize_search_roots`: draw `world_seeds` and `branch_seeds` with the exact same `seed ^ 0x345ABC` / `seed ^ 0x98BCDA` RNGs in Python and call `vector._sample_closed_deck_worlds(requests)` in parallel Rust.
   - `evaluate_search_batch`:
     - Eliminate per-ply GPU `rl.require(...)` CUDA sync (#1) and collapse `to_numpy(logits)` + `to_numpy(scores)` (#2, #3) into ONE `torch.cat([logits.float(), scores.float().unsqueeze(-1)], dim=-1)` D2H transfer.
     - Validate finiteness of legal logits (via `batch.action_counts`) and raw scores on CPU NumPy right after the single transfer, raising `rl.NumericalError("nonfinite_search_forward", ...)` on any nonfinite value BEFORE clamping `scores` to `[-1, 1]`.
     - Compute `cuda_model` `elapsed_time` AFTER the single `to_numpy` readback (zero extra CUDA sync).
   - `SelfPlay` (`manabot/training/loops/self_play.py`, not on `PUBLIC_MODULES`): add optional `checkpoint_every_seconds: float | None = Field(default=None, gt=0)`. In `run_training`, publish a milestone whenever `int(counts.training_seconds // interval) > int(prev_training_seconds // interval)` (in addition to `checkpoint_every` if set), so all three arms (`pure-rl`, `exit-hybrid`, `exit-pure`) save cleanly at `1h, 2h, 3h, 4h, 5h, 6h` active time regardless of update speed.

4. **Experiment & report (`experiments/search_exit.py`, `experiments/reports/search_exit.md`, `experiments/ledger.tsv`):**
   - Pin both starting checkpoints (`U400` from `tla_w384l8_promotion/w384l8-qk@40902` and `WARM` `u1600` from `g4_champion_credit/champion-u4000@65501`).
   - Update `probe(config)` to sweep the optimized throughput grid on L40S (`64/512/manual` vs `64/512/auto` vs `128/1024/auto` vs `192/1536/auto` vs `256/1024/auto` vs `256/2048/auto`) and log `torch._dynamo` frame/recompile counts alongside `probe/phase_seconds/*`, GPU util %, peak RAM, and peak VRAM.
   - Update `training_jobs(...)` to support `--cohort u400` / `--cohort u1600` (or both) with `ACTIVE_SECONDS = 21_600.0`, `checkpoint_every_seconds = 3_600.0`, `seed = 79101`, `workers = 4`, `threads = 2`, `resources = Resources(vram_gb=13, ram_gb=14, vcpus=4)` (packs exactly 3 arms onto 1 `rp-l40s-s6`!), `max_hours = 7.5`, `max_usd = Decimal("3.00")`.
   - Update `eval_jobs(state)` to score `0h` anchor + `1h..6h` hourly checkpoints per cohort (`vs native-v4` + pairwise H2H across all 3 arms, 64 closed-deck TLA deals = 256 games/pair, CUDA bf16 on hosted L40S) and wire `teacher.rollout_mana_payment` (removing hardcoded `"manual"`).
   - Update `held_readout(...)` to print hourly `0h -> 6h` tables for both cohorts.

---

## Boundaries & security

- **Budget cap (`<= $25.00` total, including `$0.98` already committed on `search_exit`):**
  - Raise `search_exit`'s server limit from `$3.50` to `$25.00` before Pass 2 (`etude.launch.client.Client.set_limit("search_exit", Decimal("25.00"))`). Always run `--quote` before launching.
  - Planned spend:
    - Existing committed: `$0.98`
    - Pass 2 (`throughput-opt` L40S probe, ~15 min): `~$0.60` (`max_hours=2.0`, `max_usd=$2.50`)
    - Pass 3a (Cohort A `u400`, 3 arms packed on 1 L40S × 6h active): `~$7.00` (`3 × max_usd=$3.00`, `max_hours=7.5`)
    - Pass 3b (Cohort B `u1600`, 3 arms packed on 1 L40S × 6h active): `~$7.00` (`3 × max_usd=$3.00`, `max_hours=7.5`)
    - Pass 4 (Hourly 64-deal closed-deck evals for both cohorts on hosted L40S, ~19k games at ~28k games/hr ≈ 40 min): `~$1.50–$2.50` (`max_usd <= $4.00` total)
    - **Projected total: ~$17–$18** (`~$7` safety margin under `$25.00`).
- **Packing & memory ceilings on `rp-l40s-s6` (12 vCPUs, 48 GB RAM, 44.4 GiB usable VRAM):**
  - `Resources(vram_gb=13, ram_gb=14, vcpus=4)` guarantees exactly 3 jobs per L40S (`39 GiB` VRAM, `42 GB` RAM, `12` vCPUs).
  - Pass 2 verifies chosen `(search_streams, forward_rows)` stays strictly under `13 GiB` reserved VRAM and `14 GiB` process-tree RAM before Pass 3 launches.
- **Host safety:** No heavy ML training or neural evals on the local laptop or `mini-heart`. Local verification is strictly unit tests, small Gray Ogre CPU fixtures (`workers=1..4`, `< 500 MiB` RSS), and sequential `CARGO_BUILD_JOBS=2` Rust builds.
- **Security:** No auth, secrets, untrusted external inputs, or public endpoints touched (`lf security-review` not needed). Never print R2 or RunPod credentials from Doppler.
- **Stacking:** Currently stacked on `8264ec` (PR #913 is OPEN). Sync to `main` via `lf sync main` once PR #913 merges before publishing this PR.

---

## What goes

- **Deleted:** `search_root()` in `manabot/training/loops/search_exit.py` (single-caller serial Python helper replaced by native parallel `VectorEnv._sample_closed_deck_worlds`; fallback and gate tests in `tests/training/test_search_exit.py` updated to test `determinize_search_roots` directly).
- **Deleted:** Hardcoded `forward_rows=512` in `score_search_roots` and hardcoded `"rollout_mana_payment": "manual"` in `experiments/search_exit.py`'s `eval_jobs`.
- **Deleted:** Obsolete Stage A `PROBE_QUALITY` / `timing_finalists` shortlist path in `experiments/search_exit.py` `probe()` (teacher is now locked; `probe()` times the throughput optimization sweep directly). Update `tests/eval/test_search_exit_eval.py` accordingly so no dead tests remain.
- **Exclusions:**
  - Do NOT re-tune search teacher hyperparameters (`beta`, `alpha`, `worlds`, horizon, gate) — teacher is locked.
  - Do NOT run 2 seeds per cohort (would exceed `$25` budget).
  - Do NOT run Value Lens or open-deck search screens in this pass unless spare budget remains AND core hourly raw/H2H curves are already complete (prioritize the required 0h -> 6h raw & H2H learning curves).
  - Do NOT replace `VectorEnv`'s `std::thread::scope` with Rayon (previously rejected in `ledger.tsv` row 66).

---

## Passes

### Pass 1 — Implement ExIt CPU & batch throughput optimizations + local verification
- **Rust (`managym`):** Implement `_load_slots_unencoded`, `_active_observation_rows`, and `_sample_closed_deck_worlds` on `PyVectorEnv` (with `skip_encode` in `slots.rs`). Rebuild native wheel (`CARGO_BUILD_JOBS=2`) and run Rust tests (`cargo nextest run --profile ci --ignore-default-filter --test-threads 2` for `vector_env` / `search` tests).
- **Python (`managym/search.py`, `manabot/training/loops/search_exit.py`, `manabot/training/loops/self_play.py`):**
  - Add `_RolloutVectorCache` with partition-balanced slot assignment and ascending-slot ordering; vectorize `policy_probabilities`.
  - Wire `rollout_mana_payment="auto"`, configurable `forward_rows`, `_RolloutVectorCache`, native `_sample_closed_deck_worlds`, and single-sync CPU-checked `evaluate_search_batch`.
  - Add `checkpoint_every_seconds` to `SelfPlay` and `run_training`.
- **Tests:** Add parity tests (native vs Python determinization, persistent cache vs fresh `VectorEnv`, sync-free `evaluate_search_batch` nonfinite rejection, `checkpoint_every_seconds` hourly triggers) and verify `pytest` + `scripts/public_api.py check` + local CPU micro-profile speedup.

### Pass 2 — Short L40S throughput verification probe (~15 min, ~$0.60)
- Update `experiments/search_exit.py` with the locked teacher, `throughput-opt` probe sweep (`(64, 512, manual)`, `(64, 512, auto)`, `(128, 1024, auto)`, `(192, 1536, auto)`, `(256, 1024, auto)`, `(256, 2048, auto)`), and Dynamo recompile counter logging.
- Run local `etude smoke` on fixture config, raise `search_exit` server cap to `$25.00`, check `--quote`, and launch `throughput-opt` on `rp-l40s-s6`.
- Verify: `>= 2×` retained labels/wall-s over `6.29`, detailed phase breakdown before vs after, GPU util %, zero nonfinite steps, zero post-warmup `torch.compile` recompiles, and select the fastest `(search_streams, forward_rows)` fitting within `<= 13 GiB` VRAM / `<= 14 GiB` RAM for 3-arm L40S packing.
- **Stop/replan gate:** If throughput is `< 1.8×` baseline or recompiles/VRAM spike, inspect the L40S phase breakdown and fix the top remaining bottleneck before spending `$14` on 6h training.

### Pass 3 — Run 6h matched L40S training cohorts on `u400` and `u1600` (~$14.00 total)
- Lock Pass 2's winning `(search_streams, forward_rows)` into `experiments/search_exit.py` and `SearchExit` defaults.
- Verify `--quote` packs all 3 arms (`pure-rl`, `exit-hybrid`, `exit-pure`) onto ONE `rp-l40s-s6` (`Resources(vram_gb=13, ram_gb=14, vcpus=4)`).
- Launch Cohort A (`u400`, 6h active, hourly checkpoints `1h..6h`) and Cohort B (`u1600`, 6h active, hourly checkpoints `1h..6h`) on `rp-l40s-s6` (queued sequentially on the 1-pod pool).
- Monitor completion, active vs wall time, updates/hr, label quality, and unsearched-state discard stats (`exit-pure` vs `exit-hybrid`).

### Pass 4 — Hourly held-out closed-deck TLA evaluations (~$1.50–$2.50 on hosted L40S)
- Run `etude eval` / `etude launch` for Cohort A and Cohort B `eval_jobs(state)` on hosted L40S (`64` held-out closed-deck TLA deals = `256` games/pair, CUDA bf16):
  - `0h` anchor + `1h..6h` checkpoints of all 3 arms vs `native-v4`,
  - pairwise H2H (`exit-hybrid vs pure-rl`, `exit-pure vs pure-rl`, `exit-hybrid vs exit-pure`) across hourly milestones.
- Verify `100%` deal completion, zero truncations/errors, and exact checkpoint digests via `python -m experiments.search_exit --source ...`.

### Pass 5 — Report, ledger, defaults & PR readiness
- Write the decision-ready report in `experiments/reports/search_exit.md` covering:
  1. Optimized ExIt throughput (labels/s, updates/hr, GPU util %, phase breakdown before vs after).
  2. CPU + training-curve optimization findings (`exit-hybrid` vs `exit-pure` vs `pure-rl`, including `exit-pure`'s discarded unsearched states analysis).
  3. Hardware recommendation for max learning/s vs learning/$ (L40S vs Colab L4 vs Blackwell from measured CPU/RAM/VRAM/GPU util).
  4. 6-hour wall-time learning curves on both `u400` and `u1600`.
- Update `experiments/search_exit.py` `report()` metadata and `experiments/ledger.tsv`, ensure verified throughput wins are promoted to code defaults, sync to `main` if PR #913 has merged, and run full targeted validation suite.
