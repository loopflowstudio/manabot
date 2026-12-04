# MTG-733: Make Torch the sole training backend and keep MLX inference-only for fast Mac evals

Direction: "as of right now, mlx training is not really actually super important (mps is fine), but i do value fast evals on macs."

## User-visible outcome

- **Training authors and recipe operators** work in one statically typed PyTorch training stack (`torch.Tensor`, `torch.device`, `Learner`, `AdmittedRollout`) with no `UpdateBackend` / `SelfPlayBackend` protocol indirection, no `Learner.loss(closure)` wrapper, no `backend` parameter threaded through updates/loops/recipes, and no parallel MLX training or cross-backend parity harness to keep in sync. Every future training change lands once in Torch; a model change lands in Torch and, if it should evaluate on Metal, also in the MLX forward (a classification test forces that decision for every new `ModelConfig` field).
- **Mac evaluation users** keep fast Apple Silicon Metal evaluation (`float32` and `bf16` from `hidden_dim >= 160`, two-worker default, cached catalog programs) through `manabot/eval/agent_loader.py` (`mlx_logits` / `PolicyCache` / `eval/workers.py` / `eval/vector.py` / `experiments/eval_throughput.py`) backed by a lean, forward-only `manabot/backends/mlx/` package over `.safetensors` checkpoints.
- **External library consumers** see zero change to the published `manabot` and `managym` APIs (`scripts/public_api.py check` passes with zero recorded breaks).
- **Local scalar CPU evaluation (`manabot/eval/local.py`)** runs strictly on Torch CPU (one thread) without `--backend mlx`.
- **The compiled-versus-eager CUDA check stays rerunnable**: `manabot/backends/torch/capture.py` owns the captured update (`capture`, `minibatches`, `Targets`, `Settings`), so `experiments/tla_compile.py`'s `v3-parity-rerun` job can be repeated after a Torch upgrade or forward change; only the Torch-versus-MLX comparison goes.
- **A checkpoint MLX cannot score falls back instead of crashing**: auto-selection skips MLX for any checkpoint outside the MLX forward's supported `ModelConfig` set (Scene included) and an explicit `--device mlx` names the unsupported field.

**Done when:**
- The codebase is ~10,000+ net lines smaller (projected ~12,700–13,300 net lines) across `manabot/`, `managym/src/policy_input/`, `scripts/`, `docs/`, and `tests/`.
- Fast Mac evaluation through `manabot/eval/agent_loader.py` (`mlx_logits` / `PolicyCache`) passes forward `float32` and `bfloat16` parity against Torch across supported v11 architectures (including GRU and transformer decision memory, QK-RMSNorm, exclusive attention, FiLM, stream norms, value token, attention readout, WDL critic, recent events, hashed records, and belief inputs), and all managed-eval suites (`tests/eval/test_etude_agents.py`, `tests/eval/test_eval_throughput.py`, `tests/eval/test_vector_eval.py`, `tests/eval/test_eval_workers.py`) pass on Apple Silicon with `--extra mlx`.
- Torch CPU and MPS self-play training (`manabot/recipes/local.py`), warm-fork continuation, portable Torch cross-device continuation (`torch:cpu` / `torch:mps` / `torch:cuda`), `scripts/public_api.py check`, Rust `policy_input` tests, and all preserved package-boundary tests pass.

## Demo & acceptance check

**Demo (fast Mac Metal eval + Torch-only local training):**
```bash
# 1. MLX Metal fast eval parity (float32 + bf16, with & without GRU memory) and managed eval suites
uv run --extra dev --extra evaluation --extra mlx python -m pytest \
  tests/model/test_mlx_backend.py \
  tests/eval/test_etude_agents.py \
  tests/eval/test_eval_throughput.py \
  tests/eval/test_vector_eval.py \
  tests/eval/test_eval_workers.py -q

# 2. Torch self-play training smoke (CPU) + continuation, warm-fork, readback, and recipe tests
ETUDE_TRACK_DIR="$(mktemp -d)" uv run etude train manabot/recipes/local.py --experiment mtg733-smoke
uv run --extra dev --extra artifacts --extra evaluation python -m pytest \
  tests/training/test_torch_continuation.py \
  tests/training/test_warm_fork.py \
  tests/training/test_learner_readback.py \
  tests/training/test_portable_adam.py \
  tests/training/test_recipe_etude.py \
  tests/training/test_self_play_loop.py \
  tests/training/test_tla_trophy_recipe.py -q

# 3. Contracts, boundaries, native policy_input, and size check
uv run python scripts/public_api.py check
uv run --extra dev --extra mlx python -m pytest \
  tests/test_package_boundaries.py \
  tests/test_public_api_contract.py \
  tests/model/test_prepare_rows.py \
  tests/eval/test_evaluation_policy_inputs.py \
  tests/eval/test_local_evaluation.py -q
cargo test --manifest-path managym/Cargo.toml --lib policy_input
cargo check --manifest-path managym/Cargo.toml -p managym --features python
uv run --extra dev ruff check manabot tests scripts
git diff --stat origin/main
```

Expected result:
- Every pytest, cargo, and ruff command exits 0 with zero MLX-skipped regressions on Apple Silicon (`mlx 0.32.4`, Metal available, verified locally).
- `scripts/public_api.py check` prints `public API matches tests/public_api.json`.
- `git diff --stat origin/main` shows >10,000 net lines deleted.

## Source of truth

- **Portable policy checkpoints**: `manabot/policy/checkpoint.py` (framework-free `.safetensors` reader/writer, canonical parameter names, `world_binding`, `input_readings`). Both Torch and MLX inference load this container.
- **Host input preparation**: `manabot/policy/prepare.py` + `managym/src/policy_input/` (producing `Prepared[np.ndarray]` with `AttentionLayout` in `{"padded", "used_columns", "bucketed_columns", "live_tokens"}` and `FactLayout` in `{"padded", "used_columns", "bucketed_live_rows"}`).
- **Torch training**: `manabot/backends/torch/` (`policy.py`, `learner.py`, `rl.py`, `arrays.py`, `rollout.py`, `collection.py`, `state.py`, `runtime.py`, `checkpoint.py`, `belief*.py`, `deck_hypothesis*.py`, `hand_prediction*.py`, `scene_policy.py`) called directly by `manabot/training/` and `manabot/recipes/`.
- **MLX Metal inference**: `manabot/backends/mlx/` (7 trimmed forward-only files) selected exclusively through `manabot/eval/agent_loader.py` (`resolve("mlx", precision=...)` → `load_policy(path)` → `to("gpu")` → `prepare_inference()` → `evaluate_logits(batch)`).

## Affected surfaces and consumers

### 1. `manabot/backends/mlx/` (trimmed to 7 forward-only Metal inference files)
- `manabot/backends/mlx/__init__.py`: keep the `mlx.core` optional-extra import guard; narrow `_FILES` to `{"arrays", "checkpoint", "decision_memory", "gru", "object_attention", "policy"}`.
- `manabot/backends/mlx/arrays.py`: keep `mlx_device`, `precision_dtype`, `default_precision`, `to_mlx`, `to_numpy`; drop `FLOAT`, `training_precision`, `from_numpy`, `all_flags`, `read_diagnostics`, `float32`, `all_finite`, `flat_numpy`.
- `manabot/backends/mlx/gru.py`: keep `_gru_cell`, `_compiled_gru_cell`, `PackedGRU`, `final_rows`, and a simple forward-only `gru_recurrence` loop (~15 lines). Delete `_gru_cell_backward`, `_compiled_gru_cell_backward`, `previous_rows`, `@mx.custom_function`, and `@recurrence.vjp` (~90 lines). Forward arithmetic is bit-for-bit identical because the existing forward already ran `_compiled_gru_cell` per step.
- `manabot/backends/mlx/object_attention.py`: keep `qk_rms_norm`, `exclusive_projection`, and dense `[B, N, D]` `attend_objects`. Remove `CompactAttention` import and branches.
- `manabot/backends/mlx/decision_memory.py`: keep both `transformer` and `gru` encoders, **including the `fold` branch** (de-risk finding: `manabot/eval/agents.py:334` passes `memory_fold=model.decision_memory == "gru"` during managed evaluation). Drop `mx.stop_gradient` calls.
- `manabot/backends/mlx/policy.py`: keep `MLXActorCritic` with all checkpoint-loadable v11 modules (`Projection`, `RecentEventEncoder`, `ObjectAttention`, `AttentionReadout`, `SemanticCards`, `Facts`, `RecordReducer`, `SharedEffects`, `NameCandidates`, `Continuation`, `DecisionMemory`, belief embeddings, `focus_film`, `policy_film`, `stream_norm`, `value_token`, `value_readout`, `value_head`).
  - **De-risk finding (`value_token`)**: `MLXActorCritic._attend_objects` (`manabot/backends/mlx/policy.py:1260`) concatenates `self.value_token` into object self-attention, which changes `encoded_objects` and therefore policy logits. Keeping `value_token`, `value_readout`, and `value_head` in `__init__` preserves exact logit output AND keeps `assemble`'s strict 1-to-1 checkpoint parameter verification (`set(parameters) ^ set(expected) == set()`).
  - **De-risk finding (`mlx.rl` removal)**: `manabot/backends/mlx/policy.py:45-48` currently imports `expected_outcome` and `outcome_probabilities` from `mlx.rl` (which is deleted). Inline the 2-line WDL expectation (`probs = mx.softmax(raw, axis=-1); probs[:, 2] - probs[:, 0]`) in `MLXActorCritic.__call__` / `evaluate`.
  - **PR #736 compatibility (superseded by F1)**: #736's `load_evaluator` calls `resolve("mlx", precision=...)`, `backend.load_policy`, `model.to("gpu")`, `model.prepare_inference()`, `model.config` plus members this branch has no caller for (`belief_count_buckets`, `value_semantic`, `_admission_spec`, `host_forward`). Keep the first set and `attention_columns` handling; drop the rest and `evaluate()`; #736 restores what it needs on rebase.
  - Remove `ObjectEncoder`, `PolicyInference`, `CollectionMemory`, `frozen_state`, `forward_precision` master-weight-swap / `_cast_state` / `_master_parameters` / `set_precision`, `prepare` / `prepare_admitted` / `_prepare_observation` / `check_observation` / `object_trimming`, `bucketed_shapes`, `live_tokens`, `PackedAttention` / `_attend_groups`, `CompactAttention`, `sample` / `sample_logits` / `sample_rows` / `normalize_logits` / `win_probabilities` / `evaluate_probabilities` / `inference_scope` / `buffers` / `memory_gates` / `resident_bytes` / `admit_belief`.
  - Cast parameters once in `prepare_inference()` (and in `assemble()` when `precision` is explicit or width-resolved so a loaded policy always carries its target compute dtype without master-weight swapping).
- `manabot/backends/mlx/checkpoint.py`: keep `gru_name`, `put_parameter`, `mlx_names`, `mlx_parameters`, `assemble` (for `MLXActorCritic` only), and `MLXBackend` with only `name`, `precision`, `gpu_available()`, `clear_allocator_cache()`, `load_policy(path)` (F1). Delete `canonical_groups`, `canonical_from_mlx`, `policy_arrays`, `policy_buffers`, `save_checkpoint`, and all training/belief/parity/CPU-inference properties and methods on `MLXBackend`.

### 2. `manabot/eval/`, `manabot/sim/`, and `manabot/backends/__init__.py`
- `manabot/eval/agent_loader.py`, `agents.py`, `batch_play.py`, `vector.py`, `workers.py`, `experiments/eval_throughput.py`: MLX remains the default Metal accelerator on Apple Silicon (`CUDA -> MLX -> MPS -> CPU`, `bf16` for `hidden_dim >= 160`, 2 workers on MLX). Change (F3): `select_device` takes the checkpoint's MLX-scorability instead of `scene: bool`; Scene and unsupported-field checkpoints fall to MPS.
- **Decision made for review — remove `--backend mlx` from `eval/local.py`**:
  - Remove `local_cpu_backend` from `manabot/backends/__init__.py` (keep `resolve("torch")` and `resolve("mlx", precision=...)`).
  - Remove `--backend` CLI flag and `backend_name` threading from `manabot/eval/local.py`, `manabot/eval/evaluation.py`, `manabot/eval/match.py`, `manabot/sim/match.py`, `manabot/sim/native_game.py`, and `manabot/recipes/baseline.py:evaluate`. Scalar CPU local eval configures Torch CPU (one thread) directly via `resolve("torch")`.
  - *Passed over*: keeping `eval/local.py --backend mlx`, which would force retaining `configure_cpu_inference`, `seeded_inference` (currently depending on deleted `mlx/runtime.py`), `seed`, `PolicyInference`/`CollectionMemory`, scalar sampling (`sample*`, `win_probabilities`, `normalize_logits`), and `backend_name` plumbing across 6 files for slow CPU float32 scalar play.

### 3. `manabot/training/`, `manabot/recipes/`, `manabot/backends/torch/`, `manabot/policy/protocol.py`
- Delete `manabot/training/updates/backend.py` and `manabot/training/state/backend.py`.
- `manabot/policy/protocol.py`: delete `BackendLearner`; move `Targets` and `Settings` to `manabot/backends/torch/capture.py`. Keep `BackendName`, `Precision`, `InferenceResult`, `InferenceScope`, `BackendPolicy`, `PolicyLoader`, `CheckpointReader`, `Backend`, `SimulationBackend`, `SeededPolicyLoader`.
- `manabot/backends/torch/learner.py`: delete `Learner.loss`, `Learner.gradients`, `Learner.parameters` (parity-only; `Learner` is not in `PUBLIC_MODULES`).
- `manabot/backends/torch/checkpoint.py`: delete `TorchBackend.load`, `TorchBackend.parameter_layout`, `TorchBackend.gradient_layout` (parity-only; `PUBLIC_MODULES` only exports `load_checkpoint` and `save_checkpoint`).
- `manabot/backends/torch/state.py`: move `IncidentCapture` dataclass here (replacing `training/state/backend.py`), narrow `capture_incident` error parameter to `NumericalError`, and change `load_adam(...) -> None` (previously always returned `0`).
- `manabot/training/updates/{objective,decision_weights,health,selection,bootstrap,targets,damped_policy,ppo}.py`:
  - Import `torch` (`Tensor`) and `manabot.backends.torch.{arrays,learner,rl,rollout}` directly; drop `UpdateBackend` / `LossTerms` / `Array = Any` / `backend` arguments; restore concrete `torch.Tensor` / `torch.device` / `Learner` / `AdmittedRollout` types.
  - Inline minibatch forward + loss directly in `damped_policy.py` and `ppo.py`, removing the `_objective` closure and `learner.loss(_objective)` indirection.
  - **De-risk finding (generic learning boundary)**: `tests/test_package_boundaries.py:test_generic_learning_pieces_import_without_the_player` imports `manabot.backends.torch.learner`, which imports `manabot.training.updates.health`, with `manabot.training.rollout.*`, `manabot.backends.torch.rollout`, and `manabot.backends.torch.policy` blocked. Keep `AdmittedRollout`, `PackedActions`, and `ActorCritic` under `if TYPE_CHECKING:` in `health.py`, `objective.py`, and `decision_weights.py` so importing `learner.py` remains player-free.
- `manabot/training/state/{continuation,learner_checkpoint,incidents,policy_sources,training_setup}.py` and `manabot/training/loops/self_play.py`:
  - Import `manabot.backends.torch.*` directly; drop `default_backend()`, `require_continuation()`, and `backend` arguments throughout `self_play.py` (`self_play`, `fresh_iteration`, `create`, `step`, `publish`, `write_milestone`, `update_step`, `update_batch`, `self_play_games`, `device_settings`, `resume_training`, `deck_trainer`, `hand_trainer`, `teacher_policy`, `load_policy_input`) and `training/state/*`.
  - Retire `"mlx"` from valid `sampling_domain` values in `continuation.py` (keep `{"torch:cpu", "torch:mps", "torch:cuda"}` for portable Torch cross-device saves and deterministic `run/sampling_reseeded=1`). Remove `adam_steps_aligned` from `RestoredContinuation` and `self_play.py`.
  - Retain `"execution/backend": "torch"` in `self_play.py` logged rows and run records so historical dashboards and `tests/training/test_mini_backend_measurements.py` remain compatible.
  - Keep `admit_save_format` refusing both legacy `learner.pt` and pre-portable `training.safetensors` with clear error messages.
- `manabot/training/rollout/selection_data.py`: replace `SelectionBackend` with direct Torch checkpoint/predictor loading or a minimal local protocol; keep `manabot/training/rollout/numerics.py` (78L) intact so `PUBLIC_MODULES` (`open_collector(..., numerics=...)`) and fake-collector unit tests keep working cleanly.
- `manabot/training/learning.py`: delete `TrainingBackend`; simplify `recommended_training_precision(device: TrainingDevice, model: ModelConfig) -> Precision` to Torch-only (bf16 on aligned CUDA, float32 on CPU and MPS).
  - **De-risk finding**: `experiments/tla_aligned_bf16.py:349` (exercised by `tests/training/test_tla_trophy_recipe.py:92`) calls `recommended_training_precision(config.device, resolved_model, backend="torch")`. Update that one call to drop `backend="torch"`, leaving the experiment's settings, arms, and reports unchanged.
- `manabot/recipes/{builders,local,baseline,elemental,tla_trophy,belief_policy,belief_sampler}.py`:
  - Remove `SelfPlayRecipe.backend` and `backend_runs_on_device` validator from `builders.py`.
  - Remove `backend` field from `BeliefConfig` in `belief_sampler.py` and `validate_numerics`/`backend` check in `elemental.py`.
  - Call `manabot.backends.torch.runtime.admit_execution` and `self_play` directly without `resolve(config.backend)`.
- `manabot/belief/demo.py`, `manabot/verify/{record_coverage,decision_profile,learning_regression}.py`:
  - **De-risk finding**: these 4 modules imported `FreshPolicies` or `VerificationBackend` from `manabot/training/state/backend.py`, and `tests/test_package_boundaries.py:_backend_violations` scans module-scope `TYPE_CHECKING` imports of `manabot.backends.*`. Replace those 4 imports with tiny local `Protocol` definitions (3–5 lines each, matching `manabot/verify/decision_memory.py`), keeping all existing `backend=resolve("torch")` call sites working without breaking `_BACKEND_ENTRYPOINTS`.
- `scripts/inspect_batch.py`, `scripts/measure_history_off.py`: update `compute_batch_targets` and `update_damped_iteration` calls to drop the removed first `backend` argument.

### 4. Preparation layouts in Rust (`managym/src/policy_input/`) and Python (`manabot/policy/`)
- **De-risk finding**: verified via repository-wide grep that `"packed_groups"` / `PackedAttention` and `"live_rows"` were used exclusively by MLX learner compaction, and `CompactAttention` (`compact_attention`) was used exclusively by MLX `live_tokens=True`. Fast Mac eval (`manabot/eval/agents.py:prepare_batch`) uses default `attention="padded"`, `facts="padded"`, `include_programs=False`; Torch MPS uses `facts="bucketed_live_rows"` and `attention="bucketed_columns"`; Torch CUDA `live_tokens` reads `live_index` and `live_offsets` (never `compact_attention`).
- `managym/src/policy_input/slabs.rs`: delete `CompactAttention` struct and `Prepared.compact_attention`.
- `managym/src/policy_input/projection/attention.rs`: delete `CompactAttention` construction in `"live_tokens"` (avoiding wasted host work on CUDA `live_tokens` batches), remove `"packed_groups"` match arm, and delete `fn pack_attention`.
- `managym/src/policy_input/projection/records.rs` and `projection.rs`: remove `"live_rows"` match arm (keep `"padded"`, `"used_columns"`, `"bucketed_live_rows"`).
- `managym/src/python/policy_input_bindings.rs`: delete `CompactAttentionBuffers` and unused `Slab::Floats(Vec<f32>)`; return the 6-element `PreparedBuffers` tuple. (Private `_policy_input` / `_PreparedBuffer` are not in `managym/__init__.pyi`, so public API is unaffected.)
- `manabot/policy/prepare.py` and `manabot/policy/batching.py`: delete `CompactAttention`, `PackedAttention`, `V11Prepared.compact_attention`, `V11Prepared.packed_attention`; narrow `AttentionLayout` and `FactLayout`; unpack 6 elements from `plan.native.prepare(...)`.

### 5. Boundary tests and CI
- `tests/test_package_boundaries.py`:
  - Remove `test_updates_take_the_backend_as_an_argument` and `test_mlx_choice_inspection_without_torch` (+ `exercise_choice_inspection`).
  - Remove `manabot/backends/parity.py` from `_TORCH_NOT_YET_MOVED`, and exclude `manabot/training/` and `manabot/recipes/` alongside `manabot/backends/torch/` in `test_only_listed_modules_import_torch_outside_its_backend` and `test_only_composition_roots_choose_a_backend` (removing training/recipe entries from `_BACKEND_ENTRYPOINTS` and `_TORCH_LOOPS`).
  - Remove `_ROLLOUT_IMPORTS` and `training.updates.{ppo,damped_policy}` from `_TORCH_FREE_IMPORTS` in `test_imports_without_torch`, keeping `manabot.sim.search.sampling`, `manabot.sim.search.deck_worlds`, and all `manabot.belief.*` Torch-free modules.
  - **Preserve**: `test_evaluation_child_modules_import_without_array_framework`, `test_policy_contract_imports_no_array_framework`, `test_only_the_mlx_backend_imports_mlx`, `test_backends_never_import_each_other`, `test_simulation_never_imports_training`, `test_generic_learning_pieces_import_only_themselves`, `test_generic_learning_pieces_import_without_the_player`, `test_importing_the_resolver_loads_no_framework`, `test_backend_resolver_selects_configured_backends_and_names_missing_extras`.
- `.github/workflows/manabot-integration.yml`:
  - **De-risk finding**: lines 82 and 93 explicitly reference `tests/training/test_cross_backend_continuation.py`. Replace with `tests/training/test_torch_continuation.py` (which retains the 3 pure-Torch continuation tests from that file).

## Absent and error states

- **Missing `mlx` extra on macOS/Linux**: `resolve("mlx")` raises `ImportError` naming `'mlx'` extra (`uv sync --extra mlx`); `agent_loader.mlx_available()` catches `ImportError`/`RuntimeError` and returns `False`, so `select_device()` falls back to `mps` or `cpu`.
- **Checkpoint MLX cannot score requested on `mlx`** (Scene, or a `ModelConfig` field outside the MLX forward's supported set off its default): explicit `--device mlx` and `mlx_logits` raise `ValueError` naming Scene or the field; auto-selection falls to MPS.
- **Unsupported eval precision**: `tf32` on `mlx` raises `ValueError("precision tf32 requires CUDA")`; unknown precision raises `ValueError` before loading weights; `bf16` without Metal raises `ValueError("precision bf16 requires MLX with Metal support")`.
- **Retired `backend="mlx"` in recipe config**: `SelfPlayRecipe` and `BeliefConfig` use `extra="forbid"` (`Strict`/`RunSettings`), so `--config '{"backend": "mlx"}'` is rejected cleanly at config validation before opening any Etude run.
- **Retired `"mlx"` continuation save**: `restore_continuation` rejects `sampling_domain == "mlx"` with `ValueError("learner.safetensors: invalid sampling_domain 'mlx'")`; pre-portable `training.safetensors` and `learner.pt` saves continue to be refused explicitly by `admit_save_format`.
- **Retired prepare layouts**: `prepare(..., attention="packed_groups")` and `prepare(..., facts="live_rows")` raise `ValueError("unknown attention layout ...")` / `ValueError("unknown fact layout ...")` in both Python and Rust.
- **Incompatible checkpoint parameters on MLX load**: `mlx.checkpoint.assemble` checks `set(parameters) ^ set(expected)` and shapes, raising `KeyError`/`ValueError` naming any mismatch before allocating weights.

## Operational boundary

- **Fast Mac eval latency & memory**: `mlx_logits` casts weights once to `bfloat16` (for `hidden_dim >= 160`) or `float32`, caches catalog programs once on Metal via `prepare_inference()`, skips unused critic computation in `evaluate_logits()`, and calls `mx.clear_cache()` on `PolicyCache` eviction. No regression to the 2-worker MLX bf16 throughput path.
- **CUDA `live_tokens` host overhead**: removing `CompactAttention` eliminates unused `batches`/`slots`/`key_mask` allocations on every CUDA `live_tokens` preparation call.
- **CI 8-minute job budget**: deleting ~5,000 lines of MLX/parity tests reduces CI execution time; keeping `test_torch_continuation.py` sequential preserves deterministic CPU thread isolation.
- **Local memory budget**: all local validation runs use small test fixtures (`hidden_dim <= 64`, 2 streams) well under 2 GiB RSS on the 128 GiB M4 Max.

## Security and privacy

This change deletes dead backend code and simplifies internal training/inference types; it does not touch authentication, credentials, secrets, outbound telemetry, hosted index fetching, or deployment pipelines. `lf security-review` is not needed before delivery.

## Exclusions

- **Frozen historical experiments**: `experiments/mini_baseline_backends.py`, `experiments/tla_teacher_actor_rows.py`, and historical experiment reports under `experiments/reports/` stay untouched as frozen evidence. The maintained `experiments/eval_throughput.py` CLI and worker receipt use checkpoint-aware device selection. Remove the redundant `backend="torch"` kwarg in `experiments/tla_aligned_bf16.py` so `tests/training/test_tla_trophy_recipe.py` can keep testing its settings.
- **Pure RL math relocation**: moving `manabot/policy/returns.py` and `captured_observations.py` out of `manabot/policy/` is unblocked by this change and left for a separate Task.
- **Open PR merges**: PR #736 (`MTG-693`), PR #738 (`torch.compile`), PR #706/#708/#722 (credit clocks), PR #727 (cast-timing telemetry), PR #742/#743 (Scene), PR #536 (Rotisserie drafters) are not pulled in here (#738 landed on `main` as 4c92fda1b4 and is synced). MLX keeps only the #736 surface with callers here (F1).
- **External issue cleanup**: closing obsolete `MTG-562` is a tracker action outside this PR.

## What goes (and what survives)

### Files deleted (25 files)
- **MLX training-only (10)**: `manabot/backends/mlx/{rl,learner,optimizer,collection,rollout,runtime,state,belief_fit,deck_hypothesis_fit,hand_prediction_fit}.py`
- **MLX belief/search models (3)**: `manabot/backends/mlx/{belief,deck_hypothesis,hand_prediction}.py`
- **Parity / profiling (2)**: `manabot/backends/parity.py` (its ~30-line `minibatches` moves to `torch/capture.py` first), `scripts/profile_mlx_learner.py`. `manabot/backends/torch/capture.py` and a trimmed `tests/model/test_backend_capture.py` (capture-replay and `check_parity` tests) survive (concept review 2, finding 1).
- **Training backend protocols (2)**: `manabot/training/updates/backend.py`, `manabot/training/state/backend.py`
- **Tests (9)**: `tests/training/test_cross_backend_continuation.py` (replaced by lean Torch-only `tests/training/test_torch_continuation.py`), `tests/training/test_mlx_collection_readback.py`, `tests/training/test_mlx_compiled_adam.py`, `tests/training/test_mlx_continuation.py`, `tests/training/test_mlx_workflow.py`, `tests/training/test_update_backend_protocols.py` (2 Torch prefetch tests moved to `tests/training/test_learner_readback.py`), `tests/training/test_update_backends.py` (Torch-unique nonfinite-advantage & actor-filtered-penalty tests moved to `tests/training/test_learner.py`), `tests/training/backend_fixtures.py`, `tests/bench/test_mlx_learner_profile.py`

### Symbols & layouts removed
- `manabot/policy/protocol.py`: `BackendLearner` (`Targets` and `Settings` move to `manabot/backends/torch/capture.py`)
- `manabot/backends/torch/learner.py`: `Learner.loss`, `Learner.gradients`, `Learner.parameters`
- `manabot/backends/torch/checkpoint.py`: `TorchBackend.load`, `TorchBackend.parameter_layout`, `TorchBackend.gradient_layout`
- `manabot/backends/__init__.py`: `local_cpu_backend`
- `manabot/eval/local.py`: `--backend` CLI flag; `backend_name` threading across `eval/{local,evaluation,match}.py` and `sim/{match,native_game}.py`
- `manabot/training/learning.py`: `TrainingBackend`, `recommended_training_precision(..., backend=...)`
- `manabot/recipes/builders.py`: `SelfPlayRecipe.backend`, `backend_runs_on_device`
- `manabot/training/state/continuation.py` & `self_play.py`: `"mlx"` `sampling_domain`, `adam_steps_aligned`
- `manabot/policy/prepare.py` & `managym/src/policy_input/*`: `CompactAttention`, `PackedAttention`, `attention="packed_groups"`, `facts="live_rows"`, `Slab::Floats`

### Must survive
- Portable `.safetensors` checkpoint contract (`manabot/policy/checkpoint.py`) and Torch legacy `.pt` loader + `manabot.backends.convert`.
- Torch cross-device continuation (`learner.safetensors`, `sampling.safetensors` for `torch:cpu`/`torch:mps`/`torch:cuda`, deterministic `run/sampling_reseeded=1`) and warm-fork learner milestones (`NNNNNNNN-learner.safetensors`).
- Optional `mlx` dependency extra in `pyproject.toml`.
- Fast Mac Metal eval (`manabot/eval/agent_loader.py`, `agents.py`, `batch_play.py`, `vector.py`, `workers.py`, `experiments/eval_throughput.py`).
- All 15 `PUBLIC_MODULES` and `managym/__init__.pyi` / `managym/format.pyi` unchanged.
- Preserved package-boundary tests and the rescued Torch continuation, prefetch, and update-edge tests.
- `manabot/backends/torch/capture.py` (writer + `minibatches` reader + `Targets`/`Settings`) and `experiments/tla_compile.py`'s three declared jobs; the frozen run and receipt identities of that experiment.

## Concept reviews

**Review 1 (plan-only, 2026-12-04)** settled: F1 narrow `MLXBackend` (pass A), F3 checkpoint-aware fallback (built `719285c340`), MLX-save refusal message (pass B). Its F2 fence and open questions carry forward below.

**Review 2 (built branch at `303cf9b8ef`, `.lf/scratch/concept-review.page.html`).** Direction holds; the deletion stop was correct and exposed a misread: "capture one real update and replay it" is a Torch tool whose caller (`experiments/tla_compile.py` `v3-parity-rerun`) checks the default compiled CUDA path, not MLX parity.

- **R2-1 Captured update is one Torch module.** Fix here (pass A): move `minibatches` (from `parity.py`), `Targets` and `Settings` (from `policy/protocol.py`) into `manabot/backends/torch/capture.py`; rewrite its docstring (no "backend comparisons"/`backends.parity`); `tla_compile.py` changes three import lines; keep `test_backend_capture.py`'s capture-replay and three `check_parity` tests, drop its cross-backend ones; `tests/model/test_torch_backend_protocol.py`'s `parity.minibatch_loss` test follows the move or goes. Delete the rest of `parity.py` (~800 lines). Net deletion drops ~400 lines. *Passed over*: removing the `v3-parity-rerun` job (loses the only recheck of an in-use default); lazy imports in `train_parity` (leaves a declared job that fails when run). `experiments/mini_baseline_backends.py` stays frozen and unrunnable either way.
- **R2-2 `select_device` takes the checkpoints.** Fix here (pass A): one call `select_device(device=None, *, etude_device=None, checkpoints=())` reads headers and raises the reason itself; `match_mlx_unavailable_reason` becomes the seated checkpoint paths; throughput CLI passes `(args.checkpoint,)`; `play_deals` keeps its per-batch cache keyed on the path tuple; `mlx_checkpoint_unavailable_reason` stops appearing outside `eval/agent_loader.py`. Five callers with no checkpoint in hand (`agents.py:304 resident_policies()`, four experiment scripts) keep choosing MLX and raise a named `ValueError` at load for Scene — note only.
- **R2-3 Forcing test has two answers.** Fix here (pass A): the `ModelConfig` classification test requires every field to be in `MLX_MODEL_FIELDS` or in a test-local Torch-only list, with a failure message naming both choices. No production change. `MLX_MODEL_FIELDS` stays in `eval/agent_loader.py` (admission works with neither framework installed).
- **R2-4 `mlx.md` shows direct `resolve("mlx")` calls.** Drop while the Q2 fence holds; goes with `MLXBackend` if Q2 is answered "retired".

### Open questions (in `questions.md`; for `ship-review`)
1. **PR #736 (MTG-693) order.** Now conflicts with `main`. Headless choice (review 2 now recommends it too): this Task lands first; #736 rebases onto the trimmed MLX package.
2. **Multi-backend layout: retired or paused?** Expensive to undo. Fence kept: seam (`resolve("mlx")`, `MLXBackend`, composition-root boundary test, four local Protocols) stays outside training. Review recommends "retired". A person decides.
3. **Compiled-vs-eager capture check: rerun or one-time gate?** Headless choice: rerun (R2-1). Alternative: drop the parity job from the declaration and delete capture with parity (freeze commit `4cd8e2b30fd3` still holds it).
4. **Scene on Metal.** MLX Scene forward later, or MPS fallback long-term? Doesn't change this Task.

## Review targets

The next concept-review passes when, on the built branch:
1. `experiments/tla_compile.py` imports with `manabot/backends/parity.py` deleted; `Targets`, `Settings`, `capture`, `minibatches` live in `manabot/backends/torch/capture.py`; the capture-replay and `check_parity` tests pass; no MLX training module, `parity.py`, or Torch-vs-MLX comparison remains.
2. `select_device` takes `checkpoints=` and no module outside `eval/agent_loader.py` names `mlx_checkpoint_unavailable_reason`; Scene/unsupported-field fallback and the named `--device mlx` error still pass.
3. Adding a `ModelConfig` field fails a test whose message offers "add to `MLX_MODEL_FIELDS` (implemented in `mlx/policy.py`)" or "list as Torch-only".
4. `MLXBackend` exposes only `name`, `precision`, `gpu_available`, `clear_allocator_cache`, `load_policy`; `MLXActorCritic` has no public member without a caller besides `evaluate_logits`, `prepare_inference`, `to`, `config`.
5. `manabot/training/`, `manabot/recipes/` contain no `backend` parameter, `resolve(` call, `UpdateBackend`/`SelfPlayBackend`/`TrainingBackend`, or `Learner.loss` closure.
6. Restoring a save with `sampling_domain == "mlx"` raises a message telling the user to warm-start from the policy checkpoint.

## Deferred findings

- **Convert remaining `PolicyLoader`/`BackendPolicy` parameters in `verify/`, `sim/`, `eval/` to Torch types and delete `resolve`** (review 1 F2 second half). File Task once PR #736 lands and only if Q2 is answered "retired": #736 rewrites `BackendPolicy` and adds `PolicyEvaluator[BackendPolicy]` in the same files; ~25 call sites, one pass.
- **`mlx.md` "equivalent direct calls through `resolve("mlx")`" block** (R2-4). Drop: accurate under the Q2 fence; remove with `MLXBackend` if Q2 is "retired".

## Passes

- Docs written first in `87f999e25f`; they describe the finished state, so the branch cannot ship in part.
- F3 checkpoint-aware device selection — `719285c340` (303 tests passed in 174.6 s from `e5fb897a72`, incl. Apple GPU float32/bf16; public API, Ruff clean).
- Synced `main` 4c92fda1b4 (MTG-689 default Inductor `torch.compile`): pass B's `Learner` edits keep its compile cache and `eager_forward()` paths.

### Pass A (next): Trim MLX to forward-only Metal inference, keep capture as a Torch tool, finish review-2 fixes
*Proves fast Mac Metal eval (`float32` + `bf16`, with/without GRU memory) works with all MLX training/belief/VJP/master-weight code gone, and the compiled-vs-eager capture check still imports and runs its tests.*
- R2-1 first: build `torch/capture.py` (`capture`, `minibatches`, `Targets`, `Settings`), repoint `tla_compile.py`, `test_backend_capture.py`, `test_torch_backend_protocol.py`; then delete `parity.py`. Do not change `tla_compile.py`'s run or receipt identities.
- R2-2 `select_device(..., checkpoints=())` across its six callers; R2-3 two-answer classification test.
- F1: narrow `MLXBackend` to `name`/`precision`/`gpu_available`/`clear_allocator_cache`/`load_policy`; drop `read_policy`, `metadata`, `evaluate()` and caller-less `MLXActorCritic` members.
- Delete the 10 MLX training files, 3 MLX belief files, `scripts/profile_mlx_learner.py`.
- Trim the 7 surviving MLX files (`__init__.py`, `arrays.py`, `checkpoint.py`, `gru.py`, `object_attention.py`, `decision_memory.py`, `policy.py`) to forward-only inference (keep `attention_columns`, `value_token`/`value_head`/`value_readout` parameters, `evaluate_logits`, `prepare_inference`).
- Remove `--backend mlx` / `local_cpu_backend` / `backend_name` from `backends/__init__.py`, `eval/{local,evaluation,match}.py`, `sim/{match,native_game}.py`, `recipes/baseline.py:evaluate`.
- Delete `test_mlx_collection_readback.py`, `test_mlx_compiled_adam.py`, `test_mlx_continuation.py`, `test_mlx_workflow.py`, `test_mlx_learner_profile.py`; replace `tests/model/test_mlx_backend.py` with a focused Metal inference & bf16 parity suite; drop MLX parametrization from belief tests and `test_local_evaluation.py`; remove `test_mlx_choice_inspection_without_torch` and `parity.py` from `tests/test_package_boundaries.py`.
- MLX training still referenced by `self_play`/recipes until pass B: if a deleted MLX module is imported from training, cut that branch in this pass rather than keep the module.
- **Check**: `uv run --extra dev --extra evaluation --extra mlx python -m pytest tests/model/test_mlx_backend.py tests/model/test_backend_capture.py tests/eval/test_etude_agents.py tests/eval/test_eval_throughput.py tests/eval/test_vector_eval.py tests/eval/test_eval_workers.py tests/eval/test_local_evaluation.py tests/belief/ tests/training/test_tla_trophy_recipe.py -q`, plus `uv run python -c "import experiments.tla_compile"`-equivalent discovery check.

### Pass B: Make `manabot/training/` and `manabot/recipes/` Torch-native with real `torch.Tensor` types
- `torch/capture.py` patches `PolicyInference.prepare`, `ActorCritic.forward_distribution`, `self_play.collect` and `MinibatchReadback.add`; keep those names or move the patches with them (the retained capture tests fail if one moves).
- Make the retired `"mlx"` `sampling_domain` refusal say MLX training was removed and to warm-start from the policy checkpoint.
- Delete `manabot/training/updates/backend.py` and `manabot/training/state/backend.py`; remove `BackendLearner` from `policy/protocol.py`, `Learner.{loss,gradients,parameters}`, and `TorchBackend.{load,parameter_layout,gradient_layout}`.
- Convert `manabot/training/updates/*`, `manabot/training/state/*`, `manabot/training/loops/self_play.py`, `manabot/training/rollout/selection_data.py`, `manabot/training/learning.py`, and all recipes under `manabot/recipes/` to direct Torch types and calls (removing `Learner.loss(closure)`, `SelfPlayRecipe.backend`, `TrainingBackend`, `"mlx"` `sampling_domain`, and `adam_steps_aligned`).
- Update `experiments/tla_aligned_bf16.py:349`, `scripts/{inspect_batch,measure_history_off}.py`, and the 4 `belief/demo` + `verify/*` local protocols.
- Migrate Torch-only continuation tests from `test_cross_backend_continuation.py` to `tests/training/test_torch_continuation.py` (updating `.github/workflows/manabot-integration.yml`), rescue Torch prefetch tests from `test_update_backend_protocols.py` and Torch-unique update tests from `test_update_backends.py`, delete those 3 files + `backend_fixtures.py`, and update all remaining training/model/package-boundary tests.
- **Check**: `uv run python scripts/public_api.py check`, `uv run --extra dev --extra artifacts --extra evaluation --extra mlx python -m pytest tests/training/ tests/test_package_boundaries.py tests/test_public_api_contract.py tests/model/test_torch_backend_protocol.py tests/model/test_fdn_capacity.py tests/verify/ -q`, and `etude train manabot/recipes/local.py`.

### Pass C: Retire MLX-learner-only preparation layouts (`packed_groups`, `live_rows`, `CompactAttention`)
- Remove `CompactAttention`, `PackedAttention`, `packed_groups`, `live_rows`, and `Slab::Floats` from `managym/src/policy_input/{slabs.rs, projection.rs, projection/attention.rs, projection/records.rs}`, `managym/src/python/policy_input_bindings.rs`, `manabot/policy/prepare.py`, and `manabot/policy/batching.py`.
- Rebuild `managym` atomically per `managym/AGENTS.md` and format Rust (`cargo fmt --manifest-path managym/Cargo.toml --all`).
- Update `tests/model/test_prepare_rows.py` and `tests/eval/test_evaluation_policy_inputs.py`.
- **Check**: `cargo test --manifest-path managym/Cargo.toml --lib policy_input`, `cargo check --manifest-path managym/Cargo.toml -p managym --features python`, and `uv run --extra dev --extra evaluation --extra mlx python -m pytest tests/model/test_prepare_rows.py tests/eval/test_evaluation_policy_inputs.py tests/model/test_mlx_backend.py tests/eval/test_etude_agents.py tests/test_public_api_contract.py -q`.

### Pass D: Verify documentation against implementation and run full acceptance verification
- Confirm the user-facing docs written in place match the built signatures, error messages, and test paths (and run `uv run --extra dev python -m pytest tests/infra/test_context_docs.py -q`):
  - `manabot/backends/mlx.md`
  - `manabot/backends/README.md`
  - `manabot/policy/README.md`
  - `manabot/README.md`
  - `manabot/AGENTS.md`
  - `manabot/training/AGENTS.md`
  - `manabot/eval/AGENTS.md`
  - `manabot/model/agent.md`
  - `manabot/recipes/tla_trophy.md`
  - `README.md`
  - `docs/evaluation.md`
  - `docs/training.md`
  - `docs/training-loop.md`
  - `docs/observation-and-model.md`
  - `docs/development.md`
  - `docs/experiments.md`
  - `docs/belief-and-memory.md`
- Run the full headless Acceptance Check (including `ruff check`, `scripts/public_api.py check`, MLX Metal eval + parity, Torch training smoke + continuation, Rust checks, and net line count check).
