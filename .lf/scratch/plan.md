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

### 1. Metal inference and device selection

MLX loads fixed weights from portable v11 checkpoints, casts and encodes the
catalog once, then scores host-prepared decisions. The forward keeps padded
attention, column selection, GRU and transformer memory, and the critic
parameters needed to bind existing checkpoints. The value token still enters
object attention. The policy returns float32 logits without evaluating the critic.

`select_device(checkpoints=...)` uses the seated checkpoint headers when
considering MLX. Unsupported checkpoints fall through to MPS or CPU, and an
explicit MLX selection gives the refusal reason. Scalar local evaluation and
the credit-assignment probe use Torch. Managed evaluation retains Metal bf16
and the two-worker default.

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
- **Retired `"mlx"` continuation save**: format admission rejects it before constructing the learner and points to a fresh run warm-started from the published policy checkpoint. Pre-portable `training.safetensors` and `learner.pt` keep their dedicated refusals.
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

**Review 2 (built branch at `303cf9b8ef`)** settled R2-1 captured update in `torch/capture.py`, R2-2 `select_device(checkpoints=)`, R2-3 two-answer `ModelConfig` classification test (all built in pass A, `9dd21d8a70`); R2-4 (`mlx.md` direct `resolve("mlx")` block) waits on Q2.

**Review 3 (branch at `47ed419561`, `.lf/scratch/concept-review.page.html`).** Targets 1–4 and 6 met; target 5 not met: `SelfPlayBackend` still threads through `loops/self_play.py` (~20 signatures), `state/{learner_checkpoint,policy_sources}.py`, `rollout/selection_data.py`; `training/state/backend.py` exists; `recipes/{baseline,belief_sampler}.py` pass `backend=BACKEND`. The pass B stop was correct.

- **R3-1 The benchmark builds its learner in a scope, not through a backend.** Fix here (pass B). `experiments/tla_aligned_bf16.py` wraps the Torch backend (`_BenchBackend`, `_BenchRuntime`, `_bind_compiled_forward`, ~90 lines) only to reach the loop's `Learner(...)` call. Main has since made `fused_adam` and `compile_forward` `Learner` constructor arguments with the winning values as defaults, so at HEAD the wrapper already misbehaves (passes `fused_adam` only; on CUDA every arm gets the default compiled forward and the "compiled" arm compiles twice). Measured runs are safe: the report pins them to `19cf5408d24b`. Replace with `bench_learner(config, out, resolved)` returning `patch.object(self_play_module, "Learner", build)` where `build` passes `fused_adam=config.fused_adam, compile_forward=config.compile_forward` and attaches `_attach_sdpa_receipt` when `config.record_sdpa_receipt`; `train` calls `self_play(resolved, run, updates=config.updates)` inside it; drop `resolve("torch")`. Config, arm and job names and the report body stay; add one dated line to `experiments/reports/tla_aligned_bf16.md` that bench arms now set the learner's own `fused_adam`/`compile_forward`. Check: CPU smoke config (one update, two streams, `record_sdpa_receipt` on) writes `sdpa_receipt.json`. *Passed over (made for review, Q5)*: a `create_learner=` loop parameter (a knob for one concluded experiment); pinning bench jobs to `19cf5408d24b` (leaves ten arms whose flags HEAD ignores; Etude pinned-revision smoke unverified); `fused_adam`/`compile_forward` as SelfPlay settings (settled defaults become config).
- **R3 note: `experiments/gpu_packing_bench.py:542-570`** calls `device_settings`, `admit_policies`, `create`, `admitted_setup`, `self_play_games`, `write_run_record` with `backend`/`backend.state`/`backend.name`; drop those arguments in the same pass. `scripts/modal_gpu_bench.py` needs no edit.
- **R3 note: the four local Protocols** (`belief/demo.py`, `verify/{decision_profile,learning_regression,record_coverage}.py`) have one implementor each; build as planned under the Q2 fence.

### Open questions (in `questions.md`; for `ship-review`)
1. **PR #736 (MTG-693) order.** Now conflicts with `main`. Headless choice (review 2 now recommends it too): this Task lands first; #736 rebases onto the trimmed MLX package.
2. **Multi-backend layout: retired or paused?** Expensive to undo. Fence kept: seam (`resolve("mlx")`, `MLXBackend`, composition-root boundary test, four local Protocols) stays outside training. Review recommends "retired". A person decides.
3. **Compiled-vs-eager capture check: rerun or one-time gate?** Headless choice: rerun (R2-1). Alternative: drop the parity job from the declaration and delete capture with parity (freeze commit `4cd8e2b30fd3` still holds it).
4. **Scene on Metal.** MLX Scene forward later, or MPS fallback long-term? Doesn't change this Task.
5. **Aligned-bf16 bench arms runnable at HEAD?** Headless choice: yes, through the R3-1 learner scope. Alternative: pin the bench stage to `19cf5408d24b` and make `train` a plain `self_play` call.

## Review targets

Targets 1–4 and 6 of review 3 are met (captured update in `torch/capture.py`; `select_device(checkpoints=)`; two-answer `ModelConfig` test; minimal `MLXBackend`/`MLXActorCritic`; MLX save refusal says warm-start). The next concept-review passes when, on the built branch:
1. `manabot/training/` and `manabot/recipes/` contain no `backend` parameter, `resolve(` call, `SelfPlayBackend`/`UpdateBackend`/`TrainingBackend`, or `Learner.loss` closure; `manabot/training/state/backend.py` is deleted; `self_play.create` calls `Learner(...)` directly.
2. `experiments/tla_aligned_bf16.py` has no `_BenchBackend`, `_BenchRuntime` or `_bind_compiled_forward`; its CPU smoke config runs through the learner scope and writes `sdpa_receipt.json`; `tests/eval/test_experiment_files.py` and `tests/training/test_tla_trophy_recipe.py` pass.
3. `experiments/gpu_packing_bench.py` imports and its loop calls match the new signatures.
4. `belief/demo.py` and `verify/{decision_profile,learning_regression,record_coverage}.py` import nothing from `manabot/training/state/backend.py`, and the Torch-free verification/belief boundary tests pass.
5. Self-play still logs `"execution/backend": "torch"`; CUDA compile with eager fallback is unchanged.

## Deferred findings

- **Convert remaining `PolicyLoader`/`BackendPolicy` parameters in `verify/`, `sim/`, `eval/` to Torch types and delete `resolve`** (review 1 F2 second half). File Task once PR #736 lands and only if Q2 is answered "retired": #736 rewrites `BackendPolicy` and adds `PolicyEvaluator[BackendPolicy]` in the same files; ~25 call sites, one pass.
- **`mlx.md` "equivalent direct calls through `resolve("mlx")`" block** (R2-4). Drop: accurate under the Q2 fence; remove with `MLXBackend` if Q2 is "retired".

## Passes

- Docs written first in `87f999e25f`; they describe the finished state, so the branch cannot ship in part.
- F3 checkpoint-aware device selection — `719285c340` (303 tests passed in 174.6 s from `e5fb897a72`, incl. Apple GPU float32/bf16; public API, Ruff clean).
- Synced `main` 4c92fda1b4 (MTG-689 default Inductor `torch.compile`): pass B's `Learner` edits keep its compile cache and `eager_forward()` paths.

- Pass A removed MLX training and the cross-backend parity harness, kept Torch update capture, and consolidated checkpoint-aware selection in `9dd21d8a709788c1b198fe5bcc75536eff90014b`. The verifier passed from `aec3beea59` in 395.366 s (642 Python passes, 2 skips, 344 Rust passes). The vector and worker fixtures, public API check, Ruff, all three Etude compile declarations and a Torch-free Metal bf16 smoke check also passed.

- Pass B's update and save-admission portion is committed in `fdeb8f41de15e91995b76639a9a6b26b3cf76df6`.
  Damped policy and PPO call Torch directly, standard self-play recipes use the
  default learner, and MLX training saves point to a policy warm start.
  The verifier passed from `13acc2897258e1204c97f71529004e59c61a5e39`
  in 241.139 s with 785 Python passes and 3 skips.
  The directed tests passed 106 cases in 82.41 s, including the capture replay,
  MLX resume refusal, continuation, numerical readback, and recipe settings.
  The local Etude smoke finished in 11.52 s and wrote the update-2 policy and
  save. The public API snapshot and Ruff checks passed. CUDA hardware checks
  defer to CI.

### Pass B remaining (next pass)

Realigned by review 3. In one pass: replace the aligned-bf16 seam with the R3-1 learner scope and run its CPU smoke; then remove `SelfPlayBackend` and the state capability arguments from `loops/self_play.py`, `state/{learner_checkpoint,policy_sources,continuation,incidents,training_setup}.py`; convert `rollout/selection_data.py` and `recipes/{baseline,belief_sampler}.py` at their concrete call sites; move `IncidentCapture` into `backends/torch/state.py` and delete `training/state/backend.py`; add the four local Protocols; update `experiments/gpu_packing_bench.py`, `scripts/inspect_batch.py`, `scripts/measure_history_off.py`. Keep the recorded backend field and CUDA compile/eager fallback.
Check: directed tests from the demo step 2, `tests/test_package_boundaries.py`, `tests/eval/test_experiment_files.py`, the local Etude smoke, the aligned-bf16 CPU smoke, `scripts/public_api.py check`, Ruff.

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
