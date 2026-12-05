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
cargo test --locked --manifest-path managym/Cargo.toml -p managym --features python --lib policy_input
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
- **MLX Metal inference**: `manabot/backends/mlx/` (trimmed forward-only files), loaded through `manabot/backends/inference.py::load_evaluator` after `select_device(checkpoints=)`. Registered evaluation (`eval/agent_loader.py`, workers, vector), Academy and sweep search (`sim/policy_provider.py`) all use it; search reads the critic through `evaluate`, scoring reads logits. Still inference-only.

## Affected surfaces and consumers

### 1. Metal inference and device selection

MLX loads fixed weights from portable v11 checkpoints, casts and encodes the
catalog once, then scores host-prepared decisions. The forward keeps padded
attention, column selection, GRU and transformer memory, and the critic. The
value token still enters object attention. Scoring returns float32 logits
without the critic; search calls `evaluate` for logits and value.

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
- `manabot/belief/demo.py` and `manabot/verify/{record_coverage,decision_profile}.py` use the framework-free `FreshPolicies` contract in `manabot/policy/protocol.py`. `BeliefDemoBackend` and `VerificationBackend` stay local to their consumers. Library modules stay free of backend imports, including under `TYPE_CHECKING`.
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

Reviews 1–3 settled F1/F3 (narrow `MLXBackend`, checkpoint-aware fallback, MLX-save refusal), R2-1..3 (capture in `torch/capture.py`, `select_device(checkpoints=)`, two-answer `ModelConfig` test) and R3-1 (aligned-bf16 learner scope); all built.

**Review 4 (built branch at `3de3db556c`, `.lf/scratch/concept-review.page.html`).** All five review-3 targets met. Training is Torch all the way down. What remains is the word "backend": a person chooses a device (`cuda|mlx|mps|cpu`), the code also has `resolve("torch"|"mlx")` whose arms no caller swaps.

- **R4-1 Metal is a device, not a backend.** Review says Fix here: delete `MLXBackend`, the MLX overload/arm of `resolve` and its `precision` parameter; `load_evaluator` calls `backends.mlx.checkpoint.load_policy(path, precision=)` directly; `mlx_available()` probes `mlx.core` lazily via a function in `backends/mlx/checkpoint.py` (keeps `test_only_the_mlx_backend_imports_mlx` as is); drop the `resolve("mlx")` doc blocks (`backends/mlx.md`, `backends/README.md:118`) and the MLX half of the resolver test. ~60 lines. **Not scheduled: it answers open question 2 ("retired or paused"), the fence over the 2026-11-12 multi-backend direction a person set.** Kept for `ship-review` as the first decision; if answered "retired" it is one short pass.
- **R4-2 `TorchBackend` properties with no caller.** Fixed in pass E. Removed `arrays`, `learner`, `state`, `rollout`, `deck_hypothesis`, `deck_hypothesis_fit`, `hand_prediction`, `hand_prediction_fit`, `belief_fit`, `name`, and `rl`. Tests and docs use direct imports for those Torch operations. `runtime`, `belief`, `collection` and the loaders keep callers.
- **R4-3 `PolicyFactory`/`FreshPolicies` defined three times.** Fixed in pass E. `belief/demo.py`, `verify/decision_profile.py` and `verify/record_coverage.py` import `FreshPolicies` from `manabot/policy/protocol.py`.
- **R4-4 Remove "backend" from `manabot/`** (~25 `resolve("torch")` sites, `TorchBackend`, `BACKEND`, `BackendName`, `Backend`, `SimulationBackend`, `SeededPolicyLoader`, `CheckpointReader`, the local Protocols, recipes' leftover `backend=` keywords incl. `recipes/belief_sampler.py` passing a Torch module). File Task — see Deferred.
- **Review 5 (at `b289129706`, 12,298 net lines removed outside scratch).** All three review-4 targets met; nothing new to build. About fifteen test lines still reach surviving members through `resolve("torch")`/`BACKEND` (four belief tests, `tests/model/test_checkpoint_binding.py:272`, `tests/academy/test_policy_runtime.py:144`); they mirror library callers and leave with R4-4. The scratch `ship-review.page.html` predates review 4 and lacks question 1; `ship-review` regenerates it.
- Notes, no change: `bench_learner` patching the loop's `Learner` is intended; `"backend": "torch"` / `"execution/backend"` are serialized keys and keep their spelling.

### Open questions (in `questions.md`; for `ship-review`)
1. **Multi-backend layout: retired or paused?** (was Q2; review 4 Q1). Recommended: retired, take R4-1 here (cheap to undo now; the expensive part — MLX training and the training protocols — is already deleted). Fence kept because the layout was a person's direction. Alternatives: keep the seam and decide with R4-4's Task; or "paused" and do not file R4-4.
2. **PR #736 (MTG-693) order.** Headless choice: this Task lands first; #736 rebases onto the trimmed MLX package.
3. **Compiled-vs-eager capture check.** Headless choice: rerunnable in `torch/capture.py`. Alternative: one-time gate, delete capture (freeze `4cd8e2b30fd3` holds it).
4. **Scene on Metal.** MPS fallback now; MLX Scene forward later? Doesn't change this Task.
5. **Aligned-bf16 bench arms runnable at HEAD.** Headless choice: yes, via `bench_learner`. Alternative: pin to `19cf5408d24b`.

## Review targets

All met (review 5, `.lf/scratch/concept-review.page.html`, at `b289129706`): `TorchBackend` keeps only members with callers; `FreshPolicies`/`PolicyFactory` are defined once in `policy/protocol.py`; R4-1 stands unbuilt as `ship-review`'s first question with its recommendation, and no doc presents `resolve("mlx")` as the future direction. No build pass remains; the outer loop advances to `ship-review`.

## Deferred findings

- **R4-4 Remove "backend" from `manabot/`** (supersedes review-1 F2 second half). File Task, dependency PR #736 (it rewrites `BackendPolicy` and adds `PolicyEvaluator[BackendPolicy]` in the same files). Review 4 recommends filing now rather than waiting on question 1; filing is `ship-review`'s call. ~25 call sites, one pass.
- **Frozen experiments no longer run at `main`.** Drop (frozen evidence): `experiments/tla_teacher_actor_rows.py:216` passes `backend=resolve("torch")` to `self_play` and names the deleted `training/state/backend.py`; `experiments/mini_baseline_backends.py` builds `BaselineConfig(backend=...)`. Report tests pass. One line in ship-review so nobody expects to relaunch them.

## Passes

- Docs written first in `87f999e25f`; they describe the finished state, so the branch cannot ship in part.
- F3 checkpoint-aware device selection — `719285c340` (303 tests passed in 174.6 s from `e5fb897a72`, incl. Apple GPU float32/bf16; public API, Ruff clean).
- Synced `main` 4c92fda1b4 (MTG-689 default Inductor `torch.compile`): pass B's `Learner` edits keep its compile cache and `eager_forward()` paths.

- Pass A removed MLX training and the cross-backend parity harness, kept Torch update capture, and consolidated checkpoint-aware selection in `9dd21d8a709788c1b198fe5bcc75536eff90014b`. The verifier passed from `aec3beea59` in 395.366 s (642 Python passes, 2 skips, 344 Rust passes). The vector and worker fixtures, public API check, Ruff, all three Etude compile declarations and a Torch-free Metal bf16 smoke check also passed.

- Pass B converted updates and save admission in `fdeb8f41de` (verifier 785 passed, 3 skipped in 241.139 s from `13acc28972`, directed checks 106 passed in 82.41 s). `c2eca005df` converted the loop, state and maintained callers, deleted `training/state/backend.py`, and scoped the aligned-bf16 learner settings. The verifier ran from `14d25f5b4a` with 536 passes in 305.012 s. The remaining directed experiment, readback, portable Adam, Scene, historical measurements and baseline report tests had 89 passes and 3 skips in 190.77 s. The bench wrote its SDPA receipt and update-1 policy in 15.71 s. The local Etude smoke wrote its update-2 policy and save in 10.92 s. Batch inspection and a one-update CPU history-off case passed, along with the public API snapshot, Ruff, and five context-doc checks (0.06 s). Hardware CUDA checks defer to CI.

- Pass C removed the retired layouts and their native buffers in `9ec4b81bfe`. The verifier from `0e23c0b285` atomically rebuilt the dev extension and passed 258 Python and 345 Rust tests in 169.976 s. The native policy-input unit test passed in 104.27 s including compilation. The bindings check passed in 24.58 s. The 66 directed tests passed in 75.23 s, including Metal float32 and bf16 parity. The public API check passed in 2.03 s. Changed-file Ruff and Rust formatting checks passed. The acceptance command now enables the `python` feature that exposes the Rust policy-input unit test.

- Pass D matched the docs to the implementation in `e0bf77de5c`, removed the
  deleted MLX belief module from the local search implementation digest, and
  added live recent-event and belief rows to Metal parity. The broad Ruff
  check also required one inherited import-order correction.
  - The diff verifier from `f8009374f7` rebuilt the dev extension and passed
    239 tests in 22.461 s, including the expanded Metal parity fixture.
    The five-file evaluation group passed 122 tests in 196.85 s with no
    skips on MLX 0.32.4 with Metal.
  - The two-deal `w160l8` quickstart used two MLX bf16 workers and verified all
    eight game replays in both standalone vector and managed Etude mode
    (5.96 s and 9.29 s end to end).
  - Torch 2.15 local training wrote raw policy and learner saves after two
    CPU updates and one MPS update (13.45 s and 8.31 s). A live CPU save
    resumed on MPS at update 2 with `run/sampling_reseeded=1` in 6.67 s.
    The directed training group passed 94 tests in 103.97 s. Two CUDA-only
    readback cases and the real CUDA parity rerun remain for CI.
  - Contracts, context docs, native preparation, local evaluation and search
    passed 163 tests in 71.00 s. The public API snapshot matched in 1.63 s.
    The Rust policy-input test and bindings check passed in 83.37 s and
    15.58 s. Ruff passed in 0.14 s and `git diff --check` passed.
  - The diff against `origin/main` outside `.lf/scratch` removes 12,829 net
    lines. The reading order is in `.lf/scratch/tour.yaml`.

- Pass E trimmed `TorchBackend` and shared the fresh-policy protocols in
  `045cffd611`. The diff verifier from `de9338d82c` passed 413 tests in
  122.374 s. Seat balance, record coverage and belief agent tests passed
  36 tests in 103.58 s. Public API and changed-file Ruff checks passed in
  2.40 s and 0.11 s. The decision-profile, record-coverage and belief-demo
  CLI smoke passed in 9.47 s.

- Compression at `25435434e2` removes another 123 net lines outside scratch,
  bringing the branch reduction to 12,421. Metal float32 and bf16 logits and
  values passed parity on all four model fixtures. Focused CPU and MPS tests
  covered bootstrapping, actor selection, gradients, update capture, teacher
  reuse and portable Adam. The first run had two stale fixture constructions
  after the mask became a derived property. Both corrected cases and the
  multi-epoch controls passed. Device selection, context docs, the public API
  snapshot, changed-file Ruff and formatting checks passed.

- Publication review synced `aed6729703` from `main`. Metal parity, Etude
  agent selection, the throughput CLI and the package and API contracts
  passed 140 tests. Torch continuation, warm forks, MPS training, capture
  replay and native preparation passed 88 tests. The public API check,
  Ruff, changed Rust formatting and `git diff --check` passed. Workspace
  Rust formatting flags `managym/src/agent/env/snapshot.rs` on the base.
  Real CUDA execution and compiled-versus-eager parity remain unverified.

## MTG-520 EMA export

Self-play warmup is opt-in. The shared loop uses completed outer updates, and
Etude saves the flag in the learning record. The prerequisite landed as
`8348fa79f1` in [PR #762](https://github.com/loopflowstudio/manabot/pull/762). Main retired
MLX training in `8dff6fcdab` during review. Torch/MLX continuation checks
passed at `3d96b7b1d2`. All ten selected Torch resume tests passed after sync.

The design and scoring plan are in `experiments/reports/tla_ema_warmup.md`.
One local two-stream smoke with the pinned teacher took a single CPU update,
peaked at 4.94 GiB RSS and wrote distinct raw and EMA records with matching
clocks (269 learner decisions). Both loaded for bf16 MLX evaluation.
Both holdouts resolved all 384 four-leg deals
per seed against the local pair in a declaration check.

The run step launches both MEDIUM seeds within the aggregate USD 12 limit,
then scores the completed pairs on mini-r2 and verifies all scheduled
outcomes. Neither Colab quote rented a machine. The launcher 0.5.3 here
required an explicit source for the quote, scoped to the experiment.
Etude admitted both seeds at `68f6cc57a634b62614b0996185b5650548e8f5ae`.
Colab refused G4 and L4 allocation. The shared Etude scheduler retains both
run IDs in the L4 queue. Resume from those IDs in the report. When an update-800
pair arrives, run Etude evaluation on mini-r2 and check all 6,144 games across
both seeds before publication. Production scoring and the export decision are pending.

The report step confirmed both runs remain queued with 0 updates and 0 of 6,144
games scored while three other experiments occupy active Colab L4 sessions.
`experiments/reports/tla_ema_warmup.md` now records the pending state in the
standard report layout (preserving the pre-scoring finding opening and dated
change log, moving run state and hashes to the appendix), `experiments/ledger.tsv`
remains unchanged (no verdict for an unrun protocol), and `tla_ema_warmup` is
registered in `tests/eval/test_experiment_files.py`.
