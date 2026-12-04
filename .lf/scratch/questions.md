# MTG-733 questions and decisions made for review

- **Remove `manabot/eval/local.py --backend mlx` and keep MLX strictly behind `eval/agent_loader.py` (made for review, reversible).**
  The task brief flagged this as an open decision. Keeping CPU float32 scalar local eval on MLX would force retaining `configure_cpu_inference`, `seeded_inference` (currently importing `preserve_rng` from deleted `mlx/runtime.py`), `seed`, `PolicyInference`/`CollectionMemory`, scalar sampling (`sample*`, `win_probabilities`, `normalize_logits`), and `backend_name` threading through `eval/{local,evaluation,match}.py`, `sim/{match,native_game}.py`, and `backends/__init__.py` (`local_cpu_backend`). Fast Mac evals run through Metal `eval/agent_loader.py` (`mlx_logits` / `PolicyCache`), while `eval/local.py` already defaults to Torch CPU. Choosing Torch-only for `eval/local.py` makes `MLXActorCritic` and `MLXBackend` strictly single-purpose Metal inference.

- **Keep the three critic parameter groups for checkpoint admission.**
  The value token shapes object attention and therefore action logits.
  `value_head` and `value_readout` retain the saved parameter keys and shapes.
  The forward exposes `evaluate_logits` and skips critic evaluation.

- **Keep `manabot/training/rollout/numerics.py` and `manabot/belief/protocol.py`.**
  `numerics.py` (78L) backs the published `open_collector(..., numerics=...)` contract and fake-scope unit tests without circular Torch imports; `belief/protocol.py` (47L) preserves the Torch-free `manabot/sim/search/` and `manabot/belief/` boundary enforced by `tests/test_package_boundaries.py`.

- **Drop `backend` from `recommended_training_precision` and update the one call in `experiments/tla_aligned_bf16.py:349`.**
  `tests/training/test_tla_trophy_recipe.py:92` invokes `tla_aligned_bf16.settings(...)` at test time, which passed `backend="torch"`. Removing that redundant kwarg leaves all arms, settings, and reports in `tla_aligned_bf16.py` unchanged while keeping `manabot/training/learning.py` free of `TrainingBackend`.

- **Preserve `"execution/backend": "torch"` in `self_play.py` logged rows and run records.**
  Retaining this string key costs one line and keeps historical run-record schemas and `tests/training/test_mini_backend_measurements.py` compatible.

- **Preserve Torch-only continuation and prefetch tests when deleting multi-backend test files.**
  `tests/training/test_cross_backend_continuation.py` contains 3 pure-Torch tests (`test_torch_cuda_sampling_on_cpu`, `test_legacy_torch_save_is_refused`, `test_torch_cpu_safe_stop_matches_uninterrupted`) and is explicitly named in `.github/workflows/manabot-integration.yml` (lines 82 and 93). Move those 3 tests (plus an `"mlx"` domain refusal test) to `tests/training/test_torch_continuation.py` and update `.github/workflows/manabot-integration.yml`. Likewise rescue the 2 Torch prefetch tests from `test_update_backend_protocols.py` and Torch-unique update-edge tests from `test_update_backends.py` before deleting those files.

## From the 2026-12-04 concept review (need a person; recorded for ship-review)

- **PR #736 order (reversible).** Review recommends #736 lands first. #736 is open, not auto-merging. Headless choice: build on `main`, keep only the MLX surface with callers here (`resolve("mlx")`, `load_policy`, `gpu_available`, `clear_allocator_cache`); #736 rebases. Alternative: `lf sync` onto #736 before pass 1.
- **Multi-backend layout retired or paused? (expensive to undo).** The 2026-11-12 direction put Torch/MLX/JAX behind matched packages. This Task removes the seam from training only; the review proposes removing `resolve`'s MLX branch, `MLXBackend`, `test_only_composition_roots_choose_a_backend` and the four local Protocols too. Fence kept until a person answers.
- **Scene on Metal.** Write a Scene MLX forward later, or let Metal eval fall to MPS for Scene? Decides whether the unsupported-checkpoint fallback is long-term or a stopgap.

## MTG-689 sync

Main's VOW notes keep their paths. The CUDA compile plan, questions and tour
are archived in `mtg-689-review/`. CUDA compilation applies to v11 policies.
The benchmark pins the measured 2,000-update schedule while the standing TLA
recipe adopts 4,000 updates.
This sync target predates PR #736. The later landing of PR #736 or #738
owns enabling compile in `load_evaluator` and recording it in
`InferenceExecution`.

The installed Academy smoke test reproduced HTTP 500 with FastAPI 0.165.1
and OpenTelemetry 1.46. Disable FastAPI's OpenTelemetry log integration in
Academy while keeping the existing local logging and supported dependency range.

## MTG-733 sync

Keep the MTG-733 review notes and carry forward the MTG-689 additions from
main. Preserve CUDA forward compilation and its eager fallback in the
Torch-only training pass.

Keep the MLX model field allowlist in the evaluation loader alongside the
header check so admission works without Torch or MLX installed. Apply the
same check in the throughput CLI before choosing precision, and in its
managed worker when reporting the selected device.

## From the 2026-12-04 built-branch concept review

- **Captured update stays a Torch tool (made for review, reversible).** `experiments/tla_compile.py` (`v3-parity-rerun`) checks compiled vs eager CUDA on a captured update. Headless choice: keep `torch/capture.py` with `minibatches`, `Targets`, `Settings` moved in; delete the rest of `parity.py`. Alternative: treat the check as a one-time gate, drop the job from the declaration and delete capture (freeze commit `4cd8e2b30fd3` keeps it).
- **PR #736 now conflicts with `main`.** The review now also recommends this Task landing first; #736 rebases.

## Pass A

- The latest sync brought in the credit-assignment fork and probe. The fork
  uses the default Torch learner and the probe uses Torch because it samples
  trajectories and reads critic values. The published report retains the
  original MLX commands and receipts from the measured runs.
- The resolver owns missing-extra diagnostics. MLX uses a plain package
  initializer, and the serving path casts weights when preparing inference.

## Pass B

- The aligned-bf16 Etude jobs still customize learner creation through
  `_BenchRuntime`. Preserve that path until realignment decides how the jobs
  keep their fused Adam, compiled-forward, and SDPA receipt behavior. The
  update and save-admission refactor can stand on its own.

## From review 3 (branch at 47ed419561)

- **Aligned-bf16 bench arms stay runnable at HEAD (made for review, reversible).** `experiments/tla_aligned_bf16.py` builds its learner in a `patch.object(self_play_module, "Learner", build)` scope that passes `fused_adam`/`compile_forward` and attaches the SDPA receipt; the backend wrappers go. Alternative: pin the bench stage to `19cf5408d24b` and make `train` a plain `self_play` call.

## MTG-677 sync

CUDA v11 compilation stays scoped to registered checkpoint evaluation. Academy
and sweep forwards keep the eager execution measured in the search report.
Main's QA page keeps its path. The search QA source moves to
`scratch/search-sweep-qa.page.html` beside its screenshots.

Keep both vector readers during the credit-assignment sync. Search reads
terminal winners through `winner_indices`, and credit assignment reads live
decision counters through `_acting_player_clocks`.

Keep main's shared inference placement and Academy search on MLX. Search
needs the frozen critic and host input preparation. Regular evaluation still
calls the logits-only forward. The model-field admission check now lives in
shared inference so both registered evaluation and Academy use it.
