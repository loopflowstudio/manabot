# MTG-452: Collapse evaluation, simulation, and verification onto managym `GameRecord`, `RecordWalker`, and Etude

Direction: Unify every maintained evaluation entry point (local training checkpoint evaluation, card evaluation, standalone arbitrary checkpoint-vs-checkpoint matchups, and launched Etude trials) onto ONE vectorized runner (`manabot/eval/vector.py`), ONE game record (`managym.recording.GameRecord`), ONE replay verifier (`managym.replay.walk`), and ONE scheduler/store (Etude `evaluating` + `statsdb`); retire the parallel monitoring/scalar arena, pre-Etude HTML report prototype, and dead exp-09/C0/pre-v11 harnesses (~11,500+ net lines removed); and gate test-only orphan modules and untagged deprecation/compatibility shims in CI.

## Outcome & demo

- **User-visible outcome:**
  1. Vectorized Etude play (`manabot/eval/vector.py`, `manabot/eval/pairing.py`) runs `RecordedVectorEnv` → in-memory `GameRecord` → `managym.replay.walk` → Etude `Result(tables, blobs)` directly, with zero `/dev/shm` scratch directories, zero per-deal JSON/JSONL/gz file round-trips, zero `EvaluationKey`/`EvaluationRequest`/`CellPlan`, and zero `audit_view` fake `Command` reconstruction.
  2. Local training evaluation (`manabot/recipes/baseline.py` + `manabot/verify/learning_regression.py`), card evaluation (`manabot/eval/card_evaluation.py`), standalone arbitrary matchups (`manabot/eval/run.py`, supporting checkpoint-vs-checkpoint and code seats with `eval_workers` throughput), and launched Etude trials all settle through `eval/vector.py` + Etude `evaluating(..., resume=True)`.
  3. Resumed Etude tournaments keep stable participant keys across revisions (checkpoint identity follows checkpoint bytes/ABI/spec, never `world`, `writer_revision`, or `stored_programs`); `test_pairing_play.py` runs vectorized without the 60s wall-clock race; `card_page.py` and `cards.py` spell the play/draw filter by seat (`Seat` / `--seat`) matching `game_seat`.
  4. Dead exp-09/C0/pre-v11 verification harnesses, legacy scalar arenas, pre-Etude offline HTML report prototypes, and synthetic ContentPack adapters are deleted, reducing the codebase by ~10,000+ net lines while keeping `manabot/llm/`, `manabot/semantic/text_observation.py`, `manabot/sim/qwen_provider.py`, `manabot/sim/search/*`, `PUBLIC_MODULES`, and frozen experiment evidence intact.
  5. CI fails on any newly introduced non-public test-only orphan module in `manabot/` or `managym/academy/` and on any `DeprecationWarning`, `@deprecated`, or compatibility shim lacking a release-tested `# compatibility: remove in X.Y.Z (<graph name>)` marker.
- **Concrete headless acceptance check (demo):**
  ```sh
  uv run --no-sync python scripts/public_api.py check && \
  uv run --no-sync python -m pytest \
    tests/infra/test_module_hygiene.py \
    tests/infra/test_release.py \
    tests/test_package_boundaries.py \
    tests/eval/test_pairing_play.py \
    tests/eval/test_vector_eval.py \
    tests/eval/test_card_evaluation.py \
    tests/eval/test_standalone_eval.py \
    tests/verify/test_learning_regression.py \
    tests/sim/test_puct_compatibility.py \
    tests/sim/test_conditional_search.py -q
  ```
  Plus a direct local CLI proof running a bounded card verification and standalone checkpoint-vs-checkpoint Etude evaluation with resume:
  ```sh
  uv run --no-sync python -m manabot.eval.cards verify --games 8 --out /tmp/mtg452-cards-demo
  ```

## Source of truth & affected surfaces

- **Canonical records & authorities:**
  - **Game execution:** `manabot/env/failures.py::RecordedVectorEnv` (vectorized multi-slot play in `manabot/eval/vector.py`). Scalar `managym.recording.ScalarCapture` remains for single-game tools (`scripts/release/academy_replay_smoke.py`, search unit tests).
  - **Game evidence:** `managym.recording.GameRecord` (in-memory during play; embedded in gzipped `GameEvidence` blobs for Etude; written to `output_dir/failures/*.jsonl` only on failed legs or `keep_game_logs=True`).
  - **Replay verification & stats reduction:** `managym.replay.walk(record, capture_cards=...)` driving `manabot/eval/behaviour.py::Play` (in-memory, single pass) and `manabot/eval/card_metrics.py::game_card_tables` + `manabot/sim/card_evidence.py::encode_evidence` (pure in-memory gzip bytes → Etude `Result.blobs`).
  - **Scheduling, resume, storage, and queries:** Etude `etude.eval.tournament.evaluating(..., resume=True)` + `etude.eval.query.statsdb` / `manabot/eval/card_query.py::card_db`. Verified in kickoff probe: `etude-sdk` requires the `evaluation` extra (`duckdb`) for `evaluating` / `statsdb`, so `.github/workflows/baseline.yml` adds `--extra evaluation` to match `manabot-integration.yml` and `card-evaluation.yml`.
- **Every consumer & migration:**
  - `manabot/eval/pairing.py`: owns `PairingSpec`, `SeatedLeg`, `AdmittedPairing`, `admit_pairing` (admits any pair of `(CheckpointPlayer | Code, CheckpointPlayer | Code)` including `random`, `scripted_greedy`, `heuristic`, checkpoint, blanked memory, and `local_update`), `derive_player_seed` (precision-independent so `bf16`/`tf32` share `float32` seeds), `settle_pairing` (direct in-memory `walk` → `Result(tables, blobs)`), and `play_pairing` (thin 1-match delegate to `eval/vector.py::play_pairings`).
  - `manabot/eval/vector.py`: removes `CellPlan`, `retain_attempt`, `finalize_settled_cell`, `settle_record`, `pairing_attempt`, `EvalPerformance`, `sim/native_game`, `sim/evaluation_records`, `sim/supervision`. Holds typed `PendingLeg` / `ActiveMatch` / `SlotState`, stores compact runner metadata in `record.context["evaluation"]`, and settles finished deals in `replay_pool` purely in memory via `settle_pairing`.
  - `manabot/eval/agents.py`: extends `code_seat` to support `Code(name="random" | "scripted_greedy" | "heuristic", ...)` without requiring legacy `PlayerRegistration` blobs in `player.config`; drops `scalar_players` and `etude_registration` once all callers use `eval/vector.py`; omits `writer_revision` and `stored_programs` from `PlayerRegistration` hash/key identity.
  - `manabot/sim/registration.py`: removes `manabot.sim.execution` coupling; keeps `world`, `writer_revision`, and `stored_programs` readable on historical JSON while excluding them from `identity_sha256` (so player identity follows checkpoint bytes, ABI, and inference spec).
  - `manabot/sim/card_evidence.py`: removes `sim/evaluation_records.py` dependency; adds in-memory `capture_record_evidence(record, ...)` + `encode_evidence(evidence) -> tuple[bytes, EvidenceRef]` (keeping `GameEvidence` wire schema and `read_evidence` byte-compatible with stored Etude blobs).
  - `manabot/sim/replay.py`: slims from 657L to ~130L: keeps `ReplayReceipt` (preserving exact field names for `GameEvidence.replay_sha256`), `verify_record(record, ...)` over `managym.replay.walk`, a thin ~35-line historical Command-envelope fallback (digest + actor + winner check without `sim/frames.py`) for `manabot/sim/table_bots.py::verify_arena` and `card_query.py::audit`, and CLI `python -m manabot.sim.replay` delegating to `managym.replay.replay_failure_inputs`.
  - `manabot/eval/card_evaluation.py` & `manabot/eval/card_schedule.py`: `play_card_batch` / `play_card_match` run through `eval/vector.py::play_pairings` (no `play_cell`, no `MANABOT_CARD_OUTPUT` scratch dirs, no `EvaluationKey`); `CardConditions.key` becomes optional `dict[str, Any] | None` (readable on historical `tournament.json`, omitted on fresh runs); checkpoint entrants are seated by checkpoint bytes (`checkpoint_player(ref)`) rather than mutable `PlayerRegistration` blobs so resumed card tournaments never replay completed matches across revisions.
  - `manabot/eval/card_page.py` & `manabot/eval/cards.py`: rename the play/draw filter from `Position` / `positions` / `--position` to `Seat` / `seats` / `--seat` (URL hash key `seat`), matching `game_seat`.
  - `manabot/eval/run.py` (standalone arbitrary matchups, MTG-523): CLI & library entry point for arbitrary local two-player matchups (checkpoint vs checkpoint, checkpoint vs heuristic/random/scripted_greedy) on any `AuthoredMatchup` / `DeckMatchup` / default Allies-Lessons, backed by Etude `evaluating(..., resume=True)` + `eval_workers` (local throughput, own compute envelope and result contract).
  - `manabot/recipes/baseline.py` & `manabot/verify/learning_regression.py` & `.github/workflows/baseline.yml`: `report_recipe` evaluates initial (`00000000-raw.safetensors`) and endpoint checkpoints against `random` through Etude `evaluating(..., directory=directory / "evaluation", resume=True)` + `play_deals` (`eval/vector.py`), reads completed legs from `statsdb` to build `PairedDeal` cohorts, and retains failures explicitly without re-running completed deals on retry. Add `--extra evaluation` to `.github/workflows/baseline.yml`.
  - `manabot/eval/results.py`: drop `EvaluationRow` and `eval/models.py` import; keep only `RateInterval` and `bootstrap_mean_interval` (~30L).
  - `manabot/eval/tla_trophy_deals.py`: update `scoring_sources()` to remove deleted file paths.
  - `manabot/policy/catalog.py`, `manabot/model/world.py`, `manabot/semantic/learning.py`: `policy/catalog.py` reads `managym.catalog_tokens()` and `managym.content_pool(managym.WORLD_SETUP)` directly; `model/world.py` hashes `LearningSchema.load(DEFAULT_SCHEMA_PATH).raw` directly; `semantic/learning.py` drops pre-v11 `SemanticObjectProjection`, `SemanticObjectBatch`, `SemanticArtifactHeader`, and `BoundSemanticPack` (~560L removed).
  - `manabot/env/target_practice.py` & `manabot/verify/llm_opponent.py`: inline the two 5-line helpers (`find_cast_action`, `pass_index`) and `select_agent_action`.
  - `scripts/release/smoke.py`: move `EvaluationError` / `validate_registration_source` / `source_digest` into `manabot/eval/admission.py`; call `manabot.policy.catalog.catalog_tables` instead of `semantic/policy_catalog.py`.
  - `scripts/release/academy_replay_smoke.py`: write a native `GameRecord` via `managym.recording.ScalarCapture` instead of `sim/replay.py:record_actions`.
  - `scripts/play.py`: remove `"manabot.verify.util"` from `RUNTIME_IMPORTS`.
  - `scripts/bench_observation_support.py` & `manabot/verify/decision_memory.py`: call `managym.decision` (`DecisionFrame`, `Command`, `apply_semantic_command`) directly instead of `manabot.semantic.decision_contract`.
  - Active experiments: migrate `experiments/{tla_frontier,mana_taps,elemental_play,etude_execution,native_heuristic_v4,eval_throughput}.py` onto `eval/pairing.py` / `eval/vector.py` / Etude `Result` tables & blobs. Leave frozen historical receipts under `experiments/data/` and `experiments/protocols/` untouched.
  - `manabot/managym/__init__.py`: add `# compatibility: remove in 0.4.0 (manabot.managym engine alias)` deadline marker.
  - `tests/infra/test_module_hygiene.py`: new CI gate beside `tests/infra/test_release.py` (automatically executed by `python-unit` in `.github/workflows/ci.yml`).
- **Absent / error states:**
  - A failed/timed-out/truncated/command-capped leg sets `GameEnd(status="interrupted"|"failed", ...)` and `record.context["evaluation"]["failure"]`, yields `valid=False, score=None` in `plays`, `eligible=False, win=None` in `card_plays`, writes the failing `GameRecord` to `output_dir/failures/` if `output_dir` is given, and never silently scores as a loss or drops sibling valid legs in card evaluation.
  - A replay mismatch (`walker.stop.status == "diverged"` or outcome mismatch) marks `replay_passed=False` / `outcome="replay_failed"` and fails `valid` / `eligible`; for pairing deals, missing legs raise so Etude records the match as failed and retries on resume without replaying already-delivered deals.
  - `card_query.py::audit` continues to fail closed on any corrupt blob, mismatched digest, or replay divergence across both new `GameRecord` blobs and historical pre-`GameRecord` blobs.

## Boundaries & security

- **Performance & scale:**
  - Eliminates ~10 disk files + `/dev/shm` `TemporaryDirectory` + `shutil.copytree` + per-decision SHA-256 `audit_view` per deal.
  - Vectorized `play_pairing` runs all 4 legs of `test_pairing_play.py` concurrently in one `RecordedVectorEnv`, removing the serial 60s wall-clock timeout race (locally ~11s/case → ~1–2s/case; well under the 8-minute CI job budget).
  - Vectorized `report_recipe` runs all 4 legs × deals concurrently, shrinking `test_learning_regression.py` so it runs cleanly in CI (`manabot-integration.yml` `experiment` group + `baseline.yml`).
  - Keep local test runs bounded to small fixtures (no full-size 256-stream runs on the development host).
- **Package & API boundaries:**
  - Zero break to `PUBLIC_MODULES` or `managym/__init__.pyi` (`uv run --no-sync python scripts/public_api.py check` must pass without `--allow-break`).
  - `manabot/eval/vector.py`, `manabot/eval/pairing.py`, `manabot/eval/agents.py`, `manabot/sim/replay.py`, `manabot/sim/table_bots.py` remain Torch-free (`tests/test_package_boundaries.py`).
  - `manabot/sim/*` never imports `manabot.{training,experiment,reports,eval}`.
  - `manabot/*` never imports `managym.academy`.
- **Security:** No auth, secrets, outbound network requests, or new untrusted inputs are introduced (`lf security-review` is not required).

## What goes

- **Legacy evaluation & scalar arena modules (~3,500L):**
  - `manabot/eval/duel.py`
  - `manabot/eval/benchmark.py`
  - `manabot/eval/evaluate.py`
  - `manabot/eval/rating.py`
  - `manabot/eval/monitor.py`
  - `manabot/eval/local.py`
  - `manabot/eval/game.py`
  - `manabot/eval/evaluation.py`
  - `manabot/eval/match.py`
  - `manabot/eval/models.py`
- **Legacy scalar simulation & supervision modules (~1,550L):**
  - `manabot/sim/match.py`
  - `manabot/sim/native_game.py`
  - `manabot/sim/supervision.py`
  - `manabot/sim/frames.py`
  - `manabot/sim/execution.py`
  - `manabot/sim/performance.py`
  - `manabot/sim/evaluation_records.py`
- **Pre-Etude report builders & prototype (~2,600L):**
  - `manabot/reports/training.py`
  - `manabot/reports/inference.py`
  - `manabot/reports/evaluation.py`
  - `manabot/reports/self_play.py`
  - `experiments/report_prototype/` (`build.py`, `report.html`, `model.js`, `charts.js`, `README.md`)
  - `scripts/verify-eval-performance-report`, `scripts/verify-eval-performance-report.mjs`
  - `Evaluation Perf report proof` step in `.github/workflows/manabot-integration.yml`
- **Dead exp-09 / C0 / pre-v11 harnesses & orphans (~4,300L):**
  - `manabot/verify/competency.py`
  - `manabot/verify/scenarios.py`
  - `manabot/verify/scenario_validation.py`
  - `manabot/verify/checkpoint_scenarios.py`
  - `manabot/verify/decision_profile.py`
  - `manabot/verify/util.py`
  - `manabot/semantic/policy_catalog.py`
  - `manabot/semantic/decision_contract.py`
  - Pre-v11 projection & ContentPack classes in `manabot/semantic/learning.py` (~560L)
  - `manabot/sim/action/structured.py` (and empty `manabot/sim/action/` package)
  - `manabot/eval/training_corpus.py`
  - `manabot/eval/settings_fit.py`
- **Legacy tests & fixtures deleted (only testing deleted modules):**
  - `tests/eval/arena_fixture.py`
  - `tests/eval/test_arena_log_conformance.py`
  - `tests/eval/test_authored_matchup.py`
  - `tests/eval/test_deck_matchup.py`
  - `tests/eval/test_etude_agents.py`
  - `tests/eval/test_eval_performance.py`
  - `tests/eval/test_evaluation_match.py`
  - `tests/eval/test_evaluation_models.py`
  - `tests/eval/test_evaluation_policy_inputs.py`
  - `tests/eval/test_evaluation_reducers.py`
  - `tests/eval/test_inference_receipts.py`
  - `tests/eval/test_local_evaluation.py`
  - `tests/eval/test_mirror_admission.py`
  - `tests/eval/test_rating.py`
  - `tests/eval/test_retained_compute.py`
  - `tests/eval/test_training_corpus.py`
  - `tests/sim/test_structured_policy.py`
  - `tests/sim/test_tracking.py`
  - `tests/training/test_etude_evaluation.py`
  - `tests/training/test_head_to_head.py`
  - `tests/training/test_monitor_evaluation.py`
  - `tests/training/test_monitoring.py`
  - `tests/training/test_scenario_validation.py`
  - `tests/verify/test_checkpoint_scenarios.py`
  - `tests/verify/test_competency.py`
  - `tests/verify/test_seat_balance.py`
  - `tests/verify/test_util.py`
  - `tests/semantic/test_decision_contract.py`
- **Explicit exclusions (Keep Intact):**
  - `manabot/llm/`, `manabot/semantic/text_observation.py`, `manabot/sim/qwen_provider.py`, `manabot/verify/text_observation.py` (live root helpers used by `belief/demo.py`, `scripts/pinned_pilot.py`, 3 experiments, and 81 tests; plus LLM representation proof).
  - `manabot/sim/search/*`, `managym.bots` / `managym.academy.bots` (`manabot/sim/policy_provider.py`, `manabot/sim/table_bots.py`), active Etude report readers (`manabot/reports/{time_cohort,time_sources,belief,update_metrics}.py`), and `PUBLIC_MODULES`.
  - Frozen experiment protocols, receipts, and `experiments/data/` evidence (`policy-cpu-one-thread-one-pass` historical receipts stay untouched).
  - Historical one-off `experiments/evaluation_statistics_cost.py` (references archived commits `de878234`/`5af8490a`, untouched by CI or tests; leave frozen or mark archival — not imported by anything).

## Passes

### Pass 1: Direct `GameRecord` → `RecordWalker` → Etude `Result` in `eval/vector.py` & `eval/pairing.py` (risk-first)
- **Goal:** Prove the core replacement works end-to-end with zero `/dev/shm` scratch files, zero `audit_view`, and zero `EvaluationRequest`/`CellPlan`, while passing `card_query.audit(..., replay=True)` and fixing MTG-401 items #1 and #2.
- **Changes:**
  - Slim `manabot/sim/replay.py` to `ReplayReceipt` + `verify_record(record, capture_cards=..., reduction=...)` directly over `managym.replay.walk`, plus a thin historical Command-envelope fallback (no `sim/frames.py`) and CLI delegation to `managym.replay.replay_failure_inputs`.
  - Update `manabot/sim/card_evidence.py` with in-memory `capture_record_evidence` and `encode_evidence(evidence) -> tuple[bytes, EvidenceRef]` (preserving `GameEvidence` wire schema and `read_evidence`).
  - Move `EvaluationError`, `source_digest`, `registration_source_paths`, `validate_registration_source` into `manabot/eval/admission.py`.
  - Update `manabot/sim/registration.py`: drop `sim/execution.py` dependency; exclude `world`, `writer_revision`, `stored_programs` from `identity_sha256` (MTG-401 #1).
  - Update `manabot/eval/agents.py`: support `Code(name="random" | "scripted_greedy" | "heuristic")` directly in `code_seat`; keep `PolicyCache` / `Sampler` / `NativeHeuristic` clean and Torch-free.
  - Rewrite `manabot/eval/pairing.py` & `manabot/eval/vector.py`: admit any pair of `(CheckpointPlayer | Code, CheckpointPlayer | Code)`; derive precision-independent player seeds; settle completed legs in `replay_pool` directly from in-memory `GameRecord` → `verify_record` (single `walk` pass running `Play()` + `capture_cards=True`) → `encode_evidence` → Etude `Result(tables, blobs)` with zero `/dev/shm` round-trips; implement `play_pairing` via `play_pairings`.
  - Update `tests/eval/test_pairing_play.py` (verify vectorized speed, no 60s race, resumed-tournament key stability across `writer_revision`/`stored_programs` changes, and `card_query.audit(db, track, replay=True)` pass) and `tests/eval/test_vector_eval.py`.
- **Check:** `uv run --no-sync python -m pytest tests/eval/test_pairing_play.py tests/eval/test_vector_eval.py tests/eval/test_batch_play.py tests/eval/test_eval_workers.py -q`.

### Pass 2: Unify baseline, card evaluation, standalone matchups, and active experiments; retire legacy arena & report prototype
- **Goal:** Migrate every maintained caller onto `eval/vector.py` + Etude and delete all legacy evaluation, scalar simulation, and pre-Etude report modules in the same pass.
- **Changes:**
  - Port `manabot/eval/card_evaluation.py` + `manabot/eval/card_schedule.py` onto `eval/vector.py::play_pairings` (supporting code-vs-code and checkpoint-vs-checkpoint without `play_cell` or `MANABOT_CARD_OUTPUT`); seat checkpoints by bytes (`checkpoint_player(ref)`); rename `Position` / `positions` / `--position` → `Seat` / `seats` / `--seat` in `manabot/eval/card_page.py` and `manabot/eval/cards.py` (MTG-401 #4).
  - Port `manabot/recipes/baseline.py` + `manabot/verify/learning_regression.py` onto Etude `evaluating(..., resume=True)` + `play_deals` (`eval/vector.py`) + `statsdb` reads; add `--extra evaluation` to `.github/workflows/baseline.yml` and un-ignore `tests/verify/test_learning_regression.py` in `.github/workflows/manabot-integration.yml`.
  - Add standalone arbitrary-matchup Etude runner `manabot/eval/run.py` (MTG-523: checkpoint-vs-checkpoint and code seats via `eval_workers` + Etude `evaluating(..., resume=True)`, with its own compute envelope and result contract, plus `tests/eval/test_standalone_eval.py`).
  - Slim `manabot/eval/results.py` (drop `EvaluationRow`), update `manabot/eval/tla_trophy_deals.py::scoring_sources()`, migrate `scripts/release/{smoke,academy_replay_smoke}.py`, `tests/fixtures/{evaluation_callbacks,trigger_order_server}.py`, `tests/training/{game_error_fixtures,test_game_errors}.py`, `tests/academy/{test_configured_launch,test_watch}.py`, `tests/sim/{test_puct_compatibility,test_local_update}.py`, and active experiments (`experiments/{tla_frontier,mana_taps,elemental_play,etude_execution,native_heuristic_v4,eval_throughput}.py`).
  - Delete all legacy eval/sim/report modules, `experiments/report_prototype/`, `scripts/verify-eval-performance-report{,.mjs}`, the `Evaluation Perf report proof` step in `.github/workflows/manabot-integration.yml`, and the legacy test files listed in **What goes**.
- **Check:** `uv run --no-sync python -m pytest tests/eval/ tests/verify/test_learning_regression.py tests/academy/test_configured_launch.py tests/academy/test_watch.py tests/sim/test_puct_compatibility.py tests/sim/test_local_update.py tests/training/test_game_errors.py -q`.

### Pass 3: Delete dead exp-09 / C0 / pre-v11 harnesses and semantic adapters
- **Goal:** Remove dead verification harnesses, pre-v11 semantic projection / ContentPack wrapping, and orphan modules cleanly.
- **Changes:**
  - Inline `find_cast_action` / `pass_index` into `manabot/env/target_practice.py` and `select_agent_action` into `manabot/verify/llm_opponent.py`; remove `"manabot.verify.util"` from `scripts/play.py`.
  - Delete `manabot/verify/{competency,scenarios,scenario_validation,checkpoint_scenarios,decision_profile,util}.py`, `manabot/sim/action/structured.py`, `manabot/eval/{training_corpus,settings_fit}.py`, `manabot/reports/self_play.py`, and their test files.
  - Update `manabot/policy/catalog.py` to read `managym.catalog_tokens()` + `managym.content_pool(managym.WORLD_SETUP)` directly; update `manabot/model/world.py` to hash `LearningSchema.load(DEFAULT_SCHEMA_PATH).raw` directly; strip pre-v11 projection & `BoundSemanticPack` from `manabot/semantic/learning.py`; delete `manabot/semantic/{policy_catalog,decision_contract}.py`; migrate `scripts/bench_observation_support.py`, `manabot/verify/decision_memory.py`, and surviving tests onto `managym.decision` and `manabot.policy.catalog`.
  - Clean `tests/semantic/test_text_observation.py` (drop `sim.frames.recorded_viewer_frame` checks), `tests/model/test_layer_input.py`, `tests/training/test_self_play.py`.
- **Check:** `uv run --no-sync python -m pytest tests/semantic/ tests/model/ tests/verify/ tests/sim/ -q`.

### Pass 4: CI reachability & deprecation-hygiene gates, boundaries, docs, and full validation
- **Goal:** Prevent future dead-module and untagged-shim accumulation in CI, reconcile boundary/release tests and docs, and verify the entire repo.
- **Changes:**
  - Tag `manabot/managym/__init__.py` with `# compatibility: remove in 0.4.0 (manabot.managym engine alias)`.
  - Add `tests/infra/test_module_hygiene.py` beside `tests/infra/test_release.py`:
    1. BFS reachability over `manabot/` and `managym/academy/` from production roots (`pyproject.toml` scripts/entry-points, `managym/pyproject.toml` scripts, `PUBLIC_MODULES`, `scripts/`, `experiments/`, `managym/` outside `academy/`, `.github/workflows/`, `__main__.py`, plus dynamic loader edges like `manabot._process` and `manabot.backends.<name>.checkpoint`), failing on any unlisted test-only orphan module or stale allowlist entry.
    2. Deprecation & shim hygiene check failing on any `DeprecationWarning`, `@deprecated`, or listed compatibility shim under `manabot/` and `managym/` lacking a `# compatibility: remove in X.Y.Z (<graph name>)` marker within its declaration window.
  - Update `tests/test_package_boundaries.py`, `tests/infra/test_release.py`, `.github/workflows/manabot-integration.yml` (remove deleted test file names from ignore/run lists), `docs/training.md`, `docs/evaluation.md`, and `manabot/eval/AGENTS.md` / `manabot/AGENTS.md` references to deleted modules.
  - Run the full validation suite: `scripts/public_api.py check`, `ruff check`, `tests/infra/`, `tests/test_package_boundaries.py`, `tests/test_public_api_contract.py`, `tests/eval/`, `tests/sim/`, `tests/verify/`, `tests/semantic/`, `tests/model/`, `tests/training/`, `tests/academy/test_configured_launch.py`, `tests/academy/test_watch.py`, and `python -m manabot.eval.cards verify --games 8`.
