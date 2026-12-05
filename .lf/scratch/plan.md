# MTG-452: Collapse evaluation, simulation, and verification onto managym `GameRecord`, `RecordWalker`, and Etude

Direction: Unify every maintained evaluation entry point (local training checkpoint evaluation, card evaluation, standalone arbitrary checkpoint-vs-checkpoint matchups, and launched Etude trials) onto ONE vectorized runner (`manabot/eval/vector.py`), ONE game record (`managym.recording.GameRecord`), ONE replay verifier (`managym.replay.walk`), and ONE scheduler/store (Etude `evaluating` + `statsdb`); retire the parallel monitoring/scalar arena, pre-Etude HTML report prototype, and dead exp-09/C0/pre-v11 harnesses (~11,500+ net lines removed); and gate test-only orphan modules and untagged deprecation/compatibility shims in CI.

## Outcome & demo

- **User-visible outcome:**
  1. Vectorized Etude play (`manabot/eval/vector.py`, `manabot/eval/pairing.py`) runs `RecordedVectorEnv` → in-memory `GameRecord` → `managym.replay.walk` → Etude `Result(tables, blobs)` directly, with zero `/dev/shm` scratch directories, zero per-deal JSON/JSONL/gz file round-trips, zero `EvaluationKey`/`EvaluationRequest`/`CellPlan`, and zero `audit_view` fake `Command` reconstruction.
  2. Local training evaluation (`manabot/recipes/baseline.py` + `manabot/verify/learning_regression.py`), card evaluation (`manabot/eval/card_evaluation.py`), standalone arbitrary matchups (`manabot/eval/head_to_head.py`, supporting checkpoint-vs-checkpoint and code seats with `eval_workers` throughput), and launched Etude trials all settle through `eval/vector.py` + Etude `evaluating(..., resume=True)`.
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
    tests/eval/test_head_to_head.py \
    tests/verify/test_learning_regression.py \
    tests/sim/test_puct_compatibility.py \
    tests/sim/test_conditional_search.py -q
  ```
  Plus a direct local CLI proof running a bounded card verification and standalone checkpoint-vs-checkpoint Etude evaluation with resume:
  ```sh
  uv run --no-sync python -m manabot.eval.cards verify --games 8 --out /tmp/mtg452-cards-demo
  ```

## Concepts

One paired deal has five nouns. Each gets one type and one owner; nothing else carries the same fact.

| Concept | Type and owner | Replaces |
| --- | --- | --- |
| A deal's schedule | `PairingSpec` plus `pairing_legs(match, spec) -> tuple[Leg, ...]` in `eval/pairing.py`. `Leg` is a frozen dataclass: `deal`, `index`, `seat_players`, `seat_decks`, `setup: MatchConfig`, `player_seeds`, `game` (the id below). | `EvaluationKey`, `EvaluationRequest`, `CellPlan`, `build_cell_plan` and the untyped `game: dict[str, Any]` on `PendingLeg` |
| What the runner knew about a leg | `LegContext` (pydantic) in `sim/card_evidence.py`, written once to `record.context["evaluation"]` before the record is digested. It is a wire format: stored blobs are validated against it. Keys keep today's spelling (`match_id`, `deal_seed`, `leg`, `seat_players`, `seat_decks`, `match_hypers`, `observation_hypers`, `runtime_identities`, `player_seeds`, `execution_limits`, `execution_seconds`, `failure`, `truncated`, `termination_reason`, optional `policy_action_cutoff`); reading ignores extra keys so blobs written with the older, wider context still validate. `GameEvidence.bound` and `card_schedule.admit_card_game` read this model, not a dict. | `sim/evaluation_records.py` (`bind_record`, `evaluation_metadata`, `recorded_metadata`, `evaluation_outcome`) |
| A leg after replay | `SettledLeg` dataclass in `eval/pairing.py`: `leg`, `valid`, `score` (candidate's, `None` when invalid), `failure`, `counts: tuple[PlayCounts, PlayCounts] | None`, `evidence: GameEvidence`, `blob: bytes`, `ref: EvidenceRef`. Produced by `settle_leg(leg, record) -> SettledLeg`: one `walk` with `Play()` and `capture_cards=True`. | `EvaluationRow`, `trace.json`, `statistics.json`, `attempt_play_counts`, `read_trace_evidence` |
| A deal's Etude result | `pairing_result(match, spec, settled) -> Result` in `eval/pairing.py` owns the `plays` and `behaviour` rows (moved from `benchmark.evaluation_tables`, columns unchanged) and joins `card_metrics.game_card_tables`. Every entry point returns this one `Result`; none declares its own tables. | `benchmark.evaluation_tables`, `pairing.pairing_result(result, out=, cards=)`, `card_evaluation.card_tables` |
| Who a seat is | Etude's `Player`: `CheckpointPlayer.key` (checkpoint bytes plus `config`) or `Code(name, config)`. Seat options the runner reads (`local_update`, `blank_decision_memory`, heuristic `version` / `max_actions`) live flat in `Player.config` and nowhere else. | `PlayerRegistration` in `Player.config["registration"]`, `checkpoint_player_spec`, `etude_registration`, `identity_sha256` |

Rules that follow:

- **One game id.** `Leg.game` is `f"{spec.arena}:{match.key}:{deal}:{leg}"`. It is `LegContext.match_id`, `GameEvidence.game` and `card_plays.game`. No `cell_id`.
- **One seed rule.** `derive_player_seed(spec, deal, participant)` hashes the arena name, content suite, deal and the participant's role (`candidate` / `opponent`). It reads neither player's bytes, precision nor registration, so an opponent plays the same random stream against every candidate on a deal (what a paired initial-versus-final comparison needs) and `bf16` / `tf32` share `float32` seeds. It is a new derivation and gets a new id, `pairing-deal-role-v1`; `arena-pair-deal-player-v1` stays the name of the retained one. Trajectories of stored games are reproduced by replaying their record, never by re-deriving seeds.
- **One verb per layer.** `vector.play_pairings` yields `(match, Result | error)`; `batch_play.play_deals` adds device grouping, the policy cache and `emit`; `workers.eval_workers` adds processes. `play_pairing` is deleted, not kept as a one-match delegate: `vector.py` imports `pairing.py`, so a delegate would make the two modules import each other, and its only remaining use would be tests comparing the vector runner with itself.
- **The independent check is the replay.** With the scalar arena gone, scalar-versus-vector parity tests have nothing to compare. What proves a vector game is real is `walk` re-executing it in a fresh scalar engine and matching digests and winner. Keep one test that corrupts a recorded action and sees `replay_failed`, so the control stays.
- **`PlayerRegistration` is not on the play path.** Admission (ABI, deck admission, open decklists for search kinds) runs on `CheckpointInputs` and `Player.config`. The model stays in `sim/registration.py` only where `sim/guidance.py`, `sim/players.py`, `scripts/release/smoke.py` and historical receipts read it. `identity_sha256` loses every caller in this Task and is deleted, not redefined: historical receipts recorded the old hash and must keep meaning what they say.

## Source of truth & affected surfaces

- **Canonical records & authorities:**
  - **Game execution:** `manabot/env/failures.py::RecordedVectorEnv` (vectorized multi-slot play in `manabot/eval/vector.py`). Scalar `managym.recording.ScalarCapture` remains for single-game tools (`scripts/release/academy_replay_smoke.py`, search unit tests).
  - **Game evidence:** `managym.recording.GameRecord` (in-memory during play; embedded in gzipped `GameEvidence` blobs for Etude; written to `output_dir/failures/*.jsonl` only on failed legs or `keep_game_logs=True`).
  - **Replay verification & stats reduction:** `managym.replay.walk(record, capture_cards=...)` driving `manabot/eval/behaviour.py::Play` (in-memory, single pass) and `manabot/eval/card_metrics.py::game_card_tables` + `manabot/sim/card_evidence.py::encode_evidence` (pure in-memory gzip bytes → Etude `Result.blobs`).
  - **Scheduling, resume, storage, and queries:** Etude `etude.eval.tournament.evaluating(..., resume=True)` + `etude.eval.query.statsdb` / `manabot/eval/card_query.py::card_db`. Verified in kickoff probe: `etude-sdk` requires the `evaluation` extra (`duckdb`) for `evaluating` / `statsdb`, so `.github/workflows/baseline.yml` adds `--extra evaluation` to match `manabot-integration.yml` and `card-evaluation.yml`.
- **Every consumer & migration:**
  - `manabot/eval/pairing.py`: owns `PairingSpec`, `Leg`, `pairing_legs`, `admit_pairing` (admits any pair of `(CheckpointPlayer | Code, CheckpointPlayer | Code)` including `random`, `scripted_greedy`, `heuristic`, checkpoint, blanked memory, and `local_update`, reading seat options from `Player.config`), `derive_player_seed`, `SettledLeg`, `settle_leg` (in-memory `walk`) and `pairing_result` (the `plays` / `behaviour` / card tables and blobs). It imports nothing from `eval/vector.py`. `play_pairing` is deleted; `experiments/opponent_memory.py` and the tests call `batch_play.play_deals`, and the scalar arm of `experiments/eval_throughput.py` (`run_scalar`, `ScalarTiming`) goes with the scalar runner.
  - `manabot/eval/vector.py`: removes `CellPlan`, `retain_attempt`, `finalize_settled_cell`, `settle_record`, `pairing_attempt`, `EvalPerformance`, `sim/native_game`, `sim/evaluation_records`, `sim/supervision`. `PendingLeg` holds a `Leg` (no `game` dict), `ActiveMatch` holds the `PairingSpec` and collected `SettledLeg`s, the slot writes one `LegContext` to `record.context["evaluation"]` when its game ends, and `replay_pool` runs `pairing.settle_leg` then `pairing.pairing_result` in memory.
  - `manabot/eval/agents.py`: extends `code_seat` to support `Code(name="random" | "scripted_greedy" | "heuristic", ...)` without requiring legacy `PlayerRegistration` blobs in `player.config`; drops `scalar_players`, `etude_registration`, `registration` and `checkpoint_player_spec`; `checkpoint_sampler` reads `local_update` / `blank_decision_memory` from `Player.config`.
  - `manabot/sim/registration.py`: removes `manabot.sim.execution` coupling and deletes `identity_sha256` (no caller survives). Every field stays readable on historical JSON. `require_open_decklists` takes the seats' kinds, not registrations.
  - `manabot/sim/card_evidence.py`: owns `LegContext` and the one reader of `record.context["evaluation"]` (replacing `sim/evaluation_records.py`); adds in-memory `capture_record_evidence(record, ...)` + `encode_evidence(evidence) -> tuple[bytes, EvidenceRef]` (keeping `GameEvidence` wire schema and `read_evidence` byte-compatible with stored Etude blobs).
  - `manabot/sim/replay.py`: slims from 657L to roughly 200L: keeps `ReplayReceipt` (exact field names, for `GameEvidence.replay_sha256`), `verify_record(record, ...)` over `managym.replay.walk`, and CLI `python -m manabot.sim.replay` delegating to `managym.replay.replay_failure_inputs`. Pre-`GameRecord` Command traces keep a real replay, `replay_trace(game)`: the ordinary-deck branch of `replay_environment` plus a loop that steps each recorded `offer_id` and checks the trace digest, pre/post state digests, actor and terminal outcome. It drops the viewer-frame, offer and rebuilt-Command checks that needed `sim/frames.py`; those receipt counters stay in `ReplayReceipt` and read zero. `table_bots.verify_arena` needs the engine at the end of that replay, so a digest-only check cannot serve it. Constructed-scenario traces (`scenario_root`) are refused by name: their producer is deleted.
  - `manabot/eval/card_evaluation.py` & `manabot/eval/card_schedule.py`: `play_card_batch` / `play_card_match` run through `eval/vector.py::play_pairings` (no `play_cell`, no `MANABOT_CARD_OUTPUT` scratch dirs, no `EvaluationKey`); `CardConditions.key` becomes optional `dict[str, Any] | None` (readable on historical `tournament.json`, omitted on fresh runs); checkpoint entrants are seated by checkpoint bytes (`checkpoint_player(ref)`) rather than mutable `PlayerRegistration` blobs so resumed card tournaments never replay completed matches across revisions.
  - `manabot/eval/card_page.py` & `manabot/eval/cards.py`: rename the play/draw filter from `Position` / `positions` / `--position` to `Seat` / `seats` / `--seat` (URL hash key `seat`), matching `game_seat`.
  - `manabot/eval/head_to_head.py` (standalone arbitrary matchups, MTG-523): `head_to_head(directory, candidates, opponent, deals, matchup, ...) -> list[DealScore]` and a CLI over it, for local two-player matchups (checkpoint vs checkpoint, checkpoint vs heuristic/random/scripted_greedy) on any `AuthoredMatchup` / `DeckMatchup` / default Allies-Lessons. It declares one Etude `Environment`, runs `evaluating(..., resume=True)` with `play_deals` (or `eval_workers`) as the callback, and reads `plays` back through `statsdb` into one `DealScore(candidate, deal, legs)` per completed deal. It emits the shared pairing `Result` and names precision with the existing `etude_compute_class`; it adds no table and no compute class.
  - `manabot/recipes/baseline.py` & `manabot/verify/learning_regression.py` & `.github/workflows/baseline.yml`: `report_recipe` calls `head_to_head(directory / "evaluation", [initial, endpoint], Code("random"), deals, ...)` and pairs the two candidates' `DealScore`s into `PairedDeal` cohorts. It owns no Etude or `statsdb` code of its own. A retry resumes the same directory, so completed deals are not replayed. The `seconds` budget becomes the per-game `game_seconds` plus the job timeout; `report_recipe` no longer keeps its own deadline loop. Add `--extra evaluation` to `.github/workflows/baseline.yml`.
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
  - `card_query.py::audit` continues to fail closed on any corrupt blob, mismatched digest, or replay divergence across both new `GameRecord` blobs and historical pre-`GameRecord` blobs. `audit(replay=True)` passes a blob only after the engine re-executed it (`verify_record` or `replay_trace`); a trace it cannot replay fails the audit by name and is never passed on a digest check.

## Boundaries & security

- **Performance & scale:**
  - Eliminates ~10 disk files + `/dev/shm` `TemporaryDirectory` + `shutil.copytree` + per-decision SHA-256 `audit_view` per deal.
  - `play_deals` runs all 4 legs of `test_pairing_play.py` concurrently in one `RecordedVectorEnv`, removing the serial 60s wall-clock timeout race (locally ~11s/case → ~1–2s/case; well under the 8-minute CI job budget).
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

### Pass 1: Direct `GameRecord` → `RecordWalker` → Etude `Result` — built (`010600ff03`, `1dd6fca54a`)
- Built: `LegContext`/`game_evidence`/`encode_evidence` in `sim/card_evidence.py` (a stored pre-change blob, `tests/eval/data/pairing_evidence_v1.json.gz`, validates and re-encodes byte for byte); `sim/replay.py::verify_record`; new `eval/pairing.py` (`Leg`, `pairing_legs`, `pairing-deal-role-v1` seeds, `admit_pairing` returning checkpoint inputs, `SettledLeg`, `settle_leg`, `pairing_result`); `eval/vector.py` writes `LegContext` into each record and `settle_match` settles in memory; `play_pairing` deleted; `code_seat` seats `random`/`scripted_greedy`; `checkpoint_sampler` reads `local_update` from `Player.config`; `require_open_decklists` takes seat kinds; `eval_throughput` scalar arm and `opponent_memory` `play_pairing` call removed. Verified: `verify_plan.py run --base 4a3e7b6620` 348 passed in 212.6s.
- Carried into Pass 2 (they delete with the legacy modules, not before): slim `sim/replay.py` to `ReplayReceipt` + `verify_record` + `replay_trace` + CLI (legacy `replay_game`/`audit_view` still serve `capture_verified_game`, `card_query.audit` and `table_bots`); move `EvaluationError`/`source_digest`/`validate_registration_source` into `eval/admission.py`; delete `identity_sha256`, `agents.registration`/`etude_registration`/`scalar_players`/`checkpoint_player_spec`; point `card_query.audit(replay=True)` at `verify_record`.
- Findings for Pass 2: `runtime_fingerprints` returns tuples, so normalize with `pydantic_core.to_jsonable_python` before it enters a record. `play_pairings` defaults `output_dir` to `ETUDE_OUTPUT_DIR` so launched trials keep failed records; invalid legs (all legs with `keep_game_logs`) land at `<out>/arena/<match key>/failures/<deal>.<leg>.jsonl`. `LegContext.termination_reason` is written only for failures. `card_schedule`, `cards.py`, `tla_scene_throughput` read `GameTrace.context` now. Card evaluation still runs `play_cell` and seats per-leg `allow_deck_repetition` from `checkpoint_player_spec` (registration blob); Pass 2 moves that flag flat into `Player.config`.

### Pass 2a: `head_to_head` and baseline — built (`e9e5e4a7a6`, `7f4e470c3b`)
- Built: `manabot/eval/head_to_head.py` (`HeadToHeadDeal` match config, `DealScore`, `local_player`, `play_batch` callback over `play_deals`, CLI per `docs/evaluation.md`); `tests/eval/test_head_to_head.py` replaces `tests/training/test_head_to_head.py`; `report_recipe` pairs `head_to_head` scores via `paired_deals` (the `seconds` budget is gone); baseline CI syncs `--extra evaluation`; integration CI runs `test_learning_regression.py` again. Verified: `verify_plan.py run --base 2c0d705995` 242 passed in 208.8s.
- Finding: Etude's explicit-match `evaluating(resume=True)` names its run from the match list, so `head_to_head` reads delivered deals from `statsdb` first and plays only missing ones (questions.md 21). The baseline recipe test spends ~13s in evaluation of ~110s; training and the 60s choice corpus are the rest.

### Pass 2b: Card evaluation — built (`1215c11985`, `4060e8d9eb`)
- Built: `card_evaluation` plays each deal's eight legs via `play_batch` over `play_deals` (`deal_spec`, arena `card-evaluation`) and returns `pairing_result`; `card_tables`, `play_card_match`, `_entrants`, `MANABOT_CARD_OUTPUT` scratch are gone. `CardEvaluationSpec.players` is a tuple of seat strings read by `head_to_head.seat` (checkpoint path or code name); `checkpoints`/`key` removed; `verification_spec` is `scripted_greedy` vs `random`. `CardConditions.key` optional; `admit_card_game` admits `candidate`/`opponent` games (mana settings from the game's own setup) and keeps the registration path for historical games. `card_query.audit(replay=True)` replays `GameRecord` blobs with `verify_record` (Command traces still on `replay_games` until `replay_trace`). `Position`→`Seat`, `--position`→`--seat`. Seat options `deterministic`/`allow_deck_repetition` read flat from `Player.config` (`agents.seat_flag`); `checkpoint_player_spec` deleted; `is_game_error` moved into `vector.py`. Verified: `tests/eval/test_card_evaluation.py` 39 passed; `test_pairing_play`, `test_vector_eval`, `test_head_to_head` 40 passed; `cards verify --games 8` passes (audit 8/8 replayed, ~20s); `verify_plan.py run --base 4d70db59ba` 274 passed in 58.5s.
- Not yet: `trace_card_tables`/`read_trace_evidence` in `card_metrics` (only `experiments/elemental_play.py` reads them now).

### Pass 2c: Experiment callers — built (`471b0ad643`, `1d07b24344`, `de537a82a3`, `5fc703e11e`)
- Built: `tla_frontier.play_batch` over `play_deals` (`pairing_spec` keeps the frozen-schedule and heuristic checks; report scores `plays`; the checkpoint-observation check is gone, admission validates seats). `mana_taps.play_batch` retains index-0 records (`keep_game_logs`) and `with_spot_checks` adds `mana_spot_checks` + record blobs; report scores `plays`. `etude_execution` plays `head_to_head` deals with `policies_for=measured_policies`. `native_heuristic_v4` summarizes emitted `plays` and replays retained records (`retained_counts`) for both seats' behaviour. `EvaluationError`/`source_digest`/`validate_registration_source` live in `eval/admission.py`; `smoke.py` reads them there. Tests: `test_pairing_play` frontier spec, scene-vs-v11 frontier deal, retained-record spot checks/behaviour. Verified: `test_pairing_play`, `test_experiment_files`, `test_head_to_head`, `test_evaluation_match`, `test_package_boundaries` 142 passed in 141.5s; `verify_plan.py` not run this pass.
- **Finding — `elemental_play` does not fit `PairingSpec`:** an Elemental match is one (cell, model seat) group playing ONE leg (0/3 cross, 4/5 mirror) across MANY deals; `PairingSpec` is one deal, all 4/8 legs, and `pairing_result` requires every leg. Proposal for Pass 2d: add `PairingSpec.leg_indices: tuple[int, ...] | None` (pairing_legs/expected games/pairing_result honour the subset), and in `elemental_play.play_batch` expand each group match into per-deal sub-specs whose results merge into one `Result` per group (pick the pairing leg whose candidate seat/deck match the group). Match keys stay (group config unchanged); game ids and scheduled seeds change, so retained Elemental groups replay only if their tournament is re-run. Then `trace_card_tables`/`read_trace_evidence`/`attempt_play_counts` delete.

### Pass 2d — built (`4102bb4637`, `d40bd7e44d`, `1dea6ade51`)
- Elemental plays single-leg deal matches through `play_deals` (`PairingSpec.leg_indices`); search tests verify records via `tests/fixtures/registered_game.py`; layer-input admission via `build_registered_player`. Elemental `games` keeps score/deck/opponent_deck/game_seat (questions 24–25).

### Pass 2e — built (`ba4e4967ad`, `e9fd4c6695`)
- Academy replay tests and the browser fixture play `tests/fixtures/evaluation_record.py` (one `play_pairings` leg, kept record). All "What goes" eval/sim/report modules, the report prototype, `evaluation_statistics_cost.py`, `checkpoint_scenarios`, `scalar_players`/`agents.registration`/`etude_registration`/`policies_for_match`, `identity_sha256`, `trace_card_tables`/`read_trace_evidence`, `capture_verified_game` deleted; `EvalCompute`/`EvalComputeV1` moved into `sim/registration.py`; `eval/results.py` keeps only `bootstrap_mean_interval`. `sim/replay.py` (356 lines) keeps `verify_record` + Command-trace `record_actions`/`write_trace`/`read_trace`/`replay_games`/`replay_environment`; its CLI is replaced by `python -m managym.replay` (questions 26–31). Live tests inside deleted files were kept (29). CI integration workflow, release.yml, docs and guides updated.
- Verified: `verify_plan.py run --base 56b41d4043` 653 passed, 2 skipped in 492.7s; `tests/eval/` 373 passed; academy + PUCT/local-update + learning regression 96 passed; `public_api.py check` clean. Not run: Academy Playwright `unified-replay.spec.ts` (release config; the fixture endpoint now returns a `GameRecord`) — CI.
- `scripts/check_loopflow_workflows.py` fails on the `academy` graph's step labels; this pass touched no graph (unrelated).

### Pass 3 — built (`8b05b96b67`, `13cb062085`)
- Deleted verify `competency`/`scenarios`/`scenario_validation`/`decision_profile`/`util`, `sim/action`, `eval/training_corpus`/`settings_fit`, `reports/self_play`, `semantic/policy_catalog` and the pre-v11 projection in `semantic/learning.py` (436 lines left: schema + `BoundSemanticPack` catalog binding). `decision_contract` kept (live; questions 32–34). Verified: `verify_plan.py run --base 56e17865aa` 434 passed in 328.5s; `tests/semantic tests/model tests/verify tests/sim` 1479 passed; `public_api.py check` clean.

### Pass 4 — built (`d99624be3c`, `0cabb55b2c`)
- `tests/infra/test_module_hygiene.py` gates test-only modules (reasoned `TEST_ONLY`: `reports.update_metrics`, `sim.guidance`, `sim.search.mirror_tree`, `training.loops.minimal`) and unmarked `DeprecationWarning`/`@deprecated`/`sys.modules` aliases; runs in python-unit, integration (model group) and both protocol drift steps. Its first run deleted `_process`, `env.opponents`, `training.coordinates`, `academy.semantic_boundary` (+tests), moved `verify/{action_cases,representation,trigger_order}` to `tests/fixtures/`, tagged `manabot.managym` for 0.4.0 (question 35). Verified: `public_api.py check` clean; ruff clean on Task files; infra+boundaries+public API+academy launch/watch 515 passed; `tests/eval` 363; sim+verify+semantic 589; model 885; training 907; `cards verify --games 8` 8/8 audited in 14s; `verify_plan.py run --base b6fe70355f` 505 passed in 233.8s. Deferred to CI: Academy Playwright `unified-replay.spec.ts`; `check_loopflow_workflows.py` still fails on the unrelated `academy` graph labels.

## Review targets

From the built concept review at `736f5c8559` (`.lf/scratch/concept-review.page.html`). All three are in `manabot/eval/head_to_head.py`, `manabot/eval/batch_play.py` and their tests.

1. **A head-to-head deal is one indexed Etude match.** `head_to_head.deal_matches` builds `Match(players, config)` with Etude's defaults (`games=1`, `index=0`), as card evaluation and `tla_frontier` do; no `index=None`. Etude keeps `index=None` only for released multi-game keys, and `admit_pairing` already calls it legacy. `head_to_head` takes each deal's leg count from `deal_spec(match).legs`, not `match.games`. `tests/fixtures/evaluation_record.py` stops rebuilding the match. Check: `grep -n "index=None\|games=" manabot/eval/head_to_head.py tests/fixtures/evaluation_record.py` is empty; `tests/eval/test_head_to_head.py`, `tests/verify/test_learning_regression.py` and the Academy replay tests pass. If Etude's explicit-match `evaluating` refuses indexed matches, record what it said in `questions.md` and leave the shape.
2. **A deal with an invalid leg is played again.** `head_to_head` counts a deal as delivered only when every leg has a score; a stored deal with a failed, truncated or replay-failed leg goes into `missing` and is replayed under its key (the query already reads `matches.newest = 1`). Check: a test in `tests/eval/test_head_to_head.py` stores a deal with one invalid leg, calls `head_to_head` again on the directory and gets that deal's `DealScore`. Update the docstring and `docs/evaluation.md` where they say an invalid stored deal is not returned.
3. **`batch_play.play_batch` is deleted.** Only tests call it; `tests/eval/test_batch_play.py` and `tests/eval/test_vector_eval.py` call `play_resolved` (keeping one duplicate-key test on `play_deals` / `resolve_pairings`). Check: `grep -rn "batch_play import.*play_batch\|play_batch(" manabot tests/eval/test_batch_play.py tests/eval/test_vector_eval.py` shows only Etude callbacks.

## Deferred findings

For `ship-review`.

- **Command-trace loop (separate outcome, needs a person; questions 13, 26).** `replay_environment` refuses a Command trace whose card digest differs from the running one, so `replay_games` verifies in practice only same-revision traces: those `record_actions` writes for `scripts/release/academy_replay_smoke.py` and tests. Dropping Academy's Command-envelope import and `verify_arena` from the `managym.bots` protocol would delete `record_actions`, `write_trace`, `read_trace`, `_replay_game`, `sim/frames.py` and `TrainingBots.verify_arena` (about 450 lines). Deferred because it changes an engine-side protocol and what `card_query.audit(replay=True)` says about historical Command-trace blobs.
- **`settle_leg` validates a `GameRecord` five times** through `GameTrace.context` / `.sha256`. Measured on a 517-action game: replay 729 ms, bind and encode 20 ms. Under 2% of a leg; leave.
- **Naming leftovers.** `leg_directory` ignores its `spec` argument and names `failures/` for a directory that also holds kept valid games (question 17). `card_evaluation` imports the seat-string parser `seat` from `head_to_head`'s CLI section. `sim.guidance` is test-only by allowlist (question 35).
- **`PlayerRegistration`** still serves `sim/guidance.py`, `sim/players.py` and `scripts/release/smoke.py` (question 14).

## User-facing docs (written ahead of implementation)

- **Edited paths:**
  - `docs/evaluation.md`
  - `docs/training.md`
  - `docs/experiments.md`
  - `docs/experiment-metrics.md`
  - `docs/engine-python.md`
  - `docs/academy.md`
  - `docs/workflows.md`
  - `manabot/README.md`
  - `README.md`
- **Design questions exposed while writing docs (defaults adopted in docs, reversible in Passes 1–2):**
  1. **`manabot.eval.head_to_head` CLI seat flag (`--candidate` vs. `--checkpoint`):** Should the repeatable candidate flag be `--candidate` (matching `head_to_head(..., candidates=...)` and allowing code-vs-code as well as checkpoint-vs-checkpoint) or `--checkpoint` (familiar from retired `manabot.eval.local`)? Docs currently use `--candidate`.
  2. **`manabot.eval.head_to_head` CLI `--precision` default (`auto` vs. `float32`):** Should `--precision` default to `auto` (via `recommended_eval_precision`, matching `eval_throughput.py` and stacking measured Apple Silicon / CUDA `bf16` wins by default) or `float32` (matching `PairingSpec.precision`'s Python default)? Docs currently specify `--precision auto`.
  3. **Directory for `keep_game_logs=True` (`<output_dir>/games/*.jsonl` vs. `<output_dir>/failures/*.jsonl`):** Documenting `--keep-game-logs` made it awkward to tell users that non-failing game logs land in `<output_dir>/failures/*.jsonl`. Should Pass 1 write failed legs to `<output_dir>/failures/*.jsonl` and `keep_game_logs=True` legs to `<output_dir>/games/*.jsonl` (and update `docs/evaluation.md` accordingly), or keep both in `failures/`? Docs currently follow the plan's `failures/*.jsonl` wording pending Pass 1.
