# MTG-734: Retire Academy's superseded Advice, Study-v1, Compound-Offer, and duplicate Trace/WS protocols and gate drift in CI

Direction: Retire the superseded Advice, Study-v1, single-step Study Retry, `CanonicalReplayV1`, Rust compound-offer lowering, legacy Trace/Watch routes, `/ws/play` 3x wire duplication, legacy WS `action`, and embedded `AuthorityTransition` scaffolding across `managym/`, `academy/ui/`, and `protocol/`, then enforce route, WS, schema, fixture, and compatibility-tag drift gates in CI.

## Decisions made for review

Headless kickoff committed to one design across the open decisions; each choice is reversible and flagged for `ship-review`:

1. **Retire single-step Study Retry ("Try another line", `study_branch.py`) alongside Study-v1 Evidence.**
   - *Why:* **Play on from here** (`new_game {"played_from": {"trace_id", "event"}}`) and **See its line** (`POST /api/traces/{id}/analyses/{analysis}/line`) already deliver multi-step forks from SQLite via `RecordWalker` without holding `env.clone_env()` roots in server RAM. Keeping single-step Study Retry would force retaining `study_branch.py`, `StudyPanel.svelte`, `study.svelte.ts`, `self._study_roots` (per-decision `env.clone_env()` on every live Play/Watch game and every `resume()`), 3 `/api/traces/{id}/decisions/*` + `/api/study-attempts/*` endpoints, and most of `replay_index.py`/`replay-index.ts`. Retiring it deletes ~1,100 additional net source lines and collapses Replay onto one model (`Recording` + `RecordWalker`).
   - *Passed over:* Keeping single-step Study Retry for Watch (bot-vs-bot games currently lack a "Play on from here" button; if Watch forks are wanted later, they belong on `played_from` + `RecordWalker`, not volatile RAM roots).
   - *Cost, stated plainly (concept review finding 1):* Study Retry is the only fork that works on a **watched or imported game** or on the **opponent's decision**; it works whenever the game is still in server memory (only "Reveal plans" always refuses, because production has no evidence provider). After this Task, watched games and opponent decisions have **no fork** until `played_from` widens. The PR message says so. The widening ("Play on from any recorded decision": `played_from {trace_id, event, seat}`, `_play_recorded_prefix` replaying both seats from the record, opponent chosen at the fork) is a separate `academy`-wave Task filed with this delivery.
   - **Needs a person (ship-review):** this narrows Wave measure 4 for a release. Headless run took the review's recommendation (retire now, file the Task). Alternative: hold Pass 2's Study Retry deletion until the wider fork lands — passed over because it keeps ~1,100 lines, per-decision clones and the second replay model, and blocks Pass 3.
2. **Retire unreferenced `POST /api/watch` alongside the 3 legacy Trace/Watch read routes.**
   - *Why:* Audit of all 34 HTTP routes in `managym/academy/server.py` found `POST /api/watch` has zero callers in `academy/ui/src/` (UI uses `POST /api/watch/setups/{handle}` and `GET /api/watch/setups/{handle}` via `watch-start.svelte.ts:34`; only `e2e/input-recovery.spec.ts` and `tests/academy/test_game_memory.py` hit `POST /api/watch`). Retiring `POST /api/watch` (while keeping internal `watch.create_watch()` called by `start_setup`) lets the CI route-reachability gate start with an **empty** allowlist.
   - *Passed over:* Allowlisting `POST /api/watch` as test-only.
3. **Keep `ChoiceStep` / `CandidateSource` / `ChoiceAnswer` additive in `protocol/experience-v1.schema.json` (`experience.rs`, `experience.py`, `types.ts`) until `0.4.0`, while deleting all ~1,850L of compound-offer lowering and duplicate types in `managym/src/agent/decision_surface.rs` now.**
   - *Why:* `decision_surface.rs` defines its own separate copies of `ChoiceStep`/`CandidateSource`/`ChoiceAnswer` and is completely independent of `experience.rs`. Meanwhile `protocol/experience-v1.schema.json` is packaged in `0.3.x` release wheels, hashed into `manabot/infra/provenance.py:experience_protocol_sha256`, and `InteractionOffer.choices: []` / `Command.answers: []` are required keys under `#[serde(deny_unknown_fields)]` on `bolt-target.json` and `manabot/sim/frames.py:frame_hash`. Tagging the unused `experience.rs` / `experience.py` / `types.ts` compound-choice definitions with `# compatibility: remove in 0.4.0 (experience-v1 compound choice fields)` keeps `0.3.x` patch-clean while guaranteeing automatic CI enforcement at `0.4.0` via `tests/infra/test_release.py::test_compatibility_removal_deadlines`.
   - *Passed over:* Mutating `protocol/experience-v1.schema.json` mid-`0.3.x` (breaking schema-level `$defs` for external v1 consumers).
   - *Distinct from the frozen decision keys (concept review finding 5, question 3a):* `DecisionOption`'s always-empty `"source": null`, `"help": null`, `"choices": []`, `Command.answers`, and the `object_candidates` numbering feed `decision_fingerprint` and snapshots. They stay as **untagged frozen spellings of decision schema version 8** until `SEMANTIC_DECISION_VERSION` next moves; a 0.4.0 tag would force a fingerprint/snapshot break at that release. Ship-review may choose 3b (tag for 0.4.0).
4. **Exclude sunsetting legacy Elemental / Allies-Lessons curated packs (`managym/academy/packs/{elemental-world,tla-gw-allies-jeong-vs-ur-lessons}`).**
   - *Why:* Both manifests are actively imported by `academy/ui/src/lib/components/DeckSelector.svelte`, `decks.ts`, `curated-pack.ts`, `scripts/release/validate.py:38`, and `e2e/{elemental-world,deck-browser,configured-launch}.spec.ts`. Their retirement depends on `MTG-388`'s setup/matchup picker work.
   - *Passed over:* Ripping out live deck-selector packs without `MTG-388`'s replacement default.
5. **Delete `protocol/fixtures/advice-belief-conditioned-v1.json` with the other 3 Advice fixtures and retire un-run historical `conformance/public_commitment_parity.py`? Keep frozen receipts untouched.**
   - *Finding:* `conformance/public_commitment_parity.py:540` hashes `protocol/fixtures/advice-belief-conditioned-v1.json` (`INT12_FIXTURE_SHA256`), and also imports `CanonicalReplayV1` and reads `session.authority_transitions`. It has **no test in `tests/`** and is **not run in CI** (`conformance/README.md:59` notes earlier public-commitment evidence remains bound to the revision that recorded it).
   - *Choice:* Delete all 4 `protocol/fixtures/advice-*.json` files plus `conformance/public_commitment_parity.py` and `scripts/verify-public-commitment-parity` (keeping the frozen historical JSON receipts under `conformance/public-commitment-parity-w17-{v1,v2}/` untouched).
   - *Passed over:* Keeping a dead 940-line Advice fixture and broken non-CI script alive solely for a historical revision's verifier.

## User-visible outcome

- **Academy researchers and players** keep Play, Watch, Replay, Review analysis + **See its line**, **Play on from here**, History resume, Arena/game-file import, Search, Open hands, Swap sides, grouped decisions and trained-checkpoint loading, with **faster live play** (~65% smaller `/ws/play` observation frames), **half the SQLite trace storage** (>50% smaller `attempts.trace_json`), and **zero per-decision `env.clone_env()` RAM accumulation** in long games. They lose single-step **Try another line** (Study Retry) and the "Reveal plans" panel (which always refused in production). Until the follow-up widens **Play on from here**, watched/imported games and the opponent's decisions cannot be forked (decision 1).
- **Engine and Academy contributors** work against one decision-surface projection (`Game::decision_surface()`), one grouped-decision compiler (`flow/decision_group/`), one replay model (`Recording` + `RecordWalker`), one frame per `/ws/play` message (`recovery.frame` on observation/game_over/refusals, `update.frame` on accepted commands — both experience-v1 types), and one protocol schema (`protocol/experience-v1.schema.json`).
- **PR authors and CI** get an automatic drift gate (`tests/academy/test_academy_drift_gates.py`) that fails any PR where the UI's calls and the server's surface differ: an HTTP route with no UI caller or a UI path with no route, a `/ws/play` message type the UI never sends, or a `protocol/` schema/fixture with no consumer. Undated compatibility tags stay covered by the existing `tests/infra/test_release.py::test_compatibility_removal_deadlines`.

## Acceptance check

Run end-to-end across Rust, Python, TypeScript, release smoke, and the new CI drift gate:

```bash
# 1. Rust debug suite for decision surface, experience protocol, and snapshot/rules consumers
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 \
  -E 'binary(experience_protocol_tests) | binary(rules_tests) | binary(conformance_tests) | binary(interchangeable)')

# 2. Rebuild and atomically install native extension, then verify public API & Python contracts
uv run --no-sync python scripts/public_api.py check
uv run --no-sync python -m pytest \
  tests/academy/test_academy_drift_gates.py \
  tests/academy/test_experience_protocol.py \
  tests/academy/test_authored_match_authority.py \
  tests/academy/test_authored_match_parity.py \
  tests/academy/test_learn_evidence.py \
  tests/academy/test_loyalty.py \
  tests/academy/test_server.py \
  tests/academy/test_watch.py \
  tests/academy/test_played_replay.py \
  tests/academy/test_played_analysis.py \
  tests/academy/test_played_on.py \
  tests/academy/test_resume.py \
  tests/academy/test_swap_sides.py \
  tests/env/test_decision_group.py \
  tests/env/test_game_snapshot.py \
  tests/infra/test_ci_selection.py \
  tests/infra/test_release.py -q

# 3. Frontend typecheck, unit tests, static build, and Playwright suites
npm --prefix academy/ui test
npm --prefix academy/ui run check
ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build
npm --prefix academy/ui run test:e2e:release
npm --prefix academy/ui run test:e2e:launch
npm --prefix academy/ui run test:e2e:policy
npm --prefix academy/ui run test:e2e:search
```

Expected result:
- Every command exits 0.
- `tests/academy/test_academy_drift_gates.py` reports 24/24 HTTP routes with a UI caller and every UI path literal with a route, 11/11 `/ws/play` inbound message types sent by `academy/ui/src/`, and 1/1 schema (`protocol/experience-v1.schema.json`) + 1/1 fixture (`protocol/fixtures/bolt-target.json`) consumed.
- Net diff removes >= 7,500 source lines (Rust + Python + TS) and >= 75,000 schema/fixture lines.
- Measured `/ws/play` `observation` payload shrinks by >= 60% and seeded complete-game SQLite `trace_json` shrinks by >= 50%.

## Demo

1. Run `uv run --no-sync python -m pytest tests/academy/test_academy_drift_gates.py -v` — shows every live Academy HTTP route, `/ws/play` message type, protocol schema, and fixture verified with zero dead surfaces.
2. Run a headless measurement snippet comparing a seeded UR-vs-GW game's `/ws/play` `observation` JSON bytes (single `recovery.frame` vs previous 3x `data`+`frame`+`recovery.frame`) and SQLite `attempts.trace_json` bytes (single `TraceEvent.observation` + slim `decision` + `presentation_tracks` vs previous `events`+`canonical_replay`).
3. Run `./scripts/play` (or `ACADEMY_STATIC_BUILD=1 npm --prefix academy/ui run build` + `academy_smoke.py` + `academy_replay_smoke.py`): play a game, open **History** (`/games`), inspect Replay + Review analysis (**See its line**), and click **Play on from here** to fork into a fresh game.

## Source of truth

- **Engine decision surface (`managym/src/agent/decision_surface.rs`, `managym/src/decision.rs`):** `Game::decision_surface()` produces action-aligned `DecisionProjection` (hashed into `decision_fingerprint()`). `Game::object_candidate_bindings()` directly produces `(offer_id, role, candidate_id, ObjectId)` bindings for `Game::bind_frame_candidates()` without constructing compound `ChoiceStep` trees.
- **Grouped human input (`managym/src/flow/decision_group/`):** Sole grouped-decision compiler (`decision_group_command`), completely decoupled from `decision_surface.rs` compound lowering (imports only `DecisionVerb`).
- **Live `/ws/play` wire envelope (`managym/academy/server.py`, `managym/academy/play_protocol.py`):** `RecoveryEnvelope` (`msg["recovery"]`) carries the frame on `observation` and `game_over` replies (`msg["recovery"]["frame"]`; the released name `recovery` stays even though it now names the ordinary observation); `command_outcome` continues to carry `update.frame` on accepted commands and `recovery` on duplicate/rejected commands. `REQUEST_TYPES` defines the 11 live inbound message types (no `action`).
- **Persisted trace & replay (`managym/academy/trace.py`, `attempts.py`, `recording.py`, `managym/replay.py`):**
  - One load-time upgrade in `attempts.py` turns an older row (`canonical_replay` present) into the new shape in memory, tagged `# compatibility: remove in 0.4.0 (legacy canonical replay records)`. `Recording` and `GameSession.resume()` read only the new shape. Reading never rewrites the row; the first save after resuming an older game rewrites the whole row once in the new shape, then appends as usual. Legacy JSON traces (no decisions) keep their read-only path.
  - SQLite `attempts.trace_json` stores `events` (each with `observation` once and, for deliberate steps, slim `decision` metadata *without* duplicating `projection` or chosen `offer`) plus top-level `presentation_tracks: {"0": [...], "1": [...]}` (incrementally encoded via `append_json.py`, dropping per-event `TraceEvent.presentation` writes and the `canonical_replay` blob).
  - `Recording` (`recording.py`) + `ReplayedViews` (`RecordWalker`) is the sole replay/review/watch reader, serving `/api/traces/{id}/recording` and `/api/traces/{id}/positions/{key}` with deterministic keys `choice:{i}`, `after:{i}`, and `latest`.
  - `Recording.read()` reassembles `position["decision"]["frame"]` from `event["decision"]` + `projection = event["observation"]` + trace-level metadata (`match_id`, `deck_names`, `asset_pack`), exposing a compact `RecordedDecision` (`viewer`, `revision`, `offer_id`, `frame`) to `academy/ui/src/lib/recording.ts`.
- **Protocol schema (`protocol/experience-v1.schema.json`):** Sole live schema, derived from `managym/src/experience.rs` and verified across Rust, Python, and TypeScript via `protocol/fixtures/bolt-target.json`.

## Affected surfaces and consumers

### Rust (`managym/`)
- `managym/src/agent/decision_surface.rs` (2,585L -> ~480L): retain `DecisionOptionId`, `DecisionBinding`, `PromptKind`, `DecisionVerb` (drop unused compound-only variants `DeclareAttackers`, `DeclareBlockers`, `PayWaterbend` after verifying no external match), `PublicCommitment`, `DecisionOption`, `DecisionProjection`, `DecisionSubmission`, `AtomicCommand::SearchAction`, `InternalOffer::SearchAction`, `DecisionSurface`, live `DecisionSurfaceError` variants, `Game::decision_surface()`, `Game::apply_offer_submission()`, `Game::apply_atomic_command()`, `apply_search_action()`, and add direct `Game::object_candidate_bindings()`.
  - **Fingerprint invariant (`managym/src/decision.rs:195-202`):** `DecisionOption` must serialize `"source": null`, `"help": null`, `"choices": []` byte-identically so `decision_fingerprint()` (pinned by `tests/academy/test_loyalty.py:159` and Snapshot v1 cold replay) does not move. Write them from one hand-written `Serialize` impl for `DecisionOption` (no fields for them), commented as frozen spellings of decision schema version 8; untagged (decision 3).
  - **Exact `Game::object_candidate_bindings()` semantics (`decision.rs:273-291`):**
    - Only `ActionSpaceKind::Priority` and `ActionSpaceKind::DeclareAttacker` emit bindings; all other 12 kinds and any error return `Vec::new()`.
    - *Priority:* compact `offer_id` counter incremented only on `Action::PassPriority` and qualifying `Action::CastSpell` (`SpellProfile::Front`, single `TargetRequirement` with `is_any_target()`, `min == 1`, `max == 1`, `optional_cost().is_none()`). For each qualifying cast, deduplicate via `deduplicate_interchangeable_targets(legal_spell_targets(...))`, validate `state.live(*object)` and every target's render ref, advance `candidate_id` on every legal target, emit `(offer_id, role = 1, candidate_id, permanent_object)` only for `Target::Permanent`.
    - *DeclareAttacker:* guard `attacker_declaration_is_constrained()` and `current_attacker_declaration()`. Collect `defenders = declaration_targets(player)`.
      - `defenders.len() <= 1`: partition `declaration_order` via `partition_interchangeable_permanents`, split `(singletons, multi_classes)` preserving order. `offer_id = 0`; if `!singletons.is_empty()`, `role = 1` emits `(0, 1, idx, object_ref)` for each singleton; then each `multi_class` gets next 1-based `role` and emits `(0, role, count - 1, class_objects[count - 1])` for `count in 1..=class.len()`.
      - `defenders.len() > 1`: `offer_id = 0`, `role = attacker_idx as u16` (0-based), partition defender permanents with `partition_interchangeable_permanents`, symmetry-cap `limit = class.len().min(attacker_idx + 1)` skipping over-cap without incrementing `candidate_id`, increment `candidate_id` on `AttackTarget::Player`, emit `(0, role, candidate_id, defender_object)` on `AttackTarget::Permanent`.
- `managym/src/decision.rs`: drop the `Command.answers` field; deserialization still accepts the `answers` key and refuses a non-empty value with `SemanticError::IllegalCommand("offer received unexpected answers")` (frozen spelling, untagged); update `bind_frame_candidates()` to call `self.object_candidate_bindings()`.
- `managym/src/flow/decision_group/mod.rs`: tighten `AttackPlanNormalizer`/`BlockPlanNormalizer` visibility once `decision_surface.rs` no longer imports them.
- `managym/src/lib.rs`: remove `pub mod canonical_replay;` and `pub mod study;`.
- `managym/src/experience.rs`: tag unused `ChoiceStep` / `CandidateSource` / `ChoiceAnswer` / `Candidate` / `CandidateValue` with `// compatibility: remove in 0.4.0 (experience-v1 compound choice fields)`.
- `managym/__init__.pyi`, `managym/format.pyi`, `tests/public_api.json`: **zero changes** (`managym.DecisionSurface` and `Env.decision_surface()` remain untouched on `0.3.x`).

### Python (`managym/academy/`, `manabot/`, `conformance/`, `scripts/`)
- `managym/academy/server.py` (~5,271L -> ~3,700L):
  - Remove 11 HTTP routes (`GET/POST /api/advice`, `POST /api/study-attempts/{id}/{reveal,preview,return}`, `GET /api/traces/{id}/decisions`, `GET /api/traces/{id}/decisions/{address}`, `POST /api/traces/{id}/decisions/{address}/retry`, `GET /api/traces/{id}`, `GET /api/watch/{id}/decisions/{ordinal}`, `POST /api/watch`).
  - Remove `Advice*`, `study_runtime`, `study_branch`, `replay_index` imports; remove `StudyAttempt`, `_study_roots`, `_study_provider`, `_study_attempts`, `fork_study`/`retry_study`/`reveal_study`/`preview_study_plan`/`return_from_study`, `hero_action`, `PublishedPrompt`, `AuthorityTransition`, `_definition_ids_by_object`, `_semantic_event_payload`, `_encountered_definition_ids`, `capture_authority_evidence`, `authority_transitions`, `authority_fallback_counters`, `historical_evidence_provider`, `allow_fixture_study_evidence`.
  - Keep `PendingCanonicalDecision` (rename to `PendingDecision`) and its single current-decision `root` — still used by live `hero_decision_group`, `payment-preview`, and `decision-group-preview`.
  - Slim `_wire_message` and `_cache_recovery` to emit only `type`, `recovery`, plus live extras (`analysis`, `auto_passed`, `boards`, `mirror_retry`) and `_reply()` fields (`work`, `mirror`, `game`, `opponent`, `opponent_label`, `setup`, `decision_group`, `open_hand`).
  - Persist `TraceEvent.decision` + top-level `presentation_tracks` (via `append_json.py`), stop writing `"canonical_replay"` and per-event `TraceEvent.presentation`. `resume()` reads only the new shape (the `attempts.py` load upgrade handles older rows) and clones no per-decision roots.
  - Expose one no-op hook `_observe_step(env_before, step)` on `GameSession`, receiving the engine before the step and the committed step, overridden only by `conformance/authority_probe.py` (which then owns both `AuthorityTransition` and the per-decision clones).
- `managym/academy/play_protocol.py`: delete `ActionMessage`.
- `managym/academy/trace.py`: add optional `decision: dict[str, Any] | None = None` on `TraceEvent` and `presentation_tracks: dict[str, list[dict[str, Any]]] | None = None` on `Trace`; drop `canonical_replay` write path; keep `prepare_trace_payload` only if needed or remove if zero non-test callers (audit shows zero production callers after deleting `GET /api/traces/{id}` — check `attempts.py`/`recording.py` and delete if unused).
- `managym/academy/recording.py`: remove `replay_index` imports, `study_sources`, and `study_source()`; read decisions from `event["decision"]` + `presentation_tracks` only (older rows arrive upgraded from `attempts.py`) plus the existing legacy JSON path; emit `choice:{i}` keys and compact `RecordedDecision` dicts.
- `managym/academy/watch.py`: delete `inspect_watch()` and `replay_index` import; keep `create_watch` (called by `start_setup`), `step_watch`, `import_game`, `import_record`.
- `managym/academy/opponent.py`: remove `from . import advice` and `"advice_available"`.
- `managym/academy/extensions.py` + `manabot/sim/table_bots.py` + `managym/bots.py`: remove `CheckpointRegistration`, `BotExtension.checkpoint_registration`, `TrainingBots.checkpoint_registration`, and `BotArtifactError`; preserve `BotExtension.verify_arena` and the `managym.academy.bots` entry point.
- `conformance/authority_probe.py` (new, checkout-only): `ConformanceGameSession(GameSession)` capturing `AuthorityTransition` and per-decision `checkpoints` for `conformance/authored_match_receipt.py`, `conformance/authored_match_parity.py`, and `conformance/learn_lesson_evidence.py`, keeping all frozen receipts under `conformance/` byte-identical.
- `scripts/release/academy_smoke.py`: read `payload["recovery"]["frame"]` (lines 138, 154) and verify `GET /api/traces/{trace_id}/recording` + first `choice:` position via `/api/traces/{trace_id}/positions/{key}` (line 182).
- `scripts/release/academy_replay_smoke.py`: read `GET /api/traces/{trace_id}/recording` and `GET /api/traces/{trace_id}/positions/{first_choice_key}` (line 54).

### Frontend (`academy/ui/src/`)
- `academy/ui/src/lib/socket.svelte.ts`: require `message.recovery` on `observation`/`game_over`; delete dead legacy fallback branch (`lines 590-605`).
- `academy/ui/src/lib/types.ts`: remove `data`, `actions`, `winner`, `frame`, `action_space`, `stops`, `deck_names`, `asset_pack`, `log` from `ServerMessage` (`observation`/`game_over`), require `recovery: RecoveryEnvelope`; remove `| { type: 'action'; index: number }` from `ClientMessage`; remove unused `advice_available`, `Trace`, `TraceEvent`; tag `ChoiceStep`/`CandidateSource`/`ChoiceAnswer` for `0.4.0`.
- `academy/ui/src/lib/recording.ts`: define compact `RecordedDecision` (`viewer`, `revision`, `offer_id`, `frame`), remove `replay-index` import and `can_study`.
- `academy/ui/src/routes/replay/+page.svelte`: remove `StudyPanel`, `studyStore`, `openStudyDecision`, `retryStudyOffer`, `revealStudy`, `previewStudyPlan`, `returnToScore`, and **Try another line** button; keep Replay, Watch, Review analysis, **See its line**, and **Play on from here**.
- `academy/ui/src/lib/board/Board.svelte`: narrow `interaction: 'play' | 'read-only'` (keep unrelated `walkPace = 'study' | 'quick' | 'off'` intact).
- `academy/ui/src/lib/projection.ts`: delete if zero remaining callers after `replay-index.ts` and `study-protocol.ts` are removed (verify at Pass 2).
- `academy/ui/package.json`: remove `test:e2e:study` script.

### CI & Docs
- `tests/academy/test_academy_drift_gates.py` (new): fast (<0.2s) AST + filesystem drift gate. Rule: the UI's calls and the server's surface are the same set. Three checks, no allowlist (add one only when a route first needs it), no hand-kept list of retired names, no compatibility-tag check (`test_compatibility_removal_deadlines` already covers the repo):
  1. **HTTP routes, both directions:** turn each `@app.{get,post,put,delete,patch,websocket}(...)` path in `managym/academy/server.py` into a pattern and each UI path literal/template in non-test `academy/ui/src/` into a pattern (`${…}` → segment wildcard); require every route to have a caller and every UI path to have a route. Must handle the shared template caller of `payment-preview` and `decision-group-preview` (plain string search fails there).
  2. **WS inbound message types:** every `Literal[...]` discriminator in `play_protocol.py` `REQUEST_TYPES` appears as a sent type in non-test `academy/ui/src/`.
  3. **Protocol files:** every `protocol/*.schema.json` is referenced by non-test production code (`managym/`, `manabot/`, `academy/ui/src/`, `scripts/release/`); every `protocol/fixtures/*.json` is consumed by Rust + Python + TS conformance tests.
- `.github/workflows/ci.yml`: run `tests/academy/test_academy_drift_gates.py` in `protocol-v1` and `frontend` jobs (in addition to automatic collection in `academy-integration`).
- `.github/workflows/academy-integration.yml`: remove deleted `test_replay_index.py`, `test_study_branch.py`, `test_study_runtime.py` from `contracts` and `play --ignore` lists.
- `tests/infra/test_ci_selection.py`: replace deleted path examples (`study_runtime.py`, `export_study_index.rs`) with live equivalents (`recording.py`, `bench_footprint.rs` or `export_experience_protocol.rs`).
- Update `protocol/README.md`, `managym/academy/README.md` (drop "History resume rebuilds Study roots" with the feature), `docs/development.md`, `AGENTS.md` (preserving guide byte limits and `tests/infra/test_context_docs.py`).
- `.lf/wave/academy/GOAL.md`: rewrite "Start from … Study forks, and fixture advice" to name **Play on from here**, **See its line** and saved analyses (question 2a; flagged for ship-review).

## Absent and error states

- **Retired HTTP endpoints** (`GET/POST /api/advice`, `/api/study-attempts/*`, `/api/traces/{id}`, `/api/traces/{id}/decisions*`, `/api/watch/{id}/decisions/{ordinal}`, `POST /api/watch`): FastAPI returns HTTP 404 / 405 automatically.
- **Retired WS `{"type": "action", "index": 0}`:** `_parse_request` rejects via Pydantic union validation and replies `{"type": "error", "code": "invalid_request", ...}` without mutating `GameSession`.
- **Non-empty `Command.answers` in Rust:** `decision.rs` still rejects with `SemanticError::IllegalCommand("offer received unexpected answers")`.
- **Older SQLite traces (`canonical_replay` present, no `event["decision"]` or `presentation_tracks`):**
  - `attempts.py` upgrades the row to the new shape in memory at load; Replay, Review, **See its line**, **Play on from here** and resume all read that one shape.
  - The first save after resuming an older game rewrites the whole row once in the new shape (no mixed old-prefix/new-suffix row), then appends via `append_json` as usual.
- **Legacy JSON traces (no `decision`, no `canonical_replay`):** `Recording` keeps its existing `legacy-choice:{i}` + `event.get("presentation", [])` read-only fallback; `resume()` refuses with `game_stopped` (unchanged).
- **Unknown `?position=` URL (e.g. old `ed2.` bookmark):** `replay.svelte.ts` falls back to the recording's default/latest position cleanly without crashing.
- **Watch `reveal=True` on older traces lacking `final_opponent_hand`:** returns `can_reveal: false` at `latest` and `spectator_view_unavailable` if requested (unchanged).
- **Malformed/missing `recovery` on `/ws/play`:** `parseServerMessage` in `socket.svelte.ts` rejects the message as invalid rather than falling back to legacy `data`/`actions`.

## Operational boundary

- **`/ws/play` frame payload:** shrinks by ~65% (1 serialized frame in `recovery.frame` instead of 3 across `data` + `frame` + `recovery.frame`).
- **SQLite `attempts.trace_json` size:** shrinks by >= 50% (1 board observation per step instead of 2–3; 1 copy of presentation events instead of 2).
- **Server live-game RAM:** zero `env.clone_env()` roots accumulated per decision (previously $O(N)$ cloned Rust `Env` instances per live game and per `resume()`, growing linearly with game length).
- **Engine performance budget (`bench_search`, `bench_steps`):** unaffected (hot rules/search loops untouched; `decision_surface.rs` shrinks in code size).
- **CI job budget:** `test_academy_drift_gates.py` runs in < 0.2s (pure AST/file inspection, zero server startup); overall `academy-integration`, `protocol-v1`, `rust`, and `frontend` jobs get strictly faster as ~4,500 lines of dead tests and 3 Cargo examples disappear.
- **Local testing limits:** follow `TESTING.md` and `managym/AGENTS.md` (`CARGO_BUILD_JOBS=2`, `--test-threads 2`, debug nextest with `--profile ci --ignore-default-filter`).

## Security and privacy

- **Viewer-safe redaction preserved:** `TraceEvent.observation` remains acting-viewer-only (`decision_surface_view(env, actor)`); closed opponent decklists, unseen hands, and `open_hand` side-channel stay completely out of `ExperienceFrame`, `frame_hash`, `TraceEvent`, and bot observations.
- **Watch `analysis_observation` / `final_opponent_hand`:** still stored only on Watch traces and exposed only through `Recording.read(..., reveal=True)` for Watch or completed Play games (`end_reason == "game_over"`).
- **No auth/secrets/outbound/deployment changes:** `lf security-review` is not required for this task.

## Exclusions

- **Curated packs (`managym/academy/packs/{elemental-world,tla-gw-allies-jeong-vs-ur-lessons}`):** actively used by `DeckSelector.svelte` and `scripts/release/validate.py`; deferred to `MTG-388`.
- **`manabot/sim/action/structured.py` & `tests/sim/test_structured_policy.py`:** self-contained synthetic-JSON prototype outside Academy/`managym`; left untouched.
- **`manabot/sim/search/runtime.py` (`retained_int7_policy_only_checkpoint`):** tested by `tests/sim/test_search_runtime.py`; only `TrainingBots.checkpoint_registration()` bridge in `manabot/sim/table_bots.py` is removed.
- **`protocol/experience-v1.schema.json` additive `ChoiceStep` / `CandidateSource` / `ChoiceAnswer` types:** kept until `0.4.0` with explicit `# compatibility: remove in 0.4.0` tags.
- **Frozen historical conformance JSON receipts (`conformance/authored-match-*`, `conformance/public-commitment-parity-w17-*`):** never edited or renamed.
- **PR #712 (`MTG-666`, Arena logs in Academy) & PR #723 (`MTG-677`):** not merged into base; retiring `CanonicalReplayV1` and simplifying `server.py`/`recording.py`/`replay/+page.svelte` leaves a cleaner single-model base for them.

## What goes

### Files removed
- **Rust engine, examples & tests (~5,500 lines):**
  - `managym/src/study.rs` (690L)
  - `managym/src/canonical_replay.rs` (429L)
  - `managym/examples/export_canonical_replay.rs`
  - `managym/examples/export_study_protocol.rs`
  - `managym/examples/export_study_index.rs`
  - `managym/examples/export_study_recorded_decisions.rs`
  - `managym/tests/rules/structured_offers.rs` (1,342L)
  - `managym/tests/rules/structured_attacker_offers.rs` (840L)
  - `managym/tests/fixtures/structured_priority_bolt_offer.json`
  - `managym/tests/fixtures/structured_declare_attackers_offer.json`
  - `managym/tests/canonical_replay_tests.rs` (187L)
  - `managym/tests/study_protocol_tests.rs` (122L)
  - `managym/tests/study_index_protocol_tests.rs` (163L)
  - ~1,850L deleted in place from `managym/src/agent/decision_surface.rs`
- **Python Academy, scripts & tests (~4,800 lines):**
  - `managym/academy/advice.py` (1,169L)
  - `managym/academy/advice_identity.py` (123L)
  - `managym/academy/study_protocol.py` (481L)
  - `managym/academy/study_runtime.py` (190L)
  - `managym/academy/study_branch.py` (301L)
  - `managym/academy/replay_index.py` (812L)
  - `scripts/generate_advice_fixture.py` (540L)
  - `scripts/generate_replay_fixtures.py` (~220L)
  - `conformance/public_commitment_parity.py` (705L) & `scripts/verify-public-commitment-parity`
  - `tests/academy/test_advice.py` (466L)
  - `tests/academy/test_study_protocol.py` (265L)
  - `tests/academy/test_study_runtime.py` (456L)
  - `tests/academy/test_study_branch.py` (312L)
  - `tests/academy/test_replay_index.py` (~420L)
  - ~1,200–1,500L deleted in place from `managym/academy/server.py`, `recording.py`, `watch.py`, `play_protocol.py`, `opponent.py`, `extensions.py`, `managym/bots.py`, `manabot/sim/table_bots.py`
- **Frontend TypeScript, Svelte & Playwright (~2,200 lines):**
  - `academy/ui/src/lib/study-protocol.ts` (538L) & `study-protocol.test.ts` (339L)
  - `academy/ui/src/lib/study-runtime.ts` (227L) & `study-runtime.test.ts` (96L)
  - `academy/ui/src/lib/study.svelte.ts` (146L)
  - `academy/ui/src/lib/components/StudyPanel.svelte` (200L)
  - `academy/ui/src/lib/replay-index.ts` (332L) & `replay-index.test.ts` (~300L)
  - `academy/ui/src/lib/projection.ts` (if zero callers remain)
  - `academy/ui/playwright.study.config.ts` (34L)
  - `academy/ui/e2e/study_server.py` (131L)
  - `academy/ui/e2e/study.spec.ts` (101L)
  - `academy/ui/e2e/study-unavailable.spec.ts` (44L)
  - `academy/ui/e2e/study-helpers.ts` (109L)
- **Schemas & fixtures (~81,745 lines):**
  - `protocol/advice-v1.schema.json` (5,347L)
  - `protocol/canonical-replay-v1.schema.json` (3,886L)
  - `protocol/study-v1.schema.json` (3,292L)
  - `protocol/study-index-v1.schema.json` (3,143L)
  - `protocol/study-recorded-decisions-v1.schema.json` (3,826L)
  - `protocol/fixtures/advice-belief-conditioned-flip-v1.json` (845L)
  - `protocol/fixtures/advice-belief-conditioned-v1.json` (940L)
  - `protocol/fixtures/advice-checkpoint-policy-v1.json` (693L)
  - `protocol/fixtures/advice-curated-decision.json` (916L)
  - `protocol/fixtures/canonical-replay-authority-metadata.json` (827L)
  - `protocol/fixtures/canonical-replay-player-0.json` (31,999L)
  - `protocol/fixtures/canonical-replay-player-1.json` (23,311L)
  - `protocol/fixtures/recorded-match-decisions-curated.json` (1,151L)
  - `protocol/fixtures/study-curated-decision.json` (463L)
  - `protocol/fixtures/study-decision-index-curated.json` (1,106L)

### Behavior and data that must survive
- `managym/__init__.pyi`, `PUBLIC_MODULES`, `tests/public_api.json`, `SEMANTIC_DECISION_VERSION = 8`, `DecisionFrame.object_candidates` exact numbering, `decision_fingerprint` exact SHA-256, Snapshot v1 cold replay.
- `etude.*` browser storage keys, `X-Etude-Next-Cursor` header, `managym.academy.bots` entry point (`verify_arena`), `protocol/experience-v1.schema.json`, `protocol/fixtures/bolt-target.json`.
- Play, Watch, Replay, Review analysis (**See its line**), **Play on from here**, Live analysis, Open hands, Swap sides, Priority stops, Grouped decisions (`decision_group_command` + previews), History resume (new + older SQLite traces), legacy JSON read-only replay, Arena/game-record import, and released wheel smokes.
- Frozen conformance receipts (`conformance/authored-match-w17-v2/`, `conformance/authored-match-parity-w17-v2/`, `conformance/semantic-kernel-w17-v6/`).

## Passes

### Pass 1 — Direct `Game::object_candidate_bindings()` & Rust dead-protocol deletion (de-risks core engine first)
- **Why first:** Proves that deleting ~1,850L of compound-offer lowering in `decision_surface.rs` plus `study.rs` and `canonical_replay.rs` preserves byte-identical `DecisionFrame.object_candidates`, `decision_fingerprint`, Snapshot v1 cold replay, and `scripts/public_api.py check`.
- **Changes:**
  - Implement direct `Game::object_candidate_bindings()` in `managym/src/agent/decision_surface.rs` matching all 3 exact branches (Priority compact offer IDs + deduplicated permanent targets; DeclareAttacker single-defender singleton/multi-class 1-based roles; DeclareAttacker multi-defender symmetry-capped 0-based roles), **beside** the existing surface.
  - **Differential check before deletion (concept review finding 2):** compare it with `decision_candidate_surface().object_candidate_bindings()` at every decision of the 500 `bench_steps` seeds plus a board with a planeswalker or battle so the several-defender branch runs. Delete the old surface only after the comparison is clean. Keep what survives as a fixture of recorded addresses (including a several-defender case), not a second implementation; record the comparison result in this plan.
  - Delete all compound-offer lowering types/methods from `decision_surface.rs`, keeping `DecisionOption` JSON byte-identical via one hand-written `Serialize` (frozen `source`/`help`/`choices` keys, no fields).
  - Update `managym/src/decision.rs` (`bind_frame_candidates`, drop `Command.answers` field while accepting the key and refusing non-empty), tighten `flow/decision_group/mod.rs` visibility, tag `experience.rs` unused compound-choice types for `0.4.0`.
  - Delete `managym/src/study.rs`, `managym/src/canonical_replay.rs`, 4 `export_*.rs` examples, `structured_{offers,attacker_offers}.rs` + fixtures, `{canonical_replay,study_protocol,study_index_protocol}_tests.rs`; update `managym/src/lib.rs` and `managym/tests/rules/mod.rs`.
  - Update the ~7 surviving Rust tests that called `decision_candidate_surface()` / `compound_offers()` / `structured_attacker_offers()` (`decision.rs`, `attack_targets.rs`, `interchangeable.rs`, `fdn.rs`, `dsk.rs`, `tla.rs`, `hob.rs`, `flow/statistics.rs`).
- **Verification:** `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`, debug nextest (`experience_protocol_tests`, `rules_tests`, `conformance_tests`, `interchangeable`, affected card roots `a_g`, `h_l`, `r_z`), rebuild + atomically install `_managym.*.so`, run `scripts/public_api.py check`, `test_loyalty.py`, `test_game_snapshot.py`, `test_decision_group.py`, `test_decision_contract.py`.

### Pass 2 — Retire Advice, Study-v1 Evidence, and single-step Study Retry across Python, TS, and `protocol/`
- **Changes:**
  - Delete Advice (`advice.py`, `advice_identity.py`, `GET/POST /api/advice`, `advice_available`, `CheckpointRegistration`, `TrainingBots.checkpoint_registration`, `BotArtifactError`, `generate_advice_fixture.py`, `test_advice.py`, `public_commitment_parity.py`, `verify-public-commitment-parity`).
  - Delete Study-v1 Evidence & single-step Study Retry (`study_protocol.py`, `study_runtime.py`, `study_branch.py`, `study-protocol.ts`, `study-runtime.ts`, `study.svelte.ts`, `StudyPanel.svelte`, `playwright.study.config.ts`, `e2e/study*`, `/api/study-attempts/*`, `/api/traces/{id}/decisions/{address}*`, `?study=true` / `study_source`, `can_study`, `self._study_roots` from `GameSession`, `test_study_*.py`).
  - Delete the 5 retired `protocol/*.schema.json` + 10 retired `protocol/fixtures/*.json` + `scripts/generate_replay_fixtures.py`.
  - Add `conformance/authority_probe.py` to capture per-decision checkpoint roots for `authored_match_parity.py` and `learn_lesson_evidence.py` (removing their reliance on `session._study_roots`).
  - Update `replay/+page.svelte`, `Board.svelte`, `recording.ts`, `package.json`, `academy-integration.yml`, `e2e/{unified-replay,watch,game-explained,card-badges}.spec.ts`, and affected Python tests.
- **Verification:** Python Academy tests (`test_authored_match_parity.py`, `test_learn_evidence.py`, `test_watch.py`, `test_play_modes.py`, `test_resume.py`, `test_packaged_launcher.py`, `test_policy_runtime.py`), `npm --prefix academy/ui test`, `npm --prefix academy/ui run check`.

### Pass 3 — Collapse `CanonicalReplayV1` onto `Trace` + `Recording` + `RecordWalker` and retire legacy Trace/Watch routes
- **Changes:**
  - Delete `managym/academy/replay_index.py`, `academy/ui/src/lib/replay-index.ts`, `replay-index.test.ts`, `tests/academy/test_replay_index.py`, `projection.ts` (if unused), and `watch.inspect_watch`.
  - Retire `GET /api/traces/{id}`, `GET /api/traces/{id}/decisions`, `GET /api/watch/{id}/decisions/{ordinal}`, and `POST /api/watch`.
  - Persist slim `TraceEvent.decision` (no duplicate `projection` or chosen `offer`) + top-level `presentation_tracks` (incrementally encoded via `append_json.py`, dropping per-event `TraceEvent.presentation` writes and `"canonical_replay"`).
  - Add the single load-time upgrade of older `"canonical_replay"` rows in `attempts.py` (tagged `# compatibility: remove in 0.4.0 (legacy canonical replay records)`); first save after resume rewrites the row once. Legacy JSON traces keep their read-only path.
  - Switch `Recording` choice keys to `choice:{i}` and return compact `RecordedDecision` (`viewer`, `revision`, `offer_id`, `frame`); update `recording.ts`, `replay/+page.svelte`, `scripts/release/academy_smoke.py`, `scripts/release/academy_replay_smoke.py`, `conformance/authored_match_parity.py`, `conformance/learn_lesson_evidence.py`, `e2e/input-recovery.spec.ts`, and affected `tests/academy/` + `tests/env/test_game_snapshot.py`.
- **Verification:** Full `tests/academy/` + `tests/env/test_game_snapshot.py`, verify SQLite `trace_json` shrinks >= 50% on a seeded complete game, verify older-SQLite-with-`canonical_replay` fixture replays and resumes cleanly.

### Pass 4 — Deduplicate `/ws/play` onto `recovery.frame`, extract `AuthorityTransition`, add CI drift gates, and polish docs
- **Changes:**
  - Slim `_wire_message` and `_cache_recovery` in `server.py` onto `recovery` (remove top-level `data`, `frame`, `actions`, `action_space`, `stops`, `winner`, `protocol`, `deck_names`, `asset_pack`). Remove dead non-`recovery` fallback branch in `socket.svelte.ts` and duplicate fields from `types.ts` `ServerMessage`.
  - Delete `ActionMessage` from `play_protocol.py`, `GameSession.hero_action`, and `action` from TS `ClientMessage`.
  - Move `AuthorityTransition` + `_definition_ids_by_object` + `_semantic_event_payload` + `_encountered_definition_ids` + `authority_fallback_counters` from `server.py` into `conformance/authority_probe.py` via the `_observe_step(env_before, step)` hook; update `test_forced_step_automation.py` to assert directly on `session.trace.events` and `test_learn_setup.py` to use `ConformanceGameSession`.
  - Tag `experience.py` and `types.ts` unused compound-choice types with `compatibility: remove in 0.4.0 (experience-v1 compound choice fields)`.
  - Update `scripts/release/academy_smoke.py`, `academy/ui/e2e/`, `academy/ui/src/lib/socket*.test.ts`, and `tests/academy/` to speak `command` + `recovery.frame`.
  - Add `tests/academy/test_academy_drift_gates.py` (three checks), wire it into `.github/workflows/ci.yml` (`protocol-v1` and `frontend` jobs), update `tests/infra/test_ci_selection.py`, update `protocol/README.md`, `managym/academy/README.md`, `AGENTS.md`, `docs/development.md`, and rewrite the `GOAL.md` "Start from" line.
  - File the `academy`-wave Task "Play on from any recorded decision" (`lf task create`, not run) and state the fork loss in the PR message.
- **Verification:** Run full Acceptance Check above (Rust debug suite, `scripts/public_api.py check`, Python Academy + infra + release + context-docs suites, `ruff check`/`format`, Vitest, `svelte-check`, static build, all 4 Playwright e2e configs), confirm ~65% `/ws/play` payload reduction, and record measured receipts.

## Done when

- Codebase is smaller by >= 7,500 net source lines (Rust + Python + TS) and >= 75,000 schema/fixture lines across `managym/`, `academy/ui/`, and `protocol/`.
- Play, Watch, Replay, Review analysis (**See its line**), **Play on from here**, History resume (new and pre-MTG-734 SQLite rows), Arena/game-record import, and released Academy smoke checks (`academy_smoke.py`, `academy_replay_smoke.py`) pass cleanly.
- Academy Wave measures 1–3 hold; measure 4 holds for the hero's decisions in played games (**Play on from here** / **See its line**), and its watched-game/opponent-decision gap is stated in the PR and filed as a Task.
- `DecisionFrame.object_candidates`, `decision_fingerprint`, Snapshot v1 cold replay, frozen conformance receipts, and `scripts/public_api.py check` remain byte-compatible and green.
- `/ws/play` `observation` payloads shrink by >= 60% and SQLite `attempts.trace_json` shrinks by >= 50%, with zero per-decision `env.clone_env()` roots held in live RAM.
- CI drift gates (`tests/academy/test_academy_drift_gates.py`) pass and enforce two-way route matching, `/ws/play` message types and `protocol/` schema/fixture consumption on every Academy/protocol PR.

## Review targets

The next review (after Pass 1) must find:

1. `Game::object_candidate_bindings()` agreed with the old compound surface at every decision of the 500 `bench_steps` seeds and a several-defender (planeswalker/battle) board before the old surface was deleted; the result is recorded here and a recorded-address fixture with a several-defender case remains.
2. `DecisionOption` and `Command` hold no fields for `source`/`help`/`choices`/`answers`; their JSON bytes and `decision_fingerprint` are unchanged (`test_loyalty.py`, Snapshot v1 cold replay), and a non-empty `answers` is still refused.
3. Plan and (later) PR text state that watched/imported games and opponent decisions lose their fork, and the follow-up Task is named.

Targets for later passes: one stored-trace shape after `attempts.py` load (older rows replay, analyse, play on and resume; first save rewrites once); drift gate is exactly the three two-way checks above; README and `GOAL.md` no longer name Study roots, Study forks or fixture advice.

## Concept review (plan stage, `bcf101e1d8`)

Settled in this plan: finding 1 (fork loss stated, follow-up Task, decision 1); finding 2 (differential check in Pass 1); finding 3 (one upgrade point in `attempts.py`); finding 4 (three-check drift gate); finding 5 (hand-written `Serialize`, no `answers` field, untagged frozen keys); notes on two frame carriers and one `_observe_step` hook; `decision` beside `bot_decision` kept as a persisted key. Questions 1a/2a/3a taken headless, open for ship-review in `questions.md`.

## Docs written

Updated in place before implementation (read these in subsequent passes to keep tests, CLI/wire contracts, and drift-gate test names aligned):

- `docs/academy.md` — removed retired Study (**Try another line**) and `/api/advice` references across Play, Resume, Grouped decisions, Swap sides, Payment preview, History, Replay, Shared decision surface, Choice navigation, Presentation runtime, and Watch setup (`POST /api/watch/setups/{handle}`); stated plainly that **Play on from here** covers your deliberate decisions in saved played games while watched/imported games and opponent decisions are read-only in Replay; documented transparent load-time handling of older `canonical_replay` SQLite traces under `#### Older recordings`.
- `managym/academy/README.md` — updated module list (`server.py` single `recovery.frame`/`update.frame`, 11 live `play_protocol.py` request types without `action`, removed `study_protocol.py`/`study_branch.py`, slim `trace.py`/`attempts.py` with load-time upgrade, `recording.py` as sole replay/review/watch reader), removed Study roots from resume and Watch/Replay descriptions, updated `managym.academy.bots` scope and isolated validation notes.
- `protocol/README.md` — centered on `protocol/experience-v1.schema.json` and `protocol/fixtures/bolt-target.json` as the sole live schema/fixture with runnable Rust/Python/TS + drift-gate verification commands, removed retired canonical-replay/study/advice sections and generators, and noted `0.4.0` additive compatibility for unused compound-choice types.
- `protocol/experience-protocol-v1.md` — removed the `POST /api/watch` synchronous-caller note.
- `conformance/README.md` — moved `public-commitment-parity-w17-v2/` into frozen historical receipts with no active verifier script.
- `docs/development.md` — documented `tests/academy/test_academy_drift_gates.py` (`test_http_routes_match_ui_callers`, `test_ws_play_request_types_have_ui_senders`, `test_protocol_schemas_and_fixtures_are_consumed`), updated CI job descriptions, and replaced retired advice-fixture wording with frozen conformance receipts.
- `docs/engine.md` — replaced the `canonical_replay.rs` link in `Where the code lives` with `managym/recording.py` and `managym/replay.py`.
- `AGENTS.md` — updated `managym.academy.bots` description from `replay/advice` to `replay verification`.
- `academy/AGENTS.md` — removed `and Study` from the shared decision surface guidance.
- `.lf/wave/academy/GOAL.md` — rewrote "Start from" to name **Play on from here**, **See its line**, and saved analyses instead of Study forks and fixture advice (question 2a, open for ship-review).

## Deferred findings

- **Drop:** an old `ed2.` bookmark opens the latest position, not the decision it named — rare on one laptop; existing fallback suffices.
- **File Task (at delivery):** "Play on from any recorded decision" — `played_from {trace_id, event, seat}`, both seats replayed from the record, opponent chosen at the fork. New behaviour with a seat picker; does not belong in a retirement.
- **File Task (when `SEMANTIC_DECISION_VERSION` next moves):** address objects by their place in the frame's own offers and drop the frozen empty `source`/`help`/`choices`/`answers` keys — a snapshot/published-value break a person approves.
