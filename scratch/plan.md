# MTG-678: Fire state triggers whose source leaves and returns within one resolution (CR 603.8)

## User-visible outcome

State-triggered abilities (CR 603.8) now trigger as soon as the game state matches their condition during a resolution, simultaneous event batch, or untap turn-based step—not only at the priority check afterward.

- Blinking **Olivia, Crimson Bride** inside one resolution (such as an **Airbender Ascension** end-step resolution) captures her reanimated creature's granted state trigger while Olivia is in exile, then places it on the stack at the next priority window even though Olivia has returned.
- Blinking the only other creature beside **Emperor Crocodile** inside one resolution captures Emperor Crocodile's printed state trigger while it is alone, then places it on the stack at the next priority window even though the other creature has returned.
- Emptying a hand and redrawing within a single spell captures an empty-hand state trigger while keeping state-based actions deferred until priority (CR 704.4: Maro survives a discard-then-draw spell while the empty-hand state trigger fires).
- Captured state-trigger occurrences wait in `GameState::pending_triggers` without altering priority timing, survive mid-resolution player choices, exact `GameSnapshot::restore`, and subsequent grant or ability loss before priority (CR 113.7a), and never double-trigger while waiting or on the stack.
- Games with no state triggers on the board or in the command zone preserve identical behavior, digests, and throughput.

## Done when

Derived from `.lf/wave/engine/GOAL.md` (CR faithfulness, crash-free composability, speed on real training/search/Academy workloads, complete legal choices, viewer privacy, deterministic replay identities) and the MTG-678 brief:

1. Both formerly ignored Comprehensive Rules tests (`cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` and `cr_704_4_maro_survives_but_transient_empty_hand_triggers`) run without `#[ignore]` and pass.
2. **Emperor Crocodile** (printed state trigger, second real witness card beside Olivia) and a granted state trigger (**Olivia, Crimson Bride** once MTG-578 lands on `main`, and `Modification::GrantTriggered` / `StaticAbility::TriggeredGrant`) witness transient mid-resolution capture across simultaneous batches, non-batch continuous/state mutations, mid-resolution choices, exact `GameSnapshot::restore`, and grant/ability loss before priority.
3. Simultaneous departures of a state-trigger source and its watched permanent in one batch do not fire, and CR 603.8's single-waiting-occurrence invariant holds across repeated instruction boundaries, placement, and the stack.
4. `conformance_tests`, `semantic_conformance_tests`, `public_api.py check`, and release `bench_steps`/`bench_search` (Engine Budget) pass with all four curated benchmark digests unchanged.

## Demo & acceptance check

Run the targeted rules, second-card witness, and Engine Budget checks:

```bash
cargo test --manifest-path managym/Cargo.toml --test rules \
  cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness \
  cr_704_4_maro_survives_but_transient_empty_hand_triggers
```
Expected: both tests execute (neither ignored) and pass—the empty-hand trigger fires during the discard-then-draw spell and resolves at priority while Maro survives at 7/7.

```bash
cargo test --manifest-path managym/Cargo.toml --test s_z emperor_crocodile
```
Expected: all Emperor Crocodile scenarios pass, including Airbender Ascension blinking Gray Ogre (sacrificing Emperor Crocodile after Gray Ogre returns) and blinking Clone across a mid-resolution `EnterAsCopy` choice and exact `GameSnapshot::restore`.

```bash
cargo run --release --example bench_steps --manifest-path managym/Cargo.toml
cargo run --release --example bench_search --manifest-path managym/Cargo.toml
```
Expected: `bench_steps` completes 512 games (`117146` steps) with exact baseline digest `14376018159429316568`, and `bench_search` seeds 1–3 keep exact digests `10922039126271956452`, `8584956419611041454`, and `2451713630975542384` with no regression against `managym/perf/baseline.json` (and CI `Engine Budget`).

## Source of truth

- **State-trigger matching and capture:** `Game::check_state_triggers` (`managym/src/flow/triggers.rs`) is the single authority for testing functioning battlefield and command-zone state triggers (`TriggerCondition::State`, `TriggerCondition::NoCounters`)—both printed (when `!abilities_lost`) and granted (`EffectiveTrigger` from `triggered_abilities`)—checking any `intervening_if` (CR 603.4), and pushing captured `PendingTrigger`s onto `GameState::pending_triggers`.
- **Single-occurrence guard (CR 603.8):** `Game::state_trigger_waiting` (`managym/src/flow/triggers.rs`) checks `unplaced_triggers()` (`pending_triggers` plus `trigger_placement.remaining` and `trigger_placement.placing`) and `stack_objects`, matching `(source_ref, ability_index, acquired, inline_effects)` so printed triggers and distinct granted triggers (`GrantKey`) each hold independently without double-triggering.
- **Board-presence fast path:** `LayerBoard::has_state_triggers` (`managym/src/flow/statics.rs`), seeded per-permanent by `SourceSeed::has_state_triggers` (`managym/src/flow/layers.rs`), records whether any phased-in battlefield permanent or functioning command-zone emblem has a state trigger in its effective `triggered_abilities` / `abilities`.
- **Captured occurrence storage:** `GameState::pending_triggers` (`managym/src/flow/game.rs`, `managym/src/flow/trigger.rs`) already holds waiting triggers with `source_lki`, `inline_effects`, `intervening_if`, `acquired`, and `program`. No new fields or hash version bump are needed.

## Mechanism and key findings

### 1. Committed capture boundaries

Inspection of `managym/src/flow/proposed_event.rs`, `managym/src/flow/decision.rs`, `managym/src/flow/day_night.rs`, and `managym/src/flow/tick.rs` shows that day/night (`settle_day_night`) already settles at the exact committed boundaries where board state changes mid-resolution, while `check_state_triggers` was previously called only from `collect_waiting_triggers` (priority stabilization and `EndTheTurn`):

- **`Game::advance_event_batch` (`managym/src/flow/proposed_event.rs:1589-1591`):** Call `self.check_state_triggers()` right after `self.process_event_batch(&sources, &graveyard_sources)` and `self.settle_day_night()`. This runs strictly after the entire simultaneous batch has committed and control/day-night have settled—never mid-batch and never when returning `BatchProgress::Decision` before commitment. Linked-exile return followups (`decision.rs:1654`) run as a separate subsequent batch, so both the departure state and the post-return state are checked (CR 610.3).
- **`Game::run_payment_frame` (`managym/src/flow/decision.rs:1633-1915`):** Move `self.settle_day_night()` and add `self.check_state_triggers()` to one unified boundary right after `frame.batch` and `frame.iteration` handling and immediately before `let Some(effect) = frame.queue.pop_front() else { ... }` (removing the duplicate `settle_day_night()` in `FrameCompletion::Decision`). This captures state triggers produced by non-batch instructions (`record_continuous`, `GainControl`, `LoseAllAbilities`, `TransformSource`, `Tap`/`Untap`, `PhaseOut`, `SetDayNight`) and `bind_event_results` after `refresh_control()` runs and before the next instruction executes, suspends on a `Decision`, or exits via any `FrameCompletion` arm (`Decision`, `Continue`, `ManaOutput`, `Frame`, `Event`, `Priority`, etc.).
- **Cast-during-resolution & direct-mutation suspensions (`managym/src/flow/decision.rs`):**
  - Inside `FrameCompletion::Paid` (`decision.rs:1736`), when `cast_caller` stays suspended on another `CastDuringResolution` offer after `commit_spell_payment`, call `self.settle_day_night(); self.check_state_triggers();` before parking `caller` (e.g., casting your last card from hand during a cast window).
  - Inside `Game::continue_resolution` (`decision.rs:1580`), in the `frame.batch.is_none()` branch before parking `SuspendedResolution`, call `self.refresh_control(); self.settle_day_night(); self.check_state_triggers();`.
- **Untap turn-based actions (`managym/src/flow/tick.rs:368-375`):** Call `self.check_state_triggers()` after `process_game_events()` (post-phasing / post-"until your next turn" expiry / post-`sync_day_night`) and after `check_day_night_at_untap()` so transient untap-step conditions are captured before `untap_all_permanents` clears them and placed at upkeep (CR 502.4).
- **Priority stabilization (`managym/src/flow/stabilization.rs:38`):** Keeps calling `collect_waiting_triggers()` (`process_game_events()` + `check_state_triggers()`) as the final fixed-point check before priority.

### 2. Zero-overhead fast path for Engine Budget

Calling `trigger_index()` unconditionally at every batch and instruction boundary would force `TriggerIndex` builds (and `LayerBoard` rebuilds) on every resolution. Inspection of `managym/src/flow/day_night.rs:64-111` and `managym/src/flow/statics.rs:504,747-801` revealed that `settle_day_night()` **already** warms `derived.board` (`LayerBoard`) at `self.state.revisions()` at every boundary, and `compute_board` already maintains `day_night_bound` and reuses `SourceSeed` summaries when `entry.shares_seed_details` holds.

- Add `has_state_triggers: bool` to `SourceSeed` (`managym/src/flow/layers.rs:1535`) and `LayerBoard` (`managym/src/flow/statics.rs:504`), covering phased-in battlefield permanents' `triggered_abilities` and functioning command-zone objects' `abilities` via `is_state_trigger` (`matches!(condition.leaf(), TriggerCondition::NoCounters { .. } | TriggerCondition::State(_))`).
- Assert `board.has_state_triggers` parity in debug builds inside `compute_board` (`statics.rs:803`).
- Start `check_state_triggers()` with `if !self.with_layer_board(|board| board.has_state_triggers) { return; }`.
- Cache invalidation verified (`managym/src/flow/game.rs:1176-1220`, `statics.rs:608-645`): battlefield zone moves, continuous effects, `inject_ability`, and `create_emblem` (`DerefMut`) all bump `revisions.characteristics`, and conditional static grants record `evaluated.reads` on `board.reads`. When no state trigger exists on the board or command zone (including all 512 games of `bench_steps` and all Search-64 seeds of `bench_search`), `check_state_triggers()` performs one O(1) `bool` read from the hot `LayerBoard` and allocates nothing.

### 3. Granted state triggers, exact restore, and grant loss

- **Main vs MTG-578 (PR #718):** At checkout base `d351e71a3`, `check_state_triggers` (`triggers.rs:2135`) only checks printed `face.abilities` and skips sources with `abilities_lost`; MTG-578 (currently landing in PR #718) adds granted-state-trigger support and **Olivia, Crimson Bride** (`vow.rs`). In Pass 1, check whether MTG-578 has landed on `main` (syncing if so); if not, implement the matching printed + granted `check_state_triggers` and `(source_ref, ability_index, acquired, inline_effects)` `state_trigger_waiting` contract here so the two compose cleanly.
- **Exact restore:** Verified `GameSnapshot` (`managym/src/agent/env/snapshot.rs:22-143`) clones `TrackedState` verbatim, including `state.pending_triggers`; `hash.rs:255`, `interchangeable.rs:374`, and `selection_sampling.rs:459` already hash and walk `pending_triggers`. Restoring a snapshot taken at a mid-resolution choice preserves captured state triggers with no extra state.
- **Grant loss & ability loss:** Verified `PendingTrigger` captures `inline_effects`, `intervening_if`, `acquired`, `program`, and `source_lki` when fired, and `pending_trigger_rule` (`triggers.rs:353`) + `place_triggered_ability_on_stack` (`triggers.rs:925`) + `resolve_triggered_ability` read `inline_effects` / `source_lki` rather than re-checking live battlefield grants or `abilities_lost`.

### 4. Second real witness card (decision made for review)

- **Chosen:** Add **Emperor Crocodile** (`uds.emperor_crocodile`, `{3}{G}`, 5/5 Creature — Crocodile, `"When you control no other creatures, sacrifice this creature."`) to `managym/cards/src/uds.rs`.
  - Uses only existing AST: `TriggerCondition::State(Condition::compare(ObjectSelector::each_other_you_control(CardPredicate::creature()).count(), CompareOp::Eq, 0))` and `Effect::sacrifice_this()`. Verified legal under `managym/cards/tests/cards/definitions.rs:101` (`Place::SourceStatic`) and `managym/state/src/subtype.rs:113` (`"Crocodile"` already registered).
  - Pairs directly with **Airbender Ascension** (`tla.rs`) blinking **Gray Ogre** (pure batch blink) and **Clone** (mid-resolution `Decision::EnterAsCopy` choice + exact `GameSnapshot::restore`) with zero injected abilities or synthetic spells.
- **Passed over:**
  - *Existing cards alone (`Dark Depths`, `Mazemind Tome`):* neither can transition true → false within a single real card's resolution using existing cards in the catalog.
  - *Dandân ("When you control no Islands, sacrifice this creature"):* requires animating or blinking a land rather than directly pairing with Airbender Ascension's creature blink.
  - *Transcendence ("When you have 20 or more life, you lose the game"):* pulls in unrelated life-gain static and lose-game replacement behavior.

## Affected surfaces and consumers

- **Engine flow:** `managym/src/flow/layers.rs`, `managym/src/flow/statics.rs`, `managym/src/flow/triggers.rs`, `managym/src/flow/proposed_event.rs`, `managym/src/flow/decision.rs`, `managym/src/flow/tick.rs`.
- **Snapshot/restore & search:** `managym/src/agent/env/snapshot.rs`, `managym/src/flow/interchangeable.rs`, `managym/src/flow/selection_sampling.rs`, `managym/src/state/hash.rs` — preserved unchanged; verified by tests.
- **Card catalog & conformance (for Emperor Crocodile):** `managym/cards/src/uds.rs`, `managym/tests/fixtures/scryfall_cards.json`, `conformance/semantic-kernel-w17-v6/evidence-*.json`, `managym/tests/semantic_conformance_tests.rs`, `conformance/README.md`, authored-match authority/parity receipts (`conformance/authored_match_receipt.py`, `conformance/authored_match_parity.py`), and Academy opening fixtures if `content_digest` / alphabetical `CardDefId` shifts affect them.
- **Observations, Python API, Academy UI:** No schema, token, ABI, wire, or public API changes (`managym/__init__.pyi`, `tests/public_api.json` unchanged).

## Absent and error states

- **No state triggers in play (`!board.has_state_triggers`):** Immediate O(1) return; no `TriggerIndex` build.
- **Simultaneous departure of source and watched object:** `check_state_triggers` runs after the batch commits, so a source that left the battlefield in the same batch is absent and does not trigger.
- **Uncommitted batch suspending on a choice (`BatchProgress::Decision`):** Uncommitted moves are not checked; earlier committed instructions' triggers are already captured and preserved across the choice and restore.
- **Grant loss / ability loss / source departure before priority:** Captured `PendingTrigger` retains its `inline_effects` / `source_lki` / `acquired` and still stacks and resolves (CR 113.7a).
- **Repeated checks while condition holds or toggles before priority:** `state_trigger_waiting` suppresses duplicates while the same `(source_ref, ability_index, acquired, inline_effects)` occurrence is pending, being placed, or on the stack (CR 603.8); distinct `GrantKey`s or new `ObjectId`s (blinked source, CR 400.7) trigger independently.
- **End-the-turn (`Effect::EndTheTurn`, CR 725.1a):** Discards earlier `pending_triggers`, then re-captures any state trigger still holding after exiling the stack so it waits for cleanup.
- **Payment cancellation (`rollback_snapshot`):** Restores the pre-payment `GameState::pending_triggers`.
- **Intervening-if (`CR 603.4`):** Tested when capturing in `check_state_triggers` and re-tested on resolution.

## Operational boundary

- Curated `bench_steps` (512 games, `117146` steps, digest `14376018159429316568`) and `bench_search` (Search-64 seeds 1–3, digests `10922039126271956452`, `8584956419611041454`, `2451713630975542384`) must retain identical digests and remain within `managym/perf/baseline.json` tolerance (`0.1`) and CI `Engine Budget` instruction checks (target: ~0% retired-instruction delta).
- Debug builds check `LayerBoard::has_state_triggers` parity on every `compute_board`.

## Security and privacy

No authentication, credentials, outbound telemetry, untrusted input parsing, or deployment surfaces change. `viewer_pending_triggers` (`managym/src/agent/continuation.rs:721`) only exposes `trigger_placement` during placement, preserving viewer privacy for mid-resolution choices. `lf security-review` is not required.

## Exclusions

- State-based action timing (CR 704.4): SBAs continue to run only at priority stabilization and `finish_sbas_before`.
- Priority timing and trigger placement order (CR 603.3b): captured state triggers still wait in `pending_triggers` until the next priority window.
- New AST variants, observation fields, hash versions, or public Python API changes.

## What goes

- Remove `#[ignore = "MTG-611: state triggers miss transient conditions during resolution"]` from:
  - `managym/tests/rules/cr_603_trigger_examples.rs` (`cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness`)
  - `managym/tests/rules/cr_704_sba.rs` (`cr_704_4_maro_survives_but_transient_empty_hand_triggers`)
- Remove the duplicate `self.settle_day_night()` inside `FrameCompletion::Decision` in `managym/src/flow/decision.rs` once superseded by the unified `run_payment_frame` boundary.
- Remove the printed-only restriction in `Game::check_state_triggers` (if MTG-578 has not yet merged it).
- Must survive: `mazemind_tome_state_trigger_is_not_held_by_another_trigger_of_the_tome`, `a_state_trigger_loop_draws_while_its_condition_stays_true`, `maro_survives_the_discard_then_draw_of_one_resolving_spell`, and all existing CR 603/704 and semantic conformance tests.

## Passes

### Pass 1: Capture state triggers at committed boundaries with O(1) board guard (proves the core mechanism and speed)

- Check whether MTG-578 (PR #718) has landed on `main` (sync if so); otherwise add printed + granted state-trigger handling in `check_state_triggers` and `state_trigger_waiting` (keyed by `(source_ref, ability_index, acquired, inline_effects)` plus `intervening_if` check).
- Add `SourceSeed::has_state_triggers` (`managym/src/flow/layers.rs`) and `LayerBoard::has_state_triggers` (`managym/src/flow/statics.rs`) with a debug parity assertion in `compute_board`, and guard `check_state_triggers()` with `if !self.with_layer_board(|board| board.has_state_triggers) { return; }`.
- Wire `check_state_triggers()` into `advance_event_batch` (`proposed_event.rs`), the unified boundary + `FrameCompletion::Paid` (`CastDuringResolution`) + `continue_resolution` (`decision.rs`), and `StepKind::Untap` (`tick.rs`).
- Un-ignore `cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` and `cr_704_4_maro_survives_but_transient_empty_hand_triggers`.
- **Proves:** Both CR 603.8 and CR 704.4 worked-example tests pass, existing state-trigger and loop tests pass, and release `bench_steps` preserves digest `14376018159429316568` with no throughput regression.

### Pass 2: Add second witness card (`Emperor Crocodile`) and full CR 603.8 interaction coverage

- Add **Emperor Crocodile** to `managym/cards/src/uds.rs` and refresh `managym/tests/fixtures/scryfall_cards.json` (`uv run scripts/refresh_card_fixture.py`).
- Add directed scenarios in `managym/cards/tests/cards/uds.rs`:
  - Airbender Ascension blinking Gray Ogre beside Emperor Crocodile fires the printed state trigger and sacrifices Emperor Crocodile after Gray Ogre returns.
  - Airbender Ascension blinking Clone beside Emperor Crocodile preserves the captured state trigger across the mid-resolution `Decision::EnterAsCopy` choice and exact `GameSnapshot::restore`.
  - Simultaneous board wipe destroying Emperor Crocodile and Gray Ogre together does not fire the state trigger.
  - Non-batch continuous-effect boundary (temporarily changing control or removing creature type and restoring it within one resolution) captures the state trigger.
- Add granted-state-trigger interaction tests (directly using **Olivia, Crimson Bride** in `vow.rs` if MTG-578 is on `main`, and covering `Modification::GrantTriggered` + `StaticAbility::TriggeredGrant` in `cr_603_trigger_examples.rs`):
  - Blinking Olivia via Airbender Ascension captures the reanimated creature's granted state trigger and exiles it at priority.
  - Captured granted state trigger survives a mid-resolution choice, exact `GameSnapshot::restore`, and grant loss (`LoseAllAbilities` and grantor departure) before priority.
  - No duplicate trigger across multiple instructions while the condition holds or toggles before priority; distinct `GrantKey`s and blinked `ObjectId`s trigger independently.

### Pass 3: Refresh catalog conformance evidence and verify Engine Budget

- Refresh conformance records bound to `content_digest` after adding Emperor Crocodile (`semantic_conformance -- record`, `managym/tests/semantic_conformance_tests.rs`, `conformance/README.md`, `scripts.generate_authored_match_receipt`, `conformance.authored_match_parity write`, and Academy opening fixtures if shifted).
- Run verification checks: `conformance_tests`, `semantic_conformance_tests`, `rules`, `s_z`, `observability`, `public_api.py check`, `test_current_content.py`, `test_experience_protocol.py`.
- Run release `bench_steps` and `bench_search`, confirming all four curated digests match `managym/perf/baseline.json` and throughput/latency hold cleanly ahead of CI `Engine Budget`.
