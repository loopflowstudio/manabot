# Plan: Event-stream, history-view, and replacement differential checks in `managym` conformance

## Outcome & demo

Extend `managym`'s test/conformance suite (`managym/src/conformance/`) with three differential invariant checkers inspired by Grimoire §12 Table 8, running with zero runtime cost in release engine loops and fixing every genuine engine defect they expose:

1. **Materialised history views vs. `EventLedger`**: Independently fold `game.state.events` (with immutable `ObjectLkiLog` and non-reused `PermanentId` slots) to recompute turn/step/game history views (`PlayerTurnHistory` for both `ThisTurn` and `LastTurn`, `DamageHistory`, `combat_hit_sources`, `casts`, `graveyard_arrivals`, `attacks_this_turn`, `lore_counters_put_this_turn`, `active_drew_this_step`, `turn_number`/`active_player`/`turns_completed`/`day_night`, `PermanentDamageHistory`, player life totals, and in-event running ordinals) and assert exact equality on every step of fuzz and coverage runs.
2. **No-op write silence**: On cloned boards sampled during fuzz games and multi-orientation tests, assert that no-op state writes (`tap_permanent` on tapped, `untap_permanent` on untapped including with stun counters, life change of 0 or prohibited life change, counter change of 0 or removing from 0 even with `ModifyCounters` on board, `PlayerCounterChange` of 0, `Damage` of 0, `CreateTokens` of 0, same-zone `ZoneMove`, `set_day_night` to current value, `Destroy` on `Indestructible`) emit zero events into `events`, `pending_events`, and `observation_events`.
3. **Replacement & prohibition dispatch invariants**: On cloned boards sampled across random fuzz games and `ProposedEvent` kinds, verify that prohibitions beat replacements (CR 614.17), `applied` prevents re-application without `ReplacementId` collisions (CR 614.5), CR 616.1a–e (and 616.1f–g) ranking precedence holds, and `affected_player` matches the CR 616.1 rules owner/controller (including stolen permanents, stack spells, off-battlefield cards, and explicit `entry.controller`).

**Headless acceptance check (demo):**

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --test-threads 2 --ignore-default-filter -E 'test(differential) | binary(semantic_conformance_tests) | test(cr_614)'
cargo run --manifest-path managym/Cargo.toml --bin semantic_conformance -- fuzz --root conformance/semantic-kernel-w17-v6 --seed 24301 --cases 32 --max-commands 512 --failure-dir /tmp/conformance-fuzz-e44997
```

Both commands exit 0 with zero invariant violations, zero unexpected trace drift, and targeted regression tests passing for every engine fix.

## Source of truth & affected surfaces

- **Canonical sources**:
  - `GameState::events` (`EventLedger` in `managym/src/flow/event.rs`): never trimmed during a game; every turn `>= 2` begins with `TurnStarted { player, turn_number }` (opening moves before turn 1's `TurnStarted` belong to turn 1), and every started step begins with `StepStarted { step }`.
  - `ObjectLkiLog` (`managym/state/src/game_object.rs`): `PermanentId` slots are never reused; `retain_forms` drops only `copiable`, preserving `object`, `permanent`, `controller`, `was_creature()`, and `was_land()` for the whole game.
  - `TurnState` & `PlayerTurnHistory` (`managym/src/flow/turn.rs`), `PermanentDamageHistory` (`managym/state/src/permanent.rs`).
  - State writes: `zones.rs` (`tap_permanent`, `untap_permanent`, `commit_draw`, `commit_zone_move`), `damage.rs` (`change_life`, `commit_life_change`, `commit_damage`), `day_night.rs` (`set_day_night`), and `proposed_event.rs` (`pending_event`, `member_question`, `next_question`, `collect_replacements`, `affected_player`, `apply_replacement`, `commit_counter_change`, `change_counters`).
- **Affected surfaces**:
  - `managym/src/conformance/differential.rs` (new): independent `EventLedger` history fold, no-op write silence probe, replacement/prohibition dispatch probe, and deterministic unit/property tests.
  - `managym/src/conformance/invariants.rs`: invoke history-vs-ledger verification from `invariants::check`, with a `check_with_options` (or `has_life_edit: bool`) flag so `coverage.rs` starts containing `GameStateEdit::SetLife` skip only the `20 + sum(LifeChanged) == player.life` check while still checking every turn/step history invariant.
  - `managym/src/conformance/bounded.rs`: invoke sampled no-op and replacement/prohibition probes on cloned `Game` snapshots during `fuzz` (never mutating the live game, RNG, or receipts).
  - `managym/src/conformance.rs`: wire `mod differential;` and export public test helpers for `managym/tests/semantic_conformance_tests.rs`.
  - `managym/tests/semantic_conformance_tests.rs`: integration tests running all three differential checks across authored orientations.
  - `managym/src/flow/proposed_event.rs`: root-cause fixes for two defects already confirmed during kickoff probes (plus any additional defects exposed by fuzzing):
    1. **`pending.prevented` in `member_question` (`proposed_event.rs:1361`)**: a `Destroy` prevented by a shield counter (`CR 122.1c`) sets `pending.prevented = true` on the converted `ZoneMove { to: Graveyard }`, yet `member_question` still collects and applies graveyard replacements (offering `OrderReplacement` and even creating reflexive triggers for a prevented destruction). Short-circuit `if pending.prevented { return None; }` at the top of `member_question` (Aura `enter_attached_choice` still converts Stack Auras to Graveyard and clears `pending.prevented = false` before continuing).
    2. **Shield-counter damage `ReplacementId` collision (`proposed_event.rs:3075`)**: `damage_replacement_candidates` constructs `ReplacementCandidate::rule(object, 0, ...)`, violating `ReplacementCandidate::rule`'s contract ("an index outside printed text") and colliding in `pending.applied` (CR 614.5) with `replacement_effects[0]` on the same permanent. Assign an index outside the object's printed/granted `replacement_effects` length (matching `departure_replacements` and `battlefield_entry_replacements`).
  - `managym/tests/rules/cr_614_replacement.rs`: targeted regression tests for each engine defect fixed.
  - `conformance/semantic-kernel-w17-v6/evidence.json`: keep untouched if frozen replay digests are unchanged; re-record via `./scripts/record-conformance` only if a real rules bug fix changes a frozen trace.

- **Absent / edge states**:
  - Opening mulligans (`game.state.opening().is_some()`): no `TurnStarted` yet; all turn history counters must be default/zero.
  - Melded permanent deaths (`zones.rs:1529`): the secondary partner card records a `graveyard_arrivals` entry and emits a trigger-only `CardMoved` (not in `EventLedger`). Verify every ledger graveyard move appears in `graveyard_arrivals` in order and any extra `graveyard_arrivals` entry belongs to a melded departure.
  - Cleanup step (`StepKind::Cleanup`): `clear_permanent_turn_history` clears `PermanentDamageHistory::TAKEN_THIS_TURN` before `TurnState::damage_pairs` resets at next Untap; check `taken_this_turn` outside post-TBA cleanup, and `dealt_combat` across the entire ledger always.
  - `GameStateEdit::SetLife` in `coverage.rs` setups: shifts life baseline without `LifeChanged`; skip only the absolute life-sum equality when `Start.edits` includes `SetLife`.

## Boundaries & security

- **Zero release overhead**: `conformance` is never called from `Game::step`, Python bindings, `VectorEnv`, or benchmarks; no fields added to `Game`, `GameState`, `TurnState`, or `Permanent` (`size_of` ceilings unchanged).
- **Performance & host safety**: `check_history_views` is a single linear pass over `EventLedger` (<0.1 ms/step). Active probes (`check_noop_write_silence`, `check_replacement_and_prohibition_invariants`) clone the `Game` and run on sampled steps (every 16 steps + terminal in fuzz) to keep total debug test runtime fast (~10–15 s) and single-process memory low. Run all Cargo/nextest commands with `CARGO_BUILD_JOBS=2 --test-threads 2`.
- **Security**: Strictly local test/conformance code; no auth, secrets, network, or untrusted external input (`lf security-review` not required).

## What goes

- No files, symbols, tests, or fixtures deleted. No compatibility shims or `PUBLIC_MODULES` additions.
- **Explicit exclusions**: Non-event-backed turn counters (`exhaust_abilities_activated`, `equip_abilities_activated`, `warped_this_turn`, `crewed_this_turn`, `lands_played`) do not emit ledger events by design; do not add speculative `GameEvent` variants that would churn frozen replay digests. For entry/placement-time type-dependent counters (`land_entered`, `plus_one_counters_put_on_creatures`), assert sound implication/upper-bound invariants against `CardMoved` / `CountersPut` rather than re-evaluating mutated later-turn layer state.

## Passes

### Pass 1: Materialised history views vs. `EventLedger` (prove-the-plan-wrong pass)
- Create `managym/src/conformance/differential.rs` implementing `check_history_views(game, check_absolute_life)` covering:
  - All 23 event-backed fields of `PlayerTurnHistory` for both `ThisTurn` and `LastTurn` (`CompletedTurn`).
  - `DamageHistory` (`turn.damage_pairs`), `combat_hit_sources`, `casts` (`this_turn` & `previous`), `graveyard_arrivals`, `attacks_this_turn`, `lore_counters_put_this_turn`, `active_drew_this_step`, `turn_number`, `active_player`, `turns_completed`, `day_night`.
  - `PermanentDamageHistory` (`dealt_combat`, pre-cleanup `taken_this_turn`), player `life` totals + `LifeChanged` chaining, in-event running ordinals (`CardDrawn.nth_this_turn`, `LifeChanged.gain_ordinal`, `SpellCast.spend_before`/`spend_after`, `AttackersDeclared.earlier_max_power`), and event-stream cleanliness (no zero-delta `LifeChanged`, zero-amount `DamageDealt`, non-positive `CountersPut`, or no-op `DayNightChanged`).
- Wire `check_history_views` into `invariants::check` (passing `check_absolute_life = !has_set_life_edit` from `bounded.rs`), and add unit tests in `differential.rs` (including fault-injection tests confirming each mismatch is caught).
- Run `semantic_conformance fuzz` (32 cases × 512 commands) and `semantic_conformance_tests`; fix any genuine history/ledger defects discovered in `managym/src/flow/` with targeted regression tests.

### Pass 2: No-op write silence + replacement & prohibition dispatch checkers + engine fixes
- Fix the two verified root-cause bugs in `managym/src/flow/proposed_event.rs`:
  1. Short-circuit `pending.prevented` at the top of `member_question` so shield-counter-prevented `Destroy` events never collect/offer graveyard replacements or emit reflexive triggers.
  2. Fix shield-counter damage `ReplacementCandidate::rule` index in `damage_replacement_candidates` so it sits outside printed/effective `replacement_effects` indices and cannot collide with `replacement_effects[0]` in `pending.applied`.
- Add targeted regression tests in `managym/tests/rules/cr_614_replacement.rs` covering both bugs.
- Implement `check_noop_write_silence(game)` and `check_replacement_and_prohibition_invariants(game, seed)` in `managym/src/conformance/differential.rs`, operating strictly on cloned `Game` snapshots:
  - No-op write silence across all tap/untap/life/counter/player-counter/damage/token/same-zone/day-night/indestructible-destroy no-ops (including with `ModifyCounters` and stun counters present).
  - Replacement & prohibition dispatch across all `ProposedEvent` kinds: prohibitions beat replacements (CR 614.17), `applied` uniqueness & termination (CR 614.5), CR 616.1c/d/e/f/g precedence and APNAP ordering (CR 101.4), and `affected_player` matching rules owner/controller (CR 616.1, including stolen permanents and explicit `entry.controller`).
- Fix any additional genuine engine defects surfaced by these probes, with targeted regression tests.

### Pass 3: Fuzz integration, `semantic_conformance_tests` coverage, and full validation
- Hook sampled `check_noop_write_silence` and `check_replacement_and_prohibition_invariants` into `bounded::fuzz` (every 16 steps + final state, on cloned games so fuzz traces and failure receipts remain deterministic).
- Add fast deterministic integration tests in `managym/tests/semantic_conformance_tests.rs` exercising all three differential checkers across authored matchups.
- Run full targeted validation:
  - Demo commands (`nextest` for `differential`, `semantic_conformance_tests`, `cr_614`; `semantic_conformance fuzz` 32 × 512).
  - `cargo check --manifest-path managym/Cargo.toml -p managym --features python`.
  - `uv run --no-sync python scripts/verify_plan.py run`.
- Verify frozen `evidence.json` digests remain intact (or refresh via `./scripts/record-conformance` only if a rules fix genuinely changed a frozen trace).
