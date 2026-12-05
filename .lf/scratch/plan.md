# Keep trigger doublers active for simultaneous battlefield departures (MTG-766)

- **Base revision:** `5feea24c6922e0bf08f42810657687bc0fe1b7c0` (#778 / MTG-758)
- **Wave:** `coverage` (Verification slot — witnessed divergence from #778)
- **Rules authority:** CR 603.2d (additional trigger occurrences), CR 603.6c (leaves-the-battlefield triggers), CR 603.10a (look-back in time for leaves-the-battlefield and leaves-a-graveyard triggers)

## Outcome & demo

When a permanent with `StaticAbility::TriggersAdditionalTime` (*Wizard's Staff*, *Katara, the Fearless*, *Bifur, Melodic Rider*, or any future trigger doubler) leaves the battlefield in the same simultaneous event batch as a permanent whose leaves-the-battlefield, death, sacrifice, or graveyard-departure trigger fires, the doubler still applies as it existed immediately before the event (CR 603.10a, 603.2d). Symmetrically, a doubler entering in the same batch does not double a departure trigger, and a doubler whose abilities were lost or whose condition failed immediately before the batch does not double it either.

**Acceptance check (headless demo):**

```bash
CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml --package managym-cards --test hob wizards_staff_doubles_dies_damage
```

Both `hob::wizards_staff_doubles_dies_damage_after_a_sacrifice` (existing control) and `hob::wizards_staff_doubles_dies_damage_when_destroyed_with_its_wearer` (currently `#[ignore = "MTG-766: ..."]`, failing with `[4]` vs `[4, 4]`) pass with `#[ignore]` removed.

## Root cause (verified)

1. `Game::commit_event_batch` (`managym/src/flow/proposed_event.rs:1490-1521`) captures pre-batch look-back trigger sources via `snapshot_trigger_sources()` (for battlefield departures) and `graveyard_departure_sources()` (for graveyard departures) before committing any move in the batch.
2. After all moves commit, `process_event_batch(&sources, &graveyard_sources)` -> `drain_pending_events` (`managym/src/flow/triggers.rs:909-973`) matches `CardMoved { from: Some(ZoneType::Battlefield), .. }`, `PermanentSacrificed`, `DeathBatch`, and `CardsLeftGraveyard` against those pre-batch `TriggerSourceSnapshot` slices.
3. Inside `firing_triggers` (`triggers.rs:1160-1161`), `self.additional_trigger_times(source)` (`triggers.rs:1808-1849`) iterates `self.for_each_functioning_static(None, ...)` against the **post-batch** `LayerBoard` and `self.state.permanents`. Any doubler that departed in the batch is already gone, any `AdditionalTriggers.condition` is evaluated post-batch, any pre-batch ability loss on a surviving doubler may have ended, and any doubler that entered in the same batch is already live.
4. All gameplay battlefield departures (effects, SBAs including simultaneous lethal combat damage and legend rule, and payment sacrifices/exiles) commit through `commit_event_batch`.

## Source of truth & affected surfaces

**Canonical authority:** `Game::additional_trigger_times(&self, source: &TriggerSourceSnapshot) -> usize` in `managym/src/flow/triggers.rs`, backed by `StaticKinds::trigger_doubler` on `LayerBoard` (`managym/src/flow/statics.rs`) and a crate-private precomputed count `#[serde(skip)] additional_triggers: Option<usize>` on `TriggerSourceSnapshot`.

**Design:**
- **`managym/src/flow/statics.rs` (`StaticKinds`):** Add `pub(super) trigger_doubler: bool` and set it in `StaticKinds::note` when matching `StaticAbility::TriggersAdditionalTime(_)`. `StaticKinds::note` already runs for both functioning battlefield statics and functioning command-zone statics during `LayerBoard` evaluation, matching `for_each_functioning_static` exactly.
- **`managym/src/flow/triggers.rs` (`TriggerSourceSnapshot`, `snapshot_lookback_sources`, `additional_trigger_times`):**
  - Add `#[serde(skip)] additional_triggers: Option<usize>` to `TriggerSourceSnapshot` (preserving exact v16 JSON bytes checked by `trigger_source_snapshot_keeps_v16_bytes_after_departure`).
  - Extract `snapshot_lookback_sources(&self, kinds: EventKinds) -> Vec<TriggerSourceSnapshot>` used by both `snapshot_trigger_sources()` and `graveyard_departure_sources()`. Hold one `self.board_scan()`, read `has_doubler = self.layer_board().static_kinds.trigger_doubler`, and set `snapshot.additional_triggers = Some(if has_doubler { self.additional_trigger_times(&snapshot) } else { 0 })` while the pre-batch board (permanents, attachments, combat state, layered views, `Asker::Source`, and `condition_holds` inputs) is intact.
  - Keep `indexed_sources`, `trigger_ability_sources`, and `From<ObjectLki>` initializing `additional_triggers: None`, so post-batch events (ETB, damage, counters, spells, `sync_enduring_story()` grants for ETB triggers, and live-source unit tests) continue evaluating against the live board. Fixtures that move a permanent with `move_object` outside a batch get no doubling for the departed source; a fixture that needs it takes its sources from `snapshot_trigger_sources()` first.
  - In `additional_trigger_times`:
    1. If `let Some(extra) = source.additional_triggers`, return `extra` directly.
    2. If `!self.layer_board().static_kinds.trigger_doubler`, return `0` in O(1) without walking `static_sources`.
    3. Otherwise run the existing `for_each_functioning_static` loop unchanged.
- **Absent / error states:** `additional_triggers: None` means "this snapshot was taken from the current board, so the board answers"; say so in the field's doc comment, and rewrite the `additional_trigger_times` doc comment, which still describes the Equipment reconstruction. `additional_triggers: Some(0)` means "evaluated pre-batch; zero doublers applied" (never falls back to post-batch statics). Command-zone emblem sources have no `PermanentId` and evaluate to `0` under both paths. `OnceEachTurn` caps `copies` at `Some(1)` before `additional_trigger_times` is queried.
- **Unaffected surfaces (verified):**
  - No `GameState`, `ObjectLki`, `CardDefinition`, `ContentPack`, `Observation`, v11/Scene policy input, `protocol/*.schema.json`, or public Python API changes.
  - No `bench_steps` or `bench_search` decks use *Wizard's Staff*, *Katara, the Fearless*, or *Bifur, Melodic Rider*, so Engine Budget digests are unchanged.

## Boundaries & security

- **Performance / Engine Budget:** `StaticKinds` grows from 6 to 7 `bool`s (zero growth to `GameState`, `Permanent`, `Object`, `Game`, or `DerivedCache` `size_of` assertions). On boards with no trigger doubler (the common case in `bench_steps` and `bench_search`), `snapshot_lookback_sources` does zero doubler scans and `additional_trigger_times` returns `0` in O(1), avoiding the existing `for_each_functioning_static` scan on every trigger. On boards with a doubler, `snapshot_lookback_sources` holds one `BoardScan` so debug builds validate `LayerBoard` once per batch instead of once per source.
- **Security:** Pure deterministic rules logic inside `managym/src/flow/`. No auth, secrets, network, or untrusted input boundary changes; `lf security-review` is not needed.

## What goes

- Remove `#[ignore = "MTG-766: Trigger doubling misses equipment destroyed with its wearer"]` from `managym/cards/tests/cards/hob.rs:8683`.
- Delete `attached_permanent_or_departed` (`managym/src/flow/statics.rs`); `StaticScope::Attached` in `matches_static_scope` reads `attached_permanent`. It reconstructed the pre-event attachment from the post-event board for the one case where the Equipment survives its host; the frozen count answers that case and the simultaneous one, and no gameplay departure reaches the live path (root cause 4).
- Delete the `.or_else(|| source.lki.as_ref().map(|lki| lki.permanent))` fallback in `additional_trigger_times`: a source with `additional_triggers: None` that is not a current permanent returns `0`. Re-source `retained_departure_predicate_uses_departing_copy_after_reentry` (`managym/src/flow/target_authority_tests.rs`) from `snapshot_trigger_sources()` taken before the move, asserting the frozen count survives the departure and the re-entry as another copy.
- **Exclusions:** Do not introduce event-filtered trigger doublers (e.g., *Teysa Karlov* / *Gandalf the White*) or alter `AdditionalTriggers` schema, delayed-trigger doubling, or card definitions.

## Passes

### Pass 1: Pre-batch trigger-doubler snapshot, witness activation, and rules coverage

1. **Engine changes:**
   - Add `trigger_doubler: bool` to `StaticKinds` in `managym/src/flow/statics.rs` and note `StaticAbility::TriggersAdditionalTime(_)`.
   - Add `#[serde(skip)] additional_triggers: Option<usize>` to `TriggerSourceSnapshot`, add `snapshot_lookback_sources` for `snapshot_trigger_sources` and `graveyard_departure_sources`, and short-circuit `additional_trigger_times` on `source.additional_triggers` and `!static_kinds.trigger_doubler` in `managym/src/flow/triggers.rs`.
2. **Witness and directed rules tests:**
   - Un-ignore `hob::wizards_staff_doubles_dies_damage_when_destroyed_with_its_wearer` in `managym/cards/tests/cards/hob.rs` (already registered in `managym/tests/fixtures/external_scenarios.jsonl:224`).
   - Add directed rules tests in `managym/tests/rules/cr_603_trigger_examples.rs`:
     - *Katara, the Fearless* (`StaticScope::YouControl`) dying simultaneously with another Ally (board wipe and simultaneous lethal combat damage SBA) doubles the Ally's dies trigger.
     - *Bifur, Melodic Rider* (`AdditionalTriggers.condition: Some(Condition::HasEnduringStory)`) dying simultaneously with another Dwarf doubles when enduring story held pre-batch and does not when absent.
     - A surviving permanent with "Whenever another creature dies" still gets doubled when its doubler (*Katara* or *Wizard's Staff*) leaves alongside the dying creature.
     - A doubler suppressed by ability loss before a simultaneous wipe (where the suppressor also leaves) does not double the departure trigger.
     - A doubler entering in the same batch as a departure does not double the departure trigger, while still doubling an ETB trigger in that same batch.
     - Two doublers leaving simultaneously triple a dies trigger (`1 + 2 = 3`), while a `OnceEachTurn` departure trigger remains capped at `1`.
     - A graveyard-departure trigger (`CardsLeftGraveyard`) keeps its pre-batch doubler when the doubler leaves simultaneously and ignores a doubler entering from the graveyard in the same batch.
3. **Verification (foreground, debug + formatting + bindings):**
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `cargo check --manifest-path managym/Cargo.toml -p managym --features python`
   - Focused demo check: `CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml --package managym-cards --test hob wizards_staff_doubles_dies_damage`
   - Focused rules and snapshot tests: `CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml --lib target_authority_tests` and `CARGO_BUILD_JOBS=2 cargo test --manifest-path managym/Cargo.toml --test rules cr_603_trigger_examples`
   - Diff verifier: `uv run --no-sync python scripts/verify_plan.py run`

## Review targets

From the plan-stage concept review (`.lf/scratch/concept-review.page.html`). One look-back answer for trigger doubling:

1. `attached_permanent_or_departed` no longer exists and `StaticScope::Attached` reads `attached_permanent`. Check: `grep -rn attached_permanent_or_departed managym/` is empty, and both `hob::wizards_staff_doubles_dies_damage_*` witnesses pass. The sacrifice control passes today only through that function, so a failure there means a gameplay departure bypasses `commit_event_batch`; fix that path, do not restore the function.
2. `additional_trigger_times` has no last-known-information fallback for its source, and `retained_departure_predicate_uses_departing_copy_after_reentry` takes its source from `snapshot_trigger_sources()`.

## Shared mechanisms

**Look-back trigger doubling (CR 603.2d with 603.10a).** The extra-occurrence count of a leaves-the-battlefield, dies, sacrifice or leaves-a-graveyard trigger is taken from the pre-batch board when its source is snapshotted, never from the board after the batch. Ruling (*Drivnod, Carnage Dominus*, 2023-02-04): a creature dying at the same time as the doubler, the doubler itself included, still triggers an additional time. XMage asserts it in `WizardsStaffTest.testSimultateousDeathTrigger` (ledger row 224, the witness). Forge's `StaticAbilityPanharmonicon.countPanharmonicon` scans `LastStateBattlefield` when the trigger `looksBackInTime()` (read on `master`, not the census pin); it keeps the pre-event board and evaluates late, where managym evaluates early and keeps the number. Phase: not established (its `triggers.rs` was too large to read here). Directed test: `hob::wizards_staff_doubles_dies_damage_when_destroyed_with_its_wearer`.

## Deferred findings

- The frozen value is one count per source. Event-filtered doublers (*Teysa Karlov*, *Drivnod*, *Gandalf the White*) need the matching doublers kept with their event filters and counted at firing. No catalog card needs it.
- On a board with a doubler, every departure batch counts each look-back source against every functioning static whether or not a trigger fires. Engine Budget decks hold no doubler. Check only if a recipe deck plays *Katara, the Fearless*.
- Phase precedent for look-back doubling is unverified.
