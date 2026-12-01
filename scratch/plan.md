# Plan: MTG-611 — Detect state triggers during resolution under CR 603.8

## Scope & Ledger Audit

MTG-611 is a rules-engine fix routed through the `coverage` graph, stacked on MTG-588 (`1dad494496695a723e6ef3d4b3c3e332cb752994`, merged into this branch at `580768aa9d608df2c786b288a7110fe1078e69f2`). No new cards are added to `managym/cards/`, and no cards are deferred to another Task.

- **Existing catalog cards exercising state triggers (`managym/cards/`)**:
  - `csp.dark_depths` (`TriggerCondition::NoCounters { kind: CounterKind::Ice }`)
  - `m21.mazemind_tome` (`TriggerCondition::State(Condition::SourceCountersAtLeast { kind: CounterKind::Page, count: 4 })`)
- **CR examples ledger rows (`managym/tests/fixtures/cr_examples.jsonl`) unlocked by this fix**:
  - Line 84 — `CR 603.8 #1` (`status: "bug"` -> `"tested"`): `rules::cr_603_trigger_examples::cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` (un-ignore `#[ignore = "MTG-611: ..."]`)
  - Line 188 — `CR 704.4 #1` (`status: "bug"` -> `"tested"`): `rules::cr_704_sba::cr_704_4_maro_survives_but_transient_empty_hand_triggers` (un-ignore `#[ignore = "MTG-611: ..."]`)

## Primitive Design (CR 603.8 & CR 608.2n)

### Direct Rules Ownership

- **CR 603.8**: A state trigger fires as soon as the game state matches its condition and waits to go onto the stack at the next available opportunity (stabilization before priority). It does not trigger again until that occurrence has resolved, been countered, or otherwise left the stack.
- **CR 608.2n**: An ability remains on the stack until the final part of its resolution, when it is removed from the stack and ceases to exist.
- **CR 121.2**: Multi-card draws occur one card at a time; a state trigger watching an intermediate hand count can fire between individual draws.

### Representation & Suppression (Zero New `GameState` / Wire Fields)

`resolve_top_of_stack` (`managym/src/flow/resolution.rs`) pops `StackObject::TriggeredAbility` before `resolve_triggered_ability` constructs the `EffectFrame`, which already carries the printed trigger's exact identity (`source_identity: Some(triggered.source_identity)`, `ability: Some(triggered.ability_index)` only when `triggered.inline_effects.is_none()`, and `acquired: triggered.acquired`).

Rather than keeping `TriggeredAbility` on `state.stack_objects` (which would shift `Observation.stack_objects`, `continuation_frames`, frozen pilots, and `CastDuringResolution` stack-top semantics) or adding a duplicate tracking field to `GameState`, derive suppression directly from the resolving frame chain:

1. Add zero-allocation helpers in `managym/src/flow/decision.rs`:
   - `EffectFrame::is_resolving_printed_trigger(&self, source: Option<ObjectId>, ability_index: usize) -> bool`
     - Returns `true` if `self.ability == Some(ability_index) && self.source_ref() == source && self.acquired.is_none()`, else recurses into `self.completion.is_resolving_printed_trigger(source, ability_index)`.
   - `FrameCompletion::is_resolving_printed_trigger(&self, source: Option<ObjectId>, ability_index: usize) -> bool`
     - Exhaustive `match` mirroring `SuspendedResolution::continuation()`: recurses through `Frame(parent)`, `Event { frame: parent, .. }`, `Decision(caller)`, `DiscardDuringResolution(caller)`, `ManaOutput(output)` (`&output.caller`), and `StateBased { next }`; returns `false` for leaf completions (`Priority`, `Continue`, `EndTurn`, `TurnFaceUp`, `Spell`, `Paid`, `Activated`, `DiscardPayment`).
2. Update `Game::state_trigger_waiting(&self, source: Option<ObjectId>, ability_index: usize, active_frame: Option<&EffectFrame>) -> bool` (`managym/src/flow/triggers.rs`) to check:
   - `self.unplaced_triggers()` (`pending_triggers` + `trigger_placement`)
   - `self.state.stack_objects` (waiting on stack)
   - `active_frame`, `self.state.suspended_decision`, and `self.state.cast_caller` via `is_resolving_printed_trigger`.

Note: `Effect::EndTheTurn` replaces `*frame` with a fresh `FrameCompletion::EndTurn` frame (clearing `ability`), matching CR 725.1b (abilities on the stack cease to exist).

### Mid-Resolution Detection & Fast Path

Expose `Game::check_state_triggers_in(&mut self, active_frame: Option<&EffectFrame>)` (with `check_state_triggers(&mut self)` delegating to `self.check_state_triggers_in(None)`):

1. **Zero-cost fast path when no state triggers exist (`may_have_state_triggers`)**:
   - Store `has_state_triggers: bool` on `TriggerIndex` (set in `build_trigger_index`).
   - In `may_have_state_triggers(&self)`:
     - Check `self.derived.borrow_mut().at(self.state.revisions()).trigger_index.as_ref()`: when cached, return `index.has_state_triggers` in O(1). Because `DerivedCache::invalidate` preserves `trigger_index` across pure `hand`, `life`, `counters`, and `tapped` changes when no static board read depends on them, this stays O(1) across repeated mid-resolution state changes.
     - When `trigger_index` is uncached, scan live battlefield permanents (`self.state.permanents.iter().flatten()`) and command-zone objects (`ZoneType::Command`) for any `Ability::Triggered` whose `condition.leaf()` is `TriggerCondition::NoCounters { .. } | TriggerCondition::State(_)` — without building `LayerBoard` or `TriggerIndex` (mirroring `refresh_control_with` in `statics.rs`).
     - In `build_trigger_index`, `debug_assert!(!has_state_triggers || self.has_printed_or_granted_state_triggers())` or verify the invariant directly on printed state triggers so the pre-check cannot miss a source `check_state_triggers` would evaluate.
2. **Lean evaluation when state triggers are present**:
   - Return early if `!self.may_have_state_triggers()`.
   - Call `self.refresh_control()` so control-changing continuous effects (`Modification::Control`) are current before checking conditions.
   - Iterate `self.trigger_index()` entries matching `EventKinds::STATE_TRIGGER` directly instead of eagerly snapshotting every permanent through `indexed_sources`:
     - Skip permanently lost-ability sources (`self.characteristics(permanent_id).abilities_lost`).
     - Check `!self.state_trigger_waiting(object, ability_index, active_frame)` *before* evaluating `condition_holds` and *before* calling `self.snapshot_current_permanent(entry.object)`.
     - Only snapshot `ObjectLki` when a state trigger actually fires.
3. **Committed state-change checkpoints**:
   - `run_payment_frame` (`managym/src/flow/decision.rs`):
     - Around `advance_event_batch`: capture `let before = self.state.revisions();`; on `BatchProgress::Complete`, after `bind_event_results`, if `self.state.revisions() != before`, call `self.check_state_triggers_in(Some(&frame))` before enqueueing `followups`, starting the next `Decision::Discard`, or advancing to the next instruction in `frame.queue`.
     - Around `execute_frame_effect`: capture `let before = self.state.revisions();`; if `frame.batch.is_none() && self.state.revisions() != before`, call `self.check_state_triggers_in(Some(&frame))` *before* parking any returned `Some(decision)` into `suspended_decision` (covers direct mutations such as `RemoveAllCounters`, `RemoveCounters`, `Tap`, `Untap`, `ApplyContinuous`, `DrawCards`, `AttachSourceTo`, `CreateEmblem`).
     - In `FrameCompletion::Paid`: after `commit_spell_payment`, if `self.state.cast_caller_mut().take()` returns `Some(caller)`, call `self.check_state_triggers_in(Some(&caller.frame))` before resuming `caller` (catches casting a spell from hand during resolution while suppressing `caller` if it is a resolving state trigger).
   - `Effect::DrawCards` (`managym/src/flow/resolution.rs`):
     - When `count > 1 && self.may_have_state_triggers()`, draw one card at a time (`self.draw_cards(frame.controller, 1)`) and call `self.check_state_triggers_in(Some(frame))` after each card (CR 121.2). For `count == 1`, `run_payment_frame`'s post-effect check handles it; when `!self.may_have_state_triggers()`, preserve the existing `self.draw_cards(frame.controller, count)` call.
   - Direct mid-decision / payment mutations outside `run_payment_frame`:
     - `Decision::SearchNamed` (`managym/src/flow/decision.rs`): call `self.check_state_triggers_in(Some(&suspended.frame))` after `self.move_object(*object_id, ZoneType::Exile)`.
     - `Decision::LookAndSelect` (`managym/src/flow/decision.rs`): call `self.check_state_triggers_in(Some(&suspended.frame))` after moving a card directly to hand (`reveal_object_to_hand` / `move_object(..., ZoneType::Hand)`).
     - `complete_mana_upfront` (`managym/src/flow/mana.rs`): call `self.check_state_triggers_in(Some(&output.caller))` after committing tap / life costs before `complete_mana_output` or `run_frame(costs)`.
     - `apply_mana_cost_tap` (`managym/src/flow/mana.rs`) and direct tap / exile / life cost commits in `managym/src/flow/payment.rs`: call `self.check_state_triggers_in(None)` (which inspects `suspended_decision` and `cast_caller`).

## Build Order & Slices

### Slice 1: Mid-resolution CR 603.8 detection, resolving-frame suppression, and ledger closure (~30–45 min)

- **Files**:
  - `managym/src/flow/decision.rs` — `EffectFrame::is_resolving_printed_trigger`, `FrameCompletion::is_resolving_printed_trigger`, `run_payment_frame` checkpoints, `FrameCompletion::Paid` checkpoint, `SearchNamed` & `LookAndSelect` checkpoints.
  - `managym/src/flow/triggers.rs` — `TriggerIndex::has_state_triggers`, `may_have_state_triggers`, `check_state_triggers_in`, updated `state_trigger_waiting`.
  - `managym/src/flow/resolution.rs` — per-draw check in `Effect::DrawCards` when `count > 1 && self.may_have_state_triggers()`.
  - `managym/src/flow/mana.rs` & `managym/src/flow/payment.rs` — mid-cost state-trigger checks.
  - `managym/tests/rules/cr_603_trigger_examples.rs` — un-ignore `cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` and add constructed interaction tests below.
  - `managym/tests/rules/cr_704_sba.rs` — un-ignore `cr_704_4_maro_survives_but_transient_empty_hand_triggers`.
  - `managym/tests/fixtures/cr_examples.jsonl` — update lines 84 (`603.8 #1`) and 188 (`704.4 #1`) from `"status":"bug"` to `"status":"tested"`.
- **Focused `cargo test` / `cargo nextest` filters**:
  - `cd managym && cargo nextest run -E 'binary(rules_tests) & (test(cr_603_8) | test(cr_704_4) | test(cr_examples_ledger))'`
  - `cd managym && cargo nextest run -E 'binary(cards) & (test(mazemind_tome) | test(dark_depths) | test(state_trigger))'`
  - Full `rules_tests` binary + `cargo clippy --all-targets -- -D warnings` after slice completion.
- **Constructed interactions to verify**:
  1. `cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` (CR 603.8 #1): playing last land triggers once while on stack; spell with `DiscardHand` then `DrawCards(CardsThisWay)` triggers during discard and enters stack once spell finishes.
  2. `cr_704_4_maro_survives_but_transient_empty_hand_triggers` (CR 704.4 #1): Maro survives discard-then-draw while empty-hand state trigger detects transient emptiness and gains 1 life.
  3. **Suppression across multi-instruction resolution**: empty-hand state trigger with `[GainLife(1), DrawCards(1)]` does NOT re-trigger after `GainLife` commits while hand is still empty; ends with 1 card in hand, 21 life, empty stack.
  4. **Suppression across suspended decisions & child frames**: empty-hand state trigger with `[May(Pay {1} -> GainLife(1)), DrawCards(1)]` (and/or `Scry 1` / `ChooseObject` / `CastDuringResolution`) stays suppressed across suspension, child frame / mana payment costs, and resumption — while a *distinct* state trigger on another permanent (e.g. Dark Depths losing its last ice counter during that cost/instruction) *does* fire.
  5. **Rearming after resolution finishes**: if a state trigger's condition still holds after its frame completes (`a_state_trigger_loop_draws_while_its_condition_stays_true`, plus a non-looping rearm case where the second resolution satisfies the condition), it rearms once the frame exits.
  6. **Direct non-batch transient state change & CR 121.2 multi-draw**:
     - Spell executing `[RemoveAllCounters(Dark Depths), PutCounters(Dark Depths, Ice, 1)]` triggers Dark Depths's `NoCounters` state trigger during resolution.
     - Spell executing `DrawCards(3)` from an empty hand triggers a state trigger watching `CardsInHand == 1` once.
  7. **Clone / fork / replay determinism**: cloning `Game` at a suspended decision inside a resolving state trigger preserves suppression identically in both branches (both branches keep `suspended_decision` / `cast_caller` intact, and neither branch leaks private info or drops legal offers).
- **Surfaces changed**:
  - Native Rust engine flow (`managym/src/flow/`) and Rust tests/ledger only.
  - No changes to `managym/state/`, `managym/cards/`, `GameState` fields/hashing, `Observation`, `continuation_frames`, LLM text, learning tokens, Python API (`managym/__init__.pyi`), or frozen input versions (`tests/public_api.json`, `tests/model/test_pinned_pilot.py`).
  - Offers stay complete; replay, forks, and viewer privacy hold.
- **Obsolete symbols deleted**:
  - None (pure rules bug fix).

## Stress States for `card-perf`

1. **Zero-state-trigger regression guard** (existing `bench_states` shapes at sizes 4, 8, 16):
   - `triggers`, `collector-food`, `fumigate-panda`, `venom-team`, `blast-discard`, `diverse-statics`, `mixed`
   - Expected invariant: `may_have_state_triggers()` short-circuits without building `LayerBoard` or `TriggerIndex`, so `boards` rebuilds and `trigger_indexes` counts in `step:resolve`, `step:choice`, and `triggers` do not increase over base.
2. **State-trigger-heavy board during multi-instruction resolution**:
   - N copies (4, 8, 16) of `Mazemind Tome` (below threshold and at threshold waiting) or `Dark Depths` on the battlefield while a multi-instruction spell/ability resolves (e.g. discard-then-draw or counter removal + re-addition).
   - Expected invariant: `check_state_triggers_in` checks `state_trigger_waiting` before `condition_holds` and only calls `snapshot_current_permanent` for newly firing sources, avoiding quadratic snapshot allocations across N waiting/non-firing state triggers.

## Progress

- Pass 1 (uncommitted verification): `check_state_triggers_in(active)` runs in
  `run_payment_frame` before each instruction when revisions changed, and after
  every card of `DrawCards` (CR 121.2). Suppression walks the active frame,
  `suspended_decision` and `cast_caller` chains (`EffectFrame::resolves_printed_trigger`).
  `TriggerIndex::has_state_triggers` is the fast path (no printed-scan pre-check).
  Ledger rows 603.8 #1 and 704.4 #1 are `tested`; two new tests added.
  First run: the batch-complete path skipped the loop-top check, so the check
  moved to just before the next instruction. The rerun of the focused filter was
  still building when the pass ended: rerun it first next pass.
- Remaining: rerun focused nextest filter; SearchNamed/LookAndSelect/mana-cost
  checkpoints; distinct-trigger-fires-during-resolving-trigger test; Dark Depths
  RemoveAllCounters test; clippy on changed files.
