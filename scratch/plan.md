# Plan: MTG-611 — Detect state triggers during resolution under CR 603.8

## Scope & Ledger Audit

MTG-611 is a rules-engine fix routed through the `coverage` graph, stacked on MTG-588. The upstream plan is in `9b92aadc4:scratch/plan.md` and its verification is in [the report](report.md). MTG-611 adds no cards.

- **Existing catalog cards exercising state triggers (`managym/cards/`)**:
  - `csp.dark_depths` (`TriggerCondition::NoCounters { kind: CounterKind::Ice }`)
  - `m21.mazemind_tome` (`TriggerCondition::State(Condition::SourceCountersAtLeast { kind: CounterKind::Page, count: 4 })`)
- **CR examples ledger rows (`managym/tests/fixtures/cr_examples.jsonl`) unlocked by this fix**:
  - Line 84 — `CR 603.8 #1` (`status: "bug"` -> `"tested"`): `rules::cr_603_trigger_examples::cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness` (un-ignore `#[ignore = "MTG-611: ..."]`)
  - Line 188 — `CR 704.4 #1` (`status: "bug"` -> `"tested"`): `rules::cr_704_sba::cr_704_4_maro_survives_but_transient_empty_hand_triggers` (un-ignore `#[ignore = "MTG-611: ..."]`)

## Rules owned

CR 603.8 (state trigger fires once, rearms when its occurrence leaves the
stack), CR 608.2n (an ability stays on the stack until resolution ends),
CR 121.2 (draws one at a time), CR 610.3 (linked return is a later one-shot
effect), CR 603.4 (intervening if), CR 704.4.

## Done

- Passes 1–3 (`56b1e1304`, `6762850e2`, `c68e70a7a`): mid-resolution check in
  `run_payment_frame` by revision diff, per-card draw check, frame-chain
  suppression, `has_state_triggers` fast path, SearchNamed/LookAndSelect
  per-pick checks, ledger rows 603.8 #1 and 704.4 #1 `tested`. Focused debug
  nextest 26/26. These outcomes must survive: Dark Depths → Marit Lage, Tome's
  fourth counter stacks above Scry, countering Tome with four counters
  rearms it, Maro survives with the life gain waiting.
- Pass 4 (`c0e4621ae`): resolving activated and triggered abilities stay on the stack
  (`FrameCompletion::Ability(id)`, removed by `remove_stack_ability`, which
  also serves counter and fizzle and checks state triggers at departure);
  frame-chain helpers deleted. State triggers are checked after each completed
  event batch (before linked returns), each instruction without a batch, each
  card of `zones.rs::draw`, each immediate batch (life costs) and each
  mana-cost tap/activation. Tests for review cases 2–5 plus source/occurrence
  identity in the two-trigger test; formatting churn reverted. Finding: test
  setups that move a card to hand after injecting a watcher now see that state
  (immediate batches are checked), so watchers are injected after setup moves.

- Pass 5 (1bc77d61f): state triggers match through the shared
  `source_triggers` walk (granted origin, wrappers with no event,
  once-per-turn, intervening if, CR 603.2d additional times) and commit
  through `enqueue_fired`. Waiting identity is the source plus the printed
  ability of that face or the acquired grant; `TriggeredAbilityOnStack.copy`
  marks CR 707.10 copies, which never hold an ability back. SearchNamed
  (`picked`) and LookAndSelect (`selected: Vec<ObjectId>`) keep picks in
  place and move them together when choosing ends (battlefield picks in one
  batch); picks are projected in the decision record. Tests: Sozin-style
  split search, three cards to hand, granted, false intervening if, Katara,
  copy (`resolution_tests.rs`).

- Pass 6 (c0e84c38b): `check_state_triggers` snapshots only command sources
  and permanents whose state-trigger leaf holds (`state_trigger_may_hold`);
  `tome-draws`/`ogre-draws` bench. 16 Tomes 3.1× → ~2× the Ogre control
  ([report](report.md#mtg-611-pass-6-state-check-cost)); the per-draw index
  rebuild stays (turn history bumps `characteristics`).

- Pass 7 (d0d2822ee): `Game::as_one_action` defers state checks to the end
  of one complete rules action (each draw after `CardDrawn`, Accumulate
  Wisdom, graveyard shuffle, distinct-name search, counter removal);
  `Decision::Discard` and `OpponentSplitsRevealed` keep `selected` picks and
  move them in one batch; bulk moves map arrivals by proposal ordinal;
  `reveal_objects_to_hand` counts from the known hand before the move; one
  `state_leaf_holds`; SearchNamed projects `selected`, labels
  "Choose X from Zone" / "Finish searching, exile the chosen cards and
  shuffle" (Python callers and the recovery oracle updated, unrun: needs an
  extension rebuild). Sozin's TLA fixture now expects its resolving trigger
  on the stack. Debug: engine lib 590/590, rules_tests 278/278, card filter
  (discard/search/reveal/Sozin) passes.

## Concept review 2 (`scratch/concept-review.html`, reviewed `36776b00b`)

Review 1 (at `c68e70a7a`) is settled by passes 4–6. Review 2 kept the
stack lifetime, APNAP placement and rearm at stack departure, and found that
detection still runs inside half-finished rules actions. Reproductions are in
the review; each finding below is queued in a pass.

Questions 1–3 got no answer; headless, the recommended "yes" is taken for
all three (questions.md MTG-611 #3):
1. The owner of each complete rules action checks state triggers (draws, bulk
   moves), not the immediate batch of each member move.
2. A granted occurrence carries its exact acquiring effect and slot.
3. The waiting occurrence, resolving-stack link and copy status reach the
   shared viewer-safe decision in this Task. **For ship-review:** this moves
   review-1 finding 9 out of Deferred; new token names and column meanings
   become checkpoint commitments once released. Alternative passed over:
   a separate Task, which leaves this Task's new stack row and copy rearm
   invisible to the deciding player.

## Remaining passes

### Pass 8 status (e579e30a9, partly built)

Built: DistributeCounters grouped (`placed`), look-and-select rest deferred
via `FrameCompletion::LibraryBottom`, per-modification grant slots
(`push_granted_trigger`), graveyard state-trigger sources in the index.
First focused debug run (fail-fast) stopped at
`cr_113_6k_a_graveyard_state_trigger_triggers_once`: the occurrence is
detected from the graveyard Ogre, but life stays 20 after `settle` (it should
be 21). Find out why the occurrence doesn't resolve as gain-life + draw (does
`settle` decline it, or does resolution read the graveyard source's ability
wrongly?). Then rerun the filter with `--no-fail-fast`; the other new tests
and `revealing_two_copies_…` (engine lib) have not run. Projection (Q3)
and the Python rebuild checks below are still to do.

### Pass 8 — leftovers of pass 7, occurrence identity, functioning zone, and the decision view

- **Carried from pass 7:** `finish_look_and_select` still runs
  `library_order_decision` (random bottom order, knowledge) before the
  battlefield entry batch and its Clone choice; defer it until the entry
  batch finishes (needs a frame continuation, not a new decision). Test:
  Wind Drake above Clone, fork at the copy choice, check zones and library
  order. `DistributeCounters` still commits one counter per pick; group the
  picks like Discard. RevealUntil known-hand test with two copies of one
  printing in a sampled fork. Rebuild the extension once and run
  `tests/academy/test_named_search_recovery.py`,
  `tests/model/test_catalog_naming.py` and the SearchNamed case of
  `tests/semantic/test_text_observation.py`.

- **Grant slot**: `enqueue_fired` writes slot zero for every grant and
  `state_trigger_waiting` compares effect bytes. Keep a distinct slot per
  effective ability (each granting modification in one effect) through
  waiting, stacking and copying. Test: two grants from one effect (zero / one
  card, both "draw, then scry 1"); at Scry the second waits.
- **Graveyard sources**: include eligible graveyard sources in state checks
  via existing zone-function rules (`build_trigger_index`, `graveyard_triggers`).
  Test: `InGraveyard(State(CardsInHand == 1))` on a graveyard Ogre fires once;
  leaving and returning is a new appearance.
- **Projection** (Q3): `append_private_frames` emits the viewer-eligible
  pending occurrence once as kind 7; `StackObjectData`/`project_stack_object`
  and v11 carry the triggered-ability copy flag; `Projection::completion`
  keeps a viewer-safe link to the resolving stack row. Fabled Passage fetch
  fixture relation parents are `[0, 0, 2, 3]`, expected `[0, 1, 2, 3]`.
  Check native JSON, scalar/vector v11, LLM text and Academy on one fork;
  preserve saved column meanings; `pinned_pilot.py record --reason` if needed.

### Pass 9 — recorded Command parity and paired timing

- `test_checked_authored_match_parity_receipt` (UR Lessons vs GW Allies)
  diverges after revision 23 (Accumulate Wisdom): at 138 offer 2 now means a
  Plains tap, at 140 the tape plays Forest where only trigger order is
  offered; the verifier then raises `KeyError: 'status'`. Compare recorded
  and current offers at the first divergence; keep the old recording on its
  engine, produce a separately identified current receipt if rules demand it,
  and fix the verifier's error read.
- Paired release `tome-draws`/`ogre-draws` after pass 7 (half-draw check gone)
  before changing trigger-index invalidation.

## Deferred findings

- Dedicated paired Engine Budget measurement (separate outcome; CI gates >10%).

## Checks left to CI

Clippy, full Rust debug suite, Engine Budget, Python pilot and Academy
fixture suites.
