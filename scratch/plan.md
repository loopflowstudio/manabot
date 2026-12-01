# Plan: MTG-611 — Detect state triggers during resolution under CR 603.8

## Scope & Ledger Audit

MTG-611 is a rules-engine fix routed through the `coverage` graph, stacked on MTG-588 (`1dad494496695a723e6ef3d4b3c3e332cb752994`, merged into this branch at `580768aa9d608df2c786b288a7110fe1078e69f2`). No new cards are added to `managym/cards/`, and no cards are deferred to another Task.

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

## Concept review (`scratch/concept-review.html`, reviewed `c68e70a7a`)

The checkpoint is wrong: revision sampling and UI-sized picks don't match
completed rules actions. Reproduced counterexamples (temporary debug drivers):

1. **Sozin split search** — selecting the first of two Gray Ogres queues an
   exactly-one-card trigger before the second pick; opponent ends at 21,
   expected 20. LookAndSelect putting three cards into an empty hand stacks a
   watch-for-two trigger; expected zero.
2. **Rearm at stack departure** — countering an empty-hand trigger with an
   ability that then draws leaves zero triggers; expected one.
   `counter_ability` removes via `stack_objects_mut`, which bumps no revision,
   so `run_payment_frame` skips the check.
3. **Resolving ability as a target** — "you may cast a spell from hand, then
   draw" with only an ability-counter in hand: no cast offer, because
   `resolve_top_of_stack` pops the ability before `legal_targets_for_spec`.
4. **Mana activations in a payment** — two Sunbaked Canyons paying {R}{R}
   at 20 life with a watch-for-19 gain-4: ends 18, expected 22. Refutes
   `scratch/questions.md` #11.
5. **Linked return** — Day of Judgment with a linked return of a second Ogre:
   no zero-creatures trigger. The follow-up `continue` at decision.rs ~1570
   precedes detection. Same boundary in `proposed_event.rs::advance_immediate_batch`.
6. **Effective ability** — granted empty-hand ability on Sol Ring: 0, expected
   1. Printed ability with false intervening-if: 1, expected 0. Tome beside
   Katara: one occurrence, expected two. `check_state_triggers_in` walks
   printed abilities and builds `PendingTrigger` itself.
7. **Copies** (source trace) — `retarget.rs::copy_stack_object` keeps source
   and printed index, so a copy suppresses the original after it is countered.
8. **Draw loop / perf** — per-card `zones.rs::draw` calls lose the
   empty-library early exit; cold `trigger_index` builds the board to find
   zero candidates; `indexed_sources` snapshots before the waiting check.
   No release timings exist.
9. **Pending trigger not projected at a decision** — at Scry the controller's
   continuation lacks waiting-trigger kind 7; `append_private_frames` skips
   the pre-placement queue. (Deferred, below.)
10. **Cleanup** — delete `returns_to_printed_trigger` /
    `resolves_printed_trigger` once the ability stays on the stack; the
    two-trigger test (`cr_603_trigger_examples.rs` ~506) must assert source
    and occurrence identity; revert formatting-only churn in `agent/env.rs`,
    `agent/heuristic/choices.rs`, `flow/mana/autotapper.rs`,
    `python/vector_env_bindings.rs`, FDN/FRA/RNA/USG card tests,
    `learn_setup_tests.rs`, `decision_group.rs`, `structured_attacker_offers.rs`.

Review questions 1–3 got no answer; headless, the recommended answers are
taken (all "yes"). **For ship-review:** keeping the resolving triggered ability
in `stack_objects` through resolution (as spells already are) adds a stack row
to observations at decisions inside ability resolution. Alternative passed
over: frame-chain suppression, which cannot supply the legal target in (3) or
rearm in (2). If `tests/model/test_pinned_pilot.py` moves, record the break
with `scripts/pinned_pilot.py record --reason` (rules-correct CR 608.2n view).

## Remaining passes

### Pass 4 — the stack owns the occurrence; detection at completed actions

Sync first: origin/main has `8dac75d0f` (inherited trigger modes and targets
before they stack) and `e9565f7ba` (resolution payment changes); reuse their
capture and placement APIs.

- `resolve_top_of_stack` keeps `StackObject::TriggeredAbility` on the stack;
  its frame refers back by stack id; completion removes that id (also when a
  spell was cast above it). EndTheTurn still clears it (CR 725.1b).
- `state_trigger_waiting` reads unplaced triggers and `stack_objects` only;
  delete the frame-chain helpers and their `active_frame` plumbing if unused.
- Detection boundaries (replace the revision diff): after each completed event
  batch and before its follow-ups/linked returns (`run_payment_frame`,
  `advance_immediate_batch`), after each direct-effect instruction, after
  each draw inside the existing `zones.rs` draw loop (restore early exit),
  after each mana activation and direct tap/life cost commit (with the caller
  still on the stack), and at stack departure (`counter_ability`, any removal).
- Tests (rules binary): cases 2, 3 (cast and decline branches, fork at the
  cast offer), 4, 5; two-trigger test asserts identities; existing 603.8 /
  704.4 / Tome / Dark Depths cases stay green. Revert churn (10).
- Teaches: whether stack retention disturbs observation/continuation tests
  and the pinned pilot.

### Pass 5 — simultaneous selections, effective abilities, copies, cost

- SearchNamed and LookAndSelect collect picks (persisted with remaining
  candidates in the selection record so a restore offers the same next pick)
  and move once; battlefield destination and early stop included. Check
  multi-card discard with per-card selection. Sozin fork is acceptance.
- Route state triggers through `firing_triggers`' path: printed and granted
  origin, intervening-if, wrappers, once-per-turn, multiplicity (Katara).
- Occurrence identity: copies don't suppress the original; a face change
  with a different state ability at the same index is a different ability.
- Filter candidates before snapshot; avoid cold board build when no candidate
  exists; release bench of empty board and 4/8/16 waiting Tomes
  (`bench_states`).

## Deferred findings

- **Waiting triggers at decisions are not projected** (review 9).
  Pre-existing for event triggers queued during resolution. Needs
  `agent/continuation.rs::append_private_frames` to emit viewer-eligible
  pending occurrences once as kind 7, verified across native, v11, LLM text
  and Academy with private source/target visibility. Separate Task.

## Checks left to CI

Clippy, full Rust debug suite, Engine Budget, Python pilot and Academy
fixture suites.
