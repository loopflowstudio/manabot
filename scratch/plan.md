# Plan: MTG-611 — Detect state triggers during resolution under CR 603.8

## Scope & Ledger Audit

MTG-611 is a rules-engine fix routed through the `coverage` graph, stacked on MTG-588. The upstream plan is in `57d537d90:scratch/plan.md` and its verification is in [the report](report.md). MTG-611 adds no cards.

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
   [MTG-611 question 1](questions.md#mtg-611).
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

### Pass 4 — built (see Done)

### Pass 5 — built (see Done)

### Pass 6 — state-check cost (in progress)

Started: `bench_states` gains `tome-draws` (Ancestral Recall draws three
beside N Mazemind Tomes) and its `ogre-draws` control, checkpoint
`resolution`. Not yet compiled or run. The candidate filter is in
`scratch/pass6-filter.patch` (not applied, so the baseline can be timed
first): `check_state_triggers` snapshots only command sources and permanents
whose state-trigger leaf holds on the live permanent (`state_trigger_may_hold`),
via a shared `source_snapshot`. Next: run
`cargo run --release --features benchmark --example bench_states -- tome-draws ogre-draws --layers step:resolve,triggers`
at baseline, `git apply scratch/pass6-filter.patch`, rerun, record both in
`scratch/report.md`, run the focused debug `cr_603_trigger_examples` filter,
commit, then delete the patch. The empty-library early exit in
`zones.rs::draw` is intact (`break`). The cold board rebuild per drawn card
is legitimate: the draw's `turn.history` write bumps `characteristics`, and
`statics.rs` conditions read `cards_drawn`. Avoiding it needs a tracked read
for turn history; judge from the timings whether that is worth it.

- Filter state candidates before snapshot and avoid the cold trigger-index
  board build when no candidate can exist (each drawn card and each completed
  batch now bump revisions and rebuild the index); keep the empty-library
  early exit in `zones.rs::draw`.
- Release bench in `bench_states`: empty board and 4/8/16 waiting Tomes,
  before/after timings in `scratch/report.md`.

## Deferred findings

- **Waiting triggers at decisions are not projected** (review 9).
  Pre-existing for event triggers queued during resolution. Needs
  `agent/continuation.rs::append_private_frames` to emit viewer-eligible
  pending occurrences once as kind 7, verified across native, v11, LLM text
  and Academy with private source/target visibility. Separate Task.

## Checks left to CI

Clippy, full Rust debug suite, Engine Budget, Python pilot and Academy
fixture suites.
