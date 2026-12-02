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

- Pass 8 (e579e30a9, test fixes 90c0f67bb): DistributeCounters grouped
  (`placed`); look-and-select rest deferred via `FrameCompletion::LibraryBottom`
  (projected as return "library order" + `placement`, reusing registered
  names); per-modification grant slots; graveyard state-trigger sources
  indexed. Findings: `scenario_refresh_priority` detects but never places a
  pending trigger, so state-trigger fixtures must change state through a real
  action; Clone's copy choice comes before entry (CR 614.12), so Clone is
  still on top of the library at that choice. Debug: rules_tests 282/282
  (2 ignored), engine lib 599/599, touched card tests and learn_setup pass.

- Pass 8b (459a6feb8, getter fix in the next commit): pending triggers
  outside placement project once as parentless kind 7 for their deciding
  controller; a resolution's root frame is parented to its resolving stack
  frame by exact id (Fabled Passage parents now `[0,1,2,3]`); copied
  triggered abilities fill the existing v11 stack `is_copy` column and an
  `is_copy` field through JSON, Python, experience/protocol schemas, text and
  Academy (questions.md MTG-611 #5). Debug: engine lib 599/599, cr_603_8
  16/16, observability 97/97, schema tests pass; after one extension rebuild
  the named Python checks plus effect-execution input and pinned pilot pass
  (137, zero drift). Academy vitest not run here (no node_modules).

- Pass 9 (bd8ea063e, 2d2b05049): revision-138 divergence was a resolving
  trigger leaving its departed spell's copiable LKI (payment receipt,
  targets) forever, blocking land folding; copiable values now drop when
  the last trigger naming the spell leaves. Same 174 Commands/offers/events
  and terminal; new `state-triggers` authority, parity and semantic-kernel
  receipts (old ones kept); verifier reports rejections instead of
  `KeyError`. Release tome/ogre pair: 16 Tomes 2.1–2.2× Ogre, unchanged
  ([report](report.md#mtg-611-pass-9-state-check-cost)).

- Pass 10 (845ece107): discard completion shares `discard_candidates`;
  RemoveCounters picks wait on `EffectFrame.removing` and commit as one
  CounterChange batch (stop mode is `RemoveCounters { up_to: 0 }`, label
  "Decline"); `add_produced_mana` checks state triggers for fixed, chosen
  and triggered output; `IdlePlacements` in stabilization draws a repeating
  idle placement (CR 104.4b); `functions_from_graveyard` gates graveyard
  eligibility and `match_trigger_wrappers` consumes `InGraveyard`;
  `exile_stack` owns the CR 725.1a discard of waiting triggers and calls
  `release_spell_copies`; immediate move path simplified, formatting-only
  hunks reverted. Debug: rules_tests 290/290, engine lib 599/599, card roots
  a_c/fdn/fra/m/observability + tla counter/discard/mana 502/502, authored
  match, state hash and semantic conformance 34/34. Findings: a watcher
  whose state still holds after it resolves retriggers forever, so fixtures
  must falsify it; constructed positions offer single-target choices.
  Deferred: tome/ogre release bench with the mana check (no release build
  here) and Python checks that read the stop-mode tokens (need a rebuild).

- Passes 11–12 (d4c40e9bf, a9a5563f7, a97548c73, 483457af4): sampled worlds
  keep waiting discard/look/search/bottom picks; activated copies set
  `is_copy`; Academy pending line per kind-7 frame; pinned pilot zero drift,
  authored parity 143/143, release tome/ogre 1.5–2.2× (unchanged).

- Pass 13 (aef0a1e9e, 1a8607e1a, 0a20ddb3a): Elemental Teachings one Shuffle
  batch; Crashing Wave, Fancy Footwork, Earth Kingdom Soldier, Jet, Appa,
  Sozin, Appeal to Eirdu, Secret Tunnel act over `ObjectSelector::Targets`;
  `Retained` carries the asking source; triggers placement certainly removes
  (CR 603.3d) leave before the order prompt (`placement_removes`); granted
  triggers named by `granted_trigger_event`; look-and-select entrants and
  rest form one `inspected_groups` entry. Debug: rules_tests 294/294, engine
  lib 602/602, tla 495/495, observability 97/97; pinned pilot zero drift,
  text + learn contract 137/137, public API check; Academy fixture digests
  refreshed.

- Pass 14 (51a5a1cfd, 75dba2aa2): review 5's six findings. Visions and
  Zimone act over `Targets` in one batch; `ForEachTarget` deleted (tokens
  and "iteration" labels retired); `produce_tap` checks after the tap cost;
  `flush_triggers`/`placement_removes` remove certainly unplaceable
  (incl. modal) triggers before ordering; `InspectedGroup` records known
  ranks and `rebind_commitments` samples the rest; `capture_bindings`
  resolves source relations. Debug: rules_tests 301/301, engine lib
  600/600, tla 496/496, fdn 203/203, observability 97/97; pinned pilot zero
  drift, public API clean, Academy digests refreshed.

## Concept review 6 (`scratch/concept-review.html`, reviewed 4433cd324..75dba2aa2)

Keeps: completed-action detection, source + ability/grant identity,
`FrameCompletion::Ability`, Visions/Zimone batches, kind-7 continuation,
`is_copy`. Questions 1–2 unanswered; headless, recommended "yes" taken for
both (questions.md #11). Reproductions are in the review.

### Pass 15 (next): review 6's four findings plus one cleanup

1. **Printing knowledge, not object identity, at an inspected rank.** Two
   Clones on top, select one, opponent knows the top printing: today
   `unseen_counts` (`agent/observation.rs`) differs by which copy was taken
   and 16/16 sampled forks reproduce the true rank. A known printing at a
   rank constrains which objects may occupy it; exact identity only for
   evidence singling out the copy. Fix `selection_sampling.rs::{inspection_slots,
   inspected_groups, rebind_commitments}`, `unseen_counts` and the library
   reservation in `possible_worlds.rs` from one evidence source (one Clone
   copy can satisfy both rank and entrant facts). Test: equal public rows
   and feasible rank assignments from both roots through entry and bottom
   placement; keep the known-Wind-Drake-on-top and exact-restore controls;
   replace the assertion in
   `cr_603_8_a_sampled_inspection_does_not_reveal_the_entrants_rank` that a
   known top Clone must be the selected object.
2. **Multi-permanent tap cost commits whole.** Supportive Parents + Gray
   Ogre + Sol Ring with a "exactly one creature tapped" state ability ends
   at 21 life; must stay 20. `mana.rs::apply_mana_cost_tap` taps and checks
   CR 603.8 per pick (also used by the coupled planner); keep selected
   identities on the cost, exclude them from later picks, tap all at
   completion, check before producing mana. Same boundary in
   `payment.rs::pay_with_object` multi-permanent tap; trace The Cabbage
   Merchant's two Foods. A single-tap Forest keeps its check before
   production. CR 118.3, 601.2h, 605.3b.
3. **Dragon Mage discards both hands as one event.** `scg.rs::dragon_mage`
   loops per seat; replace with `DiscardHand { who: EachPlayer }` then
   draws in APNAP order one card at a time. Witness: active player's empty
   hand + opponent-has-more watcher must not gain life. CR 101.4, 121.2c,
   701.9a. Card-program change: check pinned pilot, refresh fixtures.
4. **Placement offers only completable choices.** Two repeatable triggers
   each needing a target ability, or one needing two distinct creatures
   with one creature: `OrderTriggers`/`ChooseTarget` repeat forever.
   `triggers.rs::placement_removes` accepts any ability-targeting clause and
   stops at the first candidate; `flush_triggers` can publish a partial
   target choice below its minimum. Share completion-aware target and mode
   viability between offers and forced removal; keep the order choice when
   another placeable ability can supply a target (including ordering the
   unplaceable one first); keep optional clauses and once-per-turn
   exhaustion. No Command limit. CR 104.4b, 115.5, 603.3b–d, 700.2a.
5. Restore the two formatting-only hunks in `flow/mana/autotapper.rs`
   (follow-up payment check, suffix sum) to upstream.

Teaches: whether the trigger/selection boundary is complete across costs,
card programs and placement; if review 7 finds only measurement or polish,
advance.

## Deferred findings

- Paired base/branch state-check measurement on identical board and
  graveyard shapes (zero or one eligible graveyard source, plus fixed mana
  activations), paired samples with dispersion and checked outcomes (reviews
  3 and 5; separate outcome; CI Engine Budget gates >10%). Review 5: the
  recorded 2.2× compares different boards; a positive prefilter can evaluate
  the state predicate twice. Not grounds for a shared mutable cache or new
  observation capacity.

## Checks left to CI

Clippy, full Rust debug suite, Engine Budget, Python pilot and Academy
fixture suites, Academy vitest (`stackProvenance` activated-copy case; no
node_modules here), paired base/branch state-check measurement.
