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

- Pass 15 (b5ef358c0..1c27bcdad): review 6's findings. Autotapper
  formatting restored; Dragon Mage is one `DiscardHand { EachPlayer }`;
  tap costs commit whole (`ManaUpfront.tapping`, receipt picks for
  announced Tap/crew components, reserved in the payment model, tapped and
  checked once at completion); placement offers, Decline, modes and forced
  removal share `targets_completable` (ability targets satisfiable only
  with another independently placeable ability in the group); inspected
  ranks read through one `evidence_order` (public entrants at known ranks
  of their printing) for unseen counts, known-library counts, fact
  reservation, feasibility and inspection slots, and a dealt world draws a
  random feasible arrangement. Debug: rules_tests 305/305, engine lib
  600/600, tla 496/496, fdn 203/203, observability 97/97, possible-worlds
  and search suites; pinned pilot passes, public API clean, Academy
  digests refreshed (labels unchanged).

- Pass 16 (7d8c22f79, a40615f4a): review 7's four findings. Forage cards
  (`Forage.exiling`) and Greatwurm counters (`RemoveCounters.removing`)
  wait on the component, are deducted from offers, projected as
  `selected`/`counter placement`, and pay in one batch at completion with
  one state check; Feed the Cycle ends at 20, Greatwurm's watcher at 21.
  Placement passes `putative` (count of independently placeable group
  abilities) to `targets_completable` and the relation lookahead; the
  search prechecks each clause's candidate count and enumerates target
  sets (order kept only under `AttachedToEarlier`), so 8 creatures + an
  impossible ability clause rejects at once. `InspectedGroup.revealed_top`
  pins the seen top in `evidence_order` and `rebind_commitments`;
  `update_revealed_top` needed no change once the top stays. Debug:
  rules_tests 309/309, tla 497/497, engine lib filter 197/197, fdn/blb/
  observability/cost filter 126/126. Not run: Python checks (no rebuild;
  no Python reader of the changed fields), Academy fixtures.

- Pass 17 (4fdff15da, release check): one extension rebuild; pinned pilot
  zero drift, public API clean, choice-navigation Academy digests refreshed,
  test_choice_navigation 8/8.

## Concept review 8 (`scratch/concept-review.html`, reviewed a9d0d9a46..4fdff15da)

Keeps: completed-instruction detection, source + ability/grant identity,
`FrameCompletion::Ability` rearm, whole forage/counter components, revealed
top in sampled worlds, kind-7 continuation, `is_copy`. Questions 1–2
unanswered; headless, recommended "yes" taken for both (questions.md #16).
Reproductions are in the review; each becomes a test with its control.

1. **Spell has its stack appearance from announcement (CR 601.2a).** Today
   the spell stays in hand/graveyard until `commit_spell_payment` calls
   `push_spell_to_stack` (`flow/play.rs:1765`), so the new
   `add_produced_mana` check (`flow/mana.rs:5778`) counts the Elves in hand.
   Repro: start from `cr_603_8_mana_produced_for_a_payment_is_seen_before_it_is_spent`,
   Elves in hand before the watcher, conjunct "hand empty": expect 21
   (observed 20); with "hand size one" expect 20 (observed 21). Move the
   spell to the stack at proposal, record its origin zone for costs/history,
   complete targets and receipt on that appearance, emit `SpellCast` at
   completion (already separate). Retire exclusions that compensate for
   the old zone (`payment.rs::graveyard_payers` etc.). Tests: hand cast,
   graveyard cast (Greatwurm), fork/restore and stale-Command rejection at
   a payment choice. Keep illegal-action reversal at the rules boundary;
   no new cancellation action.
2. **Payer chooses the order of components with different consequences
   (CR 601.2g–h).** `payment.rs::cost_components` puts counter removal
   before mana and `action.rs::payment_action_space` reads `owed[0]`.
   Repro: `quilled_greatwurm_removes_its_six_counters_at_once`, manual
   payment, 4GG floating, six counters on the watching Ogre: counters-first
   → 21, mana-first must be offered and → 20. Offer every outstanding
   component's start; keep the active component and its picks on restore;
   each component stays indivisible; forced payments stay automatic.
3. **Placement pruning counts the whole group, not today's stack
   (CR 603.3b–d).** `flush_triggers` (`flow/triggers.rs:624`) counts only
   immediately placeable abilities, so C (two distinct ability targets)
   is removed although A, then B→A, then C→{A,B} is legal. Repro: Sol Ring
   with three once-each-turn empty-hand abilities, play the last Forest.
   Direction: bound with every occurrence in the group as putatively
   placeable; check real legality at each chosen placement; keep the
   two-mutually-targeting draw settling.
4. **Attachment clauses test a completable host set.** `relations_admit`
   checks `AttachedToEarlier` after the first tentative host and
   `complete_targets` (`flow/triggers.rs:917`) compares accepted first picks
   with the remaining minimum. Repro: opponent Ogre + Hill Giant, Boomerang
   on Ogre; clause "two distinct creatures" then "Equipment attached to a
   creature chosen" → ability removed, though {Ogre, Giant, Boomerang} is
   legal. Count all eligible hosts as the necessary bound; test the
   attachment against the completed host set; offers use the same test.
   Keep Fiery Annihilation's optional clause and the 8-creature fast
   rejection.

Convergence note: placement pruning has drawn a finding in reviews 5–8.
Findings 3–4 take the permissive direction (prune only what no completion
of the group can place, accept a harmless order prompt) instead of a more
exact search. Marked for ship-review; the alternative, an exact
reachability search, was passed over as unbounded and the source of the
repeated misses.

## Next

- Pass 18a (901fb8302): findings 3–4. `possibly_placeable` keeps the least
  set of group abilities each completable with the other members placed
  first, so A, B→A, C→{A,B} keeps all three in the order choice and the
  mutual-target pair is still removed without one. `relations_admit` tests
  a later `AttachedToEarlier` clause against every eligible host while the
  host clause is below its minimum (past the minimum the clause may stop,
  so spells and activations without a completion search cannot dead-end).
  Tests `cr_603_3b_an_ability_placeable_after_another_supplies_a_third`,
  `cr_603_3d_an_attachment_clause_reads_the_completed_host_pair` (fail on
  the old code; controls are the existing two-ability and no-Equipment
  cases). Debug: placement filter 16/16, Fiery Annihilation passes.
- **Pass 18b (built, blocked on a counterexample):** the spell moves to
  the stack at the start of `begin_cast`'s announcement (`push_spell_to_stack`
  with no targets), every pending announcement choice holds the stack
  appearance, `commit_spell_payment` fills targets/X/kicker/mode/receipt on
  the existing entry and emits `SpellCast`; `name_last_cast` deleted; the
  selected `PlayGrant` rides as `CastPermissions.announcing` naming the
  spell until commit; `CastChoices::spell(game, object)` reads the shown
  face for a stack object; `casting_mana_cost` and the exile alternative
  read `casting_zone`; the decision-context label of a stacked inset spell
  reads its shown face. Tests: `cr_601_2a_mana_for_a_spell_is_made_after_the_card_left_the_hand`
  (21 with hand 0, control 20 with hand 1), `cr_601_2a_a_hand_spell_is_on_the_stack_while_it_is_announced`
  (stack at target choice, stale priority Command rejected without
  mutation, fork independent), Greatwurm asserts stack during its counter
  payment; tla Azula/Wan Shi Tong expectations updated. Debug: rules_tests
  315 (2 ignored) pass, fdn 206/206, tla 497/497 (+1 ignored repro), engine
  lib 603/604. **Counterexample (questions.md #18):** priority offers
  still price a cast with the card in its origin zone, so Gran-Gran + Iroh
  with exactly three Lessons offers a {0} flashback that costs {1} after the
  move; `vector_env::uniform_roots_cover_all_pairs_and_seats_with_exact_setups`
  crashes on an empty `PayOrNot`; repro `tla::gran_gran_does_not_count_the_lesson_being_cast`
  (ignored). Offer-time feasibility must see the card on the stack (or the
  move must be undone); options a–d in questions.md #18 need a decision
  before this pass can land. Not run: other card roots (a_c, d_g, fin, fra,
  h_l, hob, m, n_r, s_z, sos, tdm, tle, observability), Python checks,
  pinned pilot, Academy digests (observations at announcement choices now
  show the spell on the stack).
- **Pass 19:** finding 2 — payer-chosen component order over one
  outstanding-components record, restore of the active component; then the
  release check (extension rebuild, pinned pilot, public API, Academy
  digests).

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
