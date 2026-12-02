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

- Passes 5–17 (`1bc77d61f`..`4fdff15da`): shared `source_triggers` matching
  with source + printed ability/grant identity and `is_copy` copies; picks
  wait on their frame and commit in one batch (search, look-and-select,
  discard, revealed splits, counters, distribute, forage, Greatwurm);
  `as_one_action`; prefiltered state checks (16 Tomes 1.5–2.2× Ogre, [report](report.md));
  copiable LKI released with the last trigger naming a spell; kind-7
  pending-trigger continuation; `Targets` selectors replace `ForEachTarget`;
  whole tap costs; `targets_completable` shared by placement, offers and
  forced removal; `InspectedGroup`/`evidence_order` for sampled worlds;
  `state-triggers` conformance receipts. Findings kept: state-trigger
  fixtures must change state through a real action
  (`scenario_refresh_priority` never places); a watcher still true after it
  resolves retriggers forever, so fixtures falsify it; watchers are injected
  after setup moves.
- Pass 18a (`901fb8302`): review 8 findings 3–4. `possibly_placeable` keeps
  A, B→A, C→{A,B}; `relations_admit` tests a later `AttachedToEarlier`
  clause against every eligible host while the host clause is below its
  minimum. Placement filter 16/16.
- Pass 18b (`f9c204de5`, committed with known failures): the spell moves to
  the stack at the start of `begin_cast`; announcement choices hold the stack
  appearance; `commit_spell_payment` fills targets/X/kicker/mode/receipt and
  emits `SpellCast`; `name_last_cast` deleted; `CastPermissions.announcing`.
  Elves watcher 21 (hand 0) / 20 (hand 1) passes. Still broken: offer-time
  pricing (Gran-Gran, ignored repro `tla::gran_gran_does_not_count_the_lesson_being_cast`;
  `vector_env::uniform_roots_cover_all_pairs_and_seats_with_exact_setups`
  panics on empty `PayOrNot`) and the card-test failures listed under pass 19.

## Concept review 9 (`scratch/concept-review.html`, reviewed a9d0d9a46..f9c204de5)

Keeps: completed-instruction detection, waiting identity and rearm, kind-7
continuation, placement chain/mutual pair/two-host Equipment trigger,
whole forage/counter components, Elves watcher pair. Questions 1–2
unanswered; recommended "yes" taken headless (questions.md #19). Each
finding becomes a test with its control.

1. **Admit only casts that can finish on the proposed board (CR 601.2a,
   601.2e–i).** Reference: a read-only game-local proposal on a
   copy-on-write fork (card moved, chosen face on the stack, permission
   checked in the origin zone) for priority offers
   (`action.rs::castable_mana_value`), resolution-cast candidates
   (`decision.rs`), `mana/preview.rs::payment_preview`. Parent revision,
   evidence, pending triggers and library knowledge byte-stable. Gran-Gran
   3 Lessons → no offer, 4 → cast for {0}; Command and positional paths
   both complete; stale submission keeps the pre-cast position. Then
   retire old-zone exclusions (`graveyard_payers`, `discard_candidates`,
   exile-from-hand) and take `CastPermissions.announcing` out of the live
   grant iterator. A cheaper query only where it agrees with the reference
   (measure later). Options b–d of questions.md #18 passed over: b leaves
   targets/other zone counts/acquired permissions disagreeing; c publishes
   unusable Commands; d is the narrower fix review 8 rejected.
2. **Announced choices live on the stack object when made (CR 601.2b–c).**
   Burst Lightning kicked: `stack.kicked` true at target choice (today false
   until payment); Feed the Cycle targeting Cackling Prowler: spell shows the
   target and ward is pending at the Food payment choice (Gray Ogre control:
   no ward). Commit X/mode/kicker/targets/division to the stack entry in
   `play.rs::finish_casting`; emit `emit_permanents_targeted` at the
   completed target declaration; `observation.rs::stack_object_data` reads
   it. `SpellCast` and the finalized receipt stay at CR 601.2i.
3. **Academy draws the announced spell once.** `view.ts::stackItems`
   prepends a synthetic announcement row unconditionally (live revision 96:
   rows −7, 134, 133). Mark the matching native entry by identity (two
   same-named spells included); synthetic row only for historical frames
   without it; align the `DecisionContextView.announcing` comment; live-frame
   test beside the recorded-frame ones.
4. **Payer chooses component order (CR 601.2g–h)** (review 8 finding 2):
   Greatwurm with six counters on the watching Ogre and {4}{G}{G}
   floating: counters-first 21, mana-first offered and 20.
   `payment.rs::cost_components` / `action.rs::payment_action_space`
   (`owed[0]`). One outstanding-components set, active component and picks
   survive restore; components indivisible; forced payments automatic.
5. **Callers that read stack arrival as completion.**
   `tests/support/play.rs::pay_rest`, `observability.rs::tap_for_mana_spent`,
   `roe::nested_mana_every_offer_completes_replays_and_rolls_back` must
   drive published payment decisions to `SpellCast`/next priority; hand
   counts from a named pre- or post-proposal position. Failing now (debug):
   afr dispute, vis prosperity (hand counts); blb feed_the_cycle ×2, blb
   three_tree_mascot, dgm cr_401_5, ecl appeal_to_eirdu convoke, fra codie,
   rav guardian convoker, woe archons_glory (`pay_rest`); dgm mazes_end, fra
   chandra emblem, fra empower (pass without priority); clb carnelian_orb,
   ody heartbeat, ori goggles, rav guardian airship, roe nested_mana, tle
   uncle's musings, observability spend_riders (stack/payer/receipt).
6. **Pilot and fixtures.** Pinned pilot decision 16 differs by 3.7e-5
   (same rank); Academy CHOOSE_TARGET, LEARN, DECLARE_BLOCKER, PAY_OR_NOT
   prefixes and learn/precision/precision-mana/convoke demos change digest.
   After 1–3, find the first differing observation at decision 16; record it
   with `scripts/pinned_pilot.py record --reason` only if it is the
   rules-correct spell; refresh fixtures after checking labels and stack rows.

**Scoped out for convergence (marked for ship-review):** review 9's
nonmana-activation stack appearance at announcement (CR 602.2a; Fanatical
Firebrand absent from the stack at `ChooseTarget`) and activation admission
over complete target sets (Doubling Season + `AttachedToEarlier` host pair)
are pre-existing in the activation path, not introduced here. Alternative
was folding both into this Task; passed over because placement/announcement
findings have recurred in reviews 5–9 and the Task's CR 603.8 outcome is
done. They are listed under Deferred findings.

## Next

- Pass 19 (`2758c2c8c`..`b097c25a2`): `Game::propose_cast` (fork, card on
  the stack, grant as `announcing`) prices priority offers, resolution-cast
  candidates and the CastSpell payment preview; old-zone exclusions and the
  autotapper's paying-copy skip retired; `announcing` read only by
  `grant_by_key`; `pay_rest`/`tap_for_mana_spent`/nested-mana finish at
  `SpellCast` (`spell_cast_count`). Gran-Gran 3/4 un-ignored (parent witness
  unchanged, positional + Command), vector_env roots passes, card roots
  1655/1655, engine lib + rules green except the frozen conformance digests.
  **Findings:** (1) the exact proposal costs ~1.6× `bench_steps` (interleaved
  release pairs on this Machine: before 2.32–2.68 s, after 3.84–5.13 s,
  4 pairs; CI gate is 10%). `sample`: `propose_cast` ≈26% of step samples;
  ~60% of it is the move's trigger detection (`drain_pending_events` →
  `trigger_index` → `layer_board`), and the fork re-evaluates the whole layer
  board after a hand/graveyard→stack move. (2) all 14
  `semantic_conformance_tests::frozen_*` digests already differed at
  `6020296e2` (pass 18b); rerecord with the release check.
- **Pass 19b — proposal cost (stopped for replan).** Built: the move's
  entry-face write (`zones.rs` `show_inset`/`show_back_face`) went through
  `DerefMut` and advanced every revision, so each proposal rebuilt the
  whole layer board; `TrackedState::entered_object_mut` advances nothing
  off the battlefield (minting already advanced what that zone feeds;
  characteristics are cached per `PermanentId`), and `announcing_mut`
  writes the cast terms no cache reads. A `#[track_caller]` probe on
  `DerefMut` confirmed that write was the only one in the proposal's move.
  Measured (release `bench_steps`, 4 interleaved pairs, load avg 13–22):
  `6020296e2` 2.40–3.01 s, now 3.49–3.83 s (~1.45×; pass 19 was ~1.6×).
  `sample` after the fix: `castable_mana_value` 31% of samples inclusive,
  `propose_cast` 21% (Game clone 11%: objects, permanents, LKI B-trees,
  event log; move 9%: event emission 2%, trigger detection ~4.5%,
  `forget_zone_departure` 1.5%); the rest is pricing on the fork and
  dropping it. **Finding: no candidate gets within 10%.** Skipping
  trigger detection (a) saves ~4.5%; a lighter clone (c) has no cheap
  fields to drop — the cost is the object, permanent, LKI and event
  storage every fork copies. Options for replan: (1) copy-on-write shared
  storage for objects/permanents/LKI/event log (own pass or Task; also
  speeds search forks); (2) a sound fast path pricing on the parent when
  nothing in the cast's pricing reads the origin zone or stack
  (per-definition cost features × board zone reads), debug-asserted equal
  to the proposal on every call; (3) accept the cost and record the Engine
  Budget baseline with `--reason` as a rules-correctness change.
- **Pass 20 — public announcement (findings 2, 3).** Stack entry owns
  committed choices; target event and ward at declaration; Academy single
  row by identity. Tests: Burst Lightning kicked/declined, Prowler/Ogre ward
  pair, fork at payment carries fields and pending ward, Academy live frame.
- **Pass 21 — payment order and release check (findings 4, 6).** Component
  order offers with restore; then extension rebuild, pinned pilot cause,
  public API, Academy fixtures/digests.

## Deferred findings

- Nonmana activated abilities on the stack from announcement (CR 602.2a–b,
  605.3b, 608.2n): `play.rs::prepare_activated_ability`, `payment.rs`,
  `FrameCompletion::Activated`; Fanatical Firebrand/Thrashing Brontodon
  repro in review 9. Separate Task.
- Activation admission over complete target sets: share
  `targets_completable` with `play.rs::activation_targets_available`
  (Doubling Season zero-cost ability, Ogre + Hill Giant + Boomerang repro
  in review 9); check every offered next choice, "done" included, has a
  completion. Separate Task.
- Paired base/branch state-check and cast-proposal measurement on the same
  deal: 0/1/16 watchers, populated graveyards, a fixed mana activation,
  several castable candidates, a fork at payment and growing placement
  chains; paired samples with dispersion and checked outcomes (reviews 3, 5,
  9; CI Engine Budget gates >10%). The recorded 2.2× compares different
  boards; a positive prefilter can evaluate the predicate twice. Keep
  hypothetical state and caches local to the position.

## Checks left to CI

Clippy, full Rust debug suite, Engine Budget, Python pilot and Academy
fixture suites, Academy vitest (`stackProvenance` activated-copy case; no
node_modules here), paired base/branch state-check measurement.
