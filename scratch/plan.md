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
- Pass 18a (`901fb8302`): placement lookahead (A, B→A, C→{A,B}) and
  `relations_admit` over every eligible host. Placement filter 16/16.
- Pass 18b (`f9c204de5`): the spell moves to the stack at the start of
  `begin_cast` (CR 601.2a); `commit_spell_payment` fills
  targets/X/kicker/mode/receipt and emits `SpellCast`;
  `CastPermissions.announcing`. Elves watcher 21 (hand 0) / 20 (hand 1).
- Pass 19 (`2758c2c8c`..`b097c25a2`): `Game::propose_cast` (fork, card on
  the stack) prices priority offers, resolution-cast candidates and the
  CastSpell payment preview; old-zone exclusions retired; test payments
  finish at `SpellCast`. Gran-Gran 3/4 Lessons un-ignored, vector_env roots
  pass, card roots 1655/1655. All 14 `semantic_conformance_tests::frozen_*`
  digests differ since `6020296e2`; rerecord only after the first-divergence
  comparison in the release pass.
- Pass 19b (`66a559dbd`): the entry-face write no longer advances every
  revision, so a proposal keeps the layer board. Release `bench_steps`, 4
  interleaved pairs, loaded Machine: `6020296e2` 2.40–3.01 s, now
  3.49–3.83 s (~1.45×; CI gate 10%). `sample`: `propose_cast` 21% of steps
  (clone 11%, move 9%); no field of the clone is cheap to drop.
- Pass 20 (`8f42220d3`): `castable_mana_value` prices a hand cast in
  place when `prices_in_place` holds (board reads no hand, no hand-reading
  cost reductions, discard or exile-from-hand cost), debug-asserted equal
  to `propose_cast`; layer reads now count hand-size conditions; preview
  installs the owned proposal; delve counts without copying (R8 `Help.delve`
  id kept as serialized identity, questions.md #23). Release `bench_steps`,
  5 interleaved pairs vs `/tmp/mtg611-bench-base` (`6020296e2`): base
  2.33–2.54 s (first run 4.73 s cold), branch 2.28–2.35 s — within budget.
  Debug `bench_steps` (all 512 games, assertion live) passes, digest
  573919418363629315 in both builds. Card roots 1655/1655 debug; managym
  roots fail only the 14 known frozen digests.
- Pass 21 (`bed818429`): R1, R2, R7. `check_proposed_cast` proves
  prohibitions and legal X on the proposal in `castable_mana_value` (any
  prohibition skips the in-place shortcut) and in `begin_cast` (refusal
  before the move); grouped/structured cast targets come from
  `proposed_cast_targets`; lowering rejects an unasked commit unless the
  set had one target. Tests: `tdm::teval_delve_proves_a_permitted_x_with_the_spell_on_the_stack`,
  `rules::structured_offers::compound_cast_targets_are_read_with_the_card_on_the_stack`
  (both thresholds, both `skip_trivial`, Command replay), Gran-Gran witness
  around a recompute + preview. Card roots 1656/1656 debug. Cost: one clone
  per cast under a prohibition and per targeted grouped offer (Academy
  surfaces); not timed.

- Pass 22 (`82c2ce09a`): R3, R4. The stack spell shows X (at kicker
  choice), kicker (at mode), mode and targets/divisions/shares as each is
  announced; targeting events are emitted and matched when targets are
  declared, so ward waits through payment; `commit_spell_payment` writes
  only the receipt. Academy marks the native announced entry by
  `object_id`, synthetic row only for older frames and activations; the
  `announcing` doc and five protocol schemas updated. Tests:
  `zen::burst_lightning_shows_its_kicker_while_its_target_is_chosen`,
  `blb::feed_the_cycle_names_its_target_and_ward_waits_while_it_forages`
  (Gray Ogre control, fork at Food), vitest identity case. Card roots
  1658/1658 debug; engine filters 345/345; vitest view 331/331.

- Pass 23a (`1866b3e7c`): R5 (PayCost reorder; replaced by pass 24).
- Pass 23b (`cdd9c7fc6`): R9, saved consumers rerecorded against `2214d91e6`.
- Pass 24 (`11760108d`): S1, S2, S3, S5. `Payment` = before-window choices
  (taps, PayCost/Decline "or pay"), one mana-ability window (closing
  produces and sets `locked`), then components chosen after it with the
  mana spent as its own step; `window_holds` keeps sacrifice/forage/counter
  witnesses through the window and prices the Greatwurm cast; sacrifices
  happen at selection (`FrameCompletion::SacrificePayment`); state triggers
  checked at spend completion; spend-first `PayCost` only when
  `has_state_triggers`; preview follows the order. Tests:
  `fdn::quilled_greatwurm_pays_its_mana_or_its_counters_first` (21/20,
  exact preview), `fdn::quilled_greatwurm_keeps_the_creature_whose_counters_it_needs`
  (no Forest: not offered; Forest: Treasure filtered),
  `blb::feed_the_cycle_sacrifices_its_food_when_chosen` (21/20); eight
  card tests and one engine test moved to the window-first order. Card roots
  1660/1660 debug; engine + rules 1110/1110 (frozen excluded). Release
  `bench_steps` 4 interleaved pairs vs `6020296e2`: base 2.22–2.30 s,
  branch 2.17–2.18 s (first 2.63 s cold), digest 573919418363629315 unchanged.
  Choices in questions.md #28. Not written: Command-path, restore-at-source
  and Forest replay checks for S1. Findings for pass 25: the continuation
  `sacrifice` relation and decision-context "reserved sacrifice" are never
  set now (policy input/Academy fixtures move); payment instruction texts
  changed.

## Concept review 11 (`scratch/concept-review.html`, reviewed `66a6b50f6`)

Keeps: 603.8 detection/rearm, `as_one_action`, waiting identity, placement,
`InspectedGroup`, `propose_cast`/`check_proposed_cast`/`proposed_cast_targets`
(Gran-Gran, Teval+Winnower, both Maro thresholds), Carnelian Orb receipts,
one announced stack row. Review 10 R1–R9 are settled (passes 21–23b).
Questions 1–2 taken headless as recommended (questions.md #27).

- **S1 Whole-payment feasibility (CR 601.2f–h).** Mechanist-animated
  Treasure holding six counters, {4}{G} floating, Greatwurm from graveyard:
  "Pay {4}{G}{G} first" → sacrifice Treasure → green fails "empty
  non-terminal action space: LookAndSelect", spell stranded on the stack
  (crash from pass 23a). Counters-first then offers the Treasure's mana
  ability after the window should have closed. + untapped Forest: cast must
  be offered, Forest route kept, Treasure activation filtered. Replace
  pass 23a's `PayCost`-reorder (questions.md #26) with one native
  mana-ability window followed by a choice among payable components; carry
  outstanding components into the feasibility query for the cast and each
  offered mana action (generalize Bargain's reserved-permanent check).
  `play.rs::can_pay_priced_cast`, `payment.rs::offers_mana_first`,
  `mana.rs::compute_announced_mana_actions`, `action.rs::payment_action_space`.
  Convoke/waterbend taps stay cost contributions. Tests: both boards,
  Command + positional, restore at source choice, replay Forest line, sole
  choice still advances under `skip_trivial`.
- **S2 State check at mana-payment completion.** Ogre with six +1/+1
  counters, watcher "≥6 counters and no unspent mana → gain 1", {4}{G}{G},
  Greatwurm mana-first: expect 21 (counters-first 20); today waiting 0 at the
  first counter prompt, 20 life, also after restore. Capture in
  `mana.rs::advance_mana_spend` before `complete_announced_payment`
  advances. Existing Greatwurm test watches the opposite condition — replace.
- **S3 Apply a selected sacrifice when chosen.** Feed the Cycle → Gray Ogre,
  exactly {1}{B}, one Food, Hill Giant watching "no Food and unspent mana →
  gain 1": sacrifice-first 21, spend-first 20; today 20 with no waiting
  trigger. `payment.rs::pay_with_object` defers to `announced_cost_batch`;
  move the appearance once at selection and record the contribution. Forage
  exile of three stays one batch. Separate "pay extra instead of foraging"
  from "spend mana now" in `payment_action_space`; derive next component from
  locked total + owed (drops the empty-mana completion marker).
- **S4 Targets on the stack before division (CR 601.2c–d, 702.21a).**
  Rolling Thunder X=5 → Cackling Prowler + Gray Ogre: at the first division
  both public stack rows show 0 targets and ward waits 0.
  `play.rs::finish_spell_clause` divides before `finish_casting` publishes.
  Stack spell owns completed targets; division reads it; retire the
  duplicate in `AnnouncedSpell`. Test: fork at division, both views, one
  waiting ward, same shares on replay. Keep serialized meanings.
- **S5 Preview the selected component order.** `mana/preview.rs::payment_preview`
  inspects only `owed[0]`; for "Pay {4}{G}{G} first" it returns NeedsChoice.
  Apply the offer's order on the preview position and reuse
  production/spend logic. Follows S1's representation.
- **S6 Python checks that assumed hidden declared targets.**
  `manabot/verify/text_observation.py::run_demo`,
  `tests/verify/test_continuation_input.py::test_native_continuations_separate_policy_inputs_and_model_outputs`
  and `::test_native_fixture_mana_outputs_and_other_viewer_safety` fail since
  pass 22 (Deadly Precision branches now differ publicly in
  `stack_objects[0].targets`). Use those Ogres to prove both viewers see
  the target; use an inspected library group for the private-continuation
  proof; keep historical captures; update the demo summary.

**Scoped out (marked for ship-review):** nonmana activation stack appearance
at announcement and activation admission over complete target sets
(pre-existing; under Deferred findings).

## Next

- **Pass 25 (announcement + consumers):** S4, S6; retire or keep the
  now-unset continuation `sacrifice` relation (questions.md #28); rerecord
  any saved consumer moved by S1–S4 after a first-divergence check (as
  pass 23b).
- Then release check.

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
- Paired base/branch state-check measurement on the same
  deal: 0/1/16 watchers, populated graveyards, a fixed mana activation,
  several castable candidates, a fork at payment and growing placement
  chains; paired samples with dispersion and checked outcomes (reviews 3, 5,
  9; CI Engine Budget gates >10%). The recorded 2.2× compares different
  boards; a positive prefilter can evaluate the predicate twice. Keep
  hypothetical state and caches local to the position.

## Checks left to CI

Clippy, full Rust debug suite (frozen kernel cases checked here in release
only), Engine Budget, Academy e2e (`learn.spec.ts`), Academy vitest (`stackProvenance` activated-copy case; no
node_modules here), paired base/branch state-check measurement.
