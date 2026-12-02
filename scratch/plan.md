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

- Pass 23a (`1866b3e7c`): R5. `PayCost` in an unstarted counter,
  discard or exile-from-hand step spends the mana first
  (`Payment::pay_mana_first`/`mana_spent`, questions.md #26). Tests:
  `fdn::quilled_greatwurm_removes_its_six_counters_at_once` (counters
  first 21, mana first 20), `cast_discarding_a_chosen_card` both orders.
  Card roots all pass debug; engine payment filters pass.

- Pass 23b (`cdd9c7fc6`): R9. Compared with `2214d91e6` (last revision
  where every saved consumer matched): pilot, Academy fixtures, 14 kernel
  cases and the authored match diverge only through the CR 601.2a stack
  move (details in the commit). Rerecorded pilot, fixtures,
  `evidence-stack-announcement.json` and the `stack-announcement`
  authority/parity receipts; public API unchanged.

## Concept review 10 (`scratch/concept-review.html`, reviewed a9d0d9a46..32eef0046)

Keeps: CR 603.8 detection, waiting identity/rearm, kind-7 continuation,
placement, `InspectedGroup`, Gran-Gran proposal, Carnelian Orb receipts.
Questions 1–2 unanswered; recommended directions taken headless
(questions.md #22). Review 9 findings 2–6 restate below as R3–R6.

- **R1 Grouped targets bind on the proposal (CR 601.2a–c).** Maro + Giant
  Killer's Chop Down vs Craw Wurm, three Forests in hand: grouped offer lists
  Maro; with `skip_trivial` on the Command destroys Craw Wurm; with it off
  submission errors and repeats. Petty Revenge (power ≤3) at four cards: the
  grouped offer omits Maro, native offers it. `agent/decision_surface.rs`
  `compound_targets_for_action`, `compound_commands`, the cast arm of
  `apply_legacy_command_inner`; audit `priority_precondition_targets`.
  Enumerate from the proposal; a forced advance must commit the encoded
  target, otherwise fall back to sequential prompts. Tests: both thresholds,
  both `skip_trivial` settings, journal replay keeps the selected target.
- **R2 A legal, payable X on the proposal.** Iroh + Teval (delve) + {R}{R},
  only Rolling Thunder in graveyard, opponent's Void Winnower: offered today,
  then both positional and Command paths fail "empty non-terminal action
  space: Modal" leaving a stack spell (a crash this branch introduced).
  Controls: + Gray Ogre in graveyard → only X=1, completes; no Winnower →
  X=0 only. `check_cast_prohibitions` runs `legal_x_values` before
  `propose_cast`, then `announced_mana_value` checks the default cast: prove
  one permitted announcement with its actual cost on the proposal and drive
  the same choices in `begin_cast` and resolution-cast offers. Keep
  origin-zone permission/timing at selection (reverses questions.md #20).
  Failing case asserts offer absence; rejected submission checks the whole
  pre-cast witness.
- **R3 Announced choices on the stack object (review 9 #2).** Burst
  Lightning kicked reads `kicked=true` at target choice; Feed the Cycle →
  Cackling Prowler shows the target and a waiting ward at the Food prompt
  (Gray Ogre control: none); fork there carries both. `play.rs::finish_casting`,
  `commit_spell_payment`, `observation.rs::stack_object_data`;
  `SpellCast` and receipt stay at CR 601.2i.
- **R4 Academy draws the announced spell once (review 9 #3).** Live
  PAY_OR_NOT revision 96 renders −7, 134, 133. Mark the native entry by
  identity in `academy/ui/src/lib/board/view.ts::stackItems` (two same-named
  spells); synthetic row only for historical frames; update
  `DecisionContextView.announcing`.
- **R5 Payer chooses component order (CR 601.2g–h, review 9 #4).** Quilled
  Greatwurm, six counters on the watching Ogre, {4}{G}{G}: counters-first 21,
  mana-first 20; also six untapped Forests and empty pool. `Payment` holds
  locked total, components owed, current selections; mana-ability window
  before components; restore mid-selection. `payment.rs::cost_components`,
  `action.rs::payment_action_space`.
- **R6 Proposal within the engine budget, one legality reference.** First
  drop the redundant clone in `mana/preview.rs::payment_preview`
  (`position.to_mut()` clones the parent before overwriting with the owned
  proposal). Then a parent-board shortcut only for a class whose
  permission, legal X, target sets, discounts and payment witnesses are
  invariant under the move; unknown → proposal; debug-assert equal to the
  proposal (grouped candidates and receipts included). Maro rules out
  "ordinary hand cast"; Teval rules out "only the printed costs". If the
  class is too small, shared immutable storage is the fallback (its own
  Task). Do not widen the budget now. Paired base/branch measurement on the
  same deals (0/1/16 watchers, graveyard size, candidate count, placement
  chain, mana activation, fork at payment) with dispersion.
- **R7 Isolation test around a real proposal.** In
  `tla::gran_gran_does_not_count_the_lesson_being_cast` the offers are
  computed before the first witness; wrap an actual proposal/preview with
  both viewers' library facts, pending triggers, revision and action
  fingerprint. Keep one stale revision and one rejected Command.
- **R8 Cleanup.** `Help.delve`'s spell id copy is obsolete;
  `mana/help.rs::cost_after_delve` allocates a graveyard copy to take a
  length. Keep serialized payment/digest identities.
- **R9 Saved consumers (review 9 #6).** Pinned pilot decision 16 differs by
  3.7e-5 (rank 3 both); live stack holds Badgermole Cub (card 26) — compare
  old and new inputs first. Academy prefixes CHOOSE_TARGET, LEARN,
  DECLARE_BLOCKER, PAY_OR_NOT fail digests; learn demo fails before Command
  10, precision/precision-mana/convoke before Command 3. Compare first
  meaningful divergence before rerecording conformance, fixtures or pilot.

**Scoped out (marked for ship-review):** nonmana activation stack appearance
at announcement and activation admission over complete target sets
(pre-existing; under Deferred findings).

## Next

All planned passes are built. Ready for review.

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
