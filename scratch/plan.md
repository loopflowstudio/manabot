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
- Pass 24 (`11760108d`): S1, S2, S3, S5 — one mana-ability window, "or pay"
  before it, sacrifices when chosen, state check at spend, preview in order
  (questions.md #28). Not written: S1 Command-path, restore-at-source and
  Forest replay tests.
- Pass 25 (`7d9031ab6`, `9cf24a703`): S4 — `announce_spell_targets`
  publishes targets and emits targeting once all clauses are chosen, then
  `divide_spell_clauses` divides (CR 601.2c–d);
  `tmp::rolling_thunder_names_its_targets_before_dividing_its_damage`. S6 —
  `target_branches` (public Deadly Precision targets, both viewers) and
  `inspection_branches` (Accumulate Wisdom's kept card: opponent's view
  equal, actor's relations differ); text tests follow pass 24's order.
  #28f kept: frames deny unknown fields and old captures encode the
  relation (questions.md #29). Rerecorded: kernel `evidence-payment-window.json`
  (3 of 14 cases moved, first divergence each the pass-24 payment order),
  choice-navigation fixture (payment instruction text). Pilot and
  authored-match receipts unchanged. Card roots 1661/1661 debug; engine
  1122/1125 before rerecord (only the 3 frozen), kernel 20/20 after.

- Pass 26 (`dded2f5d0`, this commit): T5 — `RETURN_POINTS` is the one
  list the retained `return` writer accepts and the vocabulary registers
  (`dst::finality_colossus_sacrificed_to_dispute_pauses_payment_at_a_readable_choice`:
  both viewers, v11 rows, restore). T4 — `announce_activation` puts the
  ability on the stack at announcement (`stack_announced_ability`, refused
  announcements take it back), `announced_ability` finds it on top, the
  source's {T} is paid when payment begins, `FrameCompletion::Activated`
  names it by id, `announced_cost_batch` takes only the source's own costs;
  Academy marks the native top entry (questions.md #31). Tests: Rites and
  Amulet self-sacrifice, vitest native-row case. Card roots 1664/1664
  debug, engine lib 604/604; 11 of 14 kernel `frozen_*` cases moved
  (activation stack timing + early tap), left for pass 27's rerecord. T7
  not started.

- Pass 26b (`95327bff3`, T7): `AnnouncedSpell` is the spell, its cast choices and mode;
  declared targets, clauses and finished shares are read from the stack
  spell (`Game::announced_spell`), division progress is
  `DivideAmongTargets.target_shares`, `share_range` replaces
  `AnnouncedSpell::shares`. Projection keys unchanged; mid-division and
  mid-payment pending-choice digests move (questions.md #32). Verified
  (`95327bff3`, debug): engine lib 604/604, card roots 1664/1664, managym
  roots 480/494 — the 14 failures are all `semantic_conformance_tests::frozen_*`
  (11 after pass 26, 14 now), left for pass 27's first-divergence rerecord.

- Pass 27a (`f622a7f79`, `1545badbb`): T1, T6. `WindowWitness`
  (`flow/mana/window.rs`) replaces `window_holds`/`counter_holds`; window
  offers are the union over payable witnesses, mana-ability legality
  accepts any, priority's Greatwurm route asks the same question; counter
  holds reach `ManaCounterCost` (Ramos). `Payment::pay_instead` shared by
  payment and preview. Tests: `afr::either_treasure_can_make_the_mana_while_the_other_is_kept`,
  `fdn::quilled_greatwurm_keeps_the_counters_ramos_would_spend_for_mana`
  (6 refused, 11 casts), `blb::feed_the_cycle_previews_paying_black_instead_of_foraging`
  (questions.md #33). T2, T3 not started.

- Pass 27b (in progress, T2): window mana waits in the pool until spent;
  `commit_produced_mana` retired; `advance_after_production` closes only
  when the whole plain pool pays exactly (questions.md #34). Debug: engine
  lib, cards and rules pass; 9 `managym/tests/source_taps.rs` tests still
  assert the early commit (owed ticking down, `committed` lists, surplus
  Sol Ring closing) and need rewriting to pool semantics. T3 not started.

## Concept review 12 (`scratch/concept-review.html`, reviewed `c982a806c`)

Keeps: 603.8 detection/rearm, `as_one_action`, waiting identity,
placement, `InspectedGroup`, `propose_cast`, public targets before division
(Rolling Thunder), Forest restore + Command replay, pooled-unit spending and
Carnelian Orb receipts. Review 11 S1–S6 built (passes 24–25), but S1's
reservation shape (`window_holds`/`counter_holds`, questions.md #28c) is
refuted by T1. Questions 1–3 taken headless as recommended (questions.md #30);
Q3 pulls nonmana activation stack identity into this Task (it was deferred)
because pass 24's immediate sacrifice breaks a legal action.

- **T1 Complete-cost feasibility for every offer (CR 601.2f–h).** Ramos,
  Dragon Engine with six counters, empty pool, Greatwurm from graveyard:
  cast + Ramos activation offered, sole counter pick fails "empty
  non-terminal action space: LookAndSelect", spell stranded (crash). With
  eleven counters it must still succeed. Deadly Dispute, {B}, two Treasures
  (one with a +1/+1 counter): only the unmarked Treasure's mana ability is
  offered; both must be. Replace `payment.rs::window_holds`/`counter_holds`
  with one feasibility query over the payment model's counter costs,
  sacrifice costs and remaining objects, shared by
  `play.rs::can_pay_priced_cast` and `mana.rs::compute_announced_mana_actions`;
  admit each candidate mana action by the residual board. Controls: eleven
  counters, Forest route; refusal leaves state unchanged.
- **T2 Mana stays in the pool until spending (CR 601.2g–h).** Gray Ogre with
  six counters, watcher "≥6 unspent mana → gain 1", Greatwurm, six untapped
  Forests: tapping each manually ends at 20, "Pay the cost" ends 21; both
  must reach 21. Retire `payment.rs::commit_produced_mana`'s early commit
  for announced mana (nested mana abilities keep their own window/receipt);
  close the window before convoke/improvise/delve/waterbend contributions.
  Correct `coupled_help_tap_enables_the_mana_for_a_colored_pip` (manufactured
  sequence illegal under 601.2g–h); keep a control with green available
  before the tap. `mana.rs::compute_announced_mana_actions`,
  `payment.rs::help_tap_action`.
- **T3 Payer chooses consequential component order (CR 601.2h).** Thrill of
  Possibility, exactly {1}{R}, Gray Ogre the only discard, Ogre's graveyard
  "unspent mana → gain 1": sole offer discards first (21); spend-first (20)
  must be offered. Mazemind Tome at 3 pages, {2} floating, extra state
  trigger "4 pages while 2 mana remain → gain 1": activation runs straight
  to priority at 24; page-first (25) must be available. Offer payable
  components within 601.2h order groups in `payment.rs::cost_components`,
  `offers_spend_first` (retire the watcher-on-board test),
  `complete_announced_payment`; keep multi-pick components atomic.
- **T4 Nonmana activation on the stack from announcement (CR 602.2a–b).**
  Animated Vampiric Rites (one +1/+1 counter), Gray Ogre, {1}{B}: sacrificing
  Rites itself to its own ability → "source permanent does not exist", pool
  emptied, no ability (sacrificing the Ogre works: +1 life, draw). Animated
  Ravenous Amulet with {1} repeats it; structured path panics "structured
  search offer admitted an unexecutable action". Capture ability, source
  appearance, controller and program on a stack entry at announcement in
  `play.rs::prepare_activated_ability`; tap as cost; stack entry receives
  the receipt; outstanding source costs drive `announced_cost_batch`
  (retire its scan of paid sacrifices). Mana abilities stay off the stack;
  genuine failures (tap an already sacrificed source) stay failures.
  Academy reads the pending activation from that stack entry.
- **T5 Register "resume sacrifice payment" token.** Darksteel Colossus with
  a finality counter sacrificed to Deadly Dispute ({1}{B}): shuffle vs
  finality replacement order decision; debug `Observation::for_player`
  panics "runtime program tokens outside the policy vocabulary: (6,
  0x51a28995)". Writer `agent/effect_execution.rs::FrameCompletion::SacrificePayment`;
  `EXECUTION_TEXT` registers only the discard return. One shared constant;
  test native observation, packed v11 preparation, LLM text, restore at the
  replacement choice.
- **T6 Preview a selected "pay instead" offer.** Feed the Cycle → Gray Ogre,
  one Food, {1}{B}{B}: preview of "Pay {B} instead of foraging" returns
  NeedsChoice/no cost; submitting spends all three. `mana/preview.rs::payment_preview`
  applies the offer's chosen branch before `owes_a_choice`; NeedsChoice only
  when a choice genuinely remains; covers sacrifice-or-pay. Test through
  Academy's preview endpoint (offer, cost, remaining pool).
- **T7 Stack spell owns completed targets.** `announce_spell_targets` copies
  the declaration to the stack, `finish_casting` moves another copy into
  `AnnouncedSpell`, `commit_spell_payment`, continuation and effect-execution
  projections read the copy. Keep incomplete picks and the division cursor on
  the frame; read declared targets, clause membership and finished shares by
  stack appearance. Serialized meanings unchanged. (questions.md #29a.)

## Next

- **Pass 27b — pool until spend and free component order:** T2, T3
  (`payment.rs::commit_produced_mana` retired for announced mana, window
  closes when the pool covers what is owed, help contributions after the
  window, `coupled_help_tap_enables_the_mana_for_a_colored_pip` corrected;
  `cost_components`/`offers_spend_first`/`complete_announced_payment`
  offer payable components in a free order). Then rerecord the 14 frozen
  kernel cases after a first-divergence comparison and time release
  `bench_steps` against `6020296e2` (CI gate 10%); pass 27a's witness
  checks run on every model build while a sacrifice/forage/counter cost's
  window is open.
- Then release check. If review 13 finds another payment-model defect of
  T1's kind, return `blocked`: payment redesign has run passes 23a–27.

## Deferred findings

- Activation admission over complete target sets: share
  `targets_completable` with `play.rs::activation_targets_available`
  (Doubling Season zero-cost ability, Ogre + Hill Giant + Boomerang repro
  in review 9); check every offered next choice, "done" included, has a
  completion. Separate Task (review 12 reconfirms: T4 does not need it).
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

## When MTG-589 (PR #703) lands

About 41 files overlap. Settle copy order against it: MTG-589 publishes a
spell copy only after its targets are chosen (`PendingSpell`), while this
branch puts a cast spell on the stack at announcement; keep one rule for
copies. MTG-589 renames `ActivatedAbilityOnStack`. Full steer:
`.lf/prompts/20261202-130117-TaLm2m-steer.md`.
