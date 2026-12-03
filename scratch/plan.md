# MTG-675 Plan — Pay costs and choose entering faces in the Comprehensive Rules order

Two shared rules-ordering defects surfaced while building VOW day/night
(MTG-577, PR #704). Both are fixed at their single engine authorities—no
card-specific patches, no new observation columns, and no frozen policy-input
version bump.

---

## 1. Cohort & Cross-Task Audit

MTG-675 adds no new card definitions; every card named by its reproductions is
already registered on `main` (`ac7e2ee22c7bb7fa47820badeb48c6e0011644e4`) or
introduced by parent Task **MTG-577**.

### A. Composes from today's types (0 cards)
None — both defects are engine-authority ordering bugs on already-authored
cards.

### B. Waiting on a small shared primitive owned by MTG-675 (2 mechanisms, 9 registered cards exercised)
| Card | Set / File | Today's gap | Mechanism |
|---|---|---|---|
| **Teval, Arbiter of Virtue** | `tdm.rs` | `can_pay_priced_spell` / `cost_after_delve` counts graveyard before 601.2h discard/sacrifice transitions; `graveyard_payers` uses `zone_objects` instead of `zone_cards` | M1 + M2 |
| **Thrill of Possibility** | `eld.rs` | `Discard` commits before `Mana` (opens 601.2g after 601.2h discard) and priority cannot see discard -> delve | M1 + M2 |
| **Feed the Cycle** | `blb.rs` | `can_forage` returns before `spell_help` (delve), and `Sacrifice` is deferred until `complete_announced_payment` instead of committing in 601.2h | M2 |
| **Think Twice** | `tsp.rs` | Flashback spell remains in `ZoneType::Graveyard` until 601.2i (`commit_spell_payment`), exposing it to 601.2g/h graveyard reads | M1 |
| **Clone** + **Sculpture** Treasure token | `lea.rs`, `tokens.rs` (`fra.rs`) | Nontoken card copying a sacrificing Treasure mana ability supplies card #3 in 601.2g; today priority vetoes Wolfrider before 601.2g | M2 |
| **Fiend Artisan** + **Llanowar Elves** / waterbend helpers | `iko.rs`, `tla.rs` | Must preserve tap-then-sacrifice (both 601.2g mana tap -> 601.2h sacrifice and 601.2h waterbend/convoke tap -> 601.2h sacrifice) once sacrifices commit live | M2 |
| **Kessig Wolfrider** *(from MTG-577)* | `vow.rs` | `can_pay_activation_graveyard_exile` counts graveyard before 601.2g mana production, and live payment asks exile picks before mana | M2 |
| **Voltaic Visionary // Volt-Charged Berserker** *(from MTG-577)* | `vow.rs` | `ExileLink` / `ExiledCardPlayed` keys on the pre-stack exile appearance; must survive moving the spell to `ZoneType::Stack` at CR 601.2a | M1 |
| **Fearful Villager // Fearsome Werewolf** + **Volatile Arsonist** *(from MTG-577)* | `vow.rs` | `night_entry_face` chooses back face before CR 616.1c copy and CR 614.12 ability-removal/counter-grant replacements; also `arsonist_attack` duplicate comment | M4 |

### C. Cross-Task handoffs (authorities owned by other Tasks)
- **MTG-577 / PR #704 (parent Task, currently at `ship-review`, committed revision `cfd9b86243742625f0a5b369e23298662f045f06`):**
  Owns the VOW day/night substrate and cards:
  - `managym/src/flow/day_night.rs` (`Game::night_entry_face`, `sync_day_night`)
  - `managym/cards/src/vow.rs` (`Kessig Wolfrider`, `Voltaic Visionary`, `Fearful Villager`, `Volatile Arsonist` / `arsonist_attack`)
  - `managym/cards/tests/cards/vow.rs`
  - `managym/src/flow/payment.rs` (`CostComponent::ExileFromGraveyard`, `can_pay_activation_graveyard_exile`, `reserved_graveyard_exiles`)
  - `managym/state/src/card.rs` (`GraveyardExileCost`)
  - **Sync boundary:** This checkout starts on `main` (`ac7e2ee22c7bb7fa47820badeb48c6e0011644e4`, which includes FRA Part 2's unified `ActivatedAbilityDefinition::costs: Vec<PaymentCost>`). Slices 1–3 build and verify the shared CR 601.2a/g/h engine, F5/F6 unifications, and the 4 `main`-registered reproductions (`Teval + Mountain + Thrill + Hill Giant`, `Feed the Cycle + Swamp + nontoken Food`, `Thrill + Ogre`, `Think Twice flashback`) directly on `main`. Once MTG-577 lands on `main` (or via `lf sync MTG-577` at the `sync` step), Slice 3 adds the `Kessig Wolfrider` + `Clone` copying `Sculpture` Treasure test and deletes `can_pay_activation_graveyard_exile` / `reserved_graveyard_exiles`, and Slice 4 moves `Game::night_entry_face` into `member_question` and cleans up `arsonist_attack`.
- **MTG-676 (stack parent, PR #721, synced at `fe619c490`):** Owns
  affordability for Bargain and printed sacrifice costs. Both checks pass
  the spell's mana permissions and life cost to the payment model. Reserve
  each sacrifice candidate independently so it can tap before it leaves
  and its sacrifice pays only once. Preserve the Archon's Glory regressions
  for Delve, flashback, Treasure mana, and Improvise, plus Deadly
  Dispute with Delve. MTG-675 owns the Forage and Delve interaction and the
  shared 601.2g–h payment order. The MTG-676 plan and benchmark results remain
  in `fe619c490:scratch/plan.md`.
- The sync includes MTG-577 through
  `d351e71a3`, including Howling Moon and the day/night engine needed by
  Slices 3–4.

---

## Build progress

- **Slice 1 (M1, realigned) — done** in `cc140d15b` + `f0d85ef17`: spell pushed
  at 601.2a after fallible checks, choices written onto `SpellOnStack` as made,
  `CastOrigin`, CR 111.8 guard, `graveyard_payers` via `zone_cards`. All card
  roots, engine lib, `rules_tests` and `managym --tests` green except the 14
  `semantic_conformance_tests` frozen digests (stack id now allocated at
  601.2a; re-record in Slice 5 with that cause).
  - *Finding (affects Slice 3):* CR 601.2f prices the spell after it moved, so a
    game-reading reduction (Gran-Gran's graveyard Lesson count) must not count
    the spell itself. `payable_spell_cost` now prices an unannounced cast on a
    fork with the card on the stack, gated by
    `StaticKinds::board_read_spell_cost_reduction` or the card's own
    graveyard/conditional `CostsLess*`. Witness:
    `tla::gran_gran_does_not_count_the_lesson_being_cast_from_the_graveyard`
    (found by `vector_env::uniform_roots_cover_all_pairs...` playouts). Slice
    3's `CoupledSearch` 601.2a fork should absorb this fork rather than add a
    second; `graveyard_payers`' `spell` exclusion stays until then.
  - Test helpers read "cast finished" from `turn.casts.this_turn`, not stack
    growth (`support::play::pay_rest`, several card tests).

- **Slice 2 (M3) — done** in `d0e88b59d`: `Decision::ManaUpfront.paid`
  records the chosen taps; `pending_receipt` returns the innermost mana
  ability's receipt (its taps plus mana spent through
  `SpendCompletion::Upfront`) instead of falling through to the enclosing
  spell's; `decision_context_from_frames` takes source/cost from the innermost
  `MANA_UPFRONT` obligation frame before placing-trigger/announcement/
  resolution frames, keeping the spell as the frame's parent. Witness:
  `active_mana_upfront_decision_context_uses_mana_frame_and_keeps_spell_caller_across_snapshot`.
  - *Scope change:* `ManaChoice` keeps the old projection (the enclosing
    spell's source and receipt); its color choice has no pending cost.
  - *F6 moved to Slice 3:* graveyard picks still reserve on the receipt
    (`reserved_graveyard_exiles`). A `selected` vector on the component only
    makes one representation once the final pick commits the batch at 601.2h,
    which is Slice 3's `CostStep`; doing it here would leave picks in two
    places after the component leaves `owed`.

- **Slice 3a (M2 core + F2 + F3) — done** in `b4955add0` (synced MTG-676 at
  `fe619c490` first): `Payment.stage: CostStage::{ManaAbilities, Costs}`;
  chosen discards now reserve like sacrifices and graveyard exiles, and all
  three happen in one event when 601.2g ends: at completion, or when delve
  picks a card a chosen cost will put into the graveyard
  (`FrameCompletion::CostStep { payment, delve }` replaced `DiscardPayment`).
  Delve credit for those arrivals lives in `cost_obligations` (one owner;
  survives the coupled fork, which clears `pending_choice`). Affordability:
  `can_pay_priced_spell` is one walk (discard/sacrifice arrivals, forage by
  exile on a fork without three cards, forage Food via sacrifice
  feasibility); `can_forage` deleted. Witnesses:
  `tdm::teval_thrill_discards_hill_giant_then_delves_it`,
  `afr::deadly_dispute_delves_the_creature_it_sacrifices`,
  `blb::feed_the_cycle_forages_a_food_token_and_delves_another_card`.
  Updated to CR: Deadly Dispute/Archon's Glory delve offers now include the
  sacrificed card; PRTR discard receipt names the chosen hand card.
  All card roots, engine lib (649), `rules_tests`, `interchangeable` green.
  - *Design change:* no explicit 601.2g window decision. Choices stay where
    they were offered; the transitions they choose wait for 601.2g to end
    (deferred commit), so no new branching and tap-then-sacrifice keeps
    working. Recorded in `scratch/questions.md`.
  - *Finding:* `tla::waterbending_lesson_tap_stays_named…` (from main) failed
    since Slice 2's M3 change; renamed to
    `a_mana_ability_paid_inside_a_waterbending_lesson_shows_its_own_cost`.
  - *Finding:* no nontoken Food card is registered, so the planned Feed the
    Cycle nontoken-Food test became the Deadly Dispute sacrifice-then-delve
    witness plus the Food-token negative.
  - Two `EXECUTION_TEXT` names appended ("resume payment after its costs",
    "delve"): run `tests/model/test_pinned_pilot.py` in Slice 5.

- **Slice 3b — done** in `66ffe3054`: `ExileFromGraveyard` follows `Mana`
  in `owed`; `complete_announced_payment` zeroes the paid mana and offers
  the picks first (CR 601.2g-h). Priority no longer counts the graveyard in
  `nonmana_parts_payable`; `Game::graveyard_shortfall` puts a
  `GraveyardExile` on `CoupledPayment` when the graveyard is short now, which
  makes sacrificing mana abilities mutators and checks the fork's graveyard
  at each success point (`expand`, `pure_finish`). Witness:
  `vow::kessig_wolfrider_exiles_the_clone_it_sacrificed_for_mana`; the
  existing Wolfrider test now pays mana before picking. `vow` (48),
  `managym-engine --lib flow::mana` (106), `rules_tests` (293) green.
  - *F6 superseded:* receipt + `CostStage` stays the one representation of
    chosen-not-made costs (questions.md).

- **Slice 3c — done** in `824cf3d9e`: `CostStage::{ManaAbilities, Costs,
  ChosenCostsMade}`. A help tap or a delve of a graveyard card moves the payment to
  `Costs`. `CostPermissionContext::stage` carries the stage into `HelpedCost`, so
  `CoupledSearch` keys and closes on it. `PaymentModel::close_mana_abilities`
  (fixed taps only where `!stateful_tap`) is the one closure, used by live
  offers (`reserve_announced_payment`), `help_taps` and the delve filter. The
  arrivals shortcut in `delve_payment_objects` is gone. Reconciled tests:
  `help_tap_cannot_enable_the_mana_for_a_colored_pip`,
  `convoke_cannot_precede_a_mana_sacrifice`, and
  `tla::yue_reserves_her_tap_through_nested_mana_payment` (filter asked before
  waterbend taps). New witness:
  `convoke_tap_ends_the_mana_abilities_but_keeps_land_taps`. Passing: card
  roots a_c 89, d_g 147, h_l 99, s_z 152, tdm 22, tla 504, vow 48;
  `managym-engine --lib flow::mana` 107; `rules_tests` 293. Not built: the
  Thrill + graveyard-exiling mana ability negative test (no mana activation can carry
  that cost), and folding the 601.2a pricing fork into `CoupledSearch` (it prices, the
  search pays). Both are recorded in questions.md. Deferred: verify_plan,
  `cargo check --features python`, conformance (Slice 5).
  - *Finding:* `sensitive_tap` must not close fixed taps. Teval's statics
    set it and stranded the Swamp after a delve.

- **Slice 4 — done** in `93e27c3c9`: `Game::night_entry_face` deleted;
  `Game::enters_transformed_at_night` is asked in `member_question` after
  any copy replacement (CR 616.1c-d), and again after each applied
  replacement. F4 built as `LayerBoard::entry_ability_changes`
  (`EntryAbilityChange { source, controller, scope, change }`, recorded in
  layers 4 and 6 for every scope that can reach an entrant) replacing
  `land_type_overwrites`; `printed_entry_replacements` (any face, not only
  lands) and `entry_has_keyword` read it through `Game::entry_covered_by`.
  No `alters_daybound` flag: an empty list is the O(1) printed-face path.
  `battlefield_entry_face` cites CR 712.11a, 712.14. `arsonist_attack`
  already had one comment. Tests (vow.rs): copy entrant chooses Ogre /
  declines into Fearsome Werewolf with 0 transforms / native restore at the
  copy choice; ability-removal static keeps Fearful Villager front face up;
  daybound granted after a loss of all abilities still enters transformed.
  `cr_614_replacement::an_enters_tapped_land_under_a_loss_of_all_abilities_enters_untapped`.
  Passing: vow 53, a_c 89, d_g 147, fdn 205, fra 236, h_l 99, m 120, n_r
  123, s_z 152, tla 504; `rules_tests` 294; `managym-engine --lib flow::` 357.
  - *Not built:* the counter-granted daybound test. `entry_matches_predicate`
    reads the printed face and not `entry.counters`, and no card grants
    daybound by counters; the re-ask after each replacement is in place.
  - *Perf watch (Slice 5 / Engine Budget):* layer-6 keyword grants over
    scopes (anthems like "creatures you control have flying") now push an
    entry per board rebuild; check `bench_steps` in CI.

- **Slice 6 (sync + R2–R4):** merged `origin/main` at `88a57c219`
  (`c6ec227f9`). R2: the CR 616.1d check reads `ProspectiveEntry`;
  `AbilityChange`, `EntryAbilityChange`, `record_entry_ability_changes`,
  `entry_has_keyword`, `entry_covered_by`, `entry_matches_predicate` and the
  dead `settle_day_night` are gone; `own_entry_replacements` is main's.
  Sacrifice feasibility uses main's `sacrifice_choice_exists`;
  `Game::sacrifices_payable` adds the delve credit per sacrificed card for
  multi-permanent costs. Added
  `vow::an_entry_counter_that_grants_daybound_enters_transformed_at_night`
  (main's view carries entry counters). R3 (`0fa4e063a`): the spent `Mana`
  component leaves `owed`; `advance_payment` completes when nothing is left
  to choose; `mana()`/`help()` read nothing once spent; bending is recorded
  before the drop. R4: docs fixed. Passing: vow 135, tla+tdm+a_c+d_g 763,
  `rules_tests` 296, `managym-engine --lib flow::` 360.

## Review findings (concept review of the built branch at `32a784517`, 2026-12-03)

The replan's F1–F5 were all built (see Build progress). The built-branch
review (`scratch/concept-review.html`) found:

- **R1 - branch reverted #719 (fixed in realign):** the MTG-676 sync merge
  `ddabe3e5d` resolved eleven files to pre-#719 versions (WebSocket Origin
  check, website headers/TLS 1.3, release action SHA pins). None changed
  between `87905b30c` and `origin/main`, so they were restored exactly from
  `87905b30c` in the realign commit; `tests/academy/test_ws_origin.py`
  `test_card_art.py` 11 passed.
- **R2 - two CR 614.12 readers after sync:** Fix here, next pass (sync).
  Main's `61f1e79d8` deleted `land_type_overwrites` and added
  `ProspectiveEntry` / `EnteringPermanent` (full layer evaluation of the
  entrant, `entering_characteristics(.., EntryMoment::Replacement)`); trial
  merge conflicts in `layers.rs`, `statics.rs`, `proposed_event.rs`,
  `day_night.rs`. *Recommended, taken (reversible):* resolve onto main's
  `ProspectiveEntry`; keep the CR 616.1d check in `member_question` after
  copy choices (and the re-ask after each replacement), reading the
  prospective view's keywords; delete `AbilityChange`,
  `EntryAbilityChange`, `record_entry_ability_changes`, `entry_has_keyword`,
  `entry_covered_by`, `predicate_for`. Alternative passed over: keep both
  readers (two answers to one rules question plus a per-rebuild anthem cost).
  This also removes the Engine Budget anthem watch.
- **R3 - zeroed `Mana` component:** Fix here. `complete_announced_payment`
  zeroes the still-present `Mana` component and reinserts the graveyard-exile
  picks at index 0, breaking `Payment`'s "exactly one Mana component until
  spent" invariant. Have the advance step drop `Mana` once fully spent so
  the picks become `owed[0]`; check `advance_payment`'s Mana arm and
  `mana_step()` callers.
- **R4 - misplaced docs:** Fix here. `complete_announced_payment`'s doc sits
  on `fn delve`; `pending_receipt` has two stacked paragraphs.
- Notes, no fix: delve arrivals counted by priority and live play through
  one predicate (`joins_graveyard_unreplaced`); a chosen-not-made discard
  shows on the receipt while still in hand (truthful if labeled "chosen").

## Review targets

The next pass (sync with `origin/main`, then implement) must make true:

1. `git diff origin/main...HEAD` touches none of #719's eleven files, and
   `grep -c _is_allowed_ws_origin managym/academy/server.py` is 2.
2. After the sync, one CR 614.12 reader: `rg 'EntryAbilityChange|entry_has_keyword|entry_covered_by|predicate_for|land_type_overwrites' managym/` is empty; night entry reads `ProspectiveEntry`.
3. Slice 4's five `vow.rs` witnesses and
   `cr_614_replacement::an_enters_tapped_land_under_a_loss_of_all_abilities_enters_untapped`
   pass on the synced engine; add the counter-granted daybound test if a test
   static can grant daybound to creatures with a +1/+1 counter (main's
   `EnteringPermanent` carries entry counters).
4. No `Payment` holds a zero-cost `Mana` component: graveyard-exile picks
   follow the spent mana by `owed` order alone; Kessig Wolfrider witnesses
   (`vow::kessig_wolfrider_*`) still pass.
5. `complete_announced_payment` and `pending_receipt` carry one correct doc
   each.
6. Card roots touched (vow, tla, tdm, a_c, d_g), `rules_tests`,
   `managym-engine --lib flow::`, `cargo check -p managym --features python`
   green; conformance/pinned-pilot digests re-checked after the sync and
   re-recorded only with a stated cause.

## Deferred findings

- **File Task - collapse `AnnouncedSpell` into the stack entry** (review
  Question 1 / F1 full form): `Operation::Spell` names the stack object and
  `AnnouncedSpell` is deleted. Changes the serialized PendingChoice and
  snapshot shape; needs a person to decide whether retained evidence relies on
  mid-announcement snapshots. Recorded in `scratch/questions.md`.

## Shared mechanisms

### M1. Announcing operation owns the spell's stack appearance and origin (CR 601.2a, 400.7g–h, 401.5, 111.8)
- **Single engine owner:** `managym/src/flow/play.rs` (`begin_cast`, `commit_spell_payment`, `casting_zone`) and `managym/src/flow/zones.rs` (`push_spell_to_stack`, `commit_zone_move`).
- **Representation:**
  - Add a compact `Copy` struct `CastOrigin { object: ObjectId, zone: ZoneType }` (`Option<CastOrigin>` on `CastChoices`, `#[serde(skip_serializing_if = "Option::is_none")]`, zero inline `Game` growth because `PendingChoice` is `Option<PendingChoice>`).
  - In `begin_cast`, run every fallible legality/timing check first, then inside `self.announce(Announcement::Spell, ...)` push the `StackObject::Spell` through `push_spell_to_stack` (moves the card, preserving `library_top_departure` for CR 401.5) and record `cast.origin = Some(CastOrigin { object: origin_object, zone: cast_from })`. Announcement `PendingChoice`s carry the live stack `ObjectId`.
  - Each announcement step writes its answer onto the `SpellOnStack` when made (`x` at `AnnounceX`, `kicked` at `KickerChoice`, `mode` at `SpellMode`, targets/req indices/divisions/shares at `ChooseTargets`/`DivideAmongTargets`). `commit_spell_payment` (601.2i) records `spent` and emits `SpellCast` / `PermanentTargeted`.
  - All origin-dependent reads (`casting_mana_cost`, `casting_zone`, `cast.grant(self, origin)`, `uses_exile_alternative` / `exile_alternative_objects`, `end_until_source_cast_from_exile(origin)`, `SpellOnStack.cast_from`, and MTG-577's `GameEvent::ExiledCardPlayed { player, exiled: origin }`) read `cast.origin`.
  - CR 115.5: `legal_spell_targets` already filters `Target::StackSpell(object)`; it receives the live stack id.
  - Enforce **CR 111.8** in `zones.rs::commit_zone_move` (a token whose `old_zone` is `Some(z)` with `z != ZoneType::Battlefield` cannot change zones) and switch `payment.rs::graveyard_payers` from `zones.zone_objects` to `state.zone_cards(ZoneType::Graveyard, player)`.
- **Wire & observation shapes:** Moving the card to `ZoneType::Stack` at CR 601.2a makes the announced spell publicly visible on the stack (`ZoneType::Stack` is already public in `observation.rs:1280`), matching paper CR 601.2a; the stack row shows each announced choice as soon as it is made. No new observation columns, no new token kinds, no `DecisionContextView` schema change, and frozen v11 input layouts remain untouched. Hidden-world resampling (`selection_sampling.rs`) no longer sees the cast spell inside `Hand`/`Library`.
- **Peer precedent:** Phase (`crates/engine/src/game/engine_casting.rs`, `CastStartBoundary` / `remember_cast_start`) moves the spell to the stack at CR 601.2a and keeps pre-announcement metadata in a boundary record rather than deferring the zone move to 601.2i. **Adopt** immediate 601.2a stack arrival (stack entry included) with saved origin metadata; **diverge** from Phase's cast-reversal undo journal because manabot admits only payable casts and never rolls back committed announcements (keeping `Game` compact and search forks fast).
- **Affected workload:** Ordinary spell casting and flashback/exile casts; see [Stress shape S2](#stress-shapes) (ordinary uncoupled casts stay zero-clone).
- **Directed Rust test:** `think_twice_flashback_moves_to_stack_before_mana_and_cannot_self_exile` in `managym/cards/tests/cards/tsp.rs` (plus Voltaic Visionary exile-link & cast-from-zone preservation in `vow.rs` once MTG-577 is synced, and CR 111.8 token-in-graveyard witness in `managym/tests/rules/cr_601_casting.rs`). Setup: `Think Twice` in graveyard (sole graveyard card, or +1 card) with a graveyard-exiling/counting mana ability or `Teval, Arbiter of Virtue` + 1 `Island`; assert `Think Twice` flashback is **not** offered, whereas adding the required separate graveyard card offers and casts it with `SpellOnStack.cast_from == ZoneType::Graveyard`.

### M2. CR 601.2g mana-ability window before CR 601.2h real-transition cost payment, shared by search and live play, with one graveyard-pick representation (CR 601.2g–h, 602.2b, 605.3a, 111.8, 702.66)
- **Single engine owner:** `managym/src/flow/payment.rs` (live `Payment` state machine & transitions) + `managym/src/flow/mana/coupled.rs` (`CoupledSearch` sharing the exact same transition rules and memo key; pure arithmetic `PaymentModel` in `managym/src/flow/mana.rs` remains the fast path on uncoupled boards).
- **Representation:**
  - Add `pub mana_window_open: bool` on `Payment` (initialized `true` at `begin_payment` iff the total cost includes a nonzero `CostComponent::Mana`; set to `false` on the first 601.2h cost action—discard, sacrifice, forage, graveyard exile, counted tap, crew/saddle, counter removal, behold/reveal, convoke/improvise/waterbend tap, or delve).
  - **CR 601.2g -> 601.2h rule:** Explicit/stateful mana abilities (including sacrificing `Clone` copying a `Sculpture` Treasure token, `ManaUpfront` mana abilities, or any mana ability on a coupled board) may activate **only** while `mana_window_open == true`. Once any 601.2h cost commits, `mana_window_open` closes permanently (`false`). Pure, board-independent fixed land/rock taps (`SourcePolicy::FixedOnly` when `!profile.stateful_tap() && !profile.sensitive_tap()` and not overlapping any unpaid sacrifice/tap candidate) commute with 601.2h and may still auto-complete on `PayCost`, preserving low branching under `skip_trivial` and existing `Auto` payment ergonomics.
  - **Real 601.2h transitions in legal order:** Generalize `FrameCompletion::DiscardPayment(Box<Payment>)` to `FrameCompletion::CostStep { payment: Box<Payment>, .. }` so `Sacrifice`, `Discard`, `Forage` (both Food sacrifice and 3-card batch exile), and `ExileFromGraveyard` commit their actual `EventBatch` immediately in 601.2h (running replacement effects such as `ExileIfWouldDie`, queuing triggers for post-601.2i priority, and respecting CR 111.8 for tokens).
  - **One representation for reserved graveyard picks (F6):** Store in-flight multi-pick selections directly on the active component (`selected: Vec<ObjectId>` on `Forage` / `ExileFromGraveyard` / `Sacrifice` / `ManaUpfront`, matching `CostComponent::TapPower { selected }`), exposed through one `Game::reserved_graveyard_picks(&self)` reader. When the final pick of a multi-object component is chosen, the whole batch commits at once (one `CardsLeftGraveyard` / sacrifice batch) and records committed contributions on `PaymentReceipt`. `PaymentReceipt` holds only committed payments—never speculative reservations.
  - **Legal 601.2h ordering without branching blowup:** When unpaid 601.2h components are resource-disjoint (e.g., `Discard` + plain `Mana`), offer only the first unpaid component (zero extra branching). When unpaid 601.2h components share a resource (a permanent eligible for both waterbend/convoke/improvise tap and sacrifice, or a graveyard producer feeding delve/forage/graveyard-exile), offer ready actions from the interacting components (filtered by the shared solver so every offered move has a legal completion). This supports tap-then-sacrifice (`Waterbend`/`Convoke` tap -> `Sacrifice`), sacrifice-then-delve (`Feed the Cycle` nontoken Food -> `Delve`), discard-then-delve (`Thrill` -> `Delve`), and mana-sacrifice-then-exile (`Clone` of Sculpture Treasure in 601.2g -> `Kessig Wolfrider` exile-3 in 601.2h) from one authority.
  - **Shared search & live play:** Extend `CoupledSearch` (`mana/coupled.rs`) so priority affordability (`payable_spell_cost`, `activation_payable`) and live offer filtering (`payment_action_space`, `compute_announced_mana_actions`) call the **same** CR 601.2a -> 601.2g -> 601.2h transitions on a forked `Game` whenever costs interact (graveyard producer + consumer, mana sacrifice + graveyard cost, tap + sacrifice, or flashback/graveyard cast on a graveyard-sensitive board), with `CoupledMemoKey` including `mana_window_open` and remaining non-mana `owed` components, and folding interchangeable graveyard/hand candidates by `(definition_id, predicate_match)` so search scales with distinct classes rather than copy count. Ordinary uncoupled boards bypass `CoupledSearch` and stay on `PaymentModel`'s pure-arithmetic fast path.
- **Wire & observation shapes:** Preserves existing `Action` variants (`ActivateAbility`, `SelectCard`, `WaterbendTap`, `ChooseMode`, `PayCost`), `ActionSpaceKind`, and v11 columns. `decision_context.rs` renders in-flight `selected` graveyard/sacrifice picks using the existing `TapPower` `PaidView` pattern.
- **Peer precedent:**
  - **Phase** (`crates/engine/src/game/payment_transaction.rs`, composite regression `T3` lines 2226–2256; `engine_casting.rs`, `CastUndoAction::ManaAbilityReversal` lines 43–48): tests multi-component composite costs where an early component pauses on a replacement choice before a later component fails, and explicitly enforces CR 601.2g mana abilities before CR 601.2h costs. **Adopt** real per-component replacement execution and strict 601.2g -> 601.2h ordering; **diverge** from Phase's full-game checkpoint/rollback transaction by checking feasibility up front through the shared `CoupledSearch` oracle so RL/search never enters unpayable casts or pays rollback storage overhead.
  - **Forge** (`forge-game/src/main/java/forge/game/cost/CostExile.java`, `canPay` lines 173–235 & `paymentOrder` lines 102–108): checks zone counts eagerly in `canPay` before mana production and orders exile at fixed priority `15`. **Diverge** from Forge's pre-mana count check—that exact pattern is `can_pay_activation_graveyard_exile`'s bug on `Kessig Wolfrider` + `Clone` of Sculpture Treasure!
  - **XMage** (`Mage.Tests/src/test/java/org/mage/test/cards/abilities/keywords/DelveTest.java`, `test_PlayDelve_Manual` & `test_CheatWithCancel` Issue #6937): activates mana abilities before delve and guards against cancelling/zero-exile leaks. **Adopt** mana-before-delve and strict non-vacuous completion checks; **diverge** from XMage's UI cancel/rollback loop since manabot offers only legal, completable steps.
- **Affected workloads:** Coupled payment search and ordinary cast/activation priority scans; see [Stress shapes S1 and S2](#stress-shapes).
- **Directed Rust tests:**
  1. `teval_thrill_discards_hill_giant_then_delves_it` (`managym/cards/tests/cards/tdm.rs` or `eld.rs`): `Teval` + 1 `Mountain` + `Thrill of Possibility` + `Hill Giant` in hand, empty GY -> offered at priority, discards `Hill Giant` in 601.2h, delves `Hill Giant` for `{1}`, spends `{R}`, resolves drawing 2.
  2. `feed_the_cycle_forages_nontoken_food_into_delve_but_not_token_or_exiled` (`managym/cards/tests/cards/blb.rs`): `Feed the Cycle` + `Teval` + 1 `Swamp` + empty GY with (a) nontoken Food -> casts and delves sacrificed Food; (b) `token.food` -> not offered (CR 111.8); (c) nontoken Food under `Modification::ExileIfWouldDie` -> redirected to exile, not offered.
  3. `thrill_cannot_exile_discarded_card_to_mana_ability` (`managym/src/flow/mana/tests/manual_payment/coupled_boards.rs`): `Thrill of Possibility` + `Hill Giant` + `Gray Ogre` with graveyard-exiling `{R}` mana ability, empty GY -> **not** offered (601.2g precedes 601.2h).
  4. `kessig_wolfrider_offered_when_clone_of_sculpture_treasure_supplies_third_card` (`managym/cards/tests/cards/vow.rs`, after MTG-577 sync): `Kessig Wolfrider` + 2 lands + ready `Clone` copying `token.sculpture_treasure` + 2 GY cards -> activation offered at priority; sacrificing `Clone` in 601.2g supplies `{R}` and card #3; 601.2h exiles 3 cards (including `Clone`) and creates the 3/2 Wolf.
  5. `waterbend_tap_then_sacrifice_preserved` (`managym/src/flow/mana/tests/manual_payment/coupled_boards.rs`): creature/artifact tapped for waterbend in 601.2h then sacrificed for an activation cost in 601.2h succeeds, alongside `fiend_artisan_can_tap_a_creature_for_mana_before_sacrificing_it` (`iko.rs`).

### M3. Active mana-frame decision context with enclosing spell caller (CR 605.3a)
- **Single engine owner:** `managym/src/decision_context.rs` (`decision_context_from_frames`), `managym/src/agent/continuation.rs` (`resolution_decision_frame`), `managym/src/flow/payment.rs` (`pending_receipt`), and `managym/src/flow/decision.rs` (`Decision::ManaUpfront`).
- **Representation:**
  - `Decision::ManaUpfront` records its active picks/paid costs (e.g., `paid: PaymentReceipt` plus any in-flight multi-pick `selected` via M2's unified representation).
  - `decision_context_from_frames` checks for an active innermost mana obligation frame (`kind == 6`, `decision` in `{MANA_UPFRONT, MANA_SPEND, MANA_CHOICE}`) **before** falling back to `kind == 4` (enclosing spell/activation announcement). When active, `view.source`, `view.mana_cost`, and `view.paid` come from the active mana frame (`pending_receipt()` returns the active mana frame's receipt rather than falling through to the enclosing spell's), while `build_continuation_frames` keeps the enclosing spell/activation (`kind == 4`) as its parent frame in `continuation`.
  - Both viewers: acting viewer sees the active mana frame's source, cost, and picks with the enclosing spell caller; non-acting opponent keeps the viewer-safe waiting view (`actor != viewer`) and public-only continuation references (no private hand/library ids). Across native snapshot/restore, `Decision::ManaUpfront` and enclosing `PendingChoice::Pay` round-trip identically.
- **Wire & observation shapes:** Uses existing `DecisionContextView` fields (`source`, `mana_cost`, `paid`, `stage`, `instruction`) and existing `ContinuationFrame` kinds (`4`, `6`) and `obligation::MANA_UPFRONT`/`MANA_SPEND`/`MANA_CHOICE` codes. Zero schema or v11 tensor width change.
- **Peer precedent:** Phase (`crates/engine/src/game/payment_transaction.rs`, snapshot round-trip test lines 1613–1631) asserts that staged payment picks survive raw and trusted snapshot restore without losing the active frame. **Adopt** snapshot-parity testing for both viewers at an active `ManaUpfront` prompt nested under a spell cast.
- **Affected workload:** UI/LLM `decision_context` projection during nested mana-ability upfront costs; O(frame depth) (~2–4 frames), zero hot-path RL/search impact.
- **Directed Rust test:** `active_mana_upfront_decision_context_uses_mana_frame_and_keeps_spell_caller_across_snapshot` in `managym/src/flow/mana/tests/manual_payment.rs`: cast a spell (`Gray Ogre`), activate a mana ability with upfront tap/mana cost (`White Lotus Hideout` or tap-cost mana creature), pause mid-`ManaUpfront`; assert `decision_context(actor)` reports the mana permanent as `source`, its upfront cost as `mana_cost`, and its picks in `paid` (not the enclosing spell's), `build_continuation_frames` retains the enclosing spell as parent caller, `decision_context(opponent)` stays viewer-safe, and all of the above match byte-for-byte after snapshot/restore.

### M4. Entering face at CR 616.1d inside `member_question` after copy and ability-removal replacements (CR 616.1c–d, 614.12, 702.145, 712.11a, 712.14)
- **Single engine owner (as built after Slice 6):** `member_question` (`proposed_event.rs`) asks `Game::enters_transformed_at_night(&ProspectiveEntry)` (`day_night.rs`), which reads main's CR 614.12 view (`ProspectiveEntry::replacement_view`, `EnteringPermanent` with entry counters). The `alters_daybound` fast path below was not built: cheap checks (front face, night, transforming card) gate the view. *Perf watch (card-perf):* each night entry of a transforming card builds one prospective view; gate it like `own_entry_replacements` if S3 shows a cost.
- **Representation:**
  - Remove the eager `entry.face = self.night_entry_face(...)` calls from `zones.rs::zone_move_proposal` and `proposed_event.rs::apply_entry_copy`.
  - In `member_question`'s replacement `loop` (`managym/src/flow/proposed_event.rs`), place CR 616.1d **immediately after** CR 616.1c (`entry_copy_choices` empty and `pending.copy_counters` applied) and **before** CR 616.1e–g (`entry_question`, `EntersWithCounters`, `EntersTapped`, `ModifyCounters`):
    - If `pending.event` is `ZoneMove { object_id, to: ZoneType::Battlefield, entry, .. }` with `entry.face == EntryFace::Front` and `!entry.entry_copy` and `self.should_enter_transformed_at_night(object_id, entry)` -> set `entry.face = EntryFace::Transformed` and `continue` the loop so remaining replacements see the back face.
    - Because this check sits at the top of the `copy_choices.is_empty()` branch inside the `loop`, applying any later replacement (such as `EntersWithCounters` adding a counter that satisfies a counter-granted daybound static) automatically loops back and re-evaluates CR 616.1d!
  - **O(1) fast path + exact CR 614.12 prospective probe:** Add `pub(super) alters_daybound: bool` to `StaticKinds` on `LayerBoard` (`statics.rs:449`), set whenever any functioning static or command-zone static alters abilities (`LoseAllAbilities`, `LoseKeyword(Daybound)`, `GrantKeyword(Daybound)`, `KeywordGrant` with `Daybound`, `SetBasicLandType`). When `!board.static_kinds.alters_daybound`, no `state.effects` record alters daybound/abilities, and the entrant's own printed face has no daybound/ability-removing static, `entry_has_daybound` is an O(1) bit check (`face.keywords.has(Keyword::Daybound)` — zero clones!). Only when `alters_daybound` (or an active effect / entrant static) is present does `entry_has_daybound` evaluate the entrant's prospective CR 614.12 layer view with `entry.counters`, `entry.controller`, `entry.type_grant`, and `entry.chosen`.
  - Fix the stale CR citation on `zones.rs::battlefield_entry_face` (`CR 712.11a, 712.14` instead of bare `CR 712.14`) and remove the duplicate `arsonist_attack` comment in `managym/cards/src/vow.rs`.
- **Wire & observation shapes:** No new wire types, observation columns, or decision codes. Suspending at `Decision::EnterAsCopy` keeps `entry.face == EntryFace::Front`, so native snapshot/restore at the copy prompt reproduces both copy and decline branches identically.
- **Peer precedent:** Forge (`forge-game/src/main/java/forge/game/replacement/ReplacementLayer.java`: `Control // 616.1b`, `Copy // 616.1c`, `Transform // 616.1d`, `Other`; and Forge Issue #3308 "Daybound + TDFC Copy"). **Adopt** Forge's exact `Copy (616.1c)` -> `Transform / entering face (616.1d)` -> `Other` ordering inside `member_question` plus re-evaluation after each replacement; **diverge** from always running a full prospective layer copy by gating the CR 614.12 probe behind `LayerBoard::static_kinds.alters_daybound` so ordinary night entries stay O(1) (avoiding the 2.6× night-entry regression measured in MTG-577).
- **Affected workload:** Battlefield entries at night; see [Stress shape S3](#stress-shapes).
- **Directed Rust tests** (`managym/cards/tests/cards/vow.rs`, once MTG-577 is synced):
  1. `daybound_copy_entrant_chooses_ogre_at_night_and_enters_front_face_up`: Daybound entrant with `EntersAsCopy` at night -> offered `Decision::EnterAsCopy` with `Gray Ogre`; choosing `Gray Ogre` enters as `Gray Ogre` (front face up, not transformed).
  2. `daybound_copy_entrant_declining_copy_enters_fearsome_werewolf_with_zero_transforms`: declining the same copy prompt enters `Fearsome Werewolf` (back face up) with `permanent.transforms == 0`.
  3. `counter_granted_daybound_enters_transformed_at_night`: TDFC entering with a `+1/+1` counter (`EntersWithCounters`) under a static granting `Daybound` to creatures with a `+1/+1` counter re-evaluates CR 616.1d after the counter replacement and enters back face up with `transforms == 0`.
  4. `ability_removal_static_makes_fearful_villager_enter_front_face_up_at_night`: `Fearful Villager` entering at night under a board-wide `Modification::LoseAllAbilities` static enters front face up as `Fearful Villager`.
  5. `daybound_copy_entrant_native_restore_at_copy_prompt`: snapshot/restore `Game` while suspended at `Decision::EnterAsCopy` at night; both choosing `Gray Ogre` and declining match the un-restored game.

---

## Stress shapes

- **S1 — Coupled graveyard-cost & mana-sacrifice board (M2):** `Kessig Wolfrider` + N ready `Clone`s copying `token.sculpture_treasure` + M distinct graveyard cards (and `Feed the Cycle` + `Teval, Arbiter of Virtue` + N nontoken Foods + M graveyard cards) at Priority `action_space()` and `PendingChoice::Pay` offer enumeration; grows in distinct graveyard card classes (M) × sacrifice mana-source choices (N). Cache ownership: `PaymentScan` shares `ManaSource`s per scan; `CoupledSearch::failed` memoizes `CoupledMemoKey` (including `mana_window_open`, remaining non-mana `owed`, and sorted graveyard/hand zones) and folds interchangeable graveyard/hand candidates by `(definition_id, predicate_match)`.
- **S2 — Ordinary uncoupled cast/activation on crowded boards (M1, M2):** Curated UR Lessons vs GW Allies (`bench_steps`, `bench_search`), plus `Thrill of Possibility` (H=7 hand cards, N=16 lands, no delve/graveyard mana) and `Village Rites` (N=16 creatures, N=16 lands) at Priority `action_space()` and `PendingChoice::Pay`; grows in permanent count (N) and hand size (H). Must stay on `PaymentModel`'s zero-clone pure-arithmetic fast path (`PaymentCache`), invoking `CoupledSearch` zero times.
- **S3 — Night entry on a 32-permanent board with and without ability-altering statics (M4):** `Fearful Villager` entering at night with 32 permanents on board (a) with only anthems/creatures (`StaticKinds::alters_daybound == false` -> O(1) bit check, 0 clones), and (b) with a board-wide `LoseAllAbilities` static (`alters_daybound == true` -> single prospective CR 614.12 probe per night TDFC entry); grows in permanent count (N) and entry-replacement count (R). Cache ownership: `StaticKinds::alters_daybound` lives on `LayerBoard` and invalidates with `LayerBoard`.

---

## Build Slices (Mechanism-Ordered, Riskiest First)

### Slice 1 — done (`f0d85ef17`); see Build progress.

### Slice 2 — done (`d0e88b59d`); see Build progress. F6 (`selected` picks, `reserved_graveyard_picks`, delete `reserved_graveyard_exiles`) moves into Slice 3.

### Slice 3a — done (`b4955add0`); see Build progress.

### Slice 3b — done (`66ffe3054`): graveyard-exile picks after the mana; see Build progress. F6 superseded (questions.md).

### Slice 3c — done (`824cf3d9e`): help taps and delve close 601.2g; see Build progress. The 601.2a-fork absorption was declined (questions.md).

### Slice 4 — done (`93e27c3c9`): entering face at CR 616.1d in `member_question`; see Build progress.

### Slice 5 — done (`c5aa85042`, `b603d80de`): conformance evidence, Academy demo digests and pinned pilot re-recorded for the CR 601.2a cast order; see Handoff Checks Record.


### Slice 6 — done (`c6ec227f9` merge, `e37d813ec` witness, `0fa4e063a` R3/R4, evidence `145c3b2d2`): synced `origin/main` (`88a57c219`); night entry reads `ProspectiveEntry`; spent `Mana` leaves `owed`. See Build progress and Handoff Checks Record.

---

## Cross-Card Synergies & Interaction Checks

1. **Mana-sacrifice feeds graveyard-exile activation (CR 601.2g -> 601.2h, 602.2b):** `Kessig Wolfrider` + 2 lands + ready `Clone` copying `token.sculpture_treasure` + 2 cards in graveyard -> offered at priority; sacrificing `Clone` in 601.2g produces `{R}` and puts the nontoken `Clone` card into the graveyard; 601.2h exiles 3 cards (including `Clone`) as one batch (`CardsLeftGraveyard` once) and puts the Wolf token activation on the stack.
2. **Discard-into-delve vs. forbidden discard-into-mana (CR 601.2g vs 601.2h):**
   - `Teval, Arbiter of Virtue` + 1 `Mountain` + `Thrill of Possibility` + `Hill Giant` (empty GY) -> casts by discarding `Hill Giant` in 601.2h then delving it for `{1}`.
   - `Thrill of Possibility` + `Hill Giant` + `Gray Ogre` with graveyard-exiling mana ability (empty GY) -> **cannot** cast because 601.2g closes before 601.2h discard.
3. **Forage-sacrifice-into-delve, token non-card, and exile redirection (CR 601.2h, 111.8, 702.66):** `Feed the Cycle` + `Teval` + 1 `Swamp` + empty GY casts with a nontoken Food (sacrificed Food lands in GY and delves `{1}`), refuses a `token.food` (CR 111.8: token is not a card and cannot change zones from GY), and refuses a nontoken Food under `ExileIfWouldDie` (redirected to exile).
4. **Flashback stack move + Voltaic Visionary exile links (CR 601.2a, 400.7g–h):** `Think Twice` flashback moves off the graveyard onto `ZoneType::Stack` at 601.2a so no mana ability or delve can see/exile it; casting an exiled card linked to `Voltaic Visionary` retains `CastOrigin` so `ExiledCardPlayed` still triggers Visionary's transform and `SpellOnStack.cast_from == ZoneType::Exile`.
5. **Tap-then-sacrifice & nested mana context parity (CR 601.2g–h, 605.3a):** `Fiend Artisan` + `Llanowar Elves` (601.2g mana tap -> 601.2h sacrifice) and waterbend/convoke + sacrifice (601.2h tap -> 601.2h sacrifice) both succeed; nested `ManaUpfront` during a spell cast projects its own source, cost, and picks with the enclosing spell as caller for both viewers and across native snapshot/restore.
6. **Copy before entering face & CR 614.12 prospective ability-removal / counter-grant (CR 616.1c–d, 702.145):** Daybound entrant with `EntersAsCopy` at night offers `Gray Ogre` (choosing Ogre enters front face up; declining enters `Fearsome Werewolf` with `transforms == 0`; native restore at the copy prompt preserves both); counter-granted daybound re-evaluates CR 616.1d after `EntersWithCounters` and enters transformed; ability-removal static makes `Fearful Villager` enter front face up at night.

---

## Handoff Checks Record

Tested commit `b603d80de` (2026-12-03), extension rebuilt from it and installed.

**Cause of every re-recorded digest:** the spell moves to the stack at CR 601.2a. In a field-by-field diff of the 14 regenerated semantic-kernel traces against base `87905b30c`, commands, action spaces, outcomes and per-game event totals are identical. Each `CastSpell` step's event boundary now includes the hand-to-stack move, which used to land at payment completion. Mid-cast state hashes, 48 pending-choice digests and the final hashes (from stack object allocation order) change with it. The authored-match receipt keeps its 174 commands and identical prompt, offer and event family counts. Its semantic events move between decisions, and the Academy demo labels all replayed unchanged. The pinned pilot replayed the same game. Decision 16, a mana payment with the creature spell now on the stack, moved by 3.7e-5 with an unchanged rank.

| Check | Result |
|---|---|
| `cargo test --test semantic_conformance_tests` | 20 passed (14 frozen cases re-recorded as `evidence-cast-order.json`) |
| `cargo test --test conformance_tests` | 3 passed |
| `cargo test -p managym-cards --test catalog scryfall::` | 10 passed |
| `cargo test -p managym-engine --lib state_edit` | 23 passed |
| nextest observability `every_effect_variant_reaches_the_learning_tokens` | 1 passed |
| `cargo check -p managym --features python` | ok |
| `pytest tests/semantic/test_text_observation.py -k "label or every_observed_field"` | 14 passed |
| `pytest tests/model/test_input_scales.py test_record_coverage.py test_pinned_pilot.py` | 18 passed, pinned pilot re-recorded (`b603d80de`), then 1 passed |
| `pytest tests/academy/test_authored_match_authority.py test_authored_match_parity.py` | passed after `*-cast-order.json` receipts (`RUL5_PARITY_OK commands=174`) |
| `pytest tests/academy/test_learn_evidence.py test_choice_navigation.py test_learn_setup.py` | 30 passed after `refresh_academy_fixtures.py` |
| `scripts/verify_plan.py run` (whole branch, base `87905b30c`) | passed, 430 s (Python 288 passed) |

Deferred to CI: the full Rust suite in debug, Engine Budget (keyword-granting anthems now append `entry_ability_changes` on each board rebuild), Academy UI e2e.

### After Slice 6 (tested `145c3b2d2`, 2026-12-03, extension rebuilt and installed)

**Cause of re-recorded digests:** the merged engine combines the CR 601.2a
stack move with main's state-trigger capture at committed event boundaries.
All 14 semantic-kernel cases keep main's command counts and outcomes
(`evidence-cast-order.json` re-recorded). The authored-match receipt keeps
174 decisions and main's summary; only command receipts, states, semantic
events and two offers' subject incarnations (the spell's stack appearance)
move. The pinned pilot replayed unchanged (no re-record).

| Check | Result |
|---|---|
| `semantic_conformance_tests` + `conformance_tests` | 23 passed |
| card roots vow, tla, tdm, a_c, d_g | 135 + 763 passed |
| `rules_tests`; `managym-engine --lib flow::` | 296; 360 passed |
| `refresh_academy_fixtures.py`; pinned pilot + learn/choice/setup | refreshed; 31 passed |
| `test_authored_match_authority.py` + `_parity.py` | 8 passed (`RUL5_PARITY_OK commands=174`) |
| `scripts/verify_plan.py run --base origin/main` | passed, 519 s (Python 279 passed) |
| Left to CI | full debug Rust suite, Engine Budget, Academy e2e |
