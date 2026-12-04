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

## Review findings (concept review after Slice 7, `a81a52e41`, 2026-12-03)

All five Slice 7 targets met (`scratch/concept-review.page.html`): one router
(`advance_payment`; `complete_announced_payment` has one caller), bending
recorded once in the spend arm, one `Game::sacrifice_feeds_graveyard` site,
`NO_MANA` documented, checks green with no digest re-record. No new Fix-here
findings. Notes only: the spend arm now passes through
`clear_staged_announced_actions()` (no test or digest moved);
`sacrifices_payable` tries each fed count (bounded at real counts 1–2);
chosen-not-made discard on the receipt is truthful if labeled "chosen".

## Review targets

None remaining. The brief's outcome holds: both ordering defects are fixed at
their single engine authorities (M1–M4), every slice is done, and the review
found no mismatch left in the area. Next step: ship-review.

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

### Performance routing, 2026-12-03

**Optimize.** Scope for `engine-measure` is the curated `bench_search` regression and two S1 payments: opening/paying Wolfrider with a graveyard shortfall, and foraging a nontoken Food into delve with Feed the Cycle. The ordinary-payment and night-entry controls scale roughly linearly over the measured range.

Release builds used rustc 1.98.1 on one Apple M4 Max. The candidate engine is `27825e7cd`. The seven sized recipes are in `cba5b08e8`. The stack parent is `fe619c490` (MTG-676) and the last synced main is `88a57c219`.

#### Constructed states

The table reports thousands of retired instructions per operation at sizes 4, 8 and 16. The night rows add size 32. The benchmark feature was enabled. A local copy of the harness read macOS `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions` immediately around the measured layer, excluding setup and fork. The original and counter-reading harnesses returned identical workload digests.

| State | Measured operation | 4 | 8 | 16 | 32 |
|---|---|---:|---:|---:|---:|
| Wolfrider, N Clones and N distinct graveyard cards | Open payment | 178 | 310 | 580 | |
| Wolfrider, N Clones and two graveyard cards | Enumerate priority offers | 919 | 2,044 | 5,382 | |
| Same shortfall | Open payment | 5,131 | 19,279 | 92,480 | |
| Same shortfall | Tap a land during payment | 4,385 | 17,445 | 87,620 | |
| Same shortfall | Pick the first graveyard card after paying mana | 83 | 94 | 115 | |
| Feed the Cycle, Teval, N nontoken Foods and N distinct graveyard cards | Enumerate priority offers | 226 | 294 | 448 | |
| Same Feed board | Cast into the forage choice | 1,370 | 2,687 | 6,960 | |
| Same Feed board | Select a Food and open delve | 671 | 1,436 | 4,152 | |
| Thrill, seven cards in hand, N Mountains | Priority / cast to discard | 24 / 80 | 27 / 91 | 33 / 115 | |
| Altar's Reap, N creatures and N Swamps | Priority / cast to sacrifice | 28 / 105 | 41 / 154 | 66 / 259 | |
| Fearful Villager at night | Resolve the spell | 93 | 111 | 145 | 216 |
| Same entry with a static removing creature abilities | Resolve the spell | 101 | 125 | 172 | 268 |

The shortfall activation rebuilt the layer board **24 / 80 / 288** times. Opening the funded Wolfrider payment took **17 / 29 / 53** witness calls and **12 / 20 / 36** expanded states. Feed's Food pick rebuilt the board **4 / 8 / 16** times while the instructions per pick grew sixfold. Synced main did not offer this Feed cast with one Swamp. Both S2 boards recorded zero witness calls and expanded states at priority, casting and payment. S3 took one board rebuild per resolution on the plain board and two with the static at every size.

Copy Artifact copying a Food token supplied the nontoken Foods. Altar's Reap stands in for the unregistered Village Rites and adds one generic mana to the same sacrifice-and-draw-two workload. The instruction counts include the native step's normal consequences and observation construction.

Reproduce with `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml --` and the following arguments.

| Arguments | BLAKE3 workload digest |
|---|---|
| `wolfrider-payment wolfrider-shortfall feed-delve thrill-payment reap-payment --sizes 4,8,16 --layers actions,step:cast,step:activate,step:choice` | `f67f90cac7a1a79d6385efebb1aab46ad25485f454c032f81da856c26119e8d1` |
| `villager-night villager-night-static --sizes 4,8,16,32 --layers step:resolve` | `676a0ed5f3a4bd80f865c5d898bdcc9f0912f48f07f56b701aff78bd1e325afe` |

#### Curated steps and search

Each row counts the executable's retired instructions with `/usr/bin/time -l`, built in release mode with default features. The full workloads changed behavior on the candidate. The matched rows use the same benchmark code with only the seed set or decision count narrowed.

| Workload | Stack parent | Synced main | Candidate | vs. parent | vs. main |
|---|---:|---:|---:|---:|---:|
| `bench_steps`, 512 games | 36,168,204,098 | 35,812,364,640 | 36,354,093,606 | +0.51% | +1.51% |
| `bench_steps`, 499 matching games | 35,235,091,836 | 34,853,980,006 | 35,509,186,239 | +0.78% | +1.88% |
| `bench_search`, seeds 1–3, 40 decisions each | 631,598,083,188 | 639,015,865,107 | 686,815,549,493 | +8.74% | +7.48% |
| `bench_search`, seed 1, first four decisions | 29,962,911,579 | 30,269,195,071 | 31,097,110,116 | **+3.79%** | **+2.74%** |

| Full workload | Stack parent and synced main digest | Candidate digest |
|---|---:|---:|
| Steps | 14376018159429316568 | 14244426205035033196 |
| Search seed 1 | 10922039126271956452 | 5488152014889462761 |
| Search seed 2 | 8584956419611041454 | 6357267467524564995 |
| Search seed 3 | 2451713630975542384 | 10861175903552983745 |

The full step counts were 117,146 on both bases and 116,980 on the candidate. All 512 games finished. The 499 games with equal individual action/result digests and step counts gave the same combined digest `13008220047611024992` and 114,052 steps on all three builds. To reproduce, omit seeds 0, 59, 160, 178, 196, 248, 271, 303, 341, 355, 371, 483 and 496 from the default range.

The matched search prefix used the full 16 worlds × 4 rollouts and 2,000-step cap. All three builds produced 768 simulations, zero cap hits and score digest `1444c9457215e5632ba1cad00fd27c63018945546abed2bfc9bd9c536c4eda4d`. Across all seeds, 42 of 120 decisions also matched on the preceding action-count/choice path and current result digest. Those calls covered 7,616 simulations and used 263,970,814,188 instructions on the stack parent and 273,140,709,862 on the candidate (+3.47%). This confirms a search regression on matching outputs. The full-run difference also includes changed trajectories.

#### Release timings and CPU profiles, 2026-12-03

The engine and curated harness at `cbd2219dd` match the candidate measured above. A fresh pass compared the recorded stack parent `fe619c490` on the same M4 Max. Each timing covers the complete example process after `cargo build --release --locked --manifest-path managym/Cargo.toml --example bench_steps --example bench_search`, with default features.

| CI workload | Parent wall | Candidate wall | Parent retired instructions | Candidate retired instructions | Change |
|---|---:|---:|---:|---:|---:|
| Steps, 512 games | 5.33 s | 6.47 s | 36,180,102,498 | 36,379,458,955 | +0.55% |
| Search, seeds 1–3 × 40 decisions | 93.84 s | 66.04 s | 631,484,005,960 | 686,565,970,704 | +8.72% |

Both builds reproduced all four of their recorded digests. The one-minute load average was 18.78 at the start. The candidate finished search sooner despite retiring more instructions. The matched 768-simulation prefix and the 42 matching decisions above are the comparisons for per-decision overhead. Different rollout paths can yield the same outer score and action count.

For CPU stacks, the macOS `sample` attempts produced no report. A temporary in-process Mach sampler collected the running main thread's PC and frame chain at jittered intervals and symbolized them against each release executable. The same prefix produced 1,042 stack samples on the parent and 807 on the candidate, with matching scores. Priority enumeration appeared in 286/1,042 and 202/807 samples respectively, layer-board reads in 201 and 162, and spell pricing (`payable_spell_cost`) in 74 and 52. These inclusive counts overlap. General priority enumeration and layer evaluation are existing costs for `engine-performance`.

The two `bench_states` commands covering all seven shapes reproduced their recorded digests. On the Wolfrider shortfall, 46 of 56 running-thread samples included `CoupledSearch::fund_upfront`. Eighteen showed at least seven nested calls to that function. The stack passes through the candidate mana ability, its cost and its output choice before testing the remaining payment. On Feed, the short sample captured both `forage_objects → sacrifice_payment_choices` and coupled delve search. To resolve individual operations, a temporary probe counted function entries inside the first measured native step, excluding construction, selection of the checkpoint and digest generation.

| Native operation and counted function | 4 | 8 | 16 |
|---|---:|---:|---:|
| Open Wolfrider, `fund_upfront` | 24 | 80 | 288 |
| Open Wolfrider, `pure_payment_model` | 94 | 274 | 922 |
| Tap a Swamp during Wolfrider payment, `fund_upfront` | 20 | 72 | 272 |
| Cast Feed to the forage prompt, `pay_helped` | 12 | 20 | 36 |
| Choose a Food, `sacrifices_payable` | 4 | 8 | 16 |
| Choose a Food, `compute_board` | 4 | 8 | 16 |

Opening Wolfrider produced the same number of upfront payments and layer rebuilds at each size. Feed's Food choice runs `forage_objects` to validate the choice and `delve_payment_objects` to offer the next one. At size 16 each ran once, and the latter initiated a coupled proof for each graveyard candidate. The 4/8/16 instruction curves above include the cost of those proofs on growing boards.

Two temporary probes tested those explanations at sizes 4/8/16:

- On Wolfrider's board, trying red first in the internal output search cut upfront payments **24/80/288 → 6/10/18** and pure payment model constructions **94/274/922 → 22/34/58** when opening the activation. The experiment isolates output order. Slice 8 derives the preference from the unpaid pips.
- On Feed's board, treating the unconditional `SpellsHave(Delve)` grant as independent of a graveyard exile cut layer rebuilds **17/25/41 → 7/7/7** during casting and **4/8/16 → 0/0/0** when choosing a Food. Checking each selected Food still called `sacrifices_payable` 4/8/16 times.

Across the two probes, the combined SHA-256 of `bench_states --recipes wolfrider-shortfall feed-delve --sizes 4,8,16` was identical before and after (`6286dc2a1a3bf92726c4514fa655cade1b158e948c2ed5c32bbdafc8deffc9e0`). That covers observations, continuations and captures at the constructed checkpoints. The work-inclusive step digest changed. The counters establish attribution on these boards. Implementation still needs the per-action and replay checks below.

On the matched search prefix, a call-count probe recorded 407,542 candidate spell-pricing queries and 575,374 calls to `cost_obligations`. The branch copies or recalculates a mana cost in up to four places when accounting for cards that may join the graveyard. A diagnostic build borrowed the original cost at those sites whenever the reduction was zero. Both arms used the same candidate revision, prefix harness and release flags, with instruction probes removed. Retired instructions fell from **31,046,068,436 to 30,848,821,004** (197.25M, **0.64%**). Both returned the recorded 768 simulations, zero cap hits and the same 256-bit score digest. This isolates part of the matched search regression. The same call-count probe saw 353,221 board rebuilds on synced main and 369,765 on the candidate. The early stack move changes the state before payment. Attribution of the extra rebuilds remains open.

#### Wolfrider payment search, Slice 8

Pass base `c640713e2`, implementation `1a08e6a4c`. The profile predicted that a producing Clone could pay the missing red pip before the search tried sacrificing another Clone. On boards with 4/8/16 Clones, opening the payment rebuilt the layer board **6/10/18** times (base **24/80/288**). Tapping the first Swamp took **5/9/17** rebuilds (base **20/72/272**).

| Native operation | Base instructions, millions (4 / 8 / 16) | Slice 8 instructions, millions (4 / 8 / 16) |
|---|---:|---:|
| Shortfall, enumerate priority offers | 0.92 / 2.04 / 5.38 | 0.92 / 2.05 / 5.56 |
| Shortfall, open payment | 5.13 / 19.28 / 92.48 | 1.41 / 3.11 / 7.48 |
| Shortfall, tap the first Swamp | 4.39 / 17.45 / 87.62 | 1.26 / 2.86 / 7.54 |
| Funded, open payment | 0.18 / 0.31 / 0.58 | 0.18 / 0.31 / 0.58 |

The base column uses the recorded per-operation measurements above. Both harnesses read macOS process instructions around the native operation. The 8-to-16 increase for opening payment fell from 73.20M to 4.38M. Priority still computes the canonical first witness. The preference applies to Boolean queries for a specific source or mode. Restricted mana counts only for a purpose it can pay. Debug builds check the Boolean result against a canonical search on the same candidate.

Fresh default-feature release executables on the same M4 Max gave the following full-workload results. The 512 games retained 116,980 steps and the three search seeds retained every action count, simulation count, score digest and zero cap hits. The improvement is specific to Wolfrider payment.

| Workload | Base instructions | Slice 8 instructions | Base / Slice 8 wall |
|---|---:|---:|---:|
| Steps | 36,358,755,884 | 36,330,805,664 (−0.08%) | 6.87 / 8.47 s |
| Search | 686,714,178,915 | 686,900,148,861 (+0.03%) | 79.52 / 73.35 s |

Both release `bench_states` commands above reproduced all 68 per-operation witness digests, resulting states and combined digests. The ordered observation, continuation and decision-capture records for `--recipes wolfrider-shortfall --sizes 4,8,16` matched byte-for-byte (SHA-256 `396c1623a5a5b62c344ab768f12952031fc53cdb38957cc3c53ad4defd162f1d`). The native card test checks all five colors in order when a second Treasure can supply red, rejection when neither sacrifice supplies a graveyard card, and the three exiles in the paid receipt after replay from a snapshot.

Debug checks passed with two build jobs. The two Wolfrider tests took 4.46 s, the 27 payment and layer checks took 61.39 s, the five `bench_states` and `bench_layers` self-tests took 54.58 s, and `cargo check -p managym-cards` took 7.23 s. Times include builds. The pass verifier against `c640713e2` passed in 341.578 s at `1a08e6a4c` (2,385 Rust tests and 218 Python tests).

#### Feed the Cycle payment, Slice 9

Pass base `c535fcafe`, implementation `35516101d`. With Teval, one Swamp, N nontoken Foods and N graveyard cards, reserving the final Food now checks the remaining cost directly. Opening delve takes one exact exile on this board. The engine still checks each card separately when a payment rule can distinguish it.

| Native operation | Base instructions, millions (4 / 8 / 16) | Slice 9 instructions, millions (4 / 8 / 16) |
|---|---:|---:|
| Cast Feed to the forage choice | 1.395 / 2.721 / 7.019 | 1.362 / 2.508 / 5.759 |
| Choose the first Food and open delve | 0.678 / 1.445 / 4.165 | 0.497 / 0.829 / 1.719 |

The Food choice rebuilt the layer board **1 / 1 / 1** times (base **4 / 8 / 16**). Casting still took **17 / 25 / 41** rebuilds. The per-operation instruction probe counted just the native step on a fork. All seven sized recipes retained their combined digests and all 68 per-operation witness digests. The nine Feed checkpoint observations, continuations and captures matched byte-for-byte (SHA-256 `2165e67ed8621994f2b2f3adb0998c2991d4641d8578564d0bb7291954fe0ed3`). A separate comparison stepped every offered Food and each subsequent delve choice, including the sacrificed Food. All 102 records of actions, resulting states and next offers matched (SHA-256 `e2d775de37bd4b84241bbbffff0f5844412f900caa95c8e7f12bb1b0c2ac9817`).

The Feed card test covers an owned Food, an opponent-owned Food under the payer's control, and a Food redirected to exile. Only the first supplies its own delve card. The layer-dependent improvise test offers a Forest for delve while withholding the graveyard creature that keeps an untapped helper an artifact. After the helper pays its pip, the creature is offered too.

| Default-feature release workload | Base instructions | Slice 9 instructions | Base / Slice 9 wall |
|---|---:|---:|---:|
| 512 games, 116,980 steps | 36,270,618,222 | 36,618,274,634 (+0.96%) | 2.94 / 3.03 s |
| Three search seeds, 40 decisions each | 686,678,075,315 | 696,659,963,867 (+1.45%) | 44.05 / 51.59 s |

Both runs retained their step and score digests, action counts, simulation counts and zero cap hits. A second build restored the original order of the fixed-source board checks. It used 36,627,120,739 instructions for steps and 696,477,609,083 for search with the same behavior. That experiment was discarded. The speedup is specific to Feed payment; the cause of the additional curated search and step work remains open.

Debug checks passed with two build jobs. The three Feed tests took 50.96 s, the 24 coupled-board tests took 89.89 s, the 14 layer-cache and fixed-source payment tests took 56.80 s, and the five benchmark example self-tests took 81.89 s. Times include builds. The cards crate check passed in 0.08 s. The verifier against `c535fcafe` passed at `35516101d` in 246.376 s (2,386 Rust tests and 218 Python tests).

#### Delve arrival credit, Slice 10

Pass base `501dc7c7d` has the same engine as `35516101d`. Four affordability checks now borrow the priced cost when arriving cards pay no generic mana. Potential discards, proposed sacrifices and costs already chosen still receive credit at their original points. A coupled obligation takes ownership of a reduced cost when it needs to retain it.

| Release workload | Slice 9 instructions | Slice 10 instructions | Change | Base / Slice 10 wall |
|---|---:|---:|---:|---:|
| Seed 1, first four search decisions | 31,452,364,459 | 31,287,675,788 | −0.52% | 2.37 / 5.73 s |
| 512 games, 116,980 steps | 36,597,955,417 | 36,492,006,216 | −0.29% | 2.70 / 4.65 s |
| Three search seeds, 40 decisions each | 696,408,519,043 | 693,146,038,047 | −0.47% | 44.50 / 69.54 s |

The prefix used 164.7M fewer instructions against the 197.3M reduction in the earlier diagnostic. Both builds produced 768 simulations, zero cap hits and score digest `1444c9457215e5632ba1cad00fd27c63018945546abed2bfc9bd9c536c4eda4d`. The two default-feature release builds used the same CI examples. The temporary prefix example changed only the seed list and decision count. All 512 games finished with the recorded step digest. All three full search score digests, action counts and simulation counts matched. Wall time increased on all three workloads.

Full search remains 0.94% above the recorded pre-Slice 9 run (686,678,075,315 instructions). The matched prefix remains 4.42% above the recorded stack parent. The residual cost has no attribution from this experiment.

All 68 operations across the seven sized recipes matched on work counters, witness digests and both combined digests. Thrill and Altar's Reap each recorded zero witness calls and zero expanded states on all nine operations at sizes 4, 8 and 16.

The 44 directed debug checks passed in 103.03 s including compilation. These covered borrowing and positive credit, the coupled payment and fixed-source oracles, layer-cache checks, and the benchmark self-tests. The pass verifier against `501dc7c7d` passed at `06360eab9` in 385.084 s (2,386 Rust and 218 Python tests), including Teval/Thrill, Feed, flashback, Bargain and Fiend Artisan. The separate Thrill negative with a graveyard-exiling mana ability still has no representable fixture, as recorded under Slice 3c. The full debug suite and CI Engine Budget remain with CI.

#### Performance review after Slice 10 — iterate

The three planned changes delivered their measured local gains. At size 16, opening Wolfrider fell from 92.48M to 7.49M retired instructions, and choosing a Food fell from 4.17M to 1.71M. Borrowing the unchanged cost saved 0.52% on the matched search prefix against Slice 9. Two costs remain on the branch.

**Curated games.** A fresh comparison on the M4 Max used stack parent `fe619c490` and checkout `bc696715c`, whose engine tree is identical to `06360eab9`. The CI example sources and curated setup match on both revisions. Both executables used rustc 1.98.1, release defaults and no benchmark instrumentation. The table gives process instructions from `/usr/bin/time -l`. The one-minute load average was 11.44 before the comparison.

| Workload | Parent instructions | Candidate instructions | Change | Wall seconds, parent / candidate |
|---|---:|---:|---:|---:|
| 499 games with matching action and result digests | 35,177,923,712 | 35,627,178,725 | +1.28% | 2.53 / 2.52 |
| Seed 1, four matching search decisions | 29,920,547,990 | 31,232,025,940 | +4.38% | 2.26 / 1.86 |
| All 512 games | 36,159,247,902 | 36,480,994,150 | +0.89% | 2.77 / 2.89 |
| All 120 search decisions | 631,171,496,108 | 693,269,497,475 | +9.84% | 41.01 / 49.64 |

The matched games reproduced 114,052 steps and digest `13008220047611024992`. The search prefix reproduced offers of 2/2/6/2 actions, 768 simulations, zero cap hits and the recorded `1444c945…` score digest. Both full runs reproduced their respective four digests above. The rules change altered trajectories on the full workloads, so only the two matched rows support a per-workload regression.

A separate CPU-time sampling run reproduced both matched results. Layer-board construction appeared in 159/1,608 parent and 307/2,475 candidate search samples. Of those, 50 and 142 respectively included `sync_day_night`. In the matched games, construction appeared in 90/1,834 and 91/1,583 samples. These inclusive stacks identify where to count rebuilds around announcement and payment. They do not establish how much of the instruction difference those rebuilds explain. General layer evaluation and priority enumeration remain `engine-performance` follow-ups.

**Large payments.** A temporary copy of `bench_states` read retired instructions immediately around the first native operation, excluding setup and fork. Both the counter reader and the allocation run produced digest `d5b5ce64e606c7bb64b64ff72b0e39137da5f2490bdde27d4781c969d408a5c5` for the two recipes at 4/8/16/32/64. At 64 Clones the fixture gave priority to seat 1 and offered only pass, so the Wolfrider comparison ends at 32.

| Native operation, millions of instructions | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| Enumerate Wolfrider shortfall at priority | 2.07 | 5.59 | 17.03 | — |
| Open Wolfrider payment | 3.11 | 7.49 | 23.81 | — |
| Tap the first Swamp during payment | 2.86 | 7.54 | 23.42 | — |
| Cast Feed to the forage choice | 2.49 | 5.67 | 15.68 | 51.26 |
| Choose a Food and open delve | 0.82 | 1.71 | 4.30 | 13.06 |

Doubling from 32 to 64 Foods raised casting allocations from 6.13 MB to 19.97 MB and board rebuilds from 73 to 137. Choosing a Food rebuilt the board once at each size, yet allocations grew from 1.69 MB to 5.49 MB. The original seven recipes reproduced both combined digests. Twelve directed debug tests passed, covering ownership and redirection, layer-dependent improvise, cost borrowing, Wolfrider replay, and night entry across copying, ability removal, counters and restore. Full debug, CI Engine Budget and Academy e2e remain deferred to CI.

#### Feed the Cycle, Slice 11

The pass began at `a6397c01b`. Sharing a Boolean payment answer across Foods with the same delve credit preserved the player-visible branches, but removed canonical witness requests. At 64 Foods it reduced the cast from 68 plans to five, changed the witness digest and still rebuilt the layer board 137 times. That implementation was discarded.

Commit `4ad81c379` keeps the exact payment question for every Food. The saving comes while testing the additional black mana option. Once the first delve exile fails, the search can reuse that failure for the remaining graveyard cards when only this cost remains and the current board cannot distinguish the cards. The search retains the first successful witness in graveyard order. Debug builds check each skipped exile. A constructed cast costing {1}{R} requires the second card: exiling a Forest leaves the only helper colorless, while exiling a Gray Ogre restores red for convoke.

| Native operation, millions of retired instructions | 16, base / slice | 32, base / slice | 64, base / slice |
|---|---:|---:|---:|
| Cast Feed to the forage choice | 5.79 / 2.55 | 15.86 / 5.55 | 50.73 / 15.11 |
| Select a Food and open delve | 1.74 / 1.74 | 4.35 / 4.34 | 12.96 / 13.04 |

Casting rebuilt the board **11 times** at every size from 4 to 64. The base rebuilt it **17 / 25 / 41 / 73 / 137** times. At 64, cast allocations fell from 19.97 MB to 6.28 MB and both builds requested 68 plans. The size probe used the benchmark feature and counted instructions immediately around the native operation on a fork. Size 32 to 64 still costs 2.72× more to cast. Selecting a Food still revalidates all candidates.

Every canonical Food and every following action was stepped from its own fork at sizes 4, 8, 16, 32 and 64. The 10 Food steps and 140 replies matched on ordered offers, resulting states, acting-player observations and decision captures (combined branch records SHA-256 `4332408cf8adb8c2a767bc6a412dfaca5e27f68c351e53c5fe61325b5410526b`). Expanding the action aliases recovered all N physical Foods at each size and all N graveyard cards plus the sacrificed Food for both choices. All 15 checkpoint observation, continuation and capture records matched byte-for-byte (SHA-256 `a93627589996a024c783db6e77f279b645128cd4fca46d929eb1bbdd3231d5c9`). The seven original recipes matched all 68 ordered witness digests and both combined digests. The five-size Feed curve also retained its combined digest, `3f64fdb013bbb7c7d75a827a62ad4c7f3e9d4c419e81aae472940b8c63eddf54`.

| Default-feature release workload | Base instructions | Slice instructions | Change | Base / slice wall, s |
|---|---:|---:|---:|---:|
| Matched 499 games | 35,626,875,138 | 35,299,799,264 | −0.92% | 2.55 / 2.53 |
| Matched four search decisions | 31,265,402,218 | 30,848,153,471 | −1.33% | 2.22 / 2.20 |
| All 512 games | 36,490,059,328 | 36,151,375,577 | −0.93% | 2.73 / 2.56 |
| All 120 search decisions | 693,125,243,062 | 683,258,324,767 | −1.42% | 47.71 / 39.98 |

All curated action counts, digests, simulation counts and cap counts matched the pass base. Compared with the recorded stack-parent controls above, the matched games remain 0.35% higher and the search prefix 3.10% higher. These comparisons do not attribute the residual to forage. Review can use `sacrifice_payment_choices` in `flow/mana.rs` to investigate the remaining per-Food work; any reuse there must preserve the ordered witnesses. Wolfrider and the matched curated search remain open for attribution.

The directed debug run passed 39 coupled-payment, fixed-source and layer-cache tests in 0.94 s, three Feed the Cycle tests in 40.91 s and four benchmark self-tests in 45.93 s, including builds. The pass verifier against `a6397c01b` passed at `4ad81c379` in 182.746 s with 2,386 Rust and 218 Python tests. The full debug suite, CI Engine Budget and Academy end-to-end checks remain with CI.

#### Performance review after Slice 11 — iterate

Slice 11 removed the repeated failed delve exiles during a Feed cast. At 64 Foods the cast fell from 50.73M to 15.11M instructions and from 137 to 11 board rebuilds, preserving all 68 witness requests. Sharing one Boolean answer across Foods lost witnesses in the preceding experiment. Selecting a Food still grows from 4.30M to 12.89M instructions when the board doubles from 32 to 64. Both measurements here used the native step on a fork with CPU sampling disabled.

**Curated comparison.** Fresh default-feature release builds from stack parent `fe619c490` and candidate `8a8513be4` ran on the same M4 Max with rustc 1.98.1 and identical benchmark sources. The candidate's `managym` tree matches the tested Slice 11 commit `4ad81c379`. Load average was 29.37 at the start. Instructions below cover the uninstrumented example process.

| Workload | Parent / candidate, billion instructions | Change | Parent / candidate, seconds |
|---|---:|---:|---:|
| 499 matched games | 35.358 / 35.364 | +0.02% | 3.80 / 5.90 |
| Four matched search decisions | 30.113 / 30.993 | +2.92% | 2.67 / 3.14 |
| All 512 games | 36.224 / 36.202 | −0.06% | 6.17 / 6.79 |
| All 120 search decisions | 632.689 / 685.770 | +8.39% | 136.56 / 65.23 |

Reversing run order gave +0.32% on the matched games and +3.07% on the matched search. Both runs reproduced 114,052 steps and digest `13008220047611024992`, and 768 simulations with zero cap hits and the recorded `1444c945…` score digest. Each full run reproduced its revision's four digests. The rules change alters full-game trajectories, so the shorter candidate search time cannot establish a speedup. In separate CPU profiles of the matched prefix, 82/2,434 parent samples and 115/2,294 candidate samples included board construction under `sync_day_night`. Neither profile sampled forage. The share of the search overhead caused by announcement-time rebuilds remains unknown. General layer evaluation stays with `engine-performance`.

**Remaining payment work.** A temporary `bench_states` driver sampled the main thread during 1,200 repetitions of each native operation, starting each repetition from a fresh fork of the same checkpoint. The profiled rows matched the stock driver's outputs, work counters and digests. At 64 Foods, `forage_objects` appeared in 908/1,490 cast samples and 781/1,186 Food-selection samples. Selecting a Food put 690 samples in `announced_cost_payable`. Of the selection samples, 211 included both `sacrifice_payment_choices` and a game clone, and 168 included that choice and `pure_payment_model`. Only one included board construction. These inclusive counts overlap. On Wolfrider, opening payment grew from 7.59M to 23.30M instructions from 16 to 32 Clones. At 32, 1,955/2,313 opening samples included `fund_upfront`. The color-order change reduced the earlier cost, but offering each sacrificing source still requires substantial work.

**Next pass.** In `managym/src/flow/mana.rs` and `managym/src/flow/mana/coupled.rs`, test whether the existing pure payment solver can produce the same first witness from each Food's reserved model before cloning the game. Target the case where the Food's own delve credit covers the last generic pip and invariant taps cover the rest. Keep the coupled search for cases that need a state change. Compare cast and selection at 16/32/64 using `managym/examples/bench_states.rs`. Preserve the 68 cast and 66 selection witness requests at 64, their ordered digests, every physical choice and the layer-dependent counterexample. Recheck the matched curated controls separately.

The stock driver reproduced all three recorded payment, entry and five-size Feed digests. Thirteen directed debug tests passed, including the second-card convoke witness, Food ownership and redirection, Wolfrider replay and night-entry restore. Full debug, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Feed the Cycle, Slice 12

At `c23e62239`, the reserved sources supply the coupled search's first witness directly when delve has no generic pip left and fixed taps cover the remaining cost. Each Food still asks its own payment question. A debug comparison checks every successful shortcut against the native witness. The new two-Forest test shows the first Forest can tap before being sacrificed, while reserving its tap moves the witness to the second Forest.

The pass base was `bdc85bd32`. The five-size benchmark counted retired instructions around the native step on the same M4 Max and excluded the fork used to set up each sample. These counts include the allocation probe in both builds.

| Native operation, millions of instructions | 16 Foods, base / slice | 32 Foods, base / slice | 64 Foods, base / slice |
|---|---:|---:|---:|
| Cast Feed and offer forage | 2.55 / 1.68 | 5.55 / 2.87 | 15.09 / 5.70 |
| Choose a Food and offer delve | 1.74 / 0.82 | 4.34 / 1.56 | 13.04 / 3.45 |

At 64, casting requested 68 witnesses (digest `13581909037678027772`) and allocated 1.52 MB, down from 6.28 MB. Selection requested 66 (digest `10075843468334607680`) and allocated 0.67 MB, down from 5.49 MB. Doubling from 32 to 64 took 1.99× the instructions to cast and 2.21× to select. The cast and selection rebuilt the layer board 11 times and once respectively, as on the base.

At 4, 8, 16, 32 and 64 Foods, a temporary copy of `bench_states` replayed every offered Food and every immediate reply from a separate fork. Ordered offers, physical aliases, state digests, acting-player observations and decision captures matched on every branch. The SHA-256 of the five branch-digest lines was `f78c9a15836e54a2df6ccaaa0b2ca8ef07e7deac18c335e7793afe08dfca64e8`. The 15 checkpoint records reproduced `a9362758…`. All 20 five-size Feed rows and all 68 rows across the seven original recipes matched their base witness counts, ordered witness digests, outputs and combined digests.

| Default-feature release workload | Base / slice, billion retired instructions | Change | Base / slice wall, s |
|---|---:|---:|---:|
| 499 matched games | 35.293 / 35.317 | +0.07% | 2.60 / 4.28 |
| Four matched search decisions | 30.848 / 30.877 | +0.09% | 2.29 / 3.82 |
| All 512 games | 36.139 / 36.177 | +0.11% | 2.65 / 4.85 |
| All 120 search decisions | 683.167 / 683.775 | +0.09% | 40.43 / 87.83 |

The matched search produced 768 simulations, zero cap hits and the recorded `1444c945…` score digest. All four comparisons reproduced their pass-base behavior. This slice buys the measured Food saving. The previous matched search excess against stack parent `fe619c490` remains for performance review, along with Wolfrider's `fund_upfront` cost at 32 Clones. The stack parent was last measured in the preceding review. The final candidate search overlapped a debug build on this shared host, which limits the wall-time comparison.

Forty directed debug tests covering payment and layer-cache oracles passed in 64.97 s including compilation. The four debug `bench_states` self-tests passed in 49.79 s. The pass verifier against `bdc85bd32` passed in 278.588 s at engine commit `c23e62239` (2,386 Rust and 218 Python tests). Full debug, CI Engine Budget and Academy end-to-end checks remain with CI.

#### Performance review after Slice 12 — iterate

The preceding pass tested whether each Food's reserved fixed sources could produce its own first payment witness before forking. At 64 Foods the pass reduced casting from 15.09M to 5.70M retired instructions and selection from 13.04M to 3.45M. The stock driver reproduced the payment and entry digests across all 68 rows, plus the five-size Feed digest. At 64 it still requested 68 cast witnesses and 66 selection witnesses, with their recorded ordered digests. The pass's fork comparison covered physical aliases, observations and decision captures for every Food and immediate reply. A fresh instruction reading around the native step gave 2.84M / 5.67M for casting and 1.55M / 3.45M for selection at 32 / 64 Foods. Selection still grew 2.22× on the last doubling. At 64 Foods, 64 of 143 selection samples included `forage_objects` and one included board construction.

**Wolfrider.** Opening the shortfall payment at 8 / 16 / 32 Clones took 3.11M / 7.48M / 23.89M instructions. Tapping the first Swamp rose from 7.53M to 23.48M on the last doubling. A separate CPU profile sampled only the opening native step, repeated 450 times from independent forks at 32. Of 691 running-thread samples, 449 included `fund_upfront`, 302 included `pure_payment_model`, and 298 of those model samples came through `CoupledSearch::visit`. These counts overlap. The profiled driver reproduced the stock opening witness digest `3770223806587116205`, 34 board rebuilds and combined digest `dd70b5bc…`. In `CoupledSearch::expand`, source preparation precedes the suspended-decision match. A mana output choice uses the pool and obligations directly. When no counted taps remain and the pool covers the fee, the search can try native completion before inspecting sources.

**Curated controls.** Stack parent `fe619c490` and candidate `1f7606f99` ran on the same M4 Max with rustc 1.98.1, independent default-feature release builds and identical curated example sources. Candidate engine tree `3c51be5ab` matches Slice 12 at `c23e62239`. A shared Cargo target initially reused the parent executable. The measurements below come from distinct binaries built in separate targets. Each full run reproduced its revision's four recorded digests. The changed full trajectories limit per-workload comparisons to the matched rows.

| Workload | Parent / candidate, billion retired instructions | Change | Parent / candidate wall, s |
|---|---:|---:|---:|
| 499 matched games | 35.147 / 35.302 | +0.44% | 2.12 / 2.31 |
| Four matched search decisions | 29.890 / 30.862 | +3.25% | 1.76 / 2.00 |
| All 512 games | 36.134 / 36.153 | +0.05% | 2.19 / 2.66 |
| All 120 search decisions | 631.232 / 683.418 | +8.27% | 47.72 / 52.28 |

The matched games reproduced 114,052 steps and digest `13008220047611024992`. Reversing run order put the matched search at +3.01% instructions. Both orders and both CPU profiles reproduced 768 simulations, zero cap hits and score digest `1444c945…`. Equal outer scores leave the internal rollout paths unverified. Board construction appeared in 45/310 parent and 59/296 candidate samples, including 23 and 27 under `sync_day_night`. Neither profile sampled forage or `fund_upfront`. The matched search cost persists; the profiles do not isolate its cause. General layer evaluation and priority enumeration remain `engine-performance` follow-ups.

**Next pass.** In `managym/src/flow/mana/coupled.rs`, test moving source preparation below the suspended decisions that can finish without reading sources. Retain the reserved model for counted taps, unfunded fees and any failed fee completion that can still be funded another way. Measure opening Wolfrider and tapping the first Swamp with `wolfrider-shortfall` in `managym/examples/bench_states.rs` at 8 / 16 / 32 Clones. Compare the full offers, ordered witnesses, observations and snapshot continuations, including all legal mana colors and the negative graveyard shortfall. Recheck the matched search separately. The expected saving is local to payment search.

Directed debug checks passed for 26 coupled-board tests, three Feed tests, two Wolfrider tests, ten night-entry and related VOW tests, and four benchmark self-tests. Full debug, CI Engine Budget and Academy end-to-end checks remain deferred to CI.

#### Wolfrider source preparation, Slice 13

Pass base `fd64b4f93`. The coupled search prepares reserved sources when a counted tap needs candidates or when it must search for a way to pay. Output choices, replacement orders and successful payments from the pool can finish first. If spending the pool would strand a later cost, the search still tries another source for the fee.

| Wolfrider shortfall, millions of retired instructions | 8 Clones, base / slice | 16 Clones, base / slice | 32 Clones, base / slice |
|---|---:|---:|---:|
| Enumerate priority | 2.17 / 1.84 | 5.61 / 4.33 | 17.13 / 12.41 |
| Open payment | 3.14 / 2.41 | 7.62 / 5.17 | 23.94 / 14.37 |
| Tap the first Swamp | 2.88 / 2.26 | 7.59 / 5.20 | 23.62 / 14.38 |

The same temporary `bench_states` driver read process instructions immediately around each native operation with allocation counting enabled. At 32 Clones, opening allocated 5.94 MB (base 8.32 MB) and rebuilt the layer board 34 times in both arms. Tapping the Swamp allocated 5.80 MB (base 8.11 MB) and rebuilt it 33 times. The opening and tap witness digests were `3770223806587116205` and `9610718741830491797` in both arms. Opening still grew 2.78× from 16 to 32.

At each size, separate forks took both published payment actions and all seven immediate replies, including the five mana colors. Ordered next offers, state digests, acting-player observations and captures matched on every branch. The nine checkpoint observations, continuations and captures matched byte-for-byte (SHA-256 `ba687ce436be85988eaae50f11a7ec72b3d2e82f81ac2b600da417939e8e0bdb`). All 15 Wolfrider rows and all 68 original payment and entry rows matched on outputs, witness counts, ordered witness digests and combined digests.

| Default-feature release workload | Base / slice, billion retired instructions | Base / slice wall, s |
|---|---:|---:|
| Four matched search decisions | 30.865 / 30.862 | 2.31 / 2.29 |
| All 512 games | 36.155 / 36.180 | 2.65 / 2.78 |
| All 120 search decisions | 683.439 / 683.502 | 40.79 / 45.22 |

The four-decision prefix retained 768 simulations, zero cap hits and score digest `1444c945…`. Full steps and search reproduced their pass-base counts and digests. The previous stack-parent reading was 29.890B instructions for the prefix. This pass measured its own base and candidate on the same M4 Max. The source of the branch's matched search excess remains open.

At `1dee2f0c6`, 41 directed payment and layer checks passed in 60.23 s including compilation. The new test pays a generic activation fee from a Forest and preserves floating red for the enclosing payment. Both Wolfrider tests passed in 46.20 s, including the redirected-sacrifice negative, five colors and snapshot replay through the paid receipt. Four debug `bench_states` self-tests passed in 66.18 s. The pass verifier against `fd64b4f93` passed in 192.777 s (2,386 Rust and 218 Python tests). Full debug, CI Engine Budget and Academy end-to-end checks remain with CI.

#### Performance review after Slice 13 — iterate

Deferring reserved-source preparation delivered the local saving forecast in pass 3. At 32 Clones the preceding pass reduced opening Wolfrider from 23.94M to 14.37M instructions and the first Swamp tap from 23.62M to 14.38M. This review reproduced both candidate counts, all 68 payment and entry rows' combined digests, and the nine Wolfrider checkpoint records' SHA-256 (`ba687ce4…`). The preceding pass also compared both published actions and all seven immediate replies at each size. The full-game and search costs were essentially flat against the pass base.

**Curated release comparison.** Stack parent `fe619c490` and reviewed checkout `fd9a237fd` (engine `1dee2f0c6`) used separate target directories on one M4 Max, rustc 1.98.1, locked release builds and default features. The CI example and curated setup sources match. Instructions come from uninstrumented processes. Wall time varied with other work on the host.

| Workload | Parent / candidate, billion retired instructions | Change | Wall seconds, parent / candidate |
|---|---:|---:|---:|
| 499 matched games | 35.224 / 35.357 | +0.38% | 7.58 / 8.21 |
| Four matched search decisions | 29.926 / 30.871 | +3.16% | 6.09 / 3.79 |
| All 512 games | 36.168 / 36.167 | <0.01% | 5.00 / 6.06 |
| All 120 search decisions | 631.185 / 683.497 | +8.29% | 39.45 / 40.40 |

Both full runs reproduced their respective four recorded digests. The rules correction changes some trajectories in both full workloads. The matched games retained 114,052 steps and digest `13008220047611024992`. Running the four-decision search in reverse order gave +3.15% instructions. Both orders and the separate CPU profiles retained 768 simulations, zero cap hits and the full `1444c945…` score digest.

**Inside the search rollouts.** A temporary driver hashed each serialized native action space, including its focus and player, and each sampled index in `Game::random_playout`. It paired playouts by their order within decision, world, root action and rollout. All 768 winners matched. Exactly 761 pairs also matched on their complete post-root offer/choice trace and step count (180,587 native decisions). The other seven pairs are excluded from the following attribution. The counter reads bracketed each native step, excluding trace serialization, the initial root action and world construction. Both diagnostic builds reproduced the uninstrumented outer scores.

On these 761 pairs, summed step instructions rose from 30.621B to 31.489B. The 19,140 cast steps rose from 3.222B to 3.854B (+19.6%), accounting for 633M of the 868M net increase. Payment-confirmation steps fell by 64M. These diagnostic totals include counter-read overhead and serve only to attribute the independently measured release excess.

For reproduction, BLAKE3 consumed `serde_json::to_vec(space)` and the little-endian 64-bit sampled index before each playout step. The seven differing traces were at zero-based rollout indices 77, 183, 211, 220, 247, 296 and 418. SHA-256 over the 768 hex trace digests, each followed by a newline, was `55d56d5855180889dfacf5ee04d41793f1a2ead899bca476b7a3323509c80285` on the parent and `8b5df520c5ab8d926877a476c8795d7014ef8ded5a7763ea6a052e1cd2a27fe4` on the candidate. A second diagnostic counted layer-board builds inside the same matched cast steps. The parent built 37,749 boards and the candidate built 55,849, an additional 0.95 builds per cast. Across all matched step kinds the increase was 17,610. The earlier review had whole-search samples and equal outer scores. It lacked the internal traces and per-action attribution.

Counting the first reader on each cache miss located the full net difference. Trigger-index construction requested 30,132 boards on the candidate (19,847 on the parent), day/night synchronization requested 20,741 (11,765), and the hand-reveal query requested zero (1,161). The other callers' counts matched. The reader identifies where the rebuild was paid. The state write that caused each miss still needs an intervention to establish causality.

**Wolfrider scaling.** Opening at 8, 16 and 32 Clones cost 2.41M, 5.17M and 14.37M instructions. The last doubling still cost 2.78×. At 64 the fixture passes priority to the other seat, as documented above. Sampling only the opening step at 32 found `payable_after` in 237/248 stacks, `fund_upfront` in 174 and source construction in 79. These counts overlap. The profile retained the stock opening witness digest `3770223806587116205` and 34 board rebuilds. The published activation had 7, 15 and 31 physical aliases at the three sizes. Each aliased Clone compared interchangeable with the first alias at the payment stop. The two Swamps also shared one published tap.

**Behavior checks.** All 41 payment and layer-cache debug checks, 12 Wolfrider and night-entry checks, three Feed checks and four benchmark self-tests passed in this review. Full debug, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Front-profile experiment, Slice 14 — return to review

Pass base `df5653dfc`. Skipping the mutable object borrow for the front spell profile in `commit_zone_move` isolated the invalidation cost. The experiment reproduced the base's 768 playout traces, step counts and winners (trace-list SHA-256 `8b5df520…a27fe4`). Across the 761 playouts shared with the stack parent, the 19,140 cast steps rebuilt the layer board 34,161 times, down from 55,849. The stack parent took 37,749 rebuilds.

| Default-feature release workload | Base / experiment, billion retired instructions | Change | Base / experiment, wall seconds |
|---|---:|---:|---:|
| Seed 1, first four search decisions | 30.867 / 29.777 | −3.53% | 2.33 / 2.26 |
| 512 games | 36.156 / 35.452 | −1.95% | 2.64 / 2.59 |
| 120 search decisions | 683.497 / 658.526 | −3.65% | 60.23 / 73.84 |

The examples retained all recorded action counts, simulation counts, cap counts and digests. The 60 payment and eight night-entry benchmark rows retained all outputs, witness counts, ordered witness digests and the two combined digests. At sizes 4, 8 and 16, announcing Thrill and Altar's Reap took zero layer rebuilds (base one), and casting Feed took ten (base eleven).

**Counterexample.** Give Gray Ogre a static ability setting its power to the sum of creature card powers in graveyards. Maro is the sole creature card there and its owner holds seven cards. When that player announces a spell from hand, Maro's power falls to six. The experiment left the Ogre at seven. The debug oracle recomputed six and failed with `stale layer context`. The probe uses a constructed continuous effect and the registered Maro definition. It exercises the same stack-placement authority as an ordinary cast.

The zone move advances the hand revision, but the layer board reports `reads.hand == false` for this position. In `flow/layers.rs`, `ReadSet::value` records the outer property and selector. Evaluation in `card_property` also reads Maro's characteristic-defining ability. Its hand dependency is absent from the recorded reads. Skipping the write even just on a front-profile hand-to-stack move therefore serves stale characteristics. The shortcut was reverted; the regression test remains in `flow/statics.rs`. The timings above describe the rejected experiment.

**Checks on the retained test (`c608496d6`).** The Maro witness and 40 other layer-cache and coupled-payment checks passed (47.74 s including compilation). All four debug `bench_states` self-tests passed (43.64 s including compilation). The pass verifier against `df5653dfc` passed in 222.099 s, with 2,386 Rust and 218 Python tests. Full debug, CI Engine Budget and Academy end-to-end remain deferred to CI.

**Review decision.** Replan zone-move invalidation around indirect reads before retrying the front-profile change. Reuse the graveyard-Maro test, the 768-trace prefix and the two sized commands above. The independent Wolfrider proposal in `flow/mana.rs::mana_ability_actions_with` remains untested this pass. Its last measured 16→32 Clone opening cost was 2.78×. Its separate acceptance check uses `bench_states wolfrider-shortfall` at 8/16/32, retaining each physical alias, color reply, ordered witness and replay.

---

#### Performance review after Slice 14 — iterate

Pass 4 asked whether the front-profile write caused the extra layer rebuilds during casting. Slice 14 established causality and found a correctness limit. Removing that write cut prefix instructions by 3.53%, but Gray Ogre retained seven power when Maro's owner's hand fell to six. The only engine diff since `df5653dfc` is the regression test in `flow/statics.rs`. Slice 14 delivered no release speedup. Any future change in `flow/zones.rs` must account for the indirect card-property reads in `flow/layers.rs`.

Fresh comparison on one M4 Max, rustc 1.98.1, stack parent `fe619c490` and retained checkout `4ca8cac51`. Both locked release builds used default features. The CI examples, decks and lockfile are identical. The matched drivers used those engines and changed only the selected games or search prefix.

| Workload | Parent / retained, billion retired instructions | Change | Wall seconds, parent / retained |
|---|---:|---:|---:|
| 499 matched games | 35.187 / 35.310 | +0.35% | 2.52 / 2.51 |
| Seed 1, four search decisions | 29.925 / 30.868 | +3.15% | 2.14 / 2.27 |
| All 512 games | 36.167 / 36.166 | <0.01% | 2.74 / 2.75 |
| All 120 search decisions | 631.671 / 683.547 | +8.21% | 71.05 / 46.67 |

Both arms reproduced their recorded full-run digests. The full workloads include changed trajectories. The matched games had 114,052 steps and digest `13008220047611024992`. The prefix had action counts 2/2/6/2, 768 simulations, zero cap hits and score digest `1444c945…`. The pass 4 attribution applies to the 761 playout pairs with identical internal traces. Seven pairs reached the same winner by a different trace.

**Next slice.** Wolfrider's opening still allocates 1.05 / 2.30 / 5.94 MB and rebuilds the board 10 / 18 / 34 times at 8 / 16 / 32 Clones. All three openings reproduced witness digest `3770223806587116205`. Slice 13 reduced the 32-Clone opening from 23.94M to 14.37M instructions, but the last doubling still cost 2.78×. Its retained CPU profile found `payable_after` in 237 of 248 opening samples. Slice 14 did not test the proposed source reuse.

In `managym/src/flow/mana.rs::mana_ability_actions_with`, test sharing a Boolean feasibility check for the same ability on interchangeable sources in the graveyard-shortfall payment. Use the rules equivalence in `flow/interchangeable.rs`, account for pending payment reservations, and compare each reused answer with the exact coupled search in debug. Measure opening and the first Swamp tap at 8/16/32. Compare ordered witnesses, physical aliases, all five color replies, observations, captures and fork replay against this checkout. The redirected-sacrifice and hexproof-source cases distinguish superficially similar sources. The cast-cache issue remains open independently.

All 60 payment and eight entry rows reproduced their combined digests. The 41 debug layer-cache and coupled-payment tests, both Wolfrider tests and four benchmark self-tests passed. Full debug, the CI Engine Budget and Academy end-to-end remain deferred to CI.

---

#### Wolfrider mana-source offers, Slice 15

The pass base was `706928cc2`. Slice 14 had ruled out skipping layer invalidation during spell announcement. Slice 15 (`3f5dde1cf`) tested the independent payment proposal from that review. At a graveyard shortfall the engine now shares an activation feasibility mask only when both the rules census and the payment model can exchange the sources. The census includes live caller bindings. The model also excludes reserved sources and the named graveyard-cost source, and checks membership in counted-tap sets. Each source emits its own actions in the original order. Debug builds check every reused answer against exact coupled search on that source.

| Clones | Open payment, base / slice (M instructions) | Tap first Swamp, base / slice (M instructions) | Clone aliases in both |
|---:|---:|---:|---:|
| 8 | 2.41 / 1.00 | 2.26 / 0.89 | 7 |
| 16 | 5.17 / 1.37 | 5.20 / 1.38 | 15 |
| 32 | 14.37 / 2.26 | 14.38 / 2.59 | 31 |

A temporary copy of the release `bench_states` allocation driver read macOS process instructions around each native operation. Opening now grows 1.66× from 16 to 32 Clones (base 2.78×). At 32, allocation fell from 5,937,500 to 785,348 bytes and board rebuilds from 34 to three. Tapping the Swamp took two rebuilds at all three sizes. Enumerating priority at 32 still took 12.40M instructions (base 12.41M). These operations start from different checkpoints.

Both builds produced identical records of the three checkpoints at each size and forks taking both payment actions and all seven immediate replies per size. The records include every physical alias in order, the five mana colors, the next offers, state digest, acting observation, continuation and capture. The SHA-256 of the paired 45-line outputs was `97b8f7ca06cdf156fd36f5ecce94ab04a87a9f1818dbbfc073d9e25632451171`. All 15 shortfall rows matched on outputs, plan counts and ordered witness digests (`--sizes 8,16,32 --layers actions,step:activate,step:choice`, combined digest `43c5610d…`). The original 60 payment and eight night-entry rows also reproduced both recorded digests.

Default-feature locked release builds of both revisions ran the CI examples on the same M4 Max. All 512 games took 116,980 steps. The full search matched every action count, simulation count and score digest across all 120 decisions, with zero cap hits.

| Curated workload | Base / slice, billion retired instructions | Change | Base / slice, wall seconds |
|---|---:|---:|---:|
| 512 games | 36.165 / 36.221 | +0.16% | 2.70 / 2.97 |
| Seed 1, first four search decisions | 30.866 / 30.865 | <0.01% | 2.29 / 2.36 |
| 120 search decisions | 683.445 / 683.131 | −0.05% | 39.89 / 40.78 |

The prefix reproduced all 768 simulations and score digest `1444c945…`. It remains about 3.14% above the previously measured stack parent (29.925B). The source-sharing result applies to Wolfrider's payment offers. The Maro counterexample still sets the correctness requirement for any future change to cast invalidation in `flow/layers.rs` and `flow/zones.rs`.

All 28 coupled-board debug checks passed (50.15 s build, 0.09 s test), including the new board where only one Ogre can spend the blue mana. The redirected Ogre is illegal and both graveyard-bound Ogres resolve to the same published offer. Fourteen layer-cache tests passed in 0.43 s. All four debug benchmark self-tests passed in 52.17 s. Nextest marked the simultaneous-Ogre-entry test leaky once. Its isolated rerun passed in 2.48 s without the marker. The pass verifier against `706928cc2` passed in 254.174 s, including 2,386 Rust and 218 Python checks and the two Wolfrider card tests. Full debug, CI Engine Budget and Academy end-to-end checks remain deferred to CI.

#### Performance review after Slice 15 — iterate

Pass 5 asked whether Wolfrider could share a feasibility check while offering every interchangeable source. Slice 15 delivered that saving. At 32 Clones, opening payment fell from 14.37M to 2.26M retired instructions and tapping the first Swamp fell from 14.38M to 2.59M. The last doubling cost 1.66× and 1.88× respectively. The pass's 45 checkpoint and fork records retained the ordered physical aliases (31 at size 32), five colors, observations, captures and continuations. This review reproduced all 15 shortfall rows' combined digest `43c5610d…`, including the distinct opening and Swamp witness digests.

Two large-board costs remain visible. Cold priority enumeration at 8/16/32 Clones allocated 0.86/2.12/5.98 MB and rebuilt the board 8/16/32 times with two cards in the graveyard. On the funded Wolfrider control the same operation allocated 0.029/0.052/0.101 MB with zero rebuilds. Both published two actions at every size. The shortfall's last doubling used 2.82× the allocation traffic. Slice 15's instruction measurement at 32 was flat against its own base (12.40M versus 12.41M). Separately, Feed selection's last measured instruction doubling was 2.22× at 32→64 Foods. Its five-size digest `3f64fdb0…` reproduced here, as did the 60 payment and eight entry rows. The shortfall priority result stays open separately from the improved payment prompt. General priority and layer evaluation remain with `engine-performance`.

**Curated release comparison.** Stack parent `fe619c490` and checkout `e09620fe7` ran sequentially on one M4 Max, rustc 1.98.1, in separate locked, default-feature release builds. The CI examples, deck sources and lockfile match. The candidate's `managym` tree is identical to Slice 15 at `3f5dde1cf`. Instructions cover the uninstrumented process.

| Workload | Parent / candidate, billion retired instructions | Change | Parent / candidate wall, s |
|---|---:|---:|---:|
| 499 matched games | 35.182 / 35.365 | +0.52% | 2.62 / 2.65 |
| Seed 1, four search decisions | 29.928 / 30.849 | +3.08% | 2.23 / 2.31 |
| All 512 games | 36.167 / 36.206 | +0.11% | 2.69 / 2.68 |
| All 120 search decisions | 631.263 / 683.120 | +8.21% | 37.66 / 40.42 |

The matched games reproduced 114,052 steps and digest `13008220047611024992`. Reversing run order gave +3.07% on the prefix. Each run reproduced 768 simulations, zero cap hits, action counts 2/2/6/2 and score digest `1444c945…`. Each full run matched its revision's four recorded digests. Full-run trajectories differ across revisions. Pass 4 matched the complete post-root traces of 761 of the 768 playouts and attributed 633M extra instructions to their casts. This review rechecked the outer scores only.

In separate macOS `sample` profiles of the four-decision prefix, 123/726 parent and 150/767 candidate main-thread samples included board construction. Of those, 51 and 78 respectively passed through day/night synchronization. Both profiles reproduced the score digest. The earlier counter experiment isolated the front-profile mutable borrow in `commit_zone_move`. Its removal saved 3.53% on the prefix but failed the graveyard-Maro debug oracle. No correct cast-cache saving has been measured yet. In this review 28 coupled-board tests, 14 cache tests including Maro, seven Wolfrider and night-entry tests, and four benchmark self-tests passed. Full debug, CI Engine Budget and Academy end-to-end remain with CI.

#### Front-face casts from hand, Slice 16

Pass base `9ab363ff0`. The front profile makes no change to the card after `mint_appearance` moves it to the stack. That move advances the hand revision. The cached board now treats every layer effect as a potential indirect hand read. Boards without such effects survive the cast, along with their trigger index. The debug oracles compared both with fresh computations on a Helpful Hunter board. The graveyard Maro witness still changed Gray Ogre's power from seven to six.

| Locked release workload, default features | Base / slice, billion retired instructions | Change | Base / slice, wall seconds |
|---|---:|---:|---:|
| Four search decisions, base first | 30.919 / 30.840 | −0.26% | 5.59 / 4.97 |
| Same prefix, slice first | 30.827 / 30.775 | −0.17% | 1.84 / 1.89 |
| 512 games | 36.259 / 36.187 | −0.20% | 6.52 / 4.68 |
| 120 search decisions | 683.754 / 682.149 | −0.23% | 115.16 / 41.12 |

Both builds used rustc 1.98.1 on the same M4 Max. Both finished the 512 games in 116,980 steps and reproduced the three full search digests, action counts and simulation counts. Neither hit a cap. Wall time varied with host load. The prefix still costs roughly 3% more than the previous stack-parent reading of 29.928B instructions. This pass compared against its starting revision and used the recorded stack-parent result for context.

Both prefix runs produced offers of 2/2/6/2, 768 simulations and score digest `1444c945…`. A separate benchmark-feature build hashed each native offer and sampled index, and counted board evaluations inside cast steps. All 768 trace digests, lengths and winners matched the pass base. The trace-list SHA-256 reproduced `8b5df520c5ab8d926877a476c8795d7014ef8ded5a7763ea6a052e1cd2a27fe4`. On the 761 rollouts whose traces also match the stack parent, the same 19,140 casts rebuilt the layer board 49,785 times, down from 55,849 (2.60 versus 2.92 per cast). The parent had 37,749 rebuilds on these casts.

The seven sized recipes reproduced all 60 payment and eight entry rows' outputs, plan counts, ordered witness digests and both combined digests (`f67f90ca…` and `676a0ed5…`). At sizes 4, 8 and 16, announcing Thrill and Altar's Reap went from one board rebuild to zero. Feed the Cycle went from eleven to ten. All other rows kept their rebuild counts. The remaining Wolfrider priority and Feed selection costs from the preceding review measure different operations.

All 43 directed layer-cache and payment tests passed (71 s to build, 0.90 s to run). All four debug benchmark self-tests passed (73 s to build, 1.96 s to run). The pass verifier against `9ab363ff0` passed in 665.271 s with 2,386 Rust and 218 Python tests passing. The full debug suite, CI Engine Budget and Academy end-to-end checks remain with CI.

#### Performance review after Slice 16 — iterate

Pass 6 asked whether a front-face cast from hand could reuse the layer board safely. Against the pass base (`9ab363ff0`), Slice 16 saved 0.17–0.26% of retired instructions on the four-decision search prefix in opposite run orders. On the 19,140 casts in rollouts shared with the stack parent, rebuilds fell by 6,064, from 55,849 to 49,785. The parent used 37,749. The retained change passes the graveyard-Maro hand-size check that rejected the larger Slice 14 saving.

**Curated release comparison.** Stack parent `fe619c490` and reviewed checkout `2f139f9b4` (engine `3c5aa7d1f`) used separate locked, default-feature release builds on one M4 Max with rustc 1.98.1. The stock examples, decks and lockfile match. The matched drivers changed only the selected seeds or decision count. Retired instructions come from the uninstrumented processes. Host contention makes the wall times unsuitable for estimating the gain.

| Workload | Parent / candidate, billion instructions | Change | Parent / candidate wall seconds |
|---|---:|---:|---:|
| 499 matched games | 35.218 / 35.287 | +0.20% | 4.39 / 3.50 |
| Four search decisions, parent first | 29.947 / 30.852 | +3.02% | 2.96 / 3.07 |
| Same prefix, candidate first | 29.907 / 30.798 | +2.98% | 1.97 / 2.01 |
| All 512 games | 36.269 / 36.411 | +0.39% | 9.94 / 55.93 |
| All 120 search decisions | 632.547 / 684.582 | +8.23% | 111.81 / 434.73 |

All four full-run digests reproduced on each revision. The rules corrections change trajectories in both full workloads. The matched games retained 114,052 steps and digest `13008220047611024992`. Both prefix orders and their separate CPU profiles reproduced offers of 2/2/6/2, 768 simulations, zero cap hits and score digest `1444c945…`. Layer-board construction appeared in 137/806 parent and 135/766 candidate main-thread samples, including 57 and 62 through day/night synchronization. These profiles locate the work. The matched cast counts below measure its frequency.

**Which casts still rebuild.** A temporary driver replayed the four decisions through the native world sampler, rollout RNG and step function. It hashed the serialized offer and sampled index before each post-root step. It reproduced all 768 candidate traces (trace-list SHA-256 `8b5df520…a27fe4`) and the full score digest. Excluding the same seven traces that differ from the stack parent reproduced the preceding pass's 19,140 casts and 49,785 rebuilds exactly.

The driver recorded printed statics on battlefield objects, layer-relevant counter kinds and active effect modification kinds immediately before each cast. The counts below are disjoint. Rebuild counts cover the whole native cast step, which can include more than the hand-to-stack move.

| Only features recorded before a front-face cast from hand | Casts | Rebuilds during those steps |
|---|---:|---:|
| No printed statics, layer counters or effect records | 6,064 | 19,993 |
| +1/+1 counters alone | 698 | 1,460 |
| +1/+1 counters with BecomeCreature, SetBasePt and AddKeywords records (the earthbend animation) | 2,212 | 5,246 |
| White Lotus Reinforcements alone | 631 | 1,560 |

The previous pass did not measure the frequency of these board shapes. A constructed `thrill-payment` cast with eight Mountains isolated the hand change. With a Gray Ogre across the table, it rebuilt zero boards. Giving the Ogre a +1/+1 counter cost one rebuild. A plain opposing Mountain likewise cost zero and the same land with one counter and the three native animation records cost one. White Lotus Reinforcements also cost one. Each position had seven offers before casting and five afterward. These controls locate an avoidable invalidation. The rollout counts alone cannot predict an instruction saving.

The counter and resolved-animation experiment is recorded in Slice 17.

**Other payment costs.** The 60 payment rows, eight night-entry rows and five-size Feed curve reproduced their recorded digests (`f67f90ca…`, `676a0ed5…`, `3f64fdb0…`). At 8/16/32 Clones, cold Wolfrider priority allocated 0.86/2.12/5.98 MB and rebuilt 8/16/32 boards. The funded control rebuilt zero at every size. Both offered two actions. On the 32-Clone shortfall, 381 of 402 main-thread samples in the cold priority call included `CoupledSearch::fund_upfront`. The priority witness digest matched the stock driver (`5339893095597248240`). The earlier 2.22× instruction growth at 32→64 Foods was measured on selection. This review reproduced its digest and measured 334,450 and 665,404 allocated bytes on those two selection steps, with one rebuild each. General layer evaluation and priority enumeration remain separate `engine-performance` follow-ups.

All 43 directed debug layer-cache and coupled-payment tests, 19 Wolfrider and day/night checks, and four debug benchmark self-tests passed in this review. Slice 16's verifier reported 2,386 Rust and 218 Python tests. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Hand changes on counter and earthbend boards, Slice 17

Pass base `44039cc45`. Every static layer plan retains a conservative hand dependency, including printed, granted and command-zone plans. Power/toughness counters apply directly. The resolved BecomeCreature, SetBasePt and AddKeywords records already contain their target and values. Other resolved layer modifications retain the conservative dependency.

| Default-feature release workload | Base / slice, billion retired instructions | Change | Base / slice wall, s |
|---|---:|---:|---:|
| Four matched search decisions, base first | 30.861 / 30.765 | −0.31% | 7.26 / 5.68 |
| Same prefix, slice first | 30.852 / 30.744 | −0.35% | 11.29 / 3.85 |
| All 512 games | 36.294 / 36.250 | −0.12% | 21.08 / 14.12 |
| All 120 search decisions | 683.057 / 682.008 | −0.15% | 146.93 / 116.78 |

Both locked builds used rustc 1.98.1 on the same M4 Max. The 512 games finished in 116,980 steps with digest `14244426205035033196`. All three full search digests, simulation counts and per-decision action counts matched. Both prefix orders reproduced offers 2/2/6/2, 768 simulations, zero cap hits and score digest `1444c945…`. The release prefix remains about 2.7–2.8% above the previous review's stack-parent readings. This pass measured the slice against its own base.

In separate benchmark-feature builds, all 768 post-root offer/index traces, lengths and winners matched (trace-list SHA-256 `8b5df520…a27fe4`). Across the 761 traces shared with the stack parent, the same 19,140 casts rebuilt 46,875 boards, down from 49,785. The reduction of 2,910 matches the preceding review's count of casts on counter-only and earthbend boards. The stack parent rebuilt 37,749 boards on these casts. Attribution of the remaining 9,126 rebuilds belongs to performance review.

The 60 payment rows, eight night-entry rows, five-size Feed curve and three-size Wolfrider shortfall retained their outputs, plan counts and ordered witnesses. Their combined digests reproduced `f67f90ca…`, `676a0ed5…`, `3f64fdb0…` and `43c5610d…`. All 51 checkpoint observations, continuations and decision captures across the seven recipes at sizes 4/8/16 matched byte for byte (SHA-256 `bce8f56093ed8cb42aedadc0fb8f625139db49dfb19d8de7e8483257c9d13628`).

All 43 directed cache and coupled-payment tests passed (119 s build, 1.213 s tests), including the warmed trigger index, animated land and graveyard Maro. All four debug `bench_states` self-tests passed (121 s build, 2.810 s tests). The pass verifier against `44039cc45` passed at `765593fdf` in 369.134 s with 2,386 Rust and 218 Python tests. The full debug Rust suite, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Performance review after Slice 17 — iterate

Pass 7 targeted the 2,910 matched casts on boards with only counters or the three resolved earthbend modifications. Slice 17 removed exactly 2,910 layer-board rebuilds. Against its starting engine, it saved 0.31% and 0.35% of retired instructions on the four-decision search in opposite run orders. All 768 rollout traces matched that pass base, and all 51 checkpoint observations, continuations and captures matched byte for byte. The pass recorded the remaining 9,126 rebuilds in aggregate. It did not pair those rebuilds by cast or measure the static abilities present on those casts.

**Release controls.** This review compared stack parent `fe619c490` with checkout `0ace93196` (engine `765593fdf`) on the same M4 Max with rustc 1.98.1, locked release builds, default features and separate target directories. Both revisions have identical CI benchmark sources, curated decks and lockfiles. The two matched drivers change only the seed list or decision limit. The counters cover each uninstrumented executable. Host contention makes wall time unsuitable for estimating the gain.

| Workload | Parent / candidate, billion retired instructions | Change | Parent / candidate wall, seconds |
|---|---:|---:|---:|
| 499 matched games | 35.180 / 35.306 | +0.36% | 2.95 / 3.83 |
| Four search decisions, parent first | 29.923 / 30.844 | +3.08% | 2.44 / 11.05 |
| Same prefix, candidate first | 29.995 / 30.863 | +2.89% | 4.92 / 15.67 |
| All 512 games | 36.280 / 36.284 | +0.01% | 23.87 / 18.47 |
| All 120 search decisions | 631.722 / 681.245 | +7.84% | 73.84 / 51.67 |

The 499 matched games reproduced 114,052 steps and digest `13008220047611024992`. Both search orders reproduced the full `1444c945…` score digest, 768 simulations, action counts 2/2/6/2 and zero cap hits. Both full runs reproduced their own four recorded digests. The rules corrections change the full-run trajectories, so the full search difference cannot establish a per-step regression. Separate macOS CPU profiles reproduced the matched digests. Board construction appeared in 138/786 parent and 133/772 candidate main-thread samples on the search prefix, including 63 and 68 through day/night synchronization. In the matched games it appeared in 41/617 and 59/676 samples. These inclusive samples locate the work. The paired counter measurements below identify the excess.

**Where the extra rebuilds occur.** In a separate benchmark-feature run on each revision, the driver recorded the board-build counter immediately around each native cast, keyed by decision, world, root action, rollout and post-root step. Both drivers reproduced the full score digest and the earlier rollout trace-list hashes (`55d56d58…` parent and `8b5df520…` candidate). Exactly 761 of 768 playouts matched on every serialized native offer, sampled action index, length and winner. Those pairs reproduced 19,140 front-face casts from hand and 37,749 / 46,875 rebuilds. Of these casts, 9,413 had equal counts, 9,380 used one extra rebuild, 31 used two extra, and 316 used one fewer.

The table partitions casts by the distinct names of battlefield objects with printed static abilities and by the kinds of active effect records immediately before the step. The three earthbend modifications are BecomeCreature, SetBasePt and AddKeywords. Deltas include all consequences of that cast step.

| Board immediately before the cast | Paired casts | Net extra rebuilds |
|---|---:|---:|
| Only First-Time Flyer and/or White Lotus Reinforcements have printed statics, with no effect records or just the three earthbend kinds | 6,207 | +5,716 |
| Other boards with printed statics under the same effect restriction | 3,117 | +2,889 |
| No printed statics under the same effect restriction | 8,974 | −230 |
| All other effect combinations | 842 | +751 |
| Total | 19,140 | +9,126 |

A constructed control isolated the cast with eight Mountains, Thrill of Possibility, one opposing permanent and one opposing graveyard card. Gray Ogre gave zero rebuilds during the cast. First-Time Flyer, White Lotus Reinforcements, Dragonfly Swarm and Suki each gave one. Each result held with Plains or Firebending Lesson in that graveyard, and all ten positions offered eight priority actions. This tests Flyer with its static both inactive and active. The first two statics apply a fixed power/toughness modifier and check a battlefield or graveyard subtype. The net 5,716 localizes the opportunity. A release instruction saving from that change is still unmeasured.

**Next pass.** In `managym/src/flow/layers.rs`, test whether the layer plan for a fixed power/toughness modifier can certify independence from hand changes for these scopes and subtype predicates. Classify the rules expressions once for every card that uses them. Preserve invalidation for graveyard changes, direct hand conditions, indirect power reads and unclassified plans. Exercise Flyer with and without a Lesson, the White Lotus anthem, a direct hand-size threshold, and the existing graveyard-Maro witness in `managym/src/flow/statics.rs`. Compare the paired cast counts and release prefix in both run orders, and retain the change only with matching offers, rollouts, payment witnesses and observations.

**Other stress shapes and checks.** All 60 payment rows, eight entry rows, 15 Wolfrider shortfall rows and the five-size Feed curve reproduced their recorded combined digests (`f67f90ca…`, `676a0ed5…`, `43c5610d…`, `3f64fdb0…`). Cold Wolfrider priority still builds 8/16/32 boards at 8/16/32 Clones. Its allocation traffic rises from 2.12 to 5.98 MB on the last doubling (2.82×). Feed selection at 32/64 Foods used 334,450/665,404 bytes and one rebuild each. Its last measured instruction doubling was 2.22×. These costs remain separate from cast invalidation. General priority enumeration and layer evaluation remain `engine-performance` follow-ups. All 43 directed debug cache and payment tests, 19 Wolfrider and day/night checks, and four debug benchmark self-tests passed in this review. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Fixed subtype power/toughness bonuses, Slice 18

Pass base `6a55a8d17`, engine `55bb8e349`. The layer plan classifies the complete target predicate, condition and fixed bonus when it builds its read set. On a board with both First-Time Flyer and White Lotus Reinforcements, the board and trigger index survived a hand cast with Flyer at 2/3 and again at 3/4 after a Lesson entered the graveyard. A separate fixed +1/+1 switched off after a cast at a direct hand threshold and at a graveyard Elemental power threshold supplied by Maro.

| Locked default-feature release workload | Base / slice, billion retired instructions | Change | Base / slice wall, s |
|---|---:|---:|---:|
| Four search decisions, base first | 30.767 / 30.643 | −0.40% | 3.39 / 3.76 |
| Same prefix, slice first | 30.739 / 30.616 | −0.40% | 3.41 / 3.34 |
| 499 matched games | 35.329 / 35.240 | −0.25% | 4.05 / 5.38 |
| All 512 games | 36.196 / 36.154 | −0.12% | 7.35 / 13.41 |
| All 120 search decisions | 682.245 / 679.025 | −0.47% | 150.23 / 74.46 |

Both arms ran on the same M4 Max with rustc 1.98.1. The 499 games reproduced 114,052 steps and digest `13008220047611024992`. The 512 games reproduced 116,980 steps and digest `14244426205035033196`. The three full searches matched their per-decision offer counts, scores, simulation counts and cap hits. Both prefix orders matched offers 2/2/6/2, 768 simulations, zero cap hits and score digest `1444c945…`. Wall times reflect host contention.

In separate benchmark-feature builds, all 768 serialized offer/index traces, lengths and winners matched the pass base (trace-list SHA-256 `8b5df520…a27fe4`). On the 761 playouts shared with the stack parent, 19,140 casts rebuilt 46,875 boards before and 40,668 after. Each of the 6,207 casts in the profiled subtype group saved one rebuild (14,207 → 8,000). The other 12,933 casts had identical counts. The previous review's 5,716 was the group's net excess over the stack parent. The branch now has 2,919 extra rebuilds across the whole matched cohort (parent 37,749).

The 60 payment rows, eight night-entry rows, 20 five-size Feed rows and 15 Wolfrider shortfall rows matched on outputs, plan counts and ordered witness digests. Combined digests were `f67f90ca…`, `676a0ed5…`, `3f64fdb0…` and `43c5610d…`. All 51 observations, continuations and decision captures matched byte for byte (`bce8f560…d13628`).

A fresh comparison with stack parent `fe619c490` reproduced the prefix score digest and action counts in both orders. Parent first used 29.994B / 30.750B instructions (+2.52%, 8.08 / 9.44 s wall). Candidate first used 30.121B / 30.778B (+2.18%, 23.20 / 20.91 s wall), again listing parent first in each pair. Performance review owns attribution of the remaining prefix cost.

All 45 directed layer-cache and coupled-payment tests passed (2m 11s build, 1.483s tests). All four debug `bench_states` self-tests passed (11m 42s build, 21.268s tests). The pass verifier against `6a55a8d17` passed at `55bb8e349` in 1,673.932s with 2,386 Rust and 218 Python tests. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Performance review after Slice 18 — iterate

Pass 8 targeted 6,207 casts on boards with First-Time Flyer or White Lotus Reinforcements. Slice 18 saved one layer-board rebuild on every targeted cast and left the other 12,933 cast counts unchanged. Against its starting engine it saved 0.40% of prefix instructions in both run orders, with all 768 rollout traces and 51 checkpoint records intact. That pass reported 2,919 net extra cast rebuilds against the stack parent. It did not identify which of the remaining statics supplied them.

**Release controls.** This review built stack parent `fe619c490` and candidate `55bb8e349` from separate source archives on the same M4 Max, using rustc 1.98.1, the same lockfile and default release features. Checkout `80a972b49` has the same candidate engine. The CI drivers and decks match. The matched cohorts use the seed exclusions and decision limit above. Counts below are retired instructions for the uninstrumented process.

| Workload | Parent / candidate, billion instructions | Change | Parent / candidate wall, seconds |
|---|---:|---:|---:|
| 499 matched games | 35.343 / 35.337 | −0.02% | 16.07 / 14.25 |
| Four search decisions, parent first | 29.987 / 30.679 | +2.31% | 5.52 / 6.33 |
| Same prefix, candidate first | 29.981 / 30.668 | +2.29% | 7.70 / 6.26 |
| All 512 games | 36.408 / 36.148 | −0.72% | 133.82 / 16.34 |
| All 120 search decisions | 634.634 / 679.957 | +7.14% | 681.75 / 124.26 |

The matched games reproduced 114,052 steps and digest `13008220047611024992`. Both prefix orders reproduced offers 2/2/6/2, 768 simulations, zero cap hits and the full `1444c945…` score digest. Each revision reproduced its recorded full-game digest and all three full-search digests. The rules correction changes the full trajectories. Host contention makes wall time unreliable even on matching trajectories. Separate macOS CPU profiles on the prefix found board construction in 35/138 parent and 15/112 candidate main-thread samples. On the matched games the counts were 36/126 and 13/121. The short CPU profiles locate the work. The paired steps measure its frequency.

**Where the rebuilds remain.** Separate benchmark-feature drivers paired playouts on their entire serialized post-root offer/index trace, length and winner. They reproduced the parent and candidate trace-list hashes (`55d56d58…` and `8b5df520…`). Exactly 761 pairs qualified, covering 180,587 steps and 19,140 casts. The table groups casts by printed battlefield statics other than Flyer and White Lotus. The first four rows cover boards whose resolved effects were absent or limited to the three earthbend modifications.

| Other statics before the cast | Paired casts | Parent / candidate rebuilds | Net extra |
|---|---:|---:|---:|
| None | 15,181 | 32,510 / 31,789 | −721 |
| Dragonfly Swarm | 1,750 | 2,080 / 3,706 | +1,626 |
| Suki, Kyoshi Warrior | 1,165 | 1,186 / 2,267 | +1,081 |
| Both | 202 | 196 / 378 | +182 |
| Any board with other resolved effects | 842 | 1,777 / 2,528 | +751 |
| Total | 19,140 | 37,749 / 40,668 | +2,919 |

The 3,117 Swarm/Suki casts account for 2,889 net extra rebuilds and used 434M / 605M instructions between native step boundaries. Across all board shapes, 14,560 casts already had identical rebuild counts and still used 2.402B / 2.637B instructions. Moving the spell at announcement changes the work inside a cast step. These diagnostic counts include instrumentation and cannot establish how much release time a change will recover.

**Next pass.** In `managym/src/flow/layers.rs`, test hand independence for a base power set by counting objects that match card types on the battlefield or in the graveyard. Dragonfly Swarm counts noncreature, nonland graveyard cards. Suki counts creatures its controller controls. Classify the rules expressions once, preserve the union of dependencies across all sources, and keep unknown predicates and indirect power reads conservative. In `managym/src/flow/statics.rs`, check that the warmed board and trigger index survive a hand cast, that changing each counted zone updates power, and that the hand-threshold and graveyard-Maro controls still invalidate. Recount the 3,117 casts and measure the uninstrumented prefix in both orders. Retain the change only if instructions fall with identical rollout, payment and observation evidence.

**Large boards and checks.** The 60 payment rows, eight entry rows, five-size Feed curve and 15 Wolfrider rows reproduced their witness and result digests (`f67f90ca…`, `676a0ed5…`, `3f64fdb0…`, `43c5610d…`). All 51 observations, continuations and captures matched the previous byte digest (`bce8f560…d13628`). At 8/16/32 Clones, cold Wolfrider priority rebuilt 8/16/32 boards. Allocation rose from 2.12 to 5.98 MB on the last doubling (2.82×). Inspecting the single successful first witness showed 25/49/97 steps. It activates every Clone in order, chooses output 0 on each except the last, then chooses output 3 and pays. At 32 the ordered witness digest remained `5339893095597248240`. Trying red first would change that witness. At 32/64 Foods, selection allocated 334,450/665,404 bytes with one rebuild each. The last instruction measurement for this doubling was 2.22×. This leaves the cost of producing the canonical Wolfrider witness open. General layer evaluation and priority enumeration remain `engine-performance` follow-ups.

All 17 directed cache tests, 28 coupled-payment tests, 17 Wolfrider/daybound/night tests and four debug benchmark self-tests passed. Full debug Rust, the CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Card-type counts across a cast, Slice 19

Pass base `6964d8953`, engine `d77514370`. Performance review located 2,889 net extra rebuilds on 3,117 casts with Dragonfly Swarm or Suki. The layer plan now certifies a base-power count over controlled permanents or graveyard cards when the selector tests only card types. Other plans on the same board still contribute their own hand dependencies. In the directed test, the warmed board and trigger index survive hand casts, Swarm gains power when a Lesson enters the graveyard, and Suki gains power when Maro enters the battlefield. A subsequent cast reduces Maro's power. A second test counts creatures in a graveyard with a power-based exclusion and sees Maro enter the count as the hand shrinks.

| Locked default-feature release workload | Pass base / slice, billion retired instructions | Change | Base / slice wall, seconds |
|---|---:|---:|---:|
| Four search decisions, base first | 30.682 / 30.654 | −0.09% | 5.57 / 8.38 |
| Same prefix, slice first | 30.677 / 30.562 | −0.38% | 8.06 / 6.60 |
| All 512 games | 36.279 / 36.053 | −0.62% | 79.29 / 6.73 |
| All 120 search decisions | 681.289 / 676.952 | −0.64% | 695.33 / 263.74 |

Both arms used rustc 1.98.1 on the same M4 Max. Both prefix orders reproduced 768 simulations, zero cap hits, 2/2/6/2 offers and score digest `1444c945…`. The games reproduced 116,980 steps and digest `14244426205035033196`. All three full search score digests, offer counts, simulation counts and cap hits matched. The host was contended throughout.

The benchmark-feature comparison reproduced all 768 post-root offer/index traces, lengths and winners (trace-list SHA-256 `8b5df520…a27fe4`). The 761 traces shared with the stack parent cover 180,587 steps and 19,140 casts. Each of the 3,117 targeted casts saved one rebuild (6,351 → 3,234). Each of the other 16,023 casts kept its original count (34,317 combined). At 37,551 rebuilds across all matched casts, the candidate now builds 198 fewer boards than the stack parent (37,749). The previous review had identified the board shapes. It had not measured this saving.

All 60 payment rows, eight night-entry rows, 20 Feed rows and 15 Wolfrider shortfall rows matched their pass-base outputs, counts and ordered witnesses (combined digests `f67f90ca…`, `676a0ed5…`, `3f64fdb0…` and `43c5610d…`). All 51 observation, continuation and decision capture records matched byte for byte (SHA-256 `bce8f560…d13628`). The Wolfrider cold priority call at 8/16/32 Clones still built 8/16/32 boards and allocated 0.86/2.12/5.98 MB.

Directed debug checks passed for 46 cache and coupled-payment tests (2m 24s build, 1.20s tests) and four benchmark self-tests (9m 09s build, 71.61s tests).

Against stack parent `fe619c490`, the same prefix used 29.980B / 30.593B instructions parent first (+2.05%, 6.54 / 6.46 seconds) and 29.974B / 30.531B candidate first (+1.86%, 22.69 / 8.38 seconds), listing the parent first in both pairs. Both reproduced the prefix digest. The cast rebuild reduction is measured. Attribution of the remaining instruction excess and the separate cold Wolfrider cost returns to performance review.

The pass verifier against `6964d8953` passed at `d77514370` in 1,117.473 seconds with 2,386 Rust and 218 Python tests. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Performance review after Slice 19 — iterate on cold Wolfrider priority

Pass 9 proposed keeping the layer board across casts when Dragonfly Swarm or Suki counts card types. Slice 19 removed one rebuild from every targeted cast (3,117 of 19,140 paired casts). Across the 761 fully matched playouts, the candidate built 37,551 boards during casts and the stack parent built 37,749. Further widening hand-change exemptions has no support from that aggregate. Against the pass base the matched prefix used 0.09% and 0.38% fewer instructions in the two orders. All 768 rollout traces matched that base. The full 512 games and 120 search decisions also matched the pass base on behavior and used 0.62% and 0.64% fewer instructions respectively. The stack parent's full trajectories differ under the corrected rules, including seven playouts inside the four-decision prefix.

**Release comparison.** Clean source archives of stack parent `fe619c490` and candidate `d77514370` used rustc 1.98.1, the same lockfile, default release features and identical curated drivers on one M4 Max. The candidate engine tree also matches checkout `18e34060f`. The table counts retired instructions for each uninstrumented process. Host contention made wall time vary across the two orders.

| Workload | Parent / candidate, billion instructions | Change | Parent / candidate wall, seconds |
|---|---:|---:|---:|
| 499 matched games | 35.323 / 35.276 | −0.13% | 22.71 / 38.29 |
| Four search decisions, parent first | 30.069 / 30.649 | +1.93% | 51.04 / 32.82 |
| Same prefix, candidate first | 29.952 / 30.552 | +2.00% | 6.95 / 13.35 |

Both arms finished 114,052 game steps with digest `13008220047611024992`. Both search orders reproduced offers 2/2/6/2, 768 simulations, zero cap hits and score digest `1444c945…`. A separate driver measured instructions immediately around each native `random_playout`, excluding root moves and world construction. Independent trace runs reproduced the earlier offer/index trace-list hashes (`55d56d58…` parent and `8b5df520…` candidate) and all outer scores. The 761 pairs with identical traces, lengths and winners took 29.611B / 30.173B instructions across the same 180,587 steps (+1.90%). The other seven took 216.1M / 219.9M instructions and 1,428 / 1,429 steps. The search excess persists on matched play after the cast rebuild reduction.

Separate CPU profiles of the same release prefix reproduced its score digest. Board construction appeared in 126/689 parent and 89/539 candidate samples, and spell affordability in 46/689 and 44/539. Neither profile sampled `fund_upfront`. These samples locate work in the prefix. Attribution of the residual 562M matched-playout instructions to individual operations remains open.

**Cold priority.** The preceding profile reached `fund_upfront` through nested mana activations. It did not distinguish work done by that function from the entire remaining search below it. This review isolated cold `benchmark_layers::actions` on fresh forks of `wolfrider-shortfall`, clearing the payment cache before each measurement. Each size produced two actions and one payment plan. The counts below average 80 calls in the benchmark-feature build, reading process retired instructions immediately around enumeration. Setup and forking the root were outside the readings.

| Clones | Retired instructions per call | Allocated bytes | Board rebuilds | Ordered witness digest |
|---:|---:|---:|---:|---:|
| 8 | 1.75M | 857,659 | 8 | 6703639578269800360 |
| 16 | 4.23M | 2,119,067 | 16 | 9567212435667959152 |
| 32 | 11.75M | 5,981,931 | 32 | 5339893095597248240 |

The last doubling cost 2.78× the instructions and 2.82× the allocation traffic. A separate Mach CPU profile sampled only enumeration at 32. Of 4,531 samples, 1,170 included `Game::clone`. The direct callers accounted for 379 samples at the clone passed to `fund_upfront`, 358 at the branch that tries producing mana, 427 when trying mana output modes, and six elsewhere. The call sites were identified from the return addresses in the release binary. The earlier witness inspection found 32 sacrifices in native order with 97 witness steps. Each sacrifice has a zero mana fee. In `CoupledSearch::expand`, failure after attempting that fee already returns immediately, so this path can give its owned search game and suspended activation to the existing completion. Branches that can still try a different payment need their original state.

**Next pass.** In `managym/src/flow/mana/coupled.rs`, remove the fork for a zero upfront mana fee once counted taps have completed. Keep the native completion, life and source checks, prefix-tap budget restoration, output order and positive-fee retry. Measure the 8/16/32 cold priority calls in `managym/examples/bench_states.rs` against this candidate. Require the same ordered witnesses, offers, snapshot continuations and payment receipts. Exercise the paid-fee fallback in `managym/src/flow/mana/tests/manual_payment/coupled_boards.rs` and the redirected sacrifice and all five mana colors in `managym/cards/tests/cards/vow.rs`. The profile supports a local saving. It gives no estimate for curated search or for the remaining board rebuilds.

All 60 payment rows, eight night-entry rows, 20 Feed rows and 15 Wolfrider rows reproduced their respective combined digests (`f67f90ca…`, `676a0ed5…`, `3f64fdb0…`, `43c5610d…`). The 51 observation, continuation and decision-capture records reproduced SHA-256 `bce8f56093ed8cb42aedadc0fb8f625139db49dfb19d8de7e8483257c9d13628`. Feed selection allocated 334,450 and 665,404 bytes at 32 and 64 Foods with one rebuild per size. Its last measured instruction ratio was 2.22×. All 18 debug cache tests, 28 coupled-payment tests, 24 Wolfrider/night/daybound tests and four benchmark self-tests passed. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI. General layer evaluation and priority enumeration remain engine-performance follow-ups.

#### Slice 20 — complete the zero mana fee on the owned game

Pass base `0cbb733fd`, engine `8847141d6`. The preceding review sampled a game clone while funding a zero mana fee. With the counted taps complete, the search now takes the suspended activation from its owned game and passes it through the same spending and native completion code. For a positive mana fee, search still tries a fork so it can produce more mana if that attempt leaves the enclosing cost unpaid.

Cold Wolfrider priority on the M4 Max, with rustc 1.98.1 and the locked release benchmark build. A temporary copy of `bench_states` read process retired instructions immediately around 80 cold action enumerations per size, each on a fresh fork with the payment cache cleared. The ordinary allocation measurement covered one enumeration per size.

| Clones | Instructions, base → slice | Change | Allocated bytes, base → slice | Board rebuilds | Ordered witness digest |
|---:|---:|---:|---:|---:|---:|
| 8 | 1,714,502 → 1,450,592 | −15.39% | 857,659 → 674,611 | 8 | 6703639578269800360 |
| 16 | 4,217,215 → 3,531,083 | −16.27% | 2,119,067 → 1,674,647 | 16 | 9567212435667959152 |
| 32 | 11,682,174 → 9,894,566 | −15.30% | 5,981,931 → 4,760,639 | 32 | 5339893095597248240 |

Every size offered two priority actions and requested one payment plan. All 15 Wolfrider and 60 payment rows matched on outputs, ordered witnesses and work counters (combined digests `43c5610d…` and `f67f90ca…`). The nine priority, payment and exile observation, continuation and capture records at 8/16/32 matched byte for byte (SHA-256 `ba687ce436be85988eaae50f11a7ec72b3d2e82f81ac2b600da417939e8e0bdb`). The last doubling still costs 2.80× the instructions, compared with 2.77× on this pass base. The earlier 1.90% excess against the stack parent on 761 matched rollouts remains a separate measurement.

The default-feature release controls used the same lockfile and machine. All 512 games reproduced 116,980 steps and digest `14244426205035033196` (36.085B → 36.067B retired instructions, −0.05%). All 120 search decisions reproduced the three score digests, action counts, 22,720 simulations and zero cap hits (678.500B → 677.548B, −0.14%). Each pair ran once, base first. Wall times were 12.22 / 6.61 seconds for games and 448.75 / 410.51 seconds for search on the contended host.

Directed debug checks passed for 46 coupled-payment and layer-cache tests (4m 25s build, 2.27s tests), two Wolfrider tests (2m 32s build, 0.08s tests), and four benchmark self-tests (2m 59s build, 6.18s tests). The Wolfrider restore checked all three exiled cards in the receipt. The positive-fee test exercised a second funding source after spending floating red would have stranded the enclosing cost. The pass verifier against `0cbb733fd` passed at `8847141d6` in 600.441s with 2,386 Rust and 218 Python tests. Full debug Rust, CI Engine Budget and Academy end-to-end checks remain deferred to CI.

Performance review can now isolate the remaining 16→32 cold-priority growth in `bench_states wolfrider-shortfall` before choosing another change in `flow/mana/coupled.rs`. The curated controls compare this slice with its immediate base. The 761 matched rollouts against the stack parent were last measured in the preceding review.

#### Performance review after Slice 20 — iterate on the first mana output

Pass 10 proposed removing the fork that paid a zero mana fee. Slice 20 saved 15.3–16.3% of cold Wolfrider priority instructions at 8/16/32 Clones against `0cbb733fd`. It retained the ordered payment witnesses, the nine checkpoint records and the positive-fee fallback. Its full release controls matched the pass base across 512 games and 120 search decisions (−0.05% and −0.14% instructions, one pair each). Those small differences do not establish a curated speedup. Its 16→32 priority cost still grew 2.80×. Pass 10 had no post-change CPU profile or land-color control.

**Release controls.** Stack parent `fe619c490` and engine `8847141d6` used separate clean source archives, the same M4 Max, rustc 1.98.1, lockfile and default-feature release builds. The candidate engine tree matches review checkout `e4d137327`. Both drivers used the recorded matched workloads. Each row measures the uninstrumented process with `/usr/bin/time -l`.

| Workload | Parent / candidate, billion instructions | Change | Parent / candidate wall, s |
|---|---:|---:|---:|
| 499 matched games | 35.218 / 35.178 | −0.11% | 4.62 / 4.05 |
| Four search decisions, parent first | 29.929 / 30.502 | +1.91% | 3.57 / 3.36 |
| Same prefix, candidate first | 29.948 / 30.467 | +1.73% | 3.87 / 2.58 |

The games matched on 114,052 steps, zero caps and digest `13008220047611024992`. All four prefix runs matched on offers 2/2/6/2, 768 simulations, zero caps and score digest `1444c9457215e5632ba1cad00fd27c63018945546abed2bfc9bd9c536c4eda4d`. The full stack-parent trajectories differ under the rules correction. Separate Mach CPU profiles reproduced the prefix score. Board construction appeared in 618/3,819 parent and 108/683 candidate main-thread samples. Spell affordability appeared in 282 and 47 respectively. Neither profile sampled the zero-fee funding function.

A separate benchmark-feature driver counted instructions around each native post-root step, outside trace serialization. Both run orders reproduced the previously recorded SHA-256 for each revision's 768 serialized offer/index traces and all winners. Excluding the same seven divergent playouts left 761 pairs and 180,587 steps. The 19,140 casts accounted for 315–319M additional instructions, passes for 235–243M, attacker declarations for 227–232M and land plays for 177–181M. Payment confirmations saved 21–25M. The diagnostic totals include counter-read overhead and benchmark instrumentation. Their 1.25–1.30B excess cannot be used as the size of the 0.52–0.57B release regression. The data locate overhead across several kinds of step. The earlier paired board counts already ruled out an aggregate excess of cast rebuilds.

**Cold priority.** A temporary driver changed one of the two Swamps in the shortfall fixture to a Mountain, leaving two graveyard cards and the same Clones and sacrifice requirement. Each row averages 80 cold native action enumerations. The root fork and payment-cache reset were outside the counters. Allocation traffic was measured on a separate enumeration. Both boards offered two actions and requested one plan at every size.

| Clones | Two Swamps, instructions / bytes / rebuilds | Swamp and Mountain, instructions / bytes / rebuilds |
|---:|---:|---:|
| 8 | 1,450,857 / 674,611 / 8 | 305,468 / 107,224 / 1 |
| 16 | 3,568,252 / 1,674,647 / 16 | 462,986 / 153,680 / 1 |
| 32 | 9,895,855 / 4,760,639 / 32 | 772,384 / 246,592 / 1 |

With a Mountain, a fixed source supplies red after the first sacrifice. The ordered witness digest was `14941535605286724042` at all three sizes. The two-Swamp board reproduced all three stock witness digests in Slice 20's table. Its canonical witness uses the first output of every Clone except the last, which supplies red. Its last doubling cost 2.77× the instructions and 2.84× the bytes. The Mountain control cost 1.67× the instructions with one rebuild. These different legal positions isolate the cost of pursuing the long witness.

A separate CPU profile repeated cold enumeration 1,200 times at each of 16 and 32 Clones. At 16, 98/333 samples inside enumeration included a game clone. The direct callers were the mana output trial (61) and the producing-source trial (37). At 32 the split was 54 and 42 of 420 samples. The release call sites lead from `Game::clone` to `CoupledSearch::after` for the respective candidates. No sampled clone came from zero-fee funding. Source construction also appeared in 78/420 samples at 32. General layer evaluation, priority enumeration and the cost of copying game history remain engine-performance follow-ups.

**Next experiment.** In `managym/src/flow/mana/coupled.rs`, try the first native mana output on the fork already created for a zero-fee producing activation. The pre-activation state is still available at the producing-source trial. If that first output fails, reconstruct the output-choice checkpoint once through the same native activation and fee completion, then try the remaining modes in their original order. Limit the experiment to the direct zero-fee route. Preserve replacement choices, positive-fee retries, payment-step order, prefix-tap restoration and failure memoization. The last Clone on the two-Swamp board exercises fallback to red. Compare both land controls and the 8/16/32 stock witnesses in `managym/examples/bench_states.rs`. Keep the change only if it saves instructions after accounting for fallback, with the same aliases, colors, receipts and snapshot continuations. The profiles support a local experiment and supply no estimate of curated search savings.

**Behavior checks.** The release driver reproduced all 60 payment, eight entry, 20 Feed and 15 Wolfrider rows' combined digests (`f67f90ca…`, `676a0ed5…`, `3f64fdb0…`, `43c5610d…`). The 51 observation, continuation and capture records reproduced SHA-256 `bce8f560…d13628`, and the nine Wolfrider records reproduced `ba687ce4…e0bdb`. Feed selection at 32/64 Foods still allocated 334,450/665,404 bytes with one rebuild each. Its last measured instruction ratio was 2.22×. Debug checks passed for 31 coupled payment, memoization and snapshot tests, 24 Wolfrider and day/night tests, and four benchmark self-tests. The full debug Rust suite, CI Engine Budget and Academy end-to-end checks remain deferred to CI.

#### Slice 21 — reuse the first output fork in a graveyard-shortfall proof

Pass base `ee91a28c1`, engine `699797e8c`. Slice 20 removed the zero-fee funding fork. The next profile found 54 of 420 cold-priority samples at the output fork. The search now tries the first output on the producing activation's game. If that output fails, the search repeats the native activation and zero-fee completion from the parent once, then tries the remaining modes in order. An intervening payment or replacement choice leaves the retry with its ordinary checkpoint.

The first implementation applied this to every coupled payment. Although it saved 13.69% of cold-priority instructions at 32 Clones, the default-feature curated search prefix cost 1.32% more instructions and 0.96% more in reverse order. The 512-game control also rose 0.69% and 0.47%. The retained implementation limits reuse to graveyard shortfalls, borrows the producing source across the native transition and handles mode trials in their own function.

Cold priority on the M4 Max with rustc 1.98.1. Each instruction figure averages 80 enumerations from separate forks with the payment cache cleared. Each allocation figure covers one enumeration. Setup and root forking precede measurement.

| Clones | Two Swamps, instructions before → after | Allocated bytes before → after | Swamp and Mountain, instructions before → after | Allocated bytes before → after |
|---:|---:|---:|---:|---:|
| 8 | 1,471,928 → 1,368,026 (−7.06%) | 674,611 → 611,004 | 313,114 → 289,311 (−7.60%) | 107,224 → 95,739 |
| 16 | 3,530,990 → 3,147,648 (−10.86%) | 1,674,647 → 1,443,140 | 460,492 → 439,509 (−4.56%) | 153,680 → 139,283 |
| 32 | 9,912,496 → 8,599,409 (−13.25%) | 4,760,639 → 3,934,596 | 787,966 → 758,563 (−3.73%) | 246,592 → 226,371 |

Each board still offered two priority actions and requested one plan. On two Swamps, retrying the final sacrifice for red costs one extra board rebuild (9/17/33). It preserves all three ordered witness digests from Slice 20. The Mountain board kept one rebuild and witness `14941535605286724042` throughout. Both builds produced identical checkpoint observations, continuations and captures at all three sizes on each board (SHA-256 two Swamps `ba687ce4…e0bdb`, Mountain `d6f5ab27…1c8a3`). All 15 stock Wolfrider rows and all 60 payment rows matched in output and ordered witness (combined digests `43c5610d…` and `f67f90ca…`). A debug test names each step for two sacrifices, including white from the first and red from the last.

Default-feature release controls covered 512 games, the first four decisions of seed 1, and the full CI search driver. With the candidate first, games took 35.992B instructions against 36.068B at base (−0.21%) and search took 30.488B against 30.551B (−0.21%). Against the initial base run the repeated candidate differed by −0.03% and +0.10%. All runs reproduced 116,980 game steps and digest `14244426205035033196`, and 768 simulations, offers 2/2/6/2, zero cap hits and score digest `1444c945…4eda4d`. The full `bench_search` run repeated the retained Slice 20 binary (the engine tree matches the pass base) against a fresh release build of `699797e8c`. Base and candidate matched on all three score digests, ordered action counts, 120 decisions, 22,720 simulations and zero caps. They retired 675.904B and 674.393B instructions (−0.22%) in 286.19s and 96.08s on the contended host. The paired controls establish no curated speedup.

The retained code passed 55 directed debug payment, memoization, snapshot and layer checks (1m 31s build, 1.76s tests), including the explicit red retry. All four debug `bench_states` self-tests passed (1m 43s build, 2.20s tests). The pass verifier against `ee91a28c1` passed at `699797e8c` in 782.215s with 2,386 Rust tests and 218 Python tests. The card checks included the five mana colors, redirected sacrifice and exact restore of Wolfrider's exile receipt. Full debug Rust, CI Engine Budget and Academy end-to-end checks remain deferred to CI.

The last two-Swamp doubling still costs 2.73× instructions (2.81× on this pass's base, 2.77× in the preceding review). Performance review owns the remaining scaling in `managym/examples/bench_states.rs` and the separate stack-parent comparison in `managym/examples/bench_search.rs`. The +1.73–1.91% parent-relative result and the 761 matched-rollout attribution come from the preceding review. This pass did not rerun them.

#### Performance review after Slice 21 — decision pass 12

Pass 11 proposed reusing the producing activation's fork for the first output. Against its pass base, the retained version saved 7.06%, 10.86% and 13.25% of cold Wolfrider priority instructions at 8, 16 and 32 Clones. It kept all three ordered witnesses, including the final retry for red. Extending the change to every coupled payment regressed both curated controls and was discarded. The retained implementation's full 512-game and 120-decision comparisons in Slice 21 support a local payment gain only.

**Curated workloads.** This review compared clean archives of stack parent `fe619c490` and engine `699797e8c` on the same M4 Max with rustc 1.98.1. The candidate's engine tree `a07b952be` matches review HEAD `45cae7d54`. The matched drivers and Cargo.lock were byte-identical across the two separate, default-feature release builds. With the one-minute load average above 35, the comparison uses process retired instructions.

| Workload | Parent / candidate, billion instructions | Change | Parent / candidate wall, seconds |
|---|---:|---:|---:|
| 499 matched games | 35.247 / 35.099 | −0.42% | 11.30 / 7.24 |
| Four search decisions, parent first | 29.908 / 30.486 | +1.93% | 4.30 / 4.71 |
| Same prefix, candidate first | 29.974 / 30.483 | +1.70% | 14.55 / 10.00 |

The games reproduced 114,052 steps, zero caps and digest `13008220047611024992`. Both search orders reproduced offers 2/2/6/2, 768 simulations, zero caps and score digest `1444c945…4eda4d`. Separate CPU profiles reproduced that score. Board construction appeared in 254/1,547 parent and 282/1,716 candidate samples. Spell affordability appeared in 76 and 109 respectively. Neither profile sampled coupled upfront funding.

The preceding implementation pass lacked a fresh stack-parent trajectory comparison. A separate driver read instructions around each native post-root random playout, then replayed it on a sibling, hashing each complete offer and chosen index. The 768-trace lists reproduced SHA-256 `55d56d58…0285` and `8b5df520…7fe4`. With benchmark counters off, the 761 pairs with matching trace, length and winner retired 29.511B / 29.988B instructions across 180,587 steps (+1.62%). In reverse order they retired 29.512B / 30.038B (+1.78%). The other seven followed different trajectories, totaling 1,428 / 1,429 steps. The benchmark-feature build reproduced those same traces but measured +4.28% on the 761 pairs. The two uninstrumented comparisons establish a per-playout excess on unchanged behavior. The CPU profiles have yet to isolate its cause.

**Wolfrider.** To distinguish witness length from board size, the new control tapped the trailing Clones on the two-Swamp board. Each row averaged 80 cold action enumerations after forking and clearing the payment cache. A separate call measured allocation traffic. Every row offered two actions and requested one plan.

| Total Clones | Ready | Instructions per call | Allocated bytes | Boards built | Ordered witness digest |
|---:|---:|---:|---:|---:|---:|
| 8 | 8 | 1,352,300 | 611,004 | 9 | 6703639578269800360 |
| 16 | 8 | 1,664,852 | 723,172 | 9 | 6703639578269800360 |
| 32 | 8 | 2,357,169 | 941,748 | 9 | 6703639578269800360 |
| 16 | 16 | 3,125,968 | 1,443,140 | 17 | 9567212435667959152 |
| 32 | 16 | 4,190,456 | 1,821,908 | 17 | 9567212435667959152 |
| 32 | 32 | 8,572,399 | 3,934,596 | 33 | 5339893095597248240 |

The stock 16→32 doubling still cost 2.74×. Adding 16 tapped Clones raised instructions 34% with the same 16-source witness and 17 rebuilds. Untapping them on that same board then cost another 2.05× and added 16 rebuilds. Both the size of the state at each sacrifice and the length of the first successful path contribute.

A Mach CPU profile of cold priority on 32 ready Clones found source construction in 82/429 samples. Within those 82, 38 were building, deduplicating or storing mana output choices. The full game clone appeared in 49/429 samples, including 40 directly from `ManaProducer::begin`. On the 32-Clone control with 16 ready, source construction appeared in 49/257 samples and output construction in five. These are sample counts from separate profiled runs.

A live payment probe opened Wolfrider on the 32-ready board, forked before each native action, and chose the first available producing Clone and white whenever offered. Across 32 sacrifices, every one of the 496 surviving Clone comparisons retained the same effective `Arc<Characteristics>` and activation list. Distinct sources retained their own identities. This tests whether previously computed output choices could be reused along the long payment path. It does not measure a saving.

**Next pass — iterate.** Test reuse of the existing ordered `ManaChoices` inside one coupled graveyard-shortfall proof in `managym/src/flow/mana/coupled.rs` and `managym/src/flow/mana.rs`. Look up only the modes of the same effective ability at the same slot while its immutable view is retained. Begin with fixed outputs on the effective ability and no tap bonuses. Preserve restricted mana and the first occurrence of each distinct output. Recheck source eligibility, costs, reservations and tap bonuses on the current game. Rebuild the modes on an effective ability change or when a trigger modifies production. Count repeated output constructions in the cold proof itself before and after. The 496 live comparisons give a reference for that count. Compare the ready/tapped controls, the Mountain control, all five colors, red fallback, ordered witnesses and restored receipts in `managym/examples/bench_states.rs` and `managym/cards/tests/cards/vow.rs`. Retain the change only with a measured cold instruction saving and matching curated controls. The remaining cost of cloning each producing game and the separate matched-search excess remain open.

**Behavior.** All 60 payment, eight night-entry, 20 Feed and 15 Wolfrider benchmark rows reproduced their combined digests (`f67f90ca…`, `676a0ed5…`, `3f64fdb0…`, `43c5610d…`). The 51 observation, continuation and capture records matched SHA-256 `bce8f560…d13628`, and the nine stock Wolfrider records matched `ba687ce4…e0bdb`. Feed selection allocated 334,450 / 665,404 bytes and rebuilt once at 32 / 64 Foods. Its last measured instruction ratio remains 2.22×. Directed debug checks passed for 32 coupled-payment, memoization and snapshot tests, 24 Wolfrider/daybound/night tests, 11 spell-payment tests and four benchmark self-tests. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI. General priority enumeration, layer evaluation and game-history cloning remain engine-performance follow-ups.

#### Slice 22 — reject proof-local reuse of ordered mana outputs

Pass base `21d2d4dfd`. Slice 21 saved 13.25% of cold Wolfrider priority instructions at 32 ready Clones. Its follow-up observed stable abilities in 496 surviving Clone comparisons during live play. This pass counted output construction inside the cold proof itself. The 32-Clone witness built 528 ordered lists, including 496 repeats.

Both experiments kept one entry per permanent and finalized ability slot for the lifetime of a graveyard-shortfall proof. Each entry held the immutable ability list and the existing ordered `ManaChoices`. Eligibility, costs, reservations and tap bonuses were checked on the current game. The first version consulted an optional cache in the shared source scan. The second specialized the scan, consulting the cache only for activated taps on boards without mana triggers. Both versions were reverted after the curated workloads regressed.

Cold priority on the M4 Max with rustc 1.98.1. A temporary benchmark-feature driver counted constructions within the proof and read retired instructions around 80 native enumerations per board. Root forking, payment-cache reset and result serialization were outside the instruction counter. The table compares the base with the specialized version.

| Lands | Total / ready Clones | Lists built, base → trial | Instructions, base → trial | Change |
|---|---:|---:|---:|---:|
| Two Swamps | 8 / 8 | 36 → 8 | 1,347,577 → 1,310,916 | −2.72% |
| Two Swamps | 16 / 8 | 36 → 8 | 1,680,813 → 1,642,261 | −2.29% |
| Two Swamps | 32 / 8 | 36 → 8 | 2,326,944 → 2,296,831 | −1.29% |
| Two Swamps | 16 / 16 | 136 → 16 | 3,142,854 → 2,999,767 | −4.55% |
| Two Swamps | 32 / 16 | 136 → 16 | 4,185,040 → 4,022,551 | −3.88% |
| Two Swamps | 32 / 32 | 528 → 32 | 8,610,885 → 7,931,619 | −7.89% |
| Swamp and Mountain | 8 / 8 | 15 → 8 | 290,922 → 282,474 | −2.90% |
| Swamp and Mountain | 16 / 16 | 31 → 16 | 449,193 → 429,542 | −4.37% |
| Swamp and Mountain | 32 / 32 | 63 → 32 | 751,703 → 717,945 | −4.49% |

Both trials eliminated the same repeats. The first saved 7.13% of instructions on the 32-ready stock board. The specialized trial's last doubling still cost 2.64× versus 2.74× at base. On that 32-ready board, both trials reduced cold priority allocation traffic from 3,934,596 to 3,819,688 bytes. Opening payment and taking its first choice grew by 1,648 and 4,956 bytes respectively. Each trial preserved the two ordered priority offers, one plan, board counts and ordered witness digest in every row. The 15 stock Wolfrider rows and 60 payment rows reproduced their workload digests (`43c5610d…` and `f67f90ca…`). All 27 priority, payment and exile records of observations, continuations and captures across the nine boards matched their base hashes.

**Release controls.** Separate default-feature builds of the unchanged CI drivers ran on the same machine and lockfile. Instructions are for the whole process via `/usr/bin/time -l`. Both trials reproduced 116,980 steps, zero caps and digest `14244426205035033196` over 512 games. All 120 search decisions matched on ordered action counts, the three score digests, 22,720 simulations and zero caps.

| Workload | Base, billion instructions | Optional lookup | Specialized scan |
|---|---:|---:|---:|
| 512 games, base first | 35.983 | 36.255 (+0.76%) | 36.271 (+0.80%) |
| 120 search decisions, base first | 674.740 | 684.233 (+1.41%) | 684.028 (+1.38%) |

Running the 512 games in reverse order reproduced both increases (+0.84% and +0.88%). The release controls reject both implementations despite the cold saving. They do not identify the cause of the extra instructions in the curated runs. The earlier 1.62–1.78% excess on 761 matched stack-parent rollouts remains a separate result from decision pass 12.

The optional-lookup trial passed 49 directed debug payment and layer tests (2m 02s build, 2.53s tests) and four benchmark self-tests (2m 26s build, 4.35s tests). The specialized trial passed the same 53 checks (1m 26s build, 2.76s tests). A temporary test covered repeated restricted modes, a green tap bonus on a sibling fork and a different effective ability in the same slot. Both Wolfrider card tests passed on the specialized trial (1m 09s build, 0.03s tests), including five colors, redirected sacrifice and exact snapshot replay through the three-card exile receipt. The engine witness test checked the final retry for red. After reverting both trials, the managym tree matched the pass base. The pass verifier against `21d2d4dfd` selected no checks for the three scratch files (0.16s). Full debug Rust, CI Engine Budget and Academy end-to-end checks remain deferred to CI.

The retained engine is Slice 21. Performance review can return to the remaining board rebuilds and producing-game forks in `managym/src/flow/mana/coupled.rs` using the ready/tapped and Mountain controls in `managym/examples/bench_states.rs`. Repeating this output-cache experiment alone would leave the long witness and its per-sacrifice rebuilds in place.

#### Performance review after Slice 22 — decision pass 13

Pass 12 asked whether reusing ordered mana outputs could save cold Wolfrider work while preserving curated performance. Both trials eliminated all 496 repeat constructions on the 32-ready board and preserved its witness. The better cold result saved 7.89% of instructions. The same-machine default-feature release comparisons above reject both trials. Across 512 games the trials added 0.76–0.88% instructions in both run orders. Across 120 search decisions they added 1.38–1.41%, with the same action counts, score digests, simulations and caps. Neither trial has a CPU profile attributing its curated regression. Both were reverted.

I verified that review HEAD `d4ec6c050`, trial base `21d2d4dfd` and retained engine `699797e8c` have the identical `managym` tree `a07b952be`. The stack parent's two curated drivers and lockfile also match. The release numbers and trajectory comparison therefore carry forward from the measurements above. The retained engine still costs 2.74× as many instructions when doubling from 16 to 32 ready Clones. Its 761 matching stack-parent playouts cost 1.62–1.78% more instructions in pass 12. The other seven playouts changed under the corrected rules. At 32→64 Foods the last measured selection cost grew 2.22×.

A fresh Mach CPU profile on the retained engine repeated 9,000 cold enumerations on two Swamps and 32 ready Clones. Each call used a fresh fork, cleared the payment cache and reproduced two offers, one plan and ordered witness digest `5339893095597248240`. Of 781 running-thread samples inside enumeration, 102 included a game clone and 89 included both that clone and `ManaProducer::begin`. Another cost was visible in the failure memo. Of 38 samples in named `CoupledMemoKey` functions, 15 belonged to the visit immediately after the producer began its activation, verified from the release call site. This key copies permanents, zones and the suspended activation. On this board the payment has no counted tap left and its mana fee is zero. The only next step is native upfront completion. Sample counts establish where to experiment. The saving and the effect on repeated failures remain unmeasured.

**Iterate.** In `managym/src/flow/mana/coupled.rs`, test going directly from that producing activation to the existing `fund_upfront` for the forced zero-fee case. Keep native life and source checks, the recorded spend step, prefix-tap restoration and failure memoization at the successor. Count intermediate keys, successor visits and memo hits on both successful and failed proofs. Compare cold instructions on the two-Swamp, tapped-Clone and Mountain controls in `managym/examples/bench_states.rs`. Retain the change only if it pays off with the same witnesses, five color choices, red retry and restored receipt, and with both curated release controls intact.

All 50 manual-payment debug tests passed on the retained tree in this review, including positive fees, replacement order, Citadel memo hits, snapshot decision context and the final retry for red. Slice 22 supplied the separate card and capture comparisons. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI. General game-history copying and layer evaluation remain `engine-performance` follow-ups.

#### Slice 23 — failure memoization after forced mana payment

Base `f6d296bff`. The preceding profile attributed 15 samples to constructing or hashing the intermediate key after starting a graveyard-shortfall mana producer. The trial called the existing `fund_upfront` directly when that activation had no counted taps left and its mana value was zero. That path still checks the source and life, records the spend step, restores the prefix-tap budget and visits the successor through the failure memo.

Cold Wolfrider priority, release benchmark build on the M4 Max. Each cell is the median retired instructions across 80 fresh enumerations after warmup. The temporary driver used the stock shortfall recipe, tapped trailing Clones or substituted one Mountain. Root preparation, cache reset and serialization were outside the instruction counter. Both arms counted memo operations.

| Lands | Total / ready Clones | Base instructions | Trial instructions | Change |
|---|---:|---:|---:|---:|
| Two Swamps | 8 / 8 | 1,338,786 | 1,248,538 | −6.74% |
| Two Swamps | 16 / 8 | 1,660,133 | 1,548,460 | −6.73% |
| Two Swamps | 32 / 8 | 2,308,579 | 2,159,531 | −6.46% |
| Two Swamps | 16 / 16 | 3,101,891 | 2,882,001 | −7.09% |
| Two Swamps | 32 / 16 | 4,179,128 | 3,878,816 | −7.19% |
| Two Swamps | 32 / 32 | 8,567,353 | 7,942,521 | −7.29% |
| Swamp and Mountain | 8 / 8 | 286,304 | 270,769 | −5.43% |
| Swamp and Mountain | 16 / 16 | 434,667 | 422,124 | −2.89% |
| Swamp and Mountain | 32 / 32 | 746,912 | 730,908 | −2.14% |
| No lands, unpayable | 2 / 2 | 3,096,232 | 2,943,990 | −4.92% |

With two Swamps and 32 ready Clones, memo keys fell from 100 to 68. All 32 forced intermediate keys disappeared. Both searches visited all 32 successors and had zero memo hits. The Mountain board removed one intermediate key at every size and visited one successor. On the failed proof, keys fell from 85 to 73 while all 12 successor visits and all 35 memo hits remained. The two-Clone board offered only pass in both arms. The nine payable boards kept both priority actions, each ordered witness and their checkpoint observation and capture hashes. All 15 stock benchmark rows kept their work counts and combined digest `43c5610d0644b956429d71f54249681b29ee1ada501d1a472799e1763c52f623`.

Allocation traffic for stock cold priority at 32 fell from 3,934,596 to 3,514,564 bytes. Doubling from 16 to 32 ready Clones still cost 2.76× in both arms. The shortcut reduces work per activation while the ordered witness continues to visit every ready Clone on the two-Swamp board.

The locked, default-feature release drivers matched on every deterministic output. All 512 games took 116,980 steps with zero caps and digest `14244426205035033196`. Search matched all three full score digests, ordered action counts, 22,720 simulations and zero caps.

| Workload and run order | Base, billion instructions | Trial, billion instructions | Change |
|---|---:|---:|---:|
| 512 games, base first | 35.906 | 36.253 | +0.97% |
| 512 games, trial first | 35.895 | 36.208 | +0.87% |
| 120 search decisions, base first | 674.297 | 683.546 | +1.37% |

The trial passed 68 manual-payment and layer-cache debug tests (94.52 s including build), both Wolfrider card tests (59.79 s) and four benchmark self-tests (107.92 s). These covered all five colors, the final retry for red, positive fees, replacement order, the three-card exile receipt after restore and rejection with two sacrifices and only two mana.

Rebuilding the restored base engine with the compiler cache disabled reproduced both original release executables byte for byte. The rebuilt 512-game control retired 35.912B instructions (+0.014% against the original base). An attempted debugger run yielded no hit count before termination. The curated increase remains unattributed.

**Disposition.** Reverted the shortcut and its trial assertion. The recorded cold saving did not meet the curated workload condition. The pass verifier against `f6d296bff` selected no checks for the three scratch files (0.13 s). All planned rules changes are already built. Performance review should attribute the repeated release increase before choosing another implementation in `managym/src/flow/mana/coupled.rs`. The separate 1.62–1.78% excess on the 761 matched stack-parent playouts remains unexplained. Full debug Rust, the CI Engine Budget and Academy end-to-end remain with CI.

#### Performance review after Slice 23 — decision pass 14

Pass 13 asked whether a forced zero-fee activation could skip its intermediate failure key. Slice 23 removed all 32 such keys on the 32-ready Wolfrider board, saved 7.29% of cold priority instructions and retained all 35 memo hits on the failed control. The offers, ordered witnesses, checkpoint observations and captures matched. The shortcut was reverted after the curated controls regressed. The retained engine is still `699797e8c`. Its `managym` tree matches both the trial base `f6d296bff` and review HEAD `41abbbf92` (`a07b952be`).

**Independent release comparison.** On the same M4 Max with rustc 1.98.1, I rebuilt the archived base and replayed the Slice 23 source edit in that archive. Both arms used the same path, locked dependencies, default features and unchanged CI drivers. The rebuilt base's machine-code sections matched the retained executables byte for byte. Each instruction reading covers one uninstrumented process.

| Workload | Base | Trial | Change | Behavior in both arms |
|---|---:|---:|---:|---|
| `bench_steps`, 512 games | 35.915B | 36.225B | +0.86% | 116,980 steps, digest `14244426205035033196`, zero caps |
| `bench_search`, 120 decisions | 674.968B | 683.587B | +1.28% | Same ordered action counts and three full score digests, 22,720 simulations, zero caps |

**Where the regression occurs.** The earlier debugger run supplied no hit count. Separate LLVM coverage runs on the retained source reproduced both complete workload outputs and counted **zero** calls to `CoupledSearch::visit`, `expand` and `ManaProducer::begin` in either workload. The shortcut is inside that search. Separate CPU profiles also reproduced the outputs. The executable code changed outside the edited function. For example, the layer evaluator used by `compute_board` occupied 19,588 bytes at base and 20,688 in the trial. It accounted for 1,276/32,374 base and 900/20,825 trial search PC samples. This rules out executing the shortcut as the source of the curated increase. The samples do not assign that increase to the evaluator or quantify the contribution from any single function.

**Next experiment.** Move the comparison to the branch's pre-announcement cast-cost check in `managym/src/flow/play.rs`. Coverage counted 260,934 calls to `spell_cost_reads_the_game` in the games and 6,663,868 in search, with zero hypothetical stack moves in both. The retained search CPU profile had 11 samples in `layer_board` and eight in `functioning_object_statics_indexed` at the two call sites in this check. Test borrowing the cached cost-reduction flag with `with_layer_board` and skipping object ability context when the object's printed static list is empty. Keep the full functioning-ability and announcement checks for qualifying reductions. Measure the check on matched play and rerun both default-feature release controls. Use Gran-Gran's graveyard Lesson in `managym/cards/tests/cards/tla.rs` and Tolarian Terror in `managym/cards/tests/cards/dmu.rs` as positive controls.

**Iterate.** The retained engine's 1.62–1.78% excess on 761 matched stack-parent playouts remains open. The seven changed trajectories stay outside that comparison. The new profile establishes a frequent branch-specific cost, though its recoverable share is unknown. Cold priority still costs 2.76× on the 16→32 ready-Clone doubling in Slice 23, and Feed selection last measured 2.22× on 32→64 Foods. All 50 manual-payment debug tests passed again, including the final red retry and failure memoization. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI. General layer evaluation and history copying remain separate engine-performance work.

#### Slice 24 — cost reductions before announcing a spell

Pass base `35c40776d`. Pass 14 counted 6,663,868 calls to `spell_cost_reads_the_game` during search and zero hypothetical stack moves. It did not measure the cost of those calls on matched positions. The trial in `managym/src/flow/play.rs` borrowed the layer board to read its reduction flag and skipped the object's zone and ability lookup when its printed statics were empty. Either kind of game-dependent reduction still used the existing announcement fork.

Same M4 Max, rustc 1.98.1, locked release builds, default features. The columns give process retired instructions in billions. The prefix used seed 1 with the CI driver's decision limit set to four. Time varied with host load.

| Workload | Base | Trial | Change |
|---|---:|---:|---:|
| 512 games, base first | 35.946 | 36.030 | +0.23% |
| 512 games, trial first | 36.028 | 36.091 | +0.18% |
| 120 search decisions, base first | 675.509 | 675.929 | +0.06% |
| Four search decisions, base first | 30.536 | 30.530 | −0.02% |
| Four search decisions, trial first | 30.639 | 30.703 | +0.21% |

All games finished in 116,980 steps with digest `14244426205035033196`. Search matched every ordered action count and all three full score digests, with 22,720 simulations and zero cap hits. Both prefix orders reproduced offers 2/2/6/2, 768 simulations, zero cap hits and score digest `1444c9457215e5632ba1cad00fd27c63018945546abed2bfc9bd9c536c4eda4d`.

The trial passed 53 directed debug checks including Gran-Gran's third Lesson, Tolarian Terror's graveyard discount, all 50 manual-payment tests and stale-board rejection (2m 53s build, 1.705s tests). Five cast layer-cache tests and all four `bench_states` self-tests passed (5m 14s build, 6.627s tests).

**Cost of the check.** A separate diagnostic compared both implementations at each call on the four-decision prefix. They agreed 404,989 times, with zero hypothetical announcements. In 347,950 calls (85.9%), the card had no printed static abilities. Every 128th call also measured each implementation on the same warmed board, alternating which ran first. The initial process counter showed order-sensitive per-call readings. A second run using the calling thread's retired-instruction counter reproduced the full prefix digest and all call counts. In both orders the median saving was 80 instructions on empty statics (2,708 samples) and 11 otherwise (456 samples). Weighting those medians by call count gives about 28.5M instructions, or 0.09% of the 30.5B-instruction prefix. That estimates work inside the warmed check only.

**Disposition.** Reverted the trial. Both release controls reproduced their behavior, and neither full workload saved instructions. Rebuilding the retained engine reproduced both pass-base benchmark executables byte for byte. The separate 1.62–1.78% excess across 761 matched stack-parent playouts comes from pass 12. This pass did not rerun that comparison. Performance review can use those matched playouts to measure the remaining cost of spell affordability outside `spell_cost_reads_the_game` before selecting another engine change. The pass verifier against `35c40776d` selected no checks for the three scratch files (0.93s). Full debug Rust, CI Engine Budget and Academy end-to-end remain with CI.

#### Performance review after Slice 24 — decision pass 15

Pass 14 proposed borrowing the board's cost-reduction flag and skipping the static-ability lookup on cards without printed statics. Slice 24 estimated a 28.5M-instruction saving inside the warmed check, about 0.09% of the four-decision prefix. Its full release runs reproduced the game digest and all three search digests, but used 0.18–0.23% more instructions for 512 games and 0.06% more for 120 search decisions. The shortcut was reverted. Its directed checks covered Gran-Gran and Tolarian Terror. The paired cost across whole playouts was missing from that pass.

**Release comparison.** Review HEAD `d06947b09`, Slice 24 base `35c40776d` and retained engine `699797e8c` share the same `managym` tree, `a07b952be`. Stack parent `fe619c490` and candidate used identical drivers, decks and lockfile on one M4 Max with rustc 1.98.1. The workspace release build used CI's default package selection. This enables fixtures transitively and leaves benchmark instrumentation off. The rebuilt candidate's machine-code sections matched both retained CI executables byte for byte. Selecting only `-p managym` changed that feature set and gave +3.25–3.44% on the search prefix. Use workspace selection to reproduce the following comparisons.

| Uninstrumented workload | Parent / candidate, billion instructions, parent first | Parent / candidate, candidate first | Behavior in both orders |
|---|---:|---:|---|
| 499 matched games | 35.416 / 35.296 (−0.34%) | 35.445 / 35.280 (−0.47%) | 114,052 steps, digest `13008220047611024992`, zero caps |
| First four search decisions, seed 1 | 30.121 / 30.659 (+1.79%) | 30.129 / 30.664 (+1.78%) | Offers 2/2/6/2, 768 simulations, score digest `1444c945…4eda4d`, zero caps |

**Where the instructions went.** A separate driver measured calling-thread retired instructions around one native playout step at a time. It hashed the complete serialized action space and selected index outside the counter. Exactly 761 pairs matched on every offer, index, length and winner across 180,587 steps. The other seven followed different trajectories. The matched steps cost 468M more instructions parent first and 493M more in reverse (+1.56% and +1.64%). Pass 12's counters around entire matched playouts had found +1.62–1.78%.

The 19,140 cast steps accounted for 245M extra instructions in either order. Following each cast through the next published priority or terminal state changed the attribution. For example, the 6,524 casts that first stopped at a payment prompt cost about 118M extra up to that prompt, but only 15–19M extra through the next priority. All cast intervals together covered 51,138 steps and cost 143–151M extra. The other 129,449 steps accounted for 327–351M extra in the interval runs. These intervals include forced actions before the next priority. The event timing required by CR 601.2a makes the first stop alone a poor estimate of recoverable work.

Two Mach CPU profiles per revision reproduced all rollout traces and scores. On the contended host, consecutive identical stacks on the same rollout step were counted once. Spell affordability appeared in 477/8,382 matched-step samples at parent and 569/9,729 at candidate. The trigger index or its builder appeared in 113 and 660 samples respectively. Of the 660 candidate samples, 624 also included pending-event draining and 436 included board construction. These inclusive counts locate work. They do not count index misses or assign the instruction excess to them. The candidate's `flow/triggers.rs` is byte-identical to synced main `88a57c219`, which changed when state triggers are checked. The stack parent predates that sync.

**Iterate.** Compare the exact pre-sync and post-sync commits `5f0d38ed2` and `c6ec227f9` on the same seed-1 cohort from `managym/examples/bench_search.rs`. Both already move spells at announcement. Count trigger-index hits, builds and board rebuilds under event draining in `managym/src/flow/triggers.rs` and `managym/src/flow/layers.rs`, inside and outside the cast intervals. Pair only identical traces. Price the difference with the uninstrumented workspace drivers. This separates work introduced at sync from any extra rebuild at the branch's announcement boundary before another engine change is selected. The earlier results lack this comparison.

All 50 manual-payment debug tests passed again. The retained cold Wolfrider priority still grew 2.76× from 16 to 32 ready Clones in Slice 23's base arm. Feed selection last grew 2.22× from 32 to 64 Foods. Both measurements carry forward on the identical engine tree. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred. General trigger indexing, layer evaluation and history copying belong to `engine-performance` unless a branch-specific excess is isolated.

#### Slice 25 — trigger-index work across the sync

At pass start `c566817d2`, the previous profiles showed more samples in trigger indexing but had no cache counts for the sync. Both `5f0d38ed2` (before sync) and its merge `c6ec227f9` already move the spell at announcement. On one M4 Max with rustc 1.98.1, each archived revision ran the same `bench_search` driver with seed 1, four decisions, 16 worlds, four rollouts and the original 2,000-step cap. Builds used `cargo build --release --locked --example bench_search` with the workspace's default members.

| Uninstrumented process instructions | Before sync | After sync | Change |
|---|---:|---:|---:|
| Before sync run first | 30,689,762,810 | 31,125,684,451 | +1.42% |
| After sync run first | 30,662,212,774 | 31,074,387,832 | +1.34% |

Both orders returned 2/2/6/2 offers, 768 simulations, zero cap hits and score digest `1444c9457215e5632ba1cad00fd27c63018945546abed2bfc9bd9c536c4eda4d`. Separate diagnostic builds paired all 768 rollouts by world seed, world index, root action and rollout. Each pair matched on the BLAKE3 of the length-framed serialized action space and chosen index at every step, including the root, and on its winner. The root steps were counted separately. All 182,016 post-root steps therefore qualify for the sync comparison.

The probe counted cached returns and calls to `build_trigger_index` in `flow/triggers.rs`, and battlefield evaluations at `evaluate_board` in `flow/layers.rs`. Each step from a chosen cast through the next published priority or terminal state belongs to the cast interval. “Event drain” counts only calls nested in `drain_pending_events`. The other rows include all call sites. Each cell gives before → after.

| Post-root scope | Index hits | Index builds | Battlefield evaluations |
|---|---:|---:|---:|
| Cast intervals, 51,597 steps | 287,985 → 499,506 | 116,571 → 119,475 | 130,889 → 131,997 |
| Inside those event drains | 170,605 → 172,410 | 113,974 → 112,169 | 51,740 → 51,310 |
| Outside cast intervals, 130,419 steps | 560,560 → 801,173 | 183,637 → 184,676 | 234,898 → 235,240 |
| Inside those event drains | 299,920 → 302,679 | 165,952 → 163,193 | 51,927 → 49,766 |

Across post-root steps the sync added 3,943 index builds. Checks of state triggers gained 8,507 builds and 447,570 hits as the engine began checking at committed event boundaries. Draining pending events saved 4,564 builds, with 2,591 fewer battlefield evaluations inside the index builder. State-trigger checks used a warm board for every index build in both revisions. The merged layer evaluator also ran 173 prospective entry evaluations, counted separately. At the 768 root steps both revisions built 2,368 indexes and evaluated 2,368 battlefields, with 2,368 additional index hits after sync. The process instruction delta covers every change in the merge. The cost of an individual lookup remains unmeasured.

**The branch's remaining misses.** Adding synced main `88a57c219` and retained engine `699797e8c` to the trace comparison left 761 identical rollouts (180,587 post-root steps). Outside cast intervals, all three post-sync engines had identical counts, including 182,990 index builds and 232,969 battlefield evaluations. Inside the 51,138 cast-interval steps, main built 99,321 indexes, the merge built 118,461 and the retained engine built 100,163. All 842 retained excess builds occurred in event draining. The retained engine still used 2,123 fewer battlefield evaluations across these intervals than main (112,605 versus 114,728).

A further diagnostic counted a cached index dropped when only the hand revision changed and the board read the hand. It reproduced every retained rollout's trace and counts. In every matched rollout, this count equalled the excess cast-interval index builds over synced main. All 842 such invalidations had a resolved `ModifyPt` record on the board. Its power and toughness adjustments are already integers, and its affected object is fixed.

**Fixed and measured.** The layer evaluator now treats a resolved `ModifyPt` on its bound permanent like a resolved base-power setting. On all 761 shared rollouts the cast-interval index-build count now equals synced main's, rollout by rollout. The change saved 842 battlefield evaluations and 842 index builds. The hand-only invalidation count fell to zero. All 768 pre-change traces, lengths and winners matched, including the seven that differ from synced main.

| Full release workload | Before / after, base first (billions of instructions) | Before / after, change first | Behavior in both orders |
|---|---:|---:|---|
| 512 games | 35.898 / 35.884 (−0.039%) | 35.870 / 35.849 (−0.059%) | 116,980 steps, digest `14244426205035033196`, zero caps |
| 120 search decisions | 674.047 / 673.376 (−0.100%) | 673.894 / 673.528 (−0.054%) | All ordered action counts and three score digests matched, 22,720 simulations, zero caps |

The small instruction reduction appeared in both orders. Host contention varied the elapsed times. This closes the measured branch-specific excess in index builds. The earlier stack-parent instruction difference includes other work and was not remeasured after the fix. General state-trigger and layer costs remain with engine-performance.

**Verification.** All 18 cache tests, 50 manual-payment tests and four debug `bench_states` self-tests passed (4m 36s build, 6.370s tests). The tests cover a fixed bonus on an animated land and an independent hand threshold that changes an Ogre's power while its resolved bonus remains. After a 1m 43s benchmark-feature build, the 60 payment rows and eight night-entry rows reproduced their recorded combined digests (`f67f90ca…` and `676a0ed5…`). Cold Wolfrider priority built 5/9/17 boards at 4/8/16 Clones. Night entry at size 32 still required one evaluation without the ability-removing static and two with it. The pass verifier against `c566817d2` passed at `8c859dc95` in 379.031s, covering 2,386 Rust tests and 218 Python tests. Full debug Rust, CI Engine Budget and Academy end-to-end remain with CI.

#### Performance review after Slice 25 — decision pass 16

Pass 15 asked which trigger-index work came from the sync and which came from moving a spell at announcement. Slice 25 found 3,943 additional post-root index builds across the sync, then removed the remaining 842 excess cast-interval builds relative to synced main. A resolved power/toughness bonus has a fixed target and integer adjustments. Other abilities can still make the board depend on hand size. The 761 matched rollouts now agree with main on cast-interval index builds individually. Against the preceding engine, Slice 25 saved 0.039–0.059% of full-game and 0.054–0.100% of full-search instructions with unchanged digests. That pass lacked a post-fix instruction comparison on the matched rollouts.

**Costs after the fix.** Clean archives of stack parent `fe619c490`, synced main `88a57c219` and review HEAD `330c1506f` used the same M4 Max, rustc 1.98.1, lockfile, curated decks and workspace-default release build without benchmark instrumentation. The candidate engine tree `1b54d1fcf` matches `8c859dc95`. All three arms used the pass-15 seed exclusions for games and the first four seed-1 decisions for search. Each cell gives billions of instructions in two runs. The first ran parent, main, then candidate. The second reversed that order.

| Workload | Stack parent | Synced main | Candidate |
|---|---:|---:|---:|
| 499 games, process total | 35.183 / 35.148 | 34.841 / 34.794 | 35.049 / 35.016 |
| Four search decisions, process total | 29.992 / 29.895 | 30.225 / 30.191 | 30.442 / 30.409 |
| 761 identical post-root playouts, calling thread | 29.517 / 29.506 | 29.787 / 29.750 | 29.961 / 29.954 |

All games finished in 114,052 steps with digest `13008220047611024992`. Every search returned 2/2/6/2 offers, 768 simulations, zero caps and score digest `1444c945…4eda4d`. The last row times native random playouts separately. A sibling replay hashed each length-framed serialized action space and selected index, including the root. The 761 pairs agreed across all three arms on trace, length and winner across 180,587 post-root steps. Seven differing trajectories are excluded. Candidate games cost 0.38% less than stack parent and 0.60–0.64% more than synced main. Matched playouts cost 1.50–1.52% more than parent and 0.58–0.69% more than main. The sync explains part of the parent comparison. Equal index-build counts leave a smaller per-playout cost open.

Separate sampling profiles reproduced the digests. On main and candidate respectively, board evaluation appeared in 579/3,025 and 242/1,446 rollout samples, and trigger-index lookup or construction appeared in 240 and 112. In the game profiles board evaluation appeared in 586/5,155 and 343/3,421 step samples. These inclusive counts on a contended host do not assign the residual to either operation. General layer evaluation and trigger indexing remain with `engine-performance`.

**Feed the Cycle.** The stock recipe doubles both Food permanents and graveyard cards. A diagnostic varied them independently and measured the native step selecting the first Food from the payment checkpoint. Each cell is median calling-thread instructions in millions across 41 fresh forks, with setup and forking outside the counter. At each Food count, the measured cells kept the same number and ordered digest of payment witnesses.

| Foods | 16 graveyard cards | 32 graveyard cards | 64 graveyard cards |
|---:|---:|---:|---:|
| 16 | 0.807 | 0.886 | 1.016 |
| 32 | 1.470 | 1.563 | 1.686 |
| 64 | 3.229 | — | 3.432 |

The 64-Food/32-card fixture did not produce the payment checkpoint. At a fixed 16 graveyard cards, doubling from 32 to 64 Foods still cost 2.20×. Separate profiles at those two sizes placed 47/440 and 160/868 step samples in `joins_graveyard_unreplaced` called from `sacrifice_payment_choices`. For each eligible Food, the die-to-exile and graveyard departure checks each traverse functioning replacement sources on the same board. The 64-Food control kept 66 plan requests and witness digest `10075843468334607680`. Stock selection allocated 334,450 / 665,404 bytes at 32 / 64. Cold Wolfrider priority also remains superlinear. At 16 / 32 ready Clones it still allocated 1,443,140 / 3,934,596 bytes and built 17 / 33 boards. All 15 Wolfrider rows reproduced combined digest `43c5610d…52f623`.

**Iterate on the Food selection.** In `managym/src/flow/mana.rs` and `managym/src/flow/proposed_event.rs`, test enumerating functioning replacement sources once for the immutable sacrifice-choice decision. Apply the existing replacement predicates and departure effects to each physical Food. Keep ownership, token status, finality, ability loss, command-zone sources and per-object redirects effective. Count source scans and compare native instructions on the fixed-graveyard control and the stock `feed-delve` recipe in `managym/examples/bench_states.rs`. Check every offer, alias, ordered witness and replayed receipt and run both curated release controls. The profile supports this experiment on Feed. Its recoverable cost is unmeasured.

This review reran 18 layer-cache tests, 50 manual-payment tests, four benchmark self-tests, three Feed card tests and two Wolfrider card tests in debug. All passed. Full debug Rust, the CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Feed the Cycle sacrifice choices, Slice 26

Pass start `ee62da4b6`. The preceding profile found two functioning-source scans for every Food whose sacrifice could supply delve. The payment query now borrows one list of functioning effects for its immutable board. Each candidate runs the same departure rules that order live replacements, including the permanent's own counters and continuous effects.

The stock `feed-delve` recipe in `managym/examples/bench_states.rs` grows both Foods and graveyard cards. The control held the graveyard at 16. A temporary release benchmark counted calls to `functioning_replacements` and read calling-thread instructions around the first native Food selection, excluding setup and fork. Each instruction count is the median of 41 selections on fresh forks.

| Foods | Source scans before → after, both boards | Fixed graveyard, instructions before → after | Stock, instructions before → after |
|---:|---:|---:|---:|
| 16 | 40 → 9 | 814,302 → 741,740 | 814,366 → 741,780 |
| 32 | 72 → 9 | 1,489,058 → 1,237,642 | 1,549,789 → 1,298,617 |
| 64 | 136 → 9 | 3,242,723 → 2,317,907 | 3,429,758 → 2,504,454 |

One scan covers the Food candidates. The other eight occur elsewhere in the native step. Doubling from 32 to 64 Foods now costs 1.87× on the fixed graveyard and 1.93× on stock, down from 2.18× and 2.21× in this comparison. Both 64-Food positions retained 66 payment plans, one board evaluation and ordered witness digest `10075843468334607680`.

At 4, 8, 16, 32 and 64 Foods, all 15 published observation, continuation and capture records matched the earlier SHA-256 `a9362758…`. Expanding the two canonical Food offers at each size recovered every physical Food. After each choice the aliases covered every graveyard card and the chosen Food. A separate fork stepped every immediate reply with ordinary skipping. Reading the completed spell with its priority pass held exposed all 140 receipts. Ordered actions, aliases, state digests, acting-view observations, captures, payment witnesses and receipts matched in both engines (branch output SHA-256 `ad20703759db36009adb830a27e48d924cb0d1d712e25c442432ada446c42155`). The five-size Feed series, five payment recipes and two night-entry recipes reproduced all 88 work rows and their three recorded digests.

Uninstrumented default-feature release controls on the same M4 Max retired 35.884B → 35.856B instructions for 512 games (116,980 steps, digest `14244426205035033196`), and 673.843B → 672.315B for 120 search decisions (22,720 simulations). All action counts, search score digests and zero cap counts matched. These compare the slice with its pass start. The earlier comparison with synced main on 761 identical playouts and the cold Wolfrider cost are still the latest measurements for those questions.

Verification at `e58f62542` passed all 88 focused debug tests (1m 32s build, 3.171s tests), including the mixed-permanent regression covering ability loss, a command-zone replacement and finality. The public API check passed. The pass verifier against `ee62da4b6` passed in 380.297s with 2,386 Rust and 218 Python tests. The full debug Rust suite, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Performance review after Slice 26 — decision pass 17

Pass 16 identified two replacement-source scans per candidate Food. Slice 26 reduced 136 scans to nine at 64 Foods. Native selection used 28.5% fewer instructions with 16 graveyard cards and 27.0% fewer on the stock board. The last doubling fell to 1.87× and 1.93× respectively. The implementation pass replayed all 140 receipts. This review reproduced the five-size work digest `3f64fdb0…` and observation, continuation and capture hash `a9362758…`.

**Curated release controls.** Pass base `ee62da4b6` and HEAD `fd8d1a08f` (the engine tree of `e58f62542`) used the same drivers, decks, Cargo.lock, workspace-default release features and rustc 1.98.1 on one M4 Max. The benchmark feature was off. Each pair below gives process instructions in billions, base / candidate.

| Workload | Base / candidate | Behavior |
|---|---|---|
| 512 games, three pairs | 35.858 / 35.906, 35.861 / 35.818, 35.887 / 35.825 | 116,980 steps, zero caps, digest `14244426205035033196` |
| 120 search decisions | 673.246 / 672.792 (−0.067%) | All ordered offer counts and three score digests matched across 22,720 simulations, zero caps |

The game difference changed sign across runs. Separate game CPU profiles reproduced the digest and sampled board evaluation in 24/240 base and 21/239 candidate step stacks. Together with Slice 26's release comparison, these results support the large-board Feed gain. The 0.58–0.69% excess over synced main on 761 identical playouts was last measured before Slice 26. This review compared the full drivers with the immediate base.

**Cold Wolfrider priority.** On 81 fresh forks per size, the median calling-thread instruction count for native action enumeration was 1.339M / 3.129M / 8.575M at 8 / 16 / 32 ready Clones. The last doubling cost 2.74×. The 15 work rows and nine checkpoint records reproduced `43c5610d…` and `ba687ce4…`. Each root offered two actions and requested one plan. A separate CPU profile at 32 Clones found source construction in 583 of 2,721 priority samples, the producing activation's fork in 403 and the fixed-source payment check (`pure_finish`) in 85. Counts include callees and consecutive identical stacks were counted once.

In that check the search copies the reserved sources, removes activations requiring a native transition, and asks for the first remaining witness. A diagnostic timed the copy and filtering separately from solving on 20 cold forks per size. At 8 / 16 / 32 Clones it prepared 61 / 177 / 601 source entries across 11 / 19 / 35 checks. One check returned a witness on each board. Median preparation cost at 32 was 254K instructions per enumeration, followed by 102K in the solver. These are component measurements. The full saving from borrowing sources is still unknown.

A second diagnostic compared the entire optional sequence of payment steps from the existing `direct_witness` on the borrowed model with the ordinary projected result. It admitted only a direct obligation under `SourcePolicy::All` with every activated mode removed by the projection and no fixed tap classified as mutating. All 65 stock checks agreed, including failures and the final red retry. Replacing one Swamp with a Mountain admitted one check at each size. All three agreed and retained ordered witness digest `14941535605286724042`. This differs from the rejected output caches in Slice 22. Each comparison used the current game's reserved sources.

**Iterate.** In `managym/src/flow/mana/coupled.rs::pure_finish`, test borrowing the reserved model for that direct case and calling the existing `direct_witness` in `managym/src/flow/mana.rs`. Preserve ordinary projection when a fixed tap changes, an activated mode survives, or policy or obligations require search. Compare the ordered result, including failure, against the ordinary projection in debug. Measure source entries copied and native instructions on both land controls with `managym/examples/bench_states.rs`. Exercise the two-Clone failed payment, all five colors, restored receipts and the two uninstrumented curated drivers before retaining the change. General layer evaluation and history copying remain separate engine-performance work.

This review reran 50 manual-payment debug tests, the mixed replacement-source regression, three Feed tests, two Wolfrider tests and four benchmark self-tests. All 60 passed. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Slice 27 — borrow fixed mana sources for a coupled payment

Pass start `371cddfe3`. The preceding pass compared 68 optional payment witnesses, including failures, and identified 601 copied source entries at 32 Clones. It did not measure the cost of an entire priority decision with borrowing enabled.

In `CoupledSearch::pure_finish`, a direct payment can read the reserved model when projection preserves every fixed tap and removes every activated mode. Debug builds compare its complete ordered witness with the projected plan. Other payment shapes and source roles still use that projection.

A temporary `bench_states` probe counted the source entries copied when making the projection and read calling-thread instructions around native priority enumeration. Each instruction count is the median of 81 fresh forks with the payment cache cleared. All candidate rows below copied zero entries.

| Ready Clones | Two Swamps, base entries | Base → candidate instructions | Swamp and Mountain, base entries | Base → candidate instructions |
|---:|---:|---:|---:|---:|
| 8 | 61 | 1,361,546 → 1,341,007 | 10 | 283,926 → 280,564 |
| 16 | 177 | 3,144,036 → 3,078,177 | 18 | 430,706 → 424,156 |
| 32 | 601 | 8,616,112 → 8,376,753 | 34 | 750,470 → 737,403 |

At 32 Clones the full decision saved 2.78% on two Swamps and 1.74% with a Mountain. The last doubling on two Swamps still costs 2.72×. Both configurations kept two priority offers at all three sizes. Two Clones without lands still offered only pass, saving 35 copies. All 31 rows across those boards preserved the ordered witness, work counters and result digest. The stock and Mountain work digests were `43c5610d…` and `f7e566b6…`, respectively. Observations, continuations and captures matched byte-for-byte on each control.

Across 60 payment rows and the 20-row Feed series the candidate reproduced the recorded workload digests `f67f90ca…` and `3f64fdb0…`.

Uninstrumented, locked, workspace-default release drivers ran in both orders on the same M4 Max. Entries are process retired instructions in billions, base → candidate.

| Workload | Base ran first | Candidate ran first |
|---|---:|---:|
| 512 curated games | 35.850 → 35.872 (+0.062%) | 35.820 → 35.818 (−0.006%) |
| 120 search decisions | 672.377 → 672.747 (+0.055%) | 672.236 → 672.380 (+0.021%) |

All games finished in 116,980 steps with digest `14244426205035033196`. Search preserved every ordered action count, the three score digests, 22,720 simulations and zero caps. Retain the measured saving on the Wolfrider decision. The game difference changed sign and search used slightly more instructions in both orders. The cost of the remaining 2.72× doubling is open for performance review.

The directed debug run passed 75 tests (1m 33s build, 4.480s tests), including both Wolfrider card tests, the fixed-source oracle, manual payments, layer caches and four benchmark self-tests. The tests exercise all five colors and restore the exact three-card exile receipt. The pass verifier ran on the working diff against `371cddfe3`, committed as `1880f6dac`. It passed 2,386 Rust and 218 Python tests in 348.846s. Workspace Rust formatting passed. Full debug Rust, the CI Engine Budget and Academy end-to-end remain with CI.

#### Performance review after Slice 27 — decision pass 18

Pass 17 proposed borrowing fixed mana sources. Slice 27 eliminated all 601 projected source copies at 32 ready Clones and saved 2.78% of cold Wolfrider priority instructions. Its paired runs retained the ordered payment witness, all five color choices and the three-card exile receipt after restore. That gain is specific to the payment decision.

Pass base `371cddfe3` and candidate `1826ba054` (engine tree identical to `1880f6dac`) used the same M4 Max, rustc 1.98.1, lockfile, curated decks and workspace-default release drivers with benchmark instrumentation off. The table gives process retired instructions in billions.

| Workload | Base | Candidate | Behavior |
|---|---:|---:|---|
| 512 games, candidate first | 35.850 | 35.905 | 116,980 steps, zero caps, digest `14244426205035033196` |
| Same games, base first | 35.814 | 35.817 | Same count and digest |
| 120 search decisions | 672.160 | 672.502 | All ordered action counts and three score digests matched, 22,720 simulations, zero caps |

Search used 0.051% more instructions, consistent with Slice 27’s two small increases. Separate Mach CPU profiles reproduced the digests. Layer evaluation appeared in 63/636 base and 66/658 candidate game-step samples, and 1,478/7,624 base and 1,654/8,162 candidate playout samples. Neither workload sampled the coupled search. These profiles do not attribute the small difference to the changed function. Pass 16 remains the last comparison with synced main on the 761 identical playouts (+0.58–0.69%). General layer evaluation and history cloning remain with `engine-performance`.

**Cold priority still scales superlinearly.** Each instruction count below is the median of 81 native action enumerations on fresh forks, with setup and cache clearing outside the counter. Both land configurations offered two actions and requested one plan at every size.

| Ready Clones | Two Swamps, instructions | Swamp and Mountain, instructions | Per-ability board-read checks, two Swamps / Mountain |
|---:|---:|---:|---:|
| 8 | 1,323,698 | 281,245 | 44 / 23 |
| 16 | 3,063,100 | 430,052 | 152 / 47 |
| 32 | 8,339,001 | 723,241 | 560 / 95 |

The last doubling took 2.72× the instructions and 2.70× the allocated bytes on two Swamps. With a Mountain it took 1.68× the instructions and one board rebuild at every size. On 32 ready Clones, 166 of 744 cold priority CPU samples included source construction. Of those, 49 included `mana_parts`, including 22 that reached it through the dynamic-output check.

A separate counting build compared the existing layer board’s `stateful_abilities` flag with each raw ability’s `ability_reads_board` result during enumeration. On both Wolfrider controls the flag was clear and every individual check returned false. On the four-Bloom-Tender control the flag was set and eight of ten checks returned true. The counted-tap control also set the flag and its one check returned true. A set flag still requires the per-ability answer.

**Iterate on that repeated check.** In `managym/src/flow/mana.rs::payment_sources` and `managym/src/flow/mana/profile.rs`, test using the current board’s clear flag to supply `ActivationFacts.reads = false`. Keep the existing raw-ability check on flagged boards and compare every result with it in debug. Measure the full decision on both land controls with `managym/examples/bench_states.rs`. Verify the Bloom Tender and counted-tap cases, the failed payment, ordered witnesses, aliases and restored receipts, then compare both curated release drivers. The count identifies removable work. Its instruction saving has not been measured.

This review reproduced the 15 Wolfrider work rows and nine checkpoint records (`43c5610d…`, `ba687ce4…`), the five-payment, Feed and night-entry workload digests, and passed 73 debug tests covering manual payment, Wolfrider, night entry and the benchmark fixtures. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Slice 28 — reuse the board’s mana ability classification

Pass start `dda24881a`. Pass 18 found 560 per-ability checks at 32 Clones, all on a board whose profile had already established that no mana ability reads the board. It did not measure a shortcut. Payment source construction now consults that profile before inspecting the raw layered ability. A set flag still requires the individual check, including on mixed boards. Debug builds compare the result with the raw check on every constructed activation.

Calling-thread retired instructions around native cold priority enumeration, median of 81 fresh forks per cell on the same M4 Max. Setup, cache clearing and serialization are outside the count. Both land configurations offered pass and the activation at every size.

| Ready Clones | Two Swamps, base → candidate | Swamp and Mountain, base → candidate |
|---:|---:|---:|
| 8 | 1,340,532 → 1,310,709 | 280,505 → 264,667 |
| 16 | 3,098,464 → 2,972,632 | 425,535 → 392,889 |
| 32 | 8,380,228 → 7,994,216 | 739,121 → 673,432 |

At 32 Clones the full decision used 4.61% fewer instructions with two Swamps and 8.89% fewer with a Mountain. The two-Swamp doubling still cost 2.69×. It kept its 33 board rebuilds and ordered witness `5339893095597248240`. Two Clones without lands still offered only pass (3,213,593 → 3,203,724 instructions).

All 31 Wolfrider work rows matched, including their outputs, plan counts and ordered witnesses. Each of the 19 checkpoint records and its ordered physical aliases matched byte for byte. The stock and Mountain records reproduced SHA-256 `ba687ce4…e0bdb` and `d6f5ab27…1c8a3`. Four Bloom Tender and counted-tap rows matched across priority and casting (combined digest `26b37aa3…233a2`). All 60 payment rows reproduced `f67f90ca…19e8d1`.

The locked, workspace-default release drivers used process retired instructions from `/usr/bin/time -l` with the benchmark feature off.

| Workload | Base → candidate, billion instructions | Base → candidate, wall seconds |
|---|---:|---:|
| 512 curated games, base first | 36.058 → 35.883 (−0.49%) | 26.83 → 4.89 |
| Same games, candidate first | 35.871 → 35.831 (−0.11%) | 2.76 → 3.13 |
| 120 search decisions, base first | 673.586 → 672.855 (−0.11%) | 137.46 → 110.40 |

The game runs finished in 116,980 steps with digest `14244426205035033196`. Search preserved all ordered action counts, all three full score digests and 22,720 simulations. Both drivers had zero cap hits. The game wall-time comparison changed sign on this contended host.

Retain `b72c26322` for the cold priority savings. The directed debug run passed 78 tests (1m 34s build, 6.552s tests), including the layer and payment oracles, Bloom Tender, counted taps, all five Wolfrider colors, the restored three-card exile receipt and four benchmark self-tests. Workspace formatting passed. The pass verifier against `dda24881a` passed 2,386 Rust and 218 Python tests in 379.404s. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

Performance review can reproduce the residual 2.69× doubling in `managym/examples/bench_states.rs` with `wolfrider-shortfall --sizes 8,16,32 --layers actions,step:activate,step:choice`. This slice measures the identified ability check. It leaves attribution of the remaining work to review.

#### Performance review after Slice 28 — decision pass 19

Pass 18 found 560 repeated ability checks at 32 Clones. Slice 28 measured the full decision after using the layer board’s existing classification. Retain `b72c26322`. Cold Wolfrider priority used 4.61% fewer instructions with two Swamps and 8.89% fewer with a Mountain. The preceding pass had no measurement of the cost of storing only permanent slots that changed during the proof.

**Curated controls.** Pass base `dda24881a` and review HEAD `09113a403` (engine tree identical to `b72c26322`) used the same M4 Max, rustc 1.98.1, Cargo.lock, curated decks and workspace-default release drivers, with the benchmark feature off. The candidate ran first. Counts cover each uninstrumented process.

| Workload | Base → candidate, billion instructions | Base → candidate, seconds | Behavior |
|---|---:|---:|---|
| 512 games | 35.857 → 35.824 (−0.09%) | 2.66 → 2.23 | 116,980 steps, digest `14244426205035033196`, zero caps |
| 120 search decisions | 672.082 → 672.504 (+0.06%) | 41.56 → 46.37 | Every ordered action count and all three score digests matched, 22,720 simulations, zero caps |

The preceding search pair measured −0.11%. The sign changed with run order. Separate CPU profiles reproduced the deterministic outputs. The layer board appeared in 80/1,140 base and 81/1,149 candidate game-step samples, and 515/4,571 base and 599/4,752 candidate playout samples. Neither driver sampled the coupled payment search. The full drivers support the localized Wolfrider result without establishing a curated speedup. Pass 16 remains the latest comparison with synced main on the 761 identical playouts. General layer evaluation and game-history copying remain `engine-performance` follow-ups.

**Cold priority.** On 81 fresh forks per cell, the candidate took 1.287M / 2.958M / 7.953M instructions at 8 / 16 / 32 Clones with two Swamps. The Mountain control took 0.265M / 0.398M / 0.657M. Each enumeration still offered two actions and requested one plan. The last stock doubling cost 2.69× in instructions and 2.70× in allocated bytes (1,413,316 → 3,822,468). Stock rebuilt 9 / 17 / 33 boards. The Mountain needed one at every size. The 15 stock work rows and nine observation, continuation and capture records reproduced digests `43c5610d…` and `ba687ce4…`. The five payment recipes and two night-entry recipes also reproduced their recorded digests.

A running-main-thread profile of 7,500 fresh 32-Clone enumerations kept the ordered witness `5339893095597248240`. Of 1,261 priority samples, 66 reached the permanent-vector clone directly from the failure-key construction in `CoupledSearch::visit`. The sampled call site copies all slots and then sorts each permanent’s two ability-use lists. Another 32 reached that vector clone directly from `Game::clone`. Only the first call site is proposed for this pass.

A separate release probe compared the existing normalized permanent vector with an exact representation relative to one normalized search root. It recorded the current length, removed slot indices and changed or added permanents. At 32 Clones the root had 36 slots. Native moves put 0, 16 or 32 Clones into the graveyard before measuring. Instruction counts include building and dropping the permanent part of one key, with the root prepared outside the measurement.

| Clones moved | Full → relative, instructions | Full → relative, allocated bytes |
|---:|---:|---:|
| 0 | 9,423 → 7,789 | 6,048 → 0 |
| 16 | 6,031 → 5,331 | 6,048 → 224 |
| 32 | 2,639 → 2,546 | 6,048 → 480 |

Reconstruction matched the full vector in all nine 8/16/32-Clone cells. Additional comparisons covered reordered spent and once-per-turn ability lists, a tap, an appended hole and permanent, and a shorter vector. The probe still scans each slot. The 97-step witness, root setup, hashing, equality lookups and failure hits have yet to be measured together with this representation.

**Iterate.** In `managym/src/flow/mana/coupled.rs`, test storing only the permanent-slot differences from the immutable search root in `CoupledMemoKey`. Preserve the current key equivalence, including holes, length and normalized ability-use history. Check it against the full key in debug and keep every failure lookup and insertion. Use `wolfrider-shortfall` in `managym/examples/bench_states.rs` on both land controls and the failed two-Clone payment. Charge root preparation to the full decision, compare memo hits and ordered witnesses, and verify the five colors and restored exile receipt. Retain the change only with a whole-decision saving and intact curated release controls. This review reran 53 payment, 10 Wolfrider/daybound and four benchmark debug tests. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Slice 29 — rejected root-relative permanent slots in payment failure keys

Pass start `0e4dd93ee`, trial `531aefec1`, reverted in `fc4d1efac`. Pass 19 measured the permanent part of a single key with the root already prepared. This pass measures the whole cold Wolfrider priority decision, including checking the root, creating and looking up keys, expanding forks, and destroying the search. The key records the current slot count, removed indices and complete changed or added permanents. One root supplies all omitted slots within that search. The failed-state set still compares complete keys.

A trial that normalized both slots at each comparison reduced allocated bytes but increased instructions at 32 Clones on two Swamps by 2.56%. Preparing ability-use order once at the root let unchanged slots compare directly. Debug builds reconstruct each full slot vector and compare it with the independently sorted state. The regression covers changes of slot, length, tap status and both ability-use lists, including an unordered root.

Release `bench_states` with the benchmark feature, two land configurations and 81 fresh forks per cell. Counts are median calling-thread instructions around native enumeration after clearing the payment cache. Allocated bytes come from a separate enumeration.

| Ready Clones | Two Swamps, instructions before → after | Swamp and Mountain, instructions before → after | Two Swamps, allocated bytes before → after |
|---:|---:|---:|---:|
| 8 | 1,292,796 → 1,274,867 | 265,291 → 264,109 | 602,364 → 547,772 |
| 16 | 2,955,907 → 2,898,741 | 398,457 → 396,879 | 1,413,316 → 1,246,084 |
| 32 | 7,939,430 → 7,772,631 | 656,324 → 654,126 | 3,822,468 → 3,248,708 |

At 32 Clones on two Swamps, the full decision used 2.10% fewer instructions and allocated 15.01% fewer bytes. The last doubling still cost 2.68×. With two Clones and no lands the proof failed and offered only pass in both engines (3,079,440 → 3,034,519 instructions).

All 31 Wolfrider work rows matched, including ordered payment witnesses, board counts and action counts. All 19 observation, continuation and capture records matched byte for byte. Stock retained ordered witness `5339893095597248240` at 32 Clones. The Mountain control retained `14941535605286724042` at every size. The five-payment workload reproduced all 60 rows and digest `f67f90ca…19e8d1`.

The uninstrumented controls used the locked, workspace-default release builds of `bench_steps` and `bench_search` on the same M4 Max. All four game runs finished in 116,980 steps with digest `14244426205035033196`. All four search runs kept the 120 ordered offer counts, three score digests and 22,720 simulations. Both drivers had zero cap hits.

| Workload | Run order | Before → after, billion instructions | Before → after, wall seconds |
|---|---|---:|---:|
| Steps | Base first | 35.874 → 36.127 (+0.70%) | 4.74 → 11.23 |
| Steps | Candidate first | 35.951 → 36.088 (+0.38%) | 5.60 → 5.15 |
| Search | Base first | 672.444 → 676.871 (+0.66%) | 60.26 → 118.09 |
| Search | Candidate first | 673.824 → 677.126 (+0.49%) | 156.45 → 116.21 |

Both Citadel rejection fixtures expanded 207 states and hit 120 memoized failures in both builds. The 83 directed debug tests passed (4m 08s build, 3.854s tests), including the layer caches, five mana colors, restored exile receipt and four benchmark self-tests. Workspace Rust formatting passed.

**Disposition.** Reverted the trial. Both curated controls used more instructions in both run orders, even though the 32-Clone decision became cheaper. The comparison does not attribute the extra instructions to a particular function. The retained `managym` tree matches the pass start exactly. The pass verifier against `0e4dd93ee` selected no checks for the remaining three scratch files (0.24s). Retained cold priority still takes 2.69× the instructions to double from 16 to 32 ready Clones. Performance review can use the two executables' source revisions and the `bench_steps`, `bench_search` and `bench_states` examples to judge the trade-off before proposing another engine edit. Full debug Rust, the CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Performance review after Slice 29 — decision pass 20

Keep the revert. Pass 19 asked whether smaller payment failure keys paid for themselves over a full decision, including preparing the root. Slice 29 answered that question. At 32 ready Clones the trial saved 2.10% of cold priority instructions and 15.01% of allocated bytes. Both curated drivers retired more instructions in both run orders. All 31 Wolfrider work rows and 19 checkpoint records matched, and both failed Citadel payments kept their 120 memo hits. Pass 19 had only measured an isolated key component.

**Independent release comparison.** Review HEAD `98c8ecdb6` has the exact `managym` tree of pass base `0e4dd93ee` (`abe18c90b`). The rejected trial is `531aefec1`. Both builds used the same archive path, M4 Max, rustc 1.98.1, lockfile and default release features. The following counts cover complete uninstrumented processes.

| Driver | Retained → rejected trial, billion instructions | Wall seconds | Behavior |
|---|---:|---:|---|
| `bench_steps`, 512 games | 35.829 → 36.077 (+0.69%) | 2.24 → 2.33 | 116,980 steps, digest `14244426205035033196`, zero caps |
| `bench_search`, 120 decisions | 672.503 → 676.176 (+0.55%) | 41.09 → 54.79 | Identical ordered action counts and three full score digests, 22,720 simulations, zero caps |

Separate running-main-thread CPU profiles reproduced those outputs. Layer evaluation appeared in 21/353 retained and 48/547 trial game samples, and 1,237/7,020 retained and 2,113/11,952 trial search samples. Neither driver sampled the coupled payment search in either build. These profiles leave the trial’s curated increase unattributed. Pass 16 remains the latest comparison with synced main on the 761 identical playouts (+0.58–0.69%).

**Cold Wolfrider priority.** The retained engine reproduced all 15 stock work rows (digest `43c5610d…52f623`) and all nine observation, continuation and capture records (SHA-256 `ba687ce4…e0bdb`). The last measured two-Swamp doubling, from 16 to 32 ready Clones, cost 2.69× the instructions. This review reproduced the increase from 1,413,316 to 3,822,468 allocated bytes, with 17 → 33 board rebuilds. The stock size-64 fixture gave seat 1 priority and offered only pass. It supplies no larger Wolfrider measurement.

At 32 Clones, a profile over 5,600 fresh forks retained two offers, one plan and ordered witness `5339893095597248240`. Of 1,212 running-main-thread samples, 1,161 included `CoupledSearch::visit`. In 161 samples `ManaProducer::begin` cloned a game. In 58 of those it was copying the ordered map of last-known battlefield records. Each sacrifice along this witness leaves one more departure for the next fork to copy. This is a separate copy from the permanent slots in the reverted failure key.

A release probe used native zone moves on the same 32 Clones to obtain their actual departure records. It compared the existing ordered map’s owned values with individually shared `Arc<ObjectLki>` values. The fork chain starts empty, clones the current map, inserts the next record, and keeps all ancestors until the end. The insertion control builds a single map. Both counts include dropping all maps and values. Each cell is the median of 11 batches of 1,000 operations, in calling-thread retired instructions per chain.

| Departures | Insert only, owned → shared | Fork and insert, owned → shared |
|---:|---:|---:|
| 8 | 7,290 → 7,207 | 26,008 → 11,043 |
| 16 | 16,372 → 15,350 | 98,838 → 28,254 |
| 32 | 34,155 → 31,524 | 386,161 → 80,106 |

This prices the map component. The index by permanent, native transitions, reads and releasing copiable values during play still need a full-engine comparison. The probe preserved key order and the parent value when it cleared a child’s copiable field. This review also passed all 50 manual-payment and 135 VOW debug tests on the retained engine. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

**Iterate on the records copied by payment forks.** In `managym/state/src/game_object.rs`, test sharing the values in `ObjectLkiLog::by_object` across forks. Keep exact object lookup, permanent lookup, ordered iteration and hashing. Exercise `retain_forms` on one sibling while its parent and another sibling retain the original copiable values. Use `managym/examples/bench_states.rs` for the whole cold Wolfrider decision on both land controls and the failed two-Clone payment. Check physical aliases, ordered witnesses, restored receipts, and both curated release drivers with all insertion and read costs included. Keep the change only if the whole decision improves and the curated controls hold. General layer evaluation and other game-history copying remain with `engine-performance`.

#### Slice 30 — shared departure records in payment forks

Pass start `d777da870`, trial `f0fa50a61`. Pass 20 measured the ordered map alone. The trial stored each departure in an `Arc<ObjectLki>` and detached it when a fork released its copiable form. The permanent and form indexes, object order and state hash inputs stayed the same. The prior failure-key revert stayed in place.

Cold native priority, median calling-thread instructions over 81 fresh forks per cell on the same M4 Max. Setup and clearing the payment cache preceded each enumeration. Allocated bytes came from a separate enumeration.

| Ready Clones | Lands | Instructions, base → trial | Change | Allocated bytes, base → trial |
|---:|---|---:|---:|---:|
| 8 | Two Swamps | 1,286,177 → 1,265,969 | −1.57% | 602,364 → 578,001 |
| 16 | Two Swamps | 2,965,788 → 2,849,499 | −3.92% | 1,413,316 → 1,333,901 |
| 32 | Two Swamps | 7,934,860 → 7,583,406 | −4.43% | 3,822,468 → 3,584,109 |
| 8 | Swamp and Mountain | 264,777 → 265,826 | +0.40% | 94,027 → 92,211 |
| 16 | Swamp and Mountain | 397,432 → 399,678 | +0.57% | 135,907 → 134,091 |
| 32 | Swamp and Mountain | 659,854 → 664,474 | +0.70% | 219,667 → 217,851 |
| 2 | No lands | 3,079,462 → 3,024,994 | −1.77% | 1,439,588 → 1,295,288 |

Both land configurations offered pass and the activation at each size. Two Clones without lands offered only pass. All 31 work rows matched on actions, board rebuilds, payment counters and ordered witnesses, including `5339893095597248240` on the 32-Clone stock board. The trial's payment offers and their physical aliases represented exactly the 8, 16 and 32 Clones on each land configuration. All 19 checkpoint records matched byte for byte across observations, continuations and decision captures. The stock records reproduced SHA-256 `ba687ce436be85988eaae50f11a7ec72b3d2e82f81ac2b600da417939e8e0bdb`.

Both curated drivers used the locked default release build without benchmark instrumentation. All four game runs finished 512 games in 116,980 steps with digest `14244426205035033196`. All four search runs preserved the ordered action counts and full score digests across 120 decisions and 22,720 simulations. Neither driver hit its cap.

| Driver | Run order | Billion instructions, base → trial | Change | Wall seconds, base → trial |
|---|---|---:|---:|---:|
| Games | Base first | 35.862 → 35.986 | +0.346% | 2.71 → 2.67 |
| Games | Trial first | 35.849 → 35.980 | +0.364% | 6.24 → 6.19 |
| Search | Base first | 672.507 → 673.615 | +0.165% | 48.00 → 55.93 |
| Search | Trial first | 672.435 → 673.823 | +0.206% | 40.01 → 92.62 |

The trial passed 96 directed debug tests (2m 22s build, 2.348s tests) and workspace Rust formatting. A fork released the departed Clone’s saved form while its parent and sibling retained the entire original record. The resolving fork found the updated record by both exact object and permanent slot. The payment and layer tests covered all five colors and replay through the three-card exile receipt. All four `bench_states` self-tests passed within the 96.

**Disposition.** Reverted in `f99b9fc18`. Sharing a departure helped the long sacrifice chain, but both curated workloads retired more instructions in both run orders. This comparison does not locate the additional curated work. The retained engine tree matches `d777da870`. Its measured last stock doubling was 2.68× this pass (2.69× in pass 20). No further implementation slice is profiled. The pass verifier against `d777da870` selected no checks for the three remaining scratch files (0.13s). Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

#### Performance review after Slice 30 — decision pass 21

**Keep the revert.** Pass 20 priced copying departure records in isolation. Slice 30 tested the whole decision. Sharing records saved 4.43% of instructions with 32 ready Clones and two Swamps, cost 0.70% with a Mountain, and increased instructions in both curated drivers in both run orders. It preserved all 31 work rows and 19 checkpoint records. Review HEAD `469802ecd` and pass start `d777da870` share engine tree `abe18c90b`.

I rebuilt the retained engine and trial `f0fa50a61` at the same archive path on the M4 Max with rustc 1.98.1, the same lockfile, decks and workspace-default release features. Counts cover entire uninstrumented processes.

| Driver | Retained → trial, billion instructions | Retained → trial, wall seconds | Behavior shared by both builds |
|---|---:|---:|---|
| `bench_steps` | 35.905 → 36.004 (+0.275%) | 6.10 → 3.70 | 512 games, 116,980 steps, digest `14244426205035033196`, zero caps |
| `bench_search` | 672.646 → 673.734 (+0.162%) | 71.98 → 40.65 | All 120 ordered action counts and three full score digests matched, 22,720 simulations, zero caps |

Separate running-main-thread CPU profiles reproduced those outputs. The layer board evaluator appeared in 279/1,673 retained and 290/1,655 trial search samples. Neither driver sampled `CoupledSearch::visit` on either build. The profiles cannot assign the small curated increase to a particular function. General layer evaluation and game-history copying remain `engine-performance` follow-ups. The last comparison with synced main on identical playouts is still pass 16.

**The cold Wolfrider decision remains superlinear.** The retained engine reproduced the 15 stock work rows (digest `43c5610d…52f623`) and nine observation, continuation and capture records (SHA-256 `ba687ce4…e0bdb`). Larger stock sizes through 63 give the Wolfrider controller priority. Each row below offered two actions and requested one plan. Instructions are the median of 41 fresh forks around native action enumeration, after clearing the payment cache. Bytes come from a separate `bench_states --allocations` run.

| Ready Clones, two Swamps | Instructions | Allocated bytes | Board rebuilds |
|---:|---:|---:|---:|
| 16 | 2,962,946 | 1,413,316 | 17 |
| 32 | 7,935,404 | 3,822,468 | 33 |
| 40 | 11,629,511 | 5,401,044 | 41 |
| 48 | 15,120,054 | 7,188,284 | 49 |
| 56 | 19,567,380 | 9,246,916 | 57 |
| 63 | 23,643,600 | 11,241,491 | 64 |

Going from 32 to 63 Clones cost 2.98× the instructions and 2.94× the allocated bytes. Size 64 gave the opponent only pass and requested zero plans. At 63, a separate CPU profile reproduced witness `1148290579084592695`. Of 72 samples in the coupled search, 22 included payment model construction and 15 included `ManaProducer::begin`. The earlier output-cache, failure-key and departure-record trials already priced work in these paths. This review passed 51 directed engine debug tests and 13 VOW debug tests, including the sacrificed Clone’s exile receipt and copy-choice restore at night. Full debug Rust, CI Engine Budget and Academy end-to-end remain deferred to CI.

**Blocked on cold priority scaling.** The last two implementation passes tested different copies, raised curated instruction counts, and restored the same engine. The larger boards confirm the unresolved cost. No distinct, profile-backed implementation is ready for another sync loop. Reconsider this decision when a payment-search change can address the repeated work along the canonical witness in `managym/src/flow/mana/coupled.rs`. The reproducer is `managym/examples/bench_states.rs` with `wolfrider-shortfall --sizes 16,32,48,63 --layers actions --allocations`.

## Build Slices (Mechanism-Ordered, Riskiest First)

### Slice 1 — done (`f0d85ef17`); see Build progress.

### Slice 2 — done (`d0e88b59d`); see Build progress. F6 (`selected` picks, `reserved_graveyard_picks`, delete `reserved_graveyard_exiles`) moves into Slice 3.

### Slice 3a — done (`b4955add0`); see Build progress.

### Slice 3b — done (`66ffe3054`): graveyard-exile picks after the mana; see Build progress. F6 superseded (questions.md).

### Slice 3c — done (`824cf3d9e`): help taps and delve close 601.2g; see Build progress. The 601.2a-fork absorption was declined (questions.md).

### Slice 4 — done (`93e27c3c9`): entering face at CR 616.1d in `member_question`; see Build progress.

### Slice 5 — done (`c5aa85042`, `b603d80de`): conformance evidence, Academy demo digests and pinned pilot re-recorded for the CR 601.2a cast order; see Handoff Checks Record.


### Slice 6 — done (`c6ec227f9` merge, `e37d813ec` witness, `0fa4e063a` R3/R4, evidence `145c3b2d2`): synced `origin/main` (`88a57c219`); night entry reads `ProspectiveEntry`; spent `Mana` leaves `owed`. See Build progress and Handoff Checks Record.

### Slice 7 — done (`87920c930`): F1 one router (`advance_payment`; spend completion records waterbending and drops `Mana`), F2 `Game::sacrifice_feeds_graveyard`, `NO_MANA` doc. Pure refactor, no digest change. Checks: vow 135, tla 505, tdm 22, a_c 89, d_g 147; `flow::` 360; `rules_tests` 296; semantic conformance 20 unchanged; `cargo check -p managym --features python`; verify_plan `--base f4ed63744` passed (321 s). All five Review targets met. No planned pass remains.

### Slice 8 — done (`1a08e6a4c`). Wolfrider source and color checks try missing pips first. See the measured results above.

### Slice 9 — done (`35516101d`). Reserve the final sacrifice directly and share the exact delve proof on fixed-source boards. See the Feed measurements above.

### Slice 10 — done (`06360eab9`). Borrow the priced cost when delve arrivals pay no generic mana. See the matched search and full-game measurements above. This completes the three profiled slices.

### Slice 11 — done (`4ad81c379`). Reuse a failed delve branch on fixed-source boards. Sharing Boolean Food answers broke the witness contract; the alternative and its measurements are recorded above.

### Slice 12 — done (`c23e62239`). Prove the colored remainder of each delve payment on its reserved fixed sources. See five-size Food and curated results above.

### Slice 13 — done (`1dee2f0c6`). Defer reserved sources until a coupled payment needs them. Performance review owns the remaining Wolfrider scaling and matched search attribution.

### Slice 14 — rejected shortcut, regression test retained (`c608496d6`). Review the indirect hand-size dependency before another cast-performance pass.

### Slice 15 — done (`3f5dde1cf`). Share feasibility across interchangeable graveyard-shortfall mana sources. See the alias, witness and fork comparisons above.

### Slice 16 — done (`3c5aa7d1f`). Reuse the cached board for ordinary front-face casts while preserving Maro's indirect hand dependency. See the matched cast and release measurements above.

### Slice 17 — done (`765593fdf`). Reuse counter and earthbend boards across hand changes. Performance review owns the remaining matched cast overhead.

### Slice 18 — done (`55bb8e349`). Fixed subtype bonuses reuse the board across a cast. Pass 9 traced 2,889 net extra rebuilds to casts on boards with type-counting power abilities.

### Slice 19 — done (`d77514370`). Card-type counts reuse the board across hand casts. Performance review owns the remaining matched search overhead and cold Wolfrider scaling.

### Slice 20 — done (`8847141d6`). Complete zero-fee mana activations on the owned search game. See the three-size comparison above.

### Slice 21 — done (`699797e8c`). Reuse the first output fork for graveyard shortfalls and rebuild the native choice once on failure.

### Slice 22 — rejected. Two proof-local output caches removed all 496 repeated constructions at 32 Clones. Both regressed the release controls.

### Slice 23 — rejected. Skipping forced zero-fee memo keys preserved ordered witnesses and saved 7.29% on 32 ready Clones, but added 1.37% to curated search. See the paired measurements above.

### Slice 24 — rejected. Borrowing the board flag and skipping empty spell statics added 0.18–0.23% to curated games and 0.06% to full search.

### Slice 25 — done (`8c859dc95`). Reusing resolved power/toughness bonuses removed the remaining 842 cast-interval index builds above synced main.

### Slice 26 — done (`e58f62542`). One functioning-source scan serves all sacrifice candidates, saving 27–29% of selection instructions at 64 Foods.

### Slice 27 — done (`1880f6dac`). Borrowing fixed mana sources saved 2.78% on cold priority at 32 Clones and preserved every measured payment witness.

### Slice 28 — done (`b72c26322`). Reusing the layer board’s ability classification saved 4.61% on cold priority at 32 Clones with two Swamps.

### Slice 29 — rejected (`531aefec1`, reverted in `fc4d1efac`). Root-relative failure keys reduced cold priority instructions 2.10% at 32 Clones and increased both curated controls in both run orders.

### Slice 30 — rejected (`f0fa50a61`, reverted in `f99b9fc18`). Sharing departure records saved 4.43% on cold stock priority at 32 Clones and increased the curated game control in both run orders.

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
