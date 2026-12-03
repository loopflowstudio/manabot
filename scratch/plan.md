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
- **MTG-676 (sibling Task):** Owns bargain's sacrifice permission check (`play.rs::can_pay_priced_spell`). Keep bargain's sacrifice path clean and compatible with the unified 601.2g/h solver without colliding with MTG-676.

---

## Review targets (next pass: Slice 1, realigned M1)

Build pass 1 (2026-12-03, commit `9abea100f`) built nothing: M1 as first written
(card to `ZoneType::Stack` at 601.2a, `StackObject::Spell` deferred to 601.2i)
breaks `zones.rs::assert_stack_consistent` (debug, after every action) and the
v11 focus/row contract (announcement focus indexes no row). The concept review
(`scratch/concept-review.html`, commit `461718d61`) accepted the push-at-601.2a
replacement and added F1-F5, all scheduled below. The next pass must make true:

1. **Spell on the stack from 601.2a.** Casting any spell that pauses in
   announcement (`AnnounceX`, `KickerChoice`, `SpellMode`, `ChooseTargets`,
   ...) leaves exactly one `StackObject::Spell` for the card on the stack, the
   card in `ZoneType::Stack`, and debug `assert_stack_consistent` passes.
2. **No stale fact on the stack (F1).** Cast an X spell with a target, announce
   X = 3, pause at `ChooseTargets`: the acting viewer's observation stack row,
   Academy frame and LLM text read X = 3 (and kicked/mode once chosen). Each
   announcement step writes its answer onto `SpellOnStack` as it is made;
   601.2i only records `spent` and emits `SpellCast` / `PermanentTargeted`.
3. **No orphan entry on abort.** Every fallible legality/timing check in
   `begin_cast` runs before the push, so `announce`'s `Err` path never leaves a
   stack entry.
4. **Origin is recorded, not inferred.** `CastOrigin { object, zone }` on
   `CastChoices` feeds `casting_mana_cost` (`play.rs:620`), `casting_zone`,
   `CastChoices::grant` (skipping `grants_naming`'s zone filter),
   `exile_alternative_objects`, `end_until_source_cast_from_exile` and
   `SpellOnStack.cast_from`. Think Twice flashback with no other graveyard card
   cannot delve/exile itself and is not offered; `cast_from == Graveyard` when
   it is cast. Yue (`cr_401_5_yue_cast`) library-top casting still works.
5. **CR 111.8 and graveyard payers.** Off-battlefield tokens cannot change
   zones (`commit_zone_move`); `graveyard_payers` reads `zone_cards`.
6. Self-targeting stays impossible through the existing
   `play.rs::legal_spell_targets` filter (no new rule), given the live stack id.
7. Recorded state digests that move because the stack entry's id is allocated
   at 601.2a are re-recorded in Slice 5 with that cause; frozen evidence is
   untouched.

### Slice 1 status (build pass 2, WIP commit)

Built: 601.2a push in `begin_cast`, `CastOrigin`, `write_announced_choices`
(after `execute_action`), origin-reading cost/grant paths, CR 111.8 guard,
`graveyard_payers` via `zone_cards`, three directed tests. `rules_tests`
green; fdn/tdm/tla/h_l/m/n_r/hob/d_g roots... see below. Remaining card-root
failures (run 3): clb carnelian_orb (a_c), dgm mazes_end (d_g), 15 in fra
(many likely test helpers that wait on `stack_objects` growth, as `pay_rest`
did), ody heartbeat, ori pyromancers_goggles, rav guardian_of_vitu_ghazi,
roe nested_mana_every_offer (n_r), tsp think_twice (new test), tle
uncles_musings. Next: fix these, run engine lib `flow::mana::tests`, verify,
collapse this section.

## Review findings (concept review of the replan, 2026-12-03)

- **F1 - choices live on the stack entry from 601.2a:** Fix here, Slice 1
  (targets 1-3, 6). Keep `AnnouncedSpell` as the PendingChoice carrier and
  mirror each choice onto `SpellOnStack` when made. *Choice for review:*
  collapsing `AnnouncedSpell` into the stack entry (`Operation::Spell` names
  the stack object) changes the serialized PendingChoice/snapshot shape once;
  passed over here because that shape cannot be undone after snapshots ship.
  Deferred below as a File Task.
- **F2 - replace `can_pay_priced_spell`'s early-return chain:** Fix here,
  Slice 3. Affordability becomes one walk over the branch's `CostComponent`s
  through the shared 601.2g/h solver, with the `PaymentModel` fast path when
  nothing interacts. The bargain arm belongs to MTG-676 (open,
  `manabot.bda61d-bargain-checks-the`): sync it before Slice 3 and leave that
  arm's semantics to it. Success: Feed the Cycle + Teval + Swamp + nontoken
  Food offered at priority.
- **F3 - 601.2g->601.2h boundary:** Checked 2026-12-03: not every 601.2h
  payment leaves a receipt contribution (discard pays through the
  `DiscardPayment` frame; counter removal has no `How` variant), so the
  boundary cannot be derived from the receipt. Store it as a named
  `PaymentStep::{ManaAbilities, Costs}` on `Payment` (CR wording) in place of
  the planned `mana_window_open: bool`; every `mana_window_open` mention below
  means this step. The commutative fixed-tap exception is one predicate shared
  by live offers and `CoupledSearch`. *Choice for review:* deriving from
  `owed` advancement was the alternative; passed over because not every
  601.2h component advances `owed` the same way and a named step reads
  plainly in snapshots.
- **F4 - one CR 614.12 "abilities as it enters" reader:** Fix here, Slice 4.
  Generalize `LayerBoard::land_type_overwrites` into entry ability changes
  `(source, predicate, change)` covering land-type overwrite,
  `LoseAllAbilities` and keyword grant/loss; `printed_entry_replacements` and
  the 616.1d daybound check both read it. Empty list = printed face, zero
  clones. Replaces the planned `StaticKinds::alters_daybound` (every mention
  below means this list). Extra directed test: an authored enters-tapped land
  entering under board-wide `LoseAllAbilities` enters untapped (check CR
  614.12's example first).
- **F5 - slice order:** realigned M1 (Slice 1) -> Slice 2 -> Slice 3 (after
  MTG-676 sync) -> Slice 4 (after MTG-577 sync; it is at deliver/land).
  Adopted.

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
- **Single engine owner:** `managym/src/flow/proposed_event.rs` (`member_question`), `managym/src/flow/day_night.rs` (`should_enter_transformed_at_night` / `entry_has_daybound`), and `managym/src/flow/statics.rs` (`StaticKinds::alters_daybound`).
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

### Slice 1 — Baseline witnesses & CR 601.2a stack entry (choices written as made) + origin + CR 111.8 token guard (~40–50 min)
- **Review targets:** 1–7 above (F1).
- **Mechanism:** M1.
- **Work:**
  1. **Pre-change baseline check (per Task directive):** Run existing saved-Command, viewer-frame, trigger, and fork-witness tests (`conformance_tests`, `cr_601_casting`, `cr_401_5_yue_cast`, `tdm`, `blb`) BEFORE altering move timing, noting current behavior.
  2. Add `CastOrigin { object: ObjectId, zone: ZoneType }` on `CastChoices` (`managym/src/flow/game.rs`).
  3. Push the `StackObject::Spell` at CR 601.2a in `play.rs::begin_cast` after all fallible checks, write each announcement choice onto it when made, and record `CastOrigin`. Directed test: X spell with a target paused at `ChooseTargets` after X = 3 shows X = 3 in the acting viewer's stack row. Update `casting_zone`, `cast.grant`, `uses_exile_alternative`, `exile_alternative_objects`, `end_until_source_cast_from_exile`, `push_spell_to_stack` / `commit_spell_payment` (and MTG-577's `ExiledCardPlayed` once synced) to read `CastOrigin`.
  4. Enforce CR 111.8 in `zones.rs::commit_zone_move` (off-battlefield tokens cannot move zones) and switch `payment.rs::graveyard_payers` to `state.zone_cards(ZoneType::Graveyard, player)`.
  5. Add directed tests: `think_twice_flashback_moves_to_stack_before_mana_and_cannot_self_exile` (`tsp.rs`) and CR 111.8 off-battlefield token guard (`cr_601_casting.rs`). Re-verify saved Commands, viewer frames, triggers, and fork witnesses.
- **Obsolete symbols deleted:** Ad-hoc `spell: ObjectId` self-exclusion parameter on `Game::graveyard_payers` (and `Help.delve: Option<ObjectId>` -> `bool` once priority probes also exclude/stage the spell cleanly; keep `delve: bool` in Slice 3 if priority probes still need the spell id until coupled search handles 601.2a).
- **Changed surfaces:** Native (`flow/play.rs`, `flow/zones.rs`, `flow/game.rs`, `flow/payment.rs`); no Python/LLM/v11 layout changes.
- **Tests:**
  - Card roots: `cargo test -p managym-cards --test s_z tsp:: --test tdm --test a_c blb:: --test tla cr_401_5_yue`
  - Engine/rules: `cargo test -p managym-engine --lib flow::mana::tests` and `cargo test --test rules_tests cr_601_casting` and `cargo test --test conformance_tests`

### Slice 2 — Active mana-frame decision context (F5) & unified graveyard-pick reservation (F6) (~35–45 min)
- **Mechanism:** M3 + F6 part of M2.
- **Work:**
  1. Add `paid: PaymentReceipt` (and unified in-flight `selected: Vec<ObjectId>` where applicable) on `Decision::ManaUpfront` (`flow/decision.rs`), updating `pay_mana_tap_cost` / `apply_mana_cost_tap` to record chosen taps on `ManaUpfront`.
  2. Update `decision_context.rs::decision_context_from_frames` and `payment.rs::pending_receipt` so an active mana obligation frame (`kind == 6`, `MANA_UPFRONT` / `MANA_SPEND` / `MANA_CHOICE`) supplies `view.source`, `view.mana_cost`, and `view.paid`, while keeping the enclosing spell (`kind == 4`) as its parent caller in `continuation` — for both viewers (preserving opponent privacy) and across native snapshot/restore.
  3. Unify in-flight multi-pick graveyard/sacrifice selection representation (`selected: Vec<ObjectId>` on `CostComponent::Forage` / `Sacrifice` / `ExileFromGraveyard` + one `Game::reserved_graveyard_picks` helper) so `PaymentReceipt` holds only committed payments and `decision_context` projects in-flight picks from one place.
  4. Add directed test `active_mana_upfront_decision_context_uses_mana_frame_and_keeps_spell_caller_across_snapshot` (`manual_payment.rs`) covering acting viewer, opponent viewer, enclosing spell caller, and snapshot/restore parity.
- **Obsolete symbols deleted:** `reserved_graveyard_exiles` helper in `payment.rs` (once MTG-577 is synced) and fall-through of `pending_receipt()` from `ManaUpfront` to the enclosing spell's receipt.
- **Changed surfaces:** Native (`decision_context.rs`, `agent/continuation.rs`, `flow/decision.rs`, `flow/payment.rs`, `flow/mana.rs`); verify `tests/semantic/test_text_observation.py` renders unchanged labels.
- **Tests:**
  - Card roots: `cargo test -p managym-cards --test a_c blb:: --test tdm`
  - Engine/rules: `cargo test -p managym-engine --lib active_mana_upfront` and `cargo test -p managym-engine --lib flow::mana::tests::manual_payment`

### Slice 3 — CR 601.2g mana window before CR 601.2h real-transition cost payment, shared by search & live play (~45–50 min)
- **Mechanism:** M2 (riskiest core engine slice) + F2 (replace `can_pay_priced_spell`'s early-return chain; sync MTG-676 first and leave the bargain arm to it) + F3 (`PaymentStep`).
- **Work:**
  1. Add `mana_window_open: bool` to `Payment` (`flow/payment.rs`).
  2. Generalize `FrameCompletion::DiscardPayment` -> `FrameCompletion::CostStep` (`flow/decision.rs`, `flow/payment.rs`) so `Sacrifice`, `Discard`, `Forage`, and `ExileFromGraveyard` commit their actual `EventBatch` immediately in 601.2h (running replacement effects and queuing triggers rather than deferring to `announced_cost_batch`).
  3. Extend `CoupledSearch` (`flow/mana/coupled.rs`) and `CoupledMemoKey` to drive the exact CR 601.2a -> 601.2g (`mana_window_open == true`) -> 601.2h (`mana_window_open == false`, legal cost-component ordering) state machine, with candidate symmetry folding by `(definition_id, predicate_match)` and zero-clone bypass to `PaymentModel` on uncoupled boards.
  4. Wire `play.rs::payable_spell_branch`, `can_pay_priced_spell`, `action.rs::priority_activate_ability_actions`, `payment_action_space`, and `compute_announced_mana_actions` to share that single feasibility/execution authority:
     - While `mana_window_open == true`, allow legal mana abilities (601.2g) before any 601.2h cost; closing into 601.2h forbids further explicit/coupled mana abilities while keeping commutative invariant fixed taps ergonomic under `Auto`/`skip_trivial`.
     - Inside 601.2h, allow interacting components (tap-then-sacrifice for waterbend/convoke/improvise + sacrifice; sacrifice/discard-then-delve) to execute in any legal order verified by the shared solver.
  5. Add/update all reproductions:
     - `Teval + Mountain + Thrill + Hill Giant` (`eld.rs` / `tdm.rs`) -> casts!
     - `Feed the Cycle + Teval + Swamp + nontoken Food` (plus token Food negative & `ExileIfWouldDie` negative) (`blb.rs`) -> casts only for nontoken unredirected Food!
     - `Thrill + Gray Ogre exiling discarded card` (`coupled_boards.rs`) -> must NOT cast!
     - `Kessig Wolfrider + ready Clone copying Sculpture Treasure + 2 GY cards` (`vow.rs`, once MTG-577 is synced) -> offered & activates!
     - Tap-then-sacrifice waterbend/convoke + sacrifice witness (`coupled_boards.rs`) + verify `iko.rs::fiend_artisan_can_tap_a_creature_for_mana_before_sacrificing_it` and `fiend_artisan_cannot_spend_its_only_sacrifice_for_mana`.
     - Reconcile pre-601.2g tests in `coupled_boards.rs` (`coupled_help_tap_enables_the_mana_for_a_colored_pip`, `coupled_convoke_keeps_delve_for_a_later_sacrifice`) which previously activated a mana ability *after* a 601.2h help tap in violation of CR 601.2g.
- **Obsolete symbols deleted:**
  - `FrameCompletion::DiscardPayment` (replaced by `FrameCompletion::CostStep`)
  - `Game::can_forage` ad-hoc mana-only check in `payment.rs`
  - `Game::can_pay_activation_graveyard_exile` pre-mana count check in `payment.rs` (once MTG-577 is synced)
  - Deferred-sacrifice filtering in `announced_cost_batch` (keep only trailing `Source(Sacrificed)` / source costs paid at completion)
- **Changed surfaces:** Native (`flow/payment.rs`, `flow/play.rs`, `flow/action.rs`, `flow/decision.rs`, `flow/mana.rs`, `flow/mana/coupled.rs`, `flow/mana/help.rs`, `flow/mana/profile.rs`); no new v11 columns or observation tokens.
- **Tests:**
  - Card roots: `cargo test -p managym-cards --test a_c blb:: --test d_g eld:: --test h_l iko:: --test tdm --test tla --test s_z tsp::` (plus `--test vow` once MTG-577 is synced)
  - Engine/rules: `cargo test -p managym-engine --lib flow::mana::tests` and `cargo test --test rules_tests cr_601_casting cr_602_activated_abilities structured_offers`

### Slice 4 — CR 616.1c–d entering face in `member_question` + CR 614.12 prospective ability-removal/counter-grant + citation/comment cleanup (~35–45 min)
- **Prerequisite:** MTG-577 (`cfd9b86243742625f0a5b369e23298662f045f06`: `day_night.rs`, `vow.rs`) synced into checkout.
- **Mechanism:** M4 + F4 (generalized entry ability changes reader replaces `alters_daybound`; enters-tapped land under `LoseAllAbilities` test).
- **Work:**
  1. Add `StaticKinds::alters_daybound` on `LayerBoard` (`managym/src/flow/statics.rs`).
  2. Replace `Game::night_entry_face` in `managym/src/flow/day_night.rs` with `should_enter_transformed_at_night(object, entry)` backed by `entry_has_daybound(object, entry)` (O(1) fast path when `!alters_daybound`, exact CR 614.12 prospective layer check when `alters_daybound` or an effect/entrant static alters daybound/abilities).
  3. Remove eager `night_entry_face` calls from `zones.rs::zone_move_proposal` and `proposed_event.rs::apply_entry_copy`. Insert the CR 616.1d step into `proposed_event.rs::member_question` right after CR 616.1c (`entry_copy_choices` + `copy_counters`), re-evaluating on every replacement loop iteration.
  4. Fix the stale `CR 712.14` citation on `zones.rs::battlefield_entry_face` (`CR 712.11a, 712.14`) and fix the duplicate `arsonist_attack` comment in `managym/cards/src/vow.rs`.
  5. Add all 5 directed tests in `managym/cards/tests/cards/vow.rs`:
     - copying `Gray Ogre` at night (choose Ogre -> front face up)
     - declining the copy -> `Fearsome Werewolf` with `transforms == 0`
     - counter-granted daybound (`EntersWithCounters` -> re-evaluates CR 616.1d -> enters back face up)
     - ability-removal static on entrant (`Fearful Villager` enters front face up at night)
     - native snapshot/restore at the copy prompt
- **Obsolete symbols deleted:** `Game::night_entry_face` (replaced by `should_enter_transformed_at_night` inside `member_question`).
- **Changed surfaces:** Native (`flow/day_night.rs`, `flow/proposed_event.rs`, `flow/zones.rs`, `flow/statics.rs`, `cards/src/vow.rs`); no wire/observation/v11 changes.
- **Tests:**
  - Card roots: `cargo test -p managym-cards --test vow --test h_l lea::`
  - Engine/rules: `cargo test --test rules_tests cr_614_replacement`

### Slice 5 — Conformance, Academy/Python/LLM parity & card-batch handoff checks (~30–40 min)
- **Work:**
  1. Check `conformance_tests`, Academy opening/navigation fixtures (`tests/academy/`), and `tests/model/test_pinned_pilot.py`. Re-record mutable evidence only where the CR 601.2a / 601.2g–h rules correction genuinely changes an intermediate state digest, stating the exact cause (never masking a regression).
  2. Run `managym/cards/tests/cards/observability.rs` (`every_effect_variant_reaches_the_learning_tokens`), rebuild and atomically install the native extension, and run all required Python admission, text-observation, record-coverage, and card-batch handoff checks (`docs/development.md#card-batch-handoff-checks`):
     ```bash
     (cd managym && cargo test --test conformance_tests)
     (cd managym && cargo test -p managym-cards --test catalog scryfall::)
     (cd managym && cargo test -p managym-engine --lib state_edit)
     (cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test observability -E 'test(observability::every_effect_variant_reaches_the_learning_tokens)')
     uv run --extra dev pytest tests/semantic/test_text_observation.py -k "label or every_observed_field" -q
     uv run --extra dev pytest tests/model/test_input_scales.py -q
     uv run --extra dev pytest tests/model/test_record_coverage.py tests/model/test_pinned_pilot.py -q
     ```
  3. Record exact command results and the tested commit in `scratch/plan.md`.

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

*(To be populated with tested commit and pass results by `card-implement` / `compress` on Slice 5.)*
