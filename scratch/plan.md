# MTG-578 Plan: VOW 2 — Blood Tokens and Vampires (45 cards)

Base commit: `9187912abdf70ab362b119a8ee2c5ef0067d0d84`
Parent scope: `MTG-576` (Innistrad: Crimson Vow closure, Wave 1 beside `MTG-577` VOW 1: day/night, werewolves and wolves).
Set ledger: none exists yet for `vow` (`.lf/wave/coverage/research/standard-2026-11/sets/` holds post-rotation Standard sets; VOW was scoped directly into `MTG-577`–`MTG-582`).
Target files: `managym/cards/src/vow.rs`, `managym/cards/src/tokens.rs`, `managym/cards/tests/cards/vow.rs` (mounted in `managym/cards/tests/cards.rs`).
Boundary: touches no spell-casting or turn-structure code.

---

## 1. Cohort Audit (against `managym/state/`, `managym/src/flow/`, and `managym/cards/`)

All 45 cards are new printings (`reprint=false` on Scryfall; none exist yet in `managym/cards/src/` or `reprints.tsv`).

| Category | Count | Details |
|---|---:|---|
| **A. Composes from today's types (+ 3 new tokens)** | **34** | 25 Blood-token / Vampire cards needing only `token.blood` (plus `token.insect_1_1_g` for `Old Rutstein`) + 9 pure-composition Vampire/DFC cards |
| **B. Waiting on a small shared primitive (built here)** | **11** | 10 orthogonal rules/engine primitives across payment, combat entry, granted state triggers, transform/damage triggers, dynamic target MV, layer conditions, linked-exile predicate, keyword-set count, and kind-scoped counter removal |
| **C. Waiting on an authority another Task owns** | **0** | No card requires day/night (VOW 1), disturb (VOW 3), training/exploit (VOW 4), cleave (VOW 5), or casting/turn-structure changes |
| **Total buildable in MTG-578** | **45** | **45 / 45 cards** |

> **Wave 1 coordination note (`MTG-577`):** VOW 1 runs in parallel in Wave 1 and also has two cards (`Howlpack Piper // Wildsong Howler`, `Concealing Curtains // Revealing Eye`) with "transforms into" triggers. Because `GameEvent::PermanentTransformed` + `TriggerCondition::Transforms` touches only `zones.rs`, `event.rs`, and `triggers.rs` (no casting or turn-structure code), building it here in Slice 3 delivers all 45/45 VOW 2 cards; whichever Wave 1 PR lands second reconciles any duplicate variant cleanly on rebase alongside `vow.rs` and `scripts/refresh_academy_fixtures.py`.

### New Tokens (`managym/cards/src/tokens.rs`)

Existing tokens reused: `token.treasure` (`Old Rutstein`). Three new tokens are needed (each using its earliest token printing with `layout = "token"` so `check_scryfall.py` passes):

| Token key | First token printing / Scryfall ID | Printed characteristics | Used by |
|---|---|---|---|
| `token.blood` | `tvow` #17 `a6f374bc-cd29-469f-808a-6a6c004ee8aa` | Colorless Artifact — Blood; `{1}, {T}, Discard a card, Sacrifice this token: Draw a card.` (`ActivatedAbilityDefinition { mana_cost: "{1}", tap_source: true, discard_card: true, sacrifice_source: true, effects: [DrawCards(1)] }`) | 31 cards in VOW 2 |
| `token.vampire_1_1_wb_lifelink` | `tvow` #16 `7eee78d3-c65f-4454-bd3c-1c55388422f5` | 1/1 white and black Creature — Vampire, Lifelink | `Edgar, Charmed Groom // Edgar Markov's Coffin` |
| `token.insect_1_1_g` | `p03` #2 `aa47df37-f246-4f80-a944-008cdf347dad` | 1/1 green Creature — Insect | `Old Rutstein` |

Note: `subtype.rs` already registers `"Blood"` (Artifact), `"Vampire"`, `"Bat"`, `"Insect"`, `"Kraken"`, `"Leviathan"`, `"Octopus"`, and `"Serpent"` (Creature). Shared helper in `vow.rs`: `blood_token()` = `CardPredicate { subtype: Some("Blood".into()), token: Some(true), ..Default::default() }` (CR 111.10g).

### New Primitives Design (CR-faithful, orthogonal, zero pinned-pilot / v9–v11 drift)

All new struct fields use `#[serde(skip_serializing_if = ...)]` on their default values so existing card definitions keep byte-identical content digests and learning tokens. No v11 observation columns are added or reordered; frozen v9/v10 inputs stay untouched. No existing variants or fields are renamed or removed, so `managym/src/cards/token_renames.rs` needs no retirements.

1. **Multi-permanent `SacrificeCost::count` & graveyard-activation sacrifice check (CR 602.2b, 701.17a)**
   - **Types (`managym/state/src/card.rs`):** Add `#[serde(skip_serializing_if = "is_one")] pub count: usize` (default `1`) to `SacrificeCost` (mirroring `TapCost::count`). Update the 18 existing struct literals (or add `..SacrificeCost::default()`).
   - **Engine (`managym/src/flow/action.rs`, `payment.rs`, `mana.rs`):**
     - Generalize `Game::can_pay_announced_activation` to accept `&[PermanentId]` reserved sacrifices (replacing `Option<PermanentId>`).
     - Add a shared feasibility check `sacrifice_activation_possible(player, &operation, cost, &ability.mana_cost)` verifying at least `cost.count` distinct sacrifice candidates exist alongside payable mana (taking care not to double-count a permanent whose mana is required to pay the mana cost; when all candidates are non-mana permanents, e.g. ordinary Blood tokens, check `candidates.len() >= cost.count && can_pay(..., &[])` in O(N); when any candidate is a mana source, verify a valid subset of size `cost.count` leaves mana payable).
     - Call that check in **both** `priority_activate_ability_actions` (battlefield) and `priority_card_ability_actions` (hand/graveyard — previously skipped `ability.sacrifice` entirely!).
     - In `payment.rs`: `payment_candidates` excludes permanents already committed in `payment.receipt.paid_as(How::Sacrificed)`; `pay_with_object` decrements `cost.count` in `payment.owed[0]` when `count > 1` (mirroring `CostComponent::Tap` at `payment.rs:1153`); `pay_cost_action` allows `or_mana` only when no sacrifices have been committed yet.
   - **Unlocks:** `Falkenrath Forebear`, `Restless Bloodseeker // Bloodsoaked Reveler` (and any future "Sacrifice N [predicate]" spell or ability cost).

2. **Combat entry for `Effect::Move` and `Effect::CreateTokenCopy` (CR 508.4)**
   - **Types (`managym/state/src/ability.rs`):**
     - Add `#[serde(skip_serializing_if = "std::ops::Not::not")] pub attacking: bool` to `Effect::Move` (only enters attacking when `to == ZoneType::Battlefield` during combat under the active player's control; `tapped` stays independent so both tapped-and-attacking and untapped-and-attacking compose cleanly).
     - Add `#[serde(skip_serializing_if = "std::ops::Not::not")] pub tapped_and_attacking: bool` to `Effect::CreateTokenCopy` (mirroring `Effect::CreateToken::tapped_and_attacking`).
   - **Engine (`managym/src/flow/resolution.rs`, `proposed_event.rs`):**
     - Add `attacking: bool` to `EventBinding::Moved` (or read it from `EventBinding::Moved { attacking: true, .. }` alongside `EventBinding::Created { attacking: true }` in `enter_attacking_choice` at `proposed_event.rs:1424`).
     - Reuse the existing `Decision::EnterAttacking` flow (sole defender auto-selected; multiple defenders — e.g. opponent + planeswalkers — prompt the controller per CR 508.4; outside active player's combat, permanent enters without attacking).
     - In `Effect::CreateTokenCopy`, pass `tapped: *tapped_and_attacking` into `ZoneEntry` and `EventBinding::Created { attacking: *tapped_and_attacking }`.
   - **Unlocks:** `Olivia, Crimson Bride`, `Runo Stromkirk // Krothuss, Lord of the Deep` (and any future reanimate-attacking / copy-attacking cards).

3. **Granted state triggers in `check_state_triggers` (CR 603.8, 607.5)**
   - **Types:** None — `TriggerCondition::State(Condition)`, `EffectiveTrigger::acquired: Option<GrantKey>`, `EffectiveTrigger::ability_index`, and `PendingTrigger::acquired` all already exist!
   - **Engine (`managym/src/flow/triggers.rs`):**
     - Ensure `trigger_index` / `indexed_sources(EventKinds::STATE_TRIGGER)` indexes battlefield permanents with granted `TriggerCondition::State` / `NoCounters` abilities (both `Modification::GrantTriggered` and `StaticAbility::TriggeredGrant`).
     - Update `check_state_triggers` (`triggers.rs:1819`) to iterate `printed.chain(granted)` (exact same pattern as `firing_triggers` at `triggers.rs:1161–1172`).
     - Update `state_trigger_waiting(source: Option<ObjectId>, acquired: Option<GrantKey>, ability_index: usize)` (`triggers.rs:1875`) to distinguish printed (`acquired: None, inline_effects.is_none()`) from granted (`acquired: Some(key), ability_index == slot`) occurrences so each granted state trigger fires once while waiting/on stack per CR 603.8 and re-triggers if resolved/countered while the condition still holds.
   - **Unlocks:** `Olivia, Crimson Bride` (and any future granted state trigger).

4. **Library-resident `Effect::Reveal` knowledge fix (CR 701.20)**
   - **Types:** None.
   - **Engine (`managym/src/flow/resolution.rs:2136`):** Replace the narrow `if matches!(what, ObjectSelector::LibraryTop(_))` check in `Effect::Reveal` with filtering `objects` currently in `ZoneType::Library` (grouped by owner) and calling `self.reveal_library_objects(owner, &lib_objects)`. That way `SelectCards { from: LibraryTop(1), min: 0, max: 1, effects: [Reveal { what: Selected }, ...] }` reveals the selected library top card publicly while keeping declined cards known only to the inspecting controller (via `remember_library_objects` at `resolution.rs:1629`).
   - **Unlocks:** `Runo Stromkirk` (and any future "look at top N, you may reveal one" effect).

5. **Transform event & trigger + exact attack-count size (CR 701.28a, 508.1)**
   - **Types (`managym/state/src/ability.rs`):**
     - Add `TriggerCondition::Transforms { subject: TriggerSubject }` ("Whenever [subject] transforms"; on a back face, `TriggerSubject::This` fires only when transforming into that face because the post-transform face's triggers are checked after `turn_over`).
     - Add `AttackSize::Exact(u8)` ("when you attack with exactly N creatures", `declared == usize::from(n)`). Keep `AttackSize::Alone` unchanged for pinned-pilot token stability.
   - **Engine (`managym/src/flow/event.rs`, `zones.rs`, `triggers.rs`, `functioning_abilities.rs`):**
     - Add `GameEvent::PermanentTransformed { permanent: PermanentId, object: ObjectId }` and `EventKind::PermanentTransformed` (aligned with `MTG-577` `df085a4c9:scratch/plan.md`).
     - Emit it from `Game::transform_permanent` (`zones.rs:1209`) after `turn_over` succeeds and `transforms += 1`.
     - Match `TriggerCondition::Transforms { subject }` in `triggers.rs` using `subject_matches_permanent` (binding `Target::Permanent(permanent)` in `trigger_context` and the permanent's controller in `event_player`).
   - **Note on Deadly Dancer mana:** `Mana::parse("RR").with_expiry(ManaExpiry::EndOfTurn)` already works end-to-end in `Effect::AddMana` (`mana.rs:6231` clears `ManaExpiry::EndOfTurn` only at `StepKind::Cleanup`) — zero new mana code needed!
   - **Unlocks:** `Alluring Suitor // Deadly Dancer` (and all future transform triggers, including VOW 1's `Wildsong Howler` / `Revealing Eye`).

6. **Permanent damage-recipient trigger filter (CR 120.2, 603.2)**
   - **Types (`managym/state/src/ability.rs`):** Add `DamageRecipientFilter::Permanent(Box<TriggerSubject>)` ("deals damage to a [subject]").
   - **Engine (`managym/src/flow/triggers.rs`):**
     - Match `(DamageRecipientFilter::Permanent(recipient), DamageTarget::Permanent(permanent_id))` via `subject_matches_permanent` (using LKI fallback if the permanent already left).
     - In `trigger_context`, when `leaf` is `TriggerCondition::DealsDamage { to: DamageRecipientFilter::Permanent(_), .. }` and `event` is `GameEvent::DamageDealt { target: DamageTarget::Permanent(id), .. }`, bind `Target::Permanent(*id)` as `ObjectSelector::Triggering` ("that creature"); `Player`/`Any` keeps binding the damage source as before.
   - **Unlocks:** `Vampire Slayer` (and any future "Whenever [source] deals damage to a [permanent], ..." trigger).

7. **Dynamic target mana-value upper bound (CR 115.1, 601.2c, 608.2b)**
   - **Types (`managym/state/src/ability.rs`):** Add `#[serde(skip_serializing_if = "Option::is_none")] pub max_mana_value: Option<Box<EffectValue>>` to `TargetRequirement` (mirroring `ObjectSelector::Each::max_mana_value` and `Effect::SelectCards::max_mana_value`). Update `TargetRequirement::reads_source_power` and `TargetRequirement::one`.
   - **Engine (`managym/src/flow/resolution.rs`):** In `target_fits_clause` (`resolution.rs:3654`, the single shared authority for announcement, trigger placement, retargeting, and CR 608.2b resolution recheck), evaluate `max_mana_value` against the target object's mana value (for `Target::Permanent`, `Target::StackSpell`, `Target::GraveyardCard`; false for `Player`/`StackAbility`). Keep `TargetSpec::GraveyardCardYouOwnWithinSourcePower` untouched for pinned pilots.
   - **Unlocks:** `Dominating Vampire` (and any future dynamic MV-bounded targeting clause).

8. **Layer-aware attached-permanent condition (CR 613.8, 303.4, 301.5)**
   - **Types (`managym/state/src/ability.rs`):** Add `Condition::AttachedMatches(CardPredicate)` (`reads_source() => true`, `is_resolution_only() => false`), symmetric with `Condition::SourceMatches(CardPredicate)`.
   - **Engine (`managym/src/flow/layers.rs`, `statics.rs`):**
     - In `layers.rs`: evaluate `Condition::AttachedMatches(predicate)` on `source.permanent.and_then(|src| self.game.attached_permanent(src))` via `self.matches(id, predicate, Some(source))`, and register its read layers in `condition_reads` beside `Condition::SourceMatches` so layer dependencies (e.g. Layer 4 subtype changes feeding Layer 7c `+2/+2` / `-2/-2`) sort accurately per CR 613.8.
     - In `statics.rs`: evaluate `Condition::AttachedMatches(predicate)` in `condition_holds` for non-layer callers (intervening-if / `Effect::If`).
   - **Unlocks:** `Gift of Fangs` (and any future conditional Aura/Equipment static or trigger).

9. **Linked-exile namesake predicate (CR 607.2a, 607.5, 201.2a)**
   - **Types (`managym/state/src/predicate.rs`):** Add `#[serde(skip_serializing_if = "std::ops::Not::not")] pub exiled_with_source_name: bool` to `CardPredicate` (parallel to `namesake: bool`, included in `reads_source()`).
   - **Engine (`managym/src/flow/statics.rs`, `triggers.rs`, `layers.rs`):**
     - Thread `Option<LinkedAbilitySource>` (or derive `AbilitySet::Printed(def)` / `AbilitySet::Acquired(key)` from the asking trigger/static source) into `object_matches_with_source`.
     - Match iff the candidate object's current name is non-empty (CR 201.2a) and equals the name of at least one card (`self.state.card_of(exiled).is_some()`, excluding tokens) currently returned by `self.state.exiled_with(linked_source)`.
   - **Unlocks:** `Circle of Confinement` (and any future linked-exile name-matching card).

10. **Distinct keyword count + kind-scoped counter removal (CR 122.1, 702)**
    - **Types (`managym/state/src/ability.rs`, `permanent.rs`):**
      - Add `EffectValue::DistinctKeywords { of: Box<ObjectSelector>, from: Keywords }` — ORs the layered `keywords` of every battlefield permanent selected by `of`, intersects with `from`, and returns the bit count (`popcount`).
      - Add `CounterKind::Bloodline` (`"bloodline"`) to `CounterKind` and `CounterKind::ALL` (`permanent.rs`).
      - Add `Effect::RemoveCountersOfKind { from: ObjectSelector, kind: CounterKind, #[serde(skip_serializing_if = "Option::is_none")] amount: Option<EffectValue> }` (`None` = remove all counters of `kind` from each selected permanent; `Some(n)` = remove up to `n`, clamped at 0; leaves all other counter kinds untouched). Keep `Effect::RemoveAllCounters` untouched for pinned pilots.
    - **Engine (`managym/src/flow/resolution.rs`, `layers.rs`):** Evaluate `DistinctKeywords` in `effect_value` and `comparison_value` (recording keyword layer reads in `layers.rs`); execute `RemoveCountersOfKind` via `self.change_counters(id, *kind, -to_remove)` in `resolution.rs`.
    - **Unlocks:** `Odric, Blood-Cursed` and `Edgar, Charmed Groom // Edgar Markov's Coffin` (plus future keyword-soup counters and kind-specific counter removals).

---

## 2. Mechanism-Ordered Build Slices

Slices are ordered riskiest primitive first, sized for ~30–50 minutes each. Defer `scripts/refresh_academy_fixtures.py` and `scratch/tour.yaml` updates until Slice 6.

### Slice 1 — Blood Token & Multi-Permanent Sacrifice Costs (`token.blood`, `SacrificeCost::count`, graveyard sacrifice legality) — 2 cards
- **Tokens added (`managym/cards/src/tokens.rs`):** `token.blood`, `token.vampire_1_1_wb_lifelink`, `token.insect_1_1_g`.
- **Primitive:** `SacrificeCost::count` (`managym/state/src/card.rs`), multi-sacrifice reservation in `can_pay_announced_activation` (`managym/src/flow/mana.rs`), `sacrifice_activation_possible` in both `priority_activate_ability_actions` and `priority_card_ability_actions` (`managym/src/flow/action.rs`), multi-step `CostComponent::Sacrifice` in `payment.rs`.
- **Cards (`managym/cards/src/vow.rs`):**
  1. `Falkenrath Forebear` (`vow #111`, `451559d0-b62d-4757-8eb5-f6b0e240899c`)
  2. `Restless Bloodseeker // Bloodsoaked Reveler` (`vow #128`, `71f67ac0-7901-4248-9cb7-2200fb8f893e`)
- **Test file setup:** Create `managym/cards/tests/cards/vow.rs` and mount `#[path = "cards/vow.rs"] mod vow;` in `managym/cards/tests/cards.rs`.
- **Focused test filter:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::)'`
  plus `cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 --test rules_tests -E 'test(payment) | test(sacrifice)'`.
- **Constructed interactions:**
  - `token.blood` activation: `{1}, {T}, Discard a card, Sacrifice`: fails with empty hand or without `{1}`; succeeds with 1 card in hand, draws 1, emits `PermanentSacrificed`, does not suffer summoning sickness while noncreature (CR 302.6), DOES suffer summoning sickness if animated without haste.
  - `Falkenrath Forebear` in graveyard: not offered with 0 or 1 Blood tokens or without `{B}`; with 2 Blood tokens and `{B}`, sacrifices two distinct Blood tokens (never the same token twice) and returns to battlefield; combat damage to player creates a Blood token; cannot block.
  - `Restless Bloodseeker`: end-step intervening-if triggers only if controller gained life this turn (both faces); sorcery-only `Sacrifice two Blood tokens` transforms to `Bloodsoaked Reveler` (not offered at instant speed or with 1 Blood token); back face `{4}{B}` drains 2.
  - Coupled payment check: if one of 2 Blood tokens was turned into a mana-producing permanent and its mana is needed to pay `{B}` for `Falkenrath Forebear`, activation is rejected; with 3 Blood tokens (or spare `{B}`), only legal sacrifice pairs are offered, and replay/fork determinism holds.
- **Surfaces changed:** Native (`state/src/card.rs`, `flow/action.rs`, `flow/payment.rs`, `flow/mana.rs`, `cards/src/tokens.rs`, `cards/src/vow.rs`), LLM text (`agent/ability_description.rs` for `SacrificeCost::count`), learning tokens (`cards/tests/cards/observability.rs`). No v11/Python schema changes.
- **Obsolete symbols deleted:** None (pure addition; `can_pay_announced_activation`'s `Option<PermanentId>` parameter is generalized in place to `&[PermanentId]`).

### Slice 2 — Combat-Entry Moves/Copies, Granted State Triggers & Library-Top Reveal — 2 cards
- **Primitives:**
  - `Effect::Move { attacking: bool }` and `Effect::CreateTokenCopy { tapped_and_attacking: bool }` (`managym/state/src/ability.rs`, `managym/src/flow/resolution.rs`, `proposed_event.rs` reusing `enter_attacking_choice` / `Decision::EnterAttacking`).
  - Granted `TriggerCondition::State` support in `check_state_triggers`, `state_trigger_waiting`, and `EventKinds::STATE_TRIGGER` indexing (`managym/src/flow/triggers.rs`).
  - General library-zone reveal in `Effect::Reveal` (`managym/src/flow/resolution.rs:2136`).
- **Cards (`managym/cards/src/vow.rs`):**
  3. `Olivia, Crimson Bride` (`vow #245`, `301dacc9-ef92-4515-b907-a70d6c3fd73e`)
  4. `Runo Stromkirk // Krothuss, Lord of the Deep` (`vow #246`, `f6c0fca5-b759-4543-95e2-8d712aae5281`)
- **Focused test filter:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::olivia_crimson_bride) | test(vow::runo_stromkirk)'`
  plus `cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 --test rules_tests -E 'test(state_trigger) | test(enter_attacking)'`.
- **Constructed interactions:**
  - `Olivia, Crimson Bride`: attacks -> returns creature card from graveyard tapped and attacking (prompts `Decision::EnterAttacking` when opponent controls a planeswalker, auto-selects opponent otherwise); stays on battlefield while Olivia or another legendary Vampire (`Henrika`, `Edgar`, `Anje`) is controlled; when last legendary Vampire leaves, granted state trigger fires once (does not spam while on stack per CR 603.8) and exiles the creature; if Olivia is destroyed in response to her own attack trigger, the returned creature still enters attacking and immediately triggers its granted state trigger to exile itself.
  - `Runo Stromkirk // Krothuss, Lord of the Deep`: ETB puts up to one creature card from graveyard on top of library (optional: 0 legal or declining works); upkeep `SelectCards { from: LibraryTop(1) }` reveals top card ONLY to controller while choosing (opponent viewer privacy holds if declined!); revealing a creature card with MV ≥ 6 transforms Runo (and makes the card public), while revealing a noncreature or MV ≤ 5 card does not transform; `Krothuss` attacking copies another attacking creature tapped and attacking (1 token normally, 2 tokens if Kraken/Leviathan/Octopus/Serpent; copies transformed DFC's up face per CR 707.8a; prompts defender choice when opponent has a planeswalker).
- **Surfaces changed:** Native (`state/src/ability.rs`, `flow/resolution.rs`, `flow/proposed_event.rs`, `flow/triggers.rs`, `cards/src/vow.rs`), LLM text (`agent/ability_description.rs`), learning tokens (`cards/tests/cards/observability.rs`). No v11/Python schema changes.
- **Obsolete symbols deleted:** Replaces the narrow `matches!(what, ObjectSelector::LibraryTop(_))` branch in `Effect::Reveal` (`resolution.rs:2136`) with the general library-zone check.

### Slice 3 — Transform Triggers, Exact Attack Size, Permanent Damage-Recipient Filter & Dynamic Target MV — 3 cards
- **Primitives:**
  - `GameEvent::PermanentTransformed` + `TriggerCondition::Transforms { subject }` + `AttackSize::Exact(u8)` (`managym/state/src/ability.rs`, `managym/src/flow/event.rs`, `zones.rs`, `triggers.rs`, `functioning_abilities.rs`).
  - `DamageRecipientFilter::Permanent(Box<TriggerSubject>)` with damaged-permanent `trigger_context` (`managym/state/src/ability.rs`, `managym/src/flow/triggers.rs`).
  - `TargetRequirement::max_mana_value: Option<Box<EffectValue>>` in `target_fits_clause` (`managym/state/src/ability.rs`, `managym/src/flow/resolution.rs`).
- **Cards (`managym/cards/src/vow.rs`):**
  5. `Alluring Suitor // Deadly Dancer` (`vow #141`, `397ffd01-c090-4233-9f5a-5f765886d498`)
  6. `Vampire Slayer` (`vow #43`, `a8f6f03b-5a4e-4532-9c9e-24c75df2769f`)
  7. `Dominating Vampire` (`vow #154`, `4b11d234-c6e4-45b2-a3c2-dcacc77cc084`)
- **Focused test filter:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::alluring_suitor) | test(vow::vampire_slayer) | test(vow::dominating_vampire)'`.
- **Constructed interactions:**
  - `Alluring Suitor // Deadly Dancer`: attacking with 1 or 3 creatures does NOT transform; attacking with exactly 2 creatures (even if Suitor itself isn't one of them!) transforms it into `Deadly Dancer`; transforming fires `Transforms` and adds `{R}{R}` with `ManaExpiry::EndOfTurn` that survives from declare-attackers into postcombat main phase (while ordinary floating `{R}` empties at step end!) and empties at cleanup; `{R}{R}` pumps Deadly Dancer and another target creature `+1/+0` (fizzles if the other target becomes illegal).
  - `Vampire Slayer`: dealing nonlethal combat or noncombat damage (e.g., fight/bite) to a Vampire triggers and destroys that Vampire; blocked by two 4/4 Vampires and assigning 1 damage to each destroys both; dealing damage to a non-Vampire or having damage prevented to 0 does not trigger; indestructible Vampire survives.
  - `Dominating Vampire`: ETB can target a creature with MV ≤ Vampire count (including itself, so ≥ 1); steals, untaps, grants haste until end of turn; if Vampires are removed in response so Vampire count drops below target's MV before resolution, target becomes illegal and trigger fizzles (CR 608.2b).
- **Surfaces changed:** Native (`state/src/ability.rs`, `flow/event.rs`, `flow/zones.rs`, `flow/triggers.rs`, `flow/functioning_abilities.rs`, `flow/resolution.rs`, `cards/src/vow.rs`), LLM text (`agent/ability_description.rs`), learning tokens (`cards/tests/cards/observability.rs`). No v11/Python schema changes.
- **Obsolete symbols deleted:** None (pure additions).

### Slice 4 — Attached Condition, Linked-Exile Predicate, Distinct Keywords & Kind-Scoped Counter Removal — 4 cards
- **Primitives:**
  - `Condition::AttachedMatches(CardPredicate)` in `layers.rs` (with CR 613.8 read-layer tracking) & `statics.rs`.
  - `CardPredicate::exiled_with_source_name` in `predicate.rs`, `statics.rs`, `triggers.rs`, `layers.rs` (CR 607.2a/607.5/201.2a).
  - `EffectValue::DistinctKeywords { of, from }` in `ability.rs`, `resolution.rs`, `layers.rs`.
  - `CounterKind::Bloodline` (`permanent.rs`) + `Effect::RemoveCountersOfKind { from, kind, amount }` (`ability.rs`, `resolution.rs`).
- **Cards (`managym/cards/src/vow.rs`):**
  8. `Gift of Fangs` (`vow #113`, `a864375f-99c3-4c68-9440-bc25ff6d0dc0`)
  9. `Circle of Confinement` (`vow #7`, `13031fb6-9d5a-4add-9a86-28b2a9373fd2`)
  10. `Odric, Blood-Cursed` (`vow #243`, `81a79f5f-a65a-4b43-b58c-cdfa09cc7855`)
  11. `Edgar, Charmed Groom // Edgar Markov's Coffin` (`vow #236`, `63ba8eef-b834-4031-b0a1-0f8505d53813`)
- **Focused test filter:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::gift_of_fangs) | test(vow::circle_of_confinement) | test(vow::odric_blood_cursed) | test(vow::edgar_charmed_groom)'`.
- **Constructed interactions:**
  - `Gift of Fangs`: gives `+2/+2` to a Vampire (and dynamically flips from `-2/-2` to `+2/+2` if a Layer 4 effect grants Vampire or `AllCreatureTypes`, and back if removed); gives `-2/-2` to a non-Vampire (killing a 2/2).
  - `Circle of Confinement`: exiles opponent's MV ≤ 3 creature until Circle leaves (returns it immediately when Circle leaves); while exiled, opponent casting another Vampire with the same name gains controller 2 life (even if Circle is destroyed in response to the cast trigger); casting a different-named Vampire or a non-Vampire with the same name (or a face-down spell) does not trigger; exiling a token does not match future casts.
  - `Odric, Blood-Cursed`: counts each of the 12 listed keywords at most once across all creatures you control (including granted/counter keywords; ignores unlisted keywords like `Flash`/`Defender`/`Changeling`; 2 creatures with flying = 1 Blood token, not 2).
  - `Edgar, Charmed Groom // Edgar Markov's Coffin`: buffs other Vampires you control `+1/+1` (not himself); when Edgar dies, returns transformed under owner's control (even if stolen by opponent!); upkeep creates `1/1 WB Vampire with lifelink` and adds a bloodline counter; on 3rd (or ≥ 3 via counter doubling) bloodline counter, removes ALL bloodline counters while preserving any non-bloodline counter (e.g. stun counter) and transforms back to Edgar.
- **Surfaces changed:** Native (`state/src/predicate.rs`, `state/src/ability.rs`, `state/src/permanent.rs`, `flow/layers.rs`, `flow/statics.rs`, `flow/triggers.rs`, `flow/resolution.rs`, `cards/src/vow.rs`), LLM text (`agent/ability_description.rs`), learning tokens (`cards/tests/cards/observability.rs`). No v11/Python schema changes.
- **Obsolete symbols deleted:** None (pure additions).

### Slice 5 — Blood Token Generators & Sacrifice Payoffs (Pure Composition Cohort 1) — 18 cards
- **Primitive:** None — composes entirely from existing types + `token.blood`.
- **Cards (`managym/cards/src/vow.rs`):**
  12. `Syphon Essence` (`vow #84`, `435a2d31-ac2c-45aa-8369-6c2d6fbba4e4`)
  13. `Blood Fountain` (`vow #95`, `dd03651e-ada0-41dc-8722-0eba476943e3`)
  14. `Bloodcrazed Socialite` (`vow #96`, `8b12c378-1103-4a50-88fa-cf5a2deef463`)
  15. `Bloodvial Purveyor` (`vow #98`, `4889c58b-8b84-42af-a56c-e886655aa997`)
  16. `Gluttonous Guest` (`vow #114`, `18c07288-1c71-4e71-bdf5-910eb583a1d8`)
  17. `Grisly Ritual` (`vow #116`, `53cdf2ab-3acd-49bd-8273-84c1cfc92883`)
  18. `Pointed Discussion` (`vow #126`, `076deb63-f7e2-498f-a66a-8a190370a3b3`)
  19. `Vampire's Kiss` (`vow #136`, `974bf8cc-4259-48cc-8e7f-1580bb010d3f`)
  20. `Voldaren Bloodcaster // Bloodbat Summoner` (`vow #137`, `ca5297a5-bcaa-41fd-a397-e44dc4e00ba3`)
  21. `Belligerent Guest` (`vow #144`, `1bb844c4-f41c-4411-a80a-c19e1d97b272`)
  22. `Blood Hypnotist` (`vow #145`, `d85e0477-9176-4a3e-badc-f1c1c734e59c`)
  23. `Blood Petal Celebrant` (`vow #146`, `0c3a4927-f06c-424d-92a9-b40cf8e3e209`)
  24. `Bloody Betrayal` (`vow #147`, `8970a5d6-dcab-415a-851b-20e228ef7d16`)
  25. `Falkenrath Celebrants` (`vow #156`, `4c3c5778-4760-4a8c-8d8d-693e29a0a74b`)
  26. `Lacerate Flesh` (`vow #166`, `c7e0c0dc-2d35-4e5a-81da-dd5f35b8e579`)
  27. `Olivia's Attendants` (`vow #172`, `d9702fa3-9323-4e2f-92c9-6c31df198af2`)
  28. `Sanguine Statuette` (`vow #177`, `706fafd4-443f-4e16-972e-86c16f22670a`)
  29. `Vampires' Vengeance` (`vow #180`, `20d2d886-13a2-44f1-966a-ec674622fd01`)
- **Focused test filter:**
  `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::)'`.
- **Constructed interactions:**
  - `Gluttonous Guest` + `Blood Hypnotist` + `Sanguine Statuette` + `Bloodcrazed Socialite`: sacrificing a Blood token (via its own activation or Socialite's attack trigger) triggers Guest (+1 life), Hypnotist (once per turn: target can't block), and Statuette (optional 3/3 Vampire artifact creature with haste until EOT); sacrificing a second Blood token that turn triggers Guest and Statuette again, NOT Hypnotist.
  - `Voldaren Bloodcaster // Bloodbat Summoner`: nontoken creature dying (or Bloodcaster itself even if a token copy) creates a Blood token; token creature dying does not; creating the 5th Blood token (including creating 2 simultaneously from `Vampire's Kiss` to cross from 4 to 6) transforms once (CR 701.28f stops double-flip); `Bloodbat Summoner` beginning-of-combat indefinitely turns a Blood token into a 2/2 black Bat Artifact Creature — Blood Bat with flying and haste (persists across turns!).
  - `Bloodvial Purveyor`: opponent casting a spell gives the opponent a Blood token (`ForPlayer(TriggeringPlayer)`); Purveyor attacking pumps `+1/+0` per opponent Blood token.
  - `Olivia's Attendants`: ping deals 1 -> 1 Blood token; combat damage split across two blockers triggers ONCE for total damage dealt (`SourceDealsDamage` -> 6 Blood tokens).
  - `Lacerate Flesh`: 4 damage to a 2/2 creates 2 Blood tokens; 4 damage to a 4/4 creates 0; 4 damage to a 3/3 with 2 marked damage creates 3.
  - `Blood Petal Celebrant`: first strike while attacking, not while blocking; creates Blood on death.
- **Surfaces changed:** `managym/cards/src/vow.rs`, `managym/cards/tests/cards/vow.rs`. No engine/observation/Python changes.
- **Obsolete symbols deleted:** None (pure card additions).

### Slice 6 — Remaining Vampire/Blood Payoffs & DFCs (Pure Composition Cohort 2) + Branch-Wide Verification — 16 cards
- **Primitive:** None — composes entirely from existing types + `token.blood` + `token.insect_1_1_g`.
- **Cards (`managym/cards/src/vow.rs`):**
  30. `Voldaren Epicure` (`vow #182`, `ae154e64-f626-45fb-bd52-840c1c27b2d3`)
  31. `Anje, Maid of Dishonor` (`vow #231`, `1bfac4ab-97f1-448c-8554-42ed03eb5656`)
  32. `Bloodtithe Harvester` (`vow #232`, `f0192cf7-3391-4720-b9c8-72dec5dde01e`)
  33. `Old Rutstein` (`vow #244`, `625b8023-2ef1-4b7b-9e48-4f774fee14e0`)
  34. `Blood Servitor` (`vow #252`, `87845cc2-bf5d-491d-bfa2-b33b034557a4`)
  35. `Ceremonial Knife` (`vow #254`, `9ccb4b1e-ef8f-4c5f-8b5b-6148455442f7`)
  36. `Voldaren Estate` (`vow #267`, `2577e5fd-903a-44ce-989a-d53d56511ad3`)
  37. `Welcoming Vampire` (`vow #46`, `d8f69cea-823c-482b-a605-8138b3d950e6`)
  38. `Bloodsworn Squire // Bloodsworn Knight` (`vow #97`, `a7cbdd54-7685-4921-ab60-dc36e647a4c5`)
  39. `Henrika Domnathi // Henrika, Infernal Seer` (`vow #119`, `946ca338-5f43-4cff-bd93-1b28449c5fdc`)
  40. `Innocent Traveler // Malicious Invader` (`vow #121`, `13a5e5fd-a67a-4c0e-97ae-923bdbc1be20`)
  41. `Skulking Killer` (`vow #130`, `497b94b9-c5d7-4e94-87c2-ca1342588d79`)
  42. `Markov Retribution` (`vow #171`, `48d3840c-db27-4512-bfe3-92249094e5b4`)
  43. `Markov Purifier` (`vow #241`, `bb95d34a-0b13-4533-9efc-08381c81e6cd`)
  44. `Markov Waltzer` (`vow #242`, `c2f45bc0-36ed-44ec-9bc8-31ea7c7fafdb`)
  45. `Wedding Invitation` (`vow #260`, `ddc22ff6-4081-47ce-bc8a-e063f5f4d044`)
- **Focused test filter & branch-wide gates:**
  - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 -p managym-cards --test cards -E 'test(vow::) | test(observability::every_effect_variant_reaches_the_learning_tokens)'`
  - Rebuild native extension, run `uv run python scripts/refresh_academy_fixtures.py` (new definitions shift name-ordered `CardDefId`s), update `scratch/tour.yaml`.
  - Run `uv run --extra dev pytest tests/model/test_pinned_pilot.py tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/academy/test_learn_setup.py -q`.
- **Constructed interactions:**
  - `Anje, Maid of Dishonor` + `Bloodtithe Harvester` + `Voldaren Estate`: Anje ETB creates Blood (once per turn; second Vampire entering same turn does not re-trigger); Anje `{2}, Sac another creature or Blood` drains 2 (cannot sacrifice herself); Harvester `{T}, Sac this` (sorcery) gives `-2X/-2X` (`Scaled { factor: -2, .. }`); Voldaren Estate `{T}, Pay 1 life` adds Vampire-only any-color mana (rejected for non-Vampire spells) and `{5}, {T}` costs `{1}` less per Vampire controlled (free `{T}` with 5 Vampires).
  - `Old Rutstein`: ETB and upkeep mill 1 — land -> Treasure, creature -> 1/1 green Insect, instant/sorcery/artifact/enchantment -> Blood; a Land Creature (`Dryad Arbor`) creates BOTH a Treasure and an Insect; works under graveyard exile replacement (CR 701.13c).
  - `Welcoming Vampire`: triggers once per turn when one or more other creatures with layered power ≤ 2 enter (anthem pushing a 2/2 to 3/3 does NOT trigger; two 1/1s entering simultaneously draw 1 card).
  - `Bloodsworn Squire // Bloodsworn Knight`: discarding the 4th creature card as the activation cost makes the graveyard contain 4 creature cards at resolution and transforms it into a 4/4 `Bloodsworn Knight` whose CDA updates dynamically as creature cards enter/leave graveyard.
  - `Henrika Domnathi // Henrika, Infernal Seer`: beginning-of-combat `TriggerModes { unchosen: true }` tracks chosen modes across turns; back face `{1}{B}{B}` pumps creatures with flying, deathtouch, and/or lifelink `+1/+0` (each matching creature once even if it has all three).
  - `Innocent Traveler // Malicious Invader`: upkeep offers opponent optional creature sacrifice via `ForPlayer(EachOpponent, [may_sacrifice])`; sacrificing prevents transform; declining or having 0 creatures transforms into `Malicious Invader` which gets `+2/+0` while opponent controls a Human.
  - `Skulking Killer`: always targets opponent's creature on ETB; resolves `-2/-2` only if opponent controls no other creatures at resolution.
  - `Markov Retribution`: "choose both" applies `+1/+0` to your creatures FIRST, so the Vampire deals its boosted power to another target creature (distinct-target relation enforced).
  - `Ceremonial Knife`: `+1/+0` and granted `SourceDealsCombatDamage` (triggers once per combat damage step even when split across multiple blockers).
  - `Wedding Invitation`: ETB draws 1; `{T}, Sac` makes target creature unblockable this turn, and also grants lifelink iff it's a Vampire.
- **Surfaces changed:** `managym/cards/src/vow.rs`, `managym/cards/tests/cards/vow.rs`, refreshed Academy fixtures (`managym/academy/fixtures/*.json`), `scratch/tour.yaml`.
- **Obsolete symbols deleted:** None (pure card additions).

---

## 3. Large-Board Stress Shapes for `card-perf`

When `card-perf` runs `cargo run --release --features benchmark --example bench_states --manifest-path managym/Cargo.toml`, run these existing states plus compact VOW recipes at sizes `4,8,16` (checking linear `calls`, `states`, and retired instructions):

1. **Blood token flood & multi-sacrifice payment (`duplicate-tokens`, plus compact VOW recipe with `N` Blood tokens, `N` cards in hand, `Restless Bloodseeker` on board, and `Falkenrath Forebear` in graveyard):**
   - Exercises `actions`, `step:activate`, `observe`, `clone`: verifies `priority_activate_ability_actions`, `priority_card_ability_actions`, and `sacrifice_activation_possible` (`count: 2`) do not scale quadratically/exponentially with `N` Blood tokens or `N` hand cards.
2. **Blood sacrifice & Vampire ETB trigger fanout (`triggers`, `collector-food`, plus compact VOW recipe with `N` copies of `Gluttonous Guest` + `Blood Hypnotist` + `Sanguine Statuette` + `Voldaren Bloodcaster` + `Welcoming Vampire` on Blood creation/sacrifice):**
   - Exercises `triggers`, `step:resolve`, `observe`: verifies `EventKind::PermanentSacrificed`, `OnceEachTurn` suppression, and Blood-count intervening-if checks stay linear.
3. **Granted state triggers & Aura/tribal layer rebuilds (`diverse-statics`, `attachments`, plus compact VOW recipe with `N` creatures reanimated by `Olivia, Crimson Bride`, `N` `Gift of Fangs`, `Edgar, Charmed Groom`, and `Bloodsworn Knight`):**
   - Exercises `characteristics`, `step:resolve`, `clone`: verifies `check_state_triggers` over granted `TriggerCondition::State` abilities and `Condition::AttachedMatches` CR 613.8 dependency sorting stay linear.
4. **Graveyard activation & dynamic target MV enumeration (`graveyard-routes`, plus compact VOW recipe with `N` `Falkenrath Forebear` in graveyard + `N` Blood tokens, and `Dominating Vampire` entering beside `N` Vampires against `N` opponent creatures):**
   - Exercises `actions`, `step:resolve`: verifies graveyard multi-sacrifice feasibility and `TargetRequirement::max_mana_value` candidate filtering stay linear.
5. **Restricted Vampire mana & Vampire cost-reduced activation (`restricted-filter`, `diverse-mana`, plus compact VOW recipe with `N` `Voldaren Estate` + `N` Vampires + Vampire/non-Vampire hand):**
   - Exercises `actions`, `step:cast`, `step:activate`: verifies `ManaRestriction::spell(["Vampire"])` + `life_cost: 1` + `cost_reduction_per` payment search stays linear.
6. **Multi-attacker copy/reanimation combat (`choices`, plus compact VOW recipe with `Krothuss, Lord of the Deep` + `N` attacking Krakens/Vampires + `Olivia, Crimson Bride` + `Alluring Suitor` vs opponent with planeswalker):**
   - Exercises `step:attack`, `step:choice`, `step:resolve`: verifies `Decision::EnterAttacking`, simultaneous `CreateTokenCopy { tapped_and_attacking: true }`, and `AttackSize::Exact(2)` trigger matching stay linear.

---

## 4. Author's Synergies & Key Cross-Card Interaction Checks

- **Blood token economy & sacrifice engine:** `Voldaren Epicure` + `Blood Fountain` + `Vampire's Kiss` + `Voldaren Estate` feeding `Gluttonous Guest` (+1 life) → `Restless Bloodseeker` (end-step Blood) / `Markov Purifier` (end-step pay `{2}` draw), `Blood Hypnotist` (once-per-turn can't block), `Sanguine Statuette` (optional 3/3 Vampire haste), `Falkenrath Forebear` (graveyard 2-Blood recursion), `Anje, Maid of Dishonor` (drain 2), `Bloodtithe Harvester` (`-2X/-2X`), and `Voldaren Bloodcaster` (5-Blood flip into `Bloodbat Summoner` animating Blood tokens permanently into 2/2 flying haste Bats).
- **Vampire tribal & combat pressure:** `Edgar, Charmed Groom` (`+1/+1` lord, dies -> Coffin -> 1/1 lifelink Vampires -> transforms back after 3 bloodline counters) + `Olivia, Crimson Bride` (reanimates tapped & attacking with granted legendary-Vampire state trigger; kept alive by Edgar/Anje/Henrika even if Olivia leaves!) + `Markov Waltzer` + `Markov Retribution` (choose both: pump then boosted bite) + `Dominating Vampire` (dynamic MV ≤ Vampire count) + `Vampires' Vengeance` (2 damage to non-Vampires, sparing the Vampire board) + `Wedding Invitation` (unblockable + lifelink on Vampires) + `Gift of Fangs` (`+2/+2` on Vampires, `-2/-2` removal on non-Vampires).
- **Graveyard & transform loops:** `Old Rutstein` (mill -> Treasure/Insect/Blood) + `Bloodsworn Squire // Bloodsworn Knight` (discard fuels 4-creature transform & `*/*` CDA) + `Blood Fountain` (recur 2 creatures) + `Runo Stromkirk // Krothuss, Lord of the Deep` (graveyard-to-top setups MV ≥ 6 upkeep reveal transform into Kraken/Vampire combat copier) + `Olivia, Crimson Bride` (graveyard-to-combat reanimation).
- **Anti-Vampire & defensive interaction:** `Circle of Confinement` (linked-exile MV ≤ 3 + same-name Vampire cast life gain) + `Vampire Slayer` (damage-recipient Vampire destruction on combat or fight/bite) + `Welcoming Vampire` (once-per-turn draw on small Vampires/tokens like Edgar's 1/1s and Rutstein's 1/1 Insects) + `Bloodvial Purveyor` (gives opponent Blood tokens, then pumps off opponent's Blood count).
