# MTG-579 Plan: 41 VOW Disturb, Spirit, and Aura Cards

Task: **MTG-579** — *Make the 41 VOW disturb, Spirit and Aura batch cards playable* (Wave 2 of MTG-576 Innistrad: Crimson Vow closure).
Base commit: `ac7e2ee22c7bb7fa47820badeb48c6e0011644e4` (`managym/cards/src/vow.rs` currently holds 2 FDN-era cards: `Halana and Alena, Partners` and `Undying Malice`; `managym/cards/sets/vow` is already a dedicated set crate, and no `managym/cards/tests/vow.rs` test root exists yet).

## Cohort Audit (41 Cards)

Audited every card's Scryfall Oracle text (both faces for DFCs) directly against `managym/state/src/{card,ability,effect,predicate,permanent,game_object}.rs` and `managym/src/flow/`.

### 1. Composes from Today's Engine Types (22 cards)

No engine rule changes required; only catalog definitions in `managym/cards/src/vow.rs` and two token definitions in `managym/cards/src/tokens.rs` (`token.spirit_cleric`, plus `token.blood` if Wave 1 MTG-578 has not yet landed).

| # | Card | Key Composition Notes |
|---|---|---|
| 1 | Dawnhart Geist | `TriggerCondition::casts(You, Enchantment)` -> `GainLife(2)` |
| 2 | Hallowed Haunting | `StaticKeywordGrant` (`ControlsAtLeast(7, Enchantment)`) + `casts(You, Enchantment)` -> `CreateToken("token.spirit_cleric")` (`*/*` Spirit Cleric CDA) |
| 3 | Heron-Blessed Geist | `ActivationZone::Graveyard`, `PaymentCost::source(How::Exiled)`, `ActivationRestrictions { sorcery_timing: true, condition: Some(ControlsAtLeast(1, Enchantment)) }`, `token.flying_spirit` |
| 4 | Nebelgast Beguiler | `{W}, {T}: Tap target creature` |
| 5 | Nurturing Presence | `Effect::enchant(Creature)`, `TriggeredGrant(Attached, ETB(YouControl(Creature)) -> +1/+1 EOT)`, ETB -> `token.flying_spirit` |
| 6 | Sigarda's Imprisonment | `Enchant creature`, `StaticRestriction(Attached, CantAttackOrBlock)`, `{4}{W}: Exile Attached + CreateToken("token.blood")` (deduplicate `token.blood` if MTG-578 lands first) |
| 7 | Supernatural Rescue | `StaticAbility::FlashIf(ControlsAtLeast(1, Spirit))`, `YouCastThis` -> `TargetClause(up_to(2, CreatureOpponentControls), Tap)`, `Enchant creature you control`, `+1/+2` |
| 8 | Voice of the Blessed | `when_you_gain_life` -> `+1/+1`, two `StaticKeywordGrant(This, SourceCountersAtLeast(PlusOnePlusOne, 4 / 10))` |
| 9 | Cradle of Safety | `Flash`, `Enchant creature you control`, ETB -> `Attached` gains `Hexproof` EOT, `+1/+1` |
| 10 | Fear of Death | `Enchant creature`, ETB -> `MillCards(2)`, `StaticContinuous(Attached, ModifyPt(-X, 0))` with `Scaled(-1, GraveyardMatching(default))` |
| 11 | Geistlight Snare | Two `StaticAbility::CostsLess { amount: 1, condition }` (Spirit / Enchantment — `play.rs:786` sums both), `CounterUnlessPays({3})` |
| 12 | Steelclad Spirit | `Defender`, ETB(`you_control(Enchantment)`) -> `until_end_of_turn(This, GrantStatic(CombatRule(This, AttacksDespiteDefender)))` |
| 13 | Wanderlight Spirit | `Flying`, `BlockRestriction::CantBlock(excluding(keyword(Flying)))` |
| 14 | Whispering Wizard | `TriggerCondition::OnceEachTurn(casts(You, noncreature()))` -> `token.flying_spirit` |
| 15 | Rending Flame | `DealDamage(5, Target(CreatureOrPlaneswalker))` + `If(TargetMatches(Spirit), DealDamageToPlayer(TargetController, 2))` |
| 16 | Nature's Embrace | `Enchant creature or land`, two `StaticContinuous(Attached, AttachedMatches(Creature / Land))` granting `+2/+2` and `{T}: AddOneColorManaValue(2)` |
| 17 | Sheltering Boughs | `Enchant creature`, ETB -> `DrawCards(1)`, `+1/+3` |
| 18 | Heron of Hope | `Flying`, `ReplacementEffect::ModifyLifeGain { who: You, additional: 1 }`, `{1}{W}` -> `Lifelink` EOT |
| 19 | Estwald Shieldbasher | Attacks -> `OptionalPayment({1}, if_paid: Indestructible EOT)` |
| 20 | Traveling Minister | `{T}`, sorcery timing -> `Target(Creature)` +1/+0 EOT + `GainLife(1)` |
| 21 | Cruel Witness | `Flying`, `casts(You, noncreature())` -> `Surveil(1)` |
| 22 | Resistance Squad | ETB with `intervening_if: Compare(each_other_you_control(Human).count(), Ge, 1)` -> `DrawCards(1)` |

### 2. Waiting on a Small Shared Primitive Built in This Task (19 cards)

| # | Card | Missing Shared Primitive(s) |
|---|---|---|
| 23 | Distracting Geist // Clever Distraction | Disturb |
| 24 | Drogskol Infantry // Drogskol Armaments | Disturb |
| 25 | Kindly Ancestor // Ancestor's Embrace | Disturb |
| 26 | Twinblade Geist // Twinblade Invocation | Disturb |
| 27 | Binding Geist // Spectral Binding | Disturb |
| 28 | Lantern Bearer // Lanterns' Lift | Disturb |
| 29 | Mirrorhall Mimic // Ghastly Mimicry | Disturb (reuses existing optional `EntersAsCopy` and `CreateTokenCopy(Attached)`) |
| 30 | Mischievous Catgeist // Catlike Curiosity | Disturb |
| 31 | Dorothea, Vengeful Victim // Dorothea's Retribution | Disturb (plus `token.spirit_4_4_w_flying`; end-of-combat delayed sacrifice composes via `DelayedEvent::Whenever(BeginningOf(EndOfCombat, AnyPlayer))`) |
| 32 | Faithbound Judge // Sinner's Judgment | Disturb, Enchant player (`AttachmentTarget`, `PlayerSelector::EnchantedPlayer`), `CounterKind::Judgment`, source-aware `combat_rule` |
| 33 | Radiant Grace // Radiant Restraints | Enchant player, `Effect::Move` explicit `attach_to`, `StaticAbility::EnchantedPlayerEntersTapped` |
| 34 | Soulcipher Board // Cipherbound Spirit | `CounterKind::Omen` (`SelectCards` on `LibraryTop(2)` + `RemoveCounters(chosen: Some(Omen))` + `TransformSource` already compose) |
| 35 | Katilda, Dawnhart Martyr // Katilda's Rising Dawn | Disturb, Protection from subtype (`SourceQuality::Subtype`) |
| 36 | Brine Comber // Brinebound Gift | Disturb, Generalized `TriggerCondition::BecomesTargeted` |
| 37 | Stormchaser Drake | Generalized `TriggerCondition::BecomesTargeted` |
| 38 | Gutter Skulker // Gutter Shortcut | Disturb, `Condition::SourceAttackingAlone` + source-aware `CantBeBlockedIf` |
| 39 | Militia Rallier | `Restriction::CantAttackAlone` |
| 40 | Dreamshackle Geist | `EffectDuration::UntilControllersNextUntap` |
| 41 | Fleeting Spirit | Multi-card `PaymentCost::Exile { what, count }` |

### 3. Waiting on an Authority Owned by Another Task (0 cards)

None. Every card in this 41-card cohort composes from existing types or small shared mechanisms owned by MTG-579.
(Wave 1 coordination note: `Sigarda's Imprisonment` creates a Blood token, which is a pure catalog `TokenDefinition` with zero new engine rules. If MTG-578 lands before MTG-579, reuse its `token.blood`; otherwise define `token.blood` using the exact VOW token Scryfall ID `a6f374bc-cd29-469f-808a-6a6c004ee8aa` so rebasing deduplicates cleanly. No VOW set ledger file exists in `.lf/wave/coverage/` yet.)

---

## Shared mechanisms

*Planned shapes; the built ones differ (concept review N5): `BecomesTargeted { subject, by, spell }`, `SourceQuality::Subtype(&'static str)` with `TargetingSource.subtypes: SubtypeSet`, reuse of `PaymentCost::ExileFromGraveyard { count }` (no `Exile { count }`), mechanism tests in `managym/cards/tests/cards/vow.rs` rather than `rules_tests`. Slice notes are authoritative.*

### 1. Disturb — Casting a Transforming DFC Transformed from Graveyard (CR 702.146, 712.8e, 712.11–712.12)
- **Single engine owner:** `managym/src/flow/cast_permission.rs` + `managym/src/flow/play.rs` (`PlayRoute::Disturb`), with face resolution in `managym/src/cards/content_pack.rs` (`spell_face`) and entry face selection in `managym/src/flow/proposed_event.rs` (`EntryFace::played_as`).
- **Representation:**
  - `StaticAbility::Disturb(ManaCost)` on the front face (`managym/state/src/card.rs`), mirroring `Flashback` and `Foretell`.
  - `PlayRoute::Disturb` (appended `play_route_code` = `10` in `cast_permission.rs`; `PLAY_ROUTE` column in `observation_layout.rs` widens `Category { size: 10 }` -> `size: 11`, which saved checkpoints tolerate via recorded `input_readings`).
  - `PrintedCharacteristics::spell_profiles()` includes `SpellProfile::BackFace` when `modal_back || self.disturb().is_some()`. `content_pack::spell_face` returns the back face for `SpellProfile::BackFace` whenever `object.modal_back || object.disturb().is_some()`.
  - `play_routes` emits `PlayRoute::Disturb` only in `ZoneType::Graveyard` when `own && card.disturb().is_some() && !card.modal_back` and the card has a `back_face`.
  - `permits_spell` restricts `PlayRoute::Disturb` to `cast.profile == SpellProfile::BackFace && !land` (and honors `casts_only_from_hand`), while non-Disturb routes (`Hand`, `FreeFromHand`, `LibraryTop`, `GraveyardType`, `Grant`, `ExileCounter`) permit `SpellProfile::BackFace` **only** when `object.modal_back` is true — preventing transforming DFC back faces from ever being cast from hand or via Muldrotha (CR 712.11).
  - `base_spell_cost` reads `card.disturb()` (from the front face, since `object` is still front-face-up before moving to the stack!) as an alternative cost (CR 118.9, 601.2f); cost increases/reductions and timing/targeting check the back face.
  - When put on the stack, `zones.rs` calls `show_back_face(object_id)` (`SpellProfile::BackFace`). Because `!faces.front.1.modal_back`, `Object::front_face_mana_cost_applies()` already returns `true`, so `object_mana_value` automatically reads the front face's mana value on the stack and battlefield (CR 712.8e).
  - `EntryFace::played_as(profile, modal_back)` produces `EntryFace::Transformed` when `profile == SpellProfile::BackFace && !modal_back` (and `EntryFace::ModalBack` when `modal_back`), so the resolving permanent enters transformed (`is_transformed() == true`, `DOUBLE_FACED_ORIENTATION == 2`).
  - The back face's printed "If [back face] would be put into a graveyard from anywhere, exile it instead" composes from existing `ReplacementEffect::GraveyardInstead { what: GraveyardMover::This, to: Redirect::Exile }`, which `proposed_event.rs::departure_replacements` already checks for stack-to-graveyard (countered / fizzled Aura) and battlefield-to-graveyard (dies / SBA 704.5m unattached Aura), while bounce-to-hand leaves the card in hand front-face-up.
- **Wire & observation shape:** Appends `play_route_code = 10` (`PLAY_ROUTE` `Category { size: 11 }`); no new columns, no new `SpellProfile`, no new `EntryFace` wire key; `DOUBLE_FACED_ORIENTATION` already observes back-face-up permanents. `ability_description.rs` renders `Disturb {cost}` and `decision_surface.rs` labels the route.
- **Peer precedent:** Phase `crates/engine/src/game/casting.rs` (`has_disturb_keyword` L2153, `has_effective_graveyard_cast_keyword` L2838, back-face selection L9458) and regression tests `crates/engine/src/game/casting_tests.rs` (`disturb_uses_disturb_cost_from_graveyard` L33710, `disturb_cast_uses_back_face_on_stack_and_battlefield` L33737).
- **Adopt / diverge:** Adopt Phase's rule boundary: graveyard-only alternative-cost route, back-face characteristics on stack/battlefield, front-face mana value, and graveyard-to-exile replacement. Diverge from Phase's `Keyword::Disturb(ManaCost)` + mutable `BackFaceData` swap on `GameObject`: managym keeps `Keywords` as a parameterless inline `Copy` bitset and catalog-keyed immutable `TransformingFaces`, so `StaticAbility::Disturb(ManaCost)` + `PlayRoute::Disturb` + `SpellProfile::BackFace` keeps `Game`/`Object` inline size unchanged and reuses the single casting authority from MTG-419.
- **Affected workload & cache ownership:** Priority offer scan in `play_routes` / `permits_spell` over graveyard cards; O(1) check per graveyard card (`card.disturb().is_some()`), zero new caches or per-turn state. Linked to [Stress shape 1](#stress-shapes).
- **Directed Rust test:** `rules_tests::disturb_casts_back_face_keeps_front_mana_value_and_exiles_on_graveyard` — scenario: cast a disturb DFC (`{1}{W}` front creature, disturb `{3}{W}` back Aura) from graveyard targeting a creature; assert (a) cannot cast back face from hand, (b) Drannith Magistrate blocks disturb, (c) back face on stack is an Enchantment Aura with mana value 2 (front face) and triggers cast-enchantment, (d) countering it on the stack exiles it front-face-up, (e) resolving it enters transformed attached, (f) killing the host triggers SBA 704.5m -> exiled instead of graveyard, (g) bouncing it returns it to hand front-face-up without exiling.

### 2. Enchant Player, Return-Attached `Effect::Move`, and Enchanted-Player Enters Tapped (CR 303.4, 702.5, 704.5m)
- **Single engine owner:** `managym/state/src/permanent.rs` (`AttachmentTarget`), `managym/src/flow/sba.rs` (`aura_attachment_illegal`), `managym/src/flow/proposed_event.rs` (`enter_attached_choice`, `enters_tapped`), and `managym/src/flow/resolution.rs` (`Effect::AttachSourceTo`, `Effect::Move`, `PlayerSelector::EnchantedPlayer`).
- **Representation:**
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)] pub enum AttachmentTarget { Permanent(ObjectId), Player(PlayerId) }` (or custom serializer keeping `ObjectId` format if needed — note: `Permanent.attached_to` is part of state hash, so check `identity.rs`/`hash.rs`). Replaces `Option<ObjectId>` on `Permanent.attached_to`, `ZoneEntry.attached_to`, `FrameCompletion::Spell.attach_to`, and `ObjectLki.attached_to` — one representation, making simultaneous permanent+player attachment unrepresentable.
  - `Effect::AttachSourceTo { what }` gains player support (or `PlayerSelector` target resolution when `what` is `ObjectSelector::Target(TargetSpec::Player | TargetSpec::Opponent)`); `sba::aura_attachment_illegal` checks `AttachmentTarget::Player(seat)` against `TargetSpec::Player` / `TargetSpec::Opponent` and `self.player_has_protection_from(seat, aura)` (`ProtectionFromEverything`, CR 702.16j).
  - `enter_attached_choice` (`Decision::AttachOnEntry`) collects legal player candidates when `enchant` targets a player (`TargetSpec::Player | TargetSpec::Opponent`), allowing uncast `Enchant player` Auras to enter legally (CR 303.4f).
  - `PlayerSelector::EnchantedPlayer` resolves the player attached to the source Aura (live or from `ObjectLki`), composing cleanly with `Effect::ForPlayer { player: EnchantedPlayer, effects: [Effect::LoseGame] }` for *Sinner's Judgment*.
  - `Effect::Move` gains `#[serde(skip_serializing_if = "Option::is_none")] pub attach_to: Option<PlayerSelector>` (or `Option<AttachDestination>` supporting permanent or player target clauses so future reanimate-Aura cards reuse it too; `None` omitted to preserve every existing card's learning tokens). When returning an Aura to the battlefield with `attach_to: Some(...)`, `resolve_move` binds `ZoneEntry.attached_to` to the resolved target; if that target cannot be legally enchanted (e.g., player has `ProtectionFromEverything`), CR 303.4g keeps the card in its prior zone.
  - `StaticAbility::EnchantedPlayerEntersTapped(CardPredicate)` in `card.rs` / `proposed_event.rs`: checked alongside `EntersTapped` and `OpponentsEnterTapped` (leaving existing variants unchanged so pinned pilots keep identical tokens).
- **Wire & observation shape:** Zero new v11 columns! `observation_encoder.rs::object_coordinates` already assigns player entity IDs (`obs.agent.id`, `obs.opponent.id`) to coordinates `0` and `1`, so projecting `AttachmentTarget::Player(p)` to `game.state.players[p].id.0 as i32` in `PermanentData.attached_to` flows straight into existing `permanent::ATTACHED_TO` (`ValueLayout::OBJECT_REFERENCE`) with zero column growth! `experience.rs`, `observation_json.rs`, `text_observation.py`, and `state_edit` map player entity IDs cleanly (and `heuristic/combat.rs` only compares `attached_to` against permanent IDs so player IDs never collide).
- **Peer precedent:** Phase `crates/engine/src/game/sba.rs` (`check_unattached_auras` L1682–1745 using `AttachTarget::{Object(ObjectId), Player(PlayerId)}` and routing unattached Auras through `move_to_graveyard_via_pipeline`).
- **Adopt / diverge:** Adopt Phase's unified `AttachmentTarget::{Permanent, Player}` enum and single SBA check routing through the replacement pipeline (essential so a disturbed Curse like *Sinner's Judgment* exiles if it ever detaches via protection from everything!). Diverge from Phase's bidirectional `attachments: Vec<ObjectId>` back-pointer cache on `GameObject`/`Player`: managym boards are compact and `sba.rs` already scans attached permanents only when `attached_to.is_some()`, avoiding clone/fork allocation overhead on every permanent and player.
- **Affected workload & cache ownership:** SBA check (`sba.rs`) and `proposed_event.rs` entry-tapped check; uses existing `functioning_statics` scan gated by `LayerBoard::static_kinds` (add a boolean bit if `EntersTapped` isn't already gated, or check existing `enters_tapped` gating).
- **Directed Rust test:** `rules_tests::enchant_player_curse_attaches_triggers_enters_tapped_and_respects_protection` — scenario: (1) cast *Sinner's Judgment* via disturb targeting opponent -> attaches to opponent (`AttachmentTarget::Player`), 3 upkeeps cause opponent to lose; (2) if opponent gains `ProtectionFromEverything`, SBA 704.5m puts *Sinner's Judgment* into exile via its disturb replacement; (3) *Radiant Grace* enchanted creature dies -> SBA puts *Radiant Grace* in graveyard -> trigger resolves and returns it transformed as *Radiant Restraints* attached to target opponent -> opponent's creatures enter tapped while controller's enter untapped.

### 3. Protection from a Subtype (CR 702.16a–f)
- **Single engine owner:** `managym/state/src/card.rs` (`SourceQuality::Subtype`) + `managym/src/flow/resolution.rs` (`TargetingSource`) + DEBT consumers (`damage.rs`, `combat_actions.rs`, `sba.rs`, `proposed_event.rs`).
- **Representation:**
  - Append `SourceQuality::Subtype(String)` to `SourceQuality` (`card.rs:1406`). Change `SourceQuality` from `Copy` to `Clone` (stored only inside `StaticAbility::Protection` / `HexproofFrom` and passed by `&SourceQuality`).
  - `SourceQuality::wire_name(&self) -> Cow<'_, str>` returns the lowercase subtype or subtype string; `from_wire_name` parses known `SourceQuality::ALL` entries first and falls back to matching `subtype::subtype_index` (canonical casing) for subtypes. `token_name()` returns the subtype string (matching `CardPredicate.subtype` tokens already in the catalog vocabulary).
  - Extend `TargetingSource` (`resolution.rs:103`) with `subtypes: CreatureTypes` (or a small subtype matcher over `PrintedCharacteristics` / `Characteristics`), checking `has_subtype` (including `Changeling` / `AllCreatureTypes`!) in `SourceQuality::matches`.
  - Wire `SourceQuality::matches` consistently across all 4 DEBT sites:
    1. **D**amage (`proposed_event.rs` / `damage.rs`): prevent damage from any Vampire source (creature, spell with Kindred—Vampire, departed Vampire LKI!).
    2. **E**nchant / **E**quip (`sba.rs`, `proposed_event.rs`, `resolution.rs`): a Vampire Aura/Equipment cannot attach and falls off via SBA.
    3. **B**locking (`combat_actions.rs:600`): Vampire creatures (and Changelings!) cannot block the protected creature.
    4. **T**argeting (`resolution.rs:121`): spells/abilities from Vampire sources cannot target the protected creature.
  - Ensure `Modification::GrantStatic(Box::new(StaticAbility::Protection(...)))` on `StaticScope::Attached` (*Katilda's Rising Dawn*) projects into `Characteristics.static_abilities` in layer 6 and reaches all 4 DEBT sites + `PermanentData.protection_from`.
- **Wire & observation shape:** `PermanentData.protection_from: Vec<String>` and `FactKind::EffectProgram` (`observation_encoder.rs:1216`) already project protection strings! Ensure `observation_encoder.rs` emits `TokenKind::String` (or registered `TokenKind::Variant`) matching `record_vocabulary.rs` / catalog tokens so `observability.rs` and `test_effect_vocabulary.py` admit it with zero new columns.
- **Peer precedent:** Phase `crates/engine/src/game/keywords.rs` (`protection_qualities` L77, `ProtectionTarget::CardType` matching both `core_types` and `subtypes` L1332–1334).
- **Adopt / diverge:** Adopt Phase's single borrowed protection-quality traversal shared by targeting, blocking, attachment, and damage. Diverge from Phase's string-typed `ProtectionTarget::CardType(String)` that blurs card types and subtypes: managym keeps typed `CardType(CardType)` and adds explicit `Subtype(String)` so `CardType` checks stay bitmask-fast and subtype checks handle `Changeling` / `AllCreatureTypes` via `Characteristics::has_subtype`.
- **Affected workload & cache ownership:** Hot path in `blocker_can_block_attacker` and `target_is_legal`; fast-path short-circuit when `static_abilities` has no `Protection` (common case: zero subtype checks), and `TargetingSource` only clones subtypes when needed (or borrows from `LayerBoard` / `PrintedCharacteristics`). Linked to [Stress shape 3](#stress-shapes).
- **Directed Rust test:** `rules_tests::protection_from_subtype_enforces_debt_including_changeling_and_aura_grant` — scenario: creature with printed or Aura-granted `Protection(Subtype("Vampire"))` faces a Vampire blocker, a Changeling blocker, a Vampire-sourced ping ability, and a Vampire-sourced damage event; assert all four DEBT interactions are prevented, while a non-Vampire Spirit/Human blocks, targets, and deals damage normally.

### 4. Generalized `TriggerCondition::BecomesTargeted` (CR 603.2, 115.7, 702.21)
- **Single engine owner:** `managym/state/src/ability.rs` (`TriggerCondition::BecomesTargeted`) and `managym/src/flow/triggers.rs` (matcher for `GameEvent::PermanentTargeted`).
- **Representation:**
  - Reshape `TriggerCondition::BecomesTargeted` from `{ subject: TriggerSubject }` to:
    ```rust
    BecomesTargeted {
        subject: TriggerSubject,
        #[serde(default = "Actor::opponent", skip_serializing_if = "Actor::is_opponent")]
        by: Actor,
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        spells_only: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        predicate: Option<CardPredicate>,
    }
    ```
  - Keeping `by = Opponent`, `spells_only = false`, `predicate = None` skipped on serialization guarantees **zero digest/token change** for every existing Ward card and pinned pilot!
  - In `triggers.rs:2761`, replace the hardcoded `*by_controller != source_controller` check with:
    1. `by.includes(source_controller, *by_controller)`
    2. If `spells_only || predicate.is_some()`: require `Target::StackSpell(spell_obj) = *by` (an ability on the stack is never a spell, CR 113.8), and if `predicate` is `Some(p)`, check `self.object_matches_predicate(spell_obj, p, Asker::Source(source_object))`.
    3. `self.subject_matches_permanent(subject, source_object, source_controller, *permanent)`.
  - Because `emit_permanents_targeted` already fires on spell cast (`play.rs:2227`), ability activation (`decision.rs:1758`), trigger placement (`triggers.rs:928`), retarget (`retarget.rs:369`), and spell copy (`retarget.rs:452`), all targeting paths automatically fire `BecomesTargeted` once per targeting object!
- **Wire & observation shape:** No new columns; `ability_description.rs` renders `"becomes the target of [a/an] [predicate] [spell/spell or ability] [by]"`; `observability.rs` witnesses the new fields.
- **Peer precedent:** Phase `crates/engine/src/game/trigger_matchers.rs` (`match_becomes_target` L3884–3947: distinguishes `Targeter::Spell` vs `Targeter::Ability` and filters the targeting stack entry by `valid_source` for "of a spell" / "of an Aura spell").
- **Adopt / diverge:** Adopt Phase's explicit spell-vs-ability distinction and stack-spell predicate filtering on `BecomesTargeted`. Diverge from Phase's fallback stack scan over `state.stack` + `resolving_stack_entry`: managym's `GameEvent::PermanentTargeted { by: Target, .. }` already carries the exact `Target::StackSpell(ObjectId)` or `Target::StackAbility(AbilityId)`, giving an O(1) direct check with no stack scan.
- **Affected workload & cache ownership:** Trigger matching on `EventKind::PermanentTargeted` (already indexed in `TriggerIndex` via `EventKinds::of(EventKind::PermanentTargeted)`). Linked to [Stress shape 4](#stress-shapes).
- **Directed Rust test:** `rules_tests::becomes_targeted_filters_controller_spells_and_aura_predicate_across_casts_copies_and_retargets` — scenario: *Stormchaser Drake* (spell you control) and *Brine Comber* / *Brinebound Gift* (any Aura spell) on board; verify (a) opponent spell does NOT trigger Drake, (b) own activated ability targeting Drake does NOT trigger Drake, (c) own instant/Aura triggers Drake once even if it targets Drake twice with one spell (CR 603.2c via `notified` set in `emit_permanents_targeted`), (d) Aura spell (including disturbed Aura!) triggers *Brine Comber* and *Brinebound Gift*, (e) retargeting an Aura spell onto *Brine Comber* triggers it.

### 5. Combat Attack Restrictions (`CantAttackAlone`) & `Condition::SourceAttackingAlone` (CR 508.1c–d, 506.5)
- **Single engine owner:** `managym/src/flow/combat_actions.rs` + `managym/src/flow/tick.rs` (sequential attacker declaration constraints) and `managym/src/flow/statics.rs` (`Condition::SourceAttackingAlone`).
- **Representation:**
  - Append `Restriction::CantAttackAlone` (`card.rs:474`) and wire into `permanent_details.rs` + `experience.rs` (`PermanentRestriction`) if restrictions are projected there.
  - Sequential attacker constraint check in `combat_actions.rs` (mirroring `block_requirements.rs`, called only when at least one eligible attacker has `Restriction::CantAttackAlone` — zero cost on ordinary boards!):
    - Let `declared` = count of attackers already committed to attack; `any_cant_alone_declared` = whether any already-declared attacker has `CantAttackAlone`; `remaining` = undecided eligible attackers (excluding interchangeable declined copies when `respect_declines` is true).
    - **Can `attacker` declare an attack?** Only if `!cant_attack_alone || declared >= 1 || !remaining.is_empty()` (there is already a co-attacker or at least one remaining eligible attacker that can join).
    - **Can `attacker` decline (`None`)?** Declining is illegal if:
      1. `attacker` has `AttacksEachCombat` AND can legally attack (note CR 508.1d: if `attacker` has BOTH `CantAttackAlone` and `AttacksEachCombat`, and `declared == 0 && remaining.is_empty()`, it cannot attack so `None` is forced!), OR
      2. `declared == 1 && any_cant_alone_declared && remaining.is_empty()` (this is the **last** remaining eligible companion for an already-declared `CantAttackAlone` attacker — so it MUST attack to complete a legal declaration!), OR
      3. `declared == 0 && remaining.len() == 1` where that sole remaining attacker has BOTH `CantAttackAlone` AND `AttacksEachCombat` (CR 508.1d: attacking with both satisfies 1 requirement with 0 violations, beating 0 requirements satisfied!).
    - Keep `declare_attacker` (`combat_actions.rs:193`) enforcing the exact same legality rule on direct Command replay!
    - For interchangeable-attacker decline pruning (`declined_interchangeable_attacker`): do not suppress attacking if declining is illegal or if a `CantAttackAlone` constraint couples remaining copies.
  - Append `Condition::SourceAttackingAlone` (`ability.rs:479`, `reads_source() == true`, `is_resolution_only() == false`): true iff `source` is a live battlefield permanent currently in `combat.attackers()` and the count of currently live (`still_in_combat`) attackers in `combat.attackers()` is `1` (CR 506.5: "attacking alone" reads live combat, so if a co-attacker is removed from combat before Declare Blockers, the survivor becomes attacking alone!).
  - Fix two source-less condition bugs in `combat_actions.rs`:
    - `combat_rule` (L71): use `self.condition_holds(condition, source.controller, None, Some(source.object), None)` so *Faithbound Judge*'s `SourceCountersAtLeast` works.
    - `cant_be_blocked_unconditionally` (L143): use `self.condition_holds(condition, controller, None, Some(self.live_permanent(id).object), None)` so *Gutter Skulker* and *Gutter Shortcut* (`GrantStatic(CantBeBlockedIf(SourceAttackingAlone))`) work.
- **Wire & observation shape:** No new columns. `Restriction::CantAttackAlone` enters `FactKind::CombatRestriction` / `PermanentRestriction` just like `Restriction::CantAttackOrBlock`; `ability_description.rs` renders `"can't attack alone"` and `"it's attacking alone"`.
- **Peer precedent:** Phase `crates/engine/src/game/combat.rs` (`attacking_alone` L8228, `cant_attack_alone_rejects_sole_attacker` L17013, `attacking_alone_authority` L19222).
- **Adopt / diverge:** Adopt Phase's CR 506.5 live-combat `attacking_alone` definition and CR 508.1c `CantAttackAlone` semantics. Diverge from Phase's whole-set post-hoc `validate_attackers(&[ObjectId])`: managym uses sequential one-attacker-at-a-time offers (`ActionSpaceKind::DeclareAttacker`) for compact RL/search branching under `skip_trivial`, so we enforce exact legal prefixes up front (like `block_requirements.rs`) in O(K) time with zero backtracking!
- **Affected workload & cache ownership:** `declare_attacker_action_space` (`tick.rs:530`) and `declare_attacker` (`combat_actions.rs:193`); fast-path O(1) skip when no `CantAttackAlone` restriction is present on the board (read via `LayerBoard`). Linked to [Stress shape 2](#stress-shapes).
- **Directed Rust test:** `rules_tests::cant_attack_alone_sequential_prefix_and_attacking_alone_evasion` — scenario: (1) lone *Militia Rallier* cannot attack (skipped / only `None`), (2) *Militia Rallier* + *Grizzly Bears*: if Rallier attacks first, Bears cannot decline; if Bears declines first, Rallier cannot attack; (3) two *Militia Rallier*s: if first attacks, second must attack; if first declines, second cannot attack; (4) *Militia Rallier* + goaded (`AttacksEachCombat`) *Militia Rallier* with a Bears -> both must attack; lone goaded *Militia Rallier* cannot attack (CR 508.1d); (5) *Gutter Skulker* attacking alone cannot be blocked, attacking with a partner can be blocked, and if the partner is removed before Declare Blockers, *Gutter Skulker* again cannot be blocked (CR 506.5).

### 6. One-Shot Untap-Step Duration (`EffectDuration::UntilControllersNextUntap`) (CR 611.2a, 502.3)
- **Single engine owner:** `managym/state/src/effect.rs` (`EffectDuration::UntilControllersNextUntap`), `managym/src/flow/zones.rs` (`untap_permanents`), and `managym/src/flow/effects.rs` (`expire_untap_step_effects`).
- **Representation:**
  - Append `EffectDuration::UntilControllersNextUntap` to `EffectDuration`.
  - During `active`'s untap step (`zones.rs` / `turn.rs`):
    1. `untap_permanents(active)` checks `self.doesnt_untap(permanent_id)` (which already reads `Modification::DoesntUntap`!). Because `doesnt_untap` skips calling `untap_permanent`, a tapped creature with BOTH `UntilControllersNextUntap` and a `Stun` counter does NOT attempt to untap and therefore keeps its `Stun` counter (CR 502.3 + CR 122.1d).
    2. Immediately after `untap_permanents(active)` finishes, call `self.expire_untap_step_effects(active)`: retain all records except `effect.duration == EffectDuration::UntilControllersNextUntap` whose `Affected::Object(obj)` is currently a battlefield permanent controlled by `active` (CR 611.2a: expires after its current controller's untap step, even if the creature was already untapped during that step!).
    3. If control changes before its previous controller's untap step, it waits until its *new* controller's next untap step ("its controller's next untap step"). If the permanent leaves the battlefield, zone-change cleanup already ends its records (CR 400.7).
- **Wire & observation shape:** Zero new columns; `EffectDuration::UntilControllersNextUntap` is carried by existing `ContinuousEffect` / shared-effect fact projection (`observability.rs`, `ability_description.rs` renders `" during its controller's next untap step"`).
- **Peer precedent:** Phase `crates/engine/src/game/exert.rs` L59 (`Duration::UntilNextStepOf { step: Phase::Untap, player: PlayerScope::Controller }` carrying `StaticMode::CantUntap`).
- **Adopt / diverge:** Adopt Phase's continuous-effect record expiring at the affected permanent's controller's next untap step rather than a boolean flag on `Permanent` (following managym's standing rule in AGENTS.md: "every duration-bound change is a continuous effect record, never a `Permanent` field"). Narrow the enum variant to `UntilControllersNextUntap` (1 byte in `EffectDuration`, `Copy`) rather than a parameterized `(Phase, PlayerScope)` struct until another step-scoped duration exists.
- **Affected workload & cache ownership:** Runs once per turn in `Untap` step; O(1) skip when `self.state.effects.is_empty()` or no `UntilControllersNextUntap` record exists.
- **Directed Rust test:** `rules_tests::doesnt_untap_next_untap_step_expires_and_preserves_stun_counter` — scenario: *Dreamshackle Geist* freezes (a) tapped opponent creature -> stays tapped on opponent's next untap, untaps on the one after; (b) already-untapped opponent creature -> effect expires after opponent's next untap so tapping it later lets it untap on the following turn; (c) tapped creature with a Stun counter -> stays tapped AND keeps its Stun counter through the first untap step, then removes the Stun counter on the second untap step; (d) controller's own creature -> freezes through controller's next untap step (not opponent's).

### 7. Multi-Card Exile Payment Cost (`PaymentCost::Exile { what, count }`) (CR 118.3, 602.2b)
- **Single engine owner:** `managym/state/src/ability.rs` (`PaymentCost::Exile`) and `managym/src/flow/payment.rs` (`CostComponent::Exile`).
- **Representation:**
  - Add `#[serde(default = "one", skip_serializing_if = "is_one")] pub count: usize` to `PaymentCost::Exile { what: ObjectSelector, count: usize }` (matching `SacrificeCost.count` in `card.rs:1192`), so single-card exile costs serialize identically with zero digest drift.
  - `CostComponent::Exile { what: ObjectSelector, count: usize }`:
    - `can_pay_component` checks `candidates.len() >= *count` (excluding objects already recorded in `receipt.paid_as(How::Exiled)` if reserved, or since each paid card moves to exile immediately, remaining candidates in `Zone(Graveyard)` naturally shrink by 1!).
    - Wait on rollback safety (CR 601.2h / `payment.rs`): check whether `pay_cost_object` for `CostComponent::Exile` exiles immediately or reserves in `receipt` like `Sacrifice` (`payment.rs:832`)! Prefer reserving in `receipt` (excluding `receipt.paid_as(How::Exiled)` from candidates) and moving all reserved exiled cards together on payment commit, OR if `Forage` (`payment.rs:1736`) already follows `payment.rs`'s commit model, mirror `CostComponent::Sacrifice` / `CostComponent::Forage` directly so all multi-object costs behave identically!
    - When `count` reaches 0, the component completes.
- **Wire & observation shape:** Zero new columns; `ability_description.rs` renders `"Exile N cards from your graveyard"` (or `"Exile a card ..."` when `count == 1`); `observability.rs` witnesses `count > 1`.
- **Peer precedent:** Phase `crates/engine/src/game/costs.rs` (`AbilityCost::Exile { count, zone, filter }` L2357, payability check `eligible.len() >= count` L4385).
- **Adopt / diverge:** Adopt Phase's `count`-parameterized exile cost and `eligible.len() >= count` upfront payability check. Keep managym's `ObjectSelector` instead of Phase's `(zone, filter)` pair so `PaymentCost::Exile` composes uniformly with `Zone(Graveyard)`, `ZoneMatching`, `Each`, etc., and uses managym's sequential single-card selection offers with interchangeable-card deduplication.
- **Affected workload & cache ownership:** Payment candidate scan in `payment.rs` when activating *Fleeting Spirit*'s first ability; O(|graveyard|) per pick, zero new caches. Linked to [Stress shape 5](#stress-shapes).
- **Directed Rust test:** `rules_tests::exile_cost_count_requires_n_distinct_cards_and_deduplicates` — scenario: *Fleeting Spirit* with 2 cards in graveyard cannot activate `{W}, Exile three cards from your graveyard`; with 3 cards in graveyard it activates, exiles all 3 distinct cards, and gains first strike until end of turn; with 4 cards (2 identical Plains + 2 distinct cards) interchangeable choices are deduplicated and exactly 3 cards end up in exile.

### 8. Named Counter Kinds (`CounterKind::Judgment`, `CounterKind::Omen`)
- **Single engine owner:** `managym/state/src/permanent.rs` (`CounterKind`).
- **Representation:** Append `Judgment` (`"judgment"`) and `Omen` (`"omen"`) to `CounterKind` and `CounterKind::ALL` (marker counters with no intrinsic rules, matching `Quest`, `Age`, `Ice`, `Page`). Update `text_observation.py` label table if it enumerates `CounterKind` names.
- **Wire & observation shape:** Sparse `FactKind::Counter` rows keyed by `CounterKind::name()`; zero new columns.
- **Directed Rust test:** Covered directly by *Faithbound Judge* and *Soulcipher Board* card tests in `managym/cards/tests/cards/vow.rs`.

---

## Stress shapes

- **Stress shape 1 (Disturb graveyard offers):** 16 disturb cards across 4–8 distinct names (*Lantern Bearer*, *Drogskol Infantry*, *Kindly Ancestor*, *Binding Geist*, *Brine Comber*) in controller's graveyard + 8 creatures on battlefield -> Priority in Main 1 -> grows graveyard `PlayRoute::Disturb` offers and Aura-target legality checks per disturb card.
- **Stress shape 2 (`CantAttackAlone` combat declaration):** 6 *Militia Rallier*s + 6 vanilla creatures + 2 creatures with `AttacksEachCombat` -> `StepKind::DeclareAttackers` -> grows sequential `DeclareAttacker` constraint checks over undecided attackers.
- **Stress shape 3 (Protection-from-subtype & Spirit/Enchantment scaling):** *Katilda, Dawnhart Martyr* + *Katilda's Rising Dawn* + 8 Spirit/Enchantment permanents + 8 Vampire/Changeling opposing creatures -> `StepKind::DeclareBlockers` & Priority targeting -> grows `LayerBoard` CDA/pump scans and pairwise DEBT subtype-protection checks.
- **Stress shape 4 (`BecomesTargeted` & Aura/token trigger fan-out):** 3 *Brine Comber* + 2 *Brinebound Gift* + 2 *Stormchaser Drake* + 2 *Hallowed Haunting* + 2 *Nurturing Presence* + *Ghastly Mimicry* copying *Brine Comber* -> casting an Aura targeting *Brine Comber* -> grows `PermanentTargeted` / `SpellCast` / ETB trigger occurrences and Spirit Cleric CDA layer updates.
- **Stress shape 5 (Multi-card graveyard exile cost):** *Fleeting Spirit* + 24 distinct cards in graveyard -> activating `{W}, Exile three cards from your graveyard` -> grows sequential `CostComponent::Exile` selection branching (3 sequential picks over distinct graveyard cards).

### Card performance check (2026-12-03)

**Route `optimize`.** Scope for `engine-measure` is the cold characteristics
rebuild on `comber-aura` at priority. The harness rebuilt one board at each
size. From 4 to 8 Hallowed Hauntings, each additional copy cost about 16,690
instructions. From 8 to 16, each cost about 21,139. The number of triggers
when Radiant Grace targeted the enchanted Comber grew by exactly one per copy
(7, 11, 19). Both curated benchmarks stayed within the 2% budget. Broader
shared-engine performance work belongs in an `engine-performance` Task.

**Curated games.** Compared the synced branch base `1a9edbc7e` with
`6d58fb661` on the same arm64 Mac, Rust 1.98.1. Both used
`cargo build --locked --release --example bench_steps --example bench_search`
with separate target directories and the default features. Counts are from
`/usr/bin/time -l` on each binary with its default arguments.

| Benchmark | Base instructions | Candidate instructions | Change | Matching behavior digest |
|---|---:|---:|---:|---|
| `bench_steps` | 35,768,380,139 | 35,976,130,550 | +0.58% | `14376018159429316568` |
| `bench_search` | 633,677,746,372 | 638,880,914,910 | +0.82% | Seeds 1–3 respectively: `10922039126271956452`, `8584956419611041454`, `2451713630975542384` |

Both step runs completed 117,146 steps in 512 uncapped games. Search produced
40 decisions per seed. Full BLAKE3 score digests, action counts, simulation
counts (8,640 / 7,360 / 6,784) and zero cap hits also matched.

**Constructed boards.** Recipes are in `4a7d49b6b`. All five completed every
harness layer at sizes 4, 8 and 16 (357 rows, combined behavior digest
`2f39bd5b79f64fa5793095ffc19a40a71edff66d2277f8409ab56c400ca0e177`).
The table compares individual operations at the planned decisions. A temporary
macOS harness probe read `proc_pid_rusage(RUSAGE_INFO_V4).ri_instructions`
immediately before and after each layer operation. Counts are medians of the
harness's three samples, including counter-read overhead. The ordinary and
probed `--layers actions,step,characteristics` runs produced the same digest
`beae37456e569f259a00ed98a68101d904b9751a2fe163b8399de767f15217dd`.

| Recipe and measured operation | Size 4 | Size 8 | Size 16 |
|---|---:|---:|---:|
| `disturb-offers` — priority offers with eight creatures and N graveyard cards | 69,280 | 121,715 | 226,751 |
| `rallier-attack` — declare an attacker among N Ralliers, N Ogres and two forced attackers | 67,246 | 96,060 | 154,521 |
| `katilda-protection` — activate Olivia and open target selection | 111,252 | 158,842 | 249,369 |
| `katilda-protection` — enumerate legal blocks | 15,547 | 21,145 | 32,384 |
| `comber-aura` — rebuild characteristics at priority | 80,584 | 147,344 | 316,459 |
| `comber-aura` — target Brine Comber with Radiant Grace | 383,191 | 546,429 | 903,303 |
| `comber-aura` — resolve a Spirit Cleric creation trigger | 538,751 | 745,135 | 1,229,797 |
| `fleeting-exile` — first exile pick | 70,190 | 91,905 | 123,779 |
| `fleeting-exile` — second exile pick | 76,764 | 94,221 | 130,339 |
| `fleeting-exile` — third exile pick and payment | 161,396 | 194,776 | 228,522 |

The exact boards from the plan also ran. Six Ralliers plus six Ogres took
80,934 instructions for the declaration. Two Hauntings took 53,031 for cold
characteristics and produced five cast/target triggers. At 24 distinct graveyard
cards, Fleeting Spirit offered 24, 23 and 22 choices on successive picks, which
took 162,023, 168,297 and 278,923 instructions.

### Engine measurement (2026-12-03)

The curated reference remains the card-perf comparison above. To recover wall
times, the default release binaries ran once more on the same Mac, first at
`1a9edbc7e` and then at `4d295bb62`, with separate build directories and
`--locked`. Both builds omitted the benchmark feature. All behavior fields
matched, including the per-decision action counts and full search digests.

| Benchmark | Base wall | Candidate wall | Base retired instructions | Candidate retired instructions |
|---|---:|---:|---:|---:|
| `bench_steps` | 3.11 s | 2.97 s | 35,768,238,439 | 35,969,094,724 (+0.56%) |
| `bench_search` | 44.28 s | 47.26 s | 633,650,390,678 | 638,683,213,234 (+0.79%) |

The single-run wall times varied more than the instruction counts. Neither
curated workload warrants a separate optimization on this branch.

On the normal `comber-aura --sizes 4,8,16` run, macOS `sample` collected 14
main-thread stacks at 1 ms intervals. Seven were in `evaluate_board` during
search playouts. Five were in the recipient loop in `Eval::push_instructions`
calling `matches_in_layer`, one in the grant condition, and one applying a
layer effect. These samples locate work during play. The priority checkpoint
is short enough to measure its cost directly.

A temporary probe bracketed the condition and recipient loop of each Hallowed
Haunting grant with `proc_pid_rusage(RUSAGE_INFO_V4)`. It counted candidate
permanents visited and instructions emitted by the layer evaluator. The CPU
instruction figures below are medians of three priority rebuilds after
subtracting one adjacent counter-read cost per region and copy (about 6,100
instructions per read). These are estimates for the two regions. The
whole-rebuild counts in the card-perf table were measured separately.

| Hauntings | Recipient visits | Grants to creatures | Condition instructions | Recipient-loop instructions |
|---:|---:|---:|---:|---:|
| 4 | 64 | 20 | 20,053 | 21,070 |
| 8 | 160 | 40 | 40,093 | 51,381 |
| 16 | 448 | 80 | 80,178 | 139,689 |

Each copy found the same five creatures and walked all `N + 12` permanents.
The seven-enchantment check stayed near 5,010 instructions per copy. The
recipient loop went from about 7,578 extra instructions per additional copy
over 4–8 to 11,039 over 8–16. That accounts for about 3,461 of the 4,449
increase in marginal whole-rebuild cost. The ordinary and probed
`--layers characteristics` runs matched on all 12 work rows and digest
`eae37b0f976a17ede365ed011dff8c6975b2910ddcbadbf2c732a43d2690fa32`.
The full three-size Comber run produced 93 rows and digest
`11f0b7e63b48ad389dbaca3eb7bae4645ba5bc9c6eb0623bbd9d5db8931d60a8`.

### Slice 8 — Creature recipients within one ability-layer pass — DONE `3b004280e`

The first qualifying grant records its instruction range for its effective
controller. The remaining grants still check their own conditions, then apply
their own keywords in dependency and timestamp order. Reuse ends before any
board mutation. The entry evaluator, dependency probes, and fresh debug board
continue to enumerate independently.

Compared `50595e8ec` (after the state-trigger sync) with the change in
`3b004280e` on the same arm64 Mac. The table gives median retired
instructions across three cold rebuilds at the Comber priority checkpoint,
with the same temporary `proc_pid_rusage` bracket in both harnesses.

| Hallowed Hauntings | Before | After | Reduction |
|---:|---:|---:|---:|
| 4 | 81,410 | 66,794 | 18.0% |
| 8 | 147,707 | 105,014 | 28.9% |
| 16 | 317,323 | 191,053 | 39.8% |

From 4 to 8 copies, the incremental cost per copy fell from 16,574 to
9,555 instructions. From 8 to 16 it fell from 21,202 to 10,755. Both arms
produced all 7/11/19 Aura triggers and identical work and witnesses on every
one of the 93 Comber rows. The full digest was
`0997aa807bd89d87580f38c525fe88cbf1c035fe1e5e3741dc0ab67a8a51e1a3`.
The 12 characteristics rows matched in both ordinary and probed runs with
digest `bd1facf449f9129c24136edc285e343d8b634b3cbc39477ead418a138f3c1825`.
The older profile above predates the sync and has different digests.

Default-argument, uninstrumented release runs under `/usr/bin/time -l`:

| Benchmark | Before instructions | After instructions | Before / after wall |
|---|---:|---:|---:|
| `bench_steps` | 36,043,770,614 | 36,042,966,959 | 3.19 / 3.26 s |
| `bench_search` | 644,770,041,987 | 644,383,982,575 | 106.97 / 75.53 s |

Step count (117,146), digest, and all three seeds' search digests, score
digests, action counts, simulations and cap hits matched. Retired instruction
counts differed by less than 0.1% on both curated workloads. The single wall
times reflect host load.

The sample also caught allocation in event processing. It gives no evidence
that this branch made that path worse. Any investigation there belongs with
`engine-performance`.

### Engine performance review — iterate on the Haunting threshold

Slice 8 removed the repeated creature-recipient scan. At 16 Hauntings the
cold rebuild fell from 317,323 to 191,053 retired instructions (39.8%).
The review reproduced the full 93-row Comber digest at sizes 4, 8 and 16.
All 7, 11 and 19 trigger choices survived. The focused debug test passed
again with opposing controllers, a seventh enchantment, intervening ability
loss and a fresh entrant. The passing verifier receipt at `fb479e377`
covers the reviewed engine tree.

The earlier whole-branch comparison preceded the state-trigger sync. The
review compared the synced main base `fc16e59d4` with `8c6d82826` (engine
tree at `3b004280e`) on the same arm64 Mac with Rust 1.98.1. Both arms used
locked default-feature release builds and default benchmark arguments.

| Benchmark | Main instructions | Branch instructions | Change | Main / branch wall |
|---|---:|---:|---:|---:|
| `bench_steps` | 35,821,691,131 | 36,075,442,513 | +0.71% | 7.60 / 8.80 s |
| `bench_search` | 638,533,096,929 | 644,926,743,380 | +1.00% | 78.74 / 146.18 s |

All non-timing fields matched, including the step digest across 117,146
steps, the three full search score digests, every action count, simulations
and cap hits. Neither curated workload crossed the card-perf instruction
budget. The candidate overlapped a release build, which limits the wall-time
comparison.

A fresh 1 ms CPU sample of `bench_states comber-aura --sizes 4,8,16,24`
found 28 of 127 main-thread samples in one search playout call path from
`instruction_range` through the grant condition. The earlier probe measured
about 5,010 retired instructions per copy checking the seven-enchantment
threshold. A separate cold-priority control on the candidate held the five
creature recipients and other permanents fixed and substituted Fervor for
each Haunting. Fervor grants haste unconditionally. The control compares
costs only. Behavior parity comes from the unchanged Comber recipe above.

| Copies | Hallowed Haunting instructions | Fervor instructions |
|---:|---:|---:|
| 4 | 67,082 | 46,674 |
| 8 | 105,845 | 64,924 |
| 16 | 194,467 | 110,484 |
| 24 | 293,826 | 169,884 |
| 32 | 404,982 | 248,486 |

These are medians of three cold rebuilds bracketed with `proc_pid_rusage`.
The gap is roughly 5,000 instructions per copy. Marginal cost still rises
in both arms. The full 4/8/16/24 run produced 124 rows and digest
`ac9d2c843e2515ea6eec524f2954657523ae8c9c0fb207c57cfe6baabb50c561`,
with 27 triggers at size 24. The size-32 run ended early, as encoding the resolution
checkpoint needed 33 stack rows with capacity 32. At 64 the first cast came
from seat 1 and the fixture missed its intended Aura target. Neither larger
size supplies a full-workload comparison.

### Slice 9 — Share type thresholds within one immutable ability-layer batch — DONE `101a0ec64`

Identical simple card-type thresholds now reuse the first result for the same
effective controller, type and count. Both true and false answers expire before
applying effects. Source-dependent predicates, distinct-name counts, entry
views, dependency probes and the fresh debug board keep their original reads.

Same checkout and release flags at pass start `a6759f3da` and candidate
`101a0ec64`. Median retired instructions across three cold characteristics
reads at the Comber priority checkpoint, bracketed with the same temporary
`proc_pid_rusage` probe in both arms:

| Hallowed Hauntings | Before | After | Reduction |
|---:|---:|---:|---:|
| 4 | 66,721 | 51,961 | 22.1% |
| 8 | 104,972 | 71,193 | 32.2% |
| 16 | 190,946 | 119,155 | 37.6% |
| 24 | 290,652 | 180,631 | 37.9% |

Every non-timing field matched across 124 ordinary Comber rows and 16
probed characteristics rows. The full digest remained
`ac9d2c843e2515ea6eec524f2954657523ae8c9c0fb207c57cfe6baabb50c561`;
trigger-order offers remained 7, 11, 19 and 27. The probed digest was
`344d9c0bb5b7b90748eb1d7e725955040d50d2a827c86b6f465cd9173b302d70`.
The full workload remains unverified at 32 and 64 for the fixture limits
recorded above. Shared dependency and event costs remain outside this pass.

Default-argument uninstrumented release benchmarks under `/usr/bin/time -l`:

| Workload | Before instructions | After instructions | Difference | Before / after seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,041,548,402 | 36,281,232,974 | +0.67% | 2.65 / 5.98 |
| `bench_search` | 644,340,373,251 | 652,941,174,919 | +1.33% | 49.30 / 124.74 |

These are pass-to-pass measurements. The candidate overlapped a release
build. Search score and action digests, all counts and cap hits, and the step
digest across 117,146 steps matched.

A second pair, in reverse order after verification with no build from this
pass running, reproduced all non-timing fields. Steps used 36,020,593,107
instructions before and 36,231,687,621 after (+0.59%, 3.77 / 3.01 s).
Search used 644,836,885,010 before and 652,420,439,021 after (+1.18%,
96.35 / 77.67 s). The previous review's synced-main search count was
638,533,096,929. The candidate is 2.17% above that earlier measurement.
Performance review should remeasure the 2% whole-branch budget against
synced main on the same runner.

### Engine performance review, pass 2 — iterate on curated search

Slice 9 achieved its intended speedup. Sharing the seven-enchantment check
reduced a cold Comber priority rebuild by 22.1% at 4 Hauntings and 37.9% at
24 versus pass start. Marginal cost still rose from 4,808 to 5,995 to 7,684
retired instructions per additional copy over the three size intervals. The
earlier unconditional Fervor control also showed rising marginal cost.
Sizes 32 and 64 still lack comparable full runs.

The review reproduced the 124-row Comber digest
`ac9d2c843e2515ea6eec524f2954657523ae8c9c0fb207c57cfe6baabb50c561`
and the observed 7/11/19/27 trigger-order choices. The directed debug test
passed again for opposing controllers, ability loss, a new creature and the
seventh enchantment leaving. The scoped verifier at `c6cd321c9` covers the
same engine tree.

Fresh comparison of the Task's synced main `fc16e59d4` against `e5740b7c1`
(engine at `101a0ec64`) on the same arm64 Mac, Rust 1.98.1. Both builds
used locked default-feature release examples. The harness and curated
decks were identical. Default runs were sequential under `/usr/bin/time -l`.

| Benchmark | Main instructions | Candidate instructions | Change | Main / candidate seconds |
|---|---:|---:|---:|---:|
| `bench_steps` | 35,815,080,665 | 36,258,484,539 | +1.24% | 4.91 / 3.67 |
| `bench_search` | 638,763,295,916 | 652,401,888,702 | +2.14% | 100.99 / 71.36 |

Every non-timing field matched. Steps completed all 512 games with digest
`14376018159429316568` over 117,146 steps. All three search score digests,
per-decision action counts and simulation totals matched, with zero cap hits.
Wall times varied with contention. Both earlier run orders showed a search
instruction increase across Slice 9 alone (+1.18% and +1.33%).

A separate 12-second CPU sample of candidate search found 315 leaf samples
in `evaluate_board` and call paths through `instruction_range` into condition
evaluation and recipient matching. This locates work in the changed evaluator.
The share of the increase due to threshold lookup or batch setup is unknown.
A debugger check for map insertion stopped at macOS authorization before it
produced a hit count.

### Slice 10 — Keep one threshold answer in an ability-layer batch — DONE `00c85442e`

At pass start `32e8788b3`, a temporary counter classified each completed
ability batch by the number of eligible type-threshold requests and counted
map hits. Default `bench_search` completed 2,366,049 batches with zero
requests, zero with one, and zero with more than one. It reproduced all three
unprobed search results. This rules out tree searches and allocation on
insertion as the cause of the curated regression. The probe does not separate
batch setup, teardown and code generation.

The evaluator now remembers the last (effective controller, card type, count)
answer inline. A different key reads the board again. A batch with one pending
node skips sharing. The debug reference, dependency probes and entry views
continue to enumerate afresh. The Haunting test places the opposing grant
between two of the acting player's grants to exercise eviction.

| Hauntings | Before threshold sharing | Pass start | Inline answer | Reduction vs. before sharing |
|---:|---:|---:|---:|---:|
| 4 | 66,721 | 51,975 | 52,912 | 20.7% |
| 8 | 104,972 | 71,230 | 72,164 | 31.3% |
| 16 | 190,946 | 119,128 | 120,345 | 37.0% |
| 24 | 290,652 | 180,640 | 182,084 | 37.4% |

Counts are median retired instructions across three cold characteristics
reads at priority. The first column of counts comes from Slice 9. The two measured arms
used the same temporary macOS `proc_pid_rusage` brackets.
The inline answer cost 0.8–1.8% more on these reads than the map. All 124
ordinary rows and 16 probed rows matched the Slice 9 work and digests.
Trigger ordering still offered 7, 11, 19 and 27 actions.

The default release examples used locked dependencies and no benchmark
feature. Pass start and candidate were built in this checkout. The synced-main
arm reused the review's build of `fc16e59d4` on the same Mac. Each binary
ran once under `/usr/bin/time -l`, sequentially, in candidate, pass-start,
main order. Builds overlapped portions of these runs, so the comparison uses
retired instructions.

| Workload | Synced main | Pass start | Candidate | vs. pass start | vs. main | Seconds (main / start / candidate) |
|---|---:|---:|---:|---:|---:|---:|
| `bench_search` | 639,225,273,527 | 652,635,258,879 | 644,865,600,799 | −1.19% | +0.88% | 136.98 / 82.95 / 125.20 |
| `bench_steps` | 35,804,118,437 | 36,252,364,763 | 36,086,752,185 | −0.46% | +0.79% | 7.19 / 3.19 / 11.27 |

Every non-timing field matched in all three arms. Search completed 40
decisions for each of three seeds with identical full score digests, action
counts and simulations, with zero cap hits. Steps completed 512 games and
117,146 steps with digest `14376018159429316568`. Both curated workloads
are within the 2% card-perf budget. Marginal cold rebuild cost per added
Haunting still rose from 4,813 to 6,023 to 7,717 instructions, consistent
with the earlier unconditional-grant control. The full Comber comparison
covers sizes 4–24. Dependency scans and event allocation remain outside
this card batch. No further performance implementation pass is planned.

The extended two-seat Haunting test passed in 0.024 s, both payment-cache
tests in 0.015 s and all four debug `bench_states` self-tests in 6.00 s.
Including builds, these checks took 102.13 s, 65.11 s and 76.87 s.
`cargo check -p managym-cards` passed in 0.09 s.

The scoped verifier passed at `c5025b2dd` with `--base 32e8788b3` in
362.205 s. It ran 3 conformance, 293 rules, 2,082 card, 38 vector and
218 Python tests. Two rules tests were skipped. The same-machine output,
temporary probes and comparison script are in `/tmp/mtg579-threshold10/`.

### Engine performance review, pass 3 — advance

Pass 2 asked whether the curated search cost could be recovered while
preserving the Comber gain. Search went from +2.14% against synced main in
that review to +0.88% in the three-arm comparison above. Steps finished at
+0.79%. The main and candidate Cargo fingerprints agree on compiler, release
profile, default features and flags. The harness and curated decks match.
All non-timing fields agree across main, pass start and candidate, including
the per-decision action counts and full search score digests. The percentages
use retired instructions because host contention varied between runs.

The earlier curated CPU profile found work in the layer evaluator. The
pass-start probe then counted zero eligible threshold requests in 2,366,049
ability batches. That rules out map lookup and insertion on this workload.
The inline change recovered the cost, though these runs cannot distinguish
batch setup, teardown and compiler effects.

The reviewed engine matches the scoped verifier at `c5025b2dd`. The directed
debug test passed again for interleaved controllers, ability loss, entry and
loss of the seventh enchantment. A fresh Comber run matched all 124 work and
observation rows, including 7/11/19/27 trigger-order choices. A separate CPU
timer sample of the same four boards found 3 leaf samples in `evaluate_board`
and 2 in `instruction_range`. Of 176 samples, 120 landed in `madvise` across
the whole benchmark. This sample cannot apportion the cold rebuild cost.

Cold priority rebuilds retain the 20.7–37.4% reduction against the evaluator
before threshold sharing. Marginal instructions per added Haunting still
rise across 4–8, 8–16 and 16–24 copies (4,813 / 6,023 / 7,717). The earlier
unconditional Fervor control showed almost the same growth (4,563 / 5,695 /
7,425). The shared evaluator already checks pairs of pending effects on main.
Pairwise dependency scans in `managym/src/flow/layers.rs` and the earlier
event-allocation samples remain `engine-performance` follow-ups. The
comparison supports ending this card-specific pass at sizes 4–24. Full runs
at 32 and 64 remain unverified for the fixture limits recorded above.

---

### Card performance after Slice 12 — clean

Compared candidate `6d0d8a498` with PR merge base `88a57c219` on the
same arm64 Mac with Rust 1.98.1. Both locked release builds used the workspace
default members, with matching features, profile and flags. The two curated
examples ran with default arguments and the benchmark feature disabled.

| Workload | Base retired instructions | Candidate retired instructions | Change | Matching behavior digest |
|---|---:|---:|---:|---|
| `bench_steps` | 35,816,098,568 | 36,211,270,320 | +1.10% | `14376018159429316568` |
| `bench_search` | 638,772,417,574 | 645,590,560,781 | +1.07% | Seeds 1–3: `10922039126271956452`, `8584956419611041454`, `2451713630975542384` |

Counts came from `/usr/bin/time -l` on each executable. Every non-timing field
matched, including the full BLAKE3 score digests and per-decision action
counts. Steps played 512 uncapped games in 117,146 steps. Search made 40
decisions per seed with 8,640 / 7,360 / 6,784 simulations and zero cap hits.

All five stress recipes completed every applicable layer at sizes 4, 8 and
16 (357 rows, digest `8f3ba753e366def2bf4ddb4a442913b2538a13b33b428777b0d308ea92d26f48`).
For the operations below, a temporary copy of the harness bracketed each
operation with macOS process retired-instruction reads. Values are medians
of three samples and include counter overhead. Its 117 selected work rows
and behavior digest matched the ordinary harness
(`2c081378c1e003f3053befdf392994de084dd539ed048351749bfc19c905c7b3`).

| Recipe and operation | 4 | 8 | 16 |
|---|---:|---:|---:|
| Disturb — enumerate priority offers | 69,179 | 121,859 | 226,373 |
| Rallier — declare an attacker | 67,287 | 96,240 | 160,465 |
| Katilda — activate Olivia and open targeting | 111,478 | 159,816 | 250,470 |
| Katilda — enumerate legal blocks | 15,523 | 21,183 | 32,451 |
| Comber — cold characteristics at priority | 52,515 | 71,752 | 119,678 |
| Comber — target with Radiant Grace | 353,682 | 472,149 | 701,148 |
| Comber — resolve Spirit Cleric creation | 465,354 | 566,868 | 783,936 |
| Fleeting Spirit — first exile pick | 69,944 | 91,717 | 123,910 |
| Fleeting Spirit — second exile pick | 76,448 | 94,159 | 130,045 |
| Fleeting Spirit — final pick and payment | 160,794 | 195,345 | 229,869 |

The two controls bound the observed curvature. With only the Rallier
declaration selected, sizes 4/8/16/24 took 67,507 / 96,162 / 155,066 /
220,249 instructions. Substituting Hill Giants for the Ralliers took 64,047 /
88,121 / 137,005 / 200,884. On the cold Comber board, substituting Fervor
for Hallowed Haunting took 46,163 / 64,758 / 109,935 at 4/8/16. Marginal
cost rose from 4,809 to 5,991 instructions per Haunting and from 4,649 to
5,647 per Fervor, consistent with the shared dependency checks identified
in the earlier review. Each Haunting added exactly one trigger-order choice.

The exact planned boards also completed, including six Ralliers, five
trigger-order choices with two Hauntings, and 24/23/22 successive exile
offers for Fleeting Spirit. Both curated costs stayed below 2%. The controls
and decision measurements show no new card-specific scaling issue over the
measured sizes.

## Implementation Slices (Build Order, Riskiest Primitive First)

### Slice 1 — Disturb + VOW test root + 9 disturb DFCs — DONE `fe001efad`
- Findings for later slices:
  - A face with a single permitting route leaves `CastSpell.route` unnamed (`None`); tests read the route from the offer label ("with disturb for {3}{W}") rather than the action.
  - `ContentPack::spell_definition(object, BackFace)` now returns the shown face for a spell already back-face-up on the stack (`is_transformed()`), and the back row only when `casts_back_face()` (modal or disturb). Muldrotha's graveyard-type kinds read the back face only for modal cards.
  - `EntryFace::played_as(profile, &Object)` reads `retained_base().modal_back`, so stack resolution (object already showing its back face) picks `Transformed` vs `ModalBack` correctly.
  - The disturb mechanism test lives in the card root (`cards/tests/cards/vow.rs`, catalog cards) instead of `rules_tests`.
  - No offer text needs `ability_description`/`record_vocabulary` edits: statics render from `text_box`, and tokens come from serde.
  - "Defending player" = attacking creature's controller's opponent in two-player (CR 506.2), so `TargetSpec::CreatureOpponentControls`.
  - Token name for `token.spirit_4_4_w_flying` is "Spirit Token" (`battlefield_permanents_named`).
  - VOW ledger lives at `.lf/wave/coverage/research/coverage-2026-12/sets/vow.jsonl` (no prior VOW ledger; see questions).

### Slice 2 — Enchant player, judgment/omen counters, source-aware combat_rule (3 cards) — DONE `0fea1a85b` + test fixes `661be49d0`
- Checks (at `661be49d0`): `cargo test -p managym-cards --test vow` 62/62; observability nextest 98/98; `cargo test -p managym-engine --lib state_edit` 23/23; `rules_tests cr_704 cr_613` 51/51; `source_taps` 33/33; `cargo check -p managym-engine -p managym-cards --tests` clean. Python pinned pilot deferred to the final slice (needs an extension rebuild).
- Findings for later slices: `settle` returns at game over; triggers and SBAs from a direct `move_card` need a priority pass (`pass_and_settle` in vow.rs) — `scenario_refresh_priority` runs neither; attack declaration is sequential per creature (use `walk_attack_declaration`); a back face's static is witnessed under the back face's row name.

### Slice 3 — Protection from subtype, BecomesTargeted { by, spell }, Katilda / Brine Comber / Stormchaser Drake — DONE `0ba480f8f` + `19e2c1778`
- Checks (verified at `19e2c1778`): `cargo test -p managym-cards --test vow` 69/69; observability nextest 98/98; `rules_tests protection ward becomes_targeted` 5/5; `managym-engine --lib protection combat subtype trigger` 62/62.
- Findings: `SourceQuality::Subtype(&'static str)` keeps the quality `Copy`; `TargetingSource` carries a `SubtypeSet` (changeling = every creature type) as the one matcher for damage, enchanting, blocking and targeting; `BecomesTargeted` is `{ by: Actor, spell: Option<CardPredicate> }` with defaults skipped so ward serializes unchanged.

### Slice 4 — `CantAttackAlone`, `SourceAttackingAlone`, `UntilControllersNextUntap` (Gutter Skulker, Militia Rallier, Dreamshackle Geist, Fleeting Spirit) — DONE `aeb4eb05b`
- Checks (at `aeb4eb05b`): `cargo test -p managym-cards --test vow` 76/76; observability nextest 98/98.
- Findings: no new exile cost — `PaymentCost::ExileFromGraveyard { count }` already covers Fleeting Spirit; a departed attacker stays in `attack_targets`, so combat reads filter with `still_in_combat`; Academy's `PermanentRestriction` badge set does not include `CantAttackAlone` (questions.md).

### Slice 5 — 14 White/Blue Spirits, Auras & Enchantments + `token.spirit_cleric`, `token.blood` — DONE `181de1ab3`
- Checks: `cargo test -p managym-cards --test vow` 89/89; `--test catalog scryfall::` 10/10; `cargo check -p managym-cards` clean.
- Findings: a multi-target clause acts through `ObjectSelector::Targets` (`Target` acts on the first only); front-face Auras and disturb back faces share `aura()` in vow.rs; `token.blood` defined here (no MTG-578 copy on main), VOW token id `a6f374bc…`.

### Slice 6 — 8 remaining cards + Scryfall/printing rows — DONE `0fe7041d1`..HEAD (cards `vow.rs`, tests, fixture 56 faces, boosters/reprints 41 rows, ledger 41/41)
- Checks: `cargo test -p managym-cards --test vow` 176/176; `--test conformance_tests` 3/3; `--test catalog scryfall::` 11/11; `managym-engine --lib state_edit` 23/23; `cargo fmt --check` clean.
- Findings: Brinebound Gift's Oracle exile line says "this Aura" (text override); `refresh_card_fixture.py` now credits a face only with keywords on keyword lines (Katilda's Rising Dawn's granted lifelink); the sync merged unformatted engine code (formatting commit).
- Handoff checks done (see record below).

### Slice 7 — Concept-review fixes — DONE (`107a227c7`, `EntersTapped` fold in the next commit)
F1 player Auras lead the enchanted player's support row with an "enchanting <player>" mark (view.ts/BoardCard; docs in Rust, types.ts, 5 schemas); F3 heuristic reads observed subtypes via `SubtypeSet`; F4 cut the unreachable 508.1d branch; F2 folded into `StaticAbility::EntersTapped { under: EntersUnder, predicate }` with pinned pilot unchanged (only `OpponentsEnterTapped` retired). Finding: none changes later passes.

### Slice 11 — Ship-review fixes — DONE (`00e4abb94`, `e476885f6`)
`AttachOnEntry` candidates are `Target`s, so an enchant-player Aura entering unattached offers legal players (CR 303.4f; test `radiant_restraints_returned_without_an_attachment_chooses_a_player`). `PermanentRestriction::CantAttackAlone` badge. Narrow cards show an arrow toward the enchanted player's plate (Playwright `card-badges.spec.ts`). Card review at `15dd1d9a2` (`scratch/concept-review.html`) confirmed ship-review items 1, 3 and 4.

### Slice 12 — Protection token leaf owns its kind (F1) — done `0e09690c6`: `SourceQuality::token_leaf() -> QualityLeaf::{Variant, Text}`, `From<&QualityLeaf> for TokenKind`; encoder match removed. `cargo check -p managym-cards` and `-p managym --features python`, observability root + vow katilda (102 passed, 1.2s), dev-extension `tests/model/test_pinned_pilot.py` (1 passed, 2.4s). All planned passes built; deliver next (ship-review direction item 9).

## Review targets

All met: card review at `f29913207` confirmed Slice 12 (protection token kind owned beside its leaf; fact values and pinned pilot unchanged) with no new findings. Next: deliver (ship-review direction item 9, no second ship-review stop).

## Deferred findings

- **N1 measured:** curated runs matched on behavior at <1% added instructions; no measured case for changing subtype protection.
- **N3 File Task — filed as MTG-686:** grouped decisions API + Academy presentation for whole attack drafts with must-attack and can't-attack-alone (ship-review direction item 8).
- **N6 Drop, reversible choice marked for review:** `EntersUnder::{AnyPlayer, Opponent, EnchantedPlayer}` duplicates two `Actor` values. Kept local because only Radiant Restraints needs an enchanted-player relation; `Actor::EnchantedPlayer` would make every `Actor` read resolve against a source. Fold with the first Curse whose trigger names the enchanted player.
- **N7 Drop (pre-existing, no card):** CR 303.4g "stays where it is" is checked at entry only for a stated player; an illegal stated permanent attachment enters and falls off by SBA. No catalog effect states such an attachment.
- **N8 Drop (no card):** `can_enchant_player` models only protection from everything for players; player protection from a quality has no catalog card.
- Engine performance follow-ups (layers.rs pairwise checks, event allocations) and lf "has no turn" failures: Dropped at ship review.

---

## Author Synergies & Cross-Card Interaction Checks

1. **UW Disturb + Enchantment/Spirit Engine:** *Cruel Witness* / *Fear of Death* / *Soulcipher Board* stock the graveyard with disturb Spirits -> casting back-face Auras via Disturb triggers *Dawnhart Geist* (+2 life), *Hallowed Haunting* (Spirit Cleric token), *Whispering Wizard* (1/1 flying Spirit), *Steelclad Spirit* (attacks despite defender), *Brine Comber* / *Brinebound Gift* (targeted by Aura spell -> 1/1 flying Spirit), and *Stormchaser Drake* (targeted by own spell -> draw).
2. **Lifegain Chain:** *Traveling Minister* / *Dawnhart Geist* / *Kindly Ancestor* lifelink -> *Heron of Hope* (+1 life replacement) -> *Voice of the Blessed* (+1/+1 counters -> flying/vigilance at 4 -> indestructible at 10).
3. **Copy + Disturb + Spirit Synergy:** *Mirrorhall Mimic* enters as a copy of *Brine Comber* (already a Spirit, or copies a non-Spirit creature as a Spirit in addition) -> dies as *Mirrorhall Mimic* -> disturbs into *Ghastly Mimicry* -> upkeep token copies boost *Katilda* and *Hallowed Haunting*'s Spirit Cleric tokens.
4. **Curse & Transform Lifecycle:** *Faithbound Judge* -> *Sinner's Judgment* (Disturb into Enchant player Curse) and *Radiant Grace* -> *Radiant Restraints* (Aura death trigger returning transformed attached to target opponent).
5. **Solo-Attack / Tempo Synergy:** *Dreamshackle Geist* freezes a blocker, *Militia Rallier* attacks alongside *Estwald Shieldbasher* and untaps a creature, while *Gutter Skulker* / *Gutter Shortcut* rewards attacking alone.

## Handoff Verification Record

*(Populated by `card-implement` and updated by fix/compress passes.)*

Tested at `a6b3d6655` (cards) + fixture refresh commit; dev extension built by verify_plan at 04:26 from that tree.
- `scripts/verify_plan.py run --base 5af97a4a4`: EXIT 0 (~18 min): conformance 3/3, engine 291/291, card roots incl. observability + vow 2076/2076, engine lib 38/38, Python 218 passed. First run caught `definitions::resolution_only_conditions_appear_only_in_effect_if` on Faithbound Judge's `CombatRule` condition; the guard now reads `CombatRule` conditions as source statics (the engine evaluates them with the source), commit `a6b3d6655`.
- `refresh_academy_fixtures.py`: 5 fixtures refreshed, every offer label rechecked (24 s).
- `test_text_observation -k "label or every_observed_field"` 14/14 (1 s); `test_input_scales` + `test_pinned_pilot` + `test_game_state_edits` 45/45 (105 s); `test_effect_vocabulary` + `test_admission` + `test_named_observation_layout` 32/32 (53 s).

Slice 7 tested at the `EntersTapped` fold commit (dev extension built by verify_plan):
- `scripts/verify_plan.py run --base 26e0455b9`: every check passed (~24 min: conformance 3/3, engine 291/291, card roots 2076/2076, engine lib 57/57 + 38/38, Python 259 passed); the receipt was refused only because `scratch/questions.md` was edited mid-run.
- `tests/model/test_pinned_pilot.py` 1/1 (3 s); vow/fin/h_l/tla/a_c directed 197/197; observability 119/119; token_renames tests 4/4; heuristic 42/42 + Katilda test; schema tests 4/4; `view.test.ts` 330/330; `svelte-check` 0 errors.
- Not run: browser look at the enchanting mark (deferred to review); Academy fixtures need no refresh (offers unchanged).

Slice 8 passed `uv run --no-sync python scripts/verify_plan.py run --base
50595e8ec42f942c82d44db3e44a7ff62e97571d` at `fb479e377` in 581.402 s.
The verifier ran 4 benchmark self-tests, 3 conformance tests, 293 rules
tests, 2,082 card tests (including the two-seat Haunting threshold and
intervening ability loss), 38 vector tests, and 218 Python tests. Two
rules tests were skipped. The two directed payment-cache tests also passed
in 0.069 s (83.98 s including build). The next Graph step is engine
performance review.

Slice 9 passed `uv run --no-sync python scripts/verify_plan.py run --base
a6759f3da844cd0bf550836f6368ea89a8fb9b94` at `c6cd321c9` in 312.518 s.
It passed 3 conformance, 293 rules, 2,082 card, 38 vector and 218 Python
tests. Two rules tests were skipped. The extended Haunting threshold and
timestamp test passed directly in 0.04 s, both payment-cache tests in 0.013 s
and all four debug `bench_states` self-tests in 3.40 s (excluding builds).
`cargo check -p managym-cards` passed in 10.78 s.

### Final compress handoff

Tested source commit `8a2487871`. All 13 disturb front faces use the VOW
creature constructor. The attachment enum exposes its two host kinds
directly to the observation and continuation projections. Combat checks for
a required partner on the last declaration. The heuristic tests the source
for the specific subtype named by protection.

- `cargo check -p managym-cards` passed.
- One two-job debug nextest build ran the VOW and conformance test roots,
  the catalog's `scryfall::` tests, engine `state_edit` tests, and the
  directed attachment-reference and Vampire-protection tests. All 217
  selected tests passed.
- Rebuilt and atomically installed the CPython 3.13 dev extension. Its
  catalog digest matched the frozen VOW conformance receipt
  (`8f9bbddca98c7ca449781c3539e9db2b7f7f8167f9f124a66bb4d4fe5a4c9acd`).
- Against that extension, 14 selected text-observation tests passed
  (`label or every_observed_field`), and all 44 input-scale and
  game-state-edit tests passed.

### Publication check

Katilda took damage from a departed Taurean Mauler because protection read
the saved list of subtypes but lost the saved all-creature-types marker.
The damage witness now passes with the marker, and a departed Gray Ogre
still deals damage. All 11 proposed-event tests passed.
The VOW and semantic conformance suites passed all 198 tests on the
corrected engine.

The board view passed 330 tests and Svelte reported zero errors or warnings.
Against the dev extension from the compress handoff, 25 tests passed for
authored-match authority, replay parity, pinned-pilot and public API contracts.

### Slice 11 handoff

Tested at `e476885f6`. `scripts/verify_plan.py run --base 164cf70e7` ran every check green in 835 s (conformance 3/3, rules 293/293 with 2 skipped, cards 2083/2083, engine lib 57/57 and 38/38, Python 279 passed, dev extension installed 11:55); the receipt was refused only because `scratch/plan.md` was edited during the run. Handoff checks after it: `catalog scryfall::` 11/11, `managym-engine --lib state_edit` 23/23, `test_text_observation -k "label or every_observed_field"` 14/14 (0.4 s), `test_input_scales` + `test_pinned_pilot` 15/15 (100 s). Directed: vow `radiant_`/`sinners_`/`militia_` 7/7; protocol schema tests 4/4; `test_experience_protocol.py` 15/15; board vitest 614/614; `svelte-check` 0 errors; Playwright `card-badges.spec.ts -g "Curse enchanting"` passed. Academy fixtures not refreshed: no recorded offer changed.

### Post-review compress handoff

Tested source commit `bd2442319`. Aura entry reads the entering face's enchant
restriction once and keeps player and battlefield offers in their recorded
order. Protection facts and the record vocabulary use the same token kind and
name. Academy uses one enchanting label for the card, tooltip and accessible
name.

- `cargo check -p managym-cards` passed. One two-job debug nextest build
  passed 146 tests: 3 conformance, 11 catalog Scryfall, 98 observability,
  23 engine state edits, 1 departed-changeling protection, 9 VOW Radiant
  Grace, Katilda and Sinner's Judgment cases, and 1 FRA permanent-attachment
  case.
- The CPython 3.13 dev extension was rebuilt and atomically installed.
  Text observation passed 14 label and field tests. Input scales, the pinned
  pilot and game state edits passed all 45 tests.
- Academy's focused Playwright case passed at 1280×800. It checks the
  narrow Curse arrow is visible and fits the card, the enchanted player
  is accessible, and Militia Rallier shows its restriction.

### Publication sync with the training and exploit batch

Synced with GitHub main `7b6a7834c`. The merged card catalog shares one
next-untap duration for Chill of the Grave and Dreamshackle Geist. All 341
selected VOW, observability and Scryfall tests passed. Academy passed 342
board view and badge tests, and Svelte reported zero errors or warnings.
The rebuilt CPython 3.13 extension passed the public API snapshot check.

All five Academy opening fixtures regenerated with their recorded offer
labels. The new semantic receipt covers 14 replay cases and 2,810 Commands.
Each case kept its command count and outcome. The authored authority kept
all 174 Commands from main's training and exploit receipt. Academy live,
headless and replay parity matched at 175 checkpoints with 1,050 viewer
projection checks. All 23 choice navigation and Experience protocol tests
passed. The curated performance figures above were measured before this sync.
