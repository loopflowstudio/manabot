# MTG-581 Plan — VOW 5 (51 cleave, Cemetery, planeswalker, and rare cards)

Cohort: 51 Innistrad: Crimson Vow cards (49 first-printed in `managym/cards/src/vow.rs`; 2 reprints whose definitions belong to their first-printing files: `Thalia, Guardian of Thraben` in `managym/cards/src/dka.rs` and `Splendid Reclamation` in `managym/cards/src/emn.rs`, with VOW entries in `managym/cards/src/reprints.tsv`, `managym/cards/src/boosters.tsv`, and `managym/tests/fixtures/scryfall_cards.json`). VOW has no separate `.jsonl` set ledger; printing tables and catalog tests are the set record.

## Batch classification (51 / 51 buildable)

1. **Composes from today's native types + catalog data only (18 cards — Slice 7):**
   - `Thalia, Guardian of Thraben` (`dka.rs`), `Splendid Reclamation` (`emn.rs`), `Wedding Announcement // Wedding Festivity` (`CounterKind::Invitation`), `Biolume Egg // Biolume Serpent`, `Consuming Tide`, `Witness the Future`, `Demonic Bargain`, `Dreadfeast Demon`, `Edgar's Awakening`, `Sorin the Mirthless` (`Subtype::Sorin`, `token.vampire_2_3_b_flying_lifelink`), `Change of Fortune`, `Honeymoon Hearse`, `Manaform Hellkite` (`token.dragon_illusion_x_r_flying_haste`), `Reckless Impulse` (built in Slice 1), `Stensia Uprising` (`token.human_1_1_r`), `Glorious Sunrise`, `Ancient Lumberknot`, `Wandering Mind`.
2. **Waiting on a shared primitive built in this Task (33 cards — Slices 1–6):**
   - **Slice 1 (11):** `Fierce Retribution`, `Lantern Flare`, `Alchemist's Retrieval`, `Lunar Rejection`, `Wash Away`, `Winged Portent`, `Dread Fugue`, `Parasitic Grasp`, `Path of Peril`, `Dig Up`, `Hullbreaker Horror`.
   - **Slice 2 (6):** `Cemetery Protector`, `Cemetery Illuminator`, `Cemetery Desecrator`, `Cemetery Gatekeeper`, `Cemetery Prowler`, `Jacob Hauken, Inspector // Hauken's Insight`.
   - **Slice 3 (1):** `Curse of Hospitality`.
   - **Slice 4 (2):** `Eruth, Tormented Prophet`, `Kaya, Geist Hunter`.
   - **Slice 5 (4):** `Alchemist's Gambit`, `Inspired Idea`, `By Invitation Only`, `Cultivator Colossus`.
   - **Slice 6 (9):** `Toxrill, the Corrosive`, `Grolnok, the Omnivore`, `Dollhouse of Horrors`, `Bride's Gown`, `Groom's Finery`, `Chandra, Dressed to Kill`, `Foreboding Statue // Forsaken Thresher`, `Investigator's Journal`, `Creepy Puppeteer`.
3. **Waiting on an authority another Task owns (0 cards):**
   - Verified against active `coverage` Tasks: `MTG-685` (cross-zone `TargetSpec` reshape) does not block `Hullbreaker Horror` or `Wash Away` (both target single-zone stack spells; adding optional `controller: Actor` to existing `TargetSpec::SpellMatching` and `CardPredicate::not_cast_from_owners_hand` adds zero new `TargetSpec` variants). `MTG-675` (CR 601/602 payment ordering), `MTG-676` (bargain), `MTG-579` (disturb), and `MTG-582` (VOW 6 commons/lands) own disjoint surfaces.

---

## Shared mechanisms

### M1. Cleave alternative cost and spell-text profile (`CR 702.148`, `CR 601.2b–f`, `CR 118.9a`, `CR 202.3e`, `CR 707.10`)
- **Single engine owner:** `PrintedCharacteristics::cleave: Option<CleaveDefinition>` and `SpellProfile::Cleaved` in `managym/state/src/card.rs`; cast offer, affordability, X announcement, target binding, and stack resolution in `managym/src/flow/play.rs` and `managym/src/flow/zones.rs`.
- **Shape:** `CleaveDefinition { cost: ManaCost, effects: Vec<Effect>, targeting: Vec<TargetRequirement> }` on `PrintedCharacteristics`. `SpellProfile` gains `Cleaved` (`spell_profile_code => 4`). When `Action::CastSpell` selects `SpellProfile::Cleaved`, `casting_mana_cost` uses `cleave.cost` (so `{X}` in `Lantern Flare`'s `{X}{R}{W}` prompts `AnnounceX` before targets and payment per CR 601.2b, while uncleaved `Lantern Flare` skips `AnnounceX`), targeting and resolution use `cleave.targeting` / `cleave.effects`, mana value on the stack still reads the printed front `mana_cost` (CR 202.3e — cleaved `Lantern Flare` with X=5 still has MV 2), copying the spell copies `SpellOnStack.profile == SpellProfile::Cleaved` (CR 707.10), and `SpellProfile::Cleaved` is never offered alongside another alternative-cost route (`cast.free`, `Flashback`, `Hauken's Insight`, `Airbend` — CR 118.9a).
- **Wire & observation shapes:** `Action::CastSpell` already carries `profile: SpellProfile` (serialized under `"adventure"`). Widen `action::SPELL_PROFILE` and `relation::SPELL_PROFILE` in `managym/src/agent/observation_layout.rs` from `Category { size: 4 }` to `Category { size: 5 }` (append-only category value `4 = Cleaved`, no column reorder; add fallback schema in `managym/src/python/observation_batch/archive.rs` so earlier v11 archives stay readable). Register `SpellProfile::Cleaved` in `record_vocabulary.rs`, `decision_surface.rs` (`"Cast <name> (Cleave)"`), and `manabot/semantic/text_observation.py`. Freeze v9/v10 inputs untouched.
- **Peer precedent:** Phase `crates/engine/src/game/casting.rs` (`StructurallySelectableAlternateSpellPayload::Cleave` L9386–9480, `apply_cleave_text_change` / `revert_cleave_text_change` L18672–18810, hand-only offer gate L21551–21560).
- **Adopt / diverge:** Adopt Phase's pre-preparation alternate payload so targets, X, and cost all derive from one authoritative profile before payment. Diverge from Phase in two ways: (1) do **not** mutate hand objects in place or rely on rollback (`revert_cleave_text_change`) — `managym`'s immutable catalog + `SpellProfile::Cleaved` keeps `Game` compact, clone-safe, and rollback-free; (2) do **not** copy Phase's `obj.zone == Zone::Hand` gate (`casting.rs:9469, 21560`), because CR 702.148a allows paying Cleave from any permitted non-alternative-cost zone (Reckless Impulse exile, Grolnok croak exile, Cemetery Illuminator library top).
- **Workload, cache & stress shape:** Affects `Priority` legal-action enumeration (`cast_spell_actions`) and search branching whenever Cleave cards are castable; no new persistent cache (reuses existing mana-payment solver). Linked stress shape: [`vow-cleave-hand`](#stress-shapes).
- **Directed Rust test:** `cards::vow::lantern_flare_cleave_announces_x_preserves_mv_and_works_from_exile` — cast `Lantern Flare` from `Reckless Impulse` exile using `SpellProfile::Cleaved` with X=4 against a 4/4 creature while controlling 0 creatures (assert 4 damage, 4 life gained, MV on stack = 2 for `Path of Peril` / MV checks, and `Wash Away` uncleaved can counter it because it was cast from exile), and verify `Hauken's Insight` free cast cannot combine with `SpellProfile::Cleaved` (CR 118.9a).

### M2. Spell-target controller & cast-origin filters (`CR 115.1`, `CR 601.2`, `CR 707.10`)
- **Single engine owner:** `TargetSpec::SpellMatching { predicate: CardPredicate, controller: Actor }` (default `Actor::AnyPlayer`, skipped in serde when `AnyPlayer`) in `managym/state/src/ability.rs`, `CardPredicate::not_cast_from_owners_hand: bool` in `managym/state/src/predicate.rs`, evaluated in `managym/src/flow/resolution.rs` (`legal_targets_for_spec`) and `managym/src/flow/layers.rs` (`spell_matches_predicate`).
- **Shape:** No new `TargetSpec` enum variant (stays aligned with `MTG-685`). `not_cast_from_owners_hand` returns `true` for a stack spell iff `!object.is_card()` (spell copies were never cast from hand) or `spell.cast_from != ZoneType::Hand` or `spell.controller != object.owner`? Careful per CR 400.7 & Wash Away ruling: check `!object.is_card() || spell.cast_from != ZoneType::Hand || spell.cast_from_owner != object.owner` (i.e., track `cast_from_owner: Option<PlayerId>` or verify `zones.zone_of` owner at cast time; since only `Hand` cards owned by their zone owner exist in `ZoneType::Hand` in 1v1 Magic — a card in a hand is always in its owner's hand per CR 400.3 — `!object.is_card() || spell.cast_from != ZoneType::Hand` is exact!).
- **Wire & observation shapes:** Optional serde-skipped fields only; no observation layout change; new `Field` tokens admitted in `observability.rs` and `record_vocabulary.rs`.
- **Peer precedent:** Phase `crates/engine/src/game/casting.rs` (`cast_from` origin tracking on stack objects).
- **Adopt / diverge:** Adopt explicit stack-origin predicate over `SpellOnStack.cast_from` + `is_card()`. Avoid creating single-use `TargetSpec::SpellOpponentControls` or `TargetSpec::SpellNotFromHand` variants.
- **Workload:** O(stack size) during target enumeration (typically 1–3 spells).
- **Directed Rust test:** `cards::vow::wash_away_targets_exile_cast_and_spell_copy_not_hand_cast` — verify uncleaved `Wash Away` cannot target an opponent's hand-cast spell, can target a spell cast from exile (`Reckless Impulse`) or a spell copy on the stack, and cleaved `Wash Away` counters the hand-cast spell; plus `hullbreaker_horror_bounces_only_opponent_spell` verifying `Hullbreaker Horror` mode 1 cannot target your own spell.

### M3. Cross-face linked exile, shared card-type queries, face-down exile privacy, `PlaysLand`, & per-source play limits (`CR 607.1b`, `CR 607.2a`, `CR 712.18`, `CR 406.3`, `CR 305.1`)
- **Single engine owner:**
  - Linked-exile identity: `AbilitySet::Printed(CardDefId)` in `managym/state/src/ability.rs` and `Game::printed_ability_set` in `managym/src/flow/resolution.rs` keyed on the card's canonical front-face `CardDefId` so DFC transforms (`Jacob Hauken -> Hauken's Insight`) preserve `ExileLink` ownership while still isolating `AbilitySet::Acquired(GrantKey)` grants.
  - Shared card-type queries: `SourceRelation::SharesCardTypeWithExiledWithSource` (`predicate.rs`), `PredicateSource::exiled_card_types: CardTypeMask` (O(1) bitmask built once per query in `with_predicate_source` at `statics.rs:1594`), and `EffectValue::SharedCardTypesWithExiledWithSource` (`ability.rs`) with `Asker::Linked` + cast-spell `CardTypes` threaded into `price_spell_cost` (`play.rs:850-879`).
  - Face-down exile privacy: `GameState::face_down_exile: Vec<FaceDownExile>` (`{ object: ObjectId, viewers: PlayerMask }`) in `managym/src/flow/game.rs`, written on `ZoneEntry::face_down == true` to `ZoneType::Exile` (`zones.rs`), pruned on exile departure (`game.rs`), and read by `Game::is_face_down_in_exile` / `can_view_face_down_exile` / `hides_face_down_exile` (`cast_permission.rs`) independently of `PlayGrant`.
  - `PlaysLand`: `GameEvent::LandPlayed { object_id, player }` emitted in `Game::play_land` (`play.rs:917`), matched by `TriggerCondition::PlaysLand { who: Actor, predicate: CardPredicate }` (`ability.rs`, `triggers.rs`), composed via existing `TriggerCondition::AnyOf` with `TriggerCondition::Casts`.
  - Per-source turn-limited static play permissions: generalize `StaticAbility::CastFromLibraryTop` (`once_per_turn: bool`) and add `StaticAbility::PlayExiledWithSource { once_per_turn: bool, own_turn_only: bool, free: bool, play_lands: bool }` tracked by `CastPermissions::spent_play_sources: Vec<(ObjectId, usize)>` (reset each turn, keyed by exact permanent `ObjectId` so blinking or a second copy grants a fresh use).
  - Departure exclusion & mandatory dynamic counter removal: `excluded_objects(Some(Except::This))` (`resolution.rs:4101`) includes `self.source_objects(frame)` (excluding `Cemetery Desecrator`'s own graveyard arrival on dies); `Effect::RemoveCounters` upgraded to `{ from, count: EffectValue, optional: bool, chosen }` (stops offering `Decline` while `remaining > 0 && permanent_has_counters` when `!optional`).
- **Wire & observation shapes:** Viewer privacy preserved everywhere (`observation.rs`, `search.rs`, `policy_history.rs`, `continuation.rs` all consult `can_view_face_down_exile` — opponent sees face-down exiled card as hidden, controller sees its printed face even before Jacob Hauken transforms and even after Jacob Hauken leaves the battlefield). No v11 column reorder; new `Effect::RemoveCounters` / `StaticAbility` / `TriggerCondition` / `SourceRelation` tokens admitted in `observability.rs` and `record_vocabulary.rs`.
- **Peer precedent:** Phase `crates/engine/src/game/visibility.rs` (`face_down_exile_visible_to_viewer` & `look_link_lets_view` L4749–4787, regression `generic_face_down_exile_card_identity_hidden_from_everyone` L13308).
- **Adopt / diverge:** Adopt Phase's decoupling of face-down exile visibility from play permissions so view-only face-down exile (`Jacob Hauken` front face) never leaks to opponents. Diverge from Phase's `ExileLinkKind::HideawayLookable` variant overload: keep `face_down_exile` as a tiny inline `Vec` on `GameState` (empty in ordinary games -> zero overhead) separate from `exile_links` so both linked and unlinked face-down exile share one privacy authority.
- **Workload, cache & stress shape:** `Cemetery Prowler` queries `exiled_card_types` during `price_spell_cost` for every castable spell in hand; compute the `CardTypeMask` once per `Cemetery Prowler` permanent per `price_spell_cost` (or bitmask over `exile_links`), avoiding O(exiled × types) allocations. Linked stress shape: [`vow-cemetery-prowler-cost`](#stress-shapes).
- **Directed Rust test:** (1) `cards::vow::jacob_hauken_face_down_exile_stays_private_and_playable_after_transform` — activate `Jacob Hauken` to exile a spell face down, assert opponent's `Observation` hides the card while controller's `Observation` sees it, transform into `Hauken's Insight`, assert the previously exiled card is playable once on controller's turn for `{0}` (and not a second time that turn, nor on opponent's turn), and remains controller-visible even if `Hauken's Insight` is destroyed; (2) `cards::vow::cemetery_prowler_reduces_once_per_shared_type_and_protector_triggers_on_land_play_not_put` — verify two exiled Creatures reduce a Creature spell by `{1}` (not `{2}`), an Artifact Creature by `{2}` if Artifact+Creature exiled, and `Cemetery Protector` triggers on `PlayLand` (not `Cultivator Colossus` land-put).

### M4. Aura Enchant Player / Curses (`CR 303.4`, `CR 704.5m`) & Any-Color Mana Spending (`CR 106.4`)
- **Single engine owner:** `AttachmentTarget::{Permanent(ObjectId), Player(PlayerId)}` in `managym/state/src/permanent.rs`, replacing `Option<ObjectId>` on `Permanent::attached_to`, `ObjectLki::attached_to`, `ZoneEntry::attached_to`, `FrameCompletion::Spell::attach_to`, and `Decision::AttachOnEntry { candidates: Vec<AttachmentTarget> }`; legality in `managym/src/flow/sba.rs` (`aura_attachment_illegal`), attachment in `managym/src/flow/resolution.rs` (`attach_source_to`), layer scope `StaticScope::AttackingEnchantedPlayer` in `managym/src/flow/layers.rs` / `statics.rs`, `PlayerSelector::EnchantedPlayer` in `managym/state/src/ability.rs`, and combat-damage recipient matching `EnchantedPlayer` in `managym/src/flow/triggers.rs`. Separately, add `any_color_mana: bool` to `Effect::GrantPlay` / `PlayGrant` backed by `ManaCost::pay_with_any_color` (`managym/state/src/mana.rs` — relaxes colored pips `{W}{U}{B}{R}{G}` to generic while keeping `{C}` strictly colorless per CR 106.4, unlike existing `pay_with_any_mana`).
- **Wire & observation shapes:** Keep existing `PermanentView.attached_to: Option<i32>` and `permanent::ATTACHED_TO` unchanged for permanent attachments. Append `ATTACHED_TO_ME` and `ATTACHED_TO_OPPONENT` (`ValueLayout::FLAG`, mirroring `COMBAT_DAMAGE_TO_ME` / `COMBAT_DAMAGE_TO_OPPONENT`) to the end of `permanent::COLUMNS` in `observation_layout.rs` (plus `earlier_archive_layout` fallback in `archive.rs` and test in `tests/env/test_observation_batch_archive.py`). Expose `attached_to_player: Option<usize>` in `PermanentView`, `observation_json.rs`, `experience.py`, `experience_projection.py`, `academy/ui/src/lib/types.ts`, `protocol/*.schema.json`, and `manabot/semantic/text_observation.py`.
- **Peer precedent:** Phase `crates/engine/src/game/sba.rs` (`check_unattached_auras` L1736–1744 matching `AttachTarget::Object | AttachTarget::Player`) and `crates/engine/src/game/effects/attach.rs`.
- **Adopt / diverge:** Adopt Phase's algebraic `AttachmentTarget` enum so Auras have one attachment slot rather than parallel `attached_to_permanent` + `attached_to_player` fields. Diverge on representation of player attachment in observations: `managym` uses fixed two-seat viewer-relative flags (`ATTACHED_TO_ME` / `ATTACHED_TO_OPPONENT`) consistent with existing combat-damage flags, keeping entity-reference lookup O(1) without inserting players into the object table.
- **Workload:** O(1) attachment check in SBA and Layer 6 (`StaticScope::AttackingEnchantedPlayer` only runs when such a static exists in `StaticKinds`).
- **Directed Rust test:** `cards::vow::curse_of_hospitality_enchants_player_grants_trample_and_any_color_not_colorless` — attach `Curse of Hospitality` to opponent (and test entering uncast via CR 303.4f `AttachOnEntry`), assert attacking creatures gain trample only when attacking enchanted player (not a planeswalker they control), combat damage exiles opponent's top card playable by attacker's controller with any-color mana (e.g. spending `{R}` for `{U}`), verify `{C}` pips still require colorless mana, and verify SBA 704.5m sends Curse to graveyard if enchanted player gains protection from everything.

### M5. Draw Replacement (`CR 614.1`, `CR 614.11`, `CR 121.2`, `CR 121.4`) & Temporary Token-Doubling Replacements (`CR 614.1a`, `CR 616`)
- **Single engine owner:** `ProposedEvent::Draw { player: PlayerId }` in `managym/src/flow/proposed_event.rs` called per individual card draw from `Game::draw` (`managym/src/flow/zones.rs`), with `ReplacementEffect::ReplaceDraw { who: Actor, effects: Vec<Effect> }` in `managym/state/src/card.rs`; and `Modification::MultiplyTokens(i32)` in `managym/state/src/effect.rs` scanned alongside static `ReplacementEffect::MultiplyTokens` in `proposed_event.rs` (`collect_token_replacements`).
- **Shape:**
  - `Game::draw(player, n)` runs `n` sequential single-card `ProposedEvent::Draw { player }` steps (CR 121.2). If a `ReplaceDraw` applies, the draw is replaced (no `CardDrawn` event, no empty-library loss per CR 121.4) and its `effects` execute in a replacement continuation; CR 614.5 applied-set and CR 616 multi-replacement ordering are inherited automatically from `proposed_event.rs`.
  - `Modification::MultiplyTokens(i32)` on `Affected::Player(controller)` with `EffectDuration::EndOfTurn` is collected inside `collect_token_replacements` alongside battlefield/emblem `ReplacementEffect::MultiplyTokens`, so multiple activations of `Kaya -2` or `Kaya -2` + static doublers stack multiplicatively (2× -> 4×) via CR 614.5 apply-once.
- **Wire & observation shapes:** `Modification::MultiplyTokens` projects automatically through existing `shared_effects` / `effect_details` rows; no v11 column changes. Add `observability.rs` witnesses for `ReplacementEffect::ReplaceDraw` and `Modification::MultiplyTokens`.
- **Peer precedent:** Phase `crates/engine/src/game/replacement.rs` (`ProposedEvent::Draw` L987, `draw_matcher` / `draw_applier` L5164–5230; `ProposedEvent::CreateToken` L1284–1620).
- **Adopt / diverge:** Adopt Phase's per-card `ProposedEvent::Draw` routing so multi-draw spells (`Draw 3`) apply `Eruth` three times and zeroing the draw prevents empty-library loss. Diverge from Phase's heavy `active_draw_sequence` / `QuantityModification` machinery: `managym`'s `Game::draw` loops one card at a time over `ProposedEvent::Draw` and `Modification::MultiplyTokens(i32)` is a compact inline variant matching `Modification::ExileIfWouldDie` / `PreventCombatDamage`.
- **Workload, cache & stress shape:** Fast-path guard in `Game::draw`: when `StaticKinds` has zero `ReplaceDraw` replacements, skip `ProposedEvent` allocation entirely (zero cost on ordinary draws!). Linked stress shape: [`vow-kaya-token-doubling`](#stress-shapes).
- **Directed Rust test:** (1) `cards::vow::eruth_replaces_multi_draw_and_prevents_empty_library_loss` — with `Eruth` on board and 1 card in library, cast `Divination` (draw 2): assert 1 card exiled on draw 1, 0 on draw 2, playable this turn, no `CardDrawn` trigger fires, and player does NOT lose to empty library (CR 121.4); (2) `cards::vow::kaya_minus_two_doubles_tokens_and_stacks_multiplicatively` — activate `Kaya -2` twice (via flicker or copy) then `Kaya -6` with 3 graveyard cards: assert 12 (3 × 2 × 2) Spirit tokens created.

### M6. Scoped Extra Turns (`CR 500.7`), "Damage Can't Be Prevented" (`CR 615.12`), Max Hand Size Delta (`CR 402.2`), & Number Choice (`CR 608.2d`)
- **Single engine owner:**
  - `ExtraTurn { player: PlayerId, damage_cant_be_prevented: bool, lose_at_end_step: bool }` in `TurnState::extra_turns: Vec<ExtraTurn>` (`managym/src/flow/turn.rs`), produced by `Effect::TakeExtraTurn { damage_cant_be_prevented: bool, lose_at_end_step: bool }` (`ability.rs`, serde-default false so existing `TakeExtraTurn` callers stay clean). When `advance_turn` pops that `ExtraTurn`, it installs `Modification::DamageCantBePrevented` (`EndOfTurn`) and/or a one-shot `DelayedEvent::EndStep { your_turn: true }` -> `Effect::LoseGame` scoped to THAT exact turn.
  - `Modification::DamageCantBePrevented` (`effect.rs`) checked in `Game::damage_is_prevented` (`damage.rs`) and prevention replacement collection (`proposed_event.rs`, CR 615.12: prevents all prevention effects while allowing non-prevention damage replacements).
  - `Modification::ModifyMaxHandSize(i32)` (`effect.rs`) summed from 7 (clamped >= 0) in `StepKind::Cleanup` (`tick.rs:513-527`), respecting timestamp order against `NoMaximumHandSize` (CR 402.2 / 613.11).
  - `Effect::ChooseNumber { min: i32, max: i32, effects: Vec<Effect> }` + `EffectValue::ChosenNumber` (`ability.rs`) offered via existing `ActionSpaceKind::Modal` / `Action::ChooseMode` (mode `i` = `min + i`), and `Effect::EachPlayerChooses { min: EffectValue, max: Option<EffectValue>, .. }` (`ability.rs`, `resolution.rs`).
  - `SelectCards` -> `RepeatWhile` propagation (`decision.rs:1693`): propagate `child.moved` when `SelectCards` completes inside `RepeatWhile` (or pass a `propagate_moved` flag / propagate `moved` when non-empty on child completion so `Cultivator Colossus`'s `RepeatWhile { effects: [SelectCards { ... Move ... Draw }], condition: Condition::Moved }` loops until player declines or has no lands in hand, all within one trigger resolution).
- **Wire & observation shapes:** `ChooseNumber` reuses `ActionSpaceKind::Modal` and `Action::ChooseMode` (zero new action types; human labels `"Choose 0"` .. `"Choose 13"` in `decision_surface.rs`). `Modification::DamageCantBePrevented` and `Modification::ModifyMaxHandSize` project through existing `shared_effects`. No v11 column changes.
- **Peer precedent:** Phase `crates/engine/src/game/turns.rs` (`ExtraTurn { player, anchor, id }` L1678–1712; `retire_granted_turn_triggers` L1701) and `crates/engine/src/game/effects/choose.rs` (`record_player_chosen_number` L288–292).
- **Adopt / diverge:** Adopt Phase's per-turn scoping of extra-turn riders so LIFO stacked extra turns never cross-fire their end-step loss triggers. Diverge by carrying the turn-start flags directly on the popped `ExtraTurn` struct instead of minting global `ExtraTurnId`s and scanning delayed triggers on every turn retirement — simpler, zero extra ID counter in `GameState`, and automatically retires if the turn is never reached.
- **Workload:** Zero cost when `extra_turns` is empty; `ChooseNumber(0, 13)` adds a 14-option `Modal` step only while `By Invitation Only` resolves.
- **Directed Rust test:** (1) `cards::vow::alchemists_gambit_lifo_extra_turn_prevents_fog_and_loses_on_own_end_step` — cast cleaved `Alchemist's Gambit` then uncleaved `Alchemist's Gambit` on the same turn: assert the uncleaved extra turn happens first (LIFO), `Fog` does NOT prevent combat damage during it, and the player loses at that turn's end step (while a cleaved-only cast skips the loss); (2) `cards::vow::inspired_idea_reduces_max_hand_size_across_turns_and_stacks` — cast uncleaved `Inspired Idea` twice: assert cleanup discards down to 1 card (`7 - 3 - 3`); (3) `cards::vow::cultivator_colossus_loops_land_and_draw_in_single_resolution` — put 2 lands + 1 nonland in hand, verify ETB drops both lands tapped and draws 2 before landfall triggers resolve.

### M7. Unifying counter predicates, exile-counter play permissions, paid-exile copy, & small orthogonal primitives (`CR 122.1`, `CR 603.10a`, `CR 605.1a`, `CR 707.2`)
- **Single engine owner:**
  - `CardPredicate::with_counter: Option<CounterKind>` (`predicate.rs`, `layers.rs:3824`) replaces hardcoded `with_counter: bool` (`+1/+1` only) across 11 existing callers and works on battlefield, LKI (`ObjectLki::counters`), and exile (`GameState::object_counters`).
  - `StaticAbility::PlayExiledWithCounter { counter: CounterKind, owner: Actor, own_turn_only: bool, any_mana: bool }` (`card.rs`, `statics.rs`, `play.rs`) replaces single-purpose `StaticAbility::PlayUnownedExiledWithCounter(CounterKind)` (Tinybones in `fdn.rs` + `Grolnok` in `vow.rs`), retiring the old variant in `token_renames.rs`.
  - `ObjectSelector::Paid(How::Exiled)` / `CreateTokenCopy` (`resolution.rs:2804, 3937`): follow `self.state.zones.successor(object)` when the paid object moved to Exile during activation cost payment (`Dollhouse of Horrors`), keeping `copiable_values_or_lki` reading the exact exiled card.
  - `Effect::GrantPlay::predicate: Option<CardPredicate>` (`ability.rs`, `cast_permission.rs`, `play.rs`) for `Chandra, Dressed to Kill` (`"You may cast red spells from among them this turn"`).
  - `Condition::AttachedPermanent { attachment: CardPredicate, host: Scope, host_predicate: CardPredicate }` (`ability.rs`, `statics.rs`) for `Bride's Gown` / `Groom's Finery` (`"as long as an Equipment named X is attached to a creature you control"`).
  - `is_mana_suffix_effect` (`card.rs:774`): admit untargeted `Effect::PutCounters { on: ObjectSelector::This, .. }` so `Foreboding Statue`'s `{T}: Add any color. Put an omen counter on this creature.` is a proper CR 605.1a mana ability.
  - `EffectValue::Max(Vec<EffectValue>)` (`ability.rs`, `resolution.rs`) parallel to `EffectValue::Min` for `Investigator's Journal`.
  - `TriggerCondition::Attacks` (`triggers.rs:1703`): when `AttackSize::Exact(2)` fires on `TriggerSubject::This`, remember the co-attacker (`id != source`) in `PendingTrigger.remembered` so `Creepy Puppeteer` modifies the exact declared co-attacker even if another creature enters attacking later (CR 508.4).
- **Wire & observation shapes:** `token_renames.rs` maps `StaticAbility::PlayUnownedExiledWithCounter` -> `StaticAbility::PlayExiledWithCounter` (zero pinned-pilot drift). `CardPredicate::with_counter` keeps its `Field` name. No v11 column changes.
- **Peer precedent:** Forge `CardFactory` / XMage `ExilePlayFromEffect` (parameterized owner/turn/mana-spending permissions rather than card-specific static abilities).
- **Adopt / diverge:** Adopt parameterized `PlayExiledWithCounter` and `CardPredicate::with_counter: Option<CounterKind>` to eliminate split vocabulary; avoid stringly typed Forge parameters.
- **Workload, cache & stress shapes:** Linked stress shapes: [`vow-toxrill-slime-layers`](#stress-shapes), [`vow-grolnok-croak-exile`](#stress-shapes), [`vow-dollhouse-constructs`](#stress-shapes).
- **Directed Rust test:** (1) `cards::vow::toxrill_slime_counters_shrink_and_trigger_slugs_via_lki` — verify slime counters shrink opponent creatures via layer 7c, killing 1/1s at end step and creating Slugs via LKI counter check; (2) `cards::vow::grolnok_casts_owned_croak_exile_on_opponents_turn_without_any_mana` — mill a Flash permanent + land with Grolnok, play the land on your turn and cast the Flash permanent on opponent's turn with normal mana colors (and verify a second Grolnok still sees older croak-countered cards); (3) `cards::vow::dollhouse_copies_cost_exiled_creature_as_construct_scaling_with_constructs` — exile a creature card from graveyard as Dollhouse's cost, verify 0/0 Artifact Construct token copies its abilities, gets +N/+N for N Constructs you control, and has haste only until EOT.

---

## Stress shapes

- **`vow-cleave-hand`**: `Fierce Retribution`, `Lantern Flare`, `Alchemist's Retrieval`, `Wash Away`, `Path of Peril` (4 / 8 / 16 Cleave cards in hand + 8 creatures on board + dual mana sources) at `Priority` action enumeration; grows with Cleave cards × distinct targets & X affordability checks (links to **M1**).
- **`vow-cemetery-prowler-cost`**: `Cemetery Prowler` + `Cemetery Protector` + `Cemetery Gatekeeper` + `Cemetery Illuminator` with 4 / 8 / 16 exiled cards spanning all card types + multi-type spells in hand, at `Priority` spell-cost pricing and casting a spell; grows with `ExileLink` entries × spells in hand (links to **M3**).
- **`vow-toxrill-slime-layers`**: `Toxrill, the Corrosive` vs 4 / 8 / 16 opponent creatures carrying distinct slime counter counts, at `StepKind::End` trigger resolution + layer recomputation + simultaneous SBA deaths + Slug triggers; grows with opponent creatures and layer-7c per-affected-permanent counter reads (links to **M7**).
- **`vow-grolnok-croak-exile`**: `Grolnok, the Omnivore` with 4 / 8 / 16 owned permanent cards in exile bearing croak counters, at `Priority` legal-action enumeration (`play_from_exile` scanning exile and `object_counters`); grows with croak-countered exiled cards (links to **M7**).
- **`vow-kaya-token-doubling`**: `Kaya, Geist Hunter` (`-2` active) resolving `-6` with 4 / 8 / 16 cards across both graveyards, at `-6` resolution (`ProposedEvent::CreateTokens` + temporary replacement doubling); grows with exiled graveyard cards and created Spirit tokens (links to **M5**).
- **`vow-dollhouse-constructs`**: `Dollhouse of Horrors` with 4 / 8 / 16 Dollhouse-created Construct tokens (each carrying copied `"+1/+1 for each Construct you control"`) and 4 / 8 / 16 creature cards in graveyard, at `Priority` layer evaluation and activation legality; grows quadratically in layer 7c if each Construct rescans all permanents (links to **M7**).

---

## Build slices (riskiest primitive first)

### Slice 1 — Cleave (M1) & Spell Target Filters (M2) — DONE `8a5728ea7`
- 11 cards + `Reckless Impulse` (pulled forward from Slice 7 for the exile-cast test), with their VOW printing rows and Scryfall fixtures. Cleave is `AdditionalCost::Cleave` + `InsetSpell::Cleave` + `SpellProfile::Cleaved` (not a `CleaveDefinition` field); the origin filter is a `SpellMatching` field, not a `CardPredicate` field; no archive fallback needed (see `scratch/questions.md`).
- Later slices: the CR 118.9a refusal lives in `permits_spell` (FreeFromHand; grants naming a cost) and `cast_choices` (free resolution offers). Slice 2's Hauken's Insight free play must be a grant with a `{0}` cost or `free` route so it inherits the refusal; Cemetery Illuminator's library-top route already allows cleave.

### Slice 2 — Linked Exile, Face-Down Privacy, `PlaysLand`, & Cemetery Cycle (M3) — DONE `b9a48390d`
- 6 cards with printing rows and fixtures. Face-down record is `CastPermissions::face_down` (not `GameState`), per-source routes are `PlayRoute::{LibraryTopOnce, ExiledWithSource}` on the existing `spent_types` ledger (see `scratch/questions.md`). Later slices: a triggered or reflexive "choose one" with targets is `Effect::TriggerModes` (a resolution `Effect::Modal` cannot bind targets); `Property { of: Moved }` reads non-battlefield arrivals from `frame.moved`.

### Slice 3 — Aura Enchant Player / Curses & Any-Color Mana Spending (M4) — DONE `3f7a3e99c`
- Curse of Hospitality. Enchant-player Auras already existed on main; added `StaticScope::AttackingEnchantedPlayer`, `DamageRecipientFilter::EnchantedPlayer`, `PlayerSelector::TriggeringController`, `spending: Option<ManaSpending>` on grants, appended `attached_to_me`/`attached_to_opponent` permanent columns with archive fallback (see `scratch/questions.md`).

### Slice 4 — Draw Replacement & Temporary Token-Doubling (M5) — DONE `d380bdf0a`
- Eruth and Kaya. `ReplacementEffect::DrawInstead { who, effects }`: `Game::draw` stops before a replaced draw and returns the replacement's frame plus the draws still owed; resolution enters child frames (replacement, then the remaining draws, then later players'), the draw step and `draw_cards` run the frame. `Modification::MultiplyTokens(i32)` is a player record applied as a creation is proposed (`pending_event`), not a replacement choice (see `scratch/questions.md`). No `ProposedEvent::Draw`, no fast-path flag: `functioning_replacements` already skips sourceless boards.
- Later slices: continuation draw frames do not add to the parent frame's `cards_drawn`; a "for each card drawn this way" card meeting Eruth would need that carried.

### Slice 5 — Scoped Extra Turns, Damage Can't Be Prevented, Max Hand Size Delta, Number Choice, & Repeat Loop (M6) — DONE `5f48bcbfe`
- 4 cards. `TakeExtraTurn { during }` runs its program as that turn begins (no rider flags); `DamageCantBePrevented` and `ModifyMaxHandSize` are player records; number choice is `EntryChoiceKind::Number` on `ChooseValue` + `EffectValue::ChosenNumber`; `EachPlayerChooses` bounds are `EffectValue`; `RepeatWhile` passes are scopes and a selection reports movement only to a pass (see `scratch/questions.md`). Not covered: Eruth replacing a draw inside Cultivator's loop.

### Slice 6 — Counter Predicate Unification, Exile-Counter Unification, Paid-Exile Copy, & Remaining Primitives (M7) — DONE `d3f074b92`
- 9 cards with printing rows and fixtures, `token.slug_1_1_b`, `emblem.chandra_dressed_to_kill`. `with_counter: Option<CounterKind>` (battlefield/LKI), `PlayExiledWithCounter(CounterExilePlay { counter, owner, own_turn_only, spending })` (Tinybones + Grolnok; old variant and `EffectValue::CreaturesWithCounters` retired in `token_renames.rs`), `GrantPlay`/`PlayGrant` `spells`, `Condition::AttachedToYours`, `EffectValue::Max`, `PutCounters { on: This }` mana suffix, `Paid(Exiled)` → exile successor, `TriggerMember::AttackerWith` co-attacker (see `scratch/questions.md`). Python checks (pinned pilot, effect vocabulary) need the release extension and run with Slice 7's handoff.

### Slice 7 — Composing Cards, First-Printing Reprints, Printing Tables, Stress Recipes, & Handoff Checks — DONE `2891d53e1`..`43ea36278`
- 18 cards (Thalia in `dka.rs`, Splendid Reclamation in `emn.rs`, 16 in `vow.rs`), `CounterKind::Invitation`, `Subtype::Sorin`, 3 tokens, printing rows and fixtures (`2891d53e1`, `59ffbc2e3`); a created token's size reading the triggering spell now binds that spell (`99e56d922`, Manaform Hellkite); six stress recipes in `examples/bench_states/vow.rs` with a size-4/8/16 choice test (`85cef72c1`); fixture loyalty/keyword fixes (`26bbed280`); Slice 6's missing `PlayGrant.spells` in `tests/interchangeable.rs` (`f607a9abe`); Academy fixtures (`6d5186e74`); `vow-cleave-cemetery` semantic-kernel, authored-match and parity receipts (`43ea36278`).

## Handoff check record
- Slice 1 built (`8a5728ea7`), Slice 2 built (`b9a48390d`); handoff checks run after Slice 7.
- Slice 2 roots at `b9a48390d` (debug, CARGO_BUILD_JOBS=2): vow 196, fra 87/fdn 205/tla 236/a_c 98/observability 504 passed in 71 s (other roots' order as cargo printed). verify_plan receipt for Slices 1–2 not recorded; run it with `--base d4e96339b` at handoff.
- Slice 7 handoff at `43ea36278` (2026-12-03): card roots vow/d_g/catalog/observability pass; `vow_stress_shapes_reach_their_choices_at_every_size` passes; conformance_tests (after the fixture fix `26bbed280`), catalog `scryfall::` 11, engine `state_edit` 23 pass. Release cp313 extension installed atomically; text observation 14, input scales 14, effect vocabulary/admission/pinned pilot 21, named layout/batch archive 34 pass. `refresh_printings.py` changes no VOW row (other sets' drift left out, see questions.md). Academy fixtures refreshed. Authored-match authority/parity/learn evidence 16 pass after re-recording. `verify_plan.py run --base d4e96339b`: every Rust stage passes (2185 card tests, semantic conformance 20, rules 293, bench_states 6); Python stage 530 passed, 3 failed in `tests/eval/test_experiment_files.py` (trophy job) for want of `duckdb` (the optional `eval` extra) in the local venv — environmental, deferred to CI. Total ≈ 25 min of checks.

### Compress handoff at `3d0c41085`

A resolving effect now executes the cast it offered. The Inspired Idea
Command test exercises both paths. A free offer casts the front and keeps
all five mana. A paid offer casts the cleaved spell and spends {3}{U}{U}.
Both Commands reproduce the same state on a fork and reject replay against
the advanced game.

Play, Scene and v11 use the grant's face restrictions. Chandra's exile
scenario now covers a white Twinmaw Stormbrood whose red Omen, Charring
Bite, costs {1}{R}. Both viewers see that cost and the Omen is the only
profile offered. Grant labels and payment previews use the same mana-symbol
formatter.

The final Rust run passed 338 tests in one two-job build. It included all
277 VOW scenarios, seven related HOB scenarios, all three conformance
checks, all 11 Scryfall catalog checks and 40 engine tests, including the
23 state-edit checks. The card crate check also passed. With the rebuilt
CPython 3.13 development extension installed atomically, all 14 selected
text-observation label and field checks and all 14 input-scale tests passed.

## Review passes
- Pass 1 (`aa7da96c7`): four `Fix here` findings (F1 face down had two owners, F2 `ExiledPlay` flag bag, F3 permission rows ignored `PlayGrant.spells`, F4 stale CLAUDE.md line), all fixed in Pass 8 (`80c21f4cd`; fixtures `ad8eff7f2`, Scene receipts re-recorded `18155bd43`). Pass 8 checks: card roots, engine lib 664, rules 293, interchangeable 26, possible worlds 8, pinned pilot/vocabulary/admission 34 (no token drift), text observation + input scales 137, Academy fixtures, conformance 20 and authority/parity/learn 16.
- Pass 2 (`29eb46acd`, at `18155bd43`): all five targets met, no new findings; reran the Hauken, Flameshape and Chandra target tests.
- Headless choices for `ship-review`: `FaceDownExile` carries a viewer `condition` (passed over: a look condition on `PlayGrant`, which keeps a second viewer source); `PlayExiledWithSource` has no terms (passed over: named terms for hypothetical Hideaway-like cards, no second caller).

## Review targets
All met at `18155bd43` (concept review pass 2). None open.

## Deferred findings
- **Draw-replacement order (Drop for now).** `DrawInstead` applies the first replacement in seat/zone order without the CR 616.1 choice; exact while Eruth is the only draw replacement. A second draw replacement needs the choice routed through `proposed_event.rs`.
- **Cemetery intervening-if recheck (Drop).** Shared-type condition checked at trigger time only, not at resolution (CR 603.4); matches Circle of Confinement's existing behavior.
- **Consuming Tide (Drop).** "For each opponent who has more cards" is exact for two players only; the engine is two-player.
- **Continuation draws in Cultivator's loop (File Task if a "for each card drawn this way" card arrives).** Continuation draw frames don't add to the parent's `cards_drawn`; Eruth inside Cultivator Colossus's loop is untested.
- **Creepy Puppeteer entered-attacking exclusion (Drop).** Correct by construction (never declared), untested.
- **`DamageCantBePrevented` on a player row (Drop).** Game-wide fact stored on the creator's row to reach shared effects; fine while only Alchemist's Gambit uses it.
- **`tests/eval/test_experiment_files.py` trophy job** needs `duckdb` (optional `eval` extra); deferred to CI.
- **`verify_plan.py run --base d4e96339b`** not rerun after Pass 8; left to CI.
- **Derived `CastPermissionData.face_down` (Drop).** Repeats the card row's `face_down`; kept so stored token streams keep their values.
- **Split-permission price (Drop).** The visible card permission prices the first permitted spell face; no card in this batch permits both faces of an MDFC at different costs.

## Card performance check

On an Apple M4 Max with rustc 1.98.1, the release `bench_states` run at
`6f42f1154` covered all six planned recipes at sizes 4, 8 and 16. The
Toxrill and Kaya recipes stop at the final priority pass so `step:resolve`
includes the end-step trigger or loyalty ability. The 342 measured rows had
combined digest `3c46b3ceccc05a317728597f9b8d0ff2db57fbc36ca0d639ce2ad875af872c29`.
The focused release test `vow_stress_shapes_reach_their_choices_at_every_size` passed.

| Recipe | Checkpoint and operation | Instructions at 4 | At 8 | At 16 |
|---|---|---:|---:|---:|
| `cleave-hand` | Priority, enumerate cast and other offers (7 / 14 / 24 total) | 118,191 | 222,769 | 368,995 |
| `prowler-exile` | Priority, price and enumerate offers (10 at each size) | 56,577 | 58,745 | 60,916 |
| `prowler-exile` | Priority, take the first cast to its next choice | 239,791 | 254,852 | 274,453 |
| `toxrill-slime` | Resolve the end-step trigger (2 / 4 / 8 simultaneous deaths and Slug triggers) | 164,029 | 262,181 | 485,438 |
| `grolnok-croak` | Priority, enumerate offers (6 / 10 / 18 total) | 24,483 | 40,340 | 72,370 |
| `kaya-tokens` | Resolve −6 with −2 active (8 / 16 / 32 Spirits) | 214,361 | 362,929 | 646,328 |
| `dollhouse-constructs` | Constructs in play, enumerate offers | 21,826 | 29,472 | 49,647 |
| `dollhouse-constructs` | Constructs in play, read cold characteristics (6 / 10 / 18 permanents) | 47,498 | 121,352 | 376,459 |

Payment search recorded zero calls and states on these rows. To count the
work inside each operation, a temporary copy of the harness linked the same
release benchmark libraries and read macOS `proc_pid_rusage`
(`RUSAGE_INFO_V4.ri_instructions`) immediately before and after the operation.
The table gives the median of the harness's three samples. All 117 work
records for `--layers actions,step,characteristics` matched the ordinary
harness. Dollhouse's cold read took 2.55× then 3.10× as the number of
Constructs doubled. Both the cold read and the offer enumeration exclude
the activations used to construct the board.

### Curated benchmarks

Built the default release examples from merge base `d33f5d548` and candidate
engine `85ea021f9` on the same machine. The later recipe edits affect only
`bench_states`. Each cell is one full binary invocation with default
arguments, measured with `/usr/bin/time -l` and the `benchmark` feature off.

| Benchmark | Base instructions | Candidate instructions | Change |
|---|---:|---:|---:|
| `bench_steps` | 36,290,355,761 | 36,795,728,694 | +1.39% |
| `bench_search` | 643,087,563,739 | 653,598,025,069 | +1.63% |

Both builds completed 512 games in 117,146 steps with zero capped games
and digest `14376018159429316568`. Search digests matched for seeds 1–3
in order (`10922039126271956452`, `8584956419611041454`,
`2451713630975542384`). The per-decision action counts, full score hashes
and simulation counts also matched, with zero cap hits.

**Route `optimize`.** Scope `engine-measure` to the cold `characteristics`
read at the `constructs` checkpoint of `dollhouse-constructs`. Both curated
benchmarks stayed below the 2% threshold. Pre-existing global costs belong
in separate `engine-performance` Tasks.

### Engine measurement

Repeated the default uninstrumented release workloads on the same M4 Max
at base `d33f5d548` and candidate `6c29609bd` to capture process wall time.
Base and candidate agreed on every behavior field, including the three full
search score digests. Host load varied between runs.

| Workload | Base wall | Candidate wall | Base retired instructions | Candidate retired instructions | Instruction change |
|---|---:|---:|---:|---:|---:|
| `bench_steps` | 3.43 s | 7.78 s | 36,278,395,822 | 36,766,095,648 | +1.34% |
| `bench_search` | 61.07 s | 85.06 s | 642,865,118,542 | 653,462,541,513 | +1.65% |

#### Dollhouse cold characteristics profile

Apple Instruments Time Profiler sampled one ordinary release `bench_states
dollhouse-constructs --sizes 4,8,16 --layers characteristics` invocation.
Of 41 captured call stacks, 12 included `state_digest`
and none landed in `benchmark_layers::characteristics`. The unprofiled
`constructs` medians were 6.1, 13.7 and 18.3 µs. State hashing and fixture
construction are outside the cold read and belong to separate
`engine-performance` work if pursued.

To isolate that read, a temporary release build reset LLVM coverage counters
after the fork and cache invalidation and wrote them immediately after the
first `characteristics` operation at `constructs`. A separate release build
bracketed P/T value resolution in `Eval::push_target_instructions` and the
two `Eval::next_effects` calls with `proc_pid_rusage`. The instruction
estimates below are three-sample medians after subtracting one back-to-back
counter-read cost per bracket (about 6,000 instructions). Whole-read costs
come from the earlier card-perf run. Both diagnostics reproduced all nine
stock work rows and the characteristics digest
`26e2b9db42764302d1298f078c7eba4737c0e6f0cd59b870589228b2e09149c2`.

| Work per cold read | 4 Constructs | 8 Constructs | 16 Constructs |
|---|---:|---:|---:|
| Whole read, retired instructions | 47,498 | 121,352 | 376,459 |
| P/T amount resolution, estimated instructions | 19,216 | 69,288 | 257,555 |
| Amount scans / permanent predicate checks | 8 / 40 | 16 / 144 | 32 / 544 |
| Dependency selection, estimated instructions | 4,390 | 14,276 | 50,403 |
| Pair checks / semantic dependency comparisons | 32 / 0 | 128 / 0 | 512 / 0 |

#### Synced baseline requires realignment before either optimization

The Dollhouse witness from before the sync differs at pass start
`588583cda`. The release `bench_states dollhouse-constructs --sizes 4,8,16
--layers actions,step,characteristics` and a separately linked counter probe
agreed on all 18 work rows and the digest
`8036b705d9d75cae549c6615f4d997e012eb9e90e61812db199723147d453d68`.
The preceding profile recorded
`774880d9f6c9df240bae3f7071c43240cfc718871103e0a22f0b3352a8252c38`
before the sync. The recipe and
harness have identical source across the sync. The harness folds the native
state digest into its witness, and the native hash includes the catalog.
The committed semantic-kernel receipts show the catalog digest changed from
`ba195810…` to `79289fca…`.

The sync also replaced `BattlefieldMatching` with a count over
`ObjectSelector::each_you_control`. At the synced baseline the cold read
still cost 46,233 / 113,500 / 339,078 retired instructions at 4 / 8 / 16
Constructs (three-sample medians from the same operation brackets). The
earlier attribution of 68% to P/T evaluation predates this evaluator.
Default release steps retained 117,146 steps, zero capped games and the
recorded digest (7.47 s, 36,938,880,130 instructions). Default search retained
all three recorded seed digests with zero cap hits (158.22 s,
659,023,453,739 instructions). Both wall times include host contention.

`c5082b8cf` extends the Dollhouse activation test to two controllers
with unequal Construct counts and a token leaving play. The directed
test passed in 0.03 s. Pass-scoped verification passed all 277 VOW
tests in 4.07 s. Neither production optimization was implemented in that pass.

#### Post-sync performance review — iterate on the Dollhouse cold read

The release comparison uses mainline parent `8e31d35e7` and the retained
measurements at merge `588583cda` on the same M4 Max. Between the merge
and review head `d357d2280`, only tests and scratch notes changed. Both
arms used the same rustc, release profile, default curated decks, benchmark
drivers and features, with the `benchmark` feature off.

| Default workload | Main instructions | Branch instructions | Change | Main / branch wall time |
|---|---:|---:|---:|---:|
| `bench_steps` | 36,611,887,875 | 36,938,880,130 | +0.89% | 12.70 / 7.47 s |
| `bench_search` | 651,079,466,333 | 659,023,453,739 | +1.22% | 69.66 / 158.22 s |

Both arms completed 512 games in 117,146 steps with digest
`14376018159429316568`. All 120 search decisions matched on action counts,
and all three seeds matched on full score hashes and simulation counts.
Neither workload hit a cap. Host contention limits wall-time comparisons.
The instruction increases fall below the card branch's 2% regression
threshold. Neither workload supports a speedup claim.

Separate Time Profiler captures on the stock binaries found
`evaluate_board` in 214/2,255 main and 282/3,074 branch step stacks, and
795/4,147 main and 702/4,146 branch search stacks. The short captures
show layer evaluation in both arms. They do not resolve a one-percent
instruction difference.

At the `constructs` checkpoint, the synced cold read costs 2.45× then
2.99× as the board doubles. Time Profiler captured 46 stacks on the
18-row recipe. Thirteen contained state hashing. One sampled the composed
object count during setup and one sampled dependency selection inside a
characteristics read. To isolate the first cold read after invalidation,
a temporary release harness reset LLVM coverage immediately before it
and wrote the counters immediately afterward.

| Work in one cold read | 4 Constructs | 8 Constructs | 16 Constructs |
|---|---:|---:|---:|
| `LayerValueEnv::objects` count evaluations | 8 | 16 | 32 |
| `matches_in_layer` calls from those counts | 40 | 144 | 544 |
| Dependency pairs checked in `Eval::next_effects` | 32 | 128 | 512 |

Both pending batches selected timestamp order at every size. The release
harness, the retired-instruction probe and the coverage build agreed on
all 18 work rows and the synced digest. The directed Dollhouse test and
all 39 CR 613 tests passed with debug assertions enabled. The profile
establishes repeated scans in the current evaluator. The 68% instruction
share above applies only to the earlier evaluator.

#### Dollhouse performance results

Slice 1 (`c5219dd51`) shares each controller's source-independent object counts within one immutable modifier batch in `managym/src/flow/layers.rs`.

Release measurements use the synced baseline at `588583cda`. Only tests and
notes changed between that commit and the start of the pass at `23646187d`.
All 18 work rows from the stock recipe, the whole-read probe and the separate
dependency probe matched the baseline, including the digest
`8036b705d9d75cae549c6615f4d997e012eb9e90e61812db199723147d453d68`.

| Work per cold characteristics read | 4 Constructs | 8 Constructs | 16 Constructs |
|---|---:|---:|---:|
| Whole read, baseline retired instructions | 46,233 | 113,500 | 339,078 |
| Whole read, candidate retired instructions | 35,447 | 66,230 | 143,914 |
| Reduction | 23.3% | 41.6% | 57.6% |
| Construct predicate checks, baseline → candidate | 40 → 5 | 144 → 9 | 544 → 17 |
| Dependency pairs on candidate | 32 | 128 | 512 |
| Estimated retired instructions for dependency selection | 4,200 | 14,095 | 50,443 |

The whole-read figures are medians of three release samples from the same
operation brackets. A separate diagnostic counted one scan and two independent
batches in each sample. A second mode of that diagnostic timed both
`next_effects` calls with pair counting compiled out and subtracted one
back-to-back counter-read cost per call.

Default uninstrumented release steps and search retired 36,928,488,962
and 659,004,661,060 instructions respectively (−0.028% and −0.003% versus the
synced baseline). Wall times were 5.76 s and 67.28 s. All 512 games, 117,146
steps and the step digest matched. All 120 search decisions matched on action
counts and all three seeds matched on score hashes, simulation counts and zero
cap hits. The measured speedup applies to the Dollhouse workload.

#### Binding counterexample from the synced card implementation

The engine's exhaustive value witness omitted both VOW variants after the
composed-value sync, so the library tests failed to compile. `bb2acd1f7`
adds both witnesses. Their tokens and descriptions pass. The shared
value-availability assertion then fails in both the layer and resolution
fixtures for `SharedCardTypesWithExiledWithSource`.

`EffectValue::needs` in `managym/state/src/ability.rs` declares that a source
suffices. `managym/src/flow/play.rs` also needs the spell face being priced to
compute Cemetery Prowler's discount. An ordinary source-bound evaluation in
`flow/resolution.rs` or `flow/layers.rs` therefore admits a read it cannot
supply. The two-controller Dollhouse test, the new source-relative P/T test,
and all 23 coupled-payment tests pass. The focused tests took 0.01 s each
for Dollhouse and namesakes; the run of 23 payment tests plus the failing
resolution binding check took 0.17 s. All five debug `bench_states` tests
passed in 5.28 s.

Pass-scoped verification against `23646187d` passed in 92.24 s and wrote
the receipt at `bb2acd1f7`. It ran 3 conformance tests (0.03 s), 296 rules
tests including all 40 CR 613 tests (7.65 s), 2,188 card tests (34.37 s),
40 vector tests (11.48 s), and 218 Python tests (8.25 s). The two binding
failures above fall outside its selected tests.

Review `171a8300c` reproduced both binding failures. The Prowler card test
still gave the correct discount. Release profiles found `evaluate_board` in
227 of 2,326 curated step stacks and 703 of 4,141 search stacks. The cost of
dependency selection came from counters around the cold read.

#### Dollhouse performance slice 2 — complete

The pass started at `171a8300c`. At `a02b443be`, spell pricing binds the
selected spell face in addition to the discount's source. The value evaluator
can now read the shared-type count inside an arithmetic expression. The
layer and resolution binding tests both pass (0.01 s). The catalog-wide
binding audit and the Prowler affordability test passed together (0.045 s).

At `1af830d99`, layer evaluation unions the pending reads and writes once per
batch. Unbound instructions include the ability-existence read. A static
grant still forces rediscovery, and overlapping masks retain the pairwise
test. Both Dollhouse batches reach the same timestamp sort. Debug builds
still apply each instruction to a copy and compare its effect on the others.

| Dollhouse cold read, median of three release samples | 4 Constructs | 8 Constructs | 16 Constructs |
|---|---:|---:|---:|
| Slice 1 retired instructions | 35,447 | 66,230 | 143,914 |
| Slice 2 retired instructions | 32,990 | 55,982 | 101,048 |
| Reduction | 6.9% | 15.5% | 29.8% |
| Dependency pair checks before → after | 32 → 0 | 128 → 0 | 512 → 0 |
| Estimated selection instructions before → after | 4,200 → 1,877 | 14,095 → 3,847 | 50,443 → 7,103 |

The separate release counter observed two independent batches per read at
each size in all three samples. All 18 work rows for actions, steps and
characteristics matched across the stock binary, both probes and the prior
run. The Dollhouse digest was
`8036b705d9d75cae549c6615f4d997e012eb9e90e61812db199723147d453d68`.
The 8-to-16 cold-read ratio fell from 2.17× to 1.81×.

All 15 Prowler rows matched the previous release probe, including 10 priority
offers at each size and digest
`a4c730de8b75824233fe3be5ada831a2c4eddf3002c8579de609ecbe9e9a318c`.
Binding the spell face added 625–702 retired instructions to priority offer
enumeration across these sizes (1.0–1.3%).

The default release step run took 2.98 s and 36,877,601,118 retired
instructions. All 512 games completed in 117,146 steps with digest
`14376018159429316568`. Search took 61.36 s and 657,890,182,823 instructions.
All 120 decision action counts, each seed's score digest, simulation counts
and zero cap hits matched. Relative to slice 1 the instruction changes were
−0.14% for steps and −0.17% for search. Relative to the mainline comparison
at `8e31d35e7` they were +0.73% and +1.05%.

Debug checks on the completed changes passed all 40 CR 613 tests (0.15 s),
including cache invalidation and timestamp inversions, 23 coupled-payment
tests (0.04 s), the two-controller Dollhouse scenario (0.01 s), and all five
bench_states self-tests (2.20 s). The debug dependency oracle evaluated
skipped pairs during these runs.

Pass-scoped verification from `171a8300c` passed in 215.314 s at code commit
`1af830d99`. It ran 3 conformance tests (0.027 s), 296 rules tests (6.936 s),
2,188 card tests (31.135 s), 40 vector tests (10.283 s), and 218 Python tests
against the rebuilt extension (14.85 s). Both planned performance slices
are complete and ready for performance review.

#### Performance review, pass 3 — advance to compress

Pass 2 left two findings. Dollhouse still checked 512 dependency pairs at
16 Constructs, and the layer and resolution evaluators accepted Prowler's
shared-type value without a spell face. On the final engine at `1af830d99`,
both binding tests pass. The debug dependency oracle and all 40 CR 613
tests passed in the implementation check. The Dollhouse release probe counted
zero dependency pairs at 4, 8 and 16 Constructs. Against the synced engine
at `588583cda`, both slices together cut cold-read instructions by 28.6%,
50.7% and 70.2% respectively. The two board doublings now cost 1.70× and 1.81×.

Compared the preceding slice's release probe with the final stock
`bench_states` across all six VOW recipes at 4, 8 and 16. All 342 default
work rows matched after removing elapsed time, with digest
`30c798f06afef41a63cf8830f65faf8ccdc6ba270e611d10f036de5ecaa6a3f9`.
All 45 `--recipes` records also matched, including the acting player's
observation, continuation and decision capture. A fresh instruction probe
found less than 2× growth on both doublings for each recipe's primary
operation (priority offers for Cleave, Prowler and Grolnok, resolution for
Toxrill and Kaya, cold characteristics for Dollhouse).

The uninstrumented M4 Max release comparison against mainline `8e31d35e7`
showed +0.73% instructions for steps and +1.05% for search. The benchmark
drivers match across revisions. The step digest, all 120 decision action
counts, all three full score hashes, simulation counts and cap counts
matched. Fresh Time Profiler captures on the final engine found
`evaluate_board` in 371/3,945 step stacks and 954/5,511 search stacks,
consistent with the earlier profiles. These short samples cannot attribute
the small whole-program differences. The measured gain is specific to
Dollhouse. Prowler's 1.0–1.3% increase in offer enumeration is the measured
cost of supplying the spell face and preserves all ten offers at each size.

Neither scoped regression remains open. General board evaluation on curated
decks and state hashing during fixture setup remain separate
`engine-performance` follow-ups.
