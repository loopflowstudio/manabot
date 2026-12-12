//! Single authority for which abilities function right now across statics,
//! triggers, and replacements (CR 113.6, CR 114.4, CR 702.26b).
//!
//! Every rules consumer that gathers functioning static abilities, triggered
//! abilities, or replacement effects routes through this module instead of
//! re-checking phasing, command-zone emblem status, or zone-of-function rules.

use std::{cell::LazyCell, ops::ControlFlow};

use crate::{
    flow::game::Game,
    state::{
        ability::{TriggerCondition, TriggerSubject},
        card::{EntryCopyScope, EntryScope, GraveyardMover, ReplacementEffect, StaticAbility},
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId},
        permission::PlayScope,
        zone::ZoneType,
    },
};

/// Seat slice for an optional controller filter (`None` visits both seats).
pub(super) const fn seats(controller: Option<PlayerId>) -> &'static [PlayerId] {
    match controller {
        Some(PlayerId(0)) => &[PlayerId(0)],
        Some(PlayerId(1)) => &[PlayerId(1)],
        _ => &[PlayerId(0), PlayerId(1)],
    }
}

/// Metadata identifying the source of a functioning static ability visited by
/// `Game::for_each_functioning_static`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StaticSource {
    pub object: ObjectId,
    pub permanent: Option<PermanentId>,
    pub controller: PlayerId,
    pub index: usize,
}

/// Where an ability functions under CR 113.6 and CR 114.4.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FunctionZones {
    /// CR 113.6a, CR 604.3: characteristic-defining abilities function in all
    /// zones and even outside the game (except while phased out, CR 702.26b).
    AllZones,
    /// CR 113.6 default + CR 114.4: battlefield permanents (while phased in)
    /// and emblems in the command zone.
    Default,
    /// CR 113.6: an ability restricted to a single zone, such as foretell
    /// in hand or flashback in the graveyard.
    InZone(ZoneType),
    /// CR 113.6f: spell cost modifiers and `FlashIf` function in any zone from
    /// which the spell can be cast and on the stack.
    Casting,
    /// CR 614.1c, CR 614.12: self-replacement effects that apply as the object
    /// enters the battlefield, never as ambient battlefield replacements.
    EnteringBattlefield,
    /// CR 113.6n: functions only during deck construction before the game.
    DeckConstruction,
}

/// Single CR 113.6 / CR 114.4 / CR 702.26b admission predicate.
fn ability_functions_in(
    kind: ObjectKind,
    zone: Option<ZoneType>,
    phased_out: bool,
    zones: FunctionZones,
) -> bool {
    // CR 702.26b: phased-out permanents are treated as though they don't exist;
    // none of their abilities function.
    if zone == Some(ZoneType::Battlefield) && phased_out {
        return false;
    }
    match zones {
        FunctionZones::AllZones => true,
        FunctionZones::Default => match zone {
            Some(ZoneType::Battlefield) => true,
            // CR 114.4: command-zone objects function by default only when
            // they are emblems.
            Some(ZoneType::Command) => kind == ObjectKind::Emblem,
            _ => false,
        },
        FunctionZones::InZone(expected) => zone == Some(expected),
        FunctionZones::Casting => matches!(
            zone,
            Some(
                ZoneType::Hand
                    | ZoneType::Graveyard
                    | ZoneType::Exile
                    | ZoneType::Library
                    | ZoneType::Stack
                    | ZoneType::Command
            )
        ),
        FunctionZones::EnteringBattlefield | FunctionZones::DeckConstruction => false,
    }
}

/// Exhaustive CR 113.6 zone-of-function classification for static abilities.
fn static_ability_zones(ability: &StaticAbility) -> FunctionZones {
    match ability {
        StaticAbility::Continuous(effect) if effect.characteristic_defining => {
            FunctionZones::AllZones
        }
        StaticAbility::PlayPermission(play) => match play.from {
            PlayScope::ThisCard(zone) => FunctionZones::InZone(zone),
            _ => FunctionZones::Default,
        },
        StaticAbility::CantBeCountered | StaticAbility::CantBeCopied => {
            FunctionZones::InZone(ZoneType::Stack)
        }
        StaticAbility::AnyNumberInDeck => FunctionZones::DeckConstruction,
        StaticAbility::BeginOnBattlefield
        | StaticAbility::BeginOnBattlefieldWith { .. }
        | StaticAbility::Foretell(_)
        | StaticAbility::Morph(_)
        | StaticAbility::Suspend { .. } => FunctionZones::InZone(ZoneType::Hand),
        StaticAbility::CostModification(modifier)
            if matches!(
                modifier.subject,
                crate::state::cost_modification::CostSubject::This
            ) =>
        {
            FunctionZones::Casting
        }
        StaticAbility::FlashIf(_) | StaticAbility::CastOnlyIf(_) => FunctionZones::Casting,
        StaticAbility::Continuous(_)
        | StaticAbility::HexproofFrom(_)
        | StaticAbility::AbilitiesCantTarget(_)
        | StaticAbility::Protection(_)
        | StaticAbility::Landwalk(_)
        | StaticAbility::PlayerHas { .. }
        | StaticAbility::SpellsCantBeCountered(_)
        | StaticAbility::CastSpellsAsThoughFlash { .. }
        | StaticAbility::GrantsAnyColorManaAbility(_)
        | StaticAbility::HasActivatedAbilitiesOf { .. }
        | StaticAbility::BlockRestriction(_)
        | StaticAbility::CostModification(_)
        | StaticAbility::Ward(_)
        | StaticAbility::Vanishing(_)
        | StaticAbility::RevealLibraryTop
        | StaticAbility::LookAtLibraryTop
        | StaticAbility::AttachedHas(_)
        | StaticAbility::AttachedSetsCharacteristics(_)
        | StaticAbility::KeywordGrant(_)
        | StaticAbility::Restriction(_)
        | StaticAbility::TypeGrant(_)
        | StaticAbility::ActivateAbilitiesAsThoughHaste(_)
        | StaticAbility::CreatureRule { .. }
        | StaticAbility::AttackTax { .. }
        | StaticAbility::SuppressEntersTriggers(_)
        | StaticAbility::KeepMarkedDamage
        | StaticAbility::SetsLandType(_)
        | StaticAbility::TriggersAdditionalTime(_)
        | StaticAbility::TriggeredGrant(_)
        | StaticAbility::UntapsDuringOtherUntapSteps
        | StaticAbility::MayNotUntap
        | StaticAbility::SpellsHaveAssist { .. }
        | StaticAbility::SpellsHaveCasualty { .. }
        | StaticAbility::SpellsHaveConspire { .. }
        | StaticAbility::SpellsHaveAlternative { .. }
        | StaticAbility::CardsInHandHaveMiracle { .. }
        | StaticAbility::HasChosenCreatureType
        | StaticAbility::HasChosenBasicLandType => FunctionZones::Default,
    }
}

/// Whether a triggered ability functions while its card is in a hand.
pub(crate) fn trigger_functions_in_hand(condition: &TriggerCondition) -> bool {
    trigger_condition_zones(condition) == FunctionZones::InZone(ZoneType::Hand)
}

/// Exhaustive CR 113.6 zone-of-function classification for triggered abilities.
fn trigger_condition_zones(condition: &TriggerCondition) -> FunctionZones {
    match condition {
        TriggerCondition::InGraveyard { .. } => FunctionZones::InZone(ZoneType::Graveyard),
        TriggerCondition::YouCastThis => FunctionZones::InZone(ZoneType::Stack),
        TriggerCondition::Discards {
            card: TriggerSubject::This,
            ..
        } => FunctionZones::InZone(ZoneType::Hand),
        TriggerCondition::YouCycleThis => FunctionZones::AllZones,
        TriggerCondition::WasCast { condition }
        | TriggerCondition::WasCreated { condition }
        | TriggerCondition::OnceEachTurn { condition }
        | TriggerCondition::FromZone { condition, .. }
        | TriggerCondition::EnteredOrCastFrom { condition, .. }
        | TriggerCondition::Prepared { condition }
        | TriggerCondition::While { condition, .. } => trigger_condition_zones(condition),
        TriggerCondition::AnyOf(_)
        | TriggerCondition::Sacrificed { .. }
        | TriggerCondition::Exploits { .. }
        | TriggerCondition::Championed { .. }
        | TriggerCondition::Trains { .. }
        | TriggerCondition::State(_)
        | TriggerCondition::ChosenPlayerLoses
        | TriggerCondition::Expend(_)
        | TriggerCondition::SpellTargetsOnlyThis { .. }
        | TriggerCondition::EntersTheBattlefield { .. }
        | TriggerCondition::Transforms { .. }
        | TriggerCondition::ControlChanged { .. }
        | TriggerCondition::Dies { .. }
        | TriggerCondition::LeavesTheBattlefield { .. }
        | TriggerCondition::Attacks { .. }
        | TriggerCondition::CrewsOrSaddles { .. }
        | TriggerCondition::Blocks { .. }
        | TriggerCondition::BecomesBlocked { .. }
        | TriggerCondition::BecomesTapped { .. }
        | TriggerCondition::BecomesUntapped { .. }
        | TriggerCondition::TappedForMana { .. }
        | TriggerCondition::BecomesTargeted { .. }
        | TriggerCondition::YourAttackingCreatureTriggers
        | TriggerCondition::Chapter { .. }
        | TriggerCondition::BecomesClassLevel(_)
        | TriggerCondition::NthCounter { .. }
        | TriggerCondition::LastCounterRemoved { .. }
        | TriggerCondition::PutsCountersOn { .. }
        | TriggerCondition::Casts { .. }
        | TriggerCondition::CopiesSpell { .. }
        | TriggerCondition::Draws { .. }
        | TriggerCondition::GainsLife { .. }
        | TriggerCondition::LosesLife { .. }
        | TriggerCondition::BeginningOf { .. }
        | TriggerCondition::Performs { .. }
        | TriggerCondition::Discards { .. }
        | TriggerCondition::ActivatesLoyaltyAbility { .. }
        | TriggerCondition::ActivatesAbility { .. }
        | TriggerCondition::PutIntoGraveyard { .. }
        | TriggerCondition::DealsCombatDamage { .. }
        | TriggerCondition::LeavesGraveyard { .. }
        | TriggerCondition::PutIntoExile { .. }
        | TriggerCondition::DealsDamage { .. }
        | TriggerCondition::IsDealtDamage { .. }
        | TriggerCondition::PlaysExiledWithThis { .. }
        | TriggerCondition::PlaysLand { .. } => FunctionZones::Default,
    }
}

/// Exhaustive CR 113.6 / CR 614.12 zone-of-function classification for replacement effects.
fn replacement_effect_zones(effect: &ReplacementEffect) -> FunctionZones {
    match effect {
        ReplacementEffect::ActiveIf { effect, .. } => replacement_effect_zones(effect),
        ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::This,
            ..
        } => FunctionZones::AllZones,
        ReplacementEffect::DiscardedInstead { yours: false, .. } => {
            FunctionZones::InZone(ZoneType::Hand)
        }
        ReplacementEffect::DiscardedInstead { yours: true, .. } => FunctionZones::Default,
        ReplacementEffect::DrawInstead { .. } | ReplacementEffect::ConniveInstead { .. } => {
            FunctionZones::Default
        }
        ReplacementEffect::Regenerate
        | ReplacementEffect::ShieldDestruction
        | ReplacementEffect::DestroyInstead { .. } => FunctionZones::Default,
        ReplacementEffect::EntersPrepared
        | ReplacementEffect::AsEntersChoose { .. }
        | ReplacementEffect::AsEntersMove { .. }
        | ReplacementEffect::EntersTapped {
            on: EntryScope::This,
        }
        | ReplacementEffect::EntersUntapped {
            on: EntryScope::This,
        }
        | ReplacementEffect::EntersAttacking {
            on: EntryScope::This,
        }
        | ReplacementEffect::EntersTappedUnless(_)
        | ReplacementEffect::Riot {
            on: EntryScope::This,
        }
        | ReplacementEffect::EntersWithCounters {
            on: EntryScope::This,
            ..
        }
        | ReplacementEffect::EntersAsCopy {
            on: EntryCopyScope::This(_),
            ..
        } => FunctionZones::EnteringBattlefield,
        ReplacementEffect::ExileIfWouldDie { .. }
        | ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::ThisPermanent | GraveyardMover::Matching { .. },
            ..
        }
        | ReplacementEffect::EntersTapped {
            on: EntryScope::Matching { .. } | EntryScope::EnchantedPlayer(_),
        }
        | ReplacementEffect::EntersAttacking {
            on: EntryScope::Matching { .. } | EntryScope::EnchantedPlayer(_),
        }
        | ReplacementEffect::EntersUntapped {
            on: EntryScope::Matching { .. } | EntryScope::EnchantedPlayer(_),
        }
        | ReplacementEffect::Riot {
            on: EntryScope::Matching { .. } | EntryScope::EnchantedPlayer(_),
        }
        | ReplacementEffect::EntersWithCounters {
            on: EntryScope::Matching { .. } | EntryScope::EnchantedPlayer(_),
            ..
        }
        | ReplacementEffect::EntersAsCopy {
            on: EntryCopyScope::Matching { .. },
            ..
        }
        | ReplacementEffect::ModifyLifeGain { .. }
        | ReplacementEffect::ModifyMill { .. }
        | ReplacementEffect::ModifyDraw { .. }
        | ReplacementEffect::Skip { .. }
        | ReplacementEffect::ModifyDamage { .. }
        | ReplacementEffect::ExileInstead
        | ReplacementEffect::ExileOnResolve { .. }
        | ReplacementEffect::UnspentManaBecomesRed
        | ReplacementEffect::MultiplyTappedMana { .. }
        | ReplacementEffect::AsTransforms(_)
        | ReplacementEffect::ModifyCounters { .. }
        | ReplacementEffect::AddTokens { .. }
        | ReplacementEffect::ReplaceTokenCreation { .. }
        | ReplacementEffect::MultiplyTokens { .. } => FunctionZones::Default,
    }
}

/// Keep the ability's slot in the printed or layered list when filtering by zone.
fn functioning_statics(
    context: Option<(ObjectKind, Option<ZoneType>, bool)>,
    abilities: &[StaticAbility],
) -> impl Iterator<Item = (usize, &StaticAbility)> {
    abilities.iter().enumerate().filter(move |(_, ability)| {
        context.is_some_and(|(kind, zone, phased_out)| {
            ability_functions_in(kind, zone, phased_out, static_ability_zones(ability))
        })
    })
}

impl Game {
    fn object_function_context(
        &self,
        object: ObjectId,
    ) -> Option<(ObjectKind, Option<ZoneType>, bool)> {
        if !self.state.zones.is_latest(object) {
            return None;
        }
        let record = self.state.objects.get(object.slot())?;
        let zone = self.state.zones.zone_of(object);
        let phased_out = zone == Some(ZoneType::Battlefield)
            && self
                .state
                .permanent_of(object)
                .is_some_and(|id| self.is_phased_out(id));
        Some((record.kind(), zone, phased_out))
    }

    /// Whether an ability with `zones` on `object` functions right now.
    pub(crate) fn object_ability_functions(&self, object: ObjectId, zones: FunctionZones) -> bool {
        self.object_function_context(object)
            .is_some_and(|(kind, zone, phased_out)| {
                ability_functions_in(kind, zone, phased_out, zones)
            })
    }

    /// Whether a live battlefield permanent's abilities function (CR 702.26b).
    pub(crate) fn permanent_abilities_function(&self, id: PermanentId) -> bool {
        self.state
            .permanents
            .get(id.0)
            .and_then(Option::as_ref)
            .is_some_and(|permanent| {
                self.object_ability_functions(permanent.object, FunctionZones::Default)
            })
    }

    /// Whether an object in the command zone functions under CR 114.4 (emblems only by default).
    fn command_object_functions(&self, object: ObjectId) -> bool {
        self.state.zones.zone_of(object) == Some(ZoneType::Command)
            && self.object_ability_functions(object, FunctionZones::Default)
    }

    pub(super) fn static_ability_functions(
        &self,
        object: ObjectId,
        ability: &StaticAbility,
    ) -> bool {
        self.object_ability_functions(object, static_ability_zones(ability))
    }

    pub(super) fn functioning_battlefield_statics<'a>(
        &self,
        object: ObjectId,
        abilities: &'a [StaticAbility],
    ) -> impl Iterator<Item = (usize, &'a StaticAbility)> {
        let context = self
            .object_function_context(object)
            .filter(|(_, zone, _)| *zone == Some(ZoneType::Battlefield));
        functioning_statics(context, abilities)
    }

    /// Functioning printed static abilities on `object` (CR 113.6 / 114.4 / 702.26b).
    pub(crate) fn functioning_object_statics(
        &self,
        object: ObjectId,
    ) -> impl Iterator<Item = &StaticAbility> + '_ {
        self.functioning_object_statics_indexed(object)
            .map(|(_, ability)| ability)
    }

    /// Functioning printed static abilities on `object` paired with their printed slot.
    pub(super) fn functioning_object_statics_indexed(
        &self,
        object: ObjectId,
    ) -> impl Iterator<Item = (usize, &StaticAbility)> + '_ {
        functioning_statics(
            self.object_function_context(object),
            &self.state[object].statics,
        )
    }

    pub(crate) fn trigger_condition_functions(
        &self,
        object: ObjectId,
        condition: &TriggerCondition,
    ) -> bool {
        self.object_ability_functions(object, trigger_condition_zones(condition))
    }

    /// Functioning command-zone objects (CR 114.4), scoped to `controller` or across both seats.
    pub(super) fn functioning_command_objects(
        &self,
        controller: Option<PlayerId>,
    ) -> impl Iterator<Item = (PlayerId, ObjectId)> + '_ {
        seats(controller).iter().copied().flat_map(|seat| {
            self.state
                .zones
                .zone_objects(ZoneType::Command, seat)
                .iter()
                .copied()
                .filter(|&object| self.command_object_functions(object))
                .map(move |object| (seat, object))
        })
    }

    pub(super) fn try_for_each_functioning_static(
        &self,
        controller: Option<PlayerId>,
        mut visit: impl FnMut(StaticSource, &StaticAbility) -> ControlFlow<()>,
    ) -> ControlFlow<()> {
        let board = self.layer_board();
        for id in board.static_sources.battlefield_ids(controller) {
            let Some(permanent) = self.state.permanents[id].as_ref() else {
                continue;
            };
            let Some(view) = board.get(id) else {
                continue;
            };
            for (index, ability) in
                self.functioning_battlefield_statics(permanent.object, &view.static_abilities)
            {
                let source = StaticSource {
                    object: permanent.object,
                    permanent: Some(id),
                    controller: permanent.controller,
                    index,
                };
                visit(source, ability)?;
            }
        }
        for (seat, object) in board.static_sources.command_objects(controller) {
            for (index, ability) in self.functioning_object_statics_indexed(object) {
                let source = StaticSource {
                    object,
                    permanent: None,
                    controller: seat,
                    index,
                };
                visit(source, ability)?;
            }
        }
        ControlFlow::Continue(())
    }

    /// Visit every functioning static ability on the battlefield and command
    /// zone (for `controller`, or across both seats when `controller` is `None`),
    /// iterating only the `LayerBoard`'s condition-independent `StaticSources`
    /// (`O(|generators|)` instead of `O(|battlefield|)`).
    pub(crate) fn for_each_functioning_static(
        &self,
        controller: Option<PlayerId>,
        mut visit: impl FnMut(StaticSource, &StaticAbility),
    ) {
        let _ = self.try_for_each_functioning_static(controller, |source, ability| {
            visit(source, ability);
            ControlFlow::Continue(())
        });
    }

    /// Whether any functioning static ability (battlefield or command zone,
    /// optionally scoped to `controller`) matches `predicate`.
    pub(crate) fn has_functioning_static(
        &self,
        controller: Option<PlayerId>,
        predicate: impl Fn(StaticSource, &StaticAbility) -> bool,
    ) -> bool {
        self.try_for_each_functioning_static(controller, |source, ability| {
            if predicate(source, ability) {
                ControlFlow::Break(())
            } else {
                ControlFlow::Continue(())
            }
        })
        .is_break()
    }

    /// Functioning battlefield replacements in seat and zone order, followed
    /// by command-zone replacements (CR 113.6, 114.4, 702.26b).
    pub(super) fn functioning_replacements(
        &self,
        controller: Option<PlayerId>,
    ) -> impl Iterator<Item = (ObjectId, PlayerId, usize, &ReplacementEffect)> {
        // A battlefield with no replacement sources needs no layer-board read.
        let board = LazyCell::new(|| self.layer_board());
        let battlefield = seats(controller)
            .iter()
            .flat_map(|&seat| self.state.zones.battlefield_objects(seat))
            .filter_map(move |&object| {
                // Almost no permanent has replacement text, so ask that first.
                let face = self.copiable_printed(object);
                if face.replacement_effects.is_empty() {
                    return None;
                }
                let id = self.state.permanent_of(object)?;
                let permanent = self.state.permanents[id].as_ref()?;
                if self.is_phased_out(id) || board.get(id)?.printed_replacements(face).is_empty() {
                    return None;
                }
                Some((permanent.controller, object))
            });
        battlefield
            .chain(self.functioning_command_objects(controller))
            .flat_map(move |(seat, object)| {
                let context = self.object_function_context(object);
                self.copiable_printed(object)
                    .replacement_effects
                    .iter()
                    .enumerate()
                    .filter_map(move |(index, effect)| {
                        let (kind, zone, phased_out) = context?;
                        if !ability_functions_in(
                            kind,
                            zone,
                            phased_out,
                            replacement_effect_zones(effect),
                        ) {
                            return None;
                        }
                        // Consumers see the wrapped replacement, under the
                        // printed ability's index.
                        let effect = match effect {
                            ReplacementEffect::ActiveIf { active_if, effect } => self
                                .check_source_condition(active_if, seat, object)
                                .then_some(&**effect)?,
                            effect => effect,
                        };
                        Some((object, seat, index, effect))
                    })
            })
    }
}

#[cfg(test)]
mod tests {
    use crate::state::ability::Aggregate;
    use crate::state::ability::CompareOp;
    use crate::state::ability::Condition;
    use crate::state::ability::ObjectProperty;
    use std::collections::BTreeMap;

    use super::*;
    use crate::state::ability::DamageKind;
    use crate::{
        flow::{
            decision::EffectFrame,
            game::CastChoices,
            proposed_event::{ProposedDamageTarget, ProposedEvent},
        },
        state::{
            ability::{
                Ability, AbilitySet, Actor, CastFrom, CastWindow, Effect, EffectValue, GrantKey,
                LinkedExile, ObjectSelector, TriggerSubject,
            },
            card::{
                ActivatedAbilityDefinition, DamageRecipient, DamageSource, DamageTransform,
                StaticScope,
            },
            effect::{EffectDuration, Modification},
            player::PlayerConfig,
            predicate::CardPredicate,
        },
    };

    fn test_game() -> Game {
        let mut deck = BTreeMap::new();
        deck.insert("Mountain".to_string(), 16);
        deck.insert("Gray Ogre".to_string(), 8);
        deck.insert("Lightning Bolt".to_string(), 8);
        deck.insert("Counterspell".to_string(), 4);
        deck.insert("Koh, the Face Stealer".to_string(), 2);
        deck.insert("Boiling Rock Rioter".to_string(), 2);
        deck.insert("Chandra, Flameshaper".to_string(), 2);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("hero", deck.clone()),
                PlayerConfig::new("villain", deck),
            ],
            42,
            false,
        );
        game.state.turn.active_player = PlayerId(0);
        game
    }

    fn phase_out(game: &mut Game, permanent: PermanentId) {
        game.phase_out([permanent]);
    }

    fn install_test_abilities(
        game: &mut Game,
        object: ObjectId,
        pt_bonus: i32,
        block_life_gain: bool,
    ) {
        let mut statics = vec![StaticAbility::continuous(
            StaticScope::you_control(CardPredicate::creature()),
            None,
            vec![Modification::ModifyPt {
                power: EffectValue::Fixed(pt_bonus),
                toughness: EffectValue::Fixed(pt_bonus),
            }],
        )];
        if block_life_gain {
            statics.push(StaticAbility::PlayerHas {
                who: Actor::AnyPlayer,
                modification: Box::new(Modification::CantGainLife),
                condition: None,
            });
        }
        game.state[object].statics = statics;
        game.state[object].abilities = vec![Ability::Triggered {
            condition: TriggerCondition::Draws {
                who: Actor::You,
                nth: None,
            },
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        }];
        game.state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
            source: DamageSource::controlled_by(Actor::You),
            recipient: DamageRecipient::any(),
            kind: DamageKind::Any,
            transform: DamageTransform::Double,
        }];
    }

    #[test]
    fn phased_out_permanent_suppresses_statics_triggers_and_replacements() {
        let mut game = test_game();
        let source = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let peer = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let source_obj = game.permanent_object(source).unwrap();

        install_test_abilities(&mut game, source_obj, 1, true);

        // Baseline: while phased in, every ability functions.
        assert_eq!(game.characteristics(peer).pt(), (3, 3));
        assert!(game.has_functioning_static(None, |_, a| {
            matches!(a, StaticAbility::PlayerHas { modification, .. }
                if **modification == Modification::CantGainLife)
        }));
        assert!(!game.change_life(PlayerId(0), 2));
        assert_eq!(game.state.players[0].life, 20);
        game.draw_cards(PlayerId(0), 1);
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 1);
        game.state.pending_triggers_mut().clear();

        let peer_obj = game.permanent_object(peer).unwrap();
        game.apply_immediate_event(ProposedEvent::Damage {
            source: Some(peer_obj),
            target: ProposedDamageTarget::Player(PlayerId(1)),
            amount: 2,
            combat: false,
        });
        assert_eq!(game.state.players[1].life, 16);

        // CR 702.26b: once phased out, statics, triggers, and replacements all stop.
        phase_out(&mut game, source);
        assert!(!game.permanent_abilities_function(source));
        assert_eq!(game.characteristics(peer).pt(), (2, 2));
        assert!(!game.has_functioning_static(None, |_, a| {
            matches!(a, StaticAbility::PlayerHas { modification, .. }
                if **modification == Modification::CantGainLife)
        }));
        assert!(game.change_life(PlayerId(0), 2));
        assert_eq!(game.state.players[0].life, 22);

        game.draw_cards(PlayerId(0), 1);
        game.collect_waiting_triggers();
        assert!(
            game.state.pending_triggers.is_empty(),
            "phased-out permanent's trigger must not fire"
        );

        game.apply_immediate_event(ProposedEvent::Damage {
            source: Some(peer_obj),
            target: ProposedDamageTarget::Player(PlayerId(1)),
            amount: 2,
            combat: false,
        });
        assert_eq!(
            game.state.players[1].life, 14,
            "phased-out permanent's damage replacement must not double damage"
        );
    }

    #[test]
    fn command_zone_rejects_non_emblem_and_admits_emblem() {
        let mut game = test_game();
        let peer = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let peer_obj = game.permanent_object(peer).unwrap();

        // Put a regular card (ObjectKind::Card) in the command zone with a static
        // buff, a trigger, and a damage-doubling replacement effect.
        let card_in_cmd = game
            .state
            .zones
            .top(ZoneType::Library, PlayerId(0))
            .unwrap();
        game.state
            .place_object(card_in_cmd, PlayerId(0), ZoneType::Command);
        install_test_abilities(&mut game, card_in_cmd, 2, false);

        // CR 114.4: non-emblem in Command zone does not function under Default.
        assert!(!game.command_object_functions(card_in_cmd));
        assert!(game.functioning_command_objects(None).next().is_none());
        assert!(game.emblems().next().is_none());
        assert!(!game.object_ability_functions(card_in_cmd, FunctionZones::Default));
        assert_eq!(game.characteristics(peer).pt(), (2, 2));

        game.draw_cards(PlayerId(0), 1);
        game.collect_waiting_triggers();
        assert!(game.state.pending_triggers.is_empty());

        game.apply_immediate_event(ProposedEvent::Damage {
            source: Some(peer_obj),
            target: ProposedDamageTarget::Player(PlayerId(1)),
            amount: 2,
            combat: false,
        });
        assert_eq!(game.state.players[1].life, 18);

        // Now create a real emblem in the command zone and give it the same abilities.
        let emblem = game.create_emblem("emblem.chandra_torch_of_defiance", PlayerId(0));
        install_test_abilities(&mut game, emblem, 2, false);

        assert!(game.command_object_functions(emblem));
        assert_eq!(
            game.functioning_command_objects(None).collect::<Vec<_>>(),
            vec![(PlayerId(0), emblem)]
        );
        assert_eq!(game.characteristics(peer).pt(), (4, 4));

        game.draw_cards(PlayerId(0), 1);
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 1);
        assert_eq!(game.state.pending_triggers[0].source_object(), Some(emblem));

        game.apply_immediate_event(ProposedEvent::Damage {
            source: Some(peer_obj),
            target: ProposedDamageTarget::Player(PlayerId(1)),
            amount: 2,
            combat: false,
        });
        assert_eq!(
            game.state.players[1].life, 14,
            "emblem damage replacement must apply from the command zone"
        );
    }

    #[test]
    fn graveyard_arrival_enables_activation_events_only_on_its_fork() {
        let mut game = test_game();
        let owner = PlayerId(0);
        let ogre = game
            .scenario_force_battlefield(owner, "Gray Ogre", false)
            .unwrap();
        let source = game.permanent_object(ogre).unwrap();
        let card = game.state.zones.top(ZoneType::Library, owner).unwrap();
        game.state[card].abilities = vec![Ability::Triggered {
            condition: TriggerCondition::InGraveyard {
                condition: Box::new(TriggerCondition::ActivatesAbility {
                    who: Actor::You,
                    source: CardPredicate::creature(),
                    exhaust_only: false,
                    nonmana_only: false,
                }),
            },
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        }];
        game.emit_ability_activated(owner, source, None, |_| panic!("no listener"));
        let mut fork = game.clone();
        let arrival = fork.move_object(card, ZoneType::Graveyard);
        fork.emit_ability_activated(owner, source, None, |_| false);
        fork.collect_waiting_triggers();
        let [trigger] = fork.state.pending_triggers.as_slice() else {
            panic!("one graveyard listener");
        };
        assert_eq!(trigger.source_object(), Some(arrival));
        game.emit_ability_activated(owner, source, None, |_| panic!("no listener"));
    }

    #[test]
    fn command_zone_state_trigger_keeps_its_emblem_and_controller() {
        let mut game = test_game();
        let controller = PlayerId(1);
        let emblem = game.create_emblem("emblem.chandra_torch_of_defiance", controller);
        game.state[emblem].abilities = vec![Ability::Triggered {
            condition: TriggerCondition::State(Condition::compare(
                ObjectSelector::This.property(
                    ObjectProperty::Counters(crate::state::permanent::CounterKind::Ice),
                    Aggregate::Sum,
                ),
                CompareOp::Eq,
                0,
            )),
            intervening_if: None,
            program: vec![Effect::draw_cards(1.into())].into(),
        }];
        game.collect_waiting_triggers();
        game.collect_waiting_triggers();
        let [trigger] = game.state.pending_triggers.as_slice() else {
            panic!("one waiting occurrence")
        };
        assert_eq!(trigger.source_ref(), Some(emblem));
        assert_eq!(trigger.controller, controller);
        assert_eq!(trigger.ability_index, 0);
        assert!(trigger.source_lki.is_none() && trigger.inline.is_none());
    }

    #[test]
    fn two_triggers_granted_by_one_effect_are_distinct_abilities() {
        let mut game = test_game();
        let ogre = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let ogre_object = game.permanent_object(ogre).unwrap();
        let state_trigger = |life| {
            Modification::GrantTriggered(Box::new(Ability::Triggered {
                condition: TriggerCondition::State(Condition::compare(
                    ObjectSelector::This.property(
                        ObjectProperty::Counters(crate::state::permanent::CounterKind::Ice),
                        Aggregate::Sum,
                    ),
                    CompareOp::Eq,
                    0,
                )),
                intervening_if: None,
                program: vec![Effect::gain_life(life)].into(),
            }))
        };
        game.state[ogre_object].statics = vec![StaticAbility::continuous(
            StaticScope::you_control(CardPredicate::creature()),
            None,
            vec![
                Modification::GrantStatic(Box::new(StaticAbility::Vanishing(1))),
                state_trigger(1),
                state_trigger(2),
            ],
        )];

        let view = game.characteristics(ogre);
        let slots: Vec<_> = view
            .triggered_abilities
            .iter()
            .map(|trigger| trigger.slot)
            .collect();
        assert_eq!(
            slots,
            [0, 1, 2, 3],
            "one slot rule covers every kind of grant"
        );
        let grant = view.triggered_abilities[0].acquired.expect("granted");
        assert!(view
            .triggered_abilities
            .iter()
            .all(|trigger| trigger.acquired == Some(grant) && grant.attachment.is_none()));

        // A shared slot would let one waiting occurrence suppress the other.
        game.collect_waiting_triggers();
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 2);
    }

    #[test]
    fn deck_construction_ability_never_functions_during_play() {
        let zones = static_ability_zones(&StaticAbility::AnyNumberInDeck);
        for zone in [
            None,
            Some(ZoneType::Library),
            Some(ZoneType::Hand),
            Some(ZoneType::Battlefield),
            Some(ZoneType::Graveyard),
            Some(ZoneType::Stack),
            Some(ZoneType::Exile),
            Some(ZoneType::Command),
        ] {
            assert!(!ability_functions_in(ObjectKind::Card, zone, false, zones));
        }
        assert!(!ability_functions_in(
            ObjectKind::Emblem,
            Some(ZoneType::Command),
            false,
            zones
        ));
    }

    #[test]
    fn off_zone_cda_stack_and_graveyard_admission() {
        let mut game = test_game();
        let _bf_creature = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let _bf_creature_2 = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();

        // 1. CDA functions in every zone (Hand, Graveyard, Exile, Library, Stack).
        let count = ObjectSelector::each_you_control(CardPredicate::creature()).count();
        let cda_static = StaticAbility::cda(vec![Modification::SetBasePt {
            power: Some(count.clone()),
            toughness: Some(count),
        }]);
        let cda_obj = game
            .state
            .zones
            .top(ZoneType::Library, PlayerId(0))
            .unwrap();
        game.state[cda_obj].statics = vec![cda_static.clone()];
        for zone in [
            ZoneType::Library,
            ZoneType::Hand,
            ZoneType::Graveyard,
            ZoneType::Exile,
        ] {
            game.state.place_object(cda_obj, PlayerId(0), zone);
            assert!(
                game.static_ability_functions(cda_obj, &cda_static),
                "CDA must function in {zone:?}"
            );
            assert_eq!(game.object_pt(cda_obj), (2, 2));
        }

        // 2. Stack exception: CantBeCountered functions only on the stack.
        let spell_card = game
            .state
            .zones
            .top(ZoneType::Library, PlayerId(0))
            .unwrap();
        game.state[spell_card].statics = vec![StaticAbility::CantBeCountered];
        game.state
            .place_object(spell_card, PlayerId(0), ZoneType::Hand);
        assert!(!game.static_ability_functions(spell_card, &StaticAbility::CantBeCountered));
        let (spell_on_stack, _) = game
            .announce_spell_on_stack(PlayerId(0), spell_card, CastChoices::default())
            .unwrap();
        assert!(game.static_ability_functions(spell_on_stack, &StaticAbility::CantBeCountered));
        let mut batch = game.counter_spells([spell_on_stack], None, |_| false);
        let _ = game.advance_event_batch(&mut batch, None);
        assert_eq!(
            game.state.zones.zone_of(spell_on_stack),
            Some(ZoneType::Stack),
            "CantBeCountered must function on the stack and prevent countering"
        );

        // 3. Graveyard opt-in: InGraveyard trigger functions in graveyard, not on battlefield.
        let gy_trigger = TriggerCondition::InGraveyard {
            condition: Box::new(TriggerCondition::Draws {
                who: Actor::You,
                nth: None,
            }),
        };
        let gy_bf = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let gy_bf_obj = game.permanent_object(gy_bf).unwrap();
        game.state[gy_bf_obj].abilities = vec![Ability::Triggered {
            condition: gy_trigger.clone(),
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        }];
        assert!(!game.trigger_condition_functions(gy_bf_obj, &gy_trigger));
        game.draw_cards(PlayerId(0), 1);
        game.collect_waiting_triggers();
        assert!(
            game.state.pending_triggers.is_empty(),
            "InGraveyard trigger must not fire from the battlefield"
        );

        let gy_obj = game.move_object(gy_bf_obj, ZoneType::Graveyard);
        game.state[gy_obj].abilities = vec![Ability::Triggered {
            condition: gy_trigger.clone(),
            intervening_if: None,
            program: vec![Effect::gain_life(1)].into(),
        }];
        assert!(game.trigger_condition_functions(gy_obj, &gy_trigger));
        game.draw_cards(PlayerId(0), 1);
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 1);
        assert_eq!(game.state.pending_triggers[0].source_object(), Some(gy_obj));
    }

    #[test]
    fn layer6_acquired_abilities_pair_within_same_grant_and_isolate_other_sets() {
        let mut game = test_game();
        let koh = game
            .scenario_force_battlefield(PlayerId(0), "Koh, the Face Stealer", false)
            .unwrap();
        let koh_obj = game.permanent_object(koh).unwrap();
        let koh_def = game.state[koh_obj].definition_id;
        let victim_a = game
            .scenario_force_battlefield(PlayerId(1), "Gray Ogre", false)
            .unwrap();
        let victim_b = game
            .scenario_force_battlefield(PlayerId(1), "Gray Ogre", false)
            .unwrap();
        let victim_c = game
            .scenario_force_battlefield(PlayerId(1), "Gray Ogre", false)
            .unwrap();

        let exile_with_grant =
            |game: &mut Game, target: PermanentId, acquired: Option<GrantKey>| {
                let mut frame = EffectFrame::new(
                    PlayerId(0),
                    vec![Effect::exile_linked(
                        ObjectSelector::target(crate::state::ability::TargetSpec::creature()),
                        LinkedExile::WithSource,
                    )],
                );
                frame.bind_source(Some(koh_obj), Some(koh_obj));
                frame.acquired = acquired;
                frame.targets = vec![crate::flow::decision::ResolutionTarget {
                    target: crate::state::game_object::Target::Permanent(target),
                    requirement: 0,
                    legal: true,
                    division: 0,
                }];
                game.run_frame(frame);
            };
        let linked_exiles = |game: &Game, acquired: Option<GrantKey>| -> Vec<ObjectId> {
            let mut frame = EffectFrame::new(PlayerId(0), vec![]);
            frame.bind_source(Some(koh_obj), Some(koh_obj));
            frame.acquired = acquired;
            let source = game
                .linked_ability_source(&frame)
                .expect("ability carries linked source");
            game.state.exiled_with(source).collect()
        };

        // Step 1: Koh's printed ability (`acquired: None`) exiles `victim_a` under `AbilitySet::Printed(koh_def)`.
        exile_with_grant(&mut game, victim_a, None);
        assert_eq!(game.state.exile_links.len(), 1);
        let exiled_a = game.state.exile_links[0].exiled_object;
        assert_eq!(
            game.state.exile_links[0].ability_set,
            AbilitySet::Printed(koh_def)
        );

        // Step 2: Two separate Layer-6 grants receive distinct `GrantKey`s.
        let affected_koh = game.affected_permanent(koh).unwrap();
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_koh],
            Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                effects: vec![Effect::return_to_hand(ObjectSelector::ExiledWithSource)],
                ..Default::default()
            })),
            EffectDuration::Indefinite,
        );
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected_koh],
            Modification::GrantTriggered(Box::new(Ability::Triggered {
                condition: TriggerCondition::EntersTheBattlefield {
                    subject: TriggerSubject::This,
                    per: managym_state::ability::Per::Object,
                },
                intervening_if: None,
                program: vec![Effect::MayCast(Box::new(CastWindow {
                    predicate: CardPredicate::creature(),
                    ..CastWindow::new(CastFrom::ExiledWithSource {
                        owner: crate::state::ability::Actor::You,
                    })
                }))]
                .into(),
            })),
            EffectDuration::Indefinite,
        );
        let view = game.characteristics(koh);
        assert_eq!(view.activated_abilities.first().unwrap().acquired, None);
        let grant_a = view
            .activated_abilities
            .last()
            .unwrap()
            .acquired
            .expect("granted activated ability carries GrantKey")
            .key;
        let grant_b = view
            .triggered_abilities
            .last()
            .unwrap()
            .acquired
            .expect("granted triggered ability carries GrantKey")
            .key;
        assert_ne!(grant_a, grant_b);

        // Neither separate grant can read Koh's printed exile.
        assert!(linked_exiles(&game, Some(grant_a)).is_empty());
        assert!(linked_exiles(&game, Some(grant_b)).is_empty());

        // An exile under `grant_a` pairs with `grant_a`, never with printed or `grant_b`.
        exile_with_grant(&mut game, victim_b, Some(grant_a));
        let exiled_b = game.state.exile_links[1].exiled_object;
        assert_eq!(
            game.state.exile_links[1].ability_set,
            AbilitySet::Acquired(grant_a)
        );
        assert_eq!(linked_exiles(&game, Some(grant_a)), vec![exiled_b]);
        assert!(linked_exiles(&game, Some(grant_b)).is_empty());
        assert_eq!(linked_exiles(&game, None), vec![exiled_a]);

        // Step 3: CR 607.5 — one `HasAbilitiesOfSource` (Koh inheriting Boiling Rock Rioter)
        // assigns the SAME `GrantKey` to both the inherited activated ability and the
        // inherited attack trigger, so they pair with each other.
        let rioter_def = crate::cards::content_pack::default_content_pack()
            .definition_id("Boiling Rock Rioter")
            .unwrap();
        let t1 = game.state.id_gen_mut().next_timestamp();
        game.state
            .effects
            .push(crate::state::effect::ContinuousEffect {
                timestamp: t1,
                source: Some(rioter_def),
                controller: PlayerId(0),
                affected: affected_koh,
                modification: Modification::HasAbilitiesOfSource,
                duration: EffectDuration::Indefinite,
                source_object: None,
            });
        let view = game.characteristics(koh);
        let rioter_activated = view
            .activated_abilities
            .last()
            .unwrap()
            .acquired
            .expect("inherited activated ability grant")
            .key;
        let rioter_triggered = view
            .triggered_abilities
            .last()
            .unwrap()
            .acquired
            .expect("inherited triggered ability grant")
            .key;
        assert_eq!(
            rioter_activated, rioter_triggered,
            "CR 607.5: abilities acquired together through one effect share a GrantKey"
        );
        exile_with_grant(&mut game, victim_c, Some(rioter_activated));
        let exiled_c = game.state.exile_links[2].exiled_object;
        assert_eq!(linked_exiles(&game, Some(rioter_triggered)), vec![exiled_c]);
        assert_eq!(linked_exiles(&game, None), vec![exiled_a]);

        // Step 4: CR 607.5 — Koh re-choosing Boiling Rock Rioter is a NEW acquiring effect
        // with a new timestamp; it replaces the previous inherited set (no duplicate
        // abilities) and cannot reach exiles from the earlier grant.
        let activated_count_before = view.activated_abilities.len();
        let triggered_count_before = view.triggered_abilities.len();
        let t2 = game.state.id_gen_mut().next_timestamp();
        game.state
            .effects
            .push(crate::state::effect::ContinuousEffect {
                timestamp: t2,
                source: Some(rioter_def),
                controller: PlayerId(0),
                affected: affected_koh,
                modification: Modification::HasAbilitiesOfSource,
                duration: EffectDuration::Indefinite,
                source_object: None,
            });
        let view = game.characteristics(koh);
        assert_eq!(
            view.activated_abilities.len(),
            activated_count_before,
            "re-choosing replaces the prior HasAbilitiesOfSource without duplicating abilities"
        );
        assert_eq!(
            view.triggered_abilities.len(),
            triggered_count_before,
            "re-choosing replaces the prior HasAbilitiesOfSource without duplicating triggers"
        );
        let rechosen = view
            .triggered_abilities
            .last()
            .unwrap()
            .acquired
            .expect("re-chosen inherited trigger grant")
            .key;
        assert_ne!(rechosen, rioter_activated);
        assert!(
            linked_exiles(&game, Some(rechosen)).is_empty(),
            "CR 607.5: a new acquiring effect cannot pair with exiles from an earlier grant"
        );

        // Step 5: `AttachedHas` binds its attachment provenance to the acquiring effect.
        let aura = game
            .scenario_force_battlefield(PlayerId(0), "Gray Ogre", false)
            .unwrap();
        let aura_obj = game.permanent_object(aura).unwrap();
        game.state[aura_obj].statics =
            vec![StaticAbility::AttachedHas(ActivatedAbilityDefinition {
                effects: vec![Effect::gain_life(1)],
                ..Default::default()
            })];
        game.state.permanents[aura].as_mut().unwrap().attached_to = Some(
            crate::state::game_object::AttachmentTarget::Permanent(koh_obj),
        );

        let view = game.characteristics(koh);
        let grant = view
            .activated_abilities
            .iter()
            .filter_map(|ability| ability.acquired)
            .find(|grant| grant.attachment.is_some())
            .expect("AttachedHas grants an activated ability");
        let attachment = grant.attachment.unwrap();
        assert_eq!(grant.key.grantor(), Some(aura));
        assert_eq!(attachment.grantor, aura_obj);
        assert_eq!(attachment.index, 0);

        // Printed EffectFrame omits `acquired` from canonical state serialization.
        let printed_frame = EffectFrame::new(PlayerId(0), Vec::new());
        let printed_json = serde_json::to_value(&printed_frame).unwrap();
        assert!(printed_json.get("acquired").is_none());
        assert!(printed_json.get("ability_set").is_none());
    }
}
