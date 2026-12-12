use super::history_reads::PlayerHistoryFact;
use crate::state::ability::{
    AbilitySet, EntersUnder, InlineTrigger, ObjectClause, Program, TriggerCarrier,
};
use crate::state::permanent::ValueChoice;
use crate::state::permission::{PlayDuration, PlayTerms};
// resolution.rs
// Resolving stack objects. Effects execute through an EffectFrame so a
// resolution can suspend on a mid-resolution decision (see decision.rs).

use rand::{seq::SliceRandom, Rng};
use std::{borrow::Cow, collections::BTreeSet, sync::Arc};

use crate::{
    cards::content_pack::default_content_pack,
    flow::{
        cast_permission::{FaceDownViewer, PlayGrant},
        decision::{
            reads_power_or_toughness, CastOffer, Decision, DepartedPt, EffectFrame,
            FrameCompletion, Leftover, OfferedCards, ResolutionTarget, SelectionDomain,
            SelectionOrigin, SelectionWalk, TargetIteration,
        },
        event::GameEvent,
        game::Game,
        payment::{CostComponent, PaymentProgress},
        proposed_event::{
            CounterProvenance, DiscardCause, EntryFace, EventBatch, EventBinding, EventCause,
            LibraryDeparture, ProposedDamageTarget, ProposedEvent, TokenSource, ZoneEntry,
        },
        statics::{Asker, Characteristics, LayerBoard},
        trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent},
        value::{bind_departed_source, evaluate_value, TriggeringContext, ValueEnv},
    },
    state::{
        ability::{
            effect_target_requirements, Ability, Actor, Aggregate, AttachHost, BoundController,
            CastFrom, CastManaValue, CastWindow, CompareOp, Condition, CopyTargets, DelayedEvent,
            DelayedExpiry, DelayedFrequency, Effect, EffectValue, Except, ExileStop, ExileViewer,
            HistoryTurn, LibraryEnd, LinkedChooser, LinkedExile, ObjectProperty, ObjectSelector,
            PlayerSelector, PropertyValue, TargetClauseRef, TargetRequirement, TargetSpec,
            TargetsTogether, TriggerCondition, TriggerRule, TurnStep, ValueNeeds,
        },
        binding::ZoneSelection,
        card::{
            CardDefId, CardType, CardTypes, DamageSource, Keyword, PrintedCharacteristics,
            ReplacementEffect, SourceQuality, StaticAbility,
        },
        effect::{Affected, CopyException, EffectDuration, Modification},
        game_object::{
            AbilitySource, AttachmentTarget, CopiableValues, Object, ObjectId, ObjectKind,
            PermanentId, PermanentLki, PlayerId, PublicId, Target,
        },
        mana::{Color, ManaCost},
        payment::{How, PaymentReceipt, Toward},
        permanent::{CounterKind, Counters},
        predicate::{CardPredicate, SourceRelation},
        stack_object::{
            ActivatedAbilityOnStack, CopiableSpell, Departed, SpellOnStack, StackObject,
            TriggeredAbilityOnStack,
        },
        subtype::{subtype_corresponds_to, CreatureTypes, SubtypeSet},
        zone::ZoneType,
    },
};

impl EffectFrame {
    /// A program-less frame carrying only what a delayed trigger captured, so
    /// its intervening-if reads `Remembered` when it would trigger (CR 603.4).
    pub(crate) fn for_delayed_check(trigger: &DelayedTrigger) -> Self {
        Self {
            remembered: trigger.remembered.clone(),
            source_identity: Some(trigger.source_identity),
            ..Self::for_stack(trigger.controller, Vec::new(), Vec::new())
        }
    }

    /// Lower the placed program's clauses using the same order as its target
    /// requirements. Retargeting and copying keep those requirement indices.
    /// A clause with no effects only declares its target: it leaves the cursor
    /// alone, so later instructions read the first clause as "it".
    fn for_stack(
        controller: PlayerId,
        effects: Vec<Effect>,
        targets: Vec<ResolutionTarget>,
    ) -> Self {
        // Clause-free programs run as passed, without a second vector.
        let program = if effects
            .iter()
            .any(|effect| matches!(effect, Effect::TargetClause { .. }))
        {
            let mut bound = Vec::new();
            let mut index = 0;
            for effect in effects {
                match effect {
                    Effect::TargetClause { effects, .. } => {
                        if !effects.is_empty() {
                            bound.push(Effect::SelectTargetRequirement { index });
                        }
                        index += 1;
                        bound.extend(effects);
                    }
                    effect => bound.push(effect),
                }
            }
            bound
        } else {
            effects
        };
        Self {
            targets,
            ..Self::new(controller, program)
        }
    }
}

/// Characteristics of the spell or ability source, with its decision's
/// controller. An ability keeps its controller even if its source changes hands.
/// Stored as compact bitmasks so target legality checks never allocate.
/// One value answers every protection and hexproof-from quality (CR 702.16:
/// damage, enchanting or equipping, blocking and targeting alike).
#[derive(Clone, Copy)]
pub(crate) struct TargetingSource {
    pub(super) controller: PlayerId,
    colors: u8,
    types: u16,
    subtypes: SubtypeSet,
    /// The source is an ability, not a spell (CR 115.9, 113.3).
    from_ability: bool,
}

#[inline]
const fn card_type_bit(card_type: CardType) -> u16 {
    1u16 << (card_type as u8)
}

fn types_mask(types: &CardTypes) -> u16 {
    types
        .types
        .iter()
        .fold(0u16, |mask, &card_type| mask | card_type_bit(card_type))
}

impl TargetingSource {
    fn from_face(controller: PlayerId, face: &PrintedCharacteristics, colors: u8) -> Self {
        Self {
            controller,
            colors,
            types: types_mask(&face.types),
            subtypes: SubtypeSet::new(&face.subtypes, face.has_all_creature_types()),
            from_ability: false,
        }
    }

    /// A permanent's characteristics after continuous effects.
    pub(super) fn layered(controller: PlayerId, view: &Characteristics) -> Self {
        Self {
            controller,
            colors: Color::bits(&view.colors),
            types: types_mask(&view.types),
            subtypes: SubtypeSet::new(&view.subtypes, view.has_all_creature_types()),
            from_ability: false,
        }
    }

    fn from_lki(controller: PlayerId, lki: &PermanentLki) -> Self {
        let facts = &lki.battlefield;
        Self {
            controller,
            colors: Color::bits(&facts.colors),
            types: types_mask(&facts.types),
            subtypes: SubtypeSet::new(
                &facts.subtypes,
                lki.creature_types.is_all() && facts.types.has_creature_subtypes(),
            ),
            from_ability: false,
        }
    }

    /// Whether `ability` is protection from this source for a permanent
    /// `protected` controls (CR 702.16a, 702.16k).
    pub(super) fn is_warded_off_by(&self, ability: &StaticAbility, protected: PlayerId) -> bool {
        ability.protects_from(|quality| match quality {
            SourceQuality::Opponents => self.controller != protected,
            quality => self.matches(quality),
        })
    }

    #[inline]
    pub(super) fn matches(&self, quality: SourceQuality) -> bool {
        matches_source_quality(
            quality,
            self.colors,
            |kind| self.types & card_type_bit(kind) != 0,
            |subtype| self.subtypes.contains(subtype),
        )
    }
}

pub(crate) fn matches_source_quality(
    quality: SourceQuality,
    colors: u8,
    has_type: impl FnOnce(CardType) -> bool,
    has_subtype: impl FnOnce(&str) -> bool,
) -> bool {
    match quality {
        SourceQuality::Everything => true,
        SourceQuality::ChosenColor => false,
        // A relation between controllers, never a characteristic.
        SourceQuality::Opponents => false,
        SourceQuality::Monocolored => colors.count_ones() == 1,
        SourceQuality::Color(Color::Colorless) => colors == 0,
        SourceQuality::Color(color) => colors & color.bit() != 0,
        SourceQuality::CardType(kind) => has_type(kind),
        SourceQuality::Subtype(subtype) => has_subtype(subtype),
    }
}

/// Stack abilities own their face through an immutable catalog row or an
/// appearance-specific snapshot (CR 113.7a).
pub(crate) fn stacked_trigger_face(
    trigger: &TriggeredAbilityOnStack,
) -> Option<&PrintedCharacteristics> {
    trigger.source_face.as_deref().or_else(|| {
        Some(
            &default_content_pack()
                .definition(trigger.source_definition_id?)
                .expect("captured trigger face")
                .printed,
        )
    })
}

pub(crate) fn stacked_trigger_rule(trigger: &TriggeredAbilityOnStack) -> TriggerRule<'_> {
    match &trigger.inline {
        Some(inline) => inline.rule(),
        None => stacked_trigger_face(trigger)
            .expect("a printed trigger has a source face")
            .abilities[trigger.ability_index]
            .trigger_rule(),
    }
}

/// The program a catalog join and the projected mode cannot recover.
pub(crate) fn stacked_trigger_program(
    trigger: &TriggeredAbilityOnStack,
) -> Option<crate::state::ability::TriggerRuleBody> {
    let rule = stacked_trigger_rule(trigger);
    let modes = Some(trigger.chosen_modes.as_slice());
    stacked_trigger_needs_program(trigger, rule).then(|| rule.shown(modes))
}

fn stacked_trigger_needs_program(trigger: &TriggeredAbilityOnStack, rule: TriggerRule<'_>) -> bool {
    trigger.program
        || catalog_join_misses(
            rule,
            trigger.inherited_from.or_else(|| {
                trigger
                    .inline
                    .is_none()
                    .then_some(trigger.source_definition_id)
                    .flatten()
            }),
            trigger.ability_index,
            Some(&trigger.chosen_modes),
        )
}

/// An inherited trigger joins its donor's slot, while a printed trigger joins
/// its source's slot. A catalog grant without either uses its existing grant
/// projection. When modes are unchosen, the whole catalog rule is visible.
pub(crate) fn catalog_join_misses(
    rule: TriggerRule<'_>,
    definition: Option<CardDefId>,
    index: usize,
    chosen_modes: Option<&[usize]>,
) -> bool {
    if rule.modes().is_some() && chosen_modes.is_some_and(|modes| modes.len() != 1) {
        return true;
    }
    definition.is_some_and(|definition| {
        default_content_pack()
            .definition(definition)
            .and_then(|row| row.abilities.get(index))
            .is_none_or(|ability| ability.trigger_rule() != rule)
    })
}

/// The live board supplies static reads. Spell pricing binds the selected
/// face, and resolution binds the frame and its instruction results.
pub(super) struct GameValueEnv<'a> {
    game: &'a Game,
    controller: PlayerId,
    source: Option<ObjectId>,
    triggering: Option<TriggeringContext>,
    frame: Option<&'a EffectFrame>,
    slot: Option<ResolutionTarget>,
    asker: Asker<'a>,
    affected_printing: Option<&'a PrintedCharacteristics>,
    affected_object: Option<ObjectId>,
    cast_spell: Option<&'a PrintedCharacteristics>,
}

impl<'a> GameValueEnv<'a> {
    pub(super) fn bound(
        game: &'a Game,
        controller: PlayerId,
        source: Option<ObjectId>,
        triggering: Option<TriggeringContext>,
    ) -> Self {
        Self {
            game,
            controller,
            source,
            triggering,
            frame: None,
            slot: None,
            asker: Asker::if_present(source),
            affected_printing: None,
            affected_object: None,
            cast_spell: None,
        }
    }

    pub(super) fn resolving(game: &'a Game, frame: &'a EffectFrame) -> Self {
        Self {
            game,
            controller: frame.controller,
            source: frame.source_ref(),
            triggering: Some(TriggeringContext(frame.context)),
            frame: Some(frame),
            slot: None,
            asker: Asker::Frame(frame),
            affected_printing: None,
            affected_object: None,
            cast_spell: None,
        }
    }

    fn affected_printing(&self) -> Option<(&PrintedCharacteristics, u8)> {
        let printing = self.affected_printing?;
        let mana_value = printing
            .mana_cost
            .as_ref()
            .map_or(0, |cost| cost.mana_value);
        Some((printing, mana_value))
    }

    fn matches_affected(
        &self,
        of: &ObjectSelector,
        printing: &PrintedCharacteristics,
        mana_value: u8,
    ) -> bool {
        super::value::matches_selection(of, &|predicate| {
            predicate.matches_printing_with_source(
                printing,
                ObjectKind::Card,
                mana_value,
                (printing.power.unwrap_or(0), printing.toughness.unwrap_or(0)),
                None,
                false,
                None,
                0,
            )
        })
    }

    fn matches_affected_object(&self, of: &ObjectSelector, object: ObjectId) -> bool {
        super::value::matches_selection(of, &|predicate| self.matches(object, predicate))
    }

    fn source_permanent(&self) -> Option<PermanentId> {
        self.source
            .and_then(|object| self.game.lookup_current_permanent(object).ok())
    }

    fn matches(&self, object: ObjectId, predicate: &CardPredicate) -> bool {
        self.game
            .recorded_object_matches_predicate(object, predicate, self.asker)
    }

    /// Departures use their battlefield LKI. An arrival of the same card
    /// (or either part of a meld) does not supply a second object.
    fn for_each_moved(
        &self,
        of: &ObjectSelector,
        mut visit: impl FnMut(ObjectId, Option<&PermanentLki>),
    ) -> Option<()> {
        let frame = self.frame?;
        let mut departed_slots = std::collections::BTreeSet::new();
        for lki in frame
            .moved_from
            .iter()
            .filter_map(|departure| self.game.object_lki(departure.object))
        {
            departed_slots.insert(lki.object.slot());
            if let Some(partner) = lki.meld_partner {
                departed_slots.insert(partner.slot());
            }
            if super::value::matches_selection(of, &|predicate| {
                self.game.lki_matches_predicate(lki, predicate, self.asker)
            }) {
                visit(lki.object, Some(lki));
            }
        }
        for object in frame
            .moved
            .iter()
            .filter_map(|id| self.game.state.live(*id))
        {
            if !departed_slots.contains(&object.slot())
                && super::value::matches_selection(of, &|predicate| self.matches(object, predicate))
            {
                visit(object, None);
            }
        }
        Some(())
    }

    pub(super) fn for_each_object(
        &self,
        of: &ObjectSelector,
        mut visit: impl FnMut(ObjectId, Option<(PermanentId, &super::statics::Characteristics)>),
    ) -> Option<()> {
        let game = self.game;
        let base = super::value::selector_base(of);
        let mut visit = |object, view: Option<(PermanentId, &super::statics::Characteristics)>| {
            if super::value::matches_selection(of, &|predicate| self.matches(object, predicate)) {
                visit(object, view);
            }
        };
        let frame = self.frame;
        match base {
            ObjectSelector::Affected => return None,
            ObjectSelector::Attached => {
                let attached = if let Some(frame) = frame {
                    game.frame_attached(frame)
                } else {
                    self.source_permanent()
                        .and_then(|source| game.attached_permanent(source))
                };
                attached
                    .and_then(|id| game.permanent_object(id))
                    .into_iter()
                    .for_each(|object| visit(object, None));
            }
            ObjectSelector::This if frame.is_none() => {
                self.source
                    .and_then(|object| game.live_source_object(object))
                    .into_iter()
                    .for_each(|object| visit(object, None));
            }
            ObjectSelector::Triggering if frame.is_none() => {
                game.select_triggering(self.triggering.and_then(|context| context.0))
                    .into_iter()
                    .for_each(|object| visit(object, None));
            }
            ObjectSelector::Each {
                clause,
                controller: bound,
                except,
                max_mana_value,
                exact_mana_value,
                max_toughness,
            } => {
                debug_assert!(clause.only_batch_zones());
                let controller = self.controller;
                let seats = match bound {
                    None => [true; 2],
                    Some(BoundController::TargetPlayer) => {
                        let target = game.present_primary_target(frame?);
                        [PlayerId(0), PlayerId(1)].map(|seat| target == Some(Target::Player(seat)))
                    }
                    Some(BoundController::ChosenPlayer) => {
                        let chosen = self
                            .source
                            .and_then(|source| game.state.permanent_of(source))
                            .and_then(|id| game.live_permanent(id).chosen_opponent());
                        [PlayerId(0), PlayerId(1)].map(|seat| chosen == Some(seat))
                    }
                    Some(BoundController::DamagedBySourceInCombat) => {
                        let mut seats = [false; 2];
                        if let Some(source) = frame?.source() {
                            for seat in game.state.turn.combat_players(source) {
                                seats[seat.0] = true;
                            }
                        }
                        seats
                    }
                };
                let except = except.as_ref();
                if frame.is_none()
                    && !matches!(
                        except,
                        None | Some(Except::This | Except::Triggering | Except::Matching { .. })
                    )
                {
                    return None;
                }
                let excluded = frame.map(|frame| game.excluded_objects(except, frame));
                let excluded_triggering = match except {
                    Some(Except::Triggering) if frame.is_none() => self
                        .triggering
                        .and_then(|context| context.0)
                        .and_then(|target| game.target_object(target)),
                    _ => None,
                };
                let exact = exact_mana_value
                    .as_ref()
                    .map(|value| evaluate_value(self, value));
                let max = max_mana_value
                    .as_ref()
                    .map(|value| evaluate_value(self, value));
                let toughness = max_toughness
                    .as_ref()
                    .map(|value| evaluate_value(self, value));
                let is_excluded = |object| {
                    excluded_triggering == Some(object)
                        || (matches!(except, Some(Except::This)) && self.source == Some(object))
                        || excluded
                            .as_ref()
                            .is_some_and(|ids| ids.clone().any(|id| id == object))
                };
                let permanents = clause
                    .battlefield_seats(controller)
                    .filter(|seat| seats[seat.0])
                    .flat_map(|seat| game.iter_battlefield_permanents(seat));
                let mut board = None;
                for id in permanents {
                    let permanent = game.live_permanent(id);
                    let object = permanent.object;
                    if is_excluded(object)
                        || matches!(except, Some(Except::Matching { whose, predicate })
                            if whose.matches(controller, permanent.controller, || Some(game.state[object].owner))
                                && self.matches(object, predicate))
                    {
                        continue;
                    }
                    let board = board.get_or_insert_with(|| game.layer_board());
                    if let Some(view) = board.get(id) {
                        if game.permanent_matches_clause_on_board(
                            id, clause, controller, self.asker, board,
                        ) && super::value::matches_mana_value(exact, max, || {
                            game.permanent_mana_value(id)
                        }) && toughness.is_none_or(|limit| view.toughness <= limit)
                        {
                            visit(object, Some((id, view)));
                        }
                    }
                }

                if bound.is_none() {
                    for (zone, owner) in clause.public_zone_seats(controller) {
                        for card in game.state.zone_cards(zone, owner) {
                            let object = game.state.object_of(card);
                            if !is_excluded(object)
                                && clause
                                    .zone_predicates(zone, controller, owner)
                                    .any(|predicate| self.matches(object, predicate))
                                && super::value::matches_mana_value(exact, max, || {
                                    i32::from(game.object_mana_value(object))
                                })
                                && toughness.is_none_or(|limit| {
                                    matches!(
                                        game.card_property(object, ObjectProperty::Toughness),
                                        Some(PropertyValue::Number(value)) if value <= limit
                                    )
                                })
                            {
                                visit(object, None);
                            }
                        }
                    }
                }
            }
            ObjectSelector::AttachedTo(hosts) if frame.is_none() => {
                // Every attachment of the permanents `hosts` names: "another
                // creature you control with a Communicator attached".
                let mut named = Vec::new();
                let collect: &mut dyn FnMut(
                    ObjectId,
                    Option<(PermanentId, &super::statics::Characteristics)>,
                ) = &mut |object, _| named.push(object);
                self.for_each_object(hosts, collect)?;
                for host in named
                    .into_iter()
                    .filter_map(|host| game.state.permanent_of(host))
                {
                    game.attachments(host)
                        .filter_map(|id| game.permanent_object(id))
                        .for_each(|object| visit(object, None));
                }
            }
            ObjectSelector::Zone(zone) => {
                game.state
                    .zones
                    .zone_objects(*zone, self.controller)
                    .iter()
                    .copied()
                    .filter(|object| game.state.card_of(*object).is_some())
                    .for_each(|object| visit(object, None));
            }
            _ => game
                .select(base, frame?)
                .into_iter()
                .for_each(|object| visit(object, None)),
        }
        Some(())
    }
}

impl ValueEnv for GameValueEnv<'_> {
    fn bindings(&self) -> ValueNeeds {
        if self.frame.is_some() {
            return if self.affected_object.is_some() {
                ValueNeeds::RESOLUTION.union(ValueNeeds::AFFECTED)
            } else {
                ValueNeeds::RESOLUTION
            };
        }
        ValueNeeds {
            source: self.source.is_some(),
            triggering: self.triggering.is_some(),
            affected: self.affected_printing.is_some() || self.affected_object.is_some(),
            cast_spell: self.cast_spell.is_some(),
            frame: false,
        }
    }

    fn property(
        &self,
        of: &ObjectSelector,
        property: ObjectProperty,
        aggregate: Aggregate,
    ) -> Option<i32> {
        let game = self.game;
        if let Some(predicate) = super::value::color_count_predicate(of, property, aggregate) {
            let colors = game.colors_among_permanents(self.controller, predicate, self.asker);
            return Some(colors.count_ones() as i32);
        }
        let live_or_lki = |object| game.object_property_or_lki(object, property);
        let target = |target| game.target_property(target, property);
        if matches!(super::value::selector_base(of), ObjectSelector::Affected) {
            if let Some(object) = self.affected_object {
                return Some(
                    aggregate.properties(
                        self.matches_affected_object(of, object)
                            .then(|| live_or_lki(object))
                            .flatten()
                            .into_iter(),
                    ),
                );
            }
            let (printing, mana_value) = self.affected_printing()?;
            return Some(
                aggregate.properties(
                    self.matches_affected(of, printing, mana_value)
                        .then(|| {
                            Game::printing_property(
                                printing,
                                property,
                                || mana_value,
                                || (printing.power.unwrap_or(0), printing.toughness.unwrap_or(0)),
                            )
                        })
                        .into_iter(),
                ),
            );
        }
        let property_of = |object| {
            if let Some(id) = game.state.permanent_of(object) {
                Some(game.permanent_property(id, property, || game.layer_view(id)))
            } else {
                game.spell_on_stack(object)
                    .and_then(|_| target(Target::StackSpell(object)))
                    .or_else(|| game.card_property(object, property))
            }
        };
        if *super::value::selector_base(of) == ObjectSelector::Moved {
            return aggregate.read(|add| {
                self.for_each_moved(of, |object, lki| {
                    let value = lki.map_or_else(
                        || property_of(object),
                        |lki| Some(Game::departed_property(lki, property)),
                    );
                    if let Some(value) = value {
                        add(value);
                    }
                })
            });
        }
        match of {
            ObjectSelector::This => {
                let value = match self.asker {
                    Asker::PendingSpell(face) if property == ObjectProperty::Power => Some(
                        PropertyValue::Number(game.printed_power(face, self.controller)),
                    ),
                    _ => self
                        .source
                        .and_then(|source| live_or_lki(source).or_else(|| property_of(source)))
                        .or_else(|| match self.asker {
                            Asker::Source(object) if property == ObjectProperty::Power => {
                                Some(PropertyValue::Number(game.object_pt(object).0))
                            }
                            _ => None,
                        }),
                };
                Some(aggregate.properties(value.into_iter()))
            }
            // The enchanted creature's power, live or last known. A static
            // reads the present host through the general arm below.
            ObjectSelector::Attached if self.frame.is_some() => Some(
                aggregate.properties(
                    game.frame_attached_object(self.frame?)
                        .and_then(live_or_lki)
                        .into_iter(),
                ),
            ),
            ObjectSelector::Triggering => Some(
                aggregate.properties(
                    self.triggering
                        .and_then(|context| context.0)
                        .and_then(target)
                        .into_iter(),
                ),
            ),
            targets @ (ObjectSelector::Target(_)
            | ObjectSelector::Targets
            | ObjectSelector::ClauseTarget(_)
            | ObjectSelector::AllTargets) => {
                let frame = self.frame?;
                // A card still in the graveyard is read live (CR 608.2h).
                let target = |chosen| {
                    matches!(chosen, Target::GraveyardCard(card) if game.state.card_of(card).is_none())
                        .then(|| frame.departed_property(chosen, property))
                        .flatten()
                        .or_else(|| target(chosen))
                };
                // A singular read can vary by recipient within the active clause.
                if let (ObjectSelector::Target(_), Some(slot)) = (
                    targets,
                    self.slot
                        .filter(|slot| slot.requirement == frame.active_requirement),
                ) {
                    return Some(aggregate.properties(target(slot.target).into_iter()));
                }
                Some(
                    aggregate
                        .properties(frame.slots(targets)?.filter_map(|slot| target(slot.target))),
                )
            }
            ObjectSelector::Paid(how) => Some(
                aggregate.properties(
                    self.frame?
                        .spent
                        .referred_as(*how)
                        // A card with no appearance left is still read as it
                        // was where it paid (CR 608.2h).
                        .map(|object| game.paid_appearance(object, *how).unwrap_or(object))
                        .filter_map(|object| {
                            live_or_lki(object)
                                .or_else(|| property_of(object))
                                .or_else(|| game.departed_card_property(object, property))
                        }),
                ),
            ),
            // A remembered permanent that has left is read as it last
            // existed (CR 608.2h): "that creature deals damage equal to its power".
            ObjectSelector::Remembered => Some(aggregate.properties(
                self.frame?.remembered.iter().filter_map(|binding| {
                    live_or_lki(binding.object).or_else(|| property_of(binding.object))
                }),
            )),
            _ => aggregate.read(|add| {
                self.for_each_object(of, |object, view| {
                    let value = if let Some((id, view)) = view {
                        Some(game.permanent_property(id, property, || view))
                    } else {
                        property_of(object)
                    };
                    if let Some(value) = value {
                        add(value);
                    }
                })
            }),
        }
    }

    fn objects(&self, of: &ObjectSelector, zone: Option<ZoneType>) -> Option<i32> {
        if self.affected_printing.is_some() && zone.is_none() {
            if let Some(predicate) = of.as_each_you_control() {
                return Some(self.game.count_battlefield_matching(
                    self.controller,
                    predicate,
                    self.asker,
                ) as i32);
            }
            if let Some((owner, predicate)) = of.as_each_zone_card(ZoneType::Graveyard) {
                return Some(
                    [PlayerId(0), PlayerId(1)]
                        .into_iter()
                        .filter(|&player| owner.includes(self.controller, player))
                        .map(|player| {
                            self.game
                                .count_graveyard_matching(player, predicate, self.asker)
                        })
                        .sum::<usize>() as i32,
                );
            }
        }
        if matches!(of, ObjectSelector::Moved) && zone.is_none() {
            return Some(self.frame?.moved.len() as i32);
        }
        if zone.is_none() && *super::value::selector_base(of) == ObjectSelector::Moved {
            let mut count = 0;
            self.for_each_moved(of, |_, _| count += 1)?;
            return Some(count);
        }
        if matches!(super::value::selector_base(of), ObjectSelector::Affected) {
            if let Some(object) = self.affected_object {
                return Some(i32::from(
                    zone.is_none_or(|zone| self.game.state.zones.zone_of(object) == Some(zone))
                        && self.matches_affected_object(of, object),
                ));
            }
            let (printing, mana_value) = self.affected_printing()?;
            return Some(i32::from(
                zone.is_none() && self.matches_affected(of, printing, mana_value),
            ));
        }
        let mut count = 0;
        self.for_each_object(of, |object, _| {
            if zone.is_none_or(|zone| self.game.state.zones.zone_of(object) == Some(zone)) {
                count += 1;
            }
        })?;
        Some(count)
    }

    fn game(&self) -> &Game {
        self.game
    }

    fn players(&self, who: &PlayerSelector) -> Option<impl Iterator<Item = PlayerId>> {
        self.game
            .players_for_selector(who, self.controller, self.frame)
    }

    fn most_permanents_sharing_name(&self, predicate: &CardPredicate) -> usize {
        self.game.with_layer_board(|board| {
            board.most_permanents_sharing_name(self.game, self.controller, predicate, self.asker)
        })
    }

    fn distinct_permanent_names(&self, predicate: &CardPredicate) -> usize {
        self.game.with_layer_board(|board| {
            board.distinct_permanent_names(
                self.game,
                self.controller,
                predicate,
                self.asker,
                usize::MAX,
            )
        })
    }

    fn entered_permanents(&self, predicate: &CardPredicate, another: bool) -> usize {
        self.game
            .state
            .turn
            .entered_this_turn
            .iter()
            .filter(|&&(object, entered_under)| {
                entered_under == self.controller
                    && !(another && self.source == Some(object))
                    && self
                        .game
                        .recorded_object_matches_predicate(object, predicate, self.asker)
            })
            .count()
    }

    fn attacked_creatures(&self, predicate: &CardPredicate) -> usize {
        let turn = &self.game.state.turn;
        if turn.active_player != self.controller {
            return 0;
        }
        // The default predicate counts every declared attacker, including one
        // that has since left or phased out, without a history lookup.
        if predicate.is_default() {
            return turn.attacks_this_turn.len();
        }
        turn.attacks_this_turn
            .iter()
            .filter(|&&(object, _)| {
                self.game
                    .recorded_object_matches_predicate(object, predicate, self.asker)
            })
            .count()
    }

    fn atom(&self, value: &EffectValue) -> Option<i32> {
        if matches!(value, EffectValue::SharedCardTypesWithExiledWithSource) {
            let spell = self.cast_spell?;
            let linked = self.game.linked_to_printed(self.source?);
            let exiled = self.game.linked_exiled_card_types(linked);
            return Some(spell.types.types.intersection(&exiled.types).count() as i32);
        }
        if let EffectValue::ManaSpentToCast { .. } | EffectValue::ColorsSpentToCast = value {
            return Some(match self.frame {
                Some(frame) => spent_to_cast(&frame.spent, value),
                None => self.game.source_spent_to_cast(self.source?, value),
            });
        }
        let frame = self.frame?;
        Some(match value {
            EffectValue::X => frame.x,
            EffectValue::ChosenNumber => match frame.chosen_value.as_deref() {
                Some(crate::state::permanent::ValueChoice::Number(number)) => {
                    i32::try_from(*number).unwrap_or(i32::MAX)
                }
                _ => 0,
            },
            EffectValue::TriggeringAmount => frame.triggering_amount,
            EffectValue::ExcessDamage => frame.excess_damage,
            EffectValue::LifeLostThisWay => frame.life_lost,
            EffectValue::CardsDrawnThisWay => frame.cards_drawn,
            EffectValue::CountersRemovedThisWay => frame.counters_removed,
            EffectValue::CountersMovedThisWay => frame.counters_moved,
            EffectValue::CoinsHeads => frame.heads,
            EffectValue::DieResult => frame.die_result,
            EffectValue::CounteredThisWay => frame.countered,
            EffectValue::StationAmount => frame
                .spent
                .contributed(How::Tapped, Toward::Station)
                .next()
                .map_or(0, |object| self.game.station_amount(object)),
            EffectValue::ManaSpentToCast { .. } | EffectValue::ColorsSpentToCast => 0,
            EffectValue::TargetDivision => self
                .slot
                .or_else(|| frame.active_targets().next())
                .map_or(0, |slot| slot.division),
            EffectValue::SpellsCastBeforeTriggering { who, spells } => {
                let turn = &self.game.state.turn;
                let Some(this) = (match frame.context {
                    Some(Target::StackSpell(spell)) => turn.cast_of(spell),
                    _ => None,
                }) else {
                    return Some(0);
                };
                let seats = [PlayerId(0), PlayerId(1)]
                    .into_iter()
                    .filter(|&seat| who.includes(frame.controller, seat));
                // A referee's unidentified casts are some spell of unknown kind.
                let unidentified = if **spells == CardPredicate::default() {
                    seats
                        .clone()
                        .map(|seat| turn.casts.unidentified[seat.0])
                        .sum::<u32>() as i32
                } else {
                    0
                };
                unidentified
                    + seats
                        .flat_map(|seat| turn.casts_for(seat, HistoryTurn::ThisTurn))
                        .filter(|cast| {
                            cast.ordinal < this.ordinal
                                && self
                                    .game
                                    .recorded_cast_matches_predicate(**cast, spells, self.asker)
                        })
                        .count() as i32
            }
            _ => return None,
        })
    }
}

fn select_union<T: PartialEq>(
    members: &[ObjectSelector],
    select: impl FnMut(&ObjectSelector) -> Vec<T>,
) -> Vec<T> {
    let mut selected = Vec::new();
    for value in members.iter().flat_map(select) {
        if !selected.contains(&value) {
            selected.push(value);
        }
    }
    selected
}

impl Game {
    pub(super) fn face_targeting_source(
        &self,
        controller: PlayerId,
        face: &PrintedCharacteristics,
    ) -> TargetingSource {
        TargetingSource::from_face(
            controller,
            face,
            face.color_bits() | self.global_added_colors(),
        )
    }

    pub(super) fn targeting_source(
        &self,
        controller: PlayerId,
        source: ObjectId,
    ) -> TargetingSource {
        let ability = |source: TargetingSource| TargetingSource {
            from_ability: true,
            ..source
        };
        if let Some(id) = self.state.permanent_of(source) {
            ability(TargetingSource::layered(controller, &self.layer_view(id)))
        } else if let Some(lki) = self.object_lki(source) {
            ability(TargetingSource::from_lki(controller, lki))
        } else if let Some(spell) = self.state.spell_lki.get(&source) {
            let printing = self.recorded_spell_printing(source, spell.profile);
            TargetingSource::from_face(controller, printing, Color::bits(&spell.colors))
        } else {
            ability(self.face_targeting_source(controller, self.state.source_base(source).1))
        }
    }

    /// Protection on a permanent applies to damage, enchant/equip, blocks,
    /// and targeting alike. Resolve source qualities only for a protected object.
    pub(super) fn protected_from(&self, permanent: PermanentId, source: &TargetingSource) -> bool {
        let protected = self.state.permanents[permanent]
            .as_ref()
            .expect("live protected permanent")
            .controller;
        self.layer_view(permanent)
            .static_abilities
            .iter()
            .any(|ability| source.is_warded_off_by(ability, protected))
    }

    pub(super) fn protected_from_permanent(
        &self,
        recipient: PermanentId,
        source: PermanentId,
    ) -> bool {
        let controller = self.state.permanents[source]
            .as_ref()
            .expect("live protection source")
            .controller;
        let source = TargetingSource::layered(controller, &self.layer_view(source));
        self.protected_from(recipient, &source)
    }

    pub(crate) fn permanent_power_or_lki(&self, object: ObjectId) -> Option<i32> {
        self.object_property_or_lki(object, ObjectProperty::Power)
            .map(PropertyValue::count)
    }

    fn object_property_or_lki(
        &self,
        object: ObjectId,
        property: ObjectProperty,
    ) -> Option<PropertyValue> {
        self.state
            .permanent_of(object)
            .map(|id| self.permanent_property(id, property, || self.layer_view(id)))
            .or_else(|| {
                self.object_lki(object)
                    .map(|lki| Self::departed_property(lki, property))
            })
    }

    /// A target permanent's or spell's property as it is, or as it last
    /// existed (CR 608.2h). A spell's power and toughness are not read.
    fn target_property(&self, target: Target, property: ObjectProperty) -> Option<PropertyValue> {
        match target {
            Target::Permanent(id) => self.with_permanent_or_lki(
                id,
                |_| self.permanent_property(id, property, || self.layer_view(id)),
                |lki| Self::departed_property(lki, property),
            ),
            Target::StackSpell(object) => {
                let spell = self.spell_info(object)?;
                match property {
                    ObjectProperty::ManaValue => {
                        Some(PropertyValue::Number(i32::from(spell.mana_value)))
                    }
                    ObjectProperty::AnnouncedX => Some(PropertyValue::Number(i32::from(spell.x))),
                    ObjectProperty::ManaSpent => {
                        Some(PropertyValue::Number(i32::from(spell.spent.total())))
                    }
                    ObjectProperty::ColorsSpent => {
                        Some(PropertyValue::Number(i32::from(spell.spent.colors())))
                    }
                    ObjectProperty::ManaSymbols(color) => {
                        Some(PropertyValue::Number(Self::symbols_in(
                            &self
                                .recorded_spell_printing(object, spell.profile)
                                .mana_cost,
                            color,
                        )))
                    }
                    ObjectProperty::Colors => Some(PropertyValue::colors(&spell.colors)),
                    ObjectProperty::CardTypes => Some(PropertyValue::card_types(
                        &self.recorded_spell_printing(object, spell.profile).types,
                    )),
                    ObjectProperty::Keywords(listed) => Some(PropertyValue::keywords(
                        self.recorded_spell_printing(object, spell.profile).keywords,
                        listed,
                    )),
                    _ => None,
                }
            }
            Target::GraveyardCard(object) | Target::ExiledCard(object) => {
                self.card_property(object, property).or_else(|| {
                    // CR 608.2h: a card that already left the graveyard during this
                    // resolution (e.g. Reanimate) is read by its graveyard printed
                    // characteristics (X = 0, ignoring any battlefield copy state).
                    let (_, printed) = self.state.objects.retained_base(object)?;
                    Some(Self::printing_property(
                        printed,
                        property,
                        || printed.mana_cost.as_ref().map_or(0, |cost| cost.mana_value),
                        || (printed.power.unwrap_or(0), printed.toughness.unwrap_or(0)),
                    ))
                })
            }
            _ => None,
        }
    }

    pub(super) fn permanent_property<
        V: std::ops::Deref<Target = super::statics::Characteristics>,
    >(
        &self,
        id: PermanentId,
        property: ObjectProperty,
        view: impl FnOnce() -> V,
    ) -> PropertyValue {
        match property {
            ObjectProperty::Power => PropertyValue::Number(view().power),
            ObjectProperty::Toughness => PropertyValue::Number(view().toughness),
            ObjectProperty::ManaValue => PropertyValue::Number(self.permanent_mana_value(id)),
            ObjectProperty::AnnouncedX
            | ObjectProperty::ManaSpent
            | ObjectProperty::ColorsSpent => PropertyValue::Number(0),
            ObjectProperty::ManaSymbols(color) => PropertyValue::Number(Self::symbols_in(
                &self
                    .copiable_printed(self.live_permanent(id).object)
                    .mana_cost,
                color,
            )),
            ObjectProperty::CardTypes => PropertyValue::card_types(&view().types),
            ObjectProperty::Keywords(listed) => {
                let view = view();
                PropertyValue::keywords(view.keyword_abilities(&view.static_abilities), listed)
            }
            ObjectProperty::Colors => PropertyValue::colors(&view().colors),
            ObjectProperty::BasicLandTypes => PropertyValue::basic_land_types(&view().subtypes),
            ObjectProperty::Subtypes(category) => {
                let view = view();
                PropertyValue::subtypes(category, &view.subtypes, view.has_all_creature_types())
            }
            ObjectProperty::Counters(kind) => PropertyValue::Number(
                self.state.permanents[id]
                    .as_ref()
                    .map_or(0, |permanent| permanent.counter_count(kind)),
            ),
            ObjectProperty::TotalCounters => PropertyValue::Number(
                self.state.permanents[id]
                    .as_ref()
                    .map_or(0, |permanent| permanent.counters.total()),
            ),
            ObjectProperty::CounterKinds => PropertyValue::counter_kinds(
                &self.state.permanents[id]
                    .as_ref()
                    .expect("a selected permanent exists")
                    .counters,
            ),
        }
    }

    fn symbols_in(cost: &Option<ManaCost>, color: Color) -> i32 {
        cost.as_ref()
            .map_or(0, |cost| cost.symbols_of(&BTreeSet::from([color])) as i32)
    }

    fn departed_property(lki: &PermanentLki, property: ObjectProperty) -> PropertyValue {
        match property {
            ObjectProperty::Power => PropertyValue::Number(lki.power),
            ObjectProperty::Toughness => PropertyValue::Number(lki.toughness),
            ObjectProperty::ManaValue => {
                PropertyValue::Number(i32::from(lki.battlefield.mana_value))
            }
            ObjectProperty::AnnouncedX
            | ObjectProperty::ManaSpent
            | ObjectProperty::ColorsSpent
            | ObjectProperty::ManaSymbols(_) => PropertyValue::Number(0),
            ObjectProperty::CardTypes => PropertyValue::card_types(&lki.battlefield.types),
            ObjectProperty::Keywords(listed) => PropertyValue::keywords(lki.keywords, listed),
            ObjectProperty::Colors => PropertyValue::colors(&lki.battlefield.colors),
            ObjectProperty::BasicLandTypes => {
                PropertyValue::basic_land_types(&lki.battlefield.subtypes)
            }
            ObjectProperty::Subtypes(category) => PropertyValue::subtypes(
                category,
                &lki.battlefield.subtypes,
                lki.creature_types.is_all(),
            ),
            ObjectProperty::Counters(kind) => PropertyValue::Number(lki.counters.get(kind)),
            ObjectProperty::TotalCounters => PropertyValue::Number(lki.counters.total()),
            ObjectProperty::CounterKinds => PropertyValue::counter_kinds(&lki.counters),
        }
    }

    /// A card read as printed once the appearance named is gone, as a card
    /// that left exile had no other values there.
    fn departed_card_property(
        &self,
        object: ObjectId,
        property: ObjectProperty,
    ) -> Option<PropertyValue> {
        let (_, printing) = self.state.objects.retained_base(object)?;
        Some(Self::printing_property(
            printing,
            property,
            || {
                printing
                    .mana_cost
                    .as_ref()
                    .map_or(0, |cost| cost.mana_value)
            },
            || (printing.power.unwrap_or(0), printing.toughness.unwrap_or(0)),
        ))
    }

    pub(super) fn card_property(
        &self,
        object: ObjectId,
        property: ObjectProperty,
    ) -> Option<PropertyValue> {
        let added_colors = if property == ObjectProperty::Colors {
            self.global_added_colors()
        } else {
            0
        };
        self.card_property_with_pt(object, property, added_colors, || self.object_pt(object))
    }

    pub(super) fn card_property_with_pt(
        &self,
        object: ObjectId,
        property: ObjectProperty,
        added_colors: u8,
        pt: impl FnOnce() -> (i32, i32),
    ) -> Option<PropertyValue> {
        self.state.card_of(object)?;
        // Counters belong to the object, wherever it is (CR 122.1).
        let counters = || self.state.object_counters.get(&object);
        match property {
            ObjectProperty::Colors => {
                // CR 613.1e: global effects can add colors outside the battlefield.
                let mut colors = self.state[object].colors();
                colors.extend(
                    crate::state::mana::Color::COLORS
                        .into_iter()
                        .filter(|color| added_colors & color.bit() != 0),
                );
                return Some(PropertyValue::colors(&colors));
            }
            ObjectProperty::Counters(kind) => {
                let count = counters().map_or(0, |counters| counters.get(kind));
                return Some(PropertyValue::Number(count));
            }
            ObjectProperty::TotalCounters => {
                let total = counters().map_or(0, |counters| counters.total());
                return Some(PropertyValue::Number(total));
            }
            _ => {}
        }
        Some(Self::printing_property(
            &self.state[object],
            property,
            || self.object_mana_value(object),
            pt,
        ))
    }

    fn printing_property(
        card: &PrintedCharacteristics,
        property: ObjectProperty,
        mana_value: impl FnOnce() -> u8,
        pt: impl FnOnce() -> (i32, i32),
    ) -> PropertyValue {
        match property {
            ObjectProperty::ManaValue => PropertyValue::Number(i32::from(mana_value())),
            ObjectProperty::AnnouncedX
            | ObjectProperty::ManaSpent
            | ObjectProperty::ColorsSpent => PropertyValue::Number(0),
            ObjectProperty::ManaSymbols(color) => {
                PropertyValue::Number(Self::symbols_in(&card.mana_cost, color))
            }
            ObjectProperty::CardTypes => PropertyValue::card_types(&card.types),
            ObjectProperty::Keywords(listed) => PropertyValue::keywords(card.keywords, listed),
            ObjectProperty::Colors => PropertyValue::colors(&card.colors()),
            ObjectProperty::BasicLandTypes => PropertyValue::basic_land_types(&card.subtypes),
            ObjectProperty::Subtypes(category) => {
                PropertyValue::subtypes(category, &card.subtypes, card.has_all_creature_types())
            }
            ObjectProperty::Power => PropertyValue::Number(pt().0),
            ObjectProperty::Toughness => PropertyValue::Number(pt().1),
            ObjectProperty::Counters(_) | ObjectProperty::TotalCounters => PropertyValue::Number(0),
            ObjectProperty::CounterKinds => PropertyValue::counter_kinds(&Default::default()),
        }
    }

    /// Resolve a quantity against the frame's targets, payments and instruction results.
    pub(crate) fn effect_value(&self, value: &EffectValue, frame: &EffectFrame) -> i32 {
        self.effect_value_in(value, frame, None, Asker::Frame(frame))
    }

    /// Resolve a quantity with `controller` as "you", for a chooser in an
    /// "each player chooses" walk.
    pub(super) fn effect_value_for(
        &self,
        value: &EffectValue,
        frame: &EffectFrame,
        controller: PlayerId,
    ) -> i32 {
        let env = GameValueEnv {
            controller,
            ..GameValueEnv::resolving(self, frame)
        };
        evaluate_value(&env, value)
    }

    /// A simultaneous instruction can read a different amount for each recipient.
    /// Other selectors still see the complete frame and the same pre-event board.
    pub(super) fn effect_value_in(
        &self,
        value: &EffectValue,
        frame: &EffectFrame,
        slot: Option<ResolutionTarget>,
        asker: Asker<'_>,
    ) -> i32 {
        let env = GameValueEnv {
            slot,
            asker,
            ..GameValueEnv::resolving(self, frame)
        };
        evaluate_value(&env, value)
    }

    /// Evaluate an amount a pending ability reads from what paid its cost.
    pub(crate) fn paid_cost_value(
        &self,
        value: &EffectValue,
        controller: PlayerId,
        paid: &crate::state::payment::PaymentReceipt,
    ) -> i32 {
        let frame = EffectFrame {
            spent: paid.clone(),
            ..EffectFrame::new(controller, Vec::new())
        };
        self.effect_value(value, &frame)
    }

    pub(super) fn bound_value(
        &self,
        value: &EffectValue,
        controller: PlayerId,
        source: Option<ObjectId>,
        triggering: Option<TriggeringContext>,
    ) -> i32 {
        evaluate_value(
            &GameValueEnv::bound(self, controller, source, triggering),
            value,
        )
    }

    pub(super) fn spell_cost_value(
        &self,
        value: &EffectValue,
        controller: PlayerId,
        source: Option<ObjectId>,
        spell: &PrintedCharacteristics,
    ) -> i32 {
        evaluate_value(
            &GameValueEnv {
                cast_spell: Some(spell),
                ..GameValueEnv::bound(self, controller, source, None)
            },
            value,
        )
    }

    /// Evaluate a known printing without binding it to a physical card.
    pub(crate) fn printed_pt(
        &self,
        printing: &PrintedCharacteristics,
        you: PlayerId,
    ) -> (i32, i32) {
        self.off_battlefield_pt(printing, you, printing.pt_cda())
    }

    pub(super) fn printed_power(&self, printing: &PrintedCharacteristics, you: PlayerId) -> i32 {
        let power = printing.pt_cda().and_then(|(power, _)| power);
        self.printed_stat(printing, you, printing.power, power)
    }

    pub(super) fn off_battlefield_pt(
        &self,
        printing: &PrintedCharacteristics,
        you: PlayerId,
        cda: Option<(Option<&EffectValue>, Option<&EffectValue>)>,
    ) -> (i32, i32) {
        let (power, toughness) = cda.unwrap_or_default();
        (
            self.printed_stat(printing, you, printing.power, power),
            self.printed_stat(printing, you, printing.toughness, toughness),
        )
    }

    /// A characteristic-defining ability reads the retained printing in every zone (CR 604.3).
    fn printed_stat(
        &self,
        printing: &PrintedCharacteristics,
        controller: PlayerId,
        printed: Option<i32>,
        cda: Option<&EffectValue>,
    ) -> i32 {
        let Some(value) = cda else {
            return printed.unwrap_or(0);
        };
        evaluate_value(
            &GameValueEnv {
                affected_printing: Some(printing),
                ..GameValueEnv::bound(self, controller, None, None)
            },
            value,
        )
    }

    /// Evaluate a mana output or price with only its controller bound.
    pub(crate) fn controller_value(&self, value: &EffectValue, controller: PlayerId) -> i32 {
        self.bound_value(value, controller, None, None)
    }

    pub(crate) fn resolve_top_of_stack(&mut self) {
        // The resolving object stays on the stack until its final step
        // (CR 608.2m/n).
        let Some(stacked) = self.state.stack_objects.last().cloned() else {
            return;
        };
        let source = stacked.effect_source();
        let Some(targets) = self.resolution_targets(&stacked, source) else {
            if let StackObject::Spell(spell) = stacked {
                self.run_frame(EffectFrame {
                    batch: Some(self.event_batch(
                        EventBinding::Countered {
                            by: None,
                            exiled: Vec::new(),
                        },
                        [self.zone_move_proposal(
                            spell.object,
                            ZoneType::Graveyard,
                            ZoneEntry::default(),
                        )],
                    )),
                    completion: FrameCompletion::Continue,
                    ..EffectFrame::new(spell.controller, Vec::new())
                });
            } else {
                self.remove_stack_ability(stacked.id());
                self.presentation_ability_fizzled(&stacked);
            }
            return;
        };
        self.presentation_resolving(&stacked);
        match stacked {
            StackObject::Spell(spell) => self.resolve_spell_object(spell, source, targets),
            StackObject::ActivatedAbility(ability) => {
                self.resolve_activated_ability(ability, source, targets)
            }
            StackObject::TriggeredAbility(trigger) => {
                self.resolve_triggered_ability(trigger, targets)
            }
        }
    }

    /// CR 702.185a: the exact permanent the paid spell becomes is the
    /// subject of a once-only delayed trigger at the next end step.
    pub(super) fn schedule_warp_exile(&mut self, entered: ObjectId, controller: PlayerId) {
        use crate::state::ability::{DelayedExpiry, DelayedFrequency};
        self.add_delayed_trigger(DelayedTrigger {
            departed: None,
            remembered: Vec::new(),
            event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::End,
                Actor::AnyPlayer,
            ))),
            controller,
            source_identity: AbilitySource::new(entered, Some(entered)),
            effects: DelayedEffects::new(vec![
                Effect::move_to(ObjectSelector::This, ZoneType::Exile),
                Effect::ForPlayer {
                    player: PlayerSelector::SourceOwner,
                    effects: vec![Effect::GrantPlay {
                        what: ObjectSelector::Moved,
                        until: PlayDuration::WhileInExileAfterThisTurn,
                        terms: Box::new(PlayTerms {
                            warped: true,
                            ..PlayTerms::default()
                        }),
                        to_owner: false,
                        keyword: None,
                    }],
                },
            ]),
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::Never,
            x: 0,
        });
    }

    /// Rebound (CR 702.88a): at the beginning of its owner's next upkeep, that
    /// player may cast the exiled card without paying its mana cost. The cast
    /// happens as the trigger resolves (CR 608.2g), so declining leaves it
    /// exiled for good.
    pub(super) fn schedule_rebound(&mut self, exiled: ObjectId) {
        use crate::state::ability::{DelayedExpiry, DelayedFrequency};
        let owner = self.state[exiled].owner;
        self.add_delayed_trigger(DelayedTrigger {
            departed: None,
            remembered: Vec::new(),
            event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::Upkeep,
                Actor::You,
            ))),
            controller: owner,
            source_identity: AbilitySource::new(exiled, Some(exiled)),
            effects: DelayedEffects::new(vec![Effect::MayCast(Box::new(
                CastWindow::new(CastFrom::Objects(ObjectSelector::This)).free(),
            ))]),
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::Never,
            x: 0,
        });
    }

    /// CR 702.109a: the exact permanent the dashed spell becomes returns to
    /// its owner's hand at the beginning of the next end step. The delayed
    /// trigger exists independently of the permanent's abilities.
    pub(super) fn schedule_dash_return(&mut self, entered: ObjectId, controller: PlayerId) {
        use crate::state::ability::{DelayedExpiry, DelayedFrequency};
        self.add_delayed_trigger(DelayedTrigger {
            departed: None,
            remembered: Vec::new(),
            event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::End,
                Actor::AnyPlayer,
            ))),
            controller,
            source_identity: AbilitySource::new(entered, Some(entered)),
            effects: DelayedEffects::new(vec![Effect::move_to(
                ObjectSelector::This,
                ZoneType::Hand,
            )]),
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::Never,
            x: 0,
        });
    }

    fn resolve_spell_object(
        &mut self,
        spell: SpellOnStack,
        source: Option<AbilitySource>,
        targets: Vec<ResolutionTarget>,
    ) {
        let object = spell.object;
        let mut effects = self.state[object].spell_effects_for_modes(&spell.chosen_modes);
        // CR 702.174b: the promised opponent gets the gift before the
        // spell's other effects.
        if let (true, Some(gift)) = (spell.kicked, self.state[object].gift()) {
            effects.insert(
                0,
                Effect::ForPlayer {
                    player: PlayerSelector::EachOpponent,
                    effects: vec![Effect::create_tokens(gift.token(), 1)],
                },
            );
        }
        let frame = EffectFrame {
            source_identity: source,
            kicked: spell.kicked,
            x: i32::from(spell.x),
            chosen_value: spell
                .spent
                .creature_type()
                .map(|name| Box::new(ValueChoice::CreatureType(name.to_owned()))),
            spent: spell.spent,
            completion: FrameCompletion::Spell {
                object,
                attach_to: None,
            },
            ..EffectFrame::for_stack(spell.controller, effects, targets)
        };
        self.run_frame(frame);
    }

    /// CR 725.1: waiting triggers have been discarded and stacked abilities
    /// cease to exist. All spells leave in one zone-change batch.
    fn exile_stack(&mut self) -> EventBatch {
        self.state
            .stack_objects_mut()
            .retain(|item| matches!(item, StackObject::Spell(_)));
        let moves: Vec<_> = self
            .state
            .stack_objects
            .iter()
            .rev()
            .filter_map(|spell| {
                Some(self.zone_move_proposal(
                    spell.source_object()?,
                    ZoneType::Exile,
                    Default::default(),
                ))
            })
            .collect();
        self.event_batch(EventBinding::None, moves)
    }

    /// Counter an activated or triggered ability: it is removed from the
    /// stack and does nothing (CR 701.6b).
    pub(crate) fn counter_ability(&mut self, id: PublicId, by: Option<ObjectId>) -> bool {
        if !self.counters_can_happen() {
            return false;
        }
        let Some(ability) = self.remove_stack_ability(id) else {
            return false;
        };
        self.emit(GameEvent::AbilityCountered {
            ability: id,
            source_object: ability.source_object(),
            controller: ability.controller(),
            by,
        });
        true
    }

    /// Counter each counterable spell (CR 701.6a). Remember which spells this
    /// instruction exiles before replacements can change their destination.
    pub(crate) fn counter_spells(
        &self,
        spells: impl IntoIterator<Item = ObjectId>,
        by: Option<ObjectId>,
        exile: impl Fn(ObjectId) -> bool,
    ) -> EventBatch {
        let mut exiled = Vec::new();
        let events: Vec<_> = spells
            .into_iter()
            .filter(|object| self.spell_can_be_countered(*object))
            .map(|object| {
                let to = if exile(object) {
                    exiled.push(object);
                    ZoneType::Exile
                } else {
                    ZoneType::Graveyard
                };
                self.zone_move_proposal(object, to, ZoneEntry::default())
            })
            .collect();
        self.event_batch(EventBinding::Countered { by, exiled }, events)
    }

    fn spell_can_be_countered(&self, object: ObjectId) -> bool {
        let Some(spell) = self.spell_on_stack(object) else {
            return false;
        };
        if !self.counters_can_happen() {
            return false;
        }
        if self
            .functioning_object_statics(object)
            .any(|ability| matches!(ability, StaticAbility::CantBeCountered))
            || self
                .state
                .effects
                .on(object)
                .any(|effect| matches!(&effect.modification,
                    Modification::GrantStatic(ability) if **ability == StaticAbility::CantBeCountered))
        {
            return false;
        }
        // "Spells you control can't be countered this turn" is a player's
        // granted static, so it covers spells cast afterwards too.
        let granted = self.player_effects(spell.controller).any(|effect| {
            matches!(&effect.modification, Modification::GrantStatic(ability)
                if matches!(&**ability, StaticAbility::SpellsCantBeCountered(predicate)
                    if self.object_matches_predicate(object, predicate, Asker::Rules)))
        });
        !granted
            && !self.has_functioning_static(Some(spell.controller), |source, ability| {
                matches!(ability, StaticAbility::SpellsCantBeCountered(predicate)
                    if self.object_matches_predicate(object, predicate, Asker::Source(source.object)))
            })
    }

    /// CR 607.1a, 607.5: exact creating object and ability set for a linked
    /// exile write or linked read.
    ///
    /// Layer-6 granted or inherited abilities carry `acquired: Some(grant_key)`
    /// (`AbilitySet::Acquired(grant_key)`) so abilities acquired together
    /// through one effect pair with each other and never with the permanent's
    /// printed abilities or any other grant; printed and Layer-1 copied
    /// abilities carry `acquired: None` and derive `AbilitySet::Printed(def)`
    /// here.
    pub(crate) fn linked_ability_source(
        &self,
        frame: &EffectFrame,
    ) -> Option<crate::state::ability::LinkedAbilitySource> {
        let creator = frame.source_ref()?;
        let set = match frame.acquired {
            Some(key) => crate::state::ability::AbilitySet::Acquired(key),
            // Triggered and activated frames record `ability_face`; a spell
            // frame falls back to the source's face now.
            None => match frame.ability_face {
                Some(face) => Self::printed_set(face),
                None => self.printed_ability_set(creator),
            },
        };
        Some(crate::state::ability::LinkedAbilitySource { creator, set })
    }

    /// The link of `object`'s printed abilities (CR 607.2a), as its static
    /// abilities read cards exiled with it.
    pub(crate) fn linked_to_printed(
        &self,
        object: ObjectId,
    ) -> crate::state::ability::LinkedAbilitySource {
        crate::state::ability::LinkedAbilitySource {
            creator: object,
            set: self.printed_ability_set(object),
        }
    }

    /// What the ability on `object` that brought `linked_set` with it names as
    /// exiled; without one, the set of the object's printed abilities.
    pub(crate) fn linked_with(
        &self,
        object: ObjectId,
        linked_set: Option<AbilitySet>,
    ) -> crate::state::ability::LinkedAbilitySource {
        linked_set.map_or_else(
            || self.linked_to_printed(object),
            |set| crate::state::ability::LinkedAbilitySource {
                creator: object,
                set,
            },
        )
    }

    /// The printed ability set of `object`'s face now (or as it last
    /// existed), else its base card (CR 607.1a).
    pub(crate) fn printed_ability_set(
        &self,
        object: ObjectId,
    ) -> crate::state::ability::AbilitySet {
        Self::printed_set(
            self.observed_source_definition(object)
                .unwrap_or_else(|| self.state.source_base(object).0),
        )
    }

    /// The abilities printed on `face`'s card share one set: both faces of a
    /// transforming card are printed on one object, so an ability of either
    /// face is linked to the other's exiles (CR 607.2a; Jacob Hauken,
    /// Inspector's exiles are Hauken's Insight's "cards exiled with this
    /// permanent").
    pub(crate) fn printed_set(face: CardDefId) -> crate::state::ability::AbilitySet {
        crate::state::ability::AbilitySet::Printed(default_content_pack().card_of_face(face))
    }

    /// Whether `exiled` was exiled by the ability linked to `linked`: the
    /// same exact object and the same printed face or acquiring effect
    /// (CR 607.2a, 607.5, 400.7).
    pub(crate) fn exiled_with(
        &self,
        linked: crate::state::ability::LinkedAbilitySource,
        exiled: ObjectId,
    ) -> bool {
        self.state
            .exile_links
            .iter()
            .any(|link| link.exiled_object == exiled && link.linked_source() == linked)
    }

    /// The face an ability on the stack came from: the card as it stands
    /// while that face is up, else that face's row (the card has turned over
    /// or left since; the ability exists independently, CR 113.7a).
    pub(crate) fn source_face(
        &self,
        object: ObjectId,
        face: CardDefId,
    ) -> Option<&std::sync::Arc<PrintedCharacteristics>> {
        if let Ok(current) = self.state.object(object) {
            if let Some((values, _)) = self.state.effects.copy_on(object) {
                if values.definition_id == face.catalog_id() {
                    return Some(&values.definition.printed);
                }
            }
            if current.definition_id == face {
                return Some(current.copiable_face());
            }
        } else if let Some(values) = self
            .object_lki(object)
            .and_then(|lki| lki.copiable.as_ref())
        {
            if values.definition_id == face.catalog_id() {
                return Some(&values.definition.printed);
            }
        }
        let (base, printed) = self.state.objects.get(object.slot())?.retained_definition();
        if base == face {
            Some(printed)
        } else {
            default_content_pack()
                .definition(face)
                .map(|row| &row.printed)
        }
    }

    fn resolve_activated_ability(
        &mut self,
        ability: ActivatedAbilityOnStack,
        source: Option<AbilitySource>,
        targets: Vec<ResolutionTarget>,
    ) {
        let counted_key = ability
            .ability_key()
            .filter(|_| ability.effects.iter().any(Effect::reads_resolution_count));
        let effects = ability.effects;
        let resolutions_this_turn = counted_key
            .map(|key| self.state.record_ability_resolution(key))
            .unwrap_or(0);
        let program = if ability.program {
            effects.clone()
        } else {
            Vec::new()
        };
        // CR 113.7a: an activated ability exists independently of its source.
        // Source-relative effects still require the original battlefield object;
        // independent effects (such as drawing) resolve after that object leaves.
        // CR 607.5: a retained ability reads the set it brought with it.
        let (linked_face, linked_grant) = match ability.linked_set {
            Some(AbilitySet::Printed(face)) => (face, None),
            Some(AbilitySet::Acquired(key)) => (ability.source_definition_id, Some(key)),
            None => (ability.source_definition_id, None),
        };
        let frame = EffectFrame {
            program,
            copiable_ability: ability.copiable_ability,
            source_identity: source,
            inherited_from: ability.inherited_from,
            source_transforms: ability.source_transforms,
            x: ability.x,
            spent: ability.paid,
            attached: ability.attached,
            grantor: ability
                .acquired
                .and_then(|grant| grant.attachment)
                .map(|attachment| attachment.grantor),
            acquired: linked_grant.or(ability.acquired.map(|grant| grant.key)),
            // The face it was activated from: a linked exile pairs with that
            // face's abilities even if the source turns over first (CR 607.2a).
            ability_face: Some(linked_face),
            completion: FrameCompletion::Ability(ability.id),
            resolutions_this_turn,
            ..EffectFrame::for_stack(ability.controller, effects, targets)
        };
        self.run_frame(frame);
    }

    fn resolve_triggered_ability(
        &mut self,
        triggered: TriggeredAbilityOnStack,
        targets: Vec<ResolutionTarget>,
    ) {
        let source_controller = triggered
            .source_lki
            .as_ref()
            .map(|lki| lki.controller)
            .unwrap_or(triggered.controller);
        let rule = stacked_trigger_rule(&triggered);
        let project_program = stacked_trigger_needs_program(&triggered, rule);
        let effects = rule.program.selected(&triggered.chosen_modes).into_owned();
        let intervening_if = rule.intervening_if.cloned();
        let reads_resolution_count = effects.iter().any(Effect::reads_resolution_count);
        let ability_key = triggered.ability_key();
        let copiable_ability = match rule.event {
            TriggerCarrier::Condition(condition)
                if effects.iter().any(Effect::retains_copy_ability) =>
            {
                Some(Arc::new(CopyException::GrantTriggered(Box::new(
                    Ability::Triggered {
                        condition: condition.clone(),
                        intervening_if: intervening_if.clone(),
                        program: rule.program.clone(),
                    },
                ))))
            }
            _ => None,
        };

        let mut frame = EffectFrame {
            program: if project_program {
                effects.clone()
            } else {
                Vec::new()
            },
            copiable_ability,
            remembered: triggered.remembered,
            source_identity: triggered.source_identity,
            follows_departure: triggered.follows_departure,
            inherited_from: triggered.inherited_from,
            source_transforms: triggered.source_transforms,
            kicked: triggered.kicked,
            triggering_amount: triggered.triggering_amount,
            x: triggered.x,
            spent: triggered.spent,
            context: triggered.context,
            triggering_player: triggered.player,
            ability_key,
            ability_face: ability_key.and(triggered.source_definition_id),
            acquired: triggered.acquired,
            completion: FrameCompletion::Ability(triggered.id),
            ..EffectFrame::for_stack(triggered.controller, effects, targets)
        };
        // CR 603.4: recheck before counting a resolution. The frame keeps
        // the spell's kicker choice even if its permanent has since left.
        if intervening_if.as_ref().is_some_and(|condition| {
            !self.check_condition(condition, source_controller, Some(&frame))
        }) {
            self.remove_stack_ability(triggered.id);
            return;
        }

        if let Some(key) = ability_key.filter(|_| reads_resolution_count) {
            frame.resolutions_this_turn = self.state.record_ability_resolution(key);
        }

        self.run_frame(frame);
    }

    /// Clauses of the spell's chosen mode or the ability's captured program.
    pub(crate) fn stack_target_requirements<'a>(
        &'a self,
        stacked: &'a StackObject,
        copy_face: Option<&'a Object>,
    ) -> Cow<'a, [TargetRequirement]> {
        match stacked {
            StackObject::Spell(spell) => copy_face
                .unwrap_or_else(|| &self.state[spell.object])
                .target_requirements_for_modes(&spell.chosen_modes),
            StackObject::ActivatedAbility(ability) => effect_target_requirements(&ability.effects),
            StackObject::TriggeredAbility(trigger) => {
                stacked_trigger_rule(trigger).target_requirements(Some(&trigger.chosen_modes))
            }
        }
    }

    /// CR 608.2b: check every chosen slot against its own clause once, before
    /// any instruction. Zero chosen optional targets still resolve; a nonempty
    /// all-illegal set suppresses the entire spell or ability, even untargeted
    /// instructions. The retained slots also enter clones and state hashes.
    fn resolution_targets(
        &self,
        stacked: &StackObject,
        source: Option<AbilitySource>,
    ) -> Option<Vec<ResolutionTarget>> {
        if stacked.targets().is_empty() {
            return Some(Vec::new());
        }
        // A targeted ability always has a source; only an inherent player ability lacks one.
        let source = source?;
        let requirements = self.stack_target_requirements(stacked, None);
        let divisions = stacked.target_divisions();
        let targeting = self.targeting_source(stacked.controller(), source.object());
        let mut slots: Vec<_> = stacked
            .targets()
            .iter()
            .enumerate()
            .map(|(index, target)| {
                let requirement = stacked.target_clause(index);
                ResolutionTarget {
                    target: *target,
                    requirement,
                    legal: requirements.get(requirement).is_some_and(|req| {
                        self.target_fits_clause(
                            *target,
                            req,
                            &targeting,
                            source,
                            stacked.linked_set(),
                            stacked.x(),
                            stacked.spent(),
                            stacked.follows_departure(),
                        )
                    }),
                    division: divisions.get(index).copied().unwrap_or(0),
                }
            })
            .collect();
        for (index, requirement) in requirements.iter().enumerate() {
            let Some(together) = requirement.together else {
                continue;
            };
            let clause = slots
                .iter()
                .filter(|slot| slot.requirement == index)
                .map(|slot| slot.target);
            if !self.targets_hold_together(together, clause) {
                for slot in slots.iter_mut().filter(|slot| slot.requirement == index) {
                    slot.legal = false;
                }
            }
        }
        self.require_target_relations(&mut slots, &requirements);
        slots.iter().any(|slot| slot.legal).then_some(slots)
    }

    /// Clause relations at resolution (CR 608.2b). "Attached to that
    /// creature" also needs that creature to remain a legal target. When
    /// targets "controlled by different players" share a last known
    /// controller, both sides become illegal: neither alone breaks the rule.
    fn require_target_relations(
        &self,
        slots: &mut [ResolutionTarget],
        requirements: &[crate::state::ability::TargetRequirement],
    ) {
        use crate::state::ability::TargetRelation;
        for index in 0..slots.len() {
            let clause = slots[index].requirement;
            let Some(requirement) = requirements.get(clause) else {
                continue;
            };
            let Some(relation) = requirement.relation else {
                continue;
            };
            let others = |legal_only: bool| -> Vec<(usize, Target)> {
                slots
                    .iter()
                    .enumerate()
                    .filter(|(other, slot)| *other != index && (!legal_only || slot.legal))
                    .map(|(_, slot)| (slot.requirement, slot.target))
                    .collect()
            };
            let host_legal = matches!(
                relation,
                TargetRelation::AttachedToEarlier(_) | TargetRelation::OwnedByEarlier(_)
            );
            if self.relation_admits(requirement, clause, slots[index].target, others(host_legal)) {
                continue;
            }
            slots[index].legal = false;
            if let TargetRelation::DifferentControllerFrom(host) = relation {
                for slot in slots.iter_mut().filter(|slot| slot.requirement == host) {
                    slot.legal = false;
                }
            }
        }
    }

    /// Whether a clause's targets stand to each other as `together` asks
    /// (CR 115.1). The same reading serves announcement and resolution
    /// (CR 608.2b): each target is read as it is now, a departed permanent
    /// as it last existed on the battlefield (CR 608.2h), and a target with
    /// neither reading drops out of the comparison. A graveyard card's owner
    /// fixes its graveyard even after it leaves.
    pub(crate) fn targets_hold_together(
        &self,
        together: TargetsTogether,
        targets: impl Iterator<Item = Target>,
    ) -> bool {
        match together {
            TargetsTogether::ShareCreatureType => targets
                .filter_map(|target| self.last_known_creature_types(target))
                .reduce(|common, types| common.intersection(&types))
                .is_some_and(|common| !common.is_empty()),
            TargetsTogether::ShareCardType => targets
                .filter_map(|target| self.last_known_card_types(target))
                .reduce(|common, types| common & types)
                .is_some_and(|common| common != 0),
            TargetsTogether::DistinctCardTypes => {
                let mut assignments = vec![0_u16];
                for types in targets.filter_map(|target| self.last_known_card_types(target)) {
                    let mut next: Vec<u16> = assignments
                        .iter()
                        .flat_map(|&assignment| {
                            (0..u16::BITS)
                                .map(|bit| 1 << bit)
                                .filter(move |&bit| types & bit != 0 && assignment & bit == 0)
                                .map(move |bit| assignment | bit)
                        })
                        .collect();
                    if next.is_empty() {
                        return false;
                    }
                    next.sort_unstable();
                    next.dedup();
                    assignments = next;
                }
                true
            }
            TargetsTogether::DistinctNames => self.distinct_target_names(targets).is_some(),
            TargetsTogether::SameGraveyard => {
                let mut owners = targets.map(|target| match target {
                    Target::GraveyardCard(id) => {
                        self.state.objects.get(id.slot()).map(|object| object.owner)
                    }
                    _ => None,
                });
                let first = owners.next().flatten();
                first.is_some() && owners.all(|owner| owner == first)
            }
        }
    }

    /// A permanent target's creature types: current ones while it remains,
    /// else as it last existed on the battlefield (CR 608.2h).
    fn last_known_creature_types(&self, target: Target) -> Option<CreatureTypes> {
        match target {
            Target::Permanent(id) => self.with_permanent_or_lki(
                id,
                |_| self.layer_view(id).creature_types.clone(),
                |lki| lki.creature_types.clone(),
            ),
            // The exact card appearance, so one that has left the graveyard
            // reads as it last was there (CR 608.2h); changeling applies in
            // every zone (CR 702.73a).
            Target::GraveyardCard(object) | Target::ExiledCard(object) => self
                .state
                .object(object)
                .ok()
                .map(|card| card.creature_types()),
            _ => None,
        }
    }

    /// The nonempty names of a legal prefix, or None if two already coincide.
    pub(super) fn distinct_target_names(
        &self,
        targets: impl Iterator<Item = Target>,
    ) -> Option<Vec<Cow<'_, str>>> {
        let mut names = Vec::new();
        for name in targets.filter_map(|target| self.last_known_name(target)) {
            if names.contains(&name) {
                return None;
            }
            names.push(name);
        }
        Some(names)
    }

    /// A target's nonempty name. A live permanent uses its layered name and a
    /// departed permanent uses its last battlefield name (CR 608.2h).
    pub(super) fn last_known_name(&self, target: Target) -> Option<Cow<'_, str>> {
        let name = match target {
            Target::Permanent(id) if self.state.permanents[id].is_some() => {
                Cow::Owned(self.layer_view(id).name.clone())
            }
            Target::Permanent(id) => {
                Cow::Borrowed(self.departed_permanent_lki(id)?.battlefield.name.as_str())
            }
            Target::GraveyardCard(object) | Target::ExiledCard(object) => {
                Cow::Borrowed(self.state.object(object).ok()?.name.as_str())
            }
            _ => return None,
        };
        (!name.is_empty()).then_some(name)
    }

    /// A target's card types as a [`card_type_bit`] mask: a permanent's
    /// current ones, else as it last existed on the battlefield (CR 608.2h);
    /// a graveyard card's while it remains there.
    fn last_known_card_types(&self, target: Target) -> Option<u16> {
        match target {
            Target::Permanent(id) => self.with_permanent_or_lki(
                id,
                |_| types_mask(&self.layer_view(id).types),
                |lki| types_mask(&lki.battlefield.types),
            ),
            Target::GraveyardCard(object) | Target::ExiledCard(object) => self
                .state
                .object(object)
                .ok()
                .map(|card| types_mask(&card.types)),
            _ => None,
        }
    }

    /// Instructions cannot act on an object that has left its expected zone
    /// (CR 400.7). This is deliberately independent of TargetSpec: hexproof,
    /// controller and characteristic changes during resolution do not retarget.
    fn target_is_present(&self, target: Target) -> bool {
        match target {
            Target::Permanent(id) => self.permanent_object(id).is_some(),
            Target::GraveyardCard(object) => {
                self.state.card_of(object).is_some()
                    && self.state.zones.zone_of(object) == Some(ZoneType::Graveyard)
            }
            Target::ExiledCard(object) => {
                self.state.card_of(object).is_some()
                    && self.state.zones.zone_of(object) == Some(ZoneType::Exile)
            }
            Target::StackSpell(_) | Target::StackAbility(_) => {
                self.stack_index_of(target).is_some()
            }
            Target::Player(player) => self.state.loss(player.0).is_none(),
        }
    }

    /// The permanent the resolving ability's Aura or Equipment is attached
    /// to as it resolves, if that permanent is still here.
    pub(crate) fn frame_attached(&self, frame: &EffectFrame) -> Option<PermanentId> {
        self.lookup_current_permanent(self.frame_attached_object(frame)?)
            .ok()
    }

    /// The object that ability's source is attached to, which may have left.
    /// A source that left with no last known information falls back to the
    /// attachment paid as a cost.
    fn frame_attached_object(&self, frame: &EffectFrame) -> Option<ObjectId> {
        self.attachment_of(frame.source_ref()?)
            .unwrap_or(frame.attached)
    }

    /// What `source` is attached to, or was as it left the battlefield
    /// (CR 303.4, 608.2h). `None` when neither is known.
    fn attachment_of(&self, source: ObjectId) -> Option<Option<ObjectId>> {
        match self.lookup_current_permanent(source) {
            Ok(id) => Some(
                self.state.permanents[id]
                    .as_ref()?
                    .attached_object()
                    .filter(|host| self.lookup_current_permanent(*host).is_ok()),
            ),
            Err(_) => Some(
                self.object_lki(source)?
                    .attached_to
                    .and_then(AttachmentTarget::object),
            ),
        }
    }

    /// The player the resolving ability's Aura enchants, or enchanted as it
    /// left the battlefield (CR 608.2h).
    fn frame_enchanted_player(&self, frame: &EffectFrame) -> Option<PlayerId> {
        self.enchanted_player(frame.source_ref()?)
    }

    /// The player the Aura `aura` enchants, or enchanted as it left the
    /// battlefield (CR 303.4, 702.5d).
    pub(crate) fn enchanted_player(&self, aura: ObjectId) -> Option<PlayerId> {
        match self.lookup_current_permanent(aura) {
            Ok(aura) => self.state.permanents[aura].as_ref()?.attached_player(),
            Err(_) => self.object_lki(aura)?.attached_to?.player(),
        }
    }

    /// `player` flips `count` coins in one instruction (CR 705.1) and
    /// returns how many came up heads, each a won flip (CR 705.2). The only
    /// authority for coin flips: one fair bit per coin from the game's random
    /// source, so replays and forks agree on every outcome.
    pub(crate) fn flip_coins(&mut self, player: PlayerId, count: u8) -> i32 {
        let first_flip = !std::mem::replace(
            &mut self
                .state
                .record_player(player, PlayerHistoryFact::FlippedCoin)
                .flipped_coin,
            true,
        );
        // "The first time you flip one or more coins" covers the whole set,
        // and replaced flips draw no randomness (CR 614.1a, 705.1).
        let replaced = first_flip && self.player_has(player, &Modification::FirstCoinFlipWins);
        let mut heads = 0;
        for _ in 0..count {
            let won = replaced || self.state.rng_mut().gen_bool(0.5);
            self.emit(GameEvent::CoinFlipped { player, won });
            heads += i32::from(won);
        }
        heads
    }

    fn search_and_exile_named(
        &mut self,
        player: PlayerId,
        owner: PlayerId,
        name: Option<String>,
        remaining: Option<usize>,
        any_number: bool,
    ) -> Option<Decision> {
        self.remember_hand(owner);
        if player == owner {
            self.emit(GameEvent::LibrarySearched { player });
        }
        Some(Decision::SearchNamed {
            player,
            owner,
            name: name.filter(|name| !name.is_empty()),
            remaining,
            any_number,
        })
    }

    fn choose_option(
        &mut self,
        frame: &EffectFrame,
        mut options: Vec<Vec<Effect>>,
    ) -> Option<Decision> {
        options.retain(|option| self.can_choose(option, frame));
        options
            .iter()
            .any(|option| !option.is_empty())
            .then_some(Decision::ChooseOption {
                player: frame.controller,
                options,
            })
    }

    fn can_choose(&mut self, option: &[Effect], frame: &EffectFrame) -> bool {
        let Some(first) = option.first() else {
            return true;
        };
        // CR 608.2d: an option whose resolution choice has nobody to pick
        // does nothing, so it is not offered.
        if let Some((clause, except, optional)) = first.chosen() {
            let excluded = self
                .excluded_objects(except, frame)
                .filter_map(|object| self.state.permanent_of(object))
                .collect();
            let decision = Decision::ChooseObject {
                player: frame.controller,
                clause: clause.clone(),
                excluded,
                optional,
                effect: Box::new(first.clone()),
            };
            // An optional pick may be declined, and later effects of the
            // option still resolve, so only a lone mandatory pick is dropped.
            return optional
                || option.len() > 1
                || !self
                    .choice_candidates(&decision, Asker::Frame(frame))
                    .is_empty();
        }
        // CR 701.17b: a player can't choose to mill more cards than their library holds.
        let Effect::MillCards { count, player } = first else {
            return true;
        };
        let count = self.effect_value(count, frame).max(0) as u32;
        let short = self
            .selected_players(player, frame)
            .find(|&player| count as usize > self.state.zones.size(ZoneType::Library, player));
        if let Some(player) = short {
            self.presentation_mill_skipped(player, count);
        }
        short.is_none()
    }

    /// The players a selector names as the effect resolves; a target player
    /// that is no longer a legal target is skipped.
    fn selected_players(
        &self,
        who: &PlayerSelector,
        frame: &EffectFrame,
    ) -> impl DoubleEndedIterator<Item = PlayerId> + Clone {
        self.players_for_selector(who, frame.controller, Some(frame))
            .expect("a resolution frame supplies every player selector")
    }

    pub(crate) fn selected_player(
        &self,
        who: &PlayerSelector,
        frame: &EffectFrame,
    ) -> Option<PlayerId> {
        let mut players = self.selected_players(who, frame);
        let first = players.next()?;
        players.next().is_none().then_some(first)
    }

    /// The spells and abilities `what` names that are on the stack: chosen
    /// targets or the triggering object. Anything else is not selected.
    fn select_stack_targets(&self, what: &ObjectSelector, frame: &EffectFrame) -> Vec<Target> {
        let on_stack = |t: &Target| matches!(t, Target::StackSpell(_) | Target::StackAbility(_));
        let mut targets: Vec<Target> = match (what, frame.slots(what)) {
            (ObjectSelector::Stack { controller }, _) => self
                .stack_controlled_by(*controller, frame.controller)
                .collect(),
            (ObjectSelector::Triggering, _) => frame.context.into_iter().collect(),
            // A copy created by an earlier instruction (CR 707.10) is on the stack.
            (ObjectSelector::CreatedThisWay, _) => frame
                .created
                .iter()
                .map(|&copy| Target::StackSpell(copy))
                .filter(|spell| self.stack_index_of(*spell).is_some())
                .collect(),
            (_, Some(slots)) => slots.map(|slot| slot.target).collect(),
            (_, None) => self
                .select(what, frame)
                .into_iter()
                .map(Target::StackSpell)
                .filter(|spell| self.stack_index_of(*spell).is_some())
                .collect(),
        };
        targets.retain(on_stack);
        targets
    }

    /// Spells and abilities on the stack that `who` controls, from `you`'s
    /// point of view, bottom first.
    fn stack_controlled_by(
        &self,
        who: crate::state::ability::Actor,
        you: PlayerId,
    ) -> impl Iterator<Item = Target> + '_ {
        self.state
            .stack_objects
            .iter()
            .filter(move |stacked| who.includes(you, stacked.controller()))
            .map(StackObject::as_target)
    }

    /// The one spell or ability `what` names on the stack; several select nothing.
    fn select_stack_target(&self, what: &ObjectSelector, frame: &EffectFrame) -> Option<Target> {
        let targets = self.select_stack_targets(what, frame);
        let [target] = targets.as_slice() else {
            return None;
        };
        Some(*target)
    }

    /// Both seats fit on the stack. A missing frame leaves frame-dependent selectors
    /// unavailable, while an absent target in a bound frame selects nobody.
    pub(super) fn players_for_selector(
        &self,
        who: &PlayerSelector,
        controller: PlayerId,
        frame: Option<&EffectFrame>,
    ) -> Option<impl DoubleEndedIterator<Item = PlayerId> + Clone> {
        let both = || [self.active_player(), self.non_active_player()];
        let player = match who {
            PlayerSelector::EachPlayer => return Some(both().map(Some).into_iter().flatten()),
            PlayerSelector::Accepting => {
                let accepting = &frame?.accepting;
                let seats = both().map(|seat| accepting[seat.0].then_some(seat));
                return Some(seats.into_iter().flatten());
            }
            PlayerSelector::Declining => {
                let accepting = &frame?.accepting;
                let seats = both().map(|seat| (!accepting[seat.0]).then_some(seat));
                return Some(seats.into_iter().flatten());
            }
            PlayerSelector::DamagedThisWay => {
                let damaged = &frame?.damaged_players;
                let seats = both().map(|seat| damaged[seat.0].then_some(seat));
                return Some(seats.into_iter().flatten());
            }
            PlayerSelector::You => Some(controller),
            PlayerSelector::EachOpponent => Some(PlayerId(1 - controller.0)),
            PlayerSelector::TriggeringPlayer => frame?.triggering_player,
            PlayerSelector::TriggeringPlayersOpponents => frame?
                .triggering_player
                .map(|player| PlayerId(1 - player.0)),
            PlayerSelector::Target(_) => match self.present_primary_target(frame?) {
                Some(Target::Player(player)) => Some(player),
                _ => None,
            },
            // Every still-legal player target of the clause, in APNAP order
            // (CR 101.4, 608.2b): "two target players each draw a card".
            PlayerSelector::TargetClause(index) => {
                let frame = frame?;
                let targeted = |seat: PlayerId| {
                    frame
                        .legal_slots(Some(*index))
                        .any(|slot| slot.target == Target::Player(seat))
                };
                let seats = both().map(|seat| targeted(seat).then_some(seat));
                return Some(seats.into_iter().flatten());
            }
            PlayerSelector::EnchantedPlayer => self.frame_enchanted_player(frame?),
            PlayerSelector::SourceOwner => {
                frame?.source().and_then(|source| self.object_owner(source))
            }
            PlayerSelector::TargetOwner => {
                frame?.primary_target().and_then(|target| match target {
                    Target::Permanent(id) => self.with_permanent_or_lki(
                        id,
                        |permanent| self.state[permanent.object].owner,
                        |lki| lki.owner,
                    ),
                    Target::StackSpell(object) => self
                        .state
                        .live(object)
                        .map(|object| self.state[object].owner),
                    _ => None,
                })
            }
            PlayerSelector::OwnerOf(what) => {
                let owned = self.select(what, frame?);
                let seats = both().map(|seat| {
                    owned
                        .iter()
                        .any(|object| self.object_owner(*object) == Some(seat))
                        .then_some(seat)
                });
                return Some(seats.into_iter().flatten());
            }
            PlayerSelector::TargetController => self.controller_of_target(frame?.primary_target()),
            PlayerSelector::TriggeringController => self.controller_of_target(frame?.context),
        };
        Some([player, None].into_iter().flatten())
    }

    /// The owner of `object` as it is or last existed (CR 108.3).
    pub(super) fn object_owner(&self, object: ObjectId) -> Option<PlayerId> {
        self.state
            .live(object)
            .map(|object| self.state[object].owner)
            .or_else(|| self.object_lki(object).map(|lki| lki.owner))
    }

    /// A spell or permanent's controller, using last known information after it leaves.
    fn controller_of_target(&self, target: Option<Target>) -> Option<PlayerId> {
        match target? {
            Target::Permanent(id) => self.last_known_controller(id),
            Target::StackSpell(object) => self.spell_info(object).map(|spell| spell.controller),
            _ => None,
        }
    }

    /// A selection's predicate as it is read when the selection is made, so
    /// the candidates and the stored sampling commitment are one value:
    /// "doesn't share a land type with a land you control" becomes the land
    /// types the resolving player controls now (CR 205.3i), and "of the
    /// chosen type" becomes the type its source chose (CR 607.2d), read from
    /// last known information if the source left (CR 608.2h).
    fn captured_selection_predicate<'a>(
        &self,
        predicate: &'a CardPredicate,
        frame: &EffectFrame,
    ) -> Cow<'a, CardPredicate> {
        let controller = frame.controller;
        if predicate.source_relation == Some(SourceRelation::ChosenSubtype)
            && predicate.subtype.is_none()
        {
            let source = self.object_predicate_source(Asker::Frame(frame), predicate, |_| None);
            if let Some(ValueChoice::CreatureType(name)) = source.and_then(|source| source.chosen) {
                let mut captured = predicate.clone();
                captured.source_relation = None;
                captured.subtype = Some(name.clone());
                return Cow::Owned(captured);
            }
        }
        if predicate.source_relation != Some(SourceRelation::SharesNoLandTypeWithYourLands) {
            return Cow::Borrowed(predicate);
        }
        let board = self.layer_board();
        let land_types: BTreeSet<_> = self
            .iter_battlefield_permanents(controller)
            .map(|id| board.view(id))
            .filter(|view| view.is_land())
            .flat_map(|land| &land.subtypes)
            .filter(|name| subtype_corresponds_to(name, CardType::Land))
            .collect();
        let mut captured = predicate.clone();
        captured.source_relation = None;
        for land_type in land_types {
            captured = captured.and_not(CardPredicate::subtype(land_type));
        }
        Cow::Owned(captured)
    }

    /// The owner and zone a zone selector reads: the resolving player's,
    /// or the one selected player's.
    fn selection_zone(
        &self,
        selector: &ObjectSelector,
        frame: &EffectFrame,
    ) -> Option<(PlayerId, ZoneType)> {
        match selector {
            ObjectSelector::Zone(zone) => Some((frame.controller, *zone)),
            ObjectSelector::ZoneOf { player, zone } => {
                Some((self.selected_player(player, frame)?, *zone))
            }
            _ => None,
        }
    }

    /// The library a top-of-library selector reads: the controller's own for
    /// `LibraryTop`, the one resolved player's for `LibraryTopOf`.
    fn library_top_owner(&self, what: &ObjectSelector, frame: &EffectFrame) -> Option<PlayerId> {
        match what {
            ObjectSelector::LibraryTop(_) => Some(frame.controller),
            ObjectSelector::LibraryTopOf { player, .. } => self.selected_player(player, frame),
            _ => None,
        }
    }

    /// Who sees a selection pool lying in the chooser's library outside a
    /// whole-zone search: everyone once the instruction revealed every pool
    /// card (CR 701.20a), else the chooser who looked at them, unless a
    /// `LibraryTop` domain already names that private inspection.
    fn library_look(
        &self,
        chooser: PlayerId,
        from: &ObjectSelector,
        pool: &[ObjectId],
    ) -> Option<super::decision::LibraryLook> {
        use super::decision::LibraryLook;
        let in_library = |object: &ObjectId| {
            self.state.zones.zone_of(*object) == Some(ZoneType::Library)
                && self.state[*object].owner == chooser
        };
        let searches_zone = matches!(
            from,
            ObjectSelector::Zone(_) | ObjectSelector::ZoneOf { .. }
        );
        if searches_zone || pool.is_empty() || !pool.iter().all(in_library) {
            return None;
        }
        if pool
            .iter()
            .all(|object| self.was_revealed_in_library(chooser, *object))
        {
            Some(LibraryLook::Revealed)
        } else {
            (!from.is_library_top()).then_some(LibraryLook::Private)
        }
    }

    pub(crate) fn present_primary_target(&self, frame: &EffectFrame) -> Option<Target> {
        frame
            .primary_target()
            .filter(|target| self.target_is_present(*target))
    }

    fn apply_continuous_in_frame(
        &mut self,
        frame: &EffectFrame,
        affected: Vec<Affected>,
        modification: Modification,
        duration: EffectDuration,
    ) {
        let mut source_object = frame.source_ref();
        if duration == EffectDuration::UntilSourceCastFromExile {
            source_object = source_object
                .filter(|source| self.state.zones.zone_of(*source) == Some(ZoneType::Exile));
        }
        self.record_continuous(
            frame.source(),
            source_object,
            frame.controller,
            affected,
            modification,
            duration,
        );
    }

    /// The players and battlefield permanents a selector names, fixed now
    /// (CR 611.2c), including player targets in the active clause.
    fn resolve_affected(&self, what: &ObjectSelector, frame: &EffectFrame) -> Vec<Affected> {
        match what {
            ObjectSelector::Players(who) => {
                return self
                    .selected_players(who, frame)
                    .map(Affected::Player)
                    .collect();
            }
            ObjectSelector::Union(members) => {
                return select_union(members, |member| self.resolve_affected(member, frame));
            }
            _ => {}
        }
        if let Some(slots) = frame.slots(what) {
            // Target slots name players as well as objects.
            return slots
                .filter_map(|slot| self.affected_target(slot.target))
                .collect();
        }
        self.select(what, frame)
            .into_iter()
            .filter(|&object| self.lookup_current_permanent(object).is_ok())
            .map(Affected::Object)
            .collect()
    }

    fn continuous_affected(&self, what: &ObjectSelector, frame: &EffectFrame) -> Vec<Affected> {
        match (what, frame.context) {
            (ObjectSelector::NextSpellYouCast, _) => vec![Affected::NextSpell(frame.controller)],
            // "When you next cast a creature spell ... it gains haste."
            (ObjectSelector::Triggering, Some(Target::StackSpell(spell))) => self
                .spell_on_stack(spell)
                .map(|_| Affected::Object(spell))
                .into_iter()
                .collect(),
            // A copy of a permanent spell is still on the stack (CR 608.3f).
            (ObjectSelector::CreatedThisWay, _) => frame
                .created
                .iter()
                .copied()
                .filter(|&object| {
                    self.spell_on_stack(object).is_some()
                        || self.lookup_current_permanent(object).is_ok()
                })
                .map(Affected::Object)
                .collect(),
            (ObjectSelector::Union(members), _) => {
                select_union(members, |member| self.continuous_affected(member, frame))
            }
            // "Exile it ... it gains suspend": the card just exiled.
            (ObjectSelector::Moved, _) => self
                .select(what, frame)
                .into_iter()
                .filter(|&object| {
                    self.state.zones.zone_of(object) == Some(ZoneType::Exile)
                        || self.lookup_current_permanent(object).is_ok()
                })
                .map(Affected::Object)
                .collect(),
            _ => match frame.slots(what) {
                // A continuous effect may name a graveyard card (embalm).
                Some(slots) => slots
                    .filter_map(|slot| match slot.target {
                        Target::GraveyardCard(object) => self
                            .target_is_present(slot.target)
                            .then_some(Affected::Object(object)),
                        target => self.affected_target(target),
                    })
                    .collect(),
                None => self.resolve_affected(what, frame),
            },
        }
    }

    /// Each card's embalm cost is its own mana cost; a card without one has
    /// an unpayable cost (CR 118.6) and gets nothing to activate.
    fn grant_embalm(
        &mut self,
        frame: &EffectFrame,
        affected: Vec<Affected>,
        duration: EffectDuration,
    ) {
        for card in affected {
            let Affected::Object(object) = card else {
                continue;
            };
            if let Some(cost) = self.state[object].mana_cost.clone() {
                let embalm = crate::state::card::ActivatedAbilityDefinition::embalm(cost);
                self.apply_continuous_in_frame(
                    frame,
                    vec![card],
                    Modification::GrantActivated(Box::new(embalm)),
                    duration,
                );
            }
        }
    }

    pub(super) fn affected_target(&self, target: Target) -> Option<Affected> {
        match target {
            Target::Player(player) if self.target_is_present(target) => {
                Some(Affected::Player(player))
            }
            Target::Permanent(id) => self.affected_permanent(id),
            _ => None,
        }
    }

    /// Execute one effect. Returns a decision to suspend on, or None if the
    /// effect completed. Branching effects push their branch onto the front
    /// of the frame's queue. A verb over a `Chosen` selector first suspends
    /// on the choice (`Decision::ChooseObject`); the chosen object is bound
    /// to the frame and the verb runs over it.
    pub(crate) fn execute_frame_effect(
        &mut self,
        effect: &Effect,
        frame: &mut EffectFrame,
    ) -> Option<Decision> {
        if frame.chosen.is_none() {
            if let Some((clause, except, optional)) = effect.chosen() {
                // What a sacrifice moves answers a following "if you do"; a
                // declined or impossible choice moves nothing.
                let excluded = self
                    .excluded_objects(except, frame)
                    .filter_map(|object| self.state.permanent_of(object))
                    .collect();
                if matches!(effect, Effect::Sacrifice { .. } | Effect::Move { .. }) {
                    frame.moved.clear();
                    frame.moved_from = Default::default();
                }
                let decision = Decision::ChooseObject {
                    player: frame.controller,
                    clause: clause.clone(),
                    excluded,
                    optional,
                    effect: Box::new(effect.clone()),
                };
                return (!self
                    .choice_candidates(&decision, Asker::Frame(frame))
                    .is_empty())
                .then_some(decision);
            }
        }
        match effect {
            Effect::ChooseDamageSource { effects } => {
                let candidates: Vec<ObjectId> = self
                    .damage_source_choices()
                    .into_iter()
                    .map(|(offered, _)| offered)
                    .collect();
                if candidates.is_empty() {
                    return None;
                }
                Some(Decision::SelectObjects {
                    origin: SelectionOrigin::Other,
                    player: frame.controller,
                    from: None,
                    pool: candidates.clone(),
                    look: None,
                    candidates,
                    selected: Vec::new(),
                    max_total_mana_value: None,
                    slots: None,
                    min: 1,
                    max: 1,
                    distinct_names: false,
                    may: false,
                    walk: None,
                    effects: effects.clone(),
                    if_declined: Vec::new(),
                })
            }
            Effect::ApplyContinuous {
                affected,
                modification,
                duration,
            } => {
                let affected = match modification {
                    // "That card gains '...'" for an ability that works from
                    // another zone (CR 113.6): the card is not a permanent.
                    Modification::GrantActivated(ability)
                        if ability.zone != crate::state::card::ActivationZone::Battlefield =>
                    {
                        self.select(affected, frame)
                            .into_iter()
                            .filter(|&object| {
                                self.state.zones.zone_of(object) == Some(ability.zone.zone())
                            })
                            .map(Affected::Object)
                            .collect()
                    }
                    _ => self.continuous_affected(affected, frame),
                };
                if affected.is_empty() {
                    return None;
                }
                let modification = match (modification, frame.chosen_value.as_deref()) {
                    (Modification::Replacement(effect), _)
                        if matches!(
                            **effect,
                            ReplacementEffect::ModifyDamage {
                                source: DamageSource::Selected,
                                ..
                            }
                        ) =>
                    {
                        let chosen = *frame.selected.first()?;
                        let (_, pinned) = self
                            .damage_source_choices()
                            .into_iter()
                            .find(|(offered, _)| *offered == chosen)?;
                        let mut effect = effect.clone();
                        if let ReplacementEffect::ModifyDamage { source, .. } = &mut *effect {
                            *source = DamageSource::Exact(pinned);
                        }
                        Modification::Replacement(effect)
                    }
                    (
                        Modification::SetChosenColor,
                        Some(crate::state::permanent::ValueChoice::Color(color)),
                    ) => Modification::SetColors([*color].into_iter().collect()),
                    (Modification::SetChosenColor, _) => return None,
                    (
                        Modification::AddChosenCreatureType,
                        Some(crate::state::permanent::ValueChoice::CreatureType(name)),
                    ) => Modification::AddSubtypes(vec![name.clone()]),
                    (Modification::AddChosenCreatureType, _) => return None,
                    (Modification::GrantEmbalm, _) => {
                        self.grant_embalm(frame, affected, *duration);
                        return None;
                    }
                    // "Double the power ... of each creature": each recipient
                    // reads its own amount, all before any record applies
                    // (CR 701.10b, 608.2h).
                    (modification, _)
                        if modification
                            .find_amount(|value| value.needs().affected.then_some(()))
                            .is_some() =>
                    {
                        let resolved: Vec<_> = affected
                            .into_iter()
                            .map(|recipient| {
                                let env = GameValueEnv {
                                    affected_object: match recipient {
                                        Affected::Object(object) => Some(object),
                                        Affected::Player(_) | Affected::NextSpell(_) => None,
                                    },
                                    ..GameValueEnv::resolving(self, frame)
                                };
                                let resolved =
                                    modification.resolve(|value| evaluate_value(&env, value));
                                (recipient, resolved)
                            })
                            .collect();
                        for (recipient, modification) in resolved {
                            self.apply_continuous_in_frame(
                                frame,
                                vec![recipient],
                                modification,
                                *duration,
                            );
                        }
                        return None;
                    }
                    (modification, _) => {
                        modification.resolve(|value| self.effect_value(value, frame))
                    }
                };
                self.apply_continuous_in_frame(frame, affected, modification, *duration);
                None
            }
            Effect::ShareAbilities {
                among,
                keywords,
                protection,
                landwalk,
                duration,
            } => {
                // CR 611.2c: the creatures and the abilities they share are
                // fixed as this resolves; each quality is shared on its own
                // (CR 702.1c).
                let creatures = self.selected_permanents(among, frame);
                let board = self.layer_board();
                let mut shared_keywords = crate::state::card::Keywords::default();
                let mut qualities: Vec<StaticAbility> = Vec::new();
                for &id in &creatures {
                    let view = board.view(id);
                    shared_keywords = shared_keywords.union(view.keywords);
                    for ability in view.static_abilities.iter() {
                        let shared = match ability {
                            StaticAbility::Protection(_) => *protection,
                            StaticAbility::Landwalk(_) => *landwalk,
                            _ => false,
                        };
                        if shared && !qualities.contains(ability) {
                            qualities.push(ability.clone());
                        }
                    }
                }
                let affected: Vec<_> = creatures
                    .iter()
                    .map(|&id| Affected::Object(self.live_permanent(id).object))
                    .collect();
                let shared_keywords = shared_keywords.intersection(*keywords);
                let mut grants = Vec::new();
                if shared_keywords != crate::state::card::Keywords::default() {
                    grants.push(Modification::AddKeywords(shared_keywords));
                }
                grants.extend(
                    qualities
                        .into_iter()
                        .map(|quality| Modification::GrantStatic(Box::new(quality))),
                );
                for grant in grants {
                    self.apply_continuous_in_frame(frame, affected.clone(), grant, *duration);
                }
                None
            }
            Effect::Train => {
                let provenance = CounterProvenance {
                    training: true,
                    ..CounterProvenance::new(EventCause::Effect)
                };
                let batch = self.event_batch(
                    EventBinding::None,
                    self.selected_permanents(&ObjectSelector::This, frame)
                        .into_iter()
                        .filter_map(|id| {
                            Some(ProposedEvent::CounterChange {
                                provenance,
                                target: self.permanent_object(id)?,
                                kind: CounterKind::PlusOnePlusOne,
                                delta: 1,
                                by: Some(frame.controller),
                            })
                        }),
                );
                frame.batch = Some(batch);
                None
            }
            Effect::PutCounters { on, kind, amount } => {
                if !frame.iterating_colors {
                    frame.counters_put = false;
                    frame.counters_put_on.clear();
                }
                let put = |recipient, count| {
                    ProposedEvent::put_counters(recipient, *kind, count, frame.controller)
                };
                let batch = if let Some(slots) = frame.slots(on) {
                    self.event_batch(
                        EventBinding::CountersPut,
                        slots.filter_map(|slot| {
                            put(
                                self.affected_target(slot.target)?,
                                self.effect_value_in(
                                    amount,
                                    frame,
                                    Some(slot),
                                    Asker::Frame(frame),
                                ),
                            )
                        }),
                    )
                } else {
                    let count = self.effect_value(amount, frame);
                    self.event_batch(
                        EventBinding::CountersPut,
                        self.resolve_affected(on, frame)
                            .into_iter()
                            .filter_map(|recipient| put(recipient, count)),
                    )
                };
                frame.batch = Some(batch);
                None
            }
            Effect::AddSpellEntryCounters {
                spell,
                kind,
                amount,
            } => {
                let count = self.effect_value(amount, frame);
                if count <= 0 {
                    return None;
                }
                for object in self.select(spell, frame) {
                    if let Some(index) = self.stack_index_of(Target::StackSpell(object)) {
                        if let StackObject::Spell(stacked) =
                            &mut self.state.stack_objects_mut()[index]
                        {
                            stacked
                                .extra_entry_counters
                                .get_or_insert_with(Default::default)
                                .change(*kind, count);
                        }
                    }
                }
                None
            }
            Effect::PutCountersFrom { from, on } => {
                // "Double the counters on each X" (`from == on`) reads every
                // permanent's own counters; otherwise one source feeds all.
                let shared = (from != on).then(|| self.selected_counters(from, frame));
                let mut events = Vec::new();
                for id in self.selected_permanents(on, frame) {
                    let permanent = self.live_permanent(id);
                    let counters = shared.as_ref().unwrap_or(&permanent.counters);
                    for (kind, delta) in counters.iter() {
                        events.push(ProposedEvent::CounterChange {
                            provenance: crate::flow::proposed_event::CounterProvenance::new(
                                crate::flow::proposed_event::EventCause::Effect,
                            ),
                            target: permanent.object,
                            kind,
                            delta,
                            by: Some(frame.controller),
                        });
                    }
                }
                frame.batch = Some(self.event_batch(EventBinding::None, events));
                None
            }
            Effect::MoveCounters {
                from,
                to,
                kind,
                count,
            } => {
                // CR 122.5 & CR 609.3: moving removes up to the available
                // counters from `from` and puts that many onto `to` in one
                // event batch so replacements and triggers apply to both.
                frame.counters_moved = 0;
                let requested = self.effect_value(count, frame);
                if requested <= 0 {
                    return None;
                }
                let from_ids = self.selected_permanents(from, frame);
                let to_ids = self.selected_permanents(to, frame);
                let ([from_id], [to_id]) = (from_ids.as_slice(), to_ids.as_slice()) else {
                    return None;
                };
                if from_id == to_id {
                    return None;
                }
                // CR 122.5: counters that can't be put on the destination
                // are not removed from the source.
                if !self.can_have_counters_put_on(*to_id) {
                    return None;
                }
                let from_permanent = self.state.permanents[*from_id].as_ref()?;
                let kind = match *kind {
                    Some(kind) => kind,
                    None => {
                        let present: Vec<_> = CounterKind::ALL
                            .into_iter()
                            .filter(|kind| from_permanent.counter_count(*kind) > 0)
                            .collect();
                        // One kind is no choice.
                        match present[..] {
                            [] => return None,
                            [only] => only,
                            _ => {
                                let options = present.into_iter().map(|kind| {
                                    vec![Effect::MoveCounters {
                                        from: from.clone(),
                                        to: to.clone(),
                                        kind: Some(kind),
                                        count: EffectValue::Fixed(requested),
                                    }]
                                });
                                return Some(Decision::ChooseOption {
                                    player: frame.controller,
                                    options: options.collect(),
                                });
                            }
                        }
                    }
                };
                let available = from_permanent.counter_count(kind);
                let amount = available.min(requested);
                if amount <= 0 {
                    return None;
                }
                let (Some(from_object), Some(to_object)) = (
                    self.permanent_object(*from_id),
                    self.permanent_object(*to_id),
                ) else {
                    return None;
                };
                let provenance = crate::flow::proposed_event::CounterProvenance::new(
                    crate::flow::proposed_event::EventCause::Effect,
                );
                let events = [
                    ProposedEvent::CounterChange {
                        provenance,
                        target: from_object,
                        kind,
                        delta: -amount,
                        by: Some(frame.controller),
                    },
                    ProposedEvent::CounterChange {
                        provenance,
                        target: to_object,
                        kind,
                        delta: amount,
                        by: Some(frame.controller),
                    },
                ];
                frame.batch = Some(self.event_batch(EventBinding::CountersMoved, events));
                None
            }
            Effect::AddAnotherCounter { what, kind } => {
                // CR 122.1, 608.2d: the kind is chosen among those present as it resolves.
                let [id] = self.selected_permanents(what, frame)[..] else {
                    return None;
                };
                let permanent = self.state.permanents[id].as_ref()?;
                let kind = match *kind {
                    Some(kind) => kind,
                    None => {
                        let present: Vec<_> = CounterKind::ALL
                            .into_iter()
                            .filter(|kind| permanent.counter_count(*kind) > 0)
                            .collect();
                        match present[..] {
                            [] => return None,
                            [only] => only,
                            _ => {
                                let options = present.into_iter().map(|kind| {
                                    vec![Effect::AddAnotherCounter {
                                        what: what.clone(),
                                        kind: Some(kind),
                                    }]
                                });
                                return Some(Decision::ChooseOption {
                                    player: frame.controller,
                                    options: options.collect(),
                                });
                            }
                        }
                    }
                };
                if permanent.counter_count(kind) <= 0 || !self.can_have_counters_put_on(id) {
                    return None;
                }
                let object = self.permanent_object(id)?;
                frame.batch = Some(self.event_batch(
                    EventBinding::None,
                    [ProposedEvent::CounterChange {
                        provenance: crate::flow::proposed_event::CounterProvenance::new(
                            crate::flow::proposed_event::EventCause::Effect,
                        ),
                        target: object,
                        kind,
                        delta: 1,
                        by: Some(frame.controller),
                    }],
                ));
                None
            }
            Effect::Sacrifice {
                who,
                what,
                optional,
                exploit,
            } => {
                debug_assert!(
                    !optional || what.is_chosen(),
                    "\"you may sacrifice\" chooses among permanents"
                );
                // A player sacrifices only what they control (CR 701.21a).
                let players = self.selected_players(who, frame);
                let events = self
                    .selected_permanents(what, frame)
                    .into_iter()
                    .filter_map(|id| {
                        let permanent = self.state.permanents[id].as_ref()?;
                        players
                            .clone()
                            .any(|player| player == permanent.controller)
                            .then_some(ProposedEvent::Sacrifice {
                                target: permanent.object,
                            })
                    })
                    .collect::<Vec<_>>();
                // The exploit ability's source exploits only while it is
                // still on the battlefield as the ability resolves.
                let exploiter = frame
                    .source_ref()
                    .filter(|&source| *exploit && self.lookup_current_permanent(source).is_ok());
                // "If you do" reads only what the resolving player sacrificed.
                let binding = if let Some(exploiter) = exploiter {
                    EventBinding::Exploit { exploiter }
                } else if *who == PlayerSelector::You {
                    EventBinding::Moved {
                        linked: None,
                        shuffle: false,
                        library_end: None,
                        reveal: false,
                        attacking: None,
                    }
                } else {
                    EventBinding::OwnSacrifices
                };
                frame.batch = Some(self.event_batch(binding, events));
                None
            }
            Effect::Move {
                unrevealed,
                face_down,
                library_end,
                what,
                to,
                tapped,
                transformed,
                attacking,
                attacking_player,
                under,
                with_counters,
                entry_modifications,
                linked,
                optional: _,
                attach_to,
            } => {
                // Select before clearing: a `Moved` selector reads the objects
                // the previous instruction moved (flicker's return).
                let selected = self.select(what, frame);
                frame.moved.clear();
                frame.moved_from = Default::default();
                let source = frame.source_ref();
                // The owner still shuffles when the specific object
                // to be shuffled has left its original zone.
                if selected.is_empty()
                    && *to == ZoneType::Library
                    && library_end.is_none()
                    && *what == ObjectSelector::This
                {
                    if let Some(owner) = source.and_then(|object| self.object_owner(object)) {
                        self.shuffle_library(owner);
                    }
                }
                // "Until this leaves the battlefield" (CR 610.3 pragmatics,
                // Banisher Priest ruling): the exact source must still be on
                // the battlefield; a later incarnation of the same card does
                // not keep the old link alive.
                if *linked == Some(LinkedExile::UntilSourceLeaves)
                    && source.is_none_or(|source| self.lookup_current_permanent(source).is_err())
                {
                    return None;
                }
                let controller = match under {
                    None => Some(frame.controller),
                    Some(EntersUnder::Owner) => None,
                    Some(EntersUnder::Player(who)) => Some(self.selected_player(who, frame)?),
                };
                // "Attached to target opponent" or "to target creature":
                // nothing to attach to once that target is no longer legal.
                let attached_to = match attach_to {
                    None => None,
                    Some(host) => Some(self.attach_host(host, frame)?),
                };
                let mut counters = Counters::default();
                for entry in with_counters {
                    counters.change(entry.kind, self.effect_value(&entry.count, frame).max(0));
                }
                let entry_modifications = (!entry_modifications.is_empty()).then(|| {
                    std::sync::Arc::new(super::proposed_event::EntryModifications {
                        modifications: entry_modifications
                            .iter()
                            .map(|m| m.resolve(|value| self.effect_value(value, frame)))
                            .collect(),
                        source: source.and_then(|source| self.observed_source_definition(source)),
                        controller: frame.controller,
                    })
                });
                let library_top_departure = what.is_library_top();
                let ninja_defender = frame.spent.returned_attack_target();
                let mut events = Vec::new();
                let mut reordered = Vec::new();
                let reads_departed_pt = reads_power_or_toughness(&frame.queue);
                for object in selected {
                    let from = self.state.zones.zone_of(object);
                    // CR 608.2h: a later instruction reads a characteristic-
                    // defined card as it last existed in the graveyard.
                    if reads_departed_pt
                        && from == Some(ZoneType::Graveyard)
                        && self.state[object].pt_cda().is_some()
                    {
                        let (power, toughness) = self.object_pt(object);
                        let departed = DepartedPt {
                            object,
                            power,
                            toughness,
                        };
                        frame.departed_pt = frame
                            .departed_pt
                            .iter()
                            .copied()
                            .chain([departed])
                            .collect();
                    }
                    // "Put that card on top" of the library it is already in
                    // (Cruel Tutor, after its shuffle) only reorders it.
                    if let (Some(ZoneType::Library), ZoneType::Library, Some(_)) =
                        (from, *to, library_end)
                    {
                        reordered.push(object);
                        continue;
                    }
                    // A token cannot return after leaving the battlefield (CR 111.7).
                    if *to == ZoneType::Battlefield
                        && !self.state[object].is_card()
                        && from != Some(ZoneType::Battlefield)
                    {
                        continue;
                    }
                    // A looked-at card leaving for a public zone leaves an
                    // identified position; one taken into the hand unrevealed
                    // keeps which looked-at card it was private.
                    let inspected_library_departure = !library_top_departure
                        && from == Some(ZoneType::Library)
                        && matches!(what, ObjectSelector::Selected | ObjectSelector::Unselected)
                        && frame.selected_from.is_none()
                        && !(*to == ZoneType::Hand && *unrevealed);
                    let library_departure = if library_top_departure {
                        LibraryDeparture::Top
                    } else if inspected_library_departure {
                        LibraryDeparture::Inspected
                    } else {
                        LibraryDeparture::Unspecified
                    };
                    let entry = if *to == ZoneType::Battlefield {
                        ZoneEntry {
                            // CR 702.49a: ninjutsu enters attacking the returned
                            // creature's defender, if it is still attackable.
                            attack_target: ninja_defender.filter(|&defender| {
                                *attacking
                                    && self.state.combat.is_some()
                                    && self
                                        .attack_targets(frame.controller)
                                        .any(|target| target == defender)
                            }),
                            tapped: *tapped,
                            face: if *transformed {
                                EntryFace::Transformed
                            } else {
                                EntryFace::Front
                            },
                            counters: counters.clone(),
                            entry_modifications: entry_modifications.clone(),
                            controller,
                            attached_to,
                            library_departure,
                            ..ZoneEntry::default()
                        }
                    } else {
                        // "exile it with a stash counter on it" (CR 122.1) or
                        // "exile them face down" (CR 406.3).
                        ZoneEntry {
                            face_down: *face_down && *to == ZoneType::Exile,
                            counters: counters.clone(),
                            library_departure,
                            discard: (from == Some(ZoneType::Hand) && *to == ZoneType::Graveyard)
                                .then(|| DiscardCause::effect(frame)),
                            ..ZoneEntry::default()
                        }
                    };
                    events.push(self.zone_move_proposal(object, *to, entry));
                }
                let order =
                    library_end.and_then(|end| self.reorder_library_cards(reordered, end, frame));
                frame.batch = Some(
                    self.event_batch(
                        EventBinding::Moved {
                            linked: linked.and_then(|linked| {
                                self.linked_ability_source(frame)
                                    .map(|source| (source, linked))
                            }),
                            shuffle: *to == ZoneType::Library && library_end.is_none(),
                            library_end: *library_end,
                            reveal: *to == ZoneType::Hand && !unrevealed,
                            attacking: (*attacking
                                && *to == ZoneType::Battlefield
                                && ninja_defender.is_none())
                            .then(|| match attacking_player {
                                None => Some(
                                    crate::flow::proposed_event::AttackingDestination::AnyDefender,
                                ),
                                // An unresolved player means the arrival is
                                // not attacking (CR 506.3b).
                                Some(selector) => self
                                    .selected_player(selector, frame)
                                    .map(crate::flow::proposed_event::AttackingDestination::Player),
                            })
                            .flatten(),
                        },
                        events,
                    ),
                );
                order
            }
            Effect::Prepare { what } | Effect::Unprepare { what } => {
                for id in self.selected_permanents(what, frame) {
                    if matches!(effect, Effect::Prepare { .. }) {
                        self.prepare(id);
                    } else {
                        self.unprepare(self.live_permanent(id).object);
                    }
                }
                None
            }
            Effect::SetClassLevel(level) => {
                if let Some(id) = self.source_permanent_id(frame) {
                    self.set_class_level(id, *level);
                }
                None
            }
            Effect::Suspect { what } => {
                for id in self.selected_permanents(what, frame) {
                    self.suspect(id);
                }
                None
            }
            Effect::PhaseOut { what } => {
                let selected = self.selected_permanents(what, frame);
                self.phase_out(selected);
                None
            }
            Effect::Harness { what } => {
                for id in self.selected_permanents(what, frame) {
                    self.harness(id);
                }
                None
            }
            Effect::Tap { what } => {
                self.break_simultaneous_batch();
                for id in self.selected_permanents(what, frame) {
                    self.tap_in_batch(id, false);
                }
                None
            }
            Effect::Unattach { what } => {
                for id in self.selected_permanents(what, frame) {
                    if let Some(permanent) = self.state.permanents[id].as_mut() {
                        permanent.attached_to = None;
                    }
                }
                None
            }
            Effect::Untap { what } => {
                for id in self.selected_permanents(what, frame) {
                    self.untap_permanent(id);
                }
                None
            }
            Effect::RemoveAllCounters { from, kind } => {
                let kinds = match kind {
                    Some(kind) => std::slice::from_ref(kind),
                    None => &CounterKind::ALL[..],
                };
                for affected in self.resolve_affected(from, frame) {
                    match affected {
                        Affected::Object(object) => {
                            let Ok(id) = self.lookup_current_permanent(object) else {
                                continue;
                            };
                            for &kind in kinds {
                                let count = self.state.permanents[id]
                                    .as_ref()
                                    .map_or(0, |permanent| permanent.counter_count(kind));
                                if count > 0 {
                                    self.change_counters(id, kind, -count);
                                }
                            }
                        }
                        // Players hold counters too (CR 122.1: poison, energy, ...).
                        Affected::Player(player) => {
                            for &kind in kinds {
                                let count = self.state.players[player.0].counters.get(kind);
                                if count > 0 {
                                    self.apply_immediate_event(
                                        ProposedEvent::PlayerCounterChange {
                                            player,
                                            kind,
                                            delta: -count,
                                            by: None,
                                        },
                                    );
                                }
                            }
                        }
                        _ => {}
                    }
                }
                None
            }
            Effect::RemoveCounters {
                from,
                count,
                optional,
                chosen,
            } => {
                let permanents = self.selected_permanents(from, frame);
                let mut remaining = self.effect_value(count, frame);
                // A card in exile keeps counters too (CR 122.1, 702.62a).
                if permanents.is_empty() && !self.state.object_counters.is_empty() {
                    if let Some(kind) = *chosen {
                        for object in self.select(from, frame) {
                            frame.counters_removed +=
                                self.remove_exiled_counters(object, kind, remaining);
                        }
                        return None;
                    }
                }
                if let Some(kind) = *chosen {
                    for &id in &permanents {
                        let present = |game: &Self| {
                            game.state.permanents[id]
                                .as_ref()
                                .map_or(0, |permanent| permanent.counter_count(kind))
                        };
                        let before = present(self);
                        if before > 0 {
                            self.change_counters(id, kind, -1);
                            frame.counters_removed += before - present(self);
                        }
                    }
                    remaining -= 1;
                }
                // Choosing among kinds continues on one permanent only.
                let [permanent_id] = permanents[..] else {
                    return None;
                };
                let permanent = self.state.permanents[permanent_id].as_ref()?;
                let mut options: Vec<Vec<Effect>> = CounterKind::ALL
                    .into_iter()
                    .filter(|kind| remaining > 0 && permanent.counter_count(*kind) > 0)
                    .map(|kind| {
                        vec![Effect::RemoveCounters {
                            from: from.clone(),
                            count: EffectValue::Fixed(remaining),
                            optional: *optional,
                            chosen: Some(kind),
                        }]
                    })
                    .collect();
                if options.is_empty() {
                    return None;
                }
                // "Up to": stopping is a legal choice. Otherwise every
                // remaining counter must go while any is left.
                if *optional {
                    options.push(Vec::new());
                }
                Some(Decision::ChooseOption {
                    player: frame.controller,
                    options,
                })
            }
            Effect::Destroy {
                what,
                cant_regenerate,
            } => {
                // One simultaneous destruction: leave-the-battlefield
                // abilities look back at the permanents as they all were
                // before it (CR 603.10a).
                let events = self
                    .selected_permanents(what, frame)
                    .into_iter()
                    .filter_map(|id| self.permanent_object(id))
                    .map(|target| ProposedEvent::Destroy {
                        target,
                        cause: EventCause::Effect,
                        cant_regenerate: *cant_regenerate,
                    });
                frame.batch = Some(self.event_batch(EventBinding::Destroyed, events));
                None
            }
            Effect::DistributeCountersToTappedOpponentCreatures { kind, count } => {
                self.distribute_counters(frame.controller, *kind, *count)
            }
            Effect::ExchangeLifeTotals { with } => {
                frame.life_lost = 0;
                let other = self.selected_player(with, frame)?;
                let me = frame.controller;
                let life = |game: &Self, player: PlayerId| game.state.players[player.0].life;
                let (mine, theirs) = (life(self, me), life(self, other));
                let (high, low) = if mine > theirs {
                    (me, other)
                } else {
                    (other, me)
                };
                if other == me
                    || mine == theirs
                    || self.life_total_cant_change(high)
                    || !self.can_gain_life(low)
                {
                    return None;
                }
                let diff = (mine - theirs).abs();
                frame.batch = Some(self.event_batch(
                    EventBinding::LifeExchange { player: me },
                    [
                        ProposedEvent::LifeChange {
                            lifelink: None,
                            player: high,
                            delta: -diff,
                        },
                        ProposedEvent::LifeChange {
                            lifelink: None,
                            player: low,
                            delta: diff,
                        },
                    ],
                ));
                None
            }
            Effect::SetLifeTotal { who, amount } => {
                let total = self.effect_value(amount, frame);
                let events: Vec<ProposedEvent> = self
                    .selected_players(who, frame)
                    .filter_map(|player| {
                        let delta = total.saturating_sub(self.state.players[player.0].life);
                        let possible = match delta.signum() {
                            0 => false,
                            1 => self.can_gain_life(player),
                            _ => !self.life_total_cant_change(player),
                        };
                        possible.then_some(ProposedEvent::LifeChange {
                            lifelink: None,
                            player,
                            delta,
                        })
                    })
                    .collect();
                frame.batch = Some(self.event_batch(EventBinding::None, events));
                None
            }
            Effect::RevealTopCrossLoseLife { players } => {
                let players: Vec<PlayerId> = self.selected_players(players, frame).collect();
                let tops: Vec<Option<ObjectId>> = players
                    .iter()
                    .map(|&player| self.library_top_objects(player, 1).into_iter().next())
                    .collect();
                let revealed: Vec<ObjectId> = tops.iter().flatten().copied().collect();
                self.reveal_cards(&revealed);
                for (&player, top) in players.iter().zip(&tops) {
                    if let Some(top) = top {
                        self.reveal_library_objects(player, &[*top]);
                    }
                }
                let losses: Vec<ProposedEvent> = players
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &player)| {
                        let other = tops
                            .iter()
                            .enumerate()
                            .filter(|&(j, _)| j != i)
                            .find_map(|(_, top)| *top)?;
                        let amount = i32::from(self.object_mana_value(other));
                        (amount > 0).then_some(ProposedEvent::LifeChange {
                            lifelink: None,
                            player,
                            delta: -amount,
                        })
                    })
                    .collect();
                frame.this_way = revealed;
                if !losses.is_empty() {
                    frame.batch = Some(self.event_batch(EventBinding::None, losses));
                }
                None
            }
            Effect::DrainLife { amount } => {
                let amount = self.effect_value(amount, frame).max(0);
                frame.batch = Some(self.event_batch(
                    EventBinding::None,
                    [
                        ProposedEvent::LifeChange {
                            lifelink: None,
                            player: PlayerId(1 - frame.controller.0),
                            delta: -amount,
                        },
                        ProposedEvent::LifeChange {
                            lifelink: None,
                            player: frame.controller,
                            delta: amount,
                        },
                    ],
                ));
                None
            }
            Effect::MillCards { count, player } => {
                let count = self.effect_value(count, frame).max(0);
                let events: Vec<_> = self
                    .selected_players(player, frame)
                    .map(|player| ProposedEvent::Mill { player, count })
                    .collect();
                frame.this_way.clear();
                frame.batch = Some(self.event_batch(EventBinding::Milled, events));
                None
            }
            Effect::MillUntil { player, predicate } => {
                let mut object_ids = Vec::new();
                for player in self.selected_players(player, frame) {
                    let start = object_ids.len();
                    for object_id in self.library_top_objects(player, usize::MAX) {
                        let definition = self.state[object_id].definition_id;
                        self.emit(GameEvent::CardRevealed {
                            owner: player,
                            definition,
                        });
                        self.reveal_in_library(&[object_id]);
                        object_ids.push(object_id);
                        if self.object_matches_predicate(object_id, predicate, Asker::Frame(frame))
                        {
                            break;
                        }
                    }
                    self.remember_decklist(player, &object_ids[start..]);
                }
                frame.this_way.clear();
                frame.batch = Some(self.event_batch(
                    EventBinding::Milled,
                    object_ids.into_iter().map(|object| {
                        self.zone_move_proposal(
                            object,
                            ZoneType::Graveyard,
                            ZoneEntry::library_top(),
                        )
                    }),
                ));
                None
            }
            Effect::SelectObjects {
                from,
                predicate,
                max_mana_value,
                max_total_mana_value,
                exact_mana_value,
                slots,
                slot_per_color,
                min,
                max,
                may,
                distinct_names,
                random,
                effects,
                if_declined,
            } => {
                // One predicate, read once, both offers the candidates and
                // is stored as the selection's sampling commitment. A mana
                // value bound read now ("less than or equal to the number of
                // lands you control") joins it, so the offer shows the limit;
                // a bound below zero admits no card.
                let color_slots: Vec<CardPredicate>;
                let slots = if *slot_per_color {
                    let colors = self.colors_among_permanents(
                        frame.controller,
                        &CardPredicate::default(),
                        Asker::Frame(frame),
                    );
                    color_slots = Color::COLORS
                        .into_iter()
                        .filter(|color| colors & color.bit() != 0)
                        .map(|color| CardPredicate {
                            colors_any: vec![color],
                            ..CardPredicate::default()
                        })
                        .collect();
                    &color_slots
                } else {
                    slots
                };
                let mut predicate = self.captured_selection_predicate(predicate, frame);
                let max_mv = max_mana_value
                    .as_ref()
                    .map(|value| self.effect_value(value, frame));
                // A total budget is read once; a negative one admits no pick.
                let total_mv = max_total_mana_value
                    .as_ref()
                    .map(|value| self.effect_value(value, frame));
                let exact_mv = exact_mana_value
                    .as_ref()
                    .map(|value| self.effect_value(value, frame));
                let exact_bound = exact_mv.and_then(|exact| u8::try_from(exact).ok());
                let mut admits_none = max_mv.is_some_and(|limit| limit < 0)
                    || total_mv.is_some_and(|limit| limit < 0)
                    || (exact_mv.is_some() && exact_bound.is_none());
                if let Some(bound) = max_mv.and_then(|limit| u8::try_from(limit).ok()) {
                    let predicate = predicate.to_mut();
                    predicate.max_mana_value = Some(
                        predicate
                            .max_mana_value
                            .map_or(bound, |printed| printed.min(bound)),
                    );
                }
                if let Some(exact) = exact_bound {
                    // Exactly N narrows both bounds; a printed bound that
                    // excludes N leaves nothing to offer.
                    let predicate = predicate.to_mut();
                    admits_none |= predicate.min_mana_value.is_some_and(|min| min > exact)
                        || predicate.max_mana_value.is_some_and(|max| max < exact);
                    predicate.min_mana_value = Some(exact);
                    predicate.max_mana_value = Some(exact);
                }
                // A selection from a zone or from milled cards chooses cards, so
                // a transient token there is not a candidate. Other selectors
                // name objects: "create a token, then attach this to it" selects
                // the token through `CreatedThisWay`.
                let cards_only = matches!(
                    from,
                    ObjectSelector::Zone(_)
                        | ObjectSelector::ZoneOf { .. }
                        | ObjectSelector::CardsThisWay
                        | ObjectSelector::LibraryTop(_)
                        | ObjectSelector::LibraryTopOf { .. }
                );
                let outside = *from == ObjectSelector::OutsideGame;
                // A search of the library and outside the game (CR 400.11)
                // pools both; outside-game cards match by printing.
                let searches_both = matches!(
                    from,
                    ObjectSelector::Union(members)
                        if members.contains(&ObjectSelector::OutsideGame)
                            && members.contains(&ObjectSelector::Zone(ZoneType::Library))
                );
                let outside_pool = if outside || searches_both {
                    self.outside_game_candidates(frame.controller, &predicate, Asker::Frame(frame))
                } else {
                    Vec::new()
                };
                let pool = if outside {
                    outside_pool.clone()
                } else {
                    self.select(from, frame)
                };
                // Choosing from another player's hand is looking at it; a
                // random pick looks at nothing.
                if let Some((owner, ZoneType::Hand)) = self.selection_zone(from, frame) {
                    if !*random && owner != frame.controller {
                        self.remember_hand(owner);
                    }
                }
                let library_top = from.is_library_top();
                // Whose library the chooser looks into; only a player's own
                // look is that player's memory of it.
                let library_owner = self
                    .library_top_owner(from, frame)
                    .unwrap_or(frame.controller);
                if library_top && library_owner == frame.controller {
                    self.remember_library_objects(frame.controller, &pool);
                }
                // Outside-game candidates already match the predicate's
                // printing.
                let candidates: Vec<_> = if admits_none {
                    Vec::new()
                } else if outside {
                    pool.clone()
                } else {
                    let graveyard_types = *from == ObjectSelector::Zone(ZoneType::Graveyard)
                        && predicate.only_card_types();
                    pool.iter()
                        .copied()
                        .filter(|&object| {
                            if searches_both && self.state.zones.zone_of(object).is_none() {
                                return outside_pool.contains(&object);
                            }
                            if cards_only && self.state.card_of(object).is_none() {
                                return false;
                            }
                            if *from == ObjectSelector::CardsThisWay
                                && *predicate != CardPredicate::default()
                                && frame.hidden_this_way.contains(&object)
                            {
                                return false;
                            }
                            let matches = if graveyard_types {
                                let types = &self.state[object].types.types;
                                predicate.matches_card_types(|ty| types.contains(&ty))
                            } else if slots.is_empty() {
                                self.object_matches_predicate(
                                    object,
                                    &predicate,
                                    Asker::Frame(frame),
                                )
                            } else {
                                slots.iter().any(|slot| {
                                    self.object_matches_predicate(object, slot, Asker::Frame(frame))
                                })
                            };
                            matches
                                && total_mv.is_none_or(|limit| {
                                    i32::from(self.object_mana_value(object)) <= limit
                                })
                        })
                        .collect()
                };
                let mut max = self.effect_value(max, frame).max(0) as usize;
                if *slot_per_color && slots.is_empty() {
                    // No colors among your permanents: no card to choose.
                    max = 0;
                }
                if !slots.is_empty() {
                    max = max.min(self.filled_selection_slots(
                        slots.iter(),
                        candidates.iter().copied(),
                        Asker::Frame(frame),
                    ));
                }
                let available = if *distinct_names {
                    candidates
                        .iter()
                        .map(|&object| self.state.entry_object(object).name.as_str())
                        .collect::<std::collections::HashSet<_>>()
                        .len()
                } else {
                    candidates.len()
                };
                // A total budget caps how many cards can be chosen at all:
                // count the cheapest candidates that fit under it.
                if let Some(limit) = total_mv {
                    let mut values: Vec<i32> = candidates
                        .iter()
                        .map(|&object| i32::from(self.object_mana_value(object)))
                        .collect();
                    values.sort_unstable();
                    let mut spent = 0;
                    let affordable = values
                        .into_iter()
                        .take_while(|value| {
                            spent += value;
                            spent <= limit
                        })
                        .count();
                    max = max.min(affordable);
                }
                let min = (*min).min(max);
                let can_select = max > 0 && available > 0 && (!*may || available >= min);
                let min = min.min(available);
                if self.selection_zone(from, frame) == Some((frame.controller, ZoneType::Library))
                    || searches_both
                {
                    frame.complete_with_event(GameEvent::LibrarySearched {
                        player: frame.controller,
                    });
                }
                if !can_select {
                    frame.select_scope(Vec::new(), pool, None, if_declined.clone());
                    None
                } else if *random {
                    // Nobody chooses (CR 701.9a): draw the cards from the
                    // game's own generator, so clones of one state agree.
                    let chosen: Vec<ObjectId> = candidates
                        .choose_multiple(self.state.rng_mut(), max.min(candidates.len()))
                        .copied()
                        .collect();
                    let unchosen = pool
                        .into_iter()
                        .filter(|object| !chosen.contains(object))
                        .collect();
                    frame.select_scope(chosen, unchosen, None, effects.clone());
                    None
                } else {
                    let look = self.library_look(library_owner, from, &pool);
                    let selection = |owner, zone| {
                        Arc::new(ZoneSelection {
                            owner,
                            zone,
                            predicate: predicate.into_owned(),
                        })
                    };
                    Some(Decision::SelectObjects {
                        origin: match from {
                            ObjectSelector::OutsideGame => {
                                super::decision::SelectionOrigin::OutsideGame
                            }
                            _ if searches_both => super::decision::SelectionOrigin::OutsideGame,
                            ObjectSelector::CardsThisWay => {
                                super::decision::SelectionOrigin::Milled
                            }
                            ObjectSelector::Zone(ZoneType::Library)
                            | ObjectSelector::ZoneOf {
                                zone: ZoneType::Library,
                                ..
                            }
                            | ObjectSelector::LibraryTop(_)
                            | ObjectSelector::LibraryTopOf { .. } => {
                                super::decision::SelectionOrigin::Library
                            }
                            ObjectSelector::Zone(ZoneType::Hand) => {
                                super::decision::SelectionOrigin::Hand
                            }
                            _ => super::decision::SelectionOrigin::Other,
                        },
                        player: frame.controller,
                        from: if library_top {
                            Some(SelectionDomain::LibraryTop(selection(
                                library_owner,
                                ZoneType::Library,
                            )))
                        } else if look.is_some() {
                            Some(SelectionDomain::LibraryPool(selection(
                                frame.controller,
                                ZoneType::Library,
                            )))
                        } else {
                            self.selection_zone(from, frame)
                                .map(|(owner, zone)| SelectionDomain::Zone(selection(owner, zone)))
                        },
                        pool,
                        look,
                        candidates,
                        selected: Vec::new(),
                        max_total_mana_value: total_mv
                            .map(|limit| u8::try_from(limit).unwrap_or(u8::MAX)),
                        slots: (!slots.is_empty()).then(|| slots.as_slice().into()),
                        min,
                        max,
                        may: *may,
                        distinct_names: *distinct_names,
                        effects: effects.clone(),
                        if_declined: if_declined.clone(),
                        walk: None,
                    })
                }
            }
            Effect::SelectTargetRequirement { index } => {
                frame.active_requirement = *index;
                None
            }
            Effect::TargetClause { .. } => unreachable!("clauses are bound before resolution"),

            Effect::DiscardHand { who } => {
                let players = self.selected_players(who, frame);
                let hands = players.flat_map(|player| {
                    self.state
                        .zone_cards(ZoneType::Hand, player)
                        .map(|card| self.state.object_of(card))
                });
                frame.batch = Some(self.discard_batch(
                    EventBinding::ThisWay,
                    DiscardCause::effect(frame),
                    hands,
                ));
                None
            }
            // Cards already picked, one per chooser or more, leave together.
            Effect::DiscardCards { what } => {
                let mut cards = self.select(what, frame);
                // Only a card in a hand can be discarded (CR 701.9a).
                cards.retain(|&card| self.state.zones.zone_of(card) == Some(ZoneType::Hand));
                frame.this_way.clear();
                frame.batch = Some(self.discard_batch(
                    EventBinding::ThisWay,
                    DiscardCause::effect(frame),
                    cards,
                ));
                None
            }
            Effect::Discard { who, count } => {
                frame.this_way.clear();
                let count = self.effect_value(count, frame);
                if count <= 0 {
                    return None;
                }
                let affected: Vec<PlayerId> = self.selected_players(who, frame).collect();
                let mut waiting = [self.active_player(), self.non_active_player()]
                    .into_iter()
                    .filter(|&player| affected.contains(&player) && self.hand_size(player) > 0);
                let player = waiting.next()?;
                match waiting.next() {
                    None => Some(Decision::Discard {
                        player,
                        remaining: (count as usize)
                            .min(self.state.zone_cards(ZoneType::Hand, player).count()),
                        selected: Vec::new(),
                    }),
                    Some(other) => self.walk_selection(
                        SelectionWalk {
                            from: ObjectSelector::Zone(ZoneType::Hand),
                            own: true,
                            by_you: false,
                            min: count.into(),
                            max: Some(count.into()),
                            max_total_power: None,
                            waiting: vec![player, other],
                            chosen: Vec::new(),
                            unchosen: Vec::new(),
                            discard_in_place: true,
                        },
                        vec![Effect::DiscardCards {
                            what: ObjectSelector::Selected,
                        }],
                        frame,
                    ),
                }
            }
            Effect::CopyTriggeringObject => {
                let departed = self.frame_departed(frame).cloned();
                self.choose_copy_targets(frame.context?, frame.controller, &[], departed.as_deref())
            }
            Effect::ChangeTarget { what, may_keep } => {
                let object = self
                    .select_stack_target(what, frame)
                    .filter(|target| self.stack_index_of(*target).is_some())?;
                self.next_retarget(
                    frame.controller,
                    super::retarget::Retargeted::Stack(object),
                    Vec::new(),
                    *may_keep,
                )
            }
            Effect::AdditionalCombatPhase {
                attackers,
                followed_by_main,
                after_main,
            } => {
                // CR 500.8: "after this main phase" adds nothing outside a main phase.
                if (*followed_by_main || *after_main) && !self.state.turn.can_cast_sorceries() {
                    return None;
                }
                self.state
                    .push_additional_combat(crate::flow::turn::AdditionalCombat {
                        attackers: attackers.as_deref().cloned(),
                        followed_by_main: *followed_by_main,
                        after_main: *after_main,
                    });
                None
            }
            Effect::AdditionalStep { step } => {
                self.state.add_additional_step(*step);
                None
            }
            Effect::TakeExtraTurn { during } => {
                self.state.push_extra_turn(crate::flow::turn::ExtraTurn {
                    player: frame.controller,
                    during: during.clone(),
                    source: frame.source_identity.filter(|_| !during.is_empty()),
                });
                None
            }
            Effect::CopySpell {
                what,
                exceptions,
                targets,
            } => {
                let original = self.select_stack_target(what, frame)?;
                let resolved = self.resolve_copy_exceptions(exceptions, frame);
                let departed = self.frame_departed(frame).cloned();
                let selector = match targets {
                    CopyTargets::MayChooseNew => {
                        return self.choose_copy_targets(
                            original,
                            frame.controller,
                            &resolved,
                            departed.as_deref(),
                        );
                    }
                    CopyTargets::Each(selector) | CopyTargets::Set(selector) => selector,
                    CopyTargets::Keep => {
                        frame.created.clear();
                        if let Some(Target::StackSpell(copy)) = self.copy_stack_object(
                            original,
                            frame.controller,
                            &resolved,
                            departed.as_deref(),
                        ) {
                            frame.created.push(copy);
                        }
                        return None;
                    }
                };
                let candidates = self
                    .selected_permanents(selector, frame)
                    .into_iter()
                    .map(Target::Permanent);
                let legal = self.legal_spell_copy_targets(
                    original,
                    frame.controller,
                    &resolved,
                    candidates,
                    departed.as_deref(),
                );
                if matches!(targets, CopyTargets::Set(_)) && legal.len() > 1 {
                    let objects: Vec<_> = legal
                        .iter()
                        .filter_map(|target| self.target_object(*target))
                        .collect();
                    return Some(Decision::SelectObjects {
                        origin: SelectionOrigin::Other,
                        player: frame.controller,
                        from: None,
                        pool: objects.clone(),
                        look: None,
                        candidates: objects,
                        selected: Vec::new(),
                        max_total_mana_value: None,
                        slots: None,
                        min: 1,
                        max: 1,
                        distinct_names: false,
                        may: false,
                        walk: None,
                        effects: vec![Effect::CopySpell {
                            what: what.clone(),
                            exceptions: exceptions.clone(),
                            targets: CopyTargets::Set(ObjectSelector::Selected),
                        }],
                        if_declined: Vec::new(),
                    });
                }
                if legal.len() > 1 {
                    return Some(Decision::OrderSpellCopies {
                        player: frame.controller,
                        spell: original,
                        exceptions: resolved,
                        recipients: legal
                            .into_iter()
                            .map(|target| self.target_object(target).expect("live copy recipient"))
                            .collect(),
                        next: 0,
                    });
                }
                self.publish_spell_copies(
                    original,
                    frame.controller,
                    &resolved,
                    legal,
                    departed.as_deref(),
                );
                None
            }
            Effect::WinGame => {
                self.win_game(frame.controller);
                None
            }
            Effect::LoseGame => {
                self.lose_game(frame.controller);
                None
            }
            Effect::EndTheTurn => {
                // CR 725.1a: collect occurrences from earlier instructions
                // before discarding them. Later triggers wait for cleanup.
                self.collect_waiting_triggers();
                self.state.pending_triggers_mut().clear();
                self.capture_resolution(frame);
                *frame = EffectFrame {
                    batch: Some(self.exile_stack()),
                    completion: FrameCompletion::EndTurn,
                    ..EffectFrame::new(frame.controller, Vec::new())
                };
                None
            }
            Effect::ControlPlayer { player, duration } => {
                for player in self.selected_players(player, frame).collect::<Vec<_>>() {
                    self.state
                        .push_player_control(crate::flow::turn::PlayerControl {
                            player,
                            controller: frame.controller,
                            duration: *duration,
                            active: false,
                        });
                }
                None
            }
            Effect::ExileMeldPair { .. } => {
                let source = frame.source_ref()?;
                let Some(chosen) = frame.chosen else {
                    return Some(Decision::ChooseObject {
                        player: frame.controller,
                        clause: ObjectClause::creature_you_control(),
                        excluded: self.source_permanent_id(frame).into_iter().collect(),
                        optional: false,
                        effect: Box::new(effect.clone()),
                    });
                };
                let events = [source, chosen].into_iter().map(|object| {
                    self.zone_move_proposal(object, ZoneType::Exile, Default::default())
                });
                frame.batch = Some(self.event_batch(
                    EventBinding::Moved {
                        linked: None,
                        shuffle: false,
                        library_end: None,
                        reveal: false,
                        attacking: None,
                    },
                    events,
                ));
                None
            }
            Effect::MeldExiled { fronts, result } => {
                let [first, second] = *frame.moved.as_slice() else {
                    return None;
                };
                let cards = [self.state.card_of(first)?, self.state.card_of(second)?];
                let content = crate::cards::content_pack::default_content_pack();
                for ((object, card), name) in [first, second].into_iter().zip(cards).zip(fronts) {
                    if self.state.zones.zone_of(object) != Some(ZoneType::Exile)
                        || content.definition(self.state.cards[card].definition)?.name != *name
                    {
                        return None;
                    }
                }
                let entry = ZoneEntry {
                    face: EntryFace::Melded {
                        partner: cards[1],
                        result: content.definition_id(result)?,
                    },
                    ..Default::default()
                };
                frame.batch = Some(self.event_batch(
                    EventBinding::None,
                    [self.zone_move_proposal(first, ZoneType::Battlefield, entry)],
                ));
                None
            }
            Effect::SetDayNight(to) => {
                // Match what turned over now: a later instruction can turn
                // it back before the resolution ends (CR 603.2).
                self.set_day_night(*to);
                self.process_game_events();
                None
            }
            Effect::Transform { what, may } => {
                let cause = crate::flow::zones::TransformCause::Instruction;
                let selected = if *what == ObjectSelector::This {
                    // CR 701.27g: only if it hasn't turned over since this
                    // ability went on the stack.
                    let id = self.source_permanent_id(frame)?;
                    let unchanged =
                        frame.source_transforms == self.state.permanents[id].as_ref()?.transforms;
                    if unchanged {
                        vec![id]
                    } else {
                        Vec::new()
                    }
                } else {
                    self.selected_permanents(what, frame)
                };
                let selected: Vec<_> = selected
                    .into_iter()
                    .filter(|id| !*may || self.can_transform(*id, cause))
                    .collect();
                if selected.is_empty() {
                    return None;
                }
                if *may {
                    let mut payment = PaymentProgress::new(
                        frame.controller,
                        vec![CostComponent::mana(ManaCost::default())],
                        vec![Effect::Transform {
                            what: what.clone(),
                            may: false,
                        }],
                        Vec::new(),
                    );
                    payment.spends = None;
                    return Some(payment.decision());
                }
                for id in selected {
                    self.transform_permanent(id, cause);
                }
                None
            }
            Effect::GainControl {
                player,
                what,
                duration,
            } => {
                // "If they do" (CR 608.2c) names the permanents whose
                // control actually changed to the player, bound as `Moved`.
                frame.moved.clear();
                frame.moved_from = Default::default();
                let player = self.selected_player(player, frame)?;
                let mut affected = Vec::new();
                for id in self.selected_permanents(what, frame) {
                    let permanent = self.live_permanent(id);
                    affected.push(Affected::Object(permanent.object));
                    if permanent.controller != player {
                        frame.moved.push(permanent.object);
                    }
                }
                self.record_continuous(
                    frame.source(),
                    frame.source_ref(),
                    player,
                    affected,
                    Modification::Control,
                    *duration,
                );
                frame.moved.retain(|&object| {
                    self.state
                        .permanent_of(object)
                        .is_some_and(|id| self.live_permanent(id).controller == player)
                });
                None
            }
            Effect::ExchangeControl { what } => {
                let pair = self.selected_permanents(what, frame);
                let [first, second] = pair[..] else {
                    return None;
                };
                let first_controller = self.live_permanent(first).controller;
                let second_controller = self.live_permanent(second).controller;
                if first_controller == second_controller {
                    return None;
                }
                for (player, id) in [(second_controller, first), (first_controller, second)] {
                    let affected = self.affected_permanent(id);
                    self.record_continuous(
                        frame.source(),
                        frame.source_ref(),
                        player,
                        affected,
                        Modification::Control,
                        EffectDuration::Indefinite,
                    );
                }
                None
            }
            Effect::Airbend { what } => {
                let events: Vec<_> = self
                    .select(what, frame)
                    .into_iter()
                    .filter(|&object| {
                        matches!(
                            self.state.zones.zone_of(object),
                            Some(ZoneType::Battlefield | ZoneType::Stack)
                        )
                    })
                    .map(|object| {
                        self.zone_move_proposal(object, ZoneType::Exile, ZoneEntry::default())
                    })
                    .collect();
                if !events.is_empty() {
                    frame.batch = Some(self.event_batch(
                        EventBinding::Bending {
                            player: frame.controller,
                            kind: crate::flow::turn::Bending::Air,
                        },
                        events,
                    ));
                }
                None
            }
            Effect::GrantPlay {
                what,
                until,
                terms,
                to_owner,
                keyword,
            } => {
                let origin = frame
                    .source_ref()
                    .map(|source| self.state.source_base(source).0);
                let group = terms
                    .one_of
                    .then(|| self.state.cast_permissions.next_group());
                for object in self.select(what, frame) {
                    if self.state.card_of(object).is_none() {
                        continue;
                    }
                    let zone = self.state.zones.zone_of(object);
                    if !matches!(zone, Some(ZoneType::Exile | ZoneType::Graveyard))
                        || (*until == PlayDuration::WhileInExileAfterThisTurn
                            && zone != Some(ZoneType::Exile))
                    {
                        continue;
                    }
                    let reads_source = terms
                        .condition
                        .as_ref()
                        .is_some_and(|c| !c.needs().fits(ValueNeeds::default()));
                    let grant = PlayGrant {
                        origin,
                        group,
                        keyword: *keyword,
                        source: match until {
                            PlayDuration::WhileControllingSource
                            | PlayDuration::WhileSourceOnBattlefield
                            | PlayDuration::WhileSourceFunctions => frame.source_ref(),
                            _ => frame.source_ref().filter(|_| reads_source),
                        },
                        ..self.bind_play_grant(
                            object,
                            if *to_owner {
                                self.state[object].owner
                            } else {
                                frame.controller
                            },
                            *until,
                            (**terms).clone(),
                        )
                    };
                    self.state.cast_permissions_mut().grant(grant);
                }
                None
            }
            Effect::ExileLinked {
                chooser,
                zone,
                predicate,
                up_to,
                until,
                terms,
                player,
                ..
            } => {
                let owner = self.selected_player(player, frame)?;
                if *zone == ZoneType::Hand {
                    self.reveal_hand(owner);
                }
                let decision = Decision::ExileLinked {
                    player: match chooser {
                        LinkedChooser::Controller => frame.controller,
                        LinkedChooser::Owner => owner,
                    },
                    owner,
                    zone: *zone,
                    predicate: (**predicate).clone(),
                    up_to: *up_to,
                    until: *until,
                    terms: terms.clone(),
                    grantee: frame.controller,
                    source: frame.source_ref(),
                };
                (!self
                    .linked_exile_candidates(&decision, Asker::Frame(frame))
                    .is_empty())
                .then_some(decision)
            }
            Effect::MayCast(window) => self.open_cast_window(window, frame),
            Effect::CumulativeUpkeep { each } => {
                let ages = self
                    .source_permanent_id(frame)
                    .and_then(|id| self.state.permanents[id].as_ref())?
                    .counter_count(CounterKind::Age);
                let cost = (0..ages).fold(ManaCost::default(), |cost, _| cost.plus(each));
                Some(Decision::Payment(PaymentProgress::new(
                    frame.controller,
                    vec![CostComponent::mana(cost)],
                    Vec::new(),
                    vec![Effect::sacrifice_this()],
                )))
            }
            Effect::Reveal { what } => {
                let objects = self.select(what, frame);
                if let Some((owner, ZoneType::Hand)) = self.selection_zone(what, frame) {
                    self.reveal_hand(owner);
                } else {
                    // Cards a player chose from their hand stay known there
                    // (CR 701.20a); the rest of the hand is not revealed.
                    let (in_hand, elsewhere): (Vec<ObjectId>, Vec<ObjectId>) =
                        objects.iter().copied().partition(|&object| {
                            self.state.zones.zone_of(object) == Some(ZoneType::Hand)
                        });
                    for owner in [PlayerId(0), PlayerId(1)] {
                        let held: Vec<_> = in_hand
                            .iter()
                            .copied()
                            .filter(|&object| self.state[object].owner == owner)
                            .collect();
                        if !held.is_empty() {
                            self.reveal_hand_cards(owner, &held);
                        }
                    }
                    self.reveal_cards(&elsewhere);
                }
                // Revealing shows identity (CR 701.20a). Its library position
                // becomes public only where the instruction names one: the top
                // cards, or what a selection of exactly the top card chose.
                // A card chosen from several looked-at cards, even through a
                // nested one-card selection, keeps its offset private.
                match (what, objects.as_slice()) {
                    (ObjectSelector::LibraryTop(_) | ObjectSelector::LibraryTopOf { .. }, top)
                        if !top.is_empty() =>
                    {
                        let owner = self
                            .library_top_owner(what, frame)
                            .unwrap_or(frame.controller);
                        self.reveal_library_objects(owner, top);
                    }
                    (ObjectSelector::Selected, [object])
                        if frame.selected_library_top
                            && self.state.zones.zone_of(*object) == Some(ZoneType::Library) =>
                    {
                        self.reveal_library_objects(self.state[*object].owner, &objects);
                    }
                    _ => {}
                }
                frame.selected_revealed |= *what == ObjectSelector::Selected;
                // "If a [card] is revealed this way" reads what was revealed.
                frame.this_way = objects;
                None
            }
            Effect::RevealUntil {
                predicate,
                count,
                effects,
            } => {
                let count = self.effect_value(count, frame).clamp(0, u8::MAX.into()) as u8;
                let (found, passed) =
                    self.reveal_until(frame.controller, predicate, count, Asker::Frame(frame));
                frame.select_scope(found, passed, None, effects.clone());
                None
            }
            Effect::ExileUntil {
                player,
                until,
                max_mana_value,
                effects,
                linked,
            } => {
                let bound = max_mana_value
                    .as_deref()
                    .map(|value| self.effect_value(value, frame));
                let players: Vec<_> = self.selected_players(player, frame).collect();
                let (mut found, mut exiled) = (None, Vec::new());
                for player in players {
                    let mut total = 0;
                    let (cards, hit) = self.exile_until(player, |game, top| match &**until {
                        ExileStop::Card(predicate) => {
                            bound.is_none_or(|bound| {
                                i64::from(game.object_mana_value(top)) <= i64::from(bound)
                            }) && game.object_matches_predicate(top, predicate, Asker::Frame(frame))
                        }
                        ExileStop::TotalManaValue(at_least) => {
                            total += u32::from(game.object_mana_value(top));
                            total >= *at_least
                        }
                    });
                    exiled.extend(cards);
                    found = hit;
                }
                let link_source = linked.then(|| self.linked_ability_source(frame)).flatten();
                if let Some(source) = link_source {
                    for &object in &exiled {
                        self.state
                            .link_exile(source.creator, source.set, object, None);
                    }
                }
                let (selected, rest) = match &**until {
                    ExileStop::Card(_) => {
                        if found.is_some() {
                            exiled.pop();
                        }
                        (found.into_iter().collect(), exiled)
                    }
                    ExileStop::TotalManaValue(_) => (exiled, Vec::new()),
                };
                frame.select_scope(selected, rest, None, effects.clone());
                None
            }
            Effect::Paradigm => {
                self.start_paradigm(frame);
                None
            }
            Effect::RevealHandDiscardChosen {
                player,
                predicate,
                optional,
            } => {
                frame.moved.clear();
                frame.moved_from = Default::default();
                let owner = self.selected_player(player, frame)?;
                self.reveal_hand(owner);
                let decision = Decision::DiscardFromRevealedHand {
                    player: frame.controller,
                    owner,
                    predicate: (**predicate).clone(),
                    optional: *optional,
                };
                (!self.revealed_hand_candidates(&decision).is_empty()).then_some(decision)
            }
            Effect::OwnerPutsIntoLibrary {
                target,
                top,
                if_top,
            } => {
                // A permanent, or a spell on the stack: moving a spell there
                // does not counter it (CR 701.6a).
                let chosen = self.present_primary_target(frame)?;
                let object_id = self.target_object(chosen)?;
                let target = ObjectSelector::Target(target.clone());
                let first_end = if *top {
                    LibraryEnd::Top
                } else {
                    LibraryEnd::FromTop(2)
                };
                let mut first = vec![Effect::put_in_library(target.clone(), first_end)];
                let bottom = Effect::put_in_library(target, LibraryEnd::Bottom);
                if *top && !if_top.is_empty() {
                    // A replacement can prevent the chosen top placement. Only
                    // the cards that reached the library earn its follow-up.
                    first.push(Effect::If {
                        condition: Box::new(Condition::compare(
                            EffectValue::Objects {
                                of: Box::new(ObjectSelector::Moved),
                                in_zone: Some(ZoneType::Library),
                            },
                            CompareOp::Gt,
                            0,
                        )),
                        then: if_top.clone(),
                        otherwise: vec![
                            Effect::put_in_library(ObjectSelector::Moved, LibraryEnd::Bottom),
                            bottom.clone(),
                        ],
                    });
                }
                Some(Decision::ChooseOption {
                    player: self.state[object_id].owner,
                    options: vec![first, vec![bottom]],
                })
            }
            Effect::MayLookAtWhileExiled {
                what,
                viewer,
                condition,
            } => {
                let viewer = match (viewer, frame.source_ref()) {
                    (ExileViewer::SourceController, Some(source)) => {
                        let mut viewers = BTreeSet::from([frame.controller]);
                        if let Ok(id) = self.lookup_current_permanent(source) {
                            viewers.insert(self.live_permanent(id).controller);
                        }
                        FaceDownViewer::Source { source, viewers }
                    }
                    _ => FaceDownViewer::Player(frame.controller),
                };
                for object in self.select(what, frame) {
                    self.let_look_at_face_down(
                        object,
                        viewer.clone(),
                        condition.as_deref().cloned(),
                    );
                }
                None
            }
            Effect::Remember { what } => {
                for binding in self.capture_bindings(what, frame) {
                    if !frame
                        .remembered
                        .iter()
                        .any(|existing| existing.object == binding.object)
                    {
                        frame.remembered.push(binding);
                    }
                }
                None
            }
            Effect::RecordSourceChoice { what } => {
                let objects: Vec<_> = self
                    .selected_permanents(what, frame)
                    .into_iter()
                    .map(|id| self.live_permanent(id).object)
                    .collect();
                if let Some(id) = self.source_permanent_id(frame) {
                    self.record_chosen_objects(id, objects);
                }
                None
            }
            Effect::ShuffleGraveyardIntoLibrary => {
                let player = frame.controller;
                let graveyard = self
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, player)
                    .to_vec();
                for object_id in graveyard {
                    if let Some(appearance) = self.latest_appearance(object_id) {
                        let _ = self.move_object_with_entry(
                            appearance,
                            ZoneType::Library,
                            ZoneEntry::default(),
                        );
                    }
                }
                self.shuffle_library(player);
                None
            }
            Effect::DealDamage {
                amount,
                what,
                by,
                excess_to_controller,
            } => {
                // A skipped or fully prevented instruction damages nothing
                // "this way"; the batch binding fills in what it committed.
                frame.damaged.clear();
                frame.damaged_players = [false; 2];
                frame.excess_damage = 0;
                let damage = |source, affected, amount| ProposedEvent::Damage {
                    source,
                    target: match affected {
                        Affected::NextSpell(_) => {
                            unreachable!("damage selects only present recipients")
                        }
                        Affected::Player(player) => ProposedDamageTarget::Player(player),
                        Affected::Object(object) => ProposedDamageTarget::Object(object),
                    },
                    amount,
                    combat: false,
                };
                let binding = EventBinding::Damage { result: None };
                let eval_amount = |slot, affected_object| {
                    let env = GameValueEnv {
                        slot,
                        affected_object,
                        ..GameValueEnv::resolving(self, frame)
                    };
                    evaluate_value(&env, amount)
                };
                let mut events = Vec::new();
                let mut recipients = None;
                let mut emit = |source, affected_object| {
                    if let Some(slots) = frame.slots(what) {
                        for slot in slots {
                            let Some(affected) = self.affected_target(slot.target) else {
                                continue;
                            };
                            events.push(damage(
                                source,
                                affected,
                                eval_amount(Some(slot), affected_object),
                            ));
                        }
                    } else {
                        let recipients =
                            recipients.get_or_insert_with(|| self.resolve_affected(what, frame));
                        if !recipients.is_empty() {
                            let amount = eval_amount(None, affected_object);
                            for &affected in recipients.iter() {
                                events.push(damage(source, affected, amount));
                            }
                        }
                    }
                };
                match by {
                    None => emit(frame.source_ref(), None),
                    Some(selector) => {
                        for source in self.select_damage_sources(selector, frame) {
                            emit(Some(source), Some(source));
                        }
                    }
                }
                if *excess_to_controller {
                    events = events
                        .into_iter()
                        .flat_map(|event| self.split_excess_to_controller(event))
                        .collect();
                }
                if !events.is_empty() {
                    frame.batch = Some(self.event_batch(binding, events));
                }
                None
            }
            Effect::AddMana {
                mana,
                amount,
                until_end_of_combat,
            } => {
                let count = self.effect_value(amount, frame).max(0);
                let origin = frame.source().map(|source| self.mana_origin(source));
                let combat_mana;
                let added = if *until_end_of_combat {
                    combat_mana = mana
                        .clone()
                        .with_expiry(crate::state::mana::ManaExpiry::EndOfCombat);
                    &combat_mana
                } else {
                    mana
                };
                let pool = self.state.mana_pool_mut(frame.controller);
                for _ in 0..count {
                    pool.add(added, origin);
                }
                if *until_end_of_combat {
                    self.record_bending(frame.controller, crate::flow::turn::Bending::Fire);
                }
                None
            }
            Effect::LoseLife { player, amount } => {
                let amount = self.effect_value(amount, frame).max(0);
                let events =
                    self.selected_players(player, frame)
                        .map(|player| ProposedEvent::LifeChange {
                            lifelink: None,
                            player,
                            delta: -amount,
                        });
                frame.batch = Some(self.event_batch(EventBinding::LifeLost, events));
                None
            }
            Effect::Fight { first, second } => {
                // Both exact creatures must still be present (CR 701.14b).
                frame.excess_damage = 0;
                frame.damaged.clear();
                frame.damaged_players = [false; 2];
                let fighter = |what| {
                    let [object] = *self.select(what, frame).as_slice() else {
                        return None;
                    };
                    let id = self.lookup_current_permanent(object).ok()?;
                    (!self.is_phased_out(id) && self.permanent_is_battlefield_creature(id))
                        .then_some((object, id))
                };
                let (first_ref, first) = fighter(first)?;
                let (second_ref, second) = fighter(second)?;
                // Each deals damage equal to its power at once (CR 701.14a).
                let first_power = self.characteristics(first).power;
                let second_power = self.characteristics(second).power;
                frame.batch = Some(self.event_batch(
                    EventBinding::Damage { result: Some(0) },
                    [
                        ProposedEvent::Damage {
                            source: Some(first_ref),
                            target: ProposedDamageTarget::Object(second_ref),
                            amount: first_power,
                            combat: false,
                        },
                        ProposedEvent::Damage {
                            source: Some(second_ref),
                            target: ProposedDamageTarget::Object(first_ref),
                            amount: second_power,
                            combat: false,
                        },
                    ],
                ));
                None
            }
            Effect::ShuffleIntoLibrary { player, what } => {
                let owner = self.selected_player(player, frame)?;
                let events = self.select(what, frame).into_iter().map(|object| {
                    self.zone_move_proposal(object, ZoneType::Library, ZoneEntry::default())
                });
                frame.batch =
                    Some(self.event_batch(EventBinding::Shuffle { player: owner }, events));
                None
            }
            Effect::ShuffleLibrary => {
                self.shuffle_library(frame.controller);
                None
            }
            Effect::ShuffleAndPlace { what, end } => {
                let owner = frame.controller;
                let placed: Vec<ObjectId> = self
                    .select(what, frame)
                    .into_iter()
                    .filter(|&object| self.state.zones.contains(object, ZoneType::Library, owner))
                    .collect();
                self.shuffle_library_excluding(owner, &placed);
                self.reorder_library_cards(placed, *end, frame)
            }
            Effect::Counter { what, exile_if } => {
                let by = frame.source();
                let mut spells = Vec::new();
                frame.countered = 0;
                for target in self.select_stack_targets(what, frame) {
                    match target {
                        Target::StackAbility(ability) => {
                            frame.countered += i32::from(self.counter_ability(ability, by));
                        }
                        Target::StackSpell(object) => spells.push(object),
                        _ => {}
                    }
                }
                if !spells.is_empty() {
                    frame.batch = Some(self.counter_spells(spells, by, |object| {
                        exile_if.as_ref().is_some_and(|predicate| {
                            self.object_matches_predicate(object, predicate, Asker::Frame(frame))
                        })
                    }));
                }
                None
            }
            Effect::BecomeCopy {
                what,
                of,
                exceptions,
                retain_ability,
                duration,
            } => {
                let mut affected = self.select(what, frame);
                affected.retain(|&object| self.lookup_current_permanent(object).is_ok());
                if affected.is_empty() {
                    return None;
                }
                let copied = self.select_one_or_lki(of, frame)?;
                let values = self.copiable_values_or_lki(copied)?;
                let mut exceptions = self.resolve_copy_exceptions(exceptions, frame);
                // CR 607.5: a retained activated ability stays linked to what
                // it exiled, which the copied printed abilities do not share.
                let mut retained_link = None;
                if *retain_ability {
                    exceptions.push(frame.copiable_ability.as_deref()?.clone());
                    retained_link = self.linked_ability_source(frame).map(|source| source.set);
                }
                let content = default_content_pack();
                let copies = std::iter::repeat_n(values, affected.len());
                for (object, values) in affected.into_iter().zip(copies) {
                    let faces = content.transforming_faces(&self.state[object]);
                    if let Some(duration) = duration {
                        let mut copy = self.state[object].clone();
                        copy.become_copy_of_values(values, faces, &exceptions);
                        copy.link_retained_activation(retained_link);
                        self.apply_continuous_in_frame(
                            frame,
                            vec![Affected::Object(object)],
                            Modification::Copy(Arc::new(content.copiable_values(&copy))),
                            *duration,
                        );
                    } else {
                        self.supersede_copy_effects(object);
                        self.state[object].become_copy_of_values(values, faces, &exceptions);
                        self.state[object].link_retained_activation(retained_link);
                    }
                }
                self.refresh_control();
                None
            }
            Effect::CreateTokenCopy {
                of,
                count,
                exceptions,
                tapped,
                tapped_and_attacking,
            } => {
                let count = self.effect_value(count, frame);
                let exceptions = self.resolve_copy_exceptions(exceptions, frame);
                let copied: Vec<ObjectId> = match of {
                    ObjectSelector::This => vec![frame.source()?],
                    // The target as it was chosen, even once the resolution
                    // has moved it ("exile ..., create a copy of it").
                    ObjectSelector::Target(_) => vec![match frame.primary_target()? {
                        // Legality was checked at resolution start. An earlier
                        // clause can have moved it, so read its exact last form.
                        Target::Permanent(id) => self
                            .permanent_object(id)
                            .or_else(|| self.departed_permanent_lki(id).map(|lki| lki.object))?,
                        // Copied once this resolution has exiled it: the
                        // exiled object the targeted card became (CR 400.7j).
                        Target::GraveyardCard(object) => {
                            self.state.zones.successor(object).filter(|exiled| {
                                self.state.zones.zone_of(*exiled) == Some(ZoneType::Exile)
                            })?
                        }
                        _ => return None,
                    }],
                    // The triggering or enchanted permanent, or what it
                    // last was if it has left (CR 608.2h, 707.2).
                    ObjectSelector::Triggering | ObjectSelector::Attached => {
                        vec![self.select_one_or_lki(of, frame)?]
                    }
                    selector => self.select(selector, frame),
                };
                if copied.is_empty() {
                    return None;
                }
                // Every copiable value is read before any token exists, so
                // the copies are created simultaneously (CR 707.2).
                let exceptions = std::iter::repeat_n(exceptions, copied.len());
                let events = copied
                    .into_iter()
                    .zip(exceptions)
                    .map(|(object, exceptions)| ProposedEvent::CreateTokens {
                        definition: Box::new(TokenSource::Copy {
                            values: self.copiable_values_or_lki(object).expect("copy source"),
                            exceptions,
                        }),
                        controller: frame.controller,
                        count,
                        added: None,
                        entry: ZoneEntry {
                            tapped: *tapped || *tapped_and_attacking,
                            ..Default::default()
                        },
                    });
                frame.batch = Some(self.event_batch(
                    EventBinding::Created {
                        attacking: *tapped_and_attacking,
                    },
                    events,
                ));
                None
            }
            Effect::OptionalPayment {
                cost,
                if_paid,
                if_declined,
            } => Some(
                PaymentProgress::new(
                    frame.controller,
                    CostComponent::resolving(
                        &cost.with_life_read(&mut |value| self.effect_value(value, frame)),
                    ),
                    if_paid.clone(),
                    if_declined.clone(),
                )
                .decision(),
            ),
            Effect::WhenYouDo { x, program } => {
                let source = frame.source_identity?;
                let x = x.as_ref().map_or(frame.x, |x| self.effect_value(x, frame));
                let departed = self.frame_departed(frame).cloned();
                // A spell's reflexive trigger has its card as its source.
                let trigger = self.enqueue_inline_trigger(
                    source,
                    frame.controller,
                    InlineTrigger::new(TriggerCarrier::Reflexive, program.clone()),
                    frame.context,
                );
                // CR 400.7e, 603.12: the reflexive trigger can follow a
                // departure caused by the instruction it reacts to, not one
                // that fired the enclosing ability.
                trigger.follows_departure = source.reference().is_some_and(|source| {
                    frame
                        .moved_from
                        .iter()
                        .any(|departure| departure.object == source)
                });
                trigger.remembered = frame.remembered.clone();
                trigger.departed = departed;
                trigger.kicked = frame.kicked;
                trigger.x = x;
                trigger.spent = frame.spent.clone();
                trigger.player = frame.triggering_player;
                trigger.acquired = frame.acquired;
                None
            }
            Effect::MayOnceEachTurn { effects } => {
                let key = frame.ability_key?;
                if self.once_each_turn_spent(key) {
                    return None;
                }
                // An option that is itself a free cast is spent by casting.
                if let [Effect::MayCast(window)] = effects.as_slice() {
                    let mut decision = self.open_cast_window(window, frame)?;
                    if let Decision::CastDuringResolution { spends, .. } = &mut decision {
                        *spends = Some(key);
                    }
                    return Some(decision);
                }
                let mut payment = PaymentProgress::new(
                    frame.controller,
                    vec![CostComponent::mana(ManaCost::default())],
                    effects.clone(),
                    Vec::new(),
                );
                payment.spends = Some(key);
                Some(payment.decision())
            }
            Effect::If {
                condition,
                then,
                otherwise,
            } => {
                let branch = if self.check_condition(condition, frame.controller, Some(frame)) {
                    then
                } else {
                    otherwise
                };
                frame.prepend_effects(branch.iter().cloned());
                None
            }
            Effect::RepeatWhile {
                effects,
                condition,
                optional,
            } => {
                // Each pass is its own scope, so its "if you do" reads that
                // pass alone. The body can suspend: check the condition only
                // when its instructions and their choices have finished.
                let pass = effects
                    .iter()
                    .cloned()
                    .chain([Effect::If {
                        condition: condition.clone(),
                        then: vec![if *optional {
                            Effect::OptionalPayment {
                                cost: Box::new(crate::state::ability::PaymentCost::Mana(
                                    Default::default(),
                                )),
                                if_paid: vec![effect.clone()],
                                if_declined: Vec::new(),
                            }
                        } else {
                            effect.clone()
                        }],
                        otherwise: Vec::new(),
                    }])
                    .collect();
                frame.repeat_pass(pass);
                None
            }
            Effect::DrawCards { who, count } => {
                // Each card is its own draw (CR 121.2), in player order;
                // drawing from an empty library sets `drew_when_empty`, and
                // the player loses via state-based actions (CR 704.5c).
                let count = self.effect_value(count, frame).max(0) as usize;
                let instruction: Vec<_> = self
                    .selected_players(who, frame)
                    .map(|player| (player, count))
                    .collect();
                frame.cards_drawn = 0;
                frame.batch = Some(self.draw_instruction(frame, instruction, false));
                None
            }
            Effect::Connive { what } => {
                let mut connivers: Vec<_> = match what {
                    ObjectSelector::This => frame.source_ref().into_iter().collect(),
                    ObjectSelector::Triggering => {
                        self.select_one_or_lki(what, frame).into_iter().collect()
                    }
                    ObjectSelector::Remembered => frame
                        .remembered
                        .iter()
                        .map(|binding| binding.object)
                        .collect(),
                    _ => self.select(what, frame),
                };
                // One permanent can be named by more than one target slot.
                if connivers.len() > 1 {
                    let mut seen = std::collections::HashSet::with_capacity(connivers.len());
                    connivers.retain(|&id| seen.insert(id));
                }
                self.next_conniver(frame, connivers)
            }
            Effect::CreateEmblem { key } => {
                let emblem = self.create_emblem(key, frame.controller);
                if let Some(choice @ ValueChoice::CreatureType(_)) = frame.chosen_value.as_deref() {
                    self.state[emblem].set_emblem_choice(choice.clone());
                }
                None
            }
            Effect::CreateToken {
                token,
                count,
                tapped_and_attacking,
                tapped,
                base_pt,
                attach_to,
            } => {
                let count = self.effect_value(count, frame).max(0);
                // Nothing to attach to once the named object or player is
                // gone, so the token isn't created (CR 303.4g).
                let attached_to = match attach_to {
                    None => None,
                    Some(host) => Some(self.attach_host(host, frame)?),
                };
                let base_pt = base_pt.as_deref().map(|(power, toughness)| {
                    (
                        self.effect_value(power, frame),
                        self.effect_value(toughness, frame),
                    )
                });
                frame.batch = Some(self.event_batch(
                    EventBinding::Created {
                        attacking: *tapped_and_attacking,
                    },
                    [ProposedEvent::CreateTokens {
                        definition: Box::new(TokenSource::Registered {
                            key: token.clone(),
                            base_pt,
                        }),
                        controller: frame.controller,
                        count,
                        added: None,
                        entry: ZoneEntry {
                            tapped: *tapped || *tapped_and_attacking,
                            attached_to,
                            ..Default::default()
                        },
                    }],
                ));
                None
            }
            Effect::Endure { what, count, token } => {
                // CR 608.2h: N is read once. CR 701.63b: enduring 0 is nothing.
                let amount = self.effect_value(count, frame);
                if amount <= 0 {
                    return None;
                }
                // "This creature" is named by its source even once it has left.
                let object = match what {
                    ObjectSelector::This => frame.source_ref(),
                    _ => self.select_one_or_lki(what, frame),
                }?;
                let permanent = self.lookup_current_permanent(object).ok();
                let controller = match permanent {
                    Some(id) => self.live_permanent(id).controller,
                    None => self.object_lki(object)?.controller,
                };
                let size = EffectValue::Fixed(amount);
                let spirit = vec![Effect::CreateToken {
                    token: token.clone(),
                    count: EffectValue::Fixed(1),
                    tapped_and_attacking: false,
                    tapped: false,
                    base_pt: Some(Box::new((size.clone(), size.clone()))),
                    attach_to: None,
                }];
                // "You" is the enduring permanent's controller (CR 701.63a).
                frame
                    .queue
                    .push_front(Effect::RestoreController(frame.controller));
                frame.resolve_for(controller);
                if permanent.is_some_and(|id| self.can_have_counters_put_on(id)) {
                    frame.remember_exact(object);
                    return Some(Decision::ChooseOption {
                        player: controller,
                        options: vec![
                            vec![Effect::PutCounters {
                                on: ObjectSelector::Remembered,
                                kind: CounterKind::PlusOnePlusOne,
                                amount: size,
                            }],
                            spirit,
                        ],
                    });
                }
                frame.prepend_effects(spirit.into_iter());
                None
            }
            Effect::Amass {
                subtype,
                token,
                count,
            } => {
                let Some(army) = frame.chosen.take() else {
                    // N is fixed as the instruction begins (CR 608.2h); the
                    // choice and any Army creation resume with it.
                    let locked = Effect::Amass {
                        subtype: subtype.clone(),
                        token: token.clone(),
                        count: EffectValue::Fixed(self.effect_value(count, frame).max(0)),
                    };
                    frame.amassed = None;
                    if self.controls_army(frame) {
                        return Some(Decision::ChooseObject {
                            player: frame.controller,
                            clause: ObjectClause::permanent_you_control(
                                CardPredicate::army_creature(),
                            ),
                            excluded: Vec::new(),
                            optional: false,
                            effect: Box::new(locked),
                        });
                    }
                    // CR 701.47a: without an Army, create one first, then
                    // choose among the Armies that exist.
                    frame.queue.push_front(locked);
                    frame.batch = Some(self.event_batch(
                        EventBinding::Amass,
                        [ProposedEvent::CreateTokens {
                            definition: Box::new(TokenSource::Registered {
                                key: token.clone(),
                                base_pt: None,
                            }),
                            controller: frame.controller,
                            count: 1,
                            added: None,
                            entry: ZoneEntry::default(),
                        }],
                    ));
                    return None;
                };
                frame.amassed = Some(army);
                // CR 701.47a: the counters, then the subtype.
                if self
                    .state
                    .permanent_of(army)
                    .is_some_and(|id| !self.characteristics(id).has_subtype(subtype))
                {
                    frame.queue.push_front(Effect::ApplyContinuous {
                        affected: ObjectSelector::Amassed,
                        modification: Modification::AddSubtypes(vec![subtype.clone()]),
                        duration: EffectDuration::Indefinite,
                    });
                }
                let amount = self.effect_value(count, frame);
                if amount > 0 {
                    frame.batch = Some(self.event_batch(
                        EventBinding::None,
                        [ProposedEvent::CounterChange {
                            provenance: crate::flow::proposed_event::CounterProvenance::new(
                                crate::flow::proposed_event::EventCause::Effect,
                            ),
                            target: army,
                            kind: CounterKind::PlusOnePlusOne,
                            delta: amount,
                            by: Some(frame.controller),
                        }],
                    ));
                }
                None
            }
            Effect::Attach {
                attachment, what, ..
            } => {
                if !attachment.is_this() {
                    // "Become attached ... this way" (CR 701.3b) names only
                    // the attachments that moved, bound as `Moved`.
                    let selected = self.selected_permanents(attachment, frame);
                    let host = self.selected_permanents(what, frame).first().copied();
                    frame.moved.clear();
                    frame.moved_from = Default::default();
                    let host = host?;
                    for attachment in selected {
                        if self.attach_permanent_to(attachment, host) {
                            frame.moved.extend(self.permanent_object(attachment));
                        }
                    }
                    return None;
                }
                // Enchant player (CR 303.4, 702.5d): the chosen target is a player.
                if let (ObjectSelector::Target(_), Some(Target::Player(player))) =
                    (what, self.present_primary_target(frame))
                {
                    if let FrameCompletion::Spell { attach_to, .. } = &mut frame.completion {
                        *attach_to = Some(AttachmentTarget::of_player(player));
                    } else {
                        self.attach_source_to_player(frame, player);
                    }
                    return None;
                }
                frame.moved.clear();
                frame.moved_from = Default::default();
                for permanent_id in self.selected_permanents(what, frame) {
                    if let FrameCompletion::Spell { attach_to, .. } = &mut frame.completion {
                        *attach_to = self
                            .permanent_object(permanent_id)
                            .map(AttachmentTarget::Permanent);
                    } else if let Some(source) = self.source_permanent_id(frame) {
                        if self.attach_permanent_to(source, permanent_id) {
                            frame.moved.extend(self.permanent_object(source));
                        }
                    }
                }
                None
            }
            Effect::ForPlayer { player, effects } => {
                // Build the queue backwards. Each player's effects restore the
                // next controller, including when a choice suspends the frame.
                for player in self.selected_players(player, frame).rev() {
                    frame
                        .queue
                        .push_front(Effect::RestoreController(frame.controller));
                    frame.prepend_effects(effects.iter().cloned());
                    frame.resolve_for(player);
                }
                None
            }
            Effect::ForEachColor { effects } => {
                let color = match frame.chosen_value.as_deref() {
                    Some(ValueChoice::Color(color)) => Some(*color),
                    _ => None,
                };
                frame.counters_put = false;
                frame.counters_put_on.clear();
                // Build the queue backwards, as `ForPlayer` does.
                frame.queue.push_front(Effect::BindColor {
                    color,
                    iterating: false,
                });
                for color in Color::COLORS.into_iter().rev() {
                    frame.prepend_effects(effects.iter().cloned());
                    frame.queue.push_front(Effect::BindColor {
                        color: Some(color),
                        iterating: true,
                    });
                }
                None
            }
            Effect::BindColor { color, iterating } => {
                frame.chosen_value = color.map(|color| Box::new(ValueChoice::Color(color)));
                frame.iterating_colors = *iterating;
                None
            }
            Effect::RestoreController(player) => {
                frame.resolve_for(*player);
                None
            }
            Effect::MayExileTriggeringWithSource => {
                // CR 400.7e: the card the dying creature became, while it is
                // still that graveyard object; `Move` exiles it as the frame's
                // target and retains the link.
                if !self
                    .select(&ObjectSelector::Triggering, frame)
                    .into_iter()
                    .any(|object| {
                        self.state.card_of(object).is_some()
                            && self.state.zones.zone_of(object) == Some(ZoneType::Graveyard)
                    })
                {
                    return None;
                }
                Some(Decision::ChooseOption {
                    player: frame.controller,
                    options: vec![
                        vec![Effect::exile_linked(
                            ObjectSelector::Triggering,
                            LinkedExile::WithSource,
                        )],
                        vec![],
                    ],
                })
            }
            Effect::ChooseExiledWithSource { predicate } => {
                let source = self.linked_ability_source(frame)?;
                let options: Vec<Vec<Effect>> = self
                    .state
                    .exiled_with(source)
                    .filter(|object| {
                        self.object_matches_predicate(*object, predicate, Asker::Frame(frame))
                    })
                    .map(|object_id| {
                        vec![Effect::HaveAbilitiesOf {
                            definition: self.state[object_id].definition_id,
                        }]
                    })
                    .collect();
                (!options.is_empty()).then_some(Decision::ChooseOption {
                    player: frame.controller,
                    options,
                })
            }
            Effect::HaveAbilitiesOf { definition } => {
                let id = self.source_permanent_id(frame)?;
                let affected = self.affected_permanent(id)?;
                let timestamp = self.state.id_gen_mut().next_timestamp();
                self.state
                    .effects
                    .push(crate::state::effect::ContinuousEffect {
                        timestamp,
                        source: Some(*definition),
                        controller: frame.controller,
                        affected,
                        modification: Modification::HasAbilitiesOfSource,
                        duration: EffectDuration::Indefinite,
                        source_object: None,
                    });
                None
            }
            Effect::NameAndExileFromTargetPlayer {
                player,
                count,
                artifact_only,
            } => {
                self.selected_player(player, frame)?;
                let names = default_content_pack().name_candidates();
                Some(Decision::NameCard {
                    scope: if *artifact_only {
                        names.scope(crate::state::card::NameFilter::ArtifactOnly)
                    } else {
                        names.root()
                    },
                    names,
                    player: frame.controller,
                    after: super::decision::AfterNaming::Exile {
                        player: player.clone(),
                        count: *count,
                    },
                })
            }
            Effect::ExileNamed {
                name,
                player,
                count,
            } => {
                let player = self.selected_player(player, frame)?;
                self.search_and_exile_named(
                    frame.controller,
                    player,
                    Some(name.clone()),
                    *count,
                    count.is_none(),
                )
            }
            Effect::SearchAndExileNamed { player, named } => {
                let owner = self.selected_player(player, frame)?;
                let name = self
                    .select(named, frame)
                    .first()
                    .map(|&object| {
                        self.state.permanent_of(object).map_or_else(
                            || self.state[object].name.clone(),
                            |id| self.layer_view(id).name.clone(),
                        )
                    })
                    .or_else(|| match (named, frame.primary_target()) {
                        (ObjectSelector::Target(_), Some(Target::Permanent(id))) => self
                            .departed_permanent_lki(id)
                            .map(|lki| lki.battlefield.name.clone()),
                        _ => None,
                    });
                self.search_and_exile_named(frame.controller, owner, name, None, false)
            }
            Effect::OptionalManaPaymentX { min, max, if_paid } => Some(Decision::ChoosePaymentX {
                player: frame.controller,
                min: *min,
                max: *max,
                if_paid: if_paid.clone(),
            }),
            Effect::EachPlayerMay { effects } => Some(Decision::EachPlayerMay {
                player: self.active_player(),
                accepting: Vec::new(),
                effects: effects.clone(),
            }),
            Effect::PayLifeBid { token } => {
                let question = super::proposed_event::EntryQuestion {
                    object: None,
                    kind: crate::state::card::ValueChoiceKind::LifeToPay,
                };
                let mut decision = question.decision(self, frame.controller);
                if let Decision::ChooseEntryValue { bid, .. } = &mut decision {
                    *bid = Some(super::decision::LifeBid {
                        token: token.clone(),
                        passes: 0,
                        totals: [0; 2],
                    });
                }
                Some(decision)
            }
            Effect::ChooseValue { kind, effects } => {
                frame.choose_value_scope(effects.clone());
                Some(
                    super::proposed_event::EntryQuestion {
                        object: None,
                        kind: kind.clone(),
                    }
                    .decision(self, frame.controller),
                )
            }
            Effect::OpponentChoosesRevealed {
                from,
                count,
                effects,
            } => {
                let owner = frame.controller;
                let revealed = self.select(from, frame);
                if revealed.is_empty() {
                    return None;
                }
                for &object in &revealed {
                    // A card this instruction already revealed stays revealed
                    // (CR 701.20a); showing it again is no new event.
                    if self.was_revealed_in_library(owner, object) {
                        continue;
                    }
                    let definition = self.state.entry_object(object).definition_id;
                    if self.state.zones.zone_of(object).is_none() {
                        self.remember_sideboard_card(owner, definition);
                    } else {
                        self.remember_decklist(owner, &[object]);
                    }
                    self.emit(GameEvent::CardRevealed { owner, definition });
                }
                self.reveal_in_library(&revealed);
                // Choosing every revealed card (or none) leaves nothing to decide.
                if *count == 0 || *count >= revealed.len() {
                    let (selected, unselected) = if *count == 0 {
                        (Vec::new(), revealed)
                    } else {
                        (revealed, Vec::new())
                    };
                    frame.select_scope(selected, unselected, None, effects.clone());
                    return None;
                }
                Some(Decision::OpponentSplitsRevealed {
                    player: self.next_player(owner),
                    owner,
                    revealed,
                    chosen: Vec::new(),
                    remaining: *count,
                    effects: effects.clone(),
                })
            }
            Effect::EachPlayerChooses {
                from,
                own,
                starting_with_you,
                chooser,
                per_chooser,
                by_you,
                min,
                max,
                max_total_power,
                effects,
            } => {
                let mut waiting: Vec<PlayerId> = self.selected_players(chooser, frame).collect();
                if waiting.is_empty() {
                    return None;
                }
                if *starting_with_you {
                    if let Some(pos) = waiting.iter().position(|&p| p == frame.controller) {
                        waiting.rotate_left(pos);
                    }
                }
                let bound = |value: &EffectValue| {
                    if *per_chooser {
                        value.clone()
                    } else {
                        EffectValue::Fixed(self.effect_value(value, frame))
                    }
                };
                self.walk_selection(
                    SelectionWalk {
                        from: from.clone(),
                        own: *own,
                        by_you: *by_you,
                        min: bound(min),
                        max: max.as_ref().map(bound),
                        max_total_power: *max_total_power,
                        waiting,
                        chosen: Vec::new(),
                        unchosen: Vec::new(),
                        discard_in_place: false,
                    },
                    effects.clone(),
                    frame,
                )
            }
            Effect::CreateDelayedTrigger {
                intervening_if,
                event,
                frequency,
                expiry,
                remember,
                x,
                program,
            } => {
                let x = x.as_ref().map_or(0, |x| self.effect_value(x, frame));
                let remembered = remember
                    .as_ref()
                    .map_or_else(Vec::new, |what| self.capture_bindings(what, frame));
                let events = match event {
                    DelayedEvent::Dies | DelayedEvent::DiesUnderControl(_) => remembered
                        .iter()
                        .map(|binding| binding.object)
                        .filter(|object| self.lookup_current_permanent(*object).is_ok())
                        .map(|watched| DelayedTriggerEvent::Leaves {
                            watched,
                            or_exiled: false,
                            controller: match event {
                                DelayedEvent::DiesUnderControl(actor) => *actor,
                                _ => Actor::AnyPlayer,
                            },
                        })
                        .collect(),
                    DelayedEvent::OnYourNextTurn(condition) => {
                        vec![DelayedTriggerEvent::OnTurn {
                            turn: self.state.turn.own_turn_round(frame.controller.0) + 1,
                            condition: condition.clone(),
                        }]
                    }
                    DelayedEvent::Whenever(condition) => {
                        let mut condition = condition.clone();
                        if let Some(crate::state::permanent::ValueChoice::CardName(name)) =
                            frame.chosen_value.as_deref()
                        {
                            condition.bind_chosen_name(name);
                        }
                        vec![DelayedTriggerEvent::Whenever(condition)]
                    }
                };
                let mut program = program.clone();
                if frame
                    .source_ref()
                    .is_some_and(|source| self.object_lki(source).is_some())
                {
                    let env = GameValueEnv::resolving(self, frame);
                    let lists = match &mut program {
                        Program::Effects(effects) => std::slice::from_mut(effects),
                        Program::Modes(modes) => modes.modes.as_mut_slice(),
                    };
                    for instruction in lists.iter_mut().flatten() {
                        if let Effect::Move { with_counters, .. } = instruction {
                            for entry in with_counters {
                                bind_departed_source(&mut entry.count, &env);
                            }
                        }
                    }
                }
                let program = DelayedEffects::with_intervening_if(
                    program,
                    intervening_if.as_deref().cloned(),
                );
                for event in events {
                    self.add_delayed_trigger(DelayedTrigger {
                        departed: None,
                        remembered: remembered.clone(),
                        event,
                        controller: frame.controller,
                        source_identity: frame.source_identity?,
                        effects: program.clone(),
                        frequency: *frequency,
                        expiry: *expiry,
                        x,
                    });
                }
                None
            }
            Effect::ChangeSpeed {
                player,
                delta,
                floor,
            } => {
                let who = self.selected_player(player, frame)?;
                let speed = self.state.players[who.0].speed;
                let next = if *delta >= 0 {
                    speed.saturating_add(*delta as u8)
                } else if speed > *floor {
                    speed.saturating_sub(delta.unsigned_abs()).max(*floor)
                } else {
                    speed
                };
                self.set_player_speed(who, next);
                None
            }
            Effect::GainLife { who, amount } => {
                let delta = self.effect_value(amount, frame).max(0);
                let events =
                    self.selected_players(who, frame)
                        .map(|player| ProposedEvent::LifeChange {
                            lifelink: None,
                            player,
                            delta,
                        });
                frame.batch = Some(self.event_batch(EventBinding::None, events));
                None
            }
            Effect::Repeat { count, effect } => {
                let count = self.effect_value(count, frame);
                if count > 1 {
                    frame.queue.push_front(Effect::Repeat {
                        count: (count - 1).into(),
                        effect: effect.clone(),
                    });
                }
                if count > 0 {
                    frame.queue.push_front((**effect).clone());
                }
                None
            }
            Effect::OnNthResolutionThisTurn { n, effect } => {
                if frame.resolutions_this_turn == *n {
                    frame.queue.push_front((**effect).clone());
                }
                None
            }
            Effect::Scry { count } => {
                if *count > 0 {
                    frame.complete_with_event(GameEvent::Scried {
                        player: frame.controller,
                    });
                }
                let remaining = self.library_top_objects(frame.controller, *count);
                if remaining.is_empty() {
                    if *count > 0 {
                        self.record_public_choice(
                            frame.controller,
                            crate::agent::public_facts::PublicChoice::Scried,
                            0,
                            0,
                        );
                    }
                    return None;
                }
                self.remember_library_objects(frame.controller, &remaining);
                Some(Decision::Scry {
                    player: frame.controller,
                    looked: remaining.clone(),
                    remaining,
                    top: Vec::new(),
                    bottom: Vec::new(),
                })
            }
            Effect::ManifestDread => {
                let player = frame.controller;
                let looked = self.library_top_objects(player, 2);
                self.remember_library_objects(player, &looked);
                match looked.as_slice() {
                    [] => None,
                    [only] => {
                        frame.batch =
                            Some(self.manifest_batch(*only, player, LibraryDeparture::Top));
                        None
                    }
                    _ => Some(Decision::ManifestDread { player, looked }),
                }
            }
            Effect::SeparatePiles { look, public } => {
                let owner = frame.controller;
                let looked = self.library_top_objects(owner, *look);
                let opponent = self.next_player(owner);
                if *public {
                    self.reveal_cards(&looked);
                    self.reveal_library_objects(owner, &looked);
                } else {
                    self.remember_library_objects(owner, &looked);
                }
                Some(if looked.is_empty() {
                    Decision::ChoosePile {
                        player: if *public { owner } else { opponent },
                        owner,
                        looked,
                        face_up: Vec::new(),
                        public: *public,
                    }
                } else {
                    Decision::PartitionPiles {
                        player: if *public { opponent } else { owner },
                        looked,
                        next: 0,
                        face_up: Vec::new(),
                        public: *public,
                    }
                })
            }
            Effect::RollDie { sides } => {
                let result = self.state.rng_mut().gen_range(1..=*sides);
                self.emit(GameEvent::DieRolled {
                    player: frame.controller,
                    sides: *sides,
                    result,
                });
                frame.die_result = i32::from(result);
                None
            }
            Effect::FlipCoins { count } => {
                frame.heads = self.flip_coins(frame.controller, *count);
                None
            }
            Effect::Proliferate => {
                let candidates: Vec<_> = [self.active_player(), self.non_active_player()]
                    .into_iter()
                    .flat_map(|seat| {
                        (!self.state.players[seat.0].counters.is_empty())
                            .then_some(Target::Player(seat))
                            .into_iter()
                            .chain(
                                self.iter_battlefield_permanents(seat)
                                    .filter(|&id| {
                                        self.state.permanents[id]
                                            .as_ref()
                                            .is_some_and(|p| !p.counters.is_empty())
                                    })
                                    .map(Target::Permanent),
                            )
                    })
                    .collect();
                frame.complete_with_event(GameEvent::Proliferated {
                    player: frame.controller,
                });
                (!candidates.is_empty()).then_some(Decision::Proliferate {
                    player: frame.controller,
                    candidates,
                    chosen: Vec::new(),
                })
            }
            Effect::AddCounterOfEachKind { what } => {
                frame.batch = Some(self.one_more_of_each_counter_kind(
                    self.resolve_affected(what, frame),
                    frame.controller,
                ));
                None
            }
            Effect::RememberChoice { on } => {
                if let Some(value) = frame.chosen_value.as_deref() {
                    let value = Arc::new(value.clone());
                    for object in self.select(on, frame) {
                        if let Ok(permanent) = self.lookup_current_permanent(object) {
                            self.state.edit_permanent(permanent, |permanent| {
                                permanent.chosen = Some(value.clone());
                            });
                        }
                    }
                }
                None
            }
            Effect::Surveil { count } => {
                frame.this_way.clear();
                let count = self.effect_value(count, frame).max(0) as usize;
                if count > 0 {
                    frame.complete_with_event(GameEvent::Surveilled {
                        player: frame.controller,
                    });
                }
                let looked = self.library_top_objects(frame.controller, count);
                self.remember_library_objects(frame.controller, &looked);
                (!looked.is_empty()).then_some(Decision::Surveil {
                    player: frame.controller,
                    looked,
                    graveyard: Vec::new(),
                })
            }
            Effect::RevealLibraryTop => {
                frame.this_way = self
                    .reveal_library_top(frame.controller)
                    .into_iter()
                    .collect();
                self.reveal_in_library(&frame.this_way);
                None
            }
            Effect::PutTopCardsInHand { count } => {
                for object_id in self.library_top_objects(frame.controller, *count) {
                    if let Some(appearance) = self.latest_appearance(object_id) {
                        let _ = self.put_library_top_in_hand(appearance);
                    }
                }
                None
            }
            Effect::Learn => Some(Decision::Learn {
                player: frame.controller,
            }),
            Effect::May { effects } => self.choose_option(frame, vec![effects.clone(), Vec::new()]),
            Effect::ChooseOne { options } => self.choose_option(frame, options.clone()),
            Effect::CounterUnlessPays {
                what,
                cost,
                x,
                exile_if,
                if_paid,
            } => {
                // The spell or ability may already have left the stack (e.g.
                // it was countered in response) — the effect does nothing.
                let target = self.select_stack_target(what, frame)?;
                let index = self.stack_index_of(target)?;
                let spell_controller = self.state.stack_objects[index].controller();
                let x = x.as_ref().map_or(frame.x, |x| self.effect_value(x, frame));
                let x = u8::try_from(x.max(0)).unwrap_or(u8::MAX);
                let cost = cost.with_life_read(&mut |value| self.effect_value(value, frame));
                let mut payment = PaymentProgress::new(
                    spell_controller,
                    CostComponent::resolving(&cost.with_x(x)),
                    if_paid.clone(),
                    Vec::new(),
                );
                payment.counters_on_decline = Some(target);
                // The spell cannot change while its controller decides.
                payment.exiles_countered = match (target, exile_if) {
                    (Target::StackSpell(spell), Some(predicate)) => {
                        self.object_matches_predicate(spell, predicate, Asker::Frame(frame))
                    }
                    _ => false,
                };
                Some(payment.decision())
            }
            Effect::Earthbend { count, what } => {
                let count = self.effect_value(count, frame);
                let selected = self.selected_permanents(what, frame);
                let bent = !selected.is_empty();
                let mut events = Vec::new();
                for permanent_id in selected {
                    let Some(watched) = self.permanent_object(permanent_id) else {
                        continue;
                    };
                    let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
                        continue;
                    };
                    let controller = permanent.controller;
                    self.animate_permanent(permanent_id, frame.source(), controller);
                    // Earthbend 0 still animates the land and creates its return trigger.
                    events.push(ProposedEvent::CounterChange {
                        provenance: crate::flow::proposed_event::CounterProvenance::new(
                            crate::flow::proposed_event::EventCause::Effect,
                        ),
                        target: watched,
                        kind: CounterKind::PlusOnePlusOne,
                        delta: count,
                        by: Some(frame.controller),
                    });
                    // Delayed trigger: when it dies or is exiled, return it to
                    // the battlefield tapped (CR 603.7 one-shot).
                    self.add_delayed_trigger(DelayedTrigger {
                        departed: None,
                        remembered: Vec::new(),
                        event: DelayedTriggerEvent::Leaves {
                            watched,
                            or_exiled: true,
                            controller: Actor::AnyPlayer,
                        },
                        controller,
                        source_identity: crate::state::game_object::AbilitySource::new(
                            watched,
                            Some(watched),
                        ),
                        effects: DelayedEffects::new(vec![Effect::Move {
                            unrevealed: false,
                            face_down: false,
                            library_end: None,
                            what: ObjectSelector::This,
                            to: ZoneType::Battlefield,
                            tapped: true,
                            transformed: false,
                            attacking: false,
                            under: Some(EntersUnder::Owner),
                            with_counters: Vec::new(),
                            entry_modifications: Vec::new(),
                            linked: None,
                            optional: false,
                            attacking_player: None,
                            attach_to: None,
                        }]),
                        frequency: DelayedFrequency::Once,
                        expiry: DelayedExpiry::Never,
                        x: 0,
                    });
                }
                let binding = if bent {
                    EventBinding::Bending {
                        player: frame.controller,
                        kind: crate::flow::turn::Bending::Earth,
                    }
                } else {
                    EventBinding::None
                };
                frame.batch = Some(self.event_batch(binding, events));
                None
            }
            Effect::AddOneColorManaValue { .. }
            | Effect::AddManaCombination { .. }
            | Effect::AddManaPerColor { .. }
            | Effect::AddManaOfType { .. } => {
                frame.prepend_effects(
                    self.current_mana_output(
                        effect,
                        frame,
                        frame.chosen_value.as_deref().or_else(|| {
                            self.source_permanent_id(frame)
                                .and_then(|s| self.live_permanent(s).chosen.as_deref())
                        }),
                    )
                    .into_iter(),
                );
                None
            }
            Effect::Simultaneously { effects } => {
                let mut merged: Option<super::proposed_event::EventBatch> = None;
                for effect in effects {
                    let decision = self.execute_frame_effect(effect, frame);
                    debug_assert!(decision.is_none(), "a simultaneous instruction decided");
                    let Some(batch) = frame.batch.take() else {
                        continue;
                    };
                    match &mut merged {
                        None => merged = Some(batch),
                        Some(merged) => {
                            debug_assert_eq!(merged.binding, batch.binding);
                            // Proposal ordinals stay distinct across instructions.
                            let offset = merged
                                .events
                                .iter()
                                .map(|event| event.ordinal + 1)
                                .max()
                                .unwrap_or(0);
                            merged
                                .events
                                .extend(batch.events.into_iter().map(|mut event| {
                                    event.ordinal += offset;
                                    event
                                }));
                        }
                    }
                }
                frame.batch = merged;
                None
            }
            Effect::ForEachTarget { effects } => {
                frame.iteration = Some(TargetIteration {
                    remaining: frame.active_targets().collect(),
                    effects: effects.clone(),
                });
                None
            }
        }
    }

    /// Begin a resolution cast window: gather its cards, freeze its bounds
    /// (CR 608.2h) and offer them. With nothing castable the window closes
    /// at once.
    fn open_cast_window(
        &mut self,
        window: &CastWindow,
        frame: &mut EffectFrame,
    ) -> Option<Decision> {
        let player = frame.controller;
        let mut leftover = Leftover::Stay;
        let mut below = None;
        let cards = match &window.from {
            CastFrom::Hand => OfferedCards::Zone(ZoneType::Hand),
            CastFrom::Graveyard => OfferedCards::Zone(ZoneType::Graveyard),
            CastFrom::Objects(what) => OfferedCards::Objects(self.select(what, frame)),
            // A paradigm trigger's spell has left the stack: copy it as it
            // last existed there (CR 707.12), wherever its card is now.
            CastFrom::CopiesOf(ObjectSelector::Triggering)
                if self
                    .frame_departed(frame)
                    .is_some_and(|departed| departed.spell().is_some()) =>
            {
                let values = self.frame_departed(frame)?.spell()?.values.clone();
                let id = self.state.id_gen_mut().next_id();
                let source = Object::from_copiable_values(id, player, &values);
                OfferedCards::Objects(vec![self.create_spell_copy(
                    source,
                    id,
                    player,
                    ZoneType::Exile,
                )])
            }
            CastFrom::CopiesOf(what) => {
                let mut copies = Vec::new();
                for object in self.select(what, frame) {
                    if self.state.zones.zone_of(object) == Some(ZoneType::Exile)
                        && self.state[object].is_card()
                    {
                        let id = self.state.id_gen_mut().next_id();
                        copies.push(self.create_spell_copy(
                            self.state[object].clone(),
                            id,
                            player,
                            ZoneType::Exile,
                        ));
                    }
                }
                OfferedCards::Objects(copies)
            }
            CastFrom::ExiledWithSource { owner } => OfferedCards::ExiledWith {
                source: self.linked_ability_source(frame)?,
                owner: *owner,
            },
            CastFrom::ExiledWithCounter { counter, owner } => OfferedCards::Objects(
                [PlayerId(0), PlayerId(1)]
                    .into_iter()
                    .filter(|&seat| owner.includes(player, seat))
                    .flat_map(|seat| {
                        self.state
                            .zones
                            .zone_objects(ZoneType::Exile, seat)
                            .iter()
                            .copied()
                    })
                    .filter(|object| {
                        self.state
                            .object_counters
                            .get(object)
                            .is_some_and(|counters| counters.get(*counter) > 0)
                    })
                    .collect(),
            ),
            CastFrom::LibraryTop => {
                let object = *self
                    .state
                    .zones
                    .zone_objects(ZoneType::Library, player)
                    .last()?;
                // Even declining this offer leaves evidence about the next draw.
                self.state.library_order_pins_mut(player).insert(object);
                OfferedCards::Library(vec![object])
            }
            CastFrom::LookLibraryTop(count) => {
                let count = usize::try_from(self.effect_value(count, frame)).unwrap_or(0);
                let looked: Vec<ObjectId> = self
                    .state
                    .zones
                    .zone_objects(ZoneType::Library, player)
                    .iter()
                    .rev()
                    .take(count)
                    .copied()
                    .collect();
                if looked.is_empty() {
                    return None;
                }
                // Even declining this offer leaves evidence about those cards.
                self.state
                    .library_order_pins_mut(player)
                    .extend(looked.iter().copied());
                leftover = Leftover::Bottom(looked.clone());
                OfferedCards::Library(looked)
            }
            CastFrom::EachLibraryTop => {
                let mut objects = Vec::new();
                for owner in [PlayerId(0), PlayerId(1)] {
                    if let Some(moved) = self
                        .library_top_card(owner)
                        .and_then(|card| self.latest_appearance(self.state.object_of(card)))
                        .and_then(|appearance| self.move_library_top(appearance, ZoneType::Exile))
                    {
                        objects.push(moved.arrival.into_id());
                    }
                }
                OfferedCards::Objects(objects)
            }
            CastFrom::UntilNonland => {
                let hit = self
                    .exile_until(player, |game, top| !game.state[top].types.is_land())
                    .1?;
                leftover = Leftover::Hand;
                OfferedCards::Objects(vec![hit])
            }
            CastFrom::Cascade => {
                // CR 702.85a / CR 608.2h: if the spell with cascade left the stack
                // before the trigger resolves, use its last known mana value there.
                let source_value = i32::from(
                    frame
                        .source()
                        .map_or(0, |object| self.object_mana_value(object)),
                );
                let (exiled, hit) = self.exile_until(player, |game, top| {
                    !game.state[top].types.is_land()
                        && i32::from(game.object_mana_value(top)) < source_value
                });
                below = Some(source_value);
                leftover = Leftover::Bottom(exiled);
                OfferedCards::Objects(hit.into_iter().collect())
            }
        };
        let mut budget = None;
        match &window.mana_value {
            Some(CastManaValue::Below(value)) => below = Some(self.effect_value(value, frame)),
            Some(CastManaValue::TotalAtMost(value)) => {
                budget = Some(self.effect_value(value, frame))
            }
            None => {}
        }
        let offer = CastOffer {
            cards,
            predicate: window.predicate.clone(),
            below,
            budget,
            remaining: window
                .max_casts
                .or_else(|| (!window.any_number).then_some(1)),
            cost: window.cost.clone(),
            leave_stack: window.leave_stack,
            if_none_cast: window.if_none_cast.clone(),
            leftover,
            spending: window.spending,
            play_lands: window.play_lands,
            keyword: window.keyword,
        };
        if self.resolution_window_open(player, &offer) {
            return Some(Decision::CastDuringResolution {
                player,
                offer,
                spends: None,
            });
        }
        self.close_cast_window(offer, frame);
        None
    }

    /// Paradigm (CR 702.192a): unless a spell with this name already gave
    /// you the trigger, wait for each of your first main phases with the
    /// resolving spell as it is on the stack. Your own paradigm triggers are
    /// the record of which names you have resolved.
    fn start_paradigm(&mut self, frame: &EffectFrame) {
        let FrameCompletion::Spell { object, .. } = frame.completion else {
            return;
        };
        let (Some(spell), Some(source_identity)) =
            (self.spell_on_stack(object).cloned(), frame.source_identity)
        else {
            return;
        };
        let values = self.copiable_values(object);
        let resolved = self.state.delayed_triggers.iter().any(|trigger| {
            trigger.controller == frame.controller
                && trigger
                    .departed
                    .as_deref()
                    .and_then(Departed::spell)
                    .is_some_and(|copy| copy.values.definition.name == values.definition.name)
        });
        if resolved {
            return;
        }
        let departed = Departed::Spell(CopiableSpell {
            values,
            spell: SpellOnStack {
                spent: spell.spent.without_mana(),
                extra_entry_counters: None,
                ..spell
            },
        });
        self.add_delayed_trigger(DelayedTrigger {
            remembered: Vec::new(),
            departed: Some(Arc::new(departed)),
            event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::FirstMain,
                Actor::You,
            ))),
            controller: frame.controller,
            source_identity,
            effects: DelayedEffects::new(vec![Effect::MayCast(Box::new(
                CastWindow::new(CastFrom::CopiesOf(ObjectSelector::Triggering)).free(),
            ))]),
            frequency: DelayedFrequency::EachMatch,
            expiry: DelayedExpiry::Never,
            x: 0,
        });
    }

    /// Exile cards from the top of `player`'s library until one satisfies
    /// `hit`. The returned list includes the matching card as its last entry.
    fn exile_until(
        &mut self,
        player: PlayerId,
        mut hit: impl FnMut(&Self, ObjectId) -> bool,
    ) -> (Vec<ObjectId>, Option<ObjectId>) {
        let mut exiled = Vec::new();
        while let Some(&top) = self
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .last()
        {
            let Some(moved) = self
                .latest_appearance(top)
                .and_then(|appearance| self.move_library_top(appearance, ZoneType::Exile))
            else {
                break;
            };
            let top = moved.arrival.into_id();
            exiled.push(top);
            if hit(self, top) {
                return (exiled, Some(top));
            }
        }
        (exiled, None)
    }

    // -----------------------------------------------------------------------
    // Object selection.

    fn select_damage_sources(
        &self,
        selector: &ObjectSelector,
        frame: &EffectFrame,
    ) -> Vec<ObjectId> {
        match selector {
            ObjectSelector::This => frame.source_ref().into_iter().collect(),
            ObjectSelector::Triggering | ObjectSelector::Remembered | ObjectSelector::Attached => {
                self.select_one_or_lki(selector, frame)
                    .into_iter()
                    .collect()
            }
            _ => self.select(selector, frame),
        }
    }

    /// The first object `what` names. A triggering, remembered or enchanted
    /// permanent that has left is read as it last existed (CR 608.2h), for verbs that use its
    /// characteristics: a copy's values, a damage source.
    fn select_one_or_lki(&self, what: &ObjectSelector, frame: &EffectFrame) -> Option<ObjectId> {
        if let (ObjectSelector::Triggering, Some(Target::Permanent(id))) = (what, frame.context) {
            return self
                .permanent_object(id)
                .or_else(|| self.departed_permanent_lki(id).map(|lki| lki.object));
        }
        let known = |&object: &ObjectId| {
            self.state.live(object).is_some() || self.object_lki(object).is_some()
        };
        match what {
            ObjectSelector::Remembered => frame
                .remembered
                .iter()
                .map(|binding| binding.object)
                .find(known),
            ObjectSelector::Attached => self.frame_attached_object(frame).filter(known),
            _ => self.select(what, frame).into_iter().next(),
        }
    }

    /// The objects a selector names as the instruction resolves. A `Chosen`
    /// selector names the object the resolving player chose for this
    /// instruction (`execute_frame_effect` suspended on the choice first).
    pub(crate) fn select(&self, what: &ObjectSelector, frame: &EffectFrame) -> Vec<ObjectId> {
        let permanent = |id: Option<PermanentId>| {
            id.and_then(|id| self.permanent_object(id))
                .into_iter()
                .collect()
        };
        match what {
            ObjectSelector::This => self.source_objects(frame),
            targets @ (ObjectSelector::Target(_)
            | ObjectSelector::Targets
            | ObjectSelector::ClauseTarget(_)
            | ObjectSelector::AllTargets) => {
                let mut objects: Vec<ObjectId> = Vec::new();
                for slot in frame.slots(targets).into_iter().flatten() {
                    if let Some(object) = self.present_target_object(slot.target) {
                        // One object can be the target of several clauses
                        // (CR 115.3); it is still one object.
                        if !objects.contains(&object) {
                            objects.push(object);
                        }
                    }
                }
                objects
            }
            ObjectSelector::TargetAndSameName(_) => {
                let target = match self.present_primary_target(frame) {
                    Some(Target::Permanent(target)) => target,
                    // "and all other cards with the same name from your
                    // graveyard": the owner's graveyard holds every copy.
                    Some(Target::GraveyardCard(card)) => {
                        let name = self.state[card].name.clone();
                        let owner = self.state[card].owner;
                        return std::iter::once(card)
                            .chain(
                                self.state
                                    .zones
                                    .zone_objects(ZoneType::Graveyard, owner)
                                    .iter()
                                    .copied()
                                    .filter(|other| {
                                        *other != card && self.state[*other].name == name
                                    }),
                            )
                            .collect();
                    }
                    _ => return Vec::new(),
                };
                let named = CardPredicate {
                    named: Some(self.layer_view(target).name.as_str().into()),
                    ..Default::default()
                };
                std::iter::once(target)
                    .chain(
                        [PlayerId(0), PlayerId(1)]
                            .into_iter()
                            .flat_map(|player| self.iter_battlefield_permanents(player))
                            .filter(|id| *id != target)
                            .filter(|id| {
                                self.permanent_matches_predicate(*id, &named, Asker::Rules)
                            }),
                    )
                    .filter_map(|id| self.permanent_object(id))
                    .collect()
            }
            ObjectSelector::Triggering => self.select_triggering(frame.context),
            ObjectSelector::TriggeringSpellTargets => match frame.context {
                Some(Target::StackSpell(spell)) => self
                    .spell_info(spell)
                    .into_iter()
                    .flat_map(|lki| lki.targets)
                    .filter_map(|target| match target {
                        Target::Permanent(id) => self.permanent_object(id),
                        _ => None,
                    })
                    .collect(),
                _ => Vec::new(),
            },
            ObjectSelector::Stack { controller } => self
                .stack_controlled_by(*controller, frame.controller)
                .filter_map(|target| match target {
                    Target::StackSpell(spell) => Some(spell),
                    _ => None,
                })
                .collect(),
            ObjectSelector::OutsideGame => self.outside_game_candidates(
                frame.controller,
                &CardPredicate::default(),
                Asker::Rules,
            ),
            ObjectSelector::LibraryExceptBottom => {
                let objects = self
                    .state
                    .zones
                    .zone_objects(ZoneType::Library, frame.controller);
                let mut out: Vec<ObjectId> = objects.iter().skip(1).copied().collect();
                out.reverse();
                out
            }
            ObjectSelector::ExiledWithSource => self
                .linked_ability_source(frame)
                .map_or_else(Vec::new, |source| self.state.exiled_with(source).collect()),
            ObjectSelector::Attached => permanent(self.frame_attached(frame)),
            ObjectSelector::AttachedTo(of) => match (&**of, frame.source_ref()) {
                // The departed source itself, not the card it became.
                (ObjectSelector::This, Some(source))
                    if self.state.permanent_of(source).is_none()
                        && self.object_lki(source).is_some() =>
                {
                    vec![source]
                }
                _ => self.select(of, frame),
            }
            .into_iter()
            .flat_map(|host| match self.state.permanent_of(host) {
                Some(host) => self
                    .attachments(host)
                    .filter_map(|id| self.permanent_object(id))
                    .collect(),
                // A departed host answers with what was attached to it
                // as it left, keeping the attachments still on the board.
                None => self.object_lki(host).map_or_else(Vec::new, |lki| {
                    lki.attachments
                        .iter()
                        .flat_map(|attachments| attachments.iter())
                        .copied()
                        .filter(|&attachment| self.state.permanent_of(attachment).is_some())
                        .collect()
                }),
            })
            .collect(),
            ObjectSelector::CanEquip { equipment, hosts } => {
                let hosts = self.selected_permanents(hosts, frame);
                self.selected_permanents(equipment, frame)
                    .into_iter()
                    .filter(|&equipment| {
                        !self.is_phased_out(equipment)
                            && self.layer_view(equipment).has_subtype("Equipment")
                            && hosts
                                .iter()
                                .any(|&host| self.can_attach_to(equipment, host))
                    })
                    .filter_map(|id| self.permanent_object(id))
                    .collect()
            }
            ObjectSelector::Amassed => frame
                .amassed
                .filter(|object| self.lookup_current_permanent(*object).is_ok())
                .into_iter()
                .collect(),
            ObjectSelector::CreatedThisWay => frame
                .created
                .iter()
                .copied()
                .filter(|object| self.lookup_current_permanent(*object).is_ok())
                .collect(),
            ObjectSelector::Grantor => frame
                .grantor
                .filter(|grantor| self.lookup_current_permanent(*grantor).is_ok())
                .into_iter()
                .collect(),
            ObjectSelector::Paid(how) => frame
                .spent
                .referred_as(*how)
                .filter_map(|object| self.paid_appearance(object, *how))
                .collect(),
            ObjectSelector::Remembered => frame
                .remembered
                .iter()
                .map(|binding| binding.object)
                .filter(|object| self.state.live(*object).is_some())
                .collect(),
            ObjectSelector::Matching {
                of,
                predicate,
                in_zone,
            } => self
                .select(of, frame)
                .into_iter()
                .filter(|object| {
                    in_zone.is_none_or(|zone| self.state.zones.zone_of(*object) == Some(zone))
                        && self.object_matches_predicate(*object, predicate, Asker::Frame(frame))
                })
                .collect(),
            ObjectSelector::Moved
            | ObjectSelector::CountersPutThisWay
            | ObjectSelector::CardsThisWay
            | ObjectSelector::DamagedThisWay
            | ObjectSelector::Selected
            | ObjectSelector::Unselected => (match what {
                ObjectSelector::Moved => &frame.moved,
                ObjectSelector::CountersPutThisWay => &frame.counters_put_on,
                ObjectSelector::CardsThisWay => &frame.this_way,
                ObjectSelector::DamagedThisWay => &frame.damaged,
                ObjectSelector::Selected => &frame.selected,
                ObjectSelector::Unselected => &frame.unselected,
                _ => unreachable!(),
            })
            .iter()
            .copied()
            .filter(|object| {
                self.state.live(*object).is_some()
                    || (matches!(what, ObjectSelector::Selected | ObjectSelector::Unselected)
                        && self.outside_game_card(frame.controller, *object).is_some())
            })
            .collect(),
            // A drawn card that has since left the hand is a new object
            // there or elsewhere (CR 400.7), so it no longer matches.
            ObjectSelector::DrawnThisTurn => self
                .state
                .zones
                .zone_objects(ZoneType::Hand, frame.controller)
                .iter()
                .copied()
                .filter(|object| self.state.turn.drawn_this_turn.contains(object))
                .collect(),
            ObjectSelector::LibraryTop(count) => {
                let count = self.effect_value(count, frame).max(0) as usize;
                self.library_top_objects(frame.controller, count)
            }
            ObjectSelector::LibraryTopOf { player, count } => {
                let count = self.effect_value(count, frame).max(0) as usize;
                self.selected_player(player, frame)
                    .map(|owner| self.library_top_objects(owner, count))
                    .unwrap_or_default()
            }
            ObjectSelector::Union(members) => {
                select_union(members, |member| self.select(member, frame))
            }
            ObjectSelector::Zone(_) | ObjectSelector::ZoneOf { .. } => {
                let Some((owner, zone)) = self.selection_zone(what, frame) else {
                    return Vec::new();
                };
                self.selection_zone_cards(owner, zone)
                    .into_iter()
                    .filter_map(|card| self.state.live(self.state.object_of(card)))
                    .collect()
            }
            ObjectSelector::Players(_)
            | ObjectSelector::NextSpellYouCast
            | ObjectSelector::Affected => Vec::new(),
            ObjectSelector::Chosen { .. } => {
                debug_assert!(frame.chosen.is_some(), "a Chosen selector is chosen first");
                frame
                    .chosen
                    .filter(|object| self.lookup_current_permanent(*object).is_ok())
                    .into_iter()
                    .collect()
            }
            ObjectSelector::Each { .. } => {
                let mut objects = Vec::new();
                let answered = GameValueEnv::resolving(self, frame)
                    .for_each_object(what, |object, _| objects.push(object));
                debug_assert!(answered.is_some());
                objects
            }
        }
    }

    fn select_triggering(&self, triggering: Option<Target>) -> Vec<ObjectId> {
        match triggering {
            Some(Target::Permanent(id)) => self.permanent_object(id).map_or_else(
                || {
                    self.departed_permanent_lki(id)
                        .map_or_else(Vec::new, |lki| {
                            self.departure_arrivals(lki.object).collect()
                        })
                },
                |object| vec![object],
            ),
            Some(
                Target::GraveyardCard(object)
                | Target::ExiledCard(object)
                | Target::StackSpell(object),
            ) => self.state.live(object).into_iter().collect(),
            _ => Vec::new(),
        }
    }

    /// Exact objects excluded by a selector, before the next instruction changes its results.
    fn excluded_objects<'a>(
        &'a self,
        except: Option<&Except>,
        frame: &'a EffectFrame,
    ) -> impl Iterator<Item = ObjectId> + Clone + 'a {
        // "Another": the source as it is now, including the card a dying
        // source became (CR 400.7: Cemetery Desecrator's "exile another
        // card from a graveyard" as it dies).
        let source = match except {
            Some(Except::This) => self.source_objects(frame),
            _ => Vec::new(),
        };
        let one = match except {
            Some(Except::This) => frame.source_ref(),
            Some(Except::Triggering) => frame.context.and_then(|target| self.target_object(target)),
            _ => None,
        };
        let list = match except {
            Some(Except::Moved) => frame.moved.as_slice(),
            Some(Except::CreatedThisWay) => frame.created.as_slice(),
            _ => &[],
        };
        let remembered = match except {
            Some(Except::Remembered) => frame.remembered.as_slice(),
            _ => &[],
        };
        let targets = matches!(except, Some(Except::Target))
            .then(|| frame.active_targets())
            .into_iter()
            .flatten()
            .filter_map(|slot| self.present_target_object(slot.target));
        let kin = match except {
            Some(Except::SelectedAndKin) => self.selected_and_kin(&frame.selected),
            _ => Vec::new(),
        };
        one.into_iter()
            .chain(kin)
            .chain(source)
            .chain(targets)
            .chain(list.iter().copied())
            .chain(remembered.iter().map(|b| b.object))
    }

    /// [`Except::SelectedAndKin`]: types are compared only between permanents
    /// of one controller.
    #[cold]
    fn selected_and_kin(&self, selected: &[ObjectId]) -> Vec<ObjectId> {
        let mut kin = selected.to_vec();
        for &chosen in selected {
            let Ok(id) = self.lookup_current_permanent(chosen) else {
                continue;
            };
            let types = self.characteristics(id).creature_types.clone();
            let controller = self.live_permanent(id).controller;
            kin.extend(
                self.iter_battlefield_permanents(controller)
                    .filter(|&other| self.characteristics(other).creature_types.shares(&types))
                    .map(|other| self.live_permanent(other).object),
            );
        }
        kin
    }

    /// A battlefield permanent's mana value (CR 202.3): that of its card;
    /// 0 without a mana cost.
    pub(super) fn permanent_mana_value(&self, id: PermanentId) -> i32 {
        self.permanent_object(id)
            .map_or(0, |object| i32::from(self.object_mana_value(object)))
    }

    /// The battlefield permanents a selector names.
    pub(super) fn selected_permanents(
        &self,
        what: &ObjectSelector,
        frame: &EffectFrame,
    ) -> Vec<PermanentId> {
        self.select(what, frame)
            .into_iter()
            .filter_map(|object| self.lookup_current_permanent(object).ok())
            .collect()
    }

    /// The counters on what a selector names, as it is or (for the source
    /// and the triggering permanent) as it last existed on the battlefield.
    fn selected_counters(&self, what: &ObjectSelector, frame: &EffectFrame) -> Counters {
        let departed = |source: ObjectId| self.object_lki(source).map(|lki| lki.counters.clone());
        let present = |id: PermanentId| {
            self.state.permanents[id]
                .as_ref()
                .map(|permanent| permanent.counters.clone())
        };
        match what {
            ObjectSelector::This => {
                frame
                    .source_ref()
                    .and_then(|source| match self.lookup_current_permanent(source) {
                        Ok(id) => present(id),
                        Err(_) => departed(source),
                    })
            }
            ObjectSelector::Triggering => match frame.context {
                Some(Target::Permanent(id)) => self.with_permanent_or_lki(
                    id,
                    |p| p.counters.clone(),
                    |lki| lki.counters.clone(),
                ),
                _ => None,
            },
            other => self
                .selected_permanents(other, frame)
                .first()
                .and_then(|id| present(*id)),
        }
        .unwrap_or_default()
    }

    /// CR 400.7, 713. A departed permanent can become two cards. Each
    /// arrival remains identifiable only until its own next zone change.
    fn departure_arrivals(&self, departed: ObjectId) -> impl Iterator<Item = ObjectId> + '_ {
        self.object_lki(departed)
            .into_iter()
            .flat_map(|lki| std::iter::once(lki.object).chain(lki.meld_partner))
            .filter_map(|previous| self.state.zones.successor(previous))
            .filter(|arrival| {
                matches!(
                    self.state.zones.zone_of(*arrival),
                    Some(ZoneType::Graveyard | ZoneType::Exile)
                )
            })
    }

    fn live_source_object(&self, source: ObjectId) -> Option<ObjectId> {
        self.state.live(source).filter(|object| {
            self.state
                .permanent_of(*object)
                .is_none_or(|id| !self.is_phased_out(id))
        })
    }

    fn source_objects(&self, frame: &EffectFrame) -> Vec<ObjectId> {
        match frame.source_ref() {
            Some(source) => match self.live_source_object(source) {
                Some(object) => vec![object],
                None if frame.follows_departure => self.departure_arrivals(source).collect(),
                None => Vec::new(),
            },
            None => frame
                .source()
                .filter(|source| self.spell_on_stack(*source).is_some())
                .into_iter()
                .collect(),
        }
    }

    /// The exact object a chosen target is, when it is a card object.
    pub(crate) fn target_object(&self, target: Target) -> Option<ObjectId> {
        match target {
            Target::Permanent(id) => self.permanent_object(id),
            Target::GraveyardCard(object) | Target::ExiledCard(object) => Some(object),
            Target::StackSpell(object_id) => self.state.live(object_id),
            Target::Player(_) | Target::StackAbility(_) => None,
        }
    }

    fn present_target_object(&self, target: Target) -> Option<ObjectId> {
        self.target_is_present(target)
            .then(|| self.target_object(target))
            .flatten()
    }

    pub(crate) fn source_permanent_id(&self, frame: &EffectFrame) -> Option<PermanentId> {
        frame
            .source_ref()
            .and_then(|source| self.lookup_current_permanent(source).ok())
    }

    /// What an "attached to" instruction names, while it is still there.
    fn attach_host(&self, host: &AttachHost, frame: &EffectFrame) -> Option<AttachmentTarget> {
        match host {
            AttachHost::Player(selector) => Some(AttachmentTarget::of_player(
                self.selected_player(selector, frame)?,
            )),
            AttachHost::Permanent(selector) => {
                let host = *self.selected_permanents(selector, frame).first()?;
                Some(AttachmentTarget::Permanent(self.permanent_object(host)?))
            }
        }
    }

    pub(super) fn can_attach_to(&self, attachment: PermanentId, host: PermanentId) -> bool {
        attachment != host
            && !self.is_phased_out(attachment)
            && !self.is_phased_out(host)
            && {
                let view = self.layer_view(attachment);
                !view.has_subtype("Equipment")
                    || (!view.is_creature() && self.layer_view(host).is_creature())
            }
            && !self.protected_from_permanent(host, attachment)
    }

    /// Returns true when the attachment changes hosts. An attachment already
    /// on this host keeps its timestamp (CR 701.3b).
    pub(crate) fn attach_permanent_to(
        &mut self,
        attachment: PermanentId,
        host: PermanentId,
    ) -> bool {
        let Some(current) = self.state.permanents[attachment].as_ref() else {
            return false;
        };
        let Some(object) = self.permanent_object(host) else {
            return false;
        };
        if current.attached_to == Some(AttachmentTarget::Permanent(object))
            || !self.can_attach_to(attachment, host)
        {
            return false;
        }
        self.attach(attachment, AttachmentTarget::Permanent(object));
        true
    }

    /// Attach the resolving Aura to `player` if it can enchant them.
    fn attach_source_to_player(&mut self, frame: &EffectFrame, player: PlayerId) {
        let Some(aura) = self.source_permanent_id(frame) else {
            return;
        };
        let Some(permanent) = self.state.permanents[aura].as_ref() else {
            return;
        };
        let source = self.targeting_source(permanent.controller, permanent.object);
        let legal = self.state[permanent.object]
            .enchant()
            .is_some_and(|enchant| self.can_enchant_player(player, enchant, &source));
        if legal {
            self.attach(aura, AttachmentTarget::of_player(player));
        }
    }

    fn attach(&mut self, attachment: PermanentId, host: AttachmentTarget) {
        let timestamp = self.state.id_gen_mut().next_timestamp();
        if let Some(permanent) = self.state.permanents[attachment].as_mut() {
            permanent.attached_to = Some(host);
            // CR 613.7e: an attachment receives a new timestamp.
            permanent.timestamp = timestamp;
        }
    }

    fn resolve_copy_exceptions(
        &self,
        exceptions: &[CopyException<EffectValue>],
        frame: &EffectFrame,
    ) -> Vec<CopyException> {
        exceptions
            .iter()
            .map(|exception| exception.map(|value| self.effect_value(value, frame)))
            .collect()
    }

    /// The paying appearance's battlefield LKI (CR 608.2h), the exiled
    /// card an "exile a card" cost made (CR 400.7j), or the paying
    /// appearance while it remains.
    fn paid_appearance(&self, object: ObjectId, how: How) -> Option<ObjectId> {
        if self.object_lki(object).is_some() {
            return Some(object);
        }
        if how == How::Exiled {
            if let Some(exiled) = self
                .state
                .zones
                .successor(object)
                .filter(|exiled| self.state.zones.zone_of(*exiled) == Some(ZoneType::Exile))
            {
                return Some(exiled);
            }
        }
        self.state.live(object)
    }

    /// Read the current form or the exact appearance's final values (CR 608.2h).
    fn copiable_values_or_lki(&self, copied: ObjectId) -> Option<CopiableValues> {
        let content = default_content_pack();
        if self.state.object(copied).is_ok() {
            Some(self.copiable_values(copied))
        } else {
            self.object_lki(copied)
                .map(|lki| content.departed_copiable_values(lki))
        }
    }

    #[cfg(test)]
    pub(crate) fn test_target_is_legal(
        &self,
        target: Target,
        spec: &TargetSpec,
        controller: PlayerId,
    ) -> bool {
        self.target_is_legal(
            target,
            spec,
            &TargetingSource {
                controller,
                colors: 0,
                types: 0,
                subtypes: SubtypeSet::default(),
                from_ability: false,
            },
            Asker::Rules,
        )
    }

    /// Check whether a target is (still) legal for a given TargetSpec, from
    /// the perspective of `controller` ("you").
    pub(crate) fn target_is_legal(
        &self,
        target: Target,
        spec: &TargetSpec,
        source: &TargetingSource,
        asker: Asker<'_>,
    ) -> bool {
        let controller = source.controller;
        match target {
            Target::Permanent(id) => {
                let Some(clause) = spec.permanent_clause() else {
                    return false;
                };
                let Some(permanent) = self.state.permanents.get(id.0).and_then(|p| p.as_ref())
                else {
                    return false;
                };
                self.state.zones.zone_of(permanent.object) == Some(ZoneType::Battlefield)
                    && !self.is_phased_out(id)
                    && self.with_layer_board(|board| {
                        // CR 702.11b applies regardless of target wording, including
                        // when rechecking already selected targets (CR 608.2b).
                        let view = board.view(id);
                        let opposing = permanent.controller != controller;
                        let disallowed = view.keywords.has(Keyword::Shroud)
                            || (opposing && view.keywords.has(Keyword::Hexproof))
                            || view.static_abilities.iter().any(|ability| match ability {
                                StaticAbility::HexproofFrom(q) => opposing && source.matches(*q),
                                StaticAbility::AbilitiesCantTarget(q) => {
                                    opposing && source.from_ability && source.matches(*q)
                                }
                                _ => source.is_warded_off_by(ability, permanent.controller),
                            });
                        !disallowed
                            && self.permanent_matches_clause_on_board(
                                id, clause, controller, asker, board,
                            )
                    })
            }
            // A protected player can't be targeted by a matching source,
            // their own included unless the quality is opponents (CR 702.16b).
            Target::Player(player)
                if self.player_protected_from(player, source)
                    || (player != controller
                        && (self.player_has(player, &Modification::Hexproof)
                            || self.player_hexproof_from(player, source))) =>
            {
                false
            }
            Target::Player(player) => spec.matches_player(controller, player),
            Target::StackSpell(object) => self.spell_on_stack(object).is_some_and(|spell| {
                // Copies are not cast (CR 707.10). A hand belongs to the card's owner (CR 400.3).
                let cast_from_owners_hand =
                    spell.cast_from == Some(ZoneType::Hand) && self.state.card_of(object).is_some();
                spec.targets_permanent.as_deref().is_none_or(|clause| {
                    self.with_layer_board(|board| {
                        spell.answers.chosen.iter().any(|target| match *target {
                            Target::Permanent(id) => {
                                self.state
                                    .permanents
                                    .get(id.0)
                                    .is_some_and(|slot| slot.is_some())
                                    && self.permanent_matches_clause_on_board(
                                        id, clause, controller, asker, board,
                                    )
                            }
                            _ => false,
                        })
                    })
                }) && spec
                    .spell_predicates(
                        controller,
                        spell.controller,
                        self.state[object].owner,
                        spell.answers.chosen.len(),
                        Some(cast_from_owners_hand),
                    )
                    .any(|predicate| {
                        predicate.is_default()
                            || self.object_matches_predicate(object, predicate, asker)
                    })
            }),
            Target::StackAbility(_) => self.stack_index_of(target).is_some_and(|index| {
                let ability = &self.state.stack_objects[index];
                let source = ability.source_object();
                ability.ability_kind().is_some_and(|kind| {
                    spec.admits_ability(
                        controller,
                        ability.controller(),
                        kind,
                        ability.targets().len(),
                    ) && spec
                        .abilities
                        .as_ref()
                        .and_then(|ability| ability.source.as_deref())
                        // The CR 702.179d speed trigger has no source object, so
                        // only a source-restricted spec rejects it.
                        .is_none_or(|predicate| {
                            source.is_some_and(|source| {
                                self.recorded_object_matches_predicate(source, predicate, asker)
                            })
                        })
                })
            }),
            Target::GraveyardCard(object) => {
                self.state.card_of(object).is_some()
                    && self.state.zones.zone_of(object) == Some(ZoneType::Graveyard)
                    && spec
                        .graveyard_predicates(controller, self.state[object].owner)
                        .any(|predicate| {
                            predicate.is_default()
                                || self.object_matches_predicate(object, predicate, asker)
                        })
            }
            // Face-down exile is hidden information, never a public target.
            Target::ExiledCard(object) => {
                self.state.card_of(object).is_some()
                    && self.state.zones.zone_of(object) == Some(ZoneType::Exile)
                    && !self.is_face_down_in_exile(object)
                    && (!spec.exiled_with_source
                        || asker
                            .linked_source(self)
                            .is_some_and(|linked| self.exiled_with(linked, object)))
                    && spec
                        .exile_predicates(controller, self.state[object].owner)
                        .any(|predicate| {
                            predicate.is_default()
                                || self.object_matches_predicate(object, predicate, asker)
                        })
            }
        }
    }

    pub(super) fn targets_for_characteristics<'a>(
        &'a self,
        requirement: impl Into<TargetClauseRef<'a>>,
        source: AbilitySource,
        linked_set: Option<AbilitySet>,
        targeting: TargetingSource,
        x: i32,
        spent: &'a PaymentReceipt,
        follows_departure: bool,
    ) -> impl Iterator<Item = Target> + 'a {
        let requirement = requirement.into();
        let linked = self.linked_with(source.object(), linked_set);
        self.target_candidates(requirement.spec, targeting.controller, Some(linked))
            .filter(self.target_clause_filter(
                requirement,
                targeting,
                Asker::Linked(linked),
                Some(source),
                x,
                spent,
                follows_departure,
            ))
    }

    /// Check a single target against the current board, including at resolution (CR 608.2b).
    pub(crate) fn target_fits_clause<'a>(
        &self,
        target: Target,
        requirement: impl Into<TargetClauseRef<'a>>,
        targeting: &TargetingSource,
        source: AbilitySource,
        linked_set: Option<AbilitySet>,
        x: i32,
        spent: &PaymentReceipt,
        follows_departure: bool,
    ) -> bool {
        self.target_clause_filter(
            requirement.into(),
            *targeting,
            Asker::Linked(self.linked_with(source.object(), linked_set)),
            Some(source),
            x,
            spent,
            follows_departure,
        )(&target)
    }

    pub(super) fn target_fits_pending_spell_clause<'a>(
        &self,
        target: Target,
        requirement: impl Into<TargetClauseRef<'a>>,
        targeting: &TargetingSource,
        face: &PrintedCharacteristics,
        x: i32,
    ) -> bool {
        self.target_clause_filter(
            requirement.into(),
            *targeting,
            Asker::PendingSpell(face),
            None,
            x,
            PaymentReceipt::none(),
            false,
        )(&target)
    }

    fn target_clause_filter<'a>(
        &'a self,
        requirement: TargetClauseRef<'a>,
        targeting: TargetingSource,
        asker: Asker<'a>,
        source: Option<AbilitySource>,
        x: i32,
        spent: &'a PaymentReceipt,
        follows_departure: bool,
    ) -> impl FnMut(&Target) -> bool + 'a {
        // Every candidate sees the same board. A later target choice or resolution
        // creates its own filter and reads the limit from that position.
        let mut mana_value_limit = None;
        move |&target| {
            if !self.target_is_legal(target, requirement.spec, &targeting, asker)
                || (requirement.another()
                    && source.is_some_and(|source| {
                        self.target_is_source(target, source, follows_departure)
                    }))
            {
                return false;
            }
            if requirement.relation() == Some(crate::state::ability::TargetRelation::OtherThanHost)
                && self.target_is_sources_host(target, source)
            {
                return false;
            }
            if requirement.max_mana_value().is_some() || requirement.exact_mana_value().is_some() {
                let mana_value = match target {
                    Target::Permanent(_)
                    | Target::StackSpell(_)
                    | Target::GraveyardCard(_)
                    | Target::ExiledCard(_) => self.target_mana_value(target),
                    Target::Player(_) | Target::StackAbility(_) => return false,
                };
                let (max, exact) = mana_value_limit.get_or_insert_with(|| {
                    let frame = EffectFrame {
                        spent: spent.clone(),
                        ..EffectFrame::at_announcement(
                            targeting.controller,
                            source,
                            x,
                            follows_departure,
                        )
                    };
                    let read = |bound: Option<&EffectValue>| {
                        bound.map(|value| self.effect_value_in(value, &frame, None, asker))
                    };
                    (
                        read(requirement.max_mana_value()),
                        read(requirement.exact_mana_value()),
                    )
                });
                let mana_value = i64::from(mana_value);
                return max.is_none_or(|max| mana_value <= i64::from(max))
                    && exact.is_none_or(|exact| mana_value == i64::from(exact));
            }
            true
        }
    }

    /// Whether `target` is the permanent `source` is, or was last, attached to.
    fn target_is_sources_host(&self, target: Target, source: Option<AbilitySource>) -> bool {
        let (Target::Permanent(target), Some(source)) = (target, source) else {
            return false;
        };
        self.attachment_of(source.object())
            .flatten()
            .is_some_and(|host| self.permanent_object(target) == Some(host))
    }

    fn target_is_source(
        &self,
        target: Target,
        source: AbilitySource,
        follows_departure: bool,
    ) -> bool {
        match target {
            Target::Permanent(id) => self.permanent_object(id) == Some(source.object()),
            Target::ExiledCard(card) => card == source.object(),
            Target::GraveyardCard(card) => {
                card == source.object()
                    || follows_departure
                        && source.reference().is_some_and(|object| {
                            self.departure_arrivals(object)
                                .any(|arrival| arrival == card)
                        })
            }
            _ => false,
        }
    }

    /// Battlefield matches in seat order, without targeting restrictions.
    pub(super) fn clause_permanents(
        &self,
        clause: &ObjectClause,
        controller: PlayerId,
        asker: Asker<'_>,
    ) -> Vec<PermanentId> {
        self.with_layer_board(|board| {
            clause
                .battlefield_seats(controller)
                .flat_map(|seat| self.iter_battlefield_permanents(seat))
                .filter(|&id| {
                    self.permanent_matches_clause_on_board(id, clause, controller, asker, board)
                })
                .collect()
        })
    }

    /// Match a permanent without targeting restrictions (e.g. CR 704.5m).
    pub(crate) fn permanent_matches_clause(
        &self,
        id: PermanentId,
        clause: &ObjectClause,
        controller: PlayerId,
        asker: Asker<'_>,
    ) -> bool {
        self.with_layer_board(|board| {
            self.permanent_matches_clause_on_board(id, clause, controller, asker, board)
        })
    }

    fn permanent_matches_clause_on_board(
        &self,
        id: PermanentId,
        clause: &ObjectClause,
        controller: PlayerId,
        asker: Asker<'_>,
        board: &LayerBoard,
    ) -> bool {
        let Some(permanent) = self.state.permanents[id].as_ref() else {
            return false;
        };
        clause
            .permanent_predicates(
                controller,
                permanent.controller,
                self.state[permanent.object].owner,
            )
            .any(|predicate| {
                if predicate.only_card_types() {
                    predicate.matches_card_types(|ty| board.view(id).types.types.contains(&ty))
                } else {
                    self.permanent_matches_predicate_on_board(id, predicate, asker, board)
                }
            })
    }

    /// The object's mana value: a transformed permanent's front face
    /// (CR 712.6d), a melded permanent's two cards together (CR 713.5c), 0
    /// face down (CR 708.2), and a spell on the stack counts its announced X
    /// (CR 202.3e). A departed appearance keeps its own mana value (CR 608.2h).
    pub(crate) fn object_mana_value(&self, object: ObjectId) -> u8 {
        if let Some(second) = self.state.zones.melded_card(object) {
            let first = self.state.card_of(object).expect("melded primary card");
            return self.meld_mana_value(first, second);
        }
        // A layer-1 copy shows the copied printing with no transforming
        // faces, so its cost is the copied mana cost. Reading it in place
        // avoids materializing the copiable object on this hot path.
        let Ok(appearance) = self.state.object(object) else {
            // Quiet removal can leave a departed token as its slot's latest generation.
            if let Some(lki) = self.object_lki(object) {
                return lki.battlefield.mana_value;
            }
            if let Some(spell) = self.state.spell_lki.get(&object) {
                return spell.mana_value;
            }
            if self.state.zones.is_latest(object) {
                return self.state.entry_object(object).mana_value_with_x(0);
            }
            return self
                .state
                .objects
                .retained_base(object)
                .and_then(|(_, printed)| printed.mana_cost.as_ref())
                .map_or(0, |cost| cost.mana_value);
        };
        let cost = match self.state.effects.copy_on(object) {
            Some((values, _)) => values.definition.printed.mana_cost.as_ref(),
            None => appearance.mana_value_cost(),
        };
        debug_assert_eq!(cost, self.copiable_object(object).mana_value_cost());
        let Some(cost) = cost else {
            return 0;
        };
        if cost.x == 0 {
            return cost.mana_value;
        }
        let x = self.spell_on_stack(object).map_or(0, |spell| spell.x);
        cost.mana_value_at(x)
    }
}

#[cfg(test)]
#[path = "resolution_tests.rs"]
mod resolution_tests;

/// Read `ManaSpentToCast`/`ColorsSpentToCast` from a spell's payment.
pub(super) fn spent_to_cast(
    spent: &crate::state::payment::PaymentReceipt,
    value: &EffectValue,
) -> i32 {
    match value {
        EffectValue::ManaSpentToCast { color: None } => i32::from(spent.total()),
        EffectValue::ManaSpentToCast { color: Some(color) } => spent
            .mana()
            .iter()
            .filter(|unit| unit.color == *color as u8)
            .count() as i32,
        _ => i32::from(spent.colors()),
    }
}

impl Game {
    /// CR 603.4, 400.7d: without a frame (an intervening "if" or a static),
    /// read what was spent on the spell the source permanent came from. A
    /// copy of a spell was never paid for (CR 707.10), so it spent nothing.
    pub(super) fn source_spent_to_cast(&self, source: ObjectId, value: &EffectValue) -> i32 {
        let none = crate::state::payment::PaymentReceipt::default();
        let spent = self
            .state
            .spell_entry(source)
            .map_or(&none, |entry| entry.payment.as_ref().unwrap_or(&none));
        spent_to_cast(spent, value)
    }
}
