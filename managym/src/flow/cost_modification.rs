//! Price spells and activated abilities during announcement (CR 601.2f, 602.2b, 606.5).

use super::{
    game::{ActivationSource, CastChoices, Game},
    layers::matches_view,
    statics::{Asker, LayerBoard},
};
use crate::state::{
    ability::EffectValue,
    card::{ActivatedAbilityDefinition, StaticAbility},
    cost_modification::{
        CastOrigin, CostChange, CostModification, CostSubject, CostTarget, ManaAmount,
    },
    game_object::{ObjectId, PermanentId, PlayerId, Target},
    mana::{ManaCost, ManaSpending},
    permanent::CounterKind,
    zone::ZoneType,
};
use std::sync::Arc;

/// A functioning battlefield or command-zone modifier, indexed by the payer.
#[derive(Clone, Debug, PartialEq)]
pub(super) struct CostModifierSource {
    pub object: ObjectId,
    pub controller: PlayerId,
    pub modifier: Arc<CostModification>,
}

fn cost_modification(ability: &StaticAbility) -> Option<&CostModification> {
    match ability {
        StaticAbility::CostModification(modifier) => Some(modifier),
        _ => None,
    }
}

fn generic_amount(value: i32) -> u8 {
    value.clamp(0, i32::from(u8::MAX)) as u8
}

fn mana_amount(amount: &ManaAmount, value: impl FnOnce(&EffectValue) -> i32) -> ManaCost {
    match amount {
        ManaAmount::Generic(amount) => {
            ManaCost::default().with_generic(generic_amount(value(amount)))
        }
        ManaAmount::Mana(amount) => amount.clone(),
    }
}

fn mana_increase(change: &CostChange, value: impl FnOnce(&EffectValue) -> i32) -> Option<ManaCost> {
    match change {
        CostChange::Increase(amount) => Some(mana_amount(amount, value)),
        _ => None,
    }
}

fn mana_reduction(
    change: &CostChange,
    value: impl FnOnce(&EffectValue) -> i32,
) -> Option<(ManaCost, u8)> {
    match change {
        CostChange::Reduce {
            amount,
            minimum_mana,
        } => Some((mana_amount(amount, value), *minimum_mana)),
        _ => None,
    }
}

/// Each floor limits only the reduction that supplied it.
fn apply_mana_reduction(cost: ManaCost, (reduction, minimum_mana): (ManaCost, u8)) -> ManaCost {
    if minimum_mana == 0 {
        cost.reduced_by(&reduction)
    } else {
        // The reductions with a floor are generic (Training Grounds).
        cost.reduced_generic(
            reduction
                .generic()
                .min(cost.mana_value.saturating_sub(minimum_mana)),
        )
    }
}

impl Game {
    fn modifier_condition(
        &self,
        modifier: &CostModification,
        controller: PlayerId,
        object: ObjectId,
    ) -> bool {
        modifier
            .condition
            .as_ref()
            .is_none_or(|condition| self.check_source_condition(condition, controller, object))
    }

    /// A matching target earns the reduction once, or once for each named
    /// counter on it. If several targets qualify, use the largest reduction.
    fn target_multiplier(
        &self,
        test: &CostTarget,
        source: ObjectId,
        targets: impl Iterator<Item = Target>,
    ) -> i32 {
        targets
            .filter_map(|target| {
                let Target::Permanent(id) = target else {
                    return None;
                };
                match test {
                    CostTarget::This => (self.live_permanent(id).object == source).then_some(1),
                    CostTarget::Matching {
                        predicate,
                        per_counter,
                    } => self
                        .permanent_matches_predicate(id, predicate, Asker::Source(source))
                        .then(|| {
                            per_counter.map_or(1, |kind| self.live_permanent(id).counters.get(kind))
                        }),
                }
            })
            .max()
            .unwrap_or(0)
    }

    pub(crate) fn spell_priced_by_targets(&self, object: ObjectId, cast: CastChoices) -> bool {
        cast.spell(&self.state[object])
            .statics
            .iter()
            .any(|ability| {
                cost_modification(ability).is_some_and(|modifier| {
                    matches!(modifier.subject, CostSubject::This) && modifier.target.is_some()
                }) && self.static_ability_functions(object, ability)
            })
    }

    fn own_spell_modifiers(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> impl Iterator<Item = &CostModification> {
        cast.spell(&self.state[object])
            .statics
            .iter()
            .filter_map(move |ability| {
                let modifier = cost_modification(ability)?;
                (matches!(modifier.subject, CostSubject::This)
                    && self.static_ability_functions(object, ability)
                    && self.modifier_condition(modifier, player, object))
                .then_some(modifier)
            })
    }

    fn battlefield_spell_modifier_applies(
        &self,
        source: &CostModifierSource,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        let CostSubject::Spells { predicate, origin } = &source.modifier.subject else {
            return false;
        };
        let from_origin = match origin {
            CastOrigin::Any => true,
            CastOrigin::OutsideHand => self.casting_zone(object) != ZoneType::Hand,
            CastOrigin::Graveyard => self.casting_zone(object) == ZoneType::Graveyard,
        };
        from_origin
            && cast.matches_spell(self, object, predicate, Asker::Source(source.object))
            && self.modifier_condition(&source.modifier, source.controller, source.object)
    }

    /// Spell price changes recorded on `player` by resolved effects ("artifact
    /// spells you cast this turn cost {1} less"), CR 601.2f.
    fn player_spell_modifiers(&self, player: PlayerId) -> impl Iterator<Item = &CostModification> {
        self.player_effects(player)
            .filter_map(|effect| match &effect.modification {
                crate::state::effect::Modification::SpellCost(modifier)
                | crate::state::effect::Modification::NextSpellCost(modifier) => Some(&**modifier),
                _ => None,
            })
    }

    fn recorded_spell_modifier_applies(
        &self,
        modifier: &CostModification,
        object: ObjectId,
        cast: CastChoices,
    ) -> bool {
        let CostSubject::Spells { predicate, origin } = &modifier.subject else {
            return false;
        };
        (*origin == CastOrigin::Any || self.casting_zone(object) != ZoneType::Hand)
            && cast.matches_spell(self, object, predicate, Asker::Source(object))
    }

    /// The one-shot price records on `player` that casting `object` spends.
    pub(super) fn spent_next_spell_costs(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    ) -> Vec<std::sync::Arc<CostModification>> {
        self.player_effects(player)
            .filter_map(|effect| match &effect.modification {
                crate::state::effect::Modification::NextSpellCost(modifier)
                    if self.recorded_spell_modifier_applies(modifier, object, cast) =>
                {
                    Some(modifier.clone())
                }
                _ => None,
            })
            .collect()
    }

    /// Usually either half leaves the same total cost. A colored reduction
    /// can make the halves price differently, so fix them before pricing.
    pub(super) fn price_depends_on_hybrid_colors(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        cost: &ManaCost,
    ) -> bool {
        if cost.hybrid.is_empty() {
            return false;
        }
        let reduces_half = |modifier: &CostModification| {
            matches!(&modifier.change, CostChange::Reduce {
                amount: ManaAmount::Mana(reduction),
                minimum_mana: 0,
            } if cost.hybrid.iter().flatten().any(|&color| reduction.cost[color as usize] != 0))
        };
        self.own_spell_modifiers(player, object, cast)
            .any(reduces_half)
            || self.player_spell_modifiers(player).any(|modifier| {
                reduces_half(modifier)
                    && self.recorded_spell_modifier_applies(modifier, object, cast)
            })
            || self.layer_board().play_rules[player.0]
                .spell_cost_modifiers
                .iter()
                .any(|source| {
                    reduces_half(&source.modifier)
                        && self.battlefield_spell_modifier_applies(source, object, cast)
                })
    }

    /// CR 601.2f: price the announced obligations. Before targets are chosen,
    /// a target-dependent reduction applies if a candidate would earn it.
    pub(crate) fn effective_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
    ) -> Option<ManaCost> {
        let (cost, complete) = self.spell_cost_after_hybrid_choices(player, object, cast)?;
        complete.then(|| self.price_spell_cost(player, object, cast, targets, cost))
    }

    pub(super) fn price_spell_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        targets: Option<&[Target]>,
        cost: ManaCost,
    ) -> ManaCost {
        let card_ref = cast.spell(&self.state[object]);
        let board = self.layer_board();
        let battle = |increase: bool| {
            board.play_rules[player.0]
                .spell_cost_modifiers
                .iter()
                .filter(move |source| {
                    increase == matches!(source.modifier.change, CostChange::Increase(_))
                        && self.battlefield_spell_modifier_applies(source, object, cast)
                })
        };
        // The catalog guard admits own taxes only without a target.
        let own = |targeted: bool| {
            self.own_spell_modifiers(player, object, cast)
                .filter(move |modifier| modifier.target.is_some() == targeted)
        };
        let bound = |value: &EffectValue| self.spell_cost_value(value, player, object, card_ref);
        let recorded = |increase: bool| {
            self.player_spell_modifiers(player).filter(move |modifier| {
                increase == matches!(modifier.change, CostChange::Increase(_))
                    && self.recorded_spell_modifier_applies(modifier, object, cast)
            })
        };
        let increases = own(false)
            .chain(recorded(true))
            .filter_map(|modifier| mana_increase(&modifier.change, bound))
            .chain(battle(true).filter_map(|source| {
                mana_increase(&source.modifier.change, |value| {
                    self.spell_cost_value(value, source.controller, source.object, card_ref)
                })
            }));
        let mut cost = increases.fold(cost, |cost, increase| cost.plus(&increase));
        for modifier in own(false).chain(recorded(false)) {
            let CostChange::Reduce {
                amount,
                minimum_mana,
            } = &modifier.change
            else {
                continue;
            };
            // A generic discount cannot touch a colored pip. Casting still
            // spends every matching one-shot grant, even a redundant one.
            if cost.generic() == 0 && matches!(amount, ManaAmount::Generic(_)) {
                continue;
            }
            cost = apply_mana_reduction(cost, (mana_amount(amount, bound), *minimum_mana));
        }
        let battlefield_reductions = battle(false).filter_map(|source| {
            mana_reduction(&source.modifier.change, |value| {
                self.spell_cost_value(value, source.controller, source.object, card_ref)
            })
        });
        let target_reductions = own(true).filter_map(|modifier| {
            let test = modifier.target.as_ref()?;
            let multiplier = match targets {
                Some(targets) => self.target_multiplier(test, object, targets.iter().copied()),
                None => self.target_multiplier(
                    test,
                    object,
                    card_ref
                        .target_requirements()
                        .iter()
                        .flat_map(|requirement| {
                            self.legal_spell_targets(player, object, card_ref, requirement)
                        }),
                ),
            };
            mana_reduction(&modifier.change, |value| {
                bound(value).saturating_mul(multiplier)
            })
        });
        let cost = battlefield_reductions
            .chain(target_reductions)
            .fold(cost, apply_mana_reduction);

        // CR 601.2h applies spending permissions after settling the total.
        let route_spending = self
            .cast_play_permission(object, cast)
            .and_then(|permission| permission.terms.spending)
            .or(cast.spending);
        let spending = if board.static_kinds.spell_spending
            && self.has_functioning_static(Some(player), |source, ability| {
                matches!(ability, StaticAbility::SpendAnyManaToCast(predicate)
                if cast.matches_spell(self, object, predicate, Asker::Source(source.object)))
            }) {
            Some(ManaSpending::AnyType)
        } else {
            route_spending
        };
        let Some(spending) = spending else {
            return cost;
        };
        let colors = board.play_rules[player.0].pay_life_for_mana;
        if colors == 0 {
            return cost.spent_as(spending);
        }

        let mut covered = 0u8;
        for color in crate::state::mana::Color::COLORS {
            if colors & color.bit() != 0 {
                covered = covered.saturating_add(cost.cost[color as usize]);
            }
        }
        for &[a, b] in &cost.hybrid {
            if colors & (a.bit() | b.bit()) != 0 {
                covered = covered.saturating_add(1);
            }
        }
        let mut cost = cost.spent_as(spending);
        // Keep a life option for a symbol the spending permission made generic.
        covered = covered.min(cost.generic());
        cost.cost[crate::state::mana::Color::Generic as usize] -= covered;
        cost.phyrexian_any = cost.phyrexian_any.saturating_add(covered);
        cost
    }

    fn own_activation_reductions<'a>(
        &'a self,
        player: PlayerId,
        object: ObjectId,
        ability: &'a ActivatedAbilityDefinition,
    ) -> impl Iterator<Item = (ManaCost, u8)> + 'a {
        ability
            .cost_modifications
            .iter()
            .filter_map(move |modifier| {
                if modifier.target.is_some() || !self.modifier_condition(modifier, player, object) {
                    return None;
                }
                mana_reduction(&modifier.change, |value| {
                    if let EffectValue::Objects { of, in_zone: None } = value {
                        if let Some(predicate) = of.as_each_you_control() {
                            return i32::from(self.activation_discount(player, predicate, object));
                        }
                    }
                    self.bound_value(value, player, Some(object), None)
                })
            })
    }

    pub(super) fn price_card_activation_cost(
        &self,
        player: PlayerId,
        object: ObjectId,
        ability: &ActivatedAbilityDefinition,
        cost: ManaCost,
    ) -> ManaCost {
        self.own_activation_reductions(player, object, ability)
            .fold(cost, apply_mana_reduction)
    }

    pub(super) fn price_activation_cost(
        &self,
        board: &LayerBoard,
        id: PermanentId,
        ability: &ActivatedAbilityDefinition,
        cost: ManaCost,
    ) -> ManaCost {
        let permanent = self.live_permanent(id);
        let player = permanent.controller;
        let object = permanent.object;
        let battlefield = board.play_rules[player.0]
            .activation_cost_modifiers
            .iter()
            .filter_map(|source| {
                let modifier = &source.modifier;
                if modifier.target.is_some()
                    || !matches!(modifier.change, CostChange::Reduce { .. })
                {
                    return None;
                }
                let subject = match &modifier.subject {
                    CostSubject::Activated {
                        source: predicate,
                        ability: kind,
                        other,
                    } => {
                        kind.is_none_or(|kind| ability.is_kind(kind))
                            && !(*other && source.object == object)
                            && {
                                let asker = self.object_predicate_source(
                                    Asker::Source(source.object),
                                    predicate,
                                    |id| Some(board.view(id)),
                                );
                                matches_view(self, id, predicate, board.view(id), asker)
                            }
                    }
                    CostSubject::ThisActivated { ability: kind } => {
                        source.object == object && kind.is_none_or(|kind| ability.is_kind(kind))
                    }
                    CostSubject::This | CostSubject::Spells { .. } => false,
                };
                if !subject || !self.modifier_condition(modifier, source.controller, source.object)
                {
                    return None;
                }
                mana_reduction(&modifier.change, |value| {
                    self.bound_value(value, source.controller, Some(source.object), None)
                })
            });
        let power_up = (ability.restrictions.power_up
            && permanent.entered_this_turn(self.state.turn.turn_number))
        .then(|| self.copiable_printed(object).mana_cost.as_ref())
        .flatten()
        .map(|cost| (cost.clone(), 0));
        power_up
            .into_iter()
            .chain(self.own_activation_reductions(player, object, ability))
            .chain(battlefield)
            .fold(cost, apply_mana_reduction)
    }

    pub(crate) fn activation_priced_by_targets(
        &self,
        player: PlayerId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        ability
            .cost_modifications
            .iter()
            .any(|modifier| modifier.target.is_some())
            || ability.equip
                && self.with_layer_board(|board| {
                    board.play_rules[player.0]
                        .activation_cost_modifiers
                        .iter()
                        .any(|source| source.modifier.target.is_some())
                })
    }

    fn activation_modifier_matches(
        &self,
        source: &CostModifierSource,
        object: ObjectId,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        let subject = match &source.modifier.subject {
            CostSubject::Activated {
                source: predicate,
                ability: kind,
                other,
            } => {
                kind.is_none_or(|kind| ability.is_kind(kind))
                    && !(*other && source.object == object)
                    && (predicate.is_default()
                        || self.object_matches_predicate(
                            object,
                            predicate,
                            Asker::Source(source.object),
                        ))
            }
            CostSubject::ThisActivated { ability: kind } => {
                source.object == object && kind.is_none_or(|kind| ability.is_kind(kind))
            }
            CostSubject::This | CostSubject::Spells { .. } => false,
        };
        subject && self.modifier_condition(&source.modifier, source.controller, source.object)
    }

    /// The printed and battlefield prices are already fixed. Target choices
    /// supply the remaining reductions on that finalized cost.
    pub(crate) fn price_activation_targets(
        &self,
        player: PlayerId,
        object: Option<ObjectId>,
        ability: &ActivatedAbilityDefinition,
        targets: impl Iterator<Item = Target> + Clone,
        cost: ManaCost,
    ) -> ManaCost {
        let Some(object) = object.filter(|_| self.activation_priced_by_targets(player, ability))
        else {
            return cost;
        };
        let own = ability.cost_modifications.iter().filter_map(|modifier| {
            let test = modifier.target.as_ref()?;
            if !self.modifier_condition(modifier, player, object) {
                return None;
            }
            let multiplier = self.target_multiplier(test, object, targets.clone());
            mana_reduction(&modifier.change, |value| {
                self.bound_value(value, player, Some(object), None)
                    .saturating_mul(multiplier)
            })
        });
        let board = ability.equip.then(|| self.layer_board());
        let battlefield = board.iter().flat_map(|board| {
            board.play_rules[player.0]
                .activation_cost_modifiers
                .iter()
                .filter_map(|source| {
                    let test = source.modifier.target.as_ref()?;
                    if !self.activation_modifier_matches(source, object, ability) {
                        return None;
                    }
                    let multiplier = self.target_multiplier(test, source.object, targets.clone());
                    mana_reduction(&source.modifier.change, |value| {
                        self.bound_value(value, source.controller, Some(source.object), None)
                            .saturating_mul(multiplier)
                    })
                })
        });
        own.chain(battlefield).fold(cost, apply_mana_reduction)
    }

    /// When every target-dependent price on this activation is a generic
    /// reduction earned only by targeting its grantor (CR 601.2f), a host
    /// other than those grantors pays the untargeted price. Returns those
    /// grantor permanents, or `None` for any other modifier shape.
    pub(crate) fn activation_self_discount_hosts(
        &self,
        player: PlayerId,
        object: ObjectId,
        ability: &ActivatedAbilityDefinition,
    ) -> Option<Vec<Target>> {
        let generic_self_reduction = |modifier: &CostModification| {
            matches!(modifier.target, Some(CostTarget::This))
                && matches!(
                    modifier.change,
                    CostChange::Reduce {
                        amount: ManaAmount::Generic(_),
                        ..
                    }
                )
        };
        let mut hosts = Vec::new();
        for modifier in &ability.cost_modifications {
            if modifier.target.is_none() || !self.modifier_condition(modifier, player, object) {
                continue;
            }
            if !generic_self_reduction(modifier) {
                return None;
            }
            hosts.extend(self.state.permanent_of(object).map(Target::Permanent));
        }
        if ability.equip {
            for source in &self.layer_board().play_rules[player.0].activation_cost_modifiers {
                if source.modifier.target.is_none()
                    || !self.activation_modifier_matches(source, object, ability)
                {
                    continue;
                }
                if !generic_self_reduction(&source.modifier) {
                    return None;
                }
                hosts.extend(
                    self.state
                        .permanent_of(source.object)
                        .map(Target::Permanent),
                );
            }
        }
        hosts.sort_unstable();
        hosts.dedup();
        Some(hosts)
    }

    pub(super) fn activation_alternative_cost(
        &self,
        player: PlayerId,
        object: Option<ObjectId>,
        ability: &ActivatedAbilityDefinition,
    ) -> Option<ManaCost> {
        let object = object.filter(|_| ability.equip && !ability.waterbend)?;
        self.layer_board().play_rules[player.0]
            .activation_cost_modifiers
            .iter()
            .find_map(|source| {
                let CostChange::Alternative(cost) = &source.modifier.change else {
                    return None;
                };
                self.activation_modifier_matches(source, object, ability)
                    .then(|| cost.clone())
            })
    }

    pub(crate) fn activation_has_free_alternative(
        &self,
        player: PlayerId,
        object: Option<ObjectId>,
        ability: &ActivatedAbilityDefinition,
    ) -> bool {
        self.activation_alternative_cost(player, object, ability)
            .is_some_and(|cost| cost.mana_value == 0 && cost.x == 0)
    }

    /// CR 606.5 combines the printed symbol, additional loyalty costs and
    /// continuous modifiers into one signed cost. This is its offset at any X.
    pub(super) fn loyalty_cost_adjustment(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability: &ActivatedAbilityDefinition,
    ) -> i32 {
        let source_counters = |cost: Option<(CounterKind, u16)>| {
            cost.filter(|(kind, _)| *kind == CounterKind::Loyalty)
                .map_or(0, |(_, count)| i32::from(count))
        };
        let additional =
            source_counters(ability.add_counters()) - source_counters(ability.remove_counters());
        let ActivationSource::Permanent(id) = source else {
            return additional;
        };
        let Some(object) = self.permanent_object(id) else {
            return additional;
        };
        let board = self.layer_board();
        let delta: i32 = board.play_rules[player.0]
            .activation_cost_modifiers
            .iter()
            .filter_map(|source| {
                let CostChange::Loyalty(delta) = source.modifier.change else {
                    return None;
                };
                self.activation_modifier_matches(source, object, ability)
                    .then_some(delta)
            })
            .sum();
        additional + delta
    }
}
