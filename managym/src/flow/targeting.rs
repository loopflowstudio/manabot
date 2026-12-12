//! Target announcement for spells and abilities (CR 601.2c-d, 602.2b, 603.3d).

use std::collections::BTreeMap;

use serde::ser::SerializeMap;

use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind, AgentError},
    flow::{
        decision::EffectFrame,
        game::{
            ActivatedTargeting, ActivationSource, CastChoices, DivisionParent, Game, PendingChoice,
            SpellTargeting,
        },
        payment::{CostComponent, Operation},
        resolution::TargetingSource,
        trigger::PendingTrigger,
    },
    state::{
        ability::{
            EffectValue, ObjectSelector, PaymentCost, TargetClauseRef, TargetRelation,
            TargetsTogether,
        },
        card::EffectiveActivation,
        game_object::{AbilitySource, ObjectId, PlayerId, PublicId, Target},
        payment::{How, PaymentReceipt, Toward},
        stack_object::TargetAnswers,
    },
};

/// The clause being announced and the answers so far, with a clause for each
/// target, including clause 0.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TargetAnnouncement {
    pub clause: usize,
    pub answers: TargetAnswers,
}

impl TargetAnnouncement {
    fn choose(&mut self, target: Target) {
        self.answers.chosen.push(target);
        self.answers.clauses.push(self.clause);
    }

    fn pairs(&self) -> impl Iterator<Item = (usize, Target)> + Clone + '_ {
        self.answers
            .clauses
            .iter()
            .copied()
            .zip(self.answers.chosen.iter().copied())
    }

    fn clause_slots(&self) -> impl Iterator<Item = usize> + Clone + '_ {
        self.answers
            .clauses
            .iter()
            .enumerate()
            .filter_map(|(slot, &clause)| (clause == self.clause).then_some(slot))
    }

    fn clause_targets(&self) -> impl Iterator<Item = Target> + Clone + '_ {
        self.clause_slots().map(|slot| self.answers.chosen[slot])
    }

    pub(crate) fn current_count(&self) -> usize {
        self.clause_slots().count()
    }

    fn compact_clauses(&self) -> &[usize] {
        if self
            .answers
            .clauses
            .last()
            .is_some_and(|&clause| clause != 0)
        {
            &self.answers.clauses
        } else {
            &[]
        }
    }

    /// The record the stack entry keeps: clause indices are dropped when
    /// every target answers clause 0.
    pub(super) fn into_compact_answers(self) -> TargetAnswers {
        let compact = self.compact_clauses().is_empty();
        let mut answers = self.answers;
        if compact {
            answers.clauses = Vec::new();
        }
        answers
    }

    /// A placing trigger's divided clause keeps its pending-choice keys.
    pub(super) fn serialize_trigger<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("requirement", &self.clause)?;
        map.serialize_entry("chosen", &self.answers.chosen)?;
        if !self.answers.divisions.is_empty() {
            map.serialize_entry("divisions", &self.answers.divisions)?;
        }
        map.end()
    }

    // Keep the v16 pending-choice fields and field order at the digest boundary.
    pub(super) fn serialize_spell<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("requirement_index", &self.clause)?;
        map.serialize_entry("chosen", &self.answers.chosen)?;
        map.serialize_entry("chosen_req_indices", &self.answers.clauses)?;
        if !self.answers.divisions.is_empty() {
            map.serialize_entry("target_divisions", &self.answers.divisions)?;
        }
        map.end()
    }

    pub(super) fn serialize_activation<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("chosen", &self.answers.chosen)?;
        let clauses = self.compact_clauses();
        if !clauses.is_empty() {
            map.serialize_entry("target_req_indices", clauses)?;
        }
        if !self.answers.divisions.is_empty() {
            map.serialize_entry("target_divisions", &self.answers.divisions)?;
        }
        if self.clause != 0 {
            map.serialize_entry("requirement", &self.clause)?;
        }
        map.end()
    }
}

#[derive(Clone, Copy)]
enum TargetProducer<'a> {
    Spell {
        object: ObjectId,
        cast: CastChoices,
    },
    Activation {
        source: ActivationSource,
        index: usize,
        ability: &'a EffectiveActivation,
    },
    Trigger,
}

#[derive(Clone, Copy)]
struct TargetContext<'a> {
    controller: PlayerId,
    identity: Option<AbilitySource>,
    x: i32,
    /// "That much" for a triggered ability; zero otherwise.
    triggering_amount: i32,
    spent: &'a PaymentReceipt,
    kicked: bool,
    follows_departure: bool,
    producer: TargetProducer<'a>,
}

impl<'a> TargetContext<'a> {
    fn spell(controller: PlayerId, object: ObjectId, cast: CastChoices) -> Self {
        Self {
            controller,
            identity: Some(AbilitySource::new(object, None)),
            x: i32::from(cast.x),
            triggering_amount: 0,
            spent: PaymentReceipt::none(),
            kicked: cast.kicked,
            follows_departure: false,
            producer: TargetProducer::Spell { object, cast },
        }
    }

    fn trigger(trigger: &'a PendingTrigger) -> Self {
        Self {
            controller: trigger.controller,
            identity: trigger.source_identity,
            x: trigger.x,
            triggering_amount: trigger.triggering_amount,
            spent: &trigger.spent,
            kicked: trigger.kicked,
            follows_departure: trigger.follows_departure,
            producer: TargetProducer::Trigger,
        }
    }

    fn chooser(self, clause: TargetClauseRef) -> PlayerId {
        if clause.opponent_chooses() {
            PlayerId(1 - self.controller.0)
        } else {
            self.controller
        }
    }

    fn minimum(self, clause: TargetClauseRef) -> usize {
        clause.min_for(self.x, self.kicked)
    }

    fn can_decline(self, clause: TargetClauseRef, count: usize, max: usize) -> bool {
        let min = self.minimum(clause);
        count >= min && count < max && max > min
    }
}

pub(super) struct TargetOffer<T> {
    chooser: PlayerId,
    legal_targets: T,
    can_decline: bool,
}

pub(super) enum TargetStep<T = Vec<Target>> {
    Offer(TargetOffer<T>),
    Divide { slots: Vec<usize>, total: i32 },
    Impossible,
    Complete,
}

impl TargetOffer<Vec<Target>> {
    pub(super) fn into_action_space(self) -> ActionSpace {
        target_actions(
            self.chooser,
            self.legal_targets,
            self.can_decline,
            Vec::new(),
        )
    }
}

fn collect_targets(
    targets: &mut dyn Iterator<Item = Target>,
    needed: usize,
) -> Option<Vec<Target>> {
    let targets: Vec<_> = targets.collect();
    (targets.len() >= needed).then_some(targets)
}

fn enough_targets(targets: &mut dyn Iterator<Item = Target>, needed: usize) -> Option<()> {
    targets.nth(needed - 1).map(|_| ())
}

fn target_actions(
    chooser: PlayerId,
    targets: impl IntoIterator<Item = Target>,
    can_decline: bool,
    focus: Vec<PublicId>,
) -> ActionSpace {
    ActionSpace {
        player: Some(chooser),
        kind: ActionSpaceKind::ChooseTarget,
        actions: targets
            .into_iter()
            .map(|target| Action::ChooseTarget {
                player: chooser,
                target,
            })
            .chain(can_decline.then_some(Action::Decline { player: chooser }))
            .collect(),
        focus,
    }
}

impl Game {
    fn activation_target_context<'a>(
        &self,
        controller: PlayerId,
        source: ActivationSource,
        index: usize,
        ability: &'a EffectiveActivation,
        x: i32,
        spent: &'a PaymentReceipt,
    ) -> TargetContext<'a> {
        TargetContext {
            controller,
            identity: self
                .activation_object(source)
                .map(|object| AbilitySource::new(object, Some(object))),
            x,
            triggering_amount: 0,
            spent,
            kicked: false,
            follows_departure: false,
            producer: TargetProducer::Activation {
                source,
                index,
                ability,
            },
        }
    }

    /// Unresolved availability checks have no chosen prefix. For spells they
    /// also precede price checks, and related clauses count their raw candidates
    /// here while predecessor clauses test their forward relation.
    fn clause_candidates<'r, R>(
        &self,
        context: TargetContext,
        requirements: &[TargetClauseRef<'r>],
        targets: &TargetAnnouncement,
        availability: bool,
        read: impl FnOnce(&mut dyn Iterator<Item = Target>) -> R,
    ) -> R {
        let Some(identity) = context.identity else {
            return read(&mut std::iter::empty());
        };
        let clause = requirements[targets.clause];
        let player = context.controller;
        let spell = match context.producer {
            TargetProducer::Spell { object, cast } => Some((object, cast)),
            _ => None,
        };
        let targeting = match spell {
            Some((object, cast)) => {
                TargetingSource::printed(player, cast.spell(&self.state[object]))
            }
            None => self.targeting_source(player, identity.object()),
        };
        let linked_set = match context.producer {
            TargetProducer::Activation { ability, .. } => ability.linked_set,
            _ => None,
        };
        let raw = |requirement: TargetClauseRef<'r>| {
            self.targets_for_characteristics(
                requirement,
                identity,
                linked_set,
                targeting,
                context.x,
                context.spent,
                context.follows_departure,
            )
            .filter(|target| {
                // CR 601.2a/c: the card being cast is already on the stack, so
                // it cannot be chosen from its former graveyard or exile zone.
                spell.is_none_or(|(object, _)| match *target {
                    Target::StackSpell(other) => other != object,
                    Target::GraveyardCard(other) | Target::ExiledCard(other) => {
                        other != object && self.state.card_id(other) != self.state.card_id(object)
                    }
                    _ => true,
                })
            })
        };
        let pricing = match context.producer {
            TargetProducer::Activation {
                source,
                index,
                ability,
            } if self.activation_priced_by_targets(player, ability)
                && !self.activation_has_free_alternative(
                    player,
                    Some(identity.object()),
                    ability,
                ) =>
            {
                let mana = ability
                    .mana_cost
                    .with_x(u8::try_from(context.x).unwrap_or(u8::MAX));
                Some((
                    Operation::activation(source, index, ability, context.x),
                    ability,
                    mana,
                ))
            }
            _ => None,
        };
        // Availability prices each candidate alone. Only a grantor host earns
        // the generic reduction, and a reduction never raises the price, so
        // price the grantors first: if none is funded, no host is. Every other
        // host pays the untargeted price, priced once and only when needed.
        let untargeted_payable = std::cell::OnceCell::new();
        let untargeted_funded = || {
            *untargeted_payable.get_or_init(|| {
                let (operation, ability, mana) =
                    pricing.as_ref().expect("self-discount implies pricing");
                let cost = self.price_activation_targets(
                    player,
                    Some(identity.object()),
                    ability,
                    std::iter::empty(),
                    mana.clone(),
                );
                self.can_pay_announced_activation(player, &cost, operation)
            })
        };
        let self_discount = pricing
            .as_ref()
            .filter(|_| availability && targets.answers.chosen.is_empty())
            .and_then(|(operation, ability, mana)| {
                let grantors =
                    self.activation_self_discount_hosts(player, identity.object(), ability)?;
                let priced = grantors
                    .into_iter()
                    .map(|host| {
                        let cost = self.price_activation_targets(
                            player,
                            Some(identity.object()),
                            ability,
                            std::iter::once(host),
                            mana.clone(),
                        );
                        (
                            host,
                            self.can_pay_announced_activation(player, &cost, operation),
                        )
                    })
                    .collect::<Vec<_>>();
                Some(priced)
            });
        if let Some(grantors) = &self_discount {
            let none_funded = grantors.iter().all(|&(_, funded)| !funded);
            if none_funded && (!grantors.is_empty() || !untargeted_funded()) {
                return read(&mut std::iter::empty());
            }
        }
        let host_funded = |target: Target| {
            let Some(grantors) = &self_discount else {
                return true;
            };
            match grantors.iter().find(|&&(host, _)| host == target) {
                Some(&(_, funded)) => funded,
                None => untargeted_funded(),
            }
        };
        let mut payable = BTreeMap::new();
        let chosen = targets.clause_targets();
        let can_add = self.clause_target_filter(clause, player, context.x, chosen.clone());
        let check_relation = !availability
            || clause.relation().is_none()
            || matches!(context.producer, TargetProducer::Activation { .. });
        let mut eligible = raw(clause).filter(|&target| {
            if !host_funded(target) {
                return false;
            }
            can_add(target)
                && (!check_relation
                    || self.relations_admit(
                        requirements,
                        targets.clause,
                        target,
                        targets.pairs(),
                        raw,
                        |later| context.minimum(later),
                    ))
                && (availability
                    || spell.is_none_or(|(object, cast)| {
                        self.target_leaves_cost_payable(
                            player,
                            object,
                            cast,
                            &targets.answers.chosen,
                            target,
                        )
                    }))
                && pricing.as_ref().is_none_or(|(operation, ability, mana)| {
                    let mut priced = || {
                        let cost = self.price_activation_targets(
                            player,
                            Some(identity.object()),
                            ability,
                            targets.answers.chosen.iter().copied().chain([target]),
                            mana.clone(),
                        );
                        *payable.entry(cost.generic()).or_insert_with(|| {
                            self.can_pay_announced_activation(player, &cost, operation)
                        })
                    };
                    if self_discount.is_none() {
                        return priced();
                    }
                    debug_assert!(priced(), "self-discount price for {target:?}");
                    true
                })
        });
        let look_for_partner = clause.needs_partner();
        if !look_for_partner || targets.current_count() + 1 >= context.minimum(clause) {
            return read(&mut eligible);
        }
        let eligible: Vec<_> = eligible.collect();
        read(&mut eligible.iter().copied().filter(|&target| {
            let can_add_partner = self.clause_target_filter(
                clause,
                player,
                context.x,
                chosen.clone().chain([target]),
            );
            eligible.iter().copied().any(can_add_partner)
        }))
    }

    fn clause_available(
        &self,
        context: TargetContext,
        requirements: &[TargetClauseRef<'_>],
        index: usize,
    ) -> bool {
        let clause = requirements[index];
        let min = context.minimum(clause);
        min == 0
            || (self.target_limit(context, clause).0 >= min
                && self.clause_candidates(
                    context,
                    requirements,
                    &TargetAnnouncement {
                        clause: index,
                        ..TargetAnnouncement::default()
                    },
                    true,
                    |targets| targets.nth(min - 1).is_some(),
                ))
    }

    pub(super) fn spell_targets_available(
        &self,
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        requirements: &[TargetClauseRef<'_>],
    ) -> bool {
        let context = TargetContext::spell(player, object, cast);
        (0..requirements.len()).all(|index| self.clause_available(context, requirements, index))
    }

    pub(crate) fn activation_targets_available(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: i32,
    ) -> bool {
        if Self::unattach_division(ability) {
            return !self
                .activation_unattach_options(player, source, ability_index, ability, x)
                .is_empty();
        }
        self.activation_targets_available_paid(
            player,
            source,
            ability_index,
            ability,
            x,
            PaymentReceipt::none(),
        )
    }

    fn activation_targets_available_paid(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: i32,
        spent: &PaymentReceipt,
    ) -> bool {
        let context =
            self.activation_target_context(player, source, ability_index, ability, x, spent);
        let requirements = ability.target_clauses();
        (0..requirements.len()).all(|index| self.clause_available(context, &requirements, index))
    }

    /// Whether a target division reads the Equipment unattached as the cost
    /// ("divided as you choose, where X is its mana value"), so that Equipment
    /// is announced before targets (CR 602.2b, 601.2d).
    pub(super) fn unattach_division(ability: &EffectiveActivation) -> bool {
        ability.target_clauses().iter().any(|clause| {
            clause.division().is_some_and(|value| {
                matches!(
                    value,
                    EffectValue::Property { of, .. }
                        if matches!(**of, ObjectSelector::Paid(How::Unattached))
                )
            })
        })
    }

    /// Equipment the activation could unattach (CR 701.3d) that leaves its
    /// targets and division available.
    pub(crate) fn activation_unattach_options(
        &self,
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        ability: &EffectiveActivation,
        x: i32,
    ) -> Vec<ObjectId> {
        let Some(predicate) = ability.costs.iter().find_map(|cost| match cost {
            PaymentCost::Unattach(predicate) => Some(predicate.clone()),
            _ => None,
        }) else {
            return Vec::new();
        };
        let frame = EffectFrame::at_announcement(player, None, x, false);
        self.cost_objects(
            player,
            self.activation_object(source),
            &frame,
            &CostComponent::Unattach(predicate),
            PaymentReceipt::none(),
        )
        .into_iter()
        .filter(|&object| {
            let mut spent = PaymentReceipt::default();
            spent.contribute(object, How::Unattached, Toward::Printed);
            self.activation_targets_available_paid(
                player,
                source,
                ability_index,
                ability,
                x,
                &spent,
            )
        })
        .collect()
    }

    pub(super) fn trigger_mode_targets_available(
        &self,
        trigger: &PendingTrigger,
        requirements: &[TargetClauseRef<'_>],
    ) -> bool {
        let context = TargetContext::trigger(trigger);
        (0..requirements.len()).all(|index| self.clause_available(context, requirements, index))
    }

    /// Each divided target must receive at least one share (CR 601.2d).
    fn target_limit(
        &self,
        context: TargetContext,
        clause: TargetClauseRef,
    ) -> (usize, Option<i32>) {
        let mut max = clause.max_for(context.x, context.kicked);
        let announcement = || {
            let mut frame = EffectFrame::at_announcement(
                context.controller,
                context
                    .identity
                    .map(|source| AbilitySource::exact(source.object())),
                context.x,
                context.follows_departure,
            );
            frame.triggering_amount = context.triggering_amount;
            frame.spent = context.spent.clone();
            frame
        };
        if let Some(value) = clause.max_value() {
            max = max.min(self.effect_value(value, &announcement()).max(0) as usize);
        }
        let division = clause
            .division()
            .map(|amount| self.effect_value(amount, &announcement()).max(0));
        (
            division.map_or(max, |total| max.min(total as usize)),
            division,
        )
    }

    fn advance_target_announcement<T>(
        &self,
        context: TargetContext,
        requirements: &[TargetClauseRef<'_>],
        targets: &mut TargetAnnouncement,
        mut declined: bool,
        mut read: impl FnMut(&mut dyn Iterator<Item = Target>, usize) -> Option<T>,
    ) -> TargetStep<T> {
        while let Some(&clause) = requirements.get(targets.clause) {
            let count = targets.current_count();
            let min = context.minimum(clause);
            let (max, division) = self.target_limit(context, clause);
            if count == 0 && max < min {
                return TargetStep::Impossible;
            }
            if !declined && count < max {
                let needed = min.saturating_sub(count).max(1);
                let legal =
                    self.clause_candidates(context, requirements, targets, false, |targets| {
                        read(targets, needed)
                    });
                if let Some(legal_targets) = legal {
                    return TargetStep::Offer(TargetOffer {
                        chooser: context.chooser(clause),
                        legal_targets,
                        can_decline: context.can_decline(clause, count, max),
                    });
                }
                if count == 0 && min > 0 {
                    return TargetStep::Impossible;
                }
            }
            debug_assert!(count >= min, "offered target cannot complete its clause");
            if let Some(total) = division.filter(|_| count > 0) {
                return TargetStep::Divide {
                    slots: targets.clause_slots().collect(),
                    total,
                };
            }
            targets.clause += 1;
            declined = false;
        }
        TargetStep::Complete
    }

    /// Apply a target or decline to the active clause before advancing it.
    fn select_clause_target<T>(
        &self,
        context: TargetContext,
        requirements: &[TargetClauseRef<'_>],
        targets: &mut TargetAnnouncement,
        actor: PlayerId,
        target: Option<Target>,
        cached: Option<&[Target]>,
        read: impl FnMut(&mut dyn Iterator<Item = Target>, usize) -> Option<T>,
    ) -> Result<TargetStep<T>, AgentError> {
        let clause = *requirements
            .get(targets.clause)
            .ok_or_else(|| AgentError("no target clause is pending".into()))?;
        if actor != context.chooser(clause) {
            return Err(AgentError("wrong player for target choice".into()));
        }
        let count = targets.current_count();
        let (max, _) = self.target_limit(context, clause);
        if let Some(target) = target {
            if count >= max
                || !cached.map_or_else(
                    || {
                        self.clause_candidates(
                            context,
                            requirements,
                            targets,
                            false,
                            |mut targets| {
                                Iterator::any(&mut targets, |candidate| candidate == target)
                            },
                        )
                    },
                    |legal| legal.contains(&target),
                )
            {
                return Err(AgentError("illegal target choice".into()));
            }
            targets.choose(target);
        } else if !context.can_decline(clause, count, max) {
            return Err(AgentError("cannot decline target choice".into()));
        }
        Ok(
            self.advance_target_announcement(
                context,
                requirements,
                targets,
                target.is_none(),
                read,
            ),
        )
    }

    pub(super) fn spell_target_action_space(
        &self,
        targeting: &SpellTargeting,
        legal: &[Target],
    ) -> Option<ActionSpace> {
        let context = TargetContext::spell(targeting.player, targeting.object, targeting.cast);
        let spell = targeting.cast.spell(&self.state[targeting.object]);
        let requirements = spell.target_clauses_for_modes(&targeting.chosen_modes);
        let clause = *requirements.get(targeting.targets.clause)?;
        // A populated cache already proves that the clause has room for a target.
        let can_decline = targeting.targets.current_count() >= context.minimum(clause);
        Some(target_actions(
            context.chooser(clause),
            legal.iter().copied(),
            can_decline,
            vec![self.state[targeting.object].id],
        ))
    }

    pub(super) fn activation_target_action_space(
        &self,
        targeting: &ActivatedTargeting,
    ) -> Option<ActionSpace> {
        let context = self.activation_target_context(
            targeting.player,
            targeting.source,
            targeting.ability_index,
            &targeting.ability,
            targeting.x,
            &targeting.spent,
        );
        let targets = &targeting.targets;
        let requirements = targeting.ability.target_clauses();
        let clause = *requirements.get(targets.clause)?;
        let can_decline = targets.current_count() >= context.minimum(clause);
        Some(
            self.clause_candidates(context, &requirements, targets, false, |legal| {
                target_actions(context.chooser(clause), legal, can_decline, Vec::new())
            }),
        )
    }

    pub(super) fn advance_target_selection(
        &mut self,
        mut targeting: SpellTargeting,
    ) -> Result<(), AgentError> {
        let context = TargetContext::spell(targeting.player, targeting.object, targeting.cast);
        let step = {
            let spell = targeting.cast.spell(&self.state[targeting.object]);
            let requirements = spell.target_clauses_for_modes(&targeting.chosen_modes);
            self.advance_target_announcement(
                context,
                &requirements,
                &mut targeting.targets,
                false,
                collect_targets,
            )
        };
        self.resume_spell_targets(targeting, step)
    }

    fn resume_spell_targets(
        &mut self,
        targeting: SpellTargeting,
        step: TargetStep,
    ) -> Result<(), AgentError> {
        match step {
            TargetStep::Offer(offer) => {
                self.pending_choice = Some(PendingChoice::ChooseTargets {
                    targeting,
                    legal_targets: offer.legal_targets,
                });
                Ok(())
            }
            TargetStep::Divide { slots, total } => {
                self.begin_division(slots, total, DivisionParent::Spell(targeting))
            }
            TargetStep::Impossible => Err(AgentError("no legal targets".into())),
            TargetStep::Complete => self.finish_casting(targeting),
        }
    }

    pub(super) fn advance_activation_targets(
        &mut self,
        mut targeting: ActivatedTargeting,
    ) -> Result<(), AgentError> {
        let context = self.activation_target_context(
            targeting.player,
            targeting.source,
            targeting.ability_index,
            &targeting.ability,
            targeting.x,
            &targeting.spent,
        );
        let step = self.advance_target_announcement(
            context,
            &targeting.ability.target_clauses(),
            &mut targeting.targets,
            false,
            enough_targets,
        );
        self.resume_activation_targets(targeting, step)
    }

    fn resume_activation_targets(
        &mut self,
        targeting: ActivatedTargeting,
        step: TargetStep<()>,
    ) -> Result<(), AgentError> {
        match step {
            TargetStep::Offer(_) => {
                self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
                Ok(())
            }
            TargetStep::Divide { slots, total } => {
                self.begin_division(slots, total, DivisionParent::Activation(targeting))
            }
            TargetStep::Impossible => Err(AgentError("no legal ability targets".into())),
            TargetStep::Complete => self.pay_activation(targeting),
        }
    }

    pub(super) fn announcement_target_action(
        &mut self,
        actor: PlayerId,
        target: Option<Target>,
    ) -> Result<(), AgentError> {
        match self.pending_choice.take() {
            Some(PendingChoice::ChooseTargets {
                mut targeting,
                legal_targets,
            }) => {
                let step = {
                    let context =
                        TargetContext::spell(targeting.player, targeting.object, targeting.cast);
                    let spell = targeting.cast.spell(&self.state[targeting.object]);
                    let requirements = spell.target_clauses_for_modes(&targeting.chosen_modes);
                    self.select_clause_target(
                        context,
                        &requirements,
                        &mut targeting.targets,
                        actor,
                        target,
                        Some(&legal_targets),
                        collect_targets,
                    )
                };
                match step {
                    Ok(step) => self.resume_spell_targets(targeting, step),
                    Err(err) => {
                        self.pending_choice = Some(PendingChoice::ChooseTargets {
                            targeting,
                            legal_targets,
                        });
                        Err(err)
                    }
                }
            }
            Some(PendingChoice::ActivatedTarget(mut targeting)) => {
                let context = self.activation_target_context(
                    targeting.player,
                    targeting.source,
                    targeting.ability_index,
                    &targeting.ability,
                    targeting.x,
                    &targeting.spent,
                );
                let step = self.select_clause_target(
                    context,
                    &targeting.ability.target_clauses(),
                    &mut targeting.targets,
                    actor,
                    target,
                    None,
                    enough_targets,
                );
                match step {
                    Ok(step) => self.resume_activation_targets(targeting, step),
                    Err(err) => {
                        self.pending_choice = Some(PendingChoice::ActivatedTarget(targeting));
                        Err(err)
                    }
                }
            }
            pending => {
                self.pending_choice = pending;
                Err(AgentError("no target announcement is pending".into()))
            }
        }
    }

    pub(super) fn advance_trigger_targets(&self, trigger: &mut PendingTrigger) -> TargetStep {
        let mut targets = std::mem::take(&mut trigger.targets);
        let step = self
            .pending_trigger_rule(trigger)
            .map_or(TargetStep::Impossible, |rule| {
                let requirements = rule.target_clauses(trigger.final_modes());
                self.advance_target_announcement(
                    TargetContext::trigger(trigger),
                    &requirements,
                    &mut targets,
                    false,
                    collect_targets,
                )
            });
        trigger.targets = targets;
        step
    }

    pub(crate) fn trigger_target_action(
        &mut self,
        actor: PlayerId,
        target: Option<Target>,
    ) -> Result<(), AgentError> {
        if self.pending_choice.is_some()
            || self
                .placing_trigger()
                .is_some_and(|trigger| self.pending_mode_rule(trigger).is_some())
        {
            return Err(AgentError("no trigger target choice is pending".into()));
        }
        let mut trigger = self
            .state
            .trigger_placement_mut()
            .as_mut()
            .and_then(|placement| placement.placing.take())
            .ok_or_else(|| AgentError("no trigger target choice is pending".into()))?;
        let mut targets = std::mem::take(&mut trigger.targets);
        let step = self
            .pending_trigger_rule(&trigger)
            .ok_or_else(|| AgentError("missing triggered ability".into()))
            .and_then(|rule| {
                let requirements = rule.target_clauses(trigger.final_modes());
                self.select_clause_target(
                    TargetContext::trigger(&trigger),
                    &requirements,
                    &mut targets,
                    actor,
                    target,
                    None,
                    enough_targets,
                )
            });
        trigger.targets = targets;
        match step {
            Ok(TargetStep::Divide { slots, total }) => {
                self.begin_trigger_division(trigger, slots, total);
                Ok(())
            }
            Ok(TargetStep::Impossible) => Ok(()),
            step => {
                self.state.trigger_placement_mut().as_mut().unwrap().placing = Some(trigger);
                step.map(|_| ())
            }
        }
    }

    pub(super) fn begin_trigger_division(
        &mut self,
        trigger: PendingTrigger,
        slots: Vec<usize>,
        total: i32,
    ) {
        let parent = DivisionParent::Trigger {
            player: trigger.controller,
            targets: trigger.targets.clone(),
        };
        self.state.trigger_placement_mut().as_mut().unwrap().placing = Some(trigger);
        self.begin_division(slots, total, parent)
            .expect("trigger division resumes placement");
    }

    fn finish_division_parent(&mut self, parent: DivisionParent) -> Result<(), AgentError> {
        match parent {
            DivisionParent::Spell(mut targeting) => {
                targeting.targets.clause += 1;
                self.advance_target_selection(targeting)
            }
            DivisionParent::Activation(mut targeting) => {
                targeting.targets.clause += 1;
                self.advance_activation_targets(targeting)
            }
            DivisionParent::Trigger { targets, .. } => {
                let trigger = self
                    .placing_trigger_mut()
                    .expect("dividing a placing trigger");
                trigger.targets.answers.divisions = targets.answers.divisions;
                trigger.targets.clause += 1;
                Ok(())
            }
        }
    }

    /// Distinctness, the announced X budget and "that share a creature
    /// type" apply within one clause while choosing targets, including when
    /// replacing one chosen slot.
    pub(super) fn clause_target_filter<'a>(
        &'a self,
        requirement: impl Into<TargetClauseRef<'a>>,
        controller: PlayerId,
        x: i32,
        chosen: impl Iterator<Item = Target> + Clone + 'a,
    ) -> impl Fn(Target) -> bool + 'a {
        let requirement = requirement.into();
        let chosen_names = if requirement.together() == Some(TargetsTogether::DistinctNames) {
            self.distinct_target_names(chosen.clone())
        } else {
            None
        };
        move |target| {
            !chosen.clone().any(|previous| previous == target)
                && requirement.total_mana_value_at_most().is_none_or(|limit| {
                    let frame = EffectFrame::at_announcement(controller, None, x, false);
                    let total: u32 = chosen
                        .clone()
                        .chain([target])
                        .map(|target| self.target_mana_value(target))
                        .sum();
                    i64::from(total) <= i64::from(self.effect_value(limit, &frame))
                })
                && match requirement.together() {
                    Some(TargetsTogether::DistinctNames) => {
                        chosen_names.as_ref().is_some_and(|names| {
                            names.is_empty()
                                || self
                                    .last_known_name(target)
                                    .is_none_or(|name| !names.contains(&name))
                        })
                    }
                    Some(together) => {
                        self.targets_hold_together(together, chosen.clone().chain([target]))
                    }
                    None => true,
                }
        }
    }

    /// Whether `target`, in clause `clause`, keeps the clause's relation to
    /// the targets `others` holds as `(clause, target)` pairs. Controllers
    /// are last known (CR 608.2h) so a departed target still compares.
    pub(crate) fn relation_admits<'a>(
        &self,
        requirement: impl Into<TargetClauseRef<'a>>,
        clause: usize,
        target: Target,
        others: impl IntoIterator<Item = (usize, Target)>,
    ) -> bool {
        let Some(relation) = requirement.into().relation() else {
            return true;
        };
        let mut others = others.into_iter();
        match relation {
            TargetRelation::DistinctFromEarlier => {
                others.all(|(other, chosen)| other >= clause || chosen != target)
            }
            TargetRelation::OtherThanHost => true,
            TargetRelation::AttachedToEarlier(host) => others
                .filter(|(other, _)| *other == host)
                .any(|(_, chosen)| self.target_attached_to(target, chosen)),
            TargetRelation::OwnedByEarlier(host) => self
                .target_object(target)
                .and_then(|object| self.state.object(object).ok())
                .is_some_and(|object| {
                    others.any(|(other, chosen)| {
                        other == host && chosen == Target::Player(object.owner)
                    })
                }),
            TargetRelation::SameControllerAs(other_clause) => {
                let mine = self.target_last_known_controller(target);
                mine.is_some()
                    && others
                        .filter(|(other, _)| *other == other_clause)
                        .any(|(_, chosen)| match chosen {
                            Target::Player(player) => Some(player) == mine,
                            _ => self.target_last_known_controller(chosen) == mine,
                        })
            }
            TargetRelation::DifferentControllerFrom(other_clause) => {
                let mine = self.target_last_known_controller(target);
                mine.is_some()
                    && others
                        .filter(|(other, _)| *other == other_clause)
                        .all(|(_, chosen)| self.target_last_known_controller(chosen) != mine)
            }
        }
    }

    /// Adding `target` to clause `clause` while choosing: it relates to the
    /// earlier `chosen` targets, and every later required clause whose
    /// relation reads this one keeps a candidate (`candidates`) relating to
    /// the choice. Lookahead is one clause deep, as relations name one
    /// earlier clause.
    fn relations_admit<'a, I: Iterator<Item = Target>>(
        &self,
        requirements: &[TargetClauseRef<'a>],
        clause: usize,
        target: Target,
        chosen: impl Iterator<Item = (usize, Target)> + Clone,
        candidates: impl Fn(TargetClauseRef<'a>) -> I,
        minimum: impl Fn(TargetClauseRef) -> usize,
    ) -> bool {
        let Some(&requirement) = requirements.get(clause) else {
            return true;
        };
        if !self.relation_admits(requirement, clause, target, chosen.clone()) {
            return false;
        }
        let with = chosen.chain([(clause, target)]);
        requirements
            .iter()
            .enumerate()
            .skip(clause + 1)
            .filter(|(_, later)| {
                minimum(**later) > 0
                    && match later.relation() {
                        Some(TargetRelation::DistinctFromEarlier) => true,
                        Some(
                            TargetRelation::AttachedToEarlier(host)
                            | TargetRelation::DifferentControllerFrom(host)
                            | TargetRelation::SameControllerAs(host)
                            | TargetRelation::OwnedByEarlier(host),
                        ) => host == clause,
                        Some(TargetRelation::OtherThanHost) | None => false,
                    }
            })
            .all(|(index, later)| {
                candidates(*later)
                    .any(|candidate| self.relation_admits(*later, index, candidate, with.clone()))
            })
    }

    /// Whether permanent target `attachment` is attached to permanent
    /// target `host` now.
    fn target_attached_to(&self, attachment: Target, host: Target) -> bool {
        let (Target::Permanent(attachment), Target::Permanent(host)) = (attachment, host) else {
            return false;
        };
        let Some(host) = self.permanent_object(host) else {
            return false;
        };
        self.state.permanents[attachment]
            .as_ref()
            .is_some_and(|permanent| permanent.attached_object() == Some(host))
    }

    /// A permanent target's controller, or its last known controller.
    fn target_last_known_controller(&self, target: Target) -> Option<PlayerId> {
        match target {
            Target::Permanent(id) => self.last_known_controller(id),
            _ => None,
        }
    }

    pub(crate) fn target_mana_value(&self, target: Target) -> u32 {
        match target {
            Target::GraveyardCard(object) | Target::ExiledCard(object) => {
                u32::from(self.object_mana_value(object))
            }
            Target::Permanent(id) => self.state.permanents[id]
                .as_ref()
                .map_or(0, |p| u32::from(self.object_mana_value(p.object))),
            Target::StackSpell(object_id) => u32::from(self.object_mana_value(object_id)),
            _ => 0,
        }
    }

    /// Begin sequential amount assignment for the clause's chosen `slots`
    /// summing to `total`, auto-assigning when no real choice exists (1 target
    /// or every target forced to 1).
    fn begin_division(
        &mut self,
        slots: Vec<usize>,
        total: i32,
        mut parent: DivisionParent,
    ) -> Result<(), AgentError> {
        let chosen_len = parent.chosen().len();
        let divisions = parent.divisions_mut();
        if divisions.len() < chosen_len {
            divisions.resize(chosen_len, 0);
        }
        self.advance_division(slots, 0, total, parent)
    }

    /// Auto-assign remaining slots when no choice remains, otherwise suspend on
    /// `PendingChoice::DivideAmount`.
    fn advance_division(
        &mut self,
        slots: Vec<usize>,
        next: usize,
        remaining: i32,
        mut parent: DivisionParent,
    ) -> Result<(), AgentError> {
        let rem_targets = (slots.len() - next) as i32;
        if rem_targets == 1 {
            parent.divisions_mut()[slots[next]] = remaining;
            return self.finish_division_parent(parent);
        }
        if remaining <= rem_targets {
            let divisions = parent.divisions_mut();
            for &slot in &slots[next..] {
                divisions[slot] = 1;
            }
            return self.finish_division_parent(parent);
        }
        self.pending_choice = Some(PendingChoice::DivideAmount {
            player: parent.player(),
            slots,
            next,
            remaining,
            parent: Box::new(parent),
        });
        Ok(())
    }

    /// Assign `mode` as the divided amount for the current target slot.
    pub(crate) fn choose_division_amount(
        &mut self,
        actor: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        if !matches!(
            self.pending_choice,
            Some(PendingChoice::DivideAmount { .. })
        ) {
            return Err(AgentError("no division choice is pending".into()));
        }
        let Some(PendingChoice::DivideAmount {
            player,
            slots,
            next,
            remaining,
            mut parent,
        }) = self.pending_choice.take()
        else {
            unreachable!("validated division choice");
        };
        let rem_targets = (slots.len() - next) as i32;
        let max_amt = remaining - (rem_targets - 1);
        let amount = i32::try_from(mode).unwrap_or(0);
        if actor != player || amount < 1 || amount > max_amt {
            self.pending_choice = Some(PendingChoice::DivideAmount {
                player,
                slots,
                next,
                remaining,
                parent,
            });
            return Err(AgentError("illegal division amount".into()));
        }
        parent.divisions_mut()[slots[next]] = amount;
        self.advance_division(slots, next + 1, remaining - amount, *parent)
    }
}
