// triggers.rs
// Triggered ability processing: event handling, trigger matching, and target selection.

use std::{collections::BTreeSet, sync::Arc};

use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind, AgentError},
    cards::content_pack::default_content_pack,
    flow::{
        event::{CombatPlayerHit, DamageTarget, EventKind, GameEvent},
        functioning_abilities::functions_from_graveyard,
        game::Game,
        statics::Asker,
        trigger::{
            DelayedTrigger, DelayedTriggerEvent, PendingTrigger, TriggerId, TriggerPlacement,
        },
        turn::{Bending, StepKind},
    },
    state::{
        ability::{
            Ability, Actor, AttackedKind, ContextRead, DamageRecipientFilter, DelayedFrequency,
            Effect, EffectiveTrigger, KeywordAction, Per, SpellTargetFilter, TargetRelation,
            TargetRequirement, TargetSpec, TriggerCondition, TriggerRule, TriggerSubject, TurnStep,
        },
        binding::ObjectBinding,
        card::{CardDefId, PrintedCharacteristics},
        effect::{EffectDuration, Modification},
        game_object::{
            AbilitySource, ObjectId, ObjectKind, ObjectLki, PermanentId, PlayerId, Target,
        },
        permanent::CounterKind,
        stack_object::{StackObject, TriggeredAbilityOnStack},
        zone::ZoneType,
    },
};

/// One occurrence of a matched triggered ability, before it waits to be
/// placed: a printed ability by index, or a granted one's effects.
#[derive(Clone)]
struct FiredTrigger<'a> {
    context: Option<Target>,
    remembered: Vec<ObjectBinding>,
    player: Option<PlayerId>,
    amount: i32,
    once: bool,
    source: &'a TriggerSourceSnapshot,
    ability: TriggerAbility<'a>,
}

/// One occurrence of a matched delayed trigger, before it is enqueued.
struct FiredDelayedTrigger {
    trigger: DelayedTrigger,
    context: Option<Target>,
    remembered: Vec<ObjectBinding>,
    player: Option<PlayerId>,
    amount: i32,
}

impl FiredDelayedTrigger {
    fn simple(trigger: DelayedTrigger, context: Option<Target>, player: Option<PlayerId>) -> Self {
        Self {
            trigger,
            context,
            remembered: Vec::new(),
            player,
            amount: 0,
        }
    }
}

#[derive(Clone, Copy)]
enum TriggerAbility<'a> {
    Printed(usize),
    Granted(&'a EffectiveTrigger),
}

/// The event member bound by a per-object ability, or the matching batch
/// attackers for a batch attack trigger.
#[derive(Clone)]
enum TriggerMember {
    Event,
    Combatant(PermanentId),
    AttackBatch(Vec<PermanentId>),
    CombatHit(CombatPlayerHit),
    CombatTotal(ObjectId, u32),
}

/// An event-time source. Only battlefield sources carry last-known facts for
/// simultaneous departures (CR 603.6c, 704.3).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct TriggerSourceSnapshot {
    #[serde(rename = "card")]
    pub(crate) object: ObjectId,
    controller: PlayerId,
    #[serde(skip)]
    definition: CardDefId,
    pub(crate) lki: Option<ObjectLki>,
}

impl From<ObjectLki> for TriggerSourceSnapshot {
    fn from(lki: ObjectLki) -> Self {
        Self {
            object: lki.object,
            controller: lki.controller,
            definition: lki.definition_id,
            lki: Some(lki),
        }
    }
}

/// A set of `EventKind`s, one bit per variant, and a bit of its own for
/// state triggers (CR 603.8), which are asked of their source, never an
/// event.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct EventKinds(u64);

impl EventKinds {
    const NONE: Self = Self(0);
    const STATE_TRIGGER: Self = Self(1 << 63);

    fn of(kind: EventKind) -> Self {
        Self(1 << kind as u64)
    }

    fn contains(self, kind: EventKind) -> bool {
        self.intersects(Self::of(kind))
    }

    fn intersects(self, other: Self) -> bool {
        self.0 & other.0 != 0
    }
}

impl std::ops::BitOr for EventKinds {
    type Output = Self;

    fn bitor(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// The kinds of event a trigger condition can fire on. Wrappers defer to
/// the condition they wrap. Debug builds assert, each time a condition
/// fires, that its event's kind is listed here, so the index below never
/// leaves out a source that would have fired.
fn condition_event_kinds(condition: &TriggerCondition) -> EventKinds {
    match condition.leaf() {
        TriggerCondition::Sacrificed { .. } => EventKinds::of(EventKind::PermanentSacrificed),
        // `check_state_triggers` asks these, never an event.
        TriggerCondition::NoCounters { .. } | TriggerCondition::State(_) => {
            EventKinds::STATE_TRIGGER
        }
        TriggerCondition::Casts { .. }
        | TriggerCondition::Expend(_)
        | TriggerCondition::YouCastThis
        | TriggerCondition::SpellTargetsOnlyThis { .. } => EventKinds::of(EventKind::SpellCast),
        TriggerCondition::EntersTheBattlefield { .. }
        | TriggerCondition::Dies { .. }
        | TriggerCondition::LeavesTheBattlefield { .. } => EventKinds::of(EventKind::CardMoved),
        TriggerCondition::YouCycleThis => EventKinds::of(EventKind::CardCycled),
        TriggerCondition::Attacks { .. } => EventKinds::of(EventKind::AttackersDeclared),
        TriggerCondition::Blocks { .. } | TriggerCondition::BecomesBlocked { .. } => {
            EventKinds::of(EventKind::BlocksAssigned)
        }
        TriggerCondition::Performs { any_of, .. } => {
            any_of.iter().fold(EventKinds::NONE, |kinds, action| {
                kinds | EventKinds::of(keyword_action_event(*action))
            })
        }
        TriggerCondition::PutIntoGraveyard { .. } => EventKinds::of(EventKind::CardMoved),
        TriggerCondition::CardsLeaveYourGraveyard => EventKinds::of(EventKind::CardsLeftGraveyard),
        TriggerCondition::SourceDealsDamage | TriggerCondition::SourceDealsCombatDamage => {
            EventKinds::of(EventKind::SourceDealtDamage)
        }
        TriggerCondition::DealsCombatDamage { to: Some(_), .. } => {
            EventKinds::of(EventKind::CombatDamageToPlayers)
        }
        TriggerCondition::DealsDamage { .. } => EventKinds::of(EventKind::DamageDealt),
        TriggerCondition::DealsCombatDamage { to: None, .. } => {
            EventKinds::of(EventKind::CombatDamageTotals)
        }
        TriggerCondition::BecomesTapped { .. } | TriggerCondition::TappedForMana { .. } => {
            EventKinds::of(EventKind::PermanentTapped)
        }
        TriggerCondition::BecomesUntapped { .. } => EventKinds::of(EventKind::PermanentUntapped),
        TriggerCondition::BecomesTargeted { .. } => EventKinds::of(EventKind::PermanentTargeted),
        TriggerCondition::BeginningOf { .. } => EventKinds::of(EventKind::StepStarted),
        TriggerCondition::YourAttackingCreatureTriggers => {
            EventKinds::of(EventKind::AbilityTriggered)
        }
        TriggerCondition::GainsLife { .. } | TriggerCondition::LosesLife { .. } => {
            EventKinds::of(EventKind::LifeChanged)
        }
        TriggerCondition::Draws { .. } => EventKinds::of(EventKind::CardDrawn),
        TriggerCondition::ActivatesLoyaltyAbility { .. } => {
            EventKinds::of(EventKind::LoyaltyAbilityActivated)
        }
        TriggerCondition::NthCounter { .. }
        | TriggerCondition::PutsCounters { .. }
        | TriggerCondition::PutsCountersOn { .. }
        | TriggerCondition::Chapter { .. } => EventKinds::of(EventKind::CountersPut),
        wrapper => unreachable!("TriggerCondition::leaf left wrapper {wrapper:?}"),
    }
}

/// The amount a fired trigger binds from its event (`EffectValue::TriggeringAmount`):
/// the damage of its own combat hit, combat total, or damage event, or the life
/// a player actually lost.
fn event_amount(event: &GameEvent, member: &TriggerMember) -> i32 {
    match (event, member) {
        (_, TriggerMember::CombatHit(hit)) => hit.amount,
        (_, TriggerMember::CombatTotal(_, total)) => *total as i32,
        (GameEvent::LifeChanged { old, new, .. }, _) if new < old => old - new,
        (GameEvent::DamageDealt { amount, .. }, _) => *amount as i32,
        (GameEvent::SourceDealtDamage { amount, .. }, _) => *amount,
        _ => 0,
    }
}

/// The event that reports a keyword action.
fn keyword_action_event(action: KeywordAction) -> EventKind {
    match action {
        KeywordAction::Search => EventKind::LibrarySearched,
        KeywordAction::Scry => EventKind::Scried,
        KeywordAction::Surveil => EventKind::Surveilled,
        KeywordAction::Waterbend
        | KeywordAction::Earthbend
        | KeywordAction::Firebend
        | KeywordAction::Airbend => EventKind::Bent,
        KeywordAction::Discard => EventKind::CardMoved,
    }
}

/// The player and keyword action an event reports, if it reports one.
fn performed_action(event: &GameEvent) -> Option<(PlayerId, KeywordAction)> {
    match event {
        GameEvent::LibrarySearched { player } => Some((*player, KeywordAction::Search)),
        GameEvent::Scried { player } => Some((*player, KeywordAction::Scry)),
        GameEvent::Surveilled { player } => Some((*player, KeywordAction::Surveil)),
        GameEvent::Bent { player, kind } => Some((
            *player,
            match kind {
                Bending::Water => KeywordAction::Waterbend,
                Bending::Earth => KeywordAction::Earthbend,
                Bending::Fire => KeywordAction::Firebend,
                Bending::Air => KeywordAction::Airbend,
            },
        )),
        GameEvent::CardMoved {
            discarded: true,
            controller,
            ..
        } => Some((*controller, KeywordAction::Discard)),
        _ => None,
    }
}

/// The trigger step a started step is, if abilities can watch its beginning.
fn turn_step(step: StepKind) -> Option<TurnStep> {
    match step {
        StepKind::Upkeep => Some(TurnStep::Upkeep),
        StepKind::Draw => Some(TurnStep::Draw),
        StepKind::Main => Some(TurnStep::FirstMain),
        StepKind::BeginningOfCombat => Some(TurnStep::Combat),
        StepKind::End => Some(TurnStep::End),
        StepKind::EndOfCombat => Some(TurnStep::EndOfCombat),
        _ => None,
    }
}

/// Whether a trigger's leaf is a state (CR 603.8) rather than an event.
fn is_state_leaf(leaf: &TriggerCondition) -> bool {
    matches!(
        leaf,
        TriggerCondition::NoCounters { .. } | TriggerCondition::State(_)
    )
}

/// An exact source and the event kinds its active abilities can see.
#[derive(Debug, PartialEq, Eq)]
struct TriggerSourceEntry {
    object: ObjectId,
    kinds: EventKinds,
    /// Who controls a source with no permanent record: a command-zone object,
    /// or a graveyard card's owner (CR 113.6k).
    zone_controller: Option<PlayerId>,
}

/// Battlefield and command-zone sources in exact object order, plus graveyard
/// cards with a state trigger that functions there (indexed for state checks
/// only; their event triggers are matched by `graveyard_triggers`). Layered grants
/// and losses determine each permanent’s active abilities at this revision.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TriggerIndex {
    sources: Vec<TriggerSourceEntry>,
    /// Whether any source has a functioning state trigger (CR 603.8), so the
    /// checks between instructions cost nothing on boards without one.
    has_state_triggers: bool,
}

impl Game {
    /// A waiting trigger keeps the definition of the appearance that fired it.
    pub(crate) fn pending_trigger_definition(&self, trigger: &PendingTrigger) -> CardDefId {
        trigger.source_lki.as_ref().map_or_else(
            || {
                self.observed_source_definition(trigger.source_object())
                    .unwrap_or(CardDefId::ANONYMOUS)
            },
            |lki| lki.definition_id,
        )
    }

    pub(crate) fn pending_trigger_face(
        &self,
        trigger: &PendingTrigger,
    ) -> Option<&PrintedCharacteristics> {
        self.source_face(
            trigger.source_object(),
            self.pending_trigger_definition(trigger),
        )
        .map(Arc::as_ref)
    }

    pub(crate) fn pending_trigger_rule<'a>(
        &'a self,
        trigger: &'a PendingTrigger,
    ) -> Option<TriggerRule<'a>> {
        if let Some(effects) = &trigger.inline_effects {
            return Some(TriggerRule {
                event: crate::flow::resolution::granted_trigger_event(
                    trigger.source_lki.as_ref(),
                    trigger.acquired,
                    trigger.ability_index,
                ),
                effects,
                intervening_if: trigger.intervening_if.as_deref(),
            });
        }
        self.pending_trigger_face(trigger)?
            .abilities
            .get(trigger.ability_index)
            .map(Ability::trigger_rule)
    }

    /// The program a pending frame projects, by the stacked rule
    /// (`stacked_trigger_program`).
    pub(crate) fn pending_trigger_program<'a>(
        &'a self,
        trigger: &'a PendingTrigger,
    ) -> Option<std::borrow::Cow<'a, [Effect]>> {
        let chosen_modes = trigger.final_modes();
        let show_program = if trigger.inline_effects.is_some() {
            trigger.program
        } else {
            crate::flow::resolution::catalog_join_misses(
                self.pending_trigger_face(trigger)?,
                self.pending_trigger_definition(trigger),
                trigger.ability_index,
                chosen_modes,
            )
        };
        if show_program {
            Some(self.pending_trigger_rule(trigger)?.shown(chosen_modes))
        } else {
            None
        }
    }

    fn placing_trigger(&self) -> Option<&PendingTrigger> {
        self.state.trigger_placement.as_ref()?.placing.as_ref()
    }

    fn placing_trigger_mut(&mut self) -> Option<&mut PendingTrigger> {
        self.state
            .trigger_placement_mut()
            .as_mut()?
            .placing
            .as_mut()
    }

    fn trigger_requirements(&self, trigger: &PendingTrigger) -> Option<Vec<TargetRequirement>> {
        let rule = self.pending_trigger_rule(trigger)?;
        Some(rule.target_requirements(trigger.final_modes()))
    }

    /// Distinctness, the announced X budget and "that share a creature
    /// type" apply within one clause while choosing targets, including when
    /// replacing one chosen slot.
    pub(super) fn can_add_clause_target(
        &self,
        requirement: &TargetRequirement,
        x: i32,
        chosen: impl Iterator<Item = Target> + Clone,
        target: Target,
    ) -> bool {
        // A graveyard card's owner fixes which graveyard it was targeted in,
        // even if that appearance has left before a copied spell is retargeted.
        let graveyard = |target| match target {
            Target::GraveyardCard(id) => {
                self.state.objects.get(id.slot()).map(|object| object.owner)
            }
            _ => None,
        };
        let same_graveyard = !requirement.same_graveyard
            || graveyard(target)
                .is_some_and(|owner| chosen.clone().all(|other| graveyard(other) == Some(owner)));
        same_graveyard
            && !chosen.clone().any(|previous| previous == target)
            && (!requirement.total_mana_value_x
                || self.target_mana_value(target)
                    + chosen
                        .clone()
                        .map(|target| self.target_mana_value(target))
                        .sum::<u32>()
                    <= x as u32)
            && (!requirement.shares_creature_type
                || self.targets_share_creature_type(chosen.chain([target])))
    }

    /// Whether `target`, in clause `clause`, keeps the clause's relation to
    /// the targets `others` holds as `(clause, target)` pairs. Controllers
    /// are last known (CR 608.2h) so a departed target still compares.
    pub(crate) fn relation_admits(
        &self,
        requirement: &TargetRequirement,
        clause: usize,
        target: Target,
        others: impl IntoIterator<Item = (usize, Target)>,
    ) -> bool {
        let Some(relation) = requirement.relation else {
            return true;
        };
        let mut others = others.into_iter();
        match relation {
            TargetRelation::DistinctFromEarlier => {
                others.all(|(other, chosen)| other >= clause || chosen != target)
            }
            TargetRelation::AttachedToEarlier(host) => others
                .filter(|(other, _)| *other == host)
                .any(|(_, chosen)| self.target_attached_to(target, chosen)),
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
    /// earlier clause. `putative` abilities that trigger placement could put
    /// on the stack first (see `targets_completable`) are candidates for a
    /// later clause that targets an ability, distinct from every choice.
    pub(crate) fn relations_admit(
        &self,
        requirements: &[TargetRequirement],
        clause: usize,
        target: Target,
        chosen: &[(usize, Target)],
        putative: usize,
        candidates: impl Fn(&TargetRequirement) -> Vec<Target>,
    ) -> bool {
        let Some(requirement) = requirements.get(clause) else {
            return true;
        };
        if !self.relation_admits(requirement, clause, target, chosen.iter().copied()) {
            return false;
        }
        let with: Vec<(usize, Target)> = chosen.iter().copied().chain([(clause, target)]).collect();
        // A clause short of its minimum must still choose more hosts, one of
        // which may carry the attachment a later clause needs, so that
        // lookahead tests every eligible host of this clause; the attachment
        // is checked against the completed host set when its own clause is
        // chosen. Past the minimum the clause may stop, so the lookahead
        // reads only the hosts chosen.
        let growing = with.iter().filter(|(index, _)| *index == clause).count() < requirement.min;
        let hosts: Vec<(usize, Target)> = if growing {
            with.iter()
                .copied()
                .chain(
                    candidates(requirement)
                        .into_iter()
                        .map(|host| (clause, host)),
                )
                .collect()
        } else {
            Vec::new()
        };
        requirements
            .iter()
            .enumerate()
            .skip(clause + 1)
            .filter(|(_, later)| {
                later.min > 0
                    && match later.relation {
                        Some(TargetRelation::DistinctFromEarlier) => true,
                        Some(
                            TargetRelation::AttachedToEarlier(host)
                            | TargetRelation::DifferentControllerFrom(host),
                        ) => host == clause,
                        None => false,
                    }
            })
            .all(|(index, later)| {
                (putative > 0
                    && targets_an_ability(later)
                    && later.relation == Some(TargetRelation::DistinctFromEarlier))
                    || candidates(later).into_iter().any(|candidate| {
                        let related = match later.relation {
                            Some(TargetRelation::AttachedToEarlier(_)) if growing => &hosts,
                            _ => &with,
                        };
                        self.relation_admits(later, index, candidate, related.iter().copied())
                    })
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
            .is_some_and(|permanent| permanent.attached_to == Some(host))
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
            Target::GraveyardCard(object) => u32::from(self.object_mana_value(object)),
            Target::Permanent(id) => self.state.permanents[id]
                .as_ref()
                .map_or(0, |p| u32::from(self.object_mana_value(p.object))),
            Target::StackSpell(object_id) => u32::from(self.object_mana_value(object_id)),
            _ => 0,
        }
    }

    fn trigger_relations_admit(
        &self,
        trigger: &PendingTrigger,
        requirements: &[TargetRequirement],
        target: Target,
        putative: usize,
    ) -> bool {
        let chosen: Vec<(usize, Target)> = trigger
            .target_req_indices
            .iter()
            .copied()
            .zip(trigger.targets.iter().copied())
            .collect();
        self.relations_admit(
            requirements,
            trigger.requirement_index,
            target,
            &chosen,
            putative,
            |later| {
                self.legal_clause_targets(later, trigger.controller, trigger.source_identity)
                    .collect()
            },
        )
    }

    pub(crate) fn choose_trigger_target(
        &mut self,
        player: PlayerId,
        target: Target,
    ) -> Result<(), AgentError> {
        let trigger = self
            .placing_trigger()
            .ok_or_else(|| AgentError("no pending target choice".into()))?;
        let requirements = self
            .trigger_requirements(trigger)
            .ok_or_else(|| AgentError("missing triggered ability".into()))?;
        let requirement = requirements
            .get(trigger.requirement_index)
            .ok_or_else(|| AgentError("no pending target requirement".into()))?;
        if trigger.controller != player
            || !self.target_fits_clause(
                target,
                requirement,
                &self.targeting_source(player, trigger.source_identity.object()),
                trigger.source_identity,
            )
            || !self.can_add_clause_target(requirement, trigger.x, trigger.clause_targets(), target)
            || !self.trigger_relations_admit(trigger, &requirements, target, 0)
        {
            return Err(AgentError("illegal trigger target".into()));
        }
        let trigger = self.placing_trigger_mut().expect("validated trigger");
        trigger.targets.push(target);
        trigger.target_req_indices.push(trigger.requirement_index);
        if trigger.clause_targets().count() >= requirement.max {
            trigger.requirement_index += 1;
        }
        Ok(())
    }

    pub(crate) fn flush_triggers(&mut self) -> Option<ActionSpace> {
        if self.state.trigger_placement.is_none() {
            if self.state.pending_triggers.is_empty() {
                return None;
            }
            *self.state.trigger_placement_mut() = Some(Box::new(TriggerPlacement {
                remaining: std::mem::take(self.state.pending_triggers_mut()),
                active: self.active_player(),
                group: 0,
                placing: None,
            }));
        }
        'placement: loop {
            let placement = self.state.trigger_placement_mut().as_mut().unwrap();
            if placement.placing.is_none() {
                while placement.group < 4
                    && !placement
                        .remaining
                        .iter()
                        .any(|t| placement.in_current_group(t))
                {
                    placement.group += 1;
                }
                // CR 603.3d, 700.2a: a trigger that cannot complete a
                // required choice is removed as it would be put on the stack.
                // Ordering it among the rest of the group about to be ordered
                // changes nothing, so it goes first without a choice.
                let placement = self.state.trigger_placement.as_deref().unwrap();
                let group: Vec<&PendingTrigger> = placement
                    .remaining
                    .iter()
                    .filter(|t| placement.in_current_group(t))
                    .collect();
                let placeable = self.possibly_placeable(&group);
                let removed = group
                    .iter()
                    .find(|t| !placeable.contains(&t.id))
                    .map(|t| t.id);
                let placement = self.state.trigger_placement_mut().as_mut().unwrap();
                if let Some(id) = removed {
                    let index = placement.remaining.iter().position(|t| t.id == id).unwrap();
                    placement.remaining.remove(index);
                    continue;
                }
                let candidates: Vec<_> = placement
                    .remaining
                    .iter()
                    .filter(|t| placement.in_current_group(t))
                    .map(|t| t.id)
                    .collect();
                if candidates.len() > 1 {
                    let player = placement.controller();
                    return Some(ActionSpace {
                        player: Some(player),
                        kind: ActionSpaceKind::OrderTriggers,
                        actions: candidates
                            .into_iter()
                            .map(|trigger_id| Action::ChooseTrigger { player, trigger_id })
                            .collect(),
                        focus: Vec::new(),
                    });
                }
                if let Some(id) = candidates.first() {
                    let index = placement
                        .remaining
                        .iter()
                        .position(|t| t.id == *id)
                        .unwrap();
                    placement.placing = Some(placement.remaining.remove(index));
                }
            }
            let placement = self.state.trigger_placement_mut().as_mut().unwrap();
            let Some(mut trigger) = placement.placing.take() else {
                *self.state.trigger_placement_mut() = None;
                return None;
            };
            // CR 700.2b: a modal trigger's mode is chosen first; with no
            // mode that has legal targets it is removed (CR 700.2a).
            if let Some(Effect::TriggerModes {
                modes,
                min,
                up_to,
                unchosen,
            }) = self.pending_mode_rule(&trigger)
            {
                let legal = self.legal_trigger_modes(&trigger, modes, *unchosen, 0);
                let min_required = if up_to.is_some() { *min } else { 1 };
                let optional = up_to.is_some() && trigger.chosen_modes.len() >= *min;
                if up_to.as_ref().is_some_and(|limit| {
                    let limit = usize::try_from(self.controller_value(limit, trigger.controller))
                        .unwrap_or(0);
                    trigger.chosen_modes.len() >= limit
                        || (legal.is_empty() && trigger.chosen_modes.len() >= min_required)
                }) {
                    trigger.modes_chosen = true;
                } else if legal.is_empty()
                    || trigger.chosen_modes.len() + legal.len() < min_required
                {
                    continue;
                } else {
                    let controller = trigger.controller;
                    self.state.trigger_placement_mut().as_mut().unwrap().placing = Some(trigger);
                    return Some(ActionSpace {
                        player: Some(controller),
                        kind: ActionSpaceKind::Modal,
                        actions: legal
                            .into_iter()
                            .map(|mode| Action::ChooseMode {
                                player: controller,
                                mode,
                            })
                            .chain(optional.then_some(Action::Decline { player: controller }))
                            .collect(),
                        focus: Vec::new(),
                    });
                }
            }
            let Some(requirements) = self.trigger_requirements(&trigger) else {
                continue;
            };
            while let Some(requirement) = requirements.get(trigger.requirement_index) {
                let count = trigger.clause_targets().count();
                let controller = trigger.controller;
                // Only targets after which every required target can still
                // be chosen (CR 115.5, 603.3d).
                let mut actions: Vec<_> = self
                    .addable_trigger_targets(&trigger, requirement, &requirements, 0)
                    .filter(|target| {
                        self.targets_completable(
                            &with_trigger_target(&trigger, requirement, *target),
                            &requirements,
                            0,
                        )
                    })
                    .map(|target| Action::ChooseTarget {
                        player: controller,
                        target,
                    })
                    .collect();
                let can_stop = count >= requirement.min
                    && self.targets_completable(&next_clause(&trigger), &requirements, 0);
                if actions.is_empty() {
                    if !can_stop {
                        continue 'placement;
                    }
                    trigger.requirement_index += 1;
                    continue;
                }
                if can_stop && requirement.max > requirement.min {
                    actions.push(Action::Decline { player: controller });
                }
                self.state.trigger_placement_mut().as_mut().unwrap().placing = Some(trigger);
                return Some(ActionSpace {
                    player: Some(controller),
                    kind: ActionSpaceKind::ChooseTarget,
                    actions,
                    focus: Vec::new(),
                });
            }
            self.place_triggered_ability_on_stack(trigger);
        }
    }

    /// The abilities of `group` that some order could put on the stack
    /// (CR 603.3b): the least set in which each member can complete its
    /// choices with every other member placed before it as a putative
    /// ability target. A member that can only target abilities placeable
    /// through itself stays out, so abilities that need each other with
    /// nothing to start from are removed without an order choice. The
    /// count over-approximates which abilities each could target; actual
    /// legality is checked as each is placed.
    fn possibly_placeable(&self, group: &[&PendingTrigger]) -> Vec<TriggerId> {
        let mut placeable: Vec<TriggerId> = Vec::new();
        loop {
            let grown: Vec<TriggerId> = group
                .iter()
                .filter(|t| {
                    let others = placeable.iter().filter(|id| **id != t.id).count();
                    placeable.contains(&t.id) || !self.placement_removes(t, others)
                })
                .map(|t| t.id)
                .collect();
            if grown.len() == placeable.len() {
                return placeable;
            }
            placeable = grown;
        }
    }

    /// Whether placing `trigger` now certainly removes it for want of a
    /// required mode or target (CR 603.3d, 700.2a), even after `putative`
    /// other abilities of its group are placed first (`targets_completable`).
    fn placement_removes(&self, trigger: &PendingTrigger, putative: usize) -> bool {
        if let Some(Effect::TriggerModes {
            modes,
            min,
            up_to,
            unchosen,
        }) = self.pending_mode_rule(trigger)
        {
            let min_required = if up_to.is_some() { *min } else { 1 };
            if up_to.is_some() && trigger.chosen_modes.len() >= min_required {
                return false;
            }
            let legal = self.legal_trigger_modes(trigger, modes, *unchosen, putative);
            return legal.is_empty() || trigger.chosen_modes.len() + legal.len() < min_required;
        }
        let Some(requirements) = self.trigger_requirements(trigger) else {
            return false;
        };
        !self.targets_completable(trigger, &requirements, putative)
    }

    /// Targets `trigger` may add to its current clause `requirement`.
    fn addable_trigger_targets<'a>(
        &'a self,
        trigger: &'a PendingTrigger,
        requirement: &'a TargetRequirement,
        requirements: &'a [TargetRequirement],
        putative: usize,
    ) -> impl Iterator<Item = Target> + 'a {
        self.legal_clause_targets(requirement, trigger.controller, trigger.source_identity)
            .filter(move |target| {
                self.can_add_clause_target(
                    requirement,
                    trigger.x,
                    trigger.clause_targets(),
                    *target,
                ) && self.trigger_relations_admit(trigger, requirements, *target, putative)
            })
    }

    /// Whether `trigger` can still choose every required target from its
    /// current clause on (CR 115.5). `putative` counts abilities placement
    /// could put on the stack before it (CR 603.3b); each is a candidate for
    /// a clause that targets an ability, which then counts as satisfiable
    /// when its real and putative candidates reach its minimum. This over-
    /// approximates, so placement removes only what fails in every order.
    ///
    /// The search is over sets, not sequences: every clause must first have
    /// enough candidates on its own, a clause's targets are tried in one
    /// order, and a clause past its minimum adds more only for a later clause
    /// that must be attached to one of them, the one relation more choices
    /// can help. Each other constraint only narrows as targets are added.
    fn targets_completable(
        &self,
        trigger: &PendingTrigger,
        requirements: &[TargetRequirement],
        putative: usize,
    ) -> bool {
        self.clauses_have_candidates(trigger, requirements, putative)
            && self.complete_targets(trigger, requirements, putative, None)
    }

    /// Whether each clause from the current one on has, on its own, as many
    /// candidates as it still needs: necessary for `targets_completable`,
    /// and cheap, so a hopeless later clause fails before any search.
    fn clauses_have_candidates(
        &self,
        trigger: &PendingTrigger,
        requirements: &[TargetRequirement],
        putative: usize,
    ) -> bool {
        requirements
            .iter()
            .enumerate()
            .skip(trigger.requirement_index)
            .all(|(index, requirement)| {
                let current = index == trigger.requirement_index;
                let needed = if current {
                    requirement
                        .min
                        .saturating_sub(trigger.clause_targets().count())
                } else {
                    requirement.min
                };
                let supplied = if targets_an_ability(requirement) {
                    putative
                } else {
                    0
                };
                needed <= supplied
                    || self
                        .legal_clause_targets(
                            requirement,
                            trigger.controller,
                            trigger.source_identity,
                        )
                        .filter(|target| {
                            !current
                                || self.can_add_clause_target(
                                    requirement,
                                    trigger.x,
                                    trigger.clause_targets(),
                                    *target,
                                )
                        })
                        .take(needed - supplied)
                        .count()
                        == needed - supplied
            })
    }

    /// The set search of `targets_completable`. `after` is the last target
    /// this search added to the current clause: later additions to that
    /// clause come after it, so each set of targets is tried once.
    fn complete_targets(
        &self,
        trigger: &PendingTrigger,
        requirements: &[TargetRequirement],
        putative: usize,
        after: Option<Target>,
    ) -> bool {
        let index = trigger.requirement_index;
        let Some(requirement) = requirements.get(index) else {
            return true;
        };
        if putative > 0 && targets_an_ability(requirement) {
            return self.complete_targets(&next_clause(trigger), requirements, putative, None);
        }
        // A later required clause attached to one of this clause's targets
        // gains candidates as targets are added; its lookahead
        // (`relations_admit`) can then also reject a target that a later
        // addition would admit, so this clause's order matters too.
        let hosts_later = requirements[index + 1..].iter().any(|later| {
            later.min > 0 && later.relation == Some(TargetRelation::AttachedToEarlier(index))
        });
        let count = trigger.clause_targets().count();
        if count >= requirement.min {
            if self.complete_targets(&next_clause(trigger), requirements, putative, None) {
                return true;
            }
            if !hosts_later {
                return false;
            }
        }
        let needed = requirement.min.saturating_sub(count).max(1);
        let candidates: Vec<Target> = self
            .addable_trigger_targets(trigger, requirement, requirements, putative)
            .filter(|target| hosts_later || after.is_none_or(|after| *target > after))
            .collect();
        candidates.len() >= needed
            && candidates.into_iter().any(|target| {
                let next = with_trigger_target(trigger, requirement, target);
                let after = (next.requirement_index == index).then_some(target);
                self.complete_targets(&next, requirements, putative, after)
            })
    }

    /// The modal rule applies until the mode choice is complete.
    pub(crate) fn pending_mode_rule<'a>(
        &'a self,
        trigger: &'a PendingTrigger,
    ) -> Option<&'a Effect> {
        if trigger.modes_chosen {
            return None;
        }
        self.pending_trigger_rule(trigger)?.modes()
    }

    /// Modes the placing trigger may choose next: it is not chosen already,
    /// an "unchosen" rule's source has not chosen it before, and every
    /// required target of the modes chosen with it can still be chosen
    /// (`putative` as in `targets_completable`).
    fn legal_trigger_modes(
        &self,
        trigger: &PendingTrigger,
        modes: &[Vec<Effect>],
        unchosen: bool,
        putative: usize,
    ) -> Vec<usize> {
        let source = trigger
            .source_ref()
            .and_then(|object| self.lookup_current_permanent(object).ok());
        let chosen_before = source
            .filter(|_| unchosen)
            .map(|id| self.chosen_modes(id))
            .unwrap_or_default();
        (0..modes.len())
            .filter(|mode| !trigger.chosen_modes.contains(mode) && !chosen_before.contains(mode))
            .filter(|mode| {
                let mut with_mode = trigger.clone();
                with_mode.chosen_modes.push(*mode);
                with_mode.modes_chosen = true;
                self.trigger_requirements(&with_mode)
                    .is_none_or(|requirements| {
                        self.targets_completable(&with_mode, &requirements, putative)
                    })
            })
            .collect()
    }

    /// Choose the placing modal trigger's mode; its targets follow.
    pub(crate) fn choose_trigger_mode(
        &mut self,
        player: PlayerId,
        mode: usize,
    ) -> Result<(), AgentError> {
        let trigger = self
            .placing_trigger()
            .ok_or_else(|| AgentError("no pending trigger mode".into()))?;
        let Some(Effect::TriggerModes {
            modes,
            up_to,
            unchosen,
            ..
        }) = self.pending_mode_rule(trigger)
        else {
            return Err(AgentError("no pending trigger mode".into()));
        };
        if trigger.controller != player
            || !self
                .legal_trigger_modes(trigger, modes, *unchosen, 0)
                .contains(&mode)
        {
            return Err(AgentError("illegal trigger mode".into()));
        }
        let single = up_to.is_none();
        let source = trigger.source_ref().filter(|_| *unchosen);
        let placing = self.placing_trigger_mut().expect("validated trigger");
        placing.chosen_modes.push(mode);
        if single {
            placing.modes_chosen = true;
            if let Some(permanent) =
                source.and_then(|object| self.lookup_current_permanent(object).ok())
            {
                self.apply_continuous(
                    source,
                    player,
                    self.affected_permanent(permanent),
                    Modification::ModeChosen {
                        mode: u8::try_from(mode).unwrap_or(u8::MAX),
                    },
                    EffectDuration::Indefinite,
                );
            }
        }
        Ok(())
    }

    pub(crate) fn decline_trigger_target(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let trigger = self
            .placing_trigger()
            .ok_or_else(|| AgentError("no pending trigger".into()))?;
        if let Some(Effect::TriggerModes {
            up_to: Some(_),
            min,
            ..
        }) = self.pending_mode_rule(trigger)
        {
            if trigger.controller != player || trigger.chosen_modes.len() < *min {
                return Err(AgentError("trigger cannot decline mode".into()));
            }
            self.placing_trigger_mut()
                .expect("validated trigger")
                .modes_chosen = true;
            return Ok(());
        }
        let requirements = self
            .trigger_requirements(trigger)
            .ok_or_else(|| AgentError("missing triggered ability".into()))?;
        let requirement = requirements
            .get(trigger.requirement_index)
            .ok_or_else(|| AgentError("no pending target requirement".into()))?;
        let count = trigger.clause_targets().count();
        if trigger.controller != player
            || count < requirement.min
            || requirement.max == requirement.min
        {
            return Err(AgentError("trigger cannot decline target".into()));
        }
        self.placing_trigger_mut()
            .expect("validated trigger")
            .requirement_index += 1;
        Ok(())
    }

    pub(crate) fn choose_trigger(
        &mut self,
        player: PlayerId,
        id: TriggerId,
    ) -> Result<(), AgentError> {
        let placement = self
            .state
            .trigger_placement
            .as_mut()
            .ok_or_else(|| AgentError("no trigger order pending".into()))?;
        if placement.placing.is_some() || placement.controller() != player {
            return Err(AgentError("not the pending trigger controller".into()));
        }
        let index = placement
            .remaining
            .iter()
            .position(|t| t.id == id && placement.in_current_group(t))
            .ok_or_else(|| AgentError("trigger is not in the current group".into()))?;
        placement.placing = Some(placement.remaining.remove(index));
        Ok(())
    }

    fn place_triggered_ability_on_stack(&mut self, trigger: PendingTrigger) {
        debug_assert!(
            self.pending_trigger_rule(&trigger).is_some_and(|rule| !rule
                .effects_for_modes(trigger.final_modes())
                .iter()
                .any(Effect::contains_trigger_modes)),
            "trigger modes must be bound before placement"
        );
        let source_definition_id = self.pending_trigger_definition(&trigger);
        let source_face = self
            .source_face(trigger.source_object(), source_definition_id)
            .expect("placing trigger has a source face");
        let source_face = (!default_content_pack()
            .definition(source_definition_id)
            .is_some_and(|row| Arc::ptr_eq(source_face, &row.printed)))
        .then(|| source_face.clone());
        let id = self.state.id_gen_mut().next_id();
        let targets = trigger.targets;
        self.emit_permanents_targeted(&targets, Target::StackAbility(id), trigger.controller);
        self.push_to_stack(StackObject::TriggeredAbility(TriggeredAbilityOnStack {
            source_face,
            triggering_amount: trigger.triggering_amount,
            program: trigger.program,
            remembered: trigger.remembered,
            source_transforms: trigger.source_lki.as_ref().map_or(0, |lki| lki.transforms),
            id,
            controller: trigger.controller,
            source_identity: trigger.source_identity,
            source_lki: trigger.source_lki,
            source_definition_id,
            ability_index: trigger.ability_index,
            targets,
            target_req_indices: trigger.target_req_indices,
            context: trigger.context,
            player: trigger.player,
            kicked: trigger.kicked,
            x: trigger.x,
            spent: trigger.spent,
            chosen_modes: trigger.chosen_modes,
            inline_effects: trigger.inline_effects,
            intervening_if: trigger.intervening_if,
            acquired: trigger.acquired,
            copy: false,
        }));
        self.presentation_placing(trigger.id);
        self.emit(GameEvent::AbilityTriggered {
            source_object: trigger.source_identity.object(),
            controller: trigger.controller,
            ability: id,
            attacker: trigger.attacker,
        });
        self.restart_priority_round();
    }

    #[cfg(test)]
    pub(crate) fn legal_targets_for_spec(
        &self,
        spec: &TargetSpec,
        controller: PlayerId,
    ) -> Vec<Target> {
        let mut candidates = self.target_candidates(spec, controller);
        candidates.retain(|target| self.test_target_is_legal(*target, spec, controller));
        candidates
    }

    pub(crate) fn legal_clause_targets<'a>(
        &'a self,
        requirement: &'a TargetRequirement,
        controller: PlayerId,
        source: AbilitySource,
    ) -> impl Iterator<Item = Target> + 'a {
        let targeting = self.targeting_source(controller, source.object());
        self.targets_for_characteristics(requirement, source, targeting)
    }

    pub(super) fn targets_for_characteristics<'a>(
        &'a self,
        requirement: &'a TargetRequirement,
        source: AbilitySource,
        targeting: super::resolution::TargetingSource,
    ) -> impl Iterator<Item = Target> + 'a {
        self.target_candidates(&requirement.spec, targeting.controller)
            .into_iter()
            .filter(move |target| self.target_fits_clause(*target, requirement, &targeting, source))
    }

    fn target_candidates(&self, target_spec: &TargetSpec, controller: PlayerId) -> Vec<Target> {
        let graveyard = |owner| {
            self.state
                .zones
                .zone_objects(ZoneType::Graveyard, owner)
                .iter()
                .copied()
                .map(Target::GraveyardCard)
        };
        let mut candidates: Vec<Target> = match target_spec {
            TargetSpec::GraveyardCardYouOwn { .. }
            | TargetSpec::GraveyardCardYouOwnWithinSourcePower { .. } => {
                graveyard(controller).collect()
            }
            TargetSpec::GraveyardCardOpponentOwns { .. } => {
                graveyard(PlayerId(1 - controller.0)).collect()
            }
            TargetSpec::GraveyardCard { .. } => [PlayerId(0), PlayerId(1)]
                .into_iter()
                .flat_map(graveyard)
                .collect(),
            TargetSpec::Player
            | TargetSpec::Opponent
            | TargetSpec::AnyTarget
            | TargetSpec::PlayerOrPlaneswalker => {
                vec![Target::Player(PlayerId(0)), Target::Player(PlayerId(1))]
            }
            TargetSpec::Spell
            | TargetSpec::SpellMatching { .. }
            | TargetSpec::SpellOrPermanent { .. }
            | TargetSpec::CreatureOrSpell => self
                .state
                .stack_objects
                .iter()
                .rev()
                .filter_map(|object| match object {
                    StackObject::Spell(spell) => Some(Target::StackSpell(spell.object)),
                    _ => None,
                })
                .collect(),
            TargetSpec::SpellOrAbilityWithSingleTarget => self
                .state
                .stack_objects
                .iter()
                .rev()
                .map(StackObject::as_target)
                .collect(),
            TargetSpec::Ability => self
                .state
                .stack_objects
                .iter()
                .rev()
                .filter(|object| !matches!(object, StackObject::Spell(_)))
                .map(|object| Target::StackAbility(object.id()))
                .collect(),
            _ => Vec::new(),
        };
        // Preserve offer order: players or newest spells first, then permanents
        // in player/zone order. Enumeration supplies candidates; legality below
        // owns restrictions at selection (CR 601.2c) and resolution (608.2b).
        if matches!(
            target_spec,
            TargetSpec::PermanentYouOwn { .. }
                | TargetSpec::PermanentYouControl { .. }
                | TargetSpec::Permanent { .. }
                | TargetSpec::Creature
                | TargetSpec::AnyTarget
                | TargetSpec::PlayerOrPlaneswalker
                | TargetSpec::CreatureYouControl
                | TargetSpec::CreatureOpponentControls
                | TargetSpec::LandYouControl
                | TargetSpec::PermanentOpponentControls { .. }
                | TargetSpec::SpellOrPermanent { .. }
                | TargetSpec::CreatureOrSpell
        ) {
            for player in [PlayerId(0), PlayerId(1)] {
                for object_id in self
                    .state
                    .zones
                    .zone_objects(ZoneType::Battlefield, player)
                    .iter()
                {
                    if let Some(permanent_id) = self.state.permanent_of(*object_id) {
                        candidates.push(Target::Permanent(permanent_id));
                    }
                }
            }
        }
        candidates
    }

    /// Collect occurrences in order without placing them on the stack.
    pub(crate) fn collect_waiting_triggers(&mut self) {
        self.process_game_events();
        self.check_state_triggers();
    }

    /// Match pending committed events against the applicable exact sources.
    pub(crate) fn process_game_events(&mut self) {
        self.drain_pending_events(None, &[]);
    }

    pub(super) fn graveyard_departure_sources(&self) -> Vec<TriggerSourceSnapshot> {
        self.indexed_sources(EventKinds::of(EventKind::CardsLeftGraveyard))
    }

    /// Departures look back to the whole pre-batch battlefield. Entry and
    /// counter events see the completed battlefield, including every entrant.
    pub(crate) fn process_event_batch(
        &mut self,
        before: &[TriggerSourceSnapshot],
        graveyard_sources: &[TriggerSourceSnapshot],
    ) {
        self.drain_pending_events(Some(before), graveyard_sources);
    }

    fn drain_pending_events(
        &mut self,
        before: Option<&[TriggerSourceSnapshot]>,
        graveyard_sources: &[TriggerSourceSnapshot],
    ) {
        while !self.state.pending_events.is_empty() {
            let events = std::mem::take(self.state.pending_events_mut());
            self.check_source_damage_triggers(&events);
            if !graveyard_sources.is_empty() {
                let mut departed = [false; 2];
                for event in &events {
                    if let GameEvent::CardMoved {
                        object_id,
                        from: Some(ZoneType::Graveyard),
                        ..
                    } = event
                    {
                        if let Some((_, owner, ObjectKind::Card)) =
                            self.state.objects.provenance(*object_id)
                        {
                            departed[owner.0] = true;
                        }
                    }
                }
                for (seat, _) in departed.into_iter().enumerate().filter(|(_, left)| *left) {
                    self.check_triggers_for_event(
                        &GameEvent::CardsLeftGraveyard {
                            owner: PlayerId(seat),
                        },
                        graveyard_sources,
                    );
                }
            }
            for event in events {
                let use_before = before.filter(|_| {
                    matches!(
                        event,
                        GameEvent::CardMoved {
                            from: Some(ZoneType::Battlefield),
                            ..
                        } | GameEvent::PermanentSacrificed { .. }
                    )
                });
                let waiting = self.state.pending_triggers.len();
                if let Some(sources) = use_before {
                    self.check_triggers_for_event(&event, sources);
                } else {
                    let sources = self.trigger_ability_sources(&event);
                    self.check_triggers_for_event(&event, &sources);
                }
                self.presentation_triggers(&event, waiting);
            }
        }
    }

    /// “Whenever this deals damage” counts one hit across simultaneous recipients.
    /// Per-recipient events remain available to history and recipient-specific rules.
    fn check_source_damage_triggers(&mut self, events: &[GameEvent]) {
        if !events
            .iter()
            .any(|event| matches!(event, GameEvent::DamageDealt { .. }))
        {
            return;
        }
        let sources = self.indexed_sources(EventKinds::of(EventKind::SourceDealtDamage));
        if sources.is_empty() {
            return;
        }
        // Each source's total, and whether every part of it was combat damage.
        let mut totals = std::collections::BTreeMap::<ObjectId, (i32, bool)>::new();
        for event in events {
            if let GameEvent::DamageDealt {
                source: Some(source),
                amount,
                combat,
                ..
            } = event
            {
                let (total, all_combat) = totals.entry(*source).or_insert((0, true));
                *total = total.saturating_add(*amount as i32);
                *all_combat &= *combat;
            }
        }
        for source in sources {
            if let Some(&(amount, combat)) = totals.get(&source.object) {
                let event = GameEvent::SourceDealtDamage {
                    source: source.object,
                    amount,
                    combat,
                };
                self.check_triggers_for_event(&event, std::slice::from_ref(&source));
            }
        }
    }

    /// A source's active triggered abilities: its face's printed abilities,
    /// unless they were lost, then those granted to it.
    fn source_triggers<'s, 'a: 's>(
        &'s self,
        source: &'a TriggerSourceSnapshot,
    ) -> impl Iterator<Item = (TriggerAbility<'a>, &'s Ability)> {
        let face = self
            .source_face(source.object, source.definition)
            .expect("source face");
        let lost = source.lki.as_ref().is_some_and(|lki| lki.abilities_lost);
        let printed = face
            .abilities
            .iter()
            .enumerate()
            .filter(move |_| !lost)
            .map(|(index, ability)| (TriggerAbility::Printed(index), ability));
        let granted = source
            .lki
            .iter()
            .flat_map(|lki| &lki.granted_abilities)
            .map(|grant| (TriggerAbility::Granted(grant), &grant.ability));
        printed.chain(granted)
    }

    /// Whether a once-each-turn ability already triggered this turn.
    fn once_spent(&self, source: &TriggerSourceSnapshot, origin: TriggerAbility) -> bool {
        match origin {
            TriggerAbility::Printed(index) => self
                .state
                .turn
                .ability_triggers_this_turn
                .contains_key(&(source.object, source.definition, index)),
            TriggerAbility::Granted(grant) => self
                .state
                .turn
                .used_trigger_grants
                .contains(source.object, grant.clock().expect("limited grant clock")),
        }
    }

    /// Resolve printed and granted trigger matches before committing the event.
    fn firing_triggers<'a>(
        &self,
        event: &GameEvent,
        sources: &'a [TriggerSourceSnapshot],
    ) -> Vec<FiredTrigger<'a>> {
        let mut fired = Vec::new();
        for source in sources {
            for (origin, ability) in self.source_triggers(source) {
                let Ability::Triggered { condition, .. } = ability;
                // Graveyard abilities fire through `graveyard_triggers`.
                if functions_from_graveyard(condition) {
                    continue;
                }
                let Some((leaf, once)) = self.match_trigger_wrappers(
                    condition,
                    Some(event),
                    source.object,
                    source.controller,
                ) else {
                    continue;
                };
                if once && self.once_spent(source, origin) {
                    continue;
                }
                let rule = ability.trigger_rule();
                let mut copies = once.then_some(1);
                let mut emitted = false;
                self.collect_occurrences(
                    leaf,
                    event,
                    source.object,
                    source.controller,
                    true,
                    |member| {
                        if once && emitted {
                            return;
                        }
                        let context = self.trigger_context(
                            rule.reads(ContextRead::TriggeringObject),
                            &member,
                            event,
                        );
                        if rule.intervening_if.is_some_and(|condition| {
                            !self.check_intervening_if(
                                condition,
                                source.controller,
                                source.object,
                                context,
                            )
                        }) {
                            return;
                        }
                        let remembered =
                            self.member_remembered(&member, rule.reads(ContextRead::Remembered));
                        // CR 603.2d doubles each occurrence; a once-per-turn limit caps it at one.
                        let count = *copies
                            .get_or_insert_with(|| 1 + self.additional_trigger_times(source));
                        fired.extend(std::iter::repeat_n(
                            FiredTrigger {
                                source,
                                ability: origin,
                                context,
                                remembered,
                                player: self.event_player(leaf, event, &member),
                                amount: event_amount(event, &member),
                                once,
                            },
                            count,
                        ));
                        emitted = true;
                    },
                );
            }
        }

        fired
    }

    fn check_triggers_for_event(&mut self, event: &GameEvent, sources: &[TriggerSourceSnapshot]) {
        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.trigger_sources += sources.len() as u64);
        self.graveyard_triggers(event);
        self.cast_triggers(event);
        self.delayed_triggers_for_event(event);
        let fired = self.firing_triggers(event, sources);
        self.enqueue_fired(fired, Some(event));
    }

    /// CR 603.8: the state triggers among `sources` whose state holds, each
    /// matched like an event trigger (wrappers, once each turn, intervening
    /// if, additional occurrences) unless that ability's occurrence from the
    /// same source is still waiting or on the stack.
    fn firing_state_triggers<'a>(
        &self,
        sources: &'a [TriggerSourceSnapshot],
    ) -> Vec<FiredTrigger<'a>> {
        let mut fired = Vec::new();
        for source in sources {
            let in_graveyard = self.state.zones.zone_of(source.object) == Some(ZoneType::Graveyard);
            for (origin, ability) in self.source_triggers(source) {
                let Ability::Triggered { condition, .. } = ability;
                if !is_state_leaf(condition.leaf()) {
                    continue;
                }
                // A graveyard card's abilities that function there (CR 113.6k).
                if functions_from_graveyard(condition) != in_graveyard {
                    continue;
                }
                let Some((leaf, once)) =
                    self.match_trigger_wrappers(condition, None, source.object, source.controller)
                else {
                    continue;
                };
                let counters = source.lki.as_ref().map(|lki| &lki.counters);
                let holds = self
                    .state_leaf_holds(leaf, source.controller, source.object, counters)
                    .expect("state trigger leaf");
                if !holds
                    || (once && self.once_spent(source, origin))
                    || self.state_trigger_waiting(source, origin)
                {
                    continue;
                }
                if ability
                    .trigger_rule()
                    .intervening_if
                    .is_some_and(|condition| {
                        !self.check_intervening_if(
                            condition,
                            source.controller,
                            source.object,
                            None,
                        )
                    })
                {
                    continue;
                }
                // CR 603.2d doubles the occurrence; a once-per-turn limit caps it at one.
                let count = if once {
                    1
                } else {
                    1 + self.additional_trigger_times(source)
                };
                fired.extend(std::iter::repeat_n(
                    FiredTrigger {
                        source,
                        ability: origin,
                        context: None,
                        remembered: Vec::new(),
                        player: None,
                        amount: 0,
                        once,
                    },
                    count,
                ));
            }
        }
        fired
    }

    /// Put fired occurrences in the waiting list, binding what their event
    /// (none for a state trigger) supplies.
    fn enqueue_fired(&mut self, fired: Vec<FiredTrigger<'_>>, event: Option<&GameEvent>) {
        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.triggers_found += fired.len() as u64);
        for FiredTrigger {
            context,
            remembered,
            player,
            amount,
            once,
            source,
            ability,
        } in fired
        {
            let controller = source.controller;
            let source_object = source.object;
            let attacker = match event {
                Some(GameEvent::AttackersDeclared { attackers, .. }) => attackers
                    .iter()
                    .copied()
                    .find(|id| self.permanent_object(*id) == Some(source.object)),
                _ => None,
            };
            let id = self.next_trigger_id();
            let identity = AbilitySource::new(source_object, Some(source_object));
            let pending = match ability {
                TriggerAbility::Printed(index) => {
                    if once {
                        self.spend_once_each_turn((source_object, source.definition, index));
                    }
                    PendingTrigger::new(id, controller, identity, index)
                }
                TriggerAbility::Granted(grant) => {
                    if once {
                        self.state
                            .turn
                            .used_trigger_grants
                            .record(source_object, grant.clock().expect("limited grant clock"));
                    }
                    let rule = grant.ability.trigger_rule();
                    PendingTrigger {
                        inline_effects: Some(rule.effects.to_vec()),
                        intervening_if: rule.intervening_if.cloned().map(Box::new),
                        acquired: grant.acquired,
                        program: grant.program,
                        ..PendingTrigger::new(id, controller, identity, grant.ability_index)
                    }
                }
            };
            let mut trigger = PendingTrigger {
                triggering_amount: amount,
                source_lki: source.lki.clone(),
                context,
                remembered,
                player,
                attacker,
                ..pending
            };
            match event {
                // A counters trigger's "that much" is the number just put.
                Some(GameEvent::CountersPut { count, .. }) => {
                    trigger.x = i32::from(u8::try_from(*count).unwrap_or(u8::MAX));
                }
                // CR 107.3m, 400.7d: an entering permanent's own trigger
                // remembers the choices and payment from its spell.
                Some(GameEvent::CardMoved {
                    object_id,
                    to: ZoneType::Battlefield,
                    ..
                }) if *object_id == source_object => {
                    if let Some(spell) = self.state.spell_entry(source_object) {
                        trigger.kicked = spell.kicked;
                        trigger.x = i32::from(spell.x);
                        trigger.spent = spell.payment.clone().unwrap_or_default();
                    }
                }
                _ => {}
            }
            self.state.pending_triggers_mut().push(trigger);
        }
    }

    fn collect_occurrences(
        &self,
        condition: &TriggerCondition,
        event: &GameEvent,
        source_object: ObjectId,
        source_controller: PlayerId,
        source_was_on_battlefield: bool,
        mut emit: impl FnMut(TriggerMember),
    ) {
        match (condition, event) {
            (
                TriggerCondition::Attacks {
                    subject,
                    per,
                    attackers: size,
                    attacked,
                    attacked_kind,
                    nth,
                },
                GameEvent::AttackersDeclared {
                    attackers,
                    player,
                    permanent_defenders,
                },
            ) => {
                if !size.matches(attackers.len()) {
                    return;
                }
                let permanent_defenders = permanent_defenders
                    .as_deref()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                let matches = |id: PermanentId| {
                    self.attacker_matches(
                        subject,
                        *nth,
                        *attacked,
                        *attacked_kind,
                        source_object,
                        source_controller,
                        *player,
                        permanent_defenders,
                        id,
                    )
                };
                match per {
                    Per::Object => {
                        for &id in attackers {
                            if matches(id) {
                                emit(TriggerMember::Combatant(id));
                            }
                        }
                    }
                    Per::Batch => {
                        let matching: Vec<PermanentId> = attackers
                            .iter()
                            .copied()
                            .filter(|&id| matches(id))
                            .collect();
                        if !matching.is_empty() {
                            emit(TriggerMember::AttackBatch(matching));
                        }
                    }
                }
            }
            (
                TriggerCondition::Blocks { subject, attacker },
                GameEvent::BlocksAssigned { assignments },
            ) => {
                let asker = Asker::Source(source_object);
                let mut seen = BTreeSet::new();
                for &(attacking, ref blockers) in assignments {
                    if attacker.as_ref().is_some_and(|predicate| {
                        !self.permanent_matches_predicate(attacking, predicate, asker)
                    }) {
                        continue;
                    }
                    for &blocker in blockers {
                        if self.subject_matches_permanent(
                            subject,
                            source_object,
                            source_controller,
                            blocker,
                        ) {
                            match attacker {
                                Some(_) => emit(TriggerMember::Combatant(attacking)),
                                None if seen.insert(blocker) => {
                                    emit(TriggerMember::Combatant(blocker))
                                }
                                None => {}
                            }
                        }
                    }
                }
            }
            (
                TriggerCondition::BecomesBlocked { subject, by },
                GameEvent::BlocksAssigned { assignments },
            ) => {
                let asker = Asker::Source(source_object);
                for (attacker, blockers) in assignments {
                    if !self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *attacker,
                    ) {
                        continue;
                    }
                    match by {
                        Some(predicate) => {
                            for &blocker in blockers {
                                if self.permanent_matches_predicate(blocker, predicate, asker) {
                                    emit(TriggerMember::Combatant(blocker));
                                }
                            }
                        }
                        None => emit(TriggerMember::Combatant(*attacker)),
                    }
                }
            }
            (
                TriggerCondition::DealsCombatDamage {
                    subject,
                    to: Some(to),
                    per: Per::Object,
                },
                GameEvent::CombatDamageToPlayers { hits },
            ) => {
                for hit in hits {
                    if self.hit_matches(hit, subject, *to, source_object, source_controller) {
                        emit(TriggerMember::CombatHit(*hit));
                    }
                }
            }
            (
                TriggerCondition::DealsCombatDamage {
                    subject,
                    to: None,
                    per: Per::Object,
                },
                GameEvent::CombatDamageTotals { dealt },
            ) => {
                for &(dealer, amount) in dealt {
                    if self.subject_matches_damage_source(
                        subject,
                        source_object,
                        source_controller,
                        dealer,
                    ) {
                        emit(TriggerMember::CombatTotal(dealer, amount));
                    }
                }
            }
            _ if self.trigger_condition_fires(
                condition,
                source_object,
                source_controller,
                source_was_on_battlefield,
                event,
            ) =>
            {
                debug_assert!(condition_event_kinds(condition).contains(event.kind()));
                emit(TriggerMember::Event);
            }
            _ => {}
        }
    }

    fn member_remembered(
        &self,
        member: &TriggerMember,
        reads_remembered: bool,
    ) -> Vec<ObjectBinding> {
        let TriggerMember::AttackBatch(matching) = member else {
            return Vec::new();
        };
        if !reads_remembered {
            return Vec::new();
        }
        matching
            .iter()
            .filter_map(|&id| self.permanent_object(id))
            .map(|object| ObjectBinding {
                object,
                selection: None,
                known_to: [PlayerId(0), PlayerId(1)]
                    .map(|viewer| self.sees_printing(object, viewer)),
            })
            .collect()
    }

    fn permanent_or_lki(&self, object: ObjectId) -> Option<PermanentId> {
        self.state
            .permanent_of(object)
            .or_else(|| self.object_lki(object).map(|lki| lki.permanent))
    }

    /// Bind the event object once so the intervening condition and the
    /// resulting stack ability read the same occurrence (CR 603.4).
    fn trigger_context(
        &self,
        reads_triggering: bool,
        member: &TriggerMember,
        event: &GameEvent,
    ) -> Option<Target> {
        match member {
            TriggerMember::Combatant(id) => return Some(Target::Permanent(*id)),
            TriggerMember::CombatHit(hit) if reads_triggering => {
                return self.permanent_or_lki(hit.source).map(Target::Permanent);
            }
            TriggerMember::CombatHit(_) => return None,
            TriggerMember::CombatTotal(source, _) => {
                return self.permanent_or_lki(*source).map(Target::Permanent)
            }
            TriggerMember::Event | TriggerMember::AttackBatch(_) => {}
        }
        match event {
            GameEvent::PermanentTargeted { by, .. } => Some(*by),
            GameEvent::AbilityTriggered {
                ability,
                attacker: Some(_),
                ..
            } => Some(Target::StackAbility(*ability)),
            _ if !reads_triggering => None,
            GameEvent::SpellCast { object_id, .. } => Some(Target::StackSpell(*object_id)),
            // "That creature" / "that source" of a damage trigger: the dealing
            // permanent live or as it last existed, else the dealing spell,
            // as `subject_matches_damage_source` matched it.
            GameEvent::DamageDealt {
                source: Some(source),
                ..
            } => Some(
                self.permanent_or_lki(*source)
                    .map_or(Target::StackSpell(*source), Target::Permanent),
            ),
            GameEvent::CardMoved {
                object_id,
                to: ZoneType::Battlefield,
                ..
            } => self
                .lookup_current_permanent(*object_id)
                .ok()
                .map(Target::Permanent),
            GameEvent::CardMoved {
                from: Some(ZoneType::Battlefield),
                ..
            } => event
                .departed_object()
                .and_then(|object| self.object_lki(object))
                .map(|lki| Target::Permanent(lki.permanent)),
            GameEvent::CardMoved {
                object_id,
                to: ZoneType::Graveyard,
                ..
            } => Some(Target::GraveyardCard(*object_id)),
            GameEvent::AttackersDeclared { attackers, .. } if attackers.len() == 1 => {
                Some(Target::Permanent(attackers[0]))
            }
            _ => None,
        }
    }

    /// "That player" for a trigger whose event `leaf` matched `event`: the
    /// recipient of a combat hit, the caster, drawer or performer, whose
    /// graveyard a card was put into, or whose step it is. A permanent that
    /// dies, leaves, enters or is sacrificed binds its controller as it
    /// last existed, which an owner's graveyard need not share (Massacre
    /// Wurm and a stolen creature).
    fn event_player(
        &self,
        leaf: &TriggerCondition,
        event: &GameEvent,
        member: &TriggerMember,
    ) -> Option<PlayerId> {
        match event {
            GameEvent::CombatDamageToPlayers { .. } => match member {
                TriggerMember::CombatHit(hit) => Some(hit.recipient),
                _ => None,
            },
            GameEvent::SpellCast { caster, .. } => Some(*caster),
            GameEvent::CardDrawn { player, .. } => Some(*player),
            GameEvent::LoyaltyAbilityActivated { player, .. }
            | GameEvent::CardCycled { player, .. } => Some(*player),
            GameEvent::LifeChanged { player, .. } => Some(*player),
            GameEvent::DamageDealt {
                target: DamageTarget::Player(player),
                ..
            } => Some(*player),
            GameEvent::PermanentSacrificed { controller, .. } => Some(*controller),
            GameEvent::CardMoved { controller, .. }
                if matches!(
                    leaf,
                    TriggerCondition::Dies { .. }
                        | TriggerCondition::LeavesTheBattlefield { .. }
                        | TriggerCondition::EntersTheBattlefield { .. }
                ) =>
            {
                Some(*controller)
            }
            GameEvent::CardMoved {
                object_id: object,
                to: ZoneType::Graveyard,
                ..
            } => Some(self.state[*object].owner),
            GameEvent::StepStarted { .. } => Some(self.active_player()),
            _ => performed_action(event).map(|(player, _)| player),
        }
    }

    /// Extra occurrences of one of `source`'s triggered abilities: one for
    /// each permanent its controller controls whose "triggers an additional
    /// time" covers the source (CR 603.2d), as the source is or last was.
    fn additional_trigger_times(&self, source: &TriggerSourceSnapshot) -> usize {
        let mut extra = 0usize;
        self.for_each_functioning_static(Some(source.controller), |grantor, ability| {
            if let crate::state::card::StaticAbility::TriggersAdditionalTime(predicate) = ability {
                let matches = source.lki.as_ref().map_or_else(
                    || {
                        self.object_matches_predicate(
                            source.object,
                            predicate,
                            Asker::Source(grantor.object),
                        )
                    },
                    |lki| self.lki_matches_predicate(lki, predicate, Asker::Source(grantor.object)),
                );
                if matches {
                    extra += 1;
                }
            }
        });
        extra
    }

    /// Wait for a delayed triggered ability's event (CR 603.7).
    pub(crate) fn add_delayed_trigger(&mut self, trigger: DelayedTrigger) {
        self.state.delayed_triggers_mut().push(trigger);
    }

    /// Match ordinary events against waiting watchers. `Leaves` matches at
    /// the exact object's battlefield departure instead.
    /// One-shot triggers are removed as they fire (CR 603.7c).
    fn delayed_triggers_for_event(&mut self, event: &GameEvent) {
        if self.state.delayed_triggers.is_empty() {
            return;
        }
        let dead_creature = match event {
            GameEvent::CardMoved {
                from: Some(ZoneType::Battlefield),
                to: ZoneType::Graveyard,
                ..
            } => event
                .departed_object()
                .and_then(|object| self.object_lki(object))
                .filter(|lki| lki.battlefield.types.is_creature())
                .map(|lki| (Target::Permanent(lki.permanent), lki.controller)),
            _ => None,
        };
        let mut fired = Vec::new();
        let mut spent = Vec::new();
        for (index, trigger) in self.state.delayed_triggers.iter().enumerate() {
            let before = fired.len();
            match (&trigger.event, event) {
                (DelayedTriggerEvent::CreatureDies, _) => {
                    let Some((target, controller)) = dead_creature else {
                        continue;
                    };
                    fired.push(FiredDelayedTrigger::simple(
                        trigger.clone(),
                        Some(target),
                        Some(controller),
                    ));
                }
                (
                    DelayedTriggerEvent::EndStep { your_turn },
                    GameEvent::StepStarted {
                        step: StepKind::End,
                    },
                ) if !your_turn || self.active_player() == trigger.controller => {
                    fired.push(FiredDelayedTrigger::simple(
                        trigger.clone(),
                        None,
                        Some(self.active_player()),
                    ));
                }
                (
                    DelayedTriggerEvent::Upkeep,
                    GameEvent::StepStarted {
                        step: StepKind::Upkeep,
                    },
                ) => {
                    fired.push(FiredDelayedTrigger::simple(
                        trigger.clone(),
                        None,
                        Some(self.active_player()),
                    ));
                }
                (
                    DelayedTriggerEvent::YouCastSpell(predicate),
                    GameEvent::SpellCast {
                        object_id: object,
                        caster,
                        ..
                    },
                ) if *caster == trigger.controller
                    && self.object_matches_predicate(
                        *object,
                        predicate,
                        Asker::Source(trigger.source_object()),
                    ) =>
                {
                    fired.push(FiredDelayedTrigger::simple(
                        trigger.clone(),
                        Some(Target::StackSpell(*object)),
                        Some(*caster),
                    ));
                }
                (DelayedTriggerEvent::Whenever(condition), _) => {
                    let source_object = trigger.source_object();
                    let Some((leaf, _once)) = self.match_trigger_wrappers(
                        condition,
                        Some(event),
                        source_object,
                        trigger.controller,
                    ) else {
                        continue;
                    };
                    let effects = trigger.effects.effects();
                    let reads_triggering = effects
                        .iter()
                        .any(|effect| effect.reads(ContextRead::TriggeringObject));
                    let reads_remembered = effects
                        .iter()
                        .any(|effect| effect.reads(ContextRead::Remembered));
                    self.collect_occurrences(
                        leaf,
                        event,
                        source_object,
                        trigger.controller,
                        false,
                        |member| {
                            fired.push(FiredDelayedTrigger {
                                trigger: trigger.clone(),
                                context: self.trigger_context(reads_triggering, &member, event),
                                remembered: self.member_remembered(&member, reads_remembered),
                                player: self.event_player(leaf, event, &member),
                                amount: event_amount(event, &member),
                            });
                        },
                    );
                }
                _ => continue,
            }
            if fired.len() == before {
                continue;
            }
            if trigger.frequency == DelayedFrequency::Once {
                spent.push(index);
            }
        }
        for index in spent.into_iter().rev() {
            self.state.delayed_triggers_mut().remove(index);
        }
        for FiredDelayedTrigger {
            trigger,
            context,
            remembered,
            player,
            amount,
        } in fired
        {
            let pending = self.fire_delayed_trigger(&trigger, context, player);
            pending.remembered.extend(remembered);
            pending.triggering_amount = amount;
        }
    }

    /// Put a delayed trigger's occurrence in the waiting list.
    pub(crate) fn fire_delayed_trigger(
        &mut self,
        trigger: &DelayedTrigger,
        context: Option<Target>,
        player: Option<PlayerId>,
    ) -> &mut PendingTrigger {
        let pending = self.enqueue_inline_trigger(
            trigger.source_identity,
            trigger.controller,
            trigger.effects.effects().to_vec(),
            context,
        );
        pending.player = player;
        pending.remembered = trigger.remembered.clone();
        pending.program = true;
        pending
    }

    /// A fresh identity for the trigger occurrence about to be enqueued.
    fn next_trigger_id(&mut self) -> TriggerId {
        let id = TriggerId(self.state.trigger_enqueue_counter);
        *self.state.trigger_enqueue_counter_mut() =
            id.0.checked_add(1)
                .expect("trigger occurrence identity exhausted");
        id
    }

    /// Put an occurrence with inline effects (no `Object::abilities` entry to
    /// reference: a delayed, reflexive or granted ability) in the
    /// waiting list, with its source's last known information when that was
    /// a battlefield object.
    pub(crate) fn enqueue_inline_trigger(
        &mut self,
        source: AbilitySource,
        controller: PlayerId,
        effects: Vec<Effect>,
        context: Option<Target>,
    ) -> &mut PendingTrigger {
        let source_lki = source.reference().and_then(|object| {
            self.object_lki(object)
                .cloned()
                .or_else(|| self.snapshot_current_permanent(object))
        });
        let id = self.next_trigger_id();
        self.state.pending_triggers_mut().push(PendingTrigger {
            source_lki,
            context,
            inline_effects: Some(effects),
            ..PendingTrigger::new(id, controller, source, 0)
        });
        self.state
            .pending_triggers_mut()
            .last_mut()
            .expect("enqueued trigger")
    }

    /// Whether any source watches for a game state (CR 603.8), so the order
    /// in which a cost's parts are paid can matter.
    pub(crate) fn has_state_triggers(&self) -> bool {
        self.trigger_index().has_state_triggers
    }

    /// CR 603.8: state triggers of battlefield sources whose state holds,
    /// unless that exact source's occurrence is still waiting or on the
    /// stack (a resolving ability stays there until it finishes, CR 608.2n).
    /// Checked whenever a player would receive priority and after each
    /// completed rules action, including inside a resolution.
    pub(crate) fn check_state_triggers(&mut self) {
        if self.open_actions > 0 {
            return;
        }
        let index = self.trigger_index();
        if !index.has_state_triggers {
            return;
        }
        // Snapshot only the permanents whose state could hold: most checks
        // follow a draw or a batch that left every watched state false.
        let sources: Vec<TriggerSourceSnapshot> = index
            .sources
            .iter()
            .filter(|entry| {
                entry.kinds.intersects(EventKinds::STATE_TRIGGER)
                    && (entry.zone_controller.is_some()
                        || self.state_trigger_may_hold(entry.object))
            })
            .map(|entry| self.source_snapshot(entry))
            .collect();
        if sources.is_empty() {
            return;
        }
        let fired = self.firing_state_triggers(&sources);
        self.enqueue_fired(fired, None);
    }

    /// Perform one complete rules action (a draw, a discard of several cards,
    /// a bulk move) whose member events state triggers must not see one at
    /// a time, then check them once (CR 603.8). `action` never suspends.
    pub(crate) fn as_one_action<R>(&mut self, action: impl FnOnce(&mut Self) -> R) -> R {
        self.open_actions += 1;
        let result = action(self);
        self.open_actions -= 1;
        self.check_state_triggers();
        result
    }

    /// Whether any active state trigger of this permanent has a leaf state
    /// that holds now. A necessary condition for `firing_state_triggers`
    /// (wrappers, waiting occurrences and intervening ifs only narrow it),
    /// read from the live permanent without building its snapshot.
    fn state_trigger_may_hold(&self, object: ObjectId) -> bool {
        let Ok(permanent_id) = self.lookup_current_permanent(object) else {
            return false;
        };
        let permanent = self.state.permanents[permanent_id]
            .as_ref()
            .expect("current permanent");
        self.characteristics(permanent_id)
            .triggered_abilities
            .iter()
            .any(|trigger| {
                let Ability::Triggered { condition, .. } = &trigger.ability;
                self.state_leaf_holds(
                    condition.leaf(),
                    permanent.controller,
                    object,
                    Some(&permanent.counters),
                ) == Some(true)
            })
    }

    /// Whether a state trigger's state holds for `object` (CR 603.8), or
    /// `None` when `leaf` is not a state. `counters` are the source's, absent
    /// for a source with no permanent record (no counters at all).
    fn state_leaf_holds(
        &self,
        leaf: &TriggerCondition,
        controller: PlayerId,
        object: ObjectId,
        counters: Option<&crate::state::permanent::Counters>,
    ) -> Option<bool> {
        match leaf {
            TriggerCondition::NoCounters { kind } => {
                Some(counters.is_none_or(|counters| counters.get(*kind) == 0))
            }
            TriggerCondition::State(condition) => {
                Some(self.condition_holds(condition, controller, None, Some(object), None))
            }
            _ => None,
        }
    }

    /// All occurrences waiting to join the stack, including the group being ordered.
    pub(crate) fn unplaced_triggers(&self) -> impl Iterator<Item = &PendingTrigger> {
        let placing = self
            .state
            .trigger_placement
            .as_deref()
            .into_iter()
            .flat_map(|placement| placement.remaining.iter().chain(placement.placing.as_ref()));
        self.state.pending_triggers.iter().chain(placing)
    }

    /// CR 603.8: a state trigger doesn't trigger again while its occurrence
    /// from that exact source waits to be put on the stack or is on it. The
    /// ability is the printed one of that face (another face's ability at
    /// the same index is a different ability) or the one in that slot of its
    /// acquiring effect; a copy of the occurrence (CR 707.10) is not it.
    fn state_trigger_waiting(
        &self,
        source: &TriggerSourceSnapshot,
        origin: TriggerAbility,
    ) -> bool {
        let same = |object: Option<ObjectId>,
                    definition: CardDefId,
                    index: usize,
                    inline: bool,
                    acquired: Option<crate::state::ability::GrantKey>| {
            object == Some(source.object)
                && match origin {
                    TriggerAbility::Printed(printed) => {
                        !inline && index == printed && definition == source.definition
                    }
                    TriggerAbility::Granted(grant) => {
                        inline && acquired == grant.acquired && index == grant.ability_index
                    }
                }
        };
        self.unplaced_triggers().any(|trigger| {
            same(
                trigger.source_ref(),
                self.pending_trigger_definition(trigger),
                trigger.ability_index,
                trigger.inline_effects.is_some(),
                trigger.acquired,
            )
        }) || self.state.stack_objects.iter().any(|item| {
            matches!(item, StackObject::TriggeredAbility(trigger)
            if !trigger.copy
                && same(
                    trigger.source_ref(),
                    trigger.source_definition_id,
                    trigger.ability_index,
                    trigger.inline_effects.is_some(),
                    trigger.acquired,
                ))
        })
    }

    /// "When you cast this spell" abilities of the spell just cast; the spell
    /// is the source and its caster controls the trigger.
    fn cast_triggers(&mut self, event: &GameEvent) {
        let GameEvent::SpellCast {
            object_id: object,
            caster,
            ..
        } = event
        else {
            return;
        };
        let object = *object;
        let caster = *caster;
        let fired: Vec<Vec<Effect>> = self.state[object]
            .abilities
            .iter()
            .filter(|ability| {
                let Ability::Triggered { condition, .. } = ability;
                *condition == TriggerCondition::YouCastThis
                    && self.trigger_condition_functions(object, condition)
            })
            .map(|ability| ability.effects().to_vec())
            .collect();
        let source = AbilitySource::new(object, self.state.live(object));
        for effects in fired {
            self.enqueue_inline_trigger(source, caster, effects, None);
        }
        let Some(spell) = self.spell_on_stack(object) else {
            return;
        };
        let replicated = if self.state[object].replicate().is_some() {
            spell.x
        } else {
            0
        };
        // "When that mana is spent to cast [a spell], copy that spell": one
        // trigger of the object that made each such unit.
        let copy_sources: Vec<_> = spell.spent.copy_triggers().flatten().collect();
        for origin in copy_sources {
            self.enqueue_inline_trigger(
                AbilitySource::new(origin.object, Some(origin.object)),
                caster,
                vec![Effect::CopyTriggeringObject],
                Some(Target::StackSpell(object)),
            );
        }
        // CR 702.56a: replicate copies the spell once per payment, each copy
        // with a chance to choose new targets.
        if replicated > 0 {
            let copies = Effect::Repeat {
                count: i32::from(replicated).into(),
                effect: Box::new(Effect::CopyTriggeringObject),
            };
            self.enqueue_inline_trigger(
                source,
                caster,
                vec![copies],
                Some(Target::StackSpell(object)),
            );
        }
    }

    /// Abilities that function from their owner's graveyard (CR 113.6k):
    /// the exact graveyard object is the source, and its owner controls it.
    fn graveyard_triggers(&mut self, event: &GameEvent) {
        let mut fired = Vec::new();
        for owner in [PlayerId(0), PlayerId(1)] {
            for &object in self
                .state
                .zones
                .zone_objects(ZoneType::Graveyard, owner)
                .iter()
            {
                for (ability_index, ability) in self.state[object].abilities.iter().enumerate() {
                    let Ability::Triggered {
                        condition,
                        intervening_if,
                        ..
                    } = ability;
                    if !functions_from_graveyard(condition)
                        || !self.trigger_condition_functions(object, condition)
                    {
                        continue;
                    }
                    let Some((leaf, once)) =
                        self.match_trigger_wrappers(condition, Some(event), object, owner)
                    else {
                        continue;
                    };
                    let key = (object, self.state[object].definition_id, ability_index);
                    let source_present = !matches!(
                        event,
                        GameEvent::CardMoved { object_id, .. } if *object_id == object
                    );
                    if !(once
                        && self
                            .state
                            .turn
                            .ability_triggers_this_turn
                            .contains_key(&key))
                        && self.trigger_condition_fires(leaf, object, owner, source_present, event)
                        && intervening_if.as_ref().is_none_or(|condition| {
                            self.check_intervening_if(condition, owner, object, None)
                        })
                    {
                        fired.push((object, ability_index, owner, once.then_some(key)));
                    }
                }
            }
        }
        for (object, ability_index, owner, key) in fired {
            if let Some(key) = key {
                self.spend_once_each_turn(key);
            }
            let source_ref = self.state.live(object);
            let id = self.next_trigger_id();
            self.state.pending_triggers_mut().push(PendingTrigger::new(
                id,
                owner,
                AbilitySource::new(object, source_ref),
                ability_index,
            ));
        }
    }

    /// Without a listed spend, a float still matters if it has an additional
    /// cost or effect, or its tap fires a battlefield trigger. Inspect only
    /// already legal activations and use the live event's trigger matching.
    pub(crate) fn usable_floats_without_spend(&self, player: PlayerId, floats: &mut Vec<Action>) {
        let listeners = self.indexed_sources(EventKinds::of(EventKind::PermanentTapped));
        if !listeners.is_empty() {
            self.append_mana_floats(player, floats);
        }
        floats.retain(|action| {
            let permanent = match *action {
                Action::TapForMana { permanent, .. } => permanent,
                Action::ActivateAbility {
                    permanent,
                    ability_index,
                    ..
                } => {
                    let view = self.characteristics(permanent);
                    let ability = &view.activated_abilities[ability_index];
                    if ability.mana_activation_has_side_effects() {
                        return true;
                    }
                    if !ability.tap_source {
                        return false;
                    }
                    permanent
                }
                _ => unreachable!("only mana production is appended after passing priority"),
            };
            !listeners.is_empty()
                && !self
                    .firing_triggers(
                        &GameEvent::PermanentTapped {
                            permanent,
                            for_mana: true,
                        },
                        &listeners,
                    )
                    .is_empty()
        });
    }

    /// The sources whose abilities can see a battlefield departure or a
    /// sacrifice, as they exist before the event: the indexed permanents with a
    /// printed or granted ability of those kinds, including a departing
    /// object's own, so leave-the-battlefield abilities look back in time
    /// (CR 603.6c, 603.10a).
    pub(crate) fn snapshot_trigger_sources(&self) -> Vec<TriggerSourceSnapshot> {
        self.indexed_sources(
            EventKinds::of(EventKind::CardMoved) | EventKinds::of(EventKind::PermanentSacrificed),
        )
    }

    /// Current snapshots of the indexed objects with an ability of any of
    /// `kinds`, in object order.
    fn indexed_sources(&self, kinds: EventKinds) -> Vec<TriggerSourceSnapshot> {
        let index = self.trigger_index();
        index
            .sources
            .iter()
            .filter(|entry| entry.kinds.intersects(kinds))
            .map(|entry| self.source_snapshot(entry))
            .collect()
    }

    fn source_snapshot(&self, entry: &TriggerSourceEntry) -> TriggerSourceSnapshot {
        match entry.zone_controller {
            Some(controller) => TriggerSourceSnapshot {
                object: entry.object,
                controller,
                definition: self.state[entry.object].definition_id,
                lki: None,
            },
            None => self
                .snapshot_current_permanent(entry.object)
                .expect("indexed permanent")
                .into(),
        }
    }

    /// Trigger candidates at the current source and characteristic revisions.
    /// Layered grants/conditions can change the event kinds without a zone move.
    fn trigger_index(&self) -> Arc<TriggerIndex> {
        let revisions = self.state.revisions();
        let cached = self
            .derived
            .borrow_mut()
            .at(revisions)
            .trigger_index
            .clone();
        if let Some(index) = cached {
            debug_assert_eq!(*index, self.build_trigger_index(), "stale trigger index");
            return index;
        }
        let index = Arc::new(self.build_trigger_index());
        self.derived.borrow_mut().at(revisions).trigger_index = Some(index.clone());
        index
    }

    fn build_trigger_index(&self) -> TriggerIndex {
        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.trigger_indexes += 1);
        let mut sources: Vec<TriggerSourceEntry> = self.with_layer_board(|board| {
            board
                .iter()
                .filter_map(|(id, view)| {
                    if !self.permanent_abilities_function(id) {
                        return None;
                    }
                    let permanent = self.state.permanents[id].as_ref().unwrap();
                    let object = permanent.object;
                    Some(TriggerSourceEntry {
                        object,
                        zone_controller: None,
                        kinds: view.triggered_abilities.iter().fold(
                            EventKinds::NONE,
                            |kinds, grant| {
                                let Ability::Triggered { condition, .. } = &grant.ability;
                                if self.trigger_condition_functions(object, condition) {
                                    kinds | condition_event_kinds(condition)
                                } else {
                                    kinds
                                }
                            },
                        ),
                    })
                })
                .collect()
        });
        sources.extend(
            self.functioning_command_objects(None)
                .map(|(controller, object)| {
                    let kinds = self.state[object].abilities.iter().fold(
                        EventKinds::NONE,
                        |kinds, ability| {
                            let Ability::Triggered { condition, .. } = ability;
                            if self.trigger_condition_functions(object, condition) {
                                kinds | condition_event_kinds(condition)
                            } else {
                                kinds
                            }
                        },
                    );
                    TriggerSourceEntry {
                        object,
                        kinds,
                        zone_controller: Some(controller),
                    }
                }),
        );
        for owner in [PlayerId(0), PlayerId(1)] {
            sources.extend(
                self.state
                    .zones
                    .zone_objects(ZoneType::Graveyard, owner)
                    .iter()
                    .filter(|&&object| {
                        self.state[object].abilities.iter().any(|ability| {
                            let Ability::Triggered { condition, .. } = ability;
                            functions_from_graveyard(condition)
                                && is_state_leaf(condition.leaf())
                                && self.trigger_condition_functions(object, condition)
                        })
                    })
                    .map(|&object| TriggerSourceEntry {
                        object,
                        kinds: EventKinds::STATE_TRIGGER,
                        zone_controller: Some(owner),
                    }),
            );
        }
        // Object order (a battlefield card has one current object, so its
        // entity orders it): the order the fired triggers are numbered in.
        sources.sort_by_key(|entry| entry.object);
        let has_state_triggers = sources
            .iter()
            .any(|entry| entry.kinds.intersects(EventKinds::STATE_TRIGGER));
        TriggerIndex {
            sources,
            has_state_triggers,
        }
    }

    /// The sources whose abilities can see `event`: the indexed permanents
    /// with a printed or grantable ability of its kind (the same facts
    /// `snapshot_trigger_sources` reads, less sources nothing could fire
    /// for), plus a moved card's last battlefield object.
    fn trigger_ability_sources(&self, event: &GameEvent) -> Vec<TriggerSourceSnapshot> {
        let mut sources = self.indexed_sources(EventKinds::of(event.kind()));
        if let GameEvent::CardCycled { object, player } = event {
            if let Ok(card) = self.state.object(*object) {
                if card.abilities.iter().any(|ability| {
                    let Ability::Triggered { condition, .. } = ability;
                    matches!(condition.leaf(), TriggerCondition::YouCycleThis)
                }) {
                    sources.push(TriggerSourceSnapshot {
                        object: *object,
                        controller: *player,
                        definition: card.definition_id,
                        lki: None,
                    });
                }
            }
        }

        if let GameEvent::CardMoved {
            from: Some(ZoneType::Battlefield),
            ..
        } = event
        {
            if let Some(lki) = event
                .departed_object()
                .and_then(|object| self.object_lki(object))
            {
                if let Err(index) =
                    sources.binary_search_by_key(&lki.object, |source| source.object)
                {
                    sources.insert(index, lki.clone().into());
                }
            }
        }

        sources
    }

    /// Peel and test wrappers at event time, retaining the leaf's cardinality
    /// and bindings. A state trigger has no `event`, so event wrappers fail.
    fn match_trigger_wrappers<'a>(
        &self,
        mut condition: &'a TriggerCondition,
        event: Option<&GameEvent>,
        object: ObjectId,
        controller: PlayerId,
    ) -> Option<(&'a TriggerCondition, bool)> {
        let mut once = false;
        let permanent = || {
            self.state
                .permanent_of(object)
                .and_then(|id| self.state.permanents[id].as_ref())
        };
        loop {
            let (inner, enabled) = match condition {
                TriggerCondition::WasCast { condition } => (
                    condition,
                    self.state
                        .spell_entry(object)
                        .is_some_and(|entry| entry.payment.is_some()),
                ),
                TriggerCondition::FromZone { zone, condition } => (
                    condition,
                    event.is_some_and(|event| self.event_origin(event) == Some(*zone)),
                ),
                TriggerCondition::Prepared { condition } => (
                    condition,
                    matches!(event, Some(GameEvent::SpellCast { object_id, .. })
                        if self.spell_on_stack(*object_id).is_some_and(|spell| spell.from_prepared)),
                ),
                TriggerCondition::WhileSourceAttacking { condition } => {
                    (condition, permanent().is_some_and(|p| p.attacking))
                }
                TriggerCondition::ActiveIf {
                    active_if,
                    condition,
                } => (
                    condition,
                    self.check_intervening_if(active_if, controller, object, None),
                ),
                TriggerCondition::OnceEachTurn { condition } => {
                    once = true;
                    (condition, true)
                }
                // Where the ability functions is decided by the caller
                // (`functions_from_graveyard`).
                TriggerCondition::InGraveyard { condition } => (condition, true),
                leaf => {
                    debug_assert!(
                        leaf.inner().is_none(),
                        "unhandled trigger wrapper: {leaf:?}"
                    );
                    return Some((leaf, once));
                }
            };
            if !enabled {
                return None;
            }
            condition = inner;
        }
    }

    fn trigger_condition_fires(
        &self,
        condition: &TriggerCondition,
        source_object: ObjectId,
        source_controller: PlayerId,
        source_was_on_battlefield: bool,
        event: &GameEvent,
    ) -> bool {
        match (condition, event) {
            (TriggerCondition::Sacrificed { subject }, GameEvent::PermanentSacrificed { .. }) => {
                self.subject_matches_moved_object(
                    subject,
                    source_object,
                    source_controller,
                    source_was_on_battlefield,
                    event,
                )
            }
            (
                TriggerCondition::EntersTheBattlefield { subject }
                | TriggerCondition::Dies { subject }
                | TriggerCondition::LeavesTheBattlefield { subject },
                GameEvent::CardMoved { from, to, .. },
            ) => {
                let matches_move = match condition {
                    TriggerCondition::EntersTheBattlefield { .. } => {
                        *to == ZoneType::Battlefield && *from != Some(ZoneType::Battlefield)
                    }
                    TriggerCondition::Dies { .. } => {
                        *from == Some(ZoneType::Battlefield) && *to == ZoneType::Graveyard
                    }
                    TriggerCondition::LeavesTheBattlefield { .. } => {
                        *from == Some(ZoneType::Battlefield) && *to != ZoneType::Battlefield
                    }
                    _ => unreachable!(),
                };
                matches_move
                    && self.subject_matches_moved_object(
                        subject,
                        source_object,
                        source_controller,
                        source_was_on_battlefield,
                        event,
                    )
            }
            (
                TriggerCondition::CardsLeaveYourGraveyard,
                GameEvent::CardsLeftGraveyard { owner },
            ) => source_controller == *owner,
            (TriggerCondition::SourceDealsDamage, GameEvent::SourceDealtDamage { source, .. }) => {
                *source == source_object
            }
            (
                TriggerCondition::SourceDealsCombatDamage,
                GameEvent::SourceDealtDamage { source, combat, .. },
            ) => *combat && *source == source_object,
            (
                TriggerCondition::Expend(threshold),
                GameEvent::SpellCast {
                    caster,
                    spend_before,
                    spend_after,
                    ..
                },
            ) => {
                *caster == source_controller && spend_before < threshold && threshold <= spend_after
            }
            (TriggerCondition::YouCycleThis, GameEvent::CardCycled { object, player }) => {
                *object == source_object && *player == source_controller
            }
            // `check_state_triggers` and `cast_triggers` own these; a
            // battlefield source never fires them from an event.
            (
                TriggerCondition::NoCounters { .. }
                | TriggerCondition::State(_)
                | TriggerCondition::YouCastThis,
                _,
            ) => false,
            (
                TriggerCondition::SpellTargetsOnlyThis { predicate },
                GameEvent::SpellCast {
                    object_id: object,
                    targets,
                    ..
                },
            ) => {
                self.object_matches_predicate(*object, predicate, Asker::Source(source_object))
                    && self.state.permanent_of(source_object).is_some_and(|id| {
                        !targets.is_empty() && targets.iter().all(|t| *t == Target::Permanent(id))
                    })
            }
            (
                TriggerCondition::Attacks {
                    subject,
                    attackers: size,
                    attacked,
                    attacked_kind,
                    nth,
                    ..
                },
                GameEvent::AttackersDeclared {
                    attackers,
                    player,
                    permanent_defenders,
                },
            ) => {
                let permanent_defenders = permanent_defenders
                    .as_deref()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                size.matches(attackers.len())
                    && attackers.iter().any(|&id| {
                        self.attacker_matches(
                            subject,
                            *nth,
                            *attacked,
                            *attacked_kind,
                            source_object,
                            source_controller,
                            *player,
                            permanent_defenders,
                            id,
                        )
                    })
            }
            (
                TriggerCondition::DealsCombatDamage {
                    subject,
                    to: Some(to),
                    ..
                },
                GameEvent::CombatDamageToPlayers { hits },
            ) => hits
                .iter()
                .any(|hit| self.hit_matches(hit, subject, *to, source_object, source_controller)),
            (
                TriggerCondition::DealsCombatDamage {
                    subject, to: None, ..
                },
                GameEvent::CombatDamageTotals { dealt },
            ) => dealt.iter().any(|(dealer, _)| {
                self.subject_matches_damage_source(
                    subject,
                    source_object,
                    source_controller,
                    *dealer,
                )
            }),
            (
                TriggerCondition::BecomesTapped { subject },
                GameEvent::PermanentTapped { permanent, .. },
            )
            | (
                TriggerCondition::BecomesUntapped { subject },
                GameEvent::PermanentUntapped { permanent },
            )
            | (
                TriggerCondition::TappedForMana { subject },
                GameEvent::PermanentTapped {
                    permanent,
                    for_mana: true,
                },
            ) => self.subject_matches_permanent(
                subject,
                source_object,
                source_controller,
                *permanent,
            ),
            (
                TriggerCondition::BecomesTargeted { subject },
                GameEvent::PermanentTargeted {
                    permanent,
                    by_controller,
                    ..
                },
            ) => {
                // Ward triggers only for spells and abilities opponents
                // control (CR 702.21a).
                *by_controller != source_controller
                    && self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *permanent,
                    )
            }
            (
                TriggerCondition::YourAttackingCreatureTriggers,
                GameEvent::AbilityTriggered {
                    controller,
                    attacker: Some(attacker),
                    ..
                },
            ) => {
                *controller == source_controller
                    && self.state.permanents[*attacker]
                        .as_ref()
                        .is_some_and(|permanent| permanent.controller == source_controller)
            }
            (
                TriggerCondition::NthCounter { kind, nth },
                GameEvent::CountersPut {
                    permanent,
                    kind: put,
                    count,
                    total,
                    ..
                },
            ) if kind == put => {
                let threshold = i32::from(*nth);
                self.state.permanent_of(source_object) == Some(*permanent)
                    && total - count < threshold
                    && threshold <= *total
            }
            (
                TriggerCondition::Chapter { chapter },
                GameEvent::CountersPut {
                    permanent,
                    kind: CounterKind::Lore,
                    count,
                    total,
                    ..
                },
            ) => {
                let threshold = i32::from(*chapter);
                self.state.permanent_of(source_object) == Some(*permanent)
                    && total - count < threshold
                    && threshold <= *total
            }
            (
                TriggerCondition::PutsCounters { who, kind, on },
                GameEvent::CountersPut {
                    permanent,
                    kind: put,
                    by,
                    ..
                },
            ) => {
                put == kind
                    && who.includes(source_controller, *by)
                    && self.state.permanents[*permanent].is_some()
                    && self.permanent_matches_predicate(
                        *permanent,
                        on,
                        Asker::Source(source_object),
                    )
            }
            (
                TriggerCondition::PutsCountersOn { who, kind, subject },
                GameEvent::CountersPut {
                    permanent,
                    kind: put,
                    by,
                    ..
                },
            ) => {
                put == kind
                    && who.includes(source_controller, *by)
                    && self.state.permanents[*permanent].is_some()
                    && self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *permanent,
                    )
            }
            (
                TriggerCondition::Casts {
                    who,
                    predicate,
                    nth,
                    targets: filter,
                },
                GameEvent::SpellCast {
                    object_id: object,
                    caster,
                    targets,
                    ..
                },
            ) => {
                let caster = *caster;
                who.includes(source_controller, caster)
                    && self.object_matches_predicate(
                        *object,
                        predicate,
                        Asker::Source(source_object),
                    )
                    && match filter {
                        SpellTargetFilter::Any => true,
                        SpellTargetFilter::TargetsThis => {
                            let this = self.state.permanent_of(source_object);
                            this.is_some_and(|id| targets.contains(&Target::Permanent(id)))
                        }
                    }
                    && nth.is_none_or(|n| {
                        self.state.turn.casts_before(caster, *object).map(|before| {
                            before
                                .iter()
                                .filter(|&&cast| {
                                    self.recorded_cast_matches_predicate(
                                        cast,
                                        predicate,
                                        Asker::Source(source_object),
                                    )
                                })
                                .count()
                        }) == Some(n as usize - 1)
                    })
            }
            (
                TriggerCondition::GainsLife { who, nth },
                GameEvent::LifeChanged {
                    player,
                    gain_ordinal,
                    ..
                },
            ) => {
                *gain_ordinal > 0
                    && who.includes(source_controller, *player)
                    && nth.is_none_or(|n| n == *gain_ordinal)
            }
            (
                TriggerCondition::DealsDamage { kind, source, to },
                GameEvent::DamageDealt {
                    source: Some(damage_source),
                    target,
                    combat,
                    ..
                },
            ) => {
                kind.includes(*combat)
                    && match (to, target) {
                        (DamageRecipientFilter::Any, _) => true,
                        (DamageRecipientFilter::Player(actor), DamageTarget::Player(player)) => {
                            actor.includes(source_controller, *player)
                        }
                        (DamageRecipientFilter::Player(_), _) => false,
                    }
                    && self.subject_matches_damage_source(
                        source,
                        source_object,
                        source_controller,
                        *damage_source,
                    )
            }
            (
                TriggerCondition::LosesLife { who },
                GameEvent::LifeChanged {
                    player, old, new, ..
                },
            ) => new < old && who.includes(source_controller, *player),
            (
                TriggerCondition::Draws { who, nth },
                GameEvent::CardDrawn {
                    player,
                    nth_this_turn,
                },
            ) => {
                who.includes(source_controller, *player) && nth.is_none_or(|n| n == *nth_this_turn)
            }
            (
                TriggerCondition::ActivatesLoyaltyAbility {
                    who,
                    min_counters_removed,
                },
                GameEvent::LoyaltyAbilityActivated {
                    player,
                    counters_removed,
                    ..
                },
            ) => {
                who.includes(source_controller, *player) && counters_removed >= min_counters_removed
            }
            (
                TriggerCondition::BeginningOf { step, whose },
                GameEvent::StepStarted { step: started },
            ) => {
                turn_step(*started) == Some(*step)
                    && whose.includes(source_controller, self.active_player())
            }
            (TriggerCondition::Performs { who, any_of }, _) => {
                performed_action(event).is_some_and(|(player, action)| {
                    who.includes(source_controller, player) && any_of.contains(&action)
                })
            }
            (
                TriggerCondition::PutIntoGraveyard {
                    whose,
                    predicate,
                    except_from,
                },
                GameEvent::CardMoved {
                    object_id: object,
                    from,
                    to: ZoneType::Graveyard,
                    ..
                },
            ) => {
                let moved = &self.state[*object];
                except_from.is_none_or(|zone| *from != Some(zone))
                    && moved.is_card()
                    && whose.includes(source_controller, moved.owner)
                    && self.object_matches_predicate(
                        *object,
                        predicate,
                        Asker::Source(source_object),
                    )
            }
            _ => false,
        }
    }

    /// The zone a cast spell was cast from, or a moved card came from.
    fn event_origin(&self, event: &GameEvent) -> Option<ZoneType> {
        match event {
            GameEvent::SpellCast { object_id, .. } => {
                self.spell_on_stack(*object_id).map(|spell| spell.cast_from)
            }
            GameEvent::CardMoved { from, .. } => *from,
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn attacker_matches(
        &self,
        subject: &TriggerSubject,
        nth: Option<u32>,
        attacked: Actor,
        attacked_kind: AttackedKind,
        source: ObjectId,
        controller: PlayerId,
        active: PlayerId,
        permanent_defenders: &[(PermanentId, crate::flow::combat::AttackTarget)],
        attacker: PermanentId,
    ) -> bool {
        let defender = self.next_player(active);
        attacked.includes(controller, defender)
            && (attacked_kind == AttackedKind::PlayerOrPlaneswalker
                || !permanent_defenders.iter().any(|(a, _)| *a == attacker))
            && nth.is_none_or(|ordinal| {
                self.permanent_object(attacker)
                    .is_some_and(|object| self.state.turn.attack_count(object) == ordinal)
            })
            && self.subject_matches_permanent(subject, source, controller, attacker)
    }

    fn hit_matches(
        &self,
        hit: &CombatPlayerHit,
        subject: &TriggerSubject,
        to: Actor,
        source: ObjectId,
        controller: PlayerId,
    ) -> bool {
        to.includes(controller, hit.recipient)
            && self
                .state
                .permanent_of(hit.source)
                .is_some_and(|id| self.subject_matches_permanent(subject, source, controller, id))
    }

    fn subject_matches_moved_object(
        &self,
        subject: &TriggerSubject,
        source_object: ObjectId,
        source_controller: PlayerId,
        source_was_on_battlefield: bool,
        event: &GameEvent,
    ) -> bool {
        let (moved_object, moved_controller) = match event {
            GameEvent::CardMoved {
                object_id,
                controller,
                ..
            } => (*object_id, *controller),
            GameEvent::PermanentSacrificed {
                object_id,
                controller,
            } => (*object_id, *controller),
            _ => return false,
        };
        let departed = event.departed_object();
        let lki = departed.and_then(|object| self.object_lki(object));
        // The source is the moved object as it entered, or as it was before
        // it left (CR 603.10a looks back to the departed object).
        let is_source = moved_object == source_object || departed == Some(source_object);
        match subject {
            TriggerSubject::CreatureDamagedByThis => {
                let object = departed.unwrap_or(moved_object);
                source_was_on_battlefield
                    && self.state.turn.damage_pairs.contains(source_object, object)
                    && lki.map_or_else(
                        || {
                            self.lookup_current_permanent(object)
                                .is_ok_and(|id| self.characteristics(id).is_creature())
                        },
                        |lki| lki.was_creature(),
                    )
            }
            TriggerSubject::ThisOr(other) => {
                is_source
                    || self.subject_matches_moved_object(
                        other,
                        source_object,
                        source_controller,
                        source_was_on_battlefield,
                        event,
                    )
            }
            TriggerSubject::This => is_source,
            TriggerSubject::Matching {
                controlled_by,
                predicate,
                another,
            } => {
                source_was_on_battlefield
                    && controlled_by.includes(source_controller, moved_controller)
                    && !(*another && is_source)
                    && lki.map_or_else(
                        || {
                            self.object_matches_predicate(
                                moved_object,
                                predicate,
                                Asker::Source(source_object),
                            )
                        },
                        |lki| {
                            self.lki_matches_predicate(lki, predicate, Asker::Source(source_object))
                        },
                    )
            }
            // The Aura is still attached to the departed object as the
            // event is matched (CR 603.10a).
            TriggerSubject::Attached => self
                .state
                .permanent_of(source_object)
                .and_then(|aura| self.state.permanents[aura].as_ref())
                .and_then(|aura| aura.attached_to)
                .or_else(|| self.object_lki(source_object)?.attached_to)
                .is_some_and(|attached| {
                    Some(attached) == departed && self.state.object_lki.contains(attached)
                }),
        }
    }

    /// Whether the object that dealt damage is `subject`, as it is or last
    /// was: a live permanent, a departed one's last known information, or a
    /// spell on or off the stack. Its controller is
    /// [`Game::source_controller`]'s, so a stolen spell's damage is its
    /// controller's.
    fn subject_matches_damage_source(
        &self,
        subject: &TriggerSubject,
        source_object: ObjectId,
        source_controller: PlayerId,
        damage_source: ObjectId,
    ) -> bool {
        match subject {
            TriggerSubject::ThisOr(other) => {
                damage_source == source_object
                    || self.subject_matches_damage_source(
                        other,
                        source_object,
                        source_controller,
                        damage_source,
                    )
            }
            TriggerSubject::This => damage_source == source_object,
            TriggerSubject::Matching {
                controlled_by,
                predicate,
                another,
            } => {
                !(*another && damage_source == source_object)
                    && self
                        .source_controller(damage_source)
                        .is_some_and(|controller| {
                            controlled_by.includes(source_controller, controller)
                        })
                    && if let Some(permanent) = self.state.permanent_of(damage_source) {
                        self.permanent_matches_predicate(
                            permanent,
                            predicate,
                            Asker::Source(source_object),
                        )
                    } else if let Some(lki) = self.object_lki(damage_source) {
                        self.lki_matches_predicate(lki, predicate, Asker::Source(source_object))
                    } else {
                        self.spell_matches_predicate(
                            damage_source,
                            predicate,
                            Asker::Source(source_object),
                        )
                    }
            }
            TriggerSubject::Attached | TriggerSubject::CreatureDamagedByThis => self
                .state
                .permanent_of(damage_source)
                .is_some_and(|permanent| {
                    self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        permanent,
                    )
                }),
        }
    }

    fn subject_matches_permanent(
        &self,
        subject: &TriggerSubject,
        source_object: ObjectId,
        source_controller: PlayerId,
        permanent_id: PermanentId,
    ) -> bool {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return false;
        };
        match subject {
            TriggerSubject::CreatureDamagedByThis => {
                self.state
                    .turn
                    .damage_pairs
                    .contains(source_object, permanent.object)
                    && self.characteristics(permanent_id).is_creature()
            }
            TriggerSubject::ThisOr(other) => {
                permanent.object == source_object
                    || self.subject_matches_permanent(
                        other,
                        source_object,
                        source_controller,
                        permanent_id,
                    )
            }
            TriggerSubject::This => permanent.object == source_object,
            TriggerSubject::Attached => {
                self.state
                    .permanent_of(source_object)
                    .and_then(|source| self.attached_permanent(source))
                    == Some(permanent_id)
            }
            TriggerSubject::Matching {
                controlled_by,
                predicate,
                another,
            } => {
                controlled_by.includes(source_controller, permanent.controller)
                    && !(*another && permanent.object == source_object)
                    && self.permanent_matches_predicate(
                        permanent_id,
                        predicate,
                        Asker::Source(source_object),
                    )
            }
        }
    }
}

/// The single chosen mode of a pending trigger once its modes are chosen.
pub(crate) fn pending_trigger_mode(trigger: &PendingTrigger) -> Option<usize> {
    match (trigger.chosen_modes.as_slice(), trigger.modes_chosen) {
        ([mode], true) => Some(*mode),
        _ => None,
    }
}

#[cfg(test)]
#[path = "target_authority_tests.rs"]
mod target_authority_tests;

/// Whether a clause targets an ability, which placement itself can supply.
fn targets_an_ability(requirement: &TargetRequirement) -> bool {
    matches!(
        requirement.spec,
        TargetSpec::Ability | TargetSpec::SpellOrAbilityWithSingleTarget
    )
}

/// `trigger` with its current clause finished.
fn next_clause(trigger: &PendingTrigger) -> PendingTrigger {
    let mut next = trigger.clone();
    next.requirement_index += 1;
    next
}

/// `trigger` with `target` chosen for its current clause, which completes at
/// its maximum (as `Game::choose_trigger_target`).
fn with_trigger_target(
    trigger: &PendingTrigger,
    requirement: &TargetRequirement,
    target: Target,
) -> PendingTrigger {
    let mut next = trigger.clone();
    next.targets.push(target);
    next.target_req_indices.push(next.requirement_index);
    if next.clause_targets().count() >= requirement.max {
        next.requirement_index += 1;
    }
    next
}
