// triggers.rs
// Triggered ability processing: event handling, trigger matching, and target selection.

use super::modes::ModeSelection;
use crate::state::ability::Modes;
use std::{collections::BTreeSet, sync::Arc};

use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind, AgentError},
    cards::content_pack::default_content_pack,
    flow::{
        combat::AttackTarget,
        event::{CombatPlayerHit, DamageTarget, EventKind, GameEvent},
        functioning_abilities::trigger_functions_in_hand,
        game::{Game, GameState},
        statics::Asker,
        trigger::{
            DelayedTrigger, DelayedTriggerEvent, PendingTrigger, TriggerId, TriggerPlacement,
        },
        turn::{Bending, StepKind},
    },
    state::{
        ability::{
            effect_target_requirements, Ability, AbilitySet, Actor, AttackSize, AttackedKind,
            ContextRead, DamageRecipientFilter, DelayedFrequency, Effect, EffectiveTrigger,
            GrantKey, KeywordAction, LinkedAbilitySource, Per, SpellTargetFilter,
            SpellTargetQuantifier, TargetRelation, TargetRequirement, TargetSpec, TriggerCondition,
            TriggerRule, TriggerSubject, TurnStep,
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
    ability: TriggerAbility,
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

/// A slot in the source's printed abilities or its ordered list of grants.
#[derive(Clone, Copy)]
enum TriggerAbility {
    Printed(usize),
    Granted(usize),
}

fn trigger_abilities<'a>(
    printed: &'a [Ability],
    granted: &'a [EffectiveTrigger],
) -> impl Iterator<Item = (TriggerAbility, &'a Ability)> {
    printed
        .iter()
        .enumerate()
        .map(|(index, ability)| (TriggerAbility::Printed(index), ability))
        .chain(
            granted
                .iter()
                .enumerate()
                .map(|(slot, grant)| (TriggerAbility::Granted(slot), &grant.ability)),
        )
}

impl PendingTrigger {
    fn with_grant(mut self, grant: &EffectiveTrigger) -> Self {
        let rule = grant.ability.trigger_rule();
        self.inline_effects = Some(rule.effects.to_vec());
        self.intervening_if = rule.intervening_if.cloned().map(Box::new);
        self.acquired = grant.acquired;
        self.program = grant.program;
        self
    }
}

/// The event of the acquired ability an inline occurrence came from, so its
/// text names what it triggers on rather than reading as a delayed ability.
pub(crate) fn granted_event(
    lki: Option<&crate::state::game_object::ObjectLki>,
    acquired: Option<GrantKey>,
    ability_index: usize,
) -> Option<&TriggerCondition> {
    let Ability::Triggered { condition, .. } =
        &lki?.granted_trigger(acquired, ability_index)?.ability;
    Some(condition)
}

/// The object whose trigger is matched against an event: its controller,
/// whether it was present for the event, and the ability set the trigger
/// belongs to (CR 607.5), when it has one a linked exile could share.
#[derive(Clone, Copy)]
struct TriggerOwner {
    object: ObjectId,
    controller: PlayerId,
    present: bool,
    set: Option<AbilitySet>,
}

/// The event member bound by a per-object ability, or the matching members
/// of a batch event ("one or more"): attackers, or moved cards.
#[derive(Clone)]
enum TriggerMember {
    Event,
    Combatant(PermanentId),
    /// A declared attacker of an exactly-sized attack, with the others
    /// declared beside it ("that creature" of "if you attacked with exactly
    /// one other creature", CR 508.1). A creature put onto the battlefield
    /// attacking later was never declared (CR 508.4).
    AttackerWith(PermanentId, Vec<PermanentId>),
    AttackBatch(Vec<PermanentId>),
    Cards(Vec<ObjectId>),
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
    pub(crate) lki: Option<Arc<ObjectLki>>,
    /// A card discarded from hand: only its abilities that function in a
    /// hand see the discard (CR 113.6m, 603.10a).
    #[serde(skip)]
    discarded: bool,
}

impl TriggerSourceSnapshot {
    fn granted_abilities(&self) -> &[EffectiveTrigger] {
        self.lki.as_ref().map_or(&[], |lki| &lki.granted_abilities)
    }
}

impl From<ObjectLki> for TriggerSourceSnapshot {
    fn from(lki: ObjectLki) -> Self {
        Self {
            object: lki.object,
            controller: lki.controller,
            definition: lki.definition_id,
            lki: Some(Arc::new(lki)),
            discarded: false,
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
        TriggerCondition::AnyOf(alternatives) => alternatives
            .iter()
            .fold(EventKinds::NONE, |kinds, alternative| {
                kinds | condition_event_kinds(alternative)
            }),
        TriggerCondition::Sacrificed { .. } | TriggerCondition::Exploits { .. } => {
            EventKinds::of(EventKind::PermanentSacrificed)
        }
        TriggerCondition::Casts { .. }
        | TriggerCondition::Expend(_)
        | TriggerCondition::YouCastThis
        | TriggerCondition::SpellTargetsOnlyThis { .. } => EventKinds::of(EventKind::SpellCast),
        TriggerCondition::Dies {
            per: Per::Batch, ..
        } => EventKinds::of(EventKind::DeathBatch),
        TriggerCondition::EntersTheBattlefield { .. }
        | TriggerCondition::Dies { .. }
        | TriggerCondition::LeavesTheBattlefield { .. } => EventKinds::of(EventKind::CardMoved),
        TriggerCondition::Transforms { or_enters, .. } => {
            let transforms = EventKinds::of(EventKind::PermanentTransformed);
            if *or_enters {
                transforms | EventKinds::of(EventKind::CardMoved)
            } else {
                transforms
            }
        }
        TriggerCondition::YouCycleThis => EventKinds::of(EventKind::CardCycled),
        TriggerCondition::Attacks { .. } => EventKinds::of(EventKind::AttackersDeclared),
        TriggerCondition::Crews { .. } => EventKinds::of(EventKind::Crews),
        TriggerCondition::Blocks { .. } | TriggerCondition::BecomesBlocked { .. } => {
            EventKinds::of(EventKind::BlocksAssigned)
        }
        TriggerCondition::Discards { per, .. } => EventKinds::of(match per {
            Per::Batch => EventKind::CardsDiscarded,
            Per::Object => EventKind::CardMoved,
        }),
        TriggerCondition::Performs { any_of, .. } => {
            any_of.iter().fold(EventKinds::NONE, |kinds, action| {
                kinds | EventKinds::of(keyword_action_event(*action))
            })
        }
        TriggerCondition::PutIntoGraveyard { .. } => EventKinds::of(EventKind::CardMoved),
        TriggerCondition::LeavesGraveyard { .. } => EventKinds::of(EventKind::CardsLeftGraveyard),
        TriggerCondition::SourceDealsDamage | TriggerCondition::SourceDealsCombatDamage => {
            EventKinds::of(EventKind::SourceDealtDamage)
        }
        TriggerCondition::DealsCombatDamage { to: Some(_), .. } => {
            EventKinds::of(EventKind::CombatDamageToPlayers)
        }
        TriggerCondition::DealsDamage { .. } => EventKinds::of(EventKind::DamageDealt),
        TriggerCondition::IsDealtDamage { .. } => EventKinds::of(EventKind::PermanentDealtDamage),
        TriggerCondition::PlaysExiledWithThis { .. } => EventKinds::of(EventKind::ExiledCardPlayed),
        TriggerCondition::PlaysLand { .. } => EventKinds::of(EventKind::LandPlayed),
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
        TriggerCondition::ActivatesAbility { .. } => EventKinds::of(EventKind::AbilityActivated),
        TriggerCondition::NthCounter { .. }
        | TriggerCondition::PutsCountersOn { .. }
        | TriggerCondition::Trains { .. }
        | TriggerCondition::Chapter { .. } => EventKinds::of(EventKind::CountersPut),
        TriggerCondition::LastCounterRemoved { .. } => {
            EventKinds::of(EventKind::LastCounterRemoved)
        }
        condition if condition.is_state() => EventKinds::STATE_TRIGGER,
        wrapper => unreachable!("TriggerCondition::leaf left wrapper {wrapper:?}"),
    }
}

/// The amount a fired trigger binds from its event (`EffectValue::TriggeringAmount`):
/// the damage of its own combat hit, combat total, or damage event, the life
/// a player actually lost, or the number of matching cards in a batch.
fn event_amount(event: &GameEvent, member: &TriggerMember) -> i32 {
    match (event, member) {
        (_, TriggerMember::CombatHit(hit)) => hit.amount,
        (_, TriggerMember::Cards(cards)) => cards.len() as i32,
        // "Attack with one or more creatures ... that many": the attackers
        // declared, even if some leave before resolution (CR 508.3a).
        (_, TriggerMember::AttackBatch(attackers)) => attackers.len() as i32,
        (_, TriggerMember::CombatTotal(_, total)) => *total as i32,
        (GameEvent::LifeChanged { old, new, .. }, _) if new < old => old - new,
        (GameEvent::DamageDealt { amount, .. }, _) => *amount as i32,
        (GameEvent::SourceDealtDamage { amount, .. }, _)
        | (GameEvent::PermanentDealtDamage { amount, .. }, _) => *amount,
        _ => 0,
    }
}

/// The event that reports a keyword action.
fn keyword_action_event(action: KeywordAction) -> EventKind {
    match action {
        KeywordAction::Search => EventKind::LibrarySearched,
        KeywordAction::Scry => EventKind::Scried,
        KeywordAction::Surveil => EventKind::Surveilled,
        KeywordAction::Proliferate => EventKind::Proliferated,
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
        GameEvent::Proliferated { player } => Some((*player, KeywordAction::Proliferate)),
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
pub(super) fn turn_step(step: StepKind) -> Option<TurnStep> {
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

/// An exact source and the event kinds its active abilities can see.
#[derive(Debug, PartialEq, Eq)]
struct TriggerSourceEntry {
    object: ObjectId,
    kinds: EventKinds,
    location: TriggerLocation,
}

#[derive(Debug, PartialEq, Eq)]
enum TriggerLocation {
    Battlefield(PermanentId),
    Command(PlayerId),
}

impl TriggerSourceEntry {
    fn snapshot(&self, game: &Game) -> TriggerSourceSnapshot {
        match self.location {
            TriggerLocation::Battlefield(_) => game
                .snapshot_current_permanent(self.object)
                .expect("indexed permanent")
                .into(),
            TriggerLocation::Command(controller) => TriggerSourceSnapshot {
                object: self.object,
                controller,
                definition: game.state[self.object].definition_id,
                lki: None,
                discarded: false,
            },
        }
    }
}

/// Battlefield and command-zone sources in exact object order. Layered grants
/// and losses determine each permanent’s active abilities at this revision.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct TriggerIndex {
    sources: Vec<TriggerSourceEntry>,
    kinds: EventKinds,
}

impl TriggerIndex {
    fn watches(&self, kind: EventKind) -> bool {
        self.kinds.intersects(EventKinds::of(kind))
    }

    fn sources(&self, kinds: EventKinds) -> impl Iterator<Item = &TriggerSourceEntry> {
        let sources = if self.kinds.intersects(kinds) {
            self.sources.as_slice()
        } else {
            &[]
        };
        sources
            .iter()
            .filter(move |entry| entry.kinds.intersects(kinds))
    }
}

impl GameState {
    /// All occurrences waiting to join the stack, including the group being ordered.
    pub(super) fn unplaced_triggers(&self) -> impl Iterator<Item = &PendingTrigger> {
        let placing = self
            .trigger_placement
            .as_deref()
            .into_iter()
            .flat_map(|placement| placement.remaining.iter().chain(placement.placing.as_ref()));
        self.pending_triggers.iter().chain(placing)
    }

    pub(super) fn stacked_triggers(&self) -> impl Iterator<Item = &TriggeredAbilityOnStack> {
        self.stack_objects.iter().filter_map(|object| match object {
            StackObject::TriggeredAbility(trigger) => Some(trigger),
            _ => None,
        })
    }

    pub(super) fn trigger_names_spell(&self, spell: ObjectId) -> bool {
        let context = Some(Target::StackSpell(spell));
        self.unplaced_triggers()
            .any(|trigger| trigger.context == context)
            || self
                .stacked_triggers()
                .any(|trigger| trigger.context == context)
    }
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
                event: granted_event(
                    trigger.source_lki.as_deref(),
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

    pub(super) fn placing_trigger(&self) -> Option<&PendingTrigger> {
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
        let mut requirements = rule.target_requirements(trigger.final_modes()).into_owned();
        for requirement in &mut requirements {
            requirement.min = requirement.min_for(trigger.x, trigger.kicked);
            requirement.max = self.effective_clause_max(
                requirement,
                trigger.controller,
                Some(trigger.source_object()),
                trigger.x,
                trigger.kicked,
            );
        }
        Some(requirements)
    }

    fn trigger_division_total(
        &self,
        trigger: &PendingTrigger,
        requirement: &TargetRequirement,
    ) -> Option<i32> {
        let value = requirement.division.as_ref()?;
        Some(
            self.announcement_division_total(
                value,
                trigger.controller,
                Some(trigger.source_object()),
                trigger.x,
            )
            .max(0),
        )
    }

    /// Begin dividing the placing trigger's next divided clause at or after
    /// `start` (CR 603.3d); with none left, write the shares to the trigger.
    pub(super) fn next_trigger_division(
        &mut self,
        start: usize,
        chosen: Vec<Target>,
        divisions: Vec<i32>,
    ) {
        let trigger = self.placing_trigger().expect("dividing a placing trigger");
        let requirements = self
            .trigger_requirements(trigger)
            .expect("placing trigger has a rule");
        let next = requirements
            .iter()
            .enumerate()
            .skip(start)
            .find_map(|(index, requirement)| {
                let total = self.trigger_division_total(trigger, requirement)?;
                let slots: Vec<usize> = trigger
                    .target_req_indices
                    .iter()
                    .enumerate()
                    .filter_map(|(slot, &clause)| (clause == index).then_some(slot))
                    .collect();
                (!slots.is_empty()).then_some((index, slots, total))
            });
        let Some((requirement, slots, total)) = next else {
            self.placing_trigger_mut()
                .expect("dividing a placing trigger")
                .target_divisions = divisions;
            return;
        };
        let parent = crate::flow::game::DivisionParent::Trigger {
            player: trigger.controller,
            requirement,
            chosen,
            divisions,
        };
        self.begin_division(slots, total, parent)
            .expect("a trigger division begins without validation");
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
        !chosen.clone().any(|previous| previous == target)
            && (!requirement.total_mana_value_x
                || self.target_mana_value(target)
                    + chosen
                        .clone()
                        .map(|target| self.target_mana_value(target))
                        .sum::<u32>()
                    <= x as u32)
            && requirement
                .together
                .is_none_or(|together| self.targets_hold_together(together, chosen.chain([target])))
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
    pub(super) fn relations_admit<'a, I: Iterator<Item = Target>>(
        &self,
        requirements: &'a [TargetRequirement],
        clause: usize,
        target: Target,
        chosen: impl Iterator<Item = (usize, Target)> + Clone,
        candidates: impl Fn(&'a TargetRequirement) -> I,
    ) -> bool {
        let Some(requirement) = requirements.get(clause) else {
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
                later.min > 0
                    && match later.relation {
                        Some(TargetRelation::DistinctFromEarlier) => true,
                        Some(
                            TargetRelation::AttachedToEarlier(host)
                            | TargetRelation::DifferentControllerFrom(host)
                            | TargetRelation::SameControllerAs(host)
                            | TargetRelation::OwnedByEarlier(host),
                        ) => host == clause,
                        None => false,
                    }
            })
            .all(|(index, later)| {
                candidates(later)
                    .any(|candidate| self.relation_admits(later, index, candidate, with.clone()))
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
    ) -> bool {
        let chosen = trigger
            .target_req_indices
            .iter()
            .copied()
            .zip(trigger.targets.iter().copied());
        self.relations_admit(
            requirements,
            trigger.requirement_index,
            target,
            chosen,
            |later| self.legal_clause_targets(later, trigger.controller, trigger.source_identity),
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
            || !self.trigger_relations_admit(trigger, &requirements, target)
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
                while placement.group < 4 {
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
                        break;
                    }
                    placement.group += 1;
                }
            }
            let Some(mut trigger) = placement.placing.take() else {
                *self.state.trigger_placement_mut() = None;
                return None;
            };
            // CR 700.2b: a modal trigger's mode is chosen first; with no
            // mode that has legal targets it is removed (CR 700.2a).
            if let Some(rule) = self.pending_mode_rule(&trigger) {
                match self.trigger_mode_selection(&trigger, rule) {
                    ModeSelection::Impossible => continue,
                    ModeSelection::Complete => trigger.modes_chosen = true,
                    ModeSelection::Choose(actions) => {
                        let controller = trigger.controller;
                        self.state.trigger_placement_mut().as_mut().unwrap().placing =
                            Some(trigger);
                        return Some(ActionSpace {
                            player: Some(controller),
                            kind: ActionSpaceKind::Modal,
                            actions,
                            focus: Vec::new(),
                        });
                    }
                }
            }
            let Some(requirements) = self.trigger_requirements(&trigger) else {
                continue;
            };
            while let Some(requirement) = requirements.get(trigger.requirement_index) {
                let count = trigger.clause_targets().count();
                let controller = trigger.controller;
                let mut actions: Vec<_> = self
                    .legal_clause_targets(requirement, controller, trigger.source_identity)
                    .filter(|target| {
                        self.can_add_clause_target(
                            requirement,
                            trigger.x,
                            trigger.clause_targets(),
                            *target,
                        ) && self.trigger_relations_admit(&trigger, &requirements, *target)
                    })
                    .map(|target| Action::ChooseTarget {
                        player: controller,
                        target,
                    })
                    .collect();
                if actions.is_empty() {
                    if count < requirement.min {
                        continue 'placement;
                    }
                    trigger.requirement_index += 1;
                    continue;
                }
                if count >= requirement.min && requirement.max > requirement.min {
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
            // CR 603.3d: divide announced amounts once the targets are chosen.
            if trigger.target_divisions.len() < trigger.targets.len()
                && requirements.iter().any(|req| req.division.is_some())
            {
                let chosen = trigger.targets.clone();
                let divisions = vec![0; chosen.len()];
                self.state.trigger_placement_mut().as_mut().unwrap().placing = Some(trigger);
                self.next_trigger_division(0, chosen, divisions);
                if let Some(space) = self.pending_choice_action_space() {
                    return Some(space);
                }
                continue;
            }
            self.place_triggered_ability_on_stack(trigger);
        }
    }

    /// The modal rule applies until the mode choice is complete.
    pub(crate) fn pending_mode_rule<'a>(
        &'a self,
        trigger: &'a PendingTrigger,
    ) -> Option<&'a Modes> {
        if trigger.modes_chosen {
            return None;
        }
        self.pending_trigger_rule(trigger)?.modes()
    }

    fn trigger_mode_selection(&self, trigger: &PendingTrigger, rule: &Modes) -> ModeSelection {
        let chosen_before = trigger
            .source_ref()
            .filter(|_| rule.unchosen)
            .and_then(|object| self.lookup_current_permanent(object).ok())
            .map(|id| self.chosen_modes(id))
            .unwrap_or_default();
        self.mode_selection(trigger.controller, rule, &trigger.chosen_modes, |index| {
            !chosen_before.contains(&index)
                && effect_target_requirements(&rule.modes[index])
                    .iter()
                    .all(|requirement| {
                        requirement.min == 0
                            || self
                                .legal_clause_targets(
                                    requirement,
                                    trigger.controller,
                                    trigger.source_identity,
                                )
                                .nth(requirement.min - 1)
                                .is_some()
                    })
        })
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
        let Some(rule) = self.pending_mode_rule(trigger) else {
            return Err(AgentError("no pending trigger mode".into()));
        };
        if !matches!(self.trigger_mode_selection(trigger, rule), ModeSelection::Choose(actions) if actions.contains(&Action::ChooseMode {player, mode}))
        {
            return Err(AgentError("illegal trigger mode".into()));
        }
        let source = trigger.source_ref().filter(|_| rule.unchosen);
        let placing = self.placing_trigger_mut().expect("validated trigger");
        placing.chosen_modes.push(mode);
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
        Ok(())
    }

    pub(crate) fn decline_trigger_target(&mut self, player: PlayerId) -> Result<(), AgentError> {
        let trigger = self
            .placing_trigger()
            .ok_or_else(|| AgentError("no pending trigger".into()))?;
        if let Some(rule) = self.pending_mode_rule(trigger) {
            if !matches!(self.trigger_mode_selection(trigger, rule), ModeSelection::Choose(actions) if actions.contains(&Action::Decline {player}))
            {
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
            target_divisions: trigger.target_divisions,
            context: trigger.context,
            player: trigger.player,
            kicked: trigger.kicked,
            x: trigger.x,
            spent: trigger.spent,
            chosen_modes: trigger.chosen_modes,
            inline_effects: trigger.inline_effects,
            intervening_if: trigger.intervening_if,
            acquired: trigger.acquired,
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
        self.target_candidates(spec, controller)
            .filter(|&target| self.test_target_is_legal(target, spec, controller))
            .collect()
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

    /// Visit each domain once across alternatives. Spells and abilities share
    /// the same newest-first stack order in offers and replays.
    pub(super) fn target_candidates<'a>(
        &'a self,
        spec: &'a TargetSpec,
        controller: PlayerId,
    ) -> impl Iterator<Item = Target> + 'a {
        const SEATS: [PlayerId; 2] = [PlayerId(0), PlayerId(1)];
        let players = SEATS
            .into_iter()
            .filter(move |&player| spec.matches_player(controller, player))
            .map(Target::Player);
        let graveyards = SEATS
            .into_iter()
            .filter(move |&owner| {
                spec.graveyard_predicates(controller, owner)
                    .next()
                    .is_some()
            })
            .flat_map(|owner| {
                self.state
                    .zones
                    .zone_objects(ZoneType::Graveyard, owner)
                    .iter()
                    .copied()
            })
            .map(Target::GraveyardCard);

        let spells = spec.accepts_zone(ZoneType::Stack);
        let abilities = spec.accepts_abilities();
        let stack = if spells || abilities {
            &self.state.stack_objects[..]
        } else {
            &[]
        };
        let stack = stack
            .iter()
            .rev()
            .filter(move |object| match object {
                StackObject::Spell(_) => spells,
                _ => abilities,
            })
            .map(StackObject::as_target);

        let battlefield = SEATS
            .into_iter()
            .filter(move |&seat| {
                spec.branches().any(|branch| {
                    branch.targets_zone(ZoneType::Battlefield)
                        && branch.whose.controlled_by.includes(controller, seat)
                })
            })
            .flat_map(|seat| self.iter_battlefield_permanents(seat))
            .map(Target::Permanent);
        players.chain(graveyards).chain(stack).chain(battlefield)
    }

    /// Collect occurrences in order without placing them on the stack.
    pub(crate) fn collect_waiting_triggers(&mut self) {
        self.process_game_events();
        self.check_state_triggers();
    }

    /// Reconcile enduring stories and day and night, and capture state triggers before the next
    /// instruction or choice can change the board (CR 603.2, 603.8). Stack
    /// placement and state-based actions stay at priority. Payment rollback
    /// restores captures made during a payment frame.
    pub(crate) fn settle_event_boundary(&mut self) {
        self.sync_enduring_story();
        if self.sync_day_night() {
            self.process_game_events();
        }
        self.check_state_triggers();
    }

    /// Offer an activation (CR 602.2i, 605.3b) to the abilities watching
    /// for one. Mana abilities activate inside payments, so nothing is
    /// recorded while no ability could trigger.
    pub(crate) fn emit_ability_activated(&mut self, player: PlayerId, source_object: ObjectId) {
        if self.trigger_index().watches(EventKind::AbilityActivated) {
            self.emit_trigger_event(GameEvent::AbilityActivated {
                player,
                source_object,
            });
        }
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
            // Triggered abilities see the designation a storied permanent
            // grants as the batch's events finish (CR 702.195a, 603.2d).
            self.sync_enduring_story();
            let events = std::mem::take(self.state.pending_events_mut());
            self.check_source_damage_triggers(&events);
            self.check_recipient_damage_triggers(&events);
            if !graveyard_sources.is_empty() {
                // Each owner's cards that left their graveyard in this batch,
                // as they were there (CR 603.10a).
                let mut departed: [Vec<ObjectId>; 2] = Default::default();
                for event in &events {
                    if let GameEvent::CardMoved {
                        object_id,
                        departed: before,
                        from: Some(ZoneType::Graveyard),
                        ..
                    } = event
                    {
                        if let Some((_, owner, ObjectKind::Card)) =
                            self.state.objects.provenance(*object_id)
                        {
                            departed[owner.0].push(before.unwrap_or(*object_id));
                        }
                    }
                }
                for (seat, cards) in departed.into_iter().enumerate() {
                    if !cards.is_empty() {
                        self.check_triggers_for_event(
                            &GameEvent::CardsLeftGraveyard {
                                owner: PlayerId(seat),
                                cards,
                            },
                            graveyard_sources,
                        );
                    }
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
                            | GameEvent::DeathBatch { .. }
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

    /// "Whenever [a permanent] is dealt damage" counts one occurrence per
    /// damaged permanent across simultaneous sources (CR 510.2). Matched
    /// before state-based actions, so a permanent dealt lethal damage still
    /// triggers its own ability.
    fn check_recipient_damage_triggers(&mut self, events: &[GameEvent]) {
        if !events.iter().any(|event| {
            matches!(
                event,
                GameEvent::DamageDealt {
                    target: DamageTarget::Permanent(_),
                    ..
                }
            )
        }) {
            return;
        }
        let sources = self.indexed_sources(EventKinds::of(EventKind::PermanentDealtDamage));
        if sources.is_empty() {
            return;
        }
        // Each damaged permanent's total, and whether all of it was combat
        // damage, in first-damaged order.
        let mut totals: Vec<(ObjectId, i32, bool)> = Vec::new();
        for event in events {
            let GameEvent::DamageDealt {
                target: DamageTarget::Permanent(permanent),
                amount,
                combat,
                ..
            } = event
            else {
                continue;
            };
            let Some(object) = self.state.permanents[*permanent].as_ref().map(|p| p.object) else {
                continue;
            };
            match totals.iter_mut().find(|(damaged, ..)| *damaged == object) {
                Some((_, total, all_combat)) => {
                    *total = total.saturating_add(*amount as i32);
                    *all_combat &= *combat;
                }
                None => totals.push((object, *amount as i32, *combat)),
            }
        }
        for (object, amount, combat) in totals {
            let event = GameEvent::PermanentDealtDamage {
                object,
                amount,
                combat,
            };
            self.check_triggers_for_event(&event, &sources);
        }
    }

    /// Resolve printed and granted trigger matches before committing the event.
    fn firing_triggers<'a>(
        &self,
        event: &GameEvent,
        sources: &'a [TriggerSourceSnapshot],
        training_attackers: &mut Option<BTreeSet<PermanentId>>,
    ) -> Vec<FiredTrigger<'a>> {
        let mut fired = Vec::new();
        for source in sources {
            let face = self
                .source_face(source.object, source.definition)
                .expect("source face");
            let lki = source.lki.as_ref();
            let printed = if lki.is_some_and(|lki| lki.abilities_lost) {
                &[]
            } else {
                face.abilities.as_slice()
            };
            let granted = source.granted_abilities();
            for (origin, ability) in trigger_abilities(printed, granted) {
                let Ability::Triggered { condition, .. } = ability;
                if source.discarded && !trigger_functions_in_hand(condition) {
                    continue;
                }
                let Some((leaf, once)) =
                    self.match_trigger_wrappers(condition, event, source.object, source.controller)
                else {
                    continue;
                };
                if once {
                    let used = match origin {
                        TriggerAbility::Printed(index) => self
                            .state
                            .turn
                            .ability_triggers_this_turn
                            .contains_key(&(source.object, source.definition, index)),
                        TriggerAbility::Granted(slot) => {
                            self.state.turn.used_trigger_grants.contains(
                                source.object,
                                granted[slot].clock().expect("limited grant clock"),
                            )
                        }
                    };
                    if used {
                        continue;
                    }
                }
                let rule = ability.trigger_rule();
                let mut copies = once.then_some(1);
                let mut emitted = false;
                // CR 607.2a, 607.5: the set this trigger was printed in or
                // acquired with, which a linked exile must share.
                let set = match origin {
                    TriggerAbility::Printed(_) => Self::printed_set(source.definition),
                    TriggerAbility::Granted(slot) => granted[slot]
                        .acquired
                        .map_or(Self::printed_set(source.definition), AbilitySet::Acquired),
                };
                self.collect_occurrences(
                    leaf,
                    event,
                    TriggerOwner {
                        object: source.object,
                        controller: source.controller,
                        present: true,
                        set: Some(set),
                    },
                    training_attackers,
                    &mut |leaf, member| {
                        if once && emitted {
                            return;
                        }
                        let context = self.trigger_context(
                            leaf,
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
        if let GameEvent::CardMoved {
            object_id,
            to: ZoneType::Battlefield,
            ..
        } = event
        {
            if self.layer_board().static_kinds.entry_trigger_suppression && self
                .lookup_current_permanent(*object_id)
                .ok()
                .is_some_and(|id| {
                    self.has_functioning_static(None, |source, ability| {
                        matches!(ability, crate::state::card::StaticAbility::SuppressEntersTriggers(predicate)
                        if self.permanent_matches_predicate(id, predicate, Asker::Source(source.object)))
                    })
                })
            {
                return;
            }
        }
        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.trigger_sources += sources.len() as u64);
        let mut training_attackers = None;
        self.graveyard_triggers(event, &mut training_attackers);
        self.cast_triggers(event);
        self.delayed_triggers_for_event(event, &mut training_attackers);
        let fired = self.firing_triggers(event, sources, &mut training_attackers);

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
                GameEvent::AttackersDeclared { attackers, .. } => attackers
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
                TriggerAbility::Granted(slot) => {
                    let grant = &source.granted_abilities()[slot];
                    if once {
                        self.state
                            .turn
                            .used_trigger_grants
                            .record(source_object, grant.clock().expect("limited grant clock"));
                    }
                    PendingTrigger::new(id, controller, identity, 0).with_grant(grant)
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
                GameEvent::CountersPut { count, .. } => {
                    trigger.x = i32::from(u8::try_from(*count).unwrap_or(u8::MAX));
                }
                // CR 107.3m, 400.7d: an entering permanent's own trigger
                // remembers the choices and payment from its spell.
                GameEvent::CardMoved {
                    object_id,
                    to: ZoneType::Battlefield,
                    ..
                } if *object_id == source_object => {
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
        owner: TriggerOwner,
        training_attackers: &mut Option<BTreeSet<PermanentId>>,
        emit: &mut dyn FnMut(&TriggerCondition, TriggerMember),
    ) {
        let TriggerOwner {
            object: source_object,
            controller: source_controller,
            present: source_was_on_battlefield,
            ..
        } = owner;
        match (condition, event) {
            (TriggerCondition::AnyOf(alternatives), _) => {
                for alternative in alternatives {
                    if !condition_event_kinds(alternative).contains(event.kind()) {
                        continue;
                    }
                    let Some((leaf, _)) = self.match_trigger_wrappers(
                        alternative,
                        event,
                        source_object,
                        source_controller,
                    ) else {
                        continue;
                    };
                    let mut matched = false;
                    self.collect_occurrences(
                        leaf,
                        event,
                        owner,
                        training_attackers,
                        &mut |leaf, member| {
                            if !matched {
                                matched = true;
                                emit(leaf, member);
                            }
                        },
                    );
                    if matched {
                        break;
                    }
                }
            }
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
                    total_power,
                    earlier_max_power,
                },
            ) => {
                let permanent_defenders = permanent_defenders
                    .as_deref()
                    .map(Vec::as_slice)
                    .unwrap_or_default();
                // For "this creature trains", its exact appearance is the only candidate.
                // Membership in the eligible set also proves it was declared as an attacker.
                let source;
                let candidates =
                    if *size == AttackSize::WithGreaterPower && *subject == TriggerSubject::This {
                        source = self.state.permanent_of(source_object);
                        source.as_slice()
                    } else {
                        attackers
                    };
                let defender = self.next_player(*player);
                let destination = |id| {
                    permanent_defenders
                        .iter()
                        .find_map(|&(source, target)| (source == id).then_some(target))
                        .unwrap_or(AttackTarget::Player(defender))
                };
                let matching = candidates.iter().copied().filter(|&id| {
                    let target = destination(id);
                    let size_matches = match *size {
                        AttackSize::Any => true,
                        AttackSize::Alone => attackers.len() == 1,
                        AttackSize::AtLeast(n) => attackers.len() >= usize::from(n),
                        AttackSize::Exact(n) => attackers.len() == usize::from(n),
                        AttackSize::AloneAtDefender => !attackers
                            .iter()
                            .any(|&other| other != id && destination(other) == target),
                        AttackSize::WithGreaterPower => training_attackers
                            .get_or_insert_with(|| self.training_attackers(attackers))
                            .contains(&id),
                        AttackSize::TotalPowerAtLeast(n) => *total_power >= n,
                    };
                    // A total-power size counts its own qualifying
                    // declarations; only the first is known without a log.
                    let ordinal_matches = |ordinal| match *size {
                        AttackSize::TotalPowerAtLeast(n) => {
                            debug_assert_eq!(
                                ordinal, 1,
                                "only the first total-power attack is tracked"
                            );
                            ordinal == 1 && *earlier_max_power < n
                        }
                        _ => self
                            .permanent_object(id)
                            .is_some_and(|object| self.state.turn.attack_count(object) == ordinal),
                    };
                    size_matches
                        && attacked.includes(source_controller, defender)
                        && (*attacked_kind == AttackedKind::PlayerOrPlaneswalker
                            || matches!(target, AttackTarget::Player(_)))
                        && nth.is_none_or(ordinal_matches)
                        && self.subject_matches_permanent(
                            subject,
                            source_object,
                            source_controller,
                            id,
                        )
                });
                match per {
                    Per::Object if matches!(size, AttackSize::Exact(_)) => {
                        for id in matching {
                            let others = attackers.iter().copied().filter(|&o| o != id).collect();
                            emit(condition, TriggerMember::AttackerWith(id, others));
                        }
                    }
                    Per::Object => {
                        for id in matching {
                            emit(condition, TriggerMember::Combatant(id));
                        }
                    }
                    Per::Batch => {
                        let matching: Vec<_> = matching.collect();
                        if !matching.is_empty() {
                            emit(condition, TriggerMember::AttackBatch(matching));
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
                                Some(_) => emit(condition, TriggerMember::Combatant(attacking)),
                                None if seen.insert(blocker) => {
                                    emit(condition, TriggerMember::Combatant(blocker))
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
                                    emit(condition, TriggerMember::Combatant(blocker));
                                }
                            }
                        }
                        None => emit(condition, TriggerMember::Combatant(*attacker)),
                    }
                }
            }
            (
                TriggerCondition::Dies {
                    subject,
                    per: Per::Batch,
                },
                GameEvent::DeathBatch { deaths },
            ) => {
                let matching: Vec<ObjectId> = deaths
                    .iter()
                    .filter(|death| {
                        self.subject_matches_moved(
                            subject,
                            source_object,
                            source_controller,
                            source_was_on_battlefield,
                            (death.arrival, death.controller),
                            Some(death.departed),
                        )
                    })
                    .map(|death| death.arrival)
                    .collect();
                if !matching.is_empty() {
                    emit(condition, TriggerMember::Cards(matching));
                }
            }
            (
                TriggerCondition::Discards {
                    who,
                    per: Per::Batch,
                    card,
                },
                GameEvent::CardsDiscarded { player, cards },
            ) => {
                if !who.includes(source_controller, *player) {
                    return;
                }
                let matching: Vec<ObjectId> = cards
                    .iter()
                    .copied()
                    .filter(|&discarded| {
                        self.subject_matches_moved(
                            card,
                            source_object,
                            source_controller,
                            source_was_on_battlefield,
                            (discarded, *player),
                            None,
                        )
                    })
                    .collect();
                if !matching.is_empty() {
                    emit(condition, TriggerMember::Cards(matching));
                }
            }
            (
                TriggerCondition::LeavesGraveyard {
                    whose,
                    predicate,
                    per,
                },
                GameEvent::CardsLeftGraveyard { owner, cards },
            ) => {
                if !whose.includes(source_controller, *owner) {
                    return;
                }
                let matching = cards.iter().copied().filter(|&card| {
                    self.recorded_object_matches_predicate(
                        card,
                        predicate,
                        Asker::Source(source_object),
                    )
                });
                match per {
                    Per::Object => {
                        for card in matching {
                            emit(condition, TriggerMember::Cards(vec![card]));
                        }
                    }
                    Per::Batch => {
                        let matching: Vec<_> = matching.collect();
                        if !matching.is_empty() {
                            emit(condition, TriggerMember::Cards(matching));
                        }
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
                        emit(condition, TriggerMember::CombatHit(*hit));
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
                        emit(condition, TriggerMember::CombatTotal(dealer, amount));
                    }
                }
            }
            _ if self.trigger_condition_fires(condition, owner, event) => {
                debug_assert!(condition_event_kinds(condition).contains(event.kind()));
                emit(condition, TriggerMember::Event);
            }
            _ => {}
        }
    }

    fn member_remembered(
        &self,
        member: &TriggerMember,
        reads_remembered: bool,
    ) -> Vec<ObjectBinding> {
        if !reads_remembered {
            return Vec::new();
        }
        let objects: Vec<ObjectId> = match member {
            TriggerMember::AttackBatch(matching) | TriggerMember::AttackerWith(_, matching) => {
                matching
                    .iter()
                    .filter_map(|&id| self.permanent_object(id))
                    .collect()
            }
            TriggerMember::Cards(cards) => cards.clone(),
            _ => return Vec::new(),
        };
        objects
            .into_iter()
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
        condition: &TriggerCondition,
        reads_triggering: bool,
        member: &TriggerMember,
        event: &GameEvent,
    ) -> Option<Target> {
        match member {
            TriggerMember::Combatant(id) | TriggerMember::AttackerWith(id, _) => {
                return Some(Target::Permanent(*id))
            }
            TriggerMember::CombatHit(hit) if reads_triggering => {
                return self.permanent_or_lki(hit.source).map(Target::Permanent);
            }
            TriggerMember::CombatHit(_) => return None,
            TriggerMember::CombatTotal(source, _) => {
                return self.permanent_or_lki(*source).map(Target::Permanent)
            }
            TriggerMember::Event | TriggerMember::AttackBatch(_) | TriggerMember::Cards(_) => {}
        }
        match event {
            GameEvent::PermanentTargeted { by, .. } => Some(*by),
            GameEvent::Crews { vehicle, .. } if reads_triggering => {
                Some(Target::Permanent(*vehicle))
            }
            GameEvent::PermanentTransformed { permanent } if reads_triggering => {
                Some(Target::Permanent(*permanent))
            }
            GameEvent::CardMoved {
                object_id,
                to: ZoneType::Battlefield,
                ..
            } if reads_triggering && matches!(condition, TriggerCondition::Transforms { .. }) => {
                self.permanent_or_lki(*object_id).map(Target::Permanent)
            }
            GameEvent::AbilityTriggered {
                ability,
                attacker: Some(_),
                ..
            } => Some(Target::StackAbility(*ability)),
            _ if !reads_triggering => None,
            GameEvent::SpellCast { object_id, .. } => Some(Target::StackSpell(*object_id)),
            GameEvent::LandPlayed { land, .. } => self
                .lookup_current_permanent(*land)
                .ok()
                .map(Target::Permanent),
            // "Destroy that creature" after "deals damage to a Vampire": the
            // damaged permanent, live or as it last existed.
            GameEvent::DamageDealt {
                target: DamageTarget::Permanent(permanent),
                ..
            } if matches!(
                condition,
                TriggerCondition::DealsDamage {
                    to: DamageRecipientFilter::Permanent(_),
                    ..
                }
            ) =>
            {
                Some(Target::Permanent(*permanent))
            }
            GameEvent::CardMoved {
                object_id,
                to: ZoneType::Graveyard,
                ..
            } if matches!(condition, TriggerCondition::PutIntoGraveyard { .. }) => {
                Some(Target::GraveyardCard(*object_id))
            }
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
            GameEvent::PermanentDealtDamage { object, .. } => {
                self.permanent_or_lki(*object).map(Target::Permanent)
            }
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
            GameEvent::BlocksAssigned { .. } => match member {
                TriggerMember::Combatant(id) => {
                    self.state.permanents[*id].as_ref().map(|p| p.controller)
                }
                _ => None,
            },
            GameEvent::CombatDamageToPlayers { .. } => match member {
                TriggerMember::CombatHit(hit) => Some(hit.recipient),
                _ => None,
            },
            GameEvent::SpellCast { caster, .. } => Some(*caster),
            GameEvent::CardDrawn { player, .. } => Some(*player),
            GameEvent::LandPlayed { player, .. } => Some(*player),
            GameEvent::CardsDiscarded { player, .. } => Some(*player),
            GameEvent::LoyaltyAbilityActivated { player, .. }
            | GameEvent::AbilityActivated { player, .. }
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
    /// each "triggers an additional time" static whose scope covers the
    /// source (CR 603.2d), as the source is or last was. An Equipment's
    /// "equipped creature" still names the creature it was attached to as
    /// that creature leaves, until state-based actions unattach it (CR
    /// 603.10a).
    fn additional_trigger_times(&self, source: &TriggerSourceSnapshot) -> usize {
        use crate::state::card::StaticAbility;
        let Some(permanent) = self
            .lookup_current_permanent(source.object)
            .ok()
            .or_else(|| source.lki.as_ref().map(|lki| lki.permanent))
        else {
            return 0;
        };
        let mut extra = 0usize;
        self.for_each_functioning_static(None, |grantor, ability| {
            let StaticAbility::TriggersAdditionalTime(additional) = ability else {
                return;
            };
            if additional.condition.as_ref().is_some_and(|condition| {
                !self.condition_holds(
                    condition,
                    grantor.controller,
                    None,
                    Some(grantor.object),
                    None,
                )
            }) {
                return;
            }
            let asker = Asker::Source(grantor.object);
            if self.matches_static_scope(
                &additional.scope,
                grantor.permanent,
                grantor.controller,
                permanent,
                source.controller,
                |predicate| match &source.lki {
                    Some(lki) => self.lki_matches_predicate(lki, predicate, asker),
                    None => self.object_matches_predicate(source.object, predicate, asker),
                },
            ) {
                extra += 1;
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
    fn delayed_triggers_for_event(
        &mut self,
        event: &GameEvent,
        training_attackers: &mut Option<BTreeSet<PermanentId>>,
    ) {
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
                        event,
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
                        TriggerOwner {
                            object: source_object,
                            controller: trigger.controller,
                            present: false,
                            set: None,
                        },
                        training_attackers,
                        &mut |leaf, member| {
                            fired.push(FiredDelayedTrigger {
                                trigger: trigger.clone(),
                                context: self.trigger_context(
                                    leaf,
                                    reads_triggering,
                                    &member,
                                    event,
                                ),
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
        pending.x = trigger.x;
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
            source_lki: source_lki.map(Arc::new),
            context,
            inline_effects: Some(effects),
            ..PendingTrigger::new(id, controller, source, 0)
        });
        self.state
            .pending_triggers_mut()
            .last_mut()
            .expect("enqueued trigger")
    }

    /// CR 603.8: test live abilities, then capture their sources before any
    /// occurrence is enqueued. A waiting or stacked occurrence still owns
    /// the snapshot from the check that fired it.
    fn check_state_triggers(&mut self) {
        let mut fired = Vec::new();
        for source in self.trigger_index().sources(EventKinds::STATE_TRIGGER) {
            let face = &self.state[source.object];
            let view;
            let (controller, counters, printed, granted) = match source.location {
                TriggerLocation::Battlefield(id) => {
                    let permanent = self.state.permanents[id]
                        .as_ref()
                        .expect("indexed permanent");
                    view = self.layer_view(id);
                    let printed = if view.abilities_lost {
                        &[]
                    } else {
                        face.abilities.as_slice()
                    };
                    (
                        permanent.controller,
                        Some(&permanent.counters),
                        printed,
                        view.granted_triggers(face),
                    )
                }
                TriggerLocation::Command(controller) => {
                    (controller, None, face.abilities.as_slice(), &[][..])
                }
            };
            let object = Some(source.object);
            for (origin, ability) in trigger_abilities(printed, granted) {
                let Ability::Triggered { condition, .. } = ability;
                if !condition.is_state() {
                    continue;
                }
                let holds = match condition {
                    TriggerCondition::NoCounters { kind } => {
                        counters.is_none_or(|counters| counters.get(*kind) == 0)
                    }
                    TriggerCondition::State(condition) => self.condition_holds(
                        condition,
                        controller,
                        None,
                        object,
                        Some(super::value::TriggeringContext(None)),
                    ),
                    _ => unreachable!("non-state condition passed the state trigger check"),
                };
                if holds && !self.state_trigger_waiting(source.object, origin, granted) {
                    fired.push((source.snapshot(self), origin));
                }
            }
        }
        for (source, origin) in fired {
            let id = self.next_trigger_id();
            let identity = AbilitySource::new(source.object, Some(source.object));
            let mut trigger = match origin {
                TriggerAbility::Printed(index) => {
                    PendingTrigger::new(id, source.controller, identity, index)
                }
                TriggerAbility::Granted(slot) => {
                    // The snapshot retains the same grants, in layer order.
                    let grant = &source.granted_abilities()[slot];
                    PendingTrigger::new(id, source.controller, identity, grant.ability_index)
                        .with_grant(grant)
                }
            };
            trigger.source_lki = source.lki;
            self.state.pending_triggers_mut().push(trigger);
        }
    }

    /// CR 603.8: a state trigger doesn't trigger again while that exact
    /// source's occurrence is waiting or on the stack, including while it
    /// resolves. A printed occurrence is its definition index with no program
    /// of its own; an acquired one is its acquiring effect and slot in that grant
    /// (CR 607.5), compared by program only when no effect acquired it.
    fn state_trigger_waiting(
        &self,
        source: ObjectId,
        origin: TriggerAbility,
        granted: &[EffectiveTrigger],
    ) -> bool {
        let same = |source_ref: Option<ObjectId>,
                    ability_index: usize,
                    acquired: Option<GrantKey>,
                    inline: &Option<Vec<Effect>>| {
            source_ref == Some(source)
                && match origin {
                    TriggerAbility::Printed(index) => {
                        ability_index == index && acquired.is_none() && inline.is_none()
                    }
                    TriggerAbility::Granted(slot) => {
                        let grant = &granted[slot];
                        ability_index == grant.ability_index
                            && acquired == grant.acquired
                            && inline.as_deref().is_some_and(|effects| {
                                grant.acquired.is_some() || effects == grant.ability.effects()
                            })
                    }
                }
        };
        self.state.unplaced_triggers().any(|trigger| {
            same(
                trigger.source_ref(),
                trigger.ability_index,
                trigger.acquired,
                &trigger.inline_effects,
            )
        }) || self.state.stacked_triggers().any(|trigger| {
            same(
                trigger.source_ref(),
                trigger.ability_index,
                trigger.acquired,
                &trigger.inline_effects,
            )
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
    fn graveyard_triggers(
        &mut self,
        event: &GameEvent,
        training_attackers: &mut Option<BTreeSet<PermanentId>>,
    ) {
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
                        condition: full @ TriggerCondition::InGraveyard { condition },
                        intervening_if,
                        ..
                    } = ability
                    else {
                        continue;
                    };
                    if !self.trigger_condition_functions(object, full) {
                        continue;
                    }
                    let Some((leaf, once)) =
                        self.match_trigger_wrappers(condition, event, object, owner)
                    else {
                        continue;
                    };
                    let key = (object, self.state[object].definition_id, ability_index);
                    let source_present = !matches!(
                        event,
                        GameEvent::CardMoved { object_id, .. } if *object_id == object
                    );
                    if once
                        && self
                            .state
                            .turn
                            .ability_triggers_this_turn
                            .contains_key(&key)
                    {
                        continue;
                    }
                    let mut matched = false;
                    self.collect_occurrences(
                        leaf,
                        event,
                        TriggerOwner {
                            object,
                            controller: owner,
                            present: source_present,
                            set: Some(Self::printed_set(self.state[object].definition_id)),
                        },
                        training_attackers,
                        &mut |_, _| matched = true,
                    );
                    if matched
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
                    if !ability.taps_source() {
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
                        &mut None,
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
            EventKinds::of(EventKind::CardMoved)
                | EventKinds::of(EventKind::PermanentSacrificed)
                | EventKinds::of(EventKind::DeathBatch),
        )
    }

    /// Current snapshots of the indexed objects with an ability of any of
    /// `kinds`, in object order.
    fn indexed_sources(&self, kinds: EventKinds) -> Vec<TriggerSourceSnapshot> {
        self.trigger_index()
            .sources(kinds)
            .map(|entry| entry.snapshot(self))
            .collect()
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
                    self.trigger_source_entry(
                        object,
                        TriggerLocation::Battlefield(id),
                        view.triggered_abilities.iter().map(|grant| &grant.ability),
                    )
                })
                .collect()
        });
        sources.extend(self.functioning_command_objects(None).filter_map(
            |(controller, object)| {
                self.trigger_source_entry(
                    object,
                    TriggerLocation::Command(controller),
                    self.state[object].abilities.iter(),
                )
            },
        ));
        // Object order (a battlefield card has one current object, so its
        // entity orders it): the order the fired triggers are numbered in.
        sources.sort_by_key(|entry| entry.object);
        let kinds = sources
            .iter()
            .fold(EventKinds::NONE, |kinds, entry| kinds | entry.kinds);
        TriggerIndex { sources, kinds }
    }

    fn trigger_source_entry<'a>(
        &self,
        object: ObjectId,
        location: TriggerLocation,
        abilities: impl Iterator<Item = &'a Ability>,
    ) -> Option<TriggerSourceEntry> {
        let kinds = abilities.fold(EventKinds::NONE, |kinds, ability| {
            let Ability::Triggered { condition, .. } = ability;
            if self.trigger_condition_functions(object, condition) {
                kinds | condition_event_kinds(condition)
            } else {
                kinds
            }
        });
        (kinds != EventKinds::NONE).then_some(TriggerSourceEntry {
            object,
            kinds,
            location,
        })
    }

    /// The sources whose abilities can see `event`: the indexed permanents
    /// with a printed or grantable ability of its kind (the same facts
    /// `snapshot_trigger_sources` reads, less sources nothing could fire
    /// for), plus a moved card's last battlefield object, or a discarded
    /// card everyone saw, whose hand abilities see their own discard.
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
                        discarded: false,
                    });
                }
            }
        }

        if let GameEvent::CardMoved {
            object_id,
            from: Some(ZoneType::Hand),
            discarded: true,
            visible: true,
            ..
        } = event
        {
            let card = &self.state[*object_id];
            let source = TriggerSourceSnapshot {
                object: *object_id,
                controller: card.owner,
                definition: card.definition_id,
                lki: None,
                discarded: true,
            };
            if let Err(index) = sources.binary_search_by_key(object_id, |source| source.object) {
                sources.insert(index, source);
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

    /// Peel and test wrappers at event time, retaining the leaf's cardinality and bindings.
    fn match_trigger_wrappers<'a>(
        &self,
        mut condition: &'a TriggerCondition,
        event: &GameEvent,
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
                TriggerCondition::FromZone { zone, condition } => {
                    (condition, self.event_origin(event) == Some(*zone))
                }
                TriggerCondition::WasCreated { condition } => (
                    condition,
                    matches!(event, GameEvent::CardMoved { object_id, from: None, .. }
                        if self.state.objects.provenance(*object_id)
                            .is_some_and(|(_, _, kind)| kind == ObjectKind::Token)),
                ),
                TriggerCondition::Prepared { condition } => (
                    condition,
                    matches!(event, GameEvent::SpellCast { object_id, .. }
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
                    self.check_source_condition(active_if, controller, object),
                ),
                TriggerCondition::OnceEachTurn { condition } => {
                    once = true;
                    (condition, true)
                }
                TriggerCondition::InGraveyard { .. } => return None,
                TriggerCondition::AnyOf(_) => {
                    return Some((condition, once || condition.once_each_turn()));
                }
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

    /// `set` names the ability set the trigger belongs to (CR 607.1a,
    /// 607.5), so a predicate can read what that set exiled; `None` for a
    /// delayed trigger, which links nothing.
    fn trigger_condition_fires(
        &self,
        condition: &TriggerCondition,
        owner: TriggerOwner,
        event: &GameEvent,
    ) -> bool {
        let TriggerOwner {
            object: source_object,
            controller: source_controller,
            present: source_was_on_battlefield,
            set,
        } = owner;
        match (condition, event) {
            (
                TriggerCondition::Exploits {
                    subject,
                    sacrificed,
                },
                GameEvent::PermanentSacrificed {
                    object_id,
                    exploiter: Some(exploiter),
                    ..
                },
            ) => {
                // Both are matched before the sacrifice moves (CR 603.10a):
                // a creature that exploits itself still triggers.
                let Ok(exploiter_permanent) = self.lookup_current_permanent(*exploiter) else {
                    return false;
                };
                let exploiter_controller = self.state.permanents[exploiter_permanent]
                    .as_ref()
                    .map(|permanent| permanent.controller);
                exploiter_controller.is_some_and(|controller| {
                    self.subject_matches_moved(
                        subject,
                        source_object,
                        source_controller,
                        source_was_on_battlefield,
                        (*exploiter, controller),
                        None,
                    )
                }) && self.object_matches_predicate(
                    *object_id,
                    sacrificed,
                    Asker::Source(source_object),
                )
            }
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
                | TriggerCondition::Dies {
                    subject,
                    per: Per::Object,
                }
                | TriggerCondition::LeavesTheBattlefield { subject },
                GameEvent::CardMoved {
                    from, to, departed, ..
                },
            ) => {
                let matches_move = match condition {
                    TriggerCondition::EntersTheBattlefield { .. } => {
                        *to == ZoneType::Battlefield && *from != Some(ZoneType::Battlefield)
                    }
                    TriggerCondition::Dies { .. } => {
                        departed.is_some()
                            && *from == Some(ZoneType::Battlefield)
                            && *to == ZoneType::Graveyard
                    }
                    TriggerCondition::LeavesTheBattlefield { .. } => {
                        departed.is_some()
                            && *from == Some(ZoneType::Battlefield)
                            && *to != ZoneType::Battlefield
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
                TriggerCondition::IsDealtDamage { subject, kind },
                GameEvent::PermanentDealtDamage { object, combat, .. },
            ) => {
                kind.includes(*combat)
                    && self.subject_matches_damage_source(
                        subject,
                        source_object,
                        source_controller,
                        *object,
                    )
            }
            (
                TriggerCondition::PlaysExiledWithThis { who },
                GameEvent::ExiledCardPlayed { player, exiled },
            ) => {
                who.includes(source_controller, *player)
                    && set.is_some_and(|set| {
                        self.exiled_with(
                            LinkedAbilitySource {
                                creator: source_object,
                                set,
                            },
                            *exiled,
                        )
                    })
            }
            (
                TriggerCondition::PlaysLand { who, predicate },
                GameEvent::LandPlayed { player, land },
            ) => {
                let linked = set.map(|set| LinkedAbilitySource {
                    creator: source_object,
                    set,
                });
                who.includes(source_controller, *player)
                    && self.object_matches_predicate(
                        *land,
                        predicate,
                        linked.map_or(Asker::Source(source_object), Asker::Linked),
                    )
            }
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
            (TriggerCondition::Crews { subject }, GameEvent::Crews { creature, .. }) => {
                self.subject_matches_permanent(subject, source_object, source_controller, *creature)
            }
            (
                TriggerCondition::Transforms { subject, into, .. },
                GameEvent::PermanentTransformed { permanent },
            ) => {
                self.subject_matches_permanent(
                    subject,
                    source_object,
                    source_controller,
                    *permanent,
                ) && into.as_ref().is_none_or(|predicate| {
                    self.permanent_matches_predicate(
                        *permanent,
                        predicate,
                        Asker::Source(source_object),
                    )
                })
            }
            (
                TriggerCondition::Transforms {
                    subject,
                    or_enters: true,
                    ..
                },
                GameEvent::CardMoved {
                    to: ZoneType::Battlefield,
                    ..
                },
            ) => self.subject_matches_moved_object(
                subject,
                source_object,
                source_controller,
                source_was_on_battlefield,
                event,
            ),
            (TriggerCondition::YouCycleThis, GameEvent::CardCycled { object, player }) => {
                *object == source_object && *player == source_controller
            }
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
                TriggerCondition::BecomesTargeted { subject, by, spell },
                GameEvent::PermanentTargeted {
                    permanent,
                    by: targeting,
                    by_controller,
                },
            ) => {
                by.includes(source_controller, *by_controller)
                    && spell.as_ref().is_none_or(|predicate| match targeting {
                        Target::StackSpell(object) => self.object_matches_predicate(
                            *object,
                            predicate,
                            Asker::Source(source_object),
                        ),
                        _ => false,
                    })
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
                TriggerCondition::LastCounterRemoved { subject, kind },
                GameEvent::LastCounterRemoved {
                    permanent,
                    kind: removed,
                },
            ) => {
                kind == removed
                    && self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *permanent,
                    )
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
                TriggerCondition::Trains { subject },
                GameEvent::CountersPut {
                    permanent,
                    trained: true,
                    ..
                },
            ) => {
                self.state.permanents[*permanent].is_some()
                    && self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *permanent,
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
                kind.is_none_or(|kind| kind == *put)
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
                let linked = set.map(|set| LinkedAbilitySource {
                    creator: source_object,
                    set,
                });
                who.includes(source_controller, caster)
                    && self.object_matches_predicate(
                        *object,
                        predicate,
                        linked.map_or(Asker::Source(source_object), Asker::Linked),
                    )
                    && match filter {
                        SpellTargetFilter::Any => true,
                        SpellTargetFilter::Matches {
                            quantifier,
                            player,
                            permanent,
                        } => {
                            let matches = |target| match target {
                                Target::Player(target) => player
                                    .is_some_and(|who| who.includes(source_controller, target)),
                                Target::Permanent(target) => {
                                    permanent.as_ref().is_some_and(|subject| {
                                        self.subject_matches_permanent(
                                            subject,
                                            source_object,
                                            source_controller,
                                            target,
                                        )
                                    })
                                }
                                _ => false,
                            };
                            match quantifier {
                                SpellTargetQuantifier::Any => targets.iter().copied().any(matches),
                                SpellTargetQuantifier::Only => {
                                    targets.first().is_some_and(|&first| {
                                        matches(first)
                                            && targets.iter().all(|&target| target == first)
                                    })
                                }
                            }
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
                        (DamageRecipientFilter::EnchantedPlayer, DamageTarget::Player(player)) => {
                            self.enchanted_player(source_object) == Some(*player)
                        }
                        (
                            DamageRecipientFilter::Permanent(recipient),
                            DamageTarget::Permanent(permanent),
                        ) => self.damaged_permanent_matches(
                            recipient,
                            source_object,
                            source_controller,
                            *permanent,
                        ),
                        (DamageRecipientFilter::This, DamageTarget::Permanent(id)) => {
                            self.permanent_object(*id)
                                .or_else(|| self.departed_permanent_lki(*id).map(|lki| lki.object))
                                == Some(source_object)
                        }
                        _ => false,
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
                TriggerCondition::ActivatesAbility { who, source },
                GameEvent::AbilityActivated {
                    player,
                    source_object: activated,
                },
            ) => {
                let asker = Asker::Source(source_object);
                who.includes(source_controller, *player)
                    && match self.object_lki(*activated) {
                        Some(lki) => self.lki_matches_predicate(lki, source, asker),
                        None => {
                            self.state.permanent_of(*activated).is_some()
                                && self.object_matches_predicate(*activated, source, asker)
                        }
                    }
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
                TriggerCondition::Discards {
                    who,
                    per: Per::Object,
                    card,
                },
                GameEvent::CardMoved {
                    discarded: true,
                    controller: player,
                    ..
                },
            ) => {
                who.includes(source_controller, *player)
                    && self.subject_matches_moved_object(
                        card,
                        source_object,
                        source_controller,
                        source_was_on_battlefield,
                        event,
                    )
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

    /// CR 702.149a checks layered power at declaration. Every attacker strictly
    /// below the maximum attacked alongside a stronger creature.
    fn training_attackers(&self, attackers: &[PermanentId]) -> BTreeSet<PermanentId> {
        self.with_layer_board(|board| {
            let powers: Vec<_> = attackers
                .iter()
                .map(|&id| (id, board.view(id).power))
                .collect();
            let maximum = powers
                .iter()
                .map(|&(_, power)| power)
                .max()
                .unwrap_or(i32::MIN);
            powers
                .into_iter()
                .filter_map(|(id, power)| (power < maximum).then_some(id))
                .collect()
        })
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
                ..
            } => (*object_id, *controller),
            _ => return false,
        };
        self.subject_matches_moved(
            subject,
            source_object,
            source_controller,
            source_was_on_battlefield,
            (moved_object, moved_controller),
            event.departed_object(),
        )
    }

    /// Whether the object `moved` (its arrival and the player the move
    /// belongs to), departed from `departed`, is `subject`.
    fn subject_matches_moved(
        &self,
        subject: &TriggerSubject,
        source_object: ObjectId,
        source_controller: PlayerId,
        source_was_on_battlefield: bool,
        (moved_object, moved_controller): (ObjectId, PlayerId),
        departed: Option<ObjectId>,
    ) -> bool {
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
                    || self.subject_matches_moved(
                        other,
                        source_object,
                        source_controller,
                        source_was_on_battlefield,
                        (moved_object, moved_controller),
                        departed,
                    )
            }
            TriggerSubject::This => is_source,
            TriggerSubject::CrewedByThis { predicate } => {
                let object = departed.unwrap_or(moved_object);
                source_was_on_battlefield
                    && self.state.turn.crewed_by(source_object, object)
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
            TriggerSubject::Matching {
                whose,
                predicate,
                another,
            } => {
                source_was_on_battlefield
                    && whose.matches(source_controller, moved_controller, || {
                        lki.map(|lki| lki.owner).or_else(|| {
                            self.state
                                .objects
                                .provenance(moved_object)
                                .map(|(_, owner, _)| owner)
                        })
                    })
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
                .and_then(|aura| aura.attached_object())
                .or_else(|| self.object_lki(source_object)?.attached_to?.object())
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
                whose,
                predicate,
                another,
            } => {
                !(*another && damage_source == source_object)
                    && self
                        .source_controller(damage_source)
                        .is_some_and(|controller| {
                            whose.matches(source_controller, controller, || {
                                self.object_lki(damage_source)
                                    .map(|lki| lki.owner)
                                    .or_else(|| {
                                        self.state
                                            .objects
                                            .provenance(damage_source)
                                            .map(|(_, owner, _)| owner)
                                    })
                            })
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
            TriggerSubject::Attached
            | TriggerSubject::CreatureDamagedByThis
            | TriggerSubject::CrewedByThis { .. } => self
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

    /// A damaged permanent matches while on the battlefield, or as it last
    /// existed once lethal damage has already put it into a graveyard: the
    /// damage event happened to that object (CR 608.2h).
    fn damaged_permanent_matches(
        &self,
        subject: &TriggerSubject,
        source_object: ObjectId,
        source_controller: PlayerId,
        permanent: PermanentId,
    ) -> bool {
        if self.state.permanents[permanent].is_some() {
            return self.subject_matches_permanent(
                subject,
                source_object,
                source_controller,
                permanent,
            );
        }
        let Some(lki) = self.departed_permanent_lki(permanent) else {
            return false;
        };
        match subject {
            TriggerSubject::Matching {
                whose,
                predicate,
                another,
            } => {
                whose.matches(source_controller, lki.controller, || Some(lki.owner))
                    && !(*another && lki.object == source_object)
                    && self.lki_matches_predicate(lki, predicate, Asker::Source(source_object))
            }
            _ => false,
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
            TriggerSubject::CrewedByThis { predicate } => {
                self.state.turn.crewed_by(source_object, permanent.object)
                    && self.permanent_matches_predicate(
                        permanent_id,
                        predicate,
                        Asker::Source(source_object),
                    )
            }
            TriggerSubject::Attached => {
                self.state
                    .permanent_of(source_object)
                    .and_then(|source| self.attached_permanent(source))
                    == Some(permanent_id)
            }
            TriggerSubject::Matching {
                whose,
                predicate,
                another,
            } => {
                whose.matches(source_controller, permanent.controller, || {
                    Some(self.state[permanent.object].owner)
                }) && !(*another && permanent.object == source_object)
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
