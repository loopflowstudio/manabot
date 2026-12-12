// triggers.rs
// Triggered ability processing: event handling, trigger matching, and target selection.

use super::modes::ModeSelection;
use crate::flow::decision::EffectFrame;
use crate::state::ability::Modes;
use std::{collections::BTreeSet, sync::Arc};

use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind, AgentError},
    cards::content_pack::default_content_pack,
    flow::{
        combat::AttackTarget,
        event::{BlockerStatus, CombatPlayerHit, DamageTarget, EventKind, GameEvent},
        functioning_abilities::{trigger_functions_in_hand, StaticSource},
        game::{Game, GameState},
        statics::{Asker, BoardFeature, Characteristics},
        targeting::TargetStep,
        trigger::{
            DelayedTrigger, DelayedTriggerEvent, PendingTrigger, TriggerId, TriggerPlacement,
        },
        turn::{Bending, StepKind},
    },
    state::{
        ability::{
            effect_target_clauses, Ability, AbilityKey, AbilitySet, Actor, AttackSize,
            AttackedKind, ContextRead, DamageRecipientFilter, DelayedFrequency, Effect,
            EffectiveTrigger, GrantKey, HistoryTurn, InlineTrigger, KeywordAction,
            LinkedAbilitySource, Per, Program, SpellTargetFilter, SpellTargetQuantifier,
            TargetSpec, TriggerCarrier, TriggerCondition, TriggerRule, TriggerSubject, TurnStep,
        },
        binding::ObjectBinding,
        card::{CardDefId, CardType, PrintedCharacteristics, StaticAbility, StaticScope},
        game_object::{
            AbilitySource, ObjectId, ObjectKind, PermanentId, PermanentLki, PlayerId, Target,
            Timestamp,
        },
        permanent::CounterKind,
        stack_object::{Departed, StackObject, TriggeredAbilityOnStack},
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
    follows_departure: bool,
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
    follows_departure: bool,
}

/// A slot in the source's printed abilities or its ordered list of grants.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum TriggerAbility {
    Printed(usize),
    Granted(usize),
}

impl TriggerAbility {
    fn key(self, source: &TriggerSourceSnapshot) -> AbilityKey {
        match self {
            Self::Printed(index) => AbilityKey::printed(source.object, source.definition, index),
            Self::Granted(position) => AbilityKey::for_trigger(
                source.object,
                source.definition,
                &source.granted_abilities()[position],
            ),
        }
    }

    fn pending(self, id: TriggerId, source: &TriggerSourceSnapshot) -> PendingTrigger {
        let identity = AbilitySource::exact(source.object);
        match self {
            Self::Printed(index) => PendingTrigger::new(id, source.controller, identity, index),
            Self::Granted(position) => {
                let trigger = &source.granted_abilities()[position];
                let Ability::Triggered { condition, .. } = &trigger.ability;
                PendingTrigger {
                    inline: Some(Box::new(InlineTrigger {
                        event: TriggerCarrier::Condition(condition.clone()),
                        body: trigger.ability.trigger_rule().shown(None),
                    })),
                    inherited_from: trigger.inherited_from,
                    acquired: trigger.acquired.map(|grant| grant.key),
                    program: trigger.program,
                    ..PendingTrigger::new(id, source.controller, identity, trigger.slot)
                }
            }
        }
    }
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
                .map(|(position, grant)| (TriggerAbility::Granted(position), &grant.ability)),
        )
}

/// Per-entry filters peeled from wrappers (`FromZone`, `WasCreated`) when
/// matching a `Simultaneous` batch event.
#[derive(Clone, Copy, Default)]
struct BatchEntryFilter {
    from: Option<ZoneType>,
    was_created: bool,
    was_cast: bool,
    entered_or_cast_from: Option<ZoneType>,
}

impl BatchEntryFilter {
    fn combine(self, inner: Self) -> Option<Self> {
        if matches!((self.from, inner.from), (Some(a), Some(b)) if a != b) {
            return None;
        }
        Some(Self {
            from: self.from.or(inner.from),
            was_created: self.was_created || inner.was_created,
            was_cast: self.was_cast || inner.was_cast,
            entered_or_cast_from: self.entered_or_cast_from.or(inner.entered_or_cast_from),
        })
    }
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
    entry_filter: BatchEntryFilter,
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
    /// The matching damage of one simultaneous damage event, summed.
    DamageTotal(i32),
}

/// A live battlefield source's layered abilities.
#[derive(Clone)]
struct LiveTriggers {
    view: Arc<Characteristics>,
    /// Where the abilities it didn't print start in the view's list.
    granted_from: usize,
}

/// An event-time source. One captured before a possible departure carries
/// last-known facts (CR 603.6c, 704.3); one read from the current board
/// carries its live abilities until a trigger fires.
#[derive(Clone, serde::Serialize)]
pub(crate) struct TriggerSourceSnapshot {
    #[serde(rename = "card")]
    pub(crate) object: ObjectId,
    controller: PlayerId,
    #[serde(skip)]
    definition: CardDefId,
    pub(crate) lki: Option<Arc<PermanentLki>>,
    #[serde(skip)]
    live: Option<LiveTriggers>,
    /// A card discarded from hand: only its abilities that function in a
    /// hand see the discard (CR 113.6m, 603.10a).
    #[serde(skip)]
    discarded: bool,
    /// Extra occurrences of the source's triggers, counted on the board the
    /// snapshot was taken from when that board is gone by the time the
    /// triggers fire (CR 603.2d, 603.10a). `None`: the current board answers.
    #[serde(skip)]
    additional_triggers: Option<AdditionalTriggerCounts>,
}

/// Extra occurrences of a source's triggers: every cause, plus those only a
/// creature dying or attacking, or a life gain, adds (CR 603.2d). Every
/// captured source carries one, so the counts stay narrow.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AdditionalTriggerCounts {
    any: u16,
    on_creature_dies: u16,
    on_creature_attacks: u16,
    on_life_gain: u16,
}

impl AdditionalTriggerCounts {
    pub(crate) fn for_event(
        self,
        creature_dies: bool,
        creature_attacks: bool,
        life_gain: bool,
    ) -> usize {
        let mut times = usize::from(self.any);
        if creature_dies {
            times += usize::from(self.on_creature_dies);
        }
        if creature_attacks {
            times += usize::from(self.on_creature_attacks);
        }
        if life_gain {
            times += usize::from(self.on_life_gain);
        }
        times
    }
}

/// Whether `event` declares creatures as attackers (CR 508.1m). A creature
/// put onto the battlefield attacking never "attacks" (CR 508.4). A batch
/// holding the declaration also holds its taps, which attacking does not
/// cause (CR 508.1f), so batch watchers are never doubled.
fn is_creature_attacking_event(event: &GameEvent) -> bool {
    matches!(event, GameEvent::AttackersDeclared { attackers, .. } if !attackers.is_empty())
}

/// Whether `event` is `player` gaining life. A covered source shares the
/// doubler's "you", so another player's gain never counts.
fn is_life_gain_by(event: &GameEvent, player: PlayerId) -> bool {
    matches!(event, GameEvent::LifeChanged { player: gainer, gain_ordinal: 1.., .. } if *gainer == player)
}

impl TriggerSourceSnapshot {
    fn granted_abilities(&self) -> &[EffectiveTrigger] {
        match (&self.lki, &self.live) {
            (Some(lki), _) => &lki.granted_abilities,
            (None, Some(live)) => live
                .view
                .triggered_abilities
                .get(live.granted_from..)
                .unwrap_or_default(),
            (None, None) => &[],
        }
    }

    fn printed_abilities<'a>(&self, face: &'a PrintedCharacteristics) -> &'a [Ability] {
        match (&self.lki, &self.live) {
            (Some(lki), _) => lki.printed_triggers(face),
            (None, Some(live)) => live.view.printed_triggers(face),
            (None, None) => &face.abilities,
        }
    }

    /// The facts a fired trigger keeps about its source.
    fn fired_lki(&self, game: &Game) -> Option<Arc<PermanentLki>> {
        if self.live.is_some() {
            return game.snapshot_current_permanent(self.object).map(Arc::new);
        }
        self.lki.clone()
    }
}

impl From<PermanentLki> for TriggerSourceSnapshot {
    fn from(lki: PermanentLki) -> Self {
        Self {
            object: lki.object,
            controller: lki.controller,
            definition: lki.definition_id,
            lki: Some(Arc::new(lki)),
            live: None,
            discarded: false,
            additional_triggers: None,
        }
    }
}

/// One bit per event kind, with separate index bits for per-object entries
/// and state triggers (CR 603.8).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct EventKinds(u64);

impl EventKinds {
    pub(super) const NONE: Self = Self(0);
    pub(super) const ALL: Self = Self(u64::MAX);
    const STATE_TRIGGER: Self = Self(1 << 63);
    const ENTERS: Self = Self(1 << 62);
    const SELF_ENTERS: Self = Self(1 << 61);
    const LAND_ENTERS: Self = Self(1 << 60);

    pub(super) fn of(kind: EventKind) -> Self {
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

/// Per-object entry listeners have separate slots in the source index.
pub(super) fn indexed_condition_kinds(condition: &TriggerCondition) -> EventKinds {
    match condition.leaf() {
        TriggerCondition::EntersTheBattlefield {
            subject,
            per: Per::Object,
        } => match subject {
            TriggerSubject::This => EventKinds::SELF_ENTERS,
            TriggerSubject::Matching { predicate, .. }
                if predicate.card_type == Some(CardType::Land) =>
            {
                EventKinds::LAND_ENTERS
            }
            _ => EventKinds::ENTERS,
        },
        _ => condition_event_kinds(condition),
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
        // The loss that would match it ends a two-seat game first.
        TriggerCondition::ChosenPlayerLoses => EventKinds::NONE,
        TriggerCondition::Sacrificed { .. } | TriggerCondition::Exploits { .. } => {
            EventKinds::of(EventKind::PermanentSacrificed)
        }
        TriggerCondition::Championed { .. } => EventKinds::of(EventKind::PermanentChampioned),
        TriggerCondition::Casts { .. }
        | TriggerCondition::Expend(_)
        | TriggerCondition::YouCastThis
        | TriggerCondition::SpellTargetsOnlyThis { .. } => EventKinds::of(EventKind::SpellCast),
        TriggerCondition::CopiesSpell { .. } => EventKinds::of(EventKind::SpellCopied),
        TriggerCondition::Dies {
            per: Per::Batch, ..
        }
        | TriggerCondition::Dies {
            subject: TriggerSubject::GreatestPower(_),
            ..
        } => EventKinds::of(EventKind::DeathBatch),
        TriggerCondition::EntersTheBattlefield {
            per: Per::Batch, ..
        }
        | TriggerCondition::BecomesTapped {
            per: Per::Batch, ..
        }
        | TriggerCondition::PutsCountersOn {
            per: Per::Batch, ..
        }
        | TriggerCondition::PutIntoGraveyard {
            per: Per::Batch, ..
        }
        | TriggerCondition::DealsDamage {
            per: Per::Batch, ..
        } => EventKinds::of(EventKind::Simultaneous),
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
        TriggerCondition::ControlChanged { .. } => EventKinds::of(EventKind::ControlChanged),
        TriggerCondition::YouCycleThis => EventKinds::of(EventKind::CardCycled),
        TriggerCondition::Attacks { .. } => EventKinds::of(EventKind::AttackersDeclared),
        TriggerCondition::CrewsOrSaddles { .. } => EventKinds::of(EventKind::CrewsOrSaddles),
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
        TriggerCondition::PutIntoExile { .. } => EventKinds::of(EventKind::CardsExiled),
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
        TriggerCondition::BecomesTargeted {
            players, spells, ..
        } => {
            let mut kinds = EventKinds::of(EventKind::PermanentTargeted);
            if *players {
                kinds = kinds | EventKinds::of(EventKind::PlayerTargeted);
            }
            if *spells {
                kinds = kinds | EventKinds::of(EventKind::SpellTargeted);
            }
            kinds
        }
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
        | TriggerCondition::Trains { .. }
        | TriggerCondition::Chapter { .. } => EventKinds::of(EventKind::CountersPut),
        TriggerCondition::PutsCountersOn { players, .. } => {
            let kinds = EventKinds::of(EventKind::CountersPut);
            if *players {
                kinds | EventKinds::of(EventKind::PlayerCountersPut)
            } else {
                kinds
            }
        }
        TriggerCondition::BecomesClassLevel(_) => EventKinds::of(EventKind::ClassLevelGained),
        TriggerCondition::LastCounterRemoved { .. } => {
            EventKinds::of(EventKind::LastCounterRemoved)
        }
        condition if condition.is_state() => EventKinds::STATE_TRIGGER,
        wrapper => unreachable!("TriggerCondition::leaf left wrapper {wrapper:?}"),
    }
}

/// The amount a fired trigger binds from its event (`EffectValue::TriggeringAmount`):
/// the damage of its own combat hit, combat total, or damage event, the life
/// a player actually gained or lost, or the number of matching cards in a batch.
fn event_amount(event: &GameEvent, member: &TriggerMember) -> i32 {
    match (event, member) {
        (_, TriggerMember::CombatHit(hit)) => hit.amount,
        (_, TriggerMember::Cards(cards)) => cards.len() as i32,
        // "Attack with one or more creatures ... that many": the attackers
        // declared, even if some leave before resolution (CR 508.3a).
        (_, TriggerMember::AttackBatch(attackers)) => attackers.len() as i32,
        (_, TriggerMember::CombatTotal(_, total)) => *total as i32,
        (_, TriggerMember::DamageTotal(total)) => *total,
        // "That much" is the life gained or lost.
        (GameEvent::LifeChanged { old, new, .. }, _) => (new - old).abs(),
        (GameEvent::DamageDealt { amount, .. }, _) => *amount as i32,
        (GameEvent::PermanentDealtDamage { amount, .. }, _) => *amount,
        (GameEvent::CountersPut { count, .. } | GameEvent::PlayerCountersPut { count, .. }, _) => {
            *count
        }
        _ => 0,
    }
}

/// The event that reports a keyword action.
fn keyword_action_event(action: KeywordAction) -> EventKind {
    match action {
        KeywordAction::Search => EventKind::LibrarySearched,
        KeywordAction::Scry => EventKind::Scried,
        KeywordAction::Surveil => EventKind::Surveilled,
        KeywordAction::Connive => EventKind::Connived,
        KeywordAction::Proliferate => EventKind::Proliferated,
        KeywordAction::FaceDilemma => EventKind::FacedDilemma,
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
        GameEvent::Connived { player } => Some((*player, KeywordAction::Connive)),
        GameEvent::Proliferated { player } => Some((*player, KeywordAction::Proliferate)),
        GameEvent::FacedDilemma { player } => Some((*player, KeywordAction::FaceDilemma)),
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
        StepKind::PostcombatMain => Some(TurnStep::SecondMain),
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
    /// The source as it is now, with no facts to outlive the current board.
    fn live(&self, game: &Game) -> TriggerSourceSnapshot {
        match self.location {
            TriggerLocation::Battlefield(id) => {
                let permanent = game.state.permanents[id]
                    .as_ref()
                    .expect("indexed permanent");
                let definition = game.copiable_object(self.object);
                let view = game.layer_view(id);
                TriggerSourceSnapshot {
                    object: self.object,
                    controller: permanent.controller,
                    definition: definition.definition_id,
                    lki: None,
                    live: Some(LiveTriggers {
                        granted_from: view.printed_triggers(&definition).len(),
                        view,
                    }),
                    discarded: false,
                    additional_triggers: None,
                }
            }
            TriggerLocation::Command(controller) => TriggerSourceSnapshot {
                object: self.object,
                controller,
                definition: game.state[self.object].definition_id,
                lki: None,
                live: None,
                discarded: false,
                additional_triggers: None,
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
    pub(super) fn objects_for(&self, kind: EventKind) -> impl Iterator<Item = ObjectId> + '_ {
        self.sources(EventKinds::of(kind)).map(|entry| entry.object)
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
}

impl Game {
    /// A waiting trigger keeps the definition of the appearance that fired it.
    pub(crate) fn pending_trigger_definition(&self, trigger: &PendingTrigger) -> CardDefId {
        trigger.source_lki.as_ref().map_or_else(
            || {
                trigger
                    .source_object()
                    .and_then(|source| self.observed_source_definition(source))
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
            trigger.source_object()?,
            self.pending_trigger_definition(trigger),
        )
        .map(Arc::as_ref)
    }

    pub(crate) fn pending_trigger_rule<'a>(
        &'a self,
        trigger: &'a PendingTrigger,
    ) -> Option<TriggerRule<'a>> {
        if let Some(inline) = &trigger.inline {
            return Some(inline.rule());
        }
        self.pending_trigger_face(trigger)?
            .abilities
            .get(trigger.ability_index)
            .map(Ability::trigger_rule)
    }

    /// The program a pending frame projects, by the stacked rule
    /// (`stacked_trigger_program`).
    pub(crate) fn pending_trigger_program(
        &self,
        trigger: &PendingTrigger,
    ) -> Option<crate::state::ability::TriggerRuleBody> {
        let rule = self.pending_trigger_rule(trigger)?;
        let chosen_modes = trigger.final_modes();
        let show_program = trigger.program
            || crate::flow::resolution::catalog_join_misses(
                rule,
                trigger.inherited_from.or_else(|| {
                    trigger
                        .inline
                        .is_none()
                        .then(|| self.pending_trigger_definition(trigger))
                }),
                trigger.ability_index,
                chosen_modes,
            );
        show_program.then(|| rule.shown(chosen_modes))
    }

    pub(super) fn placing_trigger(&self) -> Option<&PendingTrigger> {
        self.state.trigger_placement.as_ref()?.placing.as_ref()
    }

    pub(super) fn placing_trigger_mut(&mut self) -> Option<&mut PendingTrigger> {
        self.state
            .trigger_placement_mut()
            .as_mut()?
            .placing
            .as_mut()
    }

    pub(crate) fn flush_triggers(&mut self) -> Option<ActionSpace> {
        if matches!(
            &self.pending_choice,
            Some(super::game::PendingChoice::DivideAmount { parent, .. })
                if matches!(parent.as_ref(), super::game::DivisionParent::Trigger { .. })
        ) {
            return self.pending_choice_action_space();
        }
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
                let when_kicked = rule.when_kicked;
                match self.trigger_mode_selection(&trigger, rule) {
                    ModeSelection::Impossible => continue,
                    ModeSelection::Complete => {
                        trigger.modes_chosen = true;
                        self.finish_mode_choice(
                            trigger.controller,
                            when_kicked,
                            trigger.chosen_modes.len(),
                        );
                    }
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
            match self.advance_trigger_targets(&mut trigger) {
                TargetStep::Impossible => continue 'placement,
                TargetStep::Complete => self.place_triggered_ability_on_stack(trigger),
                TargetStep::Offer(offer) => {
                    self.state.trigger_placement_mut().as_mut().unwrap().placing = Some(trigger);
                    return Some(offer.into_action_space());
                }
                TargetStep::Divide { slots, total } => {
                    self.begin_trigger_division(trigger, slots, total);
                    if let Some(space) = self.pending_choice_action_space() {
                        return Some(space);
                    }
                }
            }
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
        let source = trigger
            .source_ref()
            .filter(|_| rule.unchosen || rule.unchosen_this_turn)
            .and_then(|object| self.lookup_current_permanent(object).ok())
            .and_then(|id| self.state.permanents[id].as_ref());
        self.mode_selection(
            trigger.controller,
            rule,
            &trigger.chosen_modes,
            trigger.x,
            |index| {
                !source.is_some_and(|permanent| permanent.has_chosen_mode(index))
                    && self.trigger_mode_targets_available(
                        trigger,
                        &effect_target_clauses(&rule.modes[index]),
                    )
            },
        )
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
        let source = trigger
            .source_ref()
            .filter(|_| rule.unchosen || rule.unchosen_this_turn);
        let this_turn = rule.unchosen_this_turn;
        let placing = self.placing_trigger_mut().expect("validated trigger");
        placing.chosen_modes.push(mode);
        if let Some(permanent) =
            source.and_then(|object| self.lookup_current_permanent(object).ok())
        {
            self.state.record_chosen_mode(permanent, mode, this_turn);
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
            let when_kicked = rule.when_kicked;
            let placing = self.placing_trigger_mut().expect("validated trigger");
            placing.modes_chosen = true;
            let chosen = placing.chosen_modes.len();
            self.finish_mode_choice(player, when_kicked, chosen);
            return Ok(());
        }
        self.trigger_target_action(player, None)
    }

    pub(crate) fn choose_trigger(
        &mut self,
        player: PlayerId,
        id: TriggerId,
    ) -> Result<(), AgentError> {
        let placement = self
            .state
            .trigger_placement_mut()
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
        let source_definition_id = trigger
            .source_identity
            .map(|_| self.pending_trigger_definition(&trigger));
        let source_face = source_definition_id.and_then(|definition| {
            let face = self
                .source_face(trigger.source_object()?, definition)
                .expect("placing trigger has a source face");
            (!default_content_pack()
                .definition(definition)
                .is_some_and(|row| Arc::ptr_eq(face, &row.printed)))
            .then(|| face.clone())
        });
        let id = self.state.id_gen_mut().next_id();
        let answers = trigger.targets.answers;
        self.emit_targeted(
            &answers.chosen,
            Target::StackAbility(id),
            trigger.controller,
        );
        self.push_to_stack(StackObject::TriggeredAbility(TriggeredAbilityOnStack {
            source_face,
            triggering_amount: trigger.triggering_amount,
            program: trigger.program,
            remembered: trigger.remembered,
            source_transforms: trigger.source_lki.as_ref().map_or(0, |lki| lki.transforms),
            id,
            controller: trigger.controller,
            source_identity: trigger.source_identity,
            follows_departure: trigger.follows_departure,
            source_lki: trigger.source_lki,
            source_definition_id,
            ability_index: trigger.ability_index,
            answers,
            context: trigger.context,
            departed: trigger.departed,
            player: trigger.player,
            kicked: trigger.kicked,
            x: trigger.x,
            spent: trigger.spent,
            chosen_modes: trigger.chosen_modes,
            inline: trigger.inline,
            inherited_from: trigger.inherited_from,
            acquired: trigger.acquired,
        }));
        #[cfg(any(test, feature = "python"))]
        if let Some(batch) = &mut self.external_trigger_batch {
            batch.record(trigger.id, id);
        }
        self.presentation_placing(trigger.id);
        let source_object = trigger.source_identity.map(AbilitySource::object);
        self.emit(GameEvent::AbilityTriggered {
            source_object,
            controller: trigger.controller,
            ability: id,
            attacker: trigger.attacker,
        });
        self.state.priority_mut().on_stack_grown();
    }

    #[cfg(test)]
    pub(crate) fn legal_targets_for_spec(
        &self,
        spec: &TargetSpec,
        controller: PlayerId,
    ) -> Vec<Target> {
        self.target_candidates(spec, controller, None)
            .filter(|&target| self.test_target_is_legal(target, spec, controller))
            .collect()
    }

    /// Visit each domain once across alternatives. Spells and abilities share
    /// the same newest-first stack order in offers and replays.
    pub(super) fn target_candidates<'a>(
        &'a self,
        spec: &'a TargetSpec,
        controller: PlayerId,
        linked: Option<LinkedAbilitySource>,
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
        let exiled = SEATS
            .into_iter()
            .filter(move |&owner| {
                !spec.exiled_with_source
                    && spec.exile_predicates(controller, owner).next().is_some()
            })
            .flat_map(|owner| {
                self.state
                    .zones
                    .zone_objects(ZoneType::Exile, owner)
                    .iter()
                    .copied()
            })
            .chain(
                linked
                    .filter(|_| spec.exiled_with_source)
                    .into_iter()
                    .flat_map(|linked| self.state.exiled_with(linked)),
            )
            .map(Target::ExiledCard);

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

        let battlefield = spec
            .permanent_clause()
            .into_iter()
            .flat_map(move |clause| clause.battlefield_seats(controller))
            .flat_map(|seat| self.iter_battlefield_permanents(seat))
            .map(Target::Permanent);
        players
            .chain(graveyards)
            .chain(exiled)
            .chain(stack)
            .chain(battlefield)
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

    /// Offer an activation (CR 602.2b, 605.3b) to the abilities watching
    /// for one. Mana abilities activate inside payments, so nothing is
    /// recorded while no ability could trigger, and whether the ability was an
    /// exhaust ability is read only then.
    pub(crate) fn emit_ability_activated(
        &mut self,
        player: PlayerId,
        source_object: ObjectId,
        stack_ability: Option<crate::state::game_object::PublicId>,
        exhaust: impl FnOnce(&Self) -> bool,
    ) {
        if self.watches(EventKinds::of(EventKind::AbilityActivated)) {
            let exhaust = exhaust(self);
            self.emit_trigger_event(GameEvent::AbilityActivated {
                player,
                source_object,
                exhaust,
                stack_ability,
            });
        }
    }

    /// Close the open simultaneous batch so the next commit is its own (CR
    /// 603.2c). Nothing is recorded unless a "one or more" trigger is watching.
    pub(crate) fn break_simultaneous_batch(&mut self) {
        if !self.state.pending_events.is_empty()
            && self.watches(EventKinds::of(EventKind::Simultaneous))
        {
            self.emit_trigger_event(GameEvent::BatchBreak);
        }
    }

    /// Match pending committed events against the applicable exact sources.
    pub(crate) fn process_game_events(&mut self) {
        self.drain_pending_events(None, &[]);
    }

    /// Pre-batch watchers for cards leaving a graveyard or entering exile.
    pub(super) fn departure_sources(&self) -> Vec<TriggerSourceSnapshot> {
        self.snapshot_lookback_sources(
            EventKinds::of(EventKind::CardsLeftGraveyard) | EventKinds::of(EventKind::CardsExiled),
        )
    }

    /// One "put into exile" occurrence for every card this batch exiled.
    fn check_exile_batch_triggers(
        &mut self,
        events: &[GameEvent],
        departure_sources: &[TriggerSourceSnapshot],
    ) {
        let mut cards = events.iter().filter_map(|event| match event {
            GameEvent::CardMoved {
                object_id,
                departed,
                from: Some(from),
                to: ZoneType::Exile,
                ..
            } if *from != ZoneType::Exile
                && matches!(
                    self.state.objects.provenance(*object_id),
                    Some((_, _, ObjectKind::Card))
                ) =>
            {
                Some((departed.unwrap_or(*object_id), *from))
            }
            _ => None,
        });
        let kind = EventKinds::of(EventKind::CardsExiled);
        let Some(first) = cards.next() else { return };
        if departure_sources.is_empty()
            && self.state.delayed_triggers.is_empty()
            && !self.watches(kind)
        {
            return;
        }
        let cards = std::iter::once(first).chain(cards).collect();
        let event = GameEvent::CardsExiled { cards };
        // Moves outside a snapshotted batch have no watcher to look back to.
        if departure_sources.is_empty() {
            let sources = self.indexed_sources(kind);
            self.check_triggers_for_event(&event, &sources, None, &[]);
        } else {
            self.check_triggers_for_event(&event, departure_sources, None, &[]);
        }
    }

    /// Leaves-the-battlefield triggers look back to the whole pre-batch
    /// battlefield. Other triggers see the completed battlefield.
    pub(crate) fn process_event_batch(
        &mut self,
        before: &[TriggerSourceSnapshot],
        departure_sources: &[TriggerSourceSnapshot],
    ) {
        self.drain_pending_events(Some(before), departure_sources);
    }

    fn drain_pending_events(
        &mut self,
        before: Option<&[TriggerSourceSnapshot]>,
        departure_sources: &[TriggerSourceSnapshot],
    ) {
        while !self.state.pending_events.is_empty() {
            // Triggered abilities see the designation a storied permanent
            // grants as the batch's events finish (CR 702.195a, 603.2d).
            self.sync_enduring_story();
            let events = std::mem::take(self.state.pending_events_mut());
            self.check_recipient_damage_triggers(&events);
            if !departure_sources.is_empty() {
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
                            departure_sources,
                            None,
                            &[],
                        );
                    }
                }
            }
            self.check_exile_batch_triggers(&events, departure_sources);
            let mut prior_controllers: Vec<(ObjectId, PlayerId)> = Vec::new();
            for event in &events {
                if let GameEvent::ControlChanged { object, from, .. } = event {
                    if !prior_controllers.iter().any(|&(id, _)| id == *object) {
                        prior_controllers.push((*object, *from));
                    }
                }
            }
            for commit in events.split_inclusive(|event| matches!(event, GameEvent::BatchBreak)) {
                let arrivals: Vec<ObjectId> = commit
                    .iter()
                    .filter_map(|event| match event {
                        GameEvent::CardMoved {
                            object_id,
                            to: ZoneType::Graveyard,
                            ..
                        } => Some(*object_id),
                        _ => None,
                    })
                    .collect();
                for event in commit {
                    let waiting = self.state.pending_triggers.len();
                    match (event, before) {
                        (
                            GameEvent::CardMoved {
                                from: Some(ZoneType::Battlefield),
                                ..
                            },
                            Some(before),
                        ) => {
                            let after = self.indexed_sources(EventKinds::of(event.kind()));
                            self.check_triggers_for_event(event, &after, Some(before), &arrivals);
                        }
                        (
                            GameEvent::PermanentSacrificed { .. } | GameEvent::DeathBatch { .. },
                            Some(before),
                        ) => {
                            self.check_triggers_for_event(event, before, None, &arrivals);
                        }
                        (GameEvent::ControlChanged { .. }, _) if !prior_controllers.is_empty() => {
                            // CR 603.10d: abilities that trigger when a player loses control of
                            // a permanent look back to the board immediately before the change.
                            let after = self.trigger_ability_sources(event);
                            let before_control: Vec<_> = after
                                .iter()
                                .cloned()
                                .map(|mut source| {
                                    if let Some(&(_, prior)) = prior_controllers
                                        .iter()
                                        .find(|&&(object, _)| object == source.object)
                                    {
                                        source.controller = prior;
                                    }
                                    source
                                })
                                .collect();
                            self.check_triggers_for_event(
                                event,
                                &after,
                                Some(&before_control),
                                &arrivals,
                            );
                        }
                        _ => {
                            let sources = self.trigger_ability_sources(event);
                            self.check_triggers_for_event(event, &sources, None, &arrivals);
                        }
                    }
                    self.speed_triggers(event);
                    self.decayed_triggers(event);
                    self.presentation_triggers(event, waiting);
                }
            }
            // CR 603.2c: "one or more" triggers see each commit at once.
            let sources = self.indexed_sources(EventKinds::of(EventKind::Simultaneous));
            let has_delayed = self.state.delayed_triggers.iter().any(|t| {
                matches!(
                    &t.event,
                    DelayedTriggerEvent::Whenever(condition)
                    | DelayedTriggerEvent::OnTurn { condition, .. }
                        if condition_event_kinds(condition).contains(EventKind::Simultaneous)
                )
            });
            if sources.is_empty() && !has_delayed {
                continue;
            }
            for commit in events.split(|event| matches!(event, GameEvent::BatchBreak)) {
                if !commit.iter().any(|event| {
                    matches!(
                        event,
                        GameEvent::PermanentTapped { .. }
                            | GameEvent::CardMoved { .. }
                            | GameEvent::CountersPut { .. }
                            | GameEvent::PlayerCountersPut { .. }
                            | GameEvent::DamageDealt { .. }
                    )
                }) {
                    continue;
                }
                let batch = GameEvent::Simultaneous {
                    events: commit.to_vec(),
                };
                let waiting = self.state.pending_triggers.len();
                self.check_triggers_for_event(&batch, &sources, None, &[]);
                self.presentation_triggers(&batch, waiting);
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
            self.check_triggers_for_event(&event, &sources, None, &[]);
        }
    }

    /// Match printed and granted triggers against the selected source snapshot.
    fn firing_triggers<'a>(
        &self,
        event: &GameEvent,
        sources: &'a [TriggerSourceSnapshot],
        accepts: impl Fn(&TriggerCondition) -> bool,
        training_attackers: &mut Option<BTreeSet<PermanentId>>,
    ) -> Vec<FiredTrigger<'a>> {
        let mut fired = Vec::new();
        for source in sources {
            let face = self
                .source_face(source.object, source.definition)
                .expect("source face");
            let printed = source.printed_abilities(face);
            let granted = source.granted_abilities();
            for (origin, ability) in trigger_abilities(printed, granted) {
                let Ability::Triggered {
                    condition, program, ..
                } = ability;
                if source.discarded && !trigger_functions_in_hand(condition) {
                    continue;
                }
                let Some((leaf, once, entry_filter)) =
                    self.match_trigger_wrappers(condition, event, source.object, source.controller)
                else {
                    continue;
                };
                let key = origin.key(source);
                // A wholly optional once-per-turn ability stops triggering
                // after its option is taken. Unlike "triggers only once,"
                // matching the event does not itself spend the use.
                // A target clause around the option (Carpet of Flowers) keeps the
                // limit: no target is chosen for a trigger that cannot happen.
                // The option may sit under a target clause and an `If` that
                // keeps a zero-sized use from being offered.
                fn is_once_on_use(effects: &[Effect]) -> bool {
                    match effects {
                        [Effect::MayOnceEachTurn { .. }] => true,
                        [Effect::TargetClause { effects, .. }] => is_once_on_use(effects),
                        [Effect::If {
                            then, otherwise, ..
                        }] => otherwise.is_empty() && is_once_on_use(then),
                        _ => false,
                    }
                }
                let once_on_use =
                    matches!(program, Program::Effects(effects) if is_once_on_use(effects));
                if (once || once_on_use) && self.once_each_turn_spent(key) {
                    continue;
                }
                let rule = ability.trigger_rule();
                let mut copies = once.then_some(1);
                let mut emitted = false;
                let owner = TriggerOwner {
                    object: source.object,
                    controller: source.controller,
                    present: true,
                    // CR 607.2a, 607.5: a linked exile must share the ability set.
                    set: Some(match key.set {
                        AbilitySet::Printed(face) => Self::printed_set(face),
                        acquired => acquired,
                    }),
                    entry_filter,
                };
                self.collect_occurrences(
                    leaf,
                    event,
                    owner,
                    training_attackers,
                    &mut |leaf, member| {
                        if !accepts(leaf) || once && emitted {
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
                        let count = *copies.get_or_insert_with(|| {
                            1 + self.additional_trigger_times(source, condition, owner, event)
                        });
                        fired.extend(std::iter::repeat_n(
                            FiredTrigger {
                                source,
                                ability: origin,
                                context,
                                remembered,
                                player: self.event_player(leaf, event, &member),
                                amount: event_amount(event, &member),
                                once,
                                follows_departure: self.trigger_follows_departure(
                                    leaf,
                                    source.object,
                                    source.lki.as_deref(),
                                    event,
                                    &member,
                                ),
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

    fn trigger_follows_departure(
        &self,
        leaf: &TriggerCondition,
        source: ObjectId,
        lki: Option<&PermanentLki>,
        event: &GameEvent,
        member: &TriggerMember,
    ) -> bool {
        let Some(subject) = leaf.departure_subject() else {
            return false;
        };
        // CR 400.7e follows the object that triggered this occurrence, not
        // just any object that moved in the same event.
        let source_moved = match (event, member) {
            (GameEvent::DeathBatch { deaths }, TriggerMember::Cards(arrivals)) => deaths
                .iter()
                .any(|death| death.departed == source && arrivals.contains(&death.arrival)),
            (GameEvent::PermanentSacrificed { object_id, .. }, _) => *object_id == source,
            _ => event.departed_object() == Some(source),
        };
        source_moved
            // CR 400.7f also covers an Aura that goes to the graveyard after
            // its host leaves. Equipment does not get that exception.
            || (matches!(subject, TriggerSubject::Attached)
                && lki.or_else(|| self.object_lki(source)).map_or_else(
                    || {
                        self.lookup_current_permanent(source)
                            .is_ok_and(|id| self.layer_view(id).has_subtype("Aura"))
                    },
                    |lki| lki.battlefield.subtypes.iter().any(|subtype| subtype == "Aura"),
                ))
    }

    /// CR 603.2g: an entry the battlefield's `SuppressEntersTriggers` statics
    /// cover triggers nothing, whether matched alone or inside a batch.
    fn entry_triggers_suppressed(&self, event: &GameEvent) -> bool {
        let GameEvent::CardMoved {
            object_id,
            to: ZoneType::Battlefield,
            ..
        } = event
        else {
            return false;
        };
        self.may_have_board_feature(BoardFeature::SuppressEnters)
            && self
                .lookup_current_permanent(*object_id)
                .ok()
                .is_some_and(|id| {
                    self.has_functioning_static(None, |source, ability| {
                        matches!(ability, crate::state::card::StaticAbility::SuppressEntersTriggers(predicate)
                        if self.permanent_matches_predicate(id, predicate, Asker::Source(source.object)))
                    })
                })
    }

    fn check_triggers_for_event(
        &mut self,
        event: &GameEvent,
        sources: &[TriggerSourceSnapshot],
        before_move: Option<&[TriggerSourceSnapshot]>,
        graveyard_arrivals: &[ObjectId],
    ) {
        if self.entry_triggers_suppressed(event) {
            return;
        }
        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.trigger_sources += sources.len() as u64);
        let mut training_attackers = None;
        self.graveyard_triggers(event, graveyard_arrivals, &mut training_attackers);
        self.cast_triggers(event);
        self.delayed_triggers_for_event(event, &mut training_attackers);
        let fired = if let Some(before_move) = before_move {
            let looks_back = |leaf: &TriggerCondition| match event {
                GameEvent::ControlChanged { .. } => matches!(
                    leaf,
                    TriggerCondition::ControlChanged {
                        from: Actor::You,
                        ..
                    }
                ),
                _ => leaf.is_battlefield_departure(),
            };
            let mut fired =
                self.firing_triggers(event, before_move, looks_back, &mut training_attackers);
            fired.extend(self.firing_triggers(
                event,
                sources,
                |leaf| !looks_back(leaf),
                &mut training_attackers,
            ));
            // Keep occurrence IDs in source and ability order across both views.
            fired.sort_by_key(|trigger| (trigger.source.object, trigger.ability));
            fired
        } else {
            self.firing_triggers(event, sources, |_| true, &mut training_attackers)
        };

        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.triggers_found += fired.len() as u64);
        let mut source_lki: Option<(&TriggerSourceSnapshot, Option<Arc<PermanentLki>>)> = None;
        for FiredTrigger {
            context,
            remembered,
            player,
            amount,
            once,
            follows_departure,
            source,
            ability,
        } in fired
        {
            let source_object = source.object;
            let attacker = match event {
                GameEvent::AttackersDeclared { attackers, .. } => attackers
                    .iter()
                    .copied()
                    .find(|id| self.permanent_object(*id) == Some(source.object)),
                _ => None,
            };
            if once {
                let key = ability.key(source);
                if self.once_each_turn_spent(key) {
                    continue;
                }
                self.spend_once_each_turn(key);
            }
            // One source's triggers share its facts.
            if !matches!(&source_lki, Some((captured, _)) if std::ptr::eq(*captured, source)) {
                source_lki = Some((source, source.fired_lki(self)));
            }
            let mut trigger = PendingTrigger {
                follows_departure,
                triggering_amount: amount,
                source_lki: source_lki.as_ref().and_then(|(_, lki)| lki.clone()),
                context,
                remembered,
                player,
                attacker,
                ..ability.pending(self.next_trigger_id(), source)
            };
            // CR 400.7d, 702.190: a permanent's other triggers also remember
            // whether its spell was cast with an alternative or additional cost.
            if let Some(spell) = self.state.spell_entry(source_object) {
                trigger.kicked = spell.kicked;
                if let Some(keyword) = spell.cast_keyword {
                    trigger.spent.cast_with(keyword);
                }
            }
            match event {
                // CR 702.29: cycling {X}'s trigger knows the X it was paid with.
                GameEvent::CardCycled { x, .. } => trigger.x = i32::from(*x),
                // CR 107.3m, 400.7d: an entering permanent's own trigger
                // remembers the choices and payment from its spell.
                GameEvent::CardMoved {
                    object_id,
                    to: ZoneType::Battlefield,
                    ..
                } if *object_id == source_object => {
                    if let Some(spell) = self.state.spell_entry(source_object) {
                        trigger.x = i32::from(spell.x);
                        trigger.spent = spell.payment.clone().unwrap_or_default();
                        // CR 707.10: a copy was never cast but copies the cast choice.
                        if let (None, Some(keyword)) = (&spell.payment, spell.cast_keyword) {
                            trigger.spent.cast_with(keyword);
                        }
                    }
                }
                GameEvent::Simultaneous { events }
                    if events.iter().any(|inner| {
                        matches!(
                            inner,
                            GameEvent::CardMoved {
                                object_id,
                                to: ZoneType::Battlefield,
                                ..
                            } if *object_id == source_object
                        )
                    }) =>
                {
                    if let Some(spell) = self.state.spell_entry(source_object) {
                        trigger.x = i32::from(spell.x);
                        trigger.spent = spell.payment.clone().unwrap_or_default();
                        // CR 707.10: a copy was never cast but copies the cast choice.
                        if let (None, Some(keyword)) = (&spell.payment, spell.cast_keyword) {
                            trigger.spent.cast_with(keyword);
                        }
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
            entry_filter,
            ..
        } = owner;
        let matches_subject = |subject: &TriggerSubject, id| {
            self.subject_matches_permanent(subject, source_object, source_controller, id)
        };
        let matches_predicate = |id, predicate: &crate::state::predicate::CardPredicate| {
            self.permanent_matches_predicate(id, predicate, Asker::Source(source_object))
        };
        match (condition, event) {
            (TriggerCondition::AnyOf(alternatives), _) => {
                for alternative in alternatives {
                    if !condition_event_kinds(alternative).contains(event.kind()) {
                        continue;
                    }
                    let Some((leaf, _, inner_filter)) = self.match_trigger_wrappers(
                        alternative,
                        event,
                        source_object,
                        source_controller,
                    ) else {
                        continue;
                    };
                    let Some(combined_filter) = entry_filter.combine(inner_filter) else {
                        continue;
                    };
                    let mut matched = false;
                    self.collect_occurrences(
                        leaf,
                        event,
                        TriggerOwner {
                            entry_filter: combined_filter,
                            ..owner
                        },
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
                let matching_attackers = match *size {
                    AttackSize::MatchingAtLeast(_) => attackers
                        .iter()
                        .filter(|&&id| matches_subject(subject, id))
                        .count(),
                    _ => 0,
                };
                let matching = candidates.iter().copied().filter(|&id| {
                    let target = destination(id);
                    let size_matches = match *size {
                        AttackSize::Any => true,
                        AttackSize::Alone => attackers.len() == 1,
                        AttackSize::AtLeast(n) => attackers.len() >= usize::from(n),
                        AttackSize::MatchingAtLeast(n) => matching_attackers >= usize::from(n),
                        AttackSize::Exact(n) => attackers.len() == usize::from(n),
                        AttackSize::AloneAtDefender => !attackers
                            .iter()
                            .any(|&other| other != id && destination(other) == target),
                        AttackSize::AtLeastAtDefender(n) => {
                            attackers
                                .iter()
                                .filter(|&&other| destination(other) == target)
                                .count()
                                >= usize::from(n)
                        }
                        AttackSize::AtLeastAtPlayerAndPlaneswalkers(n) => {
                            let defending = |id| match destination(id) {
                                AttackTarget::Player(p) => p == source_controller,
                                AttackTarget::Permanent(object) => {
                                    self.source_controller(object) == Some(source_controller)
                                }
                            };
                            attackers.iter().filter(|&&other| defending(other)).count()
                                >= usize::from(n)
                        }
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
                        && (*attacked_kind == AttackedKind::Any
                            || matches!(target, AttackTarget::Player(_)))
                        && nth.is_none_or(ordinal_matches)
                        && matches_subject(subject, id)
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
                GameEvent::BlocksAssigned(assignments),
            ) => {
                for assignment in assignments {
                    let Some((blocker, status)) = assignment.blocker else {
                        continue;
                    };
                    if status == BlockerStatus::EnteredBlocking
                        || !matches_subject(subject, blocker)
                    {
                        continue;
                    }
                    let bound = match attacker {
                        None if status == BlockerStatus::NewlyBlocking => blocker,
                        Some(predicate) if matches_predicate(assignment.attacker, predicate) => {
                            assignment.attacker
                        }
                        _ => continue,
                    };
                    emit(condition, TriggerMember::Combatant(bound));
                }
            }
            (
                TriggerCondition::BecomesBlocked { subject, by },
                GameEvent::BlocksAssigned(assignments),
            ) => {
                for assignment in assignments {
                    if !matches_subject(subject, assignment.attacker) {
                        continue;
                    }
                    let bound = match (by, assignment.blocker) {
                        (None, _) if assignment.became_blocked => assignment.attacker,
                        (Some(predicate), Some((blocker, _)))
                            if matches_predicate(blocker, predicate) =>
                        {
                            blocker
                        }
                        _ => continue,
                    };
                    emit(condition, TriggerMember::Combatant(bound));
                }
            }
            (
                TriggerCondition::Dies {
                    subject: TriggerSubject::GreatestPower(subject),
                    ..
                },
                GameEvent::DeathBatch { deaths },
            ) => {
                // One trigger per qualifying creature, ties included
                // (CR 603.10a): each is judged against the board as it was
                // immediately before the whole batch left.
                let mut greatest_power = [None; 2];
                for death in deaths {
                    if !self.subject_matches_moved(
                        subject,
                        source_object,
                        source_controller,
                        source_was_on_battlefield,
                        (death.arrival, death.controller),
                        Some(death.departed),
                    ) {
                        continue;
                    }
                    let Some(creature) = self
                        .object_lki(death.departed)
                        .filter(|lki| lki.was_creature())
                    else {
                        continue;
                    };
                    let greatest = &mut greatest_power[death.controller.0];
                    if greatest.is_none() {
                        *greatest = self.greatest_power_before_deaths(death.controller, deaths);
                    }
                    if *greatest == Some(creature.power) {
                        emit(condition, TriggerMember::Cards(vec![death.arrival]));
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
            (TriggerCondition::PutIntoExile { from }, GameEvent::CardsExiled { cards }) => {
                let matching: Vec<_> = cards
                    .iter()
                    .filter(|(_, zone)| from.contains(*zone))
                    .map(|&(card, _)| card)
                    .collect();
                if !matching.is_empty() {
                    emit(condition, TriggerMember::Cards(matching));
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
            // "One or more [subject] deal combat damage to a player": once
            // for each player they hit, with the damage they dealt in total.
            (
                TriggerCondition::DealsCombatDamage {
                    subject,
                    to: Some(to),
                    per: Per::Batch,
                },
                GameEvent::CombatDamageToPlayers { hits },
            ) => {
                let mut batches: Vec<CombatPlayerHit> = Vec::new();
                for hit in hits {
                    if !self.hit_matches(hit, subject, *to, source_object, source_controller) {
                        continue;
                    }
                    match batches.iter_mut().find(|b| b.recipient == hit.recipient) {
                        Some(batch) => batch.amount += hit.amount,
                        None => batches.push(*hit),
                    }
                }
                for batch in batches {
                    emit(condition, TriggerMember::CombatHit(batch));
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
            (
                TriggerCondition::DealsDamage {
                    per: Per::Batch,
                    min_amount,
                    ..
                },
                _,
            ) => {
                if let GameEvent::Simultaneous { events } = event {
                    let total = events
                        .iter()
                        .filter_map(|inner| match inner {
                            GameEvent::DamageDealt { amount, .. }
                                if self.batch_member_fires(condition, owner, inner) =>
                            {
                                Some(*amount as i32)
                            }
                            _ => None,
                        })
                        .fold(0i32, i32::saturating_add);
                    if total > 0 && min_amount.is_none_or(|min| total as u32 >= min) {
                        emit(condition, TriggerMember::DamageTotal(total));
                    }
                }
            }
            _ if condition_event_kinds(condition) == EventKinds::of(EventKind::Simultaneous) => {
                if let GameEvent::Simultaneous { events } = event {
                    let mut fired = events
                        .iter()
                        .filter(|inner| self.batch_member_fires(condition, owner, inner))
                        .peekable();
                    if fired.peek().is_none() {
                    } else if matches!(condition, TriggerCondition::EntersTheBattlefield { .. }) {
                        // "One or more ... enter": bind the ones that did.
                        let entered = fired
                            .filter_map(|inner| match inner {
                                GameEvent::CardMoved { object_id, .. } => Some(*object_id),
                                _ => None,
                            })
                            .collect();
                        emit(condition, TriggerMember::Cards(entered));
                    } else {
                        emit(condition, TriggerMember::Event);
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

    /// Whether the entry moved from `zone`, or was a spell cast from there
    /// (CR 400.7d).
    fn entered_or_cast_from(&self, event: &GameEvent, zone: ZoneType) -> bool {
        self.event_origin(event) == Some(zone)
            || matches!(event, GameEvent::CardMoved { object_id, .. }
                if self.state.spell_entry(*object_id)
                    .is_some_and(|entry| entry.cast_from == Some(zone)))
    }

    /// Whether this permanent was a spell somebody cast: a copy of a spell,
    /// a token, and a card put onto the battlefield were not (CR 707.10).
    /// A spell never changes controller, so whoever cast it controls it as
    /// it enters ("if you cast it").
    fn was_cast(&self, object: ObjectId) -> bool {
        self.state
            .spell_entry(object)
            .is_some_and(|entry| entry.payment.is_some())
    }

    /// Whether one event of a batch passes the trigger's per-entry wrappers
    /// and matches its leaf condition.
    fn batch_member_fires(
        &self,
        condition: &TriggerCondition,
        owner: TriggerOwner,
        member: &GameEvent,
    ) -> bool {
        let filter = owner.entry_filter;
        !self.entry_triggers_suppressed(member)
            && filter
                .from
                .is_none_or(|zone| self.event_origin(member) == Some(zone))
            && filter
                .entered_or_cast_from
                .is_none_or(|zone| self.entered_or_cast_from(member, zone))
            && (!filter.was_created
                || matches!(
                    member,
                    GameEvent::CardMoved {
                        object_id,
                        from: None,
                        ..
                    } if self.state.objects.provenance(*object_id)
                        .is_some_and(|(_, _, kind)| kind == ObjectKind::Token)
                ))
            && (!filter.was_cast
                || matches!(member, GameEvent::CardMoved { object_id, .. }
                    if self.was_cast(*object_id)))
            && self.trigger_condition_fires(condition, owner, member)
    }

    /// Whether the entry `member` of `event` is one the whole condition
    /// triggers on by itself.
    fn entry_causes_trigger(
        &self,
        condition: &TriggerCondition,
        owner: TriggerOwner,
        event: &GameEvent,
        member: &GameEvent,
    ) -> bool {
        let Some((leaf, _, filter)) =
            self.match_trigger_wrappers(condition, event, owner.object, owner.controller)
        else {
            return false;
        };
        let Some(entry_filter) = owner.entry_filter.combine(filter) else {
            return false;
        };
        let owner = TriggerOwner {
            entry_filter,
            ..owner
        };
        match leaf {
            TriggerCondition::AnyOf(alternatives) => alternatives
                .iter()
                .any(|inner| self.entry_causes_trigger(inner, owner, event, member)),
            leaf => self.batch_member_fires(leaf, owner, member),
        }
    }

    /// Whether a `Remembered` subject's event is about one of the objects the
    /// delayed trigger captured; any other condition is unrestricted.
    fn concerns_remembered(
        condition: &TriggerCondition,
        event: &GameEvent,
        member: &TriggerMember,
        remembered: &[ObjectBinding],
    ) -> bool {
        let captured = |object: ObjectId| remembered.iter().any(|binding| binding.object == object);
        match (condition, event, member) {
            (
                TriggerCondition::ControlChanged {
                    subject: TriggerSubject::Remembered,
                    ..
                },
                GameEvent::ControlChanged { object, .. },
                _,
            ) => captured(*object),
            (
                TriggerCondition::ControlChanged {
                    subject: TriggerSubject::Remembered,
                    ..
                },
                _,
                _,
            ) => false,
            (
                TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::Remembered,
                    ..
                },
                _,
                TriggerMember::CombatHit(hit),
            ) => captured(hit.source),
            (
                TriggerCondition::DealsCombatDamage {
                    subject: TriggerSubject::Remembered,
                    ..
                },
                _,
                _,
            ) => false,
            _ => true,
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
            TriggerMember::Event
            | TriggerMember::AttackBatch(_)
            | TriggerMember::Cards(_)
            | TriggerMember::DamageTotal(_) => {}
        }
        match event {
            GameEvent::PermanentTargeted { by, .. }
            | GameEvent::PlayerTargeted { by, .. }
            | GameEvent::SpellTargeted { by, .. } => Some(*by),
            GameEvent::CrewsOrSaddles { target, .. } if reads_triggering => {
                Some(Target::Permanent(*target))
            }
            GameEvent::AbilityActivated {
                stack_ability: Some(id),
                ..
            } if reads_triggering => Some(Target::StackAbility(*id)),
            GameEvent::ControlChanged { permanent, .. } if reads_triggering => {
                Some(Target::Permanent(*permanent))
            }
            GameEvent::PermanentTapped { permanent, .. } if reads_triggering => {
                Some(Target::Permanent(*permanent))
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
            // "That creature" / "that permanent" of a counter trigger.
            GameEvent::CountersPut { permanent, .. } => Some(Target::Permanent(*permanent)),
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
            GameEvent::BlocksAssigned(_) => match member {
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
                if leaf.is_battlefield_departure()
                    || matches!(leaf, TriggerCondition::EntersTheBattlefield { .. }) =>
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

    /// Extra occurrences of one of `source`'s triggers for `event` (CR 603.2d).
    fn additional_trigger_times(
        &self,
        source: &TriggerSourceSnapshot,
        condition: &TriggerCondition,
        owner: TriggerOwner,
        event: &GameEvent,
    ) -> usize {
        self.additional_trigger_counts(source).for_event(
            self.is_creature_dying_event(event),
            is_creature_attacking_event(event),
            is_life_gain_by(event, source.controller),
        ) + self.additional_enter_times(source, condition, owner, event)
    }

    /// Extra occurrences for permanents entering the battlefield (CR 603.2d):
    /// one per covering static whose entering scope matches any entry that
    /// caused the trigger, so a "one or more" batch repeats once per static,
    /// not once per permanent.
    fn additional_enter_times(
        &self,
        source: &TriggerSourceSnapshot,
        condition: &TriggerCondition,
        owner: TriggerOwner,
        event: &GameEvent,
    ) -> usize {
        use crate::state::card::AdditionalTriggerEvent;
        if !self.layer_board().static_kinds.trigger_doubler {
            return 0;
        }
        let events = match event {
            GameEvent::Simultaneous { events } => events.as_slice(),
            event => std::slice::from_ref(event),
        };
        let entering: Vec<_> = events
            .iter()
            .filter_map(|member| match member {
                GameEvent::CardMoved {
                    object_id,
                    from,
                    to: ZoneType::Battlefield,
                    controller,
                    ..
                } if *from != Some(ZoneType::Battlefield)
                    && self.entry_causes_trigger(condition, owner, event, member) =>
                {
                    let permanent = self.lookup_current_permanent(*object_id).ok()?;
                    Some((*object_id, permanent, *controller))
                }
                _ => None,
            })
            .collect();
        if entering.is_empty() {
            return 0;
        }
        let mut times = 0;
        self.for_each_covering_additional_trigger(source, |grantor, additional| {
            let Some(AdditionalTriggerEvent::Enters(scope)) = &additional.on else {
                return;
            };
            let covered = entering.iter().any(|&(object, permanent, controller)| {
                self.matches_static_scope(
                    scope,
                    grantor.permanent,
                    grantor.controller,
                    permanent,
                    controller,
                    |predicate| {
                        self.object_matches_predicate(
                            object,
                            predicate,
                            Asker::Source(grantor.object),
                        )
                    },
                )
            });
            times += usize::from(covered);
        });
        times
    }

    /// Whether `event` is a creature going from the battlefield to a graveyard.
    fn is_creature_dying_event(&self, event: &GameEvent) -> bool {
        let creature = |object| {
            self.object_lki(object)
                .is_some_and(|lki| lki.battlefield.types.is_creature())
        };
        match event {
            GameEvent::CardMoved {
                from: Some(ZoneType::Battlefield),
                to: ZoneType::Graveyard,
                ..
            } => event.departed_object().is_some_and(creature),
            GameEvent::DeathBatch { deaths } => deaths.iter().any(|death| creature(death.departed)),
            GameEvent::Simultaneous { events } => events
                .iter()
                .any(|inner| self.is_creature_dying_event(inner)),
            _ => false,
        }
    }

    /// One extra occurrence for each "triggers an additional time" static
    /// whose scope covers the source. A look-back snapshot carries its counts
    /// from the board before the event; any other source is counted on the
    /// current board, where it must still be a permanent, or an emblem the
    /// grantor's controller owns when the static covers those.
    pub(super) fn additional_trigger_counts(
        &self,
        source: &TriggerSourceSnapshot,
    ) -> AdditionalTriggerCounts {
        source
            .additional_triggers
            .unwrap_or_else(|| self.current_additional_trigger_counts(source))
    }

    /// How many extra times a triggered mana ability of `permanent` triggers
    /// (CR 603.2d, 605.1b): causes that name no event, since a triggered mana
    /// ability's event is a permanent being tapped for mana.
    pub(super) fn additional_mana_triggers(&self, permanent: PermanentId) -> usize {
        let object = self.live_permanent(permanent).object;
        let source = TriggerSourceSnapshot {
            object,
            controller: self.live_permanent(permanent).controller,
            definition: self.copiable_object(object).definition_id,
            lki: None,
            live: None,
            discarded: false,
            additional_triggers: None,
        };
        usize::from(self.current_additional_trigger_counts(&source).any)
    }

    fn current_additional_trigger_counts(
        &self,
        source: &TriggerSourceSnapshot,
    ) -> AdditionalTriggerCounts {
        use crate::state::card::AdditionalTriggerEvent;
        let mut counts = AdditionalTriggerCounts::default();
        // A record on the creature (CR 603.2d), not an ability it has.
        counts.any = self
            .state
            .effects
            .on(source.object)
            .filter(|effect| {
                effect.modification == crate::state::effect::Modification::TriggersAdditionalTime
            })
            .count()
            .try_into()
            .unwrap_or(u16::MAX);
        if !self.layer_board().static_kinds.trigger_doubler {
            return counts;
        }
        self.for_each_covering_additional_trigger(source, |_, additional| {
            let count = match &additional.on {
                None => &mut counts.any,
                Some(AdditionalTriggerEvent::CreatureDies) => &mut counts.on_creature_dies,
                Some(AdditionalTriggerEvent::CreatureAttacks) => &mut counts.on_creature_attacks,
                Some(AdditionalTriggerEvent::GainsLife) => &mut counts.on_life_gain,
                // Decided per entering permanent when the event is checked.
                Some(AdditionalTriggerEvent::Enters(_)) => return,
            };
            *count = count.saturating_add(1);
        });
        counts
    }

    /// Visit each `TriggersAdditionalTime` static whose condition holds and
    /// whose scope covers `source`: a permanent still on the battlefield, or
    /// an emblem of the grantor's controller when the static covers those.
    fn for_each_covering_additional_trigger(
        &self,
        source: &TriggerSourceSnapshot,
        mut visit: impl FnMut(
            &super::functioning_abilities::StaticSource,
            &crate::state::card::AdditionalTriggers,
        ),
    ) {
        use crate::state::card::StaticAbility;
        let permanent = self.lookup_current_permanent(source.object).ok();
        let emblem = permanent.is_none()
            && source.lki.is_none()
            && self.state.zones.zone_of(source.object) == Some(ZoneType::Command);
        if permanent.is_none() && !emblem {
            return;
        }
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
            let covered = match permanent {
                Some(permanent) => self.matches_static_scope(
                    &additional.scope,
                    grantor.permanent,
                    grantor.controller,
                    permanent,
                    source.controller,
                    |predicate| match &source.lki {
                        Some(lki) => self.lki_matches_predicate(
                            lki,
                            predicate,
                            Asker::Source(grantor.object),
                        ),
                        None => self.object_matches_predicate(
                            source.object,
                            predicate,
                            Asker::Source(grantor.object),
                        ),
                    },
                ),
                None => additional.include_own_emblems && source.controller == grantor.controller,
            };
            if covered {
                visit(&grantor, additional);
            }
        });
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
        let mut fired = Vec::new();
        let mut spent = Vec::new();
        for (index, trigger) in self.state.delayed_triggers.iter().enumerate() {
            let before = fired.len();
            match (&trigger.event, event) {
                (
                    DelayedTriggerEvent::Whenever(condition)
                    | DelayedTriggerEvent::OnTurn { condition, .. },
                    _,
                ) if trigger.is_mana_trigger().is_none()
                    && !matches!(
                        trigger.event,
                        DelayedTriggerEvent::OnTurn { turn, .. }
                            if turn != self.state.turn.own_turn_round(trigger.controller.0)
                    ) =>
                {
                    let source_object = trigger.source_object();
                    let Some((leaf, _once, entry_filter)) = self.match_trigger_wrappers(
                        condition,
                        event,
                        source_object,
                        trigger.controller,
                    ) else {
                        continue;
                    };
                    if trigger
                        .effects
                        .body()
                        .intervening_if
                        .as_ref()
                        .is_some_and(|condition| {
                            !self.check_condition(
                                condition,
                                trigger.controller,
                                Some(&EffectFrame::for_delayed_check(trigger)),
                            )
                        })
                    {
                        continue;
                    }
                    let program = &trigger.effects.body().program;
                    let reads_triggering = program.reads(ContextRead::TriggeringObject);
                    let reads_remembered = program.reads(ContextRead::Remembered);
                    self.collect_occurrences(
                        leaf,
                        event,
                        TriggerOwner {
                            object: source_object,
                            controller: trigger.controller,
                            // CR 603.7: it sees every event after its
                            // creation, wherever its source is by then.
                            present: true,
                            set: None,
                            entry_filter,
                        },
                        training_attackers,
                        &mut |leaf, member| {
                            if !Self::concerns_remembered(leaf, event, &member, &trigger.remembered)
                            {
                                return;
                            }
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
                                follows_departure: trigger.source_ref().is_some_and(|source| {
                                    self.trigger_follows_departure(
                                        leaf, source, None, event, &member,
                                    )
                                }),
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
            follows_departure,
        } in fired
        {
            let pending = self.fire_delayed_trigger(&trigger, context, player);
            pending.follows_departure = follows_departure;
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
        let spell = trigger
            .departed
            .as_deref()
            .and_then(Departed::spell)
            .map(|copy| Target::StackSpell(copy.spell.object));
        let pending = self.enqueue_inline_trigger(
            trigger.source_identity,
            trigger.controller,
            InlineTrigger {
                event: TriggerCarrier::Delayed,
                body: trigger.effects.body().clone(),
            },
            spell.or(context),
        );
        pending.departed = trigger.departed.clone();
        pending.player = player;
        pending.remembered = trigger.remembered.clone();
        pending.x = trigger.x;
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
        source: impl Into<Option<AbilitySource>>,
        controller: PlayerId,
        inline: InlineTrigger,
        context: Option<Target>,
    ) -> &mut PendingTrigger {
        let source = source.into();
        let source_lki = source
            .and_then(AbilitySource::reference)
            .and_then(|object| {
                self.object_lki(object)
                    .cloned()
                    .or_else(|| self.snapshot_current_permanent(object))
            });
        let id = self.next_trigger_id();
        self.state.pending_triggers_mut().push(PendingTrigger {
            source_lki: source_lki.map(Arc::new),
            context,
            inline: Some(Box::new(inline)),
            program: true,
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
        if !self.may_watch(EventKinds::STATE_TRIGGER) {
            return;
        }
        let mut fired = Vec::new();
        for source in self.trigger_index().sources(EventKinds::STATE_TRIGGER) {
            let face = &self.state[source.object];
            let view;
            let (controller, printed, granted) = match source.location {
                TriggerLocation::Battlefield(id) => {
                    let permanent = self.state.permanents[id]
                        .as_ref()
                        .expect("indexed permanent");
                    view = self.layer_view(id);
                    let printed = view.printed_triggers(face);
                    (permanent.controller, printed, view.granted_triggers(face))
                }
                TriggerLocation::Command(controller) => {
                    (controller, face.abilities.as_slice(), &[][..])
                }
            };
            let object = Some(source.object);
            for (origin, ability) in trigger_abilities(printed, granted) {
                let Ability::Triggered { condition, .. } = ability;
                if !condition.is_state() {
                    continue;
                }
                let holds = match condition {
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
                    fired.push((source.live(self), origin));
                }
            }
        }
        for (source, origin) in fired {
            let mut trigger = origin.pending(self.next_trigger_id(), &source);
            trigger.source_lki = source.fired_lki(self);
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
                    inline: &Option<Box<InlineTrigger>>| {
            source_ref == Some(source)
                && match origin {
                    TriggerAbility::Printed(index) => {
                        ability_index == index && acquired.is_none() && inline.is_none()
                    }
                    TriggerAbility::Granted(position) => {
                        let trigger = &granted[position];
                        ability_index == trigger.slot
                            && acquired == trigger.acquired.map(|grant| grant.key)
                            && inline.as_deref().is_some_and(|inline| {
                                matches!(inline.event, TriggerCarrier::Condition(_))
                                    && (trigger.acquired.is_some()
                                        || &inline.body.program
                                            == trigger.ability.trigger_rule().program)
                            })
                    }
                }
        };
        self.state.unplaced_triggers().any(|trigger| {
            same(
                trigger.source_ref(),
                trigger.ability_index,
                trigger.acquired,
                &trigger.inline,
            )
        }) || self.state.stacked_triggers().any(|trigger| {
            same(
                trigger.source_ref(),
                trigger.ability_index,
                trigger.acquired,
                &trigger.inline,
            )
        })
    }

    /// CR 702.179d: whenever an opponent loses life during a player's turn, if
    /// that player has speed less than 4, they increase their speed by 1; this
    /// triggers only once each turn. The ability belongs to the player, so the
    /// trigger has no source object. Speed 0 means the player has no speed and
    /// no such ability.
    fn speed_triggers(&mut self, event: &GameEvent) {
        let GameEvent::LifeChanged {
            player, old, new, ..
        } = event
        else {
            return;
        };
        let active = self.active_player();
        if new >= old || *player == active {
            return;
        }
        let speed = self.state.players[active.0].speed;
        if !(1..crate::state::player::MAX_SPEED).contains(&speed)
            || self.state.turn.history[active.0].speed_trigger_fired
        {
            return;
        }
        self.state.mark_speed_trigger_fired(active);
        let mut speed_trigger = InlineTrigger::new(
            TriggerCarrier::Condition(TriggerCondition::LosesLife {
                who: Actor::Opponent,
            }),
            vec![Effect::ChangeSpeed {
                player: crate::state::ability::PlayerSelector::You,
                delta: 1,
                floor: 0,
            }],
        );
        speed_trigger.body.intervening_if = Some(crate::state::ability::Condition::not(
            crate::state::ability::Condition::HasMaxSpeed,
        ));
        self.enqueue_inline_trigger(None, active, speed_trigger, None);
    }

    /// CR 702.147a: each declared attacker with decayed triggers. A creature
    /// put onto the battlefield attacking was never declared (CR 508.4).
    fn decayed_triggers(&mut self, event: &GameEvent) {
        let GameEvent::AttackersDeclared {
            player, attackers, ..
        } = event
        else {
            return;
        };
        for &attacker in attackers {
            if !self
                .characteristics(attacker)
                .keywords
                .has(crate::state::card::Keyword::Decayed)
            {
                continue;
            }
            let Some(lki) = self
                .permanent_object(attacker)
                .and_then(|object| self.snapshot_current_permanent(object))
            else {
                continue;
            };
            let object = lki.object;
            // CR 603.2d: doublers cover keyword triggers too.
            let extra = self
                .current_additional_trigger_counts(&lki.into())
                .for_event(false, true, false);
            let Ability::Triggered {
                condition, program, ..
            } = Ability::decayed();
            let trigger = InlineTrigger::new(
                TriggerCarrier::Condition(condition),
                program.selected(&[]).into_owned(),
            );
            for _ in 0..=extra {
                self.enqueue_inline_trigger(
                    AbilitySource::exact(object),
                    *player,
                    trigger.clone(),
                    None,
                );
            }
        }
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
        let (spent, cast_x, replicate, conspire, storm) = self
            .spell_on_stack(object)
            .map(|spell| {
                (
                    spell.spent.clone(),
                    spell.x,
                    spell.replicate,
                    spell.conspire,
                    spell.storm,
                )
            })
            .unwrap_or_default();
        let fired: Vec<_> = self.state[object]
            .abilities
            .iter()
            .enumerate()
            .filter_map(|(index, ability)| {
                let Ability::Triggered {
                    condition,
                    intervening_if,
                    ..
                } = ability;
                if *condition.leaf() != TriggerCondition::YouCastThis
                    || !self.trigger_condition_functions(object, condition)
                {
                    return None;
                }
                let (_, once, _) = self.match_trigger_wrappers(condition, event, object, caster)?;
                let key = AbilityKey::printed(object, self.state[object].definition_id, index);
                let context = ability
                    .trigger_rule()
                    .reads(ContextRead::TriggeringObject)
                    .then_some(Target::StackSpell(object));
                if self.once_each_turn_spent(key)
                    || intervening_if.as_ref().is_some_and(|condition| {
                        !self.check_intervening_if(condition, caster, object, context)
                    })
                {
                    return None;
                }
                Some((index, once.then_some(key), context))
            })
            .collect();
        let source = AbilitySource::new(object, self.state.live(object));
        let granted = self.granted_cast_triggers(event, object, caster);
        for (index, key, context) in fired {
            if let Some(key) = key {
                self.spend_once_each_turn(key);
            }
            let id = self.next_trigger_id();
            let mut trigger = PendingTrigger::new(id, caster, source, index);
            trigger.context = context;
            trigger.spent = spent.clone();
            // "When you cast this spell, copy it X times": X is the spell's.
            trigger.x = i32::from(cast_x);
            self.state.pending_triggers_mut().push(trigger);
        }
        // CR 702.153a: a paid casualty copies the spell while the static that
        // gave it casualty still functions.
        for grant in self.paid_casualty_grants(object, caster) {
            let copy = InlineTrigger::new(
                TriggerCarrier::Condition(TriggerCondition::YouCastThis),
                vec![Effect::CopyTriggeringObject],
            );
            let context = Some(Target::StackSpell(object));
            self.enqueue_inline_trigger(source, caster, copy, context)
                .acquired = Some(grant);
        }
        for (grant, inline) in granted {
            let context = inline
                .rule()
                .reads(ContextRead::TriggeringObject)
                .then_some(Target::StackSpell(object));
            let trigger = self.enqueue_inline_trigger(source, caster, inline, context);
            trigger.acquired = Some(grant);
        }
        // "When that mana is spent to cast [a spell], copy that spell": one
        // trigger of the object that made each such unit.
        for origin in spent.copy_triggers().flatten() {
            self.enqueue_inline_trigger(
                AbilitySource::exact(origin.object),
                caster,
                InlineTrigger::new(TriggerCarrier::Delayed, vec![Effect::CopyTriggeringObject]),
                Some(Target::StackSpell(object)),
            );
        }
        // CR 702.78a: each paid instance of conspire triggers on its own and
        // copies the spell once.
        for _ in 0..conspire {
            self.enqueue_inline_trigger(
                source,
                caster,
                InlineTrigger::new(
                    TriggerCarrier::Condition(TriggerCondition::YouCastThis),
                    vec![Effect::CopyTriggeringObject],
                ),
                Some(Target::StackSpell(object)),
            );
        }
        // CR 702.56a: replicate copies the spell once per payment, each copy
        // with a chance to choose new targets.
        if replicate > 0 {
            let copies = Effect::Repeat {
                count: i32::from(replicate).into(),
                effect: Box::new(Effect::CopyTriggeringObject),
            };
            self.enqueue_inline_trigger(
                source,
                caster,
                InlineTrigger::new(
                    TriggerCarrier::Condition(TriggerCondition::YouCastThis),
                    vec![copies],
                ),
                Some(Target::StackSpell(object)),
            );
        }
        // CR 702.40a, b: each instance of storm triggers separately, copying
        // the spell once per other spell cast before it this turn.
        for _ in 0..storm {
            let copies = Effect::Repeat {
                count: crate::state::ability::EffectValue::SpellsCastBeforeTriggering {
                    who: Actor::AnyPlayer,
                    spells: Box::new(crate::state::predicate::CardPredicate::default()),
                },
                effect: Box::new(Effect::CopyTriggeringObject),
            };
            self.enqueue_inline_trigger(
                source,
                caster,
                InlineTrigger::new(
                    TriggerCarrier::Condition(TriggerCondition::YouCastThis),
                    vec![copies],
                ),
                Some(Target::StackSpell(object)),
            );
        }
    }

    /// The grants of casualty `spell` was cast having paid and still has.
    fn paid_casualty_grants(&self, spell: ObjectId, caster: PlayerId) -> Vec<GrantKey> {
        let Some(paid) = self
            .spell_on_stack(spell)
            .map(|spell| &spell.casualty)
            .filter(|paid| !paid.is_empty())
        else {
            return Vec::new();
        };
        let mut grants = Vec::new();
        self.for_each_functioning_static(Some(caster), |source, ability| {
            if matches!(ability, StaticAbility::SpellsHaveCasualty { .. })
                && paid.contains(&source.object)
            {
                grants.push(self.static_grant_key(source));
            }
        });
        grants
    }

    fn static_grant_key(&self, source: StaticSource) -> GrantKey {
        let timestamp = source
            .permanent
            .and_then(|id| self.state.permanents[id].as_ref())
            .map_or(Timestamp(0), |permanent| permanent.timestamp);
        GrantKey::new(source.permanent, timestamp, Some(source.index))
    }

    /// "When you cast this spell" abilities that statics give the spell on
    /// the stack (CR 604.1, 113.6): one per granting instance, so two
    /// grants of cascade each trigger (CR 702.85c).
    fn granted_cast_triggers(
        &self,
        event: &GameEvent,
        object: ObjectId,
        caster: PlayerId,
    ) -> Vec<(GrantKey, InlineTrigger)> {
        let mut granted = Vec::new();
        if !self.layer_board().static_kinds.spell_trigger_grant {
            return granted;
        }
        self.for_each_functioning_static(Some(caster), |source, ability| {
            let StaticAbility::TriggeredGrant(grant) = ability else {
                return;
            };
            let StaticScope::SpellsYouControl(spells) = &grant.scope else {
                return;
            };
            let Ability::Triggered {
                condition,
                intervening_if,
                program,
            } = grant.ability.as_ref();
            if *condition.leaf() != TriggerCondition::YouCastThis
                || !self.object_matches_predicate(object, spells, Asker::Source(source.object))
                || self
                    .match_trigger_wrappers(condition, event, object, caster)
                    .is_none()
            {
                return;
            }
            let mut inline = InlineTrigger::new(
                TriggerCarrier::Condition(condition.clone()),
                program.clone(),
            );
            inline.body.intervening_if = intervening_if.clone();
            granted.push((self.static_grant_key(source), inline));
        });
        granted
    }

    /// Abilities that function from their owner's graveyard (CR 113.6k):
    /// the exact graveyard object is the source, and its owner controls it.
    ///
    /// `arrivals` are the cards put into a graveyard by this commit. Deaths,
    /// departures and sacrifices look back to before it, where their ability
    /// did not yet function (CR 603.10a); "put into a graveyard from
    /// anywhere" does not look back (CR 603.6c).
    fn graveyard_triggers(
        &mut self,
        event: &GameEvent,
        arrivals: &[ObjectId],
        training_attackers: &mut Option<BTreeSet<PermanentId>>,
    ) {
        if self.state.graveyard_triggers_absent() {
            return;
        }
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
                    let Some((leaf, once, entry_filter)) =
                        self.match_trigger_wrappers(condition, event, object, owner)
                    else {
                        continue;
                    };
                    if leaf.departure_subject().is_some() && arrivals.contains(&object) {
                        continue;
                    }
                    let key = AbilityKey::printed(
                        object,
                        self.state[object].definition_id,
                        ability_index,
                    );
                    let source_present = !matches!(
                        event,
                        GameEvent::CardMoved { object_id, .. } if *object_id == object
                    );
                    if self.once_each_turn_spent(key) {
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
                            entry_filter,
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
        let listeners = self.indexed_sources(
            EventKinds::of(EventKind::PermanentTapped) | EventKinds::of(EventKind::Simultaneous),
        );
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
            let tap = GameEvent::PermanentTapped {
                permanent,
                for_mana: true,
                toward: None,
                first_this_turn: !self.state.tapped_this_turn(permanent),
            };
            let fires = |event: &GameEvent| {
                !self
                    .firing_triggers(event, &listeners, |_| true, &mut None)
                    .is_empty()
            };
            !listeners.is_empty()
                && (fires(&tap) || fires(&GameEvent::Simultaneous { events: vec![tap] }))
        });
    }

    /// The sources whose abilities can see a battlefield departure or a
    /// sacrifice, as they exist before the event: the indexed permanents with a
    /// printed or granted ability of those kinds, including a departing
    /// object's own, so leave-the-battlefield abilities look back in time
    /// (CR 603.6c, 603.10a).
    pub(crate) fn snapshot_trigger_sources(&self) -> Vec<TriggerSourceSnapshot> {
        self.snapshot_lookback_sources(
            EventKinds::of(EventKind::CardMoved)
                | EventKinds::of(EventKind::PermanentSacrificed)
                | EventKinds::of(EventKind::DeathBatch),
        )
    }

    /// Sources of look-back triggers, each with its extra occurrences counted
    /// on the board before the event, so a doubler leaving, entering or
    /// changing in the same event neither adds nor removes one (CR 603.2d,
    /// 603.10a).
    fn snapshot_lookback_sources(&self, kinds: EventKinds) -> Vec<TriggerSourceSnapshot> {
        let mut sources = self.indexed_sources(kinds);
        for source in &mut sources {
            source.lki = source.fired_lki(self);
            source.live = None;
            source.additional_triggers = Some(self.current_additional_trigger_counts(source));
        }
        sources
    }

    /// The indexed objects as they are now with an ability of any of
    /// `kinds`, in object order.
    fn indexed_sources(&self, kinds: EventKinds) -> Vec<TriggerSourceSnapshot> {
        if !self.may_watch(kinds) {
            return Vec::new();
        }
        self.trigger_index()
            .sources(kinds)
            .map(|entry| entry.live(self))
            .collect()
    }

    /// Whether any trigger watches any of `kinds`, without sharing the index.
    fn watches(&self, kinds: EventKinds) -> bool {
        if !self.may_watch(kinds) {
            return false;
        }
        #[cfg(debug_assertions)]
        self.validate_derived();
        let cached = self
            .derived
            .borrow_mut()
            .at(&self.state)
            .trigger_index
            .as_ref()
            .map(|index| index.kinds);
        cached
            .unwrap_or_else(|| self.trigger_index().kinds)
            .intersects(kinds)
    }

    fn may_watch(&self, kinds: EventKinds) -> bool {
        let possible = self.possible_trigger_kinds().intersects(kinds);
        debug_assert!(
            possible || !self.trigger_index().kinds.intersects(kinds),
            "cold trigger filter missed a listener for {kinds:?}"
        );
        possible
    }

    /// Trigger candidates at the current source and characteristic revisions.
    /// Layered grants/conditions can change the event kinds without a zone move.
    pub(super) fn trigger_index(&self) -> Arc<TriggerIndex> {
        #[cfg(debug_assertions)]
        self.validate_derived();
        let cached = self
            .derived
            .borrow_mut()
            .at(&self.state)
            .trigger_index
            .clone();
        if let Some(index) = cached {
            return index;
        }
        let index = Arc::new(self.build_trigger_index());
        self.derived.borrow_mut().at(&self.state).trigger_index = Some(index.clone());
        index
    }

    pub(super) fn build_trigger_index(&self) -> TriggerIndex {
        #[cfg(feature = "benchmark")]
        crate::benchmark_layers::record(|m| m.trigger_indexes += 1);
        let mut sources: Vec<TriggerSourceEntry> = self.with_layer_board(|board| {
            board
                .iter()
                .filter_map(|(id, view)| {
                    if view.triggered_abilities.is_empty() || !self.permanent_abilities_function(id)
                    {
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
        let graveyard = self.graveyard_event_kinds(|object, condition| {
            self.trigger_condition_functions(object, condition)
        });
        TriggerIndex {
            sources,
            kinds: kinds | graveyard,
        }
    }

    // CR 113.6k: graveyard listeners need events recorded even though they
    // are matched separately from battlefield and command-zone sources.
    pub(super) fn graveyard_event_kinds(
        &self,
        include: impl Fn(ObjectId, &TriggerCondition) -> bool,
    ) -> EventKinds {
        let mut kinds = EventKinds::NONE;
        if !self.state.graveyard_triggers_absent() {
            let mut present = false;
            for owner in [PlayerId(0), PlayerId(1)] {
                for &object in self
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, owner)
                    .iter()
                {
                    for ability in &self.state[object].abilities {
                        let Ability::Triggered { condition, .. } = ability;
                        if !matches!(condition, TriggerCondition::InGraveyard { .. }) {
                            continue;
                        }
                        present = true;
                        if include(object, condition) {
                            kinds = kinds | condition_event_kinds(condition);
                        }
                    }
                }
            }
            if !present {
                self.state.mark_graveyard_triggers_absent();
            }
        }
        kinds
    }

    fn trigger_source_entry<'a>(
        &self,
        object: ObjectId,
        location: TriggerLocation,
        abilities: impl Iterator<Item = &'a Ability>,
    ) -> Option<TriggerSourceEntry> {
        let kinds = abilities.fold(EventKinds::NONE, |kinds, ability| {
            let Ability::Triggered { condition, .. } = ability;
            if !self.trigger_condition_functions(object, condition) {
                return kinds;
            }
            kinds | indexed_condition_kinds(condition)
        });
        (kinds != EventKinds::NONE).then_some(TriggerSourceEntry {
            object,
            kinds,
            location,
        })
    }

    fn entry_sources(&self, object: ObjectId) -> Vec<TriggerSourceSnapshot> {
        let mut observers = EventKinds::of(EventKind::CardMoved) | EventKinds::ENTERS;
        if !self.may_watch(observers | EventKinds::LAND_ENTERS | EventKinds::SELF_ENTERS) {
            return Vec::new();
        }
        let index = self.trigger_index();
        // A simultaneous entrant can change this permanent's type. If the
        // appearance has already moved on, leave matching to the trigger.
        if index.kinds.intersects(EventKinds::LAND_ENTERS)
            && self
                .state
                .permanent_of(object)
                .is_none_or(|id| self.with_layer_view(id, |view| view.is_land()))
        {
            observers = observers | EventKinds::LAND_ENTERS;
        }
        let mut sources: Vec<_> = index
            .sources(observers)
            .map(|entry| entry.live(self))
            .collect();
        if !index.kinds.intersects(EventKinds::SELF_ENTERS) {
            return sources;
        }
        // A self-entry trigger can only see this exact appearance. Merge it
        // in occurrence order unless its other abilities already included it.
        if let Ok(at) = index
            .sources
            .binary_search_by_key(&object, |entry| entry.object)
        {
            let entrant = &index.sources[at];
            if entrant.kinds.intersects(EventKinds::SELF_ENTERS)
                && !entrant.kinds.intersects(observers)
            {
                let at = sources.partition_point(|source| source.object < object);
                sources.insert(at, entrant.live(self));
            }
        }
        sources
    }

    /// Current listeners for this event, plus a departed permanent's last
    /// battlefield abilities or a card's own discard or cycling abilities.
    fn trigger_ability_sources(&self, event: &GameEvent) -> Vec<TriggerSourceSnapshot> {
        let mut sources = match event {
            GameEvent::CardMoved {
                object_id,
                from,
                to: ZoneType::Battlefield,
                ..
            } if *from != Some(ZoneType::Battlefield) => self.entry_sources(*object_id),
            _ => self.indexed_sources(EventKinds::of(event.kind())),
        };
        if let GameEvent::CardCycled { object, player, .. } = event {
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
                        live: None,
                        discarded: false,
                        additional_triggers: None,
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
                live: None,
                discarded: true,
                additional_triggers: None,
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
    ) -> Option<(&'a TriggerCondition, bool, BatchEntryFilter)> {
        let mut once = false;
        let mut entry_filter = BatchEntryFilter::default();
        let is_enter_batch = matches!(event, GameEvent::Simultaneous { .. });
        loop {
            let (inner, enabled) = match condition {
                TriggerCondition::WasCast { condition } => {
                    if is_enter_batch {
                        entry_filter.was_cast = true;
                        (condition, true)
                    } else {
                        let entering = match event {
                            GameEvent::CardMoved { object_id, .. } => *object_id,
                            _ => object,
                        };
                        (condition, self.was_cast(entering))
                    }
                }
                TriggerCondition::FromZone { zone, condition } => {
                    if is_enter_batch {
                        let ok = entry_filter.from.is_none_or(|prev| prev == *zone);
                        entry_filter.from = Some(*zone);
                        (condition, ok)
                    } else {
                        (condition, self.event_origin(event) == Some(*zone))
                    }
                }
                TriggerCondition::EnteredOrCastFrom { zone, condition } => {
                    if is_enter_batch {
                        entry_filter.entered_or_cast_from = Some(*zone);
                        (condition, true)
                    } else {
                        (condition, self.entered_or_cast_from(event, *zone))
                    }
                }
                TriggerCondition::WasCreated { condition } => {
                    if is_enter_batch {
                        entry_filter.was_created = true;
                        (condition, true)
                    } else {
                        (
                            condition,
                            matches!(event, GameEvent::CardMoved { object_id, from: None, .. }
                                if self.state.objects.provenance(*object_id)
                                    .is_some_and(|(_, _, kind)| kind == ObjectKind::Token)),
                        )
                    }
                }
                TriggerCondition::Prepared { condition } => (
                    condition,
                    matches!(event, GameEvent::SpellCast { object_id, .. }
                        if self.spell_on_stack(*object_id).is_some_and(|spell| spell.from_prepared)),
                ),
                TriggerCondition::While { holds, condition } => (
                    condition,
                    self.check_source_condition(holds, controller, object),
                ),
                TriggerCondition::OnceEachTurn { condition } => {
                    once = true;
                    (condition, true)
                }
                TriggerCondition::InGraveyard { .. } => return None,
                TriggerCondition::AnyOf(_) => {
                    return Some((condition, once || condition.once_each_turn(), entry_filter));
                }
                leaf => {
                    debug_assert!(
                        leaf.inner().is_none(),
                        "unhandled trigger wrapper: {leaf:?}"
                    );
                    return Some((leaf, once, entry_filter));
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
            ..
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
            (
                TriggerCondition::Championed { subject, exiled },
                GameEvent::PermanentChampioned {
                    champion,
                    championed,
                    controller,
                },
            ) => {
                // Matched before the exile moves (CR 603.10a), and only while
                // the champion is on the battlefield (CR 113.6).
                self.subject_matches_moved(
                    subject,
                    source_object,
                    source_controller,
                    source_was_on_battlefield,
                    (*champion, *controller),
                    None,
                ) && self.object_matches_predicate(
                    *championed,
                    exiled,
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
                TriggerCondition::EntersTheBattlefield { subject, .. }
                | TriggerCondition::Dies {
                    subject,
                    per: Per::Object,
                }
                | TriggerCondition::LeavesTheBattlefield { subject, .. },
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
                    TriggerCondition::LeavesTheBattlefield { to: dest, .. } => {
                        departed.is_some()
                            && *from == Some(ZoneType::Battlefield)
                            && *to != ZoneType::Battlefield
                            && dest.is_none_or(|dest| dest == *to)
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
                TriggerCondition::PlaysLand {
                    who,
                    predicate,
                    played_from,
                    outside_hand,
                },
                GameEvent::LandPlayed { player, land, from },
            ) => {
                let linked = set.map(|set| LinkedAbilitySource {
                    creator: source_object,
                    set,
                });
                who.includes(source_controller, *player)
                    && played_from.is_none_or(|zone| Some(zone) == *from)
                    && (!outside_hand || *from != Some(ZoneType::Hand))
                    && self.object_matches_predicate(
                        *land,
                        predicate,
                        linked.map_or(Asker::Source(source_object), Asker::Linked),
                    )
            }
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
            (
                TriggerCondition::ControlChanged { subject, from, to },
                GameEvent::ControlChanged {
                    permanent,
                    from: was,
                    to: now,
                    ..
                },
            ) => {
                from.includes(source_controller, *was)
                    && to.includes(source_controller, *now)
                    && self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *permanent,
                    )
            }
            (
                TriggerCondition::CrewsOrSaddles {
                    subject,
                    crew,
                    saddle,
                },
                GameEvent::CrewsOrSaddles {
                    creature, toward, ..
                },
            ) if match toward {
                crate::state::payment::Toward::Crew => *crew,
                _ => *saddle,
            } =>
            {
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
            (TriggerCondition::YouCycleThis, GameEvent::CardCycled { object, player, .. }) => {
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
                TriggerCondition::BecomesTapped {
                    subject,
                    toward: wanted,
                    first_this_turn: only_first,
                    ..
                },
                GameEvent::PermanentTapped {
                    permanent,
                    toward,
                    first_this_turn,
                    ..
                },
            ) if (wanted.is_none() || wanted == toward) && (*first_this_turn || !only_first) => {
                self.subject_matches_permanent(
                    subject,
                    source_object,
                    source_controller,
                    *permanent,
                )
            }
            (
                TriggerCondition::BecomesUntapped { subject },
                GameEvent::PermanentUntapped { permanent },
            )
            | (
                TriggerCondition::TappedForMana { subject },
                GameEvent::PermanentTapped {
                    permanent,
                    for_mana: true,
                    ..
                },
            ) => self.subject_matches_permanent(
                subject,
                source_object,
                source_controller,
                *permanent,
            ),
            (
                TriggerCondition::BecomesTargeted {
                    by,
                    spell,
                    players: true,
                    abilities_only,
                    ..
                },
                GameEvent::PlayerTargeted {
                    by: targeting,
                    by_controller,
                    ..
                },
            ) => {
                by.includes(source_controller, *by_controller)
                    && self.targeting_object_matches(
                        targeting,
                        *abilities_only,
                        spell.as_ref(),
                        source_object,
                    )
            }
            (
                TriggerCondition::BecomesTargeted {
                    subject,
                    by,
                    spell,
                    abilities_only,
                    ..
                },
                GameEvent::PermanentTargeted {
                    permanent,
                    by: targeting,
                    by_controller,
                },
            ) => {
                by.includes(source_controller, *by_controller)
                    && self.targeting_object_matches(
                        targeting,
                        *abilities_only,
                        spell.as_ref(),
                        source_object,
                    )
                    && self.subject_matches_permanent(
                        subject,
                        source_object,
                        source_controller,
                        *permanent,
                    )
            }
            (
                TriggerCondition::BecomesTargeted {
                    subject,
                    by,
                    spell,
                    abilities_only,
                    spells: true,
                    ..
                },
                GameEvent::SpellTargeted {
                    spell: targeted,
                    by: targeting,
                    by_controller,
                },
            ) => {
                by.includes(source_controller, *by_controller)
                    && self.targeting_object_matches(
                        targeting,
                        *abilities_only,
                        spell.as_ref(),
                        source_object,
                    )
                    && self.subject_matches_spell(
                        subject,
                        source_object,
                        source_controller,
                        *targeted,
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
                TriggerCondition::BecomesClassLevel(level),
                GameEvent::ClassLevelGained {
                    permanent,
                    level: gained,
                },
            ) => level == gained && self.state.permanent_of(source_object) == Some(*permanent),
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
                TriggerCondition::PutsCountersOn {
                    who,
                    kind,
                    subject,
                    first_this_turn: only_first,
                    ..
                },
                GameEvent::CountersPut {
                    permanent,
                    kind: put,
                    by,
                    first_this_turn,
                    ..
                },
            ) => {
                (*first_this_turn || !only_first)
                    && kind.is_none_or(|kind| kind == *put)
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
                TriggerCondition::PutsCountersOn {
                    who,
                    kind,
                    players: true,
                    ..
                },
                GameEvent::PlayerCountersPut { kind: put, by, .. },
            ) => kind.is_none_or(|kind| kind == *put) && who.includes(source_controller, *by),
            (
                TriggerCondition::CopiesSpell { who, predicate },
                GameEvent::SpellCopied {
                    object_id: object,
                    controller,
                },
            ) => {
                who.includes(source_controller, *controller)
                    && self.object_matches_predicate(
                        *object,
                        predicate,
                        Asker::Source(source_object),
                    )
            }
            (
                TriggerCondition::Casts {
                    who,
                    predicate,
                    nth,
                    targets: filter,
                    owner,
                    cast_from,
                    cast_outside_hand,
                    not_owned_by_caster,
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
                    && owner.includes(source_controller, self.state[*object].owner)
                    && (!not_owned_by_caster || self.state[*object].owner != caster)
                    && cast_from.is_none_or(|zone| {
                        self.spell_on_stack(*object)
                            .is_some_and(|spell| spell.cast_from == Some(zone))
                    })
                    && (!cast_outside_hand
                        || self
                            .spell_on_stack(*object)
                            .is_some_and(|spell| spell.cast_from != Some(ZoneType::Hand)))
                    && self.object_matches_predicate(
                        *object,
                        predicate,
                        linked.map_or(Asker::Source(source_object), Asker::Linked),
                    )
                    && match filter {
                        SpellTargetFilter::Any => true,
                        SpellTargetFilter::Single => targets.len() == 1,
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
                        self.state.turn.cast_of(*object).map(|this| {
                            self.state
                                .turn
                                .casts_for(caster, HistoryTurn::ThisTurn)
                                .iter()
                                .filter(|&&cast| {
                                    cast.ordinal < this.ordinal
                                        && (!cast_outside_hand || cast.outside_hand)
                                        && self.recorded_cast_matches_predicate(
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
                TriggerCondition::DealsDamage {
                    kind,
                    source,
                    to,
                    per,
                    min_amount,
                },
                GameEvent::DamageDealt {
                    source: Some(damage_source),
                    target,
                    combat,
                    amount,
                    ..
                },
            ) => {
                kind.includes(*combat)
                    // A batch compares its summed total instead.
                    && (*per == Per::Batch
                        || min_amount.is_none_or(|min| *amount as u32 >= min))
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
                TriggerCondition::ActivatesAbility {
                    who,
                    source,
                    exhaust_only,
                    nonmana_only,
                },
                GameEvent::AbilityActivated {
                    player,
                    source_object: activated,
                    exhaust,
                    stack_ability,
                },
            ) => {
                let asker = Asker::Source(source_object);
                who.includes(source_controller, *player)
                    && (*exhaust || !exhaust_only)
                    && (stack_ability.is_some() || !nonmana_only)
                    && match self.object_lki(*activated) {
                        Some(lki) => self.lki_matches_predicate(lki, source, asker),
                        None => {
                            self.state.permanent_of(*activated).is_some()
                                && self.object_matches_predicate(*activated, source, asker)
                        }
                    }
            }
            (
                TriggerCondition::BeginningOf {
                    step,
                    whose,
                    attached_controller,
                },
                GameEvent::StepStarted { step: started },
            ) => {
                turn_step(*started) == Some(*step)
                    && if *attached_controller {
                        let host_controller = || {
                            let aura = self.lookup_current_permanent(source_object).ok()?;
                            let host = self.attached_permanent(aura)?;
                            self.state.permanents[host].as_ref().map(|p| p.controller)
                        };
                        self.enchanted_player(source_object)
                            .or_else(host_controller)
                            == Some(self.active_player())
                    } else {
                        whose.includes(source_controller, self.active_player())
                    }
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
                    ..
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
            GameEvent::SpellCast { object_id, .. } => self
                .spell_on_stack(*object_id)
                .and_then(|spell| spell.cast_from),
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
            // Needs the whole death batch; `Dies` reads it from `DeathBatch`.
            TriggerSubject::GreatestPower(_) => false,
            TriggerSubject::ChosenBySource => self
                .chosen_objects(source_object)
                .contains(&departed.unwrap_or(moved_object)),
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
            // Only a control-change watcher uses it; no battlefield departure
            // is ever about a remembered object here.
            TriggerSubject::Remembered => false,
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

    /// The comparison includes creatures that did not match the trigger subject.
    fn greatest_power_before_deaths(
        &self,
        controller: PlayerId,
        deaths: &[crate::flow::event::Death],
    ) -> Option<i32> {
        let survivors = self
            .iter_battlefield_permanents(controller)
            .map(|id| self.layer_view(id))
            .filter(|view| view.types.is_creature())
            .map(|view| view.power);
        let departed = deaths
            .iter()
            .filter(|death| death.controller == controller)
            .filter_map(|death| self.object_lki(death.departed))
            .filter(|lki| lki.was_creature())
            .map(|lki| lki.power);
        survivors.chain(departed).max()
    }

    /// Whether the object that dealt damage matches the triggering subject.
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
                    && self.damage_source_in_scope(
                        *whose,
                        Some(predicate),
                        source_controller,
                        source_object,
                        Some(damage_source),
                    )
            }
            TriggerSubject::GreatestPower(_) => false,
            TriggerSubject::Attached
            | TriggerSubject::Remembered
            | TriggerSubject::ChosenBySource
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

    /// The spell or ability that targeted: `abilities_only` admits only an
    /// ability on the stack, `spell` only a spell matching it (CR 113.8), so
    /// asking for both never matches.
    fn targeting_object_matches(
        &self,
        targeting: &Target,
        abilities_only: bool,
        spell: Option<&crate::state::predicate::CardPredicate>,
        source_object: ObjectId,
    ) -> bool {
        (!abilities_only || matches!(targeting, Target::StackAbility(_)))
            && spell.is_none_or(|predicate| match targeting {
                Target::StackSpell(object) => {
                    self.object_matches_predicate(*object, predicate, Asker::Source(source_object))
                }
                _ => false,
            })
    }

    /// A spell on the stack as the subject of a "[subject] spell" trigger.
    /// Relations only a permanent can bear never match.
    fn subject_matches_spell(
        &self,
        subject: &TriggerSubject,
        source_object: ObjectId,
        source_controller: PlayerId,
        object: ObjectId,
    ) -> bool {
        let Some(spell) = self.spell_on_stack(object) else {
            return false;
        };
        match subject {
            TriggerSubject::ThisOr(other) => {
                object == source_object
                    || self.subject_matches_spell(other, source_object, source_controller, object)
            }
            TriggerSubject::This => object == source_object,
            TriggerSubject::Matching {
                whose,
                predicate,
                another,
            } => {
                whose.matches(source_controller, spell.controller, || {
                    Some(self.state[object].owner)
                }) && !(*another && object == source_object)
                    && self.object_matches_predicate(
                        object,
                        predicate,
                        Asker::Source(source_object),
                    )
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
            // The delayed watcher already admitted only its captured objects.
            TriggerSubject::Remembered => true,
            TriggerSubject::GreatestPower(_) => false,
            TriggerSubject::ChosenBySource => self
                .chosen_objects(source_object)
                .contains(&permanent.object),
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

#[cfg(test)]
#[path = "target_authority_tests.rs"]
mod target_authority_tests;
