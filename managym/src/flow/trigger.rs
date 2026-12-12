//! Waiting trigger occurrences and the resumable, two-pass placement round.
//! Collection owns arrivals; placement owns a detached batch until every
//! controller has placed its abilities (CR 603.3b, 2026-09-25 rules snapshot).

use std::sync::Arc;

use crate::agent::continuation::ProgramProjection;
use crate::flow::targeting::TargetAnnouncement;

use crate::state::binding::ObjectBinding;

use crate::state::{
    ability::{
        Actor, Condition, DelayedExpiry, DelayedFrequency, InlineTrigger, Program, TriggerRuleBody,
    },
    game_object::{AbilitySource, ObjectId, PermanentLki, PlayerId, Target},
    predicate::CardPredicate,
    stack_object::Departed,
};

/// Stable occurrence identity; never a strategic ordering preference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct TriggerId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum TriggerOrderingClass {
    Ordinary,
    AbilityTriggered,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct TriggerPlacement {
    pub remaining: Vec<PendingTrigger>,
    pub active: PlayerId,
    /// Ordinary AP/NAP, then ability-triggered AP/NAP. Four means complete.
    pub group: u8,
    pub placing: Option<PendingTrigger>,
}

impl TriggerPlacement {
    pub fn controller(&self) -> PlayerId {
        if self.group.is_multiple_of(2) {
            self.active
        } else {
            PlayerId(1 - self.active.0)
        }
    }

    pub fn in_current_group(&self, trigger: &PendingTrigger) -> bool {
        let class = if self.group < 2 {
            TriggerOrderingClass::Ordinary
        } else {
            TriggerOrderingClass::AbilityTriggered
        };
        self.group < 4 && trigger.controller == self.controller() && trigger.ordering_class == class
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingTrigger {
    /// An inline program without a catalog join.
    pub program: bool,
    /// Whether this occurrence can find its source's departure arrival (CR 400.7e, f).
    pub follows_departure: bool,
    pub triggering_amount: i32,
    /// Exact subjects captured at delayed-trigger creation, independent of event context.
    pub remembered: Vec<ObjectBinding>,
    /// `None` for a player's inherent ability (CR 702.179d), which has no source object.
    pub source_identity: Option<AbilitySource>,
    pub targets: TargetAnnouncement,
    /// Event-time facts shared by occurrences and forks of this exact source.
    pub source_lki: Option<Arc<PermanentLki>>,
    pub ability_index: usize,
    pub controller: PlayerId,
    pub id: TriggerId,
    pub ordering_class: TriggerOrderingClass,
    /// Object from the triggering event that the ability's effects
    /// reference (e.g. the spell that targeted a warded permanent).
    pub context: Option<Target>,
    /// What a copy of the triggering spell or ability copies once it has left.
    pub departed: Option<Arc<Departed>>,
    /// The player the triggering event names ("they": the caster of the
    /// triggering spell), separate from its context object.
    pub player: Option<PlayerId>,
    /// Kicker choice carried by the triggering source's spell.
    pub kicked: bool,
    /// The ability's X: for an entering permanent's own trigger, the X of
    /// the spell that became it (CR 107.3m); for a counters or per-creature
    /// combat damage trigger, its event's amount ("that many"); otherwise 0.
    pub x: i32,
    /// For an entering permanent's own trigger, the mana spent to cast the
    /// spell that became it; otherwise empty.
    pub spent: crate::state::payment::PaymentReceipt,
    /// The attacking creature whose attack triggered its own ability.
    pub attacker: Option<crate::state::game_object::PermanentId>,
    /// The modes chosen so far (CR 700.2b).
    pub chosen_modes: Vec<usize>,
    /// Whether the modal choice is complete, so `chosen_modes` is final;
    /// distinguishes an "up to" ability that chose none from one not yet
    /// choosing.
    pub modes_chosen: bool,
    /// The complete rule when this is not a slot on the source's face.
    pub inline: Option<Box<InlineTrigger>>,
    pub inherited_from: Option<crate::state::card::CardDefId>,
    /// CR 607.5: the Layer-6 acquiring effect that granted or inherited this
    /// trigger, or `None` for printed / Layer-1 copied triggers.
    pub acquired: Option<crate::state::ability::GrantKey>,
}

/// A delayed triggered ability (CR 603.7) waiting for its event. It fires
/// with `effects` inline, from `source_card` (the exact `source_ref`, when
/// that is a battlefield object, supplies last known information).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct DelayedTrigger {
    /// Exact subjects captured at delayed-trigger creation, independent of event context.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remembered: Vec<ObjectBinding>,
    /// A spell that has left the stack, kept as the thing the fired ability
    /// reads as its triggering spell (CR 608.2h): paradigm's copies are made
    /// from it.
    #[serde(rename = "departed_spell", skip_serializing_if = "Option::is_none")]
    pub departed: Option<std::sync::Arc<crate::state::stack_object::Departed>>,
    pub event: DelayedTriggerEvent,
    pub controller: PlayerId,
    #[serde(flatten)]
    pub source_identity: AbilitySource,
    pub effects: DelayedEffects,
    pub frequency: DelayedFrequency,
    pub expiry: DelayedExpiry,
    /// The X captured when the creating instruction resolved
    /// (`Effect::CreateDelayedTrigger::x`); the fired ability's X.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub x: i32,
}

/// A delayed trigger's instructions, fixed when it is created, with their
/// learning tokens and text: every observation of the waiting trigger shows
/// that program, so it is projected once rather than per observation. Forks
/// share it. The cached projection is not serialized.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DelayedEffects(Arc<DelayedProgram>);

#[derive(Debug, PartialEq, Eq)]
struct DelayedProgram {
    body: TriggerRuleBody,
    projection: ProgramProjection,
}

impl DelayedEffects {
    pub fn new(program: impl Into<Program>) -> Self {
        Self::with_intervening_if(program, None)
    }

    pub fn with_intervening_if(
        program: impl Into<Program>,
        intervening_if: Option<Condition>,
    ) -> Self {
        let body = TriggerRuleBody {
            intervening_if,
            program: program.into(),
        };
        let projection = ProgramProjection::of_trigger(&body);
        Self(Arc::new(DelayedProgram { body, projection }))
    }

    pub fn body(&self) -> &TriggerRuleBody {
        &self.0.body
    }

    pub(crate) fn projection(&self) -> &ProgramProjection {
        &self.0.projection
    }
}

impl serde::Serialize for DelayedEffects {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.body.serialize(serializer)
    }
}

/// Event matching only; frequency and expiry belong to the waiting watcher.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum DelayedTriggerEvent {
    /// The exact object dies (or, `or_exiled`, is exiled: earthbend's "when
    /// it dies or is exiled"). Removed once it leaves the battlefield any
    /// way; the departed permanent is the trigger's context.
    Leaves {
        #[serde(serialize_with = "crate::state::game_object::exact")]
        watched: ObjectId,
        or_exiled: bool,
        /// Whose control it must leave from, relative to the watcher's
        /// controller ("dies under your control").
        #[serde(skip_serializing_if = "crate::state::ability::Actor::is_any")]
        controller: crate::state::ability::Actor,
    },
    /// Any ordinary [`TriggerCondition`], matched by the shared trigger matcher.
    Whenever(Box<crate::state::ability::TriggerCondition>),
    /// [`Self::Whenever`], heard only during the controller's `turn`th own
    /// turn, as [`crate::flow::turn::TurnState::own_turn_round`] counts it.
    OnTurn {
        turn: u32,
        condition: Box<crate::state::ability::TriggerCondition>,
    },
}

/// A card exiled with an exact `source` object (CR 607.2a). "Until [source]
/// leaves the battlefield" (Earth Kingdom Jailer): when it leaves, the
/// exiled card returns immediately — no trigger, no stack (CR 610.3).
/// Otherwise ("exiled with this creature", Boiling Rock Rioter) the card
/// stays linked for abilities of the departed source. A later incarnation of the same physical
/// card is not the source.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ExileLink {
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub source: ObjectId,
    /// CR 607.1a, 607.5: the ability set latched when the link was created
    /// (`Printed(def_id)` or `Acquired(grant_key)`).
    pub ability_set: crate::state::ability::AbilitySet,
    /// The appearance found by the exiling effect (CR 400.7j), not any
    /// later appearance of the same physical card.
    /// V16 recorded a row here, so its bytes keep the slot alone.
    #[serde(rename = "exiled_card")]
    pub exiled_object: ObjectId,
    /// The turn the card was exiled ("exiled with ... this turn").
    pub turn: u32,
    /// "Until [source] leaves the battlefield": the card returns to the zone
    /// it was exiled from (CR 610.3) as the source leaves. `None` stays
    /// exiled, linked for the departed source's abilities.
    #[serde(
        rename = "returns",
        skip_serializing_if = "returns_to_battlefield",
        serialize_with = "serialize_return_to"
    )]
    pub return_to: Option<crate::state::zone::ZoneType>,
}

impl ExileLink {
    pub fn linked_source(&self) -> crate::state::ability::LinkedAbilitySource {
        crate::state::ability::LinkedAbilitySource {
            creator: self.source,
            set: self.ability_set,
        }
    }
}

fn returns_to_battlefield(zone: &Option<crate::state::zone::ZoneType>) -> bool {
    *zone == Some(crate::state::zone::ZoneType::Battlefield)
}

/// A card that stays exiled keeps the bare `false` bytes of earlier states.
fn serialize_return_to<S: serde::Serializer>(
    zone: &Option<crate::state::zone::ZoneType>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match zone {
        None => serializer.serialize_bool(false),
        Some(zone) => serde::Serialize::serialize(zone, serializer),
    }
}

impl PendingTrigger {
    pub(crate) fn final_modes(&self) -> Option<&[usize]> {
        self.modes_chosen.then_some(&self.chosen_modes)
    }

    /// A newly fired occurrence, before its controller chooses modes or targets.
    pub fn new(
        id: TriggerId,
        controller: PlayerId,
        source_identity: impl Into<Option<AbilitySource>>,
        ability_index: usize,
    ) -> Self {
        Self {
            id,
            controller,
            source_identity: source_identity.into(),
            ability_index,
            source_lki: None,
            ordering_class: TriggerOrderingClass::Ordinary,
            inline: None,
            inherited_from: None,
            acquired: None,
            program: false,
            follows_departure: false,
            remembered: Vec::new(),
            targets: TargetAnnouncement::default(),
            chosen_modes: Vec::new(),
            modes_chosen: false,
            context: None,
            departed: None,
            player: None,
            attacker: None,
            triggering_amount: 0,
            kicked: false,
            x: 0,
            spent: Default::default(),
        }
    }

    pub fn source_object(&self) -> Option<ObjectId> {
        self.source_identity.map(AbilitySource::object)
    }
    pub fn source_ref(&self) -> Option<ObjectId> {
        self.source_identity.and_then(AbilitySource::reference)
    }
}

impl DelayedTrigger {
    pub fn source_object(&self) -> ObjectId {
        self.source_identity.object()
    }
    pub fn source_ref(&self) -> Option<ObjectId> {
        self.source_identity.reference()
    }
    /// The tapper and filter when this is a triggered mana ability: it
    /// resolves during payment and never uses the stack (CR 605.1b, 605.4a).
    pub fn is_mana_trigger(&self) -> Option<(Actor, &CardPredicate)> {
        match &self.event {
            DelayedTriggerEvent::Whenever(condition) => condition.mana_tap(),
            DelayedTriggerEvent::Leaves { .. } | DelayedTriggerEvent::OnTurn { .. } => None,
        }
    }
}

// The pending record historically separated its two source projections with
// target progress. Preserve that field order in v16's streamed state bytes.
impl serde::Serialize for PendingTrigger {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        if self.program {
            map.serialize_entry("program", &self.program)?;
        }
        if self.follows_departure {
            map.serialize_entry("follows_departure", &true)?;
        }
        if !self.remembered.is_empty() {
            map.serialize_entry("remembered", &self.remembered)?;
        }
        if let Some(source) = &self.source_identity {
            map.serialize_entry("source_card", &source.object())?;
        }
        map.serialize_entry("targets", &self.targets.answers.chosen)?;
        map.serialize_entry("target_req_indices", &self.targets.answers.clauses)?;
        if !self.targets.answers.divisions.is_empty() {
            map.serialize_entry("target_divisions", &self.targets.answers.divisions)?;
        }
        map.serialize_entry("requirement_index", &self.targets.clause)?;
        if self.source_identity.is_some() {
            let source_ref = self.source_ref();
            map.serialize_entry("source_ref", &crate::state::game_object::Exact(&source_ref))?;
        }
        map.serialize_entry("source_lki", &self.source_lki)?;
        map.serialize_entry("ability_index", &self.ability_index)?;
        map.serialize_entry("controller", &self.controller)?;
        map.serialize_entry("id", &self.id)?;
        map.serialize_entry("ordering_class", &self.ordering_class)?;
        map.serialize_entry("context", &self.context)?;
        if let Some(spell) = &self.departed {
            map.serialize_entry("departed_spell", spell)?;
        }
        if self.player.is_some() {
            map.serialize_entry("player", &self.player)?;
        }
        if self.kicked {
            map.serialize_entry("kicked", &true)?;
        }
        if self.triggering_amount != 0 {
            map.serialize_entry("triggering_amount", &self.triggering_amount)?;
        }
        if self.x != 0 {
            map.serialize_entry("x", &self.x)?;
        }
        if !self.spent.is_empty() {
            map.serialize_entry("spent", &self.spent)?;
        }
        if self.attacker.is_some() {
            map.serialize_entry("attacker", &self.attacker)?;
        }
        if !self.chosen_modes.is_empty() {
            map.serialize_entry("chosen_modes", &self.chosen_modes)?;
        }
        if self.modes_chosen {
            map.serialize_entry("modes_chosen", &true)?;
        }
        map.serialize_entry("inline_effects", &self.inline)?;
        if let Some(donor) = self.inherited_from {
            map.serialize_entry("inherited_from", &donor)?;
        }
        if self.acquired.is_some() {
            map.serialize_entry("acquired", &self.acquired)?;
        }
        map.end()
    }
}
