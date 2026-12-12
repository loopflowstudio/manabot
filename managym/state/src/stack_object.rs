use super::ability::Effect;
use super::card::{AbilityGrant, CardDefId};
use super::game_object::{
    AbilitySource, Exact, ObjectId, PermanentLki, PlayerId, PublicId, Target,
};
use crate::binding::ObjectBinding;
use crate::card::SpellProfile;
use crate::payment::PaymentReceipt;

/// The target, clause and division answers of one announcement (CR 601.2c-d),
/// held the same way while it is being announced and once it is on the stack.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct TargetAnswers {
    /// In selection order.
    pub chosen: Vec<Target>,
    /// The targeting clause each entry of `chosen` answers. An activated
    /// ability on the stack leaves it empty when every target is clause 0.
    pub clauses: Vec<usize>,
    /// Announced divided amounts aligned with `chosen`; empty when undivided.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub divisions: Vec<i32>,
}

impl TargetAnswers {
    /// The keys a spell or triggered ability on the stack has always recorded.
    fn serialize_stacked<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("targets", &self.chosen)?;
        map.serialize_entry("target_req_indices", &self.clauses)?;
        if !self.divisions.is_empty() {
            map.serialize_entry("target_divisions", &self.divisions)?;
        }
        map.end()
    }

    /// An activated ability omits its clause indices when they are empty.
    pub fn serialize_activated<S: serde::Serializer>(
        &self,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("targets", &self.chosen)?;
        if !self.clauses.is_empty() {
            map.serialize_entry("target_req_indices", &self.clauses)?;
        }
        if !self.divisions.is_empty() {
            map.serialize_entry("target_divisions", &self.divisions)?;
        }
        map.end()
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct SpellOnStack {
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub leave_stack: crate::permission::LeaveStack,
    /// The zone it was cast from (CR 601.2a); `None` from outside the game
    /// (CR 400.11), which is no zone.
    pub cast_from: Option<super::zone::ZoneType>,
    /// A prepare spell, including copies of a prepare spell (CR 723.3d).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub from_prepared: bool,
    #[serde(rename = "adventure", skip_serializing_if = "SpellProfile::is_front")]
    pub profile: SpellProfile,
    pub id: PublicId,
    #[serde(rename = "card")]
    pub object: ObjectId,
    pub controller: PlayerId,
    /// Immutable meaning of the source card. The serialized field name stays
    /// legacy-compatible for benchmark snapshots and observation adapters.
    #[serde(rename = "source_card_registry_key")]
    pub source_definition_id: CardDefId,
    /// Clauses index the card's `target_requirements()`. Copies retain the
    /// divided amounts through retargeting.
    #[serde(flatten, serialize_with = "TargetAnswers::serialize_stacked")]
    pub answers: TargetAnswers,
    /// Whether the kicker cost was paid while casting (CR 702.33).
    pub kicked: bool,
    /// The value of X announced while casting (CR 107.3); its mana value
    /// on the stack includes it only for printed {X} symbols (CR 202.3e).
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub x: u8,
    /// How many times the replicate cost was paid (CR 702.56a).
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub replicate: u8,
    /// How many instances of storm the spell was cast with (CR 702.40a):
    /// its own keyword plus each granted by a resolved effect.
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub storm: u8,
    /// The sources of each casualty instance paid as this was cast (CR
    /// 702.153a). A source that has left no longer grants the copy.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub casualty: Vec<crate::game_object::ObjectId>,
    /// How many instances of conspire were paid (CR 702.78a).
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub conspire: u8,
    #[serde(flatten, serialize_with = "serialize_spell_modes")]
    pub chosen_modes: Vec<usize>,
    /// The mana actually spent to cast it (CR 601.2h), for "mana spent to
    /// cast" and converge; empty for a spell cast without paying mana.
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub spent: PaymentReceipt,
    /// Additional counters this spell enters with from resolved triggers or
    /// effects targeting/referencing it on the stack (e.g., Wildgrowth Archaic).
    /// Non-copiable (CR 707.10) and dropped if the spell leaves the stack (CR 400.7).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_entry_counters: Option<Box<super::permanent::Counters>>,
    /// The defender of the attacker returned to pay Sneak (CR 702.190b); the
    /// permanent spell enters tapped and attacking it if still legal.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sneak_defender: Option<super::game_object::AttackTarget>,
}

/// Preserve the v16 scalar field for positions expressible by a single mode.
pub fn serialize_spell_modes<S: serde::Serializer>(
    chosen: &[usize],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(1))?;
    if chosen.len() > 1 {
        map.serialize_entry("chosen_modes", chosen)?;
    } else {
        map.serialize_entry("mode", &chosen.first())?;
    }
    map.end()
}

fn cast_from_hand(zone: &Option<super::zone::ZoneType>) -> bool {
    *zone == Some(super::zone::ZoneType::Hand)
}

/// The choices and face to copy if the triggering spell has left the stack.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct CopiableSpell {
    pub spell: SpellOnStack,
    pub values: super::game_object::CopiableValues,
}

/// What a trigger's copy effect copies once its triggering stack object has
/// left the stack: the final spell face and choices, or the ability as it
/// last was (CR 707.10, 608.2h).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
#[serde(untagged)]
pub enum Departed {
    Spell(CopiableSpell),
    Ability(StackObject),
}

impl Departed {
    pub fn spell(&self) -> Option<&CopiableSpell> {
        match self {
            Departed::Spell(copy) => Some(copy),
            Departed::Ability(_) => None,
        }
    }
}

/// A spell as it is on the stack or last existed there (CR 608.2h): what
/// "its controller", "the mana spent to cast that spell" and "its mana value"
/// read after the spell is countered, resolves or otherwise leaves. Copies of
/// spells are spells too (CR 707.10); one cast without paying mana spent none.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct SpellLki {
    #[serde(serialize_with = "super::game_object::exact")]
    pub object: ObjectId,
    pub definition_id: CardDefId,
    pub controller: PlayerId,
    #[serde(default, skip_serializing_if = "SpellProfile::is_front")]
    pub profile: SpellProfile,
    /// Including its announced X (CR 202.3e).
    pub mana_value: u8,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub x: u8,
    /// Where it was cast from (CR 601.2a), for "cast from outside your hand".
    #[serde(skip_serializing_if = "cast_from_hand")]
    pub cast_from: Option<super::zone::ZoneType>,
    /// The mana actually spent to cast it (CR 601.2h) and the objects
    /// that produced it, for "mana spent to cast" and "mana from a
    /// Treasure was spent" after the spell has left the stack.
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub spent: PaymentReceipt,
    #[serde(skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub colors: crate::mana::Colors,
    /// The targets it had, for "those creatures" after it has left (CR 608.2h).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<Target>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct ActivatedAbilityOnStack {
    /// Chosen effects, captured before costs; resolution never re-reads a source.
    pub effects: Vec<Effect>,
    /// The exact activated ability when its effect makes it a copiable value.
    #[serde(rename = "copy_ability", skip_serializing_if = "Option::is_none")]
    pub copiable_ability: Option<std::sync::Arc<crate::effect::CopyException>>,
    /// No catalog identity describes this dynamically granted program.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub program: bool,
    /// Captured from the activated definition; no copy of it is ever made.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub cant_be_copied: bool,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub source_transforms: u32,
    /// The definition lending the activated ability, fixed at activation.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inherited_from: Option<CardDefId>,
    pub id: PublicId,
    pub controller: PlayerId,
    #[serde(rename = "source_card_registry_key")]
    pub source_definition_id: CardDefId,
    /// The exact source; recorded as its slot under `source_card` and whole
    /// under `source_ref`.
    #[serde(flatten, serialize_with = "serialize_activation_source")]
    pub source_object: ObjectId,
    pub ability_index: usize,
    #[serde(flatten, serialize_with = "TargetAnswers::serialize_activated")]
    pub answers: TargetAnswers,
    /// Exact object attached to the source when the ability was activated.
    #[serde(skip_serializing_if = "Option::is_none")]
    #[serde(serialize_with = "crate::game_object::exact")]
    pub attached: Option<ObjectId>,
    /// The announced value of X (CR 602.2b, 601.2b).
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub x: i32,
    /// A loyalty ability's signed loyalty-counter change paid as its cost
    /// (CR 606.4); `None` for any other ability.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub loyalty_change: Option<i32>,
    /// The activated ability's retained linked set (CR 607.5).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub linked_set: Option<super::ability::AbilitySet>,
    /// CR 607.5: the Layer-6 acquiring effect that granted or inherited this
    /// activated ability, fixed at activation. Printed / Layer-1 copies have none.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acquired: Option<AbilityGrant>,
    /// What activating it paid (CR 602.2b): the mana spent and the objects
    /// tapped, sacrificed, discarded or exiled for its cost.
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub paid: PaymentReceipt,
}

fn serialize_activation_source<S: serde::Serializer>(
    source: &ObjectId,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(2))?;
    map.serialize_entry("source_card", source)?;
    map.serialize_entry("source_ref", &Exact(source))?;
    map.end()
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct TriggeredAbilityOnStack {
    /// Captured characteristics if the catalog row alone cannot identify the
    /// triggering face. Forks and copied abilities share this immutable value.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source_face: Option<std::sync::Arc<super::card::PrintedCharacteristics>>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub program: bool,
    /// Whether this occurrence can find its source's departure arrival (CR 400.7e, f).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub follows_departure: bool,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub triggering_amount: i32,
    /// Exact subjects captured at delayed-trigger creation, independent of event context.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub remembered: Vec<ObjectBinding>,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub source_transforms: u32,
    pub id: PublicId,
    pub controller: PlayerId,
    #[serde(flatten)]
    pub source_identity: Option<AbilitySource>,
    pub source_lki: Option<std::sync::Arc<PermanentLki>>,
    #[serde(
        rename = "source_card_registry_key",
        skip_serializing_if = "Option::is_none"
    )]
    pub source_definition_id: Option<CardDefId>,
    pub ability_index: usize,
    #[serde(flatten, serialize_with = "TargetAnswers::serialize_stacked")]
    pub answers: TargetAnswers,
    /// Object from the triggering event that the ability's effects
    /// reference (e.g. the spell that targeted a warded permanent).
    pub context: Option<Target>,
    /// Final copy choices when the triggering spell has already left.
    #[serde(rename = "departed_spell", skip_serializing_if = "Option::is_none")]
    pub departed: Option<std::sync::Arc<Departed>>,
    /// The trigger's player ("they": the caster of the triggering spell).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub player: Option<PlayerId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub kicked: bool,
    /// The ability's X (`PendingTrigger::x`).
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub x: i32,
    /// The mana spent to cast the permanent whose entering triggered this,
    /// for its own "mana spent to cast" (`PendingTrigger::spent`).
    #[serde(skip_serializing_if = "PaymentReceipt::is_empty")]
    pub spent: PaymentReceipt,
    /// The modes chosen for a modal trigger (CR 700.2b); empty for
    /// any other trigger, or when "up to" chose none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub chosen_modes: Vec<usize>,
    /// The complete rule when this is not a slot on the source's face.
    #[serde(rename = "inline_effects")]
    pub inline: Option<Box<super::ability::InlineTrigger>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inherited_from: Option<CardDefId>,
    /// CR 607.5: the Layer-6 acquiring effect that granted or inherited this
    /// triggered ability, or `None` for printed / Layer-1 copied abilities.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub acquired: Option<super::ability::GrantKey>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub enum StackObject {
    Spell(SpellOnStack),
    ActivatedAbility(ActivatedAbilityOnStack),
    TriggeredAbility(TriggeredAbilityOnStack),
}

impl StackObject {
    /// Whether this is an activated or triggered ability; `None` for a spell.
    pub fn ability_kind(&self) -> Option<super::ability::StackAbilityKind> {
        use super::ability::StackAbilityKind;
        match self {
            StackObject::Spell(_) => None,
            StackObject::ActivatedAbility(_) => Some(StackAbilityKind::Activated),
            StackObject::TriggeredAbility(_) => Some(StackAbilityKind::Triggered),
        }
    }

    pub fn id(&self) -> PublicId {
        match self {
            StackObject::Spell(spell) => spell.id,
            StackObject::ActivatedAbility(ability) => ability.id,
            StackObject::TriggeredAbility(triggered) => triggered.id,
        }
    }

    pub fn controller(&self) -> PlayerId {
        match self {
            StackObject::Spell(spell) => spell.controller,
            StackObject::ActivatedAbility(ability) => ability.controller,
            StackObject::TriggeredAbility(triggered) => triggered.controller,
        }
    }

    /// The object as a target: a spell by its object, an ability by its id.
    pub fn as_target(&self) -> Target {
        match self {
            StackObject::Spell(spell) => Target::StackSpell(spell.object),
            object => Target::StackAbility(object.id()),
        }
    }

    /// An effect of a spell uses the spell itself as its exact source.
    /// Abilities retain the source captured when they were created.
    pub fn effect_source(&self) -> Option<AbilitySource> {
        match self {
            Self::Spell(spell) => Some(AbilitySource::new(spell.object, Some(spell.object))),
            Self::ActivatedAbility(ability) => Some(AbilitySource::new(
                ability.source_object,
                Some(ability.source_object),
            )),
            Self::TriggeredAbility(trigger) => trigger.source_identity,
        }
    }

    /// `None` only for a player's inherent triggered ability (CR 702.179d).
    pub fn source_object(&self) -> Option<ObjectId> {
        self.effect_source().map(AbilitySource::object)
    }

    /// The exact source object of an ability; spells have none.
    pub fn source_ref(&self) -> Option<ObjectId> {
        match self {
            Self::Spell(_) => None,
            ability => ability.effect_source().and_then(AbilitySource::reference),
        }
    }

    pub fn source_definition_id(&self) -> Option<CardDefId> {
        match self {
            StackObject::Spell(spell) => Some(spell.source_definition_id),
            StackObject::ActivatedAbility(ability) => Some(ability.source_definition_id),
            StackObject::TriggeredAbility(triggered) => triggered.source_definition_id,
        }
    }

    /// Legacy numeric observation projection. Internal state uses
    /// [`CardDefId`]; the current Python/observation ABI still exposes an
    /// integer registry key with the same value.
    pub fn source_card_registry_key(&self) -> Option<PublicId> {
        self.source_definition_id().map(|id| PublicId(id.0))
    }

    /// The spell's kicker choice, including the choice carried by its ETB trigger.
    pub fn kicked(&self) -> bool {
        match self {
            Self::Spell(spell) => spell.kicked,
            Self::TriggeredAbility(trigger) => trigger.kicked,
            Self::ActivatedAbility(_) => false,
        }
    }

    pub fn ability_index(&self) -> Option<usize> {
        match self {
            StackObject::Spell(_) => None,
            StackObject::ActivatedAbility(ability) => Some(ability.ability_index),
            StackObject::TriggeredAbility(triggered) => Some(triggered.ability_index),
        }
    }

    /// The mana spent to cast the spell, or to cast the permanent whose
    /// entering triggered this ability; empty for an activated ability.
    pub fn spent(&self) -> &PaymentReceipt {
        match self {
            Self::Spell(spell) => &spell.spent,
            Self::TriggeredAbility(trigger) => &trigger.spent,
            Self::ActivatedAbility(_) => PaymentReceipt::none(),
        }
    }

    pub fn x(&self) -> i32 {
        match self {
            Self::Spell(spell) => i32::from(spell.x),
            Self::ActivatedAbility(ability) => ability.x,
            Self::TriggeredAbility(trigger) => trigger.x,
        }
    }

    pub fn answers(&self) -> &TargetAnswers {
        match self {
            Self::Spell(spell) => &spell.answers,
            Self::ActivatedAbility(ability) => &ability.answers,
            Self::TriggeredAbility(trigger) => &trigger.answers,
        }
    }

    pub fn target_req_indices(&self) -> &[usize] {
        &self.answers().clauses
    }

    /// Single-clause activations omit the per-slot indices.
    pub fn target_clause(&self, slot: usize) -> usize {
        self.target_req_indices().get(slot).copied().unwrap_or(0)
    }

    pub fn target_divisions(&self) -> &[i32] {
        &self.answers().divisions
    }

    pub fn targets(&self) -> &[Target] {
        &self.answers().chosen
    }

    pub fn follows_departure(&self) -> bool {
        matches!(self, Self::TriggeredAbility(trigger) if trigger.follows_departure)
    }

    /// The retained linked set an activated ability brought with it (CR 607.5).
    pub fn linked_set(&self) -> Option<super::ability::AbilitySet> {
        match self {
            Self::ActivatedAbility(ability) => ability.linked_set,
            Self::Spell(_) | Self::TriggeredAbility(_) => None,
        }
    }

    pub fn targets_mut(&mut self) -> &mut [Target] {
        match self {
            StackObject::Spell(spell) => &mut spell.answers.chosen,
            StackObject::ActivatedAbility(ability) => &mut ability.answers.chosen,
            StackObject::TriggeredAbility(triggered) => &mut triggered.answers.chosen,
        }
    }
}

impl TriggeredAbilityOnStack {
    pub fn ability_key(&self) -> Option<crate::ability::AbilityKey> {
        use crate::ability::{AbilityKey, AbilitySet, AbilitySlot, TriggerCarrier};
        let set = match self.inline.as_deref().map(|inline| &inline.event) {
            None => AbilitySet::Printed(self.source_definition_id?),
            Some(TriggerCarrier::Condition(_)) => AbilitySet::Acquired(self.acquired?),
            Some(TriggerCarrier::Delayed | TriggerCarrier::Reflexive) => return None,
        };
        Some(AbilityKey {
            source: self.source_object()?,
            set,
            slot: AbilitySlot::Triggered(self.ability_index),
        })
    }

    pub fn source_object(&self) -> Option<ObjectId> {
        self.source_identity.map(AbilitySource::object)
    }
    pub fn source_ref(&self) -> Option<ObjectId> {
        self.source_identity.and_then(AbilitySource::reference)
    }
}

impl ActivatedAbilityOnStack {
    pub fn source_object(&self) -> ObjectId {
        self.source_object
    }

    /// Per-turn identity of a printed activated ability ("the third time this
    /// ability has resolved this turn"); lent and granted programs have none.
    pub fn ability_key(&self) -> Option<crate::ability::AbilityKey> {
        (self.inherited_from.is_none() && !self.program && self.acquired.is_none()).then(|| {
            crate::ability::AbilityKey::activated(
                self.source_object,
                self.source_definition_id,
                self.ability_index,
            )
        })
    }
}
