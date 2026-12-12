//! Runtime objects, checked card ids, and exact identities across zone changes.
//!
//! `CardVec` owns the immutable physical-card roster; `ObjectVec` owns runtime
//! rows. `ObjectId` names one appearance. `PublicId` joins observations and
//! orders timestamps.

use std::{collections::BTreeMap, num::NonZeroU32, sync::Arc};

use super::zone::ZoneType;
use super::{
    ability::{Ability, Effect, ObjectSelector, TargetSpec},
    card::{CardDefId, PrintedCharacteristics, SpellProfile},
    mana::ManaCost,
};

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, crate::walk::Walk,
)]
pub struct PublicId(pub u32);

/// Where an object or continuous effect falls in timestamp order (CR 613.7).
/// Drawn from the same clock as [`PublicId`].
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, crate::walk::Walk,
)]
#[repr(transparent)]
#[serde(transparent)]
pub struct Timestamp(pub u32);

impl Timestamp {
    /// The timestamp of an object that has had no later one: it entered with
    /// this id (CR 613.7).
    pub fn entered_at(id: PublicId) -> Self {
        Self(id.0)
    }
}

/// One zone appearance of a card, token or copy (CR 109, 400.7). It goes
/// stale when that object changes zones; only the zone move's returned id
/// names the successor.
///
/// `slot` is private storage, shared by a card's successive appearances and
/// never reused by another card or token. It orders ids as creation did.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObjectId {
    slot: u32,
    generation: u32,
}

const _: () = assert!(std::mem::size_of::<ObjectId>() == 8);

impl ObjectId {
    /// Storage only: the object store and zone manager name the appearance
    /// they hold. Rules code takes ids from the game, never from numbers.
    #[doc(hidden)]
    #[inline]
    pub(crate) fn in_slot(slot: usize, generation: u32) -> Self {
        Self {
            slot: u32::try_from(slot).expect("object store exceeds u32"),
            generation,
        }
    }

    /// Storage row, for the stores, the state hash and viewer captures.
    #[doc(hidden)]
    #[inline]
    pub fn slot(self) -> usize {
        self.slot as usize
    }

    /// The generation of this appearance within its slot.
    #[inline]
    pub fn generation(self) -> u32 {
        self.generation
    }
}

/// Recorded bytes name an appearance by its slot alone wherever a bare row
/// was recorded before the identity split; `exact` writes both halves.
impl serde::Serialize for ObjectId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.slot)
    }
}

/// Values whose object ids are recorded whole, as `{"entity","incarnation"}`.
pub trait ExactIds {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error>;
}

pub struct Exact<'a, T: ?Sized>(pub &'a T);

impl<T: ExactIds + ?Sized> serde::Serialize for Exact<'_, T> {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize_exact(serializer)
    }
}

/// `#[serde(serialize_with = "exact")]` for a field holding whole object ids.
pub fn exact<T: ExactIds + ?Sized, S: serde::Serializer>(
    value: &T,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    value.serialize_exact(serializer)
}

impl ExactIds for ObjectId {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut id = serializer.serialize_struct("ObjectId", 2)?;
        id.serialize_field("entity", &self.slot)?;
        id.serialize_field("incarnation", &self.generation)?;
        id.end()
    }
}

impl<T: ExactIds> ExactIds for Option<T> {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Some(value) => serializer.serialize_some(&Exact(value)),
            None => serializer.serialize_none(),
        }
    }
}

impl<T: ExactIds + ?Sized> ExactIds for &T {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (**self).serialize_exact(serializer)
    }
}

impl<T: ExactIds> ExactIds for [T] {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter().map(Exact))
    }
}

impl<T: ExactIds + ?Sized> ExactIds for Box<T> {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (**self).serialize_exact(serializer)
    }
}

impl<T: ExactIds> ExactIds for Vec<T> {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.as_slice().serialize_exact(serializer)
    }
}

impl<T: ExactIds + Ord> ExactIds for std::collections::BTreeSet<T> {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter().map(Exact))
    }
}

impl<T: ExactIds, U: serde::Serialize> ExactIds for (T, U) {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&(Exact(&self.0), &self.1), serializer)
    }
}

impl<T: ExactIds, U: serde::Serialize, V: serde::Serialize> ExactIds for (T, U, V) {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&(Exact(&self.0), &self.1, &self.2), serializer)
    }
}

/// One source identity and whether its creator captured an exact reference.
/// Presence remains recorded even for spell and graveyard sources; it is not
/// inferred from the source's zone at serialization time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, crate::walk::Walk)]
pub struct AbilitySource {
    object: ObjectId,
    captured: bool,
}
impl AbilitySource {
    pub fn new(object: ObjectId, reference: Option<ObjectId>) -> Self {
        assert!(
            reference.is_none_or(|id| id.slot() == object.slot()),
            "source slots differ"
        );
        Self {
            object: reference.unwrap_or(object),
            captured: reference.is_some(),
        }
    }
    pub fn exact(object: ObjectId) -> Self {
        Self {
            object,
            captured: true,
        }
    }
    pub fn object(self) -> ObjectId {
        self.object
    }
    pub fn reference(self) -> Option<ObjectId> {
        self.captured.then_some(self.object)
    }
    pub fn optional(object: Option<ObjectId>, reference: Option<ObjectId>) -> Option<Self> {
        assert!(
            object.is_some() || reference.is_none(),
            "reference requires a source"
        );
        object.map(|object| Self::new(object, reference))
    }
}
impl serde::Serialize for AbilitySource {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(Some(2))?;
        map.serialize_entry("source_card", &self.object)?;
        map.serialize_entry("source_ref", &Exact(&self.reference()))?;
        map.end()
    }
}
/// V16 frame projection of the same source identity; an absent source emits
/// both null fields rather than omitting them.
pub fn serialize_frame_source<S: serde::Serializer>(
    source: &Option<AbilitySource>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(2))?;
    map.serialize_entry("source", &source.map(AbilitySource::object))?;
    map.serialize_entry(
        "source_ref",
        &Exact(&source.and_then(AbilitySource::reference)),
    )?;
    map.end()
}

/// A physical-card roster index (CR 108.2), independent of appearance ids.
///
/// Internally one-based so an optional card association is also four bytes.
/// Serialization retains the zero-based number in saved decisions and rosters.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(transparent)]
pub struct CardId(NonZeroU32);

impl CardId {
    #[inline]
    fn from_index(index: usize) -> Self {
        let one_based = u32::try_from(index)
            .ok()
            .and_then(|index| index.checked_add(1))
            .and_then(NonZeroU32::new)
            .expect("physical-card roster exceeds u32");
        Self(one_based)
    }

    /// Zero-based roster position, which is also the card's storage slot.
    #[inline]
    pub(crate) fn index(self) -> usize {
        (self.0.get() - 1) as usize
    }
}

impl serde::Serialize for CardId {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_u32(self.0.get() - 1)
    }
}

/// A physical Magic card (CR 108), retained independently of its appearances.
/// The immutable roster is built at setup, including outside-game cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Card {
    pub owner: PlayerId,
    pub definition: CardDefId,
    pub public_id: PublicId,
}

impl Card {
    /// The physical card a freshly instantiated card object stands for.
    pub fn of(object: &Object) -> Self {
        Self {
            owner: object.owner,
            definition: object.definition_id,
            public_id: object.id,
        }
    }
}

/// Flat physical-card roster, frozen after setup and shared by every clone
/// of the game (search clones it per node). Tokens and copies belong solely
/// to the object store.
#[derive(Clone, Debug, Default)]
pub struct CardVec(Arc<[Card]>);

impl CardVec {
    pub fn new(cards: Vec<Card>) -> Self {
        Self(cards.into())
    }

    /// A private world's physical roster follows its assigned printings.
    pub fn assign_printing(&mut self, card: CardId, definition: CardDefId) {
        Arc::make_mut(&mut self.0)[card.index()].definition = definition;
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::ops::Index<CardId> for CardVec {
    type Output = Card;

    #[inline]
    fn index(&self, card: CardId) -> &Card {
        &self.0[card.index()]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub enum ObjectLookupError {
    /// No object was ever stored there.
    Missing,
    /// The object changed zones or ceased to exist (CR 400.7).
    Stale,
    WrongZone,
}

/// The values copied from one exact appearance, before new exceptions apply.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct CopiableValues {
    pub definition_id: Option<CardDefId>,
    pub definition: crate::card::ObjectDefinition,
    /// A transforming source's raw faces; a token copy of it is a
    /// transforming token (CR 707.8a).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub faces: Option<TransformingFaces>,
    /// One copy effect supplies the copiable values of both physical faces.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub copy_overrides_faces: bool,
    pub copy: Option<crate::effect::CopyEffect>,
}

/// Effective characteristics and permanent status used by battlefield predicates.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct BattlefieldFacts {
    pub types: crate::card::CardTypes,
    pub subtypes: Vec<String>,
    pub supertypes: Vec<String>,
    pub colors: crate::mana::Colors,
    pub name: String,
    pub mana_value: u8,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub has_no_abilities: bool,
    pub is_legendary: bool,
    pub token: bool,
    pub attacking: bool,
    pub in_combat: bool,
    pub tapped: bool,
    /// It was modified (CR 700.9) immediately before it left, so leaves-the-
    /// battlefield triggers can look back at its counters and attachments.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub modified: bool,
    /// The exact object's battlefield entry turn, zero for a preexisting object.
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub entry_turn: u32,
    /// It entered as a manifest (CR 701.40), so references to it keep the
    /// permanent alias after it was turned face up and left.
    #[serde(rename = "manifested", skip_serializing_if = "std::ops::Not::not")]
    pub entered_face_down: bool,
    /// It was face down when it left (CR 708.2). Distinct from lacking a
    /// catalog definition: a face-up copy of a manifest has none either.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub face_down: bool,
    /// The choice it made as it entered, so "the chosen type" still reads
    /// after its source left (CR 608.2h).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chosen: Option<Arc<crate::permanent::ValueChoice>>,
}

impl BattlefieldFacts {
    /// Whether this object entered the battlefield on `turn` (never a
    /// preexisting object, whose entry turn is zero).
    pub fn entered_this_turn(&self, turn: u32) -> bool {
        turn != 0 && self.entry_turn == turn
    }
}

/// Battlefield facts retained for a departed exact object.
///
/// Ordinary copiable values resolve through the immutable catalog. A departure
/// with a distinct form retains its shared definition and copy exceptions.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct PermanentLki {
    /// Ordinary appearances use their immutable catalog row directly.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copiable: Option<Arc<CopiableValues>>,
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub transforms: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inherited_from: Option<crate::card::CardDefId>,
    /// Effective grants retained at the event boundary, including after ability loss.
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub granted_abilities: Box<[crate::ability::EffectiveTrigger]>,
    pub keywords: crate::card::Keywords,
    /// Its creature types as it last existed (CR 608.2h), sorted; read when
    /// a departed target's partners must share one (Secret Tunnel).
    #[serde(skip_serializing_if = "crate::subtype::CreatureTypes::is_empty")]
    pub creature_types: crate::subtype::CreatureTypes,
    /// The battlefield slot it occupied, so a departed `Target::Permanent`
    /// finds its last known information.
    pub permanent: PermanentId,
    pub battlefield: Arc<BattlefieldFacts>,
    #[serde(serialize_with = "exact")]
    pub attached_to: Option<AttachmentTarget>,
    /// The permanents attached to it as it last existed, so a departed host's
    /// "equipment that was attached to it" survives its leaving (CR 603.10a).
    /// Boxed and absent when nothing was attached, so every departure's
    /// record stays small.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "exact")]
    pub attachments: Option<Box<Vec<ObjectId>>>,
    /// Second component's slot appearance immediately before the meld separates.
    #[serde(skip_serializing_if = "Option::is_none", serialize_with = "exact")]
    pub meld_partner: Option<ObjectId>,
    /// The object had lost all abilities, so it triggers nothing as it leaves.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub abilities_lost: bool,
    /// It had been dealt damage this turn.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub dealt_damage_this_turn: bool,
    /// Its power as it last existed ("that creature's power").
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub power: i32,
    /// Its toughness as it last existed ("its toughness").
    #[serde(skip_serializing_if = "crate::is_zero")]
    pub toughness: i32,
    /// Its counters as it last existed ("put its counters on ...").
    #[serde(skip_serializing_if = "crate::permanent::Counters::is_empty")]
    pub counters: crate::permanent::Counters,
    /// The departed appearance; recorded as `object_ref` and its slot as `card`.
    #[serde(flatten, serialize_with = "serialize_lki_object")]
    pub object: ObjectId,
    pub owner: PlayerId,
    pub controller: PlayerId,
    pub definition_id: CardDefId,
    pub presentation_id: PublicId,
}

impl PermanentLki {
    /// The printed triggered abilities it had as it left: none if it had lost
    /// all abilities.
    pub fn printed_triggers<'a>(&self, face: &'a PrintedCharacteristics) -> &'a [Ability] {
        if self.abilities_lost {
            &[]
        } else {
            &face.abilities
        }
    }

    /// Whether it was a creature immediately before departure (CR 603.10a).
    pub fn was_creature(&self) -> bool {
        self.battlefield.types.is_creature()
    }

    pub fn was_land(&self) -> bool {
        self.battlefield.types.is_land()
    }
}

fn serialize_lki_object<S: serde::Serializer>(
    object: &ObjectId,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    use serde::ser::SerializeMap;
    let mut map = serializer.serialize_map(Some(2))?;
    map.serialize_entry("object_ref", &Exact(object))?;
    map.serialize_entry("card", object)?;
    map.end()
}

/// Last-known battlefield facts of departed exact objects, keyed by object,
/// with each battlefield slot's departed object at hand. Zone-change
/// events carry their own departure identity, never a latest-by-row query.
/// Iterates in object order; the canonical state hash serializes that.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PermanentLkiLog {
    by_object: BTreeMap<ObjectId, PermanentLki>,
    indexes: Box<DepartureIndexes>,
}

#[derive(Clone, Debug, Default, PartialEq)]
struct DepartureIndexes {
    /// Departures still carrying extra copiable values.
    forms: std::collections::BTreeSet<ObjectId>,
    /// The departed object that occupied each battlefield slot, by
    /// `PermanentId`; a slot is never reused.
    by_permanent: Vec<Option<ObjectId>>,
}

impl PermanentLkiLog {
    pub fn insert(&mut self, lki: PermanentLki) {
        let object = lki.object;
        let slot = lki.permanent.0;
        if self.indexes.by_permanent.len() <= slot {
            self.indexes.by_permanent.resize(slot + 1, None);
        }
        self.indexes.by_permanent[slot].get_or_insert(object);
        if lki.copiable.is_some() {
            self.indexes.forms.insert(object);
        }
        self.by_object.insert(object, lki);
    }

    /// Release extra values once no resolution can read the departed form.
    /// Only visits departures that still own a snapshot.
    pub fn retain_forms(&mut self, mut keep: impl FnMut(ObjectId) -> bool) {
        self.indexes.forms.retain(|object| {
            if keep(*object) {
                return true;
            }
            self.by_object
                .get_mut(object)
                .expect("indexed departure")
                .copiable = None;
            false
        });
    }

    pub fn get(&self, object: ObjectId) -> Option<&PermanentLki> {
        self.by_object.get(&object)
    }

    pub fn contains(&self, object: ObjectId) -> bool {
        self.by_object.contains_key(&object)
    }

    /// The departed object that occupied a battlefield slot.
    pub fn for_permanent(&self, permanent: PermanentId) -> Option<&PermanentLki> {
        self.indexes
            .by_permanent
            .get(permanent.0)
            .copied()
            .flatten()
            .and_then(|object| self.by_object.get(&object))
    }

    pub fn iter(&self) -> impl Iterator<Item = (&ObjectId, &PermanentLki)> {
        self.by_object.iter()
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, crate::walk::Walk,
)]
pub struct PermanentId(pub usize);

#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    crate::walk::Walk,
)]
pub struct PlayerId(pub usize);

/// What an Aura or Equipment is attached to (CR 301.5, 303.4): an exact
/// battlefield object, or a player for an Aura with enchant player (CR
/// 303.4, 702.5d). A 32-bit seat keeps the permanent row compact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, crate::walk::Walk)]
pub enum AttachmentTarget {
    Permanent(ObjectId),
    Player(u32),
}

impl AttachmentTarget {
    pub fn of_player(player: PlayerId) -> Self {
        Self::Player(u32::try_from(player.0).expect("seat fits in u32"))
    }

    /// The attached object, when attached to a permanent.
    pub fn object(self) -> Option<ObjectId> {
        match self {
            Self::Permanent(object) => Some(object),
            Self::Player(_) => None,
        }
    }

    /// The enchanted player, when attached to a player.
    pub fn player(self) -> Option<PlayerId> {
        match self {
            Self::Player(seat) => Some(PlayerId(seat as usize)),
            Self::Permanent(_) => None,
        }
    }
}

/// A permanent attachment records its exact object as before; a player
/// attachment records `{"player": seat}`.
impl ExactIds for AttachmentTarget {
    fn serialize_exact<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        match self {
            Self::Permanent(object) => object.serialize_exact(serializer),
            Self::Player(seat) => {
                use serde::ser::SerializeStruct;
                let mut attached = serializer.serialize_struct("AttachedPlayer", 1)?;
                attached.serialize_field("player", seat)?;
                attached.end()
            }
        }
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, crate::walk::Walk,
)]
pub enum Target {
    Player(PlayerId),
    Permanent(PermanentId),
    StackSpell(ObjectId),
    /// An activated or triggered ability on the stack, by its stack object id.
    StackAbility(PublicId),
    GraveyardCard(#[serde(serialize_with = "exact")] ObjectId),
    /// A card in exile. Whether it must be linked to the targeting source
    /// (CR 607.2a) is the targeting spec's `exiled_with_source` flag.
    ExiledCard(#[serde(serialize_with = "exact")] ObjectId),
}

// Typed index wrappers — prevent accidental cross-collection indexing.

#[derive(Clone, Debug, serde::Serialize, crate::walk::Walk)]
pub struct ObjectVec<T>(pub Vec<T>);

impl<T> Default for ObjectVec<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> std::ops::Deref for ObjectVec<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T> std::ops::DerefMut for ObjectVec<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}
impl ObjectVec<Object> {
    /// Retained printing, independent of the slot's current copy or face.
    /// This is definition provenance, never a lookup of a departed object.
    pub fn retained_base(&self, object: ObjectId) -> Option<(CardDefId, &PrintedCharacteristics)> {
        self.get(object.slot()).map(Object::retained_base)
    }

    /// Current viewer identity, ownership and kind of this storage slot.
    pub fn provenance(&self, object: ObjectId) -> Option<(PublicId, PlayerId, ObjectKind)> {
        self.get(object.slot())
            .map(|row| (row.id, row.owner, row.kind()))
    }

    /// Narrow a storage id once; missing rows, tokens and spell copies are not cards.
    #[inline]
    pub fn card_id(&self, object: ObjectId) -> Option<CardId> {
        self.get(object.slot())
            .filter(|value| value.is_card())
            .map(|_| CardId::from_index(object.slot()))
    }
}

#[derive(Clone, Debug, serde::Serialize, crate::walk::Walk)]
pub struct PermanentVec<T>(pub Vec<T>);

impl<T> Default for PermanentVec<T> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T> std::ops::Deref for PermanentVec<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Vec<T> {
        &self.0
    }
}
impl<T> std::ops::DerefMut for PermanentVec<T> {
    fn deref_mut(&mut self) -> &mut Vec<T> {
        &mut self.0
    }
}
impl<T> std::ops::Index<PermanentId> for PermanentVec<T> {
    type Output = T;
    fn index(&self, id: PermanentId) -> &T {
        &self.0[id.0]
    }
}
impl<T> std::ops::Index<&PermanentId> for PermanentVec<T> {
    type Output = T;
    fn index(&self, id: &PermanentId) -> &T {
        &self.0[id.0]
    }
}
impl<T> std::ops::IndexMut<PermanentId> for PermanentVec<T> {
    fn index_mut(&mut self, id: PermanentId) -> &mut T {
        &mut self.0[id.0]
    }
}

#[derive(Debug, Default, Clone, serde::Serialize, crate::walk::Walk)]
pub struct IdGenerator {
    next_id: u32,
}

impl IdGenerator {
    pub fn next_id(&mut self) -> PublicId {
        let out = PublicId(self.next_id);
        self.next_id += 1;
        out
    }

    pub fn next_timestamp(&mut self) -> Timestamp {
        Timestamp::entered_at(self.next_id())
    }

    pub fn watermark(&self) -> u32 {
        self.next_id
    }
}

// ---------------------------------------------------------------------------
// Runtime objects

/// The kind of object a runtime object is (CR 109.1). An object keeps its
/// kind for its whole life. A copy of a permanent spell resolves into a new
/// token appearance (CR 111.12, 608.3f); the zone mint sets that successor kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, crate::walk::Walk)]
pub enum ObjectKind {
    /// A Magic card (CR 108.2), from a card definition.
    Card,
    /// A token (CR 111.1), from a [`TokenDefinition`](crate::card::TokenDefinition) or a copy effect. It
    /// ceases to exist in any zone but the battlefield (CR 111.7, 704.5d).
    Token,
    /// A copy of a spell (CR 707.10, 723.3c), made on the stack. It ceases to exist
    /// in any zone but the stack (CR 704.5e).
    Copy,
    /// An emblem in the command zone (CR 114).
    Emblem,
}

/// A raw face: a catalog row id and its printed characteristics, before any
/// copy exception.
pub type Face = (CardDefId, Arc<PrintedCharacteristics>);

/// Both raw faces of a transforming double-faced object (CR 712.1): a
/// transforming double-faced card, or a transforming token made as a copy of
/// one (CR 707.8a). Copy exceptions are never written into these faces; each
/// face transition applies them to the face it shows (CR 707.9b).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, crate::walk::Walk)]
pub struct TransformingFaces {
    pub front: Face,
    pub back: Face,
    /// The back face is up (CR 712.6d).
    pub back_up: bool,
}

impl TransformingFaces {
    /// The face that is up.
    pub fn shown(&self) -> &Face {
        if self.back_up {
            &self.back
        } else {
            &self.front
        }
    }

    /// The same faces turned over (CR 701.27a).
    pub fn turned_over(&self) -> Self {
        Self {
            back_up: !self.back_up,
            ..self.clone()
        }
    }
}

/// What an object is beyond its shown printed face, in any zone, when that
/// differs from an ordinary card or token resting on its own printing: the
/// physical printing behind a face-down, melded or entry-copy permanent, an
/// inset Adventure, Omen or prepared spell being cast or a modal back face
/// cast or played (CR 715.3, 712.11), a transforming object's raw faces, and
/// the copy effect behind its copiable values.
///
/// Boxed on [`Object::form`] so ordinary objects allocate nothing. Melded zone
/// membership belongs to `ZoneManager`, not here.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ObjectForm {
    /// The object's own printing while it shows another face (a manifest's
    /// 2/2, a meld result, an entry copy, an inset spell, a modal back face),
    /// restored by its next zone move (CR 400.7, 707.5, 708.9, 713.8).
    backing: Option<Face>,
    /// A transforming object's raw faces. A double-faced card that has not
    /// transformed reads them from the catalog instead.
    faces: Option<TransformingFaces>,
    /// Face down (CR 708.2): a copy can be masked over the physical printing.
    face_down: Option<FaceDown>,
    /// The copy effect that made this object a copy (CR 707.2); the shown
    /// face is then the copiable values that effect produced.
    copy: Option<crate::effect::CopyEffect>,
    /// The creature type chosen as an emblem was created (CR 114.1), which
    /// its abilities read as "the chosen type".
    chosen: Option<Arc<crate::permanent::ValueChoice>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum FaceDown {
    Printed,
    Copy(Face),
}

/// One object in a game: a card, a token or a copy of a spell, told apart
/// by [`Object::kind`]. Its shown characteristics are read through `Deref`;
/// zone state (a `Permanent`, a stack entry) lives beside it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Object {
    pub id: PublicId,
    kind: ObjectKind,
    pub definition_id: CardDefId,
    /// Compatibility name for the existing observation ABI. This is always
    /// the numeric representation of `definition_id`.
    pub registry_key: PublicId,
    pub owner: PlayerId,
    /// The face it shows, with any copy exceptions applied.
    definition: Arc<PrintedCharacteristics>,
    /// Physical backing, raw faces, orientation and copy effect, when they
    /// differ from an ordinary object on its own printing. Fixtures may take
    /// and restore it; rules code changes it only through `Object` methods.
    pub form: Option<Box<ObjectForm>>,
}

impl Object {
    /// An object of a catalog row: a token for a token definition's row, a
    /// card otherwise.
    pub fn from_definition(
        id: PublicId,
        owner: PlayerId,
        definition_id: CardDefId,
        definition: Arc<PrintedCharacteristics>,
        kind: ObjectKind,
    ) -> Self {
        Self {
            id,
            kind,
            definition_id,
            registry_key: PublicId(definition_id.0),
            owner,
            definition,
            form: None,
        }
    }

    /// A token with copiable values (CR 707.2, 111.1): the shown face
    /// `definition`, the raw `faces` of a transforming source (CR 707.8a) and
    /// the source's copy effect. `exceptions` then apply after the source's
    /// own (CR 707.9b). Token status is not copiable; it is this object's kind.
    pub fn token_with_copiable_values(
        id: PublicId,
        owner: PlayerId,
        values: &CopiableValues,
        exceptions: &[crate::effect::CopyException],
    ) -> Self {
        let mut token = Self::from_copiable_values(id, owner, values);
        token.kind = ObjectKind::Token;
        token.apply_copy_exceptions(exceptions);
        token
    }

    /// Reconstruct the shown face and copy exceptions of a retained appearance.
    pub fn from_copiable_values(id: PublicId, owner: PlayerId, values: &CopiableValues) -> Self {
        let mut object = Self::from_definition(
            id,
            owner,
            values.definition_id.unwrap_or(CardDefId::ANONYMOUS),
            Arc::clone(&values.definition.printed),
            values.definition.kind,
        );
        if values.faces.is_some() || values.copy.is_some() {
            object.form = Some(Box::new(ObjectForm {
                backing: values.copy_overrides_faces.then(|| {
                    values
                        .faces
                        .as_ref()
                        .expect("copy over two faces")
                        .front
                        .clone()
                }),
                faces: values.faces.clone(),
                copy: values.copy.clone(),
                ..Default::default()
            }));
        }
        object
    }

    /// Copy a shown face, retaining any physical faces in this object's form.
    pub fn become_copy_of(&mut self, source: &Object, exceptions: &[crate::effect::CopyException]) {
        self.become_copy(
            source.definition_id,
            source.copiable_definition(),
            source.copy().cloned(),
            self.form_faces().cloned(),
            exceptions,
        );
    }

    /// Same copy operation when the source is known by its current or last
    /// known copiable values (CR 608.2h).
    pub fn become_copy_of_values(
        &mut self,
        values: CopiableValues,
        faces: Option<TransformingFaces>,
        exceptions: &[crate::effect::CopyException],
    ) {
        self.become_copy(
            values.definition_id.unwrap_or(CardDefId::ANONYMOUS),
            values.definition.printed,
            values.copy,
            faces,
            exceptions,
        );
    }

    /// Keep the linked set of a retained activated ability (CR 607.5). Call
    /// right after becoming a copy: the ability is the last exception, and a
    /// retained ability of another kind has no set to keep.
    pub fn link_retained_activation(&mut self, set: Option<crate::ability::AbilitySet>) {
        let copy = self.form.as_deref_mut().and_then(|form| form.copy.as_mut());
        let (Some(copy), Some(set)) = (copy, set) else {
            return;
        };
        if let Some(crate::effect::CopyException::GrantActivated(_)) = copy.exceptions.last() {
            let index = copy.exceptions.len() - 1;
            copy.linked_sets.push((index, set));
        }
    }

    fn copy_linked_sets(&self) -> &[(usize, crate::ability::AbilitySet)] {
        self.copy().map_or(&[], |copy| &copy.linked_sets)
    }

    fn become_copy(
        &mut self,
        definition_id: CardDefId,
        definition: Arc<PrintedCharacteristics>,
        copy: Option<crate::effect::CopyEffect>,
        faces: Option<TransformingFaces>,
        exceptions: &[crate::effect::CopyException],
    ) {
        let (id, row) = self.retained_definition();
        let backing = (id, Arc::clone(row));
        self.definition_id = definition_id;
        self.registry_key = PublicId(definition_id.0);
        self.definition = definition;
        self.form = Some(Box::new(ObjectForm {
            backing: Some(backing),
            faces,
            copy,
            ..Default::default()
        }));
        self.apply_copy_exceptions(exceptions);
    }

    /// Record the copy's root and apply new exceptions after inherited ones.
    pub fn apply_copy_exceptions(&mut self, exceptions: &[crate::effect::CopyException]) {
        for exception in exceptions {
            exception.apply(self);
        }
        let of = self.definition_id;
        self.form
            .get_or_insert_with(Default::default)
            .copy
            .get_or_insert_with(|| crate::effect::CopyEffect {
                of,
                exceptions: Vec::new(),
                linked_sets: Vec::new(),
            })
            .exceptions
            .extend_from_slice(exceptions);
    }

    /// The copy effect that made this object a copy (CR 707.2).
    pub fn copy(&self) -> Option<&crate::effect::CopyEffect> {
        let form = self.form.as_deref()?;
        form.copy.as_ref().filter(|_| form.face_down.is_none())
    }

    /// The copy effect under a face-down appearance, for canonical state.
    pub fn masked_copy(&self) -> Option<(CardDefId, &crate::effect::CopyEffect)> {
        let form = self.form.as_deref()?;
        match form.face_down.as_ref()? {
            FaceDown::Printed => None,
            FaceDown::Copy((id, _)) => form.copy.as_ref().map(|copy| (*id, copy)),
        }
    }

    /// The printing behind a face-down, melded or entry-copy form.
    pub fn backing(&self) -> Option<&Face> {
        self.form.as_deref()?.backing.as_ref()
    }

    /// Raw faces held by the form: a transformed card or a transforming token.
    /// A double-faced card on its front face has none here; whether an object
    /// can transform is `ContentPack::transforming_faces`.
    pub fn form_faces(&self) -> Option<&TransformingFaces> {
        self.form.as_deref()?.faces.as_ref()
    }

    /// Face down (CR 708.2).
    pub fn is_face_down(&self) -> bool {
        self.form
            .as_deref()
            .is_some_and(|form| form.face_down.is_some())
    }

    /// Whether two objects are identical in everything except their unique `id`
    /// and neither is face down. Exhaustive destructuring ensures any new field
    /// on `Object` is explicitly classified.
    pub fn same_object_identity(&self, other: &Self) -> bool {
        let Self {
            id: _, // unique per object
            kind,
            definition_id,
            registry_key,
            owner,
            definition,
            form,
        } = self;
        let Self {
            id: _,
            kind: other_kind,
            definition_id: other_def,
            registry_key: other_reg,
            owner: other_owner,
            definition: other_printed,
            form: other_form,
        } = other;
        if self.is_face_down() || other.is_face_down() {
            return false;
        }
        kind == other_kind
            && definition_id == other_def
            && registry_key == other_reg
            && owner == other_owner
            && form == other_form
            && (Arc::ptr_eq(definition, other_printed) || definition == other_printed)
    }

    /// The base that a zone move restores, including fixture edits. It never
    /// follows an entry-copy or transformed face installed on a later appearance.
    pub fn retained_base(&self) -> (CardDefId, &PrintedCharacteristics) {
        let (id, row) = self.retained_definition();
        (id, &**row)
    }

    /// Assign a printing in a sampled world while preserving its current appearance.
    pub fn assign_hidden_printing(&mut self, id: CardDefId, row: Arc<PrintedCharacteristics>) {
        match self
            .form
            .as_deref_mut()
            .and_then(|form| form.backing.as_mut())
        {
            Some(backing) => *backing = (id, row),
            None => self.show(id, row),
        }
    }

    pub fn retained_definition(&self) -> (CardDefId, &Arc<PrintedCharacteristics>) {
        self.backing()
            .or(self.form_faces().map(|faces| &faces.front))
            .map_or((self.definition_id, &self.definition), |(id, row)| {
                (*id, row)
            })
    }

    /// Mint the values of a new zone appearance (CR 400.7), consuming the
    /// retained base in place rather than loading another definition. Only
    /// the zone-move authority calls this, alongside advancing identity.
    ///
    /// `entry_copy` assigns the prospective values already installed by an
    /// enters-as-copy replacement to the new entry (CR 614.1c, 614.12).
    /// Otherwise the old appearance's backing (the printing behind a face-down,
    /// melded, entry-copy, inset-spell or modal-back form) or front face
    /// returns. A token or spell copy starts with its own copiable base, not a
    /// physical printing.
    pub fn mint_appearance(&mut self, from: Option<ZoneType>, to: ZoneType, entry_copy: bool) {
        debug_assert!(!entry_copy || (to == ZoneType::Battlefield && self.copy().is_some()));
        if !entry_copy && (self.is_card() || from == Some(ZoneType::Battlefield)) {
            if let Some(form) = self.form.as_deref_mut() {
                if let Some((id, definition)) = form.backing.take() {
                    // An entry copy, meld or face-down form ends with its
                    // appearance (CR 707.5, 708.9, 713.8).
                    self.form = None;
                    self.show(id, definition);
                } else if let Some(faces) = form.faces.as_ref().filter(|faces| faces.back_up) {
                    // CR 712.6a. A token made as a copy keeps its inherent
                    // copy exceptions on its front face, just as on a transform.
                    let front = faces.turned_over();
                    self.show_transforming_face(front);
                }
            }
        }
        // CR 111.12, 608.3f: the resolving copy's successor is a token.
        if to == ZoneType::Battlefield && self.kind == ObjectKind::Copy {
            self.kind = ObjectKind::Token;
        }
    }

    /// A fresh copy of a spell on the stack (CR 707.10), never a card.
    pub fn spell_copy(source: Self, id: PublicId, owner: PlayerId) -> Self {
        Self {
            id,
            owner,
            kind: ObjectKind::Copy,
            ..source
        }
    }

    #[inline]
    pub fn kind(&self) -> ObjectKind {
        self.kind
    }

    /// Whether it is a Magic card (CR 108.2): not a token or a copy. Effects
    /// that say "card" see only these.
    #[inline]
    pub fn is_card(&self) -> bool {
        self.kind == ObjectKind::Card
    }

    /// A copy can cover both physical faces with one set of copiable values.
    pub fn copy_overrides_faces(&self) -> bool {
        self.form_faces().is_some() && self.backing().is_some() && self.copy().is_some()
    }

    /// The front face sets mana value for a nonmodal back face (CR 202.3b).
    pub fn front_face_mana_cost_applies(&self) -> bool {
        self.form_faces()
            .is_some_and(|faces| faces.back_up && !faces.front.1.modal_back)
            && !self.copy_overrides_faces()
            && !self.is_face_down()
    }

    pub fn mana_value_cost(&self) -> Option<&ManaCost> {
        if self.front_face_mana_cost_applies() {
            self.form_faces()
                .and_then(|faces| faces.front.1.mana_cost.as_ref())
        } else {
            self.mana_cost.as_ref()
        }
    }

    /// Mana value with the spell's announced X, or zero for X outside the stack.
    pub fn mana_value_with_x(&self, x: u8) -> u8 {
        self.mana_value_cost()
            .map_or(0, |cost| cost.mana_value_at(x))
    }

    /// Whether its back face is up (CR 712.6d).
    pub fn is_transformed(&self) -> bool {
        self.form_faces().is_some_and(|faces| faces.back_up)
    }

    /// Show the up face of `faces`, applying the copy effect's exceptions
    /// once to that raw face (CR 707.8a, 707.9b, 712.6). Whether the object
    /// may transform at all is the caller's question (CR 712.7).
    pub fn show_transforming_face(&mut self, faces: TransformingFaces) {
        let shown = (!self.copy_overrides_faces()).then(|| faces.shown().clone());
        self.form.get_or_insert_with(Default::default).faces = Some(faces);
        if let Some((id, row)) = shown {
            self.show(id, row);
        }
        self.settle_form();
    }

    /// Show a meld result (CR 713.5c), keeping the primary card's printing
    /// for its next zone move.
    pub fn show_melded(&mut self, id: CardDefId, definition: Arc<PrintedCharacteristics>) {
        self.show_over_backing(id, definition);
    }

    /// Turn face down as `definition`, the face-down characteristics
    /// (CR 708.2), hiding this object's printing behind it.
    pub fn turn_face_down(&mut self, definition: Arc<PrintedCharacteristics>) {
        let masked = if self.copy().is_some() {
            let copy = (self.definition_id, Arc::clone(&self.definition));
            self.assign_definition(CardDefId::ANONYMOUS, definition);
            FaceDown::Copy(copy)
        } else {
            self.show_over_backing(CardDefId::ANONYMOUS, definition);
            FaceDown::Printed
        };
        self.form.as_deref_mut().expect("backed form").face_down = Some(masked);
    }

    /// Show an inset spell while keeping the underlying card for its next move.
    pub fn show_inset(&mut self, profile: SpellProfile) {
        if profile.is_front() {
            return;
        }
        let spell = Arc::clone(self.inset_definition(profile).expect("offered inset spell"));
        if profile == SpellProfile::FaceDown {
            self.turn_face_down(spell);
        } else {
            self.show_over_backing(self.definition_id, spell);
        }
    }

    /// Turn a face-down object face up in place, showing its hidden printing
    /// (CR 708.8). False when it is not face down.
    pub fn turn_face_up(&mut self) -> bool {
        let Some(form) = self.form.as_deref_mut() else {
            return false;
        };
        match form.face_down.take() {
            None => return false,
            Some(FaceDown::Printed) => {
                let (id, definition) = form.backing.take().expect("face down over a printing");
                self.show(id, definition);
            }
            Some(FaceDown::Copy((id, definition))) => self.assign_definition(id, definition),
        }
        self.settle_form();
        true
    }

    fn show_over_backing(&mut self, id: CardDefId, definition: Arc<PrintedCharacteristics>) {
        let backing = (self.definition_id, Arc::clone(&self.definition));
        self.form.get_or_insert_with(Default::default).backing = Some(backing);
        self.show(id, definition);
    }

    /// Show one face. Its kind stays (a double-faced token is a token on
    /// either face), and the copy effect's exceptions apply to it once,
    /// keeping the copy's root (CR 707.8a, 707.9b).
    fn show(&mut self, id: CardDefId, definition: Arc<PrintedCharacteristics>) {
        self.assign_definition(id, definition);
        if let Some(copy) = self.form.as_deref_mut().and_then(|form| form.copy.take()) {
            for exception in &copy.exceptions {
                exception.apply(self);
            }
            self.form.as_deref_mut().expect("copy form").copy = Some(copy);
        }
    }

    /// The choice this emblem was created with.
    pub fn emblem_choice(&self) -> Option<&crate::permanent::ValueChoice> {
        self.form.as_deref()?.chosen.as_deref()
    }

    /// Bind the choice made as this emblem is created (CR 114.1).
    pub fn set_emblem_choice(&mut self, choice: crate::permanent::ValueChoice) {
        debug_assert_eq!(self.kind, ObjectKind::Emblem);
        self.form.get_or_insert_with(Default::default).chosen = Some(Arc::new(choice));
    }

    fn assign_definition(&mut self, id: CardDefId, definition: Arc<PrintedCharacteristics>) {
        self.definition_id = id;
        self.registry_key = PublicId(id.0);
        self.definition = definition;
    }

    /// Drop a form that says nothing the catalog does not: a double-faced
    /// card back on its front face with no copy, backing or orientation.
    fn settle_form(&mut self) {
        let ordinary = self.form.as_deref().is_some_and(|form| {
            form.backing.is_none()
                && form.chosen.is_none()
                && form.face_down.is_none()
                && form.copy.is_none()
                && form
                    .faces
                    .as_ref()
                    .is_none_or(|faces| !faces.back_up && self.kind == ObjectKind::Card)
        });
        if ordinary {
            self.form = None;
        }
    }

    /// The shared characteristics used to announce, pay for and stack a spell.
    #[inline]
    pub fn front_or_inset(&self, profile: SpellProfile) -> Option<&Arc<PrintedCharacteristics>> {
        if profile.is_front() {
            Some(&self.definition)
        } else {
            self.inset_definition(profile)
        }
    }

    /// Set the base power and toughness of a token being created, as the
    /// creating effect defines them (CR 111.3). They are part of its face
    /// and so of its copiable values (CR 707.2).
    pub fn define_base_pt(&mut self, power: i32, toughness: i32) {
        let face = Arc::make_mut(&mut self.definition);
        face.power = Some(power);
        face.toughness = Some(toughness);
    }

    /// Snapshot the current copiable face without copying its ability programs.
    pub fn copiable_definition(&self) -> Arc<PrintedCharacteristics> {
        Arc::clone(self.copiable_face())
    }

    pub fn copiable_face(&self) -> &Arc<PrintedCharacteristics> {
        &self.definition
    }

    pub fn shares_definition_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.definition, &other.definition)
            && self.copy_linked_sets() == other.copy_linked_sets()
    }
}

impl PrintedCharacteristics {
    pub fn is_legendary(&self) -> bool {
        self.supertypes
            .iter()
            .any(|kind| kind.eq_ignore_ascii_case("legendary"))
    }
    /// An Aura's enchant restriction (CR 303.4a, 702.5c): what its spell
    /// targets and what its attached object must keep matching (CR 704.5m).
    pub fn enchant(&self) -> Option<&TargetSpec> {
        if !self.has_subtype("Aura") {
            return None;
        }
        self.spell_effects
            .in_modes(&[])
            .find_map(|effect| match effect {
                Effect::Attach {
                    attachment: ObjectSelector::This,
                    what,
                    ..
                } => what.declared_target(),
                _ => None,
            })
    }
}

impl std::ops::Deref for Object {
    type Target = PrintedCharacteristics;

    fn deref(&self) -> &Self::Target {
        &self.definition
    }
}

/// Preserve the existing Rust scenario-test seam without making ordinary
/// match clones copy definitions. Mutating printed characteristics detaches
/// only that physical card from the shared pack definition.
impl std::ops::DerefMut for Object {
    fn deref_mut(&mut self) -> &mut Self::Target {
        Arc::make_mut(&mut self.definition)
    }
}

impl std::fmt::Display for Object {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{{name: {}}}", self.name)
    }
}

/// CR 508.1b. A permanent defender is bound to its battlefield appearance.
#[derive(
    Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash, serde::Serialize, crate::walk::Walk,
)]
pub enum AttackTarget {
    Player(PlayerId),
    Permanent(#[serde(serialize_with = "exact")] ObjectId),
}

impl crate::walk::Walk for ObjectId {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
    }
}

impl crate::walk::Walk for CardId {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
    }
}

#[cfg(test)]
mod retained_link_tests {
    use super::*;
    use crate::ability::AbilitySet;
    use crate::card::ActivatedAbilityDefinition;
    use crate::effect::CopyException;

    fn face(activated: usize) -> Face {
        let definition = PrintedCharacteristics {
            activated_abilities: vec![ActivatedAbilityDefinition::default(); activated],
            ..PrintedCharacteristics::default()
        };
        (CardDefId::ANONYMOUS, Arc::new(definition))
    }

    fn values(object: &Object) -> CopiableValues {
        CopiableValues {
            definition_id: Some(object.definition_id),
            definition: crate::card::ObjectDefinition::face(
                (*object.copiable_definition()).clone(),
            ),
            faces: None,
            copy_overrides_faces: false,
            copy: object.copy().cloned(),
        }
    }

    fn links(object: &Object) -> Vec<(usize, AbilitySet)> {
        object
            .copy()
            .expect("a copy")
            .retained_links(object.activated_abilities.len())
            .collect()
    }

    #[test]
    fn retained_link_follows_its_exception_across_faces_and_copies() {
        let owner = PlayerId(0);
        let set = AbilitySet::Printed(CardDefId(7));
        let retained = CopyException::GrantActivated(Box::default());
        let (id, definition) = face(1);
        let printed = Object::from_definition(PublicId(1), owner, id, definition, ObjectKind::Card);

        let mut copy = printed.clone();
        copy.become_copy_of_values(values(&printed), None, std::slice::from_ref(&retained));
        copy.link_retained_activation(Some(set));
        assert_eq!(links(&copy), [(1, set)]);

        copy.show_transforming_face(TransformingFaces {
            front: face(3),
            back: face(0),
            back_up: false,
        });
        assert_eq!(copy.activated_abilities.len(), 4);
        assert_eq!(links(&copy), [(3, set)]);

        // A second, unlinked grant on a copy of the copy leaves the first link.
        let mut again = printed.clone();
        again.become_copy_of_values(values(&copy), None, std::slice::from_ref(&retained));
        assert_eq!(links(&again), [(again.activated_abilities.len() - 2, set)]);
    }
}
