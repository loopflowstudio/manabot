//! Ordered zone membership. Library and hand entries carry an appearance and
//! its optional physical card; other zones hold object ids. Borrowed views
//! and serialization project the same numeric ids without another stored list.

use rand::seq::SliceRandom;

use super::game_object::{CardId, Object, ObjectId, ObjectVec, PlayerId};

#[derive(
    managym_state_derive::Authoring,
    managym_state_derive::CatalogBin,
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
#[repr(u8)]
pub enum ZoneType {
    Library = 0,
    Hand = 1,
    Battlefield = 2,
    Graveyard = 3,
    Stack = 4,
    Exile = 5,
    Command = 6,
}

impl ZoneType {
    pub fn is_hand(&self) -> bool {
        *self == ZoneType::Hand
    }

    pub const ALL: [Self; 7] = [
        Self::Library,
        Self::Hand,
        Self::Battlefield,
        Self::Graveyard,
        Self::Stack,
        Self::Exile,
        Self::Command,
    ];

    /// CR 400.2 classifies a zone independently of which cards are revealed.
    pub const fn is_public(self) -> bool {
        !matches!(self, Self::Library | Self::Hand)
    }
}

/// A set of zones, serialized in zone order independently of insertion order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ZoneSet(u8);

impl ZoneSet {
    pub const EMPTY: Self = Self(0);

    pub const fn single(zone: ZoneType) -> Self {
        Self(1 << zone as u8)
    }

    pub const fn of(zones: &[ZoneType]) -> Self {
        let mut set = Self::EMPTY;
        let mut index = 0;
        while index < zones.len() {
            set = set.union(Self::single(zones[index]));
            index += 1;
        }
        set
    }

    pub const fn is_empty(&self) -> bool {
        self.0 == 0
    }

    pub const fn contains(self, zone: ZoneType) -> bool {
        self.0 & Self::single(zone).0 != 0
    }

    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub fn iter(self) -> impl Iterator<Item = ZoneType> {
        ZoneType::ALL
            .into_iter()
            .filter(move |&zone| self.contains(zone))
    }
}

impl serde::Serialize for ZoneSet {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_seq(self.iter())
    }
}

impl<'de> serde::Deserialize<'de> for ZoneSet {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let zones = Vec::<ZoneType>::deserialize(deserializer)?;
        Ok(Self::of(&zones))
    }
}

#[cfg(test)]
mod tests {
    use super::{ObjectVec, PlayerId, ZoneManager, ZoneSet, ZoneType};

    #[test]
    fn zone_set_serializes_unique_members_in_declaration_order() {
        let set = ZoneSet::of(&[ZoneType::Stack, ZoneType::Battlefield, ZoneType::Stack]);
        assert_eq!(
            set,
            ZoneSet::single(ZoneType::Battlefield).union(ZoneSet::single(ZoneType::Stack))
        );
        let serialized = serde_json::to_string(&set).unwrap();
        assert_eq!(serialized, r#"["Battlefield","Stack"]"#);
        assert_eq!(serde_json::from_str::<ZoneSet>(&serialized).unwrap(), set);
        assert_eq!(std::mem::size_of::<ZoneSet>(), 1);
    }

    #[test]
    fn slot_entry_survives_removal_without_recording_unused_slots() {
        use ZoneType::{Battlefield, Stack};

        let mut zones = ZoneManager::default();
        let objects = ObjectVec::default();
        let owner = PlayerId(0);
        let removed = zones.allocate();
        let hole = zones.allocate();
        let entrant = zones.allocate();
        let trailing = zones.allocate();
        assert!(zones.latest().all(|object| !zones.has_entered(object)));
        assert_eq!(
            serde_json::to_value(&zones).unwrap()["card_zones"],
            serde_json::json!([])
        );

        zones.place(&objects, removed, owner, Stack);
        zones.remove_object(removed);
        assert!(zones.has_entered(removed));
        assert_eq!(zones.zone_of(removed), None);
        assert_eq!(zones.generation(removed.slot()), Some(0));
        assert_eq!(
            serde_json::to_value(&zones).unwrap()["card_zones"],
            serde_json::json!([null])
        );

        let entrant = zones.move_object(&objects, entrant, owner, Stack);
        let moved = zones.move_object(&objects, entrant, owner, Battlefield);
        assert_ne!(moved, entrant);
        assert!(zones.has_entered(moved));
        assert!(!zones.has_entered(hole));
        assert!(!zones.has_entered(trailing));
        assert_eq!(
            serde_json::to_value(&zones).unwrap()["card_zones"],
            serde_json::json!([null, null, "Battlefield"])
        );
    }
}

/// An occupant of a card zone. Non-cards are visitors until state-based actions;
/// they keep their position but can never be returned by a card-only scan.
#[derive(Clone, Copy, Debug)]
struct CardZoneEntry {
    object: ObjectId,
    card: Option<CardId>,
}

// Keep the previous entry budget while storing both physical-card identity
// and appearance. `Option<CardId>` uses the nonzero roster index's niche.
const _: () = assert!(std::mem::size_of::<CardZoneEntry>() <= 16);

impl serde::Serialize for CardZoneEntry {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&self.object, serializer)
    }
}

impl CardZoneEntry {
    fn new(objects: &ObjectVec<Object>, object: ObjectId) -> Self {
        Self {
            object,
            card: objects.card_id(object),
        }
    }

    #[inline]
    fn object(&self) -> &ObjectId {
        &self.object
    }
}

/// One zone's backing list: typed entries for library and hand, object ids
/// elsewhere. Every mutation goes through this so both shapes stay in step.
enum ZoneStore<'a> {
    Cards(&'a mut Vec<CardZoneEntry>),
    Objects(&'a mut Vec<ObjectId>),
}

/// Borrowed ordered objects, without allocating a second zone representation.
#[derive(Clone, Copy, Debug)]
pub struct ZoneObjects<'a> {
    entries: &'a [CardZoneEntry],
    objects: &'a [ObjectId],
}

impl<'a> ZoneObjects<'a> {
    #[inline]
    pub fn iter(self) -> impl DoubleEndedIterator<Item = &'a ObjectId> + Clone {
        self.entries
            .iter()
            .map(CardZoneEntry::object)
            .chain(self.objects)
    }

    /// Read stored checked ids in card zones; narrow mixed zones once here.
    #[inline]
    pub fn cards(self, objects: &'a ObjectVec<Object>) -> impl Iterator<Item = CardId> + 'a {
        self.entries.iter().filter_map(|entry| entry.card).chain(
            self.objects
                .iter()
                .filter_map(|object| objects.card_id(*object)),
        )
    }

    #[inline]
    pub fn len(self) -> usize {
        self.entries.len() + self.objects.len()
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn contains(self, object: ObjectId) -> bool {
        self.iter().any(|candidate| *candidate == object)
    }

    #[inline]
    pub fn last(self) -> Option<&'a ObjectId> {
        self.iter().next_back()
    }

    pub fn to_vec(self) -> Vec<ObjectId> {
        self.iter().copied().collect()
    }
}

impl std::ops::Index<usize> for ZoneObjects<'_> {
    type Output = ObjectId;
    #[inline]
    fn index(&self, index: usize) -> &ObjectId {
        if self.entries.is_empty() {
            &self.objects[index]
        } else {
            self.entries[index].object()
        }
    }
}

impl PartialEq for ZoneObjects<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.iter().eq(other.iter())
    }
}

#[derive(Clone, Debug, Default, serde::Serialize, crate::walk::Walk)]
pub struct ZoneManager {
    library: [Vec<CardZoneEntry>; 2],
    hand: [Vec<CardZoneEntry>; 2],
    battlefield: [Vec<ObjectId>; 2],
    graveyard: [Vec<ObjectId>; 2],
    stack: [Vec<ObjectId>; 2],
    exile: [Vec<ObjectId>; 2],
    command: [Vec<ObjectId>; 2],
    /// Each slot's current generation and zone, read together by every
    /// checked lookup. The zone manager is the one owner of which appearance
    /// a slot holds (CR 400.7); the record serializes only the zones, and the
    /// state hash records the generations beside them.
    #[serde(rename = "card_zones", serialize_with = "serialize_card_zones")]
    #[walk(skip)]
    slots: Vec<SlotState>,
    /// The second physical card of each melded battlefield appearance.
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "super::game_object::exact"
    )]
    melded_cards: Vec<(ObjectId, CardId)>,
}

/// The recorded zone list ends at the last slot that ever entered a zone.
fn serialize_card_zones<S: serde::Serializer>(
    slots: &[SlotState],
    serializer: S,
) -> Result<S::Ok, S::Error> {
    let len = slots
        .iter()
        .rposition(|slot| slot.entered)
        .map_or(0, |last| last + 1);
    serializer.collect_seq(slots[..len].iter().map(|slot| slot.zone))
}

/// One slot's current appearance and whether it has ever been in a zone.
#[derive(Clone, Copy, Debug, Default)]
struct SlotState {
    generation: u32,
    zone: Option<ZoneType>,
    entered: bool,
}

const _: () = assert!(std::mem::size_of::<SlotState>() == 8);

impl SlotState {
    fn place(&mut self, zone: ZoneType) {
        self.zone = Some(zone);
        self.entered = true;
    }

    fn advance_generation(&mut self) {
        self.generation = self
            .generation
            .checked_add(1)
            .expect("object generation overflow");
    }
}

impl ZoneManager {
    /// The player whose `zone` holds `object`.
    pub fn holder_in(&self, object: ObjectId, zone: ZoneType) -> Option<PlayerId> {
        [PlayerId(0), PlayerId(1)]
            .into_iter()
            .find(|player| self.zone_objects(zone, *player).contains(object))
    }

    /// Allocate the next slot for a new card, token or copy, in no zone.
    pub fn allocate(&mut self) -> ObjectId {
        let slot = self.slots.len();
        self.slots.push(SlotState::default());
        ObjectId::in_slot(slot, 0)
    }

    /// The appearance each slot holds now, in creation order, whether or
    /// not it is in a zone.
    pub fn latest(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.slots
            .iter()
            .enumerate()
            .map(|(slot, state)| ObjectId::in_slot(slot, state.generation))
    }

    /// Whether this slot has held an object in a zone, regardless of generation.
    pub fn has_entered(&self, object: ObjectId) -> bool {
        self.slots
            .get(object.slot())
            .is_some_and(|slot| slot.entered)
    }

    /// Every slot's current generation, in slot order.
    pub fn generations(&self) -> impl Iterator<Item = u32> + '_ {
        self.slots.iter().map(|slot| slot.generation)
    }

    /// The generation `slot` holds now; `None` for a slot never allocated.
    #[inline]
    pub fn generation(&self, slot: usize) -> Option<u32> {
        self.slots.get(slot).map(|state| state.generation)
    }

    /// Whether `object` is the appearance its slot holds now. An object in
    /// no zone can still be the slot's latest. Use [`ZoneManager::zone_of`]
    /// to check existence.
    #[inline]
    pub fn is_latest(&self, object: ObjectId) -> bool {
        self.slots.get(object.slot()).is_some_and(|slot| {
            slot.generation == object.generation()
                && (slot.zone.is_some()
                    || !self
                        .melded_cards
                        .iter()
                        .any(|(_, card)| card.index() == object.slot()))
        })
    }

    /// Number of slots marked as present, independent of the ordered zone lists.
    pub fn placed_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.zone.is_some()).count()
    }

    /// The zone holding this exact appearance; `None` once it has moved.
    #[inline]
    pub fn zone_of(&self, object: ObjectId) -> Option<ZoneType> {
        self.slots
            .get(object.slot())
            .filter(|slot| slot.generation == object.generation())
            .and_then(|slot| slot.zone)
    }

    /// The object `object` became by its one next zone change, while that
    /// successor is still in a zone (CR 400.7e, j).
    #[inline]
    pub fn successor(&self, object: ObjectId) -> Option<ObjectId> {
        let next = ObjectId::in_slot(object.slot(), object.generation().checked_add(1)?);
        self.zone_of(next).map(|_| next)
    }

    /// The appearance of a physical card its slot holds now, in a zone or not.
    #[inline]
    pub fn object_of(&self, card: CardId) -> ObjectId {
        if let Some(&(permanent, _)) = self.melded_cards.iter().find(|(_, second)| *second == card)
        {
            return permanent;
        }
        let slot = card.index();
        ObjectId::in_slot(slot, self.slots[slot].generation)
    }

    /// Join the second exiled card to the first card's battlefield appearance.
    pub fn join_melded_card(&mut self, permanent: ObjectId, second: CardId) -> ObjectId {
        let exile = self.object_of(second);
        assert_eq!(self.zone_of(permanent), Some(ZoneType::Battlefield));
        assert_eq!(self.zone_of(exile), Some(ZoneType::Exile));
        assert!(self.melded_card(permanent).is_none());
        let slot = self.depart(exile).expect("exiled meld component");
        self.melded_cards.push((permanent, second));
        slot
    }

    pub fn melded_card(&self, permanent: ObjectId) -> Option<CardId> {
        self.melded_cards
            .iter()
            .find(|(object, _)| *object == permanent)
            .map(|(_, card)| *card)
    }

    /// Release the second slot during the departure commit. Its next move
    /// mints a fresh appearance, so the original exile link stays stale.
    pub fn separate_melded_card(&mut self, permanent: ObjectId) -> Option<ObjectId> {
        let index = self
            .melded_cards
            .iter()
            .position(|(object, _)| *object == permanent)?;
        let (_, second) = self.melded_cards.remove(index);
        Some(self.object_of(second))
    }

    fn remove_from_zone(&mut self, object: ObjectId, zone: ZoneType) {
        let Some(holder) = self.holder_in(object, zone) else {
            return;
        };
        match self.store_mut(zone, holder) {
            ZoneStore::Cards(entries) => entries.retain(|entry| *entry.object() != object),
            ZoneStore::Objects(objects) => objects.retain(|candidate| *candidate != object),
        }
    }

    /// Remove an object from all zones entirely (CR 704.5d — tokens cease to
    /// exist). Its row stays in the object store; its id names nothing.
    pub fn remove_object(&mut self, object: ObjectId) {
        if let Some(zone) = self.zone_of(object) {
            self.remove_from_zone(object, zone);
            self.slots[object.slot()].zone = None;
        }
    }

    /// Renew a revealed appearance in place (CR 401.6, 701.20d).
    pub fn renew_library_appearance(&mut self, owner: PlayerId, object: ObjectId) -> ObjectId {
        let entry = self.library[owner.0]
            .iter_mut()
            .rev()
            .find(|entry| entry.object == object)
            .expect("revealed library object");
        let state = &mut self.slots[object.slot()];
        state.advance_generation();
        let renewed = ObjectId::in_slot(object.slot(), state.generation);
        entry.object = renewed;
        renewed
    }

    /// Retire the appearance leaving a zone (CR 400.7). Its slot can back
    /// another object before its physical card next occupies a zone alone.
    fn depart(&mut self, object: ObjectId) -> Option<ObjectId> {
        let zone = self.zone_of(object)?;
        self.remove_from_zone(object, zone);
        let state = &mut self.slots[object.slot()];
        state.zone = None;
        state.advance_generation();
        Some(ObjectId::in_slot(object.slot(), state.generation))
    }

    /// Move `object` from wherever it is to the end of `holder`'s `to_zone`
    /// and return the appearance this makes (CR 400.7): a new generation of
    /// its slot when it leaves a zone, the same id when it enters its first.
    /// The holder is the object's owner (CR 108.3, 111.2), except on the
    /// battlefield, where it is the permanent's controller (CR 110.2): each
    /// player's battlefield lists the permanents they control.
    pub fn move_object(
        &mut self,
        objects: &ObjectVec<Object>,
        object: ObjectId,
        holder: PlayerId,
        to_zone: ZoneType,
    ) -> ObjectId {
        debug_assert!(self.is_latest(object), "a stale object cannot move");
        let slot = object.slot();
        let moved = self.depart(object).unwrap_or_else(|| {
            let state = &mut self.slots[slot];
            if state.generation != 0 {
                state.advance_generation();
            }
            ObjectId::in_slot(slot, state.generation)
        });
        match self.store_mut(to_zone, holder) {
            ZoneStore::Cards(entries) => entries.push(CardZoneEntry::new(objects, moved)),
            ZoneStore::Objects(zone) => zone.push(moved),
        }
        self.slots[slot].place(to_zone);
        moved
    }

    /// Put the same appearance at the end of `holder`'s `zone` without a
    /// zone change: setup, fixtures and possible-world materialization.
    pub fn place(
        &mut self,
        objects: &ObjectVec<Object>,
        object: ObjectId,
        holder: PlayerId,
        zone: ZoneType,
    ) {
        debug_assert!(self.is_latest(object), "a stale object cannot be placed");
        if let Some(old_zone) = self.zone_of(object) {
            self.remove_from_zone(object, old_zone);
        }
        match self.store_mut(zone, holder) {
            ZoneStore::Cards(entries) => entries.push(CardZoneEntry::new(objects, object)),
            ZoneStore::Objects(objects) => objects.push(object),
        }
        self.slots[object.slot()].place(zone);
    }

    #[inline]
    pub fn top(&self, zone: ZoneType, player: PlayerId) -> Option<ObjectId> {
        self.zone_objects(zone, player).last().copied()
    }

    #[inline]
    pub fn contains(&self, object: ObjectId, zone: ZoneType, player: PlayerId) -> bool {
        self.zone_objects(zone, player).contains(object)
    }

    #[inline]
    pub fn size(&self, zone: ZoneType, player: PlayerId) -> usize {
        self.zone_objects(zone, player).len()
    }

    /// Ordered battlefield appearances, including phased-out permanents.
    #[inline]
    pub fn battlefield_objects(&self, player: PlayerId) -> &[ObjectId] {
        &self.battlefield[player.0]
    }

    /// One player's slice of `zone`. The zones players share (battlefield,
    /// stack, exile, command) are also stored per player, so a slice says
    /// nothing about order across players. Stack order (CR 405.2) lives in
    /// `GameState::stack_objects`.
    #[inline]
    pub fn zone_objects(&self, zone: ZoneType, player: PlayerId) -> ZoneObjects<'_> {
        let idx = player.0;
        let mut view = ZoneObjects {
            entries: &[],
            objects: &[],
        };
        match zone {
            ZoneType::Library => view.entries = &self.library[idx],
            ZoneType::Hand => view.entries = &self.hand[idx],
            ZoneType::Battlefield => view.objects = &self.battlefield[idx],
            ZoneType::Graveyard => view.objects = &self.graveyard[idx],
            ZoneType::Stack => view.objects = &self.stack[idx],
            ZoneType::Exile => view.objects = &self.exile[idx],
            ZoneType::Command => view.objects = &self.command[idx],
        }
        view
    }

    fn store_mut(&mut self, zone: ZoneType, player: PlayerId) -> ZoneStore<'_> {
        let idx = player.0;
        match zone {
            ZoneType::Library => ZoneStore::Cards(&mut self.library[idx]),
            ZoneType::Hand => ZoneStore::Cards(&mut self.hand[idx]),
            ZoneType::Battlefield => ZoneStore::Objects(&mut self.battlefield[idx]),
            ZoneType::Graveyard => ZoneStore::Objects(&mut self.graveyard[idx]),
            ZoneType::Stack => ZoneStore::Objects(&mut self.stack[idx]),
            ZoneType::Exile => ZoneStore::Objects(&mut self.exile[idx]),
            ZoneType::Command => ZoneStore::Objects(&mut self.command[idx]),
        }
    }

    /// Reorder an existing occupant; `index` is its position after removal,
    /// clamped to the end. This preserves its kind and zone membership.
    pub fn reposition(&mut self, zone: ZoneType, player: PlayerId, object: ObjectId, index: usize) {
        let Some(old) = self
            .zone_objects(zone, player)
            .iter()
            .position(|id| *id == object)
        else {
            return;
        };
        fn reinsert<T>(occupants: &mut Vec<T>, old: usize, index: usize) {
            let occupant = occupants.remove(old);
            occupants.insert(index.min(occupants.len()), occupant);
        }
        match self.store_mut(zone, player) {
            ZoneStore::Cards(entries) => reinsert(entries, old, index),
            ZoneStore::Objects(objects) => reinsert(objects, old, index),
        }
    }

    pub fn swap(&mut self, zone: ZoneType, player: PlayerId, a: usize, b: usize) {
        match self.store_mut(zone, player) {
            ZoneStore::Cards(entries) => entries.swap(a, b),
            ZoneStore::Objects(objects) => objects.swap(a, b),
        }
    }

    pub fn shuffle<R: rand::Rng + ?Sized>(
        &mut self,
        zone: ZoneType,
        player: PlayerId,
        rng: &mut R,
    ) {
        match self.store_mut(zone, player) {
            ZoneStore::Cards(entries) => entries.shuffle(rng),
            ZoneStore::Objects(objects) => objects.shuffle(rng),
        }
    }

    /// Shuffle `player`'s library except `excluded`, which keep their ranks
    /// and stay in the library throughout: "shuffle and put that card on
    /// top" shuffles only the other cards (CR 701.24b). The remainder draws
    /// from `rng` exactly as a library of only those cards would.
    pub fn shuffle_library_excluding<R: rand::Rng + ?Sized>(
        &mut self,
        player: PlayerId,
        excluded: &[ObjectId],
        rng: &mut R,
    ) {
        let library = &mut self.library[player.0];
        if excluded.is_empty() {
            library.shuffle(rng);
            return;
        }
        let ranks: Vec<usize> = (0..library.len())
            .filter(|&rank| !excluded.contains(&library[rank].object))
            .collect();
        let mut rest: Vec<CardZoneEntry> = ranks.iter().map(|&rank| library[rank]).collect();
        rest.shuffle(rng);
        for (rank, entry) in ranks.into_iter().zip(rest) {
            library[rank] = entry;
        }
    }

    /// Shuffle an unordered hidden zone from a canonical starting order.
    ///
    /// Belief-state sampling must depend on the viewer-visible card multiset
    /// and seed, never on the authority's current private ordering.
    pub fn shuffle_canonical<R: rand::Rng + ?Sized>(
        &mut self,
        zone: ZoneType,
        player: PlayerId,
        rng: &mut R,
    ) {
        match self.store_mut(zone, player) {
            ZoneStore::Cards(entries) => entries.sort_unstable_by_key(|entry| *entry.object()),
            ZoneStore::Objects(objects) => objects.sort_unstable(),
        }
        self.shuffle(zone, player, rng);
    }

    /// Put each hidden card `new` where `player`'s face-down exiled card
    /// `old` lies, all at once: a card may leave one slot and fill another.
    /// An `old` that fills no slot is left zoneless until the caller
    /// reassigns it to the hand or library with [`ZoneManager::reassign_hidden`].
    pub fn exchange_face_down_exile(
        &mut self,
        player: PlayerId,
        exchange: &[(ObjectId, ObjectId)],
    ) {
        let positions: Vec<usize> = exchange
            .iter()
            .map(|(old, _)| {
                self.exile[player.0]
                    .iter()
                    .position(|object| object == old)
                    .expect("a face-down slot is in its owner's exile")
            })
            .collect();
        for (old, _) in exchange {
            self.slots[old.slot()].zone = None;
        }
        for ((_, new), position) in exchange.iter().zip(positions) {
            self.exile[player.0][position] = *new;
            self.slots[new.slot()].place(ZoneType::Exile);
        }
    }

    /// Reassign `player`'s hand and library to exactly `new_hand` and
    /// `new_library`, updating every object's slot zone. Used by exact
    /// possible-world materialization: the caller chooses which physical
    /// cards land in which hidden zone, so the resulting branch is a valid
    /// authoritative state rather than a uniform sample. The union of
    /// `new_hand` and `new_library` must be exactly the prior hand ∪ library.
    pub fn reassign_hidden(
        &mut self,
        objects: &ObjectVec<Object>,
        player: PlayerId,
        new_hand: Vec<ObjectId>,
        new_library: Vec<ObjectId>,
    ) {
        let idx = player.0;
        for &object in &new_hand {
            self.slots[object.slot()].place(ZoneType::Hand);
        }
        for &object in &new_library {
            self.slots[object.slot()].place(ZoneType::Library);
        }
        self.hand[idx] = new_hand
            .into_iter()
            .map(|object| CardZoneEntry::new(objects, object))
            .collect();
        self.library[idx] = new_library
            .into_iter()
            .map(|object| CardZoneEntry::new(objects, object))
            .collect();
    }
}

impl crate::walk::Walk for ZoneSet {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        v.node(self);
    }
}

impl crate::walk::Walk for CardZoneEntry {
    fn walk(&self, v: &mut dyn crate::walk::Visitor) {
        self.object.walk(v);
    }
}
