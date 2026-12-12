//! CR 613 evaluation over a single explicit battlefield context. Effects inspect
//! instructions, not final values, when determining dependencies. A context is
//! private derived data; it never calls `Game::characteristics`.

use crate::state::cost_modification::{CostChange, CostModification, CostTarget, ManaAmount};
use crate::state::permission::PlayKeyword;
use crate::{
    cards::content_pack::default_content_pack,
    flow::{
        combat::AttackTarget,
        game::Game,
        history_reads::{HistoryReads, PlayerHistoryFact},
        mana::BoardArithmeticProfile,
        proposed_event::{EntryFace, ZoneEntry},
        statics::{Asker, CharacteristicDetails, Characteristics},
        value::{evaluate_value, ValueEnv},
    },
    state::{
        ability::{
            Ability, AbilityOrigin, Actor, Aggregate, BoundController, Condition, Effect,
            EffectValue, EffectiveTrigger, Except, GrantKey, ManaTypeSource, ObjectProperty,
            ObjectSelector, PlayerQuantity, PlayerSelector, PropertyValue, ValueNeeds, Whose,
        },
        card::{
            AbilityGrant, ActivatedAbilityDefinition, ActivationZone, AttachedGrant, CardType,
            CardTypes, EffectiveActivation, InheritedAbilitySource, Keyword, Keywords,
            StaticAbility, StaticScope,
        },
        effect::Modification,
        game_object::{
            BattlefieldFacts, CardId, CopiableValues, Object, ObjectId, ObjectKind, PermanentId,
            PermanentLki, PlayerId, PublicId, Timestamp,
        },
        mana::{Color, Colors, Mana, ManaCost, SpendingContext, SpendingObject},
        permanent::{CounterKind, Counters, Permanent, ValueChoice},
        predicate::{CardPredicate, GraveyardArrival, PredicateSource, SourceRelation},
        subtype::{is_creature_type, subtype_category, subtype_corresponds_to, CreatureTypes},
        zone::ZoneType,
    },
};
use std::{
    borrow::Cow,
    cell::{Cell, LazyCell, RefCell},
    collections::BTreeMap,
    ops::Range,
    sync::Arc,
};

impl Game {
    /// Form and layer-1 copy records determine the copiable face. Later
    /// layers and the object's battlefield status are absent from the snapshot.
    #[inline]
    pub(crate) fn copiable_object(&self, object: ObjectId) -> Cow<'_, Object> {
        self.copiable_object_with_timestamp(object).0
    }

    #[inline]
    pub(crate) fn copiable_object_with_timestamp(
        &self,
        object: ObjectId,
    ) -> (Cow<'_, Object>, Option<Timestamp>) {
        let printed = &self.state[object];
        match self.state.effects.copy_on(object) {
            Some((values, timestamp)) => {
                let mut copy = printed.clone();
                let faces =
                    crate::cards::content_pack::default_content_pack().transforming_faces(printed);
                copy.become_copy_of_values(values.clone(), faces, &[]);
                (Cow::Owned(copy), Some(timestamp))
            }
            None => (Cow::Borrowed(printed), None),
        }
    }

    pub(super) fn copiable_printed(
        &self,
        object: ObjectId,
    ) -> &crate::state::card::PrintedCharacteristics {
        self.state
            .effects
            .copy_on(object)
            .map_or(&self.state[object], |(values, _)| {
                &values.definition.printed
            })
    }

    pub(super) fn copiable_values(&self, object: ObjectId) -> CopiableValues {
        crate::cards::content_pack::default_content_pack()
            .copiable_values(&self.copiable_object(object))
    }
}

const BASIC_LANDS: [(&str, &str); 5] = [
    ("Plains", "W"),
    ("Island", "U"),
    ("Swamp", "B"),
    ("Mountain", "R"),
    ("Forest", "G"),
];

/// Evaluation order, including the four distinct power/toughness sublayers.
/// Copiable values are resolved before these layers, when the seed is built.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Layer {
    Name,
    Control,
    Type,
    Color,
    Ability,
    CharacteristicPower, // 7a
    BasePower,           // 7b
    ModifyPower,         // 7c
    SwitchPower,         // 7d
}

impl Layer {
    const ALL: [Self; 9] = [
        Self::Name,
        Self::Control,
        Self::Type,
        Self::Color,
        Self::Ability,
        Self::CharacteristicPower,
        Self::BasePower,
        Self::ModifyPower,
        Self::SwitchPower,
    ];

    #[inline]
    const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }

    /// Bitmask of all layers strictly after `self` in evaluation order.
    #[inline]
    const fn after_mask(self) -> u16 {
        !0u16 << (self as u8 + 1)
    }
}

/// Compact provenance key for static abilities, counters, and effect records.
/// Seed statics (len 2) and resolved records (len 3) stay inline with no heap
/// allocation; granted statics spill to a `Vec`.
#[derive(Clone, Debug)]
enum NodeKey {
    Inline { len: u8, data: [usize; 3] },
    Heap(Vec<usize>),
}

impl NodeKey {
    #[inline]
    fn from_2(a: usize, b: usize) -> Self {
        Self::Inline {
            len: 2,
            data: [a, b, 0],
        }
    }

    #[inline]
    fn from_3(a: usize, b: usize, c: usize) -> Self {
        Self::Inline {
            len: 3,
            data: [a, b, c],
        }
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        match self {
            Self::Inline { len, data } => &data[..usize::from(*len)],
            Self::Heap(vec) => vec.as_slice(),
        }
    }

    fn extended(&self, a: usize, b: usize) -> Self {
        let slice = self.as_slice();
        let mut vec = Vec::with_capacity(slice.len() + 2);
        vec.extend_from_slice(slice);
        vec.push(a);
        vec.push(b);
        Self::Heap(vec)
    }
}

impl PartialEq for NodeKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}

impl Eq for NodeKey {}

impl PartialOrd for NodeKey {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NodeKey {
    #[inline]
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.as_slice().cmp(other.as_slice())
    }
}

/// CR 613.7a: renewing an object's timestamp moves its static effects
/// together without changing the order in which it acquired the abilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct EffectTimestamp {
    effective: Timestamp,
    acquired: Timestamp,
}

impl EffectTimestamp {
    fn new(object: Timestamp, acquired: Timestamp) -> Self {
        Self {
            effective: object.max(acquired),
            acquired,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
struct StaticEntry {
    origin: AbilityOrigin,
    key: NodeKey,
    ability: StaticAbility,
}
// Derived fields written by `finish_object`: tracked per object so
// Layer 5-7-only mutations skip recomputing creature types, activation
// purposes and static lists.
const DIRTY_TYPES: u8 = 1 << 0;
const DIRTY_ACTIVATIONS: u8 = 1 << 1;
const DIRTY_STATICS: u8 = 1 << 2;
const DIRTY_ALL: u8 = DIRTY_TYPES | DIRTY_ACTIVATIONS | DIRTY_STATICS;

/// Sentinel `LayerObject::view_index` meaning the permanent still shares
/// `seeds[slot].view` without cloning or materializing an owned `Characteristics`.
const SEED_VIEW: u32 = u32::MAX;

#[derive(Clone, Debug, PartialEq)]
struct LayerObject {
    /// `SEED_VIEW` borrows `seeds[slot].view`; otherwise indexes `owned_views`.
    view_index: u32,
    controller: PlayerId,
    /// `None` borrows `seeds[slot].statics`; `Some(v)` holds owned post-mutation
    /// statics (after ability loss, hexproof removal, or `GrantStatic`).
    statics_override: Option<Vec<StaticEntry>>,
    dirty: u8,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct GraveyardReads {
    /// Delve removes a card from a graveyard and adds one to exile.
    pub any: bool,
    fields: u16,
    mana_value: bool,
    arrival: bool,
}

impl GraveyardReads {
    pub(super) fn changed(any: bool) -> Self {
        Self {
            any,
            ..Self::default()
        }
    }

    pub(super) fn merge(&mut self, other: Self) {
        self.any |= other.any;
        self.fields |= other.fields;
        self.mana_value |= other.mana_value;
        self.arrival |= other.arrival;
    }

    /// A power read of a graveyard or exile card can also read the rules of
    /// its characteristic-defining ability, such as a count of card types.
    fn with_card_power_reads(mut self, game: &Game) -> Self {
        if self.fields & POWER != 0 {
            for zone in [ZoneType::Graveyard, ZoneType::Exile] {
                for owner in [PlayerId(0), PlayerId(1)] {
                    for &object in game.state.zones.zone_objects(zone, owner).iter() {
                        if let Some((power, toughness)) = game.state[object].pt_cda() {
                            let mut reads = ReadSet::default();
                            for value in power.into_iter().chain(toughness) {
                                reads.value(value);
                            }
                            self.merge(reads.state.graveyard);
                        }
                    }
                }
            }
        }
        self
    }

    pub(super) fn payment_keys<'a>(
        self,
        game: &'a Game,
        candidates: &'a [ObjectId],
    ) -> impl Iterator<Item = (ObjectId, GraveyardCardKey<'a>)> + 'a {
        let reads = self.with_card_power_reads(game);
        game.object_references(candidates)
            .map(move |(object, referenced)| (object, reads.card_key(game, object, referenced)))
    }

    fn card_key(self, game: &Game, object: ObjectId, referenced: bool) -> GraveyardCardKey<'_> {
        let card = &game.state[object];
        let reads = |field| self.fields & field != 0;
        // A form can change on exile, and a CDA's power can change after
        // subsequent payments. Keep those cards as individual choices.
        if referenced || card.form.is_some() || reads(POWER) && card.pt_cda().is_some() {
            return GraveyardCardKey::Object(object);
        }
        GraveyardCardKey::Characteristics {
            name: reads(NAME).then_some(card.name.as_str()),
            types: reads(CARD_TYPES).then_some(&card.types.types),
            subtypes: reads(SUBTYPES).then(|| (&card.subtypes[..], card.has_all_creature_types())),
            supertypes: reads(SUPERTYPES).then_some(&card.supertypes),
            colors: reads(COLORS).then(|| card.color_bits()),
            keywords: reads(KEYWORDS).then_some(card.keywords),
            abilities: reads(ABILITIES).then(|| card.has_abilities()),
            pt: reads(POWER).then(|| game.object_pt(object)),
            kind: reads(OBJECT_KIND).then_some(card.kind()),
            mana_value: self.mana_value.then(|| game.object_mana_value(object)),
            arrival: game.graveyard_arrival(object, self.arrival),
        }
    }
}

/// What payment can distinguish about a card moved from graveyard to exile.
/// Candidates share an owner's graveyard. Off-battlefield counters can only
/// distinguish individually referenced objects, which have their own keys.
#[derive(PartialEq, Eq, Hash)]
pub(super) enum GraveyardCardKey<'a> {
    Object(ObjectId),
    Characteristics {
        name: Option<&'a str>,
        types: Option<&'a crate::state::card::CardTypeSet>,
        subtypes: Option<(&'a [String], bool)>,
        supertypes: Option<&'a [String]>,
        colors: Option<u8>,
        keywords: Option<Keywords>,
        abilities: Option<bool>,
        pt: Option<(i32, i32)>,
        kind: Option<ObjectKind>,
        mana_value: Option<u8>,
        arrival: Option<GraveyardArrival>,
    },
}

/// Non-characteristic state slices a layer board depends on. Changes to a
/// slice evict `LayerBoard` only when the board reads it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct StateReads {
    pub mana: bool,
    pub hand: bool,
    pub tapped: bool,
    pub life: bool,
    pub speed: bool,
    pub counters: bool,
    /// The current phase and step, which move without any other write.
    pub step: bool,
    /// History facts the board watches, or facts that changed.
    pub history: HistoryReads,
    pub graveyard: GraveyardReads,
}

impl StateReads {
    pub(super) fn merge(&mut self, other: Self) {
        self.mana |= other.mana;
        self.hand |= other.hand;
        self.tapped |= other.tapped;
        self.life |= other.life;
        self.speed |= other.speed;
        self.step |= other.step;
        self.counters |= other.counters;
        self.history.include(other.history);
        self.graveyard.merge(other.graveyard);
    }

    pub(super) fn any(self) -> bool {
        self.mana
            || self.hand
            || self.tapped
            || self.life
            || self.speed
            || self.counters
            || self.step
            || !self.history.is_empty()
            || self.graveyard.any
    }

    pub(super) fn overlaps(self, other: Self) -> bool {
        (self.mana && other.mana)
            || (self.hand && other.hand)
            || (self.tapped && other.tapped)
            || (self.life && other.life)
            || (self.speed && other.speed)
            || (self.step && other.step)
            || (self.counters && other.counters)
            || self.history.reads(other.history)
            || (self.graveyard.any && other.graveyard.any)
    }
}

/// A layer node's source object and cached battlefield slot (`None` for a
/// command-zone emblem), immutable for one evaluation pass.
#[derive(Clone, Copy)]
struct NodeSource {
    object: ObjectId,
    permanent: Option<PermanentId>,
}

impl NodeSource {
    #[inline]
    fn permanent(object: ObjectId, id: PermanentId) -> Self {
        Self {
            object,
            permanent: Some(id),
        }
    }

    #[inline]
    fn command(object: ObjectId) -> Self {
        Self {
            object,
            permanent: None,
        }
    }
}

/// Borrowed result of one CR 613 pass handed to [`Game::compute_board`] before
/// the thread-local scratch buffers are cleared.
pub(super) struct EvaluatedBoard<'a> {
    objects: &'a mut [Option<LayerObject>],
    owned_views: &'a mut [Option<Characteristics>],
    seeds: &'a [Option<Arc<SourceSeed>>],
    pool_history_reads: HistoryReads,
    /// Whether a live static ability that can reach an entering permanent
    /// removes abilities (a basic land type overwrite, CR 305.7, or an
    /// ability loss), even when nothing on the battlefield matches yet. Entry
    /// builds its prospective view only on such a board (CR 614.12).
    pub removes_abilities: bool,
    /// Colors a functioning `StaticScope::AllObjects` color addition gives
    /// every card outside the battlefield and every spell (Painter's
    /// Servant, CR 613.1e). Battlefield permanents get theirs through the
    /// layer pass itself; a Layer 6 ability loss does not undo this
    /// (CR 613.6).
    pub global_added_colors: u8,
    pub has_layer_effects: bool,
    pub has_layers_before_power: bool,
    pub command_static_sources: [Vec<ObjectId>; 2],
    /// Reads of every node except those in `keyword_reads`.
    pub reads: StateReads,
    /// Reads of nodes that only add or remove payment-inert keywords.
    pub keyword_reads: StateReads,
}

pub(super) struct EvaluatedSlot<'a> {
    pub controller: PlayerId,
    pub view: Arc<Characteristics>,
    pub seed: &'a SourceSeed,
    pub shares_seed_details: bool,
}

impl<'a> EvaluatedBoard<'a> {
    #[inline]
    pub fn len(&self) -> usize {
        self.objects.len()
    }

    #[inline]
    pub fn take_slot(&mut self, slot: usize) -> Option<EvaluatedSlot<'a>> {
        let object = self.objects[slot].take()?;
        let seed = self.seeds[slot].as_deref().unwrap();
        let (view, shares_seed_details) = if object.view_index == SEED_VIEW {
            (Arc::clone(&seed.view), true)
        } else {
            let mut owned = self.owned_views[object.view_index as usize].take().unwrap();
            let shares = Arc::ptr_eq(&seed.view.details, &owned.details);
            if !shares
                && (owned.triggered_abilities != seed.view.triggered_abilities
                    || owned.activated_abilities != seed.view.activated_abilities)
            {
                owned.source_history_reads =
                    HistoryReads::source_abilities(&owned, self.pool_history_reads);
            }
            (Arc::new(owned), shares)
        };
        Some(EvaluatedSlot {
            controller: object.controller,
            view,
            seed,
            shares_seed_details,
        })
    }
}

impl Game {
    /// Look up the printed source of an effective replacement or prevention
    /// ability. Only coverage needs to retain the layer node's attribution.
    pub(super) fn coverage_static_source(
        &self,
        object: ObjectId,
        index: usize,
    ) -> Option<(ObjectId, usize)> {
        let Some(permanent) = self.state.permanent_of(object) else {
            return Some((object, index));
        };
        evaluate_board(self, None, |board| {
            let row = board.objects.get(permanent.0)?.as_ref()?;
            let seed = board.seeds.get(permanent.0)?.as_deref()?;
            let entry = row
                .statics_override
                .as_deref()
                .unwrap_or(&seed.statics)
                .get(index)?;
            match *entry.key.as_slice() {
                [usize::MAX, slot, ..] => match entry.origin {
                    AbilityOrigin::Object(source) => Some((source, slot)),
                    _ => None,
                },
                [_, usize::MAX, ..] => None,
                [source, slot, ..] => Some((self.permanent_object(PermanentId(source))?, slot)),
                _ => None,
            }
        })
    }
}

/// The proposed appearance and its permanent row. Neither belongs to a zone
/// or to the game's permanent slots until the simultaneous batch commits.
pub(super) struct EnteringPermanent {
    record: Object,
    permanent: Permanent,
    id: PermanentId,
    mana_value: u8,
    entry_modifications: Option<Arc<super::proposed_event::EntryModifications>>,
    prepared: bool,
    from: Option<ZoneType>,
    meld_partner: Option<CardId>,
}

impl EnteringPermanent {
    pub(super) fn new(
        game: &Game,
        object: ObjectId,
        from: Option<ZoneType>,
        terms: &ZoneEntry,
    ) -> Option<Self> {
        let record = terms.prospective_object(game, object, from)?;
        let mana_value = match terms.face {
            EntryFace::Melded { partner, .. } => {
                game.meld_mana_value(game.state.card_of(object)?, partner)
            }
            _ => record.mana_value_with_x(0),
        };
        let controller = terms.controller.unwrap_or(record.owner);
        let permanent = terms.clone().permanent(
            PublicId(game.state.id_gen.watermark()),
            object,
            &record,
            controller,
            game.state.turn.turn_number,
            true,
        );
        Some(Self {
            permanent,
            record,
            mana_value,
            id: PermanentId(game.state.permanents.len()),
            entry_modifications: terms.entry_modifications.clone(),
            prepared: terms.prepared,
            from,
            meld_partner: match terms.face {
                EntryFace::Melded { partner, .. } => Some(partner),
                _ => None,
            },
        })
    }

    pub(super) fn matches(
        &self,
        game: &Game,
        predicate: &CardPredicate,
        source: ObjectId,
        view: &Characteristics,
    ) -> bool {
        game.with_predicate_source(Asker::Source(source), predicate, |asker| {
            self.predicate_view(view).matches(predicate, asker.as_ref())
        })
    }

    /// A power/toughness effect cannot change a simple entrant's card types.
    pub(super) fn unmodified_types(&self, game: &Game, moment: EntryMoment) -> Option<CardTypes> {
        if !self.record.statics.is_empty()
            || self.entry_modifications.is_some()
            || !self.permanent.counters.is_empty()
            || game.layer_board().has_layers_before_power
        {
            return None;
        }
        let types = self.record.types;
        debug_assert_eq!(types, game.entering_characteristics(self, moment).types);
        Some(types)
    }

    /// With no layer effects on the battlefield or this entrant, its layer
    /// seed already is the final view.
    pub(super) fn unmodified_view(&self) -> Option<Arc<Characteristics>> {
        (self.record.statics.is_empty()
            && self.permanent.counters.is_empty()
            && self.entry_modifications.is_none())
        .then(|| {
            build_seed(
                self.id,
                &self.permanent,
                &self.record,
                EffectTimestamp::new(
                    self.permanent.timestamp,
                    Timestamp::entered_at(self.permanent.id),
                ),
            )
            .view
        })
    }

    fn predicate_view<'a>(&'a self, view: &'a Characteristics) -> CharacteristicView<'a> {
        permanent_predicate_view(
            &self.permanent,
            &self.record,
            view,
            DerivedStatus::Entering { entry: self, view },
        )
    }
}

/// Replacement effects inspect the entrant against the existing battlefield
/// (CR 614.12). Defender selection needs its creature type on arrival (CR 508.4).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum EntryMoment {
    Replacement,
    Arrival,
}

/// Ordinary characteristics evaluate directly on the game. Only an entry
/// question adds a projected row to the layer pass.
pub(super) trait LayerInput: Copy {
    fn game(&self) -> &Game;
    fn projection(&self) -> Option<(&EnteringPermanent, EntryMoment)>;

    fn entering(&self) -> Option<&EnteringPermanent> {
        self.projection().map(|(p, _)| p)
    }

    fn arrival(&self) -> Option<&EnteringPermanent> {
        self.projection()
            .and_then(|(p, moment)| (moment == EntryMoment::Arrival).then_some(p))
    }

    fn entry(&self, id: PermanentId) -> Option<&EnteringPermanent> {
        self.entering().filter(|entry| entry.id == id)
    }

    fn permanent(&self, id: PermanentId) -> &Permanent {
        self.entry(id)
            .map_or_else(|| self.game().live_permanent(id), |e| &e.permanent)
    }

    fn record(&self, id: PermanentId) -> &Object {
        self.entry(id).map_or_else(
            || &self.game().state[self.game().live_permanent(id).object],
            |e| &e.record,
        )
    }
    /// On arrival, a moved card has left its prior zone. Replacement
    /// conditions still count it there. A newly created token has no prior zone.
    fn zone_size(&self, zone: ZoneType, player: PlayerId) -> usize {
        let size = self.game().state.zones.size(zone, player);
        let Some(entry) = self
            .arrival()
            .filter(|e| e.from == Some(zone) && e.record.owner == player)
        else {
            return size;
        };
        size - 1 - usize::from(entry.meld_partner.is_some())
    }

    fn departed_zone(&self, zone: ZoneType, card: CardId) -> bool {
        self.arrival().is_some_and(|e| {
            e.from == Some(zone)
                && (Some(card) == e.meld_partner
                    || self.game().state.object_of(card) == e.permanent.object)
        })
    }

    fn mana_value(&self, id: PermanentId) -> i32 {
        self.entry(id).map_or_else(
            || self.game().permanent_mana_value(id),
            |e| i32::from(e.mana_value),
        )
    }

    fn phased_in(&self, id: PermanentId) -> bool {
        self.entry(id).is_some() || !self.game().is_phased_out(id)
    }

    fn attached(&self, id: PermanentId) -> Option<PermanentId> {
        self.permanent(id)
            .attached_object()
            .and_then(|object| self.game().lookup_current_permanent(object).ok())
    }
}

impl LayerInput for &Game {
    fn game(&self) -> &Game {
        self
    }
    fn projection(&self) -> Option<(&EnteringPermanent, EntryMoment)> {
        None
    }
}

#[derive(Clone, Copy)]
pub(super) struct EntryLayers<'a> {
    pub game: &'a Game,
    pub permanent: &'a EnteringPermanent,
    pub moment: EntryMoment,
}

impl LayerInput for EntryLayers<'_> {
    fn game(&self) -> &Game {
        self.game
    }
    fn projection(&self) -> Option<(&EnteringPermanent, EntryMoment)> {
        Some((self.permanent, self.moment))
    }
}

/// Active evaluator state during CR 613 pass. Borrowing `live` and `seeds`
/// keeps unmodified permanents atomic-free during evaluation and dependency
/// probes; modified permanents materialize inline in `owned_views` with no
/// `Arc::make_mut` refcount checks.
struct Eval<'b, 's, I> {
    input: I,
    // Layer effects may apply to the proposed permanent before it is counted.
    targets: &'b [PermanentId],
    seeds: &'s [Option<Arc<SourceSeed>>],
    objects: Vec<Option<LayerObject>>,
    owned_views: Vec<Option<Characteristics>>,
    live: &'b [PermanentId],
    has_attachments: bool,
    reads: StateReads,
    /// Colors the layer 5 pass has added board-wide so far; layer 6 and 7
    /// statics reading off-battlefield cards see them (CR 613.1e).
    global_added_colors: u8,
}

/// Predicate inputs shared by all candidates in a layer scan.
struct LayerPredicate<'a> {
    predicate: &'a CardPredicate,
    source: Option<PredicateSource<'a>>,
    reads_abilities: bool,
    reads_modified: bool,
    reads_equipped: bool,
}

/// Definition-derived static node owned inline by a [`SourceSeed`].
#[derive(Clone)]
struct SeedNode {
    source: NodeSource,
    key: NodeKey,
    plan: SourcePlan,
}

/// Either a dynamically granted static ability (layer 6) or a fixed
/// single-target counter/effect record.
enum DynamicNodeKind {
    Granted {
        plan: Box<SourcePlan>,
        /// Populated on first application for multi-layer static effects (CR 613.6).
        targets: Option<Vec<PermanentId>>,
    },
    Resolved {
        layer: Layer,
        operation: Operation<i32>,
    },
}

struct DynamicNode {
    origin: AbilityOrigin,
    source: NodeSource,
    key: NodeKey,
    timestamp: EffectTimestamp,
    kind: DynamicNodeKind,
}

/// An effect keeps one identity across layers. Seed statics borrow their
/// immutable provenance and [`SourcePlan`] from `seeds` without atomic cloning.
enum EvalNode {
    Seed {
        slot: u32,
        node_index: u32,
        /// Populated on first application for multi-layer static effects (CR 613.6).
        targets: Option<Vec<PermanentId>>,
    },
    Dynamic(DynamicNode),
}

/// Definition-derived instructions, shared across revisions and search forks.
#[derive(Clone)]
struct SourcePlan {
    cda: bool,
    layers: u16,
    scope: StaticScope,
    creature_subtypes: Option<Box<CreatureSubtypeMatch>>,
    condition: Option<Condition>,
    parts: Vec<(Layer, Operation)>,
    reads: ReadSet,
}

#[derive(Clone)]
struct CreatureSubtypeMatch {
    short: Box<[u64]>,
    long: Box<[String]>,
    includes_creature_type: bool,
}

impl CreatureSubtypeMatch {
    fn prepare(scope: &mut StaticScope) -> Option<Box<Self>> {
        let StaticScope::Matching { predicate, .. } = scope else {
            return None;
        };
        if predicate.subtypes_any.len() < 2 {
            return None;
        }
        // Compare every other restriction before specializing the predicate.
        let names = std::mem::take(&mut predicate.subtypes_any);
        let exact = **predicate == CardPredicate::creature();
        predicate.subtypes_any = names;
        exact.then(|| Box::new(Self::new(&predicate.subtypes_any)))
    }

    fn new(names: &[String]) -> Self {
        let capacity = (2 * names.len()).next_power_of_two();
        let mut short = vec![Self::EMPTY; capacity];
        let mut long = Vec::new();
        for name in names {
            if let Some(key) = Self::short_key(name) {
                let slot = Self::slot(&short, key);
                short[slot] = key;
            } else {
                long.push(name.clone());
            }
        }
        long.sort_unstable();
        Self {
            short: short.into(),
            long: long.into(),
            includes_creature_type: names.iter().any(|name| is_creature_type(name)),
        }
    }

    // Invalid UTF-8 distinct from the 0xff padding of even the empty name.
    const EMPTY: u64 = 0xfefe_fefe_fefe_fefe;

    fn slot(table: &[u64], key: u64) -> usize {
        let mask = table.len() - 1;
        let hash = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut index = (hash >> 32) as usize & mask;
        while table[index] != Self::EMPTY && table[index] != key {
            index = (index + 1) & mask;
        }
        index
    }

    fn short_key(name: &str) -> Option<u64> {
        // Fixed-width loads keep short names in registers. 0xff cannot occur
        // in UTF-8, so padding preserves length as well as every input byte.
        fn pack<const N: usize>(name: &[u8]) -> u64 {
            let mut word = [0xff; 8];
            word[..N].copy_from_slice(name);
            u64::from_le_bytes(word)
        }
        let bytes = name.as_bytes();
        Some(match bytes.len() {
            0 => u64::MAX,
            1 => pack::<1>(bytes),
            2 => pack::<2>(bytes),
            3 => pack::<3>(bytes),
            4 => pack::<4>(bytes),
            5 => pack::<5>(bytes),
            6 => pack::<6>(bytes),
            7 => pack::<7>(bytes),
            8 => pack::<8>(bytes),
            _ => return None,
        })
    }

    fn contains(&self, name: &str) -> bool {
        match Self::short_key(name) {
            Some(key) => self.short[Self::slot(&self.short, key)] == key,
            None => self.long.binary_search_by(|s| s.as_str().cmp(name)).is_ok(),
        }
    }
}

/// One live incarnation's copiable object, bound static plans, and precomputed
/// board summaries. Holding the card keeps definition identity valid even when
/// a fixture/copy detaches it.
#[derive(Clone)]
pub(super) struct SourceSeed {
    source: Object,
    incarnation: PublicId,
    timestamp: EffectTimestamp,
    chosen: Option<Arc<crate::state::permanent::ValueChoice>>,
    controller: PlayerId,
    view: Arc<Characteristics>,
    statics: Vec<StaticEntry>,
    nodes: Vec<SeedNode>,
    nodes_layers: u16,
    nodes_reads: StateReads,
    /// Reads of nodes that only add or remove payment-inert keywords.
    nodes_keyword_reads: StateReads,
    pub(super) is_aura: bool,
    pub(super) has_dynamic_activations: bool,
    pub(super) arithmetic: BoardArithmeticProfile,
}

/// Conservative reads used for both dependency pruning and cache invalidation.
/// Walk each predicate/condition once, including nested alternatives.
#[derive(Clone, Copy, Default)]
pub(super) struct ReadSet {
    fields: u16,
    pub(super) state: StateReads,
}

impl ReadSet {
    /// Whether a keyword or ability another static grants can change the result.
    pub(super) fn reads_keywords(&self) -> bool {
        self.fields & (KEYWORDS | ABILITIES) != 0
    }

    pub(super) fn predicate(&mut self, p: &CardPredicate) {
        self.selector_predicate(p, false);
    }

    fn selector_predicate(&mut self, p: &CardPredicate, changes_on_delve: bool) {
        let mut fields = match p.source_relation {
            Some(
                SourceRelation::Namesake
                | SourceRelation::ChosenName
                | SourceRelation::ExiledWithSourceName,
            ) => NAME,
            Some(SourceRelation::ChosenSubtype | SourceRelation::SharesNoLandTypeWithYourLands) => {
                SUBTYPES
            }
            Some(SourceRelation::ChosenCardType) => CARD_TYPES,
            Some(SourceRelation::ChosenColor) => COLORS,
            Some(SourceRelation::SharesCardTypeWithExiledWithSource) => CARD_TYPES,
            // Mana value is not a layered field; `reads_mana_value` covers it.
            Some(
                SourceRelation::ChosenParity
                | SourceRelation::ManaValueEqualsChosenNumber
                | SourceRelation::ManaValueAtMostSourcePower
                | SourceRelation::ManaValueEqualsSourcePower,
            )
            | None => 0,
            // Candidate power is read below; the source's is not layered here.
            Some(SourceRelation::PowerGreaterThanSource | SourceRelation::PowerLessThanSource) => {
                POWER
            }
            Some(SourceRelation::NamesakeOfLegendaryYouControl) => NAME | SUPERTYPES,
        };
        if p.named.is_some() {
            fields |= NAME;
        }
        if p.card_type.is_some() || !p.card_types_any.is_empty() {
            fields |= CARD_TYPES;
        }
        if p.subtype.is_some() || !p.subtypes_any.is_empty() {
            fields |= SUBTYPES;
        }
        if p.supertype.is_some() {
            fields |= SUPERTYPES;
        }
        // "Equipped" reads the Equipment subtype of each attachment.
        if p.equipped || p.modified {
            fields |= SUBTYPES;
        }
        // "Modified" counts only Auras its controller controls (CR 700.9).
        if p.modified {
            fields |= CONTROL;
        }
        if !p.colors_any.is_empty() || p.min_colors.is_some() {
            fields |= COLORS;
        }
        if p.no_abilities {
            fields |= ABILITIES | KEYWORDS;
        }
        if p.keyword.is_some() {
            fields |= KEYWORDS;
        }
        if p.min_power.is_some()
            || p.max_power.is_some()
            || p.min_toughness.is_some()
            || p.max_toughness.is_some()
            || p.toughness_greater_than_power
            || p.max_power_plus_toughness.is_some()
        {
            fields |= POWER;
        }
        self.fields |= fields;
        self.state.tapped |= p.tapped;
        self.state.counters |=
            !p.counters.is_unconstrained() || p.with_counter.is_some() || p.modified;
        for (read, fact) in [
            (p.entered_this_turn, HistoryReads::ENTRY),
            (p.dealt_damage_this_turn, HistoryReads::DAMAGE_TAKEN),
            (p.has_dealt_damage_this_turn, HistoryReads::DAMAGE_DEALT),
            (
                p.counter_put_by_you_this_turn.is_some(),
                HistoryReads::COUNTERS_PUT,
            ),
            (p.crewed_source_this_turn, HistoryReads::CREWED),
        ] {
            if read {
                self.state.history.include(fact);
            }
        }
        self.state.graveyard.any |= matches!(
            p.source_relation,
            Some(
                SourceRelation::ExiledWithSourceName
                    | SourceRelation::SharesCardTypeWithExiledWithSource
            )
        );
        if changes_on_delve {
            self.state.graveyard.any |= p.has_mana_symbol.is_some() || p.has_x_in_mana_cost;
            self.state.graveyard.fields |= fields;
            if p.token {
                self.state.graveyard.fields |= OBJECT_KIND;
            }
            self.state.graveyard.arrival |= p.reads_graveyard_arrival();
            self.state.graveyard.mana_value |= p.reads_mana_value();
        }
        for child in p.any_of.iter().chain(&p.none_of) {
            self.selector_predicate(child, changes_on_delve);
        }
    }

    pub(super) fn inherited_abilities(&mut self, predicate: &CardPredicate) {
        self.state.graveyard.any = true;
        self.selector_predicate(predicate, true);
    }

    fn zone(&mut self, zone: ZoneType) -> bool {
        self.state.hand |= zone == ZoneType::Hand;
        let changes_on_delve = matches!(zone, ZoneType::Graveyard | ZoneType::Exile);
        self.state.graveyard.any |= changes_on_delve;
        changes_on_delve
    }

    /// Returns whether the result can contain a card moved by Delve.
    fn selector(&mut self, of: &ObjectSelector) -> bool {
        match of {
            ObjectSelector::Matching {
                of,
                predicate,
                in_zone,
            } => {
                let changes_on_delve =
                    self.selector(of) | in_zone.is_some_and(|zone| self.zone(zone));
                self.selector_predicate(predicate, changes_on_delve);
                changes_on_delve
            }
            ObjectSelector::Zone(zone) | ObjectSelector::ZoneOf { zone, .. } => self.zone(*zone),
            ObjectSelector::ExiledWithSource => {
                self.zone(ZoneType::Exile);
                false
            }
            ObjectSelector::AttachedTo(of) => {
                self.selector(of);
                false
            }
            ObjectSelector::LibraryTop(amount)
            | ObjectSelector::LibraryTopOf { count: amount, .. } => {
                self.value(amount);
                false
            }
            ObjectSelector::Each {
                clause,
                controller,
                except,
                exact_mana_value,
                max_mana_value,
                max_toughness,
            } => {
                let mut changes_on_delve = false;
                for branch in clause.branches_in(ZoneType::Battlefield) {
                    if controller.is_some() || !branch.whose.controlled_by.is_any() {
                        self.fields |= CONTROL;
                    }
                    self.predicate(&branch.predicate);
                }
                if controller.is_none() {
                    for zone in [ZoneType::Graveyard, ZoneType::Exile] {
                        for branch in clause.branches_in(zone) {
                            changes_on_delve |= self.zone(zone);
                            self.selector_predicate(&branch.predicate, true);
                        }
                    }
                }
                if let Some(Except::Matching { whose, predicate }) = except {
                    if !whose.controlled_by.is_any() {
                        self.fields |= CONTROL;
                    }
                    self.predicate(predicate);
                }
                if max_toughness.is_some() {
                    self.fields |= POWER;
                }
                for bound in [exact_mana_value, max_mana_value, max_toughness]
                    .into_iter()
                    .flatten()
                {
                    self.value(bound);
                }
                changes_on_delve
            }
            _ => false,
        }
    }

    pub(super) fn cost_modification(&mut self, modifier: &CostModification) {
        if let Some(condition) = &modifier.condition {
            self.condition(condition);
        }
        if let Some(CostTarget::Matching {
            whose,
            predicate,
            per,
            ..
        }) = &modifier.target
        {
            if !whose.controlled_by.is_any() {
                self.fields |= CONTROL;
            }
            self.predicate(predicate);
            if let Some(property) = per {
                self.property(*property, false);
            }
        }
        match &modifier.change {
            CostChange::Increase(ManaAmount::Generic(amount))
            | CostChange::Reduce {
                amount: ManaAmount::Generic(amount),
                ..
            } => self.value(amount),
            _ => {}
        }
    }

    pub(super) fn value(&mut self, value: &EffectValue) {
        match value {
            EffectValue::Arithmetic { left, right, .. } => {
                self.value(left);
                self.value(right);
            }
            EffectValue::Property { of, property, .. } => {
                let changes_on_delve = self.selector(of);
                self.property(*property, changes_on_delve);
            }
            EffectValue::Objects { of, in_zone } => {
                self.selector(of);
                if let Some(zone) = in_zone {
                    self.zone(*zone);
                }
            }
            EffectValue::SharedCardTypesWithExiledWithSource => {
                self.zone(ZoneType::Exile);
            }
            EffectValue::GraveyardsAtLeast { .. } => {
                self.zone(ZoneType::Graveyard);
            }
            EffectValue::DistinctPermanentNames(predicate)
            | EffectValue::MostPermanentsSharingName(predicate) => {
                self.distinct_names(predicate);
            }
            EffectValue::PermanentsEnteredThisTurn { predicate, .. } => {
                self.state.history.include(HistoryReads::ENTERED_PERMANENTS);
                self.predicate(predicate);
            }
            EffectValue::AttackedThisTurn(predicate) => {
                self.state.history.include(HistoryReads::ATTACKS);
                self.predicate(predicate);
            }
            EffectValue::Devotion { .. } => {
                self.zone(ZoneType::Battlefield);
            }
            EffectValue::Player { quantity, .. } => match quantity {
                PlayerQuantity::CardsInHand => self.state.hand = true,
                PlayerQuantity::LifeTotal => self.state.life = true,
                PlayerQuantity::CardsInGraveyard => self.state.graveyard.any = true,
                PlayerQuantity::Speed => self.state.speed = true,
                // Immutable, rolled over with the turn, or never read by a layer.
                PlayerQuantity::StartingLife
                | PlayerQuantity::TurnsTaken
                | PlayerQuantity::ExtraTurnsBegun
                | PlayerQuantity::CardsInLibrary => {}
            },
            EffectValue::TurnHistory { count, turn, .. } => self
                .state
                .history
                .include(PlayerHistoryFact::count_reads(*count, *turn)),
            _ => {}
        }
    }

    fn property(&mut self, property: ObjectProperty, changes_on_delve: bool) {
        let fields = match property {
            ObjectProperty::Power | ObjectProperty::Toughness => POWER,
            ObjectProperty::Colors => COLORS,
            ObjectProperty::BasicLandTypes | ObjectProperty::Subtypes(_) => SUBTYPES,
            ObjectProperty::CardTypes => CARD_TYPES,
            ObjectProperty::Keywords(_) => KEYWORDS | ABILITIES,
            ObjectProperty::Counters(_)
            | ObjectProperty::TotalCounters
            | ObjectProperty::CounterKinds
            | ObjectProperty::ManaValue
            | ObjectProperty::ManaSpent
            | ObjectProperty::AnnouncedX
            | ObjectProperty::ManaSymbols(_)
            | ObjectProperty::ColorsSpent => 0,
        };
        self.state.counters |= matches!(
            property,
            ObjectProperty::Counters(_)
                | ObjectProperty::TotalCounters
                | ObjectProperty::CounterKinds
        );
        self.fields |= fields;
        if changes_on_delve {
            self.state.graveyard.fields |= fields | OBJECT_KIND;
            self.state.graveyard.mana_value |= property == ObjectProperty::ManaValue;
        }
    }

    fn distinct_names(&mut self, predicate: &CardPredicate) {
        self.predicate(predicate);
        self.fields |= NAME | CONTROL;
    }

    /// Facts a history-reading condition watches; one the scan cannot name
    /// watches every fact.
    fn condition_history(&mut self, condition: &Condition) {
        let facts = HistoryReads::program(condition);
        self.state.history.include(if facts.is_empty() {
            HistoryReads::ALL
        } else {
            facts
        });
    }

    pub(super) fn condition(&mut self, condition: &Condition) {
        match condition {
            Condition::Compare { left, right, .. } => {
                self.value(left);
                self.value(right);
            }
            Condition::ControlsDistinctNamesAtLeast { predicate, .. } => {
                self.distinct_names(predicate);
            }
            Condition::SourceMatches(predicate) => self.predicate(predicate),
            Condition::AttachedTo {
                attachment,
                host,
                predicate,
            } => {
                self.selector(attachment);
                self.predicate(predicate);
                if !host.controlled_by.is_any() {
                    self.fields |= CONTROL;
                }
            }
            Condition::AllOf(conditions) | Condition::AnyOf(conditions) => {
                for condition in conditions {
                    self.condition(condition);
                }
            }
            Condition::Not(condition) => self.condition(condition),
            Condition::SourceTapped => self.state.tapped = true,
            Condition::SourceOnBattlefield | Condition::RememberedAttackersAtYou(_) => {}
            Condition::AttackingYou(predicate) => self.predicate(predicate),
            Condition::PermanentEnteredThisTurn(predicate)
            | Condition::AttackedThisTurn(predicate)
            | Condition::AttackedThisCombat(predicate)
            | Condition::CastThisTurn {
                spell: predicate, ..
            }
            | Condition::CastAnotherThisTurn(predicate) => {
                self.condition_history(condition);
                self.predicate(predicate);
            }
            Condition::FirstOfTurn(crate::state::ability::TurnOccurrence::Upkeep) => {
                self.state.step = true
            }
            Condition::FirstSpellOfGame => self.condition_history(condition),
            Condition::BentAllFourThisTurn
            | Condition::PermanentLeftThisTurn { .. }
            | Condition::WarpedThisTurn { .. }
            | Condition::DealtCombatDamageBy { .. }
            | Condition::PerformedThisTurn { .. }
            | Condition::FirstOfTurn(_)
            | Condition::SourceDealtCombatDamage
            | Condition::SourceDealtDamage
            | Condition::SourceDamagedCreatureThisTurn => self.condition_history(condition),
            Condition::PutCounterOnSourceThisTurn { .. } => {
                self.state.counters = true;
                self.condition_history(condition);
            }
            Condition::UnspentManaAtLeast { .. } => self.state.mana = true,
            Condition::HasMaxSpeed => self.state.speed = true,
            Condition::AnyGraveyardAtLeast { .. } => self.state.graveyard.any = true,
            Condition::ObjectsShareColor { of } | Condition::ObjectsShareCardType { of } => {
                let field = if matches!(condition, Condition::ObjectsShareColor { .. }) {
                    COLORS
                } else {
                    CARD_TYPES
                };
                if self.selector(of) {
                    self.state.graveyard.fields |= field;
                }
                self.fields |= field;
            }
            Condition::DuringCombat
            | Condition::BeforeCombatDamage
            | Condition::DuringMainPhase
            | Condition::DuringEndStep => {
                self.state.step = true
            }
            // Global and resolution-context conditions: no layer
            // board reads them, so none is a `StateReads` flag.
            Condition::DayNight { .. }
            | Condition::OwnsMeldPair { .. }
            | Condition::YourTurn { .. }
            | Condition::Always { .. }
            | Condition::HasEnduringStory { .. }
            | Condition::Kicked { .. }
            | Condition::PaidToward { .. }
            | Condition::CastWithKeyword { .. }
            | Condition::CastFrom { .. }
            | Condition::TargetMatches { .. }
            | Condition::AllTargetsLegal { .. }
            | Condition::MovedMatching { .. }
            | Condition::SourceAttackingAlone { .. }
            | Condition::SourceAttacking { .. }
            | Condition::SourceUnprepared { .. }
            | Condition::SourceHarnessed { .. }
            | Condition::SourceSaddled { .. }
            | Condition::SourceClassLevel { .. }
            | Condition::SourceClassLevelAtLeast { .. }
            // Fixed on entry; adds no dynamic dependency.
            | Condition::SourceChosenAnchorWord { .. }
            | Condition::TriggeringHadCounters { .. }
            | Condition::TriggeringMatches { .. }
            | Condition::CardsThisWayMatch { .. }
            | Condition::TriggeringSpellMatches { .. }
            | Condition::TriggeringSpellManaFrom { .. }
            | Condition::TargetCardExiled { .. }
            | Condition::Moved { .. }
            | Condition::WonFlip { .. }
            | Condition::CountersPut { .. } => {}
        }
    }

    pub(super) fn scope(&mut self, scope: &StaticScope, condition: Option<&Condition>) {
        if let Some(condition) = condition {
            self.condition(condition);
        }
        match scope {
            StaticScope::Matching { predicate, .. } | StaticScope::AttachedToThis(predicate) => {
                self.predicate(predicate)
            }
            StaticScope::AttackingYou(p)
            | StaticScope::AttackingOpponent(p)
            | StaticScope::SpellsYouControl(p) => self.predicate(p),
            StaticScope::This
            | StaticScope::Attached
            | StaticScope::AllObjects
            | StaticScope::AttackingEnchantedPlayer => {}
        }
    }

    pub(super) fn modification(&mut self, modification: &Modification<EffectValue>) {
        match modification {
            Modification::Control => self.fields |= CONTROL,
            Modification::SetBasePt { power, toughness } => {
                for value in power.iter().chain(toughness.iter()) {
                    self.value(value);
                }
            }
            Modification::ModifyPt { power, toughness } => {
                self.value(power);
                self.value(toughness);
            }
            Modification::GrantActivated(ability) => self
                .state
                .merge(mana_ability_reads(ability).unwrap_or_default()),
            Modification::GrantStatic(ability) => self
                .state
                .merge(BoardArithmeticProfile::payment_reads(ability).unwrap_or_default()),
            _ => {}
        }
    }
}

/// Reads by a mana ability are evaluated at its actual payment step, outside
/// the layer plans that build its source's characteristics.
pub(super) fn mana_ability_reads(ability: &ActivatedAbilityDefinition) -> Option<StateReads> {
    mana_ability_read_set(ability).map(|reads| reads.state)
}

pub(super) fn mana_ability_read_set(ability: &ActivatedAbilityDefinition) -> Option<ReadSet> {
    fn effect_reads(reads: &mut ReadSet, effect: &Effect) {
        match effect {
            Effect::If {
                condition,
                then,
                otherwise,
            } => {
                reads.condition(condition);
                for effect in then.iter().chain(otherwise) {
                    effect_reads(reads, effect);
                }
            }
            Effect::AddMana { amount, .. }
            | Effect::AddOneColorManaValue { amount, .. }
            | Effect::AddManaCombination { amount, .. }
            | Effect::GainLife { amount, .. }
            | Effect::DrainLife { amount }
            | Effect::LoseLife { amount, .. }
            | Effect::PutCounters { amount, .. } => {
                reads.value(amount);
            }
            Effect::DealDamage {
                amount, what, by, ..
            } => {
                reads.value(amount);
                reads.selector(what);
                if let Some(source) = by {
                    reads.selector(source);
                }
            }
            Effect::May { effects } => {
                for effect in effects {
                    effect_reads(reads, effect);
                }
            }
            Effect::ChooseOne { options } => {
                for effect in options.iter().flatten() {
                    effect_reads(reads, effect);
                }
            }
            Effect::AddManaPerColor { predicate }
            | Effect::AddManaOfType {
                of: ManaTypeSource::ColorsAmong(predicate),
            } => {
                reads.fields |= COLORS;
                reads.predicate(predicate);
            }
            Effect::AddManaOfType {
                of: ManaTypeSource::ColorsOfExiledWithSource,
            } => {
                // The link rides the graveyard-and-exile revision.
                reads.zone(ZoneType::Exile);
            }
            Effect::AddManaOfType {
                of: ManaTypeSource::CouldProduce(predicate),
            } => {
                // The other permanents' own mana abilities report the state
                // their outputs branch on or count.
                reads.fields |= ABILITIES | SUBTYPES | CARD_TYPES;
                reads.predicate(predicate);
            }
            _ => {}
        }
    }
    if !ability.pays_inline() {
        return None;
    }
    let mut reads = ReadSet::default();
    if let Some(condition) = &ability.restrictions.condition {
        reads.condition(condition);
    }
    if let Some(tap) = ability.tap_cost() {
        reads.predicate(&tap.predicate);
    }
    if let Some(sacrifice) = ability.sacrifice() {
        reads.predicate(&sacrifice.predicate);
    }
    for modifier in &ability.cost_modifications {
        reads.cost_modification(modifier);
    }
    for effect in &ability.effects {
        effect_reads(&mut reads, effect);
    }
    Some(reads)
}

impl SourcePlan {
    fn new() -> Self {
        Self {
            cda: false,
            layers: 0,
            scope: StaticScope::This,
            creature_subtypes: None,
            condition: None,
            parts: Vec::new(),
            reads: ReadSet::default(),
        }
    }

    /// Whether every part only adds or removes payment-inert keywords, so its
    /// reads matter to payment only through a keyword predicate.
    fn writes_only_inert_keywords(&self) -> bool {
        !self.cda
            && !self.parts.is_empty()
            && self.parts.iter().all(|(_, operation)| {
                matches!(
                    operation,
                    Operation::Modify(
                        Modification::AddKeywords(keywords) | Modification::LoseKeywords(keywords)
                    ) if crate::flow::mana::keywords_payment_inert(*keywords)
                )
            })
    }

    /// Whether this plan's `layer` part removes abilities from permanents a
    /// new entrant could join: an ability loss or a basic land type
    /// overwrite (CR 305.7) over a predicate scope.
    fn removes_abilities_from_entering(&self, layer: Layer) -> bool {
        !matches!(
            self.scope,
            StaticScope::This
                | StaticScope::Attached
                | StaticScope::SpellsYouControl(_)
                | StaticScope::AllObjects
        ) && self.parts.iter().any(|(part_layer, operation)| {
            *part_layer == layer
                && matches!(
                    operation,
                    Operation::LandType { strips: true, .. }
                        | Operation::Modify(
                            Modification::LoseAllAbilities | Modification::LoseNonManaAbilities
                        )
                )
        })
    }

    fn summarize(mut self) -> Self {
        let mut reads = ReadSet::default();
        reads.scope(&self.scope, self.condition.as_ref());
        let mut layers = 0u16;
        for (part_layer, operation) in &self.parts {
            layers |= part_layer.bit();
            match operation {
                Operation::Modify(modification) => reads.modification(modification),
                Operation::AttachedActivated { ability, .. } => reads
                    .state
                    .merge(mana_ability_reads(ability).unwrap_or_default()),
                Operation::InheritedActivated { predicate, .. } => {
                    reads.inherited_abilities(predicate)
                }
                _ => {}
            }
        }
        reads.state.hand |= !self.independent_of_hand();
        self.creature_subtypes = CreatureSubtypeMatch::prepare(&mut self.scope);
        self.layers = layers;
        self.reads = reads;
        self
    }

    /// Type counts and fixed bonuses can survive a hand change. An unclassified
    /// expression can read a hand indirectly, e.g. through a graveyard Maro.
    fn independent_of_hand(&self) -> bool {
        let [(_, Operation::Modify(modification))] = self.parts.as_slice() else {
            return false;
        };
        match modification {
            Modification::ModifyPt {
                power: EffectValue::Fixed(_),
                toughness: EffectValue::Fixed(_),
            } => {}
            Modification::SetBasePt {
                power: Some(power),
                toughness: None,
            } if counts_by_card_type(power) => {}
            _ => return false,
        }
        let scope = match &self.scope {
            StaticScope::This | StaticScope::Attached => true,
            StaticScope::Matching { predicate, .. } => predicate.sole_subtype().is_some(),
            _ => false,
        };
        scope
            && match &self.condition {
                None => true,
                Some(Condition::Compare { left, right, .. }) => {
                    matches!(right.as_ref(), EffectValue::Fixed(_))
                        && matches!(left.as_ref(), EffectValue::Objects { of, in_zone: None }
                            if of.as_each_zone_card(ZoneType::Graveyard)
                                .is_some_and(|(_, predicate)| predicate.sole_subtype().is_some()))
                }
                _ => false,
            }
    }
}

fn counts_by_card_type(value: &EffectValue) -> bool {
    let EffectValue::Objects { of, in_zone: None } = value else {
        return false;
    };
    let Some(predicate) = of
        .as_each_zone_card(ZoneType::Graveyard)
        .map(|(_, predicate)| predicate)
        .or_else(|| of.as_each_you_control())
    else {
        return false;
    };
    // Compare the whole predicate so a new field cannot silently qualify.
    predicate.none_of.iter().all(|p| {
        p.card_type
            .is_some_and(|ty| *p == CardPredicate::card_type(ty))
    }) && *predicate
        == CardPredicate {
            card_type: predicate.card_type,
            none_of: predicate.none_of.clone(),
            ..Default::default()
        }
}

#[inline]
fn seed_node(seeds: &[Option<Arc<SourceSeed>>], slot: u32, node_index: u32) -> &SeedNode {
    &seeds[slot as usize].as_ref().unwrap().nodes[node_index as usize]
}

impl DynamicNode {
    /// Counters and resolved records already bind one affected object; their
    /// existence and membership no longer depend on a generating static ability.
    fn resolved(
        origin: AbilityOrigin,
        source: ObjectId,
        target: PermanentId,
        key: NodeKey,
        timestamp: Timestamp,
        layer: Layer,
        operation: Operation<i32>,
    ) -> Self {
        Self {
            origin,
            source: NodeSource::permanent(source, target),
            key,
            timestamp: EffectTimestamp::new(timestamp, timestamp),
            kind: DynamicNodeKind::Resolved { layer, operation },
        }
    }

    #[inline]
    fn layers(&self) -> u16 {
        match &self.kind {
            DynamicNodeKind::Granted { plan, .. } => plan.layers,
            DynamicNodeKind::Resolved { layer, .. } => layer.bit(),
        }
    }

    #[inline]
    fn reads(&self) -> ReadSet {
        match &self.kind {
            DynamicNodeKind::Granted { plan, .. } => plan.reads,
            DynamicNodeKind::Resolved { .. } => ReadSet::default(),
        }
    }

    #[inline]
    fn is_bound(&self) -> bool {
        match &self.kind {
            DynamicNodeKind::Granted { targets, .. } => targets.is_some(),
            DynamicNodeKind::Resolved { .. } => true,
        }
    }
}

impl EvalNode {
    #[inline]
    fn plan<'a>(&'a self, seeds: &'a [Option<Arc<SourceSeed>>]) -> Option<&'a SourcePlan> {
        match self {
            Self::Seed {
                slot, node_index, ..
            } => Some(&seed_node(seeds, *slot, *node_index).plan),
            Self::Dynamic(DynamicNode {
                kind: DynamicNodeKind::Granted { plan, .. },
                ..
            }) => Some(plan),
            Self::Dynamic(DynamicNode {
                kind: DynamicNodeKind::Resolved { .. },
                ..
            }) => None,
        }
    }

    #[inline]
    fn source(&self, seeds: &[Option<Arc<SourceSeed>>]) -> NodeSource {
        match self {
            Self::Seed {
                slot, node_index, ..
            } => seed_node(seeds, *slot, *node_index).source,
            Self::Dynamic(d) => d.source,
        }
    }

    #[inline]
    fn source_permanent(&self) -> Option<PermanentId> {
        match self {
            Self::Seed { slot, .. } => Some(PermanentId(*slot as usize)),
            Self::Dynamic(d) => d.source.permanent,
        }
    }

    #[inline]
    fn cda(&self, seeds: &[Option<Arc<SourceSeed>>]) -> bool {
        self.plan(seeds).is_some_and(|plan| plan.cda)
    }

    #[inline]
    fn layers(&self, seeds: &[Option<Arc<SourceSeed>>]) -> u16 {
        match self {
            Self::Dynamic(DynamicNode {
                kind: DynamicNodeKind::Resolved { layer, .. },
                ..
            }) => layer.bit(),
            _ => self.plan(seeds).unwrap().layers,
        }
    }

    #[inline]
    fn has_layer(&self, seeds: &[Option<Arc<SourceSeed>>], layer: Layer) -> bool {
        self.layers(seeds) & layer.bit() != 0
    }

    #[inline]
    fn reads(&self, seeds: &[Option<Arc<SourceSeed>>]) -> ReadSet {
        self.plan(seeds)
            .map_or_else(ReadSet::default, |plan| plan.reads)
    }

    #[inline]
    fn is_bound(&self) -> bool {
        match self {
            Self::Seed { targets, .. } => targets.is_some(),
            Self::Dynamic(d) => d.is_bound(),
        }
    }

    #[inline]
    fn timestamp_key<'a>(
        &'a self,
        seeds: &'a [Option<Arc<SourceSeed>>],
    ) -> (bool, EffectTimestamp, &'a [usize]) {
        match self {
            Self::Seed {
                slot, node_index, ..
            } => {
                let seed = seeds[*slot as usize].as_ref().unwrap();
                let node = &seed.nodes[*node_index as usize];
                (!node.plan.cda, seed.timestamp, node.key.as_slice())
            }
            Self::Dynamic(d) => (!self.cda(seeds), d.timestamp, d.key.as_slice()),
        }
    }

    fn is_unconditional_attached_or_self(&self, seeds: &[Option<Arc<SourceSeed>>]) -> bool {
        self.plan(seeds).is_some_and(|plan| {
            plan.condition.is_none()
                && matches!(plan.scope, StaticScope::This | StaticScope::Attached)
        })
    }

    fn bind_targets(
        &mut self,
        seeds: &[Option<Arc<SourceSeed>>],
        after_mask: u16,
        slice: &[Instruction],
    ) {
        if slice.is_empty() {
            return;
        }
        let (plan_layers, targets) = match self {
            Self::Seed {
                slot,
                node_index,
                targets,
            } => (seed_node(seeds, *slot, *node_index).plan.layers, targets),
            Self::Dynamic(DynamicNode {
                kind: DynamicNodeKind::Granted { plan, targets },
                ..
            }) => (plan.layers, targets),
            Self::Dynamic(DynamicNode {
                kind: DynamicNodeKind::Resolved { .. },
                ..
            }) => return,
        };
        if targets.is_none() && plan_layers & after_mask != 0 {
            // Instructions already resolved the affected set. Retain it only for
            // effects that continue into a later layer (CR 613.6).
            let mut bound: Vec<_> = slice.iter().map(|i| i.target).collect();
            bound.dedup();
            *targets = Some(bound);
        }
    }

    fn layer_writes_and_grant_static(
        &self,
        seeds: &[Option<Arc<SourceSeed>>],
        layer: Layer,
    ) -> (u16, bool) {
        let Some(plan) = self.plan(seeds) else {
            let Self::Dynamic(DynamicNode {
                kind: DynamicNodeKind::Resolved { operation, .. },
                ..
            }) = self
            else {
                unreachable!();
            };
            return (operation.writes(), operation.grants_same_layer_static());
        };
        let mut writes = 0;
        let mut grants_static = false;
        for (part_layer, op) in &plan.parts {
            if *part_layer == layer {
                writes |= op.writes();
                grants_static |= op.grants_same_layer_static();
            }
        }
        (writes, grants_static)
    }
}

fn is_land_type(subtype: &str) -> bool {
    subtype_category(subtype) == Some(crate::state::subtype::SubtypeCategory::Land)
}

#[derive(Clone, Debug, PartialEq)]
enum Operation<N = EffectValue> {
    Control(PlayerId),
    Modify(Modification<N>),
    /// A land becomes `subtype` (CR 305.7). `strips` is whether it loses the
    /// rest of its abilities: not for a land that sets its own type as it
    /// enters, whose entry replacements must still apply.
    LandType {
        subtype: String,
        strips: bool,
    },
    Inherit,
    CatalogTrigger(Box<crate::state::ability::Ability>),
    AttachedActivated {
        ability: Box<ActivatedAbilityDefinition>,
        index: usize,
    },
    /// The activated abilities of matching cards in the inherited zone.
    InheritedActivated {
        source: InheritedAbilitySource,
        predicate: CardPredicate,
    },
}
// Intermediate fields that instructions can read or change. State-only reads
// (zones, counters, mana, printed mana value) cannot change during
// a layer pass. ABILITIES is the set of abilities an object has (written by
// grants and removals); ABILITY_LOSS is only the removal of a generating static.
const CONTROL: u16 = 256;
const NAME: u16 = 1;
const CARD_TYPES: u16 = 2;
const SUBTYPES: u16 = 4;
const SUPERTYPES: u16 = 8;
const COLORS: u16 = 16;
const KEYWORDS: u16 = 32;
const POWER: u16 = 64;
const ABILITIES: u16 = 128;
/// Can delete a generating static from `statics_override`; read by an unbound
/// instruction's `!is_bound()` existence check. Granting never writes it.
const ABILITY_LOSS: u16 = 1024;
const OBJECT_KIND: u16 = 512;

impl<N> Operation<N> {
    /// A granted static with a layer-6 part must be rediscovered in that pass.
    fn grants_same_layer_static(&self) -> bool {
        matches!(self, Self::Modify(Modification::GrantStatic(a)) if static_acts_in_layer_ability(a))
    }

    fn writes(&self) -> u16 {
        match self {
            Self::Control(_) => CONTROL,
            Self::LandType { strips: true, .. } => SUBTYPES | ABILITIES | ABILITY_LOSS | KEYWORDS,
            Self::LandType { .. } => SUBTYPES | ABILITIES | KEYWORDS,
            Self::Inherit
            | Self::CatalogTrigger(_)
            | Self::AttachedActivated { .. }
            | Self::InheritedActivated { .. } => ABILITIES,
            Self::Modify(m) => match m {
                Modification::Control => CONTROL,
                Modification::SetName(_) => NAME,
                Modification::SetCreatureTypes(_)
                | Modification::AddSubtypes(_)
                | Modification::AddChosenCreatureType
                | Modification::LoseLandTypes
                | Modification::AllCreatureTypes => SUBTYPES,
                Modification::AddTypes(_)
                | Modification::RemoveTypes(_)
                | Modification::BecomeCreature => CARD_TYPES | SUBTYPES,
                Modification::SetTypes { .. } => CARD_TYPES | SUBTYPES,
                Modification::Nonlegendary | Modification::Legendary => SUPERTYPES,
                Modification::SetColors(_)
                | Modification::AddColors(_)
                | Modification::SetChosenColor
                | Modification::AddChosenColor => COLORS,
                Modification::LoseKeywords(keywords) if keywords.has(Keyword::Hexproof) => {
                    ABILITIES | ABILITY_LOSS | KEYWORDS
                }
                Modification::AddKeywords(_) | Modification::LoseKeywords(_) => KEYWORDS,
                Modification::LoseAllAbilities | Modification::LoseNonManaAbilities => {
                    ABILITIES | ABILITY_LOSS | KEYWORDS
                }
                Modification::GrantStatic(_) => ABILITIES,
                Modification::SetBasePt { .. }
                | Modification::ModifyPt { .. }
                | Modification::SwitchPt => POWER,
                Modification::Firebending(_)
                | Modification::GrantActivated(_)
                | Modification::GrantTriggered(_)
                | Modification::HasAbilitiesOfSource => ABILITIES,
                Modification::StateBasedActionDoesntApply(_) => 0,
                // Future rules payloads remain conservative until classified.
                _ => u16::MAX,
            },
        }
    }
}

/// Only the state-dependent fields of a resolved instruction; fixed payloads
/// stay borrowed from the generating [`EvalNode`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResolvedValue {
    None,
    Control(PlayerId),
    SetBasePt {
        power: Option<i32>,
        toughness: Option<i32>,
    },
    ModifyPt {
        power: i32,
        toughness: i32,
    },
}

#[derive(Clone, Copy)]
struct NodeContext<'a> {
    origin: AbilityOrigin,
    source: NodeSource,
    key: &'a NodeKey,
    timestamp: Timestamp,
    is_static: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Instruction {
    target: PermanentId,
    /// Index into `SourcePlan::parts` for static nodes; `0` for `DynamicNodeKind::Resolved`.
    part: usize,
    value: ResolvedValue,
}

/// Instructions with the same part index, recipients and resolved value within a
/// controller's immutable layer batch. Applying them still uses each node's origin
/// and timestamp. Keyword grants read the actual keywords from that node.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CreatureInstructions {
    ControlledKeywordGrant,
    AttackingController { power: i32, toughness: i32 },
}

impl CreatureInstructions {
    fn for_plan(plan: &SourcePlan) -> Option<Self> {
        let [(_, Operation::Modify(modification))] = plan.parts.as_slice() else {
            return None;
        };
        match (&plan.scope, modification) {
            (scope, Modification::AddKeywords(_))
                if scope
                    .inclusive_predicate(Whose::controlled_by(Actor::You))
                    .is_some_and(|p| *p == CardPredicate::creature()) =>
            {
                Some(Self::ControlledKeywordGrant)
            }
            (
                StaticScope::AttackingYou(p),
                Modification::ModifyPt {
                    power: EffectValue::Fixed(power),
                    toughness: EffectValue::Fixed(toughness),
                },
            ) if plan.condition.is_none() && *p == CardPredicate::creature() => {
                Some(Self::AttackingController {
                    power: *power,
                    toughness: *toughness,
                })
            }
            _ => None,
        }
    }
}

/// Shared only while generating instructions against one unchanged board.
#[derive(Default)]
struct LayerBatch {
    creature_ranges: [Option<(CreatureInstructions, Range<usize>)>; 2],
    // Repeated sources commonly ask the same question. A different key
    // simply replaces this answer after reading the board.
    last_threshold: Option<((PlayerId, CardType, usize), bool)>,
}

impl LayerBatch {
    fn condition<I: LayerInput>(
        &mut self,
        eval: &Eval<'_, '_, I>,
        condition: &Condition,
        source: NodeSource,
    ) -> bool {
        let Some((kind, count)) = type_threshold(condition) else {
            return eval.condition(condition, source);
        };
        let key = (eval.controller_of(source), kind, count);
        if let Some((previous, holds)) = self.last_threshold {
            if key == previous {
                return holds;
            }
        }
        let holds = eval.condition(condition, source);
        self.last_threshold = Some((key, holds));
        holds
    }
}

fn type_threshold(condition: &Condition) -> Option<(CardType, usize)> {
    let (predicate, count) = condition.control_count_threshold()?;
    let kind = predicate.card_type?;
    (*predicate == CardPredicate::card_type(kind)).then_some((kind, usize::try_from(count).ok()?))
}

/// Source-independent "each you control" counts on one immutable layer board.
type ControlledCounts = [RefCell<BTreeMap<Box<CardPredicate>, i32>>; 2];

/// Reused scratch buffers across all layer passes in one `evaluate_board`.
#[derive(Default)]
struct PassScratch {
    pending: Vec<usize>,
    applied: Vec<bool>,
    granted: Vec<DynamicNode>,
    instructions: Vec<Instruction>,
    ranges: Vec<Range<usize>>,
    selected: Vec<usize>,
    writes: Vec<u16>,
    probe: Vec<Instruction>,
    probe_objects: Vec<Option<LayerObject>>,
    probe_views: Vec<Option<Characteristics>>,
    dependencies: Vec<bool>,
    reach: Vec<bool>,
}

/// Thread-local scratch reused across board rebuilds (adds 0 bytes to `DerivedCache`).
#[derive(Default)]
struct LayerScratch {
    objects: Vec<Option<LayerObject>>,
    owned_views: Vec<Option<Characteristics>>,
    live: Vec<PermanentId>,
    nodes: Vec<EvalNode>,
    pass: PassScratch,
}

thread_local! {
    static LAYER_SCRATCH: Cell<LayerScratch> = Cell::new(LayerScratch::default());
}

/// Takes the thread's scratch buffer on entry and restores its empty capacities
/// on drop (reentrant- and unwind-safe; drops every `Arc` before storing).
struct ScratchGuard(LayerScratch);

impl ScratchGuard {
    fn take() -> Self {
        Self(LAYER_SCRATCH.with(Cell::take))
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        self.0.objects.clear();
        self.0.owned_views.clear();
        self.0.live.clear();
        self.0.nodes.clear();
        self.0.pass.granted.clear();
        self.0.pass.probe_objects.clear();
        self.0.pass.probe_views.clear();
        let scratch = std::mem::take(&mut self.0);
        let _ = LAYER_SCRATCH.try_with(|cell| {
            let prev = cell.take();
            if prev.objects.capacity() > scratch.objects.capacity() {
                cell.set(prev);
            } else {
                cell.set(scratch);
            }
        });
    }
}

/// Whether a layer applies `modification`. A printed continuous static may
/// hold only these; any other variant would silently do nothing.
pub fn modification_has_layer(modification: &Modification<EffectValue>) -> bool {
    layer(modification).is_some()
}

fn layer<N>(modification: &Modification<N>) -> Option<Layer> {
    Some(match modification {
        Modification::Control => Layer::Control,
        Modification::SetName(_) => Layer::Name,
        Modification::SetCreatureTypes(_)
        | Modification::AddSubtypes(_)
        | Modification::AddChosenCreatureType
        | Modification::LoseLandTypes
        | Modification::AllCreatureTypes
        | Modification::AddTypes(_)
        | Modification::RemoveTypes(_)
        | Modification::SetTypes { .. }
        | Modification::BecomeCreature
        | Modification::Nonlegendary
        | Modification::Legendary => Layer::Type,
        Modification::SetColors(_)
        | Modification::AddColors(_)
        | Modification::SetChosenColor
        | Modification::AddChosenColor => Layer::Color,
        Modification::AddKeywords(_)
        | Modification::LoseNonManaAbilities
        | Modification::LoseAllAbilities
        | Modification::LoseKeywords(_)
        | Modification::Firebending(_)
        | Modification::GrantActivated(_)
        | Modification::GrantTriggered(_)
        | Modification::GrantStatic(_)
        | Modification::HasAbilitiesOfSource
        | Modification::StateBasedActionDoesntApply(_) => Layer::Ability,
        Modification::SetBasePt { .. } => Layer::BasePower,
        Modification::ModifyPt { .. } => Layer::ModifyPower,
        Modification::SwitchPt => Layer::SwitchPower,
        _ => return None,
    })
}

pub(super) fn evaluate_board<T>(
    input: impl LayerInput,
    seeds: Option<&mut Vec<Option<Arc<SourceSeed>>>>,
    build: impl FnOnce(EvaluatedBoard<'_>) -> T,
) -> T {
    let game = input.game();
    let entry = input.projection();
    #[cfg(feature = "benchmark")]
    let _timer = crate::benchmark_layers::Timer::new(|m, ns| {
        m.boards += 1;
        m.board_ns += ns;
    });
    // The debug oracle rebuilds source plans from definitions and forces full
    // `DIRTY_ALL` finalization so incremental dirty tracking is cross-checked.
    let retain_sources = seeds.is_some();
    let mut fresh = Vec::new();
    let seeds = seeds.unwrap_or(&mut fresh);
    let slot_count = game.state.permanents.len() + usize::from(entry.is_some());
    let mut guard = ScratchGuard::take();
    let LayerScratch {
        objects,
        owned_views,
        live,
        nodes,
        pass,
    } = &mut guard.0;
    objects.clear();
    objects.reserve(slot_count);
    owned_views.clear();
    live.clear();
    nodes.clear();
    let mut removes_abilities = false;
    let mut reads = StateReads::default();
    let mut keyword_reads = StateReads::default();
    let mut command_static_sources: [Vec<ObjectId>; 2] = Default::default();
    let mut active_layers = 0u16;
    let mut has_pt_counters = false;
    let mut has_attachments = false;
    let has_effects = !game.state.effects.is_empty();
    seeds.resize(slot_count, None);
    let permanents = game
        .state
        .permanents
        .iter()
        .map(Option::as_ref)
        .chain(input.entering().map(|e| Some(&e.permanent)));
    for (slot, permanent) in permanents.enumerate() {
        let Some(p) = permanent else {
            if seeds[slot].is_some() {
                seeds[slot] = None;
            }
            objects.push(None);
            continue;
        };
        has_attachments |= p.attached_object().is_some();
        let id = PermanentId(slot);
        let (source, copy_timestamp) = match input.entry(id) {
            Some(entrant) => (Cow::Borrowed(&entrant.record), None),
            None => game.copiable_object_with_timestamp(p.object),
        };
        let timestamp = EffectTimestamp::new(
            p.timestamp,
            copy_timestamp.unwrap_or(Timestamp::entered_at(p.id)),
        );
        let reusable = seeds[slot].as_ref().is_some_and(|seed| {
            seed.source.shares_definition_with(&source)
                && seed.incarnation == p.id
                && seed.timestamp == timestamp
                && match (&seed.chosen, &p.chosen) {
                    (None, None) => true,
                    (Some(a), Some(b)) => Arc::ptr_eq(a, b) || a == b,
                    _ => false,
                }
                && seed.controller == p.entry_controller()
        });
        if !reusable {
            seeds[slot] = Some(Arc::new(build_seed(id, p, &source, timestamp)));
        }
        let seed = seeds[slot].as_ref().unwrap();
        objects.push(Some(LayerObject {
            view_index: SEED_VIEW,
            controller: seed.controller,
            statics_override: None,
            dirty: 0,
        }));
        live.push(id);
        // A phased-out permanent's static abilities apply to nothing
        // (CR 702.26b); its own view still takes the records on it.
        if !seed.nodes.is_empty()
            && (input.entry(id).is_some() || game.permanent_abilities_function(id))
        {
            reads.merge(seed.nodes_reads);
            keyword_reads.merge(seed.nodes_keyword_reads);
            active_layers |= seed.nodes_layers;
            for node_index in 0..seed.nodes.len() {
                nodes.push(EvalNode::Seed {
                    slot: slot as u32,
                    node_index: node_index as u32,
                    targets: None,
                });
            }
        }
        if !p.counters.is_empty() {
            for (kind, count) in p.counters.iter() {
                match kind {
                    kind if kind.modifies_pt() => {
                        has_pt_counters |= count != 0;
                    }
                    _ => {
                        if let Some(keyword) = kind.keyword().filter(|_| count > 0) {
                            let node = DynamicNode::resolved(
                                AbilityOrigin::Counter,
                                p.object,
                                id,
                                NodeKey::from_3(slot, usize::MAX - 1, kind as usize),
                                p.keyword_counter_timestamps
                                    .get(&kind)
                                    .copied()
                                    .unwrap_or(Timestamp::entered_at(p.id)),
                                Layer::Ability,
                                Operation::Modify(Modification::AddKeywords(Keywords::of(&[
                                    keyword,
                                ]))),
                            );
                            active_layers |= node.layers();
                            nodes.push(EvalNode::Dynamic(node));
                        }
                    }
                }
            }
        }
        if let Some(entry) = input.entry(id) {
            let modifications = entry
                .entry_modifications
                .iter()
                .flat_map(|entry| entry.modifications.iter());
            for (i, modification) in modifications.enumerate() {
                let Some(layer) = layer(modification) else {
                    continue;
                };
                let node = DynamicNode::resolved(
                    AbilityOrigin::Effect(p.timestamp),
                    p.object,
                    id,
                    NodeKey::from_3(slot, usize::MAX, i),
                    p.timestamp,
                    layer,
                    Operation::Modify(modification.clone()),
                );
                active_layers |= node.layers();
                nodes.push(EvalNode::Dynamic(node));
            }
        } else if has_effects {
            let latest_inherit =
                LazyCell::new(|| game.latest_inheritance(p.object).map(|r| r.timestamp));
            for (i, record) in game.effects_on(id).enumerate() {
                let Some(layer) = layer(&record.modification) else {
                    continue;
                };
                // These resolved records bind their target and all values when
                // created. Keep the conservative hand read for other operations.
                reads.hand |= !matches!(
                    record.modification,
                    Modification::BecomeCreature
                        | Modification::SetBasePt { .. }
                        | Modification::ModifyPt { .. }
                        | Modification::AddKeywords(_)
                );
                let operation = if record.modification == Modification::HasAbilitiesOfSource {
                    if Some(record.timestamp) != *latest_inherit {
                        continue;
                    }
                    Operation::Inherit
                } else if record.modification == Modification::Control {
                    Operation::Control(record.controller)
                } else {
                    Operation::Modify(record.modification.clone())
                };
                let node = DynamicNode::resolved(
                    AbilityOrigin::Effect(record.timestamp),
                    p.object,
                    id,
                    NodeKey::from_3(slot, usize::MAX, i),
                    record.timestamp,
                    layer,
                    operation,
                );
                active_layers |= node.layers();
                nodes.push(EvalNode::Dynamic(node));
            }
        }
    }
    if game.state.zones.size(ZoneType::Command, PlayerId(0)) > 0
        || game.state.zones.size(ZoneType::Command, PlayerId(1)) > 0
    {
        for (seat, source) in game.functioning_command_objects(None) {
            let mut has_static = false;
            let emblem_id = game.state[source].id;
            for (index, ability) in game.functioning_object_statics_indexed(source) {
                has_static = true;
                let entry = StaticEntry {
                    origin: AbilityOrigin::Object(source),
                    key: NodeKey::from_3(usize::MAX, index, source.slot()),
                    ability: ability.clone(),
                };
                if let Some(node) = build_dynamic_node(
                    NodeSource::command(source),
                    &game.state[source],
                    None,
                    &entry,
                    EffectTimestamp::new(
                        Timestamp::entered_at(emblem_id),
                        Timestamp::entered_at(emblem_id),
                    ),
                ) {
                    reads.merge(node.reads().state);
                    active_layers |= node.layers();
                    nodes.push(EvalNode::Dynamic(node));
                }
            }
            if has_static {
                command_static_sources[seat.0].push(source);
            }
        }
    }
    let battlefield: &[PermanentId] = match entry {
        Some((_, EntryMoment::Replacement)) => &live[..live.len() - 1],
        _ => live,
    };
    let seeds_slice: &[Option<Arc<SourceSeed>>] = seeds.as_slice();
    let mut eval = Eval {
        input,
        targets: live,
        seeds: seeds_slice,
        objects: std::mem::take(objects),
        owned_views: std::mem::take(owned_views),
        live: battlefield,
        has_attachments,
        reads,
        global_added_colors: 0,
    };
    if active_layers != 0 || has_pt_counters {
        for layer in Layer::ALL {
            let layer_bit = layer.bit();
            if active_layers & layer_bit != 0 {
                let after_mask = layer.after_mask();
                pass.applied.clear();
                loop {
                    pass.pending.clear();
                    for (i, node) in nodes.iter().enumerate() {
                        if !pass.applied.get(i).copied().unwrap_or(false)
                            && node.has_layer(seeds_slice, layer)
                            && eval.exists(node)
                        {
                            pass.pending.push(i);
                        }
                    }
                    if pass.pending.is_empty() {
                        break;
                    }
                    pass.instructions.clear();
                    pass.ranges.clear();
                    // Only this pending batch sees the same immutable board. The
                    // independent oracle and prospective entry views enumerate afresh.
                    let share = pass.pending.len() > 1
                        && retain_sources
                        && entry.is_none()
                        && matches!(layer, Layer::Ability | Layer::ModifyPower);
                    let mut batch = LayerBatch::default();
                    let counts =
                        (share && layer == Layer::ModifyPower).then(ControlledCounts::default);
                    for &i in &pass.pending {
                        let range = eval.instruction_range(
                            &nodes[i],
                            layer,
                            &mut pass.instructions,
                            share.then_some(&mut batch),
                            counts.as_ref(),
                        );
                        pass.ranges.push(range);
                    }
                    eval.next_effects(nodes, layer, pass);
                    let all_applied = pass.selected.len() == pass.pending.len();
                    let mut discovered_this_layer = false;
                    for &slot in &pass.selected {
                        let index = pass.pending[slot];
                        if !removes_abilities && matches!(layer, Layer::Type | Layer::Ability) {
                            // Recorded as the effect applies: a layer-6 ability
                            // loss can remove the printed static after its type
                            // effect has already applied (CR 613.6).
                            if let Some(plan) = nodes[index].plan(seeds_slice) {
                                let source = nodes[index].source(seeds_slice);
                                removes_abilities = plan.removes_abilities_from_entering(layer)
                                    && plan
                                        .condition
                                        .as_ref()
                                        .is_none_or(|c| eval.condition(c, source));
                            }
                        }
                        let slice = &pass.instructions[pass.ranges[slot].clone()];
                        nodes[index].bind_targets(seeds_slice, after_mask, slice);
                        eval.apply(&nodes[index], slice, Some(&mut pass.granted));
                        // Layer 5 fixes the board-wide colors before a layer 6
                        // ability loss can silence the source (CR 613.6).
                        if layer == Layer::Color {
                            if let Some(plan) = nodes[index].plan(seeds_slice) {
                                if matches!(plan.scope, StaticScope::AllObjects)
                                    && plan.condition.as_ref().is_none_or(|c| {
                                        eval.condition(c, nodes[index].source(seeds_slice))
                                    })
                                {
                                    for (_, operation) in &plan.parts {
                                        if let Operation::Modify(Modification::AddColors(colors)) =
                                            operation
                                        {
                                            eval.global_added_colors |= Color::bits(colors);
                                        }
                                    }
                                }
                            }
                        }
                        for granted_node in pass.granted.drain(..) {
                            let added = eval.push_node(nodes, &mut active_layers, granted_node);
                            discovered_this_layer |= added & layer_bit != 0;
                        }
                    }
                    debug_assert!(
                        pass.pending.len() <= 1 || !all_applied || !discovered_this_layer,
                        "batched layer pass discovered a same-layer node"
                    );
                    if all_applied && !discovered_this_layer {
                        debug_assert!(nodes.iter().enumerate().all(|(i, node)| {
                            pass.applied.get(i).copied().unwrap_or(false)
                                || pass.pending.contains(&i)
                                || !node.has_layer(seeds_slice, layer)
                                || !eval.exists(node)
                        }));
                        break;
                    }
                    if pass.applied.len() < nodes.len() {
                        pass.applied.resize(nodes.len(), false);
                    }
                    for &slot in &pass.selected {
                        pass.applied[pass.pending[slot]] = true;
                    }
                }
            } else {
                debug_assert!(!nodes.iter().any(|node| node.has_layer(seeds_slice, layer)));
            }
            if layer == Layer::ModifyPower && has_pt_counters {
                for &id in eval.targets {
                    // CR 613.4c: +1/+1 and -1/-1 counters apply together.
                    let permanent = input.permanent(id);
                    if permanent.counters.is_empty() {
                        continue;
                    }
                    let count = permanent.counter_count(CounterKind::PlusOnePlusOne)
                        - permanent.counter_count(CounterKind::MinusOneMinusOne);
                    if count != 0 {
                        let view = eval.view_mut(id);
                        view.power = view.power.saturating_add(count);
                        view.toughness = view.toughness.saturating_add(count);
                    }
                    // Hone counters follow the Equipment even if it loses its abilities.
                    let hone = permanent.counter_count(CounterKind::Hone);
                    if hone == 0
                        || game.is_phased_out(id)
                        || !eval.view(id).has_subtype("Equipment")
                    {
                        continue;
                    }
                    if let Some(host) = permanent
                        .attached_object()
                        .and_then(|object| game.state.permanent_of(object))
                        .filter(|host| eval.objects[host.0].is_some())
                    {
                        let view = eval.view_mut(host);
                        view.power = view.power.saturating_add(hone);
                    }
                }
            }
        }
    }
    for &id in eval.targets {
        let (view_index, dirty) = {
            let object = eval.objects[id.0].as_ref().unwrap();
            let dirty = if retain_sources {
                object.dirty
            } else {
                DIRTY_ALL
            };
            (object.view_index, dirty)
        };
        if dirty != 0 {
            let permanent = input.permanent(id);
            let record = &seeds_slice[id.0].as_ref().unwrap().source;
            let statics = eval.objects[id.0]
                .as_ref()
                .unwrap()
                .statics_override
                .as_deref()
                .unwrap_or(&seeds_slice[id.0].as_ref().unwrap().statics);
            let mut view = if view_index != SEED_VIEW {
                Cow::Owned(eval.owned_views[view_index as usize].take().unwrap())
            } else {
                Cow::Borrowed(&*seeds_slice[id.0].as_ref().unwrap().view)
            };
            finish_object(
                &mut view,
                statics,
                record,
                dirty,
                permanent.chosen.as_deref(),
            );
            if let Cow::Owned(v) = view {
                if view_index != SEED_VIEW {
                    eval.owned_views[view_index as usize] = Some(v);
                } else {
                    let idx = eval.owned_views.len() as u32;
                    eval.owned_views.push(Some(v));
                    eval.objects[id.0].as_mut().unwrap().view_index = idx;
                }
            }
            eval.objects[id.0].as_mut().unwrap().dirty = 0;
        }
        #[cfg(debug_assertions)]
        {
            let record = &seeds_slice[id.0].as_ref().unwrap().source;
            let statics = eval.statics(id);
            assert_finished(eval.view(id), statics, record);
        }
    }
    let Eval {
        objects: eval_objects,
        owned_views: eval_owned_views,
        reads,
        global_added_colors,
        ..
    } = eval;
    *objects = eval_objects;
    *owned_views = eval_owned_views;
    build(EvaluatedBoard {
        objects: objects.as_mut_slice(),
        owned_views: owned_views.as_mut_slice(),
        seeds: seeds_slice,
        pool_history_reads: game.pool_history_reads,
        removes_abilities,
        global_added_colors,
        has_layers_before_power: active_layers & !Layer::Ability.after_mask() != 0,
        has_layer_effects: active_layers != 0 || has_pt_counters,
        command_static_sources,
        reads,
        keyword_reads,
    })
}

/// The slot of the next ability `key` grants, given the grants `held` by
/// abilities of the same kind: one effect can grant several under one key.
fn next_slot(held: impl Iterator<Item = Option<AbilityGrant>>, key: GrantKey) -> usize {
    held.flatten().filter(|grant| grant.key == key).count()
}

fn push_granted_trigger(
    triggers: &mut Vec<EffectiveTrigger>,
    origin: AbilityOrigin,
    grant: AbilityGrant,
    ability: Ability,
    program: bool,
) {
    let slot = next_slot(triggers.iter().map(|held| held.acquired), grant.key);
    triggers.push(EffectiveTrigger {
        origin,
        acquired: Some(grant),
        program,
        ..EffectiveTrigger::printed(slot, ability)
    });
}

/// A printed or acquired set's activated abilities, each stamped with its slot.
fn slotted(
    abilities: &[ActivatedAbilityDefinition],
) -> impl Iterator<Item = EffectiveActivation> + '_ {
    abilities
        .iter()
        .cloned()
        .enumerate()
        .map(|(slot, ability)| EffectiveActivation::printed(slot, ability))
}

/// The activated abilities `object` shows, those a copy retained still linked
/// to their own set (CR 607.5).
fn shown_activations(object: &Object) -> Vec<EffectiveActivation> {
    let mut abilities: Vec<_> = slotted(&object.activated_abilities).collect();
    if let Some(copy) = object.copy() {
        for (slot, set) in copy.retained_links(abilities.len()) {
            abilities[slot].linked_set = Some(set);
        }
    }
    abilities
}

/// The copiable object, bound static plans, and board summaries of one live incarnation.
fn build_seed(
    id: PermanentId,
    permanent: &Permanent,
    source: &Object,
    timestamp: EffectTimestamp,
) -> SourceSeed {
    #[cfg(feature = "benchmark")]
    crate::benchmark_layers::record(|m| m.source_plans += 1);
    let statics: Vec<StaticEntry> = source
        .statics
        .iter()
        .enumerate()
        .filter_map(|(i, ability)| {
            Some(StaticEntry {
                origin: AbilityOrigin::Own,
                key: NodeKey::from_2(id.0, i),
                ability: ability.with_entry_choice(permanent.chosen.as_deref())?,
            })
        })
        .collect();
    let controller = permanent.entry_controller();
    let mut view = Cow::Owned(Characteristics {
        is_legendary: source.is_legendary(),
        types: source.types,
        keywords: source.keywords,
        power: source.power.unwrap_or(0),
        toughness: source.toughness.unwrap_or(0),
        details: Arc::new(CharacteristicDetails {
            name: source.name.clone(),
            subtypes: source.subtypes.clone(),
            creature_types: source.creature_types(),
            colors: source.colors(),
            mana_abilities: source.mana_abilities.clone(),
            triggered_mana_abilities: source.triggered_mana_abilities.clone(),
            ward: source.ward().cloned(),
            activated_abilities: shown_activations(source),
            triggered_abilities: source
                .abilities
                .iter()
                .cloned()
                .enumerate()
                .map(|(slot, ability)| EffectiveTrigger::printed(slot, ability))
                .collect(),
            ..Default::default()
        }),
        ..Default::default()
    });
    finish_object(
        &mut view,
        &statics,
        source,
        DIRTY_ACTIVATIONS | DIRTY_STATICS,
        permanent.chosen.as_deref(),
    );
    let mut view = view.into_owned();
    if !view.triggered_abilities.is_empty() || !view.activated_abilities.is_empty() {
        // The catalog can rule out source-history readers on a shared face.
        // Copies with exceptions and edited faces have their own programs.
        let possible = default_content_pack()
            .definition(source.definition_id)
            .filter(|row| Arc::ptr_eq(&row.printed, source.copiable_face()))
            .map_or(HistoryReads::ALL, |_| {
                HistoryReads::definition(source.definition_id)
            });
        view.source_history_reads = HistoryReads::source_abilities(&view, possible);
    }
    let node_source = NodeSource::permanent(permanent.object, id);
    let nodes: Vec<SeedNode> = statics
        .iter()
        .filter_map(|entry| {
            let plan = build_source_plan(source, permanent.chosen.as_deref(), entry)?;
            Some(SeedNode {
                source: node_source,
                key: entry.key.clone(),
                plan,
            })
        })
        .collect();
    let mut nodes_layers = 0u16;
    let mut nodes_reads = StateReads::default();
    let mut nodes_keyword_reads = StateReads::default();
    for node in &nodes {
        nodes_layers |= node.plan.layers;
        if node.plan.writes_only_inert_keywords() {
            nodes_keyword_reads.merge(node.plan.reads.state);
        } else {
            nodes_reads.merge(node.plan.reads.state);
        }
    }
    let has_dynamic_activations = view.has_dynamic_activations();
    let arithmetic = BoardArithmeticProfile::of(&view, &source.replacement_effects);
    SourceSeed {
        source: source.clone(),
        incarnation: permanent.id,
        timestamp,
        chosen: permanent.chosen.clone(),
        controller,
        is_aura: view.has_subtype("Aura"),
        view: Arc::new(view),
        statics,
        nodes,
        nodes_layers,
        nodes_reads,
        nodes_keyword_reads,
        has_dynamic_activations,
        arithmetic,
    }
}

fn finish_object(
    view: &mut Cow<'_, Characteristics>,
    statics: &[StaticEntry],
    record: &Object,
    dirty: u8,
    chosen: Option<&crate::state::permanent::ValueChoice>,
) {
    if dirty & DIRTY_TYPES != 0 {
        let is_animated = view.is_creature() && !record.types.is_creature();
        if view.is_animated != is_animated {
            view.to_mut().is_animated = is_animated;
        }
        // During the pass `CreatureTypes::All` marks a record granting all
        // creature types; a listed set is derived from the final subtypes.
        let creature_types = if !view.types.has_creature_subtypes() {
            CreatureTypes::default()
        } else if view.creature_types.is_all() {
            CreatureTypes::All
        } else {
            CreatureTypes::among(&view.subtypes)
        };
        if view.creature_types != creature_types {
            view.to_mut().details_mut().creature_types = creature_types;
        }
    }
    // Activations are paid as abilities of this source (CR 106.6), read
    // from its final subtypes; an unchanged source keeps sharing its
    // earlier snapshot. Fixed entry-choice mana abilities materialize once
    // here so `characteristics()` shares this immutable view without
    // cloning or rebuilding restrictions.
    if dirty & (DIRTY_TYPES | DIRTY_ACTIVATIONS) != 0 && !view.activated_abilities.is_empty() {
        let shared =
            view.activated_abilities
                .iter()
                .find_map(|ability| match &ability.mana_cost.purpose {
                    SpendingContext::Activate {
                        zone: ZoneType::Battlefield,
                        source,
                        ..
                    } if source.describes(
                        &view.subtypes,
                        view.creature_types.is_all(),
                        &view.types,
                        Color::bits(&view.colors),
                    ) =>
                    {
                        Some(source.clone())
                    }
                    _ => None,
                });
        let source = shared.unwrap_or_else(|| {
            SpendingObject::new(
                view.subtypes.iter().map(String::as_str),
                view.creature_types.is_all(),
                &view.types,
                Color::bits(&view.colors),
            )
        });
        let purpose = |equip: bool| SpendingContext::Activate {
            zone: ZoneType::Battlefield,
            source: source.clone(),
            equip,
        };
        let resolve_entry_mana = dirty & DIRTY_ACTIVATIONS != 0
            && view.activated_abilities.iter().any(|ability| {
                matches!(
                    ability.effects.first(),
                    Some(Effect::AddOneColorManaValue {
                        amount: EffectValue::Fixed(_),
                        ..
                    })
                )
            });
        if resolve_entry_mana
            || view
                .activated_abilities
                .iter()
                .any(|ability| ability.mana_cost.purpose != purpose(ability.equip))
        {
            for ability in &mut view.to_mut().details_mut().activated_abilities {
                if resolve_entry_mana {
                    ability.resolve_fixed_entry_mana(chosen);
                }
                let expected = purpose(ability.equip);
                if ability.mana_cost.purpose != expected {
                    ability.mana_cost.purpose = expected;
                }
            }
        }
    }
    if dirty & DIRTY_STATICS != 0 {
        let statics_differ = view.static_abilities.len() != statics.len()
            || view
                .static_abilities
                .iter()
                .zip(statics.iter())
                .any(|(ability, entry)| ability != &entry.ability);
        if statics_differ {
            view.to_mut().details_mut().static_abilities =
                statics.iter().map(|entry| entry.ability.clone()).collect();
        }
    }
}

#[cfg(debug_assertions)]
fn assert_finished(view: &Characteristics, statics: &[StaticEntry], record: &Object) {
    debug_assert_eq!(
        view.is_animated,
        view.is_creature() && !record.types.is_creature(),
        "incremental finish_object diverged on is_animated"
    );
    if !view.types.has_creature_subtypes() {
        debug_assert!(
            view.creature_types.is_empty(),
            "incremental finish_object diverged on creature_types"
        );
    } else if !view.creature_types.is_all() {
        let listed = view.creature_types.listed();
        debug_assert!(
            listed.windows(2).all(|w| w[0] < w[1]),
            "creature_types must be sorted and distinct"
        );
        debug_assert!(
            listed
                .iter()
                .all(|t| is_creature_type(t) && view.subtypes.iter().any(|s| s == t))
                && view
                    .subtypes
                    .iter()
                    .filter(|s| is_creature_type(s))
                    .all(|s| listed.binary_search(s).is_ok()),
            "incremental finish_object diverged on creature_types"
        );
    }
    if let Some(first) = view.activated_abilities.first() {
        let SpendingContext::Activate {
            zone: ZoneType::Battlefield,
            source: expected_source,
            ..
        } = &first.mana_cost.purpose
        else {
            panic!("incremental finish_object diverged on activation spending context");
        };
        debug_assert!(
            expected_source.describes(
                &view.subtypes,
                view.creature_types.is_all(),
                &view.types,
                Color::bits(&view.colors)
            ),
            "incremental finish_object diverged on activation spending context"
        );
        debug_assert!(
            view.activated_abilities.iter().all(|ability| matches!(
                &ability.mana_cost.purpose,
                SpendingContext::Activate { zone: ZoneType::Battlefield, source, equip }
                    if source == expected_source && *equip == ability.equip
            )),
            "incremental finish_object diverged on shared activation spending context"
        );
    }
    debug_assert!(
        view.static_abilities
            .iter()
            .eq(statics.iter().map(|entry| &entry.ability)),
        "incremental finish_object diverged on static_abilities"
    );
}

/// Layer reads use the intermediate board. Calling the final layer cache from
/// here would re-enter layer evaluation and could reverse a dependency.
struct LayerValueEnv<'a, 'live, 'seeds, I> {
    eval: &'a Eval<'live, 'seeds, I>,
    source: Option<NodeSource>,
    affected: Option<ObjectId>,
    controller: PlayerId,
    counts: Option<&'a ControlledCounts>,
}

/// Target-independent resolved parts of one `(SourcePlan, Layer)` pair,
/// computed lazily on the first matching recipient. `None` marks a part whose
/// `EffectValue` reads `ObjectSelector::Affected` and must be evaluated per
/// target.
enum PlanLayerParts {
    Empty,
    One((usize, Option<ResolvedValue>)),
    Many(Vec<(usize, Option<ResolvedValue>)>),
}

impl PlanLayerParts {
    fn from_plan(
        plan: &SourcePlan,
        layer: Layer,
        env: &LayerValueEnv<'_, '_, '_, impl LayerInput>,
    ) -> Self {
        let mut parts = Self::Empty;
        for (part, (part_layer, op)) in plan.parts.iter().enumerate() {
            if *part_layer != layer {
                continue;
            }
            let value = (!operation_reads_affected(op)).then(|| env.resolve_operation(op));
            match &mut parts {
                Self::Empty => parts = Self::One((part, value)),
                Self::One(first) => parts = Self::Many(vec![*first, (part, value)]),
                Self::Many(entries) => entries.push((part, value)),
            }
        }
        parts
    }

    fn as_slice(&self) -> &[(usize, Option<ResolvedValue>)] {
        match self {
            Self::Empty => &[],
            Self::One(entry) => std::slice::from_ref(entry),
            Self::Many(entries) => entries,
        }
    }
}

fn operation_reads_affected(op: &Operation) -> bool {
    match op {
        Operation::Modify(Modification::SetBasePt { power, toughness }) => {
            power.as_ref().is_some_and(|v| v.needs().affected)
                || toughness.as_ref().is_some_and(|v| v.needs().affected)
        }
        Operation::Modify(Modification::ModifyPt { power, toughness }) => {
            power.needs().affected || toughness.needs().affected
        }
        _ => false,
    }
}

impl<I: LayerInput> LayerValueEnv<'_, '_, '_, I> {
    fn resolve_operation(&self, op: &Operation) -> ResolvedValue {
        let resolve = |n| evaluate_value(self, n);
        match op {
            Operation::Modify(Modification::Control) => ResolvedValue::Control(self.controller),
            Operation::Control(player) => ResolvedValue::Control(*player),
            Operation::Modify(Modification::SetBasePt { power, toughness }) => {
                let p = power.as_ref().map(resolve);
                let t = if toughness == power {
                    p
                } else {
                    toughness.as_ref().map(resolve)
                };
                ResolvedValue::SetBasePt {
                    power: p,
                    toughness: t,
                }
            }
            Operation::Modify(Modification::ModifyPt { power, toughness }) => {
                let p = resolve(power);
                let t = if toughness == power {
                    p
                } else {
                    resolve(toughness)
                };
                ResolvedValue::ModifyPt {
                    power: p,
                    toughness: t,
                }
            }
            _ => ResolvedValue::None,
        }
    }

    fn permanent_of(&self, object: ObjectId) -> Option<PermanentId> {
        let input = self.eval.input;
        input
            .entering()
            .filter(|entry| entry.permanent.object == object)
            .map(|entry| entry.id)
            .or_else(|| input.game().state.permanent_of(object))
    }

    fn card_matcher<'a>(&'a self, predicate: &'a CardPredicate) -> impl Fn(ObjectId) -> bool + 'a {
        self.eval.input.game().off_battlefield_matcher(
            predicate,
            self.eval.predicate_source(predicate, self.source),
            self.eval.global_added_colors,
            |object| self.eval.card_pt(object),
        )
    }

    fn for_each_object(
        &self,
        of: &ObjectSelector,
        mut visit: impl FnMut(ObjectId, Option<PermanentId>),
    ) -> Option<()> {
        let eval = self.eval;
        let game = eval.input.game();
        let mut visit = |object, id| {
            if super::value::matches_selection(of, &|predicate| match id {
                Some(id) => eval.matches(id, predicate, self.source),
                None => self.card_matcher(predicate)(object),
            }) {
                visit(object, id);
            }
        };
        let source = self.source.map(|source| source.object);
        let controller = self.controller;
        match super::value::selector_base(of) {
            ObjectSelector::Affected => self
                .affected
                .into_iter()
                .for_each(|object| visit(object, self.permanent_of(object))),
            ObjectSelector::This => source
                .into_iter()
                .for_each(|object| visit(object, self.permanent_of(object))),
            ObjectSelector::Attached => {
                self.source
                    .and_then(|source| source.permanent)
                    .and_then(|id| eval.input.attached(id))
                    .filter(|&id| eval.get(id).is_some() && eval.input.phased_in(id))
                    .into_iter()
                    .for_each(|id| visit(eval.input.permanent(id).object, Some(id)));
            }
            ObjectSelector::AttachedTo(of)
                if matches!(**of, ObjectSelector::This | ObjectSelector::Attached) =>
            {
                // "Each Equipment attached to this" or "to enchanted
                // creature": the permanents whose host is that object,
                // whoever controls them.
                let source = self.source.and_then(|source| source.permanent);
                let host = match **of {
                    ObjectSelector::Attached => source.and_then(|id| eval.input.attached(id)),
                    _ => source,
                };
                for &id in eval.live {
                    if host.is_some() && eval.input.attached(id) == host && eval.input.phased_in(id)
                    {
                        visit(eval.input.permanent(id).object, Some(id));
                    }
                }
            }
            ObjectSelector::Each {
                clause,
                controller: bound,
                except,
                exact_mana_value,
                max_mana_value,
                // Only instructions bound toughness; they read the board.
                max_toughness: None,
            } => {
                debug_assert!(clause.only_batch_zones());
                let chosen = match bound {
                    None => None,
                    Some(BoundController::ChosenPlayer) => {
                        let chosen = self
                            .source
                            .and_then(|source| source.permanent)
                            .and_then(|id| eval.input.permanent(id).chosen_opponent());
                        let Some(chosen) = chosen else {
                            return Some(());
                        };
                        Some(chosen)
                    }
                    _ => return None,
                };
                if !matches!(except, None | Some(Except::This | Except::Matching { .. })) {
                    return None;
                }
                let exact = exact_mana_value.as_ref().map(|n| evaluate_value(self, n));
                let max = max_mana_value.as_ref().map(|n| evaluate_value(self, n));
                let is_source =
                    |object| source == Some(object) && matches!(except, Some(Except::This));
                if clause.accepts_zone(ZoneType::Battlefield) {
                    for &id in eval.live {
                        if !eval.input.phased_in(id) {
                            continue;
                        }
                        let player = eval.controller(id);
                        if chosen.is_some_and(|chosen| chosen != player) {
                            continue;
                        }
                        let object = eval.input.permanent(id).object;
                        let owner = eval.input.record(id).owner;
                        if !is_source(object)
                            && !matches!(except, Some(Except::Matching { whose, predicate: excluded })
                                if whose.matches(controller, player, || Some(owner))
                                    && eval.matches(id, excluded, self.source))
                            && clause
                                .permanent_predicates(controller, player, owner)
                                .any(|predicate| eval.matches(id, predicate, self.source))
                            && super::value::matches_mana_value(exact, max, || {
                                eval.input.mana_value(id)
                            })
                        {
                            visit(object, Some(id));
                        }
                    }
                }
                if bound.is_none() {
                    for (zone, owner) in clause.public_zone_seats(controller) {
                        let mut predicates = clause.zone_predicates(zone, controller, owner);
                        let Some(first) = predicates.next() else {
                            continue;
                        };
                        let first_matcher = self.card_matcher(first);
                        let rest: Vec<_> = predicates.map(|p| self.card_matcher(p)).collect();
                        for card in game.state.zone_cards(zone, owner) {
                            if eval.input.departed_zone(zone, card) {
                                continue;
                            }
                            let object = game.state.object_of(card);
                            if !is_source(object)
                                && (first_matcher(object) || rest.iter().any(|m| m(object)))
                                && super::value::matches_mana_value(exact, max, || {
                                    i32::from(game.object_mana_value(object))
                                })
                            {
                                visit(object, None);
                            }
                        }
                    }
                }
            }
            ObjectSelector::Zone(zone) => {
                game.state
                    .zone_cards(*zone, controller)
                    .filter(|&card| !eval.input.departed_zone(*zone, card))
                    .map(|card| game.state.object_of(card))
                    .for_each(|object| visit(object, None));
            }
            _ => return None,
        }
        Some(())
    }
}

impl<I: LayerInput> ValueEnv for LayerValueEnv<'_, '_, '_, I> {
    fn bindings(&self) -> ValueNeeds {
        ValueNeeds {
            source: self.source.is_some(),
            affected: self.affected.is_some(),
            ..ValueNeeds::default()
        }
    }

    fn property(
        &self,
        of: &ObjectSelector,
        property: ObjectProperty,
        aggregate: Aggregate,
    ) -> Option<i32> {
        let eval = self.eval;
        let game = eval.input.game();
        if super::value::color_count_predicate(of, property, aggregate).is_some() {
            let colors = eval
                .controlled(self.controller)
                .fold(0, |colors, id| colors | Color::bits(&eval.view(id).colors));
            return Some(colors.count_ones() as i32);
        }
        aggregate.read(|add| {
            self.for_each_object(of, |object, permanent| {
                let value = if let Some(id) = permanent {
                    Some(match property {
                        ObjectProperty::ManaValue => {
                            PropertyValue::Number(eval.input.mana_value(id))
                        }
                        ObjectProperty::Counters(kind) => {
                            PropertyValue::Number(eval.input.permanent(id).counter_count(kind))
                        }
                        ObjectProperty::TotalCounters => {
                            PropertyValue::Number(eval.input.permanent(id).counters.total())
                        }
                        ObjectProperty::CounterKinds => {
                            PropertyValue::counter_kinds(&eval.input.permanent(id).counters)
                        }
                        ObjectProperty::Keywords(listed) => PropertyValue::keywords(
                            eval.view(id).keyword_abilities(
                                eval.statics(id).iter().map(|entry| &entry.ability),
                            ),
                            listed,
                        ),
                        _ => game.permanent_property(id, property, || eval.view(id)),
                    })
                } else if property == ObjectProperty::ManaValue {
                    Some(PropertyValue::Number(i32::from(
                        game.object_mana_value(object),
                    )))
                } else {
                    game.card_property_with_pt(
                        object,
                        property,
                        self.eval.global_added_colors,
                        || self.eval.card_pt(object),
                    )
                };
                if let Some(value) = value {
                    add(value);
                }
            })
        })
    }

    fn objects(&self, of: &ObjectSelector, zone: Option<ZoneType>) -> Option<i32> {
        if let (None, Some(predicate)) = (zone, of.as_each_you_control()) {
            let scan = || {
                let eval = self.eval;
                let query = eval.layer_predicate(predicate, self.source);
                eval.controlled(self.controller)
                    .filter(|&id| eval.matches_in_layer(id, &query))
                    .count() as i32
            };
            if let Some(counts) = self.counts.filter(|_| !predicate.reads_source()) {
                let mut counts = counts[self.controller.0].borrow_mut();
                if let Some(&count) = counts.get(predicate) {
                    return Some(count);
                }
                let count = scan();
                counts.insert(Box::new(predicate.clone()), count);
                return Some(count);
            }
            return Some(scan());
        }
        let mut count = 0;
        self.for_each_object(of, |object, permanent| {
            if zone.is_none_or(|zone| {
                if permanent.is_some_and(|id| self.eval.input.entry(id).is_some()) {
                    zone == ZoneType::Battlefield
                } else {
                    self.game().state.zones.zone_of(object) == Some(zone)
                }
            }) {
                count += 1;
            }
        })?;
        Some(count)
    }

    fn game(&self) -> &Game {
        self.eval.input.game()
    }

    fn players(&self, who: &PlayerSelector) -> Option<impl Iterator<Item = PlayerId>> {
        self.game().players_for_selector(who, self.controller, None)
    }

    fn player_quantity(&self, player: PlayerId, quantity: PlayerQuantity) -> i32 {
        match quantity {
            PlayerQuantity::CardsInHand => self.eval.input.zone_size(ZoneType::Hand, player) as i32,
            _ => self.game().player_quantity(player, quantity),
        }
    }

    fn most_permanents_sharing_name(&self, predicate: &CardPredicate) -> usize {
        self.eval
            .most_permanents_sharing_name(self.controller, predicate, self.source)
    }

    fn distinct_permanent_names(&self, predicate: &CardPredicate) -> usize {
        self.eval
            .distinct_permanent_names(self.controller, predicate, self.source, usize::MAX)
    }

    fn entered_permanents(&self, predicate: &CardPredicate, another: bool) -> usize {
        let Some(source) = self.source else { return 0 };
        self.eval
            .input
            .game()
            .state
            .turn
            .entered_this_turn
            .iter()
            .filter(|&&(object, entered_under)| {
                entered_under == self.controller
                    && !(another && source.object == object)
                    && self.eval.matches_history_object(object, predicate, source)
            })
            .count()
    }

    fn attacked_creatures(&self, predicate: &CardPredicate) -> usize {
        let turn = &self.eval.input.game().state.turn;
        if turn.active_player != self.controller {
            return 0;
        }
        // Every declared attacker counts, with no source or history read.
        if predicate.is_default() {
            return turn.attacks_this_turn.len();
        }
        let Some(source) = self.source else { return 0 };
        turn.attacks_this_turn
            .iter()
            .filter(|&&(object, _)| self.eval.matches_history_object(object, predicate, source))
            .count()
    }

    fn atom(&self, value: &EffectValue) -> Option<i32> {
        match value {
            EffectValue::ManaSpentToCast { .. } | EffectValue::ColorsSpentToCast => {
                Some(self.game().source_spent_to_cast(self.source?.object, value))
            }
            _ => None,
        }
    }
}

impl<I: LayerInput> Eval<'_, '_, I> {
    #[inline]
    fn get(&self, id: PermanentId) -> Option<&LayerObject> {
        self.objects.get(id.0).and_then(Option::as_ref)
    }

    #[inline]
    fn object(&self, id: PermanentId) -> &LayerObject {
        self.objects[id.0].as_ref().unwrap()
    }

    #[inline]
    fn object_mut(&mut self, id: PermanentId) -> &mut LayerObject {
        self.objects[id.0].as_mut().unwrap()
    }

    #[inline]
    fn view(&self, id: PermanentId) -> &Characteristics {
        let idx = self.object(id).view_index;
        if idx == SEED_VIEW {
            &self.seeds[id.0].as_ref().unwrap().view
        } else {
            self.owned_views[idx as usize].as_ref().unwrap()
        }
    }

    #[inline]
    fn view_mut(&mut self, id: PermanentId) -> &mut Characteristics {
        let object = self.objects[id.0].as_mut().unwrap();
        let idx = if object.view_index == SEED_VIEW {
            let idx = self.owned_views.len() as u32;
            let seed_view: &Characteristics = &self.seeds[id.0].as_ref().unwrap().view;
            self.owned_views.push(Some(seed_view.clone()));
            object.view_index = idx;
            idx
        } else {
            object.view_index
        };
        self.owned_views[idx as usize].as_mut().unwrap()
    }

    #[inline]
    fn statics(&self, id: PermanentId) -> &[StaticEntry] {
        match &self.object(id).statics_override {
            Some(v) => v.as_slice(),
            None => &self.seeds[id.0].as_ref().unwrap().statics,
        }
    }

    fn statics_mut(&mut self, id: PermanentId) -> &mut Vec<StaticEntry> {
        let seed_statics = &self.seeds[id.0].as_ref().unwrap().statics;
        self.objects[id.0]
            .as_mut()
            .unwrap()
            .statics_override
            .get_or_insert_with(|| seed_statics.clone())
    }

    fn push_node(
        &mut self,
        nodes: &mut Vec<EvalNode>,
        active_layers: &mut u16,
        node: DynamicNode,
    ) -> u16 {
        self.reads.merge(node.reads().state);
        let layers = node.layers();
        *active_layers |= layers;
        nodes.push(EvalNode::Dynamic(node));
        layers
    }

    /// Select a pending effect under CR 613.8: dependencies first, then
    /// characteristic-defining status and timestamps. Independent instructions
    /// can all apply in one pass; dependent sets return one pending index so
    /// discovery, applicability and dependency ordering are reevaluated.
    fn next_effects(&self, nodes: &[EvalNode], layer: Layer, scratch: &mut PassScratch) {
        let PassScratch {
            pending,
            instructions,
            ranges,
            selected,
            writes,
            probe,
            probe_objects,
            probe_views,
            dependencies,
            reach,
            ..
        } = scratch;
        selected.clear();
        let n = pending.len();
        if n == 1 {
            selected.push(0);
            return;
        }
        let seeds = self.seeds;
        let timestamp_order = |&a: &usize| nodes[pending[a]].timestamp_key(seeds);
        // A disjoint read/write pair cannot change the other's instructions.
        // Summaries are conservative; true dependencies still use CR 613.8's
        // before/after semantic comparison. Granted statics force rediscovery.
        let read_fields = |node: &EvalNode| {
            // An unbound instruction also reads whether its ability still exists.
            node.reads(seeds).fields | if node.is_bound() { 0 } else { ABILITY_LOSS }
        };
        writes.clear();
        let mut batch_reads = 0;
        let mut batch_writes = 0;
        let mut grants_static = false;
        for (slot, &index) in pending.iter().enumerate() {
            batch_reads |= read_fields(&nodes[index]);
            if ranges[slot].is_empty() {
                writes.push(0);
            } else {
                let (w, g) = nodes[index].layer_writes_and_grant_static(seeds, layer);
                writes.push(w);
                batch_writes |= w;
                grants_static |= g;
            }
        }
        let plausible = |a: usize, b: usize| {
            let node = &nodes[pending[a]];
            // An unconditional attachment reads only its own controller
            // in layer 2. Independent Auras can apply in one timestamp pass.
            if layer == Layer::Control
                && node.is_unconditional_attached_or_self(seeds)
                && !instructions[ranges[b].clone()]
                    .iter()
                    .any(|i| Some(i.target) == node.source_permanent())
            {
                return false;
            }
            a != b
                && node.cda(seeds) == nodes[pending[b]].cda(seeds)
                && read_fields(node) & writes[b] != 0
        };
        let independent = !grants_static
            && (batch_reads & batch_writes == 0
                || !(0..n).any(|a| (0..n).any(|b| plausible(a, b))));
        if independent && !cfg!(debug_assertions) {
            selected.extend(0..n);
            selected.sort_by_key(timestamp_order);
            return;
        }
        dependencies.clear();
        dependencies.resize(n * n, false);
        #[cfg(feature = "benchmark")]
        let _timer = crate::benchmark_layers::Timer::new(|m, ns| {
            m.dependency_passes += 1;
            m.dependency_ns += ns;
        });
        for (b, &index) in pending.iter().enumerate() {
            if !cfg!(debug_assertions) && !(0..n).any(|a| plausible(a, b)) {
                continue;
            }
            {
                #[cfg(feature = "benchmark")]
                let _timer = crate::benchmark_layers::Timer::new(|m, ns| {
                    m.contexts_cloned += 1;
                    m.clone_ns += ns;
                });
                probe_objects.clone_from(&self.objects);
                probe_views.clone_from(&self.owned_views);
            }
            let mut after = Eval {
                seeds: self.seeds,
                objects: std::mem::take(probe_objects),
                owned_views: std::mem::take(probe_views),
                live: self.live,
                has_attachments: self.has_attachments,
                targets: self.targets,
                input: self.input,
                reads: self.reads,
                global_added_colors: self.global_added_colors,
            };
            after.apply(&nodes[index], &instructions[ranges[b].clone()], None);
            let b_cda = nodes[index].cda(seeds);
            for (a, &other) in pending.iter().enumerate() {
                if a != b && nodes[other].cda(seeds) == b_cda {
                    if !cfg!(debug_assertions) && !plausible(a, b) {
                        continue;
                    }
                    debug_assert!(self.exists(&nodes[other]));
                    let changed = if !after.exists(&nodes[other]) {
                        true
                    } else {
                        probe.clear();
                        after.instruction_range(&nodes[other], layer, probe, None, None);
                        instructions[ranges[a].clone()] != *probe.as_slice()
                    };
                    dependencies[a * n + b] = changed;
                    debug_assert!(
                        plausible(a, b) || !changed,
                        "layer read/write summary missed a dependency"
                    );
                    #[cfg(feature = "benchmark")]
                    crate::benchmark_layers::record(|m| {
                        m.comparisons += 1;
                        m.edges += u64::from(changed);
                    });
                }
            }
            *probe_objects = after.objects;
            *probe_views = after.owned_views;
        }
        if independent {
            // Keep the complete pairwise oracle in debug, once per independent
            // batch rather than cloning the same board for every suffix.
            debug_assert!(dependencies.iter().all(|&edge| !edge));
            selected.extend(0..n);
            selected.sort_by_key(timestamp_order);
            return;
        }
        // Transitive reachability identifies only edges within dependency
        // loops; external prerequisites still precede the loop (CR 613.8b).
        reach.clear();
        reach.extend_from_slice(dependencies);
        for k in 0..n {
            for a in 0..n {
                if reach[a * n + k] {
                    for b in 0..n {
                        reach[a * n + b] |= reach[k * n + b];
                    }
                }
            }
        }
        selected.push(
            (0..n)
                .filter(|&a| !(0..n).any(|b| dependencies[a * n + b] && !reach[b * n + a]))
                .min_by_key(timestamp_order)
                .expect("dependency graph has a source component"),
        );
    }

    #[inline]
    fn exists(&self, node: &EvalNode) -> bool {
        match node {
            EvalNode::Seed {
                slot,
                node_index,
                targets,
            } => {
                if targets.is_some() {
                    return true;
                }
                let Some(object) = self.get(PermanentId(*slot as usize)) else {
                    return false;
                };
                match &object.statics_override {
                    None => {
                        debug_assert!({
                            let seed = self.seeds[*slot as usize].as_ref().unwrap();
                            let key = &seed.nodes[*node_index as usize].key;
                            seed.statics.iter().any(|s| s.key == *key)
                        });
                        true
                    }
                    Some(statics) => {
                        let key = &seed_node(self.seeds, *slot, *node_index).key;
                        statics.iter().any(|s| s.key == *key)
                    }
                }
            }
            EvalNode::Dynamic(d) => {
                d.is_bound()
                    || match d.source.permanent {
                        Some(id) => self
                            .get(id)
                            .is_some_and(|_| self.statics(id).iter().any(|s| s.key == d.key)),
                        None => {
                            debug_assert_eq!(
                                self.input.game().state.zones.zone_of(d.source.object),
                                Some(ZoneType::Command)
                            );
                            true
                        }
                    }
            }
        }
    }

    /// Caller guarantees `self.exists(node)` (verified in `pending` filter and
    /// `next_effects` probe before calling).
    fn instruction_range(
        &self,
        node: &EvalNode,
        layer: Layer,
        out: &mut Vec<Instruction>,
        mut batch: Option<&mut LayerBatch>,
        counts: Option<&ControlledCounts>,
    ) -> Range<usize> {
        let start = out.len();
        debug_assert!(self.exists(node));
        let (source, plan, bound_targets) = match node {
            EvalNode::Seed {
                slot,
                node_index,
                targets,
            } => {
                let s = seed_node(self.seeds, *slot, *node_index);
                (s.source, &s.plan, targets.as_deref())
            }
            EvalNode::Dynamic(d) => match &d.kind {
                DynamicNodeKind::Resolved {
                    layer: part_layer,
                    operation,
                } => {
                    if *part_layer == layer {
                        let value = match operation {
                            Operation::Control(player) => ResolvedValue::Control(*player),
                            Operation::Modify(Modification::SetBasePt { power, toughness }) => {
                                ResolvedValue::SetBasePt {
                                    power: *power,
                                    toughness: *toughness,
                                }
                            }
                            Operation::Modify(Modification::ModifyPt { power, toughness }) => {
                                ResolvedValue::ModifyPt {
                                    power: *power,
                                    toughness: *toughness,
                                }
                            }
                            _ => ResolvedValue::None,
                        };
                        out.push(Instruction {
                            target: d
                                .source
                                .permanent
                                .expect("resolved layer node has permanent"),
                            part: 0,
                            value,
                        });
                    }
                    return start..out.len();
                }
                DynamicNodeKind::Granted { plan, targets } => {
                    (d.source, plan.as_ref(), targets.as_deref())
                }
            },
        };
        let mut cached: Option<PlanLayerParts> = None;
        let mut push_target = |controller, id, out: &mut Vec<Instruction>| {
            let parts = cached.get_or_insert_with(|| {
                let env = LayerValueEnv {
                    eval: self,
                    source: Some(source),
                    controller,
                    affected: None,
                    counts,
                };
                PlanLayerParts::from_plan(plan, layer, &env)
            });
            for &(part, value) in parts.as_slice() {
                let value = value.unwrap_or_else(|| {
                    let env = LayerValueEnv {
                        eval: self,
                        source: Some(source),
                        controller,
                        affected: Some(self.input.permanent(id).object),
                        counts,
                    };
                    env.resolve_operation(&plan.parts[part].1)
                });
                out.push(Instruction {
                    target: id,
                    part,
                    value,
                });
            }
        };
        if let Some(targets) = bound_targets {
            if targets.is_empty() {
                return start..out.len();
            }
            let controller = self.controller_of(source);
            for &id in targets {
                push_target(controller, id, out);
            }
            return start..out.len();
        }
        if let Some(condition) = &plan.condition {
            let holds = match batch.as_deref_mut() {
                Some(batch) if layer == Layer::Ability => batch.condition(self, condition, source),
                _ => self.condition(condition, source),
            };
            if !holds {
                return start..out.len();
            }
        }
        let (predicate, another, whose): (&CardPredicate, bool, Whose) = match &plan.scope {
            StaticScope::This => {
                if let Some(id) = source.permanent.filter(|&id| self.get(id).is_some()) {
                    let controller = self.controller(id);
                    push_target(controller, id, out);
                }
                return start..out.len();
            }
            StaticScope::Attached => {
                if let Some(id) = source
                    .permanent
                    .and_then(|src| self.input.attached(src))
                    .filter(|&id| self.get(id).is_some())
                {
                    let controller = self.controller_of(source);
                    push_target(controller, id, out);
                }
                return start..out.len();
            }
            StaticScope::AttachedToThis(predicate) => {
                if let Some(src) = source.permanent.filter(|&id| self.get(id).is_some()) {
                    let controller = self.controller_of(source);
                    let query = self.layer_predicate(predicate, Some(source));
                    for &id in self.targets {
                        if self.input.attached(id) == Some(src) && self.matches_in_layer(id, &query)
                        {
                            push_target(controller, id, out);
                        }
                    }
                }
                return start..out.len();
            }
            StaticScope::AttackingEnchantedPlayer => {
                let enchanted = source
                    .permanent
                    .filter(|&id| self.get(id).is_some())
                    .and_then(|aura| self.input.permanent(aura).attached_player());
                if let Some(player) = enchanted {
                    let controller = self.controller_of(source);
                    let game = self.input.game();
                    for &id in self.targets {
                        if game.attacking_player(id, player) {
                            push_target(controller, id, out);
                        }
                    }
                }
                return start..out.len();
            }
            StaticScope::SpellsYouControl(_) => return start..start,
            StaticScope::AllObjects => {
                let controller = self.controller_of(source);
                for &id in self.targets {
                    push_target(controller, id, out);
                }
                return start..out.len();
            }
            StaticScope::Matching {
                whose,
                predicate,
                another,
            } => (predicate, *another, *whose),
            StaticScope::AttackingYou(p) => (p, false, Whose::controlled_by(Actor::Opponent)),
            // Only the controller's own creatures can attack an opponent.
            StaticScope::AttackingOpponent(p) => (p, false, Whose::controlled_by(Actor::You)),
        };
        let controller = self.controller_of(source);
        let shared = batch.and_then(|batch| {
            let key = CreatureInstructions::for_plan(plan)?;
            Some((key, &mut batch.creature_ranges[controller.0]))
        });
        if let Some((key, slot)) = &shared {
            if let Some((_, range)) = slot.as_ref().filter(|(previous, _)| previous == key) {
                return range.clone();
            }
        }
        // Declarations follow combat order. Mark their slots once so instructions
        // (including dependency probes) still visit recipients in battlefield order.
        let attacking = if matches!(
            plan.scope,
            StaticScope::AttackingYou(_) | StaticScope::AttackingOpponent(_)
        ) {
            let at_opponent = matches!(plan.scope, StaticScope::AttackingOpponent(_));
            let Some(combat) = self.input.game().state.combat.as_deref() else {
                return start..start;
            };
            if combat.attack_targets.is_empty() {
                return start..start;
            }
            let mut attackers = vec![false; self.objects.len()];
            for &(id, defender) in &combat.attack_targets {
                if matches!(defender, Some(AttackTarget::Player(player))
                    if (player != controller) == at_opponent)
                {
                    attackers[id.0] = true;
                }
            }
            Some(attackers)
        } else {
            None
        };
        let query = self.layer_predicate(predicate, Some(source));
        for &id in self.targets {
            if (!another || Some(id) != source.permanent)
                && (whose.is_any()
                    || whose.matches(controller, self.controller(id), || {
                        Some(self.input.record(id).owner)
                    }))
                && attacking.as_ref().is_none_or(|attackers| attackers[id.0])
                && if let Some(types) = &plan.creature_subtypes {
                    let view = self.view(id);
                    view.is_creature()
                        && ((types.includes_creature_type && view.has_all_creature_types())
                            || view.subtypes.iter().any(|name| types.contains(name)))
                } else {
                    self.matches_in_layer(id, &query)
                }
            {
                push_target(controller, id, out);
            }
        }
        let range = start..out.len();
        if let Some((key, slot)) = shared {
            *slot = Some((key, range.clone()));
        }
        range
    }

    fn controlled(&self, controller: PlayerId) -> impl Iterator<Item = PermanentId> + '_ {
        self.live
            .iter()
            .copied()
            .filter(move |&id| self.object(id).controller == controller && self.input.phased_in(id))
    }

    fn controller_of(&self, source: NodeSource) -> PlayerId {
        source.permanent.map_or_else(
            || {
                self.input
                    .game()
                    .state
                    .zones
                    .holder_in(source.object, ZoneType::Command)
                    .expect("live command-zone source")
            },
            |id| self.controller(id),
        )
    }

    fn controller(&self, id: PermanentId) -> PlayerId {
        self.object(id).controller
    }

    fn card_pt(&self, object: ObjectId) -> (i32, i32) {
        let card = &self.input.game().state[object];
        let printed = (card.power.unwrap_or(0), card.toughness.unwrap_or(0));
        let Some((power, toughness)) = card.pt_cda() else {
            return printed;
        };
        let read = |value| self.layer_value(value, card.owner, None, Some(object));
        (
            power.map_or(printed.0, read),
            toughness.map_or(printed.1, read),
        )
    }

    fn most_permanents_sharing_name(
        &self,
        controller: PlayerId,
        predicate: &CardPredicate,
        source: Option<NodeSource>,
    ) -> usize {
        let matching =
            self.live.iter().copied().filter(|&id| {
                self.controller(id) == controller && self.matches(id, predicate, source)
            });
        super::statics::most_shared_name(matching.map(|id| self.view(id).name.as_str()))
    }

    fn distinct_permanent_names(
        &self,
        controller: PlayerId,
        predicate: &CardPredicate,
        source: Option<NodeSource>,
        limit: usize,
    ) -> usize {
        let matching =
            self.live.iter().copied().filter(|&id| {
                self.controller(id) == controller && self.matches(id, predicate, source)
            });
        super::statics::count_distinct_names(matching.map(|id| self.view(id).name.as_str()), limit)
    }

    fn layer_value(
        &self,
        value: &EffectValue,
        controller: PlayerId,
        source: Option<NodeSource>,
        affected: Option<ObjectId>,
    ) -> i32 {
        evaluate_value(
            &LayerValueEnv {
                eval: self,
                source,
                affected,
                controller,
                counts: None,
            },
            value,
        )
    }

    fn condition(&self, condition: &Condition, source: NodeSource) -> bool {
        if let Some(entry) = source.permanent.and_then(|id| self.input.entry(id)) {
            match condition {
                Condition::SourceTapped => return entry.permanent.tapped,
                Condition::SourceOnBattlefield => return true,
                Condition::SourceUnprepared => return !entry.prepared,
                Condition::SourceHarnessed => {
                    return self.input.game().is_harnessed(source.object);
                }
                Condition::CastFrom { zone, owner } => {
                    return entry
                        .permanent
                        .spell_entry
                        .as_ref()
                        .and_then(|spell| spell.cast_origin())
                        .is_some_and(|from| {
                            self.input.game().cast_from_matches(
                                source.object,
                                entry.permanent.controller,
                                from,
                                *zone,
                                *owner,
                            )
                        })
                }
                Condition::SourceSaddled
                | Condition::SourceDealtCombatDamage
                | Condition::SourceDealtDamage
                | Condition::SourceDamagedCreatureThisTurn => return false,
                Condition::PaidToward(toward) => {
                    return entry
                        .permanent
                        .spell_entry
                        .as_ref()
                        .and_then(|spell| spell.payment.as_ref())
                        .is_some_and(|paid| paid.paid_toward(*toward))
                }
                Condition::CastWithKeyword(keyword) => {
                    return entry
                        .permanent
                        .spell_entry
                        .as_ref()
                        .is_some_and(|spell| spell.was_cast_with(*keyword))
                }
                Condition::Kicked => {
                    return entry
                        .permanent
                        .spell_entry
                        .as_ref()
                        .is_some_and(|spell| spell.kicked)
                }
                _ => {}
            }
        }
        match condition {
            Condition::Compare { left, op, right } => {
                let controller = self.controller_of(source);
                let read = |value| self.layer_value(value, controller, Some(source), None);
                op.test(read(left), read(right))
            }
            Condition::ControlsDistinctNamesAtLeast { count, predicate } => {
                let controller = self.controller_of(source);
                self.distinct_permanent_names(controller, predicate, Some(source), *count) == *count
            }
            Condition::AttachedTo {
                attachment,
                host,
                predicate,
            } => {
                let controller = self.controller_of(source);
                let env = LayerValueEnv {
                    eval: self,
                    source: Some(source),
                    affected: None,
                    controller,
                    counts: None,
                };
                let mut attached = false;
                env.for_each_object(attachment, |_, id| {
                    attached |= !attached
                        && id.and_then(|id| self.input.attached(id)).is_some_and(|id| {
                            self.get(id).is_some()
                                && self.input.phased_in(id)
                                && host.matches(controller, self.controller(id), || {
                                    Some(self.input.record(id).owner)
                                })
                                && self.matches(id, predicate, Some(source))
                        });
                });
                attached
            }
            Condition::SourceMatches(predicate) => source.permanent.map_or_else(
                || {
                    let matches = self.input.game().off_battlefield_matcher(
                        predicate,
                        self.predicate_source(predicate, Some(source)),
                        self.global_added_colors,
                        |object| {
                            let card = &self.input.game().state[object];
                            (0, card.toughness.unwrap_or(0))
                        },
                    );
                    matches(source.object)
                },
                |id| self.matches(id, predicate, Some(source)),
            ),
            Condition::AllOf(conditions) => conditions.iter().all(|c| self.condition(c, source)),
            Condition::AnyOf(conditions) => conditions.iter().any(|c| self.condition(c, source)),
            Condition::Not(condition) => !self.condition(condition, source),
            Condition::AnyGraveyardAtLeast { count } if self.input.arrival().is_some() => {
                [PlayerId(0), PlayerId(1)]
                    .into_iter()
                    .any(|seat| self.input.zone_size(ZoneType::Graveyard, seat) >= *count)
            }
            Condition::AttackedThisTurn(predicate) if !predicate.is_default() => {
                let turn = &self.input.game().state.turn;
                turn.active_player == self.controller_of(source)
                    && turn
                        .attacks_this_turn
                        .iter()
                        .any(|&(object, _)| self.matches_history_object(object, predicate, source))
            }
            Condition::AttackedThisCombat(predicate) => {
                let game = self.input.game();
                game.state.turn.active_player == self.controller_of(source)
                    && game.state.combat.as_ref().is_some_and(|combat| {
                        combat
                            .attacked
                            .iter()
                            .any(|&object| self.matches_history_object(object, predicate, source))
                    })
            }
            Condition::AttackingYou(predicate) => {
                let controller = self.controller_of(source);
                self.input
                    .game()
                    .state
                    .combat
                    .as_ref()
                    .is_some_and(|combat| {
                        combat.attack_targets.iter().any(|&(id, defender)| {
                            defender == Some(AttackTarget::Player(controller))
                                && self.get(id).is_some()
                                && self.input.phased_in(id)
                                && self.matches(id, predicate, Some(source))
                        })
                    })
            }
            Condition::PermanentEnteredThisTurn(predicate)
                if *predicate != CardPredicate::land() =>
            {
                let controller = self.controller_of(source);
                self.input.arrival().is_some_and(|entry| {
                    entry.permanent.controller == controller
                        && self.matches(entry.id, predicate, Some(source))
                }) || self.input.game().state.turn.entered_this_turn.iter().any(
                    |&(object, entered_under)| {
                        entered_under == controller
                            && self.matches_history_object(object, predicate, source)
                    },
                )
            }
            Condition::PermanentEnteredThisTurn(_)
                if self.input.arrival().is_some_and(|entry| {
                    entry.permanent.controller == self.controller_of(source)
                        && entry
                            .entry_modifications
                            .as_ref()
                            .map_or(entry.record.types.is_land(), |modifications| {
                                modifications.is_land(entry.record.types.is_land())
                            })
                }) =>
            {
                true
            }
            // All other static conditions read state, not characteristics.
            _ => self.input.game().layer_state_condition(
                condition,
                self.controller_of(source),
                source.object,
            ),
        }
    }

    fn matches_history_object(
        &self,
        object: ObjectId,
        predicate: &CardPredicate,
        source: NodeSource,
    ) -> bool {
        let game = self.input.game();
        if let Some(id) = game.state.permanent_of(object) {
            return self.get(id).is_some() && self.matches(id, predicate, Some(source));
        }
        game.object_lki(object).is_some_and(|lki| {
            matches_departure(
                lki,
                predicate,
                self.predicate_source(predicate, Some(source)),
                game.state.turn.turn_number,
            )
        })
    }

    fn predicate_source(
        &self,
        predicate: &CardPredicate,
        source: Option<NodeSource>,
    ) -> Option<PredicateSource<'_>> {
        if let Some(id) = source.and_then(|source| source.permanent) {
            return predicate.reads_source().then(|| PredicateSource {
                name: &self.view(id).name,
                chosen: self.input.permanent(id).chosen.as_deref(),
                exiled_name: None,
                exiled_card_types: None,
                legendary_name_you_control: None,
                power: None,
                controller: Some(self.controller(id)),
                object: source.map(|source| source.object),
            });
        }
        let asker = Asker::if_present(source.map(|source| source.object));
        self.input
            .game()
            .object_predicate_source(asker, predicate, |id| self.get(id).map(|_| self.view(id)))
    }

    fn matches(
        &self,
        id: PermanentId,
        predicate: &CardPredicate,
        source: Option<NodeSource>,
    ) -> bool {
        self.matches_in_layer(id, &self.layer_predicate(predicate, source))
    }

    fn layer_predicate<'a>(
        &'a self,
        predicate: &'a CardPredicate,
        source: Option<NodeSource>,
    ) -> LayerPredicate<'a> {
        LayerPredicate {
            predicate,
            source: self.predicate_source(predicate, source),
            reads_abilities: predicate.reads_abilities(),
            reads_modified: predicate.reads_modified(),
            reads_equipped: predicate.reads_equipped(),
        }
    }

    fn matches_in_layer(&self, id: PermanentId, query: &LayerPredicate<'_>) -> bool {
        let view = self.view(id);
        let subject = match self.input.entry(id) {
            Some(entry) => Some(entry.predicate_view(view)),
            None => live_predicate_view(self.input.game(), id, view),
        };
        subject.is_some_and(|mut view| {
            if query.reads_abilities {
                view.statics_present = Some(!self.statics(id).is_empty());
            }
            if query.reads_modified {
                // Read attachments' in-progress views: a live query would
                // re-enter this evaluation (CR 613.8).
                let game = self.input.game();
                let host = self.controller(id);
                view.modified = Some(
                    !self.input.permanent(id).counters.is_empty()
                        || self.has_attachments
                            && game.attachments(id).any(|attachment| {
                                let attached = self.view(attachment);
                                attached.subtypes.iter().any(|s| s == "Equipment")
                                    || (attached.subtypes.iter().any(|s| s == "Aura")
                                        && self.controller(attachment) == host)
                            }),
                );
            }
            if query.reads_equipped {
                let game = self.input.game();
                view.equipped = Some(
                    self.has_attachments
                        && game.attachments(id).any(|attachment| {
                            self.view(attachment)
                                .subtypes
                                .iter()
                                .any(|s| s == "Equipment")
                        }),
                );
            }
            view.matches(query.predicate, query.source.as_ref())
        })
    }
    fn apply(
        &mut self,
        node: &EvalNode,
        instructions: &[Instruction],
        mut granted: Option<&mut Vec<DynamicNode>>,
    ) {
        #[derive(Clone, Copy)]
        enum NodeParts<'a> {
            Plan(&'a [(Layer, Operation)]),
            Resolved(&'a Operation<i32>),
        }

        let (ctx, parts) = match node {
            EvalNode::Seed {
                slot, node_index, ..
            } => {
                let seed = self.seeds[*slot as usize].as_ref().unwrap();
                let node = &seed.nodes[*node_index as usize];
                (
                    NodeContext {
                        origin: AbilityOrigin::Own,
                        source: node.source,
                        key: &node.key,
                        timestamp: seed.timestamp.effective,
                        is_static: true,
                    },
                    NodeParts::Plan(&node.plan.parts),
                )
            }
            EvalNode::Dynamic(d) => {
                let (is_static, parts) = match &d.kind {
                    DynamicNodeKind::Granted { plan, .. } => (true, NodeParts::Plan(&plan.parts)),
                    DynamicNodeKind::Resolved { operation, .. } => {
                        (false, NodeParts::Resolved(operation))
                    }
                };
                (
                    NodeContext {
                        origin: d.origin,
                        source: d.source,
                        key: &d.key,
                        timestamp: d.timestamp.effective,
                        is_static,
                    },
                    parts,
                )
            }
        };
        for (ordinal, &instruction) in instructions.iter().enumerate() {
            if let ResolvedValue::Control(controller) = instruction.value {
                self.objects[instruction.target.0]
                    .as_mut()
                    .unwrap()
                    .controller = controller;
                continue;
            }
            match parts {
                NodeParts::Plan(parts) => self.apply_operation(
                    ctx,
                    instruction,
                    ordinal,
                    &parts[instruction.part].1,
                    granted.as_deref_mut(),
                ),
                NodeParts::Resolved(operation) => self.apply_operation(
                    ctx,
                    instruction,
                    ordinal,
                    operation,
                    granted.as_deref_mut(),
                ),
            }
        }
    }

    fn for_each_ability_donor(
        &self,
        from: InheritedAbilitySource,
        source: NodeSource,
        controller: PlayerId,
        mut visit: impl FnMut(ZoneType, ObjectId),
    ) {
        let game = self.input.game();
        match from {
            InheritedAbilitySource::ExiledWithSource => {
                // An entering appearance has no exile links from its prior zone (CR 400.7).
                if source
                    .permanent
                    .is_some_and(|id| self.input.entry(id).is_some())
                {
                    return;
                }
                let linked = crate::state::ability::LinkedAbilitySource {
                    creator: source.object,
                    set: game.printed_ability_set(source.object),
                };
                for donor in game.state.exiled_with(linked) {
                    visit(ZoneType::Exile, donor);
                }
            }
            InheritedAbilitySource::Graveyard(whose) => {
                for seat in [PlayerId(0), PlayerId(1)] {
                    if whose.includes(controller, seat) {
                        for card in game.state.zone_cards(ZoneType::Graveyard, seat) {
                            visit(ZoneType::Graveyard, game.state.object_of(card));
                        }
                    }
                }
            }
        }
    }

    fn apply_operation<N>(
        &mut self,
        ctx: NodeContext<'_>,
        instruction: Instruction,
        ordinal: usize,
        operation: &Operation<N>,
        granted: Option<&mut Vec<DynamicNode>>,
    ) {
        let id = instruction.target;
        let value = instruction.value;
        let origin = if Some(id) == ctx.source.permanent {
            ctx.origin
        } else if let Some(permanent) = ctx.source.permanent {
            AbilityOrigin::Permanent(permanent)
        } else {
            AbilityOrigin::Object(ctx.source.object)
        };
        let grantor = ctx.source.permanent;
        let static_slot = ctx
            .is_static
            .then_some(ctx.key.as_slice()[1])
            .filter(|&slot| slot != usize::MAX);
        let key = GrantKey::new(grantor, ctx.timestamp, static_slot);
        // What every ability `key` grants carries, except an attachment's.
        let grant = AbilityGrant {
            key,
            attachment: None,
        };
        let acquire = |ability: EffectiveActivation| EffectiveActivation {
            acquired: Some(grant),
            ..ability
        };
        match operation {
            Operation::LandType { subtype, strips } => {
                if !self.view(id).is_land() {
                    return;
                }
                {
                    let details = self.view_mut(id).details_mut();
                    // CR 305.7: it loses its old land types, basic or not.
                    details.subtypes.retain(|s| !is_land_type(s));
                    details.added_subtypes.retain(|s| !is_land_type(s));
                    details.subtypes.push(subtype.clone());
                    details.added_subtypes.push(subtype.clone());
                }
                if *strips {
                    self.lose_all_abilities(id);
                }
                self.view_mut(id).details_mut().activated_abilities.extend(
                    intrinsic_mana_ability(|name| name == subtype)
                        .map(|ability| acquire(EffectiveActivation::printed(0, ability))),
                );
                self.object_mut(id).dirty |= DIRTY_TYPES | DIRTY_ACTIVATIONS;
            }
            Operation::Inherit => {
                let Some(donor) = self.input.game().inherited_definition_id(id) else {
                    return;
                };
                let Some(definition) =
                    crate::cards::content_pack::default_content_pack().definition(donor)
                else {
                    return;
                };
                let has_activated = !definition.activated_abilities.is_empty();
                let details = self.view_mut(id).details_mut();
                details
                    .activated_abilities
                    .extend(slotted(&definition.activated_abilities).map(acquire));
                details.triggered_abilities.extend(
                    definition
                        .abilities
                        .iter()
                        .cloned()
                        .enumerate()
                        // The donor's definition index joins its catalog row.
                        .map(|(slot, ability)| EffectiveTrigger {
                            inherited_from: Some(donor),
                            origin,
                            acquired: Some(grant),
                            ..EffectiveTrigger::printed(slot, ability)
                        }),
                );
                if has_activated {
                    self.object_mut(id).dirty |= DIRTY_ACTIVATIONS;
                }
            }
            Operation::InheritedActivated { source, predicate } => {
                let game = self.input.game();
                // Fixed mana abilities are activated abilities too (CR 605.1a).
                let (mut activated, mut mana) = (Vec::new(), Vec::new());
                {
                    let matches = game.off_battlefield_matcher(
                        predicate,
                        self.predicate_source(predicate, Some(ctx.source)),
                        self.global_added_colors,
                        |object| self.card_pt(object),
                    );
                    self.for_each_ability_donor(
                        *source,
                        ctx.source,
                        self.controller(id),
                        |zone, donor| {
                            if !matches(donor)
                                || game
                                    .state
                                    .card_of(donor)
                                    .is_some_and(|card| self.input.departed_zone(zone, card))
                            {
                                return;
                            }
                            let face = &game.state[donor];
                            let set = Some(AbilityGrant {
                                key: key.donated_by(donor),
                                attachment: None,
                            });
                            // Abilities that function only from another zone do
                            // nothing on the battlefield (CR 113.6).
                            activated.extend(
                                shown_activations(face)
                                    .into_iter()
                                    .filter(|ability| ability.zone == ActivationZone::Battlefield)
                                    .map(|mut ability| {
                                        ability.acquired = set;
                                        ability
                                    }),
                            );
                            mana.extend(face.mana_abilities.iter().cloned());
                        },
                    );
                }
                if !activated.is_empty() || !mana.is_empty() {
                    let details = self.view_mut(id).details_mut();
                    details.activated_abilities.extend(activated);
                    details.mana_abilities.extend(mana);
                    self.object_mut(id).dirty |= DIRTY_ACTIVATIONS;
                }
            }
            Operation::AttachedActivated { ability, .. }
            | Operation::Modify(Modification::GrantActivated(ability)) => {
                let attachment = match operation {
                    Operation::AttachedActivated { index, .. } => Some(AttachedGrant {
                        grantor: ctx.source.object,
                        index: *index,
                    }),
                    _ => None,
                };
                let details = self.view_mut(id).details_mut();
                let slot = next_slot(
                    details.activated_abilities.iter().map(|held| held.acquired),
                    key,
                );
                details.activated_abilities.push(EffectiveActivation {
                    acquired: Some(AbilityGrant { key, attachment }),
                    ..EffectiveActivation::printed(slot, (**ability).clone())
                });
                self.object_mut(id).dirty |= DIRTY_ACTIVATIONS;
            }
            Operation::CatalogTrigger(ability) => {
                push_granted_trigger(
                    &mut self.view_mut(id).details_mut().triggered_abilities,
                    origin,
                    grant,
                    (**ability).clone(),
                    false,
                );
            }
            Operation::Modify(modification) => match modification {
                Modification::StateBasedActionDoesntApply(action) => {
                    if !self.view(id).exempt_sbas.contains(*action) {
                        self.view_mut(id).exempt_sbas.insert(*action);
                    }
                }
                Modification::SetName(name) => {
                    let view = self.view_mut(id);
                    view.name_set = true;
                    if view.name != *name {
                        view.details_mut().name = name.clone();
                    }
                }
                Modification::AllCreatureTypes => {
                    // A later grant of every type overrides an earlier set list.
                    let view = self.view(id);
                    if view.creature_types_set || !view.creature_types.is_all() {
                        let view = self.view_mut(id);
                        view.creature_types_set = false;
                        if !view.creature_types.is_all() {
                            view.details_mut().creature_types = CreatureTypes::All;
                            self.object_mut(id).dirty |= DIRTY_TYPES;
                        }
                    }
                }
                Modification::SetCreatureTypes(types) => {
                    let view = self.view_mut(id);
                    view.creature_types_set = true;
                    let details = view.details_mut();
                    details.creature_types = CreatureTypes::default();
                    details.subtypes.retain(|s| !is_creature_type(s));
                    details.subtypes.extend(types.iter().cloned());
                    details.added_subtypes.retain(|s| !is_creature_type(s));
                    self.object_mut(id).dirty |= DIRTY_TYPES;
                }
                Modification::LoseLandTypes => {
                    if self.view(id).subtypes.iter().any(|s| is_land_type(s)) {
                        let details = self.view_mut(id).details_mut();
                        details.subtypes.retain(|s| !is_land_type(s));
                        details.added_subtypes.retain(|s| !is_land_type(s));
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::AddSubtypes(types) => {
                    let view = self.view(id);
                    let gained = if view.is_land() {
                        intrinsic_mana_ability(|name| {
                            types.iter().any(|subtype| subtype == name)
                                && !view.subtypes.iter().any(|subtype| subtype == name)
                        })
                        .map(|ability| acquire(EffectiveActivation::printed(0, ability)))
                    } else {
                        None
                    };
                    let any_new = types.iter().any(|subtype| !view.subtypes.contains(subtype));
                    if gained.is_some() || any_new {
                        let details = self.view_mut(id).details_mut();
                        details.activated_abilities.extend(gained);
                        for subtype in types {
                            if !details.subtypes.contains(subtype) {
                                details.subtypes.push(subtype.clone());
                                details.added_subtypes.push(subtype.clone());
                            }
                        }
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::AddTypes(types) => {
                    if types.iter().any(|t| !self.view(id).types.types.contains(t)) {
                        self.view_mut(id).types.types.extend(types.iter().copied());
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::RemoveTypes(types) => {
                    if types.iter().any(|t| self.view(id).types.types.contains(t)) {
                        let view = self.view_mut(id);
                        for t in types {
                            view.types.types.remove(t);
                        }
                        let lost_creature = types.contains(&CardType::Creature)
                            && !view.types.types.contains(&CardType::Kindred);
                        if lost_creature {
                            view.creature_types_set |= view.creature_types.is_all()
                                || view.subtypes.iter().any(|s| is_creature_type(s));
                            view.details_mut().creature_types = CreatureTypes::default();
                        }
                        // CR 205.3d: a subtype goes with the type whose list it is on,
                        // unless a remaining type shares that list.
                        let remaining: Vec<CardType> = view.types.types.iter().copied().collect();
                        let keeps = |subtype: &String| {
                            !types.iter().any(|t| subtype_corresponds_to(subtype, *t))
                                || remaining
                                    .iter()
                                    .any(|t| subtype_corresponds_to(subtype, *t))
                        };
                        let details = view.details_mut();
                        details.subtypes.retain(keeps);
                        details.added_subtypes.retain(keeps);
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::SetTypes { types, subtypes } => {
                    // CR 205.1a, 205.3d: a subtype survives while it
                    // corresponds to a remaining type and the effect sets
                    // no subtype of its kind (a basic land imprisoned as a
                    // land stays a Forest; a Citizen loses other creature
                    // types).
                    let view = self.view_mut(id);
                    let keeps = |subtype: &String| {
                        types.iter().any(|t| subtype_corresponds_to(subtype, *t))
                            && !subtypes
                                .iter()
                                .any(|set| subtype_category(set) == subtype_category(subtype))
                    };
                    let sets_creature_types = subtypes.iter().any(|s| is_creature_type(s));
                    if !(types.contains(&CardType::Creature) || types.contains(&CardType::Kindred))
                        || sets_creature_types
                    {
                        view.creature_types_set |= sets_creature_types
                            || view.creature_types.is_all()
                            || view.subtypes.iter().any(|s| is_creature_type(s));
                        view.details_mut().creature_types = CreatureTypes::default();
                    }
                    view.types.types = types.iter().copied().collect();
                    let details = view.details_mut();
                    details.subtypes.retain(keeps);
                    details.added_subtypes.retain(keeps);
                    for subtype in subtypes {
                        if !details.subtypes.contains(subtype) {
                            details.subtypes.push(subtype.clone());
                            if !is_creature_type(subtype) {
                                details.added_subtypes.push(subtype.clone());
                            }
                        }
                    }
                    self.object_mut(id).dirty |= DIRTY_TYPES;
                }
                Modification::BecomeCreature => {
                    if !self.view(id).types.types.contains(&CardType::Creature) {
                        self.view_mut(id).types.types.insert(CardType::Creature);
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::Nonlegendary => {
                    if self.view(id).is_legendary {
                        self.view_mut(id).is_legendary = false;
                    }
                }
                Modification::Legendary => {
                    if !self.view(id).is_legendary {
                        self.view_mut(id).is_legendary = true;
                    }
                }
                // Resolved from the source's choice before it reaches a
                // layer; an unresolved one changes nothing.
                Modification::SetChosenColor
                | Modification::AddChosenColor
                | Modification::AddChosenCreatureType => {}
                Modification::SetColors(colors) => {
                    if self.view(id).colors != *colors {
                        self.view_mut(id).details_mut().colors = colors.clone();
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::AddColors(colors) => {
                    if colors.iter().any(|c| !self.view(id).colors.contains(c)) {
                        self.view_mut(id).details_mut().colors.extend(colors);
                        self.object_mut(id).dirty |= DIRTY_TYPES;
                    }
                }
                Modification::AddKeywords(keywords) => {
                    let view = self.view(id);
                    let new_keywords = keywords.without(view.keywords);
                    let clears_grant = origin == AbilityOrigin::Own
                        && view
                            .keyword_grants
                            .iter()
                            .any(|(keyword, _)| keywords.has(*keyword));
                    if new_keywords != Keywords::default() || clears_grant {
                        let view = self.view_mut(id);
                        if origin != AbilityOrigin::Own {
                            view.keyword_grants
                                .extend(new_keywords.iter().map(|keyword| (keyword, origin)));
                        } else {
                            view.keyword_grants
                                .retain(|(keyword, _)| !keywords.has(*keyword));
                        }
                        view.keywords = view.keywords.union(*keywords);
                    }
                }
                Modification::LoseKeywords(keywords) => {
                    {
                        let view = self.view(id);
                        let remaining = view.keywords.without(*keywords);
                        let clears_grant = view
                            .keyword_grants
                            .iter()
                            .any(|(keyword, _)| keywords.has(*keyword));
                        if remaining != view.keywords || clears_grant {
                            let view = self.view_mut(id);
                            view.keyword_grants
                                .retain(|(keyword, _)| !keywords.has(*keyword));
                            view.keywords = remaining;
                        }
                    }
                    if keywords.has(Keyword::Hexproof)
                        && self
                            .statics(id)
                            .iter()
                            .any(|entry| matches!(entry.ability, StaticAbility::HexproofFrom(_)))
                    {
                        self.statics_mut(id).retain(|entry| {
                            !matches!(entry.ability, StaticAbility::HexproofFrom(_))
                        });
                        self.object_mut(id).dirty |= DIRTY_STATICS;
                    }
                }
                Modification::LoseNonManaAbilities => {
                    self.lose_nonmana_abilities(id);
                }
                Modification::LoseAllAbilities => {
                    self.lose_all_abilities(id);
                }
                Modification::Firebending(n) => {
                    let view = self.view_mut(id);
                    view.firebending = view.firebending.saturating_add(*n);
                    push_granted_trigger(
                        &mut view.details_mut().triggered_abilities,
                        origin,
                        grant,
                        Ability::firebending(*n),
                        true,
                    );
                }
                Modification::GrantTriggered(ability) => {
                    push_granted_trigger(
                        &mut self.view_mut(id).details_mut().triggered_abilities,
                        origin,
                        grant,
                        (**ability).clone(),
                        true,
                    );
                }
                Modification::GrantStatic(ability) => {
                    self.object_mut(id).dirty |= DIRTY_STATICS;
                    let details = self.view_mut(id).details_mut();
                    if let StaticAbility::Ward(cost) = ability.as_ref() {
                        details.ward = Some(cost.clone());
                    }
                    for trigger in ability.keyword_triggers() {
                        push_granted_trigger(
                            &mut details.triggered_abilities,
                            origin,
                            grant,
                            trigger,
                            true,
                        );
                    }
                    let key = ctx.key.extended(id.0, ordinal);
                    let entry = StaticEntry {
                        origin,
                        key,
                        ability: (**ability).clone(),
                    };
                    if let Some(granted) = granted {
                        if self.input.entry(id).is_some()
                            || self.input.game().permanent_abilities_function(id)
                        {
                            let host = self.input.permanent(id);
                            if let Some(granted_node) = build_dynamic_node(
                                NodeSource::permanent(host.object, id),
                                self.input.record(id),
                                host.chosen.as_deref(),
                                &entry,
                                EffectTimestamp::new(host.timestamp, ctx.timestamp),
                            ) {
                                granted.push(granted_node);
                            }
                        }
                    }
                    self.statics_mut(id).push(entry);
                }
                Modification::SetBasePt { .. } => {
                    let ResolvedValue::SetBasePt { power, toughness } = value else {
                        unreachable!("SetBasePt instruction carries resolved P/T");
                    };
                    let view = self.view(id);
                    let new_power = power.unwrap_or(view.power);
                    let new_toughness = toughness.unwrap_or(view.toughness);
                    if new_power != view.power || new_toughness != view.toughness {
                        let view = self.view_mut(id);
                        view.power = new_power;
                        view.toughness = new_toughness;
                    }
                }
                Modification::ModifyPt { .. } => {
                    let ResolvedValue::ModifyPt { power, toughness } = value else {
                        unreachable!("ModifyPt instruction carries resolved P/T");
                    };
                    if power != 0 || toughness != 0 {
                        let view = self.view_mut(id);
                        view.power += power;
                        view.toughness += toughness;
                    }
                }
                Modification::SwitchPt => {
                    let view = self.view(id);
                    if view.power != view.toughness {
                        let view = self.view_mut(id);
                        std::mem::swap(&mut view.power, &mut view.toughness);
                    }
                }
                Modification::Control => unreachable!("control handled above"),
                _ => unreachable!("non-layer modification in layer instruction"),
            },
            Operation::Control(_) => unreachable!("control handled above"),
        }
    }

    fn lose_nonmana_abilities(&mut self, id: PermanentId) {
        let view = self.view_mut(id);
        view.abilities_lost = true;
        view.keywords = Keywords::default();
        view.keyword_grants.clear();
        view.firebending = 0;
        if view.ward.is_some()
            || !view.triggered_abilities.is_empty()
            || view
                .activated_abilities
                .iter()
                .any(|ability| !ability.is_mana_ability())
        {
            let details = view.details_mut();
            details.ward = None;
            details
                .activated_abilities
                .retain(|ability| ability.is_mana_ability());
            details.triggered_abilities.clear();
        }
        if !self.statics(id).is_empty() {
            let object = self.object_mut(id);
            match &mut object.statics_override {
                Some(v) => v.clear(),
                None => object.statics_override = Some(Vec::new()),
            }
            object.dirty |= DIRTY_STATICS;
        }
    }

    fn lose_all_abilities(&mut self, id: PermanentId) {
        let view = self.view(id);
        if !view.mana_abilities.is_empty()
            || !view.triggered_mana_abilities.is_empty()
            || !view.activated_abilities.is_empty()
        {
            let details = self.view_mut(id).details_mut();
            details.mana_abilities.clear();
            details.triggered_mana_abilities.clear();
            details.activated_abilities.clear();
        }
        self.lose_nonmana_abilities(id);
    }
}

/// Whether a static contributes a `Layer::Ability` part (mirrors
/// `build_source_plan`; checked there in debug builds).
fn static_acts_in_layer_ability(ability: &StaticAbility) -> bool {
    match ability {
        StaticAbility::Continuous(effect) => effect
            .modifications
            .iter()
            .any(|m| layer(m) == Some(Layer::Ability)),
        StaticAbility::KeywordGrant(_)
        | StaticAbility::AttachedSetsCharacteristics(_)
        | StaticAbility::AttachedHas(_)
        | StaticAbility::TriggeredGrant(_)
        | StaticAbility::GrantsAnyColorManaAbility(_)
        | StaticAbility::HasActivatedAbilitiesOf { .. } => true,
        StaticAbility::ActivateAbilitiesAsThoughHaste(_)
        | StaticAbility::HasChosenCreatureType
        | StaticAbility::HasChosenBasicLandType
        | StaticAbility::BeginOnBattlefield
        | StaticAbility::BeginOnBattlefieldWith { .. }
        | StaticAbility::AnyNumberInDeck
        | StaticAbility::HexproofFrom(_)
        | StaticAbility::AbilitiesCantTarget(_)
        | StaticAbility::Protection(_)
        | StaticAbility::Landwalk(_)
        | StaticAbility::PlayerHas { .. }
        | StaticAbility::SpellsCantBeCountered(_)
        | StaticAbility::PlayPermission(_)
        | StaticAbility::CastSpellsAsThoughFlash { .. }
        | StaticAbility::BlockRestriction(_)
        | StaticAbility::CostModification(_)
        | StaticAbility::CantBeCountered
        | StaticAbility::CantBeCopied
        | StaticAbility::FlashIf(_)
        | StaticAbility::CastOnlyIf(_)
        | StaticAbility::Foretell(_)
        | StaticAbility::Morph(_)
        | StaticAbility::Suspend { .. }
        | StaticAbility::Ward(_)
        | StaticAbility::Vanishing(_)
        | StaticAbility::LookAtLibraryTop
        | StaticAbility::RevealLibraryTop
        | StaticAbility::Restriction(_)
        | StaticAbility::TypeGrant(_)
        | StaticAbility::CreatureRule { .. }
        | StaticAbility::AttackTax { .. }
        | StaticAbility::SuppressEntersTriggers(_)
        | StaticAbility::KeepMarkedDamage
        | StaticAbility::SetsLandType(_)
        | StaticAbility::TriggersAdditionalTime(_)
        | StaticAbility::UntapsDuringOtherUntapSteps
        | StaticAbility::MayNotUntap
        | StaticAbility::SpellsHaveAssist { .. }
        | StaticAbility::SpellsHaveCasualty { .. }
        | StaticAbility::SpellsHaveConspire { .. }
        | StaticAbility::SpellsHaveAlternative { .. }
        | StaticAbility::CardsInHandHaveMiracle { .. } => false,
    }
}

fn build_source_plan(
    object: &Object,
    chosen: Option<&ValueChoice>,
    entry: &StaticEntry,
) -> Option<SourcePlan> {
    let mut plan = SourcePlan::new();
    let mut add = |l, m| plan.parts.push((l, Operation::Modify(m)));
    match &entry.ability {
        StaticAbility::Continuous(effect) => {
            plan.scope = effect.scope.clone();
            plan.condition = effect.condition.clone();
            plan.cda = effect.characteristic_defining;
            for m in &effect.modifications {
                // A modification outside the layer system (a prohibition
                // or prevention) has no reader here; a printed static
                // spelling it would silently do nothing.
                debug_assert!(
                    layer(m).is_some(),
                    "continuous static modification {m:?} has no layer"
                );
                let m = match (m, chosen) {
                    (Modification::SetChosenColor, Some(ValueChoice::Color(c))) => {
                        Modification::SetColors([*c].into_iter().collect())
                    }
                    (Modification::SetChosenColor, _) => continue,
                    (Modification::AddChosenColor, Some(ValueChoice::Color(c))) => {
                        Modification::AddColors([*c].into_iter().collect())
                    }
                    (Modification::AddChosenColor, _) => continue,
                    (Modification::AddChosenCreatureType, Some(ValueChoice::CreatureType(t))) => {
                        Modification::AddSubtypes(vec![t.clone()])
                    }
                    (Modification::AddChosenCreatureType, _) => continue,
                    (m, _) => m.clone(),
                };
                if let Some(l) = layer(&m) {
                    let layer = if plan.cda && l == Layer::BasePower {
                        Layer::CharacteristicPower
                    } else {
                        l
                    };
                    add(layer, m);
                }
            }
        }
        StaticAbility::HasChosenCreatureType => {
            let Some(crate::state::permanent::ValueChoice::CreatureType(name)) = chosen else {
                return None;
            };
            add(Layer::Type, Modification::AddSubtypes(vec![name.clone()]));
        }
        StaticAbility::HasChosenBasicLandType => {
            let Some(crate::state::permanent::ValueChoice::BasicLandType(name)) = chosen else {
                return None;
            };
            plan.parts.push((
                Layer::Type,
                Operation::LandType {
                    subtype: name.clone(),
                    strips: false,
                },
            ));
        }
        StaticAbility::TypeGrant(g) => {
            plan.scope = g.scope.clone();
            plan.condition = g.condition.clone();
            add(Layer::Type, Modification::AddTypes(g.types.clone()));
            add(Layer::Type, Modification::AddSubtypes(g.subtypes.clone()));
        }
        StaticAbility::KeywordGrant(g) => {
            plan.scope = g.scope.clone();
            plan.condition = g.condition.clone();
            add(Layer::Ability, Modification::AddKeywords(g.keywords));
        }
        StaticAbility::SetsLandType(set) => {
            plan.scope = StaticScope::all(set.predicate.clone());
            plan.condition = set.condition.clone();
            plan.parts.push((
                Layer::Type,
                Operation::LandType {
                    subtype: set.subtype.clone(),
                    strips: true,
                },
            ));
        }
        StaticAbility::AttachedSetsCharacteristics(set) => {
            plan.scope = StaticScope::Attached;
            plan.parts = vec![
                (
                    Layer::Name,
                    Operation::Modify(Modification::SetName(set.named.clone())),
                ),
                (
                    Layer::Type,
                    Operation::Modify(Modification::SetCreatureTypes(set.creature_types.clone())),
                ),
                (
                    Layer::Ability,
                    Operation::Modify(Modification::LoseAllAbilities),
                ),
                (
                    Layer::BasePower,
                    Operation::Modify(Modification::SetBasePt {
                        power: Some(EffectValue::Fixed(set.power)),
                        toughness: Some(EffectValue::Fixed(set.toughness)),
                    }),
                ),
            ];
        }
        StaticAbility::AttachedHas(ability) => {
            plan.scope = StaticScope::Attached;
            let index = object
                .attached_grants()
                .position(|a| a == ability)
                .unwrap_or(0);
            plan.parts.push((
                Layer::Ability,
                Operation::AttachedActivated {
                    ability: Box::new(ability.clone()),
                    index,
                },
            ));
        }
        StaticAbility::TriggeredGrant(grant) => {
            plan.scope = grant.scope.clone();
            plan.parts.push((
                Layer::Ability,
                Operation::CatalogTrigger(grant.ability.clone()),
            ));
        }
        StaticAbility::GrantsAnyColorManaAbility(predicate) => {
            plan.scope = StaticScope::you_control(predicate.clone());
            add(
                Layer::Ability,
                Modification::GrantActivated(Box::new(tap_for_mana(Effect::any_color_mana()))),
            );
        }
        StaticAbility::HasActivatedAbilitiesOf { source, predicate } => {
            plan.scope = StaticScope::This;
            plan.parts.push((
                Layer::Ability,
                Operation::InheritedActivated {
                    source: *source,
                    predicate: predicate.clone(),
                },
            ));
        }
        _ => {
            debug_assert!(!static_acts_in_layer_ability(&entry.ability));
            return None;
        }
    }
    debug_assert_eq!(
        plan.parts.iter().any(|(l, _)| *l == Layer::Ability),
        static_acts_in_layer_ability(&entry.ability)
    );
    Some(plan.summarize())
}

fn build_dynamic_node(
    source: NodeSource,
    object: &Object,
    chosen: Option<&ValueChoice>,
    entry: &StaticEntry,
    timestamp: EffectTimestamp,
) -> Option<DynamicNode> {
    let plan = build_source_plan(object, chosen, entry)?;
    Some(DynamicNode {
        origin: entry.origin,
        source,
        key: entry.key.clone(),
        timestamp,
        kind: DynamicNodeKind::Granted {
            plan: Box::new(plan),
            targets: None,
        },
    })
}

impl Game {
    /// Layer evaluation only visits battlefield slots, which are always live.
    pub(super) fn live_permanent(&self, id: PermanentId) -> &Permanent {
        self.state.permanents[id].as_ref().unwrap()
    }
}

fn tap_for_mana(effect: Effect) -> ActivatedAbilityDefinition {
    ActivatedAbilityDefinition {
        costs: vec![crate::state::ability::PaymentCost::source(
            crate::state::payment::How::Tapped,
        )],
        effects: vec![effect],
        ..Default::default()
    }
}

/// CR 305.6 gives a land each basic type's intrinsic mana ability. Types gained
/// by one effect share one modal ability, the engine's form for a tap that
/// produces one chosen color; modes follow WUBRG order.
fn intrinsic_mana_ability(gained: impl Fn(&str) -> bool) -> Option<ActivatedAbilityDefinition> {
    let mut outputs: Vec<_> = BASIC_LANDS
        .iter()
        .filter(|(name, _)| gained(name))
        .map(|(_, mana)| Mana::parse(mana))
        .collect();
    match outputs.len() {
        0 => None,
        1 => Some(tap_for_mana(Effect::add_mana(outputs.remove(0)))),
        _ => Some(tap_for_mana(Effect::mana_choice(outputs))),
    }
}

/// A live permanent under `view` (an intermediate layer context or its
/// final view).
pub(super) fn matches_view(
    game: &Game,
    id: PermanentId,
    p: &CardPredicate,
    view: &Characteristics,
    source: Option<PredicateSource<'_>>,
) -> bool {
    live_predicate_view(game, id, view).is_some_and(|view| view.matches(p, source.as_ref()))
}

/// Test the tapped status a mana trigger will see. Layered characteristics
/// still come from the given board.
pub(super) fn matches_view_after_tap(
    game: &Game,
    id: PermanentId,
    p: &CardPredicate,
    view: &Characteristics,
    source: Option<PredicateSource<'_>>,
) -> bool {
    live_predicate_view(game, id, view).is_some_and(|mut view| {
        view.tapped = true;
        view.matches(p, source.as_ref())
    })
}

fn live_predicate_view<'a>(
    game: &'a Game,
    id: PermanentId,
    view: &'a Characteristics,
) -> Option<CharacteristicView<'a>> {
    let permanent = game.state.permanents[id].as_ref()?;
    let object = &game.state[permanent.object];
    Some(permanent_predicate_view(
        permanent,
        object,
        view,
        DerivedStatus::Live {
            game,
            id,
            object: permanent.object,
            view,
        },
    ))
}

fn permanent_predicate_view<'a>(
    permanent: &'a Permanent,
    object: &'a Object,
    view: &'a Characteristics,
    derived: DerivedStatus<'a>,
) -> CharacteristicView<'a> {
    CharacteristicView {
        types: &view.types,
        subtypes: &view.subtypes,
        all_creature_types: view.has_all_creature_types(),
        colors: &view.colors,
        name: &view.name,
        keywords: view.keywords,
        statics_present: None,
        equipped: None,
        modified: None,
        power: view.power,
        toughness: view.toughness,
        is_legendary: view.is_legendary,
        token: object.kind() == ObjectKind::Token,
        attacking: permanent.attacking,
        tapped: permanent.tapped,
        dealt_damage_this_turn: permanent.history.taken_this_turn(),
        derived,
        counters: &permanent.counters,
    }
}

/// The characteristics and permanent status a battlefield predicate reads,
/// borrowed from a live permanent or a departed object's last known facts.
struct CharacteristicView<'a> {
    types: &'a CardTypes,
    subtypes: &'a [String],
    all_creature_types: bool,
    colors: &'a Colors,
    name: &'a str,
    keywords: Keywords,
    /// At intermediate layers, statics live beside the view.
    statics_present: Option<bool>,
    /// At intermediate layers, attachments' subtypes live beside the view.
    equipped: Option<bool>,
    /// At intermediate layers, counters and attachments live beside the view.
    modified: Option<bool>,
    power: i32,
    toughness: i32,
    is_legendary: bool,
    token: bool,
    attacking: bool,
    tapped: bool,
    dealt_damage_this_turn: bool,
    derived: DerivedStatus<'a>,
    counters: &'a Counters,
}

/// A live permanent supplies these facts on demand. A departure recorded them.
enum DerivedStatus<'a> {
    Entering {
        entry: &'a EnteringPermanent,
        view: &'a Characteristics,
    },
    Live {
        game: &'a Game,
        id: PermanentId,
        object: ObjectId,
        view: &'a Characteristics,
    },
    Departed {
        facts: &'a BattlefieldFacts,
        turn: u32,
    },
}

impl DerivedStatus<'_> {
    fn copiable_supertypes(&self) -> &[String] {
        match self {
            Self::Entering { entry, .. } => &entry.record.supertypes,
            Self::Live { game, object, .. } => &game.copiable_printed(*object).supertypes,
            Self::Departed { facts, .. } => &facts.supertypes,
        }
    }

    fn has_abilities(&self, statics_present: Option<bool>) -> bool {
        match self {
            Self::Live {
                game, object, view, ..
            } => view.has_abilities(statics_present, &game.state[*object]),
            Self::Entering { entry, view } => view.has_abilities(statics_present, &entry.record),
            Self::Departed { facts, .. } => !facts.has_no_abilities,
        }
    }

    fn mana_value(&self) -> u8 {
        match self {
            Self::Live { game, object, .. } => game.object_mana_value(*object),
            Self::Entering { entry, .. } => entry.mana_value,
            Self::Departed { facts, .. } => facts.mana_value,
        }
    }

    fn mana_cost(&self) -> Option<&ManaCost> {
        match self {
            Self::Entering { entry, .. } => entry.record.mana_cost.as_ref(),
            Self::Live { game, object, .. } => game.copiable_printed(*object).mana_cost.as_ref(),
            // The departed ManaSymbols property reads zero.
            Self::Departed { .. } => None,
        }
    }

    fn modified(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.permanent_modified(*id),
            Self::Departed { facts, .. } => facts.modified,
            Self::Entering { .. } => false,
        }
    }

    fn equipped(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.permanent_equipped(*id),
            // No departed reader needs attachments; LKI omits them.
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    fn in_combat(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.permanent_in_combat(*id),
            Self::Entering { .. } => false,
            Self::Departed { facts, .. } => facts.in_combat,
        }
    }

    fn blocking(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.is_blocking_creature(*id),
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    fn blocked(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.is_blocked_attacker(*id),
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    fn attacking_alone(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.is_attacking_alone(*id),
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    /// Whether `by` put a `kind` counter on the permanent this turn.
    fn counter_put_by(&self, by: PlayerId, kind: crate::state::permanent::CounterKind) -> bool {
        match self {
            Self::Live { game, object, .. } => {
                game.state.turn.put_counter_on(by, *object, Some(kind))
            }
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    /// Whether the permanent crewed `vehicle` this turn; departed and
    /// entering objects never did.
    fn crewed_vehicle(&self, vehicle: ObjectId) -> bool {
        match self {
            Self::Live { game, object, .. } => game.state.turn.crewed_by(*object, vehicle),
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    /// Whether the live permanent dealt damage this turn; departed objects
    /// never match.
    fn has_dealt_damage_this_turn(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game.live_permanent(*id).history.dealt_this_turn(),
            Self::Entering { .. } | Self::Departed { .. } => false,
        }
    }

    /// The keyword whose cost paid for the cast that made this permanent.
    fn cast_with(&self) -> Option<PlayKeyword> {
        let spell = match self {
            Self::Live { game, id, .. } => game.live_permanent(*id).spell_entry.as_ref(),
            Self::Entering { entry, .. } => entry.permanent.spell_entry.as_ref(),
            // A departure does not record it; no card asks yet.
            Self::Departed { .. } => return None,
        };
        spell?.payment.as_ref()?.cast_keyword()
    }

    fn entered_this_turn(&self) -> bool {
        match self {
            Self::Live { game, id, .. } => game
                .live_permanent(*id)
                .entered_this_turn(game.state.turn.turn_number),
            Self::Entering { entry, .. } => entry.permanent.entry_turn != 0,
            Self::Departed { facts, turn } => facts.entered_this_turn(*turn),
        }
    }
}

/// A departed object's predicate match against its last battlefield
/// characteristics (CR 603.10a).
pub(super) fn matches_departure(
    lki: &PermanentLki,
    p: &CardPredicate,
    source: Option<PredicateSource<'_>>,
    turn: u32,
) -> bool {
    let facts = &lki.battlefield;
    CharacteristicView {
        types: &facts.types,
        subtypes: &facts.subtypes,
        all_creature_types: lki.creature_types.is_all(),
        colors: &facts.colors,
        name: &facts.name,
        keywords: lki.keywords,
        statics_present: None,
        equipped: None,
        modified: None,
        power: lki.power,
        toughness: lki.toughness,
        is_legendary: facts.is_legendary,
        token: facts.token,
        attacking: facts.attacking,
        tapped: facts.tapped,
        dealt_damage_this_turn: lki.dealt_damage_this_turn,
        derived: DerivedStatus::Departed { facts, turn },
        counters: &lki.counters,
    }
    .matches(p, source.as_ref())
}

impl CharacteristicView<'_> {
    fn has_subtype(&self, subtype: &str) -> bool {
        self.subtypes.iter().any(|s| s == subtype)
            || (self.all_creature_types && is_creature_type(subtype))
    }

    fn matches(&self, p: &CardPredicate, source: Option<&PredicateSource<'_>>) -> bool {
        p.matches(source, |p| {
            // A permanent is on the battlefield, never a graveyard card.
            !p.from_battlefield_this_turn
                && !p.put_into_graveyard_this_turn
                && !p.discarded_this_turn
                && !p.warped
                && p.accepts_name(self.name)
                && p.keyword.is_none_or(|k| self.keywords.has(k))
                && p.play_keyword.is_none()
                && p.cast_with
                    .is_none_or(|k| self.derived.cast_with() == Some(k))
                && (!p.no_abilities || !self.derived.has_abilities(self.statics_present))
                && match p.counters {
                    crate::state::predicate::CounterPresence::Unconstrained => true,
                    crate::state::predicate::CounterPresence::Absent => self.counters.is_empty(),
                    crate::state::predicate::CounterPresence::Present => !self.counters.is_empty(),
                }
                && (!p.in_combat || self.derived.in_combat())
                && (!p.attacking_alone || self.derived.attacking_alone())
                && (!p.blocking || self.derived.blocking())
                && (!p.blocked || self.derived.blocked())
                && (!p.equipped || self.equipped.unwrap_or_else(|| self.derived.equipped()))
                && (!p.modified || self.modified.unwrap_or_else(|| self.derived.modified()))
                && p.with_counter
                    .is_none_or(|kind| self.counters.get(kind) > 0)
                && (!p.attacking || self.attacking)
                && (!p.attacked_this_turn
                    || matches!(self.derived, DerivedStatus::Live { game, object, .. }
                    if game.state.turn.attack_count(object) > 0))
                && (!p.tapped || self.tapped)
                && (!p.dealt_damage_this_turn || self.dealt_damage_this_turn)
                && (!p.has_dealt_damage_this_turn || self.derived.has_dealt_damage_this_turn())
                && p.counter_put_by_you_this_turn.is_none_or(|kind| {
                    source
                        .and_then(|source| source.controller)
                        .is_some_and(|you| self.derived.counter_put_by(you, kind))
                })
                && (!p.crewed_source_this_turn
                    || source
                        .and_then(|source| source.object)
                        .is_some_and(|vehicle| self.derived.crewed_vehicle(vehicle)))
                && (!p.entered_this_turn || self.derived.entered_this_turn())
                && (!p.token || self.token)
                && p.supertype.as_ref().is_none_or(|s| {
                    if s.eq_ignore_ascii_case("legendary") {
                        self.is_legendary
                    } else {
                        self.derived
                            .copiable_supertypes()
                            .iter()
                            .any(|t| t.eq_ignore_ascii_case(s))
                    }
                })
                && p.matches_card_types(|t| self.types.types.contains(&t))
                && p.subtype.as_ref().is_none_or(|s| self.has_subtype(s))
                && (p.subtypes_any.is_empty() || p.subtypes_any.iter().any(|s| self.has_subtype(s)))
                && (p.colors_any.is_empty() || p.colors_any.iter().any(|c| self.colors.contains(c)))
                && p.min_colors
                    .is_none_or(|min| self.colors.len() >= usize::from(min))
                && p.matches_mana_symbols(|| self.derived.mana_cost())
                && p.min_power.is_none_or(|min| self.power >= min)
                && p.min_toughness
                    .is_none_or(|min| self.toughness >= i32::from(min))
                && p.max_power.is_none_or(|max| self.power <= max)
                && p.max_toughness
                    .is_none_or(|max| self.toughness <= i32::from(max))
                && (!p.toughness_greater_than_power || self.toughness > self.power)
                && p.max_power_plus_toughness
                    .is_none_or(|max| self.power + self.toughness <= i32::from(max))
                && (!p.even_mana_value && p.min_mana_value.is_none() && p.max_mana_value.is_none()
                    || {
                        let mana_value = self.derived.mana_value();
                        p.min_mana_value.is_none_or(|min| mana_value >= min)
                            && p.max_mana_value.is_none_or(|max| mana_value <= max)
                            && (!p.even_mana_value || mana_value.is_multiple_of(2))
                    })
                && p.matches_source_relation(
                    source,
                    self.name,
                    |c| self.colors.contains(&c),
                    |s| self.has_subtype(s),
                    |t| self.types.types.contains(&t),
                    || self.derived.mana_value(),
                    || self.power,
                )
        })
    }
}

#[cfg(test)]
#[test]
fn effect_value_respects_layer_bindings() {
    use crate::flow::value::{assert_read_availability, read_value};
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    let controller = PlayerId(0);
    let deck = BTreeMap::from([("Mountain".into(), 40)]);
    let game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        622,
        false,
    );
    let object = game.state.zones.zone_objects(ZoneType::Library, controller)[0];
    let eval = Eval {
        input: &game,
        targets: &[],
        seeds: &[],
        objects: Vec::new(),
        owned_views: Vec::new(),
        live: &[],
        has_attachments: false,
        reads: StateReads::default(),
        global_added_colors: 0,
    };
    let env = LayerValueEnv {
        eval: &eval,
        source: Some(NodeSource::command(object)),
        affected: Some(object),
        controller,
        counts: None,
    };
    assert_read_availability(&env, ValueNeeds::SOURCE.union(ValueNeeds::AFFECTED));
    assert_eq!(read_value(&env, &ObjectSelector::Affected.count()), Some(1));
    assert_eq!(read_value(&env, &ObjectSelector::Triggering.count()), None);
}

#[cfg(test)]
#[test]
fn hoisted_and_affected_pt_statics_preserve_per_target_characteristics() {
    use crate::state::player::PlayerConfig;
    use std::collections::BTreeMap;

    let player = PlayerId(0);
    let deck = BTreeMap::from([
        ("Cid, Timeless Artificer".into(), 4),
        ("Diligent Zookeeper".into(), 4),
        ("Scorpion Sentinel".into(), 4),
        ("Toxrill, the Corrosive".into(), 4),
        ("Gray Ogre".into(), 4),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        710,
        true,
    );
    game.keep_opening_hands();
    game.scenario_clear_hand(player);

    // 1 Cid on board + 2 Cids in graveyard => +3/+3 to Artifact creatures you control.
    game.scenario_force_battlefield(player, "Cid, Timeless Artificer", true)
        .unwrap();
    let library_cids: Vec<_> = game
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .iter()
        .copied()
        .filter(|&object| game.state[object].name == "Cid, Timeless Artificer")
        .take(2)
        .collect();
    assert_eq!(library_cids.len(), 2);
    for object in library_cids {
        game.state.place_object(object, player, ZoneType::Graveyard);
    }
    // Diligent Zookeeper reads `ObjectSelector::Affected` (distinct creature types).
    game.scenario_force_battlefield(player, "Diligent Zookeeper", true)
        .unwrap();

    let sentinel_a = game
        .scenario_force_battlefield(player, "Scorpion Sentinel", true)
        .unwrap();
    let sentinel_b = game
        .scenario_force_battlefield(player, "Scorpion Sentinel", true)
        .unwrap();
    let toxrill = game
        .scenario_force_battlefield(player, "Toxrill, the Corrosive", true)
        .unwrap();
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();

    // Scorpion Sentinel (1/4 Robot Scorpion, 2 types): +3/+3 (Cid) + +2/+2 (Zookeeper) = 6/9.
    assert_eq!(game.characteristics(sentinel_a).pt(), (6, 9));
    assert_eq!(game.characteristics(sentinel_b).pt(), (6, 9));
    // Toxrill (7/7 Slug Horror, 2 types): +0/+0 (Cid) + +2/+2 (Zookeeper) = 9/9.
    assert_eq!(game.characteristics(toxrill).pt(), (9, 9));
    // Gray Ogre (2/2 Ogre, 1 type): +0/+0 (Cid) + +1/+1 (Zookeeper) = 3/3.
    assert_eq!(game.characteristics(ogre).pt(), (3, 3));
}

#[cfg(test)]
#[test]
fn prepared_subtype_scope_matches_exact_names_and_keeps_other_restrictions() {
    use crate::state::subtype::subtypes;

    // Exercise short keys, long names, duplicates, and collisions in real subtype lists.
    let names: Vec<String> = subtypes()
        .step_by(2)
        .chain(["Rat", "Squirrel", "Rat", "Time Lord"])
        .map(str::to_owned)
        .collect();
    let predicate = CardPredicate {
        subtypes_any: names.clone(),
        ..CardPredicate::creature()
    };
    let mut scope = StaticScope::all(predicate.clone());
    let types = CreatureSubtypeMatch::prepare(&mut scope).unwrap();
    assert!(types.includes_creature_type);
    for name in subtypes().chain(["", "rat", "Rat\0", "Squirreł", "Time Lords"]) {
        assert_eq!(
            types.contains(name),
            names.iter().any(|s| s == name),
            "{name:?}"
        );
    }

    let mut restricted = StaticScope::all(CardPredicate {
        tapped: true,
        ..predicate
    });
    let original = restricted.clone();
    assert!(CreatureSubtypeMatch::prepare(&mut restricted).is_none());
    assert_eq!(restricted, original);

    let noncreature = CreatureSubtypeMatch::new(&["Food".into(), "Equipment".into()]);
    assert!(!noncreature.includes_creature_type);
    assert!(noncreature.contains("Equipment"));
}

#[cfg(test)]
#[test]
fn ability_writes_separate_loss_from_grants() {
    use crate::state::card::StaticAbility;

    let lose = Operation::<EffectValue>::Modify(Modification::LoseAllAbilities);
    assert_eq!(lose.writes() & ABILITY_LOSS, ABILITY_LOSS);
    let strip = Operation::<EffectValue>::LandType {
        subtype: "Swamp".into(),
        strips: true,
    };
    assert_eq!(strip.writes() & ABILITY_LOSS, ABILITY_LOSS);

    let grant_static = Operation::<EffectValue>::Modify(Modification::GrantStatic(Box::new(
        StaticAbility::CantBeCountered,
    )));
    assert_eq!(grant_static.writes() & ABILITY_LOSS, 0);
    assert!(!grant_static.grants_same_layer_static());
    let same_layer = Operation::<EffectValue>::Modify(Modification::GrantStatic(Box::new(
        StaticAbility::KeywordGrant(crate::state::card::StaticKeywordGrant {
            scope: StaticScope::This,
            condition: None,
            keywords: Default::default(),
        }),
    )));
    assert!(same_layer.grants_same_layer_static());

    // Non-static grants change which abilities exist but never delete a
    // generating static, so a `!is_bound()` reader depends only on removal.
    for op in [
        Operation::<EffectValue>::Inherit,
        Operation::Modify(Modification::HasAbilitiesOfSource),
    ] {
        assert_eq!(op.writes(), ABILITIES);
    }
    assert_eq!(
        Operation::<EffectValue>::Modify(Modification::StateBasedActionDoesntApply(
            crate::state::card::StateBasedAction::LegendRule
        ))
        .writes(),
        0
    );
}
