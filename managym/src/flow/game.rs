// game.rs
// Core game structs: GameState and Game.

use super::history_reads::{HistoryReads, HistoryWrite, PlayerHistoryFact};
use crate::state::ability::{AbilitySet, AbilitySlot, HistoryTurn};
use crate::state::card::{SpellProfile, TextSwap};
use crate::state::player::{ManaFloats, ManaPayment};
use crate::state::predicate::GraveyardArrival;
use std::{
    borrow::Borrow,
    cell::{Cell, OnceCell, RefCell},
    collections::{BTreeMap, BTreeSet},
    ops::{Deref, DerefMut},
    sync::Arc,
};

use rand_chacha::ChaCha8Rng;

use crate::{
    agent::action::ActionSpace,
    decision::ObjectCandidateAddress,
    flow::{
        cast_permission::CastPermissions,
        combat::{CombatState, DeclarationKind},
        decision::SuspendedResolution,
        event::{EventLedger, GameEvent},
        identity::{LatestAppearance, Transition},
        knowledge::LibraryTopAnnouncement,
        payment::Payment,
        priority::PriorityState,
        sba::SbaReads,
        statics::DerivedCache,
        targeting::TargetAnnouncement,
        trigger::{DelayedTrigger, ExileLink, PendingTrigger, TriggerPlacement},
        turn::{DamageHistory, TurnSkips, TurnState},
    },
    state::{
        card::{AbilityGrant, ActivatedAbilityDefinition, CardDefId, EffectiveActivation},
        game_object::{
            CardId, CardVec, IdGenerator, ObjectId, ObjectLookupError, ObjectVec, PermanentId,
            PermanentLkiLog, PermanentVec, PlayerId, Target,
        },
        knowledge::{LibraryExposure, LibraryKnowledge},
        mana::{ManaCost, ManaPool},
        permanent::{CounterKind, Permanent, SpellEntry},
        stack_object::{SpellLki, StackObject, TriggeredAbilityOnStack},
        zone::{ZoneManager, ZoneType},
    },
};

#[derive(Clone, Debug, serde::Serialize)]
pub enum GameProcedure {
    OpeningHands(crate::flow::opening::OpeningHands),
    Playing,
    Finished(GameOutcome),
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
#[serde(untagged)]
pub enum GameOutcome {
    Losses {
        losses: [LossCauses; 2],
    },
    Victory {
        winner: PlayerId,
    },
    /// Neither player won. `mandatory_loop`: the game repeated mandatory
    /// actions with no way to stop (CR 104.4b).
    Draw {
        mandatory_loop: bool,
    },
}

/// Loss conditions committed for one seat.
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct LossCauses {
    pub life_total: bool,
    pub deck_empty: bool,
    pub poison: bool,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub instructed: bool,
}

impl LossCauses {
    pub fn any(self) -> bool {
        self.life_total || self.deck_empty || self.poison || self.instructed
    }

    /// Single-reason projection for Env clients, preserving empty-draw precedence.
    pub fn reason(self) -> Option<&'static str> {
        if self.deck_empty {
            Some("deck_empty")
        } else if self.life_total {
            Some("life_total")
        } else if self.poison {
            Some("poison")
        } else if self.instructed {
            Some("instructed_loss")
        } else {
            None
        }
    }
}

#[derive(Debug)]
pub struct GameState {
    pub procedure: GameProcedure,
    pub disclosure: crate::state::player::DecklistDisclosure,
    /// Immutable physical cards, in deal order, including both sideboards.
    pub cards: CardVec,
    /// Every object a game has made: its cards, tokens and copies of spells,
    /// told apart by `Object::kind` (CR 109.1).
    pub objects: ObjectVec<crate::state::game_object::Object>,
    pub permanents: PermanentVec<Option<crate::state::permanent::Permanent>>,
    /// Each slot's battlefield permanent; read through [`GameState::permanent_of`].
    pub object_to_permanent: ObjectVec<Option<PermanentId>>,
    /// Last-known battlefield facts keyed by the departed exact object.
    pub object_lki: PermanentLkiLog,
    /// Each spell that has left the stack, as it last existed there.
    pub spell_lki: BTreeMap<ObjectId, SpellLki>,
    pub players: [crate::state::player::Player; 2],
    pub zones: ZoneManager,
    /// Physical appearances whose library rank was observed or chosen since the
    /// last rules shuffle. Private branch sampling reads these, rules play does not.
    pub(crate) library_order_pins: Box<[BTreeSet<ObjectId>; 2]>,
    pub(crate) library_top_exposure: Option<Box<[LibraryExposure; 2]>>,
    /// Tops still unchanged since casting, activation, or a special action
    /// began. A new top stays hidden until the action finishes (CR 401.5).
    pub(crate) library_top_announcement: Option<LibraryTopAnnouncement>,
    pub turn: TurnState,
    pub priority: PriorityState,
    pub stack_objects: Vec<StackObject>,
    pub combat: Option<Box<CombatState>>,
    /// Committed rules events; forks share the sealed history.
    pub events: EventLedger,
    pub pending_events: Vec<GameEvent>,
    pub observation_events: Vec<GameEvent>,
    pub pending_triggers: Vec<PendingTrigger>,
    pub trigger_placement: Option<Box<TriggerPlacement>>,
    /// Delayed triggered abilities (CR 603.7) waiting for their events, in
    /// creation order; public, and observed as continuation frames.
    pub delayed_triggers: Vec<DelayedTrigger>,
    /// "Exiled until [source] leaves the battlefield" linkages (Jailer).
    pub exile_links: Vec<ExileLink>,
    /// Counters on objects off the battlefield (CR 122.1: "exile it with a
    /// stash counter on it"), by exact appearance; a permanent's are on its
    /// `Permanent`. A zone change ends the appearance and its counters (CR
    /// 400.7), so only live objects have entries.
    pub object_counters: BTreeMap<ObjectId, crate::state::permanent::Counters>,
    /// Continuous effects from resolved spells and abilities, in timestamp
    /// order (`state::effect`).
    pub effects: crate::state::effect::EffectRecords,
    /// Exact-object casting grants (airbend) and hand-only restrictions.
    pub cast_permissions: Box<CastPermissions>,
    /// A resolution paused on a mid-resolution player decision.
    pub suspended_decision: Option<SuspendedResolution>,
    /// Effect waiting for its announced spell to commit (CR 608.2g).
    pub cast_caller: Option<Box<SuspendedResolution>>,
    pub trigger_enqueue_counter: u64,
    pub rng: ChaCha8Rng,
    pub id_gen: IdGenerator,
}

impl Clone for GameState {
    fn clone(&self) -> Self {
        self.clone_with_events(true)
    }
}

impl GameState {
    /// Exhaustive on purpose: a new field must choose how a fork copies it.
    /// `observation_events` is a pre-fork viewer projection, so search forks omit it.
    pub(crate) fn clone_with_events(&self, keep_observation_events: bool) -> Self {
        let Self {
            procedure,
            disclosure,
            cards,
            objects,
            permanents,
            object_to_permanent,
            object_lki,
            spell_lki,
            players,
            zones,
            library_order_pins,
            library_top_exposure,
            library_top_announcement,
            turn,
            priority,
            stack_objects,
            combat,
            events,
            pending_events,
            observation_events,
            pending_triggers,
            trigger_placement,
            delayed_triggers,
            exile_links,
            object_counters,
            effects,
            cast_permissions,
            suspended_decision,
            cast_caller,
            trigger_enqueue_counter,
            rng,
            id_gen,
        } = self;
        Self {
            procedure: procedure.clone(),
            disclosure: disclosure.clone(),
            cards: cards.clone(),
            objects: objects.clone(),
            permanents: permanents.clone(),
            object_to_permanent: object_to_permanent.clone(),
            object_lki: object_lki.clone(),
            spell_lki: spell_lki.clone(),
            players: players.clone(),
            zones: zones.clone(),
            library_order_pins: library_order_pins.clone(),
            library_top_exposure: library_top_exposure.clone(),
            library_top_announcement: library_top_announcement.clone(),
            turn: turn.clone(),
            priority: priority.clone(),
            stack_objects: stack_objects.clone(),
            combat: combat.clone(),
            events: events.clone(),
            pending_events: pending_events.clone(),
            observation_events: if keep_observation_events {
                observation_events.clone()
            } else {
                Vec::new()
            },
            pending_triggers: pending_triggers.clone(),
            trigger_placement: trigger_placement.clone(),
            delayed_triggers: delayed_triggers.clone(),
            exile_links: exile_links.clone(),
            object_counters: object_counters.clone(),
            effects: effects.clone(),
            cast_permissions: cast_permissions.clone(),
            suspended_decision: suspended_decision.clone(),
            cast_caller: cast_caller.clone(),
            trigger_enqueue_counter: trigger_enqueue_counter.clone(),
            rng: rng.clone(),
            id_gen: id_gen.clone(),
        }
    }
}

impl GameState {
    pub fn opening(&self) -> Option<&crate::flow::opening::OpeningHands> {
        match &self.procedure {
            GameProcedure::OpeningHands(opening) => Some(opening),
            _ => None,
        }
    }

    pub fn loss(&self, seat: usize) -> Option<LossCauses> {
        match self.procedure {
            GameProcedure::Finished(GameOutcome::Losses { losses }) if losses[seat].any() => {
                Some(losses[seat])
            }
            _ => None,
        }
    }

    pub(crate) fn is_game_over(&self) -> bool {
        matches!(self.procedure, GameProcedure::Finished(_))
    }

    /// The game ended in a draw by a mandatory loop (CR 104.4b).
    pub fn mandatory_loop_draw(&self) -> bool {
        matches!(
            self.procedure,
            GameProcedure::Finished(GameOutcome::Draw {
                mandatory_loop: true
            })
        )
    }

    /// Put the same appearance in a zone without a zone change. Callers own
    /// rules events. Ordinary play commits a `ZoneMove` instead.
    pub fn place_object(&mut self, object: ObjectId, holder: PlayerId, zone: ZoneType) {
        if self.zones.zone_of(object) == Some(ZoneType::Library) {
            self.library_order_pins[self.objects[object.slot()].owner.0].remove(&object);
        }
        self.zones.place(&self.objects, object, holder, zone);
        if zone == ZoneType::Library {
            self.library_order_pins[holder.0].insert(object);
        }
    }

    /// Materialize hidden-zone contents, retaining transient occupants and order.
    pub fn reassign_hidden(
        &mut self,
        player: PlayerId,
        hand: Vec<ObjectId>,
        library: Vec<ObjectId>,
    ) {
        self.zones
            .reassign_hidden(&self.objects, player, hand, library);
    }

    /// Every stored object under the id its slot holds now, in creation
    /// order, including objects in no zone.
    pub fn latest_objects(
        &self,
    ) -> impl Iterator<Item = (ObjectId, &crate::state::game_object::Object)> {
        self.zones.latest().zip(self.objects.iter())
    }

    /// Cards still in the exile appearances linked to `source` (CR 607.1a, 607.5).
    pub(crate) fn exiled_with(
        &self,
        source: crate::state::ability::LinkedAbilitySource,
    ) -> impl Iterator<Item = ObjectId> + '_ {
        self.exile_links
            .iter()
            .filter(move |link| {
                link.linked_source() == source
                    && self.zones.zone_of(link.exiled_object) == Some(ZoneType::Exile)
            })
            .map(|link| link.exiled_object)
    }

    /// `object` while it still names an object in a zone (CR 400.7).
    pub fn live(&self, object: ObjectId) -> Option<ObjectId> {
        self.zones.zone_of(object).map(|_| object)
    }

    /// The current appearance of a physical card. A card outside the game
    /// (a sideboard) is in no zone: this is the id it would enter with.
    pub fn object_of(&self, card: CardId) -> ObjectId {
        self.zones.object_of(card)
    }

    /// The physical card behind an appearance; stale objects, tokens and
    /// spell copies have no card.
    pub fn card_of(&self, object: ObjectId) -> Option<CardId> {
        self.object(object).ok()?;
        self.objects.card_id(object)
    }

    /// Whether `object` is a card its owner holds outside the game (CR 400.11):
    /// in their sideboard and in no zone.
    pub fn is_outside_game(&self, object: ObjectId) -> bool {
        self.zones.zone_of(object).is_none() && self.unzoned_object(object).is_ok()
    }

    #[cold]
    fn unzoned_object(
        &self,
        object: ObjectId,
    ) -> Result<&crate::state::game_object::Object, ObjectLookupError> {
        let value = self
            .objects
            .get(object.slot())
            .ok_or(ObjectLookupError::Missing)?;
        if self.zones.is_latest(object)
            && self.card_id(object).is_some_and(|card| {
                self.zones.object_of(card) == object
                    && self.players[self.cards[card].owner.0]
                        .sideboard
                        .contains(&card)
            })
        {
            Ok(value)
        } else {
            Err(ObjectLookupError::Stale)
        }
    }

    /// Read one appearance, rejecting departed objects even when their
    /// physical card still occupies the same storage slot. A card outside
    /// the game has no zone but is current.
    pub fn object(
        &self,
        object: ObjectId,
    ) -> Result<&crate::state::game_object::Object, ObjectLookupError> {
        if self.zones.zone_of(object).is_none() {
            return self.unzoned_object(object);
        }
        self.objects
            .get(object.slot())
            .ok_or(ObjectLookupError::Missing)
    }

    /// Zone-entry authority may inspect an allocated row before it is in a
    /// zone (new tokens and outside-game cards). It still rejects a retired
    /// generation; ordinary rules reads use `object`.
    pub(crate) fn entry_object(&self, object: ObjectId) -> &crate::state::game_object::Object {
        assert!(self.zones.is_latest(object), "retired entry appearance");
        &self.objects[object.slot()]
    }

    pub(crate) fn entry_object_mut(
        &mut self,
        object: ObjectId,
    ) -> &mut crate::state::game_object::Object {
        assert!(self.zones.is_latest(object), "retired entry appearance");
        &mut self.objects[object.slot()]
    }

    /// Definition provenance for a source that may have departed. A live
    /// source supplies its current printing; departure restores its retained
    /// base, independently of any later appearance in the same storage slot.
    pub(crate) fn source_base(
        &self,
        source: ObjectId,
    ) -> (
        crate::state::card::CardDefId,
        &crate::state::card::PrintedCharacteristics,
    ) {
        self.object(source)
            .map(|row| (row.definition_id, &**row))
            .unwrap_or_else(|_| self.objects.retained_base(source).expect("source printing"))
    }

    /// The battlefield permanent this appearance is.
    pub fn permanent_of(&self, object: ObjectId) -> Option<PermanentId> {
        self.live(object)?;
        self.object_to_permanent
            .get(object.slot())
            .copied()
            .flatten()
    }

    /// Casting choices and payment belong to this exact battlefield appearance.
    pub(crate) fn spell_entry(&self, object: ObjectId) -> Option<&SpellEntry> {
        self.permanents[self.permanent_of(object)?]
            .as_ref()?
            .spell_entry
            .as_deref()
    }

    /// The object the card behind `object` is now: a test follows one card
    /// across zones with it. A token or copy stays the object it was.
    #[cfg(test)]
    pub(crate) fn now(&self, object: ObjectId) -> ObjectId {
        self.card_id(object)
            .map_or(object, |card| self.object_of(card))
    }

    /// The card this object is or was, without the staleness check of
    /// [`GameState::card_of`]: for a card outside the game (a sideboard is no
    /// zone), a viewer capture of a departed object, and stale cast grants
    /// whose callers check the zone themselves.
    pub fn card_id(&self, object: ObjectId) -> Option<CardId> {
        self.objects.card_id(object)
    }

    /// Card-only consumers narrow at the zone boundary; the ordered zone itself
    /// also retains transient tokens and copies until state-based actions.
    pub fn zone_cards(
        &self,
        zone: ZoneType,
        player: PlayerId,
    ) -> impl Iterator<Item = CardId> + '_ {
        self.zones.zone_objects(zone, player).cards(&self.objects)
    }
}

impl std::ops::Index<ObjectId> for GameState {
    type Output = crate::state::game_object::Object;
    fn index(&self, object: ObjectId) -> &Self::Output {
        self.object(object).expect("current object appearance")
    }
}
impl std::ops::Index<&ObjectId> for GameState {
    type Output = crate::state::game_object::Object;
    fn index(&self, object: &ObjectId) -> &Self::Output {
        &self[*object]
    }
}
impl std::ops::IndexMut<ObjectId> for GameState {
    fn index_mut(&mut self, object: ObjectId) -> &mut Self::Output {
        self.object(object).expect("current object appearance");
        &mut self.objects.0[object.slot()]
    }
}

/// The object whose activated ability is being activated: a battlefield
/// permanent, or a card in its owner's hand or graveyard (CR 602.1, 113.6).
/// Card abilities index the card's printed `activated_abilities`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum ActivationSource {
    Permanent(PermanentId),
    Card(CardId),
}

/// What a caster announces while casting a spell (CR 601.2b) that changes
/// its total cost or resolution. Serialized flat; `x` and `alternative` are omitted
/// when unset so ordinary casts keep their shape.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct CastChoices {
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub leave_stack: crate::state::permission::LeaveStack,
    #[serde(rename = "adventure", skip_serializing_if = "SpellProfile::is_front")]
    pub profile: SpellProfile,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub route: Option<crate::flow::cast_permission::PlayRoute>,
    /// The announced permission spends a turn allowance when the play commits.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub limited_route: bool,
    /// Cast from a prepared copy: a prepared spell (Codie), regardless of
    /// which permission supplies its casting cost.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub from_prepared: bool,
    /// The caster chose or needed the printed permission to cast with flash.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub flash_surcharge: bool,
    /// The optional additional cost (kicker, or a waterbend additional cost)
    /// is paid (CR 702.33).
    pub kicked: bool,
    /// The alternative cost that replaces the mana cost, if any. One slot,
    /// so a second alternative is refused by construction (CR 118.9a); it
    /// composes with optional additional costs (CR 118.9d).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub alternative: Option<CastAlternative>,
    /// The announced value of X (CR 107.3, 601.2b).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub x: u8,
    /// How many times the replicate cost is paid (CR 702.56a), announced at
    /// the same boundary as X.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub replicate: u8,
    /// Which casualty instances are paid (CR 702.153a), one bit each in the
    /// order `Game::casualty_instances` lists them.
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub casualty: u8,
    /// How many instances of conspire are paid (CR 702.78a).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub conspire: u8,
    /// The creature a harmonize cast taps (CR 702.180b).
    #[serde(skip_serializing_if = "HarmonizeTap::is_unchosen")]
    pub harmonize: HarmonizeTap,
    /// The selected additional-cost branch, if the spell offered a choice.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub additional_cost: Option<usize>,
    /// The chosen modes that add their own cost, one bit per printed bullet:
    /// one for tiered (CR 702.183), one or more for spree (CR 702.172a,
    /// 700.2h).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub priced_modes: u8,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hybrid: Option<HybridAnnouncement>,
    /// Mana of this kind may pay for the spell, whatever its source (CR 609.4b):
    /// a resolving effect's offer ("mana of any type can be spent to cast it").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub spending: Option<crate::state::mana::ManaSpending>,
    /// Cast as a resolving effect directs, paid or free: timing and zone
    /// permissions don't apply (CR 608.2g), so no flash surcharge is owed.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub resolving: bool,
    /// Where the spell was when it was announced (CR 601.2a), recorded as
    /// it moves to the stack. Zone permissions, alternative costs and
    /// exile links read this, never the spell's current zone. Not
    /// serialized: the stack entry's `cast_from` already shows the zone.
    #[serde(skip)]
    pub origin: Option<CastOrigin>,
    /// The keyword the offering window records the cast with (CR 702.62a).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub window_keyword: Option<crate::state::permission::PlayKeyword>,
}

/// "You may tap an untapped creature you control" as a harmonize spell is
/// cast (CR 702.180a). The choice is made at CR 601.2b and the creature taps
/// at CR 601.2h (CR 702.180b).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub enum HarmonizeTap {
    /// Not yet announced; affordability tries every option.
    #[default]
    Unchosen,
    Declined,
    Creature(#[serde(serialize_with = "crate::state::game_object::exact")] ObjectId),
}

impl HarmonizeTap {
    pub(crate) fn is_unchosen(&self) -> bool {
        matches!(self, Self::Unchosen)
    }

    pub(crate) fn creature(self) -> Option<ObjectId> {
        match self {
            Self::Creature(object) => Some(object),
            Self::Unchosen | Self::Declined => None,
        }
    }
}

/// A resolving effect's stated mana cost, as symbol counts: [`CastChoices`]
/// is `Copy` through cast enumeration, which a [`ManaCost`] is not. Hybrid and
/// {X} symbols don't fit, and no stated cost in the catalog has one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub struct OfferedMana([u8; 7]);

impl OfferedMana {
    pub(crate) fn new(cost: &ManaCost) -> Option<Self> {
        let plain = cost.hybrid.is_empty() && cost.monocolored_hybrid.is_none() && cost.x == 0;
        plain.then_some(Self(cost.cost))
    }

    pub(crate) fn cost(self) -> ManaCost {
        ManaCost {
            cost: self.0,
            mana_value: self.0.iter().sum(),
            ..ManaCost::default()
        }
    }
}

/// Where the alternative cost a cast takes in place of its mana cost (CR 118.9)
/// comes from. It names the source, never the keyword: the keyword is
/// `AlternativeCost::keyword` on the chosen entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CastAlternative {
    /// Cast without paying its mana cost: a resolving effect's free offer,
    /// a free-cast grant, or a permission such as Omniscience.
    Free,
    /// The cost of the play permission the cast goes through.
    Permission,
    /// The Warp cost of the selected play permission (CR 702.185a).
    Warp,
    /// {3} to cast face down (CR 702.37c); the spell profile selects it.
    FaceDown,
    /// The mana cost a resolving effect states in place of the spell's own
    /// (miracle, CR 702.94a).
    Mana(OfferedMana),
    /// An entry of `Game::alternative_costs(object, cast)`: the printed
    /// alternatives in printed order, then each functioning grant in
    /// announcement order (CR 118.9a, 601.2b).
    Cost(usize),
    /// The cost of the keyword that changes the spell's text (CR 702.96a,
    /// 702.148a); the spell profile selects that text.
    #[serde(untagged)]
    TextSwap(TextSwap),
}

/// What a pending [`PendingChoice::CastCostChoice`] asks about (CR 601.2b).
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CastChoiceStep {
    /// The alternative cost at this index of `Game::alternative_costs`.
    Alternative(usize),
    /// The spell's optional additional cost, once alternatives are settled.
    Additional,
    /// The casualty instance at this index of `Game::casualty_instances`,
    /// once the printed costs are settled (CR 702.153a).
    Casualty(usize),
    /// One more instance of conspire (CR 702.78b), asked after the other
    /// costs until declined or none is payable.
    Conspire,
}

impl CastChoiceStep {
    pub(crate) fn is_additional(&self) -> bool {
        matches!(self, Self::Additional)
    }
}

/// The appearance a spell left and its zone when it was announced (CR
/// 601.2a). The appearance is stale once the card is on the stack (CR
/// 400.7); grants and exile links issued to it are still read through it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CastOrigin {
    pub object: ObjectId,
    /// `None` outside the game (CR 400.11).
    pub zone: Option<ZoneType>,
    /// The permanent appearance that prepared this copy, if any (CR 723.3d).
    pub prepared_source: Option<ObjectId>,
}

/// A prefix of the hybrid symbols fixed before pricing. Only the total
/// obligation of the chosen sides affects the spell's price (CR 601.2f).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct HybridAnnouncement {
    pub count: u16,
    pub mana: [u8; 7],
}

impl HybridAnnouncement {
    pub(crate) fn count(self) -> usize {
        usize::from(self.count)
    }
    pub(super) fn choose(mut self, (color, amount): (crate::state::mana::Color, u8)) -> Self {
        self.count += 1;
        self.mana[color as usize] = self.mana[color as usize].saturating_add(amount);
        self
    }
}

/// An activation between announcement and payment. Its finalized ability,
/// controller and X stay fixed while targets are chosen for each clause.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ActivatedTargeting {
    pub player: PlayerId,
    pub source: ActivationSource,
    pub ability_index: usize,
    #[serde(serialize_with = "serialize_announced_ability")]
    pub ability: Box<EffectiveActivation>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub copiable_ability: Option<Arc<crate::state::effect::CopyException>>,
    #[serde(flatten, serialize_with = "TargetAnnouncement::serialize_activation")]
    pub targets: TargetAnnouncement,
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub x: i32,
    /// The Equipment announced to be unattached as this ability's cost, when
    /// its division reads it (CR 602.2b, 701.3d). It stays attached until
    /// payment; targets and the division read its mana value through this
    /// receipt as `Paid(How::Unattached)`.
    #[serde(skip_serializing_if = "crate::state::payment::PaymentReceipt::is_empty")]
    pub spent: crate::state::payment::PaymentReceipt,
}

/// A spell between mode/X announcement and payment while its targets and any
/// divided amounts are chosen (CR 601.2c-d).
#[derive(Clone, Debug, serde::Serialize)]
pub struct SpellTargeting {
    pub player: PlayerId,
    #[serde(rename = "card")]
    pub object: ObjectId,
    #[serde(flatten)]
    pub cast: CastChoices,
    #[serde(
        flatten,
        serialize_with = "crate::state::stack_object::serialize_spell_modes"
    )]
    pub chosen_modes: Vec<usize>,
    #[serde(flatten, serialize_with = "TargetAnnouncement::serialize_spell")]
    pub targets: TargetAnnouncement,
}

impl SpellTargeting {
    pub fn new(
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
        chosen_modes: Vec<usize>,
    ) -> Self {
        Self {
            player,
            object,
            cast,
            chosen_modes,
            targets: TargetAnnouncement::default(),
        }
    }
}

/// The spell, activation or triggered ability awaiting sequential
/// target-division assignment (CR 601.2d, 602.2b, 603.3d).
#[derive(Clone, Debug, serde::Serialize)]
pub enum DivisionParent {
    Spell(SpellTargeting),
    Activation(ActivatedTargeting),
    /// The trigger being placed stays in `TriggerPlacement::placing`; this
    /// holds its chosen targets and the shares assigned so far, written
    /// back once this clause is assigned.
    Trigger {
        player: PlayerId,
        /// `clause` is the divided clause being assigned.
        #[serde(flatten, serialize_with = "TargetAnnouncement::serialize_trigger")]
        targets: TargetAnnouncement,
    },
}

impl DivisionParent {
    pub(crate) fn player(&self) -> PlayerId {
        match self {
            Self::Spell(targeting) => targeting.player,
            Self::Activation(targeting) => targeting.player,
            Self::Trigger { player, .. } => *player,
        }
    }

    pub(crate) fn chosen(&self) -> &[Target] {
        match self {
            Self::Spell(targeting) => &targeting.targets.answers.chosen,
            Self::Activation(targeting) => &targeting.targets.answers.chosen,
            Self::Trigger { targets, .. } => &targets.answers.chosen,
        }
    }

    pub(crate) fn divisions(&self) -> &[i32] {
        match self {
            Self::Spell(targeting) => &targeting.targets.answers.divisions,
            Self::Activation(targeting) => &targeting.targets.answers.divisions,
            Self::Trigger { targets, .. } => &targets.answers.divisions,
        }
    }

    pub(crate) fn divisions_mut(&mut self) -> &mut Vec<i32> {
        match self {
            Self::Spell(targeting) => &mut targeting.targets.answers.divisions,
            Self::Activation(targeting) => &mut targeting.targets.answers.divisions,
            Self::Trigger { targets, .. } => &mut targets.answers.divisions,
        }
    }
}

/// A live announcement keeps the grant provenance and linked set that catalog
/// definitions omit.
pub(super) fn serialize_announced_ability<S: serde::Serializer>(
    ability: &impl Borrow<EffectiveActivation>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    #[derive(serde::Serialize)]
    struct AnnouncedAbility<'a> {
        definition: &'a ActivatedAbilityDefinition,
        #[serde(skip_serializing_if = "Option::is_none")]
        acquired: Option<AbilityGrant>,
        #[serde(skip_serializing_if = "Option::is_none")]
        linked_set: Option<crate::state::ability::AbilitySet>,
    }
    let effective = ability.borrow();
    serde::Serialize::serialize(
        &AnnouncedAbility {
            definition: &effective.ability,
            acquired: effective.acquired,
            linked_set: effective.linked_set,
        },
        serializer,
    )
}

/// Cast-time / activation-time choice pipeline. Casting a spell walks
/// AnnounceX? -> optional costs -> hybrid symbols -> SpellMode? -> ChooseTargets -> Pay; activating an
/// ability walks ActivationX? -> ActivationHybrid? -> ActivatedTarget? -> Pay.
#[derive(Clone, Debug, serde::Serialize)]
pub enum PendingChoice {
    /// Paying the announced cost: the step is `payment.owed[0]`
    /// (`Game::paying`). Choosing a payment for it shrinks or removes that
    /// component and appends to `payment.receipt`.
    Pay {
        player: PlayerId,
        payment: Box<Payment>,
    },
    ActivatedTarget(ActivatedTargeting),
    /// Announcing X (CR 601.2b): the chosen value is offered as a mode index.
    AnnounceX {
        player: PlayerId,
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(flatten)]
        cast: CastChoices,
    },
    /// Use a temporary alternative cost before announcing X or kicker.
    FreeCastChoice {
        player: PlayerId,
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(flatten)]
        cast: CastChoices,
    },
    /// An optional or alternative cast cost (CR 601.2b) — asked before targeting.
    CastCostChoice {
        player: PlayerId,
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(flatten)]
        cast: CastChoices,
        #[serde(skip_serializing_if = "CastChoiceStep::is_additional")]
        step: CastChoiceStep,
    },
    AdditionalCost {
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    },
    /// Which creature a harmonize cast taps, if any (CR 702.180b): chosen
    /// after the other cost announcements and before targets.
    HarmonizeTap {
        player: PlayerId,
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(flatten)]
        cast: CastChoices,
    },
    AnnounceHybrid {
        player: PlayerId,
        object: ObjectId,
        cast: CastChoices,
    },
    /// Announcing the value of X for an activated ability (CR 602.2b,
    /// 601.2b), with the finalized ability already fixed.
    ActivationX {
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        #[serde(serialize_with = "serialize_announced_ability")]
        ability: Box<EffectiveActivation>,
        #[serde(skip_serializing_if = "Option::is_none")]
        copiable_ability: Option<Arc<crate::state::effect::CopyException>>,
    },
    /// Announcing how to pay monocolored hybrid symbols (`{2/C}`) for an
    /// activated ability (CR 602.2b, 601.2b), before pricing and targets.
    ActivationHybrid {
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        #[serde(serialize_with = "serialize_announced_ability")]
        ability: Box<EffectiveActivation>,
        #[serde(skip_serializing_if = "Option::is_none")]
        copiable_ability: Option<Arc<crate::state::effect::CopyException>>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        x: i32,
        hybrid: HybridAnnouncement,
    },
    /// Choosing the Equipment to unattach as an activated ability's cost
    /// before its targets, because its division reads that Equipment's mana
    /// value (CR 602.2b, 601.2d, 701.3d).
    ActivationUnattach {
        player: PlayerId,
        source: ActivationSource,
        ability_index: usize,
        #[serde(serialize_with = "serialize_announced_ability")]
        ability: Box<EffectiveActivation>,
        #[serde(skip_serializing_if = "Option::is_none")]
        copiable_ability: Option<Arc<crate::state::effect::CopyException>>,
        #[serde(skip_serializing_if = "crate::state::is_zero")]
        x: i32,
        /// Legal Equipment to unattach, each leaving the targets available.
        options: Vec<ObjectId>,
    },
    SpellMode {
        player: PlayerId,
        #[serde(rename = "card")]
        object: ObjectId,
        #[serde(flatten)]
        cast: CastChoices,
        #[serde(skip_serializing_if = "Vec::is_empty")]
        chosen_modes: Vec<usize>,
    },
    /// Choosing targets for requirement `targeting.targets.clause` of the
    /// card's `target_requirements()` (CR 601.2c).
    ChooseTargets {
        #[serde(flatten)]
        targeting: SpellTargeting,
        /// Legal, not-yet-chosen targets for the current requirement.
        legal_targets: Vec<Target>,
    },
    /// Sequential assignment of a divided total across a clause's chosen
    /// targets (CR 601.2d, 602.2b). Each target receives at least 1.
    DivideAmount {
        player: PlayerId,
        /// Indices into the parent's `chosen` targets belonging to this clause.
        slots: Vec<usize>,
        /// Next index within `slots` to assign (`next + 1 < slots.len()`).
        next: usize,
        /// Remaining amount to divide across `slots[next..]`.
        remaining: i32,
        parent: Box<DivisionParent>,
    },
}

impl PendingChoice {
    pub(crate) fn player(&self) -> PlayerId {
        match self {
            Self::Pay { player, .. }
            | Self::AnnounceX { player, .. }
            | Self::AnnounceHybrid { player, .. }
            | Self::FreeCastChoice { player, .. }
            | Self::CastCostChoice { player, .. }
            | Self::AdditionalCost { player, .. }
            | Self::HarmonizeTap { player, .. }
            | Self::ActivationX { player, .. }
            | Self::ActivationHybrid { player, .. }
            | Self::ActivationUnattach { player, .. }
            | Self::SpellMode { player, .. }
            | Self::DivideAmount { player, .. } => *player,
            Self::ActivatedTarget(targeting) => targeting.player,
            Self::ChooseTargets { targeting, .. } => targeting.player,
        }
    }
}

/// Counters for the data `Game` derives from state and caches in
/// `DerivedCache`, each advanced by the writes that can change what its
/// derivation reads:
///
/// - `characteristics`: permanents' characteristics and the static-source
///   index, which read permanents, cards, the battlefield and graveyards,
///   combat, continuous-effect records, and the turn's active player and
///   history.
/// - `mana_pools`: both players' pools, which a static condition may read
///   ("as long as you have six or more unspent mana"). The cache compares it
///   only while a static source with such a condition is on the battlefield.
/// - `tapped`: tap/untap state. Layers follow it only when a scope,
///   condition or value predicate reads it. Dynamic activation finalization
///   refreshes independently; trigger kinds follow the raw board. Removing a
///   stun counter advances `counters`.
/// - `triggers`: the trigger-source index (`TriggerIndex`): which battlefield
///   permanents have triggered abilities, printed or granted.
/// - `life`: life totals, which a static condition may read ("as long as
///   you have 25 or more life"); compared like `mana_pools`.
/// - `history`: committed turn facts (`PlayerTurnHistory`, written only
///   through `record_player`, life gained and lost and noncombat damage
///   taken included) and combat damage dealt by a battlefield incarnation,
///   checked by history-dependent layers.
/// - `hand`: changes to hand sizes, read by effects such as Maro.
/// - `counters`: non-P/T, non-keyword counters (loyalty, stun, quest, charge,
///   soul, etc.). Layers follow it only when a scope, condition, or value
///   inspects counters; `+1/+1`, `-1/-1`, and keyword counters advance
///   `characteristics` directly.
///
/// `DerefMut` on `TrackedState` advances every counter. Its typed accessors
/// write fields no derivation reads, or advance only the counters their
/// field feeds. Debug builds recompute every cached value on read and assert
/// it matches, so an accessor that leaves a counter behind fails tests
/// rather than serving stale data.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Revisions {
    pub characteristics: u32,
    pub mana_pools: u32,
    pub hand: u32,
    pub tapped: u32,
    pub triggers: u32,
    pub life: u32,
    /// Player speed and the turn's current step: one counter keeps
    /// `DerivedCache` inside its ceiling.
    pub speed_and_step: u32,
    pub counters: u32,
    pub history: u32,
    pub graveyard_and_exile: u32,
}

const HISTORY_LOG_LEN: usize = 16;
const _: () = assert!(HISTORY_LOG_LEN.is_power_of_two());

/// `GameState` with the `Revisions` its derived caches key on. State can
/// change only through `DerefMut`, which advances every revision (a mutable
/// borrow that writes nothing still advances them), and the accessors below,
/// which advance exactly the revisions their field feeds.
///
/// Debug builds also count every mutable access in `writes`, including the
/// accessors that may leave some revision behind. Derived reads revalidate the
/// cached board and trigger index only when `writes` has moved since they
/// last did.
pub struct TrackedState {
    state: GameState,
    revisions: Revisions,
    /// Facts written at each of the last `HISTORY_LOG_LEN` history revisions;
    /// revision `n` lives at slot `n % HISTORY_LOG_LEN`.
    history_log: [HistoryWrite; HISTORY_LOG_LEN],
    /// Inputs to the last stable SBA check. A rules write clears it by default.
    pub(super) stable_sba: Option<SbaReads>,
    /// Every token and spell copy was in its ordinary zone (or had ceased).
    pub(super) transients_checked: bool,
    /// Neither graveyard holds a card with an ability that functions there
    /// (CR 113.6k). A full scan sets it; a write that could break it clears it.
    graveyard_triggers_absent: Cell<bool>,
    /// Mechanics and trigger kinds the current faces and effect records can
    /// supply, including graveyard listeners regardless of conditions.
    pub(super) board_features: OnceCell<super::statics::BoardFeatures>,
    /// Live permanents currently phased out (CR 702.26b); zero lets
    /// `is_phased_out` and `phase_in` short-circuit without indexing `permanents`.
    phased_out_count: u16,
    // Exact forks share immutable payment data. Replacing the state also
    // replaces its cached answers, even when two forks have equal revisions.
    pub(super) payment_sources: [std::sync::OnceLock<Arc<super::mana::ScannedSources>>; 2],
    pub(super) help_taps: super::payment::RetainedHelpTaps,
    #[cfg(debug_assertions)]
    writes: std::num::NonZeroU32,
}

impl Clone for TrackedState {
    fn clone(&self) -> Self {
        self.fork(true)
    }
}

impl TrackedState {
    pub(crate) fn clone_without_observation_events(&self) -> Self {
        self.fork(false)
    }

    fn fork(&self, keep_observation_events: bool) -> Self {
        Self {
            state: self.state.clone_with_events(keep_observation_events),
            revisions: self.revisions,
            history_log: self.history_log,
            stable_sba: self.stable_sba.clone(),
            transients_checked: self.transients_checked,
            board_features: self.board_features.clone(),
            graveyard_triggers_absent: self.graveyard_triggers_absent.clone(),
            phased_out_count: self.phased_out_count,
            payment_sources: self.payment_sources.clone(),
            help_taps: self.help_taps.clone(),
            #[cfg(debug_assertions)]
            writes: self.writes,
        }
    }
}

impl TrackedState {
    pub(crate) fn new(state: GameState) -> Self {
        let phased_out_count = state
            .permanents
            .iter()
            .flatten()
            .filter(|p| p.phased_out)
            .count() as u16;
        Self {
            state,
            revisions: Revisions::default(),
            history_log: [HistoryWrite::ALL; HISTORY_LOG_LEN],
            stable_sba: None,
            transients_checked: false,
            board_features: OnceCell::new(),
            graveyard_triggers_absent: Cell::new(false),
            phased_out_count,
            help_taps: Default::default(),
            payment_sources: Default::default(),
            #[cfg(debug_assertions)]
            writes: std::num::NonZeroU32::MIN,
        }
    }

    pub(super) fn graveyard_triggers_absent(&self) -> bool {
        self.graveyard_triggers_absent.get()
    }

    pub(super) fn mark_graveyard_triggers_absent(&self) {
        self.graveyard_triggers_absent.set(true);
    }

    /// Advance the history revision, recording the fact it changed.
    fn log_history(&mut self, write: HistoryWrite) {
        self.revisions.history += 1;
        self.history_log[self.revisions.history as usize % HISTORY_LOG_LEN] = write;
    }

    /// Union of the facts written after history revision `since`, or `None`
    /// when more than `HISTORY_LOG_LEN` writes (or a revision from another
    /// state) leave the log unable to say.
    pub(super) fn history_writes_since(&self, since: u32) -> Option<HistoryReads> {
        let now = self.revisions.history;
        let count = now.wrapping_sub(since);
        if count as usize > HISTORY_LOG_LEN {
            return None;
        }
        Some((0..count).fold(HistoryReads::EMPTY, |reads, back| {
            let slot = now.wrapping_sub(back) as usize % HISTORY_LOG_LEN;
            reads.union(self.history_log[slot].reads())
        }))
    }

    pub(crate) fn revisions(&self) -> Revisions {
        self.revisions
    }

    /// Debug count of mutable accesses: equal counts mean no write came
    /// between two reads.
    #[cfg(debug_assertions)]
    pub(crate) fn writes(&self) -> std::num::NonZeroU32 {
        self.writes
    }

    #[inline(always)]
    fn note_write(&mut self) {
        self.stable_sba = None;
        self.note_payment_write();
    }

    #[inline(always)]
    fn note_turn_or_stack_write(&mut self) {
        if self.stable_sba == Some(SbaReads::TurnOrStack) {
            self.stable_sba = None;
        }
        self.note_payment_write();
    }

    #[inline(always)]
    fn note_payment_write(&mut self) {
        self.payment_sources = Default::default();
        self.note_decision_write();
    }

    /// A write to state no mana source reads, such as the event ledger, ids,
    /// trigger bookkeeping or step progress. Offered help taps also bind the
    /// pending decision, so they still drop.
    #[inline(always)]
    fn note_decision_write(&mut self) {
        self.help_taps.take();
        self.note_debug_write();
    }

    /// Library order and top-card knowledge: a rules write that no mana
    /// source reads.
    #[inline(always)]
    fn note_knowledge_write(&mut self) {
        self.stable_sba = None;
        self.note_decision_write();
    }

    #[inline(always)]
    fn note_debug_write(&mut self) {
        #[cfg(debug_assertions)]
        {
            self.writes = self
                .writes
                .checked_add(1)
                .unwrap_or(std::num::NonZeroU32::MIN);
        }
    }

    // Fields no cached derivation reads: writing them keeps every revision.

    // Viewer knowledge changes neither legality nor layered characteristics or
    // mana production. Keep rule caches when only these projections change.
    pub(crate) fn known_hand_mut(&mut self, player: PlayerId) -> &mut BTreeMap<CardDefId, u32> {
        self.note_debug_write();
        &mut self.state.players[player.0].known_hand
    }

    pub(crate) fn known_library_mut(&mut self, player: PlayerId) -> &mut LibraryKnowledge {
        self.note_debug_write();
        &mut self.state.players[player.0].known_library
    }

    pub(crate) fn library_order_pins_mut(&mut self, owner: PlayerId) -> &mut BTreeSet<ObjectId> {
        self.note_knowledge_write();
        &mut self.state.library_order_pins[owner.0]
    }

    pub(super) fn library_top_exposures_mut(&mut self) -> &mut Option<Box<[LibraryExposure; 2]>> {
        self.note_knowledge_write();
        &mut self.state.library_top_exposure
    }

    pub(super) fn library_top_exposure_mut(&mut self, owner: PlayerId) -> &mut LibraryExposure {
        self.note_knowledge_write();
        &mut self
            .state
            .library_top_exposure
            .get_or_insert_with(Default::default)[owner.0]
    }

    pub(super) fn forget_library_appearance(&mut self, owner: PlayerId, object: ObjectId) {
        self.note_knowledge_write();
        if let Some(exposure) = &mut self.state.library_top_exposure {
            let exposure = &mut exposure[owner.0];
            exposure.revealed.remove(&object);
            exposure.instruction.remove(&object);
            if exposure.current == Some(object) {
                exposure.current = None;
            }
        }
    }

    pub(super) fn library_top_announcement_mut(&mut self) -> &mut Option<LibraryTopAnnouncement> {
        self.note_knowledge_write();
        &mut self.state.library_top_announcement
    }

    pub(super) fn renew_library_appearance(
        &mut self,
        owner: PlayerId,
        appearance: LatestAppearance,
    ) -> Transition {
        let object = appearance.id();
        self.note_write();
        self.forget_library_appearance(owner, object);
        let renewed = self.state.zones.renew_library_appearance(owner, object);
        self.state.library_order_pins[owner.0].remove(&object);
        self.state.objects[object.slot()].id = self.state.id_gen.next_id();
        Transition::minted(appearance, renewed)
    }

    pub(crate) fn priority_mut(&mut self) -> &mut PriorityState {
        // Payment sources depend on the turn and stack, independently of who holds priority.
        self.help_taps.take();
        self.note_debug_write();
        &mut self.state.priority
    }

    pub(super) fn clear_loop_watch(&mut self) {
        self.note_debug_write();
        self.state.priority.clear_loop_watch();
    }

    pub(super) fn require_sba_check(&mut self) {
        self.note_debug_write();
        self.state.priority.sba_done = false;
    }

    pub(crate) fn rng_mut(&mut self) -> &mut ChaCha8Rng {
        // The independent mana solver has no random transitions.
        self.note_debug_write();
        &mut self.state.rng
    }

    /// Ids are read from the objects and records that carry them, never
    /// from the generator.
    pub(crate) fn id_gen_mut(&mut self) -> &mut IdGenerator {
        self.note_decision_write();
        &mut self.state.id_gen
    }

    pub(crate) fn events_mut(&mut self) -> &mut EventLedger {
        self.note_decision_write();
        &mut self.state.events
    }

    pub(crate) fn pending_events_mut(&mut self) -> &mut Vec<GameEvent> {
        self.note_decision_write();
        &mut self.state.pending_events
    }

    pub(crate) fn observation_events_mut(&mut self) -> &mut Vec<GameEvent> {
        self.note_debug_write();
        &mut self.state.observation_events
    }

    pub(crate) fn stack_objects_mut(&mut self) -> &mut Vec<StackObject> {
        self.note_turn_or_stack_write();
        &mut self.state.stack_objects
    }

    pub(super) fn stacked_triggers_mut(
        &mut self,
    ) -> impl Iterator<Item = &mut TriggeredAbilityOnStack> {
        self.stack_objects_mut()
            .iter_mut()
            .filter_map(|object| match object {
                StackObject::TriggeredAbility(trigger) => Some(trigger),
                _ => None,
            })
    }

    pub(super) fn unplaced_triggers_mut(&mut self) -> impl Iterator<Item = &mut PendingTrigger> {
        self.note_turn_or_stack_write();
        let placing = self
            .state
            .trigger_placement
            .as_deref_mut()
            .into_iter()
            .flat_map(|placement| {
                placement
                    .remaining
                    .iter_mut()
                    .chain(placement.placing.as_mut())
            });
        self.state.pending_triggers.iter_mut().chain(placing)
    }

    pub(crate) fn pending_triggers_mut(&mut self) -> &mut Vec<PendingTrigger> {
        self.note_turn_or_stack_write();
        &mut self.state.pending_triggers
    }

    pub(crate) fn trigger_placement_mut(&mut self) -> &mut Option<Box<TriggerPlacement>> {
        self.note_decision_write();
        &mut self.state.trigger_placement
    }

    pub(crate) fn trigger_enqueue_counter_mut(&mut self) -> &mut u64 {
        self.note_decision_write();
        &mut self.state.trigger_enqueue_counter
    }

    pub(crate) fn delayed_triggers_mut(&mut self) -> &mut Vec<DelayedTrigger> {
        self.note_payment_write();
        &mut self.state.delayed_triggers
    }

    pub(crate) fn cast_caller_mut(&mut self) -> &mut Option<Box<SuspendedResolution>> {
        self.note_decision_write();
        &mut self.state.cast_caller
    }

    pub(crate) fn suspended_decision_mut(&mut self) -> &mut Option<SuspendedResolution> {
        self.note_decision_write();
        &mut self.state.suspended_decision
    }

    /// The next creature to answer a declaration (CR 508.1a, 509.1a). Only
    /// declaration offers read the queue, never a layer, static or trigger
    /// source, so it does not count as a write; a creature joins combat
    /// through `DerefMut` once it attacks or blocks.
    pub(crate) fn next_declarer(&mut self, role: DeclarationKind) -> Option<PermanentId> {
        let combat = self.state.combat.as_mut()?;
        match role {
            DeclarationKind::Attackers => combat.attackers_to_declare.pop(),
            DeclarationKind::Blockers => combat.blockers_to_declare.pop(),
        }
    }

    /// Record a creature that declined to attack or block. Only declaration
    /// offers read the declined list, to fold interchangeable creatures; like
    /// `next_declarer` it does not count as a write.
    pub(crate) fn decline_declarer(&mut self, role: DeclarationKind, id: PermanentId) {
        if let Some(combat) = self.state.combat.as_mut() {
            match role {
                DeclarationKind::Attackers => combat.declined_attackers.push(id),
                DeclarationKind::Blockers => combat.declined_blockers.push(id),
            }
        }
    }

    /// Queue the creatures that may answer a declaration (CR 508.1, 509.1).
    /// Like `next_declarer`, the queue is read only by declaration offers, so
    /// it is not a write; the first attacker batch also marks the prefix
    /// already in combat (CR 508.4).
    pub(crate) fn begin_declaration(&mut self, role: DeclarationKind, eligible: Vec<PermanentId>) {
        let combat = self.state.combat.get_or_insert_default();
        match role {
            DeclarationKind::Attackers => {
                combat.already_attacking = combat.attack_targets.len();
                combat.attackers_to_declare = eligible;
                combat.declined_attackers.clear();
            }
            DeclarationKind::Blockers => {
                combat.blockers_to_declare = eligible;
                combat.declined_blockers.clear();
            }
        }
    }

    /// Drop the per-declaration scratch once a declaration finishes. Ending an
    /// attacker declaration returns the length of the prefix that was already
    /// attacking, which the declaration consumed.
    pub(crate) fn finish_declaration(&mut self, role: DeclarationKind) -> usize {
        let combat = self.state.combat.get_or_insert_default();
        let already_attacking = match role {
            DeclarationKind::Attackers => {
                combat.attack_tax_charged = false;
                combat.declined_attackers.clear();
                std::mem::take(&mut combat.already_attacking)
            }
            DeclarationKind::Blockers => {
                combat.declined_blockers.clear();
                0
            }
        };
        combat.detached_declarers.clear();
        already_attacking
    }

    /// Remember that the attack tax was paid for this declaration.
    pub(crate) fn mark_attack_tax_charged(&mut self) {
        if let Some(combat) = self.state.combat.as_mut() {
            combat.attack_tax_charged = true;
        }
    }

    /// CR 510.4: remember which combatants had first or double strike when
    /// the first damage step began.
    pub(crate) fn set_first_strikers(&mut self, strikers: Vec<PermanentId>) {
        if let Some(combat) = self.state.combat.as_mut() {
            combat.first_strikers = strikers;
        }
    }

    /// Start the regular damage pass after a first-strike pass.
    pub(crate) fn begin_regular_damage_step(&mut self) {
        if let Some(combat) = self.state.combat.as_mut() {
            combat.regular_damage_step = true;
        }
        self.state.turn.reset_step();
    }

    /// At stable priority with an empty stack only delayed instructions can
    /// still refer to a departed form. Pending decisions never reach this point.
    pub(crate) fn release_resolved_forms(&mut self) {
        if self.state.stack_objects.is_empty() {
            let delayed = &self.state.delayed_triggers;
            let still_watched = |object| {
                delayed.iter().any(|trigger| {
                    trigger.source_identity.object() == object
                        || trigger
                            .remembered
                            .iter()
                            .any(|binding| binding.object == object)
                })
            };
            let mut released = false;
            self.state.object_lki.retain_forms(|object| {
                let keep = still_watched(object);
                released |= !keep;
                keep
            });
            let links_before = self.state.exile_links.len();
            let zones = &self.state.zones;
            self.state.exile_links.retain(|link| {
                zones.zone_of(link.exiled_object) == Some(ZoneType::Exile)
                    && (zones.zone_of(link.source) == Some(ZoneType::Battlefield)
                        || still_watched(link.source))
            });
            if released || self.state.exile_links.len() != links_before {
                self.note_turn_or_stack_write();
            }
        }
    }

    pub(crate) fn object_lki_mut(&mut self) -> &mut PermanentLkiLog {
        self.note_turn_or_stack_write();
        &mut self.state.object_lki
    }

    pub(crate) fn spell_lki_mut(&mut self) -> &mut BTreeMap<ObjectId, SpellLki> {
        self.note_turn_or_stack_write();
        &mut self.state.spell_lki
    }

    /// Life totals feed `life` only.
    pub(crate) fn life_mut(&mut self, player: PlayerId) -> Option<&mut i32> {
        self.note_write();
        self.revisions.life += 1;
        self.state
            .players
            .get_mut(player.0)
            .map(|player| &mut player.life)
    }

    /// Speed (CR 702.179) feeds `speed` only.
    pub(crate) fn speed_mut(&mut self, player: PlayerId) -> &mut u8 {
        self.note_write();
        self.revisions.speed_and_step += 1;
        &mut self.state.players[player.0].speed
    }

    /// Record a committed life change in turn history. Returns the turn's
    /// 1-based gain ordinal when life increased.
    pub(crate) fn record_life_change(
        &mut self,
        player: PlayerId,
        old: i32,
        new: i32,
    ) -> Option<u32> {
        self.note_write();
        if new == old {
            return None;
        }
        if new > old {
            let history = self.record_players(
                player,
                &[PlayerHistoryFact::LifeGained, PlayerHistoryFact::LifeGains],
            );
            history.life_gained += old.abs_diff(new);
            super::turn::saturating_bump(&mut history.life_gains, 1);
            Some(u32::from(history.life_gains))
        } else {
            self.record_player(player, PlayerHistoryFact::LifeLost)
                .life_lost += old.abs_diff(new);
            None
        }
    }

    /// Step progress flags, which only the game loop reads.
    pub(crate) fn set_step_initialized(&mut self, value: bool) {
        self.note_decision_write();
        self.state.turn.step_initialized = value;
    }

    pub(crate) fn set_turn_based_actions_complete(&mut self, value: bool) {
        self.note_decision_write();
        self.state.turn.turn_based_actions_complete = value;
    }

    pub(crate) fn set_cleanup_priority(&mut self, value: bool) {
        self.note_decision_write();
        self.state.turn.cleanup_priority = value;
    }

    /// Leave the current step for a new cleanup step (CR 725.1d).
    pub(super) fn start_cleanup(&mut self) {
        self.note_turn_or_stack_write();
        self.revisions.speed_and_step += 1;
        self.state.turn.start_cleanup();
    }

    /// Advance to the next step; a new turn changes the active player and
    /// resets the turn histories conditions read.
    pub(super) fn advance_step_from(&mut self, step: usize, skips: &mut TurnSkips) {
        self.note_turn_or_stack_write();
        self.revisions.speed_and_step += 1;
        let turn_number = self.state.turn.turn_number;
        self.state.turn.current_step = step;
        self.state.turn.advance_step_skipping(skips);
        if self.state.turn.turn_number != turn_number {
            self.stable_sba = None;
            self.revisions.characteristics += 1;
            self.revisions.triggers += 1;
            // Rollover resets every ThisTurn fact and shifts LastTurn, so it
            // is also the only write that changes the turn number `TurnsTaken` reads.
            self.log_history(HistoryWrite::ALL);
            for index in 0..self.state.permanents.len() {
                let id = PermanentId(index);
                if self.state.permanents[id]
                    .as_ref()
                    .is_some_and(Permanent::has_turn_history)
                {
                    self.clear_permanent_turn_history(id);
                }
            }
        }
    }

    // Permanent fields with narrow or no cached readers: damage,
    // summoning sickness, activation limits, tap state, and counters.
    // Control, attachment, animation and combat status go through `DerefMut`.

    fn permanent_untracked(&mut self, permanent_id: PermanentId) -> Option<&mut Permanent> {
        self.state
            .permanents
            .get_mut(permanent_id.0)
            .and_then(Option::as_mut)
    }

    /// Whether the permanent has become tapped this turn.
    pub(crate) fn tapped_this_turn(&self, permanent_id: PermanentId) -> bool {
        self.state
            .permanents
            .get(permanent_id.0)
            .and_then(Option::as_ref)
            .is_some_and(|permanent| permanent.history.tapped_this_turn())
    }

    /// Returns whether the permanent was untapped.
    pub(crate) fn tap(&mut self, permanent_id: PermanentId) -> bool {
        self.note_turn_or_stack_write();
        self.revisions.tapped += 1;
        match self.permanent_untracked(permanent_id) {
            Some(permanent) if !permanent.tapped => {
                permanent.tap();
                true
            }
            _ => false,
        }
    }

    /// Untap (CR 122.1d): a removed stun counter advances `counters`.
    /// Returns whether the permanent went from tapped to untapped.
    pub(crate) fn untap(&mut self, permanent_id: PermanentId) -> bool {
        self.note_turn_or_stack_write();
        self.revisions.tapped += 1;
        let Some(permanent) = self.permanent_untracked(permanent_id) else {
            return false;
        };
        let removes_stun = permanent.tapped && permanent.counter_count(CounterKind::Stun) > 0;
        let untapped = permanent.untap();
        if removes_stun {
            self.stable_sba = None;
            self.revisions.counters += 1;
        }
        untapped
    }

    /// Direct tap-state edit without a rules untap or a stun-counter spend.
    pub(super) fn set_tapped(&mut self, permanent: PermanentId, tapped: bool) {
        self.note_turn_or_stack_write();
        self.revisions.tapped += 1;
        self.permanent_untracked(permanent)
            .expect("live permanent")
            .tapped = tapped;
    }

    #[inline(always)]
    pub(super) fn any_phased_out(&self) -> bool {
        self.phased_out_count > 0
    }

    /// Clear a retired permanent slot, updating the phased-out count if needed.
    pub(super) fn clear_permanent_slot(&mut self, id: PermanentId) {
        self.invalidate_all();
        if self.state.permanents[id]
            .take()
            .is_some_and(|p| p.phased_out)
        {
            self.phased_out_count = self.phased_out_count.saturating_sub(1);
        }
    }

    /// Flip a permanent's CR 702.26b phased-out status, maintaining the O(1)
    /// fast-path counter and evicting derived caches.
    pub(super) fn set_phased_out(&mut self, permanent: PermanentId, phased_out: bool) {
        self.invalidate_all();
        if let Some(p) = self.permanent_untracked(permanent) {
            if p.set_phased_out(phased_out) {
                if phased_out {
                    self.phased_out_count = self.phased_out_count.saturating_add(1);
                } else {
                    self.phased_out_count = self.phased_out_count.saturating_sub(1);
                }
            }
        }
    }

    /// Edit status or designation fields that layers, statics and triggers
    /// read (designations, Class level); evicts every derived cache explicitly.
    /// Callers test for a no-op before borrowing mutably.
    pub(super) fn edit_permanent<R>(
        &mut self,
        permanent: PermanentId,
        edit: impl FnOnce(&mut Permanent) -> R,
    ) -> Option<R> {
        self.invalidate_all();
        let permanent = self.permanent_untracked(permanent)?;
        Some(edit(permanent))
    }

    /// Remember a mode chosen by "hasn't been chosen" triggers. Nothing
    /// derived reads it, so no cache is evicted.
    pub(super) fn record_chosen_mode(
        &mut self,
        permanent: PermanentId,
        mode: usize,
        this_turn: bool,
    ) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent) {
            permanent.record_chosen_mode(mode, this_turn);
        }
    }

    pub(super) fn set_damage(&mut self, permanent: PermanentId, damage: i32) {
        self.note_write();
        let permanent = self.permanent_untracked(permanent).expect("live permanent");
        permanent.damage = damage;
        if damage == 0 {
            permanent.deathtouch_damage = false;
        }
    }

    /// Write one fact of this turn's `PlayerTurnHistory`; only boards reading
    /// that fact are evicted.
    pub(crate) fn record_player(
        &mut self,
        player: PlayerId,
        fact: PlayerHistoryFact,
    ) -> &mut super::turn::PlayerTurnHistory {
        self.record_players(player, &[fact])
    }

    /// `record_player` for a site that writes several facts at once.
    pub(crate) fn record_players(
        &mut self,
        player: PlayerId,
        facts: &[PlayerHistoryFact],
    ) -> &mut super::turn::PlayerTurnHistory {
        self.note_turn_or_stack_write();
        for &fact in facts {
            self.log_history(HistoryWrite::player(fact, HistoryTurn::ThisTurn));
        }
        &mut self.state.turn.history[player.0]
    }

    /// The speed trigger's once-a-turn latch; no layer reads it, so no board
    /// is evicted.
    pub(crate) fn mark_speed_trigger_fired(&mut self, player: PlayerId) {
        self.note_turn_or_stack_write();
        self.state.turn.history[player.0].speed_trigger_fired = true;
    }

    /// Record a completed draw and return its ordinal for draw triggers.
    pub(super) fn record_draw(&mut self, player: PlayerId) -> u32 {
        self.note_turn_or_stack_write();
        if player == self.state.turn.active_player {
            self.state.turn.active_drew_this_step = true;
        }
        let history = self.record_player(player, PlayerHistoryFact::CardsDrawn);
        history.cards_drawn += 1;
        history.cards_drawn
    }

    /// Record a battlefield entry for "entered under your control this turn".
    pub(crate) fn record_entered(&mut self, object: ObjectId, controller: PlayerId) {
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::object(HistoryReads::ENTRY));
        self.log_history(HistoryWrite::object(HistoryReads::ENTERED_PERMANENTS));
        self.state.turn.entered_this_turn.push((object, controller));
    }

    pub(crate) fn record_damage_dealt(&mut self, permanent: PermanentId) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent) {
            if permanent.history.record_dealt() {
                self.log_history(HistoryWrite::object(HistoryReads::DAMAGE_DEALT));
            }
        }
    }

    /// This incarnation has now dealt damage (CR 120.2). Written only for
    /// matches whose cards read it.
    pub(crate) fn record_damage_ever_dealt(&mut self, permanent: PermanentId) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent) {
            if permanent.history.record_dealt_ever() {
                self.log_history(HistoryWrite::object(HistoryReads::SOURCE_DAMAGE));
            }
        }
    }

    pub(crate) fn record_combat_damage_dealt(&mut self, permanent: PermanentId) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent) {
            if permanent.history.record_dealt_combat() {
                self.log_history(HistoryWrite::object(HistoryReads::SOURCE_COMBAT_DAMAGE));
            }
        }
    }

    /// Trigger matching and resolution read hits directly. Neither the layer
    /// board nor the index of potential trigger sources depends on them.
    pub(crate) fn damage_history_mut(&mut self) -> &mut DamageHistory {
        self.note_turn_or_stack_write();
        &mut self.state.turn.damage_pairs
    }

    /// Play grants and spent-route records are read by legality and the
    /// action space, never by layered characteristics or trigger sources.
    pub(crate) fn cast_permissions_mut(
        &mut self,
    ) -> &mut crate::flow::cast_permission::CastPermissions {
        self.note_turn_or_stack_write();
        &mut self.state.cast_permissions
    }

    /// Link `exiled_object` to `source` (CR 607.2a), stamped with this turn.
    pub(crate) fn link_exile(
        &mut self,
        source: ObjectId,
        ability_set: crate::state::ability::AbilitySet,
        exiled_object: ObjectId,
        return_to: Option<ZoneType>,
    ) {
        let turn = self.turn.turn_number;
        self.exile_links_mut()
            .push(crate::flow::trigger::ExileLink {
                source,
                ability_set,
                exiled_object,
                turn,
                return_to,
            });
    }

    /// Links from a source to the cards it exiled. Layers read them through
    /// `ExiledWithSource*` watches on the graveyard/exile revision and the
    /// SBA pass through the same slot, so a write advances it.
    pub(crate) fn exile_links_mut(&mut self) -> &mut Vec<crate::flow::trigger::ExileLink> {
        self.note_write();
        self.revisions.graveyard_and_exile += 1;
        &mut self.state.exile_links
    }

    /// Library order is read by draws, scry and search, never by layered
    /// characteristics or trigger sources.
    pub(crate) fn shuffle_library_excluding(&mut self, player: PlayerId, excluded: &[ObjectId]) {
        self.note_turn_or_stack_write();
        let state = &mut self.state;
        state
            .zones
            .shuffle_library_excluding(player, excluded, &mut state.rng);
    }

    /// Move `object` to `index` within its library without a rules move.
    pub(crate) fn reposition_library(&mut self, owner: PlayerId, object: ObjectId, index: usize) {
        self.note_turn_or_stack_write();
        self.state
            .zones
            .reposition(ZoneType::Library, owner, object, index);
    }

    pub(crate) fn swap_library(&mut self, owner: PlayerId, a: usize, b: usize) {
        self.note_turn_or_stack_write();
        self.state.zones.swap(ZoneType::Library, owner, a, b);
    }

    pub(crate) fn shuffle_library_canonical(&mut self, owner: PlayerId, rng: &mut impl rand::Rng) {
        self.note_turn_or_stack_write();
        self.state
            .zones
            .shuffle_canonical(ZoneType::Library, owner, rng);
    }

    /// Deal `player`'s hand and library to new physical cards. A changed hand
    /// size moves `CardsInHand` readers and the SBA pass; a pure reorder
    /// keeps both.
    pub(crate) fn reassign_hidden(
        &mut self,
        player: PlayerId,
        hand: Vec<ObjectId>,
        library: Vec<ObjectId>,
    ) {
        if self.state.zones.size(ZoneType::Hand, player) == hand.len() {
            self.note_turn_or_stack_write();
        } else {
            self.note_write();
            self.revisions.hand += 1;
        }
        self.state.reassign_hidden(player, hand, library);
    }

    /// Objects remembered by pending, placing, stacked and delayed triggers.
    pub(super) fn trigger_bindings_mut(
        &mut self,
    ) -> impl Iterator<Item = &mut crate::state::binding::ObjectBinding> {
        self.note_turn_or_stack_write();
        self.state.trigger_bindings_mut()
    }

    /// CR 704.5b: a draw from an empty library, until the next SBA check.
    /// Read only by the SBA pass.
    pub(crate) fn set_drew_when_empty(&mut self, player: PlayerId, drew: bool) {
        self.note_write();
        self.state.players[player.0].drew_when_empty = drew;
    }

    /// Change a player's counters; reports whether the total moved.
    pub(crate) fn change_player_counters(
        &mut self,
        player: PlayerId,
        kind: CounterKind,
        delta: i32,
    ) -> bool {
        self.note_write();
        let changed = self.state.players[player.0].counters.change(kind, delta);
        if changed {
            self.revisions.counters += 1;
        }
        changed
    }

    /// The active player played a land this turn.
    pub(crate) fn record_land_play(&mut self) {
        self.note_turn_or_stack_write();
        self.state.turn.lands_played += 1;
    }

    /// The exact source took its ability's once-each-turn option.
    pub(crate) fn record_ability_trigger(&mut self, key: crate::state::ability::AbilityKey) {
        self.note_turn_or_stack_write();
        self.state.turn.ability_uses_this_turn.increment(key);
    }

    /// Count a resolution of `key` this turn and return the new total.
    pub(crate) fn record_ability_resolution(
        &mut self,
        key: crate::state::ability::AbilityKey,
    ) -> u32 {
        self.note_turn_or_stack_write();
        self.state.turn.ability_resolutions_this_turn.increment(key)
    }

    /// CR 514.3a: a further cleanup step of the same turn.
    pub(crate) fn repeat_cleanup_step(&mut self) {
        debug_assert_eq!(
            self.state.turn.current_step_kind(),
            crate::flow::turn::StepKind::Cleanup
        );
        self.note_turn_or_stack_write();
        self.state.turn.start_cleanup();
    }

    pub(crate) fn push_additional_combat(&mut self, combat: crate::flow::turn::AdditionalCombat) {
        self.note_turn_or_stack_write();
        self.state.turn.additional_combats.push(combat);
    }

    pub(crate) fn add_additional_step(&mut self, step: crate::state::ability::AdditionalStep) {
        self.note_turn_or_stack_write();
        *self.state.turn.additional_steps_mut(step) += 1;
    }

    pub(crate) fn push_extra_turn(&mut self, turn: crate::flow::turn::ExtraTurn) {
        self.note_turn_or_stack_write();
        self.state.turn.extra_turns.push(turn);
    }

    pub(crate) fn push_player_control(&mut self, control: crate::flow::turn::PlayerControl) {
        self.note_turn_or_stack_write();
        self.state.turn.player_controls.push(control);
    }

    pub(crate) fn take_turn_beginning(&mut self) -> Option<Box<crate::flow::turn::ExtraTurn>> {
        self.state.turn.beginning.as_ref()?;
        self.note_turn_or_stack_write();
        self.state.turn.beginning.take()
    }

    pub(crate) fn start_control_interval(&mut self) {
        self.note_turn_or_stack_write();
        self.state.turn.start_control_interval();
    }

    /// An appearance arrived in a graveyard this turn.
    pub(crate) fn record_graveyard_arrival(&mut self, object: ObjectId, origin: GraveyardArrival) {
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::object(HistoryReads::GRAVEYARD_ARRIVAL));
        if origin == GraveyardArrival::Discarded {
            self.log_history(HistoryWrite::object(HistoryReads::DISCARDED));
        }
        self.state.turn.record_graveyard_arrival(object, origin);
    }

    /// The hand appearance of a card just drawn.
    pub(crate) fn record_drawn_card(&mut self, object: ObjectId) {
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::object(HistoryReads::DRAWN));
        self.state.turn.drawn_this_turn.push(object);
    }

    /// `by` put a counter of `kind` on `object` this turn.
    pub(crate) fn record_counter_put(
        &mut self,
        object: ObjectId,
        by: PlayerId,
        kind: crate::state::permanent::CounterKind,
    ) {
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::object(HistoryReads::COUNTERS_PUT));
        self.log_history(HistoryWrite::object(HistoryReads::SOURCE_COUNTERS_PUT));
        self.state.turn.record_counter_put(object, by, kind);
    }

    /// `crewer` was tapped to crew `vehicle` this turn.
    pub(crate) fn record_crew(&mut self, crewer: ObjectId, vehicle: ObjectId) {
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::object(HistoryReads::CREWED));
        self.state.turn.record_crew(crewer, vehicle);
    }

    /// `player` cast a spell this turn.
    pub(crate) fn record_cast(&mut self, player: PlayerId, mut cast: super::turn::RecordedCast) {
        cast.ordinal = self.state.turn.spells_cast_so_far();
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::player(
            PlayerHistoryFact::SpellsCast,
            HistoryTurn::ThisTurn,
        ));
        self.state.turn.casts_mut().this_turn[player.0].push(cast);
    }

    /// `object` was declared as an attacker this turn and this combat.
    pub(crate) fn record_attack(&mut self, object: ObjectId) {
        self.note_turn_or_stack_write();
        self.log_history(HistoryWrite::object(HistoryReads::ATTACKS));
        self.state.turn.record_attack(object);
        if let Some(combat) = self.state.combat.as_mut() {
            combat.attacked.push(object);
        }
    }

    /// Record a distinct source appearance that dealt combat damage to a
    /// player.
    pub(crate) fn record_combat_hit_source(&mut self, hit: super::turn::CombatHitSource) {
        if !self.state.turn.combat_hit_sources.contains(&hit) {
            self.note_turn_or_stack_write();
            self.log_history(HistoryWrite::object(HistoryReads::COMBAT_HITS));
            self.state.turn.combat_hit_sources.push(hit);
        }
    }

    pub(crate) fn mark_damage(&mut self, permanent_id: PermanentId, amount: i32, deathtouch: bool) {
        self.note_write();
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            let first = amount > 0 && !permanent.history.taken_this_turn();
            permanent.take_damage(amount);
            if deathtouch && amount > 0 {
                permanent.deathtouch_damage = true;
            }
            if first {
                self.log_history(HistoryWrite::object(HistoryReads::DAMAGE_TAKEN));
            }
        }
    }

    /// CR 120.3d: wither and infect damage mark nothing, but the creature was still
    /// dealt damage (and deathtouch damage) this turn.
    pub(crate) fn mark_wither_damage(&mut self, permanent_id: PermanentId, deathtouch: bool) {
        self.note_write();
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            let first = permanent.history.record_taken();
            if deathtouch {
                permanent.deathtouch_damage = true;
            }
            if first {
                self.log_history(HistoryWrite::object(HistoryReads::DAMAGE_TAKEN));
            }
        }
    }

    /// Expire the deathtouch record without changing marked damage or caches.
    pub(super) fn clear_deathtouch_damage(&mut self) {
        let mut cleared = false;
        for permanent in self.state.permanents.iter_mut().flatten() {
            if permanent.deathtouch_damage {
                permanent.deathtouch_damage = false;
                cleared = true;
            }
        }
        if cleared {
            self.note_write();
        }
    }

    pub(crate) fn mark_dealt_damage(&mut self, permanent_id: PermanentId) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            if permanent.history.record_taken() {
                self.log_history(HistoryWrite::object(HistoryReads::DAMAGE_TAKEN));
            }
        }
    }

    /// Change `kind` counters on `permanent_id` by `delta`. Returns the new
    /// total when the count changed. `+1/+1`, `-1/-1`, and keyword counters
    /// feed characteristics directly; every other kind feeds `counters` only.
    pub fn change_counters(
        &mut self,
        permanent_id: PermanentId,
        kind: CounterKind,
        delta: i32,
    ) -> Option<i32> {
        self.note_write();
        let is_keyword = kind.keyword().is_some();
        let timestamp = (delta > 0 && is_keyword).then(|| self.state.id_gen.next_timestamp());
        let permanent = self.permanent_untracked(permanent_id)?;
        if !permanent.change_counters(kind, delta) {
            return None;
        }
        if let Some(timestamp) = timestamp {
            permanent.keyword_counter_timestamps.insert(kind, timestamp);
        }
        let total = permanent.counter_count(kind);
        let object = permanent.object;
        if total == 0 {
            permanent.keyword_counter_timestamps.remove(&kind);
            // CR 611.2b: effects that last while it has the counter end.
            let ends = |effect: &crate::state::effect::ContinuousEffect| {
                effect.duration
                    == crate::state::effect::EffectDuration::WhileAffectedHasCounter(kind)
                    && effect.affects_object(object)
            };
            if self.state.effects.iter().any(ends) {
                self.state.effects.retain(|effect| !ends(effect));
                self.revisions.characteristics += 1;
            }
        }
        if is_keyword || kind.modifies_pt() {
            self.revisions.characteristics += 1;
        } else {
            self.revisions.counters += 1;
        }
        Some(total)
    }

    pub(crate) fn clear_damage(&mut self, permanent_id: PermanentId) {
        self.note_write();
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            permanent.clear_damage();
        }
    }

    pub(crate) fn clear_summoning_sickness(&mut self, permanent_id: PermanentId) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            permanent.without_continuous_control = false;
        }
    }

    pub(crate) fn clear_permanent_turn_history(&mut self, permanent_id: PermanentId) {
        self.note_turn_or_stack_write();
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            permanent.clear_turn_history();
        }
    }

    /// Record an activation against the ability's use limits.
    pub(crate) fn record_activation(
        &mut self,
        permanent_id: PermanentId,
        identity: (AbilitySet, AbilitySlot),
        ability: &ActivatedAbilityDefinition,
    ) {
        self.note_turn_or_stack_write();
        if !ability.is_use_limited() {
            return;
        }
        if let Some(permanent) = self.permanent_untracked(permanent_id) {
            permanent.record_activation(identity, ability);
        }
    }

    // Mana pools feed `mana_pools` only.

    pub(crate) fn mana_pool_mut(&mut self, player: PlayerId) -> &mut ManaPool {
        self.note_turn_or_stack_write();
        self.revisions.mana_pools += 1;
        &mut self.state.players[player.0].mana_pool
    }

    // Zone changes feed the derivations that read the zones they touch.

    /// Append an unzoned token or spell copy. Layer inputs change when it enters a zone.
    pub(super) fn allocate_unzoned_object(
        &mut self,
        object: crate::state::game_object::Object,
    ) -> ObjectId {
        self.note_write();
        self.transients_checked = false;
        self.state.objects.push(object);
        self.state.object_to_permanent.push(None);
        self.state.zones.allocate()
    }

    /// Mint the appearance `object` becomes in `holder`'s `to_zone` (CR
    /// 400.7) and return it: the slot's next generation, with the row's
    /// base and entry values consumed together. Characteristics read the
    /// battlefield and graveyards; the trigger index reads the battlefield;
    /// a hidden-zone move invalidates nothing. Only a battlefield object's
    /// identity reaches a cached derivation (through its effect records and
    /// static attachments).
    pub(crate) fn mint_appearance(
        &mut self,
        appearance: LatestAppearance,
        holder: PlayerId,
        to_zone: ZoneType,
        entry_copy: bool,
    ) -> Transition {
        let object = appearance.id();
        self.note_write();
        let from_zone = self.state.zones.zone_of(object);
        if object.slot() >= self.state.cards.len() {
            self.transients_checked = false;
        }
        if from_zone == Some(ZoneType::Library) {
            self.forget_library_appearance(self.state.objects[object.slot()].owner, object);
        }
        if to_zone == ZoneType::Hand || from_zone == Some(ZoneType::Hand) {
            self.revisions.hand += 1;
        }
        let touches = |zone: ZoneType| matches!(zone, ZoneType::Battlefield | ZoneType::Graveyard);
        if touches(to_zone) || from_zone.is_some_and(touches) {
            self.revisions.characteristics += 1;
        }
        let reads_delve_zones = |zone| matches!(zone, ZoneType::Graveyard | ZoneType::Exile);
        if reads_delve_zones(to_zone) || from_zone.is_some_and(reads_delve_zones) {
            self.revisions.graveyard_and_exile += 1;
        }
        let supplies_rules = |zone| matches!(zone, ZoneType::Battlefield | ZoneType::Command);
        if supplies_rules(to_zone) || from_zone.is_some_and(supplies_rules) {
            self.board_features.take();
        }
        if to_zone == ZoneType::Battlefield || from_zone == Some(ZoneType::Battlefield) {
            self.revisions.triggers += 1;
        }
        assert!(
            self.state.zones.is_latest(object),
            "retired mint appearance"
        );
        self.state.object_counters.remove(&object);
        self.state.objects[object.slot()].mint_appearance(from_zone, to_zone, entry_copy);
        // After minting: a face-down, copied, or transformed card regains its
        // printed abilities only on the new appearance.
        if to_zone == ZoneType::Graveyard
            && has_graveyard_trigger(&self.state.objects[object.slot()].abilities)
        {
            self.graveyard_triggers_absent.set(false);
            self.board_features.take();
        }
        let arrival = self
            .state
            .zones
            .move_object(&self.state.objects, object, holder, to_zone);
        Transition::minted(appearance, arrival)
    }
}

/// Whether any of `abilities` functions from its owner's graveyard (CR 113.6k).
pub(super) fn has_graveyard_trigger(abilities: &[crate::state::ability::Ability]) -> bool {
    abilities.iter().any(|ability| {
        let crate::state::ability::Ability::Triggered { condition, .. } = ability;
        matches!(
            condition,
            crate::state::ability::TriggerCondition::InGraveyard { .. }
        )
    })
}

/// Formats as the state alone: the revisions are bookkeeping, not game state.
impl std::fmt::Debug for TrackedState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.state.fmt(f)
    }
}

impl Deref for TrackedState {
    type Target = GameState;

    fn deref(&self) -> &GameState {
        &self.state
    }
}

impl TrackedState {
    pub(super) fn invalidate_all(&mut self) {
        self.board_features.take();
        self.transients_checked = false;
        self.graveyard_triggers_absent.set(false);
        self.revisions.characteristics += 1;
        self.revisions.mana_pools += 1;
        self.revisions.tapped += 1;
        self.revisions.triggers += 1;
        self.revisions.life += 1;
        self.revisions.speed_and_step += 1;
        self.revisions.counters += 1;
        self.log_history(HistoryWrite::ALL);
        self.revisions.hand += 1;
        self.revisions.graveyard_and_exile += 1;
        self.note_write();
    }
}

impl DerefMut for TrackedState {
    fn deref_mut(&mut self) -> &mut GameState {
        self.invalidate_all();
        &mut self.state
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum CombatDamagePass {
    FirstStrike,
    NormalWithFirstStrike,
    Normal,
}

/// The currently published external decision together with any objects folded
/// into its surviving actions. Pairing them behind one `Option` ensures aliases
/// can never outlive or drift from their action space.
#[derive(Clone, Debug)]
pub(crate) struct PublishedDecision {
    pub(crate) space: ActionSpace,
    pub(crate) aliases: crate::flow::interchangeable::ActionAliases,
}

/// Exact object bindings issued through semantic decision frames. Empty is
/// always `None`, so a fresh game allocates nothing and clones share one map.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CandidateBindings(Option<Arc<BTreeMap<ObjectCandidateAddress, ObjectId>>>);

impl CandidateBindings {
    pub(crate) fn get(&self, address: &ObjectCandidateAddress) -> Option<&ObjectId> {
        self.0.as_ref()?.get(address)
    }

    pub(crate) fn insert(&mut self, address: ObjectCandidateAddress, object: ObjectId) {
        Arc::make_mut(self.0.get_or_insert_with(Default::default)).insert(address, object);
    }

    pub(crate) fn retain(&mut self, mut keep: impl FnMut(&ObjectCandidateAddress) -> bool) {
        let Some(map) = self.0.as_mut() else { return };
        if map.keys().all(&mut keep) {
            return;
        }
        let map = Arc::make_mut(map);
        map.retain(|address, _| keep(address));
        if map.is_empty() {
            self.0 = None;
        }
    }

    pub(crate) fn keys(&self) -> impl Iterator<Item = &ObjectCandidateAddress> {
        self.0.iter().flat_map(|map| map.keys())
    }
}

impl Game {
    /// Clear the published external decision and its folded-object aliases.
    pub fn clear_published_decision(&mut self) {
        self.published_decision = None;
    }

    /// Mutable access to the published action space for test forging. Clears
    /// folded aliases so edited actions never carry stale alias pairs.
    #[doc(hidden)]
    pub fn action_space_mut(&mut self) -> Option<&mut ActionSpace> {
        let decision = Arc::make_mut(self.published_decision.as_mut()?);
        decision.aliases = None;
        Some(&mut decision.space)
    }

    #[cfg(test)]
    pub(crate) fn set_unfolded_action_space(&mut self, space: Option<ActionSpace>) {
        self.published_decision = space.map(|space| {
            Arc::new(PublishedDecision {
                space,
                aliases: None,
            })
        });
    }
}

#[derive(Debug)]
pub struct Game {
    pub(crate) pool_history_reads: super::history_reads::HistoryReads,
    /// Whether any card in the match may have morph or suspend, so priority
    /// skips scanning each hand card's statics for them. Always set for a
    /// closed decklist, whose hidden cards a sampled world may replace.
    pub(crate) pool_morph_or_suspend: bool,
    /// Private counters allocated only when enabled. Search clones omit them;
    /// rollback snapshots preserve them. Never hashed or exposed to policies.
    pub(crate) statistics: Option<Box<crate::flow::statistics::Statistics>>,
    pub(crate) ability_coverage: Option<Box<crate::flow::ability_coverage::AbilityCoverageSink>>,
    /// Captured copy identities exist only while a diagnostic sink is enabled.
    pub(crate) capture_originals: Option<
        std::sync::Arc<std::collections::BTreeMap<usize, crate::flow::card_capture::CardSnapshot>>,
    >,
    pub(crate) capture_drawing: Option<ObjectId>,
    /// The capture payload is allocated only for games that record it.
    pub(crate) card_capture: Option<Box<crate::flow::card_capture::CardCapture>>,
    #[cfg(any(test, feature = "python"))]
    pub(crate) external_trigger_batch: Option<Box<super::external_position::ExternalTriggerBatch>>,
    pub(crate) committed_choices: Option<std::sync::Arc<Vec<(usize, usize)>>>,
    /// Academy's told facts; like `statistics`, omitted by search clones,
    /// kept by rollback snapshots, never hashed.
    pub(crate) presentation: Option<Box<crate::flow::presentation::PresentationSink>>,
    pub(crate) public_facts: Option<Box<crate::agent::public_facts::PublicFactLog>>,
    pub state: TrackedState,
    /// Characteristics, static sources and trigger sources derived from
    /// `state` at its current revisions; cloned with it (its `Arc`s are
    /// immutable), never hashed.
    pub(crate) derived: RefCell<DerivedCache>,
    /// Bounded exact payment queries; copied by value on forks, never hashed.
    pub(crate) payment_cache: RefCell<crate::flow::mana::PaymentCache>,
    /// One-shot actions bridging payment advancement and publication.
    pub(crate) staged_announced: RefCell<Option<super::mana::StagedAnnouncedActions>>,
    /// Derived public suffix, updated only by emit; excluded from rules-state
    /// hashing like other projections. Ordinary observation reads share it.
    pub(crate) decision_memory_enabled: bool,
    pub(crate) decision_memory_include_own: bool,
    /// Cleared on unobserved forks and playouts, which never show a viewer.
    pub(crate) record_viewer_history: bool,
    /// Viewer who supplied the opponent deck for this hypothesized branch.
    pub(crate) hypothesized_for: crate::known_decklist::HypothesisSeat,
    /// Monotone opponent deck evidence indexed by `viewer.0` (copy-on-write).
    pub(crate) seen: Option<Arc<[crate::known_decklist::SeenLedger; 2]>>,
    pub(crate) decision_memory: [crate::agent::decision_memory::DecisionLog; 2],
    pub(crate) policy_history: crate::agent::policy_history::HistoryWindow,
    pub skip_trivial: bool,
    pub mana_floats: [ManaFloats; 2],
    pub mana_payment: [ManaPayment; 2],
    /// Published external decision and its folded-object aliases. Aliases stay
    /// outside the rules-state witness and cannot outlive their action space.
    pub(crate) published_decision: Option<Arc<PublishedDecision>>,
    /// Monotonic identity for the currently published external decision.
    ///
    /// This is deliberately narrower than the Game protocol's match revision
    /// and prompt authority. Clones retain it so a command can be evaluated on
    /// an exact search fork, while publishing any later decision invalidates
    /// commands decoded from an older structured offer set.
    pub(crate) decision_epoch: u64,
    /// Authority-private exact bindings for object candidates already
    /// published through semantic DecisionFrames. This derived index is not
    /// part of the rules-state witness or client wire representation.
    pub(crate) semantic_object_candidates: RefCell<CandidateBindings>,
    pub pending_choice: Option<PendingChoice>,
    /// Collapsed action spaces. Historical replay digests include this count.
    pub skip_trivial_count: usize,
    /// Forced passes consumed directly in tick_priority, before a space exists.
    pub(crate) skipped_priority_passes: usize,
}

// Inline footprint on 64-bit hosts. Remeasure heap traffic and live banks
// with bench_footprint before raising a ceiling. Object and Permanent repeat
// for each occupied row. TrackedState holds the revision counters beside
// GameState. Test builds add search counters to the payment cache, so the
// ceilings measure the shipped layout only.
#[cfg(all(target_pointer_width = "64", not(test)))]
const _: () = {
    use crate::state::game_object::Object;
    use std::mem::size_of;

    assert!(size_of::<Object>() <= 40);
    assert!(size_of::<Permanent>() <= 176);
    assert!(size_of::<GameState>() <= 4096);
    assert!(size_of::<TrackedState>() <= 4136);
    assert!(size_of::<Game>() <= 5248);
    // Debug's validated write count adds 4 bytes after the ten revisions.
    let cache_limit = if cfg!(debug_assertions) { 120 } else { 112 };
    assert!(size_of::<DerivedCache>() <= cache_limit);
    // Cloned on every stack object, event, and departure; box rare fields.
    assert!(size_of::<crate::state::ability::Effect>() <= 216);
    assert!(size_of::<crate::state::ability::TargetRequirement>() <= 400);
    assert!(size_of::<crate::state::card::ActivatedAbilityDefinition>() <= 160);
    assert!(size_of::<crate::state::card::AlternativeCost>() <= 272);
    assert!(size_of::<super::proposed_event::ProposedEvent>() <= 248);
    assert!(size_of::<super::proposed_event::PendingEvent>() <= 496);
    assert!(size_of::<crate::state::game_object::PermanentLki>() <= 192);
};

/// What a [`Game`] fork keeps of its parent's presentation-side state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BranchClone {
    /// Everything but diagnostic sinks.
    Exact,
    /// A search branch that will read fresh observations: drops the parent's
    /// undrained observation events and issued candidate bindings.
    Observed,
    /// A private rules probe or playout: also records no viewer history.
    Unobserved,
}

impl Clone for Game {
    fn clone(&self) -> Self {
        self.clone_branch(BranchClone::Exact)
    }
}

impl Game {
    /// Fork for a search branch that reads fresh observations.
    pub(crate) fn fork_observed(&self) -> Self {
        self.clone_branch(BranchClone::Observed)
    }

    /// Fork for a private playout or rules probe that never shows a viewer.
    pub(crate) fn fork_unobserved(&self) -> Self {
        self.clone_branch(BranchClone::Unobserved)
    }

    /// Stop recording viewer history on a fork that will only be played out.
    pub(crate) fn enter_unobserved_playout(&mut self) {
        self.record_viewer_history = false;
        self.seen = None;
        self.state.observation_events_mut().clear();
        *self.semantic_object_candidates.get_mut() = Default::default();
    }

    fn clone_branch(&self, mode: BranchClone) -> Self {
        let exact = mode == BranchClone::Exact;
        let unobserved = mode == BranchClone::Unobserved;
        Self {
            state: if exact {
                self.state.clone()
            } else {
                self.state.clone_without_observation_events()
            },
            pool_history_reads: self.pool_history_reads,
            pool_morph_or_suspend: self.pool_morph_or_suspend,
            derived: RefCell::new(self.derived.borrow().clone()),
            payment_cache: self.payment_cache.clone(),
            staged_announced: Default::default(),
            policy_history: self.policy_history.clone(),
            decision_memory: self.decision_memory.clone(),
            // Search branches retain past facts but never record hypothetical choices.
            decision_memory_enabled: false,
            decision_memory_include_own: self.decision_memory_include_own,
            record_viewer_history: self.record_viewer_history && !unobserved,
            hypothesized_for: self.hypothesized_for,
            seen: if unobserved { None } else { self.seen.clone() },
            skip_trivial: self.skip_trivial,
            mana_floats: self.mana_floats,
            mana_payment: self.mana_payment,
            published_decision: self.published_decision.clone(),
            decision_epoch: self.decision_epoch,
            semantic_object_candidates: if exact {
                self.semantic_object_candidates.clone()
            } else {
                Default::default()
            },
            pending_choice: self.pending_choice.clone(),
            skip_trivial_count: self.skip_trivial_count,
            skipped_priority_passes: self.skipped_priority_passes,
            card_capture: None,
            #[cfg(any(test, feature = "python"))]
            external_trigger_batch: None,
            committed_choices: None,
            statistics: None,
            ability_coverage: None,
            presentation: None,
            public_facts: None,
            capture_drawing: None,
            capture_originals: Default::default(),
        }
    }
}

impl Game {
    pub fn take_observation_events(&mut self) -> Vec<GameEvent> {
        std::mem::take(self.state.observation_events_mut())
    }
}
