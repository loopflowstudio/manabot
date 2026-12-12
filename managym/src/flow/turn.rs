use std::{
    ops::{Bound, RangeBounds},
    sync::Arc,
};

use ecow::EcoVec;

use crate::state::{
    ability::{
        AbilityKey, Actor, AdditionalStep, DayNight, Effect, HistoryTurn, KeywordAction,
        PlayerControlDuration, TurnCount, TurnOccurrence,
    },
    game_object::{AbilitySource, ObjectId, PlayerId},
    predicate::{CardPredicate, GraveyardArrival},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[repr(i32)]
pub enum PhaseKind {
    // CR 500.1 — Turn phases in order.
    Beginning = 0,
    PrecombatMain = 1,
    Combat = 2,
    PostcombatMain = 3,
    Ending = 4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize)]
#[repr(i32)]
pub enum StepKind {
    // CR 501-514 — Step order for a standard two-player turn.
    Untap = 0,
    Upkeep = 1,
    Draw = 2,
    Main = 3,
    BeginningOfCombat = 4,
    DeclareAttackers = 5,
    DeclareBlockers = 6,
    /// CR 510.4 — Additional damage step for first strike or double strike.
    FirstStrikeCombatDamage = 7,
    CombatDamage = 8,
    EndOfCombat = 9,
    PostcombatMain = 10,
    End = 11,
    Cleanup = 12,
}

// Viewer JSON uses the public enum names. The integer column belongs to
// captures written through 0.2.x and is independent of the enum's order.
macro_rules! turn_wire_names {
    ($kind:ident { $($variant:ident => ($name:literal, $code:literal)),+ $(,)? }) => {
        impl $kind {
            pub(crate) fn name(self) -> &'static str {
                match self { $(Self::$variant => $name,)+ }
            }

            pub(crate) fn from_name(name: &str) -> Option<Self> {
                match name { $($name => Some(Self::$variant),)+ _ => None }
            }

            pub(crate) fn from_legacy_code(code: i64) -> Option<Self> {
                match code { $($code => Some(Self::$variant),)+ _ => None }
            }
        }
    };
}

turn_wire_names!(PhaseKind {
    Beginning => ("BEGINNING", 0),
    PrecombatMain => ("PRECOMBAT_MAIN", 1),
    Combat => ("COMBAT", 2),
    PostcombatMain => ("POSTCOMBAT_MAIN", 3),
    Ending => ("ENDING", 4),
});

turn_wire_names!(StepKind {
    Untap => ("BEGINNING_UNTAP", 0),
    Upkeep => ("BEGINNING_UPKEEP", 1),
    Draw => ("BEGINNING_DRAW", 2),
    Main => ("PRECOMBAT_MAIN_STEP", 3),
    BeginningOfCombat => ("COMBAT_BEGIN", 4),
    DeclareAttackers => ("COMBAT_DECLARE_ATTACKERS", 5),
    DeclareBlockers => ("COMBAT_DECLARE_BLOCKERS", 6),
    FirstStrikeCombatDamage => ("COMBAT_FIRST_STRIKE_DAMAGE", 12),
    CombatDamage => ("COMBAT_DAMAGE", 7),
    EndOfCombat => ("COMBAT_END", 8),
    PostcombatMain => ("POSTCOMBAT_MAIN_STEP", 9),
    End => ("ENDING_END", 10),
    Cleanup => ("ENDING_CLEANUP", 11),
});

pub const PHASE_STEPS: [&[StepKind]; 5] = [
    // CR 500.1 — Structured phase/step progression.
    &[StepKind::Untap, StepKind::Upkeep, StepKind::Draw],
    &[StepKind::Main],
    &[
        StepKind::BeginningOfCombat,
        StepKind::DeclareAttackers,
        StepKind::DeclareBlockers,
        StepKind::CombatDamage,
        StepKind::EndOfCombat,
    ],
    &[StepKind::PostcombatMain],
    &[StepKind::End, StepKind::Cleanup],
];

/// The step position after `(phase, step)` in the turn structure (CR 500.1),
/// with no additional combat phase scheduled.
pub(super) fn position_after(phase: usize, step: usize) -> (usize, usize) {
    if step + 1 < PHASE_STEPS[phase].len() {
        (phase, step + 1)
    } else {
        ((phase + 1) % PHASE_STEPS.len(), 0)
    }
}

/// An extra turn still to be taken (CR 500.7). `during` is what its creator
/// arranged for that turn alone; it runs from `source` as the turn begins.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct ExtraTurn {
    pub player: PlayerId,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub during: Vec<Effect>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<AbilitySource>,
}

impl ExtraTurn {
    pub fn plain(player: PlayerId) -> Self {
        Self {
            player,
            during: Vec::new(),
            source: None,
        }
    }
}

/// An additional combat phase this turn (CR 500.8).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct AdditionalCombat {
    /// Only matching creatures can attack during it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub attackers: Option<CardPredicate>,
    /// An additional main phase follows it (Waves of Aggression). Such a
    /// combat begins after the current main phase ends, not at a combat's end.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub followed_by_main: bool,
    /// It begins when the current main phase ends rather than at the end of
    /// the combat under way, with no main phase invented before the next one
    /// (Full Throttle).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub after_main: bool,
}

impl AdditionalCombat {
    /// Waits for a main phase to end (CR 500.8).
    pub fn follows_main(&self) -> bool {
        self.after_main || self.followed_by_main
    }
}

/// Scheduled or active player control, in creation order. Later active
/// effects win; neither the turn's active player nor resource ownership moves.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PlayerControl {
    pub player: PlayerId,
    pub controller: PlayerId,
    pub duration: PlayerControlDuration,
    pub active: bool,
}

/// What one player has done this turn, for conditions that read turn history
/// ("if you attacked this turn", "your second card each turn"). The owner of
/// every such fact: the turn reset, the state hash and the policy's player
/// row all read this struct.
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, set_all))]
#[derive(
    Clone,
    Copy,
    Debug,
    Default,
    PartialEq,
    Eq,
    Hash,
    serde::Serialize,
    serde::Deserialize,
    schemars::JsonSchema,
)]
#[serde(deny_unknown_fields)]
pub struct PlayerTurnHistory {
    /// Declared one or more attackers (raid; CR 508.1). Creatures put onto
    /// the battlefield attacking were never declared and do not count.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub attacked: bool,
    /// The inherent speed trigger already fired this turn (CR 702.179d "only once each turn"); a countered trigger still counts.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub speed_trigger_fired: bool,
    /// Permanents this player sacrificed (CR 701.21).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub permanents_sacrificed: u16,
    /// A land entered the battlefield under this player's control.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub land_entered: bool,
    /// Cards this player drew ("your Nth card each turn").
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub cards_drawn: u32,
    /// The kinds of bending this player has done: one bit per [`Bending`]
    /// ("if you've done all four this turn").
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub bent: u8,
    /// Life this player lost (CR 119.3; damage, payment or a set life total
    /// lower than before), summed over every loss this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub life_lost: u32,
    /// Separate occurrences, independent of the amount gained.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub life_gains: u16,
    /// Mana spent by this player to cast spells this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub mana_spent_casting: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub life_gained: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub creatures_died: u16,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub permanents_left: u16,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub nonland_permanents_left: u16,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub warped_this_turn: bool,
    /// Loyalty abilities this player activated (CR 606), wherever their
    /// sources are now.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub loyalty_abilities_activated: u16,
    /// Exhaust activations this player has begun this turn (CR 702.177b).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub exhaust_abilities_activated: u16,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub cards_discarded: u16,
    /// Committed library-to-graveyard moves, including moves other than mill.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub cards_from_library_to_graveyard: u16,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub scried: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub surveilled: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub searched_library: bool,
    /// Applied noncombat damage, including damage when life totals cannot change.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub noncombat_damage_taken: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub proliferated: bool,
    /// +1/+1 counters this player put on creatures (CR 122.6), including
    /// those a creature entered the battlefield with.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub plus_one_counters_put_on_creatures: u32,
    /// Counters of any kind this player put on creatures (CR 122.6),
    /// including those a creature entered the battlefield with.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub counters_put_on_creatures: u32,
    /// Applied combat damage (CR 510.2), including damage when life totals
    /// cannot change. With `noncombat_damage_taken`, all damage dealt to
    /// this player this turn (CR 120.3).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub combat_damage_taken: u32,
    /// Equip abilities this player activated (CR 702.6a, 602.2b), counted
    /// as each is put on the stack.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub equip_abilities_activated: u16,
    /// The greatest total power of the creatures this player declared as
    /// attackers in one declaration this turn (CR 508.1a).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub max_attack_batch_power: u32,
    /// Combat phases begun during this player's turn (CR 500.8, 500.11):
    /// a skipped phase never begins.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub combat_phases: u16,
    /// End steps begun during this player's turn (CR 500.8, 513.1).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub end_steps: u16,
    /// This player has flipped a coin this turn (CR 705), whether or not
    /// their flip was replaced.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flipped_coin: bool,
    /// Lands played and spells cast this turn from anywhere other than
    /// their player's hand (CR 305.1, 601.2a).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub plays_outside_hand: u16,
    /// Cards that left this player's graveyard.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub cards_left_graveyard: u16,
    /// Cards this player owns that were put into exile, from any zone.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub cards_put_into_exile: u16,
    /// Tokens created under this player's control (CR 111.2).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub tokens_created: u16,
    /// Dilemmas this player faced (CR 700.17).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub dilemmas_faced: u16,
    /// Permanents put into this player's hand from the battlefield (CR 400.3).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    #[schemars(with = "u32")]
    pub permanents_returned_to_hand: u16,
}

impl PlayerTurnHistory {
    fn count(&self, count: TurnCount) -> Option<u32> {
        Some(match count {
            TurnCount::SpellsCast => return None,
            TurnCount::LifeGained => self.life_gained,
            TurnCount::LifeLost => self.life_lost,
            TurnCount::LoyaltyActivations => u32::from(self.loyalty_abilities_activated),
            TurnCount::EquipActivations => u32::from(self.equip_abilities_activated),
            TurnCount::CardsDiscarded => u32::from(self.cards_discarded),
            TurnCount::CardsFromLibraryToGraveyard => {
                u32::from(self.cards_from_library_to_graveyard)
            }
            TurnCount::CreaturesDied => u32::from(self.creatures_died),
            TurnCount::CardsDrawn => self.cards_drawn,
            TurnCount::PermanentsSacrificed => u32::from(self.permanents_sacrificed),
            TurnCount::PlusOneCountersPutOnCreatures => self.plus_one_counters_put_on_creatures,
            TurnCount::CountersPutOnCreatures => self.counters_put_on_creatures,
            TurnCount::DamageTaken => self.combat_damage_taken + self.noncombat_damage_taken,
            TurnCount::CombatDamageTaken => self.combat_damage_taken,
            TurnCount::NoncombatDamageTaken => self.noncombat_damage_taken,
            TurnCount::PlaysOutsideHand => u32::from(self.plays_outside_hand),
            TurnCount::CardsLeftGraveyard => u32::from(self.cards_left_graveyard),
            TurnCount::CardsPutIntoExile => u32::from(self.cards_put_into_exile),
            TurnCount::TokensCreated => u32::from(self.tokens_created),
            TurnCount::DilemmasFaced => u32::from(self.dilemmas_faced),
            TurnCount::PermanentsReturnedToHand => u32::from(self.permanents_returned_to_hand),
        })
    }

    pub fn performed(&self, action: KeywordAction) -> bool {
        match action {
            KeywordAction::Search => self.searched_library,
            KeywordAction::Scry => self.scried,
            KeywordAction::Surveil => self.surveilled,
            // Turn history has no connive column; no card asks whether you connived.
            KeywordAction::Connive => false,
            KeywordAction::Proliferate => self.proliferated,
            KeywordAction::Discard => self.cards_discarded > 0,
            KeywordAction::FaceDilemma => self.dilemmas_faced > 0,
            KeywordAction::Waterbend => self.bent & Bending::Water as u8 != 0,
            KeywordAction::Earthbend => self.bent & Bending::Earth as u8 != 0,
            KeywordAction::Firebend => self.bent & Bending::Fire as u8 != 0,
            KeywordAction::Airbend => self.bent & Bending::Air as u8 != 0,
        }
    }
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl PlayerTurnHistory {
    #[new]
    fn py_new() -> Self {
        Self::default()
    }
}

/// A kind of bending (CR 701.65–701.67 and firebending, CR 702.189); its
/// value is its bit in [`PlayerTurnHistory::bent`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[repr(u8)]
pub enum Bending {
    Water = 1,
    Earth = 2,
    Fire = 4,
    Air = 8,
}

impl Bending {
    pub const ALL: [Bending; 4] = [Bending::Water, Bending::Earth, Bending::Fire, Bending::Air];
}

/// Damage one permanent dealt another this turn. Each names its exact
/// battlefield appearance (CR 400.7). Combat damage to players is
/// [`TurnState::combat_hit_sources`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize)]
struct DamagePair(
    #[serde(serialize_with = "crate::state::game_object::exact")] ObjectId,
    #[serde(serialize_with = "crate::state::game_object::exact")] ObjectId,
);

/// Per-turn counts by ability key, sorted by key so equal logs serialize and
/// hash identically. Clones share storage until written.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TurnAbilityCounts(EcoVec<(AbilityKey, u32)>);

impl serde::Serialize for TurnAbilityCounts {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(key, count)| (key, count)))
    }
}

impl TurnAbilityCounts {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn get(&self, key: &AbilityKey) -> Option<u32> {
        self.0
            .binary_search_by(|(k, _)| k.cmp(key))
            .ok()
            .map(|i| self.0[i].1)
    }

    /// Adds one to `key`'s count and returns the new count.
    pub fn increment(&mut self, key: AbilityKey) -> u32 {
        match self.0.binary_search_by(|(k, _)| k.cmp(&key)) {
            Ok(i) => {
                let entry = &mut self.0.make_mut()[i];
                entry.1 += 1;
                entry.1
            }
            Err(i) => {
                self.0.insert(i, (key, 1));
                1
            }
        }
    }

    pub fn clear(&mut self) {
        if !self.0.is_empty() {
            self.0 = EcoVec::new();
        }
    }

    /// Sets `key`'s count outright.
    pub fn insert(&mut self, key: AbilityKey, count: u32) {
        match self.0.binary_search_by(|(k, _)| k.cmp(&key)) {
            Ok(i) => self.0.make_mut()[i].1 = count,
            Err(i) => self.0.insert(i, (key, count)),
        }
    }

    pub fn contains_key(&self, key: &AbilityKey) -> bool {
        self.get(key).is_some()
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&AbilityKey, u32)> + '_ {
        self.0.iter().map(|(key, count)| (key, *count))
    }

    pub fn keys(&self) -> impl Iterator<Item = &AbilityKey> + '_ {
        self.0.iter().map(|(key, _)| key)
    }

    /// Entries whose key lies in `bounds`, ascending.
    pub fn range(
        &self,
        bounds: impl RangeBounds<AbilityKey>,
    ) -> impl Iterator<Item = (&AbilityKey, u32)> + '_ {
        let start = match bounds.start_bound() {
            Bound::Included(k) => self.0.partition_point(|(e, _)| e < k),
            Bound::Excluded(k) => self.0.partition_point(|(e, _)| e <= k),
            Bound::Unbounded => 0,
        };
        let end = match bounds.end_bound() {
            Bound::Included(k) => self.0.partition_point(|(e, _)| e <= k),
            Bound::Excluded(k) => self.0.partition_point(|(e, _)| e < k),
            Bound::Unbounded => self.0.len(),
        };
        self.0[start..end.max(start)]
            .iter()
            .map(|(key, count)| (key, *count))
    }
}

/// Sorted by source then recipient, so each source's hits form one slice.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct DamageHistory(EcoVec<DamagePair>);

impl DamageHistory {
    pub fn record(&mut self, source: ObjectId, recipient: ObjectId) {
        let pair = DamagePair(source, recipient);
        if let Err(index) = self.0.binary_search(&pair) {
            self.0.insert(index, pair);
        }
    }

    pub fn contains(&self, source: ObjectId, recipient: ObjectId) -> bool {
        self.0.binary_search(&DamagePair(source, recipient)).is_ok()
    }

    pub fn recipients(&self, source: ObjectId) -> impl Iterator<Item = ObjectId> + '_ {
        let start = self.0.partition_point(|pair| pair.0 < source);
        self.0[start..]
            .iter()
            .take_while(move |pair| pair.0 == source)
            .map(|pair| pair.1)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Visit every `ObjectId` (source or recipient) recorded in this turn's
    /// damage history.
    pub(crate) fn visit_objects(&self, mut visit: impl FnMut(ObjectId)) {
        for DamagePair(source, recipient) in &self.0 {
            visit(*source);
            visit(*recipient);
        }
    }
}

/// A source as it dealt combat damage to a player (CR 510.2). "Was dealt
/// combat damage by a legendary creature this turn" asks what the source was
/// then, not what it has become or where it has gone (CR 608.2h).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct CombatHitSource {
    pub player: PlayerId,
    pub source: crate::state::game_object::PermanentLki,
}

/// One cast this turn: the spell's stack appearance and the printed profile
/// it was cast as. The profile outlives the appearance: once an Adventure,
/// Omen or back face leaves the stack, the card shows its front again, but
/// "if you've cast an instant or sorcery spell this turn" still asks what was
/// cast (CR 716.3, 702.181, 712.8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordedCast {
    pub object: ObjectId,
    pub profile: crate::state::card::SpellProfile,
    /// Cast from anywhere other than a hand ("from anywhere other than your
    /// hand"), read as the spell was cast.
    pub outside_hand: bool,
    /// How many spells either player had cast this turn before this one.
    /// Storm (CR 702.40a) asks it, and the seats' lists share no order.
    pub ordinal: u16,
}

/// A front-face cast from hand records `(slot, ordinal)`; anything else adds
/// its profile, and a cast from outside a hand adds `true`.
impl serde::Serialize for RecordedCast {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let Self {
            object,
            profile,
            outside_hand,
            ordinal,
        } = *self;
        if outside_hand {
            serde::Serialize::serialize(&(object, ordinal, profile, true), serializer)
        } else if profile.is_front() {
            serde::Serialize::serialize(&(object, ordinal), serializer)
        } else {
            serde::Serialize::serialize(&(object, ordinal, profile), serializer)
        }
    }
}

/// Ordered casts by seat for the current and previous turns. Shared by
/// game snapshots until a spell is cast or the turn changes.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct TurnCasts {
    #[serde(rename = "spells_cast")]
    pub this_turn: [Vec<RecordedCast>; 2],
    /// Count-only cast history from an outside referee. Never invent a
    /// source for rules that test what was cast.
    #[doc(hidden)]
    #[serde(skip_serializing_if = "no_unidentified_casts")]
    pub unidentified: [u32; 2],
    /// Seats that cast a spell in a turn before the current one (CR 601.2i:
    /// "the first spell you've cast this game"), set as each turn ends.
    #[serde(skip_serializing_if = "no_flags")]
    pub cast_in_earlier_turn: [bool; 2],
    #[serde(flatten)]
    pub previous: Option<Arc<CompletedTurn>>,
}

fn no_flags(flags: &[bool; 2]) -> bool {
    *flags == [false; 2]
}

/// The preceding turn taken, including an extra turn (CR 500.7).
#[derive(Clone, Debug, serde::Serialize)]
pub struct CompletedTurn {
    #[serde(rename = "last_turn_player")]
    pub active_player: PlayerId,
    #[serde(rename = "previous_spells_cast", skip_serializing_if = "no_casts")]
    pub casts: [Vec<RecordedCast>; 2],
    #[doc(hidden)]
    #[serde(
        rename = "previous_unidentified",
        skip_serializing_if = "no_unidentified_casts"
    )]
    pub unidentified: [u32; 2],
    #[serde(
        rename = "previous_history",
        skip_serializing_if = "crate::state::is_zero"
    )]
    pub history: [PlayerTurnHistory; 2],
}

fn no_casts(casts: &[Vec<RecordedCast>; 2]) -> bool {
    casts.iter().all(Vec::is_empty)
}

fn no_unidentified_casts(counts: &[u32; 2]) -> bool {
    *counts == [0; 2]
}

#[derive(Clone, Debug, serde::Serialize)]
pub struct TurnState {
    #[serde(skip_serializing_if = "EcoVec::is_empty")]
    pub player_controls: EcoVec<PlayerControl>,
    pub active_player: PlayerId,
    pub turn_number: u32,
    /// Completed turns by seat, used only for training trace lengths.
    #[serde(skip)]
    pub turns_completed: [u32; 2],
    /// Boundaries between a seat's main/combat segments and between turns.
    #[serde(skip)]
    pub phase_segments_completed: [u32; 2],
    pub lands_played: u32,
    #[serde(flatten)]
    pub casts: Arc<TurnCasts>,
    /// Each player's history this turn, by player index. Resets every turn.
    pub history: [PlayerTurnHistory; 2],
    /// Each graveyard arrival this turn, in order, with its origin and exact
    /// appearance. Leaving the graveyard mints a new object (CR 400.7).
    #[serde(skip_serializing_if = "EcoVec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact::<[_], _>")]
    pub graveyard_arrivals: EcoVec<(ObjectId, GraveyardArrival)>,
    /// The hand appearance of each card drawn this turn (CR 121.1), kept only
    /// while a card in the game asks which they are.
    #[serde(skip_serializing_if = "EcoVec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact::<[_], _>")]
    pub drawn_this_turn: EcoVec<ObjectId>,
    /// Each permanent that entered the battlefield this turn, as the exact
    /// appearance and the controller it entered under (CR 400.7). Its
    /// characteristics are read through the live object or its LKI
    /// (CR 603.10a), so a creature that died since still counts.
    #[serde(
        skip_serializing_if = "EcoVec::is_empty",
        serialize_with = "crate::state::game_object::exact::<[_], _>"
    )]
    pub entered_this_turn: EcoVec<(ObjectId, PlayerId)>,

    /// Positive damage one permanent dealt another this turn; combat damage
    /// to players is `combat_hit_sources`.
    #[serde(skip_serializing_if = "DamageHistory::is_empty")]
    pub damage_pairs: DamageHistory,
    /// Each distinct appearance of a source dealing combat damage to a
    /// player this turn, in the order dealt.
    #[serde(skip_serializing_if = "EcoVec::is_empty")]
    pub combat_hit_sources: EcoVec<CombatHitSource>,
    /// Sorted by exact battlefield appearance, incremented only at declaration commit.
    #[serde(
        skip_serializing_if = "EcoVec::is_empty",
        serialize_with = "crate::state::game_object::exact::<[_], _>"
    )]
    pub attacks_this_turn: EcoVec<(ObjectId, u32)>,
    /// Exact `(crewer, vehicle)` appearances paired by a crew cost paid this
    /// turn, sorted and deduplicated. Paying the cost crews the Vehicle even
    /// if the ability is countered (CR 702.122d), and a new appearance of
    /// either is a new object with no crew history (CR 400.7).
    #[serde(
        skip_serializing_if = "EcoVec::is_empty",
        serialize_with = "crate::state::game_object::exact::<[_], _>"
    )]
    pub crewed_this_turn: EcoVec<(ObjectId, ObjectId)>,
    /// Exact battlefield appearances each player put a lore counter on this
    /// `(permanent_object, by_player, kind)` for counters put on permanents this
    /// turn, sorted and deduplicated; entry counters included (CR 122.6).
    #[serde(
        skip_serializing_if = "EcoVec::is_empty",
        serialize_with = "crate::state::game_object::exact::<[_], _>"
    )]
    pub counters_put_this_turn: EcoVec<(ObjectId, PlayerId, crate::state::permanent::CounterKind)>,
    /// Once-each-turn uses by exact source, ability set and slot. A
    /// `TriggerCondition::OnceEachTurn` is recorded as it fires, an
    /// `Effect::MayOnceEachTurn` option as it is taken, an activated "once
    /// each turn" ability as it is activated.
    #[serde(
        rename = "ability_triggers_this_turn",
        skip_serializing_if = "TurnAbilityCounts::is_empty"
    )]
    pub ability_uses_this_turn: TurnAbilityCounts,
    /// Resolution counts for rules that check the Nth resolution this turn.
    /// Resets every turn.
    pub ability_resolutions_this_turn: TurnAbilityCounts,
    /// Extra turns still to be taken (CR 500.7), the most recently created
    /// last: it is taken first.
    #[serde(skip_serializing_if = "EcoVec::is_empty")]
    pub extra_turns: EcoVec<ExtraTurn>,
    /// Extra turns each seat has begun this game (CR 500.7).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub extra_turns_begun: [u8; 2],
    /// The extra turn now beginning, until the game runs its `during`
    /// instructions at the start of its untap step.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub beginning: Option<Box<ExtraTurn>>,
    /// While extra turns are being taken: the player whose turn follows them,
    /// the one who would have played after the turn they interrupted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resume_with: Option<PlayerId>,
    /// Additional combat phases to follow the current one this turn (CR
    /// 500.8), the most recently created last; each may limit its attackers.
    #[serde(skip_serializing_if = "EcoVec::is_empty")]
    pub additional_combats: EcoVec<AdditionalCombat>,
    /// Additional upkeep steps to follow the current one (CR 500.9).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub additional_upkeep_steps: u32,
    /// Additional end steps to follow the current one (CR 500.9).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub additional_end_steps: u32,
    /// The current upkeep is an additional step, so not the turn's first.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub in_additional_upkeep: bool,
    /// During an additional combat phase that limits its attackers: which
    /// creatures can attack ("only land creatures can attack"). Boxed: it is
    /// rarely set and would otherwise hold a whole predicate inline in every
    /// cloned game.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub combat_attackers: Option<Box<CardPredicate>>,
    /// The current combat phase is followed by an additional main phase.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub combat_followed_by_main: bool,
    /// While an additional main phase is pending or being played: the step
    /// position the turn returns to when it ends.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub extra_main_resume: Option<(u8, u8)>,
    /// Day, night, or neither (CR 732.1). Unlike the rest of the turn state
    /// it persists across turns.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub day_night: Option<DayNight>,
    pub current_phase: usize,
    pub current_step: usize,
    pub step_initialized: bool,
    pub turn_based_actions_complete: bool,
    pub cleanup_priority: bool,
    /// The active player has drawn a card during the current step, so a
    /// later draw in their draw step is not their first one there (Bard,
    /// King of Dale).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub active_drew_this_step: bool,
}

impl TurnState {
    /// Own turns begun, including the current turn, with both seats at zero during opening.
    pub fn own_turn_round(&self, seat: usize) -> u32 {
        self.turns_completed[seat] + u32::from(self.turn_number > 0 && self.active_player.0 == seat)
    }

    /// Players this exact source appearance dealt combat damage to this
    /// turn, in seat order. A later appearance of the same card is a new
    /// object with no hits (CR 400.7).
    pub fn combat_players(&self, source: ObjectId) -> Vec<PlayerId> {
        let mut players = Vec::new();
        for hit in self
            .combat_hit_sources
            .iter()
            .filter(|hit| hit.source.object == source)
        {
            if let Err(index) = players.binary_search(&hit.player) {
                players.insert(index, hit.player);
            }
        }
        players
    }

    pub(super) fn casts_mut(&mut self) -> &mut TurnCasts {
        Arc::make_mut(&mut self.casts)
    }

    /// Spells cast this turn by either player, including a referee's
    /// unidentified ones.
    pub fn spells_cast_so_far(&self) -> u16 {
        let identified = self.casts.this_turn.iter().map(Vec::len).sum::<usize>();
        let unidentified = self.casts.unidentified.iter().sum::<u32>() as usize;
        u16::try_from(identified + unidentified).unwrap_or(u16::MAX)
    }

    /// The record of this turn's cast of that exact stack appearance.
    pub fn cast_of(&self, spell: ObjectId) -> Option<RecordedCast> {
        self.casts
            .this_turn
            .iter()
            .flatten()
            .find(|cast| cast.object == spell)
            .copied()
    }

    pub fn creature_died_this_turn(&self) -> bool {
        self.history.iter().any(|seat| seat.creatures_died > 0)
    }

    pub fn last_turn_player(&self) -> Option<PlayerId> {
        self.casts.previous.as_ref().map(|turn| turn.active_player)
    }

    pub fn casts_for(&self, player: PlayerId, turn: HistoryTurn) -> &[RecordedCast] {
        match turn {
            HistoryTurn::ThisTurn => &self.casts.this_turn[player.0],
            HistoryTurn::LastTurn => self
                .casts
                .previous
                .as_ref()
                .map_or(&[], |turn| turn.casts[player.0].as_slice()),
        }
    }

    pub fn count(&self, player: PlayerId, turn: HistoryTurn, count: TurnCount) -> u32 {
        if count == TurnCount::SpellsCast {
            let unidentified = match turn {
                HistoryTurn::ThisTurn => self.casts.unidentified[player.0],
                HistoryTurn::LastTurn => self
                    .casts
                    .previous
                    .as_ref()
                    .map_or(0, |last| last.unidentified[player.0]),
            };
            return unidentified.saturating_add(self.casts_for(player, turn).len() as u32);
        }
        self.histories(turn)
            .and_then(|histories| histories[player.0].count(count))
            .unwrap_or_default()
    }

    /// Each player's history for `turn`, by player index. The game's first
    /// turn has no preceding turn.
    pub fn histories(&self, turn: HistoryTurn) -> Option<&[PlayerTurnHistory; 2]> {
        match turn {
            HistoryTurn::ThisTurn => Some(&self.history),
            HistoryTurn::LastTurn => self.casts.previous.as_ref().map(|turn| &turn.history),
        }
    }

    /// Whether any seat `who` names, relative to `you`, has a `turn` history
    /// matching `done`.
    pub fn any_history(
        &self,
        who: Actor,
        you: PlayerId,
        turn: HistoryTurn,
        done: impl Fn(&PlayerTurnHistory) -> bool,
    ) -> bool {
        self.histories(turn).is_some_and(|histories| {
            histories
                .iter()
                .enumerate()
                .any(|(seat, history)| who.includes(you, PlayerId(seat)) && done(history))
        })
    }

    pub fn noncombat_damage_taken_last_turn(&self, player: PlayerId) -> u32 {
        self.histories(HistoryTurn::LastTurn)
            .map_or(0, |histories| histories[player.0].noncombat_damage_taken)
    }

    pub fn attack_count(&self, object: ObjectId) -> u32 {
        self.attacks_this_turn
            .binary_search_by_key(&object, |entry| entry.0)
            .map_or(0, |index| self.attacks_this_turn[index].1)
    }

    pub fn record_attack(&mut self, object: ObjectId) {
        match self
            .attacks_this_turn
            .binary_search_by_key(&object, |entry| entry.0)
        {
            Ok(index) => self.attacks_this_turn.make_mut()[index].1 += 1,
            Err(index) => self.attacks_this_turn.insert(index, (object, 1)),
        }
    }

    pub fn record_crew(&mut self, crewer: ObjectId, vehicle: ObjectId) {
        if let Err(index) = self.crewed_this_turn.binary_search(&(crewer, vehicle)) {
            self.crewed_this_turn.insert(index, (crewer, vehicle));
        }
    }

    pub fn record_counter_put(
        &mut self,
        object: ObjectId,
        by: PlayerId,
        kind: crate::state::permanent::CounterKind,
    ) {
        if let Err(index) = self
            .counters_put_this_turn
            .binary_search(&(object, by, kind))
        {
            self.counters_put_this_turn
                .insert(index, (object, by, kind));
        }
    }

    /// `(by_player, kind)` entries recorded on `object` this turn, in sorted order.
    pub fn counters_put_entries(
        &self,
        object: ObjectId,
    ) -> impl Iterator<Item = (PlayerId, crate::state::permanent::CounterKind)> + '_ {
        let start = self
            .counters_put_this_turn
            .partition_point(|&(obj, _, _)| obj < object);
        self.counters_put_this_turn[start..]
            .iter()
            .take_while(move |&&(obj, _, _)| obj == object)
            .map(|&(_, player, kind)| (player, kind))
    }

    /// Kinds `by` put on `object` this turn, in kind order.
    pub fn counters_put_by(
        &self,
        object: ObjectId,
        by: PlayerId,
    ) -> impl Iterator<Item = crate::state::permanent::CounterKind> + '_ {
        let start = self
            .counters_put_this_turn
            .partition_point(|&(obj, player, _)| (obj, player) < (object, by));
        self.counters_put_this_turn[start..]
            .iter()
            .take_while(move |&&(obj, player, _)| obj == object && player == by)
            .map(|&(_, _, kind)| kind)
    }

    pub fn put_counter_on(
        &self,
        by: PlayerId,
        object: ObjectId,
        kind: Option<crate::state::permanent::CounterKind>,
    ) -> bool {
        match kind {
            Some(kind) => self
                .counters_put_this_turn
                .binary_search(&(object, by, kind))
                .is_ok(),
            None => self.counters_put_by(object, by).next().is_some(),
        }
    }

    /// Whether `crewer` crewed `vehicle` this turn, both as these exact appearances.
    pub fn crewed_by(&self, crewer: ObjectId, vehicle: ObjectId) -> bool {
        self.crewed_this_turn
            .binary_search(&(crewer, vehicle))
            .is_ok()
    }

    /// The Vehicles `crewer` crewed this turn.
    pub fn crewed_vehicles(&self, crewer: ObjectId) -> impl Iterator<Item = ObjectId> + '_ {
        let start = self.crewed_this_turn.partition_point(|&(c, _)| c < crewer);
        self.crewed_this_turn[start..]
            .iter()
            .take_while(move |&&(c, _)| c == crewer)
            .map(|&(_, vehicle)| vehicle)
    }

    pub fn new(active_player: PlayerId) -> Self {
        Self {
            player_controls: EcoVec::new(),
            active_player,
            turn_number: 1,
            turns_completed: [0; 2],
            phase_segments_completed: [0; 2],
            lands_played: 0,
            casts: Default::default(),

            attacks_this_turn: EcoVec::new(),
            crewed_this_turn: EcoVec::new(),
            counters_put_this_turn: EcoVec::new(),
            damage_pairs: Default::default(),
            combat_hit_sources: EcoVec::new(),
            history: Default::default(),
            graveyard_arrivals: EcoVec::new(),
            drawn_this_turn: EcoVec::new(),
            entered_this_turn: EcoVec::new(),
            ability_resolutions_this_turn: TurnAbilityCounts::default(),
            ability_uses_this_turn: TurnAbilityCounts::default(),
            extra_turns: EcoVec::new(),
            extra_turns_begun: [0; 2],
            beginning: None,
            resume_with: None,
            additional_combats: EcoVec::new(),
            combat_followed_by_main: false,
            extra_main_resume: None,
            additional_upkeep_steps: 0,
            additional_end_steps: 0,
            in_additional_upkeep: false,
            combat_attackers: None,
            day_night: None,
            current_phase: 0,
            current_step: 0,
            step_initialized: false,
            turn_based_actions_complete: false,
            cleanup_priority: false,
            active_drew_this_step: false,
        }
    }

    pub fn record_graveyard_arrival(&mut self, object: ObjectId, origin: GraveyardArrival) {
        debug_assert!(self.graveyard_arrival(object).is_none());
        self.graveyard_arrivals.push((object, origin));
    }

    /// How this exact graveyard appearance arrived, if it arrived this turn.
    pub(crate) fn graveyard_arrival(&self, object: ObjectId) -> Option<GraveyardArrival> {
        self.graveyard_arrivals
            .iter()
            .find_map(|&(arrival, origin)| (arrival == object).then_some(origin))
    }

    pub fn current_phase_kind(&self) -> PhaseKind {
        match self.current_phase {
            0 => PhaseKind::Beginning,
            1 => PhaseKind::PrecombatMain,
            2 => PhaseKind::Combat,
            3 => PhaseKind::PostcombatMain,
            4 => PhaseKind::Ending,
            _ => unreachable!("invalid phase index"),
        }
    }

    pub fn current_step_kind(&self) -> StepKind {
        PHASE_STEPS[self.current_phase][self.current_step]
    }

    /// No combat damage step has begun, and the turn has not moved past its
    /// first combat phase: a skipped damage step still ends the window.
    pub fn before_combat_damage_step(&self) -> bool {
        self.current_step_kind() < StepKind::FirstStrikeCombatDamage
            && self.history[self.active_player.0].combat_phases <= 1
    }

    /// The occurrence is under way and is the first of its kind this turn.
    pub fn first_of_turn(&self, occurrence: TurnOccurrence) -> bool {
        let history = &self.history[self.active_player.0];
        match occurrence {
            TurnOccurrence::CombatPhase => {
                self.current_phase_kind() == PhaseKind::Combat && history.combat_phases == 1
            }
            TurnOccurrence::EndStep => {
                self.current_step_kind() == StepKind::End && history.end_steps == 1
            }
            TurnOccurrence::Upkeep => {
                self.current_step_kind() == StepKind::Upkeep && !self.in_additional_upkeep
            }
        }
    }

    /// Public schedule projection: no object references, hidden zones or
    /// unresolved effects. Current combat includes ordinary combat so an
    /// unrestricted extra combat needs no new scheduling state to display.
    pub fn public_schedule(&self) -> crate::experience::ScheduleView {
        use crate::experience::{CombatView, ScheduleView};
        let combat = |attackers: Option<&CardPredicate>,
                      followed_by_main: bool,
                      after_main: bool| CombatView {
            followed_by_main,
            after_main,
            player_index: self.active_player.0 as u32,
            attackers: attackers.map(|predicate| {
                crate::agent::ability_description::predicate_description(predicate, "creatures")
            }),
        };
        ScheduleView {
            extra_turns: self
                .extra_turns
                .iter()
                .rev()
                .map(|turn| turn.player.0 as u32)
                .collect(),
            resume_with: self.resume_with.map(|player| player.0 as u32),
            current_combat: (self.current_phase_kind() == PhaseKind::Combat).then(|| {
                combat(
                    self.combat_attackers.as_deref(),
                    self.combat_followed_by_main,
                    false,
                )
            }),
            additional_combats: self
                .additional_combats
                .iter()
                .rev()
                .map(|pending| {
                    combat(
                        pending.attackers.as_ref(),
                        pending.followed_by_main,
                        pending.after_main,
                    )
                })
                .collect(),
            additional_upkeep_steps: self.additional_upkeep_steps,
            additional_end_steps: self.additional_end_steps,
        }
    }

    pub fn can_cast_sorceries(&self) -> bool {
        // CR 117.1a, 307.1 — Sorcery timing is restricted to main phases.
        matches!(
            self.current_phase_kind(),
            PhaseKind::PrecombatMain | PhaseKind::PostcombatMain
        )
    }

    pub fn step_has_priority(step: StepKind) -> bool {
        // CR 502.4, 514.3a — No priority in untap or most cleanup steps.
        !matches!(step, StepKind::Untap | StepKind::Cleanup)
    }

    fn end_control_interval(&mut self, ended: StepKind) {
        let ends = |control: &PlayerControl| {
            control.active
                && ended
                    == match control.duration {
                        PlayerControlDuration::NextCombat => StepKind::EndOfCombat,
                        PlayerControlDuration::NextTurn => StepKind::Cleanup,
                    }
        };
        // Probe first so a shared log is never copied for an unrelated step.
        if self.player_controls.iter().any(ends) {
            self.player_controls.retain(|control| !ends(control));
        }
    }

    /// CR 725.1d and 514.3a both start a new cleanup step of this turn.
    /// A turn-long control interval ends only when the turn actually advances.
    pub(crate) fn start_cleanup(&mut self) {
        let phase = self.current_phase_kind();
        if phase == PhaseKind::Combat {
            self.end_control_interval(StepKind::EndOfCombat);
        }
        // Cleanup joins the final segment even when earlier phases were skipped.
        if phase < PhaseKind::PostcombatMain {
            self.phase_segments_completed[self.active_player.0] += 1;
        }
        self.additional_combats.clear();
        self.additional_upkeep_steps = 0;
        self.additional_end_steps = 0;
        self.in_additional_upkeep = false;
        self.combat_attackers = None;
        self.combat_followed_by_main = false;
        self.extra_main_resume = None;
        self.current_phase = PhaseKind::Ending as usize;
        self.current_step = PHASE_STEPS[self.current_phase].len() - 1;
        self.reset_step();
    }

    pub fn advance_step(&mut self) {
        self.advance_step_skipping(&mut TurnSkips::default());
    }

    /// Advance one step; a turn `skips` names never begins (CR 614.10), and
    /// the one after it is taken instead.
    pub fn advance_step_skipping(&mut self, skips: &mut TurnSkips) {
        self.end_control_interval(self.current_step_kind());
        self.advance_step_position(skips);
    }

    /// Begin pending intervals only after the game commits to taking this step.
    pub(super) fn start_control_interval(&mut self) {
        let started = self.current_step_kind();
        let active_player = self.active_player;
        let begins = |control: &PlayerControl| {
            control.player == active_player
                && !control.active
                && started
                    == match control.duration {
                        PlayerControlDuration::NextCombat => StepKind::BeginningOfCombat,
                        PlayerControlDuration::NextTurn => StepKind::Untap,
                    }
        };
        if self.player_controls.iter().any(begins) {
            for control in self.player_controls.make_mut() {
                control.active |= begins(control);
            }
        }
    }

    /// The count of additional steps pending after the current `step`.
    pub(crate) fn additional_steps_mut(&mut self, step: AdditionalStep) -> &mut u32 {
        match step {
            AdditionalStep::Upkeep => &mut self.additional_upkeep_steps,
            AdditionalStep::End => &mut self.additional_end_steps,
        }
    }

    pub(super) fn reset_step(&mut self) {
        self.cleanup_priority = false;
        self.active_drew_this_step = false;
        self.step_initialized = false;
        self.turn_based_actions_complete = false;
    }

    pub(super) fn next_step_position(&self) -> (usize, usize) {
        let kind = self.current_step_kind();
        if matches!(kind, StepKind::Main | StepKind::PostcombatMain) {
            if self
                .additional_combats
                .last()
                .is_some_and(AdditionalCombat::follows_main)
            {
                return (PhaseKind::Combat as usize, 0);
            }
            if let Some((phase, step)) = self.extra_main_resume {
                return (phase as usize, step as usize);
            }
        }
        if kind == StepKind::EndOfCombat
            && !self.combat_followed_by_main
            && !self.next_combat_repeats()
        {
            // The last of the consecutive combats after a main phase.
            if let Some((phase, step)) = self.extra_main_resume {
                return (phase as usize, step as usize);
            }
        }
        let repeats = match kind {
            StepKind::EndOfCombat => self.next_combat_repeats(),
            StepKind::Upkeep => self.additional_upkeep_steps > 0,
            StepKind::End => self.additional_end_steps > 0,
            _ => false,
        };
        if !repeats {
            position_after(self.current_phase, self.current_step)
        } else if kind == StepKind::EndOfCombat {
            // A whole additional combat phase (CR 500.8).
            (self.current_phase, 0)
        } else {
            (self.current_phase, self.current_step)
        }
    }

    /// A combat added during combat runs immediately. One that follows a
    /// main phase also runs back to back, unless the current combat still
    /// owes its own main phase (CR 500.8).
    fn next_combat_repeats(&self) -> bool {
        self.additional_combats
            .last()
            .is_some_and(|next| !(self.combat_followed_by_main && next.follows_main()))
    }

    fn advance_step_position(&mut self, skips: &mut TurnSkips) {
        self.reset_step();

        let ended = self.current_step_kind();
        let repeats_combat = ended == StepKind::EndOfCombat && self.next_combat_repeats();
        let from = (self.current_phase, self.current_step);
        (self.current_phase, self.current_step) = self.next_step_position();
        let started = self.current_step_kind();
        if matches!(ended, StepKind::Main | StepKind::PostcombatMain) {
            if let Some(combat) = self
                .additional_combats
                .last()
                .is_some_and(AdditionalCombat::follows_main)
                .then(|| self.additional_combats.pop())
                .flatten()
            {
                let resume = position_after(from.0, from.1);
                self.extra_main_resume
                    .get_or_insert((resume.0 as u8, resume.1 as u8));
                self.combat_followed_by_main = combat.followed_by_main;
                self.combat_attackers = combat.attackers.map(Box::new);
            } else {
                self.extra_main_resume = None;
            }
        } else if ended == StepKind::EndOfCombat {
            if repeats_combat {
                let combat = self.additional_combats.pop();
                self.combat_followed_by_main |= combat
                    .as_ref()
                    .is_some_and(|combat| combat.followed_by_main);
                self.combat_attackers = combat.and_then(|combat| combat.attackers.map(Box::new));
            } else {
                // Leaving consecutive after-main combats spends the resume
                // position; a pending extra main still needs it.
                if !self.combat_followed_by_main {
                    self.extra_main_resume = None;
                }
                self.combat_followed_by_main = false;
                self.combat_attackers = None;
            }
        } else if ended == StepKind::End && started == StepKind::End {
            self.additional_end_steps -= 1;
        } else if ended == StepKind::Upkeep {
            self.in_additional_upkeep = started == StepKind::Upkeep;
            if self.in_additional_upkeep {
                self.additional_upkeep_steps -= 1;
            }
        }
        if matches!(
            started,
            StepKind::BeginningOfCombat | StepKind::PostcombatMain
        ) {
            self.phase_segments_completed[self.active_player.0] += 1;
        }
        if started != StepKind::Untap {
            return;
        }
        self.turn_number += 1;
        for completed in &mut self.phase_segments_completed {
            *completed += 1;
        }
        // CR 305.2 — The land-play allowance resets each new turn.
        self.lands_played = 0;
        // Turn-scoped counters reset with the turn.

        self.damage_pairs.0.clear();
        self.combat_hit_sources.clear();
        self.attacks_this_turn.clear();
        self.crewed_this_turn.clear();
        self.counters_put_this_turn.clear();
        let history = std::mem::take(&mut self.history);
        self.graveyard_arrivals.clear();
        self.drawn_this_turn.clear();
        self.entered_this_turn.clear();
        let active_player = self.active_player;
        let casts = self.casts_mut();
        for seat in 0..2 {
            casts.cast_in_earlier_turn[seat] |=
                !casts.this_turn[seat].is_empty() || casts.unidentified[seat] > 0;
        }
        let previous = CompletedTurn {
            active_player,
            casts: std::mem::take(&mut casts.this_turn),
            unidentified: std::mem::take(&mut casts.unidentified),
            history,
        };
        casts.previous = Some(Arc::new(previous));
        self.ability_resolutions_this_turn.clear();
        self.ability_uses_this_turn.clear();
        self.turns_completed[self.active_player.0] += 1;
        self.active_player = self.next_turn_player(skips);
    }

    /// Who takes the next turn: the most recent extra turn's player, else
    /// the player after the last ordinary turn (CR 500.7). A skipped turn
    /// never begins, so the schedule asks again (CR 614.10a).
    fn next_turn_player(&mut self, skips: &mut TurnSkips) -> PlayerId {
        let mut after_this = PlayerId((self.active_player.0 + 1) % 2);
        loop {
            while let Some(turn) = self.extra_turns.pop() {
                let player = turn.player;
                if skips.spend(player) || skips.extra_turns[player.0] {
                    continue;
                }
                self.resume_with.get_or_insert(after_this);
                let begun = &mut self.extra_turns_begun[player.0];
                *begun = begun.saturating_add(1);
                if !turn.during.is_empty() {
                    self.beginning = Some(Box::new(turn));
                }
                return player;
            }
            let player = self.resume_with.take().unwrap_or(after_this);
            if !skips.spend(player) {
                return player;
            }
            after_this = PlayerId((player.0 + 1) % 2);
        }
    }
}

/// The turns each seat won't take (CR 614.10), read before a step advances.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TurnSkips {
    /// Whether the seat skips every extra turn.
    pub extra_turns: [bool; 2],
    /// Turns of any kind the seat still skips, one per record; the schedule
    /// counts down each one it spends.
    pub next_turns: [u32; 2],
}

impl TurnSkips {
    fn spend(&mut self, player: PlayerId) -> bool {
        let left = &mut self.next_turns[player.0];
        let spends = *left > 0;
        *left -= u32::from(spends);
        spends
    }
}

#[cfg(test)]
mod schedule_tests {
    use super::*;
    use crate::state::{
        card::CardType,
        zone::{ZoneManager, ZoneType},
    };

    #[test]
    fn graveyard_arrival_tracks_each_origin_until_untap() {
        let mut zones = ZoneManager::default();
        let absent = zones.allocate();
        let mut turn = TurnState::new(PlayerId(0));
        let arrivals = [
            (ZoneType::Library, false, GraveyardArrival::Other),
            (ZoneType::Battlefield, false, GraveyardArrival::Battlefield),
            (ZoneType::Hand, true, GraveyardArrival::Discarded),
        ]
        .map(|(from, discarded, expected)| {
            let object = zones.allocate();
            turn.record_graveyard_arrival(
                object,
                GraveyardArrival::from_move(Some(from), discarded),
            );
            (object, expected)
        });
        turn.advance_step();
        assert_eq!(turn.graveyard_arrival(absent), None);
        for (object, origin) in arrivals {
            assert_eq!(turn.graveyard_arrival(object), Some(origin));
        }
        finish_turn(&mut turn);
        assert!(turn.graveyard_arrivals.is_empty());
    }

    /// CR 500.7, 614.10a: an extra turn counts as begun only when it is
    /// taken, not while it waits or when a skip spends it.
    #[test]
    fn extra_turns_begun_counts_only_turns_that_begin() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(0)));
        assert_eq!(turn.extra_turns_begun, [0, 0]);
        assert_eq!(
            turn.next_turn_player(&mut TurnSkips::default()),
            PlayerId(0)
        );
        assert_eq!(turn.extra_turns_begun, [1, 0]);

        let mut turn = TurnState::new(PlayerId(0));
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(1)));
        let mut skips = TurnSkips {
            next_turns: [0, 1],
            ..TurnSkips::default()
        };
        turn.next_turn_player(&mut skips);
        assert_eq!(turn.extra_turns_begun, [0, 0]);
    }

    /// CR 614.10a: a skip is spent by the next turn the player would take,
    /// extra or ordinary; a skipped turn never begins.
    #[test]
    fn skipped_turns_are_spent_by_extra_and_ordinary_turns() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(1)));
        let mut skips = TurnSkips {
            next_turns: [0, 2],
            ..TurnSkips::default()
        };
        // The extra turn spends one, the opponent's ordinary turn the other.
        assert_eq!(turn.next_turn_player(&mut skips), PlayerId(0));
        assert_eq!(skips.next_turns, [0, 0]);
        assert_eq!(turn.next_turn_player(&mut skips), PlayerId(1));

        let mut turn = TurnState::new(PlayerId(0));
        let mut skips = TurnSkips {
            next_turns: [1, 2],
            ..TurnSkips::default()
        };
        // Both seats owe turns, spent in schedule order: theirs, mine, theirs.
        assert_eq!(turn.next_turn_player(&mut skips), PlayerId(0));
        assert_eq!(skips.next_turns, [0, 0]);
    }

    #[test]
    fn own_turn_clock_counts_extra_turns_and_the_resumed_turn() {
        let mut turn = TurnState::new(PlayerId(1));
        assert_eq!([turn.own_turn_round(0), turn.own_turn_round(1)], [0, 1]);
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(1)));
        for expected in [[0, 2], [1, 2], [1, 3]] {
            finish_turn(&mut turn);
            assert_eq!([turn.own_turn_round(0), turn.own_turn_round(1)], expected);
        }
    }

    #[test]
    fn previous_active_seat_tracks_the_turn_taken() {
        let mut turn = TurnState::new(PlayerId(0));
        assert_eq!(turn.last_turn_player(), None);
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(0)));
        for (previous, current) in [(0, 0), (0, 1), (1, 0)] {
            turn.current_phase = PHASE_STEPS.len() - 1;
            turn.current_step = PHASE_STEPS[turn.current_phase].len() - 1;
            turn.advance_step();
            assert_eq!(turn.last_turn_player(), Some(PlayerId(previous)));
            assert_eq!(turn.active_player, PlayerId(current));
            assert!(no_casts(&turn.casts.previous.as_ref().unwrap().casts));
        }
    }

    #[test]
    fn phase_segment_clock_counts_extra_turns_and_combats() {
        let mut turn = TurnState::new(PlayerId(0));
        let start = turn.phase_segments_completed;
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(0)));
        turn.additional_combats.push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
        finish_turn(&mut turn);
        assert_eq!(turn.active_player, PlayerId(0));
        assert_eq!(turn.phase_segments_completed, [start[0] + 4, start[1] + 1],);
        finish_turn(&mut turn);
        assert_eq!(turn.active_player, PlayerId(1));
        assert_eq!(turn.phase_segments_completed, [start[0] + 7, start[1] + 2],);
        finish_turn(&mut turn);
        assert_eq!(turn.phase_segments_completed, [start[0] + 8, start[1] + 5],);
    }

    #[test]
    fn phase_segment_clock_counts_cleanup_jump_once() {
        for (phase, jump) in [
            (PhaseKind::PrecombatMain, 1),
            (PhaseKind::Combat, 1),
            (PhaseKind::PostcombatMain, 0),
            (PhaseKind::Ending, 0),
        ] {
            let mut turn = TurnState::new(PlayerId(1));
            while turn.current_phase_kind() != phase {
                turn.advance_step();
            }
            let start = turn.phase_segments_completed;
            turn.start_cleanup();
            assert_eq!(turn.phase_segments_completed, [start[0], start[1] + jump]);
            turn.start_cleanup();
            assert_eq!(turn.phase_segments_completed, [start[0], start[1] + jump]);
            finish_turn(&mut turn);
            assert_eq!(
                turn.phase_segments_completed,
                [start[0] + 1, start[1] + jump + 1],
            );
        }
    }

    #[test]
    fn public_schedule_preserves_opposite_queues_and_normal_resume() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.extra_turns = [ExtraTurn::plain(PlayerId(0)), ExtraTurn::plain(PlayerId(1))]
            .into_iter()
            .collect();
        assert_eq!(turn.public_schedule().extra_turns, vec![1, 0]);
        turn.extra_turns.make_mut().reverse();
        assert_eq!(turn.public_schedule().extra_turns, vec![0, 1]);
        assert_eq!(
            turn.next_turn_player(&mut TurnSkips::default()),
            PlayerId(0)
        );
        let schedule = turn.public_schedule();
        assert_eq!(schedule.extra_turns, vec![1]);
        assert_eq!(schedule.resume_with, Some(1));
        assert_eq!(
            turn.next_turn_player(&mut TurnSkips::default()),
            PlayerId(1)
        );
        assert!(turn.public_schedule().extra_turns.is_empty());
        assert_eq!(turn.public_schedule().resume_with, Some(1));
        assert_eq!(
            turn.next_turn_player(&mut TurnSkips::default()),
            PlayerId(1)
        );
        assert_eq!(turn.public_schedule().resume_with, None);
    }

    #[test]
    fn public_schedule_keeps_current_restriction_then_clears_it_for_unrestricted_combat() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.current_phase = PhaseKind::Combat as usize;
        turn.current_step = 4; // End of combat.
        turn.additional_combats = EcoVec::from(vec![
            AdditionalCombat {
                attackers: None,
                followed_by_main: false,
                after_main: false,
            },
            AdditionalCombat {
                attackers: Some(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
                followed_by_main: false,
                after_main: false,
            },
        ]);
        let schedule = turn.public_schedule();
        assert_eq!(
            schedule.additional_combats[0].attackers.as_deref(),
            Some("land creatures")
        );
        assert!(schedule.additional_combats[1].attackers.is_none());
        turn.advance_step();
        assert_eq!(
            turn.public_schedule()
                .current_combat
                .unwrap()
                .attackers
                .as_deref(),
            Some("land creatures")
        );
        turn.current_step = 4;
        turn.advance_step();
        let schedule = turn.public_schedule();
        assert!(schedule.additional_combats.is_empty());
        assert!(schedule.current_combat.unwrap().attackers.is_none());
        turn.current_step = 4;
        turn.advance_step();
        assert!(turn.public_schedule().current_combat.is_none());
    }

    #[test]
    fn additional_end_steps_repeat_the_end_step_and_cleanup_discards_them() {
        let mut turn = TurnState::new(PlayerId(0));
        while turn.current_step_kind() != StepKind::End {
            turn.advance_step();
        }
        turn.additional_end_steps = 2;
        for left in [1, 0] {
            turn.advance_step();
            assert_eq!(turn.current_step_kind(), StepKind::End);
            assert_eq!(turn.additional_end_steps, left);
        }
        turn.advance_step();
        assert_eq!(turn.current_step_kind(), StepKind::Cleanup);

        let mut turn = TurnState::new(PlayerId(0));
        while turn.current_step_kind() != StepKind::End {
            turn.advance_step();
        }
        turn.additional_end_steps = 1;
        turn.start_cleanup();
        assert_eq!(turn.additional_end_steps, 0);
        turn.advance_step();
        assert_eq!(turn.current_step_kind(), StepKind::Untap);
    }

    #[test]
    fn additional_upkeep_steps_repeat_only_the_upkeep() {
        use StepKind::*;
        let mut turn = TurnState::new(PlayerId(0));
        turn.advance_step();
        assert!(turn.first_of_turn(TurnOccurrence::Upkeep));
        *turn.additional_steps_mut(AdditionalStep::Upkeep) = 2;
        for left in [1, 0] {
            turn.advance_step();
            assert_eq!(turn.current_step_kind(), Upkeep);
            assert_eq!(turn.additional_upkeep_steps, left);
            assert!(!turn.first_of_turn(TurnOccurrence::Upkeep));
        }
        turn.advance_step();
        assert_eq!(turn.current_step_kind(), Draw);
        assert!(!turn.in_additional_upkeep);
    }

    #[test]
    fn additional_combat_and_main_follow_the_main_phase_then_resume() {
        use StepKind::*;
        let steps = |turn: &mut TurnState| {
            let mut seen = vec![turn.current_step_kind()];
            while turn.current_step_kind() != Cleanup {
                turn.advance_step();
                seen.push(turn.current_step_kind());
            }
            seen
        };
        // Cast in the precombat main phase: extra combat and main come first.
        let mut turn = TurnState::new(PlayerId(0));
        while turn.current_step_kind() != Main {
            turn.advance_step();
        }
        turn.additional_combats.push(AdditionalCombat {
            attackers: None,
            followed_by_main: true,
            after_main: false,
        });
        assert_eq!(
            steps(&mut turn),
            vec![
                Main,
                BeginningOfCombat,
                DeclareAttackers,
                DeclareBlockers,
                CombatDamage,
                EndOfCombat,
                PostcombatMain,
                BeginningOfCombat,
                DeclareAttackers,
                DeclareBlockers,
                CombatDamage,
                EndOfCombat,
                PostcombatMain,
                End,
                Cleanup
            ]
        );
        // Cast in the postcombat main phase: the turn then resumes at its end.
        let mut turn = TurnState::new(PlayerId(0));
        while turn.current_step_kind() != PostcombatMain {
            turn.advance_step();
        }
        turn.additional_combats.push(AdditionalCombat {
            attackers: None,
            followed_by_main: true,
            after_main: false,
        });
        assert_eq!(
            steps(&mut turn),
            vec![
                PostcombatMain,
                BeginningOfCombat,
                DeclareAttackers,
                DeclareBlockers,
                CombatDamage,
                EndOfCombat,
                PostcombatMain,
                End,
                Cleanup
            ]
        );
        assert!(turn.extra_main_resume.is_none() && !turn.combat_followed_by_main);
    }

    /// Full Throttle's combats and a combat/main pair added in the same main
    /// phase run newest first, and no main is invented between consecutive
    /// combats (CR 500.8).
    #[test]
    fn consecutive_combats_interleave_with_a_combat_and_main_pair() {
        use StepKind::*;
        let combat = |followed_by_main: bool| AdditionalCombat {
            attackers: None,
            followed_by_main,
            after_main: !followed_by_main,
        };
        for (cast_order, expected) in [
            // The pair was added last, so it happens first.
            ([false, false, true], "MCMCCCME"),
            // The pair was added first, so it follows the two combats.
            ([true, false, false], "MCCCMCME"),
        ] {
            let mut turn = TurnState::new(PlayerId(0));
            while turn.current_step_kind() != Main {
                turn.advance_step();
            }
            turn.additional_combats.extend(cast_order.map(combat));
            let mut seen = String::new();
            loop {
                match turn.current_step_kind() {
                    Main | PostcombatMain => seen.push('M'),
                    BeginningOfCombat => seen.push('C'),
                    End => break,
                    _ => {}
                }
                turn.advance_step();
            }
            seen.push('E');
            assert_eq!(seen, expected);
        }
    }

    #[test]
    fn stacked_followed_by_main_combats_each_get_their_main() {
        use StepKind::*;
        let mut turn = TurnState::new(PlayerId(0));
        while turn.current_step_kind() != Main {
            turn.advance_step();
        }
        for _ in 0..2 {
            turn.additional_combats.push(AdditionalCombat {
                attackers: None,
                followed_by_main: true,
                after_main: false,
            });
        }
        let mut seen = vec![turn.current_step_kind()];
        while turn.current_step_kind() != End {
            turn.advance_step();
            seen.push(turn.current_step_kind());
        }
        assert_eq!(seen.iter().filter(|k| **k == PostcombatMain).count(), 3);
        assert_eq!(seen.iter().filter(|k| **k == BeginningOfCombat).count(), 3);
    }

    #[test]
    fn combat_added_during_a_followed_by_main_combat_runs_before_that_main() {
        use StepKind::*;
        let mut turn = TurnState::new(PlayerId(0));
        while turn.current_step_kind() != Main {
            turn.advance_step();
        }
        turn.additional_combats.push(AdditionalCombat {
            attackers: None,
            followed_by_main: true,
            after_main: false,
        });
        let mut seen = vec![turn.current_step_kind()];
        for _ in 0..4 {
            turn.advance_step();
            seen.push(turn.current_step_kind());
        }
        // Added while the anchored combat is under way.
        turn.additional_combats.push(AdditionalCombat {
            attackers: None,
            followed_by_main: false,
            after_main: false,
        });
        while turn.current_step_kind() != End {
            turn.advance_step();
            seen.push(turn.current_step_kind());
        }
        assert_eq!(
            seen,
            vec![
                Main,
                BeginningOfCombat,
                DeclareAttackers,
                DeclareBlockers,
                CombatDamage,
                EndOfCombat,
                BeginningOfCombat,
                DeclareAttackers,
                DeclareBlockers,
                CombatDamage,
                EndOfCombat,
                PostcombatMain,
                BeginningOfCombat,
                DeclareAttackers,
                DeclareBlockers,
                CombatDamage,
                EndOfCombat,
                PostcombatMain,
                End
            ]
        );
    }

    #[test]
    fn public_schedule_shows_the_extra_main_after_combat() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.additional_combats.push(AdditionalCombat {
            attackers: None,
            followed_by_main: true,
            after_main: false,
        });
        assert!(turn.public_schedule().additional_combats[0].followed_by_main);
        turn.additional_combats.clear();
        turn.combat_followed_by_main = true;
        while turn.current_phase_kind() != PhaseKind::Combat {
            turn.advance_step();
        }
        assert!(
            turn.public_schedule()
                .current_combat
                .unwrap()
                .followed_by_main
        );
    }

    fn finish_turn(turn: &mut TurnState) {
        let number = turn.turn_number;
        while turn.turn_number == number {
            turn.advance_step();
        }
    }

    /// "Last turn" is the immediately preceding turn, an extra turn included,
    /// and a turn two turns back reads nothing.
    #[test]
    fn last_turn_history_is_the_immediately_preceding_turn_across_an_extra_turn() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.history[1].noncombat_damage_taken = 3;
        turn.history[0].cards_discarded = 2;
        turn.extra_turns.push(ExtraTurn::plain(PlayerId(0)));

        finish_turn(&mut turn);
        assert_eq!(turn.active_player, PlayerId(0), "extra turn");
        assert_eq!(turn.noncombat_damage_taken_last_turn(PlayerId(1)), 3);
        let last = turn.histories(HistoryTurn::LastTurn).unwrap();
        assert_eq!(last[0].cards_discarded, 2);
        assert_eq!(turn.history, [PlayerTurnHistory::default(); 2]);

        finish_turn(&mut turn);
        assert_eq!(turn.active_player, PlayerId(1));
        assert_eq!(turn.noncombat_damage_taken_last_turn(PlayerId(1)), 0);
        assert_eq!(
            turn.histories(HistoryTurn::LastTurn),
            Some(&[PlayerTurnHistory::default(); 2])
        );
    }
}

/// `PlayerTurnHistory` counters are `u16`; a long loop pins them at the
/// maximum instead of wrapping to zero.
pub(crate) fn saturating_bump(counter: &mut u16, by: u16) {
    *counter = counter.saturating_add(by);
}

#[cfg(test)]
mod saturating_bump_tests {
    use super::saturating_bump;

    #[test]
    fn counter_at_max_stays_there() {
        let mut counter = u16::MAX - 1;
        saturating_bump(&mut counter, 1);
        assert_eq!(counter, u16::MAX);
        saturating_bump(&mut counter, 1);
        assert_eq!(counter, u16::MAX);
    }
}
