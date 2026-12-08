use std::{collections::BTreeMap, sync::Arc};

use ecow::EcoVec;

use crate::state::{
    ability::{
        AbilityKey, Actor, DayNight, Effect, HistoryTurn, KeywordAction, PlayerControlDuration,
        TurnCount, TurnOccurrence,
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
    /// Permanents this player sacrificed (CR 701.21).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub permanents_sacrificed: u32,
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
    pub life_gains: u32,
    /// Mana spent by this player to cast spells this turn.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub mana_spent_casting: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub life_gained: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub creatures_died: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub permanents_left: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub nonland_permanents_left: u32,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub warped_this_turn: bool,
    /// Loyalty abilities this player activated (CR 606), wherever their
    /// sources are now.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub loyalty_abilities_activated: u32,
    /// Exhaust activations this player has begun this turn (CR 702.177b).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub exhaust_abilities_activated: u32,
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub cards_discarded: u32,
    /// Committed library-to-graveyard moves, including moves other than mill.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub cards_from_library_to_graveyard: u32,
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
    /// Applied combat damage (CR 510.2), including damage when life totals
    /// cannot change. With `noncombat_damage_taken`, all damage dealt to
    /// this player this turn (CR 120.3).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub combat_damage_taken: u32,
    /// Equip abilities this player activated (CR 702.6a, 602.2i), counted
    /// as each is put on the stack.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub equip_abilities_activated: u32,
    /// The greatest total power of the creatures this player declared as
    /// attackers in one declaration this turn (CR 508.1a).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub max_attack_batch_power: u32,
    /// Combat phases begun during this player's turn (CR 500.8, 500.11):
    /// a skipped phase never begins.
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub combat_phases: u32,
    /// End steps begun during this player's turn (CR 500.8, 513.1).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub end_steps: u32,
    /// This player has flipped a coin this turn (CR 705), whether or not
    /// their flip was replaced.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub flipped_coin: bool,
    /// Lands played and spells cast this turn from anywhere other than
    /// their player's hand (CR 305.1, 601.2a).
    #[serde(default, skip_serializing_if = "crate::state::is_zero")]
    pub plays_outside_hand: u32,
}

impl PlayerTurnHistory {
    fn count(&self, count: TurnCount) -> Option<u32> {
        Some(match count {
            TurnCount::SpellsCast => return None,
            TurnCount::LifeGained => self.life_gained,
            TurnCount::LifeLost => self.life_lost,
            TurnCount::LoyaltyActivations => self.loyalty_abilities_activated,
            TurnCount::EquipActivations => self.equip_abilities_activated,
            TurnCount::CardsDiscarded => self.cards_discarded,
            TurnCount::CardsFromLibraryToGraveyard => self.cards_from_library_to_graveyard,
            TurnCount::CreaturesDied => self.creatures_died,
            TurnCount::CardsDrawn => self.cards_drawn,
            TurnCount::PermanentsSacrificed => self.permanents_sacrificed,
            TurnCount::PlusOneCountersPutOnCreatures => self.plus_one_counters_put_on_creatures,
            TurnCount::DamageTaken => self.combat_damage_taken + self.noncombat_damage_taken,
            TurnCount::CombatDamageTaken => self.combat_damage_taken,
            TurnCount::NoncombatDamageTaken => self.noncombat_damage_taken,
            TurnCount::PlaysOutsideHand => self.plays_outside_hand,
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

/// Sorted by source then recipient, so each source's hits form one slice.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct DamageHistory(Vec<DamagePair>);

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
    pub source: crate::state::game_object::ObjectLki,
}

/// One cast this turn: the spell's stack appearance and the printed profile
/// it was cast as. The profile outlives the appearance: once an Adventure,
/// Omen or back face leaves the stack, the card shows its front again, but
/// "if you've cast an instant or sorcery spell this turn" still asks what was
/// cast (CR 715.3, 702.181, 712.11).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecordedCast {
    pub object: ObjectId,
    pub profile: crate::state::card::SpellProfile,
    /// Cast from anywhere other than a hand ("from anywhere other than your
    /// hand"), read as the spell was cast.
    pub outside_hand: bool,
}

/// A front-face cast keeps the bare slot recorded before profiles existed;
/// any other profile records `(slot, profile)`.
impl serde::Serialize for RecordedCast {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.outside_hand {
            serde::Serialize::serialize(&(self.object, self.profile, true), serializer)
        } else if self.profile.is_front() {
            serde::Serialize::serialize(&self.object, serializer)
        } else {
            serde::Serialize::serialize(&(self.object, self.profile), serializer)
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
    #[serde(flatten)]
    pub previous: Option<Arc<CompletedTurn>>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub player_controls: Vec<PlayerControl>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    #[serde(serialize_with = "crate::state::game_object::exact")]
    pub graveyard_arrivals: Vec<(ObjectId, GraveyardArrival)>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub combat_hit_sources: Vec<CombatHitSource>,
    /// Sorted by exact battlefield appearance, incremented only at declaration commit.
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    pub attacks_this_turn: Vec<(ObjectId, u32)>,
    /// Exact `(crewer, vehicle)` appearances paired by a crew cost paid this
    /// turn, sorted and deduplicated. Paying the cost crews the Vehicle even
    /// if the ability is countered (CR 702.122d), and a new appearance of
    /// either is a new object with no crew history (CR 400.7).
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    pub crewed_this_turn: Vec<(ObjectId, ObjectId)>,
    /// Exact battlefield appearances each player put a lore counter on this
    /// `(permanent_object, by_player, kind)` for counters put on permanents this
    /// turn, sorted and deduplicated; entry counters included (CR 122.6).
    #[serde(
        skip_serializing_if = "Vec::is_empty",
        serialize_with = "crate::state::game_object::exact"
    )]
    pub counters_put_this_turn: Vec<(ObjectId, PlayerId, crate::state::permanent::CounterKind)>,
    /// Once-each-turn uses by exact source, ability set and slot. A
    /// `TriggerCondition::OnceEachTurn` is recorded as it fires, an
    /// `Effect::MayOnceEachTurn` option as it is taken.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub ability_triggers_this_turn: BTreeMap<AbilityKey, u32>,
    /// Resolution counts for rules that check the Nth resolution this turn.
    /// Resets every turn.
    pub ability_resolutions_this_turn: BTreeMap<AbilityKey, u32>,
    /// Extra turns still to be taken (CR 500.7), the most recently created
    /// last: it is taken first.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub extra_turns: Vec<ExtraTurn>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub additional_combats: Vec<AdditionalCombat>,
    /// Additional end steps to follow the current end step (CR 500.8).
    #[serde(skip_serializing_if = "crate::state::is_zero")]
    pub additional_end_steps: u32,
    /// During an additional combat phase that limits its attackers: which
    /// creatures can attack ("only land creatures can attack"). Boxed: it is
    /// rarely set and would otherwise hold a whole predicate inline in every
    /// cloned game.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub combat_attackers: Option<Box<CardPredicate>>,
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

    /// Earlier casts by this player, bounded by the exact stack appearance.
    pub fn casts_before(&self, caster: PlayerId, spell: ObjectId) -> Option<&[RecordedCast]> {
        let casts = &self.casts.this_turn[caster.0];
        let index = casts.iter().position(|cast| cast.object == spell)?;
        Some(&casts[..index])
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
            Ok(index) => self.attacks_this_turn[index].1 += 1,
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
            player_controls: Vec::new(),
            active_player,
            turn_number: 1,
            turns_completed: [0; 2],
            phase_segments_completed: [0; 2],
            lands_played: 0,
            casts: Default::default(),

            attacks_this_turn: Vec::new(),
            crewed_this_turn: Vec::new(),
            counters_put_this_turn: Vec::new(),
            damage_pairs: Default::default(),
            combat_hit_sources: Vec::new(),
            history: Default::default(),
            graveyard_arrivals: Vec::new(),
            entered_this_turn: EcoVec::new(),
            ability_resolutions_this_turn: BTreeMap::new(),
            ability_triggers_this_turn: BTreeMap::new(),
            extra_turns: Vec::new(),
            beginning: None,
            resume_with: None,
            additional_combats: Vec::new(),
            additional_end_steps: 0,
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
        }
    }

    /// Public schedule projection: no object references, hidden zones or
    /// unresolved effects. Current combat includes ordinary combat so an
    /// unrestricted extra combat needs no new scheduling state to display.
    pub fn public_schedule(&self) -> crate::experience::ScheduleView {
        use crate::experience::{CombatView, ScheduleView};
        let combat = |attackers: Option<&CardPredicate>| CombatView {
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
            current_combat: (self.current_phase_kind() == PhaseKind::Combat)
                .then(|| combat(self.combat_attackers.as_deref())),
            additional_combats: self
                .additional_combats
                .iter()
                .rev()
                .map(|pending| combat(pending.attackers.as_ref()))
                .collect(),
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
        self.player_controls.retain(|control| {
            !control.active
                || ended
                    != match control.duration {
                        PlayerControlDuration::NextCombat => StepKind::EndOfCombat,
                        PlayerControlDuration::NextTurn => StepKind::Cleanup,
                    }
        });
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
        self.additional_end_steps = 0;
        self.combat_attackers = None;
        self.current_phase = PhaseKind::Ending as usize;
        self.current_step = PHASE_STEPS[self.current_phase].len() - 1;
        self.reset_step();
    }

    pub fn advance_step(&mut self) {
        self.end_control_interval(self.current_step_kind());
        self.advance_step_position();
    }

    /// Begin pending intervals only after the game commits to taking this step.
    pub(super) fn start_control_interval(&mut self) {
        let started = self.current_step_kind();
        for control in &mut self.player_controls {
            if control.player == self.active_player && !control.active {
                control.active = started
                    == match control.duration {
                        PlayerControlDuration::NextCombat => StepKind::BeginningOfCombat,
                        PlayerControlDuration::NextTurn => StepKind::Untap,
                    };
            }
        }
    }

    pub(super) fn reset_step(&mut self) {
        self.cleanup_priority = false;
        self.active_drew_this_step = false;
        self.step_initialized = false;
        self.turn_based_actions_complete = false;
    }

    pub(super) fn next_step_position(&self) -> (usize, usize) {
        let repeats = match self.current_step_kind() {
            StepKind::EndOfCombat => !self.additional_combats.is_empty(),
            StepKind::End => self.additional_end_steps > 0,
            _ => false,
        };
        // Both repeat from the start of their phase: the end step is the
        // ending phase's first step.
        if repeats {
            (self.current_phase, 0)
        } else {
            position_after(self.current_phase, self.current_step)
        }
    }

    fn advance_step_position(&mut self) {
        self.reset_step();

        let ended = self.current_step_kind();
        (self.current_phase, self.current_step) = self.next_step_position();
        let started = self.current_step_kind();
        if ended == StepKind::EndOfCombat {
            self.combat_attackers = self
                .additional_combats
                .pop()
                .and_then(|combat| combat.attackers.map(Box::new));
        } else if ended == StepKind::End && started == StepKind::End {
            self.additional_end_steps -= 1;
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
        self.entered_this_turn.clear();
        let active_player = self.active_player;
        let casts = self.casts_mut();
        let previous = CompletedTurn {
            active_player,
            casts: std::mem::take(&mut casts.this_turn),
            unidentified: std::mem::take(&mut casts.unidentified),
            history,
        };
        casts.previous = Some(Arc::new(previous));
        self.ability_resolutions_this_turn.clear();
        self.ability_triggers_this_turn.clear();
        self.turns_completed[self.active_player.0] += 1;
        self.active_player = self.next_turn_player();
    }

    /// Who takes the next turn: the most recent extra turn's player, else
    /// the player after the last ordinary turn (CR 500.7).
    fn next_turn_player(&mut self) -> PlayerId {
        let after_this = PlayerId((self.active_player.0 + 1) % 2);
        match self.extra_turns.pop() {
            Some(turn) => {
                self.resume_with.get_or_insert(after_this);
                let player = turn.player;
                if !turn.during.is_empty() {
                    self.beginning = Some(Box::new(turn));
                }
                player
            }
            None => self.resume_with.take().unwrap_or(after_this),
        }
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
        turn.additional_combats
            .push(AdditionalCombat { attackers: None });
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
        turn.extra_turns = vec![ExtraTurn::plain(PlayerId(0)), ExtraTurn::plain(PlayerId(1))];
        assert_eq!(turn.public_schedule().extra_turns, vec![1, 0]);
        turn.extra_turns.reverse();
        assert_eq!(turn.public_schedule().extra_turns, vec![0, 1]);
        assert_eq!(turn.next_turn_player(), PlayerId(0));
        let schedule = turn.public_schedule();
        assert_eq!(schedule.extra_turns, vec![1]);
        assert_eq!(schedule.resume_with, Some(1));
        assert_eq!(turn.next_turn_player(), PlayerId(1));
        assert!(turn.public_schedule().extra_turns.is_empty());
        assert_eq!(turn.public_schedule().resume_with, Some(1));
        assert_eq!(turn.next_turn_player(), PlayerId(1));
        assert_eq!(turn.public_schedule().resume_with, None);
    }

    #[test]
    fn public_schedule_keeps_current_restriction_then_clears_it_for_unrestricted_combat() {
        let mut turn = TurnState::new(PlayerId(0));
        turn.current_phase = PhaseKind::Combat as usize;
        turn.current_step = 4; // End of combat.
        turn.additional_combats = vec![
            AdditionalCombat { attackers: None },
            AdditionalCombat {
                attackers: Some(CardPredicate {
                    card_type: Some(CardType::Land),
                    ..Default::default()
                }),
            },
        ];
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
