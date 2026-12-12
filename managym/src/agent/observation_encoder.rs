//! Encode one acting view in checkpoint object coordinates.
//! Writes live rows through a `RowWriter` (`PackedRows` for policies,
//! `InputRows` for engine tests).

use super::continuation::ContinuationFrame;
use super::observation::permanent::{Detail, PermanentData as ObservedPermanent};
use super::observation_layout::{
    action, card, decklist, event, fact, name, permanent, player, relation, stack, turn_state,
    ObservationLayoutConfig,
};
use super::observation_rows::{Cell, RowWriter, Table};
use super::play_grant::PlayGrantTerms;
use Cell::{Integer, Scalar, Word};

use std::{
    collections::{BTreeMap, HashMap},
    fmt,
    sync::LazyLock,
};

use crate::{
    agent::observation::{
        ward_life, ward_program, ward_value, CardData, CardTypeData, CastPermissionData,
        ContinuousEffectData, EventData, KeywordData, Observation, PlayerData, RestrictedManaData,
        StackObjectData, StackObjectKindData, TurnData, VisibleCard,
    },
    cards::{
        content_pack::default_content_pack,
        tokens::{name_value, name_value_fmt, quality_token, TokenKind},
    },
    flow::turn::{PhaseKind, StepKind},
    state::{
        ability::DayNight,
        card::{Keyword, QualityLeaf, SourceQuality},
        game_object::ObjectId,
        mana::{Color, ManaRestriction},
        predicate::GraveyardArrival,
        subtype::subtypes,
        zone::ZoneType,
    },
};

// Feature widths. Column indices, names and value encodings live in
// `observation_layout`; open-ended vocabularies (counter kinds, subtypes, set
// characteristics, used abilities) are fact rows, not columns. Fact vocabulary
// ids are the learning tokens' values (`cards::tokens::name_value` of the same
// Rust or printed name). Dense destinations split a word into 16-bit halves.
pub const PLAYER_DIM: usize = player::WIDTH;
pub const CARD_DIM: usize = card::WIDTH;
pub const PERMANENT_DIM: usize = permanent::WIDTH;
pub const STACK_DIM: usize = stack::WIDTH;
pub const FACT_DIM: usize = fact::WIDTH;

/// What a fact row states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum FactKind {
    /// Counters of one kind (+1/+1 included); value: the count.
    Counter = 1,
    /// A subtype an effect added.
    AddedSubtype = 2,
    /// The name an effect set.
    SetName = 3,
    /// A creature type an effect set.
    SetCreatureType = 4,
    /// An activated ability (id: its index) whose use limit is spent.
    UsedAbility = 5,
    // 6 is reserved: effect records are shared-effect rows, and later kinds
    // keep their values.
    /// The copy effect that made a permanent a copy (CR 707.2); source: the
    /// copied printed definition, order: the copy's timestamp.
    Copy = 7,
    /// An exception that is part of a copy's copiable values (CR 707.9b):
    /// id its `Modification`, one row per keyword, subtype or color it names.
    CopyException = 8,
    /// Transform count: id 0 for a permanent, frame index + 1 for a continuation.
    Transforms = 9,
    /// Attacker predicate token for a combat continuation (id: frame index).
    CombatRestriction = 10,
    /// A rules program in learning tokens (detail: token value, values:
    /// token kind and ordinal): a copy exception's payload under its
    /// `Modification` id, a player's pooled mana with a spend effect or combat expiry
    /// under `POOLED_MANA`, a permanent's ward price that is not a mana
    /// value under `WARD`, or a permanent's `StaticAbility::HexproofFrom` /
    /// `StaticAbility::Protection` source quality.
    EffectProgram = 11,
    EffectiveColor = 12,
    KeywordCounterTimestamp = 13,
    ContinuationProgram = 14,
    AbilityResolution = 15,
    TriggeringAmount = 16,
    /// A keyword outside the fixed evergreen columns, joined to its object.
    Keyword = 17,
    ChosenColor = 18,
    ChosenSubtype = 19,
    ChosenName = 20,
    ChosenOpponent = 21,
    ChosenParity = 22,
    /// A source that dealt a player combat damage this turn, joined to the
    /// player, as it was then (CR 510.2): source_definition its shown
    /// definition, value 1 if it was legendary.
    CombatDamageSource = 23,
    /// A counter kind (id) its controller put on this permanent's current
    /// appearance this turn (CR 122.6); value: 1.
    CounterPutThisTurn = 24,
}

impl FactKind {
    /// Divisor of this kind's two raw integer payloads in the logical v11 input.
    pub fn payload_divisor(self) -> u8 {
        match self {
            Self::Counter | Self::CopyException => 10,
            _ => 1,
        }
    }

    pub const ALL: [FactKind; 23] = [
        FactKind::Counter,
        FactKind::AddedSubtype,
        FactKind::SetName,
        FactKind::SetCreatureType,
        FactKind::UsedAbility,
        FactKind::Copy,
        FactKind::CopyException,
        FactKind::Transforms,
        FactKind::CombatRestriction,
        FactKind::EffectProgram,
        FactKind::EffectiveColor,
        FactKind::KeywordCounterTimestamp,
        FactKind::ContinuationProgram,
        FactKind::AbilityResolution,
        FactKind::TriggeringAmount,
        FactKind::Keyword,
        FactKind::ChosenColor,
        FactKind::ChosenSubtype,
        FactKind::ChosenName,
        FactKind::ChosenOpponent,
        FactKind::ChosenParity,
        FactKind::CombatDamageSource,
        FactKind::CounterPutThisTurn,
    ];
}

pub const ACTION_TYPE_DIM: usize = action::DECLARED;
/// Width of the current v11 action layout. Use the config for a selected layout.
pub const ACTION_DIM: usize = action::WIDTH;
/// Selectors encode index+1, reserving zero for absence. Keep f32 integers exact.
pub const MAX_ACTION_SELECTOR: usize = (1 << 24) - 1;
pub const EVENT_DIM: usize = event::WIDTH;
pub const ZONE_DIM: usize = 7;
pub const PHASE_DIM: usize = 5;
pub const STEP_DIM: usize = 12;

/// Policy support selection only; the game's legal actions remain complete.
#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ActionOverflow {
    #[default]
    Error,
    FirstLegal,
}

impl std::str::FromStr for ActionOverflow {
    type Err = &'static str;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "error" => Ok(Self::Error),
            "first-legal" => Ok(Self::FirstLegal),
            _ => Err("unknown action overflow policy"),
        }
    }
}

/// Retain a prefix without renumbering native actions or their Commands.
pub fn policy_action_count(
    count: usize,
    capacity: usize,
    overflow: ActionOverflow,
) -> Result<usize, ObservationEncodeError> {
    if overflow == ActionOverflow::Error {
        check_capacity("actions", count, capacity)?;
    }
    Ok(count.min(capacity))
}
/// Name candidate columns per action row: name row + 1, definition + 1, then
/// the first and last name rows (+ 1) of a naming group choice.
pub const NAME_DIM: usize = name::WIDTH;

/// Decklist rows: definition id + 1, then the main, unseen, sideboard and
/// remaining-sideboard counts (`PlayerData` decklist maps).
pub const DECKLIST_DIM: usize = decklist::WIDTH;

/// Columns in each seat's turn history row.
pub const TURN_STATE_DIM: usize = turn_state::WIDTH;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ObservationEncoderConfig {
    pub layout: ObservationLayoutConfig,
    pub action_overflow: ActionOverflow,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ObservationEncodeError {
    InvalidShared(&'static str),
    InvalidName(&'static str),
    Capacity {
        field: &'static str,
        capacity: usize,
        actual: usize,
    },
    /// State the policy input has no columns or rows for; encoding it would
    /// hide a distinction the game makes.
    Unrepresentable(String),
    /// Missing permanent or spell identity, which input v11 requires.
    HistoricalObservation,
}

impl fmt::Display for ObservationEncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidName(reason) => write!(f, "invalid name candidate: {reason}"),
            Self::InvalidShared(reason) => write!(f, "invalid shared effects: {reason}"),
            Self::Unrepresentable(state) => {
                write!(f, "the policy input cannot represent {state}")
            }
            Self::HistoricalObservation => write!(
                f,
                "policy input v11 requires permanent and spell identities in this historical observation"
            ),
            Self::Capacity {
                field,
                capacity,
                actual,
            } => write!(
                f,
                "observation capacity exceeded: {field} {actual} > {capacity}"
            ),
        }
    }
}

impl std::error::Error for ObservationEncodeError {}

/// Only visible sideboard identities occupy card slots, after the viewer's
/// in-game cards. Their features distinguish an opponent's revealed candidate.
#[derive(Clone, Copy)]
pub(super) struct SideboardSlot {
    pub candidate_id: i32,
    pub registry_key: i32,
    pub is_mine: bool,
}

fn observed_sideboard(
    obs: &Observation,
) -> impl ExactSizeIterator<Item = SideboardSlot> + Clone + '_ {
    obs.agent_sideboard.iter().map(|card| SideboardSlot {
        candidate_id: card.candidate_id,
        registry_key: card.registry_key,
        is_mine: card.owner_id == obs.agent.id,
    })
}

#[cfg(any(feature = "python", test))]
pub(super) fn object_coordinates(
    obs: &Observation,
    limits: super::observation_limits::ObservationLimits,
) -> Result<HashMap<i32, i32>, ObservationEncodeError> {
    board_coordinates(
        obs,
        limits,
        [&obs.agent_cards[..], &obs.opponent_cards[..]],
        [&obs.agent_permanents, &obs.opponent_permanents],
        observed_sideboard(obs),
    )
}

type Battlefield<'a, D> = [&'a [ObservedPermanent<D>]; 2];

fn board_coordinates(
    obs: &Observation,
    limits: super::observation_limits::ObservationLimits,
    cards: [&[impl EncodingCard]; 2],
    permanents: Battlefield<'_, impl Detail>,
    sideboard: impl ExactSizeIterator<Item = SideboardSlot> + Clone,
) -> Result<HashMap<i32, i32>, ObservationEncodeError> {
    // Every link addresses the checkpoint's configured object coordinates, even
    // when its destination stores only live rows.
    let object_capacity = limits
        .cards_per_player
        .saturating_add(limits.permanents_per_player)
        .saturating_mul(2)
        .saturating_add(2)
        .saturating_add(limits.stack_objects);
    check_capacity("object coordinates", object_capacity, i32::MAX as usize)?;
    let mut objects = HashMap::with_capacity(
        2 + cards[0].len()
            + sideboard.len()
            + cards[1].len()
            + 2 * (permanents[0].len() + permanents[1].len() + obs.stack_objects.len()),
    );
    let permanent_start = 2 + 2 * limits.cards_per_player;
    let stack_start = permanent_start + 2 * limits.permanents_per_player;
    let seats = [(&obs.agent, permanents[0]), (&obs.opponent, permanents[1])];
    let agent_cards = cards[0].len();
    for (seat, ((player, permanents), cards)) in seats.into_iter().zip(cards).enumerate() {
        objects.insert(player.id, seat as i32);
        for (i, card) in cards.iter().enumerate() {
            objects.insert(
                card.facts().id,
                (2 + seat * limits.cards_per_player + i) as i32,
            );
        }
        for (i, permanent) in permanents.iter().enumerate() {
            let index = (permanent_start + seat * limits.permanents_per_player + i) as i32;
            objects.insert(permanent.id, index);
            if let Some(id) = permanent.object_id {
                objects.insert(id, index);
            }
        }
    }
    for (i, card) in sideboard.enumerate() {
        objects.insert(card.candidate_id, (2 + agent_cards + i) as i32);
    }
    for (i, object) in obs.stack_objects.iter().enumerate() {
        let index = (stack_start + i) as i32;
        objects.insert(object.stack_object_id, index);
        if let Some(spell) = &object.spell {
            objects.insert(spell.object_id, index);
        }
    }
    Ok(objects)
}

pub fn encode_rows(
    obs: &Observation,
    config: &ObservationEncoderConfig,
    out: &mut impl RowWriter,
) -> Result<(), ObservationEncodeError> {
    encode_board_rows(
        obs,
        [&obs.agent_cards[..], &obs.opponent_cards[..]],
        [&obs.agent_permanents, &obs.opponent_permanents],
        observed_sideboard(obs),
        config,
        out,
        |_, player| {
            let maps = [
                &player.main_counts,
                &player.unseen_counts,
                &player.sideboard_counts,
                &player.remaining_sideboard_counts,
            ];
            let mut rows = DecklistRows::new();
            for (column, counts) in maps.into_iter().enumerate() {
                for (&definition, &count) in counts.iter().flatten() {
                    rows.entry(definition).or_default()[column] = count;
                }
            }
            rows
        },
    )
}

pub(super) type DecklistRows = BTreeMap<u32, [u32; 4]>;

pub(super) fn encode_board_rows(
    obs: &Observation,
    cards: [&[impl EncodingCard]; 2],
    permanents: Battlefield<'_, impl Detail>,
    sideboard: impl ExactSizeIterator<Item = SideboardSlot> + Clone,
    config: &ObservationEncoderConfig,
    out: &mut impl RowWriter,
    mut decklist_rows: impl FnMut(usize, &PlayerData) -> DecklistRows,
) -> Result<(), ObservationEncodeError> {
    let layout = &config.layout;
    let limits = layout.limits;
    if obs.historical() {
        return Err(ObservationEncodeError::HistoricalObservation);
    }
    if let Some(state) = unrepresentable_state(obs) {
        return Err(ObservationEncodeError::Unrepresentable(state));
    }
    let action_count = policy_action_count(
        obs.action_space.actions.len(),
        limits.actions,
        config.action_overflow,
    )?;
    for (field, actual, capacity) in [
        (
            "agent_cards plus sideboard",
            cards[0].len() + sideboard.len(),
            limits.cards_per_player,
        ),
        ("opponent_cards", cards[1].len(), limits.cards_per_player),
        (
            "agent_permanents",
            permanents[0].len(),
            limits.permanents_per_player,
        ),
        (
            "opponent_permanents",
            permanents[1].len(),
            limits.permanents_per_player,
        ),
        ("stack", obs.stack_objects.len(), limits.stack_objects),
    ] {
        check_capacity(field, actual, capacity)?;
    }
    for action in obs.action_space.actions.iter().take(action_count) {
        if action.name_group_artifact_only
            && (action.name_group.is_none() || action.name_index.is_some())
        {
            return Err(ObservationEncodeError::InvalidName(
                "artifact scope requires a name group",
            ));
        }
        if let Some(definition) = action.name_definition {
            if action.name_index.is_none() || definition as usize > MAX_ACTION_SELECTOR {
                return Err(ObservationEncodeError::InvalidName(
                    "missing identity or definition exceeds exact integer capacity",
                ));
            }
        }

        if let Some(index) = action.continuation_index {
            if index >= obs.continuation.len() {
                return Err(ObservationEncodeError::Capacity {
                    field: "action continuation reference",
                    capacity: obs.continuation.len(),
                    actual: index + 1,
                });
            }
        }
        for index in [action.mode_index, action.ability_index, action.name_index]
            .into_iter()
            .flatten()
            .chain(action.name_group.into_iter().flatten())
        {
            if index > MAX_ACTION_SELECTOR {
                return Err(ObservationEncodeError::Capacity {
                    field: "action selector",
                    capacity: MAX_ACTION_SELECTOR,
                    actual: index,
                });
            }
        }
        check_capacity("action focus", action.focus.len(), layout.focus_objects)?;
    }
    let memory = limits.decision_memory();
    if memory.iter().any(|&n| n != 0) {
        if memory.contains(&0) {
            return Err(ObservationEncodeError::InvalidShared(
                "decision memory requires v11 and all companion capacities",
            ));
        }
        let log = &obs.decision_memory;
        for (field, actual, capacity) in [
            ("decision_records", log.len(), limits.decision_records),
            (
                "decision_references",
                log.reference_count(),
                limits.decision_references,
            ),
            (
                "decision_reference_details",
                log.detail_count(),
                limits.decision_reference_details,
            ),
            (
                "decision_members",
                log.member_count(),
                limits.decision_members,
            ),
        ] {
            check_capacity(field, actual, capacity)?;
        }
        super::decision_memory::write(log, out)?;
    }

    let objects = board_coordinates(obs, limits, cards, permanents, sideboard.clone())?;
    let seats = [
        (
            &obs.agent,
            permanents[0],
            Table::AgentPlayer,
            Table::AgentCards,
            Table::AgentPermanents,
        ),
        (
            &obs.opponent,
            permanents[1],
            Table::OpponentPlayer,
            Table::OpponentCards,
            Table::OpponentPermanents,
        ),
    ];
    let link = |id: Option<i32>| {
        Integer(
            id.and_then(|id| objects.get(&id))
                .map_or(0, |n| i64::from(*n) + 1),
        )
    };
    let stamps = observation_timestamps(obs, permanents);
    let rank = |stamp| stamps.binary_search(&stamp).ok().map(|i| i as i64 + 1);
    let combat_damage_flags = |seats: &[usize]| {
        [obs.agent.player_index, obs.opponent.player_index]
            .map(|seat| flag(seats.contains(&(seat as usize))))
    };
    let context = CardContext {
        viewer_id: obs.agent.id,
        turn_number: obs.turn.turn_number,
    };
    for (seat, ((player, permanents, player_table, card_table, permanent_table), seat_cards)) in
        seats.into_iter().zip(cards).enumerate()
    {
        let mine = flag(seat == 0);
        let mut row = [Cell::ZERO; PLAYER_DIM];
        encode_player_features(player, &obs.turn, &mut row);
        row[player::DECKLISTS_OPEN] = flag(!obs.decklists_closed);
        out.write(player_table, 0, 0, &row)?;
        let row = turn_state_row(player, &obs.turn);
        out.write(Table::PlayerTurnState, 0, seat, &row)?;
        let card_count = seat_cards.len();
        for (slot, card) in seat_cards.iter().enumerate() {
            let columns = card.columns();
            let mut row = [Cell::ZERO; CARD_DIM];
            encode_card_features(&columns, card.facts().grants, mine, &context, &mut row);
            out.write(card_table, 0, slot, &row)?;
            out.write(
                Table::SemanticCards,
                seat,
                slot,
                &[Integer(i64::from(columns.registry_key) + 1)],
            )?;
            out.write(
                Table::CardTurnState,
                seat,
                slot,
                &[flag(columns.from_battlefield_this_turn)],
            )?;
        }
        if seat == 0 {
            for (i, card) in sideboard.clone().enumerate() {
                let slot = card_count + i;
                let mut row = [Cell::ZERO; CARD_DIM];
                row[card::IS_MINE] = flag(card.is_mine);
                for column in [card::OUTSIDE, card::VALID] {
                    row[column] = Integer(1);
                }
                out.write(card_table, 0, slot, &row)?;
                out.write(
                    Table::SemanticCards,
                    seat,
                    slot,
                    &[Integer(i64::from(card.registry_key) + 1)],
                )?;
                out.write(Table::CardTurnState, seat, slot, &[Cell::ZERO])?;
            }
        }
        for (slot, permanent) in permanents.iter().enumerate() {
            let mut row = [Cell::ZERO; PERMANENT_DIM];
            encode_permanent_features(permanent, mine, &mut row);
            [
                row[permanent::COMBAT_DAMAGE_TO_ME],
                row[permanent::COMBAT_DAMAGE_TO_OPPONENT],
            ] = combat_damage_flags(&permanent.combat_damage_to_players);
            row[permanent::ATTACKED_PERMANENT] = link(permanent.attacked_permanent);
            row[permanent::ATTACHED_TO] = link(permanent.attached_to);
            // Player ids share the object reference space; the flags say
            // which seat an enchanted player is relative to the viewer.
            row[permanent::ATTACHED_TO_ME] = flag(permanent.attached_to == Some(obs.agent.id));
            row[permanent::ATTACHED_TO_OPPONENT] =
                flag(permanent.attached_to == Some(obs.opponent.id));
            row[permanent::KICKED] = flag(permanent.kicked);
            row[permanent::BLOCKING] = link(permanent.blocking);
            row[permanent::TIMESTAMP] = Integer(rank(permanent.timestamp()).ok_or(
                ObservationEncodeError::InvalidShared("missing permanent timestamp"),
            )?);
            out.write(permanent_table, 0, slot, &row)?;
        }
        check_capacity(
            "known hand",
            player.known_hand.len(),
            limits.cards_per_player,
        )?;
        for (i, (definition, count)) in player.known_hand.iter().enumerate() {
            out.write(
                Table::KnownHand,
                seat,
                i,
                &[Integer(i64::from(*definition) + 1), Integer(*count as i64)],
            )?;
        }
        check_capacity(
            "known library",
            player.known_library.len(),
            crate::state::knowledge::KNOWN_LIBRARY_ROWS,
        )?;
        for (i, (position, definition)) in player.known_library.iter().enumerate() {
            out.write(
                Table::KnownLibrary,
                seat,
                i,
                &[
                    Integer(i64::from(*definition) + 1),
                    Integer(*position as i64 + 1),
                ],
            )?;
        }
        let deck = decklist_rows(seat, player);
        check_capacity("decklist definitions", deck.len(), limits.cards_per_player)?;
        for (i, (definition, counts)) in deck.into_iter().enumerate() {
            let mut row = [Cell::ZERO; DECKLIST_DIM];
            row[decklist::DEFINITION] = Integer(i64::from(definition) + 1);
            row[decklist::MAIN..].copy_from_slice(&counts.map(|count| Integer(i64::from(count))));
            out.write(Table::Decklists, seat, i, &row)?;
        }
    }
    for (slot, object) in obs.stack_objects.iter().enumerate() {
        let mut row = [Cell::ZERO; STACK_DIM];
        encode_stack_features(object, obs.agent.id, &mut row);
        [
            row[stack::COMBAT_DAMAGE_TO_ME],
            row[stack::COMBAT_DAMAGE_TO_OPPONENT],
        ] = combat_damage_flags(&object.combat_damage_to_players);
        row[stack::SOURCE] = link(object.source_permanent_id);
        row[stack::SNEAK_DEFENDER] = link(object.sneak_defender);
        out.write(Table::Stack, 0, slot, &row)?;
    }
    encode_facts(obs, cards, permanents, &objects, rank, limits.facts, out)?;
    super::shared_effects::encode_with_ranks(obs, &objects, rank, limits, out)?;
    let continuation_rows = super::continuation::write_rows(
        &obs.continuation,
        obs.agent.player_index as usize,
        &objects,
        limits.relations,
        out,
    )?;

    check_capacity(
        "turn history relations",
        relation_count(&obs.continuation, permanents.into_iter().flatten()),
        limits.relations,
    )?;
    let mut next = continuation_rows;
    for source in permanents.into_iter().flatten() {
        let pairs = (source.damaged_permanents.iter().map(|&target| (11, target)))
            .chain(source.crewed_vehicles.iter().map(|&vehicle| (12, vehicle)))
            .chain(source.chosen_permanents.iter().map(|&chosen| (13, chosen)));
        for (kind, target) in pairs {
            let mut row = [Cell::ZERO; relation::WIDTH];
            // A standalone pair owns its pooling group, separate from pending work.
            row[relation::FRAME] =
                Integer((obs.continuation.len() + next - continuation_rows + 1) as i64);
            row[relation::KIND] = Integer(kind);
            row[relation::SOURCE] = link(Some(source.id));
            row[relation::REFERENCE] = link(Some(target));
            row[relation::VALID] = Integer(1);
            out.write(Table::Relations, 0, next, &row)?;
            next += 1;
        }
    }
    encode_actions(obs, layout, out, &objects)?;
    if layout.policy_history {
        let rows = super::policy_history::encode(obs, limits.events, &objects);
        for (i, row) in rows.into_iter().enumerate() {
            out.write(Table::Events, 0, i, &row.map(Integer))?;
        }
    } else {
        encode_events(&obs.recent_events, limits.events, out)?;
    }
    Ok(())
}

/// Rows the relations table needs: pending work, then turn history.
pub fn relation_count<'a, D: Detail + 'a>(
    frames: &[ContinuationFrame],
    permanents: impl IntoIterator<Item = &'a ObservedPermanent<D>>,
) -> usize {
    let history: usize = permanents
        .into_iter()
        .map(|permanent| {
            permanent.damaged_permanents.len()
                + permanent.crewed_vehicles.len()
                + permanent.chosen_permanents.len()
        })
        .sum();
    super::continuation::relation_count(frames) + history
}

pub(super) fn check_capacity(
    field: &'static str,
    actual: usize,
    capacity: usize,
) -> Result<(), ObservationEncodeError> {
    if actual > capacity {
        Err(ObservationEncodeError::Capacity {
            field,
            actual,
            capacity,
        })
    } else {
        Ok(())
    }
}

fn turn_state_row(player: &PlayerData, turn: &TurnData) -> [Cell; TURN_STATE_DIM] {
    let mut row = [Cell::ZERO; TURN_STATE_DIM];
    let history = &player.turn_history;
    row[turn_state::LIFE_GAINS] = Integer(i64::from(history.life_gains));
    row[turn_state::LIFE_GAINED] = Integer(i64::from(history.life_gained));
    row[turn_state::MANA_SPENT_CASTING] = Integer(i64::from(history.mana_spent_casting));
    row[turn_state::CREATURES_DIED] = Integer(i64::from(history.creatures_died));
    row[turn_state::PERMANENTS_LEFT] = Integer(i64::from(history.permanents_left));
    row[turn_state::NONLAND_PERMANENTS_LEFT] = Integer(i64::from(history.nonland_permanents_left));
    row[turn_state::WARPED_THIS_TURN] = flag(history.warped_this_turn);
    row[turn_state::LOYALTY_ABILITIES_ACTIVATED] =
        Integer(i64::from(history.loyalty_abilities_activated));
    row[turn_state::EXHAUST_ABILITIES_ACTIVATED] =
        Integer(i64::from(history.exhaust_abilities_activated));
    row[turn_state::CARDS_DISCARDED] = Integer(i64::from(history.cards_discarded));
    row[turn_state::CARDS_FROM_LIBRARY_TO_GRAVEYARD] =
        Integer(i64::from(history.cards_from_library_to_graveyard));
    row[turn_state::SCRIED] = flag(history.scried);
    row[turn_state::SURVEILLED] = flag(history.surveilled);
    row[turn_state::PROLIFERATED] = flag(history.proliferated);
    row[turn_state::PLUS_ONE_COUNTERS_PUT_ON_CREATURES] =
        Integer(i64::from(history.plus_one_counters_put_on_creatures));
    row[turn_state::SEARCHED_LIBRARY] = flag(history.searched_library);
    row[turn_state::NONCOMBAT_DAMAGE_TAKEN] = Integer(i64::from(history.noncombat_damage_taken));
    row[turn_state::COMBAT_DAMAGE_TAKEN] = Integer(i64::from(history.combat_damage_taken));
    row[turn_state::EQUIP_ABILITIES_ACTIVATED] =
        Integer(i64::from(history.equip_abilities_activated));
    row[turn_state::MAX_ATTACK_BATCH_POWER] = Integer(i64::from(history.max_attack_batch_power));
    row[turn_state::COMBAT_PHASES] = Integer(i64::from(history.combat_phases));
    row[turn_state::END_STEPS] = Integer(i64::from(history.end_steps));
    row[turn_state::FLIPPED_COIN] = flag(history.flipped_coin);
    row[turn_state::PLAYS_OUTSIDE_HAND] = Integer(i64::from(history.plays_outside_hand));
    row[turn_state::NONCOMBAT_DAMAGE_TAKEN_LAST_TURN] =
        Integer(i64::from(player.noncombat_damage_taken_last_turn));
    row[turn_state::LIFE_LOST] = Scalar(player.turn_history.life_lost as f32 / 20.0);
    row[turn_state::SPELLS_CAST] = Scalar(player.spells_cast as f32 / 10.0);
    row[turn_state::SPELLS_CAST_LAST_TURN] = Integer(i64::from(player.spells_cast_last_turn));
    row[turn_state::WAS_ACTIVE_LAST_TURN] = flag(turn.last_turn_player_id == Some(player.id));
    for class in player
        .restricted_mana
        .iter()
        .filter(|class| class.except_nonartifact_spells)
    {
        for slot in 0..6 {
            let cell = &mut row[turn_state::NONARTIFACT_MANA_WHITE + slot];
            *cell = Scalar(cell.scalar() + class.mana[slot] as f32 / 10.0);
        }
    }
    row
}

/// The subtypes with restricted-mana columns, in column order. A class
/// admitting several subtypes counts under each column.
const RESTRICTED_SUBTYPE_COLUMNS: [&str; 3] = ["Lesson", "Shrine", "Ally"];

/// The restrictions the player columns state exactly. With the total, the
/// overlapping Lesson and Shrine columns solve uniquely for these classes and
/// no others: a Lesson-or-Ally class beside a Shrine class sums like a Lesson
/// class beside a Shrine-or-Ally one. Powerstone mana has its own v10 columns.
pub(crate) fn representable(restriction: &ManaRestriction) -> bool {
    static REPRESENTABLE: LazyLock<[ManaRestriction; 4]> = LazyLock::new(|| {
        [
            ManaRestriction::spell(["Lesson"]),
            ManaRestriction::spell(["Lesson", "Shrine"]),
            ManaRestriction::only(["Ally"], ["Ally"]),
            ManaRestriction::ExceptNonartifactSpells,
        ]
    });
    REPRESENTABLE.contains(restriction)
}

/// Restricted mana in `obs` that the player columns cannot state exactly, if
/// any. Encoders refuse it before writing a buffer; its subtypes stay
/// complete in `RestrictedManaData` and the text observation.
pub fn unrepresentable_state(obs: &Observation) -> Option<String> {
    obs.agent
        .restricted_mana
        .iter()
        .chain(&obs.opponent.restricted_mana)
        .map(RestrictedManaData::restriction)
        .find(|restriction| !representable(restriction))
        .map(|restriction| format!("mana restricted to {}", restriction.describe()))
}

fn encode_player_features(player: &PlayerData, turn: &TurnData, out: &mut [Cell]) {
    out[player::LIFE] = Scalar(player.life as f32 / 20.0);
    out[player::IS_ACTIVE] = flag(player.is_active);

    for i in 0..ZONE_DIM {
        out[player::LIBRARY_COUNT + i] = Scalar(player.zone_counts[i] as f32 / 60.0);
    }

    let phase_index = usize::from(phase_index(turn.phase));
    if phase_index < PHASE_DIM {
        out[player::PHASE_BEGINNING + phase_index] = Integer(1);
    }

    let step_index = usize::from(step_index(turn.step));
    if step_index < STEP_DIM {
        out[player::STEP_UNTAP + step_index] = Integer(1);
    }

    out[player::GRAVEYARD_LESSONS] = Scalar(player.graveyard_lessons as f32 / 10.0);
    out[player::COMBAT_MANA] = Scalar(player.combat_mana as f32 / 10.0);
    for slot in 0..6 {
        out[player::MANA_WHITE + slot] = Scalar(player.mana[slot] as f32 / 10.0);
        out[player::LESSON_MANA_WHITE + slot] = Scalar(player.lesson_mana[slot] as f32 / 10.0);
    }
    // Restricted mana each column's subtype may use, by color. A class
    // admitting several subtypes counts under each, so these columns
    // overlap and need not sum to the total above.
    for (index, subtype) in RESTRICTED_SUBTYPE_COLUMNS.iter().enumerate() {
        for class in player
            .restricted_mana
            .iter()
            .filter(|class| class.admits(subtype))
        {
            for slot in 0..6 {
                let cell = &mut out[player::RESTRICTED_LESSON_WHITE + 6 * index + slot];
                *cell = Scalar(cell.scalar() + class.mana[slot] as f32 / 10.0);
            }
        }
    }
    out[player::HAND_ONLY] = flag(player.hand_only_until.is_some());
    out[player::HEXPROOF] = flag(player.hexproof);
    out[player::NO_MAXIMUM_HAND_SIZE] = flag(player.no_maximum_hand_size);
    out[player::ENDURING_STORY] = flag(player.enduring_story);
    out[player::STEP_FIRST_STRIKE_COMBAT_DAMAGE] =
        flag(turn.step == StepKind::FirstStrikeCombatDamage);
    out[player::TURN] = Scalar(turn.turn_number as f32 / 20.0);
    out[player::IS_DAY] = flag(turn.day_night == Some(DayNight::Day));
    out[player::IS_NIGHT] = flag(turn.day_night == Some(DayNight::Night));
    // Seat 0 is on the play.
    out[player::SEAT] = Integer(player.player_index as i64);
    out[player::KEEPS_RED_MANA] = flag(player.keeps_red_mana);
    let history = &player.turn_history;
    out[player::ATTACKED] = flag(history.attacked);
    out[player::PERMANENTS_SACRIFICED] = Scalar(history.permanents_sacrificed as f32 / 10.0);
    out[player::LAND_ENTERED] = flag(history.land_entered);
    out[player::CARDS_DRAWN] = Scalar(history.cards_drawn as f32 / 10.0);
    for (index, kind) in crate::flow::turn::Bending::ALL.into_iter().enumerate() {
        out[player::BENT_WATER + index] = flag(history.bent & kind as u8 != 0);
    }
    out[player::EXTRA_TURNS] = Integer(player.extra_turns as i64);
    out[player::ADDITIONAL_COMBATS] = Integer(player.additional_combats as i64);
    out[player::ADDITIONAL_END_STEPS] = Integer(i64::from(player.additional_end_steps));
}

/// Only the visible card values consumed by policy columns and their joins.
#[derive(Clone)]
pub(super) struct CardColumns {
    registry_key: i32,
    zone: ZoneType,
    power: i32,
    toughness: i32,
    printed_loyalty: Option<i32>,
    mana_value: u8,
    card_types: CardTypeData,
    keywords: KeywordData,
    is_token: bool,
    is_ally: bool,
    is_lesson: bool,
    is_legendary: bool,
    has_ward: bool,
    ward_cost: i32,
    kicker_cost: i32,
    x: Option<i32>,
    from_battlefield_this_turn: bool,
    put_into_graveyard_this_turn: bool,
}

/// Sparse card facts and their public object join. Coordinate and fact passes
/// can read these without reconstructing a row of numeric features.
pub(super) struct CardFacts<'a> {
    id: i32,
    keywords: KeywordData,
    grants: &'a [CastPermissionData],
    counters: &'a BTreeMap<String, i32>,
    chosen_creature_type: Option<&'a str>,
}

pub(super) trait EncodingCard {
    fn facts(&self) -> CardFacts<'_>;
    fn effective_color_ids(&self) -> impl Iterator<Item = i32>;
    fn columns(&self) -> CardColumns;
}

pub(super) struct ProjectedCard {
    id: i32,
    columns: CardColumns,
    grants: Vec<CastPermissionData>,
    counters: BTreeMap<String, i32>,
    chosen_creature_type: Option<String>,
    color_override: u8,
}

impl ProjectedCard {
    pub fn project(
        game: &crate::flow::game::Game,
        id: ObjectId,
        zone: ZoneType,
        card: VisibleCard,
    ) -> Self {
        let face = &game.state[id];
        let ward = face.ward();
        let ward_cost = ward_value(ward);
        let columns = CardColumns {
            registry_key: card.registry_key,
            zone,
            power: card.power_toughness.0,
            toughness: card.power_toughness.1,
            printed_loyalty: face.loyalty,
            mana_value: face.mana_cost.as_ref().map_or(0, |cost| cost.mana_value),
            card_types: CardTypeData::from_types(&face.types),
            keywords: KeywordData::from_keywords(&face.keywords),
            is_token: card.is_token,
            is_ally: face.has_subtype("Ally"),
            is_lesson: card.is_lesson,
            is_legendary: face.is_legendary(),
            has_ward: ward_cost > 0 || ward_life(ward) > 0 || !ward_program(ward).is_empty(),
            ward_cost,
            kicker_cost: face
                .optional_cost()
                .map_or(0, |cost| i32::from(cost.mana_value)),
            x: None,
            from_battlefield_this_turn: card.arrival == Some(GraveyardArrival::Battlefield),
            put_into_graveyard_this_turn: card.arrival.is_some(),
        };
        Self {
            id: card.id,
            columns,
            grants: card.cast_permissions,
            counters: card.counters,
            chosen_creature_type: card.chosen_creature_type,
            color_override: card.color_override,
        }
    }
}

impl EncodingCard for ProjectedCard {
    fn facts(&self) -> CardFacts<'_> {
        CardFacts {
            id: self.id,
            keywords: self.columns.keywords,
            grants: &self.grants,
            counters: &self.counters,
            chosen_creature_type: self.chosen_creature_type.as_deref(),
        }
    }

    fn effective_color_ids(&self) -> impl Iterator<Item = i32> {
        [
            (Color::White, "Color::White"),
            (Color::Blue, "Color::Blue"),
            (Color::Black, "Color::Black"),
            (Color::Red, "Color::Red"),
            (Color::Green, "Color::Green"),
        ]
        .into_iter()
        .filter(|(color, _)| self.color_override & color.bit() != 0)
        .map(|(_, name)| name_value(name))
    }

    fn columns(&self) -> CardColumns {
        self.columns.clone()
    }
}

impl EncodingCard for CardData {
    fn facts(&self) -> CardFacts<'_> {
        CardFacts {
            id: self.id,
            keywords: self.keywords,
            grants: &self.cast_permissions,
            counters: &self.counters,
            chosen_creature_type: self.chosen_creature_type.as_deref(),
        }
    }

    fn effective_color_ids(&self) -> impl Iterator<Item = i32> {
        self.colors
            .iter()
            .flatten()
            .map(|color| name_value_fmt(format_args!("Color::{color}")))
    }

    fn columns(&self) -> CardColumns {
        CardColumns {
            registry_key: self.registry_key,
            zone: self.zone,
            power: self.power,
            toughness: self.toughness,
            printed_loyalty: self.printed_loyalty,
            mana_value: self.mana_cost.mana_value,
            card_types: self.card_types.clone(),
            keywords: self.keywords,
            is_token: self.is_token,
            is_ally: self.is_ally,
            is_lesson: self.is_lesson,
            is_legendary: self.is_legendary,
            has_ward: self.ward_cost > 0 || self.ward_life > 0 || !self.ward_program.is_empty(),
            ward_cost: self.ward_cost,
            kicker_cost: self.kicker_cost,
            x: self.x,
            from_battlefield_this_turn: self.from_battlefield_this_turn,
            put_into_graveyard_this_turn: self.put_into_graveyard_this_turn,
        }
    }
}

struct CardContext {
    viewer_id: i32,
    turn_number: u32,
}

fn encode_card_features(
    card: &CardColumns,
    grants: &[CastPermissionData],
    is_mine: Cell,
    context: &CardContext,
    out: &mut [Cell],
) {
    let zone_index = (card.zone as i32 & 0xFF) as usize;
    if zone_index < ZONE_DIM {
        out[card::ZONE_LIBRARY + zone_index] = Integer(1);
    }
    out[card::IS_MINE] = is_mine;
    out[card::POWER] = Scalar(card.power as f32 / 10.0);
    out[card::TOUGHNESS] = Scalar(card.toughness as f32 / 10.0);
    out[card::MANA_VALUE] = Scalar(card.mana_value as f32 / 10.0);
    out[card::IS_LAND] = flag(card.card_types.is_land);
    out[card::IS_CREATURE] = flag(card.card_types.is_creature);
    out[card::IS_ARTIFACT] = flag(card.card_types.is_artifact);
    out[card::IS_ENCHANTMENT] = flag(card.card_types.is_enchantment);
    out[card::IS_PLANESWALKER] = flag(card.card_types.is_planeswalker);
    out[card::IS_BATTLE] = flag(card.card_types.is_battle);
    out[card::FLYING] = flag(card.keywords.has(Keyword::Flying));
    out[card::REACH] = flag(card.keywords.has(Keyword::Reach));
    out[card::HASTE] = flag(card.keywords.has(Keyword::Haste));
    out[card::VIGILANCE] = flag(card.keywords.has(Keyword::Vigilance));
    out[card::TRAMPLE] = flag(card.keywords.has(Keyword::Trample));
    out[card::FIRST_STRIKE] = flag(card.keywords.has(Keyword::FirstStrike));
    out[card::DOUBLE_STRIKE] = flag(card.keywords.has(Keyword::DoubleStrike));
    out[card::DEATHTOUCH] = flag(card.keywords.has(Keyword::Deathtouch));
    out[card::LIFELINK] = flag(card.keywords.has(Keyword::Lifelink));
    out[card::DEFENDER] = flag(card.keywords.has(Keyword::Defender));
    out[card::MENACE] = flag(card.keywords.has(Keyword::Menace));
    out[card::FLASH] = flag(card.keywords.has(Keyword::Flash));
    out[card::IS_TOKEN] = flag(card.is_token);
    out[card::IS_ALLY] = flag(card.is_ally);
    out[card::IS_LESSON] = flag(card.is_lesson);
    out[card::HAS_WARD] = flag(card.has_ward);
    out[card::WARD_COST] = Scalar(card.ward_cost as f32 / 10.0);
    out[card::HAS_KICKER] = flag(card.kicker_cost > 0);
    out[card::KICKER_COST] = Scalar(card.kicker_cost as f32 / 10.0);
    out[card::HEXPROOF] = flag(card.keywords.has(Keyword::Hexproof));
    out[card::INDESTRUCTIBLE] = flag(card.keywords.has(Keyword::Indestructible));
    out[card::IS_LEGENDARY] = flag(card.is_legendary);
    if let Some(permission) = grants.first() {
        out[card::PERMISSION] = Integer(1);
        out[card::PERMISSION_IS_MINE] = flag(permission.player_id == context.viewer_id);
        if let Some(cost) = &permission.cost {
            out[card::PERMISSION_HAS_COST] = Integer(1);
            out[card::PERMISSION_MANA_VALUE] = Scalar(cost.mana_value as f32 / 10.0);
        }
        out[card::PERMISSION_THIS_TURN] = flag(permission.this_turn);
        out[card::PERMISSION_OWN_TURN_ONLY] = flag(permission.own_turn_only);
        // Not yet usable: "cast it on a later turn" and this is that turn
        // or earlier.
        out[card::PERMISSION_NOT_YET] = flag(
            permission
                .after_turn
                .is_some_and(|turn| context.turn_number <= turn),
        );
        out[card::PERMISSION_HAS_SOURCE] = flag(permission.source_permanent_id.is_some());
        out[card::PERMISSION_FLASH] = flag(permission.flash);
        out[card::PERMISSION_ANY_MANA] = flag(permission.any_mana);
        out[card::PERMISSION_WATERBEND] = flag(permission.waterbend);
        out[card::PERMISSION_FORETOLD] = flag(permission.foretold);
        out[card::PERMISSION_THROUGH_NEXT_TURN] = flag(permission.through_next_turn);
    }
    if let Some(x) = card.x {
        out[card::HAS_X] = Integer(1);
        out[card::X] = Scalar(x as f32 / 10.0);
    }
    out[card::VALID] = Integer(1);
    out[card::PUT_INTO_GRAVEYARD_THIS_TURN] = flag(card.put_into_graveyard_this_turn);
    out[card::PRINTED_LOYALTY] = Integer(i64::from(card.printed_loyalty.unwrap_or_default()));
}

fn encode_permanent_features(
    permanent: &ObservedPermanent<impl Detail>,
    is_mine: Cell,
    out: &mut [Cell],
) {
    let card = &permanent.characteristics;
    out[permanent::IS_MINE] = is_mine;
    out[permanent::TAPPED] = flag(permanent.tapped);
    out[permanent::DAMAGE] = Scalar(permanent.damage as f32 / 10.0);
    out[permanent::SUMMONING_SICK] = flag(permanent.is_summoning_sick);
    out[permanent::PLUS_ONE_COUNTERS] = Scalar(permanent.plus1_counters as f32 / 10.0);
    out[permanent::CANT_BE_BLOCKED_THIS_TURN] = flag(permanent.cant_be_blocked_this_turn);
    out[permanent::POWER] = Scalar(card.power as f32 / 10.0);
    out[permanent::TOUGHNESS] = Scalar(card.toughness as f32 / 10.0);
    out[permanent::ANIMATED] = flag(permanent.is_animated);
    out[permanent::HAS_EXILE_LINK] = flag(permanent.has_exile_link);
    // Effective keywords (printed + until-EOT grants) — agents see what the
    // permanent can do right now, not just what's printed on the card.
    out[permanent::FLYING] = flag(card.keywords.has(Keyword::Flying));
    out[permanent::REACH] = flag(card.keywords.has(Keyword::Reach));
    out[permanent::HASTE] = flag(card.keywords.has(Keyword::Haste));
    out[permanent::FLASH] = flag(card.keywords.has(Keyword::Flash));
    out[permanent::VIGILANCE] = flag(card.keywords.has(Keyword::Vigilance));
    out[permanent::TRAMPLE] = flag(card.keywords.has(Keyword::Trample));
    out[permanent::FIRST_STRIKE] = flag(card.keywords.has(Keyword::FirstStrike));
    out[permanent::DOUBLE_STRIKE] = flag(card.keywords.has(Keyword::DoubleStrike));
    out[permanent::DEATHTOUCH] = flag(card.keywords.has(Keyword::Deathtouch));
    out[permanent::LIFELINK] = flag(card.keywords.has(Keyword::Lifelink));
    out[permanent::DEFENDER] = flag(card.keywords.has(Keyword::Defender));
    out[permanent::MENACE] = flag(card.keywords.has(Keyword::Menace));
    out[permanent::HEXPROOF] = flag(card.keywords.has(Keyword::Hexproof));
    out[permanent::EXILE_IF_DIES_THIS_TURN] = flag(permanent.exile_if_dies_this_turn);
    out[permanent::INDESTRUCTIBLE] = flag(card.keywords.has(Keyword::Indestructible));
    out[permanent::ADDED_AVATAR] = flag(permanent.temp_subtypes.iter().any(|s| s == "Avatar"));
    out[permanent::ATTACKING] = flag(permanent.attacking);
    out[permanent::DEFINITION] = Integer(i64::from(permanent.registry_key) + 1);
    // Ability-use limits and granted firebending.
    out[permanent::EXHAUSTED_ABILITIES] = Integer(permanent.exhausted_abilities as i64);
    out[permanent::ONCE_EACH_TURN_USED] = Integer(permanent.once_each_turn_used as i64);
    out[permanent::GRANTED_FIREBENDING] = Scalar(permanent.granted_firebending as f32 / 10.0);
    // permanent::ATTACHED_TO and permanent::BLOCKING are written
    // once every object is indexed; permanent::TIMESTAMP with facts.
    out[permanent::GRANTED_LAND] = flag(permanent.is_granted_land);
    out[permanent::ABILITIES_LOST] = flag(permanent.abilities_lost);
    out[permanent::DEALT_DAMAGE_THIS_TURN] = flag(permanent.dealt_damage_this_turn);
    out[permanent::PRINTED_LOYALTY] = Integer(i64::from(card.printed_loyalty.unwrap_or_default()));
    out[permanent::LOYALTY_ACTIVATED_THIS_TURN] = flag(permanent.loyalty_activated_this_turn);
    out[permanent::ATTACKED_THIS_TURN] = flag(permanent.attacked_this_turn);
    out[permanent::ENTERED_THIS_TURN] = flag(permanent.entered_this_turn);
    out[permanent::MANA_VALUE] = Scalar(f32::from(permanent.mana_value()) / 10.0);
    out[permanent::DOUBLE_FACED_ORIENTATION] =
        Integer(
            permanent
                .back_face_up
                .map_or(0, |back| if back { 2 } else { 1 }),
        );
    out[permanent::IS_LAND] = flag(card.card_types.is_land);
    out[permanent::IS_CREATURE] = flag(card.card_types.is_creature);
    out[permanent::IS_ARTIFACT] = flag(card.card_types.is_artifact);
    out[permanent::IS_ENCHANTMENT] = flag(card.card_types.is_enchantment);
    out[permanent::IS_PLANESWALKER] = flag(card.card_types.is_planeswalker);
    out[permanent::IS_BATTLE] = flag(card.card_types.is_battle);
    out[permanent::IS_LEGENDARY] = flag(card.is_legendary);
    out[permanent::IS_TOKEN] = flag(permanent.is_token);
    out[permanent::IS_ALLY] = flag(card.is_ally);
    out[permanent::IS_LESSON] = flag(card.is_lesson);
    out[permanent::HAS_WARD] =
        flag(card.ward_cost > 0 || !card.ward_program.is_empty() || card.ward_life > 0);
    out[permanent::WARD_COST] = Scalar(card.ward_cost as f32 / 10.0);
    out[permanent::VALID] = Integer(1);
    out[permanent::BLOCKED] = flag(permanent.blocked);
    out[permanent::CONTROL_DIFFERS_FROM_ENTRY] = flag(
        permanent
            .entry_controller_id
            .is_some_and(|id| id != permanent.controller_id),
    );
    out[permanent::FIRST_STRIKE_PARTICIPANT] = flag(permanent.first_strike_participant);
    out[permanent::DEALT_COMBAT_DAMAGE] = flag(permanent.dealt_combat_damage);
    out[permanent::FACE_DOWN] = flag(permanent.face_down);
}

/// Stack rows, top first, each indexed by its stack object id; a spell's card
/// id names the same row.
fn encode_stack_features(object: &StackObjectData, viewer_id: i32, out: &mut [Cell]) {
    out[stack::IS_MINE] = flag(object.controller_id == viewer_id);
    out[match object.kind {
        StackObjectKindData::Spell => stack::SPELL,
        StackObjectKindData::ActivatedAbility => stack::ACTIVATED_ABILITY,
        StackObjectKindData::TriggeredAbility => stack::TRIGGERED_ABILITY,
    }] = Integer(1);
    // A spell's definition is its card's; an ability's is its source's.
    let definition = object
        .spell
        .as_ref()
        .map_or(object.source_card_registry_key, |card| card.registry_key);
    out[stack::DEFINITION] = Integer(i64::from(definition) + 1);
    // stack::SOURCE is written once every object is indexed.
    out[stack::ABILITY] = Integer(object.ability_index.map_or(0, |index| index as i64 + 1));
    out[stack::MODE] = Integer(object.chosen_mode.map_or(0, |mode| mode as i64 + 1));
    let x = match &object.spell {
        Some(card) => card.has_announced_x.then_some(object.x),
        None => (object.x != 0).then_some(object.x),
    };
    if let Some(x) = x {
        out[stack::HAS_X] = Integer(1);
        out[stack::X] = Scalar(x as f32 / 10.0);
    }
    if let Some(value) = object.effective_mana_value() {
        out[stack::EFFECTIVE_MANA_VALUE] = Scalar(f32::from(value) / 10.0);
    }
    out[stack::KICKED] = flag(object.kicked);
    out[stack::FROM_PREPARED] = flag(object.from_prepared);
    out[stack::FLASHBACK] = flag(object.flashback);
    out[stack::MANA_SPENT] = Integer(i64::from(object.mana_spent));
    out[stack::SOURCE_POWER] = Scalar(object.source_power.unwrap_or_default() as f32 / 10.0);
    out[stack::PAID_AMOUNT] = Scalar(object.paid_amount.unwrap_or_default() as f32 / 10.0);
    out[stack::ABILITY_RESOLUTIONS] = Integer(i64::from(object.ability_resolutions));
    if let Some(card) = &object.spell {
        out[stack::CAST_FROM_GRAVEYARD] = flag(card.cast_from_graveyard);
        out[stack::PRINTED_LOYALTY] = Integer(i64::from(card.printed_loyalty.unwrap_or_default()));
        out[stack::IS_COPY] = flag(card.is_copy);
        out[stack::MANA_VALUE] = Scalar(card.mana_cost.mana_value as f32 / 10.0);
        out[stack::POWER] = Scalar(card.power as f32 / 10.0);
        out[stack::TOUGHNESS] = Scalar(card.toughness as f32 / 10.0);
        out[stack::IS_LAND] = flag(card.card_types.is_land);
        out[stack::IS_CREATURE] = flag(card.card_types.is_creature);
        out[stack::IS_ARTIFACT] = flag(card.card_types.is_artifact);
        out[stack::IS_ENCHANTMENT] = flag(card.card_types.is_enchantment);
        out[stack::IS_PLANESWALKER] = flag(card.card_types.is_planeswalker);
        out[stack::IS_BATTLE] = flag(card.card_types.is_battle);
        out[stack::IS_LEGENDARY] = flag(card.is_legendary);
        // Printed keywords and the ones a static grants it on the stack.
        let granted = object.granted_keywords.clone().unwrap_or_default().flags();
        for (column, (printed, granted)) in
            card.keywords.flags().into_iter().zip(granted).enumerate()
        {
            out[stack::FLYING + column] = flag(printed || granted);
        }
    }
    out[stack::VALID] = Integer(1);
}

/// The id of an `EffectProgram` on a player that states pooled mana with a
/// spend effect or non-step expiry (`PooledManaClassData::program`).
pub const POOLED_MANA: &str = "PooledMana";

/// The id of an effect program that states a permanent's ward price when
/// the `ward_cost` column cannot ("Ward—Pay 7 life.").
pub const WARD: &str = "Ward";

/// Effect program labels for overlapping grants and consumed type allowances.
pub const PLAY_GRANT: &str = "CastPermission::Grant";
pub const PLAY_GRANT_SOURCE: &str = "CastPermission::GrantSource";
pub const SPENT_TYPE: &str = "CastPermission::SpentType";

/// One fact row before its object join and timestamp rank are known.
struct Fact {
    object: i32,
    kind: FactKind,
    id: i32,
    detail: i32,
    values: [i64; 2],
    /// Duration code and timestamp of the effect that states this fact.
    effect: Option<(i64, i32)>,
    /// Registry key of the definition the fact cites.
    source_definition: Option<i32>,
}

/// The facts `PlayerData`, `CardData` and `PermanentData` state as open
/// vocabularies, in object order (agent, opponent, agent cards, opponent
/// cards, agent permanents, opponent permanents).
fn facts(
    obs: &Observation,
    cards: [&[impl EncodingCard]; 2],
    battlefield: Battlefield<'_, impl Detail>,
) -> Vec<Fact> {
    let mut out = Vec::new();
    for player in [&obs.agent, &obs.opponent] {
        for &(definition, legendary) in &player.combat_damage_sources {
            out.push(Fact {
                object: player.id,
                kind: FactKind::CombatDamageSource,
                id: 0,
                detail: 0,
                values: [i64::from(legendary), 0],
                effect: None,
                source_definition: definition,
            });
        }
    }
    let mut push = |object: i32, kind: FactKind, id: i32, value: i64| {
        out.push(Fact {
            object,
            kind,
            id,
            detail: 0,
            values: [value, 0],
            effect: None,
            source_definition: None,
        })
    };
    for player in [&obs.agent, &obs.opponent] {
        for (kind, count) in &player.counters {
            push(
                player.id,
                FactKind::Counter,
                name_value_fmt(format_args!("CounterKind::{kind}")),
                i64::from(*count),
            );
        }
    }
    for item in &obs.stack_objects {
        let mut names: Vec<&str> = item
            .spell
            .iter()
            .flat_map(|spell| spell.keywords.open_keywords())
            .chain(
                item.granted_keywords
                    .iter()
                    .flat_map(|keywords| keywords.open_keywords()),
            )
            .collect();
        names.sort_unstable();
        names.dedup();
        for name in names {
            push(item.stack_object_id, FactKind::Keyword, name_value(name), 1);
        }
        if let Some(name) = &item.chosen_creature_type {
            let value = name_value(name);
            push(item.stack_object_id, FactKind::ChosenSubtype, value, 1);
        }
        for color in item.colors.iter().flatten() {
            let value = name_value_fmt(format_args!("Color::{color}"));
            push(item.stack_object_id, FactKind::EffectiveColor, value, 1);
        }
    }
    // Counters and open keywords on a visible card off the battlefield.
    for encoded in cards.into_iter().flatten() {
        let card = encoded.facts();
        if let Some(name) = card.chosen_creature_type {
            push(card.id, FactKind::ChosenSubtype, name_value(name), 1);
        }
        for value in encoded.effective_color_ids() {
            push(card.id, FactKind::EffectiveColor, value, 1);
        }
        for name in card.keywords.open_keywords() {
            push(card.id, FactKind::Keyword, name_value(name), 1);
        }
        for (kind, count) in card.counters {
            push(
                card.id,
                FactKind::Counter,
                name_value_fmt(format_args!("CounterKind::{kind}")),
                i64::from(*count),
            );
        }
    }
    let permanents = || battlefield.into_iter().flatten();
    for permanent in permanents() {
        let object = permanent.id;
        for name in permanent.characteristics.keywords.open_keywords() {
            push(object, FactKind::Keyword, name_value(name), 1);
        }
        if permanent.plus1_counters > 0 {
            push(
                object,
                FactKind::Counter,
                name_value("CounterKind::plus_one_plus_one"),
                i64::from(permanent.plus1_counters),
            );
        }
        for (kind, count) in &permanent.counters {
            push(
                object,
                FactKind::Counter,
                name_value_fmt(format_args!("CounterKind::{kind}")),
                i64::from(*count),
            );
        }
        for kind in &permanent.counters_put_this_turn {
            push(
                object,
                FactKind::CounterPutThisTurn,
                name_value_fmt(format_args!("CounterKind::{kind}")),
                1,
            );
        }
        if let Some(colors) = &permanent.colors {
            if colors.is_empty() {
                push(
                    object,
                    FactKind::EffectiveColor,
                    name_value("Color::Colorless"),
                    1,
                );
            }
            for color in colors {
                push(
                    object,
                    FactKind::EffectiveColor,
                    name_value_fmt(format_args!("Color::{color}")),
                    1,
                );
            }
        }
        if let Some(choice) = permanent.chosen.as_ref() {
            use crate::state::permanent::ValueChoice;
            let fact = match choice {
                ValueChoice::Color(c) => Some((
                    FactKind::ChosenColor,
                    name_value_fmt(format_args!("Color::{c:?}")),
                )),
                ValueChoice::CreatureType(s) | ValueChoice::BasicLandType(s) => {
                    Some((FactKind::ChosenSubtype, name_value(s)))
                }
                ValueChoice::CardType(t) => Some((
                    FactKind::ChosenSubtype,
                    name_value_fmt(format_args!("CardType::{t:?}")),
                )),
                ValueChoice::Opponent(player) => Some((
                    FactKind::ChosenOpponent,
                    name_value(if player.0 as i32 == obs.agent.player_index {
                        "ChosenOpponent::Viewer"
                    } else {
                        "ChosenOpponent::OtherPlayer"
                    }),
                )),
                ValueChoice::Parity(parity) => Some((
                    FactKind::ChosenParity,
                    name_value_fmt(format_args!("Parity::{parity:?}")),
                )),
                ValueChoice::CardName(s) => default_content_pack()
                    .catalog_name(s)
                    .map(|name| (FactKind::ChosenName, name_value(name))),
                // Chosen objects are relation rows (`chosen_permanents`).
                // Numbers and anchor words have no fact in the frozen layout.
                ValueChoice::AnchorWord(_) | ValueChoice::Number(_) | ValueChoice::Objects(_) => {
                    None
                }
            };
            if let Some((kind, id)) = fact {
                push(object, kind, id, 1);
            }
        }
        for subtype in &permanent.temp_subtypes {
            push(object, FactKind::AddedSubtype, name_value(subtype), 1);
        }
        if let Some(name) = &permanent.name {
            push(object, FactKind::SetName, name_value(name), 1);
        }
        for creature_type in permanent.creature_types.iter().flatten() {
            push(
                object,
                FactKind::SetCreatureType,
                name_value(creature_type),
                1,
            );
        }
        if permanent.transforms > 0 {
            push(object, FactKind::Transforms, 0, permanent.transforms as i64);
        }
        for &(index, count) in &permanent.ability_resolutions {
            push(
                object,
                FactKind::AbilityResolution,
                index as i32,
                i64::from(count),
            );
        }
        for index in &permanent.used_abilities {
            push(object, FactKind::UsedAbility, *index as i32, 1);
        }
    }
    let frame_controller = |frame: &super::continuation::ContinuationFrame| {
        if frame.controller == obs.agent.player_index as usize {
            obs.agent.id
        } else {
            obs.opponent.id
        }
    };
    for (index, frame) in obs.continuation.iter().enumerate() {
        let controller = frame_controller(frame);
        if frame.triggering_amount > 0 {
            push(
                controller,
                FactKind::TriggeringAmount,
                (index + 1) as i32,
                i64::from(frame.triggering_amount),
            );
        }
        if frame.source_transforms > 0 {
            push(
                frame.source.object.unwrap_or(controller),
                FactKind::Transforms,
                (index + 1) as i32,
                frame.source_transforms as i64,
            );
        }
    }
    for (index, frame) in obs.continuation.iter().enumerate() {
        let controller = frame_controller(frame);
        for program in [&frame.program, &frame.effect_execution] {
            for (ordinal, &(kind, value)) in program.iter().enumerate() {
                out.push(Fact {
                    object: controller,
                    kind: FactKind::ContinuationProgram,
                    id: (index + 1) as i32,
                    detail: value,
                    values: [kind as i64, ordinal as i64],
                    effect: None,
                    source_definition: None,
                });
            }
        }
        if let Some(attackers) = &frame.attackers {
            out.push(Fact {
                object: controller,
                kind: FactKind::CombatRestriction,
                id: (index + 1) as i32,
                detail: name_value(attackers),
                values: [0; 2],
                effect: None,
                source_definition: None,
            });
        }
    }
    for permanent in permanents() {
        let Some(copy) = &permanent.copy else {
            continue;
        };
        out.push(Fact {
            object: permanent.id,
            kind: FactKind::Copy,
            id: name_value("CopyEffect"),
            detail: 0,
            values: [0; 2],
            effect: Some((2, permanent.timestamp())),
            source_definition: Some(copy.registry_key),
        });
        for exception in &copy.exceptions {
            copy_exception_facts(permanent.id, exception, &mut out);
        }
    }
    for permanent in permanents() {
        for (kind, &timestamp) in &permanent.keyword_counter_timestamps {
            out.push(Fact {
                object: permanent.id,
                kind: FactKind::KeywordCounterTimestamp,
                id: name_value_fmt(format_args!("CounterKind::{kind}")),
                detail: 0,
                values: [0; 2],
                effect: Some((0, timestamp)),
                source_definition: None,
            });
        }
    }
    // A ward price that is not a mana value: one program on its permanent.
    for permanent in permanents() {
        for (ordinal, &(kind, value)) in permanent.characteristics.ward_program.iter().enumerate() {
            out.push(Fact {
                object: permanent.id,
                kind: FactKind::EffectProgram,
                id: name_value(WARD),
                detail: value,
                values: [kind as i64, ordinal as i64],
                effect: None,
                source_definition: None,
            });
        }
    }
    for permanent in permanents() {
        for (ability, qualities) in [
            ("StaticAbility::HexproofFrom", &permanent.hexproof_from),
            ("StaticAbility::Protection", &permanent.protection_from),
            ("StaticAbility::Landwalk", &permanent.landwalk),
        ] {
            for (ordinal, quality) in qualities.iter().enumerate() {
                let leaf = if ability == "StaticAbility::Landwalk" {
                    // CR 702.14: "<Subtype>walk" names a registered subtype; other
                    // landwalk qualities carry only the ability variant.
                    let subtype = quality.strip_suffix("walk").unwrap_or(quality);
                    Some(
                        subtypes()
                            .find(|known| *known == subtype)
                            .map_or(QualityLeaf::Variant(ability.to_owned()), |known| {
                                QualityLeaf::Text(known)
                            }),
                    )
                } else {
                    SourceQuality::from_wire_name(quality).map(SourceQuality::token_leaf)
                };
                let (token_kind, detail) = leaf
                    .as_ref()
                    .map_or((TokenKind::Variant, quality.as_str()), quality_token);
                out.push(Fact {
                    object: permanent.id,
                    kind: FactKind::EffectProgram,
                    id: name_value(ability),
                    detail: name_value(detail),
                    values: [token_kind as i64, ordinal as i64],
                    effect: None,
                    source_definition: None,
                });
            }
        }
    }
    permission_facts(
        obs,
        cards.into_iter().flatten().map(EncodingCard::facts),
        &mut out,
    );
    // Spend effects and combat expiry: one program per pooled class on its player.
    for player in [&obs.agent, &obs.opponent] {
        for class in &player.pooled_mana_classes {
            for (ordinal, &(kind, value)) in class.program.iter().enumerate() {
                out.push(Fact {
                    object: player.id,
                    kind: FactKind::EffectProgram,
                    id: name_value(POOLED_MANA),
                    detail: value,
                    values: [kind as i64, ordinal as i64],
                    effect: None,
                    source_definition: None,
                });
            }
        }
    }
    out
}

fn permission_facts<'a>(
    obs: &Observation,
    cards: impl Iterator<Item = CardFacts<'a>>,
    out: &mut Vec<Fact>,
) {
    // Each occurrence starts at ordinal zero. The owner join identifies the
    // card or granting permanent; player terms are relative to this viewer.
    let mut program = |object, label, tokens: &[(u16, i32)]| {
        for (ordinal, &(kind, value)) in tokens.iter().enumerate() {
            out.push(Fact {
                object,
                kind: FactKind::EffectProgram,
                id: name_value(label),
                detail: value,
                values: [i64::from(kind), ordinal as i64],
                effect: None,
                source_definition: None,
            });
        }
    };
    let pack = crate::cards::content_pack::default_content_pack;
    for card in cards {
        for grant in card.grants {
            let overlapping = card.grants.len() > 1;
            let terms = PlayGrantTerms::of(grant, obs.agent.id);
            if !overlapping && grant.source_permanent_id.is_none() && !terms.has_tail() {
                continue;
            }
            let tokens =
                crate::cards::tokens::rules_tokens(&terms, pack()).expect("public grant terms");
            program(card.id, PLAY_GRANT, &tokens);
            // Adjacent source and card programs describe the same occurrence.
            // A singleton still carries its terms in the existing card columns.
            if let Some(source) = grant.source_permanent_id {
                program(source, PLAY_GRANT_SOURCE, &tokens);
            }
        }
    }
    for player in [&obs.agent, &obs.opponent] {
        for &(source, kind) in &player.spent_graveyard_types {
            let terms = (player.id == obs.agent.id, kind);
            program(
                source as i32,
                SPENT_TYPE,
                &crate::cards::tokens::rules_tokens(&terms, pack())
                    .expect("public graveyard allowance"),
            );
        }
    }
}

/// The rows of one copy exception; effect records themselves are
/// shared-effect rows.
fn copy_exception_facts(object: i32, effect: &ContinuousEffectData, out: &mut Vec<Fact>) {
    let kind = FactKind::CopyException;
    let id = name_value_fmt(format_args!("Modification::{}", effect.modification));
    let duration = super::shared_effects::duration_code(&effect.duration).unwrap_or(2);
    let values = [
        i64::from(effect.power.or(effect.amount).unwrap_or(0)),
        i64::from(effect.toughness.unwrap_or(0)),
    ];
    let details: Vec<i32> = effect
        .keywords
        .iter()
        .chain(&effect.subtypes)
        .map(|name| name_value(name))
        .chain(
            effect
                .color
                .iter()
                .map(|color| name_value_fmt(format_args!("Color::{color}"))),
        )
        .collect();
    for (ordinal, &(token_kind, token_value)) in effect.program.iter().enumerate() {
        out.push(Fact {
            object,
            kind: FactKind::EffectProgram,
            id,
            detail: token_value,
            values: [token_kind as i64, ordinal as i64],
            effect: Some((duration, effect.timestamp)),
            source_definition: effect.source_registry_key,
        });
    }
    for detail in if details.is_empty() { vec![0] } else { details } {
        out.push(Fact {
            object,
            kind,
            id,
            detail,
            values,
            effect: Some((duration, effect.timestamp)),
            source_definition: effect.source_registry_key,
        });
    }
}

/// Sorted distinct timestamps. Their one-based positions express order without exposing raw IDs.
fn observation_timestamps(
    obs: &Observation,
    battlefield: Battlefield<'_, impl Detail>,
) -> Vec<i32> {
    let mut stamps: Vec<i32> = battlefield
        .into_iter()
        .flatten()
        .map(ObservedPermanent::timestamp)
        .collect();
    stamps.extend(
        obs.shared_effects
            .iter()
            .flatten()
            .map(|record| record.effect.timestamp),
    );
    stamps.extend(
        battlefield
            .into_iter()
            .flatten()
            .flat_map(|p| p.keyword_counter_timestamps.values().copied()),
    );
    stamps.sort_unstable();
    stamps.dedup();
    stamps
}

fn encode_facts(
    obs: &Observation,
    cards: [&[impl EncodingCard]; 2],
    permanents: Battlefield<'_, impl Detail>,
    object_to_index: &HashMap<i32, i32>,
    rank: impl Fn(i32) -> Option<i64>,
    capacity: usize,
    out: &mut impl RowWriter,
) -> Result<(), ObservationEncodeError> {
    let facts = facts(obs, cards, permanents);
    check_capacity("facts", facts.len(), capacity)?;
    for (slot, fact) in facts.iter().enumerate() {
        let mut row = [Cell::ZERO; FACT_DIM];
        row[fact::OBJECT] = Integer(
            object_to_index
                .get(&fact.object)
                .map_or(0, |index| i64::from(*index) + 1),
        );
        row[fact::KIND] = Integer(fact.kind as u8 as i64);
        row[fact::ID_HIGH] = Word(fact.id);
        row[fact::DETAIL_HIGH] = Word(fact.detail);
        row[fact::VALUE..fact::VALUE + 2].copy_from_slice(
            &fact
                .values
                .map(|n| Cell::Payload(n, fact.kind.payload_divisor())),
        );
        if let Some((duration, timestamp)) = fact.effect {
            row[fact::DURATION] = Integer(duration);
            row[fact::TIMESTAMP] = Integer(rank(timestamp).ok_or(
                ObservationEncodeError::InvalidShared("missing fact timestamp"),
            )?);
        }
        row[fact::SOURCE_DEFINITION] =
            Integer(fact.source_definition.map_or(0, |key| i64::from(key) + 1));
        row[fact::VALID] = Integer(1);
        out.write(Table::Facts, 0, slot, &row)?;
    }
    Ok(())
}

fn encode_actions(
    obs: &Observation,
    layout: &ObservationLayoutConfig,
    out: &mut impl RowWriter,
    object_to_index: &HashMap<i32, i32>,
) -> Result<(), ObservationEncodeError> {
    let mut focus = smallvec::SmallVec::<[Cell; 8]>::from_elem(Integer(-1), layout.focus_objects);
    for (action_index, action) in obs
        .action_space
        .actions
        .iter()
        .take(layout.limits.actions)
        .enumerate()
    {
        let mut row = [Cell::ZERO; ACTION_DIM];
        let action_type_index = action.action_type as usize;
        if action_type_index < ACTION_TYPE_DIM {
            row[action_type_index] = Integer(1);
        }
        row[action::DECLARED] = flag(action.declared.unwrap_or(false));
        let mut name_row = [Cell::ZERO; NAME_DIM];
        match (action.name_index, action.name_group) {
            // A name is categorical; its position is never a numeric mode feature.
            (Some(index), _) => {
                name_row[name::NAME] = Integer(index as i64 + 1);
                name_row[name::DEFINITION] =
                    Integer(action.name_definition.map_or(0, |id| id as i64 + 1));
            }
            // A group is its public member span.
            (_, Some([first, last])) => {
                name_row[name::GROUP_FIRST] = Integer(first as i64 + 1);
                name_row[name::GROUP_LAST] = Integer(last as i64 + 1);
                name_row[name::ARTIFACT_ONLY] = flag(action.name_group_artifact_only);
            }
            _ => {
                row[action::MODE] = Integer(action.mode_index.map_or(0, |index| index as i64 + 1));
            }
        }
        row[action::ABILITY] = Integer(action.ability_index.map_or(0, |index| index as i64 + 1));
        row[action::CONTINUATION] = Integer(
            action
                .continuation_index
                .map_or(0, |index| index as i64 + 1),
        );
        row[action::VALID] = Integer(1);
        row[action::PAYS_DIRECTLY] = flag(action.pays_directly);
        if let (true, Some(x)) = (action.announces_x, action.mode_index) {
            row[action::HAS_X] = Integer(1);
            row[action::X] = Scalar(x as f32 / 10.0);
        }
        row[action::HAS_ROUTE_COST] = flag(action.route_mana_value.is_some());
        row[action::ROUTE_MANA_VALUE] =
            Scalar(f32::from(action.route_mana_value.unwrap_or_default()) / 10.0);
        row[action::QUOTA_TYPE] = Integer(i64::from(action.quota_type.unwrap_or_default()));
        row[action::SPELL_PROFILE] = Integer(i64::from(action.spell_profile));
        row[action::PLAY_ROUTE] = Integer(i64::from(action.play_route.unwrap_or_default()));
        if let Some(amount) = action.division_amount {
            row[action::DIVISION] = Integer(i64::from(amount));
        }
        out.write(Table::Actions, 0, action_index, &row)?;
        out.write(Table::NameCandidates, 0, action_index, &name_row)?;
        focus.fill(Integer(-1));
        for (target, id) in focus.iter_mut().zip(&action.focus) {
            *target = Integer(i64::from(object_to_index.get(id).copied().unwrap_or(-1)));
        }
        out.write(Table::ActionFocus, 0, action_index, &focus)?;
    }
    Ok(())
}

fn encode_events(
    events: &[EventData],
    max_events: usize,
    out: &mut impl RowWriter,
) -> Result<(), ObservationEncodeError> {
    // Presentation-only domain facts are additive to `recent_events`, but the
    // fixed policy ABI must remain byte-for-byte compatible.
    let learning_events = events
        .iter()
        .filter(|event| event.event_type <= 6)
        .collect::<Vec<_>>();
    let start_index = learning_events.len().saturating_sub(max_events);
    for (i, event) in learning_events.into_iter().skip(start_index).enumerate() {
        let mut row = [Cell::ZERO; EVENT_DIM];
        row[event::KIND] = Integer(event.event_type as i64);
        row[event::SOURCE_KIND] = Integer(event.source_kind as i64);
        row[event::SOURCE_ID] = Integer(event.source_id as i64);
        row[event::TARGET_KIND] = Integer(event.target_kind as i64);
        row[event::TARGET_ID] = Integer(event.target_id as i64);
        row[event::AMOUNT] = Integer(event.amount as i64);
        row[event::CONTROLLER] = Integer(event.controller_id as i64);
        out.write(Table::Events, 0, i, &row)?;
    }
    Ok(())
}

pub(super) fn phase_index(phase: PhaseKind) -> u8 {
    match phase {
        PhaseKind::Beginning => 0,
        PhaseKind::PrecombatMain => 1,
        PhaseKind::Combat => 2,
        PhaseKind::PostcombatMain => 3,
        PhaseKind::Ending => 4,
    }
}

pub(super) fn step_index(step: StepKind) -> u8 {
    match step {
        StepKind::Untap => 0,
        StepKind::Upkeep => 1,
        StepKind::Draw => 2,
        StepKind::Main => 3,
        StepKind::BeginningOfCombat => 4,
        StepKind::DeclareAttackers => 5,
        StepKind::DeclareBlockers => 6,
        StepKind::CombatDamage | StepKind::FirstStrikeCombatDamage => 7,
        StepKind::EndOfCombat => 8,
        StepKind::PostcombatMain => 9,
        StepKind::End => 10,
        StepKind::Cleanup => 11,
    }
}

fn flag(value: bool) -> Cell {
    Integer(i64::from(value))
}

#[cfg(test)]
mod tests {
    use crate::{
        agent::{
            action::{ActionSpaceKind, ActionType},
            observation::{
                ActionOption, ActionSpaceData, CardData, CardTypeData, EventData, KeywordData,
                Observation, PermanentData, PlayerData, TurnData,
            },
        },
        flow::turn::{PhaseKind, StepKind},
        state::{mana::ManaCost, zone::ZoneType},
    };

    use super::{
        action, card, fact, permanent, ObservationEncodeError, ObservationEncoderConfig, ZONE_DIM,
    };
    use crate::agent::observation_rows::InputRows;

    fn encode(
        obs: &Observation,
        config: &ObservationEncoderConfig,
    ) -> Result<InputRows, ObservationEncodeError> {
        InputRows::read(obs, config)
    }

    fn focus_game() -> crate::flow::game::Game {
        use crate::{flow::game::Game, state::player::PlayerConfig};
        let deck =
            std::collections::BTreeMap::from([("Mountain".into(), 20), ("Gray Ogre".into(), 20)]);
        let mut game = Game::new(
            vec![
                PlayerConfig::new("first", deck.clone()),
                PlayerConfig::new("second", deck),
            ],
            31,
            false,
        );
        game.keep_opening_hands();
        game
    }

    fn step_focus_action(
        game: &mut crate::flow::game::Game,
        matches: impl Fn(&crate::agent::action::Action) -> bool,
    ) {
        let space = game.action_space().unwrap();
        let index = space
            .actions
            .iter()
            .position(matches)
            .unwrap_or_else(|| panic!("expected action in {space:?}"));
        game.step(index).unwrap();
    }

    #[test]
    fn pending_ability_focus_after_sacrificing_food() {
        use crate::{
            agent::action::Action,
            flow::decision::Decision,
            state::{
                ability::{Actor, Effect},
                card::ReplacementEffect,
                mana::Mana,
                player::ManaFloats,
            },
        };

        for (modal, mana) in [(false, false), (true, false), (false, true)] {
            let mut game = focus_game();
            let player = game.state.priority.holder;
            let food = game.create_token("token.food", player).unwrap();
            let source = game.permanent_object(food).unwrap();
            let source_id = game.state[source].id.0 as i32;
            let mut replacements = Vec::new();
            if mana {
                let activation = &mut game.state[source].activated_abilities[0];
                activation.mana_cost = ManaCost::default();
                activation.effects = vec![Effect::add_mana(Mana::parse("R")), Effect::gain_life(3)];
                game.mana_floats[player.0] = ManaFloats::All;
            }
            if modal {
                game.state[source].activated_abilities[0].effects = vec![Effect::ChooseOne {
                    options: vec![vec![Effect::gain_life(1)], vec![Effect::gain_life(2)]],
                }];
            } else {
                for (name, additional) in [("Gray Ogre", 1), ("Mountain", 2)] {
                    let permanent = game.scenario_force_battlefield(player, name, true).unwrap();
                    let object = game.permanent_object(permanent).unwrap();
                    game.state[object].replacement_effects =
                        vec![ReplacementEffect::ModifyLifeGain {
                            who: Actor::You,
                            multiplier: 1,
                            additional,
                        }];
                    replacements
                        .push(game.state.permanents[permanent].as_ref().unwrap().id.0 as i32);
                }
            }
            game.state
                .mana_pool_mut(player)
                .add(&Mana::parse("RR"), None);
            game.refresh_priority_actions(player);
            step_focus_action(&mut game, |action| {
                matches!(action,
                Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == food)
            });
            if game.pending_choice.is_some() {
                step_focus_action(&mut game, |action| matches!(action, Action::PayCost { .. }));
            }
            assert!(
                game.state.live(source).is_none(),
                "Food was sacrificed as a cost"
            );
            let ability = game
                .state
                .stack_objects
                .last()
                .map(|entry| entry.id().0 as i32);
            assert_eq!(ability.is_none(), mana);
            if !mana {
                for _ in 0..2 {
                    step_focus_action(&mut game, |action| {
                        matches!(action, Action::PassPriority { .. })
                    });
                }
            }
            let decision = &game.state.suspended_decision.as_ref().unwrap().decision;
            assert!(if modal {
                matches!(decision, Decision::ChooseOption { .. })
            } else {
                matches!(decision, Decision::OrderReplacement { .. })
            });
            let obs = Observation::for_player(&game, player);
            assert_eq!(obs.action_space.focus, ability.as_slice());
            let config = ObservationEncoderConfig::default();
            let coordinates = super::object_coordinates(&obs, config.layout.limits).unwrap();
            if !mana {
                assert!(
                    !coordinates.contains_key(&source_id),
                    "SBA retired Food's graveyard appearance before priority"
                );
            }
            let rows = encode(&obs, &config).unwrap();
            assert_eq!(obs.action_space.actions.len(), 2);
            let mut focused = Vec::new();
            for (index, option) in obs.action_space.actions.iter().enumerate() {
                let [target] = option.focus[..] else {
                    panic!("expected a single focus row, got {option:?}");
                };
                assert_eq!(
                    rows.row("action_focus", index)[0],
                    coordinates[&target] as f32
                );
                focused.push(target);
            }
            if modal {
                let ability = ability.unwrap();
                assert_eq!(focused, [ability, ability]);
            } else {
                focused.sort_unstable();
                assert_eq!(focused, replacements);
            }
            crate::scene::project(&game).unwrap();
            game.step(0).unwrap();
            assert!(game.state.stack_objects.is_empty());
        }
    }

    #[test]
    fn pending_ability_focus_respects_the_chooser_and_has_no_off_stack_fallback() {
        use crate::{
            flow::{decision::EffectFrame, turn::PlayerControl},
            state::{
                ability::{Effect, PlayerControlDuration},
                game_object::PlayerId,
            },
        };
        let (player, owner) = (PlayerId(0), PlayerId(1));
        let mut game = focus_game();
        let source = game.state.zones.zone_objects(ZoneType::Hand, owner)[0];
        let id = game.state[source].id.0 as i32;
        let mut frame = EffectFrame::new(
            player,
            vec![Effect::ChooseOne {
                options: vec![vec![Effect::gain_life(1)], vec![Effect::gain_life(2)]],
            }],
        );
        frame.bind_source(Some(source), Some(source));
        game.run_frame(frame);

        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let hidden = Observation::for_player(&game, player);
        assert!(hidden.action_space.focus.is_empty());
        assert!(hidden
            .action_space
            .actions
            .iter()
            .all(|action| action.focus.is_empty()));
        assert!(!super::object_coordinates(
            &hidden,
            ObservationEncoderConfig::default().layout.limits
        )
        .unwrap()
        .contains_key(&id));

        game.state.turn.player_controls.push(PlayerControl {
            player,
            controller: owner,
            duration: PlayerControlDuration::NextTurn,
            active: true,
        });
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        assert_eq!(game.action_space().unwrap().player, Some(owner));
        let visible = Observation::for_player(&game, owner);
        assert_eq!(visible.action_space.focus, [id]);
        assert_eq!(visible.action_space.actions.len(), 2);
        assert!(visible
            .action_space
            .actions
            .iter()
            .all(|action| action.focus == [id]));
        assert!(Observation::for_player(&game, player)
            .action_space
            .actions
            .is_empty());
    }

    #[test]
    fn pending_ability_focus_does_not_name_an_unplaced_token_entrant() {
        use crate::{
            agent::action::Action,
            flow::{
                decision::{Decision, EffectFrame},
                proposed_event::{EventBinding, ZoneEntry},
            },
            state::{
                ability::ObjectClause,
                card::{EntryCopyScope, ReplacementEffect},
            },
        };
        let mut game = focus_game();
        let player = game.active_player();
        game.scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let token = game.prepare_token("token.food", player, None).unwrap();
        game.state.entry_object_mut(token).replacement_effects =
            vec![ReplacementEffect::EntersAsCopy {
                tapped: false,
                on: EntryCopyScope::This(ObjectClause::creature()),
                exceptions: Vec::new(),
                additional_counters: None,
                copied_counters: false,
                then: Vec::new(),
            }];
        let entry = game.zone_move_proposal(token, ZoneType::Battlefield, ZoneEntry::default());
        let mut frame = EffectFrame::new(player, Vec::new());
        frame.batch = Some(game.event_batch(EventBinding::None, [entry]));
        game.run_frame(frame);
        assert!(matches!(
            game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::EnterAsCopy { object_id, .. } if object_id == token
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let obs = Observation::for_player(&game, player);
        assert!(obs.action_space.focus.is_empty());
        let decline = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::Decline { .. }))
            .unwrap();
        assert!(obs.action_space.actions[decline].focus.is_empty());
        game.step(decline).unwrap();
        assert!(game.state.permanent_of(game.state.now(token)).is_some());
    }

    #[test]
    fn selector_encoding_is_exact_and_rejects_overflow() {
        use super::MAX_ACTION_SELECTOR;
        let mut obs = sample_observation();
        obs.action_space.actions[0].mode_index = Some(0);
        obs.action_space.actions[1].ability_index = Some(MAX_ACTION_SELECTOR);
        let config = ObservationEncoderConfig::default();
        let encoded = encode(&obs, &config).unwrap();
        assert_eq!(encoded.row("actions", 0)[action::MODE], 1.0);
        assert_eq!(encoded.row("actions", 0)[action::ABILITY], 0.0);
        assert_eq!(encoded.row("actions", 1)[action::ABILITY], 16777216.0);
        for mode in [false, true] {
            let mut obs = sample_observation();
            let action = &mut obs.action_space.actions[0];
            if mode {
                action.mode_index = Some(MAX_ACTION_SELECTOR + 1);
            } else {
                action.ability_index = Some(MAX_ACTION_SELECTOR + 1);
            }
            assert!(matches!(
                encode(&obs, &config),
                Err(ObservationEncodeError::Capacity { .. })
            ));
        }
    }

    #[test]
    fn packed_rows_preserve_full_signed_words_and_event_ids() {
        use crate::agent::{observation_layout::configured_arrays, observation_rows::PackedRows};
        let mut obs = sample_observation();
        obs.opponent.spells_cast_last_turn = 2;
        obs.agent_permanents[0].characteristics.ward_program =
            vec![(4, -16_777_217), (4, i32::MIN)];
        obs.recent_events[0].source_id = 16_777_217;
        let config = ObservationEncoderConfig::default();
        let arrays = configured_arrays(&config.layout).unwrap();
        let mut batch = PackedRows::new(&arrays);
        batch.append(&obs, &config).unwrap();
        // Decode by the exported field order, independently of the dense projection.
        let words = |table: &str, name: &str| -> Vec<i32> {
            let mut offset = None;
            let mut width = 0;
            for field in arrays[table].packed_fields(table) {
                if field.name == name {
                    offset = Some(width);
                }
                width += if field.storage.dtype() == "uint8" {
                    1
                } else {
                    4
                };
            }
            let offset = offset.unwrap();
            batch
                .table(table)
                .values
                .chunks_exact(width)
                .map(|row| i32::from_ne_bytes(row[offset..offset + 4].try_into().unwrap()))
                .collect()
        };
        assert_eq!(words("facts", "detail"), [-16_777_217, i32::MIN]);
        assert_eq!(words("events", "source_id")[0], 16_777_217);
        assert_eq!(words("player_turn_state", "spells_cast_last_turn"), [0, 2]);
        assert_eq!(batch.table("facts").offsets, [0, 2]);
        assert_eq!(batch.table("card_turn_state").offsets, [0, 1, 2]);
        assert_eq!(batch.table("card_turn_state").values, [0, 0]);
    }

    #[test]
    fn effect_provenance_and_cited_definitions_fill_separate_fact_columns() {
        let mut obs = sample_observation();
        obs.agent_permanents[0].keyword_counter_timestamps = [("Trample".into(), 7)].into();
        obs.opponent.combat_damage_sources = vec![(Some(4), true)];
        let encoded = encode(&obs, &ObservationEncoderConfig::default()).unwrap();
        let rows = encoded.rows("facts");
        let of_kind = |kind: super::FactKind| {
            rows.iter()
                .find(|row| row[fact::KIND] == f32::from(kind as u8))
                .unwrap()
        };
        let counter = of_kind(super::FactKind::KeywordCounterTimestamp);
        assert!(
            counter[fact::TIMESTAMP] > 0.0,
            "a counter keeps its timestamp rank"
        );
        assert_eq!(counter[fact::SOURCE_DEFINITION], 0.0);
        let hit = of_kind(super::FactKind::CombatDamageSource);
        assert_eq!(hit[fact::TIMESTAMP], 0.0);
        assert_eq!(hit[fact::SOURCE_DEFINITION], 5.0, "registry key + 1");
    }

    #[test]
    fn fact_capacity_rejects_overflow_and_preserves_every_row() {
        let mut obs = sample_observation();
        obs.agent_permanents[0].used_abilities = (0..140).collect();
        let mut config = ObservationEncoderConfig::default();
        let encoded = encode(&obs, &config).unwrap();
        config.layout.limits.facts = 128;
        assert!(matches!(
            encode(&obs, &config),
            Err(ObservationEncodeError::Capacity {
                field: "facts",
                capacity: 128,
                actual: 140,
            })
        ));
        assert_eq!(encoded.count("facts"), 140);
        for (index, row) in encoded.rows("facts").into_iter().enumerate() {
            assert_eq!(row[fact::VALID], 1.0);
            assert_eq!(row[fact::KIND], 5.0);
            assert_eq!(row[fact::ID_HIGH + 1], index as f32);
            assert_eq!(row[fact::TIMESTAMP], 0.0);
            assert_eq!(row[fact::SOURCE_DEFINITION], 0.0);
        }
        config.layout.limits.facts = 140;
        let exact = encode(&obs, &config).unwrap();
        assert_eq!(exact.rows("facts"), encoded.rows("facts"));
    }

    fn sample_observation() -> Observation {
        Observation {
            decklists_closed: false,
            shared_effects: Some(Vec::new()),
            continuation: Vec::new(),
            decision: None,
            game_over: false,
            won: false,
            turn: TurnData {
                creature_died_this_turn: false,
                day_night: None,
                turn_number: 1,
                phase: PhaseKind::Combat,
                step: StepKind::DeclareAttackers,
                active_player_id: 10,
                agent_player_id: 10,
                last_turn_player_id: None,
            },
            action_space: ActionSpaceData {
                action_space_type: ActionSpaceKind::Priority,
                actions: vec![
                    ActionOption {
                        action_type: ActionType::PriorityCastSpell,
                        focus: vec![111, 333],
                        declared: None,
                        description: None,
                        mode_index: None,
                        name_definition: None,
                        name_index: None,
                        name_group: None,
                        name_group_artifact_only: false,
                        ability_index: None,
                        continuation_index: None,
                        pays_directly: false,
                        is_mana_ability: false,
                        announces_x: false,
                        division_amount: None,
                        spell_profile: 0,
                        route_mana_value: None,
                        quota_type: None,
                        play_route: None,
                    },
                    ActionOption {
                        action_type: ActionType::ChooseTarget,
                        focus: vec![444],
                        declared: None,
                        description: None,
                        mode_index: None,
                        name_definition: None,
                        name_index: None,
                        name_group: None,
                        name_group_artifact_only: false,
                        ability_index: None,
                        continuation_index: None,
                        pays_directly: false,
                        is_mana_ability: false,
                        announces_x: false,
                        division_amount: None,
                        spell_profile: 0,
                        route_mana_value: None,
                        quota_type: None,
                        play_route: None,
                    },
                    ActionOption {
                        action_type: ActionType::DeclareBlocker,
                        focus: vec![999],
                        declared: Some(true),
                        description: None,
                        mode_index: None,
                        name_definition: None,
                        name_index: None,
                        name_group: None,
                        name_group_artifact_only: false,
                        ability_index: None,
                        continuation_index: None,
                        pays_directly: false,
                        is_mana_ability: false,
                        announces_x: false,
                        division_amount: None,
                        spell_profile: 0,
                        route_mana_value: None,
                        quota_type: None,
                        play_route: None,
                    },
                ],
                focus: Vec::new(),
            },
            agent: PlayerData {
                player_index: 0,
                id: 10,
                is_agent: true,
                is_active: true,
                life: 20,
                zone_counts: [40, 2, 1, 0, 0, 0, 0],
                graveyard_lessons: 0,
                known_hand: Default::default(),
                known_library: Default::default(),
                main_counts: Default::default(),
                unseen_counts: Default::default(),
                sideboard_counts: Default::default(),
                remaining_sideboard_counts: Default::default(),
                keeps_red_mana: false,
                turn_history: Default::default(),
                noncombat_damage_taken_last_turn: 0,
                spells_cast: 0,
                spells_cast_last_turn: 0,
                extra_turns: 0,
                extra_turns_begun: 0,
                cast_in_earlier_turn: false,
                additional_combats: 0,
                additional_upkeep_steps: 0,
                additional_end_steps: 0,
                combat_mana: 0,
                mana: [0; 6],
                lesson_mana: [0; 6],
                restricted_mana: Vec::new(),
                pooled_mana_classes: Vec::new(),
                hand_only_until: None,
                spent_graveyard_types: vec![],
                combat_damage_sources: vec![],
                counters: Default::default(),
                hexproof: false,
                no_maximum_hand_size: false,
                enduring_story: false,
                speed: 0,
                effects: Vec::new(),
            },
            agent_sideboard: Vec::new(),
            agent_cards: vec![make_card(111, ZoneType::Hand, true, 2, 2, 1)],
            stack_objects: vec![],
            agent_permanents: vec![PermanentData {
                object_id: Some(112),
                owner_id: 10,
                characteristics: make_card(112, ZoneType::Battlefield, true, 3, 3, 2)
                    .characteristics,
                ..make_permanent(333, true)
            }],
            opponent: PlayerData {
                player_index: 1,
                id: 20,
                is_agent: false,
                is_active: false,
                life: 18,
                zone_counts: [39, 3, 1, 0, 0, 0, 0],
                graveyard_lessons: 0,
                known_hand: Default::default(),
                known_library: Default::default(),
                main_counts: Default::default(),
                unseen_counts: Default::default(),
                sideboard_counts: Default::default(),
                remaining_sideboard_counts: Default::default(),
                keeps_red_mana: false,
                turn_history: Default::default(),
                noncombat_damage_taken_last_turn: 0,
                spells_cast: 0,
                spells_cast_last_turn: 0,
                extra_turns: 0,
                extra_turns_begun: 0,
                cast_in_earlier_turn: false,
                additional_combats: 0,
                additional_upkeep_steps: 0,
                additional_end_steps: 0,
                combat_mana: 0,
                mana: [0; 6],
                lesson_mana: [0; 6],
                restricted_mana: Vec::new(),
                pooled_mana_classes: Vec::new(),
                hand_only_until: None,
                spent_graveyard_types: vec![],
                combat_damage_sources: vec![],
                counters: Default::default(),
                hexproof: false,
                no_maximum_hand_size: false,
                enduring_story: false,
                speed: 0,
                effects: Vec::new(),
            },
            opponent_cards: vec![make_card(221, ZoneType::Hand, false, 1, 1, 1)],
            opponent_permanents: vec![PermanentData {
                object_id: Some(445),
                owner_id: 20,
                characteristics: make_card(445, ZoneType::Battlefield, false, 2, 2, 2)
                    .characteristics,
                ..make_permanent(444, false)
            }],
            policy_history: Default::default(),
            decision_memory: Default::default(),
            recent_events: vec![
                EventData {
                    event_type: 3,
                    source_kind: 1,
                    source_id: 112,
                    target_kind: 0,
                    target_id: -1,
                    amount: 0,
                    controller_id: 10,
                    from_zone: -1,
                    to_zone: -1,
                    source_incarnation: -1,
                    target_incarnation: -1,
                },
                EventData {
                    event_type: 2,
                    source_kind: 3,
                    source_id: 20,
                    target_kind: 3,
                    target_id: 20,
                    amount: -3,
                    controller_id: -1,
                    from_zone: -1,
                    to_zone: -1,
                    source_incarnation: -1,
                    target_incarnation: -1,
                },
                EventData {
                    event_type: 11,
                    source_kind: 3,
                    source_id: 10,
                    target_kind: 0,
                    target_id: -1,
                    amount: 2,
                    controller_id: 10,
                    from_zone: -1,
                    to_zone: -1,
                    source_incarnation: -1,
                    target_incarnation: -1,
                },
            ],
        }
    }

    #[test]
    fn attack_and_decline_have_distinct_policy_features() {
        let mut observation = sample_observation();
        observation.action_space.action_space_type = ActionSpaceKind::DeclareAttacker;
        observation.action_space.actions = [true, false]
            .into_iter()
            .map(|declared| ActionOption {
                action_type: ActionType::DeclareAttacker,
                focus: vec![333],
                declared: Some(declared),
                description: None,
                mode_index: None,
                name_definition: None,
                name_index: None,
                name_group: None,
                name_group_artifact_only: false,
                ability_index: None,
                continuation_index: None,
                pays_directly: false,
                is_mana_ability: false,
                announces_x: false,
                division_amount: None,
                spell_profile: 0,
                route_mana_value: None,
                quota_type: None,
                play_route: None,
            })
            .collect();
        let config = ObservationEncoderConfig::default();
        let encoded = encode(&observation, &config).expect("attack decision encodes");
        assert_eq!(encoded.row("actions", 0)[action::DECLARED], 1.0);
        assert_eq!(encoded.row("actions", 1)[action::DECLARED], 0.0);
        assert_eq!(
            encoded.row("action_focus", 0),
            encoded.row("action_focus", 1)
        );
        assert_eq!(encoded.count("actions"), 2);
    }

    fn make_card(
        id: i32,
        zone: ZoneType,
        mine: bool,
        power: i32,
        toughness: i32,
        mana_value: u8,
    ) -> CardData {
        CardData {
            chosen_creature_type: None,
            colors: None,
            characteristics: crate::agent::observation::CharacteristicsData {
                name: format!("Card {id}"),
                printed_loyalty: None,
                text_box: Default::default(),
                power,
                toughness,
                is_legendary: false,
                is_ally: false,
                is_lesson: false,
                ward_cost: 0,
                ward_life: 0,
                ward_program: Vec::new(),
                kicker_cost: 0,
                card_types: CardTypeData {
                    is_castable: true,
                    is_permanent: true,
                    is_non_land_permanent: true,
                    is_non_creature_permanent: false,
                    is_spell: true,
                    is_creature: true,
                    is_land: false,
                    is_planeswalker: false,
                    is_enchantment: false,
                    is_artifact: false,
                    is_kindred: false,
                    is_battle: false,
                },
                keywords: KeywordData::default(),
                mana_cost: ManaCost {
                    mana_value,
                    ..Default::default()
                },
            },
            zone,
            owner_id: if mine { 10 } else { 20 },
            id,
            registry_key: id,
            is_token: false,
            face_down: false,
            cast_permissions: vec![],
            x: None,
            from_battlefield_this_turn: false,
            put_into_graveyard_this_turn: false,
            discarded_this_turn: false,
            drawn_this_turn: false,
            counters: Default::default(),
        }
    }

    fn make_permanent(id: i32, mine: bool) -> PermanentData {
        PermanentData {
            colors: None,
            chosen: None,
            keyword_counter_timestamps: Default::default(),
            id,
            registry_key: 0,
            controller_id: if mine { 10 } else { 20 },
            tapped: false,
            damage: 0,
            is_summoning_sick: false,
            plus1_counters: 0,
            cant_be_blocked_this_turn: false,
            characteristics: crate::agent::observation::CharacteristicsData {
                power: 2,
                toughness: 2,
                ..Default::default()
            },
            is_animated: false,
            has_exile_link: false,
            exile_if_dies_this_turn: false,
            ..Default::default()
        }
    }

    #[test]
    fn a_shared_effect_whose_source_left_the_board_joins_to_no_source() {
        use crate::agent::{
            observation::ContinuousEffectData,
            observation_layout::effect,
            shared_effects::{EffectMembership, EffectObject, SharedEffectData},
        };
        let mut obs = sample_observation();
        let player = EffectObject {
            object_id: Some(obs.agent.id),
            incarnation: None,
        };
        obs.shared_effects = Some(vec![SharedEffectData {
            effect: ContinuousEffectData {
                program: Vec::new(),
                description: None,
                modification: "MultiplyTokens".into(),
                power: None,
                toughness: None,
                amount: None,
                keywords: Vec::new(),
                subtypes: Vec::new(),
                color: None,
                duration: "EndOfTurn".into(),
                source_registry_key: Some(1203),
                source_name: None,
                timestamp: 1,
            },
            controller_id: obs.agent.id,
            source: Some(EffectObject {
                object_id: None,
                incarnation: Some(3),
            }),
            members: vec![EffectMembership {
                target: player,
                order: 0,
            }],
        }]);
        let encoded = encode(&obs, &ObservationEncoderConfig::default()).unwrap();
        let row = encoded.row("effects", 0);
        assert_eq!(row[effect::SOURCE], 0.0);
        assert_eq!(row[effect::VALID], 1.0);
    }

    #[test]
    fn encode_assigns_deterministic_object_indices_and_focus() {
        let obs = sample_observation();
        let mut config = ObservationEncoderConfig::default();
        config.layout.limits.cards_per_player = 3;
        config.layout.limits.permanents_per_player = 2;
        config.layout.limits.actions = 3;
        config.layout.limits.events = 2;

        let encoded = encode(&obs, &config).unwrap();

        // Agent and opponent player vectors are populated with turn one-hot slices.
        assert_eq!(encoded.row("agent_player", 0)[9 + 2], 1.0);
        assert_eq!(encoded.row("agent_player", 0)[14 + 5], 1.0);
        assert_eq!(encoded.row("opponent_player", 0)[9 + 2], 1.0);

        // Validity flags for populated card/permanent slots: the battlefield
        // object is its permanent row only.
        assert_eq!(encoded.row("agent_cards", 0)[card::VALID], 1.0);
        assert_eq!(encoded.row("agent_permanents", 0)[permanent::VALID], 1.0);

        // Expected object indices with padding-aware ordering:
        // players: 0,1; agent cards: [2,3,4]; opponent cards: [5,6,7];
        // agent permanents: [8,9]; opponent permanents: [10,11]
        // Unknown focus IDs map to -1.
        assert_eq!(encoded.row("action_focus", 0), [2.0, 8.0]);
        assert_eq!(encoded.row("action_focus", 1), [10.0, -1.0]);
        assert_eq!(encoded.row("action_focus", 2), [-1.0, -1.0]);

        // Only populated slots have rows.
        assert_eq!(encoded.count("agent_player"), 1);
        assert_eq!(encoded.count("opponent_player"), 1);
        assert_eq!(encoded.count("agent_cards"), 1);
        assert_eq!(encoded.count("opponent_cards"), 1);
        assert_eq!(encoded.count("agent_permanents"), 1);
        assert_eq!(encoded.count("opponent_permanents"), 1);
        assert_eq!(encoded.count("actions"), 3);
        assert_eq!(encoded.count("events"), 2);
        assert_eq!(encoded.row("events", 0)[0], 3.0);
        assert_eq!(encoded.row("events", 1)[0], 2.0);
        // The battlefield card's characteristics are its permanent row's.
        let permanent = encoded.row("agent_permanents", 0);
        assert_eq!(permanent[permanent::MANA_VALUE], 0.2, "mana value / 10");
        assert_eq!(permanent[permanent::IS_CREATURE], 1.0);
    }

    #[test]
    fn action_focus_preserves_the_full_layout_width_and_clears_unused_slots() {
        let mut obs = sample_observation();
        let mut config = ObservationEncoderConfig::default();
        for width in [8, 9] {
            config.layout.focus_objects = width;
            obs.action_space.actions[0].focus = vec![obs.agent.id; width];
            obs.action_space.actions[1].focus = vec![obs.opponent.id];
            let rows = encode(&obs, &config).unwrap();
            assert_eq!(rows.row("action_focus", 0), vec![0.0; width]);
            let mut second = vec![-1.0; width];
            second[0] = 1.0;
            assert_eq!(rows.row("action_focus", 1), second);
        }
    }

    #[test]
    fn a_battlefield_object_and_a_spell_are_one_row_each() {
        use super::{stack, StackObjectData, StackObjectKindData};
        let mut obs = sample_observation();
        let spell = make_card(555, ZoneType::Stack, false, 0, 0, 3);
        obs.stack_objects = vec![
            StackObjectData {
                combat_damage_to_players: Vec::new(),
                source_power: None,
                paid_amount: None,
                mana_spent: 0,
                ability_resolutions: 0,
                description: None,
                stack_object_id: 600,
                kind: StackObjectKindData::Spell,
                controller_id: 20,
                source_card_registry_key: 555,
                source_permanent_id: None,
                chosen_mode: Some(1),
                ability_index: None,
                targets: Vec::new(),
                x: 0,
                granted_keywords: None,
                kicked: true,
                cast_with: None,
                sneak_defender: None,
                from_prepared: true,
                flashback: false,
                chosen_creature_type: None,
                colors: None,
                spell: Some(crate::agent::observation::SpellData::from_legacy_card(
                    spell, 0,
                )),
            },
            StackObjectData {
                combat_damage_to_players: Vec::new(),
                source_power: None,
                paid_amount: None,
                mana_spent: 0,
                ability_resolutions: 0,
                description: None,
                stack_object_id: 601,
                kind: StackObjectKindData::ActivatedAbility,
                controller_id: 10,
                source_card_registry_key: 112,
                source_permanent_id: Some(333),
                chosen_mode: None,
                ability_index: Some(0),
                targets: Vec::new(),
                x: 0,
                granted_keywords: None,
                kicked: false,
                cast_with: None,
                sneak_defender: None,
                from_prepared: false,
                flashback: false,
                chosen_creature_type: None,
                colors: None,
                spell: None,
            },
        ];
        // Focus on the battlefield object's card id, the spell's card id,
        // its stack id and the ability.
        for (action, focus) in
            obs.action_space
                .actions
                .iter_mut()
                .zip([vec![112, 555], vec![600, 601], vec![445]])
        {
            action.focus = focus;
        }
        let config = ObservationEncoderConfig::default();
        let encoded = encode(&obs, &config).unwrap();
        let permanents = 2.0 + 2.0 * config.layout.limits.cards_per_player as f32;
        let stack_start = permanents + 2.0 * config.layout.limits.permanents_per_player as f32;
        assert_eq!(
            &encoded.row("action_focus", 0)[0..2],
            &[permanents, stack_start]
        );
        assert_eq!(
            &encoded.row("action_focus", 1)[0..2],
            &[stack_start, stack_start + 1.0]
        );
        assert_eq!(
            encoded.row("action_focus", 2)[0],
            permanents + config.layout.limits.permanents_per_player as f32
        );
        assert_eq!(encoded.count("stack"), 2);
        let spell_row = encoded.row("stack", 0);
        assert_eq!(spell_row[stack::IS_MINE], 0.0);
        assert_eq!(spell_row[stack::SPELL], 1.0);
        assert_eq!(spell_row[stack::DEFINITION], 556.0);
        assert_eq!(spell_row[stack::MODE], 2.0);
        assert_eq!(spell_row[stack::KICKED], 1.0);
        assert_eq!(spell_row[stack::FROM_PREPARED], 1.0);
        assert_eq!(spell_row[stack::FLASHBACK], 0.0);
        assert_eq!(spell_row[stack::IS_CREATURE], 1.0);
        let ability_row = encoded.row("stack", 1);
        assert_eq!(ability_row[stack::IS_MINE], 1.0);
        assert_eq!(ability_row[stack::ACTIVATED_ABILITY], 1.0);
        assert_eq!(ability_row[stack::DEFINITION], 113.0);
        assert_eq!(ability_row[stack::ABILITY], 1.0);
        assert_eq!(ability_row[stack::SOURCE], permanents + 1.0);
        // No card row holds either object.
        assert_eq!(encoded.count("agent_cards"), 1);
        assert_eq!(encoded.count("opponent_cards"), 1);
    }

    #[test]
    fn learn_outside_focus_is_complete_and_capacity_errors_are_explicit() {
        use crate::agent::observation::SideboardCardData;
        let mut obs = sample_observation();
        obs.agent_sideboard = (0..40)
            .map(|i| SideboardCardData {
                candidate_id: 1000 + i,
                owner_id: obs.agent.id,
                registry_key: 7,
                name: "Accumulate Wisdom".into(),
                text_box: Default::default(),
            })
            .collect();
        obs.action_space.actions = obs
            .agent_sideboard
            .iter()
            .map(|card| ActionOption {
                action_type: ActionType::LearnTakeLesson,
                focus: vec![card.candidate_id],
                declared: None,
                description: None,
                mode_index: None,
                name_definition: None,
                name_index: None,
                name_group: None,
                name_group_artifact_only: false,
                ability_index: None,
                continuation_index: None,
                pays_directly: false,
                is_mana_ability: false,
                announces_x: false,
                division_amount: None,
                spell_profile: 0,
                route_mana_value: None,
                quota_type: None,
                play_route: None,
            })
            .collect();
        let config = ObservationEncoderConfig::default();
        let encoded = encode(&obs, &config).unwrap();
        let last = 39;
        assert_eq!(encoded.row("actions", last)[14], 1.0);
        assert_eq!(
            encoded.row("action_focus", last)[0],
            (2 + obs.agent_cards.len() + last) as f32
        );
        let row = encoded.row("agent_cards", obs.agent_cards.len() + last);
        assert_eq!(row[..ZONE_DIM], [0.0; ZONE_DIM]);
        assert_eq!(row[37], 1.0);
        assert_eq!(row[card::VALID], 1.0);
        let mut few_actions = config;
        few_actions.layout.limits.actions = 32;
        let mut few_cards = config;
        few_cards.layout.limits.cards_per_player = 40;
        let mut no_focus = config;
        no_focus.layout.focus_objects = 0;
        for undersized in [few_actions, few_cards, no_focus] {
            assert!(matches!(
                encode(&obs, &undersized),
                Err(ObservationEncodeError::Capacity { .. })
            ));
        }
    }
}
