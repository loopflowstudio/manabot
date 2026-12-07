//! Destinations of the shared observation encoder. Integer cells retain their
//! source value until the destination chooses its physical representation.
//!
//! `PackedRows` is the transport: CSR batches for policies. `InputRows` reads
//! one observation's rows in their dense column reading, for engine tests and
//! benchmarks that inspect a column.

use super::{
    observation::{
        permanent::{PackedDetail, PermanentData},
        visible_sideboard, visit_decklist, Observation,
    },
    observation_encoder::{
        encode_board_rows, encode_rows, DecklistRows, ObservationEncodeError,
        ObservationEncoderConfig, ProjectedCard, SideboardSlot,
    },
    observation_layout::{ArrayLayout, PackedField, Storage},
};
use crate::{
    flow::{event::GameEvent, game::Game},
    state::game_object::PlayerId,
};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell {
    Integer(i64),
    Scalar(f32),
    /// One signed word occupying two columns in the dense checkpoint layout.
    Word(i32),
    /// Raw fact payload and the divisor for its logical numeric reading.
    Payload(i64, u8),
}

impl Cell {
    pub const ZERO: Self = Self::Integer(0);

    pub fn scalar(self) -> f32 {
        match self {
            Self::Integer(n) => n as f32,
            Self::Scalar(n) => n,
            Self::Payload(n, divisor) => n as f32 / f32::from(divisor),
            Self::Word(_) => unreachable!("words have a dedicated dense projection"),
        }
    }

    pub fn integer(self) -> Result<i32, ObservationEncodeError> {
        match self {
            Self::Integer(n) | Self::Payload(n, _) => i32::try_from(n).map_err(|_| {
                ObservationEncodeError::Unrepresentable(format!("integer {n} exceeds int32"))
            }),
            Self::Word(n) => Ok(n),
            Self::Scalar(_) => unreachable!("scalar in an integer column"),
        }
    }
}

pub trait RowWriter {
    fn write(
        &mut self,
        table: Table,
        seat: usize,
        slot: usize,
        row: &[Cell],
    ) -> Result<(), ObservationEncodeError>;
}

macro_rules! tables {
    ($($table:ident => $field:ident),*) => {
        #[derive(Clone, Copy, Debug, Eq, PartialEq)]
        pub enum Table { $($table,)* }

        impl Table {
            const COUNT: usize = [$(Self::$table),*].len();

            fn from_name(name: &str) -> Option<Self> {
                match name { $(stringify!($field) => Some(Self::$table),)* _ => None }
            }

            pub fn name(self) -> &'static str {
                match self { $(Self::$table => stringify!($field),)* }
            }
        }
    }
}
tables! {
    Relations => relations,
    Effects => effects,
    EffectDetails => effect_details,
    EffectMembers => effect_members,
    NameCandidates => name_candidates,
    Facts => facts,
    SemanticCards => semantic_cards,
    KnownHand => known_hand,
    KnownLibrary => known_library,
    Decklists => decklists,
    PlayerTurnState => player_turn_state,
    CardTurnState => card_turn_state,
    AgentPlayer => agent_player,
    OpponentPlayer => opponent_player,
    AgentCards => agent_cards,
    OpponentCards => opponent_cards,
    AgentPermanents => agent_permanents,
    OpponentPermanents => opponent_permanents,
    Stack => stack,
    Actions => actions,
    Events => events,
    DecisionRecords => decision_records,
    DecisionReferenceDetails => decision_reference_details,
    DecisionReferences => decision_references,
    DecisionMembers => decision_members,
    ActionFocus => action_focus
}

pub(crate) fn write_dense_row(row: &[Cell], target: &mut [f32]) {
    let mut i = 0;
    while i < row.len() {
        match row[i] {
            Cell::Word(n) => {
                target[i] = (n as u32 >> 16) as f32;
                target[i + 1] = (n as u32 & 65535) as f32;
                i += 2;
            }
            cell => {
                target[i] = cell.scalar();
                i += 1;
            }
        }
    }
}

/// One observation's rows by table and seat. Each row is in its dense column
/// reading: a signed word fills its high and low columns, a payload reads as
/// its scaled value. Only live rows are present; there is no padding.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct InputRows {
    tables: BTreeMap<&'static str, [Vec<Vec<f32>>; 2]>,
}

impl InputRows {
    pub fn read(
        obs: &Observation,
        config: &ObservationEncoderConfig,
    ) -> Result<Self, ObservationEncodeError> {
        let mut rows = Self::default();
        encode_rows(obs, config, &mut rows)?;
        Ok(rows)
    }

    /// The rows of `table` for `seat` (0 for tables without a seat axis).
    pub fn seat(&self, table: &str, seat: usize) -> &[Vec<f32>] {
        self.tables.get(table).map_or(&[], |seats| &seats[seat])
    }

    /// Every row of `table`, seat 0 first.
    pub fn rows(&self, table: &str) -> Vec<&[f32]> {
        (0..2)
            .flat_map(|seat| self.seat(table, seat))
            .map(Vec::as_slice)
            .collect()
    }

    /// The `slot`th row of `table` across seats.
    pub fn row(&self, table: &str, slot: usize) -> &[f32] {
        self.rows(table)[slot]
    }

    /// Every cell of `table` in row order.
    pub fn cells(&self, table: &str) -> Vec<f32> {
        self.rows(table).concat()
    }

    pub fn count(&self, table: &str) -> usize {
        self.rows(table).len()
    }
}

impl RowWriter for InputRows {
    fn write(
        &mut self,
        table: Table,
        seat: usize,
        slot: usize,
        row: &[Cell],
    ) -> Result<(), ObservationEncodeError> {
        let rows = &mut self.tables.entry(table.name()).or_default()[seat];
        debug_assert_eq!(slot, rows.len());
        let mut dense = vec![0.0; row.len()];
        write_dense_row(row, &mut dense);
        rows.push(dense);
        Ok(())
    }
}

pub struct PackedTable {
    pub offsets: Vec<i32>,
    pub values: Vec<u8>,
    fields: Vec<PackedField>,
    element: bool,
    field_bytes: usize,
    pub seat_axis: bool,
    counts: [i32; 2],
    committed_bytes: usize,
}

pub struct PackedRows {
    // Layout order is also the order used by named exports and benchmark digests.
    tables: Vec<(String, PackedTable)>,
    slots: [Option<usize>; Table::COUNT],
}

impl RowWriter for PackedRows {
    fn write(
        &mut self,
        table: Table,
        seat: usize,
        slot: usize,
        row: &[Cell],
    ) -> Result<(), ObservationEncodeError> {
        let index = self.slots[table as usize].ok_or_else(|| {
            ObservationEncodeError::Unrepresentable(format!(
                "missing observation table {}",
                table.name()
            ))
        })?;
        let packed = &mut self.tables[index].1;
        debug_assert_eq!(slot, packed.counts[seat] as usize);
        packed.counts[seat] = packed.counts[seat]
            .checked_add(1)
            .ok_or_else(offset_overflow)?;
        let row_bytes = if packed.element {
            row.len() * packed.field_bytes
        } else {
            packed.field_bytes
        };
        packed.values.reserve(row_bytes);
        let mut append = |cell: Cell, storage| -> Result<(), ObservationEncodeError> {
            match storage {
                Storage::Int32 => packed
                    .values
                    .extend_from_slice(&cell.integer()?.to_ne_bytes()),
                Storage::Uint8 => {
                    let n = cell.integer()?;
                    debug_assert!(matches!(n, 0 | 1));
                    packed.values.push(n as u8);
                }
                Storage::Float32 => packed
                    .values
                    .extend_from_slice(&cell.scalar().to_ne_bytes()),
            }
            Ok(())
        };
        if packed.element {
            for cell in row {
                append(*cell, packed.fields[0].storage)?;
            }
        } else {
            for field in &packed.fields {
                append(row[field.index], field.storage)?;
            }
        }
        Ok(())
    }
}

fn offset_overflow() -> ObservationEncodeError {
    ObservationEncodeError::Unrepresentable("observation batch exceeds int32 row offsets".into())
}

/// Viewer-safe projection awaiting a packed writer. Gameplay owns projection
/// errors, while row capacity and rollback belong to the destination.
pub struct ProjectedRows {
    board: Observation,
    cards: [Vec<ProjectedCard>; 2],
    permanents: [Vec<PermanentData<PackedDetail>>; 2],
    sideboard: Vec<SideboardSlot>,
    decklists: [DecklistRows; 2],
}

impl ProjectedRows {
    #[cfg(any(test, feature = "python", feature = "benchmark"))]
    pub(super) fn acting(
        game: &Game,
        events: &[GameEvent],
    ) -> Result<Self, super::action::AgentError> {
        Self::project(game, game.agent_player(), events, true)
    }

    fn project(
        game: &Game,
        viewer: PlayerId,
        events: &[GameEvent],
        expose_actions: bool,
    ) -> Result<Self, super::action::AgentError> {
        let visible = game.visible_objects(viewer);
        let mut board = Observation::project_board(
            &visible,
            events,
            expose_actions,
            |_, _| None,
            |_, _| Vec::new(),
        )?;
        let permanents = Observation::project_permanents(game, viewer, Some(viewer));
        let cards = board.project_cards(&visible, ProjectedCard::project);
        let sideboard = visible_sideboard(game, viewer)
            .map(|id| {
                let card = game.state.cards[id];
                SideboardSlot {
                    candidate_id: card.public_id.0 as i32,
                    registry_key: card.definition.0 as i32,
                    is_mine: card.owner == viewer,
                }
            })
            .collect();
        let decklists = [&board.agent, &board.opponent].map(|player| {
            let mut rows = DecklistRows::new();
            visit_decklist(&visible, player, |column, definition, count| {
                rows.entry(definition).or_default()[column as usize] = count;
            });
            rows
        });
        Ok(Self {
            board,
            cards,
            permanents,
            sideboard,
            decklists,
        })
    }

    pub fn append_to(
        mut self,
        rows: &mut PackedRows,
        config: &ObservationEncoderConfig,
    ) -> Result<(), ObservationEncodeError> {
        rows.append_with(|out| {
            encode_board_rows(
                &self.board,
                self.cards.each_ref().map(Vec::as_slice),
                self.permanents.each_ref().map(Vec::as_slice),
                self.sideboard.iter().copied(),
                config,
                out,
                |seat, _| std::mem::take(&mut self.decklists[seat]),
            )
        })
    }
}

impl PackedRows {
    pub fn new(arrays: &BTreeMap<String, ArrayLayout>) -> Self {
        let mut slots = [None; Table::COUNT];
        let tables = arrays
            .iter()
            .filter(|(key, _)| !key.ends_with("_valid"))
            .enumerate()
            .map(|(index, (key, array))| {
                if let Some(table) = Table::from_name(key) {
                    slots[table as usize] = Some(index);
                }
                let fields = array.packed_fields(key);
                let table = PackedTable {
                    field_bytes: fields.iter().map(|field| field.storage.bytes()).sum(),
                    fields,
                    element: array.element.is_some(),
                    seat_axis: array.packed_seat_axis(key),
                    counts: [0; 2],
                    committed_bytes: 0,
                    offsets: vec![0],
                    values: Vec::new(),
                };
                (key.clone(), table)
            })
            .collect();
        Self { tables, slots }
    }

    pub fn tables(&self) -> &[(String, PackedTable)] {
        &self.tables
    }

    #[cfg(feature = "python")]
    pub fn tables_mut(&mut self) -> impl Iterator<Item = (&str, &mut PackedTable)> {
        self.tables
            .iter_mut()
            .map(|(key, table)| (key.as_str(), table))
    }

    pub fn into_tables(self) -> Vec<(String, PackedTable)> {
        self.tables
    }

    pub fn table(&self, name: &str) -> &PackedTable {
        let index = self
            .tables
            .binary_search_by(|(key, _)| key.as_str().cmp(name))
            .expect("configured observation table");
        &self.tables[index].1
    }

    /// Join contiguous writer ranges in slot order by copying each packed
    /// column as a bulk span. Offsets are relative to the owning range.
    pub fn concatenate(mut first: Self, rest: Vec<Self>) -> Result<Self, ObservationEncodeError> {
        let mut rest: Vec<_> = rest
            .into_iter()
            .map(|rows| rows.tables.into_iter())
            .collect();
        for (_, table) in &mut first.tables {
            let tails: Vec<_> = rest
                .iter_mut()
                .map(|tables| tables.next().unwrap().1)
                .collect();
            table
                .values
                .reserve(tails.iter().map(|tail| tail.values.len()).sum());
            table
                .offsets
                .reserve(tails.iter().map(|tail| tail.offsets.len() - 1).sum());
            for tail in tails {
                let base = *table.offsets.last().unwrap();
                base.checked_add(*tail.offsets.last().unwrap())
                    .ok_or_else(offset_overflow)?;
                table
                    .offsets
                    .extend(tail.offsets.into_iter().skip(1).map(|offset| base + offset));
                table.values.extend(tail.values);
            }
            table.committed_bytes = table.values.len();
        }
        Ok(first)
    }

    /// Pack a fixed viewer directly from the live game. Its decklist counts
    /// accumulate by definition in their final row shape.
    pub fn append_game(
        &mut self,
        game: &crate::flow::game::Game,
        viewer: crate::state::game_object::PlayerId,
        config: &ObservationEncoderConfig,
    ) -> Result<(), super::vector_env::ObservationWriteError> {
        if viewer.0 >= game.state.players.len() {
            return Err(super::action::AgentError(format!(
                "player index {} is out of bounds",
                viewer.0
            ))
            .into());
        }
        ProjectedRows::project(
            game,
            viewer,
            &[],
            Observation::viewer_has_actions(game, viewer),
        )?
        .append_to(self, config)?;
        Ok(())
    }

    /// Append a complete game in seat order, including offsets for empty seats.
    /// Roll back partial records before an isolated writer continues on a sibling.
    pub fn append(
        &mut self,
        obs: &Observation,
        config: &ObservationEncoderConfig,
    ) -> Result<(), ObservationEncodeError> {
        self.append_with(|out| encode_rows(obs, config, out))
    }

    fn append_with(
        &mut self,
        encode: impl FnOnce(&mut Self) -> Result<(), ObservationEncodeError>,
    ) -> Result<(), ObservationEncodeError> {
        let result = encode(self).and_then(|()| {
            for (_, table) in &self.tables {
                table
                    .counts
                    .iter()
                    .try_fold(*table.offsets.last().unwrap(), |n, count| {
                        n.checked_add(*count).ok_or_else(offset_overflow)
                    })?;
            }
            Ok(())
        });
        for (_, table) in &mut self.tables {
            if result.is_ok() {
                for count in &table.counts[..if table.seat_axis { 2 } else { 1 }] {
                    table.offsets.push(table.offsets.last().unwrap() + count);
                }
                table.committed_bytes = table.values.len();
            } else {
                table.values.truncate(table.committed_bytes);
            }
            table.counts = [0; 2];
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agent::observation_layout::configured_arrays,
        state::{
            effect::{Affected, EffectDuration, Modification},
            player::PlayerConfig,
        },
    };

    #[test]
    fn concatenated_tables_keep_named_rows_and_empty_seat_spans() {
        let mut layout = ObservationEncoderConfig::default().layout;
        layout.focus_objects = 3;
        for capacity in [0, 1] {
            layout.limits.decision_records = capacity;
            layout.limits.decision_members = capacity;
            layout.limits.decision_references = capacity;
            layout.limits.decision_reference_details = capacity;
            let arrays = configured_arrays(&layout).unwrap();
            let range = |seat: usize, id: i64| {
                let mut rows = PackedRows::new(&arrays);
                rows.append_with(|out| {
                    out.write(Table::SemanticCards, seat, 0, &[Cell::Integer(id)])?;
                    out.write(Table::ActionFocus, 0, 0, &[id, -1, -1].map(Cell::Integer))
                })
                .unwrap();
                rows
            };
            let rows = PackedRows::concatenate(range(1, 37), vec![range(0, 11)]).unwrap();
            assert!(rows
                .tables()
                .iter()
                .map(|(key, _)| key)
                .eq(arrays.keys().filter(|key| !key.ends_with("_valid"))));
            let cards = rows.table("semantic_cards");
            assert_eq!(cards.offsets, [0, 0, 1, 2, 2]);
            assert_eq!(cards.values, [37_i32, 11].map(i32::to_ne_bytes).concat());
            let focus = rows.table("action_focus");
            assert_eq!(focus.offsets, [0, 1, 2]);
            assert_eq!(
                focus.values,
                [37_i32, -1, -1, 11, -1, -1].map(i32::to_ne_bytes).concat()
            );
            if capacity > 0 {
                assert_eq!(rows.table("decision_members").offsets, [0, 0, 0]);
            }
        }
    }

    #[test]
    fn packed_mulligan_preserves_private_focus_and_shared_player_effects() {
        let hand = [
            "Island",
            "Mountain",
            "Forest",
            "Plains",
            "Swamp",
            "Gray Ogre",
            "Lightning Bolt",
        ];
        let mut game = Game::new(
            vec![
                PlayerConfig::new("first", hand.map(|name| (name.into(), 1)).into()),
                PlayerConfig::new("second", [("Forest".into(), 20)].into()),
            ],
            7,
            false,
        );
        game.step(1).unwrap(); // First seat takes a mulligan.
        game.step(0).unwrap(); // Second seat keeps. First chooses a card to bottom.
        let chooser = PlayerId(0);
        game.apply_continuous(
            None,
            chooser,
            [Affected::Player(chooser)],
            Modification::Hexproof,
            EffectDuration::EndOfTurn,
        );

        let public = Observation::public(&game);
        assert_eq!(public.agent.effects.len(), 1);
        assert!(public.opponent.effects.is_empty());
        let projected = ProjectedRows::acting(&game, &[]).unwrap();
        assert!(projected
            .board
            .action_space
            .actions
            .iter()
            .all(|a| a.description.is_none()));
        assert!(
            projected.board.agent.effects.is_empty() && projected.board.opponent.effects.is_empty()
        );
        let config = ObservationEncoderConfig::default();
        let arrays = configured_arrays(&config.layout).unwrap();
        let mut expected = PackedRows::new(&arrays);
        let mut actual = PackedRows::new(&arrays);
        for viewer in [chooser, PlayerId(1)] {
            let scalar = Observation::for_player(&game, viewer);
            if viewer == chooser {
                assert_eq!(scalar.action_space.actions.len(), hand.len());
                for option in &scalar.action_space.actions {
                    let [focus] = option.focus[..] else {
                        panic!("expected one card")
                    };
                    let card = scalar.agent_cards.iter().find(|c| c.id == focus).unwrap();
                    assert_eq!(
                        option.description,
                        Some(format!("Bottom {} (deepest first)", card.name))
                    );
                }
                assert_eq!(scalar.agent.effects, public.agent.effects);
            } else {
                assert!(scalar.action_space.actions.is_empty());
                assert_eq!(scalar.opponent.effects, public.agent.effects);
            }
            assert_eq!(scalar.shared_effects.as_ref().unwrap().len(), 1);
            expected.append(&scalar, &config).unwrap();
            actual.append_game(&game, viewer, &config).unwrap();
            for (name, table) in expected.tables() {
                assert_eq!(
                    actual.table(name).offsets,
                    table.offsets,
                    "{name} {viewer:?}"
                );
                assert_eq!(actual.table(name).values, table.values, "{name} {viewer:?}");
            }
        }
    }
}
