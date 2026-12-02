//! Group a fact suffix and project its commit boards into viewer-relative rows.

use super::{Game, Observation, PlayerId, PublicBoard, PublicFact, PublicFactKind, PublicPass};
use crate::agent::{
    observation_encoder::{check_capacity, object_coordinates, ObservationEncodeError},
    observation_limits::ObservationLimits,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(super) enum PublicGroupKind {
    PlayLand = 1,
    Stack,
    DeclareAttackers,
    DeclareBlockers,
    Choice,
    PassRun,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PublicGroup<'a> {
    pub(super) fact: &'a PublicFact,
    pub(super) last_fact: u32,
    pub(super) passes: Vec<PublicPass>,
}

pub(super) fn group_facts<'a>(
    facts: impl IntoIterator<Item = &'a PublicFact>,
) -> Vec<PublicGroup<'a>> {
    let mut groups: Vec<PublicGroup<'_>> = Vec::new();
    for fact in facts {
        let mut passes = Vec::new();
        if fact.kind == PublicFactKind::Passed {
            let pass = PublicPass {
                actor: fact.actor,
                step: fact.step,
            };
            // Board reuse already requires an equal turn number, so the
            // same board cannot fold passes across turns.
            if let Some(prior) = groups
                .last_mut()
                .filter(|prior| prior.fact.board == fact.board)
            {
                prior.passes.push(pass);
                prior.last_fact = fact.id;
                continue;
            }
            passes.push(pass);
        }
        groups.push(PublicGroup {
            fact,
            last_fact: fact.id,
            passes,
        });
    }
    groups
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PublicGroupHeader {
    pub(crate) kind: i32,
    pub(crate) actor: usize,
    pub(crate) passers: u8,
    pub(crate) first_step: i32,
    pub(crate) last_step: i32,
    pub(crate) turn: u32,
    pub(crate) choice: u32,
    pub(crate) amount: u32,
    pub(crate) amount2: i64,
    pub(crate) definition: u32,
}

impl PublicGroup<'_> {
    fn header(&self, viewer: PlayerId, turn: u32, passers: u8) -> PublicGroupHeader {
        use PublicGroupKind as Kind;

        let (kind, choice, amount, amount2, definition) = match self.fact.kind {
            PublicFactKind::Passed => (Kind::PassRun, 0, 0, 0, 0),
            PublicFactKind::LandPlayed => (Kind::PlayLand, 0, 0, 0, 0),
            PublicFactKind::AttackersDeclared => (Kind::DeclareAttackers, 0, 0, 0, 0),
            PublicFactKind::BlockersDeclared => (Kind::DeclareBlockers, 0, 0, 0, 0),
            PublicFactKind::Stack { mana, x } => (Kind::Stack, 0, mana, i64::from(x), 0),
            PublicFactKind::Choice {
                choice,
                amount,
                amount2,
                definition,
            } => (
                Kind::Choice,
                choice as u32,
                amount,
                i64::from(amount2),
                definition
                    .and_then(|key| key.catalog_id())
                    .map_or(0, |id| id.0 + 1),
            ),
        };
        PublicGroupHeader {
            kind: kind as i32,
            actor: self.fact.actor.0 ^ viewer.0,
            passers,
            first_step: self.fact.step as i32,
            last_step: self.passes.last().map_or(self.fact.step, |pass| pass.step) as i32,
            turn,
            choice,
            amount,
            amount2,
            definition,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct PublicGroupSlice {
    pub(crate) since: u32,
    pub(crate) cursor: u32,
    /// IDs for journaled rows. A current row appended at read time has no ID.
    pub(crate) board_ids: Vec<u32>,
    /// The last row is the current public board, even for an empty suffix.
    pub(crate) boards: Vec<Observation>,
    pub(crate) lands_played: Vec<u32>,
    /// Outcome of the current position from the requested viewer's seat.
    pub(crate) game_over: bool,
    pub(crate) won: bool,
    /// Every group before the tail is closed.
    pub(crate) tail_closed: bool,
    pub(crate) group_header: Vec<PublicGroupHeader>,
    /// First fact, last fact (inclusive), slice-local commit board.
    pub(crate) group_positions: Vec<(u32, u32, usize)>,
    pub(crate) role_offsets: Vec<usize>,
    /// One-based commit-board object coordinate, role, ordinal.
    pub(crate) group_roles: Vec<(i32, i32, u32)>,
    pub(crate) pass_offsets: Vec<usize>,
    pub(crate) passes: Vec<(i32, usize)>,
}

#[derive(Debug)]
pub(crate) enum PublicGroupError {
    CaptureDisabled,
    InvalidViewer,
    CursorPastEnd,
    Encode(ObservationEncodeError),
}

impl Game {
    /// Read a public fact suffix and the current board without recording a cut.
    /// Re-read from the first fact of an open group to include its earlier passes.
    pub(crate) fn public_groups(
        &self,
        since: u32,
        viewer: PlayerId,
        limits: ObservationLimits,
    ) -> Result<PublicGroupSlice, PublicGroupError> {
        if viewer.0 > 1 {
            return Err(PublicGroupError::InvalidViewer);
        }
        let log = self
            .public_facts
            .as_deref()
            .ok_or(PublicGroupError::CaptureDisabled)?;
        let cursor = log.cursor();
        if since > cursor {
            return Err(PublicGroupError::CursorPastEnd);
        }
        let current = PublicBoard::capture(self);
        // Pass grouping ignores step changes, but the current row preserves them.
        let current_checkpoint = log
            .boards
            .last()
            .filter(|board| board.as_ref() == &current)
            .map(|_| log.boards.len - 1);
        let groups = group_facts(log.facts_since(since));
        let game_over = self.is_game_over();
        let tail_closed = !groups.is_empty()
            && (game_over
                || log.boards.last().is_some_and(|tail| {
                    current.observation.turn.turn_number != tail.observation.turn.turn_number
                }));
        let first_board = groups
            .first()
            .map(|group| group.fact.board)
            .or(current_checkpoint)
            .unwrap_or(log.boards.len);
        // The final row always comes from the live game. Keep its journal ID
        // on an exact match and copy only the checkpoints that precede it.
        let history_end = current_checkpoint.unwrap_or(log.boards.len);
        let (boards, lands_played) = log
            .boards_since(first_board)
            .take((history_end - first_board) as usize)
            .cloned()
            .chain(std::iter::once(current))
            .map(|board| {
                (
                    board.observation.public_for_viewer(viewer),
                    board.lands_played,
                )
            })
            .unzip();
        let mut slice = PublicGroupSlice {
            since,
            cursor,
            board_ids: (first_board..log.boards.len).collect(),
            boards,
            lands_played,
            game_over,
            tail_closed,
            won: self.winner_index() == Some(viewer.0),
            role_offsets: vec![0],
            pass_offsets: vec![0],
            ..Default::default()
        };
        let mut joins = vec![None; slice.board_ids.len()];
        for group in groups {
            let fact = group.fact;
            let row = (fact.board - first_board) as usize;
            let board = &slice.boards[row];
            let mut passers = 0;
            for pass in &group.passes {
                let seat = pass.actor.0 ^ viewer.0;
                passers |= 1 << seat;
                slice.passes.push((pass.step as i32, seat));
            }
            slice.pass_offsets.push(slice.passes.len());
            slice
                .group_header
                .push(group.header(viewer, board.turn.turn_number, passers));
            slice.group_positions.push((fact.id, group.last_fact, row));
            check_capacity("group_roles", fact.roles.len(), 32)
                .map_err(PublicGroupError::Encode)?;
            if !fact.roles.is_empty() {
                let coordinates = match &mut joins[row] {
                    Some(coordinates) => coordinates,
                    slot @ None => slot.insert(
                        object_coordinates(board, limits).map_err(PublicGroupError::Encode)?,
                    ),
                };
                for role in &fact.roles {
                    if let Some(&index) = coordinates.get(&(role.object.0 as i32)) {
                        slice
                            .group_roles
                            .push((index + 1, role.role as i32, role.ordinal));
                    }
                }
            }
            slice.role_offsets.push(slice.group_roles.len());
        }
        Ok(slice)
    }
}
