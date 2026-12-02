//! Group a fact suffix and project its commit boards into viewer-relative rows.

use super::{Game, Observation, PlayerId, PublicBoard, PublicFact, PublicFactKind};
use crate::agent::{
    observation_encoder::{object_coordinates, ObservationEncodeError},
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
    pub(crate) first_fact: u32,
    pub(crate) last_fact: u32,
    /// Slice-local commit board index.
    pub(crate) board: usize,
}

impl PublicGroupHeader {
    fn new(group: &[PublicFact], viewer: PlayerId, turn: u32, passers: u8, board: usize) -> Self {
        use PublicGroupKind as Kind;

        let first = &group[0];
        let last = group.last().expect("nonempty fact group");
        let (kind, choice, amount, amount2, definition) = match first.kind {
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
            actor: first.actor.0 ^ viewer.0,
            passers,
            first_step: first.step as i32,
            last_step: last.step as i32,
            turn,
            choice,
            amount,
            amount2,
            definition,
            first_fact: first.id,
            last_fact: last.id,
            board,
        }
    }
}

#[derive(Debug, Default)]
pub(crate) struct PublicGroupSlice {
    pub(crate) cursor: u32,
    /// The last row is the current public board, even for an empty suffix.
    pub(crate) boards: Vec<Observation>,
    pub(crate) lands_played: Vec<u32>,
    /// Outcome of the current position from the requested viewer's seat.
    pub(crate) game_over: bool,
    pub(crate) won: bool,
    /// Every group before the tail is closed.
    pub(crate) tail_closed: bool,
    pub(crate) group_header: Vec<PublicGroupHeader>,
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
        let facts = log
            .facts
            .get(since as usize..)
            .ok_or(PublicGroupError::CursorPastEnd)?;
        let game_over = self.is_game_over();
        let mut slice = PublicGroupSlice {
            cursor,
            game_over,
            tail_closed: facts.last().is_some_and(|last| {
                game_over
                    || self.state.turn.turn_number
                        != log.boards[last.board].observation.turn.turn_number
            }),
            won: self.winner_index() == Some(viewer.0),
            role_offsets: vec![0],
            pass_offsets: vec![0],
            ..Default::default()
        };
        for board_facts in facts.chunk_by(|left, right| left.board == right.board) {
            let stored = &log.boards[board_facts[0].board];
            let board = stored.observation.clone().public_for_viewer(viewer);
            let row = slice.boards.len();
            let coordinates = if board_facts.iter().any(|fact| !fact.roles.is_empty()) {
                object_coordinates(&board, limits).map_err(PublicGroupError::Encode)?
            } else {
                Default::default()
            };
            // On one board a pass extends the preceding group. A commitment
            // always starts its own, even when it reuses the same board.
            for group in board_facts.chunk_by(|_, next| next.kind == PublicFactKind::Passed) {
                let first = &group[0];
                let mut passers = 0;
                for pass in group
                    .iter()
                    .filter(|fact| fact.kind == PublicFactKind::Passed)
                {
                    let seat = pass.actor.0 ^ viewer.0;
                    passers |= 1 << seat;
                    slice.passes.push((pass.step as i32, seat));
                }
                slice.pass_offsets.push(slice.passes.len());
                slice.group_header.push(PublicGroupHeader::new(
                    group,
                    viewer,
                    board.turn.turn_number,
                    passers,
                    row,
                ));
                for role in &first.roles {
                    if let Some(&index) = coordinates.get(&(role.object.0 as i32)) {
                        slice
                            .group_roles
                            .push((index + 1, role.role as i32, role.ordinal));
                    }
                }
                slice.role_offsets.push(slice.group_roles.len());
            }
            slice.boards.push(board);
            slice.lands_played.push(stored.lands_played);
        }
        let current = PublicBoard::capture(self);
        slice
            .boards
            .push(current.observation.public_for_viewer(viewer));
        slice.lands_played.push(current.lands_played);
        Ok(slice)
    }
}
