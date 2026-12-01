//! Group a fact suffix and project its commit boards into viewer-relative rows.

use super::{
    EventKind, Game, Observation, PlayerId, PublicBoard, PublicChoice, PublicFact,
    PublicFactBoards, PublicFactKind, PublicPass, PublicRole,
};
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
    pub(super) boards: PublicFactBoards,
    pub(super) fact: &'a PublicFact,
    pub(super) last_fact: u32,
    pub(super) passes: Vec<PublicPass>,
    pub(super) closed: bool,
}

pub(super) fn group_facts<'a>(
    facts: impl IntoIterator<Item = &'a PublicFact>,
) -> Vec<PublicGroup<'a>> {
    let mut groups: Vec<PublicGroup<'_>> = Vec::new();
    for fact in facts {
        let Some(boards) = fact.boards else {
            if matches!(
                fact.kind,
                PublicFactKind::Changed {
                    event: EventKind::TurnStarted,
                    ..
                }
            ) {
                if let Some(prior) = groups.last_mut() {
                    prior.closed = true;
                }
            }
            continue;
        };
        let mut passes = Vec::new();
        if let PublicFactKind::Passed(pass) = fact.kind {
            if let Some(prior) = groups
                .last_mut()
                .filter(|prior| !prior.closed && prior.boards.after == boards.after)
            {
                prior.passes.push(pass);
                prior.last_fact = fact.id;
                continue;
            }
            passes.push(pass);
        }
        if let Some(prior) = groups.last_mut() {
            prior.closed = true;
        }
        groups.push(PublicGroup {
            boards,
            fact,
            last_fact: fact.id,
            passes,
            closed: false,
        });
    }
    groups
}

/// Ephemeral projection, indexed by slice-local board and group rows. Its
/// object references use the same one-based coordinates as observation joins.
/// Header columns: kind, actor, passers, first step, last step, turn, choice,
/// amount, second amount, one-based revealed definition, closed.
type PublicGroupHeader = (i32, usize, u8, i32, i32, u32, u32, i64, u32, u32, bool);

impl PublicGroup<'_> {
    fn header(
        &self,
        viewer: PlayerId,
        turn: u32,
        passers: u8,
        game_over: bool,
    ) -> PublicGroupHeader {
        use PublicGroupKind as Kind;

        let (kind, actor, choice, amount, amount2, definition) = match self.fact.kind {
            PublicFactKind::Passed(pass) => (Kind::PassRun, pass.actor, 0, 0, 0, 0),
            PublicFactKind::LandPlayed { actor } => (Kind::PlayLand, actor, 0, 0, 0, 0),
            PublicFactKind::AttackersDeclared { actor } => {
                (Kind::DeclareAttackers, actor, 0, 0, 0, 0)
            }
            PublicFactKind::BlockersDeclared { actor } => {
                (Kind::DeclareBlockers, actor, 0, 0, 0, 0)
            }
            PublicFactKind::TriggerPlaced { actor, .. } => (Kind::Stack, actor, 0, 0, 0, 0),
            PublicFactKind::SpellCast { actor, x, mana, .. }
            | PublicFactKind::Activated { actor, x, mana, .. } => {
                (Kind::Stack, actor, 0, i64::from(x), mana, 0)
            }
            PublicFactKind::Choice {
                actor,
                choice,
                amount,
                amount2,
            } => (
                Kind::Choice,
                actor,
                choice as u32,
                i64::from(amount),
                amount2,
                0,
            ),
            PublicFactKind::Revealed { actor, definition } => (
                Kind::Choice,
                actor,
                PublicChoice::Revealed as u32,
                0,
                0,
                definition.catalog_id().map_or(0, |id| id.0 + 1),
            ),
            PublicFactKind::Changed { .. } => unreachable!("consequence has no group"),
        };
        let last_step = self.passes.last().map_or(self.fact.step, |pass| pass.step);
        (
            kind as i32,
            actor.0 ^ viewer.0,
            passers,
            self.fact.step as i32,
            last_step as i32,
            turn,
            choice,
            amount,
            amount2,
            definition,
            self.closed || game_over,
        )
    }
}

#[derive(Debug, Default)]
pub(crate) struct PublicGroupSlice<'a> {
    pub(crate) since: u32,
    pub(crate) cursor: u32,
    /// Raw facts retain absolute seats.
    pub(crate) facts: Vec<&'a PublicFact>,
    /// IDs for journaled rows. A current row appended at read time has no ID.
    pub(crate) board_ids: Vec<u32>,
    /// The last row is the current public board, even for an empty suffix.
    pub(crate) boards: Vec<Observation>,
    pub(crate) lands_played: Vec<u32>,
    /// Outcome of the current position from the requested viewer's seat.
    pub(crate) game_over: bool,
    pub(crate) won: bool,
    pub(crate) group_header: Vec<PublicGroupHeader>,
    /// First fact, last fact (inclusive), before board, commit board.
    pub(crate) group_positions: Vec<(u32, u32, usize, usize)>,
    pub(crate) role_offsets: Vec<usize>,
    /// Object coordinate, role, ordinal. CostRemoved joins the before board.
    pub(crate) group_roles: Vec<(i32, i32, u32)>,
    /// One-based catalog key for CostRemoved, zero where no definition is known.
    pub(crate) role_definitions: Vec<u32>,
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
    /// By default, start at the viewer's last decision. Re-read from the first
    /// fact of an open group to include its earlier passes.
    pub(crate) fn public_groups(
        &self,
        since: Option<u32>,
        viewer: PlayerId,
        limits: ObservationLimits,
    ) -> Result<PublicGroupSlice<'_>, PublicGroupError> {
        if viewer.0 > 1 {
            return Err(PublicGroupError::InvalidViewer);
        }
        let log = self
            .public_facts
            .as_deref()
            .ok_or(PublicGroupError::CaptureDisabled)?;
        let since = since.unwrap_or(log.last_decision_cursor[viewer.0]);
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
        let facts: Vec<_> = log.facts_since(since).collect();
        let groups = group_facts(facts.iter().copied());
        // A commitment cuts its before and after boards consecutively. Every
        // later cut belongs to the suffix; a folded pass reuses its group's cut.
        let first_board = groups
            .first()
            .map(|group| group.boards.before)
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
            facts,
            board_ids: (first_board..log.boards.len).collect(),
            boards,
            lands_played,
            game_over: self.is_game_over(),
            won: self.winner_index() == Some(viewer.0),
            role_offsets: vec![0],
            pass_offsets: vec![0],
            ..Default::default()
        };
        let mut joins = vec![None; slice.board_ids.len()];
        for group in groups {
            let fact = group.fact;
            let before = (group.boards.before - first_board) as usize;
            let after = (group.boards.after - first_board) as usize;
            let board = &slice.boards[after];
            let mut passers = 0;
            for pass in &group.passes {
                let seat = pass.actor.0 ^ viewer.0;
                passers |= 1 << seat;
                slice.passes.push((pass.step as i32, seat));
            }
            slice.pass_offsets.push(slice.passes.len());
            slice.group_header.push(group.header(
                viewer,
                board.turn.turn_number,
                passers,
                slice.game_over,
            ));
            slice
                .group_positions
                .push((fact.id, group.last_fact, before, after));
            check_capacity("group_roles", fact.roles.len(), 32)
                .map_err(PublicGroupError::Encode)?;
            for role in &fact.roles {
                let row = if role.role == PublicRole::CostRemoved {
                    before
                } else {
                    after
                };
                let coordinates = match &mut joins[row] {
                    Some(coordinates) => coordinates,
                    slot @ None => slot.insert(
                        object_coordinates(&slice.boards[row], limits)
                            .map_err(PublicGroupError::Encode)?,
                    ),
                };
                let object = coordinates
                    .get(&(role.object.0 as i32))
                    .map_or(0, |index| index + 1);
                slice
                    .group_roles
                    .push((object, role.role as i32, role.ordinal));
                slice
                    .role_definitions
                    .push(role.definition.map_or(0, |definition| definition.0 + 1));
            }
            slice.role_offsets.push(slice.group_roles.len());
        }
        Ok(slice)
    }
}
