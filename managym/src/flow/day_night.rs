//! Day and night (CR 732) and the daybound and nightbound permanents that
//! follow it (CR 702.145).
//!
//! A game starts neither day nor night. The designation lives on
//! `TurnState::day_night` and, once set, only alternates. Three paths change
//! it: the untap step's check of the previous turn's casts (CR 732.2),
//! "it becomes day/night" instructions (`Effect::SetDayNight`), and a
//! permanent with daybound or nightbound on the battlefield while it is
//! neither (CR 702.145). Daybound and nightbound are static abilities, so
//! [`Game::sync_day_night`] reconciles the board whenever it may have
//! changed: after each event batch, before each instruction of a
//! resolution and before it suspends on a choice, at every stabilization,
//! and in the untap step after phasing.
//! A daybound card entering at night enters transformed once any copy
//! replacement has applied (CR 616.1c-d), so later entry replacements see
//! the face that enters.
//! Each change is announced as `GameEvent::DayNightChanged`.

use super::statics::BoardFeature;
use crate::{
    flow::{event::GameEvent, game::Game, zones::TransformCause},
    state::{
        ability::{DayNight, HistoryTurn, TurnCount},
        card::Keyword,
    },
};

impl Game {
    /// CR 732.2: if it's day and the previous turn's active player cast no
    /// spells during that turn, it becomes night; if it's night and they
    /// cast two or more, it becomes day. The game's first turn has no
    /// previous turn.
    pub(crate) fn check_day_night_at_untap(&mut self) {
        let Some(previous) = self.state.turn.last_turn_player() else {
            return;
        };
        let spells = self
            .state
            .turn
            .count(previous, HistoryTurn::LastTurn, TurnCount::SpellsCast);
        match self.state.turn.day_night {
            Some(DayNight::Day) if spells == 0 => self.set_day_night(DayNight::Night),
            Some(DayNight::Night) if spells >= 2 => self.set_day_night(DayNight::Day),
            _ => {}
        }
    }

    /// "It becomes day/night" (CR 732.2). Daybound and nightbound
    /// permanents turn over as it changes (CR 702.145).
    pub(crate) fn set_day_night(&mut self, to: DayNight) {
        self.change_day_night(to);
        self.sync_day_night();
    }

    /// The one writer of day and night: it announces the change before
    /// any permanent turns over, `from` absent when it was neither, which
    /// "day becomes night or night becomes day" does not count (CR 732.2).
    fn change_day_night(&mut self, to: DayNight) {
        let from = self.state.turn.day_night;
        if from == Some(to) {
            return;
        }
        self.state.turn.day_night = Some(to);
        self.emit(GameEvent::DayNightChanged { from, to });
    }

    /// Establish the initial designation (daybound takes precedence), then
    /// turn eligible permanents over simultaneously. A new face can change
    /// other permanents' abilities, so repeat until the board settles.
    /// Returns whether the designation or any face changed.
    pub(crate) fn sync_day_night(&mut self) -> bool {
        if !self.may_have_board_feature(BoardFeature::DayNight) {
            return false;
        }
        let mut changed = false;
        if self.state.turn.day_night.is_none() {
            let initial = self.with_layer_board(|board| {
                // Every indexed permanent has at least one bound keyword.
                if board.day_night_bound.is_empty() {
                    None
                } else if board
                    .day_night_bound
                    .iter()
                    .any(|&id| board.view(id).keywords.has(Keyword::Daybound))
                {
                    Some(DayNight::Day)
                } else {
                    Some(DayNight::Night)
                }
            });
            let Some(initial) = initial else { return false };
            self.change_day_night(initial);
            changed = true;
        }
        loop {
            let turning: Vec<_> = self.with_layer_board(|board| {
                board
                    .day_night_bound
                    .iter()
                    .filter_map(|&id| {
                        let faces = self.transformed_faces(board, id, TransformCause::DayNight)?;
                        Some((id, faces))
                    })
                    .collect()
            });
            if turning.is_empty() {
                return changed;
            }
            changed = true;
            self.commit_transforms(&turning);
        }
    }
}
