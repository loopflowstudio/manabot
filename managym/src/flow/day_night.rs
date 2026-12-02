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
//! A daybound card entering at night is proposed with its back face
//! (CR 702.145), so entry replacements see the face that enters.
//! Each change is announced as `GameEvent::DayNightChanged`.

use crate::{
    cards::content_pack::default_content_pack,
    flow::{
        event::GameEvent,
        game::Game,
        proposed_event::{EntryFace, ZoneEntry},
        statics::Asker,
    },
    state::{
        ability::DayNight,
        card::{Keyword, Keywords},
        game_object::{ObjectId, ObjectKind, PermanentId},
    },
};

impl Game {
    /// CR 732.2: if it's day and the previous turn's active player cast no
    /// spells during that turn, it becomes night; if it's night and they
    /// cast two or more, it becomes day. The first turn has no previous
    /// turn: only ending a turn advances the turn number, so it is the
    /// record that one ended.
    pub(crate) fn check_day_night_at_untap(&mut self) {
        if self.state.turn.turn_number <= 1 {
            return;
        }
        let spells = self.state.turn.previous_turn_spells;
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

    /// The static parts of daybound and nightbound (CR 702.145), applied
    /// as soon as the board can need them: after each event batch, before
    /// each instruction of a resolution and before it suspends on a
    /// choice, and at every stabilization. While it is neither, a
    /// permanent with daybound makes it day, else one with nightbound
    /// makes it night. While it is day or night, every front-face-up
    /// permanent with daybound transforms at night and every back-face-up
    /// permanent with nightbound by day, as one simultaneous turning over
    /// decided from one layer view. A permanent that gains the ability
    /// (turned face up, phased in, an ability-loss effect ending) is
    /// reconciled the same way. Repeats until nothing changes: turning
    /// over can show another bound face. Whether anything changed; the
    /// caller matches the transformations as one batch (CR 603.2).
    pub(crate) fn sync_day_night(&mut self) -> bool {
        let mut changed = false;
        loop {
            let now = self.state.turn.day_night;
            let (bound, turning) = self.with_layer_board(|board| {
                let mut bound = Keywords::default();
                let turning: Vec<PermanentId> = board
                    .day_night_bound
                    .iter()
                    .copied()
                    .filter(|&id| {
                        let keywords = board.view(id).keywords;
                        for keyword in [Keyword::Daybound, Keyword::Nightbound] {
                            if keywords.has(keyword) {
                                bound.insert(keyword);
                            }
                        }
                        now.is_some_and(|now| self.day_night_turns(id, keywords, now))
                    })
                    .collect();
                (bound, turning)
            });
            if now.is_none() {
                if bound.has(Keyword::Daybound) {
                    self.change_day_night(DayNight::Day);
                } else if bound.has(Keyword::Nightbound) {
                    self.change_day_night(DayNight::Night);
                } else {
                    return changed;
                }
                changed = true;
                continue;
            }
            if turning.is_empty() {
                return changed;
            }
            changed = true;
            for id in turning {
                self.commit_transform(id);
            }
        }
    }

    /// [`Game::sync_day_night`] at an event boundary inside a resolution or
    /// event batch, matching what it turned over before the next
    /// instruction or choice can change the board (CR 603.2).
    pub(crate) fn settle_day_night(&mut self) {
        if self.sync_day_night() {
            self.process_game_events();
        }
    }

    /// Whether day/night `now` turns `id`, which has `keywords`, over: a
    /// transforming permanent (CR 712.9) showing the face `now` turns away
    /// from, with the ability that turns it.
    pub(crate) fn day_night_turns(
        &self,
        id: PermanentId,
        keywords: Keywords,
        now: DayNight,
    ) -> bool {
        let Some(faces) = self
            .permanent_object(id)
            .and_then(|object| self.turnable_faces(object))
        else {
            return false;
        };
        match (now, faces.back_up) {
            (DayNight::Night, false) => keywords.has(Keyword::Daybound),
            (DayNight::Day, true) => keywords.has(Keyword::Nightbound),
            _ => false,
        }
    }

    /// The face a battlefield `entry` shows: at night a transforming
    /// double-faced card proposed front face up enters transformed when it
    /// would have daybound as it enters (CR 702.145, 712.14), so
    /// replacements see that face. Whether it would is read like any entry
    /// replacement (CR 614.12): its own face, under its prospective
    /// controller, after battlefield statics that remove abilities. A token
    /// copy is no card, so it enters front face up and then transforms like
    /// any other permanent; a face-down entry shows no face to choose.
    pub(crate) fn night_entry_face(&self, object: ObjectId, entry: &ZoneEntry) -> EntryFace {
        let card = self.state.entry_object(object);
        if entry.face != EntryFace::Front
            || self.state.turn.day_night != Some(DayNight::Night)
            || card.kind() != ObjectKind::Card
            || !card.keywords.has(Keyword::Daybound)
            || default_content_pack().transforming_faces(card).is_none()
        {
            return entry.face;
        }
        let controller = self.entry_controller(object, entry);
        let loses = self.layer_board().daybound_losses.iter().any(|coverage| {
            coverage
                .controller
                .is_none_or(|holder| holder == controller)
                && self.entry_matches_predicate(
                    object,
                    entry,
                    &coverage.predicate,
                    Asker::Source(coverage.source),
                )
        });
        if loses {
            entry.face
        } else {
            EntryFace::Transformed
        }
    }
}
