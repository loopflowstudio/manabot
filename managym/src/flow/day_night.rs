//! Day and night (CR 726) and the daybound and nightbound permanents that
//! follow it (CR 702.145).
//!
//! A game starts neither day nor night. The designation lives on
//! `TurnState::day_night` and, once set, only alternates. Three paths change
//! it: the untap step's check of the previous turn's casts (CR 502.2),
//! "it becomes day/night" instructions (`Effect::SetDayNight`), and a
//! daybound or nightbound permanent entering while it is neither
//! (CR 702.145). Daybound and nightbound are static abilities, so
//! [`Game::sync_day_night`] runs at every stabilization while it is day or
//! night and turns over every permanent whose face disagrees, all at once.
//! Each change is announced as `GameEvent::DayNightChanged`.

use crate::{
    cards::content_pack::default_content_pack,
    flow::{event::GameEvent, game::Game, zones::TransformCause},
    state::{
        ability::DayNight,
        card::Keyword,
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId},
    },
};

impl Game {
    /// CR 502.2: if it's day and the previous turn's active player cast no
    /// spells during that turn, it becomes night; if it's night and they
    /// cast two or more, it becomes day.
    pub(crate) fn check_day_night_at_untap(&mut self) {
        let spells = self.state.turn.previous_turn_spells;
        match self.state.turn.day_night {
            Some(DayNight::Day) if spells == 0 => self.set_day_night(DayNight::Night),
            Some(DayNight::Night) if spells >= 2 => self.set_day_night(DayNight::Day),
            _ => {}
        }
    }

    /// "It becomes day/night" (CR 726.2). Daybound and nightbound
    /// permanents turn over as it changes (CR 702.145).
    /// The one writer of day and night: it announces the change before
    /// any permanent turns over, `from` absent when it was neither, which
    /// "day becomes night or night becomes day" does not count (CR 726.2).
    pub(crate) fn set_day_night(&mut self, to: DayNight) {
        let from = self.state.turn.day_night;
        if from == Some(to) {
            return;
        }
        self.state.turn.day_night = Some(to);
        self.emit(GameEvent::DayNightChanged { from, to });
        self.sync_day_night();
    }

    /// The static parts of daybound and nightbound: at night every
    /// front-face-up permanent with daybound transforms, by day every
    /// back-face-up permanent with nightbound does (CR 702.145), as one
    /// simultaneous turning over. A permanent that regains the ability
    /// (an ability-loss effect ending, a face-down werewolf turned up)
    /// transforms at the next stabilization (CR 702.145).
    pub(crate) fn sync_day_night(&mut self) {
        let Some(now) = self.state.turn.day_night else {
            return;
        };
        let turning: Vec<PermanentId> = [PlayerId(0), PlayerId(1)]
            .into_iter()
            .flat_map(|player| self.battlefield_permanents(player))
            .filter(|&id| self.disagrees_with(id, now))
            .collect();
        for id in turning {
            self.transform_permanent(id, TransformCause::DayNight);
        }
    }

    /// Whether `id` shows the face day/night `now` turns away from it.
    fn disagrees_with(&self, id: PermanentId, now: DayNight) -> bool {
        let Some(object) = self.permanent_object(id) else {
            return false;
        };
        let Some(faces) = default_content_pack().transforming_faces(&self.state[object]) else {
            return false;
        };
        let keyword = match (now, faces.back_up) {
            (DayNight::Night, false) => Keyword::Daybound,
            (DayNight::Day, true) => Keyword::Nightbound,
            _ => return false,
        };
        self.characteristics(id).keywords.has(keyword)
    }

    /// CR 702.145: a permanent with daybound (nightbound) entering while
    /// it is neither day nor night makes it day (night).
    pub(crate) fn start_day_night_on_entry(&mut self, id: PermanentId) {
        if self.state.turn.day_night.is_some() {
            return;
        }
        let keywords = self.characteristics(id).keywords;
        if keywords.has(Keyword::Daybound) {
            self.set_day_night(DayNight::Day);
        } else if keywords.has(Keyword::Nightbound) {
            self.set_day_night(DayNight::Night);
        }
    }

    /// CR 702.145: at night a permanent with daybound represented by a
    /// double-faced card enters transformed. A token copy is no card, so it
    /// enters front face up and then transforms like any other.
    pub(crate) fn enters_transformed_at_night(&self, object: ObjectId) -> bool {
        self.state.turn.day_night == Some(DayNight::Night)
            && self.state[object].kind() == ObjectKind::Card
            && self.state[object].keywords.has(Keyword::Daybound)
            && default_content_pack()
                .transforming_faces(&self.state[object])
                .is_some()
    }
}
