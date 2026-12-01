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

use crate::{
    cards::content_pack::default_content_pack,
    flow::game::Game,
    state::{
        ability::DayNight,
        card::Keyword,
        game_object::{ObjectId, PermanentId, PlayerId},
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
    pub(crate) fn set_day_night(&mut self, to: DayNight) {
        if self.state.turn.day_night == Some(to) {
            return;
        }
        self.state.turn.day_night = Some(to);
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
            self.turn_over_permanent(id);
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

    /// CR 702.145: at night a double-faced card whose front face has
    /// daybound enters transformed.
    pub(crate) fn enters_transformed_at_night(&self, object: ObjectId) -> bool {
        self.state.turn.day_night == Some(DayNight::Night)
            && self.state[object].keywords.has(Keyword::Daybound)
            && default_content_pack()
                .transforming_faces(&self.state[object])
                .is_some()
    }

    /// Whether `id` has daybound or nightbound, which let it transform only
    /// as day and night change (CR 702.145).
    pub(crate) fn transforms_only_with_day_night(&self, id: PermanentId) -> bool {
        let keywords = self.characteristics(id).keywords;
        keywords.has(Keyword::Daybound) || keywords.has(Keyword::Nightbound)
    }
}
