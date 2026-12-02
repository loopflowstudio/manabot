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
//! changed: at every stabilization, and in the untap step after phasing.
//! A daybound card entering at night is proposed with its back face
//! (CR 702.145), so entry replacements see the face that enters.
//! Each change is announced as `GameEvent::DayNightChanged`.

use crate::{
    cards::content_pack::default_content_pack,
    flow::{event::GameEvent, game::Game, proposed_event::EntryFace},
    state::{
        ability::DayNight,
        card::{Keyword, Keywords},
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId},
    },
};

impl Game {
    /// CR 732.2: if it's day and the previous turn's active player cast no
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

    /// "It becomes day/night" (CR 732.2). Daybound and nightbound
    /// permanents turn over as it changes (CR 702.145).
    /// The one writer of day and night: it announces the change before
    /// any permanent turns over, `from` absent when it was neither, which
    /// "day becomes night or night becomes day" does not count (CR 732.2).
    pub(crate) fn set_day_night(&mut self, to: DayNight) {
        let from = self.state.turn.day_night;
        if from == Some(to) {
            return;
        }
        self.state.turn.day_night = Some(to);
        self.emit(GameEvent::DayNightChanged { from, to });
        self.sync_day_night();
    }

    /// The static parts of daybound and nightbound (CR 702.145). While it
    /// is neither, a permanent with daybound makes it day, else one with
    /// nightbound makes it night. While it is day or night, every
    /// front-face-up permanent with daybound transforms at night and every
    /// back-face-up permanent with nightbound by day, as one simultaneous
    /// turning over. A permanent that gains the ability (turned face up,
    /// phased in, an ability-loss effect ending) is reconciled here too.
    pub(crate) fn sync_day_night(&mut self) {
        let permanents: Vec<PermanentId> = [PlayerId(0), PlayerId(1)]
            .into_iter()
            .flat_map(|player| self.iter_battlefield_permanents(player))
            .collect();
        let now = self.state.turn.day_night;
        let mut bound = Keywords::default();
        let turning: Vec<PermanentId> = self.with_layer_board(|board| {
            permanents
                .into_iter()
                .filter(|&id| {
                    let Some(view) = board.get(id) else {
                        return false;
                    };
                    let day = view.keywords.has(Keyword::Daybound);
                    let night = view.keywords.has(Keyword::Nightbound);
                    if day {
                        bound.insert(Keyword::Daybound);
                    }
                    if night {
                        bound.insert(Keyword::Nightbound);
                    }
                    (day || night)
                        && now.is_some_and(|now| self.day_night_turns(id, view.keywords, now))
                })
                .collect()
        });
        if now.is_none() {
            if bound.has(Keyword::Daybound) {
                self.set_day_night(DayNight::Day);
            } else if bound.has(Keyword::Nightbound) {
                self.set_day_night(DayNight::Night);
            }
            return;
        }
        for id in turning {
            self.commit_transform(id);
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

    /// The face a battlefield entry proposed with `face` shows: at night a
    /// daybound transforming double-faced card proposed front face up enters
    /// transformed (CR 702.145, 712.14), so replacements see that face. A
    /// token copy is no card, so it enters front face up and then transforms
    /// like any other permanent.
    pub(crate) fn night_entry_face(&self, object: ObjectId, face: EntryFace) -> EntryFace {
        let card = self.state.entry_object(object);
        let night = self.state.turn.day_night == Some(DayNight::Night);
        if face == EntryFace::Front
            && night
            && card.kind() == ObjectKind::Card
            && card.keywords.has(Keyword::Daybound)
            && default_content_pack().transforming_faces(card).is_some()
        {
            EntryFace::Transformed
        } else {
            face
        }
    }
}
