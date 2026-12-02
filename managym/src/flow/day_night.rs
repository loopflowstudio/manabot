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
        zones::TransformCause,
    },
    state::{
        ability::DayNight,
        card::{Keyword, Keywords, StaticAbility},
        effect::Modification,
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId},
        zone::ZoneType,
    },
};

impl Game {
    /// CR 732.2: if it's day and the previous turn's active player cast no
    /// spells during that turn, it becomes night; if it's night and they
    /// cast two or more, it becomes day. The first turn has no previous
    /// turn: only ending a turn advances the turn number, so it is the
    /// record that one ended. The check consumes the recorded count, so
    /// it is zero for the rest of the turn.
    pub(crate) fn check_day_night_at_untap(&mut self) {
        let spells = std::mem::take(&mut self.state.turn.previous_turn_spells);
        if self.state.turn.turn_number <= 1 {
            return;
        }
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
                        self.transforms_for(id, keywords, TransformCause::DayNight)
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

    /// The face a battlefield `entry` shows: at night a transforming
    /// double-faced card proposed front face up enters transformed when it
    /// would have daybound as it enters (CR 702.145b, 712.11a), so
    /// replacements see that face. Whether it would is read like any entry
    /// replacement (CR 614.12): the front face placed under its prospective
    /// controller, with the layered characteristics the battlefield's
    /// statics give it, granted daybound and lost abilities alike. A token
    /// copy is no card, so it enters front face up and then transforms like
    /// any other permanent; a face-down entry shows no face to choose.
    pub(crate) fn night_entry_face(&self, object: ObjectId, entry: &ZoneEntry) -> EntryFace {
        let card = self.state.entry_object(object);
        if entry.face != EntryFace::Front
            || self.state.turn.day_night != Some(DayNight::Night)
            || card.kind() != ObjectKind::Card
            || default_content_pack().transforming_faces(card).is_none()
        {
            return entry.face;
        }
        let daybound = if card.form.is_none()
            && entry.counters.is_empty()
            && self.state.effects.is_empty()
            && card.statics.iter().all(preserves_daybound)
            && [PlayerId(0), PlayerId(1)].into_iter().all(|seat| {
                self.state.zones.size(ZoneType::Command, seat) == 0
                    && self
                        .state
                        .zones
                        .battlefield_objects(seat)
                        .iter()
                        .all(|&id| self.state[id].statics.iter().all(preserves_daybound))
            }) {
            let printed = card.keywords.has(Keyword::Daybound);
            debug_assert_eq!(
                printed,
                self.entry_keywords(object, entry).has(Keyword::Daybound)
            );
            printed
        } else {
            self.entry_keywords(object, entry).has(Keyword::Daybound)
        };
        if daybound {
            EntryFace::Transformed
        } else {
            entry.face
        }
    }

    /// The keywords `object` would have on the battlefield as `entry`
    /// describes it (CR 614.12): it is placed on a probe copy of the game,
    /// with the newest timestamp and no entry events, and the probe's layer
    /// view answers. Only transforming cards entering at night ask.
    fn entry_keywords(&self, object: ObjectId, entry: &ZoneEntry) -> Keywords {
        let controller = self.entry_controller(object, entry);
        let mut probe = self.clone();
        probe
            .state
            .place_object(object, controller, ZoneType::Battlefield);
        let entry = ZoneEntry {
            attack_target: None,
            ..entry.clone()
        };
        let id = probe.install_permanent(object, controller, entry, 0, false);
        probe.characteristics(id).keywords
    }
}

/// Check the printed statics, even ones currently suppressed or conditional:
/// adding the entrant can change which of them apply on the prospective board.
fn preserves_daybound(ability: &StaticAbility) -> bool {
    match ability {
        StaticAbility::KeywordGrant(grant) => !grant.keywords.has(Keyword::Daybound),
        StaticAbility::Continuous(effect) => effect.modifications.iter().all(|part| match part {
            Modification::AddKeywords(keys) | Modification::LoseKeywords(keys) => {
                !keys.has(Keyword::Daybound)
            }
            Modification::ModifyPt { .. } | Modification::SetBasePt { .. } => true,
            _ => false,
        }),
        _ => false,
    }
}
