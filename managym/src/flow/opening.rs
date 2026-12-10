//! London mulligans. All declarations precede redraws in each round.
use crate::{
    agent::{
        action::{Action, ActionSpace, ActionSpaceKind, AgentError},
        continuation::{kind, opening, ContinuationFrame},
    },
    decision_view::OpeningStep,
    flow::game::{Game, GameProcedure},
    state::{
        game_object::{ObjectId, PlayerId},
        zone::ZoneType,
    },
};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub(crate) enum Stage {
    #[default]
    Declare,
    Bottom,
    Enter,
}

/// Meaning of one published opening action in its current stage.
pub(crate) enum OpeningChoice {
    Keep,
    Mulligan,
    Bottom(ObjectId),
    Enter(ObjectId),
    Finish,
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct OpeningHands {
    pub(crate) kept: [bool; 2],
    pub(crate) mulligans: [u8; 2],
    seat: u8,
    pub(crate) stage: Stage,
    bottomed: u8,
}

impl OpeningHands {
    #[cfg(any(test, feature = "python"))]
    pub(super) fn external(seat: PlayerId, count: u8, bottom: bool) -> Self {
        let mut opening = Self {
            seat: seat.0 as u8,
            ..Default::default()
        };
        opening.mulligans[seat.0] = count;
        if bottom {
            opening.stage = Stage::Bottom;
            opening.kept = [true; 2];
        }
        opening
    }

    /// What `seat` must do now; nothing once it has kept or while it waits.
    pub(crate) fn step(&self, seat: usize) -> Option<OpeningStep> {
        if seat != usize::from(self.seat) {
            return None;
        }
        match self.stage {
            Stage::Enter => Some(OpeningStep::Entry),
            _ if self.kept[seat] => None,
            Stage::Bottom => Some(OpeningStep::Bottom {
                remaining: usize::from(self.remaining_to_bottom()),
            }),
            Stage::Declare => Some(OpeningStep::KeepOrMulligan {
                mulligans: usize::from(self.mulligans[seat]),
            }),
        }
    }

    pub(crate) fn instruction(&self) -> (&'static str, &'static str) {
        match self.stage {
            Stage::Declare => ("opening_hand", "Keep your hand or take a mulligan."),
            Stage::Bottom => (
                "opening_bottom",
                "Choose cards for the bottom of your library, deepest first.",
            ),
            Stage::Enter => (
                "opening_entry",
                "Choose a card to begin on the battlefield, or finish.",
            ),
        }
    }
    pub(crate) fn choice(&self, action: &Action) -> Option<OpeningChoice> {
        Some(match (self.stage, action) {
            (Stage::Declare, Action::ChooseMode { mode: 0, .. }) => OpeningChoice::Keep,
            (Stage::Declare, Action::ChooseMode { mode: 1, .. }) => OpeningChoice::Mulligan,
            (Stage::Bottom, Action::SelectCard { object, .. }) => OpeningChoice::Bottom(*object),
            (Stage::Enter, Action::SelectCard { object, .. }) => OpeningChoice::Enter(*object),
            (Stage::Enter, Action::Decline { .. }) => OpeningChoice::Finish,
            _ => return None,
        })
    }

    pub(crate) fn action_description(&self, game: &Game, action: &Action) -> Option<String> {
        Some(match self.choice(action)? {
            OpeningChoice::Keep => "Keep hand".into(),
            OpeningChoice::Mulligan => "Mulligan".into(),
            OpeningChoice::Bottom(object) => {
                format!("Bottom {} (deepest first)", game.state[object].name)
            }
            OpeningChoice::Enter(object) => {
                format!("Begin with {} on the battlefield", game.state[object].name)
            }
            OpeningChoice::Finish => "Finish opening-hand actions".into(),
        })
    }

    pub(crate) fn remaining_to_bottom(&self) -> u8 {
        self.mulligans[usize::from(self.seat)] - self.bottomed
    }

    /// Seat-relative projection is applied by the relation encoder. Neither frame contains a private card.
    pub(crate) fn frames(&self) -> impl Iterator<Item = ContinuationFrame> + '_ {
        (0..2).map(|seat| ContinuationFrame {
            kind: kind::OPENING,
            controller: seat,
            mode: Some(usize::from(self.mulligans[seat])),
            decision: match (self.stage, seat == usize::from(self.seat), self.kept[seat]) {
                (Stage::Enter, true, _) => opening::ENTRY,
                (_, _, true) => opening::KEPT,
                (Stage::Bottom, true, _) => opening::BOTTOM,
                (Stage::Declare, true, _) => opening::KEEP_OR_MULLIGAN,
                _ => opening::WAITING,
            },
            active_clause: (self.stage == Stage::Bottom && seat == usize::from(self.seat))
                .then(|| usize::from(self.remaining_to_bottom())),
            ..Default::default()
        })
    }
}

impl Game {
    #[cfg(test)]
    pub(crate) fn keep_opening_hands(&mut self) {
        while self.state.opening().is_some() {
            let action = self
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        Action::ChooseMode { mode: 0, .. } | Action::Decline { .. }
                    )
                })
                .expect("fixture needs a keep or finish opening offer");
            self.step(action).unwrap();
        }
    }

    fn redraw_opening_hand(&mut self, player: PlayerId) {
        for object in self
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .to_vec()
        {
            if let Some(appearance) = self.latest_appearance(object) {
                let _ = self.move_appearance(appearance, ZoneType::Library);
            }
        }
        self.shuffle_library(player);
        for _ in 0..7 {
            if let Some(appearance) = self
                .state
                .zones
                .top(ZoneType::Library, player)
                .and_then(|object| self.latest_appearance(object))
            {
                let _ = self.move_appearance(appearance, ZoneType::Hand);
            }
        }
    }

    fn opening_entries(&self, player: PlayerId) -> impl Iterator<Item = ObjectId> + '_ {
        self.state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .filter(|&id| {
                self.functioning_object_statics(id).any(|ability| {
                    matches!(
                        ability,
                        crate::state::card::StaticAbility::BeginOnBattlefield
                    )
                })
            })
    }

    pub(crate) fn opening_actions(&self) -> Option<ActionSpace> {
        let opening = self.state.opening()?;
        let player = PlayerId(usize::from(opening.seat));
        let (kind, actions) = match opening.stage {
            Stage::Bottom => (
                ActionSpaceKind::LookAndSelect,
                self.selection_zone_objects(player, ZoneType::Hand)
                    .into_iter()
                    .map(|object| Action::SelectCard { player, object })
                    .collect(),
            ),
            Stage::Enter => {
                let actions = self
                    .opening_entries(player)
                    .map(|object| Action::SelectCard { player, object })
                    .chain([Action::Decline { player }])
                    .collect();
                (ActionSpaceKind::LookAndSelect, actions)
            }
            Stage::Declare => {
                let mut actions = vec![Action::ChooseMode { player, mode: 0 }];
                if !self
                    .state
                    .zones
                    .zone_objects(ZoneType::Hand, player)
                    .is_empty()
                {
                    actions.push(Action::ChooseMode { player, mode: 1 });
                }
                (ActionSpaceKind::Modal, actions)
            }
        };
        Some(ActionSpace {
            kind,
            actions,
            focus: vec![],
            player: Some(player),
        })
    }

    pub(crate) fn choose_opening(&mut self, action: &Action) -> Result<(), AgentError> {
        let mut opening = *self.state.opening().expect("opening decision");
        let seat = usize::from(opening.seat);
        let player = PlayerId(seat);
        let choice = opening
            .choice(action)
            .ok_or_else(|| AgentError("invalid opening-hand choice".into()))?;
        match choice {
            OpeningChoice::Keep | OpeningChoice::Mulligan => {
                opening.kept[seat] = matches!(choice, OpeningChoice::Keep);
                opening.mulligans[seat] += u8::from(!opening.kept[seat]);
                let choice = if opening.kept[seat] {
                    crate::agent::public_facts::PublicChoice::Kept
                } else {
                    crate::agent::public_facts::PublicChoice::Mulliganed
                };
                self.record_public_choice(player, choice, u32::from(opening.mulligans[seat]), 0);
            }
            OpeningChoice::Bottom(object) => {
                let moved = self
                    .latest_appearance(object)
                    .and_then(|appearance| self.move_appearance(appearance, ZoneType::Library))
                    .ok_or_else(|| {
                        AgentError("mulligan card did not move to the library".into())
                    })?;
                self.reposition_library_object(
                    player,
                    moved.arrival,
                    usize::from(opening.bottomed),
                );
                opening.bottomed += 1;
                let bottom: Vec<_> = self
                    .state
                    .zones
                    .zone_objects(ZoneType::Library, player)
                    .iter()
                    .take(usize::from(opening.bottomed))
                    .copied()
                    .collect();
                self.remember_library_objects(player, &bottom);
                if opening.bottomed < opening.mulligans[seat]
                    && self.state.zones.size(ZoneType::Hand, player) > 0
                {
                    self.state.procedure = GameProcedure::OpeningHands(opening);
                    return Ok(());
                }
                opening.bottomed = 0;
                opening.kept[seat] = self
                    .state
                    .zones
                    .zone_objects(ZoneType::Hand, player)
                    .is_empty();
            }
            OpeningChoice::Enter(object) => {
                if let Some(appearance) = self.latest_appearance(object) {
                    let _ = self.move_appearance(appearance, ZoneType::Battlefield);
                }
            }
            OpeningChoice::Finish => opening.seat += 1,
        }
        if opening.kept == [true; 2] {
            if opening.stage != Stage::Enter {
                opening.stage = Stage::Enter;
                opening.seat = 0;
            }
            while opening.seat < 2
                && self
                    .opening_entries(PlayerId(usize::from(opening.seat)))
                    .next()
                    .is_none()
            {
                opening.seat += 1;
            }
            if opening.seat == 2 {
                self.state.procedure = GameProcedure::Playing;
                self.state.turn.turn_number = 1;
            } else {
                self.state.procedure = GameProcedure::OpeningHands(opening);
            }
            return Ok(());
        }
        if seat == 0 && !opening.kept[1] {
            opening.seat = 1;
        } else {
            opening.seat = u8::from(opening.kept[0]);
            opening.stage = if opening.stage == Stage::Declare {
                Stage::Bottom
            } else {
                Stage::Declare
            };
            if opening.stage == Stage::Bottom {
                for index in 0..2 {
                    if opening.kept[index] {
                        continue;
                    }
                    self.redraw_opening_hand(PlayerId(index));
                }
            }
        }
        self.state.procedure = GameProcedure::OpeningHands(opening);
        Ok(())
    }
}
