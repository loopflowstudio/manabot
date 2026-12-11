//! Announce printed modes before choosing their targets (CR 700.2).
use super::decision::EffectFrame;
use crate::{
    agent::action::Action,
    flow::event::GameEvent,
    state::{
        ability::{Modes, WhenKicked},
        game_object::PlayerId,
    },
    Game,
};

pub(crate) enum ModeSelection {
    Impossible,
    Complete,
    Choose(Vec<Action>),
}

impl Game {
    /// `player` finished choosing `chosen` modes for a spell or ability, which
    /// faces a dilemma (CR 700.17a). An "instead" kicker pair is not a CR
    /// 700.2 mode choice. Observers are matched now, before costs are paid.
    pub(crate) fn finish_mode_choice(
        &mut self,
        player: PlayerId,
        when_kicked: Option<WhenKicked>,
        chosen: usize,
    ) {
        if chosen != 0 && when_kicked != Some(WhenKicked::Instead) {
            self.emit(GameEvent::FacedDilemma { player });
            self.process_game_events();
        }
    }

    pub(crate) fn mode_selection(
        &self,
        player: PlayerId,
        rule: &Modes,
        chosen: &[usize],
        x: i32,
        legal: impl Fn(usize) -> bool,
    ) -> ModeSelection {
        let (min, max) = match &rule.up_to {
            None => (1, 1),
            Some(limit) => {
                let frame = EffectFrame::at_announcement(player, None, x, false);
                (rule.min, self.effect_value(limit, &frame).max(0) as usize)
            }
        };
        if max < min {
            return ModeSelection::Impossible;
        }
        if chosen.len() >= max {
            return ModeSelection::Complete;
        }
        let first = chosen
            .last()
            .map_or(0, |last| last + usize::from(!rule.allow_repeat));
        let mut actions: Vec<_> = (first..rule.modes.len())
            .filter(|&index| legal(index))
            .map(|mode| Action::ChooseMode { player, mode })
            .collect();
        let needed = min.saturating_sub(chosen.len());
        if needed != 0 && (actions.is_empty() || (!rule.allow_repeat && actions.len() < needed)) {
            return ModeSelection::Impossible;
        }
        if actions.is_empty() {
            return ModeSelection::Complete;
        }
        // A pick must leave enough later legal bullets to reach the minimum.
        if !rule.allow_repeat {
            actions.truncate(actions.len() - needed.saturating_sub(1));
        }
        if needed == 0 {
            actions.push(Action::Decline { player });
        }
        ModeSelection::Choose(actions)
    }
}
