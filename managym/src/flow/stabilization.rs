//! Deterministic post-commit stabilization before priority.
//!
//! CR 117.5 and 704.3 require the engine to finish applicable state-based
//! actions, collect and stack waiting triggers, and then check state-based
//! actions again before a player receives priority. This module is the one
//! authority for that fixed point.

use crate::{
    agent::action::ActionSpace,
    flow::{game::Game, sba::SbaProgress, turn::StepKind},
};

impl Game {
    /// Reach the CR 117.5 / 704.3 fixed point before publishing priority.
    ///
    /// A trigger target choice is itself a required player decision, so it may
    /// suspend stabilization. Completing that choice re-enters this routine
    /// through the ordinary action boundary before priority can be granted.
    pub(crate) fn stabilize_before_priority(&mut self) -> Option<ActionSpace> {
        debug_assert!(self.state.suspended_decision.is_none() && self.state.cast_caller.is_none());
        self.state.priority_mut().sba_done = false;
        // What led here (combat damage, a turn-based action, a resolution)
        // is a whole state before the first state-based check.
        self.presentation_cut();
        let cleanup = self.state.turn.current_step_kind() == StepKind::Cleanup;

        loop {
            self.refresh_control();
            self.prune_lost_control_play_grants();
            self.sync_day_night();
            self.sync_enduring_story();
            self.sync_start_your_engines();
            self.refresh_visible_cards();
            // CR 603.3b: finish this placement round before another SBA or
            // collection pass, including after an ordering/target suspension.
            if self.state.trigger_placement.is_some() {
                if let Some(choice) = self.flush_triggers() {
                    return Some(choice);
                }
                self.presentation_cut();
            }
            self.collect_waiting_triggers();

            // CR 704.3 — after any SBA is performed, check the complete set
            // again before putting waiting triggers on the stack.
            let progress = self.perform_state_based_actions();
            if progress == SbaProgress::Changed {
                self.presentation_cut();
            }
            if cleanup && progress != SbaProgress::Stable {
                self.state.set_cleanup_priority(true);
            }
            if self.is_game_over() {
                return None;
            }
            match progress {
                SbaProgress::Pending => return self.suspended_decision_action_space(),
                SbaProgress::Changed => continue,
                SbaProgress::Stable => {}
            }

            // CR 603.3b (2026-09-25): controller choices within each of two
            // APNAP passes. Placement arrivals wait for the next round.
            if !self.state.pending_triggers.is_empty() {
                if cleanup {
                    self.state.set_cleanup_priority(true);
                }
                if let Some(choice) = self.flush_triggers() {
                    return Some(choice);
                }
                self.presentation_cut();
                continue;
            }
            self.state.release_resolved_forms();
            self.release_lost_acquired_links();
            self.state.priority_mut().sba_done = true;
            self.presentation_settled();
            return None;
        }
    }

    /// CR 607.5: abilities acquired as a linked set stay linked only while
    /// their object keeps that set. Once the set is lost, a regained set is
    /// new, so the cards its first instance exiled are no longer "exiled with"
    /// it. Normal boards hold no acquired links and return at once.
    fn release_lost_acquired_links(&mut self) {
        use crate::state::ability::AbilitySet;
        let lost = |game: &Game, link: &crate::flow::trigger::ExileLink| {
            let AbilitySet::Acquired(key) = link.ability_set else {
                return false;
            };
            let Some(id) = game.state.permanent_of(link.source) else {
                return false;
            };
            let view = game.characteristics(id);
            !view
                .activated_abilities
                .iter()
                .any(|ability| ability.acquired.is_some_and(|grant| grant.key == key))
                && !view
                    .triggered_abilities
                    .iter()
                    .any(|trigger| trigger.acquired == Some(key))
        };
        if self.state.exile_links.iter().any(|link| lost(self, link)) {
            let kept = self
                .state
                .exile_links
                .iter()
                .filter(|link| !lost(self, link))
                .cloned()
                .collect();
            self.state.exile_links = kept;
        }
    }
}
