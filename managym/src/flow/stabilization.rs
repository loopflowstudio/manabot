//! Deterministic post-commit stabilization before priority.
//!
//! CR 117.5 and 704.3 require the engine to finish applicable state-based
//! actions, collect and stack waiting triggers, and then check state-based
//! actions again before a player receives priority. This module is the one
//! authority for that fixed point.

use crate::{
    agent::action::ActionSpace,
    flow::{
        game::{Game, GameOutcome, GameProcedure},
        sba::SbaProgress,
        turn::StepKind,
    },
    state::permanent::CounterKind,
};

/// Placement rounds in one stabilization that put nothing on the stack.
/// The first such round is ordinary (a trigger without a legal target is
/// removed, CR 603.3d); from the second, each round's whole state is
/// recorded, and returning to one means the same mandatory placement
/// repeats forever.
#[derive(Default)]
struct IdlePlacements {
    rounds: u32,
    seen: Vec<(u64, [i32; 4])>,
}

impl IdlePlacements {
    fn repeats(&mut self, game: &Game) -> bool {
        self.rounds += 1;
        if self.rounds < 2 {
            return false;
        }
        let state = (
            game.state.loop_fingerprint(),
            [0, 1, 2, 3].map(|slot| {
                let player = &game.state.players[slot % 2];
                if slot < 2 {
                    player.life
                } else {
                    player.counters.get(CounterKind::Poison)
                }
            }),
        );
        if self.seen.contains(&state) {
            return true;
        }
        self.seen.push(state);
        false
    }
}

impl Game {
    /// Reach the CR 117.5 / 704.3 fixed point before publishing priority.
    ///
    /// A trigger target choice is itself a required player decision, so it may
    /// suspend stabilization. Completing that choice re-enters this routine
    /// through the ordinary action boundary before priority can be granted.
    pub(crate) fn stabilize_before_priority(&mut self) -> Option<ActionSpace> {
        self.state.priority_mut().sba_done = false;
        // What led here (combat damage, a turn-based action, a resolution)
        // is a whole state before the first state-based check.
        self.presentation_cut();
        let cleanup = self.state.turn.current_step_kind() == StepKind::Cleanup;
        let mut idle = IdlePlacements::default();

        loop {
            self.refresh_control();
            self.refresh_visible_library_tops();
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
                let stacked = self.state.stack_objects.len();
                if let Some(choice) = self.flush_triggers() {
                    return Some(choice);
                }
                self.presentation_cut();
                if self.state.stack_objects.len() == stacked && idle.repeats(self) {
                    // CR 104.4b: a state trigger removed for want of a
                    // target triggers again at once, with no way to stop.
                    self.state.procedure = GameProcedure::Finished(GameOutcome::Draw {
                        mandatory_loop: true,
                    });
                    return None;
                }
                continue;
            }
            self.state.release_resolved_forms();
            self.state.priority_mut().sba_done = true;
            self.presentation_settled();
            return None;
        }
    }
}
