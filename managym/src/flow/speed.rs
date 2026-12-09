//! Speed (CR 702.179): a player's speed is `0` (none) or `1..=4`.
//!
//! A player who controls a permanent with start your engines! and has no
//! speed gets speed 1 as a state-based action (CR 702.179a); that check runs
//! wherever the board may have changed, beside the enduring story check.

use crate::{
    flow::game::Game,
    state::{game_object::PlayerId, player::MAX_SPEED},
};

impl Game {
    /// Set a player's speed to `speed` (CR 702.179b-c), clamped to the maximum.
    /// Speed has its own revision, so conditions on speed invalidate
    /// independently of life.
    pub fn set_player_speed(&mut self, player: PlayerId, speed: u8) {
        let speed = speed.min(MAX_SPEED);
        if self.state.players[player.0].speed == speed {
            return;
        }
        *self.state.speed_mut(player) = speed;
    }

    /// CR 702.179a — Start your engines! gives a speedless controller speed 1.
    /// Scenario and external-position setup use this outside a state-based pass.
    pub(crate) fn sync_start_your_engines(&mut self) {
        let board = self.layer_board();
        self.start_engines(&board);
    }

    /// CR 704.5aa — the state-based action itself, checked against the
    /// batch's board. Returns whether any player gained speed.
    pub(super) fn start_engines(&mut self, board: &crate::flow::statics::LayerBoard) -> bool {
        let mut started = false;
        for seat in 0..2 {
            if board.engines[seat] && self.state.players[seat].speed == 0 {
                self.set_player_speed(PlayerId(seat), 1);
                started = true;
            }
        }
        started
    }
}
