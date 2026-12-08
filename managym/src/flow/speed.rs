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
    /// Speed reads share the `life` layer slot, so conditions on speed
    /// invalidate with it.
    pub(crate) fn set_player_speed(&mut self, player: PlayerId, speed: u8) {
        let speed = speed.min(MAX_SPEED);
        if self.state.players[player.0].speed == speed {
            return;
        }
        *self.state.speed_mut(player) = speed;
    }

    /// CR 702.179a — Start your engines! gives a speedless controller speed 1.
    pub(crate) fn sync_start_your_engines(&mut self) {
        let starting = self.with_layer_board(|board| {
            std::array::from_fn::<bool, 2, _>(|seat| {
                board.engines[seat] && self.state.players[seat].speed == 0
            })
        });
        for (seat, starts) in starting.into_iter().enumerate() {
            if starts {
                self.set_player_speed(PlayerId(seat), 1);
            }
        }
    }
}
