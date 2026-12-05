//! Storied and the enduring story designation (CR 702.195).
//!
//! Storied is a static ability: whenever its controller controls three or
//! more artifacts, legendaries and/or Sagas, they have an enduring story for
//! the rest of the game (CR 702.195a). Like daybound, it is reconciled
//! wherever the board may have changed: after each event batch, before each
//! instruction of a resolution, and at every stabilization, before
//! state-based actions and trigger placement. A storied permanent entering
//! as the third such permanent therefore grants the designation before the
//! legend rule can remove it and before its own entry triggers are matched.

use crate::{
    flow::{game::Game, statics::Characteristics},
    state::{card::Keyword, game_object::PlayerId},
};

/// How many artifacts, legendaries and/or Sagas complete a story (CR 702.195a).
const STORY_PERMANENTS: usize = 3;

fn tells_story(view: &Characteristics) -> bool {
    view.types.is_artifact() || view.is_legendary || view.has_subtype("Saga")
}

impl Game {
    /// Grant the designation to each storied controller that now qualifies.
    pub(crate) fn sync_enduring_story(&mut self) {
        let earned = self.with_layer_board(|board| {
            if board.storied == [false; 2] {
                return [false; 2];
            }
            std::array::from_fn(|seat| {
                board.storied[seat]
                    && !self.state.players[seat].enduring_story
                    && self
                        .iter_battlefield_permanents(PlayerId(seat))
                        .filter(|&id| tells_story(board.view(id)))
                        .nth(STORY_PERMANENTS - 1)
                        .is_some()
            })
        });
        for (seat, qualifies) in earned.into_iter().enumerate() {
            if qualifies {
                self.state.players[seat].enduring_story = true;
            }
        }
    }
}

/// Whether a phased-in permanent with these characteristics has storied.
pub(super) fn is_storied(view: &Characteristics) -> bool {
    view.keywords.has(Keyword::Storied)
}
