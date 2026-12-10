//! Deterministic interactive-mirror mid-game positions.
//!
//! Each fixture plays a fixed seed and action tape from a fresh match and checks
//! its shape, so clone-cost and witness tests measure the same exact state.

use std::{collections::BTreeMap, hint::black_box};

use rand::Rng;

use crate::{
    agent::{action::Action, observation::Observation},
    state::player::PlayerConfig,
    Game,
};

const SETUP_SEED: u64 = 377;
const HEAVY_ACTION_SEED: u64 = 0xc10f;

fn interactive_deck() -> BTreeMap<String, usize> {
    BTreeMap::from([
        ("Island".to_string(), 12),
        ("Mountain".to_string(), 12),
        ("Gray Ogre".to_string(), 6),
        ("Wind Drake".to_string(), 6),
        ("Man-o'-War".to_string(), 4),
        ("Raging Goblin".to_string(), 4),
        ("Lightning Bolt".to_string(), 6),
        ("Counterspell".to_string(), 4),
        ("Ancestral Recall".to_string(), 3),
        ("Pyroclasm".to_string(), 3),
    ])
}

fn player_configs() -> Vec<PlayerConfig> {
    vec![
        PlayerConfig::new("hero", interactive_deck()),
        PlayerConfig::new("villain", interactive_deck()),
    ]
}

fn new_match(seed: u64) -> Game {
    Game::new(player_configs(), seed, true)
}

/// Plays fixture `id` from its seed and checks the position has not drifted.
pub fn build_fixture(id: &str) -> Result<Game, String> {
    let mut game = new_match(SETUP_SEED);
    let (count, drain_observations) = match id {
        "interactive-midgame-48-opening-v1" => (48, true),
        "interactive-heavy-80-opening-v1" => {
            game.reseed(HEAVY_ACTION_SEED);
            (80, false)
        }
        _ => return Err(format!("unknown fixture {id}")),
    };
    for decision in 0..count {
        if game.is_game_over() {
            return Err(format!("fixture {id} terminated at decision {decision}"));
        }
        let actions: Vec<usize> = game
            .action_space()
            .map(|space| {
                space
                    .actions
                    .iter()
                    .enumerate()
                    .filter(|(_, action)| !matches!(action, Action::TapForMana { .. }))
                    .map(|(index, _)| index)
                    .collect()
            })
            .unwrap_or_default();
        let action_count = actions.len();
        if action_count == 0 {
            return Err(format!(
                "fixture {id} has no legal action at decision {decision}"
            ));
        }
        let action = game.state.rng_mut().gen_range(0..action_count);
        game.step(actions[action])
            .map_err(|error| format!("fixture {id} failed at decision {decision}: {error}"))?;
        // Keep these clone/witness positions stable by deliberately choosing
        // automatic completion at newly exposed fixed-source decisions.
        while let Some(space) = game.action_space() {
            let automatic = space
                .actions
                .iter()
                .position(|a| matches!(a, Action::PayCost { .. }));
            if space
                .actions
                .iter()
                .any(|a| matches!(a, Action::TapForMana { .. }))
                && space
                    .actions
                    .iter()
                    .all(|a| matches!(a, Action::TapForMana { .. } | Action::PayCost { .. }))
            {
                game.step(automatic.expect("automatic payment beside sources"))
                    .map_err(|error| format!("fixture {id} payment: {error}"))?;
            } else {
                break;
            }
        }
        if drain_observations {
            let events = game.take_observation_events();
            black_box(Observation::new(&game, &events));
        }
    }
    check_shape(id, &game)?;
    Ok(game)
}

fn check_shape(id: &str, game: &Game) -> Result<(), String> {
    if game.is_game_over() {
        return Err(format!("fixture {id} unexpectedly reached game over"));
    }
    let action_count = game
        .action_space()
        .ok_or_else(|| format!("fixture {id} has no action space"))?
        .actions
        .len();
    let objects = game.state.objects.len();
    let slots = game.state.permanents.len();
    let events = game.state.events.len();
    match id {
        "interactive-midgame-48-opening-v1" if action_count != 2 => Err(format!(
            "midgame fixture drift: expected 2 root actions, got {action_count}"
        )),
        "interactive-heavy-80-opening-v1" if objects != 120 || slots != 16 || events != 542 => {
            Err(format!(
                "heavy fixture drift: expected cards/slots/events 120/16/542, got {objects}/{slots}/{events}"
            ))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search_state::witness;

    #[test]
    fn fixtures_are_exact_and_deterministic() {
        for id in [
            "interactive-midgame-48-opening-v1",
            "interactive-heavy-80-opening-v1",
        ] {
            let first = build_fixture(id).expect("first fixture build");
            let second = build_fixture(id).expect("second fixture build");
            assert_eq!(
                witness(&first).authority.hash,
                witness(&second).authority.hash,
                "fixture {id}"
            );
        }
    }

    #[test]
    fn historical_fixtures_are_not_reinterpreted_under_current_rules() {
        for id in [
            "interactive-midgame-48-v1",
            "interactive-heavy-80-v1",
            "interactive-midgame-48-w4-v1",
            "interactive-heavy-80-w4-v1",
        ] {
            assert!(build_fixture(id).is_err(), "historical fixture {id}");
        }
    }
}
