//! Star Trek first cohort: dilemma observers, beam me up payments, discounts
//! counting differently named lands, and Officers stationing Spacecraft.
use super::{
    actions, first_action, hob, msh::choose, msh_connive::cast, until, Action, ActionSpaceKind,
    Env, Recipe, Seat, State,
};
use managym::state::mana::Mana;

const BEAM: [&str; 6] = [
    "Pattern Buffer Preservation",
    "Boarding Action",
    "Open Communications",
    "Adversary by Algorithm",
    "Energize",
    "Transporter Malfunction",
];
const LANDS: [&str; 4] = ["Forest", "Island", "Swamp", "Mountain"];
const PLANETS: [&str; 10] = [
    "Andoria",
    "Bajor",
    "Cardassia Prime",
    "Earth, Sector 001",
    "Ferenginar",
    "Orion",
    "Qo'noS",
    "Risa",
    "Romulus",
    "Vulcan",
];

pub(super) const STATES: &[State] = &[
    State::new(
        "trk-dilemma-observers",
        "One modal spell faces N dilemma observers of two kinds; order their triggers",
    ),
    State::new(
        "trk-beam-graveyard",
        "N beam me up cards in the graveyard beside N creatures, half of them mana creatures, and four lands; pay with a return",
    ),
    State::new(
        "trk-beam-hand",
        "The same cards in hand, cast without a return; the control for trk-beam-graveyard",
    ),
    State::new(
        "trk-world-discounts",
        "N Astute Terraformers and Suus Mahna Practitioners discounted by N differently named lands",
    ),
    State::new(
        "trk-station-crew",
        "N Spacecraft and N Officers at priority; every ship can be stationed by any of them",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    let beam = || BEAM.iter().cycle().take(n).map(|c| c.to_string());
    match name {
        "trk-dilemma-observers" => {
            own.hand.push("Command Decision".into());
            own.cycle(&["Obsidian Order Operative", "Melkotian Adjudicator"], n);
        }
        "trk-beam-graveyard" | "trk-beam-hand" => {
            if name == "trk-beam-graveyard" {
                own.graveyard.extend(beam());
            } else {
                own.hand.extend(beam());
            }
            own.cycle(&["Llanowar Elves"], n / 2);
            own.battlefield.extend(hob::vanilla_creatures(n - n / 2));
            own.cycle(&LANDS, 4);
        }
        "trk-world-discounts" => {
            own.cycle(&["Astute Terraformer", "Suus Mahna Practitioner"], n);
            let names: Vec<&str> = PLANETS.into_iter().chain(LANDS).collect();
            own.cycle(&names, n);
        }
        "trk-station-crew" => {
            own.add("U.S.S. Cerritos, Following Up", 1);
            own.cycle(&["Class-F Shuttlecraft"], n - 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        _ => unreachable!(),
    }
    opponent.add("Gray Ogre", 2);
    opponent.add("Mountain", 1);
    opponent.hand.push("Lightning Bolt".into());
    own.hand.push("Plains".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let state = &mut *env.fixture_game_mut().state;
    if recipe.state == "trk-dilemma-observers" {
        state.players[0]
            .mana_pool
            .add(&Mana::parse("WWUUBBRRGG"), None);
    }
    for p in state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "trk-dilemma-observers" => {
            cast(&mut env, "Command Decision");
            points.push(("mode".into(), env.fork().unwrap()));
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == 1),
            );
            let env = until(env, "triggers", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::Priority)
                    || e.action_space_kind() == Some(ActionSpaceKind::OrderTriggers)
            });
            points.push(("triggers".into(), env));
        }
        "trk-beam-graveyard" | "trk-beam-hand" => {
            let offers = actions(&mut env)
                .iter()
                .filter(|a| matches!(a, Action::CastSpell { .. }))
                .count();
            assert!(offers > 1, "{offers} spells offered");
            let index = first_action(&mut env, "cast").unwrap();
            env.step(index as i64).unwrap();
            points.push(("payment".into(), env));
        }
        "trk-world-discounts" | "trk-station-crew" => {
            let index = first_action(&mut env, "activate").unwrap();
            env.step(index as i64).unwrap();
            points.push(("payment".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

#[test]
fn reaches_trk_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            for (label, env) in checkpoints(&super::build(&recipe), &recipe) {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
