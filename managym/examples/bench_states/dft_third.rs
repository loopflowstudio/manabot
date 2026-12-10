//! Aetherdrift third cohort: graveyard-exile mana, taxed fixed mana, incremental sacrifice,
//! exile-X exhaust, nonmana exhaust copying, and entered-this-turn Pilot creation.
use std::sync::Arc;

use super::{
    actions, before_resolution, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, Action, ActionSpaceKind, CounterKind, Env, Recipe, Seat, State,
};
use managym::state::{mana::Mana, permanent::ValueChoice, player::ManaPayment};

const TENDER: &str = "Molt Tender";
const CHARIOT: &str = "Skyseer's Chariot";
const LOTUS: &str = "Radiant Lotus";
const WINTER: &str = "Winter, Cursed Rider";
const AUTOMATON: &str = "Pit Automaton";
const LAUNCHER: &str = "Camera Launcher";
const COORDINATOR: &str = "Cloudspire Coordinator";

pub(super) const STATES: &[State] = &[
    State::new(
        "dft-molt-tender-graveyard",
        "N Molt Tenders beside N distinct graveyard cards pay a spell through graveyard-exile mana",
    ),
    State::new(
        "dft-skyseer-tax-board",
        "Skyseer's Chariot names Llanowar Elves beside N taxed Elves, N Skybox Ferries in hand and N Forests",
    ),
    State::new(
        "dft-radiant-lotus-sac",
        "Radiant Lotus beside N distinct artifacts opens its incremental one-or-more sacrifice choice",
    ),
    State::new(
        "dft-winter-exile-x",
        "Winter beside N graveyard artifacts, N nonartifact creatures and N ward-granted artifacts announces X in 0..=N",
    ),
    State::new(
        "dft-pit-automaton-exhaust",
        "Pit Automaton's armed watcher copies the first nonmana exhaust among N Camera Launchers",
    ),
    State::new(
        "dft-coordinator-entries",
        "Cloudspire Coordinator makes Pilots for N Mounts and Vehicles that entered this turn",
    ),
];

fn artifacts(n: usize) -> Vec<String> {
    hob::distinct_cards(n, |c| {
        c.types.is_artifact()
            && !c.types.is_creature()
            && c.activated_abilities.is_empty()
            && c.mana_cost.as_ref().is_some_and(|m| m.x == 0)
    })
}

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, _opp] = seats;
    match name {
        "dft-molt-tender-graveyard" => {
            own.add(TENDER, n);
            own.graveyard.extend(hob::vanilla_creatures(n));
            own.hand.extend(hob::distinct_cards(1, |c| {
                c.types.is_creature()
                    && c.mana_cost
                        .as_ref()
                        .is_some_and(|m| m.x == 0 && m.mana_value as usize == n.min(6))
            }));
        }
        "dft-skyseer-tax-board" => {
            own.add(CHARIOT, 1);
            own.add("Llanowar Elves", n);
            own.add("Forest", n);
            own.hand
                .extend(std::iter::repeat_n("Skybox Ferry".into(), n));
        }
        "dft-radiant-lotus-sac" => {
            own.add(LOTUS, 1);
            own.battlefield.extend(artifacts(n));
        }
        "dft-winter-exile-x" => {
            own.add(WINTER, 1);
            own.graveyard.extend(artifacts(n));
            own.battlefield.extend(hob::vanilla_creatures(n));
            own.battlefield.extend(artifacts(n));
        }
        "dft-pit-automaton-exhaust" => {
            own.add(AUTOMATON, 1);
            own.add(LAUNCHER, n);
        }
        "dft-coordinator-entries" => {
            own.add(COORDINATOR, 1);
            // Vehicles and Mounts with no entry choice, so each enters through the zone move.
            let kinds = hob::distinct_cards(n.min(8), |c| {
                c.subtypes.iter().any(|s| s == "Vehicle" || s == "Mount")
                    && c.abilities.is_empty()
                    && c.replacement_effects.is_empty()
            });
            own.entered.extend(kinds.into_iter().cycle().take(n));
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

fn distinguish(env: &mut Env, name: &str) {
    let state = &mut *env.fixture_game_mut().state;
    for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
        if state.objects[p.object.slot()].name == name {
            p.change_counters(CounterKind::Fire, index as i32 + 1);
        }
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let n = recipe.size;
    let game = env.fixture_game_mut();
    game.mana_payment = [ManaPayment::Auto; 2];
    for p in game.state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
    }
    let pool = match recipe.state.as_str() {
        "dft-molt-tender-graveyard" => "",
        "dft-skyseer-tax-board" => {
            let chariot = permanent(env, CHARIOT);
            env.fixture_game_mut().state.permanents[chariot]
                .as_mut()
                .unwrap()
                .chosen = Some(Arc::new(ValueChoice::CardName("Llanowar Elves".into())));
            "2"
        }
        "dft-radiant-lotus-sac" => {
            for name in artifacts(n) {
                distinguish(env, &name);
            }
            ""
        }
        "dft-winter-exile-x" => "2UB",
        "dft-pit-automaton-exhaust" => "2CCCC",
        "dft-coordinator-entries" => "",
        _ => unreachable!(),
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
}

type Points = Vec<(String, Env)>;

fn activate(env: &mut Env, name: &str, ability: usize) {
    let source = permanent(env, name);
    choose(
        env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index, .. } if *permanent == source && *ability_index == ability),
    );
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Points {
    let mut env = root.fork().unwrap();
    let mut points: Points = vec![("priority".into(), root.fork().unwrap())];
    match recipe.state.as_str() {
        "dft-molt-tender-graveyard" => {
            let spell = {
                let g = env.fixture_game_mut();
                g.state
                    .zones
                    .zone_objects(
                        managym::state::zone::ZoneType::Hand,
                        managym::state::game_object::PlayerId(0),
                    )
                    .iter()
                    .map(|&o| g.state[o].name.clone())
                    .find(|n| n != "Lightning Bolt")
                    .expect("a creature in hand")
            };
            cast(&mut env, &spell);
            points.push(("cast".into(), env));
        }
        "dft-skyseer-tax-board" => {
            // Taxed fixed mana is paid through the cast, not offered as its own action.
            cast(&mut env, "Skybox Ferry");
            points.push(("cast".into(), env));
        }
        "dft-radiant-lotus-sac" => {
            activate(&mut env, LOTUS, 0);
            points.push(("activate".into(), env.fork().unwrap()));
            if env.action_space_kind() == Some(ActionSpaceKind::LookAndSelect) {
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
                points.push(("sacrifice-next".into(), env));
            }
        }
        "dft-winter-exile-x" => {
            let winter = permanent(&mut env, WINTER);
            let offered = actions(&mut env);
            let exhaust = offered
                .iter()
                .position(|a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == winter))
                .expect("Winter's exhaust is offered");
            env.step(exhaust as i64).unwrap();
            points.push(("announce-x".into(), env));
        }
        "dft-pit-automaton-exhaust" => {
            activate(&mut env, AUTOMATON, 1);
            let mut armed = settle(before_resolution(env, false));
            points.push(("armed".into(), armed.fork().unwrap()));
            activate(&mut armed, LAUNCHER, 0);
            points.push(("exhaust".into(), armed));
        }
        "dft-coordinator-entries" => {
            activate(&mut env, COORDINATOR, 0);
            let resolution = before_resolution(env, false);
            points.push(("resolution".into(), resolution));
        }
        _ => unreachable!(),
    }
    points
}

#[test]
fn reaches_dft_third_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            for (label, env) in checkpoints(&super::build(&recipe), &recipe) {
                assert!(
                    env.action_count().unwrap() > 0,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
