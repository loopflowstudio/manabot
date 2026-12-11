//! Star Trek, fourth batch: token copies, graveyard permissions, counted mana
//! and land names, trigger doubling, counter replacements and large choices.
use super::{
    actions, before_resolution, combat, damage, first_action, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    reach, until, Action, ActionSpaceKind, Env, Recipe, Seat, State,
};
use managym::state::{
    effect::{Affected, Modification},
    game_object::{PermanentId, PlayerId},
    mana::Mana,
    permanent::CounterKind,
};

const INFILTRATION: &str = "Dominion Infiltration";
const ACADEMY_LANDS: [&str; 4] = ["Plains", "Island", "Swamp", "Forest"];

pub(super) const STATES: &[State] = &[
    State::new(
        "trk-tribbles",
        "N Troubling Tribbles at upkeep, before and after they become 2N",
    ),
    State::new(
        "trk-submatrix",
        "N Overflow Submatrixes offer N artifact creatures in the graveyard (N^2 routes)",
    ),
    State::new(
        "trk-gamemaster",
        "Pyroclasm kills N Gray Ogres before N Excalbian Gamemasters (N^2 triggers)",
    ),
    State::new(
        "trk-federation-mana",
        "Starfleet Academy counts N different creatures while N spells want mana from it and six lands",
    ),
    State::new(
        "trk-land-names",
        "N Pah-Wraiths attack beside Captain Pike over 2N differently named lands",
    ),
    State::new(
        "trk-crusher",
        "Dr. Crusher sees N lifelinkers deal combat damage (2N triggers)",
    ),
    State::new(
        "trk-counter-replacements",
        "M'Benga, La Forge and N Boimler effects replace a counter on each of N Gray Ogres",
    ),
    State::new(
        "trk-picard-tap",
        "Captain Picard taps seven of 2N Officers that each have a different size",
    ),
    State::new(
        "trk-genesis",
        "Genesis Device sacrifices any of N different lands, then finds as many",
    ),
    State::new(
        "trk-infiltration",
        "Dominion Infiltration with X up to N copies N different creatures",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "trk-tribbles" => own.add("Troubling Tribbles", n),
        "trk-submatrix" => {
            own.add("Overflow Submatrix", n);
            own.graveyard = hob::distinct_cards(n, |c| {
                c.types.is_creature() && c.types.is_artifact() && c.supertypes.is_empty()
            });
        }
        "trk-gamemaster" => {
            own.add("Excalbian Gamemaster", n);
            own.add("Gray Ogre", n);
            own.hand.push("Pyroclasm".into());
        }
        "trk-federation-mana" => {
            own.add("Starfleet Academy", 1);
            own.cycle(&ACADEMY_LANDS, 6);
            let creatures = hob::vanilla_creatures(n);
            own.hand.extend(creatures.clone());
            own.battlefield.extend(creatures);
        }
        "trk-land-names" => {
            own.add("Pah-Wraith", n);
            own.add("Captain Pike, Fullness of Time", 1);
            own.battlefield.extend(distinct_lands(2 * n));
        }
        "trk-crusher" => {
            own.add("Dr. Beverly Crusher", 1);
            own.add("Healer's Hawk", n);
        }
        "trk-counter-replacements" => {
            own.add("Dr. Joseph M'Benga", 1);
            own.add("Lt. Cmdr. Geordi La Forge", 1);
            own.add("Brad Boimler, Eager Ensign", 1);
            own.add("Abandoned Air Temple", 1);
            own.add("Plains", 4);
            own.add("Gray Ogre", n);
        }
        "trk-picard-tap" => {
            own.add("Captain Jean-Luc Picard", 1);
            own.add("Tactical Officer", 2 * n);
        }
        "trk-genesis" => {
            own.add("Genesis Device", 1);
            own.battlefield.extend(distinct_lands(n));
        }
        "trk-infiltration" => {
            own.hand.push(INFILTRATION.into());
            opponent.battlefield.extend(hob::vanilla_creatures(n));
        }
        _ => unreachable!(),
    }
    opponent.add("Gray Ogre", 2);
    for seat in [own, opponent] {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

/// Nonlegendary lands with no triggered, static or replacement ability.
fn distinct_lands(n: usize) -> Vec<String> {
    hob::distinct_cards(n, |c| {
        c.types.is_land()
            && !c.types.is_creature()
            && c.supertypes.is_empty()
            && c.statics.is_empty()
            && c.abilities.is_empty()
            && c.replacement_effects.is_empty()
    })
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let state = &mut *env.fixture_game_mut().state;
    let pool = match recipe.state.as_str() {
        "trk-submatrix" => "WWUUBBRRGG",
        "trk-gamemaster" => "1R",
        "trk-genesis" => "3GG",
        "trk-infiltration" => "19RRR",
        _ => "",
    };
    if !pool.is_empty() {
        state.players[0].mana_pool.add(&Mana::parse(pool), None);
    }
    let mut officers = 0;
    for id in (0..state.permanents.len()).map(PermanentId) {
        let Some(object) = state.permanents[id].as_ref().map(|p| p.object) else {
            continue;
        };
        let name = state[object].name.clone();
        let p = state.permanents[id].as_mut().unwrap();
        p.without_continuous_control = false;
        match (recipe.state.as_str(), name.as_str()) {
            ("trk-picard-tap", "Tactical Officer") => {
                officers += 1;
                p.change_counters(CounterKind::PlusOnePlusOne, officers);
            }
            // She survives a block and sees every gain.
            ("trk-crusher", "Dr. Beverly Crusher") => {
                p.change_counters(CounterKind::PlusOnePlusOne, 10);
            }
            _ => {}
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "trk-tribbles" => {
            let upkeep = reach(root, "upkeep-triggers");
            points.push(("triggers".into(), upkeep.fork().unwrap()));
            let doubled = until(upkeep, "copies", |e| {
                count(e, "Troubling Tribbles") == 2 * n
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            points.push(("copies".into(), doubled));
        }
        "trk-submatrix" => {
            let offers = actions(&mut env)
                .iter()
                .filter(|a| matches!(a, Action::CastSpell { .. }))
                .count();
            assert!(offers > 1, "{offers} spells offered");
            let index = first_action(&mut env, "cast").unwrap();
            env.step(index as i64).unwrap();
            points.push(("cast".into(), env));
        }
        "trk-gamemaster" => {
            cast(&mut env, "Pyroclasm");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("triggers".into(), follow(&env, &[("resolve", 0)])));
        }
        "trk-federation-mana" => {
            let index = first_action(&mut env, "cast").unwrap();
            env.step(index as i64).unwrap();
            points.push(("payment".into(), env));
        }
        "trk-land-names" => {
            let mut attack = combat(root, false).unwrap();
            points.push(("attack".into(), attack.fork().unwrap()));
            let mut last = attack.fork().unwrap();
            while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                last = attack.fork().unwrap();
                choose(&mut attack, |a| {
                    matches!(
                        a,
                        Action::DeclareAttacker {
                            attack: Some(_),
                            ..
                        }
                    )
                });
            }
            points.push(("last-attacker".into(), last));
            points.push(("triggers".into(), attack.fork().unwrap()));
            let pumped = until(attack, "pumps", |e| {
                e.fixture_game_mut().state.stack_objects.is_empty()
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            points.push(("pumped".into(), pumped));
        }
        "trk-crusher" => {
            let hit = damage(root).expect("the attack reaches damage");
            points.push(("damage".into(), hit.fork().unwrap()));
            points.push(("triggers".into(), follow(&hit, &[("damage", 0)])));
        }
        "trk-counter-replacements" => {
            let mut env = combat(root, false).unwrap();
            let boimler = permanent(&mut env, "Brad Boimler, Eager Ensign");
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                choose(&mut env, |a| {
                    matches!(a, Action::DeclareAttacker { permanent, attack, .. }
                        if attack.is_some() == (*permanent == boimler))
                });
            }
            let mut env = until(env, "Boimler's effect", |e| {
                boimler_effects(e) > 0 && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            let state = &mut *env.fixture_game_mut().state;
            let effect = state
                .effects
                .on_player(PlayerId(0))
                .find(|e| matches!(e.modification, Modification::Replacement(_)))
                .unwrap()
                .clone();
            for _ in 1..n {
                let mut copy = effect.clone();
                copy.timestamp = state.id_gen.next_timestamp();
                copy.affected = Affected::Player(PlayerId(0));
                state.effects.push(copy);
            }
            env.scenario_refresh().unwrap();
            let temple = permanent(&mut env, "Abandoned Air Temple");
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == temple),
            );
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("replacements".into(), follow(&env, &[("resolve", 0)])));
        }
        "trk-picard-tap" => {
            let picard = permanent(&mut env, "Captain Jean-Luc Picard");
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == picard),
            );
            points.push(("first-tap".into(), env.fork().unwrap()));
            for _ in 0..4 {
                choose(&mut env, |_| true);
            }
            points.push(("middle-tap".into(), env));
        }
        "trk-genesis" => {
            let device = permanent(&mut env, "Genesis Device");
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == device),
            );
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut env = follow(&env, &[("resolve", 0)]);
            points.push(("sacrifice".into(), env.fork().unwrap()));
            take_lands(&mut env, n);
            points.push(("search".into(), env));
        }
        "trk-infiltration" => {
            cast(&mut env, INFILTRATION);
            points.push(("choose-x".into(), env.fork().unwrap()));
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
            );
            points.push(("first-target".into(), env.fork().unwrap()));
            for _ in 0..n / 2 {
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            points.push(("middle-target".into(), env.fork().unwrap()));
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

fn take_lands(env: &mut Env, n: usize) {
    for _ in 0..n {
        choose(env, |a| {
            matches!(a, Action::SelectCard { .. } | Action::ChooseTarget { .. })
        });
    }
}

fn count(env: &mut Env, name: &str) -> usize {
    let game = env.fixture_game_mut();
    game.state
        .permanents
        .iter()
        .flatten()
        .filter(|p| game.state[p.object].name == name)
        .count()
}

fn boimler_effects(env: &mut Env) -> usize {
    env.fixture_game_mut()
        .state
        .effects
        .on_player(PlayerId(0))
        .filter(|e| matches!(e.modification, Modification::Replacement(_)))
        .count()
}

#[test]
fn reaches_trk_fourth_decisions_at_each_size() {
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
