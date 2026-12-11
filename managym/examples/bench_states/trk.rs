//! Star Trek: dilemma observers, beam me up payments, discounts counting
//! differently named lands, Officers stationing Spacecraft, team statics,
//! granted and batched triggers, searches for namesakes and attack restrictions.
use super::{
    actions, before_resolution, combat, damage, first_action, follow, hob, msh::choose,
    msh_connive::cast, until, Action, ActionSpaceKind, Env, Recipe, Seat, State,
};
use managym::state::{
    card::{Restriction, StaticAbility, StaticRestriction, StaticScope},
    game_object::PermanentId,
    mana::Mana,
    permanent::CounterKind,
};

const BEAM: [&str; 6] = [
    "Pattern Buffer Preservation",
    "Boarding Action",
    "Open Communications",
    "Adversary by Algorithm",
    "Energize",
    "Transporter Malfunction",
];
const AUTOMATONS: &str = "Andromedan Automatons";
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
    State::new(
        "trk-artifact-anthems",
        "N Assault Drones each pumping N Borg tokens and one another",
    ),
    State::new(
        "trk-counter-trample",
        "N Dominion Supervisors grant trample to N creatures with counters; declare attackers",
    ),
    State::new(
        "trk-landfall",
        "N Xindi Surveyors and N Planetary Patrols see a land enter",
    ),
    State::new(
        "trk-survivalists",
        "Pyroclasm kills N Gray Ogres beside N Battle-Scarred Survivalists that each trigger once",
    ),
    State::new(
        "trk-automatons",
        "Andromedan Automatons searches a library with N namesakes",
    ),
    State::new(
        "trk-common-goal",
        "Common Goal chooses two of N own creatures and one of N opposing ones",
    ),
    State::new(
        "trk-lone-sehlats",
        "N Pet Sehlats, which can't attack alone, declare attackers",
    ),
    State::new(
        "trk-forced-partner",
        "N Gray Ogres and a Pet Sehlat that must attack declare attackers; only the last can be its partner",
    ),
    State::sized(
        "trk-hive-mind",
        "N Hive Mind Coprocessors grant N triggers to each of N Borg tokens and one another; deal combat damage (N^2 triggers); at 16 the triggers overflow the observation's fact rows",
        &[2, 4, 8],
    ),
    State::new(
        "trk-collective",
        "N Collective Drones each count themselves and N Borg tokens",
    ),
    State::new(
        "trk-support-missions",
        "N Support Missions see N Gray Ogres enter together (N^2 triggers)",
    ),
    State::new(
        "trk-vengeance-missions",
        "N Vengeance Missions see Pyroclasm kill N Gray Ogres (N^2 triggers)",
    ),
    State::new(
        "trk-borg-statics",
        "N Command Subadjuncts and Sarcophagus apply to N Gray Ogres",
    ),
    State::new(
        "trk-attack-while",
        "Hologram Janeway checks the total power of 2N Gray Ogres as they attack",
    ),
    State::new(
        "trk-landfall-counters",
        "N Syndicate Liquidators, Burnham and Booker see a land enter; each Liquidators targets a creature",
    ),
    State::new(
        "trk-klingon-sacrifice",
        "L'Rell sacrifices one of N different creatures, then makes a Klingon each combat",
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
        "trk-artifact-anthems" => {
            own.add("Assault Drone", n);
            own.cycle(&["token.borg"], n);
        }
        "trk-counter-trample" => {
            own.add("Dominion Supervisor", n);
            own.add("Gray Ogre", n);
        }
        "trk-landfall" => {
            own.add("Xindi Surveyors", n);
            own.add("Planetary Patrol", n);
        }
        "trk-survivalists" => {
            own.add("Battle-Scarred Survivalist", n);
            own.add("Gray Ogre", n);
            own.hand.push("Pyroclasm".into());
        }
        "trk-automatons" => {
            own.hand.push(AUTOMATONS.into());
            own.library_top = vec![AUTOMATONS.into(); n];
        }
        "trk-common-goal" => {
            own.hand.push("Common Goal".into());
            own.battlefield.extend(hob::vanilla_creatures(n));
            opponent.battlefield.extend(hob::vanilla_creatures(n));
        }
        "trk-lone-sehlats" => own.add("Pet Sehlat", n),
        "trk-forced-partner" => {
            own.add("Gray Ogre", n);
            own.add("Pet Sehlat", 1);
        }
        "trk-hive-mind" => {
            own.add("Hive Mind Coprocessor", n);
            own.cycle(&["token.borg"], n);
        }
        "trk-collective" => {
            own.add("Collective Drone", n);
            own.cycle(&["token.borg"], n);
        }
        "trk-support-missions" => {
            own.add("Support Mission", n);
            own.entered.extend(vec!["Gray Ogre".into(); n]);
        }
        "trk-vengeance-missions" => {
            own.add("Vengeance Mission", n);
            own.add("Gray Ogre", n);
            own.hand.push("Pyroclasm".into());
        }
        "trk-borg-statics" => {
            own.add("Command Subadjunct", n);
            own.add("Sarcophagus, Ship of the Dead", 1);
            own.add("Gray Ogre", n);
        }
        "trk-attack-while" => {
            own.add("Hologram Janeway", 1);
            own.add("Gray Ogre", 2 * n);
        }
        "trk-landfall-counters" => {
            own.add("Syndicate Liquidators", n);
            own.add("Captain Michael Burnham", 1);
            own.add("Cleveland Booker, Empath", 1);
        }
        "trk-klingon-sacrifice" => {
            own.add("L'Rell, Fierce Visionary", 1);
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
    if matches!(
        recipe.state.as_str(),
        "trk-dilemma-observers"
            | "trk-survivalists"
            | "trk-automatons"
            | "trk-common-goal"
            | "trk-vengeance-missions"
            | "trk-klingon-sacrifice"
    ) {
        state.players[0]
            .mana_pool
            .add(&Mana::parse("WWUUBBRRGG"), None);
    }
    if recipe.state == "trk-hive-mind" {
        state.players[0].life = 10_000;
        state.players[1].life = 10_000;
    }
    for id in 0..state.permanents.len() {
        let Some(p) = &mut state.permanents[PermanentId(id)] else {
            continue;
        };
        p.without_continuous_control = false;
        let object = p.object;
        let name = state[object].name.clone();
        let counted = match recipe.state.as_str() {
            "trk-counter-trample" => name == "Gray Ogre",
            "trk-survivalists" => name == "Battle-Scarred Survivalist",
            _ => false,
        };
        if counted {
            let p = state.permanents[PermanentId(id)].as_mut().unwrap();
            p.change_counters(CounterKind::PlusOnePlusOne, 2);
        }
        if recipe.state == "trk-forced-partner" && name == "Pet Sehlat" {
            state[object]
                .statics
                .push(StaticAbility::Restriction(StaticRestriction {
                    kind: Restriction::AttacksEachCombat,
                    scope: StaticScope::This,
                    unless: None,
                }));
        }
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
        "trk-artifact-anthems" | "trk-collective" | "trk-borg-statics" => {}
        "trk-counter-trample" | "trk-lone-sehlats" | "trk-forced-partner" => {
            let mut attack = combat(root, false).unwrap();
            points.push(("attack".into(), attack.fork().unwrap()));
            // Keep declining while the declaration still offers a choice.
            while actions(&mut attack).len() > 1
                && attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker)
            {
                points.retain(|(label, _): &(String, Env)| label != "last-attacker");
                points.push(("last-attacker".into(), attack.fork().unwrap()));
                choose(&mut attack, |a| {
                    matches!(a, Action::DeclareAttacker { attack: None, .. })
                });
            }
        }
        "trk-landfall" | "trk-landfall-counters" => {
            points.push(("triggers".into(), follow(root, &[("land", 0)])));
        }
        "trk-survivalists" | "trk-vengeance-missions" => {
            cast(&mut env, "Pyroclasm");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("triggers".into(), follow(&env, &[("resolve", 0)])));
        }
        "trk-hive-mind" => {
            let hit = damage(root).expect("the attack reaches damage");
            points.push(("damage".into(), hit.fork().unwrap()));
            points.push(("triggers".into(), follow(&hit, &[("damage", 0)])));
        }
        "trk-support-missions" => {
            // The first pass collects the entry triggers.
            points.push(("triggers".into(), follow(root, &[("resolve", 0)])));
        }
        "trk-attack-while" => {
            let mut attack = combat(root, false).unwrap();
            points.push(("attack".into(), attack.fork().unwrap()));
            while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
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
            points.push(("triggers".into(), attack));
        }
        "trk-klingon-sacrifice" => {
            let index = first_action(&mut env, "activate").unwrap();
            env.step(index as i64).unwrap();
            points.push(("sacrifice".into(), env));
            points.push((
                "klingon".into(),
                until(root.fork().unwrap(), "a Klingon", |e| {
                    let game = e.fixture_game_mut();
                    let state = &game.state;
                    let entered = state
                        .permanents
                        .iter()
                        .flatten()
                        .any(|p| state[p.object].name == "Klingon Warrior Token");
                    entered && e.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker)
                }),
            ));
        }
        "trk-automatons" => {
            cast(&mut env, AUTOMATONS);
            let mut env = until(env, "search", |e| {
                actions(e)
                    .iter()
                    .any(|a| matches!(a, Action::PayCost { .. }))
            });
            points.push(("may".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
            points.push(("search".into(), env));
        }
        "trk-common-goal" => {
            cast(&mut env, "Common Goal");
            for label in ["first-source", "second-source", "target"] {
                points.push((label.into(), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env));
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
