//! Final Fantasy: Vivi's power-sized mana combinations, Y'shtola's extra end
//! steps beside Genji Glove's extra combats, Balthier and Fran's crewed
//! Vehicles, Cargo Ship and Freya's restricted mana, and A Realm Reborn's
//! granted taps beside Blitzball's legendary-combat condition, each at size.
use super::{actions, combat, hob::distinct_cards, settle, Recipe, Seat};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        env::Env,
    },
    flow::turn::StepKind,
    state::{
        game_object::{AttachmentTarget, PlayerId},
        mana::Mana,
        permanent::CounterKind,
    },
};

pub(super) const STATES: &[(&str, &str)] = &[
    ("vivi-high-power-payment", "Vivi Ornitier with N +1/+1 counters beside N Islands and Mountains and a mixed hand; X = N combinations of {U} and {R}"),
    ("yshtola-end-steps-and-genji-combats", "Y'shtola Rhul, a Genji Glove-equipped attacker and N Dragoon's Wyverns; double-strike attack, then the end-step blink target among N + 2 creatures"),
    ("balthier-fran-vehicles-and-crew", "Balthier and Fran beside N Cargo Ships and N Gray Ogres; crew payment, then an attack of every crewed Vehicle"),
    ("cargo-freya-restricted-mana-pricing", "Cargo Ship and Freya Crescent beside N Genji Gloves, N/2 Instant Ramens and Bender's Waterskins and two Gray Ogres; restricted mana prices equip and artifact activations"),
    ("blitzball-legendary-combat-and-realm-reborn", "A Realm Reborn and Blitzball beside N distinct legendary creatures and N Towns and Instant Ramens, each tapping for any color; legendary combat damage unlocks Blitzball"),
];

pub(super) fn contains(name: &str) -> bool {
    STATES.iter().any(|&(state, _)| state == name)
}

const HAND: [&str; 4] = ["Lightning Bolt", "Gray Ogre", "Iron Giant", "Syncopate"];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let seat = &mut seats[0];
    match name {
        "vivi-high-power-payment" => {
            seat.add("Vivi Ornitier", 1);
            seat.cycle(&["Island", "Mountain"], size);
            seat.hand = HAND.map(String::from).to_vec();
        }
        "yshtola-end-steps-and-genji-combats" => {
            seat.add("Y'shtola Rhul", 1);
            seat.add("Gray Ogre", 1);
            seat.add("Genji Glove", 1);
            seat.add("Dragoon's Wyvern", size);
        }
        "balthier-fran-vehicles-and-crew" => {
            seat.add("Balthier and Fran", 1);
            seat.add("Cargo Ship", size);
            seat.add("Gray Ogre", size);
        }
        "cargo-freya-restricted-mana-pricing" => {
            seat.add("Cargo Ship", 1);
            seat.add("Freya Crescent", 1);
            seat.add("Genji Glove", size);
            // Half as many other artifacts and two equip targets keep size 16
            // within the vector layer's forty-permanent encoding.
            seat.cycle(&["Instant Ramen", "Bender's Waterskin"], (size / 2).max(2));
            seat.add("Gray Ogre", 2);
            seat.add("Mountain", 3);
        }
        "blitzball-legendary-combat-and-realm-reborn" => {
            seat.add("A Realm Reborn", 1);
            seat.add("Blitzball", 1);
            for legend in distinct_cards(size, |c| {
                c.types.is_creature()
                    && c.supertypes
                        .iter()
                        .any(|s| s.eq_ignore_ascii_case("legendary"))
                    && c.power.is_some_and(|p| p > 0)
                    && c.abilities.is_empty()
                    && c.activated_abilities.is_empty()
                    && c.replacement_effects.is_empty()
            }) {
                seat.add(&legend, 1);
            }
            seat.cycle(&["Adventurer's Inn", "Instant Ramen", "Capital City"], size);
            seat.hand = HAND.map(String::from).to_vec();
        }
        _ => unreachable!(),
    }
    // Keep priority visible while spells and triggers settle.
    seats[0].hand.push("Plains".into());
    seats[1].add("Mountain", 1);
    seats[1].hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    let battlefield = game.state.zones.battlefield_objects(PlayerId(0)).to_vec();
    let named = |name: &str| -> Vec<_> {
        battlefield
            .iter()
            .copied()
            .filter(|&id| game.state[id].name == name)
            .map(|id| game.state.permanent_of(id).unwrap())
            .collect()
    };
    match recipe.state.as_str() {
        "vivi-high-power-payment" => {
            let vivi = named("Vivi Ornitier")[0];
            game.state.permanents[vivi]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, recipe.size as i32);
        }
        "yshtola-end-steps-and-genji-combats" => {
            let glove = named("Genji Glove")[0];
            let ogre = battlefield
                .iter()
                .copied()
                .find(|&id| game.state[id].name == "Gray Ogre")
                .map(|id| game.state.live(id).unwrap())
                .unwrap();
            game.state.permanents[glove].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(ogre));
        }
        "blitzball-legendary-combat-and-realm-reborn" => {
            game.state.players[0].mana_pool.add(&Mana::parse("C"), None);
        }
        _ => {}
    }
    // Attacks in these fixtures never end the game.
    env.fixture_game_mut().state.players[1].life = 1000;
}

pub(super) fn checkpoints(recipe: &Recipe, root: &Env) -> Vec<(String, Env)> {
    let size = recipe.size;
    match recipe.state.as_str() {
        "vivi-high-power-payment" => {
            let combination = activate(root, "Vivi Ornitier", 0);
            assert!(combination.action_count().unwrap() > 1);
            vec![("combination".into(), combination)]
        }
        "yshtola-end-steps-and-genji-combats" => {
            let attack = combat(root, false).expect("the gloved Ogre attacks");
            let blink = until(root, |env| {
                env.fixture_game_mut().state.turn.current_step_kind() == StepKind::End
                    && env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            assert!(blink.action_count().unwrap() >= size + 2);
            vec![("attack".into(), attack), ("blink-target".into(), blink)]
        }
        "balthier-fran-vehicles-and-crew" => {
            let crew = activate(root, "Cargo Ship", 1);
            assert!(crew.action_count().unwrap() > 1);
            // Balthier and Fran crews one Vehicle; the rest stay vehicles.
            let mut crewed = crew.fork().unwrap();
            while crewed.action_space_kind() == Some(ActionSpaceKind::LookAndSelect) {
                let offered = actions(&mut crewed);
                let game = crewed.fixture_game_mut();
                let index = offered
                    .iter()
                    .position(|action| {
                        matches!(action, Action::SelectCard { object, .. }
                            if game.state[*object].name == "Balthier and Fran")
                    })
                    .unwrap_or(offered.len() - 1);
                crewed.step(index as i64).unwrap();
            }
            let attack = combat(&settle(crewed), false).expect("the crewed Vehicle attacks");
            vec![("crew".into(), crew), ("attack".into(), attack)]
        }
        "cargo-freya-restricted-mana-pricing" => {
            let equip = activate(root, "Genji Glove", 0);
            vec![("equip".into(), equip)]
        }
        "blitzball-legendary-combat-and-realm-reborn" => {
            let mut attack = combat(root, false).expect("legends attack");
            while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let index = super::first_action(&mut attack, "attack").unwrap_or(0);
                attack.step(index as i64).unwrap();
            }
            let postcombat = until(&attack, |env| {
                env.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
                    && env.action_space_kind() == Some(ActionSpaceKind::Priority)
                    && env.current_agent_index() == Some(0)
            });
            vec![("postcombat".into(), postcombat)]
        }
        _ => unreachable!(),
    }
}

/// The offer activating ability `ability` of a permanent named `name`.
fn offer(env: &mut Env, name: &str, ability: usize) -> Option<usize> {
    let offered = actions(env);
    let game = env.fixture_game_mut();
    offered.iter().position(|action| {
        matches!(action, Action::ActivateAbility { permanent, ability_index, .. }
            if *ability_index == ability
                && game.state[game.state.permanents[*permanent].as_ref().unwrap().object].name
                    == name)
    })
}

/// The decision after activating ability `ability` of a permanent named `name`.
fn activate(root: &Env, name: &str, ability: usize) -> Env {
    let mut env = root.fork().unwrap();
    let index = offer(&mut env, name, ability)
        .unwrap_or_else(|| panic!("{name} offers no ability {ability}"));
    env.step(index as i64).unwrap();
    env
}

/// Pass and take first continuations until `reached`, within this turn.
fn until(root: &Env, mut reached: impl FnMut(&mut Env) -> bool) -> Env {
    let mut env = root.fork().unwrap();
    for _ in 0..1024 {
        assert!(!env.is_game_over(), "game ended before the checkpoint");
        if reached(&mut env) {
            return env;
        }
        let next = super::first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("missed the checkpoint");
}
