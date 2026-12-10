//! Edge of Eternities third cohort: token copies, devour, chosen costs,
//! counter costs, total-bounded targets and exile-counting characteristics.
use super::{
    actions, advance_to, before_resolution, combat, first_action, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State, ZoneType,
};
use managym::{flow::decision::Decision, state::mana::Mana};

const MOONLIT: &str = "Moonlit Meditation";
const WORLDSIRE: &str = "Famished Worldsire";
const CHAPLAIN: &str = "Sunstar Chaplain";
const RAGOST: &str = "Ragost, Deft Gastronaut";
const GOYF: &str = "Cosmogoyf";

pub(super) const STATES: &[State] = &[
    State::sized(
        "eoe-moonlit-tokens",
        "Dragon Fodder beside an attached Moonlit Meditation and N Exalted Sunborns; order the replacements",
        &[1, 2, 4],
    ),
    State::new(
        "eoe-worldsire-devour",
        "Famished Worldsire devours N of N lands, then looks at 3N cards",
    ),
    State::new(
        "eoe-ragost-foods",
        "Ragost makes N mana artifacts Foods; every one can be tapped, eaten or sacrificed",
    ),
    State::new(
        "eoe-ragost-control",
        "The same N mana artifacts beside a Hill Giant",
    ),
    State::new(
        "eoe-weftwalking-hand",
        "Weftwalking offers N distinct creature spells for free beside their mana costs",
    ),
    State::new(
        "eoe-close-encounter",
        "Close Encounter chooses among N creatures and targets one of 2N",
    ),
    State::new(
        "eoe-chaplain-counters",
        "Sunstar Chaplain removes a counter from one of N creatures to tap one of N others",
    ),
    State::new(
        "eoe-scout-graveyard",
        "Scout for Survivors targets up to three of N graveyard creatures under a mana-value total",
    ),
    State::new(
        "eoe-cosmogoyf-exile",
        "N Cosmogoyfs count N exiled cards",
    ),
    State::new(
        "eoe-munitions-wipe",
        "Austere Command destroys N Munitions facing N distinct creatures; each trigger picks a target",
    ),
];

fn one_drops(n: usize) -> Vec<String> {
    hob::distinct_cards(n, |c| {
        c.types.is_creature()
            && c.supertypes.is_empty()
            && c.abilities.is_empty()
            && c.statics.is_empty()
            && c.replacement_effects.is_empty()
            && c.mana_cost
                .as_ref()
                .is_some_and(|m| m.x == 0 && m.mana_value == 1)
    })
}

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    let mut hand = |cards: &[&str]| own.hand.extend(cards.iter().map(|c| c.to_string()));
    match name {
        "eoe-moonlit-tokens" => {
            hand(&[MOONLIT, "Dragon Fodder"]);
            own.add("Exalted Sunborn", n);
        }
        "eoe-worldsire-devour" => {
            hand(&[WORLDSIRE]);
            own.cycle(&["Forest", "Island", "Swamp", "Mountain"], n);
            own.library_top = ["Forest", "Island", "Gray Ogre", "Swamp"]
                .iter()
                .cycle()
                .take(3 * n)
                .map(|c| c.to_string())
                .collect();
        }
        "eoe-ragost-foods" | "eoe-ragost-control" => {
            hand(&["Divination"]);
            own.add(
                if name == "eoe-ragost-foods" {
                    RAGOST
                } else {
                    "Hill Giant"
                },
                1,
            );
            own.add("Island", 1);
            own.cycle(&["Sol Ring", "Honored Heirloom", "Prophetic Prism"], n);
        }
        "eoe-weftwalking-hand" => {
            own.hand.extend(hob::vanilla_creatures(n));
            own.add("Weftwalking", 1);
            own.cycle(&["Forest", "Island", "Swamp", "Mountain"], 4);
        }
        "eoe-close-encounter" => {
            hand(&["Close Encounter"]);
            own.battlefield.extend(hob::vanilla_creatures(n));
            opponent.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-chaplain-counters" => {
            own.add(CHAPLAIN, 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
            opponent.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-scout-graveyard" => {
            hand(&["Scout for Survivors"]);
            own.graveyard = one_drops(n);
        }
        "eoe-cosmogoyf-exile" => {
            own.add(GOYF, n);
            own.graveyard = vec!["Gray Ogre".into(); n];
            opponent.add("Gray Ogre", n);
        }
        "eoe-munitions-wipe" => {
            hand(&["Austere Command"]);
            own.add("Weapons Manufacturing", 1);
            own.cycle(&["token.munitions"], n);
            opponent.battlefield.extend(hob::vanilla_creatures(n));
        }
        _ => unreachable!(),
    }
    opponent.add("Mountain", 1);
    opponent.hand.push("Lightning Bolt".into());
    own.hand.push("Plains".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    let pool = match recipe.state.as_str() {
        "eoe-moonlit-tokens" => "6RRRUUU",
        "eoe-worldsire-devour" => "5GGG",
        "eoe-close-encounter" => "1G",
        "eoe-chaplain-counters" | "eoe-scout-graveyard" => "2WW",
        "eoe-munitions-wipe" => "4WW",
        _ => "",
    };
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
    if recipe.state == "eoe-cosmogoyf-exile" {
        let cards = game
            .state
            .zones
            .zone_objects(ZoneType::Graveyard, PlayerId(0))
            .to_vec();
        for card in cards {
            game.move_object(card, ZoneType::Exile);
        }
    }
    let chaplain = recipe.state == "eoe-chaplain-counters";
    for p in game.state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
        if chaplain && p.controller == PlayerId(0) {
            p.change_counters(CounterKind::PlusOnePlusOne, 1);
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    let n = recipe.size;
    match recipe.state.as_str() {
        "eoe-moonlit-tokens" => {
            cast(&mut env, MOONLIT);
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                env.step(0).unwrap();
            }
            let mut env = settle(env);
            cast(&mut env, "Dragon Fodder");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut first = env;
            let pass = first_action(&mut first, "resolve").unwrap();
            first.step(pass as i64).unwrap();
            assert!(matches!(
                first
                    .fixture_game_mut()
                    .state
                    .suspended_decision
                    .as_ref()
                    .map(|s| &s.decision),
                Some(Decision::OrderReplacement { .. })
            ));
            points.push(("first-replacement".into(), first));
        }
        "eoe-worldsire-devour" => {
            cast(&mut env, WORLDSIRE);
            let mut env = advance_to(env, ActionSpaceKind::LookAndSelect);
            points.push(("first-devour".into(), env.fork().unwrap()));
            for _ in 1..n {
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
            points.push(("last-devour".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            let mut env = advance_to(env, ActionSpaceKind::LookAndSelect);
            points.push(("look".into(), env.fork().unwrap()));
            let lands = actions(&mut env)
                .iter()
                .filter(|a| matches!(a, Action::SelectCard { .. }))
                .count();
            assert!(lands > 1, "{lands} land offers");
        }
        "eoe-ragost-foods" | "eoe-ragost-control" => {
            cast(&mut env, "Divination");
            points.push(("payment".into(), env));
        }
        "eoe-weftwalking-hand" => {
            let free = actions(&mut env)
                .iter()
                .filter(|a| matches!(a, Action::CastSpell { .. }))
                .count();
            assert!(free > n / 2, "{free} spells offered of {n}");
            let index = first_action(&mut env, "cast").unwrap();
            env.step(index as i64).unwrap();
            points.push(("cast".into(), env));
        }
        "eoe-close-encounter" => {
            cast(&mut env, "Close Encounter");
            points.push(("target".into(), env.fork().unwrap()));
            let pick = first_action(&mut env, "choice").unwrap();
            env.step(pick as i64).unwrap();
            points.push(("chosen-cost".into(), env));
        }
        "eoe-chaplain-counters" => {
            let source = permanent(&mut env, CHAPLAIN);
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == source),
            );
            points.push(("target".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            points.push(("counter-cost".into(), env));
        }
        "eoe-scout-graveyard" => {
            cast(&mut env, "Scout for Survivors");
            for target in 1..=3 {
                points.push((format!("target-{target}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-cosmogoyf-exile" => points.push(("attack".into(), combat(&env, false).unwrap())),
        "eoe-munitions-wipe" => {
            cast(&mut env, "Austere Command");
            for mode in 0..2 {
                choose(
                    &mut env,
                    |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
                );
            }
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let env = reach_any(env);
            points.push(("triggers".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

/// Pass until the Munitions triggers ask for an order or a target.
fn reach_any(mut env: Env) -> Env {
    for _ in 0..8 {
        if env.action_space_kind() != Some(ActionSpaceKind::Priority) {
            return env;
        }
        let pass = first_action(&mut env, "resolve").unwrap();
        env.step(pass as i64).unwrap();
    }
    panic!("no Munitions trigger")
}

#[test]
fn reaches_eoe_third_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            let points = checkpoints(&super::build(&recipe), &recipe);
            assert!(points.len() > 1, "{} {size}", state.name);
            for (label, env) in points {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
