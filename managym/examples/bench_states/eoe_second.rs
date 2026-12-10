//! Edge of Eternities second cohort: tap-X costs, chosen-tap mana, entry
//! doubling, token and counter multipliers, linked exile and draw instructions.
use super::{
    advance_to, before_resolution, combat, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, Action, ActionSpaceKind, CounterKind, Env, Recipe, Seat, State,
};
use managym::state::{mana::Mana, player::ManaPayment};

const FORGE: &str = "Secluded Starforge";
const ADAGIA: &str = "Adagia, Windswept Bastion";
const SERIEMA: &str = "The Seriema";
const STARCAGE: &str = "Pinnacle Starcage";

pub(super) const STATES: &[State] = &[
    State::new(
        "eoe-starforge-tap-x",
        "Secluded Starforge announces X among N artifacts that Mm'menon lets tap for mana",
    ),
    State::new(
        "eoe-pollinator-payment",
        "N Gene Pollinators beside N creatures pay a spell by tapping pairs; offers and search calls per offer each grow with N",
    ),
    State::new(
        "eoe-vote-out-convoke",
        "Vote Out convokes through N distinct two-color creatures",
    ),
    State::sized(
        "eoe-vocalist-entries",
        "N Starfield Vocalists repeat Haliya and Weftstalker for four Dogs entering together",
        &[2, 4, 8],
    ),
    State::sized(
        "eoe-sunborn-tokens",
        "N Exalted Sunborns make 2^(N+1) tokens",
        &[1, 2, 4],
    ),
    State::new(
        "eoe-loading-zone-counters",
        "N Loading Zones multiply the counters a Planet's station adds",
    ),
    State::new(
        "eoe-seriema-attack",
        "A charged Seriema beside N legendary creatures declares attackers",
    ),
    State::new(
        "eoe-adagia-copy",
        "A charged Adagia copies one of N entry-trigger artifacts",
    ),
    State::new(
        "eoe-starcage-exile",
        "Pinnacle Starcage exiles N tokens and N cards, then puts the cards into graveyards",
    ),
    State::new(
        "eoe-riddler-draws",
        "Divination's draw instruction beside N Quantum Riddlers",
    ),
    State::new(
        "eoe-riddler-control",
        "Divination's draw instruction beside N creatures that replace nothing",
    ),
];

fn two_color(n: usize) -> Vec<String> {
    hob::distinct_cards(n, |c| {
        c.types.is_creature()
            && c.color_bits().count_ones() == 2
            && c.supertypes.is_empty()
            && c.replacement_effects.is_empty()
            && c.mana_assists.is_empty()
            && c.statics.is_empty()
            && c.activated_abilities.is_empty()
    })
}

fn legends(n: usize) -> Vec<String> {
    hob::distinct_cards(n, |c| {
        c.types.is_creature()
            && !c.supertypes.is_empty()
            && c.abilities.is_empty()
            && c.statics.is_empty()
            && c.replacement_effects.is_empty()
            && c.activated_abilities.is_empty()
    })
}

fn small_creatures(n: usize) -> Vec<String> {
    hob::distinct_cards(n, |c| {
        c.types.is_creature()
            && c.abilities.is_empty()
            && c.statics.is_empty()
            && c.replacement_effects.is_empty()
            && c.mana_cost
                .as_ref()
                .is_some_and(|m| m.x == 0 && m.mana_value <= 2)
    })
}

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "eoe-starforge-tap-x" => {
            own.add(FORGE, 1);
            own.add("Mm'menon, the Right Hand", 1);
            own.add("Island", 2);
            own.add("Hullcarver", n);
        }
        "eoe-pollinator-payment" => {
            own.add("Gene Pollinator", n);
            own.battlefield.extend(hob::vanilla_creatures(n));
            own.hand.push("Divination".into());
        }
        "eoe-vote-out-convoke" => {
            own.battlefield.extend(two_color(n));
            own.hand.push("Vote Out".into());
            opponent.add("Gray Ogre", 2);
        }
        "eoe-vocalist-entries" => {
            own.add("Starfield Vocalist", n);
            own.add("Haliya, Guided by Light", 1);
            own.add("Weftstalker Ardent", 1);
            own.hand.push("Release the Dogs".into());
        }
        "eoe-sunborn-tokens" => {
            own.add("Exalted Sunborn", n);
            own.hand.push("Dragon Fodder".into());
        }
        "eoe-loading-zone-counters" => {
            own.add("Loading Zone", n);
            own.add(ADAGIA, 1);
            own.add("Gray Ogre", 2);
        }
        "eoe-seriema-attack" => {
            own.add(SERIEMA, 1);
            own.battlefield.extend(legends(n));
        }
        "eoe-adagia-copy" => {
            own.add(ADAGIA, 1);
            own.add("Wedgelight Rammer", n);
        }
        "eoe-starcage-exile" => {
            own.cycle(&["token.robot_2_2"], n);
            opponent.battlefield.extend(small_creatures(n));
            own.hand.push(STARCAGE.into());
        }
        "eoe-riddler-draws" => {
            own.add("Quantum Riddler", n);
            own.hand.push("Divination".into());
        }
        "eoe-riddler-control" => {
            own.add("Gray Ogre", n);
            own.hand.push("Divination".into());
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let pool = match recipe.state.as_str() {
        "eoe-starforge-tap-x" | "eoe-pollinator-payment" | "eoe-vote-out-convoke" => "",
        "eoe-starcage-exile" => "WWWWWWWWWWWWWWWW",
        _ => "4WWUURR",
    };
    let game = env.fixture_game_mut();
    if !pool.is_empty() || recipe.state == "eoe-starforge-tap-x" {
        game.mana_payment = [ManaPayment::Auto; 2];
    }
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
    let state = &mut *game.state;
    for p in state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
        let charge = match state.objects[p.object.slot()].name.as_str() {
            ADAGIA if recipe.state == "eoe-adagia-copy" => 12,
            SERIEMA => 7,
            _ => 0,
        };
        if charge > 0 {
            p.change_counters(CounterKind::Charge, charge);
        }
    }
}

fn activate(env: &mut Env, name: &str, ability: usize) {
    let source = permanent(env, name);
    choose(
        env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index, .. } if *permanent == source && *ability_index == ability),
    );
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "eoe-starforge-tap-x" => {
            activate(&mut env, FORGE, 1);
            points.push(("announce-x".into(), env.fork().unwrap()));
            let half = recipe.size / 2;
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == half),
            );
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                env.step(0).unwrap();
            }
            points.push(("tap-choice".into(), env));
        }
        "eoe-pollinator-payment" => {
            cast(&mut env, "Divination");
            points.push(("payment".into(), env));
        }
        "eoe-vote-out-convoke" => {
            cast(&mut env, "Vote Out");
            points.push(("cast-target".into(), env.fork().unwrap()));
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                env.step(0).unwrap();
            }
            points.push(("payment".into(), env));
        }
        "eoe-vocalist-entries" => {
            cast(&mut env, "Release the Dogs");
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-sunborn-tokens" => {
            cast(&mut env, "Dragon Fodder");
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-loading-zone-counters" => {
            activate(&mut env, ADAGIA, 1);
            if env.action_space_kind() != Some(ActionSpaceKind::Priority) {
                env.step(0).unwrap();
            }
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-seriema-attack" => points.push(("attack".into(), combat(&env, false).unwrap())),
        "eoe-adagia-copy" => {
            let source = permanent(&mut env, ADAGIA);
            let last = super::actions(&mut env)
                .iter()
                .rposition(
                    |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == source),
                )
                .expect("Adagia's copy ability is offered");
            env.step(last as i64).unwrap();
            let mut env = advance_to(env, ActionSpaceKind::ChooseTarget);
            points.push(("target".into(), env.fork().unwrap()));
            env.step(0).unwrap();
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-starcage-exile" => {
            cast(&mut env, STARCAGE);
            let mut env = before_resolution(env, false);
            // The spell resolves; its trigger is the resolution measured.
            choose(&mut env, |a| matches!(a, Action::PassPriority { .. }));
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut caged = settle(env);
            activate(&mut caged, STARCAGE, 0);
            points.push(("resolution-wipe".into(), before_resolution(caged, false)));
        }
        "eoe-riddler-draws" | "eoe-riddler-control" => {
            cast(&mut env, "Divination");
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        _ => unreachable!(),
    }
    points
}

#[test]
fn reaches_eoe_second_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            let points = checkpoints(&super::build(&recipe), &recipe);
            assert!(points.len() > 1, "{} {size}", state.name);
            for (label, env) in points {
                assert!(
                    env.action_count().unwrap() > 0,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
