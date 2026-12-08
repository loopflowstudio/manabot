//! Decisions from the final Marvel Super Heroes main-set cards.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, Action, ActionSpaceKind, AttachmentTarget, CounterKind, Env, PlayerId, Recipe, Seat,
    State, Target,
};
use managym::state::{
    mana::{Color, Mana},
    player::ManaPayment,
};

const WORLDS: &str = "Worlds Within Worlds";
const ZEMO: &str = "Baron Helmut Zemo";
const ANT: &str = "The Astonishing Ant-Man";
const SERUM: &str = "Super-Soldier Serum";
const ULTRON: &str = "Ultron, Artificial Malevolence";
const SPEEDBALL: &str = "Speedball, New Warrior";
const MARVEL: &str = "Ms. Marvel, Kamala Khan";
const ARMOR: &str = "Iron Man Armor";
const KLAW: &str = "Klaw, Sonic Subjugator";
const WAR: &str = "The Super Hero Civil War";
const NAMOR: &str = "Namor the Sub-Mariner";
const ZODIARK: &str = "Zodiark, Umbral God";
const HAMMER: &str = "Colossus Hammer";

pub(super) const STATES: &[State] = &[
    State::new("worlds-within-worlds", "Exile N Gray Ogres and select N creatures from each hand for the exchange"),
    State::new("zemo-boast", "Select three five-symbol Zodiarks and N distinct black creatures for the three-cast window"),
    State::new("ant-man-counters", "Choose among 0..=N counters and resolve the activation for N Insects"),
    State::new("serum-equipment", "Attack with the enchanted creature, target N Equipment and attach them"),
    State::new("ultron-copies", "Pay for N consecutive artifact entries with one Doubling Season, retaining the animated copies"),
    State::new("speedball-retarget", "Change both targets of Appeal to Eirdu among N other creatures"),
    State::new("marvel-armor-grants", "N animated Iron Man Armors alongside N hand-size grants on Ms. Marvel"),
    State::new("klaw-reveal", "Choose half of N cards from the opposing hand and discard from the revealed half"),
    State::new("civil-war-targets", "Choose two of N three-mana creatures for Civil War chapter I"),
    State::new("namor-merfolk", "Resolve Namor's trigger from a double-blue spell with N other Merfolk"),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opp] = seats;
    match name {
        "worlds-within-worlds" => {
            seat.hand.push(WORLDS.into());
            seat.add("Gray Ogre", n.div_ceil(2));
            opp.add("Gray Ogre", n / 2);
            for player in [seat, opp] {
                player.hand.extend(hob::vanilla_creatures(n));
            }
        }
        "zemo-boast" => {
            seat.add(ZEMO, 1);
            seat.graveyard = vec![ZODIARK.into(); 3];
            seat.graveyard.extend(hob::distinct_cards(n, |c| {
                c.types.is_creature() && c.colors().contains(&Color::Black) && c.name != ZODIARK
            }));
        }
        "ant-man-counters" => seat.add(ANT, 1),
        "serum-equipment" => {
            seat.add("Gray Ogre", 1);
            seat.add(SERUM, 1);
            seat.add(HAMMER, n);
        }
        "ultron-copies" => {
            seat.add(ULTRON, 1);
            seat.add("Doubling Season", 1);
            seat.hand = vec![HAMMER.into(); n];
        }
        "speedball-retarget" => {
            seat.add(SPEEDBALL, 1);
            seat.hand.push("Appeal to Eirdu".into());
            opp.add("Gray Ogre", n);
        }
        "marvel-armor-grants" => {
            seat.add(MARVEL, 1);
            seat.add(ARMOR, n);
            seat.hand = vec!["Giant Growth".into(); n];
            seat.hand.extend(hob::vanilla_creatures(n));
        }
        "klaw-reveal" => {
            seat.hand.push(KLAW.into());
            seat.graveyard = vec!["Gray Ogre".into(); n.div_ceil(2) - 1];
            // The shared response spell is the last card in this hand.
            opp.hand.extend(hob::vanilla_creatures(n - 1));
        }
        "civil-war-targets" => {
            seat.hand.push(WAR.into());
            opp.add("Gray Ogre", n);
        }
        "namor-merfolk" => {
            seat.add(NAMOR, 1);
            seat.cycle(&["token.merfolk_1_1_u"], n);
            seat.hand.push("Arcane Epiphany".into());
        }
        _ => unreachable!(),
    }
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let n = recipe.size;
    let game = env.fixture_game_mut();
    game.mana_payment[0] = ManaPayment::Auto;
    // Keep repeated board targets distinct through interchangeable action grouping.
    let state = &mut *game.state;
    for (i, p) in state.permanents.iter_mut().flatten().enumerate() {
        if matches!(
            state.objects[p.object.slot()].name.as_str(),
            HAMMER | "Gray Ogre" | ARMOR
        ) {
            p.change_counters(CounterKind::PlusOnePlusOne, i as i32 + 1);
        }
    }
    let pool = match recipe.state.as_str() {
        "ant-man-counters" => {
            let id = permanent(env, ANT);
            env.fixture_game_mut().state.permanents[id]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, n as i32);
            "2G".to_string()
        }
        "zemo-boast" => {
            let id = permanent(env, ZEMO);
            let game = env.fixture_game_mut();
            let object = game.state.permanents[id].as_ref().unwrap().object;
            game.state.turn.record_attack(object);
            return;
        }
        "serum-equipment" => {
            let ogre = permanent(env, "Gray Ogre");
            let serum = permanent(env, SERUM);
            let game = env.fixture_game_mut();
            let host = game.state.permanents[ogre].as_ref().unwrap().object;
            game.state.permanents[serum].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(game.state.live(host).unwrap()));
            return;
        }
        "worlds-within-worlds" => "5GU".into(),
        "ultron-copies" => (3 * n).to_string(),
        "speedball-retarget" => "3W".into(),
        "marvel-armor-grants" => "G".repeat(3 * n),
        "klaw-reveal" => "2B".into(),
        "civil-war-targets" => "3RW".into(),
        "namor-merfolk" => "3UU".into(),
        _ => unreachable!(),
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
}

fn select_zodiark(env: &mut Env) {
    let offered = actions(env);
    let game = env.fixture_game_mut();
    let index = offered
        .iter()
        .position(|a| {
            matches!(
                a, Action::SelectCard { object, .. } if game.state[*object].name == ZODIARK
            )
        })
        .unwrap();
    env.step(index as i64).unwrap();
}

fn select(env: &mut Env) {
    choose(env, |a| matches!(a, Action::SelectCard { .. }));
}
fn target_permanent(env: &mut Env) {
    choose(env, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::Permanent(_),
                ..
            }
        )
    });
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut save = |name: &str, e: &Env| points.push((name.into(), e.fork().unwrap()));
    match recipe.state.as_str() {
        "worlds-within-worlds" => {
            cast(&mut env, WORLDS);
            env = before_resolution(env, false);
            save("exile-board", &env);
            env = follow(&env, &[("resolve", 0)]);
            for i in 0..2 * n {
                if i == 0 || i == 2 * n - 1 {
                    save(if i == 0 { "first-hand" } else { "commit-batch" }, &env);
                }
                select(&mut env);
            }
        }
        "zemo-boast" => {
            hob::choose_named(&mut env, ZEMO);
            // Reach the optional part of the cost with every other card still offered.
            save("first-exile", &env);
            for _ in 0..3 {
                select_zodiark(&mut env);
            }
            for i in 0..n {
                if i == n / 2 {
                    save("half-reserved", &env);
                }
                select(&mut env);
            }
            if actions(&mut env)
                .iter()
                .any(|a| matches!(a, Action::PayCost { .. }))
            {
                choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
            }
            env = before_resolution(env, false);
            save("make-copies", &env);
            env = follow(&env, &[("resolve", 0)]);
            save("cast-copy", &env);
            select_zodiark(&mut env);
            select_zodiark(&mut env);
            save("third-copy", &env);
            select_zodiark(&mut env);
            assert!(!actions(&mut env)
                .iter()
                .any(|a| matches!(a, Action::SelectCard { .. })));
        }
        "ant-man-counters" => {
            hob::choose_named(&mut env, ANT);
            save("choose-count", &env);
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
            );
            env = before_resolution(env, false);
            save("create-insects", &env);
            let mut after = settle(env);
            assert_eq!(hob::battlefield_named(&mut after, 0, "Insect Token"), n);
        }
        "serum-equipment" => {
            env = combat(&env, false).unwrap();
            env = follow(&env, &[("attack", 0)]);
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            save("equipment-targets", &env);
            for _ in 0..n {
                target_permanent(&mut env);
            }
            env = before_resolution(env, false);
            save("attach-equipment", &env);
        }
        "ultron-copies" => {
            for i in 0..n {
                cast(&mut env, HAMMER);
                env = advance_to(env, ActionSpaceKind::PayOrNot);
                if i == n - 1 {
                    save("pay-for-last-copy", &env);
                }
                choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
                env = settle(env);
            }
            assert_eq!(hob::battlefield_named(&mut env, 0, HAMMER), 3 * n);
            save("animated-copies", &env);
        }
        "speedball-retarget" => {
            cast(&mut env, "Appeal to Eirdu");
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            let hero = permanent(&mut env, SPEEDBALL);
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == hero),
            );
            target_permanent(&mut env);
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            save("retarget-first", &env);
            choose(&mut env, |a| matches!(a, Action::Decline { .. }));
            save("retarget-second", &env);
        }
        "marvel-armor-grants" => {
            let hero = permanent(&mut env, MARVEL);
            let g = env.fixture_game_mut();
            let armor: Vec<_> = g
                .state
                .permanents
                .iter()
                .flatten()
                .filter_map(|p| {
                    (g.state[p.object].name == ARMOR)
                        .then(|| g.state.permanent_of(p.object).unwrap())
                })
                .collect();
            for id in armor {
                choose(
                    &mut env,
                    |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == id),
                );
                env = settle(env);
                cast(&mut env, "Giant Growth");
                choose(
                    &mut env,
                    |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == hero),
                );
                env = settle(env);
            }
            let grants = env
                .fixture_game_mut()
                .state
                .effects
                .iter()
                .filter(|e| {
                    matches!(
                        e.modification,
                        managym::state::effect::Modification::GrantStatic(_)
                    )
                })
                .count();
            assert_eq!(grants, 2 * n);
            save("stacked-grants", &env);
        }
        "klaw-reveal" => {
            cast(&mut env, KLAW);
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            choose(&mut env, |a| {
                matches!(
                    a,
                    Action::ChooseTarget {
                        target: Target::Player(PlayerId(1)),
                        ..
                    }
                )
            });
            env = advance_to(env, ActionSpaceKind::LookAndSelect);
            for i in 0..n.div_ceil(2) {
                if i == 0 || i + 1 == n.div_ceil(2) {
                    save(
                        if i == 0 {
                            "choose-reveal"
                        } else {
                            "finish-reveal"
                        },
                        &env,
                    );
                }
                select(&mut env);
            }
            save("choose-discard", &env);
        }
        "civil-war-targets" => {
            cast(&mut env, WAR);
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            save("first-target", &env);
            target_permanent(&mut env);
            save("second-target", &env);
            target_permanent(&mut env);
            env = before_resolution(env, false);
            save("gain-control", &env);
        }
        "namor-merfolk" => {
            cast(&mut env, "Arcane Epiphany");

            env = super::until(env, "Namor trigger resolution", |e| {
                let g = e.fixture_game_mut();
                g.state.stack_objects.len() == 2 && g.state.priority.consecutive_passes == 1
            });
            save("make-merfolk", &env);
            env = follow(&env, &[("resolve", 0)]);
            assert_eq!(hob::battlefield_named(&mut env, 0, "Merfolk Token"), n + 2);
        }
        _ => unreachable!(),
    }
    points
}
