//! MSH turn history, copy fanout, bounded selections and cast windows.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State, Target,
};
use managym::state::mana::Mana;

const PHOTON: &str = "Photon Blast Barrage";
const INCURSION: &str = "Multiversal Incursion";
const CUBE: &str = "Cosmic Cube";
const DOOM: &str = "Doom Reigns Supreme";
const HAWKEYE: &str = "Hawkeye, Master Marksman";

pub(super) const STATES: &[State] = &[
    State::new(
        "avengers-turn-history",
        "N tapped attackers with counters and entry records under Kid Loki, Captain America and Iron Man; matched clone without entry records",
    ),
    State::new(
        "ordinary-entry-history",
        "N Gray Ogres enter with no MSH cards; isolate entry records in otherwise identical forks",
    ),
    State::new(
        "photon-barrage-targets",
        "Six Photon Blast Barrage copies with N distinct creature targets",
    ),
    State::sized(
        "photon-barrage-copies",
        "Photon Blast Barrage for X=N, retargeting N times among a fixed twelve creatures",
        &[3, 6, 10],
    ),
    State::new(
        "multiversal-entry",
        "Multiversal Incursion copies N creatures including a legend beside Impact Tremors",
    ),
    State::sized(
        "heroic-feast-targets",
        "Dawnglow Infusion gains N life under Heroic Feast with N distinct targets",
        &[4, 8, 12],
    ),
    State::sized(
        "cosmic-cube-window",
        "Cosmic Cube looks at six, with N castable spells and a modal face (1..6)",
        &[1, 2, 3, 4, 5, 6],
    ),
    State::sized(
        "doom-cast-window",
        "Doom Reigns Supreme exiles five with N castable spells (1..5) and offers two casts",
        &[1, 2, 3, 4, 5],
    ),
    State::new(
        "hawkeye-payment",
        "Hawkeye attacks beside N lands (N >= 3) and chooses the maximum three payments",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opp] = seats;
    match name {
        "avengers-turn-history" => {
            for observer in [
                "Kid Loki",
                "Captain America, Living Legend",
                "Iron Man, Master of Machines",
            ] {
                own.add(observer, 1);
            }
            own.add("Brave Brawler", n);
            own.hand.push("Avengers Assemble!".into());
        }
        "ordinary-entry-history" => {
            own.entered = vec!["Gray Ogre".into(); n];
        }
        "photon-barrage-copies" | "photon-barrage-targets" => {
            own.hand.push(PHOTON.into());
            let targets = if name == "photon-barrage-targets" {
                n
            } else {
                12
            };
            opp.battlefield.extend(hob::vanilla_creatures(targets));
        }
        "multiversal-entry" => {
            own.add("Hulkling, Burgeoning Bruiser", 1);
            own.add("Gray Ogre", n - 1);
            own.add("Impact Tremors", 1);
            own.hand.push(INCURSION.into());
        }
        "heroic-feast-targets" => {
            own.add("Heroic Feast", 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
            own.hand.push("Dawnglow Infusion".into());
        }
        "cosmic-cube-window" | "doom-cast-window" => {
            let cube = name == "cosmic-cube-window";
            let limit = if cube { 6 } else { 5 };
            assert!(n <= limit);
            let library = if cube {
                own.add(CUBE, 1);
                own.add("Craw Wurm", 1);
                &mut own.library_top
            } else {
                own.add(DOOM, 1);
                own.hand.push("Serpent Specialist".into());
                &mut opp.library_top
            };
            let spells = [
                "Jennifer Walters",
                "Gray Ogre",
                "Runeclaw Bear",
                "Lightning Bolt",
                "Wind Drake",
                "Hill Giant",
            ];
            library.extend(spells[..n].iter().map(|s| s.to_string()));
            library.extend(std::iter::repeat_n("Forest".into(), limit - n));
        }
        "hawkeye-payment" => {
            own.add(HAWKEYE, 1);
            assert!(n >= 3, "Hawkeye needs at least three lands");
            own.cycle(&["Mountain", "Island", "Plains", "Swamp", "Forest"], n - 1);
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
    let pool = match recipe.state.as_str() {
        "avengers-turn-history" => {
            let game = env.fixture_game_mut();
            let state = &mut *game.state;
            state.turn.entered_this_turn.clear();
            for p in state.permanents.iter_mut().flatten() {
                if state.objects[p.object.slot()].name == "Brave Brawler" {
                    p.tap();
                    p.change_counters(CounterKind::PlusOnePlusOne, 1);
                    state.turn.entered_this_turn.push((p.object, PlayerId(0)));
                    state.turn.record_attack(p.object);
                    state.turn.record_counter_put(
                        p.object,
                        PlayerId(0),
                        CounterKind::PlusOnePlusOne,
                    );
                }
            }
            assert_eq!(state.turn.entered_this_turn.len(), n);
            "3W".into()
        }
        "doom-cast-window" => {
            let plan = permanent(env, DOOM);
            env.fixture_game_mut().state.permanents[plan]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Plan, 4);
            "G".into()
        }
        "heroic-feast-targets" => format!("{n}G"),
        "photon-barrage-copies" => format!("{n}RR"),
        "photon-barrage-targets" => "6RR".into(),
        "multiversal-entry" => "5UU".into(),
        _ => return,
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
}

fn attack(root: &Env) -> Env {
    let mut env = combat(root, false).unwrap();
    choose(&mut env, |a| {
        matches!(
            a,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        )
    });
    env
}

fn mode(env: &mut Env, value: usize) {
    choose(
        env,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == value),
    );
}

fn target_creature(env: &mut Env) {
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

fn window_width(env: &mut Env) -> usize {
    actions(env)
        .iter()
        .filter(|a| matches!(a, Action::SelectCard { .. }))
        .count()
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    let mut points = vec![];
    match recipe.state.as_str() {
        "avengers-turn-history" | "ordinary-entry-history" => {
            for (keep, label) in [
                (true, "with-entry-history"),
                (false, "without-entry-history"),
            ] {
                let mut fork = root.fork().unwrap();
                let records = &mut fork.fixture_game_mut().state.turn.entered_this_turn;
                assert_eq!(records.len(), n);
                if !keep {
                    records.clear();
                }
                fork.scenario_refresh().unwrap();
                points.push((label.into(), fork));
            }
        }
        "photon-barrage-copies" | "photon-barrage-targets" => {
            let copies = if recipe.state == "photon-barrage-copies" {
                n
            } else {
                6
            };
            cast(&mut env, PHOTON);
            mode(&mut env, copies);
            target_creature(&mut env);
            for i in 0..copies {
                env = advance_to(env, ActionSpaceKind::ChooseTarget);
                points.push((format!("retarget-{}", i + 1), env.fork().unwrap()));
                target_creature(&mut env);
            }
            assert_eq!(env.fixture_game_mut().state.stack_objects.len(), copies + 1);
        }
        "multiversal-entry" => {
            cast(&mut env, INCURSION);
            let pass = before_resolution(env, false);
            let mut after = follow(&pass, &[("resolve", 0)]);
            assert_eq!(
                hob::battlefield_named(&mut after, 0, "Gray Ogre"),
                2 * (n - 1)
            );
            assert_eq!(hob::battlefield_named(&mut after, 0, "Hulkling"), 2);
            points.push(("resolution-entry".into(), pass));
        }
        "heroic-feast-targets" => {
            cast(&mut env, "Dawnglow Infusion");
            mode(&mut env, n);
            let pass = before_resolution(env, false);
            env = follow(&pass, &[("resolve", 0)]);
            points.push(("resolution".into(), pass));
            for i in 0..n {
                assert_eq!(
                    actions(&mut env)
                        .iter()
                        .filter(|a| matches!(a, Action::ChooseTarget { .. }))
                        .count(),
                    n - i
                );
                points.push((format!("pick-{}", i + 1), env.fork().unwrap()));
                target_creature(&mut env);
            }
        }
        "cosmic-cube-window" | "doom-cast-window" => {
            let cube = recipe.state == "cosmic-cube-window";
            if cube {
                env = attack(root);
            } else {
                cast(&mut env, "Serpent Specialist");
            }
            let turn = env.fixture_game_mut().state.turn.turn_number;
            let window = loop {
                assert_eq!(env.fixture_game_mut().state.turn.turn_number, turn);
                let prior = env.fork().unwrap();
                let next = super::first_action(&mut env, "resolve").unwrap_or(0);
                env.step(next as i64).unwrap();
                if env.action_space_kind() == Some(ActionSpaceKind::LookAndSelect) {
                    break prior;
                }
            };
            assert_eq!(window.action_space_kind(), Some(ActionSpaceKind::Priority));
            points.push(("resolution".into(), window));
            assert_eq!(window_width(&mut env), n);
            points.push(("first-cast".into(), env.fork().unwrap()));
            if !cube && n > 1 {
                let offered = actions(&mut env);
                let game = env.fixture_game_mut();
                let pick = offered.iter().position(|a| matches!(a, Action::SelectCard {object, ..} if game.state[*object].name == "Gray Ogre")).unwrap();
                env.step(pick as i64).unwrap();
                assert_eq!(window_width(&mut env), n - 1);
                points.push(("second-cast".into(), env));
            }
        }
        "hawkeye-payment" => {
            env = advance_to(attack(root), ActionSpaceKind::Modal);
            let payable: Vec<_> = actions(&mut env)
                .into_iter()
                .filter_map(|a| match a {
                    Action::ChooseMode { mode, .. } => Some(mode),
                    _ => None,
                })
                .collect();
            assert_eq!(payable, [1, 2, 3]);
            points.push(("choose-x".into(), env.fork().unwrap()));
            mode(&mut env, 3);
            points.push(("pay-three".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
            env = advance_to(env, ActionSpaceKind::Modal);
            points.push(("reflexive-modes".into(), env));
        }
        _ => unreachable!(),
    }
    points
}
