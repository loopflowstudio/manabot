//! Closing Spider-Man batch, measured at the choices that grow with each board.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State,
    StepKind, Target, ZoneType,
};
use managym::{
    flow::{
        cast_permission::{PlayGrant, PlayRoute},
        zones::TransformCause,
    },
    state::{
        game_object::AttackTarget,
        mana::Mana,
        permission::{PlayDuration, PlayTerms},
    },
};

const MILES: &str = "Miles Morales";
const IRON: &str = "Iron Spider, Stark Upgrade";
const MASCOT: &str = "Three Tree Mascot";
const GWENOM: &str = "Gwenom, Remorseless";
const WEB: &str = "Web of Life and Destiny";
const CAT: &str = "Black Cat, Cunning Thief";
const SUPERIOR: &str = "Superior Spider-Man";
const CARNAGE: &str = "Maximum Carnage";
const JACE: &str = "The Theorist, Jace Beleren";

pub(super) const STATES: &[State] = &[
    State::new("impostor-riot", "N nontoken Spider-Man Noirs hit a player under Impostor Syndrome and Spider-Verse beside two Spider-Punks; order the copies and choose riot"),
    State::new("ultimate-counters", "Ultimate Spider-Man attacks beside Iron Spider and N artifact changelings with two counter kinds; double the counters and pay Iron Spider's draw cost"),
    State::new("web-watch-convoke", "After Gwenom attacks, cast Web of Life and Destiny from the top beside Madame Web, N green creatures, N exile grants and one restricted Web Watch"),
    State::new("superior-black-cat", "Black Cat takes two of nine until N face-down cards are exiled; Superior Spider-Man chooses among 2N graveyard creatures"),
    State::new("kraven-friendly-wipe", "Day of Judgment kills Kraven and N friendly Craw Wurms together; no opponent died and no Kraven trigger is owed"),
    State::new("maximum-carnage-attack", "Resolve Maximum Carnage chapter I with N creatures per side, facing Jace and Dáin's active attack tax"),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opp] = seats;
    match name {
        "impostor-riot" => {
            own.add("Impostor Syndrome", 1);
            own.add("Spider-Verse", 1);
            own.add("Spider-Punk", 2);
            own.add("Spider-Man Noir", n);
        }
        "ultimate-counters" => {
            own.add(MILES, 1);
            own.add(IRON, 1);
            own.add(MASCOT, n);
            own.add("Plains", 2);
        }
        "web-watch-convoke" => {
            own.add(GWENOM, 1);
            own.add("Madame Web, Clairvoyant", 1);
            own.add("Interdimensional Web Watch", 1);
            own.add("Runeclaw Bear", n);
            own.add("Forest", 3);
            own.hand.extend(vec!["Shock".into(); n]);
            own.library_top = vec![WEB.into(); 2];
        }
        "superior-black-cat" => {
            own.hand.extend([CAT, SUPERIOR].map(String::from));
            own.graveyard = hob::vanilla_creatures(n);
            opp.graveyard = own.graveyard.clone();
            opp.library_top = hob::vanilla_creatures(9)
                .into_iter()
                .cycle()
                .take(72)
                .collect();
        }
        "kraven-friendly-wipe" => {
            own.add("Kraven the Hunter", 1);
            own.add("Craw Wurm", n);
            own.hand.push("Day of Judgment".into());
            own.add("Plains", 4);
        }
        "maximum-carnage-attack" => {
            own.hand.push(CARNAGE.into());
            own.add("Gray Ogre", n);
            opp.add("Gray Ogre", n);
            opp.add(JACE, 1);
            opp.add("Dáin, Lord of the Iron Hills", 1);
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.hand.push("Lightning Bolt".into());
        seat.add("Mountain", 1);
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    match recipe.state.as_str() {
        "impostor-riot" => {
            env.fixture_game_mut().state.players[1].life = 20 + 4 * recipe.size as i32;
        }
        "ultimate-counters" => {
            let miles = permanent(env, MILES);
            let game = env.fixture_game_mut();
            game.transform_permanent(miles, TransformCause::Instruction);
            for (ordinal, object) in game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .to_vec()
                .into_iter()
                .enumerate()
            {
                if game.state[object].name == MASCOT {
                    let id = game.state.permanent_of(object).unwrap();
                    let p = game.state.permanents[id].as_mut().unwrap();
                    p.change_counters(CounterKind::PlusOnePlusOne, 1);
                    p.change_counters(CounterKind::Fire, 1 + ordinal as i32);
                }
            }
        }
        "web-watch-convoke" => {
            let game = env.fixture_game_mut();
            let player = PlayerId(0);
            for id in game
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .to_vec()
            {
                if game.state[id].name == "Shock" {
                    let exiled = game.move_object(id, ZoneType::Exile);
                    game.state.cast_permissions.grant(PlayGrant::new(
                        exiled,
                        player,
                        PlayDuration::ThroughYourNextTurn,
                        PlayTerms::default(),
                    ));
                }
            }
        }
        "maximum-carnage-attack" => {
            let jace = permanent(env, JACE);
            let game = env.fixture_game_mut();
            game.state.permanents[jace]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Loyalty, 4);
            game.state.players[1].enduring_story = true;
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("4R"), None);
        }
        _ => {}
    }
}

// Distinguish the declared group from creatures retained to pay costs.
fn attack_with(root: &Env, name: &str) -> Env {
    let mut env = combat(root, false).expect("attack declaration");
    while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let offered = actions(&mut env);
        let game = env.fixture_game_mut();
        let attack = offered.iter().position(|action| match action {
            Action::DeclareAttacker {
                permanent,
                attack: Some(AttackTarget::Player(_)),
                ..
            } => {
                let object = game.permanent_object(*permanent).unwrap();
                game.state[object].name == name
            }
            _ => false,
        });
        let index = attack
            .or_else(|| {
                offered
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
            })
            .unwrap();
        env.step(index as i64).unwrap();
    }
    env
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "impostor-riot" => {
            let damage = until(
                attack_with(root, "Spider-Man Noir"),
                "unblocked damage",
                |e| {
                    let g = e.fixture_game_mut();
                    g.state.turn.current_step_kind() == StepKind::DeclareBlockers
                        && g.state.priority.consecutive_passes == 1
                },
            );
            let order = advance_to(
                follow(&damage, &[("damage", 0)]),
                ActionSpaceKind::OrderTriggers,
            );
            assert_eq!(order.action_count().unwrap(), n);
            let mut riot = advance_to(order.fork().unwrap(), ActionSpaceKind::Modal);
            let first = riot.fork().unwrap();
            choose(&mut riot, |a| {
                matches!(a, Action::ChooseMode { mode: 0, .. })
            });
            assert_eq!(riot.action_space_kind(), Some(ActionSpaceKind::Modal));
            vec![
                ("damage".into(), damage),
                ("order-copies".into(), order),
                ("first-riot".into(), first),
                ("second-riot".into(), riot),
            ]
        }
        "ultimate-counters" => {
            let iron = permanent(&mut env, IRON);
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == iron),
            );
            let pay = advance_to(env, ActionSpaceKind::LookAndSelect);
            assert_eq!(pay.action_count().unwrap(), n);
            let second = follow(&pay, &[("choice", 0)]);
            assert_eq!(second.action_count().unwrap(), n - 1);
            let resolution = before_resolution(attack_with(root, "Ultimate Spider-Man"), false);
            let mut doubled = settle(resolution.fork().unwrap());
            let game = doubled.fixture_game_mut();
            let changed = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| {
                    game.state[p.object].name == MASCOT
                        && p.counter_count(CounterKind::Fire) >= 2
                        && p.counter_count(CounterKind::Fire) % 2 == 0
                        && p.counter_count(CounterKind::PlusOnePlusOne) == 2
                })
                .count();
            assert_eq!(changed, n);
            vec![
                ("first-counter".into(), pay),
                ("second-counter".into(), second),
                ("resolution".into(), resolution),
            ]
        }
        "web-watch-convoke" => {
            let mut main = until(attack_with(root, GWENOM), "postcombat casting", |e| {
                e.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
                    && e.current_agent_index().unwrap() == 0
            });
            let game = main.fixture_game_mut();
            let top = *game
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0))
                .last()
                .unwrap();
            assert_eq!(game.state[top].name, WEB);
            let offered = actions(&mut main);
            let routes: Vec<_> = offered
                .iter()
                .enumerate()
                .filter(|(_, a)| matches!(a, Action::CastSpell { object, .. } if *object == top))
                .collect();
            assert_eq!(routes.len(), 2);
            let mut convoke = main.fork().unwrap();
            let madame = permanent(&mut convoke, "Madame Web, Clairvoyant");
            let source = convoke.fixture_game_mut().state.permanents[madame]
                .as_ref()
                .unwrap()
                .object;
            let (index, _) = routes
                .into_iter()
                .find(|(_, action)| match action {
                    Action::CastSpell {
                        route:
                            Some(PlayRoute::Static {
                                source: grantor, ..
                            }),
                        ..
                    } => *grantor == source,
                    _ => false,
                })
                .expect("Madame Web offers the normal mana cost");
            convoke.step(index as i64).unwrap();
            assert!(
                actions(&mut convoke)
                    .iter()
                    .any(|a| matches!(a, Action::WaterbendTap { .. })),
                "after casting Web: {:?}",
                actions(&mut convoke)
            );
            let payment = convoke;
            vec![("two-top-routes".into(), main), ("convoke".into(), payment)]
        }
        "superior-black-cat" => {
            let mut points = Vec::new();
            // Repeat the real ETB so the hidden slots have the same viewer grants
            // and knowledge history as a live game.
            for i in 0..n.div_ceil(2) {
                env.fixture_game_mut().state.players[0]
                    .mana_pool
                    .add(&Mana::parse("3BB"), None);
                env.scenario_refresh().unwrap();
                cast(&mut env, CAT);
                env = advance_to(env, ActionSpaceKind::LookAndSelect);
                if i == 0 {
                    points.push(("pick-two-of-nine".into(), env.fork().unwrap()));
                }
                for _ in 0..2 {
                    choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
                }
                env = settle(env);
                if i + 1 < n.div_ceil(2) {
                    let id = permanent(&mut env, CAT);
                    let game = env.fixture_game_mut();
                    let object = game.state.permanents[id].as_ref().unwrap().object;
                    game.move_object(object, ZoneType::Hand);
                }
            }
            env.fixture_game_mut().state.players[0]
                .mana_pool
                .add(&Mana::parse("2UB"), None);
            env.scenario_refresh().unwrap();
            cast(&mut env, SUPERIOR);
            let resolution = before_resolution(env, false);
            assert_eq!(resolution.current_agent_index().unwrap(), 1);
            let mut copies = advance_to(resolution.fork().unwrap(), ActionSpaceKind::ChooseTarget);
            let candidates = actions(&mut copies)
                .iter()
                .filter(|a| {
                    matches!(
                        a,
                        Action::ChooseTarget {
                            target: Target::GraveyardCard(_),
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(candidates, 2 * n);
            assert_eq!(
                copies
                    .fixture_game_mut()
                    .state
                    .cast_permissions
                    .face_down
                    .len(),
                2 * n.div_ceil(2)
            );
            points.extend([
                ("resolution".into(), resolution),
                ("graveyard-copy".into(), copies),
            ]);
            points
        }
        "kraven-friendly-wipe" => {
            cast(&mut env, "Day of Judgment");
            let resolution = before_resolution(env, false);
            let mut after = follow(&resolution, &[("resolve", 0)]);
            let game = after.fixture_game_mut();
            assert_eq!(
                game.state.zones.size(ZoneType::Graveyard, PlayerId(0)),
                n + 2
            );
            assert!(game.state.stack_objects.is_empty());
            vec![("resolution".into(), resolution)]
        }
        "maximum-carnage-attack" => {
            // In both forks the precombat pool empties on the way to combat.
            let mut ordinary = combat(root, false).expect("attack before chapter I");
            assert!(actions(&mut ordinary)
                .iter()
                .any(|a| matches!(a, Action::DeclareAttacker { attack: None, .. })));
            cast(&mut env, CARNAGE);
            env = settle(env);
            let mut attack = combat(&env, false).expect("taxed declaration");
            assert!(!actions(&mut attack)
                .iter()
                .any(|a| matches!(a, Action::DeclareAttacker { attack: None, .. })));
            assert!(actions(&mut attack).iter().any(|a| matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(AttackTarget::Permanent(_)),
                    ..
                }
            )));
            vec![
                ("without-chapter".into(), ordinary),
                ("attack".into(), attack),
            ]
        }
        _ => unreachable!(),
    }
}

#[test]
fn final_spider_man_boards_reach_their_decisions() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            for (label, env) in checkpoints(&super::build(&recipe), &recipe) {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} at {size}",
                    state.name
                );
            }
        }
    }
}
