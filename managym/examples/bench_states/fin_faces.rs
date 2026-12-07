//! FIN transforming cards, chapter abilities and copies.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob, reach, settle, Action,
    ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, StepKind, Target, ZoneType,
};
use managym::{
    flow::{decision::Decision, zones::TransformCause},
    state::{game_object::ObjectKind, mana::Mana},
};

pub(super) const STATES: &[(&str, &str)] = &[
    ("gogo-ping-copies", "Gogo copies a Firebrand ping N times beside N Islands, N floating mana and N opposing creatures"),
    ("phoenix-graveyard-targets", "Phoenix chapter III selects among N distinct three-mana creatures in the graveyard under a total mana value cap"),
    ("sin-land-copies", "Sin attacks with N lands and no other cards in its graveyard"),
    ("esper-terra-saga-copies", "Anointed Processions multiply Esper Terra's copy of Summon: Anima to N Sagas (power of two); add two lore to each and sacrifice at end step"),
    ("knights-of-round-combat", "Summon: Knights of Round attacks beside N interchangeable Knight tokens"),
    ("kefka-hand-choices", "Kefka attacks with N cards in each hand; both players choose before discarding"),
    ("sephiroth-emblem-deaths", "Transformed Sephiroth attacks with N sacrifice candidates and two Sephiroth emblems"),
    ("bahamut-mega-flare", "Summon: Bahamut resolves chapter IV beside N Gray Ogres"),
    ("clive-red-devotion", "Clive discards a card and draws for N Gray Ogres and its own two red symbols"),
    ("firion-equipment-copies", "Firion copies N Colossus Hammers; only the copies can equip for six mana, then expire at upkeep"),
];

pub(super) fn contains(name: &str) -> bool {
    STATES.iter().any(|&(state, _)| state == name)
}

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    for player in [&mut *seat, &mut *opponent] {
        player.hand.push("Lightning Bolt".into());
        player.add("Mountain", 1);
    }
    match name {
        "gogo-ping-copies" => {
            seat.add("Gogo, Master of Mimicry", 1);
            seat.add("Fanatical Firebrand", 1);
            seat.add("Island", size);
            opponent.battlefield.extend(hob::vanilla_creatures(size));
        }
        "phoenix-graveyard-targets" => {
            seat.add("Joshua, Phoenix's Dominant", 1);
            seat.graveyard = hob::distinct_cards(size, |card| {
                card.types.is_creature()
                    && card.mana_cost.as_ref().is_some_and(|c| c.mana_value == 3)
            });
        }
        "sin-land-copies" => {
            seat.add("Sin, Spira's Punishment", 1);
            seat.graveyard = vec!["Forest".into(); size];
        }
        "esper-terra-saga-copies" => {
            assert!(size.is_power_of_two());
            seat.add("Terra, Magical Adept", 1);
            seat.add("Summon: Anima", 1);
            seat.add("Anointed Procession", size.ilog2() as usize);
            seat.library_top = vec!["Island".into(); 3 * size];
        }
        "knights-of-round-combat" => {
            seat.add("Summon: Knights of Round", 1);
            seat.cycle(&["token.knight_2_2_w"], size);
        }
        "kefka-hand-choices" => {
            seat.add("Kefka, Court Mage", 1);
            let hand = hob::vanilla_creatures(size - 1);
            seat.hand.extend(hand.iter().cloned());
            opponent.hand.extend(hand);
        }
        "sephiroth-emblem-deaths" => {
            seat.add("Sephiroth, Fabled SOLDIER", 1);
            seat.battlefield.extend(hob::vanilla_creatures(size));
        }
        "bahamut-mega-flare" => {
            seat.add("Summon: Bahamut", 1);
            seat.add("Gray Ogre", size);
        }
        "clive-red-devotion" => {
            seat.hand.insert(0, "Clive, Ifrit's Dominant".into());
            seat.add("Gray Ogre", size);
        }
        "firion-equipment-copies" => {
            seat.add("Firion, Wild Rose Warrior", 1);
            seat.add("Gray Ogre", 1);
            seat.hand
                .splice(0..0, std::iter::repeat_n("Colossus Hammer".into(), size));
        }
        _ => unreachable!(),
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    game.state.players[0].life = 1000;
    game.state.players[1].life = 1000;
    let size = recipe.size;
    let named = |name| {
        game.state
            .zones
            .battlefield_objects(PlayerId(0))
            .iter()
            .find(|&&id| game.state[id].name == name)
            .and_then(|&id| game.state.permanent_of(id))
            .expect("named permanent on the prepared board")
    };
    let pool = match recipe.state.as_str() {
        "gogo-ping-copies" => size.to_string(),
        "esper-terra-saga-copies" => "4RG".into(),
        "clive-red-devotion" => "4RR".into(),
        "firion-equipment-copies" => (size + 6).to_string(),
        "phoenix-graveyard-targets" => {
            let permanent = named("Joshua, Phoenix's Dominant");
            game.transform_permanent(permanent, TransformCause::Instruction);
            game.state.permanents[permanent]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Lore, 2);
            return;
        }
        "bahamut-mega-flare" => {
            let permanent = named("Summon: Bahamut");
            game.state.permanents[permanent]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Lore, 3);
            return;
        }
        "sephiroth-emblem-deaths" => {
            let permanent = named("Sephiroth, Fabled SOLDIER");
            for _ in 0..3 {
                game.transform_permanent(permanent, TransformCause::Instruction);
            }
            assert_eq!(
                game.state
                    .zones
                    .zone_objects(ZoneType::Command, PlayerId(0))
                    .len(),
                2
            );
            return;
        }
        _ => return,
    };
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
}

// Pass both seats through turn boundaries, declining combat with other creatures.
fn until(mut env: Env, label: &str, ready: impl Fn(&mut Env) -> bool) -> Env {
    for _ in 0..1024 {
        if ready(&mut env) {
            return env;
        }
        let index = actions(&mut env)
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::PassPriority { .. }
                        | Action::DeclareAttacker { attack: None, .. }
                        | Action::DeclareBlocker { attacker: None, .. }
                )
            })
            .unwrap_or(0);
        env.step(index as i64).unwrap();
        assert!(!env.is_game_over(), "game ended before {label}");
    }
    panic!("missed {label}")
}

fn choose(env: &mut Env, predicate: impl Fn(&Action) -> bool) {
    let offered = actions(env);
    let index = offered
        .iter()
        .position(predicate)
        .unwrap_or_else(|| panic!("unexpected offers {offered:?}"));
    env.step(index as i64).unwrap();
}

fn zone_count(env: &mut Env, zone: ZoneType) -> usize {
    env.fixture_game_mut()
        .state
        .zones
        .zone_objects(zone, PlayerId(0))
        .len()
}

fn last_pass(env: &mut Env) -> bool {
    let game = env.fixture_game_mut();
    !game.state.stack_objects.is_empty()
        && game.state.priority.consecutive_passes == 1
        && env.action_space_kind() == Some(ActionSpaceKind::Priority)
}

pub(super) fn checkpoints(recipe: &Recipe, root: &Env) -> Vec<(String, Env)> {
    let size = recipe.size;
    let mut env = root.fork().unwrap();
    let mut points = Vec::new();
    match recipe.state.as_str() {
        "gogo-ping-copies" => {
            hob::choose_named(&mut env, "Fanatical Firebrand");
            choose(&mut env, |a| {
                matches!(
                    a,
                    Action::ChooseTarget {
                        target: Target::Player(PlayerId(1)),
                        ..
                    }
                )
            });
            env = until(env, "Gogo response", |e| {
                e.current_agent_index() == Some(0)
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            points.push(("ping-on-stack".into(), env.fork().unwrap()));
            hob::choose_named(&mut env, "Gogo, Master of Mimicry");
            points.push(("choose-x".into(), env.fork().unwrap()));
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == size),
            );
            env = reach(&env, "retarget");
            assert!(env.action_count().unwrap() >= size);
            points.push(("first-copy".into(), env.fork().unwrap()));
            for _ in 1..size {
                choose(&mut env, |a| matches!(a, Action::Decline { .. }));
            }
            points.push(("last-copy".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::Decline { .. }));
            assert_eq!(env.fixture_game_mut().state.stack_objects.len(), size + 1);
        }
        "phoenix-graveyard-targets" => {
            env = until(env, "Flames of Rebirth", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            assert_eq!(env.action_count().unwrap(), size + 1);
            points.push(("first-target".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            assert_eq!(env.action_count().unwrap(), size);
            points.push(("second-target".into(), env));
        }
        "sin-land-copies" => {
            let attack = combat(root, false).unwrap();
            env = before_resolution(follow(&attack, &[("attack", 0)]), false);
            let mut after = follow(&env, &[("resolve", 0)]);
            assert_eq!(zone_count(&mut after, ZoneType::Exile), size);
            assert_eq!(zone_count(&mut after, ZoneType::Graveyard), 0);
            assert_eq!(
                after.state_digest().unwrap(),
                follow(&env, &[("resolve", 0)]).state_digest().unwrap()
            );
            points.push(("resolution".into(), env));
        }
        "esper-terra-saga-copies" => {
            hob::choose_named(&mut env, "Terra, Magical Adept");
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            let game = env.fixture_game_mut();
            let anima = game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .copied()
                .find(|&id| game.state[id].name == "Summon: Anima")
                .unwrap();
            let target = Target::Permanent(game.state.permanent_of(anima).unwrap());
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseTarget { target: t, .. } if t == &target),
            );
            env = until(env, "copy resolution", last_pass);
            points.push(("resolution".into(), env.fork().unwrap()));
            env = until(follow(&env, &[("resolve", 0)]), "extra lore", |e| {
                matches!(
                    e.fixture_game_mut()
                        .state
                        .suspended_decision
                        .as_ref()
                        .map(|d| &d.decision),
                    Some(Decision::ChooseEntryValue { .. })
                )
            });
            points.push(("extra-lore".into(), env.fork().unwrap()));
            choose(&mut env, |a| {
                matches!(a, Action::ChooseMode { mode: 2, .. })
            });
            env = until(env, "Anima chapters", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::Priority)
                    && e.fixture_game_mut().state.stack_objects.len() == 3 * size
            });
            points.push(("chapter-burst".into(), env.fork().unwrap()));
            env = until(env, "end-step sacrifice", |e| {
                e.fixture_game_mut().state.turn.current_step_kind() == StepKind::End && last_pass(e)
            });
            points.push(("before-expiry".into(), env.fork().unwrap()));
            let mut after = settle(env);
            assert_eq!(
                zone_count(&mut after, ZoneType::Battlefield),
                recipe.seats[0].battlefield.len()
            );
        }
        "knights-of-round-combat" => {
            let mut attack = combat(root, false).unwrap();
            points.push(("first-attacker".into(), attack.fork().unwrap()));
            for _ in 0..size {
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
            points.push(("last-attacker".into(), attack));
        }
        "kefka-hand-choices" => {
            let attack = combat(root, false).unwrap();
            env = advance_to(
                follow(&attack, &[("attack", 0)]),
                ActionSpaceKind::LookAndSelect,
            );
            let other_pick = follow(&env, &[("choice", 1)])
                .observation_for_player_with_events(1)
                .unwrap();
            for seat in 0..2 {
                if seat == 1 {
                    assert_eq!(
                        env.observation_for_player_with_events(1).unwrap(),
                        other_pick
                    );
                }
                assert_eq!(env.current_agent_index(), Some(seat));
                assert_eq!(env.action_count().unwrap(), size);
                points.push((format!("discard-seat-{seat}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
        }
        "sephiroth-emblem-deaths" => {
            let attack = combat(root, false).unwrap();
            env = advance_to(
                follow(&attack, &[("attack", 0)]),
                ActionSpaceKind::LookAndSelect,
            );
            assert_eq!(env.action_count().unwrap(), size + 1);
            points.push(("select-sacrifices".into(), env.fork().unwrap()));
            for _ in 1..size {
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
            points.push(("commit-deaths".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            env = until(env, "two drains per death", |e| {
                e.fixture_game_mut().state.stack_objects.len() == 2 * size
            });
            points.push(("emblem-drains".into(), env));
        }
        "bahamut-mega-flare" => {
            env = until(env, "Mega Flare", last_pass);
            let mut after = follow(&env, &[("resolve", 0)]);
            assert_eq!(
                after.fixture_game_mut().state.players[1].life,
                1000 - 3 * size as i32
            );
            points.push(("resolution".into(), env));
        }
        "clive-red-devotion" => {
            env = advance_to(follow(root, &[("cast", 0)]), ActionSpaceKind::PayOrNot);
            points.push(("discard-and-draw".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
            assert_eq!(zone_count(&mut env, ZoneType::Hand), size + 2);
        }
        "firion-equipment-copies" => {
            for _ in 0..size {
                let offered = actions(&mut env);
                let game = env.fixture_game_mut();
                let cast = offered.iter().position(|a| matches!(a, Action::CastSpell { object, .. } if game.state[*object].name == "Colossus Hammer")).unwrap();
                env.step(cast as i64).unwrap();
                env = settle(env);
            }
            assert_eq!(zone_count(&mut env, ZoneType::Battlefield), 2 * size + 3);
            let offered = actions(&mut env);
            let game = env.fixture_game_mut();
            for action in offered {
                if let Action::ActivateAbility { permanent, .. } = action {
                    let object = game.state.permanents[permanent].as_ref().unwrap().object;
                    if game.state[object].name == "Colossus Hammer" {
                        assert_eq!(game.state[object].kind(), ObjectKind::Token);
                    }
                }
            }
            points.push(("equip-pricing".into(), env.fork().unwrap()));
            hob::choose_named(&mut env, "Colossus Hammer");
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
            points.push(("equip-target".into(), env.fork().unwrap()));
            env = until(env, "upkeep sacrifices", |e| {
                e.fixture_game_mut().state.turn.current_step_kind() == StepKind::Upkeep
                    && last_pass(e)
            });
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut after = settle(env);
            assert_eq!(zone_count(&mut after, ZoneType::Battlefield), size + 3);
        }
        _ => unreachable!(),
    }
    points
}
