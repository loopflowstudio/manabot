use super::{actions, before_resolution, combat, follow, Env, Recipe, Seat};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    cards::content_pack::{default_content_pack, DefinitionKind},
    state::{
        card::PrintedCharacteristics,
        game_object::{AttachmentTarget, PlayerId, Target},
        mana::Mana,
        permanent::CounterKind,
        zone::ZoneType,
    },
};

pub(super) fn is_state(name: &str) -> bool {
    matches!(
        name,
        "forest-gate"
            | "last-light"
            | "getaway-barrel"
            | "part-in-friendship"
            | "riddles-piles"
            | "settle-wreckage"
            | "orcrist-treasures"
    )
}

fn distinct_cards(size: usize, matches: impl Fn(&PrintedCharacteristics) -> bool) -> Vec<String> {
    let cards: Vec<_> = default_content_pack()
        .rows()
        .map(|(_, row)| row)
        .filter(|row| {
            row.kind == DefinitionKind::Card && !row.fixture && matches(&row.definition.printed)
        })
        .take(size)
        .map(|row| row.definition.name.clone())
        .collect();
    assert_eq!(cards.len(), size);
    cards
}

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let seat = &mut seats[0];
    match name {
        "forest-gate" => {
            assert!(size <= 20);
            seat.add("Attercop", 1);
            seat.add("Elven Raft-Steerer", 1);
            seat.hand.push("Through the Forest Gate".into());
            seat.library_top = vec!["Gray Ogre".into(); 36 - size];
            seat.library_top.extend(distinct_cards(size, |c| {
                c.types.is_land()
                    && c.abilities.is_empty()
                    && c.replacement_effects.is_empty()
                    && c.statics.is_empty()
            }));
        }
        "last-light" => {
            seat.add("Last Light of Durin's Day", 1);
            let dragon = |c: &PrintedCharacteristics| c.subtypes.iter().any(|s| s == "Dragon");
            seat.hand = distinct_cards(6, dragon);
            seat.hand.push("Mountain".into());
            seat.library_top = vec!["Forest".into(); 32usize.saturating_sub(size)];
            seat.library_top.extend(distinct_cards(size, dragon));
        }
        "getaway-barrel" => {
            assert!(size <= 13);
            seat.add("Getaway Barrel", 1);
            seat.library_top = vec!["Forest".into(); size];
            seat.library_top[0] = "Gray Ogre".into();
            if size > 1 {
                seat.library_top[size - 1] = "Bear Cub".into();
            }
        }
        "part-in-friendship" => {
            seat.add("Part in Friendship", 1);
            seat.add("Gray Ogre", 1);
            seat.add("Forest", 1);
            let length = 50.max(size);
            seat.library_top = vec!["Forest".into(); length];
            seat.library_top[length - size] = "Llanowar Elves".into();
        }
        "riddles-piles" => {
            seat.hand.push("Riddles in the Dark".into());
            seat.library_top = ["Forest", "Island", "Mountain", "Swamp"]
                .map(String::from)
                .to_vec();
        }
        "settle-wreckage" => {
            seat.cycle(&["Gray Ogre", "token.cat_1_1_w"], size);
            seat.add("Attercop", 1);
            seat.add("Mirkwood Meditator", 1);
            seat.library_top = vec!["Forest".into(); size];
            seats[1].add("Plains", 4);
            seats[1].hand.push("Settle the Wreckage".into());
        }
        "orcrist-treasures" => {
            seat.add("Gray Ogre", 1);
            seat.add("Campus Crier", size);
            seat.add("Orcrist, Goblin-cleaver", 1);
            seat.add("Fateful Discovery", 1);
            seat.add("Ravenhill Flock", 1);
        }
        _ => unreachable!(),
    }
    // Let either seat respond to the spells and triggers.
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    let named = |zone: ZoneType, name: &str| {
        *game
            .state
            .zones
            .zone_objects(zone, PlayerId(0))
            .iter()
            .find(|&&id| game.state[id].name == name)
            .unwrap()
    };
    match recipe.state.as_str() {
        "forest-gate" | "riddles-piles" => {
            let cost = if recipe.state == "forest-gate" {
                "6GG"
            } else {
                "2U"
            };
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse(cost), None);
        }
        "last-light" => {
            let light = game
                .state
                .permanent_of(named(ZoneType::Battlefield, "Last Light of Durin's Day"))
                .unwrap();
            let mountain = named(ZoneType::Hand, "Mountain");
            game.state.permanents[light]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Quest, 5);
            game.move_object(mountain, ZoneType::Battlefield);
        }
        "getaway-barrel" | "part-in-friendship" => {
            let barrel = recipe.state == "getaway-barrel";
            let dying = named(
                ZoneType::Battlefield,
                if barrel {
                    "Getaway Barrel"
                } else {
                    "Gray Ogre"
                },
            );
            let depth = if barrel {
                recipe.size
            } else {
                50.max(recipe.size)
            };
            let library = game
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0));
            let spare: Vec<_> = library
                .iter()
                .take(library.len().saturating_sub(depth))
                .copied()
                .collect();
            for object in spare {
                game.state
                    .place_object(object, PlayerId(0), ZoneType::Exile);
            }
            game.move_object(dying, ZoneType::Graveyard);
        }
        "orcrist-treasures" => {
            let ogre = game
                .state
                .live(named(ZoneType::Battlefield, "Gray Ogre"))
                .unwrap();
            let sword = game
                .state
                .permanent_of(named(ZoneType::Battlefield, "Orcrist, Goblin-cleaver"))
                .unwrap();
            game.state.permanents[sword].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(ogre));
        }
        _ => {}
    }
}

fn choose(env: &mut Env, predicate: impl Fn(&Action) -> bool) {
    let index = actions(env)
        .iter()
        .position(predicate)
        .expect("expected HOB action");
    env.step(index as i64).unwrap();
}

fn picks(env: &mut Env) -> usize {
    actions(env)
        .iter()
        .filter(|a| matches!(a, Action::SelectCard { .. }))
        .count()
}

fn lands(mut env: Env, size: usize) -> Vec<(String, Env)> {
    let initial = env
        .fixture_game_mut()
        .state
        .zones
        .battlefield_objects(PlayerId(0))
        .len();
    let mut points = Vec::with_capacity(size);
    for pick in 1..=size {
        points.push((format!("land-{pick}"), env.fork().unwrap()));
        choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
    }
    assert_eq!(
        env.fixture_game_mut()
            .state
            .zones
            .battlefield_objects(PlayerId(0))
            .len(),
        initial + size
    );
    points
}

fn combat_spell(root: &Env, settle: bool, size: usize) -> Env {
    let mut env = combat(root, false).unwrap();
    let mut declared = 0;
    while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let offered = actions(&mut env);
        let game = env.fixture_game_mut();
        let attacker = offered.iter().position(|action| match action {
            Action::DeclareAttacker {
                permanent,
                attack: Some(_),
                ..
            } => {
                let p = game.state.permanents[*permanent].as_ref().unwrap();
                game.state[p.object].name == "Gray Ogre"
                    || (settle && game.state[p.object].name == "Cat Token")
            }
            _ => false,
        });
        if let Some(i) = attacker {
            declared += 1;
            env.step(i as i64).unwrap();
        } else {
            choose(&mut env, |a| {
                matches!(a, Action::DeclareAttacker { attack: None, .. })
            });
        }
    }
    assert_eq!(declared, if settle { size } else { 1 });
    if settle {
        if env.current_agent_index().unwrap() == 0 {
            choose(&mut env, |a| matches!(a, Action::PassPriority { .. }));
        }
        let mut cast = follow(&env, &[("cast", 0)]);
        choose(&mut cast, |a| {
            matches!(
                a,
                Action::ChooseTarget {
                    target: Target::Player(PlayerId(0)),
                    ..
                }
            )
        });
        cast
    } else {
        env
    }
}

pub(super) fn checkpoints(recipe: &Recipe, root: &Env) -> Vec<(String, Env)> {
    let size = recipe.size;
    let name = recipe.state.as_str();
    let started = match name {
        "forest-gate" | "riddles-piles" => follow(root, &[("cast", 0)]),
        "orcrist-treasures" | "settle-wreckage" => {
            combat_spell(root, name == "settle-wreckage", size)
        }
        _ => root.fork().unwrap(),
    };
    let resolution = before_resolution(started, false);
    let mut env = follow(&resolution, &[("resolve", 0)]);
    let mut points = vec![("resolution".into(), resolution)];
    match name {
        "forest-gate" => {
            assert_eq!(picks(&mut env), size);
            env.determinize(0, 23).unwrap();
            points.extend(lands(env, size));
        }
        "settle-wreckage" => {
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Modal));
            let search = follow(&env, &[("choice", 0)]);
            points.push(("may-search".into(), env));
            points.extend(lands(search, size));
        }
        "last-light" => {
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Modal));
            let mut library = follow(&env, &[("choice", 0)]);
            assert_eq!(picks(&mut library), size);
            let mut hand = library.fork().unwrap();
            choose(&mut hand, |a| matches!(a, Action::Decline { .. }));
            assert_eq!(picks(&mut hand), 6);
            points.extend([
                ("mode".into(), env),
                ("library".into(), library),
                ("hand".into(), hand),
            ]);
        }
        "getaway-barrel" | "part-in-friendship" => {
            let creatures: &[&str] = if name == "getaway-barrel" {
                &["Gray Ogre", "Bear Cub"]
            } else {
                &["Llanowar Elves"]
            };
            let game = env.fixture_game_mut();
            assert!(game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .any(|&id| creatures.contains(&game.state[id].name.as_str())));
        }
        "riddles-piles" => {
            for face_up in 0..=4 {
                let mut pile = env.fork().unwrap();
                for i in 0..4 {
                    assert_eq!(pile.current_agent_index().unwrap(), 0);
                    choose(
                        &mut pile,
                        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == usize::from(i >= face_up)),
                    );
                }
                assert_eq!(pile.current_agent_index().unwrap(), 1);
                for seed in 0..size {
                    pile.fork().unwrap().determinize(1, seed as u64).unwrap();
                }
                points.push((format!("face-up-{face_up}"), pile));
            }
        }
        "orcrist-treasures" => {
            let mut types = follow(&env, &[("choice", 0)]);
            assert_eq!(
                types
                    .fixture_game_mut()
                    .semantic_decision_frame()
                    .unwrap()
                    .offers[0]
                    .label,
                "Choose Advisor"
            );
            let mut after = follow(&types, &[("choice", 0)]);
            let game = after.fixture_game_mut();
            assert_eq!(
                game.state
                    .zones
                    .battlefield_objects(PlayerId(0))
                    .iter()
                    .filter(|&&id| game.state[id].name == "Treasure Token")
                    .count(),
                size
            );
            points.push(("choose-advisor".into(), types));
        }
        _ => unreachable!(),
    }
    points
}
