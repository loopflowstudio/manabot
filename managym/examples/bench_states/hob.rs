use super::{actions, advance_to, before_resolution, combat, follow, settle, Env, Recipe, Seat};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    cards::content_pack::{default_content_pack, DefinitionKind},
    flow::turn::StepKind,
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
        "hone-equipment"
            | "inside-information"
            | "burglars-plot"
            | "staff-prowess"
            | "thorin-equipment"
            | "thranduil-elves"
            | "forest-gate"
            | "last-light"
            | "getaway-barrel"
            | "part-in-friendship"
            | "riddles-piles"
            | "settle-wreckage"
            | "orcrist-treasures"
            | "bard-draw-chain"
            | "amass-army-choice"
            | "along-crooked-way-mass-exile"
            | "head-of-hunt-wrath"
            | "gandalf-spark-division"
            | "eagles-kicked-bounce"
    )
}

pub(super) fn distinct_cards(
    size: usize,
    matches: impl Fn(&PrintedCharacteristics) -> bool,
) -> Vec<String> {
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

/// `size` distinct vanilla, nonlegendary creature cards.
pub(super) fn vanilla_creatures(size: usize) -> Vec<String> {
    distinct_cards(size, |c| {
        c.types.is_creature()
            && c.supertypes.is_empty()
            && c.abilities.is_empty()
            && c.activated_abilities.is_empty()
            && c.statics.is_empty()
            && c.replacement_effects.is_empty()
            && c.keywords.iter().next().is_none()
    })
}

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let seat = &mut seats[0];
    match name {
        "hone-equipment" => {
            seat.add("Dwalin, Weaponmaster", 1);
            seat.add("Gray Ogre", size);
            seat.add("Sting, Bilbo's Sword", 1);
            seat.add("Dwarven Shortsword", size - 1);
        }
        "inside-information" => {
            assert!(
                size >= 4,
                "the window needs the full mix of costs and types"
            );
            seat.hand.push("Inside Information".into());
            seats[1].library_top = ["Island", "Lightning Bolt", "Gray Ogre", "Serra Angel"]
                .into_iter()
                .cycle()
                .take(size)
                .map(String::from)
                .collect();
        }
        "burglars-plot" => {
            assert!(
                size >= 4,
                "the artifact creature needs partners of both types"
            );
            seat.hand.push("Bilbo, Luckwearer".into());
            for (i, name) in [
                "Gray Ogre",
                "Dwarven Shortsword",
                "Virulent Silencer",
                "Midnight Snack",
            ]
            .into_iter()
            .cycle()
            .take(size)
            .enumerate()
            {
                seats[i % 2].add(name, 1);
            }
        }
        "staff-prowess" => {
            seat.add("Wizard's Staff", size);
            seat.add("Guttersnipe", size);
            seat.hand.push("Crash Through".into());
        }
        "thorin-equipment" => {
            seat.add("Dwarven Shortsword", size);
            seat.add("Gray Ogre", 6);
            seat.hand.push("Thorin, Mountain-king".into());
        }
        "thranduil-elves" => {
            assert!(size >= 2, "the Lantern needs a choice of donors");
            seat.add("Thranduil, the Elvenking", 1);
            seat.hand.push("Soul-Guide Lantern".into());
            seat.graveyard = ["Viridian Joiner", "Imperious Perfect"]
                .into_iter()
                .cycle()
                .take(size)
                .map(String::from)
                .collect();
        }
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
        "bard-draw-chain" => {
            seat.add("Bard, King of Dale", 1);
            seat.add("Eruth, Tormented Prophet", 1);
            seat.hand.push("Prosperity".into());
            seat.library_top = vec!["Island".into(); 4 * size];
        }
        "amass-army-choice" => {
            seat.tokens = vec!["token.goblin_army".into(); size];
            seat.hand.push("Rage into the Valley".into());
        }
        "along-crooked-way-mass-exile" => {
            seat.add("Along the Crooked Way", 1);
            seat.add("Lantern of the Lost", 1);
            seat.graveyard = vanilla_creatures(size);
        }
        "head-of-hunt-wrath" => {
            seat.add("Head of the Hunt", 1);
            seat.hand.push("Day of Judgment".into());
            seats[1].battlefield = vanilla_creatures(size);
        }
        "gandalf-spark-division" => {
            seat.hand.push("Gandalf, Spark Starter".into());
            seats[1].battlefield = vanilla_creatures(size);
        }
        "eagles-kicked-bounce" => {
            seat.add("Bard, King of Dale", 1);
            seat.battlefield.extend(vanilla_creatures(size));
            seat.hand.push("The Eagles Are Coming!".into());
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
    let pool = match recipe.state.as_str() {
        "inside-information" => "B".repeat(recipe.size + 2),
        "burglars-plot" => "4U".into(),
        "staff-prowess" => "R".into(),
        "thorin-equipment" => "3R".into(),
        "thranduil-elves" => "GG".into(),
        "forest-gate" => "6GG".into(),
        "riddles-piles" => "2U".into(),
        "bard-draw-chain" => "U".repeat(recipe.size + 1),
        "amass-army-choice" => "2B".into(),
        "along-crooked-way-mass-exile" => "1".into(),
        "head-of-hunt-wrath" => "2WW".into(),
        "gandalf-spark-division" => "4RR".into(),
        "eagles-kicked-bounce" => "WWWWWW".into(),
        _ => String::new(),
    };
    if !pool.is_empty() {
        game.state.players[0]
            .mana_pool
            .add(&Mana::parse(&pool), None);
    }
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
        "inside-information" => game.state.players[0].life = 4,
        "hone-equipment" | "staff-prowess" => {
            let hone = recipe.state == "hone-equipment";
            let wearer = if hone { "Gray Ogre" } else { "Guttersnipe" };
            let permanents = game.state.zones.battlefield_objects(PlayerId(0));
            let wearers: Vec<_> = permanents
                .iter()
                .copied()
                .filter(|&id| game.state[id].name == wearer)
                .map(|id| game.state.live(id).unwrap())
                .collect();
            let equipment: Vec<_> = permanents
                .iter()
                .copied()
                .filter(|&id| {
                    matches!(
                        game.state[id].name.as_str(),
                        "Dwarven Shortsword" | "Sting, Bilbo's Sword" | "Wizard's Staff"
                    )
                })
                .map(|id| game.state.permanent_of(id).unwrap())
                .collect();
            assert_eq!(wearers.len(), recipe.size);
            assert_eq!(equipment.len(), recipe.size);
            for (id, wearer) in equipment.into_iter().zip(wearers) {
                let item = game.state.permanents[id].as_mut().unwrap();
                item.attached_to = Some(AttachmentTarget::Permanent(wearer));
                if hone {
                    item.change_counters(CounterKind::Hone, 1);
                }
            }
        }
        "amass-army-choice" => {
            // Distinct counter counts keep every Army a distinct offer.
            let armies: Vec<_> = game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .filter(|&&id| game.state[id].name.contains("Army"))
                .map(|&id| game.state.permanent_of(id).unwrap())
                .collect();
            assert_eq!(armies.len(), recipe.size);
            for (i, army) in armies.into_iter().enumerate() {
                game.state.permanents[army]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::PlusOnePlusOne, i as i32 + 1);
            }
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
    match name {
        "hone-equipment" => {
            return vec![
                ("priority".into(), root.fork().unwrap()),
                (
                    "attack".into(),
                    combat(root, false).expect("Dwalin can attack"),
                ),
            ]
        }
        "inside-information" => {
            let mut cast = follow(root, &[("cast", 0)]);
            choose(
                &mut cast,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == size),
            );
            let resolution = before_resolution(cast, false);
            let mut grants = settle(follow(&resolution, &[("resolve", 0)]));
            let offered = actions(&mut grants);
            let game = grants.fixture_game_mut();
            assert_eq!(
                game.state
                    .zones
                    .zone_objects(ZoneType::Exile, PlayerId(1))
                    .len(),
                size
            );
            let playable: Vec<_> = offered
                .iter()
                .filter_map(|action| match action {
                    Action::CastSpell { object, .. } | Action::PlayLand { object, .. } => {
                        Some(game.state[*object].name.as_str())
                    }
                    _ => None,
                })
                .collect();
            assert!(playable.contains(&"Island"));
            assert!(playable.contains(&"Gray Ogre"));
            assert!(!playable.contains(&"Serra Angel"));
            return vec![("resolution".into(), resolution), ("grants".into(), grants)];
        }
        "burglars-plot" => {
            let first = follow(root, &[("adventure", 0)]);
            let mut second = first.fork().unwrap();
            let offered = actions(&mut second);
            let game = second.fixture_game_mut();
            // The artifact creature has both artifact and creature partners even at size four.
            let silencer = offered
                .iter()
                .position(|a| match a {
                    Action::ChooseTarget {
                        target: Target::Permanent(id),
                        ..
                    } => game.characteristics(*id).name == "Virulent Silencer",
                    _ => false,
                })
                .unwrap();
            second.step(silencer as i64).unwrap();
            assert_eq!(
                second.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            return vec![
                ("priority".into(), root.fork().unwrap()),
                ("first-target".into(), first),
                ("second-target".into(), second),
            ];
        }
        "staff-prowess" => {
            let order = advance_to(follow(root, &[("cast", 0)]), ActionSpaceKind::OrderTriggers);
            assert_eq!(order.action_count().unwrap(), 4 * size);
            return vec![
                ("priority".into(), root.fork().unwrap()),
                ("order".into(), order),
            ];
        }
        "thorin-equipment" => {
            let resolution = before_resolution(follow(root, &[("cast", 0)]), false);
            let first = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                first.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            let mut next = first.fork().unwrap();
            choose(&mut next, |a| matches!(a, Action::ChooseTarget { .. }));
            return vec![
                ("resolution".into(), resolution),
                ("first-equipment".into(), first),
                ("next-target".into(), next),
            ];
        }
        "thranduil-elves" => {
            let mut targets =
                advance_to(follow(root, &[("cast", 0)]), ActionSpaceKind::ChooseTarget);
            choose(&mut targets, |a| matches!(a, Action::ChooseTarget { .. }));
            let resolution = before_resolution(targets, false);
            let mut after = settle(follow(&resolution, &[("resolve", 0)]));
            assert_eq!(
                after
                    .fixture_game_mut()
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, PlayerId(0))
                    .len(),
                size - 1
            );
            return vec![
                ("priority".into(), root.fork().unwrap()),
                ("resolution".into(), resolution),
                ("after-exile".into(), after),
            ];
        }
        _ => {}
    }
    let started = match name {
        "forest-gate"
        | "riddles-piles"
        | "amass-army-choice"
        | "head-of-hunt-wrath"
        | "gandalf-spark-division" => follow(root, &[("cast", 0)]),
        "bard-draw-chain" => {
            let mut cast = follow(root, &[("cast", 0)]);
            choose(
                &mut cast,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == size),
            );
            cast
        }
        "along-crooked-way-mass-exile" => {
            let mut env = root.fork().unwrap();
            choose_named(&mut env, "Lantern of the Lost");
            env
        }
        "eagles-kicked-bounce" => eagles_targets(root, size),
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
        "bard-draw-chain" => {
            // Each of the N draws, and each draw Bard's replacement makes,
            // asks which of Bard and Eruth applies.
            let mut current = env.fork().unwrap();
            let mut choices = 0;
            while current.action_space_kind() != Some(ActionSpaceKind::Priority) {
                choose(&mut current, |_| true);
                choices += 1;
            }
            assert!(choices >= size, "{choices} replacement choices");
            points.push(("replacement".into(), env));
        }
        "amass-army-choice" => {
            assert_eq!(actions(&mut env).len(), size);
            points.push(("army".into(), env));
        }
        "along-crooked-way-mass-exile" => {
            let mut after = settle(env.fork().unwrap());
            assert_eq!(counters_on_army(&mut after), size as i32);
            points.push(("triggers".into(), env));
        }
        "head-of-hunt-wrath" => {
            let mut after = settle(env.fork().unwrap());
            assert_eq!(battlefield_named(&mut after, 0, "Wolf"), size);
            points.push(("wolves".into(), env));
        }
        "gandalf-spark-division" => {
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
            let mut divide = env.fork().unwrap();
            for _ in 0..3 {
                choose(&mut divide, |a| {
                    matches!(
                        a,
                        Action::ChooseTarget {
                            target: Target::Permanent(_),
                            ..
                        }
                    )
                });
            }
            points.push(("targets".into(), env));
            points.push(("divide".into(), divide));
        }
        "eagles-kicked-bounce" => {
            let upkeep = next_upkeep(env);
            let mut after = settle(upkeep.fork().unwrap());
            assert_eq!(battlefield_named(&mut after, 0, "Bird Soldier"), 2 * size);
            points.push(("upkeep".into(), upkeep));
        }
        _ => unreachable!(),
    }
    points
}

pub(super) fn choose_named(env: &mut Env, name: &str) {
    let offered = actions(env);
    let game = env.fixture_game_mut();
    let index = offered
        .iter()
        .position(|a| match a {
            Action::ActivateAbility { permanent, .. } => {
                game.characteristics(*permanent).name == name
            }
            _ => false,
        })
        .unwrap_or_else(|| panic!("{name} offers no ability"));
    env.step(index as i64).unwrap();
}

pub(super) fn battlefield_named(env: &mut Env, player: usize, name: &str) -> usize {
    let game = env.fixture_game_mut();
    game.state
        .zones
        .battlefield_objects(PlayerId(player))
        .iter()
        .filter(|&&id| game.state[id].name.contains(name))
        .count()
}

fn counters_on_army(env: &mut Env) -> i32 {
    let game = env.fixture_game_mut();
    game.state
        .zones
        .battlefield_objects(PlayerId(0))
        .iter()
        .filter(|&&id| game.state[id].name.contains("Army"))
        .map(|&id| {
            let permanent = game.state.permanent_of(id).unwrap();
            game.state.permanents[permanent]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne)
        })
        .sum()
}

/// Cast The Eagles Are Coming! kicked, targeting every creature except Bard.
fn eagles_targets(root: &Env, size: usize) -> Env {
    let mut env = follow(root, &[("cast", 0)]);
    assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::PayOrNot));
    choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
    for _ in 0..size {
        let offered = actions(&mut env);
        let game = env.fixture_game_mut();
        let index = offered
            .iter()
            .position(|a| match a {
                Action::ChooseTarget {
                    target: Target::Permanent(permanent),
                    ..
                } => game.characteristics(*permanent).name != "Bard, King of Dale",
                _ => false,
            })
            .expect("an unchosen creature");
        env.step(index as i64).unwrap();
    }
    if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
        choose(&mut env, |a| matches!(a, Action::Decline { .. }));
    }
    env
}

/// Pass, discarding the first offered card at cleanup, until the next
/// upkeep's delayed trigger is on the stack.
fn next_upkeep(mut env: Env) -> Env {
    let turn = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..512 {
        let game = env.fixture_game_mut();
        if game.state.turn.turn_number > turn
            && game.state.turn.current_step_kind() == StepKind::Upkeep
            && !game.state.stack_objects.is_empty()
            && env.action_space_kind() == Some(ActionSpaceKind::Priority)
        {
            return env;
        }
        let index = actions(&mut env)
            .iter()
            .position(|a| {
                matches!(
                    a,
                    Action::PassPriority { .. } | Action::DeclareAttacker { attack: None, .. }
                )
            })
            .unwrap_or(0);
        env.step(index as i64).unwrap();
        assert!(!env.is_game_over());
    }
    panic!("never reached the next upkeep")
}
