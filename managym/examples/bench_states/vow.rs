use super::{actions, before_resolution, combat, first_action, follow, reach, Recipe, Seat};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        env::Env,
    },
    flow::{game::Game, trigger::ExileLink},
    state::{
        ability::AbilitySet, game_object::PlayerId, mana::Mana, permanent::CounterKind,
        zone::ZoneType,
    },
};

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let seat = &mut seats[0];
    match name {
        "exploit-watchers" => {
            seat.add("Unhallowed Phalanx", size);
            seat.add("Skull Skaab", 1);
            seat.add("Headless Rider", 2);
            seat.add("Necroduality", 1);
            seat.add("Swamp", 5);
            seat.hand.push("Rot-Tide Gargantua".into());
        }
        "training-attack" => {
            for card in [
                "Torens, Fist of the Angels",
                "Savior of Ollenbock",
                "Cloaked Cadet",
                "Shivan Dragon",
            ] {
                seat.add(card, 1);
            }
            seat.cycle(&["token.human_soldier_training"], size);
        }
        "initiate-payment" => {
            seat.add("Hopeful Initiate", 1);
            seat.add("Gray Ogre", size);
            seat.add("Plains", 3);
            seats[1].add("Sol Ring", 1);
        }
        "crawler-exile" => {
            let donors = [
                "Shivan Dragon",
                "Strix Lookout",
                "Unholy Officiant",
                "Selhoff Entomber",
                "Hungry Ghoul",
                "Sower of Chaos",
                "Dawnwing Marshal",
                "Treetop Snarespinner",
                "Suspicious Shambler",
                "Squad Rallier",
                "Dropkick Bomber",
                "Rune-Sealed Wall",
                "Ingenious Leonin",
                "Olivia's Attendants",
                "Bloodsworn Squire",
                "Bloodtithe Harvester",
            ];
            seat.add("Patchwork Crawler", 1);
            seat.graveyard = donors
                .iter()
                .cycle()
                .take(size)
                .map(|&s| s.into())
                .collect();
            seat.hand.push("Gray Ogre".into());
        }
        "necroduality-copies" => {
            seat.add("Necroduality", 2);
            seat.add("Archghoul of Thraben", 1);
            seat.add("Headless Rider", 1);
            seat.hand = vec!["Wretched Throng".into(); size];
        }
        "pummeler-blockers" => {
            seat.add("Magma Pummeler", 1);
            seats[1].add("Gratuitous Violence", 2);
            seats[1].add("Gray Ogre", size);
        }
        "window-attack" => {
            seat.add("Gray Ogre", size);
            seats[1].add("Boarded Window", size);
        }
        "syncopate-payment" => {
            seat.add("Island", size);
            seat.add("Honored Heirloom", size);
            seat.hand.push("Gray Ogre".into());
            seat.hand.push("Syncopate".into());
        }
        "survey-selection" => {
            seat.add("Crawling Infestation", 1);
            seat.hand.push("Cartographer's Survey".into());
            let lands = ["Deathcap Glade", "Stormcarved Coast", "Forest"];
            seat.library_top = (0..7)
                .map(|i| {
                    if i < size {
                        lands[i % lands.len()]
                    } else {
                        "Gray Ogre"
                    }
                    .into()
                })
                .collect();
        }
        "swarm-attack" => {
            seat.add("Screaming Swarm", 1);
            seat.add("Crawling Infestation", 1);
            seat.add("Dawnhart Disciple", 1);
            seat.add("Gray Ogre", size);
        }
        "cathars-targets" => {
            seat.add("Gray Ogre", size);
            seat.hand.push("Arm the Cathars".into());
        }
        _ => unreachable!(),
    }
    // Keep priority visible while spells, triggers and combat damage settle.
    seats[0].hand.push("Plains".into());
    seats[1].add("Mountain", 1);
    seats[1].hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    match recipe.state.as_str() {
        "crawler-exile" => {
            let game = env.fixture_game_mut();
            let source = game.state.zones.battlefield_objects(PlayerId(0))[0];
            let ability_set = AbilitySet::Printed(game.state[source].definition_id);
            let cards = game
                .state
                .zones
                .zone_objects(ZoneType::Graveyard, PlayerId(0))
                .to_vec();
            for card in cards {
                let exiled_object = game.move_object(card, ZoneType::Exile);
                game.state.exile_links.push(ExileLink {
                    source,
                    ability_set,
                    exiled_object,
                    returns: false,
                });
            }
            let id = game.lookup_current_permanent(source).unwrap();
            game.state.permanents[id]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, recipe.size as i32);
            assert!(game.characteristics(id).activated_abilities.len() > recipe.size);
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("5WWUUBBRRGG"), None);
        }
        "syncopate-payment" | "survey-selection" | "cathars-targets" => {
            let pool = match recipe.state.as_str() {
                "syncopate-payment" => "2R",
                "survey-selection" => "3G",
                _ => "1WW",
            };
            let game = env.fixture_game_mut();
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse(pool), None);
            if recipe.state == "cathars-targets" {
                distinguish(game, "Gray Ogre", 0);
            }
        }
        "necroduality-copies" => {
            env.fixture_game_mut().state.players[0]
                .mana_pool
                .add(&Mana::parse(&"U".repeat(2 * recipe.size)), None);
        }
        "exploit-watchers" | "initiate-payment" | "pummeler-blockers" => {
            let (name, counters) = match recipe.state.as_str() {
                "exploit-watchers" => ("Unhallowed Phalanx", 0),
                "initiate-payment" => ("Gray Ogre", 1),
                _ => ("Magma Pummeler", 6),
            };
            distinguish(env.fixture_game_mut(), name, counters);
        }
        _ => {}
    }
}

/// Give each `name` permanent `counters` +1/+1 counters and a distinct
/// number of charge counters. Otherwise the engine groups interchangeable
/// targets, sacrifices or payers into one offer.
fn distinguish(game: &mut Game, name: &str, counters: i32) {
    let state = &mut *game.state;
    let mut distinct = 0;
    for permanent in state.permanents.iter_mut().flatten() {
        if state.objects[permanent.object.slot()].name == name {
            permanent.change_counters(CounterKind::PlusOnePlusOne, counters);
            permanent.change_counters(CounterKind::Charge, distinct);
            distinct += 1;
        }
    }
}

// Only pass priority or take the first continuation on this turn. Stop at a
// witnessed decision so trivial skipping cannot silently move the benchmark.
fn advance_to(mut env: Env, kind: ActionSpaceKind) -> Env {
    let turn = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..256 {
        assert!(!env.is_game_over() && env.fixture_game_mut().state.turn.turn_number == turn);
        if env.action_space_kind() == Some(kind) {
            return env;
        }
        let next = first_action(&mut env, "resolve").unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("missed VOW checkpoint");
}

pub(super) fn checkpoints(recipe: &Recipe, root: &Env) -> Vec<(String, Env)> {
    use ActionSpaceKind::*;
    match recipe.state.as_str() {
        "exploit-watchers" => {
            let etb = before_resolution(follow(root, &[("cast", 0)]), false);
            let order = reach(&etb, "order");
            let mut sacrifice = advance_to(order.fork().unwrap(), LookAndSelect);
            let offered = actions(&mut sacrifice);
            let game = sacrifice.fixture_game_mut();
            let phalanxes = offered.iter().filter(|action| {
                matches!(action, Action::SelectCard { object, .. } if game.state[*object].name == "Unhallowed Phalanx")
            });
            assert_eq!(phalanxes.count(), recipe.size);
            let index = first_action(&mut sacrifice, "choice").unwrap();
            assert!(
                matches!(offered[index], Action::SelectCard { object, .. } if sacrifice.fixture_game_mut().state[object].name == "Unhallowed Phalanx")
            );
            let mut payoff = sacrifice.fork().unwrap();
            payoff.step(index as i64).unwrap();
            let payoff = reach(&payoff, "order");
            assert_eq!(payoff.action_count().unwrap(), 4);
            let mut second = advance_to(payoff.fork().unwrap(), LookAndSelect);
            let game = second.fixture_game_mut();
            assert_eq!(
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| game.state[p.object].name == "Rot-Tide Gargantua")
                    .count(),
                2
            );
            vec![
                ("resolution".into(), etb),
                ("enter-order".into(), order),
                ("exploit".into(), sacrifice),
                ("payoff-order".into(), payoff),
                ("second-exploit".into(), second),
            ]
        }
        "training-attack" => {
            let mut attackers = combat(root, false).unwrap();
            for _ in 0..recipe.size + 3 {
                attackers = follow(&attackers, &[("attack", 0)]);
            }
            let order = follow(&attackers, &[("attack", 0)]);
            assert_eq!(order.action_space_kind(), Some(OrderTriggers));
            assert_eq!(order.action_count().unwrap(), recipe.size + 3);
            vec![
                ("last-attacker".into(), attackers),
                ("training-order".into(), order),
            ]
        }
        "initiate-payment" if recipe.size == 1 => vec![],
        "initiate-payment" => {
            let first = advance_to(follow(root, &[("activate", 0)]), LookAndSelect);
            let second = follow(&first, &[("choice", 0)]);
            assert_eq!(first.action_count().unwrap(), recipe.size);
            let mut points = vec![("first-counter".into(), first)];
            if recipe.size > 2 {
                assert_eq!(second.action_space_kind(), Some(LookAndSelect));
                assert_eq!(second.action_count().unwrap(), recipe.size - 1);
                points.push(("second-counter".into(), second));
            }
            points
        }
        "crawler-exile" => vec![],
        "necroduality-copies" => {
            let mut env = root.fork().unwrap();
            for cast in 1..=recipe.size {
                let order = reach(&follow(&env, &[("cast", 0)]), "order");
                let last_copy = before_resolution(order, false);
                env = follow(&last_copy, &[("resolve", 0)]);
                let game = env.fixture_game_mut();
                assert_eq!(
                    game.state
                        .permanents
                        .iter()
                        .flatten()
                        .filter(|p| game.state[p.object].name == "Wretched Throng")
                        .count(),
                    3 * cast
                );
                if cast == recipe.size {
                    return vec![
                        ("resolution".into(), last_copy),
                        ("after-copies".into(), env),
                    ];
                }
            }
            unreachable!()
        }
        "pummeler-blockers" => {
            let mut blockers = combat(root, true).unwrap();
            while blockers.action_space_kind() == Some(DeclareBlocker) {
                blockers = follow(&blockers, &[("block", 0)]);
            }
            let first = advance_to(blockers, Modal);
            let mut next = first.fork().unwrap();
            // Choose prevention at every leg. The final choice commits all
            // the damage and queues one counter-removal payoff.
            for leg in 1..=recipe.size {
                let mut after = next.fork().unwrap();
                let game = after.fixture_game_mut();
                let frame = game.semantic_decision_frame().unwrap();
                let prevent = frame
                    .offers
                    .iter()
                    .position(|offer| offer.label.starts_with("Magma Pummeler"))
                    .expect("Magma Pummeler offers prevention");
                assert_eq!(Some(prevent), first_action(&mut after, "choice"));
                after.step(prevent as i64).unwrap();
                if leg == recipe.size {
                    let payoff = advance_to(after, ChooseTarget);
                    return vec![
                        ("first-replacement".into(), first),
                        ("last-replacement".into(), next),
                        ("payoff-target".into(), payoff),
                    ];
                }
                assert_eq!(after.action_space_kind(), Some(Modal));
                next = after;
            }
            unreachable!()
        }
        "window-attack" => {
            let attackers = declare_all_but_one(root, recipe.size);
            let declared = follow(&attackers, &[("attack", 0)]);
            let mut after = declared.fork().unwrap();
            let game = after.fixture_game_mut();
            let ogres: Vec<_> = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| game.state[p.object].name == "Gray Ogre")
                .map(|p| game.state.permanent_of(p.object).unwrap())
                .collect();
            for ogre in ogres {
                assert_eq!(game.characteristics(ogre).pt().0, 2 - recipe.size as i32);
            }
            vec![
                ("last-attacker".into(), attackers),
                ("attacked".into(), declared),
            ]
        }
        "syncopate-payment" => {
            // Gray Ogre spends the prepared {2}{R}; then float exactly
            // Syncopate's {X}{U} so only the counter tax reaches the lands.
            let mut ogre = advance_to(follow(root, &[("cast", 0)]), Priority);
            ogre.fixture_game_mut().state.players[0]
                .mana_pool
                .add(&Mana::parse(&"U".repeat(recipe.size + 1)), None);
            // Its only target is forced, so X is the cast's one decision.
            let x = follow(&ogre, &[("cast", 0)]);
            assert_eq!(x.action_space_kind(), Some(Modal));
            assert!(x.action_count().unwrap() > recipe.size);
            // Syncopate resolves at the first pass and asks for {X}.
            let payment = advance_to(follow(&x, &[("choice", recipe.size)]), PayOrNot);
            let mut offers = payment.fork().unwrap();
            assert!(actions(&mut offers)
                .iter()
                .any(|action| matches!(action, Action::Decline { .. })));
            vec![("announce-x".into(), x), ("pay-x".into(), payment)]
        }
        "survey-selection" => {
            let first = advance_to(follow(root, &[("cast", 0)]), LookAndSelect);
            assert_eq!(first.action_count().unwrap(), recipe.size.min(7) + 1);
            let second = follow(&first, &[("choice", 0)]);
            let mut points = vec![("first-land".into(), first)];
            if second.action_space_kind() == Some(LookAndSelect) {
                points.push(("second-land".into(), second));
            }
            points
        }
        "swarm-attack" => {
            let attackers = declare_all_but_one(root, recipe.size + 2);
            let target = advance_to(follow(&attackers, &[("attack", 0)]), ChooseTarget);
            let mill = before_resolution(follow(&target, &[("choice", 0)]), false);
            vec![
                ("last-attacker".into(), attackers),
                ("swarm-target".into(), target),
                ("mill".into(), mill),
            ]
        }
        "cathars-targets" => {
            let mut clause = advance_to(follow(root, &[("cast", 0)]), ChooseTarget);
            let mut points = Vec::new();
            for n in 1..=3.min(recipe.size) {
                assert_eq!(clause.action_space_kind(), Some(ChooseTarget));
                // Each clause offers the creatures not yet chosen; the two
                // "up to one" clauses also offer to choose none.
                let declinable = usize::from(n > 1);
                assert_eq!(
                    clause.action_count().unwrap(),
                    recipe.size + 1 - n + declinable
                );
                points.push((format!("target-{n}"), clause.fork().unwrap()));
                clause = follow(&clause, &[("choice", 0)]);
            }
            points
        }
        _ => unreachable!(),
    }
}

/// Declare `attackers - 1` of the board's attackers, stopping at the last
/// attacker's declaration.
fn declare_all_but_one(root: &Env, attackers: usize) -> Env {
    let mut env = combat(root, false).unwrap();
    for _ in 1..attackers {
        env = follow(&env, &[("attack", 0)]);
    }
    assert_eq!(
        env.action_space_kind(),
        Some(ActionSpaceKind::DeclareAttacker)
    );
    env
}
