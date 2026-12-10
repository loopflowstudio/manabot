//! HOB event-history and payment boards.
use super::{
    actions, before_resolution, combat, first_action, follow, hob, Action, ActionSpaceKind, Env,
    PlayerId, Recipe, Seat, State,
};
use managym::state::{
    effect::{EffectDuration, Modification},
    mana::Mana,
    permanent::{CounterKind, EntryChoice, Parity},
};

pub(super) const STATES: &[State] = &[
    State::new(
        "storied-bifur-dwarves",
        "Bifur enters alongside Fíli, Thorin, N Iron Hills Blacksmiths and N Equipment",
    ),
    State::new(
        "dain-attack-tax",
        "N Gray Ogres attack storied Dáin with N lands available for the joint tax",
    ),
    State::new(
        "bolgs-company-goblin-payment",
        "Bolg's Company with N Goblins, a Weavemaster, N Elves and Stir Up Trouble",
    ),
    State::new(
        "kili-mauler-equip-pricing",
        "Storied Kíli and Dwarven Mauler alongside N Cutlasses and N other creatures",
    ),
    State::new(
        "elrond-mana-triggers-and-bee-wipe",
        "N Llanowar Elves pay into Black Sun's Zenith beside Elrond, Great Fierce Bee, The Great Goblin and N Goblins",
    ),
    State::new(
        "gollum-modes-and-key-legendaries",
        "Key to the Side-Door with N distinct legends and their namesakes, two N-card graveyards, Master's Councillors and an opposing even Gollum",
    ),
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "storied-bifur-dwarves" => {
            seat.add("Fíli the Pathfinder", 1);
            seat.add("Thorin Oakenshield", 1);
            seat.add("Iron Hills Blacksmith", size);
            seat.add("Pirate's Cutlass", size);
            seat.hand.push("Bifur, Melodic Rider".into());
        }
        "dain-attack-tax" => {
            seat.add("Gray Ogre", size);
            seat.add("Plains", size);
            opponent.add("Dáin, Lord of the Iron Hills", 1);
        }
        "bolgs-company-goblin-payment" => {
            seat.add("Bolg's Company", 1);
            seat.add("Woodland Weavemaster", 1);
            seat.add("Llanowar Elves", size);
            seat.add("Raging Goblin", size);
            seat.hand.push("Stir Up Trouble".into());
        }
        "kili-mauler-equip-pricing" => {
            seat.add("Kíli the Resourceful", 1);
            seat.add("Dwarven Mauler", 1);
            seat.add("Pirate's Cutlass", size);
            seat.battlefield.extend(hob::vanilla_creatures(size));
        }
        "elrond-mana-triggers-and-bee-wipe" => {
            seat.add("Elrond, Moon-Reader", 1);
            seat.add("Great Fierce Bee", 1);
            seat.add("The Great Goblin", 1);
            seat.add("Llanowar Elves", size);
            seat.cycle(&["token.goblin_1_1_r"], size);
            seat.hand.push("Black Sun's Zenith".into());
        }
        "gollum-modes-and-key-legendaries" => {
            let legends = hob::distinct_cards(size, |card| {
                card.types.is_creature()
                    && card.supertypes.iter().any(|s| s == "Legendary")
                    && card.statics.is_empty()
                    && card.activated_abilities.is_empty()
                    && card.replacement_effects.is_empty()
            });
            seat.hand.push("Bear Cub".into());
            seat.hand.extend(legends.iter().cloned());
            seat.battlefield.extend(legends);
            seat.add("Key to the Side-Door", 1);
            seat.add("Master's Councillors", 1);
            opponent.add("Gollum, Riddle Master", 1);
            seat.fill_graveyard(size);
            opponent.fill_graveyard(size);
        }
        _ => unreachable!(),
    }
    // Both seats can respond, including after a spell's last payment.
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let pool = match recipe.state.as_str() {
        "storied-bifur-dwarves" => "4WW",
        "elrond-mana-triggers-and-bee-wipe" => "BB",
        "bolgs-company-goblin-payment" => {
            // Distinguish the sacrifice candidates under native offer grouping.
            let game = env.fixture_game_mut();
            let weaver = *game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .find(|&&id| game.state[id].name == "Woodland Weavemaster")
                .unwrap();
            let affected = game
                .affected_permanent(game.state.permanent_of(weaver).unwrap())
                .unwrap();
            // One resolved Weavemaster trigger for each Elf that entered this turn.
            for _ in 0..recipe.size {
                game.apply_continuous(
                    Some(weaver),
                    PlayerId(0),
                    [affected],
                    Modification::pump(1, 1),
                    EffectDuration::EndOfTurn,
                );
            }
            let goblins: Vec<_> = game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .filter(|&&id| game.state[id].name == "Raging Goblin")
                .map(|&id| game.state.permanent_of(id).unwrap())
                .collect();
            for (i, goblin) in goblins.into_iter().enumerate() {
                game.state.permanents[goblin]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::PlusOnePlusOne, i as i32);
            }
            return;
        }
        "kili-mauler-equip-pricing" => {
            env.fixture_game_mut().state.players[0].enduring_story = true;
            "3"
        }
        "dain-attack-tax" => {
            env.fixture_game_mut().state.players[1].enduring_story = true;
            return;
        }
        "gollum-modes-and-key-legendaries" => {
            let game = env.fixture_game_mut();
            let id = game.state.zones.battlefield_objects(PlayerId(1))[0];
            assert_eq!(game.state[id].name, "Gollum, Riddle Master");
            let gollum = game.state.permanent_of(id).unwrap();
            game.state.permanents[gollum].as_mut().unwrap().chosen =
                Some(std::sync::Arc::new(EntryChoice::Parity(Parity::Even)));
            "1G"
        }
        _ => return,
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    let size = recipe.size;
    match recipe.state.as_str() {
        "storied-bifur-dwarves" => {
            let resolution = before_resolution(follow(root, &[("cast", 0)]), false);
            env = follow(&resolution, &[("resolve", 0)]);
            assert!(env.fixture_game_mut().state.players[0].enduring_story);
            assert!(matches!(
                env.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers | ActionSpaceKind::ChooseTarget)
            ));
            points.push(("resolution".into(), resolution));
            points.push(("entry-triggers".into(), env));
        }
        "dain-attack-tax" => {
            env = combat(root, false).unwrap();
            points.push(("first-attacker".into(), env.fork().unwrap()));
            for _ in 1..size {
                let attack = first_action(&mut env, "attack").unwrap();
                env.step(attack as i64).unwrap();
            }
            let mut paid = follow(&env, &[("attack", 0)]);
            assert!(
                paid.fixture_game_mut()
                    .state
                    .combat
                    .as_ref()
                    .unwrap()
                    .attack_tax_charged
            );
            points.push(("last-attacker".into(), env));
            points.push(("joint-tax".into(), paid));
        }
        "bolgs-company-goblin-payment" => {
            hob::choose_named(&mut env, "Bolg's Company");
            let offered = actions(&mut env);
            assert_eq!(
                offered
                    .iter()
                    .filter(|a| matches!(a, Action::SelectCard { .. }))
                    .count(),
                size,
                "{offered:?}"
            );
            points.push(("sacrifice".into(), env));
        }
        "kili-mauler-equip-pricing" => {
            hob::choose_named(&mut env, "Pirate's Cutlass");
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
            assert_eq!(actions(&mut env).len(), size + 2);
            points.push(("equip-target".into(), env));
        }
        "elrond-mana-triggers-and-bee-wipe" => {
            env = follow(root, &[("cast", 0)]);
            let x = zenith_x(&mut env, size);
            points.push(("choose-x".into(), env.fork().unwrap()));
            env.step(x as i64).unwrap();
            let mut resolution = before_resolution(env, false);
            let game = resolution.fixture_game_mut();
            assert_eq!(
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| game.state[p.object].name == "Llanowar Elves" && p.tapped)
                    .count(),
                size
            );
            points.push(("resolution".into(), resolution));
        }
        "gollum-modes-and-key-legendaries" => {
            let offered = actions(&mut env);
            let game = env.fixture_game_mut();
            let key = offered
                .iter()
                .position(|a| match a {
                    Action::ActivateAbility {
                        permanent,
                        ability_index: 1,
                        ..
                    } => game.characteristics(*permanent).name == "Key to the Side-Door",
                    _ => false,
                })
                .expect("namesake discard");
            env.step(key as i64).unwrap();
            assert_eq!(actions(&mut env).len(), size);
            points.push(("namesakes".into(), env));
            env = follow(root, &[("cast", 0)]);
            assert_eq!(env.current_agent_index().unwrap(), 1);
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Modal));
            points.push(("gollum-mode".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

/// Spend the Mountain and all N Llanowar Elves on the measured cast.
pub(super) fn zenith_x(env: &mut Env, size: usize) -> usize {
    actions(env)
        .iter()
        .position(|a| matches!(a, Action::ChooseMode { mode, .. } if *mode == size + 1))
        .expect("maximum payable X")
}
