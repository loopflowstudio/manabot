//! Reality Fracture Special Guests: Necrodominance's life payment and
//! graveyard exile, Consign to Memory's replicate targets, Flesh Duplicate's
//! vanishing, Mind Twist's random discard and Splinter Twin's delayed
//! exiles, each at size.
use super::{
    actions, advance_to, before_resolution, end_step_trigger, first_action, follow, settle, Recipe,
    Seat,
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        env::Env,
    },
    flow::turn::StepKind,
    state::{
        game_object::{PermanentId, PlayerId, Target},
        mana::Mana,
        zone::ZoneType,
    },
};

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let seat = &mut seats[0];
    match name {
        "necro-pay-life" => seat.add("Necrodominance", 1),
        "consign-replicate" => {
            seat.add("Monastery Swiftspear", size);
            seat.hand = vec!["Sol Ring".into(), "Consign to Memory".into()];
        }
        "flesh-duplicate-vanishing" => {
            seats[1].add("Gray Ogre", size);
            seats[0].hand = vec!["Flesh Duplicate".into(); size];
        }
        "mind-twist-necro" => {
            seat.hand.push("Mind Twist".into());
            seats[1].add("Necrodominance", 1);
            seats[1].hand = ["Gray Ogre", "Lightning Bolt", "Sol Ring", "Island"]
                .iter()
                .cycle()
                .take(2 * size)
                .map(|&name| name.into())
                .collect();
        }
        "splinter-twin-board" => {
            seat.add("Gray Ogre", 1);
            seat.add("Root Maze", 1);
            seat.add("Eye of Ugin", 1);
            seat.hand.push("Splinter Twin".into());
        }
        _ => unreachable!(),
    }
    // Keep priority visible while spells and triggers settle.
    seats[0].hand.push("Plains".into());
    seats[1].add("Mountain", 1);
    seats[1].hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let size = recipe.size;
    let pool = match recipe.state.as_str() {
        "necro-pay-life" => {
            env.fixture_game_mut().state.players[0].life = 16 * size as i32;
            return;
        }
        // Sol Ring, Consign and N replicate payments.
        "consign-replicate" => format!("{}U", size + 1),
        "flesh-duplicate-vanishing" => "U".repeat(2 * size),
        "mind-twist-necro" => format!("{size}B"),
        "splinter-twin-board" => "2RR".into(),
        _ => return,
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
}

pub(super) fn checkpoints(recipe: &Recipe, root: &Env) -> Vec<(String, Env)> {
    use ActionSpaceKind::*;
    let size = recipe.size;
    match recipe.state.as_str() {
        "necro-pay-life" => {
            let trigger = before_resolution(end_step_trigger(root), false);
            let payment = advance_to(follow(&trigger, &[("resolve", 0)]), Modal);
            let offers = payment.action_count().unwrap();
            assert!(offers > 1 && offers <= 64, "{offers} payment offers");
            vec![("resolution".into(), trigger), ("payment".into(), payment)]
        }
        "consign-replicate" => {
            // Sol Ring on the stack beneath N prowess triggers.
            let stacked = settle_triggers(follow(root, &[("cast", 0)]));
            let count = follow(&stacked, &[("cast", 0)]);
            assert_eq!(count.action_space_kind(), Some(Modal));
            assert_eq!(count.action_count().unwrap(), size + 1);
            let targets = follow(&count, &[("choice", size)]);
            assert_eq!(targets.action_space_kind(), Some(ChooseTarget));
            assert_eq!(targets.action_count().unwrap(), size + 1);
            let mut copies = follow(&targets, &[("choice", 0)]);
            copies = advance_to(copies, ChooseTarget);
            vec![
                ("replicate-count".into(), count),
                ("targets".into(), targets),
                ("copy-targets".into(), copies),
            ]
        }
        "flesh-duplicate-vanishing" => {
            let mut env = root.fork().unwrap();
            let mut copy = None;
            for _ in 0..size {
                let choice = advance_to(follow(&env, &[("cast", 0)]), ChooseTarget);
                assert!(choice.action_count().unwrap() > 1);
                env = settle(follow(&choice, &[("choice", 0)]));
                copy.get_or_insert(choice);
            }
            let upkeep = upkeep_triggers(&env);
            vec![
                ("copy-choice".into(), copy.unwrap()),
                ("vanishing".into(), env),
                ("upkeep".into(), upkeep),
            ]
        }
        "mind-twist-necro" => {
            let x = follow(root, &[("cast", 0)]);
            assert_eq!(x.action_space_kind(), Some(Modal));
            assert_eq!(x.action_count().unwrap(), size + 1);
            let mut cast = follow(&x, &[("choice", size)]);
            cast = advance_to(cast, ChooseTarget);
            let index = actions(&mut cast)
                .iter()
                .position(|action| {
                    matches!(
                        action,
                        Action::ChooseTarget {
                            target: Target::Player(PlayerId(1)),
                            ..
                        }
                    )
                })
                .unwrap();
            let mut resolution = cast.fork().unwrap();
            resolution.step(index as i64).unwrap();
            let resolution = before_resolution(resolution, false);
            let mut after = settle(follow(&resolution, &[("resolve", 0)]));
            let game = after.fixture_game_mut();
            assert_eq!(
                game.state
                    .zones
                    .zone_objects(ZoneType::Exile, PlayerId(1))
                    .len(),
                size
            );
            assert_eq!(
                game.state
                    .zones
                    .zone_objects(ZoneType::Hand, PlayerId(1))
                    .len(),
                size + 1
            );
            vec![("x".into(), x), ("resolution".into(), resolution)]
        }
        "splinter-twin-board" => {
            let ogre = first_permanent(root, "Gray Ogre");
            // The Ogre is the only creature, so its target is forced.
            let enchanted = settle(follow(root, &[("cast", 0)]));
            let mut env = enchanted;
            for _ in 0..size {
                env = settle(follow(&untap(env), &[("activate", 0)]));
            }
            let mut board = env;
            let game = board.fixture_game_mut();
            let ogres = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| game.state[p.object].name == "Gray Ogre")
                .count();
            assert_eq!(ogres, size + 1);
            assert_eq!(game.state.delayed_triggers.len(), size);
            assert!(game.state.permanents[ogre].is_some());
            let exile = end_step_trigger(&board);
            vec![("copies".into(), board), ("end-step".into(), exile)]
        }
        _ => unreachable!(),
    }
}

/// Pay with colorless mana, then order and stack every pending trigger,
/// stopping at the caster's priority above them.
fn settle_triggers(mut env: Env) -> Env {
    for _ in 0..256 {
        if env.action_space_kind() == Some(ActionSpaceKind::Priority)
            && env.current_agent_index() == Some(0)
            && env.fixture_game_mut().state.pending_triggers.is_empty()
        {
            return env;
        }
        let frame = env.fixture_game_mut().semantic_decision_frame().unwrap();
        let colorless = frame
            .offers
            .iter()
            .position(|offer| offer.label.starts_with("Spend {C}"));
        let next = colorless
            .or_else(|| first_action(&mut env, "choice"))
            .unwrap_or(0);
        env.step(next as i64).unwrap();
    }
    panic!("triggers never stacked");
}

fn first_permanent(root: &Env, name: &str) -> PermanentId {
    let mut env = root.fork().unwrap();
    let game = env.fixture_game_mut();
    let object = game
        .state
        .zones
        .battlefield_objects(PlayerId(0))
        .iter()
        .copied()
        .find(|&object| game.state[object].name == name)
        .unwrap();
    game.state.permanent_of(object).unwrap()
}

/// Untap every permanent, as a new turn would.
fn untap(mut env: Env) -> Env {
    let game = env.fixture_game_mut();
    for permanent in game.state.permanents.iter_mut().flatten() {
        permanent.tapped = false;
        permanent.summoning_sick = false;
    }
    env.scenario_refresh().unwrap();
    env
}

/// Play on to player 0's next upkeep and stop at its first decision with
/// a trigger waiting.
fn upkeep_triggers(root: &Env) -> Env {
    let mut env = root.fork().unwrap();
    let start = env.fixture_game_mut().state.turn.turn_number;
    for _ in 0..1024 {
        let game = env.fixture_game_mut();
        if game.state.turn.turn_number > start
            && game.state.turn.active_player == PlayerId(0)
            && game.state.turn.current_step_kind() == StepKind::Upkeep
            && !game.state.stack_objects.is_empty()
        {
            return env;
        }
        let offered = actions(&mut env);
        let next = offered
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
        env.step(next as i64).unwrap();
        assert!(!env.is_game_over());
    }
    panic!("never reached the upkeep triggers");
}
