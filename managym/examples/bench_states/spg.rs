//! Reality Fracture Special Guests: Necrodominance's life payment and
//! graveyard exile, Consign to Memory's replicate targets, Flesh Duplicate's
//! vanishing, Mind Twist's random discard and Splinter Twin's delayed
//! exiles, each at size.
use super::{
    actions, advance_to, before_resolution, first_action, follow, reach, settle, Recipe, Seat,
    State,
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        env::Env,
    },
    state::{
        game_object::{PlayerId, Target},
        mana::Mana,
        zone::ZoneType,
    },
};

pub(super) const STATES: &[State] = &[
    State::new(
        "necro-pay-life",
        "Necrodominance's end step payment at 16N life, with groups of at most 64 offers",
    ),
    State::new(
        "consign-replicate",
        "Consign to Memory replicated N times against Sol Ring and the prowess triggers of N Monastery Swiftspears; replicate count, original targets and each copy's new targets",
    ),
    State::new(
        "flesh-duplicate-vanishing",
        "N Flesh Duplicates copying N Gray Ogres, then their upkeep time-counter triggers",
    ),
    State::new(
        "mind-twist-necro",
        "Mind Twist for X = N against a hand of 2N + 1 cards whose owner controls Necrodominance, exiling the discarded cards together",
    ),
    State::new(
        "splinter-twin-board",
        "Splinter Twin's Gray Ogre after N activations beside Root Maze and Eye of Ugin; N haste copies and N delayed exiles at the end step",
    ),
];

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

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    use ActionSpaceKind::*;
    let size = recipe.size;
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let following: Vec<(String, Env)> = match recipe.state.as_str() {
        "necro-pay-life" => {
            let trigger = before_resolution(reach(root, "end-step-trigger"), false);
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
            let copies = advance_to(follow(&targets, &[("choice", 0)]), ChooseTarget);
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
            let upkeep = reach(&env, "upkeep-triggers");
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
            let mut cast = advance_to(follow(&x, &[("choice", size)]), ChooseTarget);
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
            cast.step(index as i64).unwrap();
            let resolution = before_resolution(cast, false);
            let mut after = settle(follow(&resolution, &[("resolve", 0)]));
            let zones = &after.fixture_game_mut().state.zones;
            assert_eq!(zones.size(ZoneType::Exile, PlayerId(1)), size);
            assert_eq!(zones.size(ZoneType::Hand, PlayerId(1)), size + 1);
            vec![("x".into(), x), ("resolution".into(), resolution)]
        }
        "splinter-twin-board" => {
            // The Ogre is the only creature, so its target is forced.
            let mut board = settle(follow(root, &[("cast", 0)]));
            let game = board.fixture_game_mut();
            let ogre = game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .copied()
                .find(|&object| game.state[object].name == "Gray Ogre")
                .unwrap();
            for _ in 0..size {
                board = settle(follow(&untap(board), &[("activate", 0)]));
            }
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
            assert!(game.state.permanent_of(ogre).is_some());
            let exile = reach(&board, "end-step-trigger");
            vec![("copies".into(), board), ("end-step".into(), exile)]
        }
        _ => unreachable!(),
    };
    points.extend(following);
    points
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

/// Untap every permanent, as a new turn would.
pub(super) fn untap(mut env: Env) -> Env {
    let game = env.fixture_game_mut();
    for permanent in game.state.permanents.iter_mut().flatten() {
        permanent.tapped = false;
        permanent.without_continuous_control = false;
    }
    env.scenario_refresh().unwrap();
    env
}
