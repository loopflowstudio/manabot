//! Lorwyn Eclipsed final cohort: conspire, token-creation replacement, stack
//! sweeps, behold by creature type, per-player sparing, all-colors hexproof,
//! graveyard entry batches and linked-exile casting.
use super::{
    actions, msh::permanent, msh_connive::cast, settle, Action, ActionSpaceKind, Env, Recipe, Seat,
    State,
};
use managym::state::{game_object::AttachmentTarget, mana::Mana, zone::ZoneType};

pub(super) const STATES: &[State] = &[
    State::new(
        "raiding-schemes-conspire",
        "Lightning Bolt gains two instances of conspire from two Raiding Schemes beside N red Gray Ogres",
    ),
    State::new(
        "mirrormind-crown-tokens",
        "United Front for X = N under Doubling Season with Mirrormind Crown on Gray Ogre; replacement order, optional copies and the copied batch",
    ),
    // The observation holds 32 stack rows: 2N plus the Answer.
    State::sized(
        "glen-elendra-stack-sweep",
        "Glen Elendra's Answer counters N opposing Lightning Bolts and N Shivan Dragon activations",
        &[4, 8, 15],
    ),
    State::new(
        "celestial-reunion-behold",
        "Celestial Reunion beholds two of a chosen type among N Changelings and N creature cards of four types, then searches N creature cards",
    ),
    State::new(
        "winnowing-board",
        "Winnowing chooses a creature per player over N creatures of four kinds on each side",
    ),
    State::new(
        "tam-vivid-hexproof",
        "Tam grants hexproof from each color to N Gray Ogres beside N artifacts, then makes one all colors",
    ),
    State::new(
        "twilight-diviner-batch",
        "Bloodline Bidding returns N Llanowar Elves at once beside Twilight Diviner, which copies one of them",
    ),
    State::new(
        "maralen-exile-casts",
        "N Llanowar Elves enter beside Maralen, each exiling two opposing cards; cast offers scan 2N linked cards",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "raiding-schemes-conspire" => {
            seat.add("Raiding Schemes", 2);
            seat.add("Gray Ogre", n);
            seat.hand.push("Lightning Bolt".into());
        }
        "mirrormind-crown-tokens" => {
            seat.add("Mirrormind Crown", 1);
            seat.add("Gray Ogre", 1);
            seat.add("Doubling Season", 1);
            seat.hand.push("United Front".into());
        }
        "glen-elendra-stack-sweep" => {
            seat.hand.push("Glen Elendra's Answer".into());
            opponent.add("Shivan Dragon", 1);
            opponent.hand = vec!["Lightning Bolt".into(); n];
        }
        "celestial-reunion-behold" => {
            seat.add("Changeling Wayfinder", n);
            let cards = [
                "Gray Ogre",
                "Llanowar Elves",
                "Savannah Lions",
                "Hill Giant",
            ];
            seat.hand
                .extend(cards.iter().cycle().take(n).map(|name| name.to_string()));
            seat.hand.push("Celestial Reunion".into());
            seat.library_top = vec!["Gray Ogre".into(); n];
        }
        "winnowing-board" => {
            for player in [&mut *seat, &mut *opponent] {
                player.cycle(
                    &[
                        "Gray Ogre",
                        "Llanowar Elves",
                        "Savannah Lions",
                        "Changeling Wayfinder",
                    ],
                    n,
                );
            }
            seat.hand.push("Winnowing".into());
        }
        "tam-vivid-hexproof" => {
            seat.add("Tam, Mindful First-Year", 1);
            seat.add("Gray Ogre", n);
            seat.add("Prophetic Prism", n);
        }
        "twilight-diviner-batch" => {
            seat.add("Twilight Diviner", 1);
            seat.graveyard = vec!["Llanowar Elves".into(); n];
            seat.hand.push("Bloodline Bidding".into());
        }
        "maralen-exile-casts" => {
            seat.add("Maralen, Fae Ascendant", 1);
            seat.entered = vec!["Llanowar Elves".into(); n];
            opponent.library_top = vec!["Gray Ogre".into(); 2 * n];
        }
        _ => unreachable!(),
    }
    // An instant the caster could always respond with keeps trivial skipping
    // from running past the resolution into combat.
    seat.add("Mountain", 1);
    seat.hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    if recipe.state == "mirrormind-crown-tokens" {
        let crown = permanent(env, "Mirrormind Crown");
        let ogre = permanent(env, "Gray Ogre");
        let state = &mut env.fixture_game_mut().state;
        let host = state.permanents[ogre].as_ref().unwrap().object;
        state.permanents[crown].as_mut().unwrap().attached_to =
            Some(AttachmentTarget::Permanent(host));
    }
    let n = recipe.size;
    let (own, theirs) = match recipe.state.as_str() {
        "raiding-schemes-conspire" => ("R".into(), String::new()),
        // The Mountain supplies the last of X.
        "mirrormind-crown-tokens" => (format!("{}WW", n - 1), String::new()),
        "glen-elendra-stack-sweep" => ("2UU".into(), "R".repeat(2 * n)),
        "celestial-reunion-behold" => ("4G".into(), String::new()),
        "winnowing-board" => ("4WW".into(), String::new()),
        "twilight-diviner-batch" => ("6BB".into(), String::new()),
        _ => (String::new(), String::new()),
    };
    for (player, mana) in [own, theirs].iter().enumerate() {
        if !mana.is_empty() {
            env.fixture_game_mut().state.players[player]
                .mana_pool
                .add(&Mana::parse(mana), None);
        }
    }
}

/// Take the first offer that is not a refusal, so optional costs are paid and
/// optional picks are made.
fn accept(env: &mut Env, creature_type: &str) {
    let offers = actions(env);
    let index = if env.action_space_kind() == Some(ActionSpaceKind::Modal) {
        let frame = env.fixture_game_mut().semantic_decision_frame().unwrap();
        let labels: Vec<_> = frame.offers.iter().map(|o| o.label.as_str()).collect();
        mode(&labels, creature_type)
    } else {
        offers
            .iter()
            .position(|a| !matches!(a, Action::Decline { .. } | Action::PassPriority { .. }))
            .unwrap_or(0)
    };
    env.step(index as i64).unwrap();
}

/// The largest X; otherwise the board's creature type, through the paged type
/// menu when there is one; otherwise the first mode.
fn mode(labels: &[&str], creature_type: &str) -> usize {
    if labels[0].starts_with("X = ") {
        return labels.len() - 1;
    }
    labels
        .iter()
        .position(|label| {
            let page = label
                .strip_prefix("Types ")
                .and_then(|range| range.split_once(" through "));
            match page {
                Some((first, last)) => first <= creature_type && creature_type <= last,
                None => label.split(' ').any(|word| word == creature_type),
            }
        })
        .unwrap_or(0)
}

/// Finish the announcement, recording each kind of decision once.
fn announce(env: &mut Env, creature_type: &str, points: &mut Vec<(String, Env)>) {
    let mut seen = Vec::new();
    for _ in 0..256 {
        let kind = env.action_space_kind();
        if kind == Some(ActionSpaceKind::Priority) {
            return;
        }
        // Different choices share `Modal`; the first offer's first word
        // tells an X from a type menu.
        let head = (kind == Some(ActionSpaceKind::Modal)).then(|| {
            let frame = env.fixture_game_mut().semantic_decision_frame().unwrap();
            let words = frame.offers[0].label.split_whitespace().next();
            words.unwrap_or_default().to_owned()
        });
        let key = (kind, head);
        if !seen.contains(&key) {
            seen.push(key);
            points.push((format!("choice-{}", seen.len()), env.fork().unwrap()));
        }
        accept(env, creature_type);
    }
    panic!("the announcement never returned priority");
}

fn count(env: &mut Env, zone: ZoneType) -> usize {
    let game = env.fixture_game_mut();
    [0, 1]
        .into_iter()
        .map(|player| {
            game.state
                .zones
                .zone_objects(zone, managym::state::game_object::PlayerId(player))
                .len()
        })
        .sum()
}

fn battlefield(env: &mut Env, name: &str) -> usize {
    let state = &env.fixture_game_mut().state;
    state
        .permanents
        .iter()
        .flatten()
        .filter(|p| state[p.object].name == name)
        .count()
}

/// Each board must take the path it exists to measure.
fn reached(env: &mut Env, recipe: &Recipe) {
    let n = recipe.size;
    match recipe.state.as_str() {
        // The Bolt and both copies, whoever each one hits.
        "raiding-schemes-conspire" => {
            let players = &env.fixture_game_mut().state.players;
            assert_eq!(players[0].life + players[1].life, 40 - 3 * 3)
        }
        // The equipped Ogre and twice X copies of it.
        "mirrormind-crown-tokens" => assert_eq!(battlefield(env, "Gray Ogre"), 1 + 2 * n),
        "glen-elendra-stack-sweep" => assert_eq!(battlefield(env, "Faerie Token"), 2 * n),
        "winnowing-board" => assert!(count(env, ZoneType::Graveyard) > 1),
        "tam-vivid-hexproof" => {
            let tam = permanent(env, "Tam, Mindful First-Year");
            assert!(
                env.fixture_game_mut().state.permanents[tam]
                    .as_ref()
                    .unwrap()
                    .tapped
            );
        }
        // The returned Elves and one copy.
        "twilight-diviner-batch" => assert_eq!(battlefield(env, "Llanowar Elves"), n + 1),
        // A beheld type's card goes to the battlefield.
        "celestial-reunion-behold" => assert_eq!(battlefield(env, "Gray Ogre"), 1),
        _ => unreachable!(),
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    // Entry triggers from fixture setup resolve before the measured action.
    if recipe.state == "maralen-exile-casts" {
        super::msh::choose(&mut env, |a| matches!(a, Action::PassPriority { .. }));
        env = settle(env);
        assert!(count(&mut env, ZoneType::Exile) >= 2 * n, "linked exile");
        return vec![("priority".into(), env)];
    }
    let creature_type = match recipe.state.as_str() {
        "twilight-diviner-batch" => "Elf",
        _ => "Ogre",
    };
    let mut points = vec![("priority".into(), env.fork().unwrap())];
    match recipe.state.as_str() {
        "tam-vivid-hexproof" => {
            super::msh::choose(&mut env, |a| matches!(a, Action::ActivateAbility { .. }));
            announce(&mut env, creature_type, &mut points);
        }
        "glen-elendra-stack-sweep" => {
            let pass = |a: &Action| matches!(a, Action::PassPriority { .. });
            super::msh::choose(&mut env, pass);
            let dragon = permanent(&mut env, "Shivan Dragon");
            for _ in 0..n {
                super::msh::choose(
                    &mut env,
                    |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == dragon),
                );
                while env.action_space_kind() != Some(ActionSpaceKind::Priority) {
                    accept(&mut env, creature_type);
                }
                super::msh::choose(&mut env, |a| matches!(a, Action::CastSpell { .. }));
                while env.action_space_kind() != Some(ActionSpaceKind::Priority) {
                    accept(&mut env, creature_type);
                }
            }
            // An opponent left with only a pass is passed for them.
            if env.fixture_game_mut().state.stack_objects.len() == 2 * n
                && !actions(&mut env)
                    .iter()
                    .any(|a| matches!(a, Action::CastSpell { .. }))
            {
                super::msh::choose(&mut env, pass);
            }
            assert_eq!(env.fixture_game_mut().state.stack_objects.len(), 2 * n);
            points.push(("full-stack".into(), env.fork().unwrap()));
            cast(&mut env, "Glen Elendra's Answer");
            announce(&mut env, creature_type, &mut points);
        }
        state => {
            let spell = match state {
                "raiding-schemes-conspire" => "Lightning Bolt",
                "mirrormind-crown-tokens" => "United Front",
                "celestial-reunion-behold" => "Celestial Reunion",
                "winnowing-board" => "Winnowing",
                "twilight-diviner-batch" => "Bloodline Bidding",
                _ => unreachable!(),
            };
            cast(&mut env, spell);
            announce(&mut env, creature_type, &mut points);
        }
    }
    points.push(("on-stack".into(), env.fork().unwrap()));
    // Resolve the stack.
    for _ in 0..256 {
        if env.fixture_game_mut().state.stack_objects.is_empty()
            && env.action_space_kind() == Some(ActionSpaceKind::Priority)
        {
            break;
        }
        if env.action_space_kind() != Some(ActionSpaceKind::Priority)
            && !points.iter().any(|(name, _)| name == "resolving")
        {
            points.push(("resolving".into(), env.fork().unwrap()));
        }
        if env.action_space_kind() == Some(ActionSpaceKind::Priority) {
            super::msh::choose(&mut env, |a| matches!(a, Action::PassPriority { .. }));
        } else {
            accept(&mut env, creature_type);
        }
    }
    assert!(env.fixture_game_mut().state.stack_objects.is_empty());
    reached(&mut env, recipe);
    points.push(("resolved".into(), env));
    points
}
