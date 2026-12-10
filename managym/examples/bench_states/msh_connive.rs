//! MSH connive, harness, improvise, staged targeting and token batches.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    settle, until, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State,
    Target, ZoneType,
};
use managym::{
    flow::decision::Decision,
    state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        mana::Mana,
        predicate::CardPredicate,
        stack_object::StackObject,
    },
};

const GIRL: &str = "The Unbeatable Squirrel Girl";
const MODOK: &str = "M.O.D.O.K.";
const LEADER: &str = "Leader, Super-Genius";
const STONE: &str = "The Mind Stone";
const DRONE: &str = "S.H.I.E.L.D. Deployment Drone";
const SAGA: &str = "Avengers: Under Siege";
const VILLAIN: &str = "Volcanic Villain";

pub(super) const STATES: &[State] = &[
    State::new(
        "squirrel-girl-swarm",
        "Squirrel Girl doubles the swarm beside N Squirrel tokens, then attacks into a blocker",
    ),
    State::new(
        "leader-replacements",
        "N Leaders under Sakashima replace M.O.D.O.K.'s connive beside Madame Masque, with N distinct cards in hand",
    ),
    State::new(
        "simultaneous-connivers",
        "Synthetic M.O.D.O.K. activation makes N Ogres split between both players connive in APNAP order",
    ),
    State::new(
        "mind-stone-blink",
        "Harness The Mind Stone and blink a Deployment Drone among N nonland targets",
    ),
    State::new(
        "swordsman-attach",
        "A Villain enters beside Swordsman, N Equipment and N distinct creatures; select both target clauses",
    ),
    State::new(
        "arc-reactor-improvise",
        "Cast Arc Reactor with a Mountain beside N artifacts cycling Clue, Treasure, Sturdy Shield and Robot",
    ),
    State::new(
        "under-siege-treasures",
        "Cast a Villain beside Madame Hydra, Baron Strucker, Yellowjacket and N Villain tokens; resolve chapter III",
    ),
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "squirrel-girl-swarm" => {
            seat.add(GIRL, 1);
            seat.cycle(&["token.squirrel_1_1_g"], size);
            opponent.add("Gray Ogre", 1);
        }
        "leader-replacements" => {
            seat.add("Sakashima of a Thousand Faces", 1);
            seat.add(LEADER, size);
            seat.add(MODOK, 1);
            seat.add("Madame Masque", 1);
            seat.hand.extend(hob::vanilla_creatures(size));
        }
        "simultaneous-connivers" => {
            seat.add(MODOK, 1);
            seat.add("Gray Ogre", size.div_ceil(2));
            opponent.add("Gray Ogre", size / 2);
            for player in [seat, opponent] {
                // A stable hand width isolates ordering and keeps every discard visible.
                player.hand.push("Disenchant".into());
                player.library_top = hob::vanilla_creatures(size.div_ceil(2));
            }
        }
        "mind-stone-blink" => {
            seat.add(STONE, 1);
            seat.add(DRONE, 1);
            seat.add("Gray Ogre", size - 1);
        }
        "swordsman-attach" => {
            seat.add("Swordsman, Sharp Scoundrel", 1);
            seat.add("Gray Ogre", size);
            seat.add("Colossus Hammer", size);
            seat.hand.push(VILLAIN.into());
        }
        "arc-reactor-improvise" => {
            seat.cycle(
                &[
                    "token.clue",
                    "token.treasure",
                    "token.sturdy_shield",
                    "token.robot_villain_2_2",
                ],
                size,
            );
            seat.hand.push("Arc Reactor".into());
        }
        "under-siege-treasures" => {
            seat.add(SAGA, 1);
            seat.cycle(&["token.villain"], size);
            // Install the observers after the existing tokens, without creating
            // N entry triggers during fixture construction.
            seat.library_top.extend(
                [
                    "Baron Strucker, HYDRA Overlord",
                    "Yellowjacket, Heartless Marauder",
                    "Madame Hydra",
                ]
                .map(String::from),
            );
            seat.hand.push(VILLAIN.into());
        }
        _ => unreachable!(),
    }
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    if matches!(
        recipe.state.as_str(),
        "mind-stone-blink" | "swordsman-attach"
    ) {
        // Keep the full target pools distinct through interchangeable-action grouping.
        let game = env.fixture_game_mut();
        let board = game.state.zones.battlefield_objects(PlayerId(0)).to_vec();
        for (i, id) in board.into_iter().enumerate() {
            if matches!(
                game.state[id].name.as_str(),
                "Gray Ogre" | "Colossus Hammer"
            ) {
                let permanent = game.state.permanent_of(id).unwrap();
                game.state.permanents[permanent]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::PlusOnePlusOne, i as i32);
            }
        }
    }
    let pool = match recipe.state.as_str() {
        "squirrel-girl-swarm" => "1GGG",
        "mind-stone-blink" => "5W",
        "swordsman-attach" => "2R",
        "under-siege-treasures" => {
            let saga = permanent(env, SAGA);
            let game = env.fixture_game_mut();
            for name in &recipe.seats[0].library_top {
                game.scenario_force_battlefield(PlayerId(0), name, true)
                    .unwrap();
            }
            game.state.permanents[saga]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Lore, 2);
            "2R"
        }
        _ => return,
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
}

pub(super) fn cast(env: &mut Env, name: &str) {
    let game = env.fixture_game_mut();
    let spell = *game
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(0))
        .iter()
        .find(|&&id| game.state[id].name == name)
        .unwrap();
    choose(
        env,
        |a| matches!(a, Action::CastSpell { object, .. } if *object == spell),
    );
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut env = root.fork().unwrap();
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let n = recipe.size;
    match recipe.state.as_str() {
        "squirrel-girl-swarm" => {
            hob::choose_named(&mut env, GIRL);
            let resolution = before_resolution(env, false);
            let mut swarm = settle(resolution.fork().unwrap());
            assert_eq!(
                hob::battlefield_named(&mut swarm, 0, "Squirrel Token"),
                2 * n + 1
            );
            points.push(("resolution".into(), resolution));
            points.push(("attack".into(), combat(&swarm, false).unwrap()));
            points.push(("block".into(), combat(&swarm, true).unwrap()));
        }
        "leader-replacements" => {
            hob::choose_named(&mut env, MODOK);
            let resolution = before_resolution(env, false);
            env = follow(&resolution, &[("resolve", 0)]);
            points.push(("resolution".into(), resolution));
            for left in (2..=n).rev() {
                let game = env.fixture_game_mut();
                assert!(
                    matches!(game.state.suspended_decision.as_ref().map(|s| &s.decision), Some(Decision::OrderReplacement { candidates, .. }) if candidates.len() == left)
                );
                if left == n || left == 2 {
                    let label = if left == n {
                        "first-order"
                    } else {
                        "last-order"
                    };
                    points.push((label.into(), env.fork().unwrap()));
                }
                choose(&mut env, |a| matches!(a, Action::ChooseMode { .. }));
            }
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Discard));
            points.push(("discard".into(), env));
        }
        "simultaneous-connivers" => {
            hob::choose_named(&mut env, MODOK);
            let mut resolution = before_resolution(env, false);
            let Some(StackObject::ActivatedAbility(ability)) =
                resolution.fixture_game_mut().state.stack_objects.last_mut()
            else {
                unreachable!()
            };
            ability.effects = vec![Effect::connive(ObjectSelector::each(
                ObjectClause::permanent(CardPredicate::subtype("Ogre")),
            ))];
            ability.program = true;
            env = follow(&resolution, &[("resolve", 0)]);
            points.push(("resolution".into(), resolution));
            for seat in 0..2 {
                let count = if seat == 0 { n.div_ceil(2) } else { n / 2 };
                for left in (1..=count).rev() {
                    if left > 1 {
                        assert!(
                            matches!(env.fixture_game_mut().state.suspended_decision.as_ref().map(|s| &s.decision), Some(Decision::ChooseConniver { candidates, player, .. }) if candidates.len() == left && *player == PlayerId(seat))
                        );
                        if left == count {
                            points.push((format!("seat-{seat}-order"), env.fork().unwrap()));
                        }
                        choose(&mut env, |a| matches!(a, Action::ChooseMode { .. }));
                    }
                    assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::Discard));
                    if left == count {
                        points.push((format!("seat-{seat}-discard"), env.fork().unwrap()));
                    }
                    choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
                }
            }
        }
        "mind-stone-blink" => {
            hob::choose_named(&mut env, STONE);
            env = settle(before_resolution(env, false));
            env = until(env, "end-step blink targets", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            assert_eq!(env.action_count().unwrap(), n + 1);
            let drone = permanent(&mut env, DRONE);
            points.push(("blink-target".into(), env.fork().unwrap()));
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseTarget {target: Target::Permanent(id), ..} if *id == drone),
            );
            let resolution = before_resolution(env, false);
            env = settle(resolution.fork().unwrap());
            assert_eq!(hob::battlefield_named(&mut env, 0, "Soldier Token"), 1);
            points.push(("resolution".into(), resolution));
            let next = until(env, "second end-step blink", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::ChooseTarget)
            });
            assert_eq!(next.action_count().unwrap(), n + 2);
            points.push(("second-blink-target".into(), next));
        }
        "swordsman-attach" => {
            cast(&mut env, VILLAIN);
            let resolution = before_resolution(env, false);
            env = advance_to(resolution.fork().unwrap(), ActionSpaceKind::ChooseTarget);
            points.push(("resolution".into(), resolution));
            assert_eq!(env.action_count().unwrap(), n + 1, "Equipment and decline");
            points.push(("equipment".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
            assert_eq!(
                env.action_count().unwrap(),
                n + 2,
                "creatures after Equipment"
            );
            points.push(("creature".into(), env));
        }
        "arc-reactor-improvise" => {
            cast(&mut env, "Arc Reactor");
            env = until(env, "improvise", |e| {
                actions(e)
                    .iter()
                    .any(|a| matches!(a, Action::WaterbendTap { .. }))
            });
            points.push(("tap-artifact".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::WaterbendTap { .. }));
            points.push(("second-tap".into(), env));
        }
        "under-siege-treasures" => {
            cast(&mut env, VILLAIN);
            env = advance_to(env, ActionSpaceKind::OrderTriggers);
            points.push(("villain-entry".into(), env.fork().unwrap()));
            env = until(env, "chapter III", |e| {
                let game = e.fixture_game_mut();
                matches!(game.state.stack_objects.last(), Some(StackObject::TriggeredAbility(trigger)) if trigger.ability_index == 2 && trigger.source_object().is_some_and(|id| game.state[id].name == SAGA))
            });
            let resolution = before_resolution(env, false);
            let mut after = settle(resolution.fork().unwrap());
            assert_eq!(
                hob::battlefield_named(&mut after, 0, "Treasure Token"),
                n + 5
            );
            points.push(("resolution".into(), resolution));
        }
        _ => unreachable!(),
    }
    points
}
