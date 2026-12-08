//! Teenage Mutant Ninja Turtles casting, activation, combat and departure boards.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, CounterKind, Env, Recipe, Seat, State, Target,
};
use managym::{flow::turn::StepKind, state::player::ManaPayment};

const RONIN: &str = "The Last Ronin's Technique";
const JENNIKA: &str = "Jennika's Technique";
const BFF: &str = "Michelangelo, Mutant BFF";
const WEIRDNESS: &str = "Michelangelo, Weirdness to 11";
const MUTAGEN: &str = "Mutagen Token";
const BEAR: &str = "Runeclaw Bear";

pub(super) const STATES: &[State] = &[
    State::new("tmt-sneak-blockers", "The Last Ronin's Technique at declare-blockers priority with two Plains and N unblocked attackers to return; search rolls out each return"),
    State::new("tmt-mutagen-board", "Mutagen Man discounts N Mutagens with four other creatures and no mana; search allocation per rollout grows with the token count"),
    State::new("tmt-weirdness-combat", "Weirdness to 11 adds a counter and Mutant BFF limits blocks on N attackers facing two blockers; search allocation per rollout grows at both block decisions"),
    State::new("tmt-ooze-wipe", "Jennika's Technique kills N counter-bearing Savannah Lions beside The Ooze, producing N Mutagens"),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opp] = seats;
    match name {
        "tmt-sneak-blockers" => {
            seat.cycle(&[BEAR, "Foot Ninjas"], n);
            seat.add("Plains", 2);
            seat.hand.extend([RONIN.into(), "Foot Ninjas".into()]);
        }
        "tmt-mutagen-board" => {
            seat.add("Mutagen Man, Living Ooze", 1);
            seat.add(BEAR, 4);
            seat.cycle(&["token.mutagen"], n);
        }
        "tmt-weirdness-combat" => {
            seat.add(BFF, 1);
            seat.add(WEIRDNESS, 1);
            seat.add(BEAR, n);
            seat.add("Plains", 1);
            seat.cycle(&["token.mutagen"], 1);
            opp.add("Gray Ogre", 2);
        }
        "tmt-ooze-wipe" => {
            seat.add("The Ooze", 1);
            seat.add("Savannah Lions", n);
            seat.add("Mountain", 3);
            seat.hand.push(JENNIKA.into());
        }
        _ => unreachable!(),
    }
    opp.add("Mountain", 1);
    opp.hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    game.mana_payment[0] = ManaPayment::Auto;
    let state = &mut *game.state;
    // Keep combat lethal damage from shortening the search horizon as N grows.
    state.players[1].life = 10_000;
    for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
        match (
            recipe.state.as_str(),
            state.objects[p.object.slot()].name.as_str(),
        ) {
            ("tmt-ooze-wipe", "Savannah Lions") => {
                p.change_counters(CounterKind::PlusOnePlusOne, 1);
            }
            // Distinguish otherwise interchangeable choices at each size.
            ("tmt-sneak-blockers", BEAR | "Foot Ninjas") | ("tmt-mutagen-board", MUTAGEN) => {
                p.change_counters(CounterKind::PlusOnePlusOne, index as i32 + 1);
            }
            // Adding two to the first Bear must not fold it into another attacker.
            ("tmt-weirdness-combat", BEAR) => {
                p.change_counters(CounterKind::PlusOnePlusOne, 3 * index as i32 + 1);
            }
            ("tmt-weirdness-combat", BFF | WEIRDNESS) => p.summoning_sick = true,
            _ => {}
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "tmt-sneak-blockers" => {
            env = combat(root, false).unwrap();
            let turn = env.fixture_game_mut().state.turn.turn_number;
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                choose(&mut env, |a| {
                    matches!(
                        a,
                        Action::DeclareAttacker {
                            attack: Some(_),
                            ..
                        }
                    )
                });
            }
            env = until(env, "Sneak priority", |e| {
                assert_eq!(
                    e.fixture_game_mut().state.turn.turn_number,
                    turn,
                    "missed the Sneak window"
                );
                e.fixture_game_mut().state.turn.current_step_kind() == StepKind::DeclareBlockers
                    && actions(e)
                        .iter()
                        .any(|a| matches!(a, Action::CastSpell { player, .. } if player.0 == 0))
            });
            let priority = env.fork().unwrap();
            cast(&mut env, RONIN);
            env = advance_to(env, ActionSpaceKind::LookAndSelect);
            assert_eq!(
                actions(&mut env)
                    .iter()
                    .filter(|a| matches!(a, Action::SelectCard { .. }))
                    .count(),
                n
            );
            vec![
                ("blockers-priority".into(), priority),
                ("return-attacker".into(), env),
            ]
        }
        "tmt-mutagen-board" => {
            assert_eq!(
                actions(&mut env)
                    .iter()
                    .filter(|a| matches!(a, Action::ActivateAbility { .. }))
                    .count(),
                n
            );
            vec![("priority".into(), env)]
        }
        "tmt-weirdness-combat" => {
            let bear = permanent(&mut env, BEAR);
            let counters = |e: &mut Env| {
                e.fixture_game_mut().state.permanents[bear]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::PlusOnePlusOne)
            };
            let before = counters(&mut env);
            hob::choose_named(&mut env, MUTAGEN);
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == bear),
            );
            let resolution = before_resolution(env, false);
            env = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(counters(&mut env), before + 2);
            let mut blockers = combat(&env, true).unwrap();
            let block = |a: &Action| {
                matches!(
                    a,
                    Action::DeclareBlocker {
                        attacker: Some(_),
                        ..
                    }
                )
            };
            assert_eq!(
                actions(&mut blockers).iter().filter(|a| block(a)).count(),
                n
            );
            let mut second = blockers.fork().unwrap();
            choose(&mut second, block);
            assert_eq!(
                actions(&mut second).iter().filter(|a| block(a)).count(),
                n - 1
            );
            vec![
                ("resolution".into(), resolution),
                ("first-blocker".into(), blockers),
                ("second-blocker".into(), second),
            ]
        }
        "tmt-ooze-wipe" => {
            cast(&mut env, JENNIKA);
            let wipe = before_resolution(env, false);
            let mut order = follow(&wipe, &[("resolve", 0)]);
            assert_eq!(hob::battlefield_named(&mut order, 0, "Savannah Lions"), 0);
            assert_eq!(
                order.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers)
            );
            assert_eq!(order.action_count().unwrap(), n);
            let first_token = until(order.fork().unwrap(), "first Mutagen resolution", |e| {
                let g = e.fixture_game_mut();
                g.state.stack_objects.len() == n && g.state.priority.consecutive_passes == 1
            });
            let mut after = settle(first_token.fork().unwrap());
            assert_eq!(hob::battlefield_named(&mut after, 0, MUTAGEN), n);
            vec![
                ("resolution-wipe".into(), wipe),
                ("order-departures".into(), order),
                ("resolution-entry".into(), first_token),
            ]
        }
        _ => unreachable!(),
    }
}

#[test]
fn reaches_tmt_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            for (label, env) in checkpoints(&super::build(&recipe), &recipe) {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
