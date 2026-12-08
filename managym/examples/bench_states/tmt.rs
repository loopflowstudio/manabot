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
    State::new("tmt-improvised-arsenal-copies", "N Improvised Arsenal copies and N Bears at main-phase priority with seven Mountains; equip and copy offers plus the per-artifact power recomputation grow with both counts"),
    State::new("tmt-don-raph-affinity", "Don & Raph with N Mutagens and N Lightning Bolts in hand under one stacked next-spell affinity grant; cost and affordability per hand spell grow with artifacts"),
    State::sized("tmt-michelangelo-technique-select", "Michelangelo's Technique choosing up to two of the top eight creatures with total mana value six or less", &[8]),
    State::new("tmt-rat-king-sac-three", "Rat King, Verminister with N Rat tokens and N graveyard creatures; the three-Rat sacrifice cost enumerates Rat triples"),
    State::new("tmt-prehistoric-pet-skulk", "N Prehistoric Pets of distinct powers face N Bears of distinct powers at declare-blockers; each block offer reads both layered powers"),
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
        "tmt-improvised-arsenal-copies" => {
            seat.add("Improvised Arsenal", n);
            seat.add(BEAR, n);
            seat.add("Mountain", 7);
        }
        "tmt-don-raph-affinity" => {
            seat.add("Don & Raph, Hard Science", 1);
            seat.add("Island", 2);
            seat.cycle(&["token.mutagen"], n);
            seat.hand.extend(std::iter::repeat_n("Think Twice".to_string(), n));
        }
        "tmt-michelangelo-technique-select" => {
            seat.add("Forest", 5);
            seat.hand.push("Michelangelo's Technique".into());
            seat.library_top = super::hob::vanilla_creatures(8);
        }
        "tmt-rat-king-sac-three" => {
            seat.add("Rat King, Verminister", 1);
            seat.cycle(&["token.rat"], n);
            seat.graveyard.extend(super::hob::vanilla_creatures(n));
        }
        "tmt-prehistoric-pet-skulk" => {
            seat.add("Prehistoric Pet", n);
            opp.add(BEAR, n);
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
            // Pet powers 1,3,5,…; Bear powers 3,5,7,…: Bear j blocks Pet i only when j < i.
            ("tmt-prehistoric-pet-skulk", "Prehistoric Pet") => {
                p.change_counters(CounterKind::PlusOnePlusOne, 2 * index as i32);
            }
            ("tmt-prehistoric-pet-skulk", BEAR) => {
                let bear = (index - recipe.size) as i32;
                p.change_counters(CounterKind::PlusOnePlusOne, 2 * bear + 1);
            }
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
        "tmt-improvised-arsenal-copies" | "tmt-rat-king-sac-three" => {
            vec![("priority".into(), env)]
        }
        "tmt-don-raph-affinity" => {
            use managym::state::{
                ability::ObjectSelector,
                card::CardType,
                cost_modification::{CostModification, CostSubject},
                effect::{Affected, EffectDuration, Modification},
                predicate::CardPredicate,
            };
            // The grant Don & Raph's attack trigger leaves: the next
            // noncreature spell costs {1} less per artifact.
            let grant = Modification::NextSpellCost(std::sync::Arc::new(CostModification::reduce(
                CostSubject::spells(CardPredicate::noncreature()),
                ObjectSelector::each_you_control(CardPredicate::card_type(CardType::Artifact))
                    .count(),
            )));
            env.fixture_game_mut().apply_continuous(
                None,
                managym::state::game_object::PlayerId(0),
                [Affected::Player(managym::state::game_object::PlayerId(0))],
                grant,
                EffectDuration::EndOfTurn,
            );
            // Re-derive the offers so the granted discount shows in them.
            env.fixture_game_mut().scenario_refresh_priority().unwrap();
            vec![("priority".into(), env)]
        }
        "tmt-michelangelo-technique-select" => {
            cast(&mut env, "Michelangelo's Technique");
            vec![(
                "look-and-select".into(),
                advance_to(env, ActionSpaceKind::LookAndSelect),
            )]
        }
        "tmt-prehistoric-pet-skulk" => {
            let blockers = combat(root, true).unwrap();
            vec![("declare-blockers".into(), blockers)]
        }
        _ => unreachable!(),
    }
}

#[test]
fn reaches_tmt_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            for (label, mut env) in checkpoints(&super::build(&recipe), &recipe) {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} {size}",
                    state.name
                );
                if state.name == "tmt-don-raph-affinity" {
                    let game = env.fixture_game_mut();
                    let casts = game
                        .action_space()
                        .unwrap()
                        .actions
                        .iter()
                        .filter(|action| matches!(action, managym::agent::action::Action::CastSpell { .. }))
                        .count();
                    assert!(casts > 0, "Think Twice is castable on two Islands {size}");
                }
            }
        }
    }
}
