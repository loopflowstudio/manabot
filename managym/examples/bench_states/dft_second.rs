//! Aetherdrift second cohort: speed CDAs/discounts, restricted Exhaust, EndOfCombat,
//! division targets, delayed Remembered combat watchers, exact-MV search, and TapCost::another.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State,
    Target,
};
use managym::{
    flow::turn::StepKind,
    state::{effect::EffectDuration, mana::Mana, player::ManaPayment},
};

const MENDICANT: &str = "Mendicant Core, Guidelight";
const REDSHIFT: &str = "Redshift, Rocketeer Chief";
const SAMUT: &str = "Samut, the Driving Force";
const HOWLSQUAD: &str = "Howlsquad Heavy";
const SKYCYCLE: &str = "Cloudspire Skycycle";
const HOWLER: &str = "Captain Howler, Sea Scourge";
const BAY: &str = "Repurposing Bay";
const GLIDECAR: &str = "Voyager Glidecar";

pub(super) const STATES: &[State] = &[
    State::new(
        "dft-mendicant-chain",
        "Mendicant Core at max speed chains N Nesting Bots, copying each to grow artifact count and CDA power",
    ),
    State::new(
        "dft-redshift-exhaust",
        "Redshift with power 2+N beside N lands pays Exhaust and selects N distinct permanents from hand",
    ),
    State::new(
        "dft-samut-speed",
        "Samut beside N creatures and N noncreature spells in hand raises speed from 1 to 2 in combat",
    ),
    State::new(
        "dft-howlsquad-combats",
        "N Howlsquad Heavies at max speed create N EndOfCombat forced-attack Goblins and expire them before an extra combat",
    ),
    State::new(
        "dft-skycycle-division",
        "Cloudspire Skycycle enters beside N distinct creatures and Vehicles, choosing two targets to split two counters",
    ),
    State::new(
        "dft-howler-triggers",
        "Captain Howler accumulates N delayed Remembered combat-damage watchers across N double-strike Fencing Aces",
    ),
    State::new(
        "dft-repurposing-search",
        "Repurposing Bay sacrifices one of N MV-1 artifacts and searches a 60-card artifact library for N MV-2 matches",
    ),
    State::new(
        "dft-glidecar-taps",
        "Crewed Voyager Glidecar pays TapCost(another=true, 3) sequentially across N distinct untapped creatures",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, _opp] = seats;
    match name {
        "dft-mendicant-chain" => {
            own.add(MENDICANT, 1);
            own.hand
                .extend(std::iter::repeat_n("Nesting Bot".into(), n));
        }
        "dft-redshift-exhaust" => {
            own.add(REDSHIFT, 1);
            own.cycle(
                &["Mountain", "Forest", "Wastewood Verge", "Riverpyre Verge"],
                n,
            );
            own.hand.extend(hob::vanilla_creatures(n));
        }
        "dft-samut-speed" => {
            own.add(SAMUT, 1);
            for land in ["Island", "Swamp", "Forest"] {
                own.add(land, 1);
            }
            own.battlefield.extend(hob::vanilla_creatures(n));
            own.hand.extend(
                [
                    "Divination",
                    "Outpace Oblivion",
                    "Momentum Breaker",
                    "Point the Way",
                ]
                .into_iter()
                .cycle()
                .take(n)
                .map(String::from),
            );
        }
        "dft-howlsquad-combats" => {
            own.add(HOWLSQUAD, n);
            own.hand.push("Waves of Aggression".into());
        }
        "dft-skycycle-division" => {
            let creatures = n / 2;
            let vehicles = n - creatures;
            own.battlefield.extend(hob::vanilla_creatures(creatures));
            own.cycle(
                &[
                    "Veloheart Bike",
                    "Rover Blades",
                    "Rangers' Refueler",
                    "Cargo Ship",
                ],
                vehicles,
            );
            own.hand.push(SKYCYCLE.into());
        }
        "dft-howler-triggers" => {
            own.add(HOWLER, 1);
            own.add("Fencing Ace", n);
            own.hand.extend(std::iter::repeat_n("Skycrash".into(), n));
            // Keep enough library cards for N cycling draws + 2N combat-damage draws.
            own.library_top = vec!["Plains".into(); 3 * n + 8];
        }
        "dft-repurposing-search" => {
            own.add(BAY, 1);
            own.add("Sol Ring", n);
            let mv2 = hob::distinct_cards(n, |c| {
                c.types.is_artifact()
                    && c.mana_cost
                        .as_ref()
                        .is_some_and(|m| m.x == 0 && m.mana_value == 2)
            });
            let filler = hob::distinct_cards(12, |c| {
                c.types.is_artifact()
                    && c.mana_cost
                        .as_ref()
                        .is_some_and(|m| m.x == 0 && m.mana_value != 2)
            });
            own.library_top.extend(mv2);
            own.library_top
                .extend(filler.into_iter().cycle().take(60usize.saturating_sub(n)));
        }
        "dft-glidecar-taps" => {
            own.add(GLIDECAR, 1);
            own.add("Gray Ogre", 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let n = recipe.size;
    let g = env.fixture_game_mut();
    g.mana_payment = [ManaPayment::Auto; 2];
    g.state.players[1].life = 10_000;
    let pool = match recipe.state.as_str() {
        "dft-mendicant-chain" => {
            g.state.players[0].speed = 4;
            "W".repeat(2 * n)
        }
        "dft-redshift-exhaust" => {
            let chief = permanent(env, REDSHIFT);
            let state = &mut *env.fixture_game_mut().state;
            state.permanents[chief]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, n as i32);
            // Redshift power is 2+n (restricted to activations); with n lands and 4 floating,
            // Exhaust ({10}{R}{G}) requires Redshift's restricted mana even at N=4.
            "4".into()
        }
        "dft-samut-speed" => {
            g.state.players[0].speed = 1;
            return;
        }
        "dft-howlsquad-combats" => {
            g.state.players[0].speed = 4;
            let state = &mut *g.state;
            for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
                if state.objects[p.object.slot()].name == HOWLSQUAD {
                    p.change_counters(CounterKind::Fire, index as i32 + 1);
                }
            }
            return;
        }
        "dft-skycycle-division" => {
            let state = &mut *g.state;
            for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
                if matches!(
                    state.objects[p.object.slot()].name.as_str(),
                    "Veloheart Bike" | "Rover Blades" | "Rangers' Refueler" | "Cargo Ship"
                ) {
                    p.change_counters(CounterKind::Fire, index as i32 + 1);
                }
            }
            "2RW".into()
        }
        "dft-howler-triggers" => {
            let state = &mut *g.state;
            for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
                if state.objects[p.object.slot()].name == "Fencing Ace" {
                    p.change_counters(CounterKind::Fire, index as i32 + 1);
                }
            }
            "R".repeat(n)
        }
        "dft-repurposing-search" => {
            let state = &mut *g.state;
            for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
                if state.objects[p.object.slot()].name == "Sol Ring" {
                    p.change_counters(CounterKind::Fire, index as i32 + 1);
                }
            }
            "2".into()
        }
        "dft-glidecar-taps" => {
            let state = &mut *g.state;
            for (index, p) in state.permanents.iter_mut().flatten().enumerate() {
                let name = state.objects[p.object.slot()].name.as_str();
                if name != GLIDECAR && name != "Gray Ogre" && name != "Mountain" {
                    p.change_counters(CounterKind::Fire, index as i32 + 1);
                }
            }
            return;
        }
        _ => unreachable!(),
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
}

type Points = Vec<(String, Env)>;

fn cast_named(env: &mut Env, name: &str) {
    let offered = actions(env);
    let g = env.fixture_game_mut();
    let idx = offered
        .iter()
        .position(
            |a| matches!(a, Action::CastSpell { object, .. } if g.state[*object].name == name),
        )
        .unwrap_or_else(|| {
            let names: Vec<_> = offered
                .iter()
                .map(|a| match a {
                    Action::CastSpell { object, .. } => format!("Cast({})", g.state[*object].name),
                    other => format!("{other:?}"),
                })
                .collect();
            let hand: Vec<_> = g
                .state
                .zones
                .zone_objects(managym::state::zone::ZoneType::Hand, PlayerId(0))
                .iter()
                .map(|&o| g.state[o].name.clone())
                .collect();
            panic!(
                "no cast offer for {name}; step={:?}, pool={:?}, hand={hand:?}, offered={names:?}",
                g.state.turn.current_step_kind(),
                g.state.players[0].mana_pool
            )
        });
    env.step(idx as i64).unwrap();
}

fn mendicant_chain(mut env: Env, n: usize) -> Points {
    for _ in 0..n - 1 {
        cast_named(&mut env, "Nesting Bot");
        env = advance_to(env, ActionSpaceKind::PayOrNot);
        choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
        env = settle(env);
    }
    let core = permanent(&mut env, MENDICANT);
    assert_eq!(
        env.fixture_game_mut().characteristics(core).power,
        (1 + 2 * (n - 1)) as i32
    );
    let priority = env.fork().unwrap();
    cast_named(&mut env, "Nesting Bot");
    let copy_trigger = until(env, "Mendicant copy trigger", |e| {
        let g = e.fixture_game_mut();
        g.state.stack_objects.len() == 2 && g.state.priority.consecutive_passes == 1
    });
    let pay_copy = follow(&copy_trigger, &[("resolve", 0)]);
    assert_eq!(
        pay_copy.action_space_kind(),
        Some(ActionSpaceKind::PayOrNot)
    );
    let mut paid = pay_copy.fork().unwrap();
    choose(&mut paid, |a| matches!(a, Action::PayCost { .. }));
    let resolve_copy = until(paid, "Mendicant spell copy", |e| {
        let g = e.fixture_game_mut();
        g.state.stack_objects.len() == 2 && g.state.priority.consecutive_passes == 1
    });
    let mut after = settle(resolve_copy.fork().unwrap());
    assert_eq!(
        after.fixture_game_mut().characteristics(core).power,
        (1 + 2 * n) as i32
    );
    vec![
        ("priority".into(), priority),
        ("resolution-copy-trigger".into(), copy_trigger),
        ("pay-copy".into(), pay_copy),
        ("resolution-copy".into(), resolve_copy),
    ]
}

fn redshift_exhaust(mut env: Env, n: usize) -> Points {
    let priority = env.fork().unwrap();
    let chief = permanent(&mut env, REDSHIFT);
    choose(
        &mut env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == chief),
    );
    let resolution = before_resolution(env, false);
    let mut select = follow(&resolution, &[("resolve", 0)]);
    assert_eq!(
        select.action_space_kind(),
        Some(ActionSpaceKind::LookAndSelect)
    );
    assert_eq!(select.action_count().unwrap(), n + 1);
    let exhaust_select = select.fork().unwrap();
    for _ in 0..n - 1 {
        choose(&mut select, |a| matches!(a, Action::SelectCard { .. }));
    }
    assert_eq!(select.action_count().unwrap(), 2);
    let exhaust_last = select.fork().unwrap();
    choose(&mut select, |a| matches!(a, Action::SelectCard { .. }));
    let mut done = settle(select);
    // All N permanent cards from hand entered the battlefield.
    let creatures = done
        .fixture_game_mut()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| p.controller == PlayerId(0))
        .count();
    // Redshift + n lands + Mountain + n dropped creatures.
    assert_eq!(creatures, 2 * n + 2);
    vec![
        ("priority".into(), priority),
        ("resolution".into(), resolution),
        ("exhaust-select".into(), exhaust_select),
        ("exhaust-last".into(), exhaust_last),
    ]
}

fn samut_speed(env: Env, n: usize) -> Points {
    let priority = env.fork().unwrap();
    let mut attack = combat(&env, false).expect("Samut and creatures attack");
    let attack_point = attack.fork().unwrap();
    let samut = permanent(&mut attack, SAMUT);
    // Attack with Samut (first strike, haste) so speed increases from 1 to 2.
    while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let offered = actions(&mut attack);
        let idx = offered
            .iter()
            .position(|a| {
                matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == samut)
            })
            .or_else(|| {
                offered
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
            })
            .unwrap();
        attack.step(idx as i64).unwrap();
    }
    let speed_up = until(attack, "inherent speed trigger", |e| {
        let g = e.fixture_game_mut();
        g.state.turn.history[0].speed_trigger_fired
            && g.state.stack_objects.len() == 1
            && g.state.priority.consecutive_passes == 1
    });
    let mut post = follow(&speed_up, &[("resolve", 0)]);
    assert_eq!(post.fixture_game_mut().state.players[0].speed, 2);
    post = until(post, "postcombat main phase", |e| {
        e.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
            && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            && e.current_agent_index().unwrap() == 0
    });
    assert!(post.action_count().unwrap() >= 4);
    let _ = n;
    vec![
        ("priority-speed-1".into(), priority),
        ("attack".into(), attack_point),
        ("resolution-speed-up".into(), speed_up),
        ("postcombat-speed-2".into(), post),
    ]
}

fn howlsquad_combats(env: Env, n: usize) -> Points {
    let priority = env.fork().unwrap();
    let mut boc = until(env, "beginning of combat triggers", |e| {
        e.fixture_game_mut().state.turn.current_step_kind() == StepKind::BeginningOfCombat
            && e.action_space_kind() == Some(ActionSpaceKind::OrderTriggers)
    });
    assert_eq!(boc.action_count().unwrap(), n);
    let boc_order = boc.fork().unwrap();
    // Order all N Howlsquad triggers onto the stack, then advance to the last trigger's resolution.
    while boc.action_space_kind() == Some(ActionSpaceKind::OrderTriggers) {
        boc.step(0).unwrap();
    }
    let boc_last = until(boc, "last Howlsquad trigger", |e| {
        let g = e.fixture_game_mut();
        g.state.stack_objects.len() == 1 && g.state.priority.consecutive_passes == 1
    });
    let mut attackers = settle(follow(&boc_last, &[("resolve", 0)]));
    attackers = until(attackers, "declare attackers", |e| {
        e.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker)
    });
    let eoc_records = attackers
        .fixture_game_mut()
        .state
        .effects
        .iter()
        .filter(|e| e.duration == EffectDuration::EndOfCombat)
        .count();
    assert_eq!(eoc_records, n);
    let declare_attackers = attackers.fork().unwrap();
    // Declare all forced Goblin tokens attacking, decline Howlsquad Heavies so they stay ready for mana.
    while attackers.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let offered = actions(&mut attackers);
        let g = attackers.fixture_game_mut();
        let idx = offered
            .iter()
            .position(|a| match a {
                Action::DeclareAttacker {
                    permanent,
                    attack: Some(_),
                    ..
                } => {
                    g.state[g.state.permanents[*permanent].as_ref().unwrap().object].name
                        == "Goblin Token"
                }
                _ => false,
            })
            .or_else(|| {
                offered
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
            })
            .unwrap();
        attackers.step(idx as i64).unwrap();
    }
    let eoc = until(attackers, "end of combat exit", |e| {
        let g = e.fixture_game_mut();
        g.state.turn.current_step_kind() == StepKind::EndOfCombat
            && g.state.priority.consecutive_passes == 1
    });
    let mut post = follow(&eoc, &[("resolve", 0)]);
    assert_eq!(
        post.fixture_game_mut()
            .state
            .effects
            .iter()
            .filter(|e| e.duration == EffectDuration::EndOfCombat)
            .count(),
        0,
        "EndOfCombat records expired on step exit"
    );
    post = until(post, "postcombat main", |e| {
        e.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
            && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            && e.current_agent_index().unwrap() == 0
    });
    // Cast Waves of Aggression funded by Howlsquad Heavy's Goblin-count mana ability.
    cast(&mut post, "Waves of Aggression");
    let mut second_combat = settle(post);
    second_combat = until(second_combat, "second combat declare attackers", |e| {
        e.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker)
    });
    // The N new tokens from the second BoC have EndOfCombat records; the first N do not.
    assert_eq!(
        second_combat
            .fixture_game_mut()
            .state
            .effects
            .iter()
            .filter(|e| e.duration == EffectDuration::EndOfCombat)
            .count(),
        n
    );
    vec![
        ("priority".into(), priority),
        ("boc-order".into(), boc_order),
        ("resolution-boc-last".into(), boc_last),
        ("declare-attackers".into(), declare_attackers),
        ("resolution-end-of-combat".into(), eoc),
        ("second-combat".into(), second_combat),
    ]
}

fn skycycle_division(mut env: Env, n: usize) -> Points {
    let priority = env.fork().unwrap();
    cast(&mut env, SKYCYCLE);
    env = advance_to(env, ActionSpaceKind::ChooseTarget);
    assert_eq!(env.action_count().unwrap(), n);
    let target_1 = env.fork().unwrap();
    choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
    assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
    assert_eq!(env.action_count().unwrap(), n); // n-1 remaining + done
    let target_2 = env.fork().unwrap();
    choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
    let resolution = before_resolution(env, false);
    vec![
        ("priority".into(), priority),
        ("target-1".into(), target_1),
        ("target-2".into(), target_2),
        ("resolution".into(), resolution),
    ]
}

fn howler_triggers(mut env: Env, n: usize) -> Points {
    let aces: Vec<_> = {
        let g = env.fixture_game_mut();
        g.state
            .permanents
            .iter()
            .enumerate()
            .filter_map(|(slot, p)| {
                let p = p.as_ref()?;
                (p.controller == PlayerId(0) && g.state[p.object].name == "Fencing Ace")
                    .then_some(managym::state::game_object::PermanentId(slot))
            })
            .collect()
    };
    assert_eq!(aces.len(), n);
    for &ace in &aces {
        choose(&mut env, |a| {
            matches!(a, Action::ActivateCardAbility { .. })
        });
        env = advance_to(env, ActionSpaceKind::ChooseTarget);
        choose(
            &mut env,
            |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == ace),
        );
        env = settle(env);
    }
    assert_eq!(env.fixture_game_mut().state.delayed_triggers.len(), n);
    let priority = env.fork().unwrap();
    let mut attack = combat(&env, false).expect("Fencing Aces attack");
    while attack.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
        let offered = actions(&mut attack);
        let g = attack.fixture_game_mut();
        let idx = offered
            .iter()
            .position(|a| match a {
                Action::DeclareAttacker {
                    permanent,
                    attack: Some(_),
                    ..
                } => {
                    g.state[g.state.permanents[*permanent].as_ref().unwrap().object].name
                        == "Fencing Ace"
                }
                _ => false,
            })
            .or_else(|| {
                offered
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
            })
            .unwrap();
        attack.step(idx as i64).unwrap();
    }
    let before_first_strike = until(attack, "before first-strike combat damage", |e| {
        let g = e.fixture_game_mut();
        g.state.turn.current_step_kind() == StepKind::DeclareBlockers
            && g.state.priority.consecutive_passes == 1
    });
    let mut first_strike_draws = follow(&before_first_strike, &[("resolve", 0)]);
    assert_eq!(
        first_strike_draws.action_space_kind(),
        Some(ActionSpaceKind::OrderTriggers)
    );
    assert_eq!(first_strike_draws.action_count().unwrap(), n);
    let order_draws = first_strike_draws.fork().unwrap();
    first_strike_draws = settle(first_strike_draws);
    let before_regular = until(first_strike_draws, "before regular combat damage", |e| {
        let g = e.fixture_game_mut();
        g.state.turn.current_step_kind() == StepKind::CombatDamage
            && g.state
                .combat
                .as_ref()
                .is_some_and(|c| c.in_first_strike_damage_step())
            && g.state.priority.consecutive_passes == 1
    });
    let regular_draws = follow(&before_regular, &[("resolve", 0)]);
    assert_eq!(
        regular_draws.action_space_kind(),
        Some(ActionSpaceKind::OrderTriggers)
    );
    assert_eq!(regular_draws.action_count().unwrap(), n);
    vec![
        ("priority-watchers".into(), priority),
        ("resolution-first-strike".into(), before_first_strike),
        ("first-strike-draws".into(), order_draws),
        ("resolution-regular".into(), before_regular),
    ]
}

fn repurposing_search(mut env: Env, n: usize) -> Points {
    let priority = env.fork().unwrap();
    let bay = permanent(&mut env, BAY);
    choose(
        &mut env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == bay),
    );
    assert_eq!(
        env.action_space_kind(),
        Some(ActionSpaceKind::LookAndSelect)
    );
    assert_eq!(env.action_count().unwrap(), n);
    let sac_pick = env.fork().unwrap();
    choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
    let resolution = before_resolution(env, false);
    let search = follow(&resolution, &[("resolve", 0)]);
    assert_eq!(
        search.action_space_kind(),
        Some(ActionSpaceKind::LookAndSelect)
    );
    // n matching MV-2 artifacts + fail to find.
    assert_eq!(search.action_count().unwrap(), n + 1);
    vec![
        ("priority".into(), priority),
        ("sacrifice-pick".into(), sac_pick),
        ("resolution".into(), resolution),
        ("library-search".into(), search),
    ]
}

fn glidecar_taps(mut env: Env, n: usize) -> Points {
    // Crew Glidecar using Gray Ogre so Glidecar itself is an untapped creature (excluded by another=true).
    let car = permanent(&mut env, GLIDECAR);
    let ogre_obj = {
        let ogre = permanent(&mut env, "Gray Ogre");
        env.fixture_game_mut().state.permanents[ogre]
            .as_ref()
            .unwrap()
            .object
    };
    choose(
        &mut env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == car),
    );
    choose(
        &mut env,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre_obj),
    );
    choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
    env = settle(env);
    assert!(env.fixture_game_mut().characteristics(car).is_creature());
    let priority = env.fork().unwrap();
    choose(
        &mut env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == car),
    );
    let mut points = vec![("priority".into(), priority)];
    for pick in 1..=3 {
        assert_eq!(
            env.action_space_kind(),
            Some(ActionSpaceKind::LookAndSelect)
        );
        assert_eq!(
            env.action_count().unwrap(),
            n + 1 - pick,
            "Glidecar itself excluded at tap-{pick}"
        );
        points.push((format!("tap-{pick}"), env.fork().unwrap()));
        choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
    }
    points.push(("resolution".into(), before_resolution(env, false)));
    points
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Points {
    let env = root.fork().unwrap();
    let n = recipe.size;
    match recipe.state.as_str() {
        "dft-mendicant-chain" => mendicant_chain(env, n),
        "dft-redshift-exhaust" => redshift_exhaust(env, n),
        "dft-samut-speed" => samut_speed(env, n),
        "dft-howlsquad-combats" => howlsquad_combats(env, n),
        "dft-skycycle-division" => skycycle_division(env, n),
        "dft-howler-triggers" => howler_triggers(env, n),
        "dft-repurposing-search" => repurposing_search(env, n),
        "dft-glidecar-taps" => glidecar_taps(env, n),
        _ => unreachable!(),
    }
}

#[test]
fn reaches_dft_second_decisions_at_each_size() {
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
