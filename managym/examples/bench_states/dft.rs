//! Aetherdrift token, mobility, speed, discard and untap workloads.
use super::{
    actions, advance_to, before_resolution, follow,
    hob::battlefield_named,
    msh::{choose, permanent},
    msh_connive::cast,
    reach, settle, until, Action, ActionSpaceKind, CounterKind, Env, PlayerId, Recipe, Seat, State,
    Target, ZoneType,
};
use managym::state::{mana::Mana, player::ManaPayment};

pub(super) const STATES: &[State] = &[
    State::new("dft-insect-wipe", "Aatchik makes N Insects, then Fuel the Flames kills them together"),
    State::new("dft-pilot-payment", "Cycle Valor's Flagship for N Pilots, crew Rover Blades with Interface Ace, then saddle Alacrian Jaguar; crew and saddle search grow faster than the number of Pilots"),
    State::new("dft-vanilla-payment", "Post-cycling control: N Insects with three power and distinct charge counts match Pilot contribution and offer width"),
    State::new("dft-speed-board", "Genesis Wave puts N speed permanents into play; combat raises speed over three turns before Spikeshell Harrier reduces it"),
    State::new("dft-discard-batch", "Mind Twist discards N cards under Magmakin Artillerist and Marauding Mako"),
    State::new("dft-end-step-untap", "Unstoppable Plan and Veteran Beastrider untap N tapped nonlands at the end step"),
];
const AATCHIK: &str = "Aatchik, Emerald Radian";
const ENGINE_CARDS: [&str; 5] = [
    "Walking Sarcophagus",
    "Muraganda Raceway",
    "Starting Column",
    "Racers' Scoreboard",
    "Risen Necroregent",
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opp] = seats;
    match name {
        "dft-insect-wipe" => {
            own.hand.extend([AATCHIK.into(), "Fuel the Flames".into()]);
            own.graveyard = vec!["Gray Ogre".into(); n];
        }
        "dft-pilot-payment" | "dft-vanilla-payment" => {
            if name == "dft-pilot-payment" {
                own.hand.push("Valor's Flagship".into());
            } else {
                own.graveyard.push("Valor's Flagship".into());
                own.hand.push("Plains".into());
                own.cycle(&["token.insect_1_1_g"], n);
            }
            for name in [
                "Interface Ace",
                "Cloudspire Captain",
                "Rover Blades",
                "Rangers' Refueler",
                "Alacrian Jaguar",
            ] {
                own.add(name, 1);
            }
        }
        "dft-speed-board" => {
            own.hand.push("Genesis Wave".into());
            own.library_top
                .extend(ENGINE_CARDS.iter().cycle().take(n).map(|s| s.to_string()));
            own.library_top.resize(n.max(6), "Lightning Bolt".into());
            own.add("Fanatical Firebrand", 2);
            opp.add("Island", 5);
            opp.hand.push("Spikeshell Harrier".into());
        }
        "dft-discard-batch" => {
            own.add("Magmakin Artillerist", 1);
            own.add("Marauding Mako", 1);
            own.hand.push("Mind Twist".into());
            own.hand.extend(std::iter::repeat_n("Gray Ogre".into(), n));
        }
        "dft-end-step-untap" => {
            own.add("Unstoppable Plan", 1);
            own.add("Veteran Beastrider", 1);
            own.add("Gray Ogre", n);
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}
pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let g = env.fixture_game_mut();
    g.mana_payment = [ManaPayment::Auto; 2];
    g.state.players[1].life = 200;
    let pool = match recipe.state.as_str() {
        "dft-insect-wipe" => "5BBGR".into(),
        "dft-vanilla-payment" => {
            let state = &mut *g.state;
            // Match the Pilots' legal choices and three-power contribution without a static.
            let insects = state
                .permanents
                .iter_mut()
                .flatten()
                .filter(|p| state.objects[p.object.slot()].name == "Insect Token");
            for (index, p) in insects.enumerate() {
                p.without_continuous_control = true;
                p.change_counters(CounterKind::PlusOnePlusOne, 2);
                p.change_counters(CounterKind::Charge, index as i32);
            }
            return;
        }
        "dft-pilot-payment" => format!("{}W", recipe.size + 2),
        "dft-discard-batch" => format!("{}B", recipe.size),
        "dft-speed-board" => format!("{}GGG", recipe.size.max(6)),
        "dft-end-step-untap" => {
            let state = &mut *g.state;
            for p in state.permanents.iter_mut().flatten() {
                if matches!(
                    state.objects[p.object.slot()].name.as_str(),
                    "Gray Ogre" | "Unstoppable Plan"
                ) {
                    p.tapped = true;
                }
            }
            return;
        }
        _ => unreachable!(),
    };
    g.state.players[0].mana_pool.add(&Mana::parse(&pool), None);
}

type Points = Vec<(String, Env)>;

fn insect_wipe(mut env: Env, n: usize) -> Points {
    cast(&mut env, AATCHIK);
    let spell = before_resolution(env, false);
    let entry = before_resolution(follow(&spell, &[("resolve", 0)]), false);
    let mut env = settle(follow(&entry, &[("resolve", 0)]));
    assert_eq!(battlefield_named(&mut env, 0, "Insect Token"), n);
    cast(&mut env, "Fuel the Flames");
    let wipe = before_resolution(env, false);
    let mut order = follow(&wipe, &[("resolve", 0)]);
    assert_eq!(battlefield_named(&mut order, 0, "Insect Token"), 0);
    if n > 1 {
        assert_eq!(
            order.action_space_kind(),
            Some(ActionSpaceKind::OrderTriggers)
        );
        assert_eq!(order.action_count().unwrap(), n);
    }
    let mut done = settle(order.fork().unwrap());
    assert_eq!(
        done.fixture_game_mut().state.players[1].life,
        200 - n as i32
    );
    vec![
        ("resolution-entry".into(), entry),
        ("resolution-wipe".into(), wipe),
        ("death-triggers".into(), order),
    ]
}

fn pilots(mut env: Env, n: usize) -> Points {
    choose(&mut env, |a| {
        matches!(a, Action::ActivateCardAbility { .. })
    });
    choose(
        &mut env,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
    );
    let burst = until(env, "Pilot trigger above cycling", |e| {
        let g = e.fixture_game_mut();
        g.state.stack_objects.len() == 2 && g.state.priority.consecutive_passes == 1
    });
    let mut env = settle(follow(&burst, &[("resolve", 0)]));
    assert_eq!(battlefield_named(&mut env, 0, "Pilot Token"), n);
    let mut points = vec![("resolution-entry".into(), burst)];
    points.extend(mobility(env, n));
    points
}

fn mobility(mut env: Env, n: usize) -> Points {
    let priority = env.fork().unwrap();
    let ace = permanent(&mut env, "Interface Ace");
    let blades = permanent(&mut env, "Rover Blades");
    choose(
        &mut env,
        |a| matches!(a, Action::ActivateAbility { permanent, ability_index: 1, .. } if *permanent == blades),
    );
    // N tokens plus the Captain, Ace and Jaguar. After crewing, Blades replaces the Jaguar in the saddle offer.
    assert_eq!(env.action_count().unwrap(), n + 3);
    let crew = env.fork().unwrap();
    let ace_card = env.fixture_game_mut().state.permanents[ace]
        .as_ref()
        .unwrap()
        .object;
    choose(
        &mut env,
        |a| matches!(a, Action::SelectCard {object,..} if *object == ace_card),
    );
    choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
    let mut untap = until(env, "Interface Ace untap trigger", |e| {
        let g = e.fixture_game_mut();
        g.state
            .stack_objects
            .last()
            .and_then(|top| top.source_object())
            == Some(ace_card)
            && g.state.priority.consecutive_passes == 1
    });
    assert!(
        untap.fixture_game_mut().state.permanents[ace]
            .as_ref()
            .unwrap()
            .tapped
    );
    let mut env = settle(follow(&untap, &[("resolve", 0)]));
    assert!(
        !env.fixture_game_mut().state.permanents[ace]
            .as_ref()
            .unwrap()
            .tapped
    );
    assert!(env.fixture_game_mut().characteristics(blades).is_creature());
    let jaguar = permanent(&mut env, "Alacrian Jaguar");
    choose(
        &mut env,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == jaguar),
    );
    assert_eq!(
        env.action_space_kind(),
        Some(ActionSpaceKind::LookAndSelect)
    );
    assert_eq!(env.action_count().unwrap(), n + 3);
    vec![
        ("priority".into(), priority),
        ("crew".into(), crew),
        ("resolution-ace".into(), untap),
        ("saddle".into(), env),
    ]
}

fn speed(mut env: Env, n: usize) -> Points {
    let x = n.max(6);
    cast(&mut env, "Genesis Wave");
    choose(
        &mut env,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == x),
    );
    let mut env = advance_to(env, ActionSpaceKind::LookAndSelect);
    let mut points = Vec::new();
    for i in 0..n {
        if i + 1 == n {
            assert_eq!(env.fixture_game_mut().state.players[0].speed, 0);
            points.push(("last-engine-entry".into(), env.fork().unwrap()));
        }
        choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
    }
    let mut env = settle(env);
    let count: usize = ENGINE_CARDS
        .iter()
        .map(|name| battlefield_named(&mut env, 0, name))
        .sum();
    assert_eq!(count, n);
    assert_eq!(env.fixture_game_mut().state.players[0].speed, 1);
    for to in 2..=4 {
        env = until(env, "active player's attack", |e| {
            e.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker)
                && e.fixture_game_mut().active_player() == PlayerId(0)
        });
        choose(&mut env, |a| {
            matches!(
                a,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
        env = until(env, "inherent speed trigger", |e| {
            let g = e.fixture_game_mut();
            g.state.turn.history[0].speed_trigger_fired
                && g.state.stack_objects.len() == 1
                && g.state.priority.consecutive_passes == 1
        });
        points.push((format!("resolution-speed-{to}"), env.fork().unwrap()));
        env = follow(&env, &[("resolve", 0)]);
        assert_eq!(env.fixture_game_mut().state.players[0].speed, to);
    }
    let game = env.fixture_game_mut();
    let harrier = *game
        .state
        .zones
        .zone_objects(ZoneType::Hand, PlayerId(1))
        .iter()
        .find(|&&id| game.state[id].name == "Spikeshell Harrier")
        .unwrap();
    let cast_harrier =
        |a: &Action| matches!(a, Action::CastSpell { object, .. } if *object == harrier);
    env = until(env, "opponent's main phase", |e| {
        actions(e).iter().any(cast_harrier)
    });
    choose(&mut env, cast_harrier);
    env = advance_to(env, ActionSpaceKind::ChooseTarget);
    let walker = permanent(&mut env, "Walking Sarcophagus");
    choose(
        &mut env,
        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == walker),
    );
    let down = before_resolution(env, false);
    let mut done = follow(&down, &[("resolve", 0)]);
    assert_eq!(done.fixture_game_mut().state.players[0].speed, 3);
    points.push(("resolution-harrier".into(), down));
    points
}

fn discard(mut env: Env, n: usize) -> Points {
    cast(&mut env, "Mind Twist");
    choose(
        &mut env,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
    );
    choose(&mut env, |a| {
        matches!(
            a,
            Action::ChooseTarget {
                target: Target::Player(PlayerId(0)),
                ..
            }
        )
    });
    let resolution = before_resolution(env, false);
    let order = follow(&resolution, &[("resolve", 0)]);
    assert_eq!(
        order.action_space_kind(),
        Some(ActionSpaceKind::OrderTriggers)
    );
    let mut done = settle(order.fork().unwrap());
    let mako = permanent(&mut done, "Marauding Mako");
    let g = done.fixture_game_mut();
    assert_eq!(
        g.state.permanents[mako]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        n as i32
    );
    assert_eq!(g.state.players[1].life, 200 - n as i32);
    vec![
        ("resolution".into(), resolution),
        ("discard-triggers".into(), order),
    ]
}

fn untap(env: Env, n: usize) -> Points {
    let order = reach(&env, "order");
    let tapped = |e: &mut Env| {
        let g = e.fixture_game_mut();
        g.state
            .permanents
            .iter()
            .flatten()
            .filter(|p| p.tapped && g.state[p.object].name == "Gray Ogre")
            .count()
    };
    let mut points = vec![("end-step-order".into(), order.fork().unwrap())];
    for index in 0..2 {
        let env = follow(&order, &[("choice", index)]);
        let mut resolution = until(env, "first untap trigger", |e| {
            let g = e.fixture_game_mut();
            g.state.stack_objects.len() == 2 && g.state.priority.consecutive_passes == 1
        });
        assert_eq!(tapped(&mut resolution), n);
        let g = resolution.fixture_game_mut();
        let source = g
            .state
            .stack_objects
            .last()
            .unwrap()
            .source_object()
            .unwrap();
        let plan_first = g.state[source].name == "Unstoppable Plan";
        let mut done = follow(&resolution, &[("resolve", 0)]);
        assert_eq!(tapped(&mut done), 0);
        let plan = permanent(&mut done, "Unstoppable Plan");
        assert_eq!(
            done.fixture_game_mut().state.permanents[plan]
                .as_ref()
                .unwrap()
                .tapped,
            !plan_first
        );
        let label = if plan_first {
            "resolution-plan"
        } else {
            "resolution-beastrider"
        };
        points.push((label.into(), resolution));
    }
    assert_ne!(points[1].0, points[2].0);
    points
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Points {
    let env = root.fork().unwrap();
    let n = recipe.size;
    match recipe.state.as_str() {
        "dft-insect-wipe" => insect_wipe(env, n),
        "dft-pilot-payment" => pilots(env, n),
        "dft-vanilla-payment" => mobility(env, n),
        "dft-speed-board" => speed(env, n),
        "dft-discard-batch" => discard(env, n),
        "dft-end-step-untap" => untap(env, n),
        _ => unreachable!(),
    }
}
