//! Secrets of Strixhaven stress boards.
use super::{
    actions, advance_to, before_resolution, combat, first_action, follow,
    hob::{distinct_cards, vanilla_creatures},
    msh::choose,
    msh_connive::cast,
    reach, settle, until, Action, ActionSpaceKind, Env, PlayerId, Recipe, Seat, State, Target,
};
use managym::state::{mana::Mana, permanent::CounterKind};

pub(super) const STATES: &[State] = &[
    State::new(
        "colorstorm-stallion",
        "N Colorstorm Stallions on board casting 5-mana Arcane Omens; orders N Opus triggers and doubles to 2N Ward/Opus Stallions",
    ),
    State::new(
        "emeritus-graveyard-exile",
        "Emeritus of Ideation attacks with N + 8 distinct graveyard cards; 8 sequential exile selections over shrinking graveyard",
    ),
    State::new(
        "tester-tangential-x",
        "Tester of the Tangential with N +1/+1 counters, N Islands and N distinct creatures; beginning-of-combat OptionalManaPaymentX then reflexive MoveCounters target",
    ),
    State::new(
        "spiritcall-token-batch",
        "4 Spiritcall Enthusiasts beside N Hare Apparents casting Hare Apparent; one simultaneous batch of N Rabbit tokens must emit 1 Simultaneous batch and queue 4 triggers",
    ),
    State::new(
        "archaic-twobrid-converge",
        "Magmablood Archaic on board with Magmablood Archaic ({2/R}{2/R}{2/R}) and Wildgrowth Archaic ({2/G}{2/G}) in hand beside N + 2 multi-color lands/rocks",
    ),
    State::new(
        "infusion-life-history",
        "N Infusion statics (Tenured Concocter, Thornfist Striker, Ulna Alley Shopkeep) beside N attacking SOS Pest tokens; repeated life-gain history invalidations",
    ),
    State::new("moment-of-reckoning-targets", "Repeated modes across N battlefield and graveyard targets"),
    State::new("pox-plague-wide-board", "Both seats discard and sacrifice half of N cards and permanents"),
    State::sized("mathemagics-high-x", "X=20 against a 60-card library", &[20]),
    State::new("mathemagics-draw-triggers", "X=6 with N draw triggers on a 64-card library"),
    State::new("witherbloom-affinity-board", "Witherbloom and Orysa priced over N creatures and N spells in hand"),
    State::sized("pay-x-life-announcement", "Vicious Rivalry announcing X across N life and N permanents", &[40, 64, 100]),
    State::new("prismari-storm", "Prismari after N creature casts; Lightning Bolt storms N copies, each retargeting over N creatures and both players"),
    State::sized("paradigm-first-main", "N differently named Paradigm triggers at one first main phase; order them, then take each free copy; the catalog prints five", &[2, 3, 5]),
    State::new("capstone-free-casts", "Improvisation Capstone digs past N lands to four Lightning Bolts; any-number free casts targeting N creatures"),
    State::new("quandrix-cascade", "Quandrix with N Lightning Bolts in hand over a library holding nothing cheaper; cascade exiles all of it"),
    State::new("silverquill-casualty", "Silverquill with N other creatures and N Lightning Bolts; each cast offers every casualty sacrifice"),
    State::new("sparks-copy", "Choreographed Sparks, both modes, over N Lightning Bolts and one creature spell on the stack"),
    State::new("graveyard-exit-triggers", "N Spirit Mascots and Ark of Hunger watch one Rubble Rouser exile; order the batch"),
    State::new("rouser-graveyard-payment", "Rubble Rouser pays Lightning Bolt from a graveyard of N distinct cards"),
    State::new("lute-restricted-mana", "Resonating Lute with N Islands and N Lightning Bolts; granted two-mana abilities against payment plans"),
];

const PARADIGM: &[&str] = &[
    "Germination Practicum",
    "Decorum Dissertation",
    "Echocasting Symposium",
    "Restoration Seminar",
    "Improvisation Capstone",
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "colorstorm-stallion" => {
            seat.add("Colorstorm Stallion", size);
            seat.hand.push("Arcane Omens".into());
        }
        "emeritus-graveyard-exile" => {
            seat.add("Emeritus of Ideation", 1);
            seat.graveyard = distinct_cards(size + 8, |c| !c.types.is_land());
        }
        "tester-tangential-x" => {
            seat.add("Tester of the Tangential", 1);
            seat.add("Island", size);
            seat.battlefield.extend(distinct_cards(size, |c| {
                c.types.is_creature()
                    && c.supertypes.is_empty()
                    && c.abilities.is_empty()
                    && c.activated_abilities.is_empty()
                    && c.mana_abilities.is_empty()
                    && c.triggered_mana_abilities.is_empty()
                    && c.statics.is_empty()
                    && c.replacement_effects.is_empty()
            }));
        }
        "spiritcall-token-batch" => {
            seat.add("Spiritcall Enthusiast", 4);
            seat.add("Hare Apparent", size);
            seat.hand.push("Hare Apparent".into());
        }
        "archaic-twobrid-converge" => {
            seat.add("Magmablood Archaic", 1);
            seat.cycle(
                &[
                    "Plains",
                    "Island",
                    "Swamp",
                    "Mountain",
                    "Forest",
                    "Prophetic Prism",
                    "Bender's Waterskin",
                ],
                size + 2,
            );
            seat.hand.push("Magmablood Archaic".into());
            seat.hand.push("Wildgrowth Archaic".into());
        }
        "infusion-life-history" => {
            seat.cycle(
                &[
                    "Tenured Concocter",
                    "Thornfist Striker",
                    "Ulna Alley Shopkeep",
                ],
                size,
            );
            seat.cycle(&["token.black_green_pest_attack"], size);
        }
        "moment-of-reckoning-targets" => {
            seat.battlefield =
                distinct_cards(size, |c| c.types.is_creature() && !c.types.is_land());
            seat.graveyard = seat.battlefield.clone();
            seat.hand.push("Moment of Reckoning".into());
        }
        "pox-plague-wide-board" => {
            seat.battlefield = vanilla_creatures(size);
            opponent.battlefield = vanilla_creatures(size - 1);
            seat.hand = vanilla_creatures(size - 1);
            opponent.hand = vanilla_creatures(size - 1);
            seat.hand.insert(0, "Pox Plague".into());
        }
        "mathemagics-high-x" | "mathemagics-draw-triggers" => {
            seat.hand.push("Mathemagics".into());
            if name == "mathemagics-high-x" {
                opponent.library_top = vec!["Island".into(); 36];
            } else {
                opponent.add("Clinquant Skymage", size);
                opponent.library_top = vec!["Island".into(); 40];
            }
        }
        "witherbloom-affinity-board" => {
            seat.battlefield = vanilla_creatures(size);
            seat.hand = vec!["Traumatic Critique".into(); size];
            seat.add("Island", 1);
            seat.add("Mountain", 1);
            seat.hand.splice(
                0..0,
                [
                    "Witherbloom, the Balancer".into(),
                    "Orysa, Tide Choreographer".into(),
                ],
            );
        }
        "pay-x-life-announcement" => {
            seat.cycle(&["Gray Ogre", "Runeclaw Bear", "Hill Giant"], size);
            seat.add("Starting Town", 1);
            seat.hand.push("Vicious Rivalry".into());
        }
        "prismari-storm" => {
            seat.add("Prismari, the Inspiration", 1);
            seat.hand = vec!["Llanowar Elves".into(); size];
            seat.hand.push("Lightning Bolt".into());
        }
        "paradigm-first-main" => {
            seat.add("Gray Ogre", 1);
            seat.graveyard = vec!["Gray Ogre".into(); size];
            seat.hand = PARADIGM[..size].iter().map(|&n| n.into()).collect();
            // Each Capstone resolution stops at the first four-drop.
            seat.library_top = vec!["Hill Giant".into(); 8];
        }
        "capstone-free-casts" => {
            opponent.battlefield = vanilla_creatures(size);
            seat.hand.push("Improvisation Capstone".into());
            seat.library_top = vec!["Lightning Bolt".into(); 4];
            seat.library_top.extend(vec!["Island".into(); size]);
        }
        "quandrix-cascade" => {
            seat.add("Quandrix, the Proof", 1);
            seat.hand = vec!["Lightning Bolt".into(); size];
            seat.library_top = vec!["Gray Ogre".into(); size];
        }
        "silverquill-casualty" => {
            seat.battlefield = vanilla_creatures(size);
            seat.add("Silverquill, the Disputant", 1);
            seat.hand = vec!["Lightning Bolt".into(); size];
        }
        "sparks-copy" => {
            seat.hand = vec!["Lightning Bolt".into(); size];
            seat.hand.push("Llanowar Elves".into());
            seat.hand.push("Choreographed Sparks".into());
        }
        "graveyard-exit-triggers" => {
            seat.add("Spirit Mascot", size);
            seat.add("Ark of Hunger", 1);
            seat.add("Rubble Rouser", 1);
            seat.graveyard = vec!["Gray Ogre".into()];
            seat.hand.push("Lightning Bolt".into());
        }
        "rouser-graveyard-payment" => {
            seat.add("Rubble Rouser", 1);
            seat.graveyard = distinct_cards(size, |c| !c.types.is_land());
            seat.hand.push("Lightning Bolt".into());
        }
        "lute-restricted-mana" => {
            seat.add("Resonating Lute", 1);
            seat.add("Island", size);
            seat.hand = vec!["Lightning Bolt".into(); size];
        }
        _ => unreachable!(),
    }
    // Keep priority visible for main-phase, resolution, and stack checkpoints.
    seat.hand.push("Plains".into());
    opponent.add("Mountain", 1);
    opponent.hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    match recipe.state.as_str() {
        "colorstorm-stallion" => {
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("4B"), None);
        }
        "tester-tangential-x" => {
            let tester = game
                .state
                .zones
                .battlefield_objects(PlayerId(0))
                .iter()
                .copied()
                .find(|&id| game.state[id].name == "Tester of the Tangential")
                .and_then(|id| game.state.permanent_of(id))
                .expect("Tester of the Tangential on battlefield");
            game.state.permanents[tester]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, recipe.size as i32);
        }
        "spiritcall-token-batch" => {
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("1W"), None);
        }
        "moment-of-reckoning-targets" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("3WWBB"), None),
        "pox-plague-wide-board" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("BBBBB"), None),
        "mathemagics-high-x" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("40UU"), None),
        "mathemagics-draw-triggers" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("12UU"), None),
        "witherbloom-affinity-board" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("7UBRG"), None),
        "pay-x-life-announcement" => {
            game.state.players[0].life = recipe.size as i32;
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("2G"), None);
        }
        "prismari-storm" => {
            let green = format!("{}R", "G".repeat(recipe.size));
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse(&green), None);
        }
        "paradigm-first-main" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse(&format!("{}UUUUUUUUUUBBBBBBBBBBRRRRRRRRRRGGGGGGGGGG", "W".repeat(30))), None),
        "capstone-free-casts" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("5RR"), None),
        "quandrix-cascade" | "silverquill-casualty" => {
            let red = "R".repeat(recipe.size);
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse(&red), None);
        }
        "sparks-copy" => {
            let mana = format!("G{}", "R".repeat(recipe.size + 2));
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse(&mana), None);
        }
        _ => {}
    }
}

/// Cast `name`, answering every announcement with its first offer.
fn announce(env: &mut Env, name: &str) {
    cast(env, name);
    while env.action_space_kind() != Some(ActionSpaceKind::Priority) {
        env.step(0).unwrap();
    }
}

/// Cast `name` and record each announcement it asks before priority returns.
fn announcements(env: &mut Env, name: &str, points: &mut Vec<(String, Env)>) {
    cast(env, name);
    let mut step = 0;
    while env.action_space_kind() != Some(ActionSpaceKind::Priority) {
        points.push((format!("announce-{step}"), env.fork().unwrap()));
        env.step(0).unwrap();
        step += 1;
    }
}

fn offers_card(env: &mut Env) -> bool {
    actions(env)
        .iter()
        .any(|a| matches!(a, Action::SelectCard { .. }))
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let size = recipe.size;
    match recipe.state.as_str() {
        "colorstorm-stallion" => {
            // Cast Arcane Omens (spending 5 mana) targeting opponent; triggers N Opus abilities.
            let mut env = follow(root, &[("cast", 0)]);
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                let target = actions(&mut env)
                    .iter()
                    .position(|a| matches!(a, Action::ChooseTarget { .. }))
                    .expect("Arcane Omens player target");
                env.step(target as i64).unwrap();
            }
            let ordering = advance_to(env, ActionSpaceKind::OrderTriggers);
            assert_eq!(actions(&mut ordering.fork().unwrap()).len(), size);
            points.push(("order-triggers".into(), ordering.fork().unwrap()));
            let mut doubled = settle(ordering);
            let stallions = {
                let game = doubled.fixture_game_mut();
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| game.state[p.object].name == "Colorstorm Stallion")
                    .count()
            };
            assert_eq!(stallions, size * 2);
            points.push(("doubled".into(), doubled));
        }
        "emeritus-graveyard-exile" => {
            let attack = combat(root, false).expect("attackers checkpoint");
            points.push(("attack".into(), attack.fork().unwrap()));
            let mut env = attack;
            let atk = first_action(&mut env, "attack").expect("Emeritus attack");
            env.step(atk as i64).unwrap();
            let first_pick = until(env, "exile-first", |e| {
                actions(e)
                    .iter()
                    .any(|a| matches!(a, Action::SelectCard { .. }))
            });
            let offered_first = actions(&mut first_pick.fork().unwrap())
                .iter()
                .filter(|a| matches!(a, Action::SelectCard { .. }))
                .count();
            assert_eq!(offered_first, size + 8);
            points.push(("exile-first".into(), first_pick.fork().unwrap()));
            let mut last_pick = first_pick;
            for _ in 0..7 {
                let pick = actions(&mut last_pick)
                    .iter()
                    .position(|a| matches!(a, Action::SelectCard { .. }))
                    .expect("graveyard exile pick");
                last_pick.step(pick as i64).unwrap();
            }
            let offered_last = actions(&mut last_pick)
                .iter()
                .filter(|a| matches!(a, Action::SelectCard { .. }))
                .count();
            assert_eq!(offered_last, size + 1);
            points.push(("exile-last".into(), last_pick));
        }
        "tester-tangential-x" => {
            // Advance from Main1 to BeginningOfCombat and resolve Tester's trigger.
            let choose_x = advance_to(root.fork().unwrap(), ActionSpaceKind::Modal);
            assert_eq!(
                actions(&mut choose_x.fork().unwrap())
                    .iter()
                    .filter(|a| matches!(a, Action::ChooseMode { .. }))
                    .count(),
                size + 1
            );
            points.push(("choose-x".into(), choose_x.fork().unwrap()));
            let mut env = choose_x;
            let max_x = actions(&mut env)
                .iter()
                .position(|a| matches!(a, Action::ChooseMode { mode, .. } if *mode == size))
                .expect("X = size option");
            env.step(max_x as i64).unwrap();
            if env.action_space_kind() == Some(ActionSpaceKind::PayOrNot) {
                let pay = actions(&mut env)
                    .iter()
                    .position(|a| matches!(a, Action::PayCost { .. }))
                    .expect("PayCost");
                env.step(pay as i64).unwrap();
            }
            let target = advance_to(env, ActionSpaceKind::ChooseTarget);
            let target_count = actions(&mut target.fork().unwrap())
                .iter()
                .filter(|a| matches!(a, Action::ChooseTarget { .. }))
                .count();
            assert_eq!(target_count, size);
            points.push(("reflexive-target".into(), target));
        }
        "spiritcall-token-batch" => {
            let spell = before_resolution(follow(root, &[("cast", 0)]), false);
            let trigger = before_resolution(follow(&spell, &[("resolve", 0)]), false);
            points.push(("resolution".into(), trigger.fork().unwrap()));
            let ordering = advance_to(
                follow(&trigger, &[("resolve", 0)]),
                ActionSpaceKind::OrderTriggers,
            );
            assert_eq!(actions(&mut ordering.fork().unwrap()).len(), 4);
            points.push(("order-triggers".into(), ordering));
        }
        "archaic-twobrid-converge" => {
            let hybrid = follow(root, &[("cast", 0)]);
            assert_eq!(hybrid.action_space_kind(), Some(ActionSpaceKind::Modal));
            points.push(("hybrid".into(), hybrid.fork().unwrap()));
            // Choose the {2} generic branch on each twobrid pip to reach multi-color payment.
            let mut env = hybrid;
            while env.action_space_kind() == Some(ActionSpaceKind::Modal) {
                let generic = actions(&mut env)
                    .iter()
                    .position(|a| matches!(a, Action::ChooseMode { mode: 0, .. }))
                    .unwrap_or(0);
                env.step(generic as i64).unwrap();
            }
            points.push(("post-hybrid".into(), env));
        }
        "infusion-life-history" => {
            let mut env = combat(root, false).expect("Pest attack checkpoint");
            for _ in 0..size {
                let offered = actions(&mut env);
                let game = env.fixture_game_mut();
                let atk = offered
                    .iter()
                    .position(|a| {
                        matches!(
                            a,
                            Action::DeclareAttacker {
                                permanent,
                                attack: Some(_),
                                ..
                            } if game.characteristics(*permanent).name.contains("Pest")
                        )
                    })
                    .expect("Pest attacker");
                env.step(atk as i64).unwrap();
            }
            // Finish declare attackers while non-Pest Infusion creatures remain offered.
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let done = actions(&mut env)
                    .iter()
                    .position(|a| matches!(a, Action::DeclareAttacker { attack: None, .. }))
                    .expect("finish attackers");
                env.step(done as i64).unwrap();
            }
            // Order the N Pest attack-life-gain triggers onto the stack.
            while env.action_space_kind() == Some(ActionSpaceKind::OrderTriggers) {
                env.step(0).unwrap();
            }
            // Advance one priority pass so the top Pest trigger is ready to resolve.
            if env.fixture_game_mut().state.priority.consecutive_passes == 0 {
                let pass = first_action(&mut env, "resolve").expect("pass priority");
                env.step(pass as i64).unwrap();
            }
            assert_eq!(env.fixture_game_mut().state.stack_objects.len(), size);
            points.push(("resolution".into(), env.fork().unwrap()));
            // Resolve half the Pest triggers so LifeGained > 0, then stop before the next resolution.
            let half = size / 2;
            for _ in 0..half {
                let pass = first_action(&mut env, "resolve").expect("resolve Pest trigger");
                env.step(pass as i64).unwrap();
                // Pass active player priority to reach opponent's final pass before next trigger.
                if env.fixture_game_mut().state.priority.consecutive_passes == 0 {
                    let pass = first_action(&mut env, "resolve").expect("pass priority");
                    env.step(pass as i64).unwrap();
                }
            }
            assert_eq!(
                env.fixture_game_mut().state.stack_objects.len(),
                size - half
            );
            points.push(("later-gain".into(), env));
        }
        "moment-of-reckoning-targets" => {
            let mut env = follow(root, &[("cast", 0)]);
            points.push(("announce-modes".into(), env.fork().unwrap()));
            for mode in [0, 0, 1, 1] {
                choose(
                    &mut env,
                    |a| matches!(a, Action::ChooseMode { mode: m, .. } if *m == mode),
                );
            }
            for clause in 0..4 {
                assert_eq!(
                    count(&mut env, |a| matches!(a, Action::ChooseTarget { .. })),
                    size
                );
                points.push((format!("target-{clause}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
        }
        "pox-plague-wide-board" => {
            let mut env = root.fork().unwrap();
            cast(&mut env, "Pox Plague");
            let spell = before_resolution(env, false);
            let mut env = follow(&spell, &[("resolve", 0)]);
            for stage in ["discard", "sacrifice"] {
                for seat in 0..2 {
                    assert_eq!(
                        count(&mut env, |a| matches!(a, Action::SelectCard { .. })),
                        size
                    );
                    points.push((format!("{stage}-{seat}"), env.fork().unwrap()));
                    for _ in 0..size / 2 {
                        choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
                    }
                }
            }
        }
        "mathemagics-high-x" | "mathemagics-draw-triggers" => {
            let high = recipe.state == "mathemagics-high-x";
            let x = if high { 20 } else { 6 };
            let mut env = follow(root, &[("cast", 0)]);
            points.push(("announce-x".into(), env.fork().unwrap()));
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == x),
            );
            points.push(("target-player".into(), env.fork().unwrap()));
            choose(&mut env, |a| {
                matches!(
                    a,
                    Action::ChooseTarget {
                        target: Target::Player(PlayerId(1)),
                        ..
                    }
                )
            });
            let spell = before_resolution(env, false);
            let after = follow(&spell, &[("resolve", 0)]);
            if high {
                assert!(after.is_game_over());
            } else {
                assert_eq!(
                    after.action_space_kind(),
                    Some(ActionSpaceKind::OrderTriggers)
                );
                assert_eq!(after.fork().unwrap().action_count().unwrap(), 64 * size);
                points.push(("order-draw-triggers".into(), after));
            }
            points.push(("resolution".into(), spell));
        }
        "witherbloom-affinity-board" => {
            let mut env = root.fork().unwrap();
            let mut orysa = root.fork().unwrap();
            cast(&mut orysa, "Orysa, Tide Choreographer");
            cast(&mut env, "Witherbloom, the Balancer");
            let affinity = settle(env);
            let mut after = affinity.fork().unwrap();
            cast(&mut after, "Traumatic Critique");
            points.push(("with-affinity".into(), affinity));
        }
        "pay-x-life-announcement" => {
            let mut env = root.fork().unwrap();
            cast(&mut env, "Vicious Rivalry");
            let offered = actions(&mut env);
            assert_eq!(offered.len(), size, "{offered:?}");
            assert!(offered.iter().enumerate().all(
                |(x, action)| matches!(action, Action::ChooseMode { mode, .. } if *mode == x)
            ));
            points.push(("announce-x".into(), env));
        }
        "prismari-storm" => {
            let mut env = root.fork().unwrap();
            for _ in 0..size {
                cast(&mut env, "Llanowar Elves");
                env = settle(env);
            }
            announce(&mut env, "Lightning Bolt");
            let mut copy = reach(&env, "retarget");
            for ordinal in 1..=size {
                assert_eq!(
                    copy.action_space_kind(),
                    Some(ActionSpaceKind::ChooseTarget)
                );
                points.push((format!("retarget-{ordinal}"), copy.fork().unwrap()));
                choose(&mut copy, |a| matches!(a, Action::Decline { .. }));
            }
        }
        "paradigm-first-main" => {
            let mut env = root.fork().unwrap();
            for &name in &PARADIGM[..size] {
                cast(&mut env, name);
                env = settle(env);
            }
            let ordering = until(env, "paradigm triggers", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::OrderTriggers)
            });
            assert_eq!(actions(&mut ordering.fork().unwrap()).len(), size);
            points.push(("order-triggers".into(), ordering.fork().unwrap()));
            let window = until(ordering, "free copy", offers_card);
            points.push(("cast-window".into(), window));
        }
        "capstone-free-casts" => {
            let mut env = root.fork().unwrap();
            cast(&mut env, "Improvisation Capstone");
            let window = until(env, "free casts", offers_card);
            points.push(("first-cast".into(), window.fork().unwrap()));
            let mut env = window;
            choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            assert_eq!(
                env.action_space_kind(),
                Some(ActionSpaceKind::ChooseTarget)
            );
            points.push(("target".into(), env));
        }
        "quandrix-cascade" => {
            let mut env = root.fork().unwrap();
            announcements(&mut env, "Lightning Bolt", &mut points);
            points.push(("cascade-trigger".into(), env));
        }
        "silverquill-casualty" => {
            let mut env = root.fork().unwrap();
            announcements(&mut env, "Lightning Bolt", &mut points);
            points.push(("on-stack".into(), env));
        }
        "sparks-copy" => {
            let mut env = root.fork().unwrap();
            announce(&mut env, "Llanowar Elves");
            for _ in 0..size {
                announce(&mut env, "Lightning Bolt");
            }
            points.push(("stack".into(), env.fork().unwrap()));
            announcements(&mut env, "Choreographed Sparks", &mut points);
        }
        "graveyard-exit-triggers" => {
            let mut env = root.fork().unwrap();
            cast(&mut env, "Lightning Bolt");
            let ordering = advance_to(env, ActionSpaceKind::OrderTriggers);
            // N Mascots, the Ark and the Rouser's own reflexive trigger.
            assert_eq!(actions(&mut ordering.fork().unwrap()).len(), size + 2);
            points.push(("order-triggers".into(), ordering));
        }
        "rouser-graveyard-payment" | "lute-restricted-mana" => {
            let mut env = root.fork().unwrap();
            announcements(&mut env, "Lightning Bolt", &mut points);
            points.push(("on-stack".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

fn count(env: &mut Env, matches: impl Fn(&Action) -> bool) -> usize {
    actions(env).iter().filter(|action| matches(action)).count()
}
