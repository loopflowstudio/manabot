//! SOS 1 stress boards: Opus copy doubling, deep graveyard exile, high-X
//! reflexive MoveCounters, Simultaneous batch tokens, twobrid Converge
//! payment, and Infusion life-gain history invalidations.
use super::{
    actions, advance_to, before_resolution, combat, first_action, follow, hob::distinct_cards,
    settle, until, Action, ActionSpaceKind, Env, PlayerId, Recipe, Seat,
};
use managym::state::{mana::Mana, permanent::CounterKind};

pub(super) const STATES: &[(&str, &str)] = &[
    (
        "colorstorm-stallion",
        "N Colorstorm Stallions on board casting 5-mana Arcane Omens; orders N Opus triggers and doubles to 2N Ward/Opus Stallions",
    ),
    (
        "emeritus-graveyard-exile",
        "Emeritus of Ideation attacks with N + 8 distinct graveyard cards; 8 sequential exile selections over shrinking graveyard",
    ),
    (
        "tester-tangential-x",
        "Tester of the Tangential with N +1/+1 counters, N Islands and N distinct creatures; beginning-of-combat OptionalManaPaymentX then reflexive MoveCounters target",
    ),
    (
        "spiritcall-token-batch",
        "4 Spiritcall Enthusiasts beside N Hare Apparents casting Hare Apparent; one simultaneous batch of N Rabbit tokens must emit 1 Simultaneous batch and queue 4 triggers",
    ),
    (
        "archaic-twobrid-converge",
        "Magmablood Archaic on board with Magmablood Archaic ({2/R}{2/R}{2/R}) and Wildgrowth Archaic ({2/G}{2/G}) in hand beside N + 2 multi-color lands/rocks",
    ),
    (
        "infusion-life-history",
        "N Infusion statics (Tenured Concocter, Thornfist Striker, Ulna Alley Shopkeep) beside N attacking SOS Pest tokens; repeated life-gain history invalidations",
    ),
];

pub(super) fn contains(name: &str) -> bool {
    STATES.iter().any(|&(state, _)| state == name)
}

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
        _ => {}
    }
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
        _ => unreachable!(),
    }
    points
}
