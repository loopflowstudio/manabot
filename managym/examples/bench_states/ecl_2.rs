//! Lorwyn Eclipsed second cohort: Evoke, multi-Behold, Convoke+tap statics, Wither batch, Bloodline Bidding.
use std::sync::Arc;

use super::{
    actions, advance_to, before_resolution, damage,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, Action, ActionSpaceKind, AttachmentTarget, CounterKind, Env, PlayerId, Recipe, Seat,
    State, Target, ZoneType,
};
use managym::state::{
    mana::{Color, Mana},
    permanent::ValueChoice,
    player::ManaPayment,
};

pub(super) const STATES: &[State] = &[
    State::new(
        "evoke-hybrid-hand",
        "Five Evoke Incarnations in hand beside N basic lands, Flamebraider, Springleaf Drum, Shimmerwilds Growth and Lavaleaper",
    ),
    State::new(
        "behold-three-flashback",
        "Kindle the Inner Flame in graveyard beside N Changelings on battlefield and N Elemental/Kindred cards in hand (N >= 2)",
    ),
    State::new(
        "convoke-tap-statics",
        "Adept Watershaper and Illusion Spinners beside N Convoke creatures, Collective Inferno and Springleaf Drum",
    ),
    State::new(
        "wither-combat-batch",
        "N Hill Giants equipped with Barbed Bloodletter attacking into N Sun-Dappled Celebrants beside Doubling Season",
    ),
    State::new(
        "bloodline-bidding-board",
        "Bloodline Bidding and Harmonized Crescendo with Chronicle of Victory and N Changeling Wayfinders in graveyard",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "evoke-hybrid-hand" => {
            seat.add("Lavaleaper", 1);
            seat.add("Shimmerwilds Growth", 1);
            seat.add("Forest", 1);
            seat.cycle(
                &[
                    "Flamebraider",
                    "Springleaf Drum",
                    "Plains",
                    "Island",
                    "Swamp",
                    "Mountain",
                    "Forest",
                ],
                n,
            );
            seat.hand.extend(
                ["Catharsis", "Deceit", "Emptiness", "Vibrance", "Wistfulness"].map(String::from),
            );
            opponent.add("Gray Ogre", 1);
        }
        "behold-three-flashback" => {
            assert!(n >= 2, "behold-three-flashback needs at least 2 candidates per zone");
            seat.add("Changeling Wayfinder", n);
            seat.graveyard.push("Kindle the Inner Flame".into());
            seat.hand.extend(
                ["Crib Swap", "Nameless Inversion", "Catharsis", "Champion of the Clachan"]
                    .into_iter()
                    .cycle()
                    .take(n.max(4))
                    .map(String::from),
            );
        }
        "convoke-tap-statics" => {
            seat.add("Adept Watershaper", 1);
            seat.add("Illusion Spinners", 1);
            seat.add("Collective Inferno", 1);
            seat.add("Springleaf Drum", 1);
            seat.cycle(
                &[
                    "Merrow Skyswimmer",
                    "Disruptor of Currents",
                    "Sun-Dappled Celebrant",
                    "Selfless Safewright",
                ],
                n,
            );
            seat.cycle(&["Plains", "Island"], 2);
            seat.hand.extend(
                [
                    "Sun-Dappled Celebrant",
                    "Merrow Skyswimmer",
                    "Harmonized Crescendo",
                    "Collective Inferno",
                ]
                .map(String::from),
            );
        }
        "wither-combat-batch" => {
            seat.add("Hill Giant", n);
            seat.hand
                .extend(std::iter::repeat_n("Barbed Bloodletter".into(), n));
            seat.add("Doubling Season", 1);
            opponent.add("Sun-Dappled Celebrant", n);
        }
        "bloodline-bidding-board" => {
            seat.add("Chronicle of Victory", 1);
            seat.graveyard = vec!["Changeling Wayfinder".into(); n];
            seat.hand
                .extend(["Bloodline Bidding", "Harmonized Crescendo"].map(String::from));
            seat.library_top.push("Forest".into());
        }
        _ => unreachable!(),
    }
    for player in seats {
        player.add("Mountain", 1);
        player.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    match recipe.state.as_str() {
        "evoke-hybrid-hand" => {
            let forest = permanent(env, "Forest");
            let aura = permanent(env, "Shimmerwilds Growth");
            let state = &mut env.fixture_game_mut().state;
            let host = state.permanents[forest].as_ref().unwrap().object;
            let aura_perm = state.permanents[aura].as_mut().unwrap();
            aura_perm.attached_to = Some(AttachmentTarget::Permanent(host));
            aura_perm.chosen = Some(Arc::new(ValueChoice::Color(Color::White)));
        }
        "behold-three-flashback" => {
            let state = &mut *env.fixture_game_mut().state;
            let creatures: Vec<_> = state
                .permanents
                .iter()
                .flatten()
                .filter(|p| state[p.object].name == "Changeling Wayfinder")
                .map(|p| state.permanent_of(p.object).unwrap())
                .collect();
            for (i, id) in creatures.into_iter().enumerate() {
                state.permanents[id]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::Fire, i as i32 + 1);
            }
            state.players[0]
                .mana_pool
                .add(&Mana::parse("4WWUUBBRRGG"), None);
        }
        "convoke-tap-statics" => {
            let inferno = permanent(env, "Collective Inferno");
            let state = &mut *env.fixture_game_mut().state;
            state.permanents[inferno].as_mut().unwrap().chosen =
                Some(Arc::new(ValueChoice::CreatureType("Merfolk".into())));
            let creatures: Vec<_> = state
                .permanents
                .iter()
                .flatten()
                .filter(|p| {
                    matches!(
                        state[p.object].name.as_str(),
                        "Merrow Skyswimmer"
                            | "Disruptor of Currents"
                            | "Sun-Dappled Celebrant"
                            | "Selfless Safewright"
                    )
                })
                .map(|p| state.permanent_of(p.object).unwrap())
                .collect();
            for (i, id) in creatures.into_iter().enumerate() {
                state.permanents[id]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::Fire, i as i32 + 1);
            }
            // Supply enough mana + creatures so all convoke spells are castable
            // while Sun-Dappled Celebrant ({4}{W}{W}) still needs convoke taps.
            state.players[0].mana_pool.add(&Mana::parse("U"), None);
        }
        "wither-combat-batch" => {
            let game = env.fixture_game_mut();
            game.mana_payment[0] = ManaPayment::Auto;
            let state = &mut *game.state;
            let giants: Vec<_> = state
                .permanents
                .iter()
                .flatten()
                .filter(|p| state[p.object].name == "Hill Giant")
                .map(|p| state.permanent_of(p.object).unwrap())
                .collect();
            for (i, giant_id) in giants.into_iter().enumerate() {
                state.permanents[giant_id]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::Fire, i as i32 + 1);
            }
            let blockers: Vec<_> = state
                .permanents
                .iter()
                .flatten()
                .filter(|p| state[p.object].name == "Sun-Dappled Celebrant")
                .map(|p| state.permanent_of(p.object).unwrap())
                .collect();
            for (i, id) in blockers.into_iter().enumerate() {
                state.permanents[id]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::Fire, i as i32 + 1);
            }
            let mana = "B".repeat(2 * recipe.size);
            state.players[0].mana_pool.add(&Mana::parse(&mana), None);
        }
        "bloodline-bidding-board" => {
            let chronicle = permanent(env, "Chronicle of Victory");
            let state = &mut *env.fixture_game_mut().state;
            state.permanents[chronicle].as_mut().unwrap().chosen =
                Some(Arc::new(ValueChoice::CreatureType("Merfolk".into())));
            state.players[0]
                .mana_pool
                .add(&Mana::parse("6BBUUUU"), None);
        }
        _ => unreachable!(),
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "evoke-hybrid-hand" => {
            cast(&mut env, "Catharsis");
            points.push(("cast-choice".into(), env));
        }
        "behold-three-flashback" => {
            let kindle = {
                let game = env.fixture_game_mut();
                *game
                    .state
                    .zones
                    .zone_objects(ZoneType::Graveyard, PlayerId(0))
                    .iter()
                    .find(|&&id| game.state[id].name == "Kindle the Inner Flame")
                    .unwrap()
            };
            choose(
                &mut env,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == kindle),
            );
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            env = advance_to(env, ActionSpaceKind::LookAndSelect);
            for pick in 1..=3 {
                points.push((format!("behold-{pick}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
            let mut champ = root.fork().unwrap();
            cast(&mut champ, "Champion of the Clachan");
            champ = advance_to(champ, ActionSpaceKind::LookAndSelect);
            points.push(("behold-exile".into(), champ));
        }
        "convoke-tap-statics" => {
            cast(&mut env, "Sun-Dappled Celebrant");
            points.push(("payment".into(), env));
        }
        "wither-combat-batch" => {
            let giants: Vec<_> = {
                let state = &env.fixture_game_mut().state;
                state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| state[p.object].name == "Hill Giant")
                    .map(|p| state.permanent_of(p.object).unwrap())
                    .collect()
            };
            for giant in giants {
                let is_bloodletter = |e: &mut Env| {
                    actions(e).iter().position(|a| {
                        matches!(a, Action::CastSpell { object, .. }
                            if e.fixture_game_mut().state[*object].name == "Barbed Bloodletter")
                    })
                };
                let index = is_bloodletter(&mut env).expect("cast Barbed Bloodletter");
                env.step(index as i64).unwrap();
                env = advance_to(env, ActionSpaceKind::ChooseTarget);
                choose(
                    &mut env,
                    |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == giant),
                );
                env = settle(env);
            }
            let dmg = damage(&env).expect("wither-combat-batch reaches pre-damage priority");
            let mut after = dmg.fork().unwrap();
            let pass = actions(&mut after)
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .expect("pass priority to commit wither combat damage");
            after.step(pass as i64).unwrap();
            let withered = after
                .fixture_game_mut()
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| p.counter_count(CounterKind::MinusOneMinusOne) == 4)
                .count();
            assert_eq!(withered, recipe.size, "all blockers receive 4 wither -1/-1 counters");
            points.push(("damage".into(), dmg));
        }
        "bloodline-bidding-board" => {
            cast(&mut env, "Bloodline Bidding");
            env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            // Resolve to ChooseValue(CreatureType) (~300 choices).
            let pass = actions(&mut env)
                .iter()
                .position(|a| matches!(a, Action::PassPriority { .. }))
                .expect("pass priority to resolve Bloodline Bidding");
            env.step(pass as i64).unwrap();
            points.push(("choose-type".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::ChooseMode { .. }));
            if env.action_space_kind() == Some(ActionSpaceKind::OrderTriggers) {
                points.push(("order-etbs".into(), env));
            }
        }
        _ => unreachable!(),
    }
    points
}
