//! Marvel Super Heroes payment, activation, layers, entry and combat decisions.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob, settle, Action, ActionSpaceKind,
    AttachmentTarget, CounterKind, Env, PlayerId, Recipe, Seat, State,
};
use managym::{
    flow::{decision::Decision, zones::TransformCause},
    state::{game_object::PermanentId, mana::Mana},
};

const HEROES: &str = "Earth's Mightiest Heroes";
const ADAPTOID: &str = "Super-Adaptoid";
const CAPTAIN: &str = "Captain America, Super-Soldier";

pub(super) const STATES: &[State] = &[
    State::new(
        "teamwork-elves",
        "Go Nuts! and Earth's Mightiest Heroes with N Llanowar Elves, N Runeclaw Bears and mixed lands; reserve taps before paying mana",
    ),
    State::new(
        "wonder-man-power-up",
        "Wonder Man and Hulk beside N mixed power-up creatures, half newly entered; activate Volcanic Villain twice",
    ),
    State::new(
        "adaptoid-counters",
        "Super-Adaptoid attacks beside N distinct legends with keyword counters, Anthem of Champions and Witness Protection",
    ),
    State::sized(
        "heroes-entry",
        "Earth's Mightiest Heroes selects N of eight revealed creatures beside two Impact Tremors (1..8)",
        &[2, 4, 8],
    ),
    State::new(
        "heroes-entry-observers",
        "Earth's Mightiest Heroes puts two of eight creatures onto the battlefield beside N Impact Tremors",
    ),
    State::sized(
        "shield-blockers",
        "Captain America with N shields faces N blockers including Black Panther under Gratuitous Violence",
        &[2, 4, 8],
    ),
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, opponent] = seats;
    match name {
        "teamwork-elves" => {
            seat.hand.extend([HEROES.into(), "Go Nuts!".into()]);
            seat.add("Forest", 2);
            seat.add("Island", 1);
            seat.add("Llanowar Elves", size);
            seat.add("Runeclaw Bear", size);
            opponent.add("Gray Ogre", 1);
        }
        "wonder-man-power-up" => {
            seat.add("Wonder Man, Hollywood Hero", 1);
            seat.add("Hulk, Gamma Goliath", 1);
            let powers = [
                "Volcanic Villain",
                "Stature, Size Shifter",
                "Abomination, Terrifying Titan",
                "Thanos, the Mad Titan",
            ];
            seat.cycle(&powers, size.min(powers.len()));
            seat.cycle(
                &["Volcanic Villain", "Serpent Specialist", "Aerial Doombot"],
                size.saturating_sub(powers.len()),
            );
        }
        "adaptoid-counters" => {
            seat.add(ADAPTOID, 1);
            let legends = hob::distinct_cards(size, |c| {
                c.types.is_creature()
                    && c.supertypes.iter().any(|s| s == "Legendary")
                    && c.toughness.unwrap_or(0) > 0
                    && c.statics.is_empty()
                    && c.abilities.is_empty()
                    && c.name != ADAPTOID
            });
            seat.battlefield.extend(legends);
            seat.add("Anthem of Champions", 1);
            seat.add("Witness Protection", 1);
        }
        "heroes-entry" | "heroes-entry-observers" => {
            assert!(name != "heroes-entry" || size <= 8);
            seat.hand.push(HEROES.into());
            seat.add("Hill Giant", 2);
            seat.add(
                "Impact Tremors",
                if name == "heroes-entry" { 2 } else { size },
            );
            seat.library_top = hob::vanilla_creatures(8);
        }
        "shield-blockers" => {
            seat.add(CAPTAIN, 1);
            opponent.add("King T'Challa", 1);
            opponent.add("Gratuitous Violence", 1);
            opponent.add("Craw Wurm", size - 1);
        }
        _ => unreachable!(),
    }
    for player in seats {
        player.hand.push("Lightning Bolt".into());
        player.add("Mountain", 1);
    }
}

pub(super) fn permanent(env: &mut Env, name: &str) -> PermanentId {
    let game = env.fixture_game_mut();
    game.state
        .permanents
        .iter()
        .flatten()
        .find(|p| game.state[p.object].name == name)
        .and_then(|p| game.state.permanent_of(p.object))
        .unwrap()
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    match recipe.state.as_str() {
        "heroes-entry" | "heroes-entry-observers" => game.state.players[0]
            .mana_pool
            .add(&Mana::parse("4GG"), None),
        "wonder-man-power-up" => {
            let turn = game.state.turn.turn_number;
            for (i, p) in game.state.permanents.iter_mut().flatten().enumerate() {
                p.entry_turn = if i % 2 == 0 { turn } else { turn - 1 };
            }
            game.state.players[0]
                .mana_pool
                .add(&Mana::parse("8RRRGGWBBUU"), None);
        }
        "adaptoid-counters" => {
            use CounterKind::*;
            let counters = [
                Haste,
                Flying,
                FirstStrike,
                DoubleStrike,
                Deathtouch,
                Indestructible,
                Lifelink,
                Menace,
                Reach,
                Trample,
                Vigilance,
            ];
            let legends = &recipe.seats[0].battlefield[1..=recipe.size];
            let aura = permanent(env, "Witness Protection");
            let target = permanent(env, &legends[0]);
            let game = env.fixture_game_mut();
            let object = game.state.permanents[target].as_ref().unwrap().object;
            game.state.permanents[aura].as_mut().unwrap().attached_to = Some(
                AttachmentTarget::Permanent(game.state.live(object).unwrap()),
            );
            for (i, name) in legends.iter().enumerate() {
                let id = permanent(env, name);
                let game = env.fixture_game_mut();
                // One counter predates the Aura, the other is placed after attachment.
                let timestamp = game.state.id_gen.next_timestamp();
                let p = game.state.permanents[id].as_mut().unwrap();
                let early = counters[i % counters.len()];
                let late = counters[(i + 1 + i / counters.len()) % counters.len()];
                p.change_counters(early, 1);
                p.change_counters(late, 1);
                p.keyword_counter_timestamps.insert(late, timestamp);
            }
        }
        "shield-blockers" => {
            let panther = permanent(env, "King T'Challa");
            let captain = permanent(env, CAPTAIN);
            let game = env.fixture_game_mut();
            game.transform_permanent(panther, TransformCause::Instruction);
            game.state.permanents[captain]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::Shield, recipe.size as i32);
        }
        _ => {}
    }
}

pub(super) fn choose(env: &mut Env, predicate: impl Fn(&Action) -> bool) {
    let offered = actions(env);
    let index = offered
        .iter()
        .position(predicate)
        .unwrap_or_else(|| panic!("unexpected offers {offered:?}"));
    env.step(index as i64).unwrap();
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "teamwork-elves" | "heroes-entry" | "heroes-entry-observers" => {
            let game = env.fixture_game_mut();
            let spell = game
                .state
                .zones
                .zone_objects(super::ZoneType::Hand, PlayerId(0))
                .iter()
                .copied()
                .find(|&id| game.state[id].name == HEROES)
                .unwrap();
            choose(
                &mut env,
                |a| matches!(a, Action::CastSpell {object,..} if *object == spell),
            );
            choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
            if recipe.state == "teamwork-elves" {
                points.push(("teamwork-taps".into(), env.fork().unwrap()));
                for name in ["Runeclaw Bear", "Llanowar Elves", "Runeclaw Bear"] {
                    let offered = actions(&mut env);
                    let game = env.fixture_game_mut();
                    let index = offered
                        .iter()
                        .position(|action| match action {
                            Action::SelectCard { object, .. } => game.state[*object].name == name,
                            _ => false,
                        })
                        .unwrap_or_else(|| panic!("missing {name} tap among {offered:?}"));
                    env.step(index as i64).unwrap();
                }
                if actions(&mut env)
                    .iter()
                    .any(|a| matches!(a, Action::PayCost { .. }))
                {
                    choose(&mut env, |a| matches!(a, Action::PayCost { .. }));
                }
                assert!(actions(&mut env)
                    .iter()
                    .any(|a| matches!(a, Action::TapForMana { .. })));
                points.push(("mana".into(), env));
            } else {
                let resolve = before_resolution(env, false);
                env = follow(&resolve, &[("resolve", 0)]);
                points.push(("revealed".into(), env.fork().unwrap()));
                let picks = if recipe.state == "heroes-entry" {
                    recipe.size
                } else {
                    2
                };
                for pick in 1..=picks {
                    if pick == 8 {
                        points.push(("commit-entry".into(), env.fork().unwrap()));
                    }
                    choose(&mut env, |a| matches!(a, Action::SelectCard { .. }));
                }
                if picks < 8 {
                    points.push(("commit-entry".into(), env.fork().unwrap()));
                    choose(&mut env, |a| matches!(a, Action::Decline { .. }));
                }
                assert_eq!(
                    env.action_space_kind(),
                    Some(ActionSpaceKind::OrderTriggers)
                );
                assert_eq!(env.action_count().unwrap(), 2 * recipe.size);
                points.push(("entry-triggers".into(), env));
            }
        }
        "wonder-man-power-up" => {
            let villain = permanent(&mut env, "Volcanic Villain");
            for label in ["powered-once", "powered-twice"] {
                choose(
                    &mut env,
                    |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == villain),
                );
                env = settle(env);
                points.push((label.into(), env.fork().unwrap()));
            }
        }
        "adaptoid-counters" => {
            let id = permanent(&mut env, ADAPTOID);
            env = combat(&env, false).unwrap();
            let mut attacked = false;
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let offered = actions(&mut env);
                let attack = offered.iter().position(|a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent == id));
                if let Some(index) = attack {
                    env.step(index as i64).unwrap();
                    attacked = true;
                } else {
                    choose(&mut env, |a| {
                        matches!(a, Action::DeclareAttacker { attack: None, .. })
                    });
                }
            }
            assert!(attacked);
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            points.push(("attack-target".into(), env.fork().unwrap()));
            choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "shield-blockers" => {
            env = combat(&env, true).unwrap();
            for _ in 0..recipe.size {
                choose(&mut env, |a| {
                    matches!(
                        a,
                        Action::DeclareBlocker {
                            attacker: Some(_),
                            ..
                        }
                    )
                });
            }
            for _ in 0..128 {
                let previous = env.fork().unwrap();
                let next = super::first_action(&mut env, "resolve").unwrap_or(0);
                env.step(next as i64).unwrap();
                let game = env.fixture_game_mut();
                if game
                    .state
                    .combat
                    .as_ref()
                    .is_some_and(|c| c.regular_damage_step)
                    && matches!(
                        game.state.suspended_decision.as_ref().map(|s| &s.decision),
                        Some(Decision::OrderReplacement { .. })
                    )
                {
                    assert_eq!(
                        previous.action_space_kind(),
                        Some(ActionSpaceKind::Priority)
                    );
                    points.push(("damage".into(), previous));
                    points.push(("replacement".into(), env));
                    return points;
                }
            }
            panic!("missing combat damage replacement order");
        }
        _ => unreachable!(),
    }
    points
}
