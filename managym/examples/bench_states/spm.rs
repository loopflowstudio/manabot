//! Spider-Man graveyard targets, animal lords, redirected damage and retained mana.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    until, Action, ActionSpaceKind, AttachmentTarget, CounterKind, Env, Recipe, Seat, State,
    StepKind, Target, ZoneType,
};
use managym::state::mana::Mana;

const SIX: &str = "Behold the Sinister Six!";
const HAM: &str = "Spider-Ham, Peter Porker";
const VENOM: &str = "Anti-Venom, Horrifying Healer";
const AURA: &str = "With Great Power . . .";
const ELECTRO: &str = "Electro, Assaulting Battery";

pub(super) const STATES: &[State] = &[
    State::new(
        "sinister-six-targets",
        "Choose up to six distinct names from N graveyard creatures in pairs",
    ),
    State::new(
        "spider-ham-lords",
        "N Spider-Hams under Sakashima pump other animals among N mixed creatures; cold views scale superlinearly as each lord checks the board",
    ),
    State::new(
        "anti-venom-great-power-combat",
        "With Great Power redirects N unblocked Goblins' damage to Anti-Venom for counters",
    ),
    State::new(
        "electro-unspent-mana",
        "Electro keeps N red across a step and offers X on leaving",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opp] = seats;
    match name {
        "sinister-six-targets" => {
            own.hand.push(SIX.into());
            own.add("Swamp", 7);
            let names = hob::vanilla_creatures(n.div_ceil(2));
            own.graveyard = names.iter().cycle().take(n).cloned().collect();
        }
        "spider-ham-lords" => {
            own.add("Sakashima of a Thousand Faces", 1);
            own.add(HAM, n);
            own.cycle(&["Runeclaw Bear", "Gray Ogre"], n);
        }
        "anti-venom-great-power-combat" => {
            own.add("Raging Goblin", n);
            opp.add(VENOM, 1);
            opp.add(AURA, 1);
        }
        "electro-unspent-mana" => own.add(ELECTRO, 1),
        _ => unreachable!(),
    }
    if name != "sinister-six-targets" {
        own.hand.push("Lightning Bolt".into());
        if name != "electro-unspent-mana" {
            own.add("Mountain", 1);
        }
    }
    opp.hand.push("Lightning Bolt".into());
    opp.add("Mountain", 1);
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    match recipe.state.as_str() {
        "anti-venom-great-power-combat" => {
            let host = permanent(env, VENOM);
            let aura = permanent(env, AURA);
            let game = env.fixture_game_mut();
            let host = game.state.permanents[host].as_ref().unwrap().object;
            game.state.permanents[aura].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(host));
        }
        "electro-unspent-mana" => env.fixture_game_mut().state.players[0]
            .mana_pool
            .add(&Mana::parse(&"R".repeat(recipe.size)), None),
        _ => {}
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "sinister-six-targets" => {
            cast(&mut env, SIX);
            let mut points = vec![("priority".into(), root.fork().unwrap())];
            for pick in 1..=n.div_ceil(2).min(6) {
                assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
                let offered = actions(&mut env);
                let game = env.fixture_game_mut();
                let names: std::collections::BTreeSet<_> = offered
                    .iter()
                    .filter_map(|a| match a {
                        Action::ChooseTarget {
                            target: Target::GraveyardCard(id),
                            ..
                        } => Some(&game.state[*id].name),
                        _ => None,
                    })
                    .collect();
                assert_eq!(names.len(), n.div_ceil(2) + 1 - pick);
                points.push((format!("target-{pick}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            points
        }
        "spider-ham-lords" => {
            let bear = permanent(&mut env, "Runeclaw Bear");
            assert_eq!(
                env.fixture_game_mut().characteristics(bear).power,
                2 + n as i32
            );
            vec![("priority".into(), env)]
        }
        "anti-venom-great-power-combat" => {
            env = combat(root, false).unwrap();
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
            let damage = until(env, "last pass before unblocked damage", |e| {
                let game = e.fixture_game_mut();
                game.state.turn.current_step_kind() == StepKind::DeclareBlockers
                    && game.state.priority.consecutive_passes == 1
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            let mut after = follow(&damage, &[("damage", 0)]);
            let host = permanent(&mut after, VENOM);
            let game = after.fixture_game_mut();
            assert_eq!(
                game.state.permanents[host]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::PlusOnePlusOne),
                n as i32
            );
            assert_eq!(game.state.players[1].life, 20);
            vec![("damage".into(), damage)]
        }
        "electro-unspent-mana" => {
            let step = until(env, "last pass before main phase ends", |e| {
                let game = e.fixture_game_mut();
                game.state.turn.current_step_kind() == StepKind::Main
                    && game.state.priority.consecutive_passes == 1
            });
            let mut after = follow(&step, &[("resolve", 0)]);
            let electro = permanent(&mut after, ELECTRO);
            let game = after.fixture_game_mut();
            assert_ne!(game.state.turn.current_step_kind(), StepKind::Main);
            assert_eq!(game.state.players[0].mana_pool.total(), n as u16);
            let object = game.state.permanents[electro].as_ref().unwrap().object;
            game.move_object(object, ZoneType::Graveyard);
            after.scenario_refresh().unwrap();
            let resolution = before_resolution(after, false);
            let mut payment = advance_to(resolution.fork().unwrap(), ActionSpaceKind::Modal);
            let offered: Vec<_> = actions(&mut payment)
                .into_iter()
                .filter_map(|a| match a {
                    Action::ChooseMode { mode, .. } => Some(mode),
                    _ => None,
                })
                .collect();
            assert_eq!(offered, (0..=n).collect::<Vec<_>>());
            vec![
                ("before-expiry".into(), step),
                ("resolution".into(), resolution),
                ("choose-x".into(), payment),
            ]
        }
        _ => unreachable!(),
    }
}

#[test]
fn reaches_spm_decisions_at_each_size() {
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
