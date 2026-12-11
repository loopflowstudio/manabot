//! Edge of Eternities fourth cohort: free sacrifices, token copies, landfall
//! batches, power-sized counters, stacked Auras and graveyard target pairs.
use super::{
    advance_to, before_resolution, first_action, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, Env, PlayerId, Recipe, Seat, State, ZoneType,
};
use managym::{
    flow::turn::StepKind,
    state::{game_object::AttachmentTarget, mana::Mana},
};

const ZEALOT: &str = "Umbral Collar Zealot";
const ONSLAUGHT: &str = "Devastating Onslaught";
const PAIN: &str = "Pain for All";
const HOST: &str = "Yargle, Glutton of Urborg";
const LANDS: [&str; 4] = ["Forest", "Island", "Swamp", "Mountain"];

pub(super) const STATES: &[State] = &[
    State::new(
        "eoe-zealot-sacrifices",
        "Umbral Collar Zealot can sacrifice any of N distinct creatures for free",
    ),
    State::new(
        "eoe-onslaught-copies",
        "Devastating Onslaught makes N Helpful Hunters, then sacrifices them at the end step",
    ),
    State::new(
        "eoe-godmaw-landfall",
        "A land enters beside N Glacier Godmaws and N creatures",
    ),
    State::new(
        "eoe-ouroboroid-combat",
        "N Ouroboroids put counters on 2N creatures at combat",
    ),
    State::new(
        "eoe-pain-stack",
        "Lightning Bolt hits a creature enchanted by N Pain for Alls",
    ),
    State::new(
        "eoe-weft-graveyard",
        "Pull Through the Weft targets among N creatures and N lands in a graveyard",
    ),
    State::new(
        "eoe-consult-lands",
        "Consult the Star Charts looks at N cards",
    ),
    State::new(
        "eoe-grovestrider-lands",
        "N Harmonious Grovestriders count N lands",
    ),
    State::new(
        "eoe-bruntar-landfall",
        "A land enters beside N Territorial Bruntars; each digs past three lands",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "eoe-zealot-sacrifices" => {
            own.add(ZEALOT, 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-onslaught-copies" => {
            own.hand.push(ONSLAUGHT.into());
            own.add("Helpful Hunter", 1);
            own.add("Gray Ogre", 1);
        }
        "eoe-godmaw-landfall" => {
            own.hand.push("Forest".into());
            own.add("Glacier Godmaw", n);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-ouroboroid-combat" => {
            own.add("Ouroboroid", n);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "eoe-pain-stack" => {
            own.add(HOST, 1);
            own.add(PAIN, n);
        }
        "eoe-weft-graveyard" => {
            own.hand.push("Pull Through the Weft".into());
            own.graveyard = hob::vanilla_creatures(n);
            own.graveyard
                .extend(LANDS.iter().cycle().take(n).map(|c| c.to_string()));
        }
        "eoe-consult-lands" => {
            own.hand.push("Consult the Star Charts".into());
            own.cycle(&LANDS, n - 1); // and the Mountain below
            own.library_top = hob::vanilla_creatures(n);
        }
        "eoe-grovestrider-lands" => {
            own.add("Harmonious Grovestrider", n);
            own.cycle(&LANDS, n);
        }
        "eoe-bruntar-landfall" => {
            own.hand.push("Forest".into());
            own.add("Territorial Bruntar", n);
            own.library_top = ["Gray Ogre", "Forest", "Island", "Swamp"]
                .iter()
                .cycle()
                .take(4 * n)
                .map(|c| c.to_string())
                .collect();
        }
        _ => unreachable!(),
    }
    for seat in [own, opponent] {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let pool = match recipe.state.as_str() {
        "eoe-onslaught-copies" => "R".repeat(2 * recipe.size + 1),
        "eoe-weft-graveyard" => "GGGGG".into(),
        "eoe-consult-lands" => "UUUU".into(),
        _ => String::new(),
    };
    if recipe.state == "eoe-pain-stack" {
        let host = permanent(env, HOST);
        let state = &mut *env.fixture_game_mut().state;
        let host = state.permanents[host].as_ref().unwrap().object;
        let host = AttachmentTarget::Permanent(state.live(host).unwrap());
        for p in state.permanents.iter_mut().flatten() {
            if state.objects[p.object.slot()].name == PAIN {
                p.attached_to = Some(host);
            }
        }
        state.players[1].life = 1000;
    }
    let state = &mut *env.fixture_game_mut().state;
    state.players[0].mana_pool.add(&Mana::parse(&pool), None);
    for p in state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
    }
}

/// Pass until a triggered ability is on the stack at priority.
fn until_triggers(env: Env) -> Env {
    until(env, "triggers", |e| {
        e.action_space_kind() == Some(ActionSpaceKind::Priority)
            && !e.fixture_game_mut().state.stack_objects.is_empty()
    })
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    let n = recipe.size;
    match recipe.state.as_str() {
        "eoe-zealot-sacrifices" => {
            let index = first_action(&mut env, "activate").unwrap();
            env.step(index as i64).unwrap();
            points.push(("sacrifice".into(), env));
        }
        "eoe-onslaught-copies" => {
            cast(&mut env, ONSLAUGHT);
            for _ in 0..4 {
                match env.action_space_kind() {
                    Some(ActionSpaceKind::Priority) => break,
                    Some(ActionSpaceKind::ChooseTarget) => {
                        let hunter = permanent(&mut env, "Helpful Hunter");
                        choose(&mut env, |a| {
                            matches!(a, Action::ChooseTarget { target, .. }
                                if format!("{target:?}") == format!("Permanent({hunter:?})"))
                        });
                    }
                    _ => choose(
                        &mut env,
                        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
                    ),
                }
            }
            points.push((
                "resolution".into(),
                before_resolution(env.fork().unwrap(), false),
            ));
            let env = settle(env);
            let mut end = until(env, "sacrifice", |e| {
                let state = &e.fixture_game_mut().state;
                state.turn.current_step_kind() == StepKind::End
                    && !state.stack_objects.is_empty()
                    && state.priority.consecutive_passes == 1
            });
            let hunters = end
                .fixture_game_mut()
                .state
                .permanents
                .iter()
                .flatten()
                .count();
            assert!(hunters >= n, "{hunters} permanents at the end step");
            points.push(("before-expiry".into(), end));
        }
        "eoe-godmaw-landfall" | "eoe-bruntar-landfall" => {
            let index = first_action(&mut env, "land").unwrap();
            env.step(index as i64).unwrap();
            let env = until_triggers(env);
            points.push(("triggers".into(), env.fork().unwrap()));
            let env = until(env, "last trigger", |e| {
                let state = &e.fixture_game_mut().state;
                state.stack_objects.len() == 1 && state.priority.consecutive_passes == 1
            });
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("resolved".into(), settle(env)));
        }
        "eoe-ouroboroid-combat" => {
            let env = until_triggers(env);
            points.push(("triggers".into(), env.fork().unwrap()));
            let env = until(env, "last trigger", |e| {
                let state = &e.fixture_game_mut().state;
                state.stack_objects.len() == 1 && state.priority.consecutive_passes == 1
            });
            points.push(("resolution".into(), env));
        }
        "eoe-pain-stack" => {
            cast(&mut env, "Lightning Bolt");
            let host = permanent(&mut env, HOST);
            choose(&mut env, |a| {
                matches!(a, Action::ChooseTarget { target, .. }
                    if format!("{target:?}") == format!("Permanent({host:?})"))
            });
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut env = settle(env);
            let life = env.fixture_game_mut().state.players[1].life;
            assert_eq!(life, 1000 - 3 * n as i32);
        }
        "eoe-weft-graveyard" => {
            cast(&mut env, "Pull Through the Weft");
            for target in 1..=4 {
                points.push((format!("target-{target}"), env.fork().unwrap()));
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "eoe-consult-lands" => {
            cast(&mut env, "Consult the Star Charts");
            let cast = before_resolution(env, false);
            points.push(("resolution".into(), cast.fork().unwrap()));
            points.push((
                "look".into(),
                advance_to(cast, ActionSpaceKind::LookAndSelect),
            ));
        }
        "eoe-grovestrider-lands" => {
            let lands = env
                .fixture_game_mut()
                .state
                .zones
                .zone_objects(ZoneType::Battlefield, PlayerId(0))
                .len();
            assert_eq!(lands, 2 * n + 1);
        }
        _ => unreachable!(),
    }
    points
}

#[test]
fn reaches_eoe_fourth_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            let points = checkpoints(&super::build(&recipe), &recipe);
            for (label, env) in points {
                assert!(
                    env.action_count().unwrap() > 1,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
