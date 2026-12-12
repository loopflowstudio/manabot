//! Star Trek, final batch: outside-the-game plays, copies of a graveyard spell
//! per creature type, extra untap choices, phasing and counters removed
//! across many creatures.
use super::{
    before_resolution, first_action, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    until, Action, ActionSpaceKind, Env, Recipe, Seat, State,
};
use managym::state::{game_object::PermanentId, mana::Mana, permanent::CounterKind};

pub(super) const STATES: &[State] = &[
    State::new(
        "trk-holodeck",
        "The Holodeck beside N permanent cards in the sideboard and N in the graveyard",
    ),
    State::new(
        "trk-infinite",
        "Infinite Diversity copies a graveyard sorcery once per creature type among N creatures",
    ),
    State::new(
        "trk-untap",
        "Lwaxana Troi and N tapped permanents reach the untap step",
    ),
    State::new(
        "trk-city",
        "The City on the Edge of Forever phases out N artifacts and N creatures, then phases them in",
    ),
    State::new(
        "trk-data-counters",
        "Lieutenant Commander Data removes three counters from among N creatures with three kinds each",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "trk-holodeck" => {
            own.add("The Holodeck", 1);
            let cards = hob::distinct_cards(2 * n, |c| {
                c.types.is_creature() && c.supertypes.is_empty() && c.statics.is_empty()
            });
            let (outside, graveyard) = cards.split_at(n);
            own.sideboard = outside.to_vec();
            own.graveyard = graveyard.to_vec();
        }
        "trk-infinite" => {
            own.hand.push("Infinite Diversity".into());
            own.graveyard.push("Lightning Bolt".into());
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "trk-untap" => {
            own.add("Lwaxana Troi, Charming Guest", 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "trk-city" => {
            own.hand.push("The City on the Edge of Forever".into());
            own.battlefield.extend(hob::vanilla_creatures(n));
            own.battlefield.extend(hob::distinct_cards(n, |c| {
                c.types.is_artifact() && !c.types.is_creature() && c.supertypes.is_empty()
            }));
        }
        "trk-data-counters" => {
            own.add("Lieutenant Commander Data", 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        _ => unreachable!(),
    }
    opponent.add("Gray Ogre", 2);
    for seat in [own, opponent] {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let state = &mut *env.fixture_game_mut().state;
    let pool = match recipe.state.as_str() {
        "trk-infinite" => "7RR",
        "trk-city" => "3WB",
        "trk-data-counters" | "trk-untap" => "2",
        _ => "",
    };
    if !pool.is_empty() {
        state.players[0].mana_pool.add(&Mana::parse(pool), None);
    }
    for id in (0..state.permanents.len()).map(PermanentId) {
        let Some(object) = state.permanents[id].as_ref().map(|p| p.object) else {
            continue;
        };
        let name = state[object].name.clone();
        let p = state.permanents[id].as_mut().unwrap();
        p.without_continuous_control = false;
        match recipe.state.as_str() {
            "trk-data-counters" if name != "Lieutenant Commander Data" => {
                for kind in [
                    CounterKind::PlusOnePlusOne,
                    CounterKind::Fire,
                    CounterKind::Quest,
                ] {
                    p.change_counters(kind, 1);
                }
            }
            "trk-untap" => p.tapped = true,
            _ => {}
        }
    }
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    // Everything starts tapped, so the untap question is the only decision.
    let mut points = vec![];
    if recipe.state != "trk-untap" {
        points.push(("priority".into(), root.fork().unwrap()));
    }
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "trk-holodeck" => {
            let index = first_action(&mut env, "cast").expect("a play from outside the game");
            env.step(index as i64).unwrap();
            points.push(("play".into(), env));
        }
        "trk-infinite" => {
            cast(&mut env, "Infinite Diversity");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("copies".into(), follow(&env, &[("resolve", 0)])));
        }
        "trk-untap" => {
            let start = env.fixture_game_mut().state.turn.turn_number;
            let env = until(env, "untap", |e| {
                e.fixture_game_mut().state.turn.turn_number > start
                    && e.fixture_game_mut().state.turn.active_player.0 == 0
                    && e.action_space_kind() != Some(ActionSpaceKind::Priority)
            });
            points.push(("untap".into(), env));
        }
        "trk-city" => {
            cast(&mut env, "The City on the Edge of Forever");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            points.push(("chapter-one".into(), follow(&env, &[("resolve", 0)])));
        }
        "trk-data-counters" => {
            let data = permanent(&mut env, "Lieutenant Commander Data");
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == data),
            );
            points.push(("first-counter".into(), env));
        }
        _ => unreachable!(),
    }
    points
}

#[test]
fn reaches_trk_final_decisions_at_each_size() {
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
