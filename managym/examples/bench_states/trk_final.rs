//! Star Trek, final batch: outside-the-game plays, copies of a graveyard spell
//! per creature type, extra untap choices, phasing and counters removed
//! across many creatures.
use super::{
    before_resolution, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    until, Action, ActionSpaceKind, Env, Recipe, Seat, State,
};
use managym::state::{game_object::PermanentId, mana::Mana, permanent::CounterKind};

pub(super) const STATES: &[State] = &[
    State::new("trk-scotty", "Scotty offers N graveyard spells with N creatures to return"),
    State::new("trk-mccoy", "Day of Judgment destroys N creatures with counters beside McCoy"),
    State::new("trk-kira", "Rhys copies N tokens during Kira's attack into a planeswalker"),
    State::new("trk-dilemma", "Sisko and Tell Me What You See observe a dilemma with N other observers"),
    State::new("trk-rok-tahk", "N creatures can tap for double green to cast N spells"),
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
        "trk-scotty" => {
            own.add("Scotty, Miracle Worker", 1);
            own.graveyard = vec!["Lightning Bolt".into(); n];
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "trk-mccoy" => {
            own.add("Dr. McCoy, Surly Surgeon", 1);
            own.add("Gray Ogre", n);
            own.hand.push("Day of Judgment".into());
        }
        "trk-kira" => {
            own.add("Kira Nerys, Firebrand", 1);
            own.add("Rhys the Redeemed", 1);
            own.add("Forest", 6);
            own.cycle(&["token.goblin_1_1_r"], n);
            opponent.add("Ajani, Caller of the Pride", 1);
        }
        "trk-dilemma" => {
            own.add("Captain Benjamin Sisko", 1);
            own.add("Tell Me What You See", 1);
            own.cycle(&["Obsidian Order Operative", "Melkotian Adjudicator"], n);
            own.hand.push("Command Decision".into());
        }
        "trk-rok-tahk" => {
            own.add("Rok-Tahk, Budding Scientist", 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
            own.hand = vec!["Craw Wurm".into(); n];
        }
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
            own.add("Gray Ogre", n);
            own.add("Monk's Fist", n);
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
        "trk-holodeck" => "10WWWWUUUUBBBBRRRRGGGG",
        "trk-scotty" => "R",
        "trk-mccoy" => "2WW",
        "trk-dilemma" => "1W",
        "trk-infinite" => "7RR",
        "trk-city" => "3WB",
        "trk-data-counters" | "trk-untap" => "2",
        _ => "",
    };
    if !pool.is_empty() {
        state.players[0].mana_pool.add(&Mana::parse(pool), None);
    }
    if recipe.state == "trk-city" {
        let board = state.zones.battlefield_objects(super::PlayerId(0));
        let hosts = board
            .iter()
            .copied()
            .filter(|&id| state[id].name == "Gray Ogre");
        let items = board
            .iter()
            .copied()
            .filter(|&id| state[id].name == "Monk's Fist");
        let pairs: Vec<_> = items
            .map(|id| state.permanent_of(id).unwrap())
            .zip(hosts)
            .collect();
        assert_eq!(pairs.len(), recipe.size);
        for (item, host) in pairs {
            state.permanents[item].as_mut().unwrap().attached_to =
                Some(super::AttachmentTarget::Permanent(host));
        }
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
            "trk-mccoy" if name == "Gray Ogre" => {
                p.change_counters(CounterKind::PlusOnePlusOne, 1);
            }
            "trk-kira" if name == "Ajani, Caller of the Pride" => {
                p.change_counters(CounterKind::Loyalty, 4);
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
        "trk-scotty" => {
            let grave = env
                .fixture_game_mut()
                .state
                .zones
                .zone_objects(super::ZoneType::Graveyard, super::PlayerId(0))[0];
            choose(
                &mut env,
                |a| matches!(a, Action::CastSpell {object, ..} if *object == grave),
            );
            points.push(("payment".into(), env));
        }
        "trk-mccoy" => {
            cast(&mut env, "Day of Judgment");
            points.push(("resolution-wipe".into(), before_resolution(env, false)));
        }
        "trk-kira" => {
            let rhys = permanent(&mut env, "Rhys the Redeemed");
            let mut env = until(env, "attacker declaration", |e| {
                e.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker)
                    && e.current_agent_index().unwrap() == 0
            });
            choose(&mut env, |a| {
                matches!(
                    a,
                    Action::DeclareAttacker {
                        permanent, attack: Some(managym::flow::combat::AttackTarget::Permanent(_)), ..
                    } if *permanent != rhys
                )
            });
            let mut env = until(env, "combat activation", |e| {
                super::actions(e).iter().any(|a| matches!(a, Action::ActivateAbility {permanent, ability_index: 1, ..} if *permanent == rhys))
            });
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility {permanent, ability_index: 1, ..} if *permanent == rhys),
            );
            points.push(("resolution".into(), before_resolution(env, false)));
        }
        "trk-dilemma" => {
            env = super::settle(env);
            cast(&mut env, "Command Decision");
            if env.action_space_kind() == Some(ActionSpaceKind::Modal) {
                choose(&mut env, |a| {
                    matches!(a, Action::ChooseMode { mode: 1, .. })
                });
            }
            points.push((
                "order".into(),
                super::advance_to(env, ActionSpaceKind::OrderTriggers),
            ));
        }
        "trk-rok-tahk" => {
            cast(&mut env, "Craw Wurm");
            points.push(("cast".into(), env));
        }
        "trk-holodeck" => {
            let index = super::actions(&mut env).iter().position(|a| {
                matches!(a, Action::CastSpell { object, .. } if env.fixture_game_mut().state.is_outside_game(*object))
            }).expect("a play from outside the game");
            env.step(index as i64).unwrap();
            points.push(("play".into(), env));
        }
        "trk-infinite" => {
            cast(&mut env, "Infinite Diversity");
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            let mut copies = follow(&env, &[("resolve", 0)]);
            points.push(("copies".into(), copies.fork().unwrap()));
            while copies.action_space_kind() != Some(ActionSpaceKind::Priority) {
                if copies.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                    points.push(("copy-target".into(), copies.fork().unwrap()));
                    break;
                }
                choose(&mut copies, |a| !matches!(a, Action::Decline { .. }));
            }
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
            let chapter = before_resolution(follow(&env, &[("resolve", 0)]), false);
            points.push(("resolution-wipe".into(), chapter.fork().unwrap()));
            let end = until(chapter, "untap boundary", |e| {
                let state = &e.fixture_game_mut().state;
                state.turn.current_step_kind() == super::StepKind::End
                    && state.priority.consecutive_passes == 1
            });
            points.push(("before-expiry".into(), end));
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
