//! Lorwyn Eclipsed Special Guests with boards or choices that widen at play time.
use super::{
    actions, advance_to, before_resolution,
    fin::activate,
    hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, Env, PlayerId, Recipe, Seat, State, Target,
};
use managym::state::{
    mana::{Color, Mana},
    permanent::{CounterKind, ValueChoice},
};

pub(super) const STATES: &[State] = &[
    State::new(
        "painters-servant-colors",
        "Two Painter's Servants add green and blue to N creatures, visible zone cards and Green Sun's Zenith search candidates",
    ),
    State::new(
        "helix-pinnacle-x",
        "Helix Pinnacle chooses X with N Forests available",
    ),
    State::new(
        "devoted-druid-untap",
        "N Devoted Druids with a toughness counter each, one tapped, beside a spell requiring five green mana",
    ),
    // Leave room on the 32-object stack for a response above the 2N triggers.
    State::sized(
        "risen-reef-entries",
        "Two Risen Reefs see N Fire Elementals return together; order 2N triggers and look at the first land",
        &[4, 8, 15],
    ),
    State::new(
        "heat-shimmer-copies",
        "N Heat Shimmers (N >= 2) copy Wall of Omens, draw on entry and trigger exile at the end step",
    ),
    State::new(
        "faerie-macabre-targets",
        "Faerie Macabre chooses up to two cards among N distinct cards in each graveyard",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "painters-servant-colors" => {
            own.add("Painter's Servant", 2);
            opponent.add("Gray Ogre", n);
            own.fill_graveyard(n);
            opponent.fill_graveyard(n);
            own.hand = vec!["Island".into(); n];
            own.hand.push("Green Sun's Zenith".into());
            own.library_top = hob::vanilla_creatures(n);
        }
        "helix-pinnacle-x" => {
            own.add("Helix Pinnacle", 1);
            own.add("Forest", n);
        }
        "devoted-druid-untap" => {
            own.add("Devoted Druid", n);
            own.hand.push("Gigantosaurus".into());
        }
        "risen-reef-entries" => {
            own.add("Risen Reef", 2);
            own.graveyard = vec!["Fire Elemental".into(); n];
            own.hand.push("Rise of the Dark Realms".into());
            own.library_top = vec!["Forest".into(); 2 * n];
        }
        "heat-shimmer-copies" => {
            opponent.add("Wall of Omens", 1);
            own.hand = vec!["Heat Shimmer".into(); n];
            own.library_top = vec!["Island".into(); n];
        }
        "faerie-macabre-targets" => {
            own.hand.push("Faerie Macabre".into());
            for seat in [&mut *own, &mut *opponent] {
                seat.graveyard = hob::vanilla_creatures(n);
            }
        }
        _ => unreachable!(),
    }
    // Both seats can respond to keep each final priority pass observable.
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let state = &mut *env.fixture_game_mut().state;
    let pool = match recipe.state.as_str() {
        "painters-servant-colors" => {
            let mut colors = [Color::Green, Color::Blue].into_iter();
            for p in state.permanents.iter_mut().flatten() {
                if state.objects[p.object.slot()].name == "Painter's Servant" {
                    p.chosen = Some(ValueChoice::Color(colors.next().unwrap()).into());
                }
            }
            "12G".into()
        }
        "devoted-druid-untap" => {
            let mut tapped = true;
            for p in state.permanents.iter_mut().flatten() {
                if state.objects[p.object.slot()].name == "Devoted Druid" {
                    p.change_counters(CounterKind::PlusOnePlusOne, 1);
                    p.tapped = tapped;
                    tapped = false;
                }
            }
            return;
        }
        "risen-reef-entries" => "7BB".into(),
        "heat-shimmer-copies" => "R".repeat(3 * recipe.size),
        _ => return,
    };
    state.players[0].mana_pool.add(&Mana::parse(&pool), None);
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    use ActionSpaceKind::{ChooseTarget, LookAndSelect, Modal, OrderTriggers};
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    match recipe.state.as_str() {
        "painters-servant-colors" => {
            cast(&mut env, "Green Sun's Zenith");
            assert_eq!(env.action_space_kind(), Some(Modal));
            choose(&mut env, |a| {
                matches!(a, Action::ChooseMode { mode: 12, .. })
            });
            let pass = before_resolution(env, false);
            let search = advance_to(pass.fork().unwrap(), LookAndSelect);
            assert_eq!(search.action_count().unwrap(), n + 1);
            points.push(("resolution".into(), pass));
            points.push(("select-creature".into(), search));
        }
        "helix-pinnacle-x" => {
            let x = activate(root, "Helix Pinnacle", 0);
            assert_eq!(x.action_space_kind(), Some(Modal));
            // Zero through N + 1 (the Mountain can also pay).
            assert_eq!(x.action_count().unwrap(), n + 2);
            let mut paid = x.fork().unwrap();
            choose(
                &mut paid,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
            );
            let pass = before_resolution(paid, false);
            let mut after = settle(pass.fork().unwrap());
            let helix = permanent(&mut after, "Helix Pinnacle");
            assert_eq!(
                after.fixture_game_mut().state.permanents[helix]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::Tower),
                n as i32
            );
            points.push(("choose-x".into(), x));
            points.push(("resolution".into(), pass));
        }
        "devoted-druid-untap" => {
            let tapped = permanent(&mut env, "Devoted Druid");
            assert!(
                env.fixture_game_mut().state.permanents[tapped]
                    .as_ref()
                    .unwrap()
                    .tapped
            );
            choose(
                &mut env,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == tapped),
            );
            let pass = before_resolution(env, false);
            let mut after = settle(pass.fork().unwrap());
            assert!(
                !after.fixture_game_mut().state.permanents[tapped]
                    .as_ref()
                    .unwrap()
                    .tapped
            );
            points.push(("resolution".into(), pass));
            points.push(("untapped".into(), after));
        }
        "risen-reef-entries" => {
            cast(&mut env, "Rise of the Dark Realms");
            let pass = before_resolution(env, false);
            let order = advance_to(pass.fork().unwrap(), OrderTriggers);
            let stacked = until(order.fork().unwrap(), "all Reef triggers stacked", |env| {
                env.fixture_game_mut().state.stack_objects.len() == 2 * n
            });
            points.push(("resolution".into(), pass));
            points.push(("order-reefs".into(), order));
            points.push(("look-at-land".into(), advance_to(stacked, LookAndSelect)));
        }
        "heat-shimmer-copies" => {
            let wall = permanent(&mut env, "Wall of Omens");
            for _ in 0..n {
                cast(&mut env, "Heat Shimmer");
                if env.action_space_kind() == Some(ChooseTarget) {
                    choose(
                        &mut env,
                        |a| matches!(a, Action::ChooseTarget { target: Target::Permanent(p), .. } if *p == wall),
                    );
                }
                env = settle(env);
            }
            assert_eq!(hob::battlefield_named(&mut env, 0, "Wall of Omens"), n);
            let order = until(env, "end-step exile triggers", |env| {
                env.action_space_kind() == Some(OrderTriggers)
            });
            let stacked = until(order.fork().unwrap(), "all exile triggers stacked", |env| {
                env.fixture_game_mut().state.stack_objects.len() == n
            });
            points.push(("order-exiles".into(), order));
            let pass = until(stacked, "first exile resolution", |env| {
                env.action_space_kind() == Some(ActionSpaceKind::Priority)
                    && env.fixture_game_mut().state.priority.consecutive_passes == 1
            });
            assert_eq!(
                hob::battlefield_named(&mut settle(pass.fork().unwrap()), 0, "Wall of Omens"),
                0
            );
            points.push(("resolution".into(), pass));
        }
        "faerie-macabre-targets" => {
            choose(&mut env, |a| {
                matches!(a, Action::ActivateCardAbility { .. })
            });
            for owner in [0, 1] {
                assert_eq!(env.action_space_kind(), Some(ChooseTarget));
                points.push((format!("target-{}", owner + 1), env.fork().unwrap()));
                let offers = actions(&mut env);
                let game = env.fixture_game_mut();
                let pick = offers
                    .iter()
                    .position(|a| match a {
                        Action::ChooseTarget {
                            target: Target::GraveyardCard(id),
                            ..
                        } => game.state[*id].owner == PlayerId(owner),
                        _ => false,
                    })
                    .unwrap();
                env.step(pick as i64).unwrap();
            }
        }
        _ => unreachable!(),
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guests_reach_their_card_decisions() {
        for state in STATES {
            let recipe = super::super::recipe(state.name, 4);
            let points = checkpoints(&super::super::build(&recipe), &recipe);
            for (label, env) in points {
                assert!(env.action_count().unwrap() > 1, "{} {label}", state.name);
            }
        }
    }
}
