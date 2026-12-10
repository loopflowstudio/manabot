use std::collections::HashSet;

use crate::{
    agent::observation::Observation,
    flow::game::Game,
    state::{game_object::PlayerId, zone::ZoneType},
};

use super::differential::{check_history_views, LifeBaseline};

pub(super) fn check(game: &Game, life_baseline: &LifeBaseline) -> Result<(), String> {
    game.assert_stack_consistent();
    let mut objects = HashSet::new();
    for seat in [PlayerId(0), PlayerId(1)] {
        for zone in ZoneType::ALL {
            for &object in game.state.zones.zone_objects(zone, seat).iter() {
                if !objects.insert(object) {
                    return Err(format!("invariant: duplicate zone object {object:?}"));
                }
                if game.state.zones.zone_of(object) != Some(zone)
                    || game.state.object(object).is_err()
                {
                    return Err(format!(
                        "invariant: stale or misplaced object {object:?} in {zone:?}"
                    ));
                }
            }
        }
    }
    if objects.len() != game.state.zones.placed_count() {
        return Err("invariant: zone list and slot inventory sizes differ".into());
    }
    let mut ids = HashSet::new();
    for stack in &game.state.stack_objects {
        if !ids.insert(stack.id()) {
            return Err(format!("invariant: duplicate stack id {:?}", stack.id()));
        }
    }
    for permanent in game.state.permanents.iter().flatten() {
        if !objects.contains(&permanent.object)
            || game.state.zones.zone_of(permanent.object) != Some(ZoneType::Battlefield)
        {
            return Err(format!(
                "invariant: permanent missing from battlefield {:?}",
                permanent.object
            ));
        }
    }
    for seat in [PlayerId(0), PlayerId(1)] {
        Observation::try_for_player(game, seat).map_err(|error| error.to_string())?;
    }
    check_history_views(game, life_baseline)
}
