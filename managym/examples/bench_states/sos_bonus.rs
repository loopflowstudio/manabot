//! Secrets of Strixhaven bonus sheets: face-down casts, Ad Nauseam's reveal
//! loop and Deflecting Palm's chosen source.
use super::{
    actions, before_resolution, follow, msh::choose, msh_connive::cast, Action, ActionSpaceKind,
    Env, Recipe, Seat, State,
};
use managym::state::{card::SpellProfile, mana::Mana};

pub(super) const STATES: &[State] = &[
    State::new(
        "sos-morph-hand",
        "N Grim Haruspexes in hand beside N manifests; each offers a face-down cast, then one is cast",
    ),
    State::new(
        "sos-ad-nauseam",
        "Ad Nauseam over a library of N Lightning Bolts; each reveal offers another",
    ),
    State::new(
        "sos-deflecting-palm",
        "Deflecting Palm chooses a source among N creatures per side",
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "sos-morph-hand" => {
            own.hand
                .extend(std::iter::repeat_n("Grim Haruspex".into(), n));
            own.manifests = n;
        }
        "sos-ad-nauseam" => {
            own.hand.push("Ad Nauseam".into());
            own.library_top = vec!["Lightning Bolt".into(); n];
        }
        "sos-deflecting-palm" => {
            own.add("Gray Ogre", n);
            opponent.add("Gray Ogre", n);
            own.hand.push("Deflecting Palm".into());
        }
        _ => unreachable!(),
    }
    opponent.add("Mountain", 1);
    opponent.hand.push("Lightning Bolt".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let pool = match recipe.state.as_str() {
        "sos-morph-hand" => "CCC",
        "sos-ad-nauseam" => "CCCBB",
        "sos-deflecting-palm" => "RW",
        _ => unreachable!(),
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "sos-morph-hand" => {
            let offers = actions(&mut env);
            assert!(offers.iter().any(|a| matches!(
                a,
                Action::CastSpell {
                    profile: SpellProfile::FaceDown,
                    ..
                }
            )));
            choose(&mut env, |a| {
                matches!(
                    a,
                    Action::CastSpell {
                        profile: SpellProfile::FaceDown,
                        ..
                    }
                )
            });
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env));
        }
        "sos-ad-nauseam" => {
            cast(&mut env, "Ad Nauseam");
            let env = before_resolution(env, false);
            let reveal = follow(&env, &[("resolve", 0)]);
            points.push(("resolution".into(), env));
            points.push(("reveal".into(), reveal));
        }
        "sos-deflecting-palm" => {
            cast(&mut env, "Deflecting Palm");
            let env = before_resolution(env, false);
            let source = follow(&env, &[("resolve", 0)]);
            assert_ne!(source.action_space_kind(), Some(ActionSpaceKind::Priority));
            points.push(("resolution".into(), env));
            points.push(("source".into(), source));
        }
        _ => unreachable!(),
    }
    points
}
