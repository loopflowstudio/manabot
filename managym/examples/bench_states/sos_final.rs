//! Secrets of Strixhaven closing cohort: miracle, named lands, skipped turns
//! and life-gain triggers on entering tokens.
use super::{
    actions, before_resolution, first_action, follow,
    msh::{choose, permanent},
    msh_connive::cast,
    reach, until, Action, ActionSpaceKind, Env, PlayerId, Recipe, Seat, State,
};
use managym::state::{
    ability::Actor,
    card::{ReplacementEffect, Skipped},
    effect::{Affected, EffectDuration, Modification},
    mana::Mana,
    permanent::ValueChoice,
};
use std::sync::Arc;

const HAMLET: &str = "Petrified Hamlet";

pub(super) const STATES: &[State] = &[
    State::new(
        "sos-miracle-draw",
        "Prosperity for N, with Lorehold giving the first card drawn miracle",
    ),
    State::new(
        "sos-miracle-control",
        "The same Prosperity beside a Hill Giant",
    ),
    State::new(
        "sos-hamlet-lands",
        "Petrified Hamlet names Forest over N Forests; each taps for {G} or {C}",
    ),
    State::new(
        "sos-hamlet-control",
        "N Breeding Pools beside a Hamlet naming Island; as many mana choices, printed",
    ),
    State::sized(
        "sos-name-land",
        "Petrified Hamlet's entry names one of the catalog's lands",
        &[1],
    ),
    State::new("sos-skip-turns", "The opponent skips their next N turns"),
    State::sized(
        "sos-lumaret-tokens",
        "United Front for N beside N Bogwater Lumarets and N Pest Mascots",
        &[2, 4, 8],
    ),
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opponent] = seats;
    match name {
        "sos-miracle-draw" | "sos-miracle-control" => {
            own.add(
                if name == "sos-miracle-draw" {
                    "Lorehold, the Historian"
                } else {
                    "Hill Giant"
                },
                1,
            );
            own.hand.push("Prosperity".into());
            own.library_top = vec!["Lightning Bolt".into(); n + 1];
        }
        "sos-hamlet-lands" | "sos-hamlet-control" => {
            own.add(HAMLET, 1);
            own.add(
                if name == "sos-hamlet-lands" {
                    "Forest"
                } else {
                    "Breeding Pool"
                },
                n,
            );
            own.hand.push("Gray Ogre".into());
            own.hand.push("Giant Spider".into());
        }
        "sos-name-land" => own.hand.push(HAMLET.into()),
        "sos-skip-turns" => {}
        "sos-lumaret-tokens" => {
            own.add("Bogwater Lumaret", n);
            own.add("Pest Mascot", n);
            own.hand.push("United Front".into());
        }
        _ => unreachable!(),
    }
    opponent.add("Mountain", 1);
    opponent.hand.push("Lightning Bolt".into());
    own.hand.push("Plains".into());
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let n = recipe.size;
    let pool = match recipe.state.as_str() {
        "sos-miracle-draw" | "sos-miracle-control" => format!("{n}U"),
        "sos-lumaret-tokens" => format!("{n}WW"),
        _ => String::new(),
    };
    let named = match recipe.state.as_str() {
        "sos-hamlet-lands" => Some("Forest"),
        "sos-hamlet-control" => Some("Island"),
        _ => None,
    };
    if let Some(name) = named {
        let hamlet = permanent(env, HAMLET);
        env.fixture_game_mut().state.permanents[hamlet]
            .as_mut()
            .unwrap()
            .chosen = Some(Arc::new(ValueChoice::CardName(name.into())));
    }
    let game = env.fixture_game_mut();
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse(&pool), None);
    if recipe.state == "sos-skip-turns" {
        for _ in 0..n {
            game.apply_continuous(
                None,
                PlayerId(0),
                [Affected::Player(PlayerId(1))],
                Modification::replacement(ReplacementEffect::Skip {
                    who: Actor::You,
                    what: Skipped::Turn,
                }),
                EffectDuration::Indefinite,
            );
        }
    }
}

fn announce_x(env: &mut Env, n: usize) {
    if env.action_space_kind() == Some(ActionSpaceKind::Priority) {
        return;
    }
    choose(
        env,
        |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
    );
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let mut env = root.fork().unwrap();
    let n = recipe.size;
    match recipe.state.as_str() {
        "sos-miracle-draw" | "sos-miracle-control" => {
            cast(&mut env, "Prosperity");
            announce_x(&mut env, n);
            let env = before_resolution(env, false);
            points.push(("resolution".into(), env.fork().unwrap()));
            if recipe.state == "sos-miracle-draw" {
                let offer = follow(&env, &[("resolve", 0)]);
                assert_ne!(
                    offer.action_space_kind(),
                    Some(ActionSpaceKind::Priority),
                    "the first draw asks about miracle"
                );
                points.push(("reveal".into(), offer));
            }
        }
        "sos-hamlet-lands" | "sos-hamlet-control" => {
            cast(&mut env, "Giant Spider");
            points.push(("payment".into(), env));
        }
        "sos-name-land" => {
            let offers = actions(&mut env);
            let game = env.fixture_game_mut();
            let hamlet = offers
                .iter()
                .position(|a| {
                    matches!(a, Action::PlayLand { object, .. } if game.state[*object].name == HAMLET)
                })
                .unwrap();
            env.step(hamlet as i64).unwrap();
            points.push(("name".into(), reach(&env, "name")));
        }
        "sos-skip-turns" => {
            let turn = env.fixture_game_mut().state.turn.turn_number;
            let end = until(env, "the end step", |env| {
                env.fixture_game_mut().state.turn.current_step_kind() == super::StepKind::End
                    && first_action(env, "resolve").is_some()
            });
            points.push(("end-step".into(), end.fork().unwrap()));
            let next = until(end, "the next turn", |env| {
                env.fixture_game_mut().state.turn.turn_number > turn
            });
            let mut seen = next.fork().unwrap();
            assert_eq!(seen.fixture_game_mut().active_player(), PlayerId(0));
            points.push(("after-skips".into(), next));
        }
        "sos-lumaret-tokens" => {
            cast(&mut env, "United Front");
            announce_x(&mut env, n);
            let env = before_resolution(env, false);
            let placed = follow(&env, &[("resolve", 0)]);
            points.push(("resolution".into(), env));
            points.push(("triggers".into(), placed));
        }
        _ => unreachable!(),
    }
    points
}
