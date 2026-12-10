//! Aetherdrift fourth cohort (set close): conditional draw/damage replacements (ActiveIf),
//! as-enters graveyard exile links (Mimeoplasm), graveyard embalm grants (Cursecloth),
//! Layer-4 chosen-type Vehicle dependency (Lifecraft Engine + March of the World Ooze),
//! batch Mount/Vehicle reanimation with counter replacements (Push the Limit + Velocipede),
//! mass-exile batch trigger (Ketramose), named multi-zone exile (Ancient Vendetta),
//! overlapping multi-clause graveyard targeting (Rise from the Wreck), consecutive
//! after-main combats (Full Throttle), and unattackable planeswalker + max-speed damage.
use std::sync::Arc;

use super::{
    actions, advance_to, before_resolution, combat, follow, hob,
    msh::{choose, permanent},
    msh_connive::cast,
    settle, until, Action, ActionSpaceKind, AttachmentTarget, Env, PlayerId, Recipe, Seat, State,
    Target, ZoneType,
};
use managym::{
    flow::turn::StepKind,
    state::{
        effect::{Affected, EffectDuration, Modification},
        game_object::PermanentId,
        mana::Mana,
        permanent::ValueChoice,
        player::ManaPayment,
    },
};

const VNWXT: &str = "Vnwxt, Verbose Host";
const MIMEOPLASM: &str = "Mimeoplasm, Revered One";
const CURSECLOTH: &str = "Cursecloth Wrappings";
const LIFECRAFT: &str = "Lifecraft Engine";
const OOZE: &str = "March of the World Ooze";
const PUSH: &str = "Push the Limit";
const VELOCIPEDE: &str = "Thunderous Velocipede";
const KETRAMOSE: &str = "Ketramose, the New Dawn";
const VENDETTA: &str = "Ancient Vendetta";
const RISE: &str = "Rise from the Wreck";
const THROTTLE: &str = "Full Throttle";
const FAR_FORTUNE: &str = "Far Fortune, End Boss";
const AETHERSPARK: &str = "The Aetherspark";

pub(super) const STATES: &[State] = &[
    State::new(
        "dft-vnwxt-draw",
        "Vnwxt at max speed beside Eruth resolves Prosperity for X = N with ActiveIf draw replacement ordering",
    ),
    State::new(
        "dft-mimeoplasm-exile",
        "Mimeoplasm cast for X = N exiles up to N distinct graveyard creatures on entry and targets N linked exiles",
    ),
    State::new(
        "dft-cursecloth-embalm",
        "Cursecloth Wrappings grants embalm until end of turn to N distinct graveyard creature cards",
    ),
    State::new(
        "dft-lifecraft-ooze",
        "Lifecraft Engine beside March of the World Ooze and N animated Vehicles exercises Layer-4 chosen-type dependency",
    ),
    State::new(
        "dft-push-velocipede",
        "Push the Limit returns N Mounts and Vehicles from graveyard under Thunderous Velocipede and schedules end-step sacrifice",
    ),
    State::new(
        "dft-ketramose-exile",
        "Ketramose watches Lantern of the Lost exile N graveyard cards simultaneously for one batch trigger",
    ),
    State::new(
        "dft-ancient-vendetta",
        "Ancient Vendetta opens catalog-wide card naming and searches N cards across opposing zones",
    ),
    State::new(
        "dft-rise-wreck",
        "Rise from the Wreck selects up to four overlapping creature/Mount/Vehicle/vanilla targets across N graveyard cards",
    ),
    State::new(
        "dft-full-throttle",
        "Full Throttle in postcombat main schedules two consecutive after-main combats and untaps N prior attackers",
    ),
    State::new(
        "dft-far-fortune-aetherspark",
        "Far Fortune at max speed attacks with N creatures while an attached Aetherspark filters opposing defenders",
    ),
];

fn simple_vehicles(n: usize) -> Vec<String> {
    let kinds = hob::distinct_cards(n.min(8), |c| {
        c.subtypes.iter().any(|s| s == "Vehicle")
            && c.abilities.is_empty()
            && c.replacement_effects.is_empty()
    });
    kinds.into_iter().cycle().take(n).collect()
}

fn simple_mounts_and_vehicles(n: usize) -> Vec<String> {
    let kinds = hob::distinct_cards(n.min(12), |c| {
        c.subtypes.iter().any(|s| s == "Vehicle" || s == "Mount")
            && c.abilities.is_empty()
            && c.replacement_effects.is_empty()
    });
    kinds.into_iter().cycle().take(n).collect()
}

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [own, opp] = seats;
    match name {
        "dft-vnwxt-draw" => {
            own.add(VNWXT, 1);
            own.add("Eruth, Tormented Prophet", 1);
            own.hand.push("Prosperity".into());
            own.library_top = vec!["Island".into(); 4 * n + 8];
        }
        "dft-mimeoplasm-exile" => {
            own.hand.push(MIMEOPLASM.into());
            own.graveyard.extend(hob::vanilla_creatures(n));
        }
        "dft-cursecloth-embalm" => {
            own.add(CURSECLOTH, n);
            own.graveyard.extend(hob::vanilla_creatures(n));
        }
        "dft-lifecraft-ooze" => {
            own.add(LIFECRAFT, 1);
            own.add(OOZE, 1);
            own.battlefield.extend(simple_vehicles(n));
        }
        "dft-push-velocipede" => {
            own.add(VELOCIPEDE, 1);
            own.hand.push(PUSH.into());
            own.graveyard.extend(simple_mounts_and_vehicles(n));
        }
        "dft-ketramose-exile" => {
            own.add(KETRAMOSE, 1);
            own.add("Lantern of the Lost", 1);
            own.graveyard.extend(hob::vanilla_creatures(n));
            own.library_top = vec!["Plains".into(); 8];
        }
        "dft-ancient-vendetta" => {
            own.hand.push(VENDETTA.into());
            opp.hand
                .extend(std::iter::repeat_n("Gray Ogre".into(), n.min(4)));
            opp.graveyard.extend(hob::vanilla_creatures(n));
            opp.library_top = vec!["Gray Ogre".into(); n];
        }
        "dft-rise-wreck" => {
            own.hand.push(RISE.into());
            let mut pool = Vec::with_capacity(n);
            let mounts_vehicles = simple_mounts_and_vehicles((n / 2).max(1));
            let vanillas = hob::vanilla_creatures(n - mounts_vehicles.len());
            pool.extend(mounts_vehicles);
            pool.extend(vanillas);
            own.graveyard.extend(pool);
        }
        "dft-full-throttle" => {
            own.hand.push(THROTTLE.into());
            own.add("Mountain", 6);
            own.battlefield.extend(hob::vanilla_creatures(n));
        }
        "dft-far-fortune-aetherspark" => {
            own.add(FAR_FORTUNE, 1);
            own.battlefield.extend(hob::vanilla_creatures(n));
            opp.add(AETHERSPARK, 1);
            opp.add("Gray Ogre", 1);
            opp.add("Chandra, Spark Hunter", 1);
        }
        _ => unreachable!(),
    }
    for seat in seats {
        seat.add("Mountain", 1);
        seat.hand.push("Lightning Bolt".into());
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let n = recipe.size;
    let g = env.fixture_game_mut();
    g.mana_payment = [ManaPayment::Auto; 2];
    g.state.players[1].life = 10_000;
    for p in g.state.permanents.iter_mut().flatten() {
        p.without_continuous_control = false;
    }
    let pool = match recipe.state.as_str() {
        "dft-vnwxt-draw" => {
            g.state.players[0].speed = 4;
            "U".repeat(n + 1)
        }
        "dft-mimeoplasm-exile" => format!("{}UBG", n + 2),
        "dft-cursecloth-embalm" => "6WWWWUUUUBBBBRRRRGGGG".into(),
        "dft-lifecraft-ooze" => {
            let engine = permanent(env, LIFECRAFT);
            let game = env.fixture_game_mut();
            game.state.permanents[engine].as_mut().unwrap().chosen =
                Some(Arc::new(ValueChoice::CreatureType("Zombie".into())));
            let vehicles: Vec<_> = game
                .state
                .permanents
                .iter()
                .flatten()
                .filter(|p| {
                    game.state[p.object].name != LIFECRAFT
                        && game.state[p.object].subtypes.iter().any(|s| s == "Vehicle")
                })
                .map(|p| Affected::Object(p.object))
                .collect();
            let engine_obj = game.state.permanents[engine].as_ref().unwrap().object;
            game.apply_continuous(
                Some(engine_obj),
                PlayerId(0),
                vehicles,
                Modification::BecomeCreature,
                EffectDuration::EndOfTurn,
            );
            String::new()
        }
        "dft-push-velocipede" => "5RR".into(),
        "dft-ketramose-exile" => "1".into(),
        "dft-ancient-vendetta" => "3B".into(),
        "dft-rise-wreck" => "2G".into(),
        "dft-full-throttle" => "4RR".into(),
        "dft-far-fortune-aetherspark" => {
            g.state.players[0].speed = 4;
            // Attach opponent's Aetherspark to opponent's Gray Ogre so it cannot be attacked.
            let spark = permanent(env, AETHERSPARK);
            let game = env.fixture_game_mut();
            let ogre_obj = game
                .state
                .permanents
                .iter()
                .flatten()
                .find(|p| p.controller == PlayerId(1) && game.state[p.object].name == "Gray Ogre")
                .map(|p| p.object)
                .expect("opposing Gray Ogre");
            game.state.permanents[spark].as_mut().unwrap().attached_to =
                Some(AttachmentTarget::Permanent(ogre_obj));
            String::new()
        }
        _ => unreachable!(),
    };
    if !pool.is_empty() {
        env.fixture_game_mut().state.players[0]
            .mana_pool
            .add(&Mana::parse(&pool), None);
    }
}

type Points = Vec<(String, Env)>;

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Points {
    let n = recipe.size;
    let mut env = root.fork().unwrap();
    match recipe.state.as_str() {
        "dft-vnwxt-draw" => {
            cast(&mut env, "Prosperity");
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
            );
            let resolution = before_resolution(env, false);
            let draw_choice = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                draw_choice.action_space_kind(),
                Some(ActionSpaceKind::Modal)
            );
            vec![
                ("resolution".into(), resolution),
                ("draw-choice".into(), draw_choice),
            ]
        }
        "dft-mimeoplasm-exile" => {
            let mut points = vec![("priority".into(), root.fork().unwrap())];
            cast(&mut env, MIMEOPLASM);
            choose(
                &mut env,
                |a| matches!(a, Action::ChooseMode { mode, .. } if *mode == n),
            );
            let resolution = before_resolution(env, false);
            let mut entering = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                entering.action_space_kind(),
                Some(ActionSpaceKind::LookAndSelect)
            );
            points.push(("as-enters".into(), entering.fork().unwrap()));
            while entering.action_space_kind() == Some(ActionSpaceKind::LookAndSelect) {
                choose(&mut entering, |a| matches!(a, Action::SelectCard { .. }));
            }
            let mut on_board = settle(entering);
            points.push(("linked-copy".into(), on_board.fork().unwrap()));
            let mimeo = permanent(&mut on_board, MIMEOPLASM);
            choose(
                &mut on_board,
                |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == mimeo),
            );
            points.push(("target-copy".into(), on_board));
            points
        }
        "dft-cursecloth-embalm" => {
            let gy_objects: Vec<_> = {
                let g = env.fixture_game_mut();
                g.state
                    .zones
                    .zone_objects(ZoneType::Graveyard, PlayerId(0))
                    .to_vec()
            };
            let wrappings: Vec<PermanentId> = {
                let g = env.fixture_game_mut();
                g.state
                    .permanents
                    .iter()
                    .enumerate()
                    .filter_map(|(i, p)| {
                        p.as_ref()
                            .filter(|p| g.state[p.object].name == CURSECLOTH)
                            .map(|_| PermanentId(i))
                    })
                    .collect()
            };
            assert_eq!(wrappings.len(), n);
            for (wrap, target) in wrappings.into_iter().zip(gy_objects) {
                choose(
                    &mut env,
                    |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == wrap),
                );
                choose(
                    &mut env,
                    |a| matches!(a, Action::ChooseTarget { target: Target::GraveyardCard(o), .. } if *o == target),
                );
                env = settle(before_resolution(env, false));
            }
            let granted = env.fork().unwrap();
            let embalm = actions(&mut env)
                .iter()
                .position(|a| matches!(a, Action::ActivateCardAbility { .. }))
                .expect("granted embalm offered");
            env.step(embalm as i64).unwrap();
            let resolution = before_resolution(env, false);
            vec![
                ("priority".into(), granted),
                ("embalm-resolve".into(), resolution),
            ]
        }
        "dft-lifecraft-ooze" => {
            vec![("priority".into(), root.fork().unwrap())]
        }
        "dft-push-velocipede" => {
            cast(&mut env, PUSH);
            let resolution = before_resolution(env, false);
            let after = settle(resolution.fork().unwrap());
            let end_step = until(after, "end-step", |e| {
                e.fixture_game_mut().state.turn.current_step_kind() == StepKind::End
                    && !e.fixture_game_mut().state.stack_objects.is_empty()
            });
            let end_resolution = before_resolution(end_step, false);
            vec![
                ("resolution".into(), resolution),
                ("end-step".into(), end_resolution),
            ]
        }
        "dft-ketramose-exile" => {
            let mut points = vec![("priority".into(), root.fork().unwrap())];
            hob::choose_named(&mut env, "Lantern of the Lost");
            let mass_exile = before_resolution(env, false);
            points.push(("mass-exile".into(), mass_exile));
            points
        }
        "dft-ancient-vendetta" => {
            cast(&mut env, VENDETTA);
            if env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                choose(&mut env, |_| true);
            }
            let resolution = before_resolution(env, false);
            let mut naming = follow(&resolution, &[("resolve", 0)]);
            let mut points = vec![("name-card".into(), naming.fork().unwrap())];
            while naming.action_space_kind() != Some(ActionSpaceKind::LookAndSelect)
                && naming.action_space_kind() != Some(ActionSpaceKind::Priority)
            {
                let offered = actions(&mut naming);
                let idx = offered
                    .iter()
                    .position(|a| {
                        format!("{a:?}").contains("Gray Ogre")
                            || matches!(a, Action::ChooseMode { .. })
                    })
                    .unwrap_or(0);
                naming.step(idx as i64).unwrap();
            }
            points.push(("post-name".into(), naming));
            points
        }
        "dft-rise-wreck" => {
            let mut points = vec![("priority".into(), root.fork().unwrap())];
            cast(&mut env, RISE);
            assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::ChooseTarget));
            points.push(("target".into(), env.fork().unwrap()));
            while env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                choose(&mut env, |a| matches!(a, Action::ChooseTarget { .. }));
            }
            let resolution = before_resolution(env, false);
            points.push(("resolution".into(), resolution));
            points
        }
        "dft-full-throttle" => {
            let mut env = advance_to(env, ActionSpaceKind::DeclareAttacker);
            while env.action_space_kind() == Some(ActionSpaceKind::DeclareAttacker) {
                let offered = actions(&mut env);
                if let Some(idx) = offered.iter().position(|a| {
                    matches!(
                        a,
                        Action::DeclareAttacker {
                            attack: Some(_),
                            ..
                        }
                    )
                }) {
                    env.step(idx as i64).unwrap();
                } else {
                    choose(&mut env, |a| {
                        matches!(a, Action::DeclareAttacker { attack: None, .. })
                    });
                    break;
                }
            }
            let mut env = until(env, "postcombat-main", |e| {
                e.fixture_game_mut().state.turn.current_step_kind() == StepKind::PostcombatMain
                    && e.action_space_kind() == Some(ActionSpaceKind::Priority)
            });
            cast(&mut env, THROTTLE);
            let resolution = before_resolution(env, false);
            let resolved = settle(resolution.fork().unwrap());
            let extra_combat = advance_to(resolved, ActionSpaceKind::DeclareAttacker);
            assert_eq!(
                extra_combat.action_space_kind(),
                Some(ActionSpaceKind::DeclareAttacker)
            );
            vec![
                ("resolution".into(), resolution),
                ("extra-combat".into(), extra_combat),
            ]
        }
        "dft-far-fortune-aetherspark" => {
            let declare = advance_to(env, ActionSpaceKind::DeclareAttacker);
            let damage = combat(&declare, false).expect("combat damage");
            vec![("attack".into(), declare), ("damage".into(), damage)]
        }
        _ => unreachable!(),
    }
}

#[test]
fn reaches_dft_fourth_decisions_at_each_size() {
    for state in STATES {
        for &size in state.sizes {
            let recipe = super::recipe(state.name, size);
            for (label, env) in checkpoints(&super::build(&recipe), &recipe) {
                assert!(
                    env.action_count().unwrap() > 0,
                    "{} {label} {size}",
                    state.name
                );
            }
        }
    }
}
