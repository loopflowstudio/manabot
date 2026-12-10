//! Equipment choices, linked exile and replacement effects from Final Fantasy.
use super::{
    actions, advance_to, before_resolution, combat, damage, follow, hob, settle, Action,
    ActionSpaceKind, AttachmentTarget, CounterKind, Env, PlayerId, Recipe, Seat, State, Target,
    ZoneType,
};
use managym::{
    flow::zones::TransformCause,
    state::{
        ability::{Ability, Effect, TriggerProgram},
        game_object::PermanentId,
        mana::Mana,
    },
};

pub(super) const STATES: &[State] = &[
    State::new(
        "beatrix-equipment-attach",
        "Beatrix chooses any of N Equipment to attach to one of N other creatures",
    ),
    State::new(
        "quina-doubled-tokens",
        "N Job select triggers with Quina and Anointed Procession; order replacements and choose the bearer",
    ),
    State::new(
        "masamune-emblem-deaths",
        "Day of Judgment kills N creatures including The Masamune's bearer beside N Sephiroth emblems; the wipe offers 2N² triggers to order",
    ),
    State::new(
        "adamantoise-damage-redirect",
        "N attackers facing Ancient Adamantoise and N blockers; redirect combat damage",
    ),
    State::new(
        "ultima-blight-lands",
        "Ultima beside N Starting Towns and N blighted Forests, pricing a spell and targeting a land in combat; search allocates 9.8 to 72.9 MB from N=4 to 16",
    ),
    State::new(
        "zack-fair-equipment-lki",
        "Zack Fair sacrifices himself wearing N Equipment; choose a recipient among N other creatures, then one Equipment; search tries four simulations per Equipment",
    ),
    State::new(
        "cloud-equip-discount",
        "N Colossus Hammers can equip Cloud at a discount or any of N other creatures at full price; equip-target search allocates 2.4 to 19.0 MB from N=4 to 16",
    ),
    State::new(
        "magitek-crew-choices",
        "Magitek Armor crews with any of N creatures of differing power, then offers excess crew",
    ),
    State::new(
        "darkness-crystal-exile",
        "The Darkness Crystal exiles N opposing creatures in a wipe, then targets one",
    ),
    State::new(
        "machinist-arsenal-artifacts",
        "A Hero equipped with Machinist's Arsenal attacks beside N other artifacts",
    ),
];

pub(super) fn seats(name: &str, size: usize, seats: &mut [Seat; 2]) {
    let [seat, other] = seats;
    // Keep a response in both hands across combat and stack resolutions.
    for player in [&mut *seat, &mut *other] {
        player.hand.push("Lightning Bolt".into());
        player.add("Mountain", 1);
    }
    match name {
        "beatrix-equipment-attach" | "zack-fair-equipment-lki" | "cloud-equip-discount" => {
            let legend = match name {
                "beatrix-equipment-attach" => "Beatrix, Loyal General",
                "zack-fair-equipment-lki" => "Zack Fair",
                _ => "Cloud, Planet's Champion",
            };
            seat.add(legend, 1);
            seat.add("Colossus Hammer", size);
            seat.battlefield.extend(hob::vanilla_creatures(size));
        }
        "quina-doubled-tokens" => {
            seat.add("Quina, Qu Gourmet", 1);
            seat.add("Anointed Procession", 1);
            seat.entered = vec!["Monk's Fist".into(); size];
        }
        "masamune-emblem-deaths" => {
            seat.add("Sephiroth, Fabled SOLDIER", 1);
            seat.add("The Masamune", 1);
            seat.hand.insert(0, "Day of Judgment".into());
            other.add("Gray Ogre", size - 1);
        }
        "adamantoise-damage-redirect" => {
            seat.add("Raging Goblin", size);
            other.add("Ancient Adamantoise", 1);
            other.add("Raging Goblin", size);
        }
        "ultima-blight-lands" => {
            seat.add("Ultima, Origin of Oblivion", 1);
            seat.add("Starting Town", size);
            seat.add("Forest", size);
            seat.hand.push("Iron Giant".into());
        }
        "magitek-crew-choices" => {
            seat.add("Magitek Armor", 1);
            seat.add("Gray Ogre", size);
        }
        "darkness-crystal-exile" => {
            seat.add("The Darkness Crystal", 1);
            seat.hand.insert(0, "Day of Judgment".into());
            other.add("Gray Ogre", size);
        }
        "machinist-arsenal-artifacts" => {
            seat.add("Machinist's Arsenal", 1);
            seat.cycle(&["token.hero"], 1);
            seat.add("Colossus Hammer", size);
        }
        _ => unreachable!(),
    }
}

fn permanents(env: &mut Env, name: &str) -> Vec<PermanentId> {
    let game = env.fixture_game_mut();
    game.state
        .zones
        .battlefield_objects(PlayerId(0))
        .iter()
        .filter(|&&id| game.state[id].name == name)
        .map(|&id| game.state.permanent_of(id).unwrap())
        .collect()
}

fn attach(env: &mut Env, equipment: &str, host: PermanentId) {
    let items = permanents(env, equipment);
    let game = env.fixture_game_mut();
    let host = game.state.permanents[host].as_ref().unwrap().object;
    for item in items {
        game.state.permanents[item].as_mut().unwrap().attached_to =
            Some(AttachmentTarget::Permanent(host));
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let size = recipe.size;
    let pool = match recipe.state.as_str() {
        "masamune-emblem-deaths" => {
            let bearer = permanents(env, "Sephiroth, Fabled SOLDIER")[0];
            attach(env, "The Masamune", bearer);
            let game = env.fixture_game_mut();
            for _ in 0..2 * size - 1 {
                game.transform_permanent(bearer, TransformCause::Instruction);
            }
            assert_eq!(
                game.state
                    .zones
                    .zone_objects(ZoneType::Command, PlayerId(0))
                    .len(),
                size
            );
            "2WW"
        }
        "zack-fair-equipment-lki" => {
            let zack = permanents(env, "Zack Fair")[0];
            attach(env, "Colossus Hammer", zack);
            "1"
        }
        "magitek-crew-choices" => {
            for (i, id) in permanents(env, "Gray Ogre").into_iter().enumerate() {
                env.fixture_game_mut().state.permanents[id]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::PlusOnePlusOne, i as i32);
            }
            return;
        }
        "machinist-arsenal-artifacts" => {
            let hero = permanents(env, "Hero Token")[0];
            attach(env, "Machinist's Arsenal", hero);
            assert_eq!(
                env.fixture_game_mut().characteristics(hero).pt().0,
                1 + 2 * (size as i32 + 1)
            );
            env.fixture_game_mut().state.players[1].life = 1000;
            return;
        }
        "ultima-blight-lands" => {
            let ultima = permanents(env, "Ultima, Origin of Oblivion")[0];
            let forests = permanents(env, "Forest");
            let game = env.fixture_game_mut();
            let source = game.state.permanents[ultima].as_ref().unwrap().object;
            let Ability::Triggered {
                program: TriggerProgram::Effects(program),
                ..
            } = &game.state[source].abilities[0]
            else {
                unreachable!()
            };
            let [Effect::TargetClause { effects, .. }] = program.as_slice() else {
                unreachable!()
            };
            let effects = effects.clone();
            for land in forests {
                game.state.permanents[land]
                    .as_mut()
                    .unwrap()
                    .change_counters(CounterKind::Blight, 1);
                let land = game.affected_permanent(land).unwrap();
                for effect in &effects {
                    if let Effect::ApplyContinuous {
                        modification,
                        duration,
                        ..
                    } = effect
                    {
                        game.apply_continuous(
                            Some(source),
                            PlayerId(0),
                            [land],
                            modification
                                .resolve(|_| unreachable!("blight has no variable amounts")),
                            *duration,
                        );
                    }
                }
            }
            return;
        }
        "cloud-equip-discount" => "8",
        "darkness-crystal-exile" => "2WW",
        _ => return,
    };
    env.fixture_game_mut().state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
}

fn pick(env: &mut Env, matches: impl Fn(&Action) -> bool) {
    let offered = actions(env);
    let index = offered
        .iter()
        .position(matches)
        .unwrap_or_else(|| panic!("unexpected offers {offered:?}"));
    env.step(index as i64).unwrap();
}

fn wipe(root: &Env) -> Env {
    let mut env = root.fork().unwrap();
    let offered = actions(&mut env);
    let game = env.fixture_game_mut();
    let index = offered
        .iter()
        .position(|action| {
            matches!(action, Action::CastSpell { object, .. }
            if game.state[*object].name == "Day of Judgment")
        })
        .expect("the wipe is payable");
    env.step(index as i64).unwrap();
    before_resolution(env, false)
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let size = recipe.size;
    let mut env = root.fork().unwrap();
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let following: Vec<(String, Env)> = match recipe.state.as_str() {
        "beatrix-equipment-attach" => {
            let target = advance_to(env, ActionSpaceKind::ChooseTarget);
            env = advance_to(target.fork().unwrap(), ActionSpaceKind::LookAndSelect);
            assert_eq!(env.action_count().unwrap(), size + 1);
            let first = env.fork().unwrap();
            for _ in 1..size {
                pick(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            }
            vec![
                ("target".into(), target),
                ("first-equipment".into(), first),
                ("last-equipment".into(), env),
            ]
        }
        "quina-doubled-tokens" => {
            env = advance_to(env, ActionSpaceKind::Modal);
            assert_eq!(env.action_count().unwrap(), 2);
            let select = advance_to(env.fork().unwrap(), ActionSpaceKind::LookAndSelect);
            assert!((3..=4).contains(&select.action_count().unwrap()));
            let mut last = select.fork().unwrap();
            for _ in 1..size {
                pick(&mut last, |a| matches!(a, Action::SelectCard { .. }));
                last = advance_to(last, ActionSpaceKind::Modal);
                last = advance_to(last, ActionSpaceKind::LookAndSelect);
            }
            vec![
                ("replacement-order".into(), env),
                ("first-job-select".into(), select),
                ("last-job-select".into(), last),
            ]
        }
        "masamune-emblem-deaths" => {
            let resolution = wipe(root);
            let after = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                after.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers)
            );
            assert_eq!(after.action_count().unwrap(), 2 * size * size);
            vec![("resolution".into(), resolution)]
        }
        "adamantoise-damage-redirect" => {
            let before = damage(root).unwrap();
            let mut after = follow(&before, &[("damage", 0)]);
            let game = after.fixture_game_mut();
            let turtle = game
                .state
                .permanents
                .iter()
                .flatten()
                .find(|p| game.state[p.object].name == "Ancient Adamantoise")
                .unwrap();
            assert_eq!(turtle.damage, size as i32);
            vec![("damage".into(), before)]
        }
        "ultima-blight-lands" => {
            let attack = combat(root, false).unwrap();
            let target = advance_to(
                follow(&attack, &[("attack", 0)]),
                ActionSpaceKind::ChooseTarget,
            );
            assert_eq!(target.action_count().unwrap(), size + 3);
            vec![("blight-target".into(), target)]
        }
        "zack-fair-equipment-lki" => {
            let zack = permanents(&mut env, "Zack Fair")[0];
            hob::choose_named(&mut env, "Zack Fair");
            let target = advance_to(env, ActionSpaceKind::ChooseTarget);
            env = target.fork().unwrap();
            pick(&mut env, |action| {
                matches!(action, Action::ChooseTarget { target: Target::Permanent(host), .. }
                    if *host != zack)
            });
            let select = advance_to(env, ActionSpaceKind::LookAndSelect);
            assert_eq!(select.action_count().unwrap(), size);
            vec![
                ("recipient".into(), target),
                ("departed-equipment".into(), select),
            ]
        }
        "cloud-equip-discount" => {
            hob::choose_named(&mut env, "Colossus Hammer");
            env = advance_to(env, ActionSpaceKind::ChooseTarget);
            assert_eq!(env.action_count().unwrap(), size + 1);
            vec![("equip-target".into(), env)]
        }
        "magitek-crew-choices" => {
            hob::choose_named(&mut env, "Magitek Armor");
            env = advance_to(env, ActionSpaceKind::LookAndSelect);
            assert_eq!(env.action_count().unwrap(), size);
            let first = env.fork().unwrap();
            pick(&mut env, |a| matches!(a, Action::SelectCard { .. }));
            assert_eq!(env.action_count().unwrap(), size);
            vec![("first-crew".into(), first), ("excess-crew".into(), env)]
        }
        "darkness-crystal-exile" => {
            env = settle(wipe(root));
            assert_eq!(
                env.fixture_game_mut()
                    .state
                    .zones
                    .zone_objects(ZoneType::Exile, PlayerId(1))
                    .len(),
                size
            );
            env.fixture_game_mut().state.players[0]
                .mana_pool
                .add(&Mana::parse("4BB"), None);
            env.scenario_refresh().unwrap();
            let linked = env.fork().unwrap();
            hob::choose_named(&mut env, "The Darkness Crystal");
            assert_eq!(
                actions(&mut env)
                    .iter()
                    .filter(|a| matches!(
                        a,
                        Action::ChooseTarget {
                            target: Target::ExiledCard(_),
                            ..
                        }
                    ))
                    .count(),
                size
            );
            vec![
                ("linked-exile".into(), linked),
                ("exile-target".into(), env),
            ]
        }
        "machinist-arsenal-artifacts" => vec![("attack".into(), combat(root, false).unwrap())],
        _ => unreachable!(),
    };
    points.extend(following);
    points
}
