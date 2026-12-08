//! Final Fantasy casting permissions, additional costs and combat restrictions.
use super::{
    actions, advance_to, before_resolution, combat, follow, hob, settle, Action, ActionSpaceKind,
    Env, PlayerId, Recipe, Seat, State, Target, ZoneType,
};
use managym::{
    flow::cast_permission::PlayGrant,
    state::{
        mana::Mana,
        permanent::CounterKind,
        permission::{PlayCost, PlayDuration, PlayFace, PlayKeyword, PlayTerms},
    },
};

const KINNAN: &str = "Kinnan, Bonder Prodigy";
const THRASIOS: &str = "Thrasios, Triton Hero";

pub(super) const STATES: &[State] = &[
    State::new(
        "fca-mana",
        "Nyxbloom, Kinnan and Chromatic Lantern beside N mixed sources including tap-sac Treasures and restricted Powerstones",
    ),
    State::new(
        "fca-mana-control",
        "The same Kinnan/Lantern board with Gray Ogre in Nyxbloom's slot",
    ),
    State::sized(
        "fca-mana-copies",
        "One to four Nyxbloom Ancients beside Kinnan, Lantern and four mixed sources",
        &[1, 2, 4],
    ),
    State::new(
        "fca-library",
        "Kinnan's top five and Thrasios's scry with N more cards below the window",
    ),
    State::new(
        "fin_tiered_hand",
        "N tiered spells in hand and N distinct creature targets; choose one of three tiers",
    ),
    State::new(
        "fin_kicker_land_sacrifice",
        "Chocobo Kick and Vayne's Treachery with N lands and N mana creatures; choose targets and a kicker payment. Four priority actions allocate 0.37 / 0.90 / 2.61 MB at N=4/8/16",
    ),
    State::new(
        "fin_chocobo_etb_doubler",
        "Splendid Reclamation returns N Clive's Hideaways beside ceil(N/4) Traveling Chocobos; order N * (1 + ceil(N/4)) hideaway triggers. At N=4/8/16 search runs 32/96/320 simulations",
    ),
    State::new(
        "fin_noctis_graveyard_artifacts",
        "Noctis prices N graveyard artifacts, including Valkyrie Aerial Unit with affinity; three-life casting and Relentless activation",
    ),
    State::new(
        "fin_relentless_min_blockers",
        "Joraga Invocation requires ceil(N/4) Relentless robots and ceil(N/4) menace attackers to be blocked by N creatures. At N=4/8/16 the first blocker offers 2/4/8 choices",
    ),
    State::new(
        "fin_exile_play_grants",
        "N exiled spells and Adventure lands, with Lightning, Triple Triad and Haste Magic durations; use Clive's cast window and give Lightning away with Harmless Offering",
    ),
    State::new(
        "fin_town_affinity_pricing",
        "N Adventure Towns price Travel the Overworld and Qiqirn Merchant; Fate of the Sun-Cryst checks N tapped creatures",
    ),
];

const TOWNS: [&str; 5] = [
    "Ishgard, the Holy See",
    "Jidoor, Aristocratic Capital",
    "Lindblum, Industrial Regency",
    "Midgar, City of Mako",
    "Zanarkand, Ancient Metropolis",
];

pub(super) fn seats(name: &str, n: usize, seats: &mut [Seat; 2]) {
    let [seat, other] = seats;
    match name {
        "fca-mana" | "fca-mana-control" | "fca-mana-copies" => {
            let (copies, sources) = if name == "fca-mana-copies" {
                assert!(n <= 4, "measure up to four replacement copies");
                (n, 4)
            } else {
                (1, n)
            };
            seat.add(
                if name == "fca-mana-control" {
                    "Gray Ogre"
                } else {
                    "Nyxbloom Ancient"
                },
                copies,
            );
            seat.add(KINNAN, 1);
            seat.add("Chromatic Lantern", 1);
            seat.add("Bolg's Company", 1);
            seat.add("Raging Goblin", 1);
            seat.cycle(
                &["Forest", "Sol Ring", "token.treasure", "token.powerstone"],
                sources,
            );
            seat.hand.push("Smuggler's Copter".into());
        }
        "fca-library" => {
            seat.add(KINNAN, 1);
            seat.add(THRASIOS, 1);
            seat.library_top = vec!["Plains".into(); n];
            seat.library_top.extend(
                ["Forest", "Island", "Llanowar Elves", "Gray Ogre", "Opt"].map(String::from),
            );
        }
        "fin_tiered_hand" => {
            seat.hand = [
                "Ice Magic",
                "Restoration Magic",
                "Thunder Magic",
                "Tifa's Limit Break",
                "Vincent's Limit Break",
                "Fire Magic",
            ]
            .iter()
            .cycle()
            .take(n)
            .map(|&s| s.into())
            .collect();
            seat.battlefield = hob::vanilla_creatures(n);
        }
        "fin_kicker_land_sacrifice" => {
            seat.hand = ["Chocobo Kick", "Vayne's Treachery"]
                .map(String::from)
                .to_vec();
            seat.cycle(&["Forest", "Swamp", "Island", "Plains"], n);
            seat.cycle(&["Llanowar Elves", "Paradise Druid"], n);
            other.battlefield = hob::vanilla_creatures(n);
        }
        "fin_chocobo_etb_doubler" => {
            seat.add("Traveling Chocobo", n.div_ceil(4));
            seat.graveyard = vec!["Clive's Hideaway".into(); n];
            seat.graveyard.extend(vec!["Gray Ogre".into(); n]);
            seat.graveyard.push("The Final Days".into());
            seat.hand.push("Splendid Reclamation".into());
        }
        "fin_noctis_graveyard_artifacts" => {
            seat.add("Noctis, Prince of Lucis", 1);
            seat.add("Colossus Hammer", 4);
            seat.graveyard = ["Valkyrie Aerial Unit", "Relentless X-ATM092"]
                .into_iter()
                .take(n)
                .map(String::from)
                .collect();
            seat.graveyard
                .extend(hob::distinct_cards(n.saturating_sub(2), |card| {
                    card.types.is_artifact()
                        && card.mana_cost.as_ref().is_some_and(|m| {
                            m.x == 0
                                && m.mana_value > 0
                                && m.mana_value <= 5
                                && m.cost[managym::state::mana::Color::Generic as usize]
                                    == m.mana_value
                        })
                }));
        }
        "fin_relentless_min_blockers" => {
            seat.add("Relentless X-ATM092", n.div_ceil(4));
            seat.add("Crypt Feaster", n.div_ceil(4));
            seat.hand.push("Joraga Invocation".into());
            other.add("Gray Ogre", n);
        }
        "fin_exile_play_grants" => {
            seat.add("Lightning, Security Sergeant", 1);
            seat.hand = ["Ice Magic", TOWNS[0], "Haste Magic", TOWNS[1]]
                .iter()
                .cycle()
                .take(n)
                .map(|&s| s.into())
                .collect();
            seat.cycle(&["Quistis Trepe", "Seifer Almasy", "Reno and Rude"], 3);
            seat.library_top = hob::vanilla_creatures(4);
            seat.hand.push("Harmless Offering".into());
            seat.hand.push("Clive's Hideaway".into());
        }
        "fin_town_affinity_pricing" => {
            seat.cycle(&TOWNS, n);
            seat.add("Qiqirn Merchant", 1);
            seat.hand = ["Fate of the Sun-Cryst", "Travel the Overworld"]
                .map(String::from)
                .to_vec();
            other.add("Gray Ogre", n);
        }
        _ => unreachable!(),
    }
    // Both seats keep a response so the final priority pass remains observable.
    for player in [seat, other] {
        player.hand.push("Lightning Bolt".into());
        player.add("Mountain", 1);
    }
}

pub(super) fn prepare(recipe: &Recipe, env: &mut Env) {
    let game = env.fixture_game_mut();
    let player = PlayerId(0);
    let pool = match recipe.state.as_str() {
        "fca-mana" | "fca-mana-control" | "fca-mana-copies" => return,
        "fca-library" => "5GU",
        "fin_tiered_hand" => "8WWUUBBRRGG",
        "fin_kicker_land_sacrifice" => return,
        "fin_chocobo_etb_doubler" => "4GBB",
        "fin_noctis_graveyard_artifacts" => "8UU",
        "fin_relentless_min_blockers" => "4GG",
        "fin_town_affinity_pricing" => {
            for seat in [player, PlayerId(1)] {
                for (i, object) in game
                    .state
                    .zones
                    .battlefield_objects(seat)
                    .to_vec()
                    .into_iter()
                    .enumerate()
                {
                    let ogre = game.state[object].name == "Gray Ogre";
                    if ogre || TOWNS.contains(&game.state[object].name.as_str()) {
                        let id = game.state.permanent_of(object).unwrap();
                        let permanent = game.state.permanents[id].as_mut().unwrap();
                        permanent.tapped = true;
                        if ogre {
                            // Distinct creatures keep every discounted target in the offer.
                            permanent.change_counters(CounterKind::PlusOnePlusOne, i as i32);
                        }
                    }
                }
            }
            // Four mana including the Mountain: Fate needs a tapped target's discount.
            "WUU"
        }
        "fin_exile_play_grants" => {
            let source = game
                .state
                .zones
                .battlefield_objects(player)
                .iter()
                .copied()
                .find(|&id| game.state[id].name == "Lightning, Security Sergeant")
                .unwrap();
            let hand = game
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .to_vec();
            for (i, id) in hand.into_iter().enumerate() {
                let name = game.state[id].name.as_str();
                let (until, keyword, link, cost) = match name {
                    "Ice Magic" => (
                        PlayDuration::WhileControllingSource,
                        None,
                        Some(source),
                        PlayCost::default(),
                    ),
                    "Haste Magic" if i % 8 < 4 => (
                        PlayDuration::ThisTurn,
                        None,
                        None,
                        PlayCost::WithoutPayingManaCost,
                    ),
                    "Haste Magic" => (
                        PlayDuration::UntilYourNextEndStep,
                        None,
                        None,
                        PlayCost::default(),
                    ),
                    _ if game.state[id].types.is_land() && name != "Clive's Hideaway" => (
                        PlayDuration::WhileInZone,
                        Some(PlayKeyword::Adventure),
                        None,
                        PlayCost::default(),
                    ),
                    _ => continue,
                };
                let object = game.move_object(id, ZoneType::Exile);
                let terms = PlayTerms {
                    play_lands: true,
                    cost,
                    face: if keyword.is_some() {
                        PlayFace::FrontOnly
                    } else {
                        PlayFace::Any
                    },
                    ..Default::default()
                };
                let grant = PlayGrant {
                    keyword,
                    source: link,
                    ..PlayGrant::new(object, player, until, terms)
                };
                game.state.cast_permissions.grant(grant);
            }
            "4UURR"
        }
        _ => unreachable!(),
    };
    game.state.players[0]
        .mana_pool
        .add(&Mana::parse(pool), None);
}

fn cast(root: &Env, name: &str) -> Env {
    let mut env = root.fork().unwrap();
    let offered = actions(&mut env);
    let game = env.fixture_game_mut();
    let index = offered
        .iter()
        .position(|a| matches!(a, Action::CastSpell{object,..} if game.state[*object].name == name))
        .unwrap_or_else(|| panic!("expected to cast {name}: {offered:?}"));
    env.step(index as i64).unwrap();
    env
}

pub(super) fn checkpoints(root: &Env, recipe: &Recipe) -> Vec<(String, Env)> {
    let n = recipe.size;
    let mut points = vec![("priority".into(), root.fork().unwrap())];
    let following: Vec<(String, Env)> = match recipe.state.as_str() {
        "fca-mana" | "fca-mana-control" | "fca-mana-copies" => {
            let mut points = Vec::new();
            let copies = match recipe.state.as_str() {
                "fca-mana-copies" => n,
                "fca-mana-control" => 0,
                _ => 1,
            };
            let factor = 3u16.pow(copies as u32);
            for (source, label) in [
                ("Chromatic Lantern", "lantern-color"),
                ("Treasure Token", "treasure-color"),
            ] {
                let mut colors = root.fork().unwrap();
                let before = hob::battlefield_named(&mut colors, 0, source);
                if before == 0 {
                    continue;
                }
                hob::choose_named(&mut colors, source);
                assert_eq!(colors.action_count().unwrap(), 5);
                let mut floated = follow(&colors, &[("choice", 0)]);
                assert_eq!(
                    floated.fixture_game_mut().state.players[0]
                        .mana_pool
                        .total(),
                    factor + 1
                );
                if source == "Treasure Token" {
                    assert_eq!(hob::battlefield_named(&mut floated, 0, source), before - 1);
                }
                points.push((label.into(), colors));
            }
            let mut mixed = root.fork().unwrap();
            hob::choose_named(&mut mixed, "Bolg's Company");
            // Pay the single Goblin sacrifice and produce {B}{R}. Kinnan offers
            // one extra mana of either type after every replacement applies.
            for _ in 0..2 {
                if mixed.action_count().unwrap() == 1 {
                    mixed.step(0).unwrap();
                }
            }
            assert_eq!(mixed.action_space_kind(), Some(ActionSpaceKind::Modal));
            assert_eq!(mixed.action_count().unwrap(), 2);
            assert_eq!(
                mixed.fixture_game_mut().state.players[0].mana_pool.total(),
                2 * factor
            );
            let pay = cast(root, "Smuggler's Copter");
            assert_eq!(pay.action_space_kind(), Some(ActionSpaceKind::PayOrNot));
            points.push(("copter-payment".into(), pay));
            points.push(("kinnan-produced-type".into(), mixed));
            points
        }
        "fca-library" => {
            let mut points = Vec::new();
            for (source, label) in [(KINNAN, "look-five"), (THRASIOS, "scry-one")] {
                let mut env = root.fork().unwrap();
                hob::choose_named(&mut env, source);
                let resolution = before_resolution(env, false);
                let mut choice = follow(&resolution, &[("resolve", 0)]);
                let offered = actions(&mut choice);
                if source == KINNAN {
                    assert_eq!(
                        offered
                            .iter()
                            .filter(|a| matches!(a, Action::SelectCard { .. }))
                            .count(),
                        2
                    );
                } else {
                    assert_eq!(
                        offered
                            .iter()
                            .filter(|a| matches!(a, Action::ScryCard { .. }))
                            .count(),
                        2
                    );
                }
                points.push((format!("resolve-{label}"), resolution));
                points.push((label.into(), choice));
            }
            points
        }
        "fin_tiered_hand" => {
            let tiers = cast(root, "Ice Magic");
            assert_eq!(tiers.action_space_kind(), Some(ActionSpaceKind::Modal));
            assert_eq!(tiers.action_count().unwrap(), 3);
            let targets = follow(&tiers, &[("choice", 0)]);
            assert_eq!(targets.action_count().unwrap(), n);
            vec![("tier".into(), tiers), ("ice-target".into(), targets)]
        }
        "fin_kicker_land_sacrifice" => {
            let mut points = Vec::new();
            for (spell, label) in [
                ("Chocobo Kick", "return-land"),
                ("Vayne's Treachery", "sacrifice"),
            ] {
                let mut env = cast(root, spell);
                assert_eq!(env.action_space_kind(), Some(ActionSpaceKind::PayOrNot));
                let pay = actions(&mut env)
                    .iter()
                    .position(|a| matches!(a, Action::PayCost { .. }))
                    .unwrap();
                env.step(pay as i64).unwrap();
                while env.action_space_kind() == Some(ActionSpaceKind::ChooseTarget) {
                    env = follow(&env, &[("choice", 0)]);
                }
                assert!(actions(&mut env)
                    .iter()
                    .any(|a| matches!(a, Action::SelectCard { .. })));
                points.push((label.into(), env));
            }
            points
        }
        "fin_chocobo_etb_doubler" => {
            let final_days = before_resolution(cast(root, "The Final Days"), false);
            let mut after = follow(&final_days, &[("resolve", 0)]);
            let game = after.fixture_game_mut();
            assert_eq!(
                game.state
                    .permanents
                    .iter()
                    .flatten()
                    .filter(|p| game.state[p.object].subtypes.iter().any(|s| s == "Horror"))
                    .count(),
                n
            );
            let resolution = before_resolution(cast(root, "Splendid Reclamation"), false);
            let order = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                order.action_space_kind(),
                Some(ActionSpaceKind::OrderTriggers)
            );
            assert_eq!(order.action_count().unwrap(), n * (1 + n.div_ceil(4)));
            vec![
                ("resolution".into(), resolution),
                ("hideaway-order".into(), order),
                ("horror-resolution".into(), final_days),
            ]
        }
        "fin_noctis_graveyard_artifacts" => {
            let mut env = settle(cast(root, "Valkyrie Aerial Unit"));
            assert_eq!(env.fixture_game_mut().state.players[0].life, 17);
            vec![("after-graveyard-cast".into(), env)]
        }
        "fin_relentless_min_blockers" => {
            let env = settle(cast(root, "Joraga Invocation"));
            let block = combat(&env, true).expect("mixed minimum blocker requirements");
            vec![("declare-blockers".into(), block)]
        }
        "fin_exile_play_grants" => {
            let mut env = root.fork().unwrap();
            let options = actions(&mut env);
            let game = env.fixture_game_mut();
            assert_eq!(game.state.cast_permissions.grants.len(), n);
            let play = options.iter().position(|a| matches!(a, Action::PlayLand {object,..} if game.state[*object].name == "Clive's Hideaway")).unwrap();
            env.step(play as i64).unwrap();
            let select = advance_to(env, ActionSpaceKind::LookAndSelect);
            let hidden = settle(follow(&select, &[("choice", 0)]));
            let activate = super::fin::activate(&hidden, "Clive's Hideaway", 0);
            let window = follow(&before_resolution(activate, false), &[("resolve", 0)]);
            assert_eq!(window.action_count().unwrap(), 2);

            let mut env = cast(root, "Harmless Offering");
            if actions(&mut env).iter().any(|a| {
                matches!(
                    a,
                    Action::ChooseTarget {
                        target: Target::Player(_),
                        ..
                    }
                )
            }) {
                env = follow(&env, &[("choice", 0)]);
            }
            let options = actions(&mut env);
            let game = env.fixture_game_mut();
            let target = options
                .iter()
                .position(|a| {
                    let Action::ChooseTarget {
                        target: Target::Permanent(id),
                        ..
                    } = a
                    else {
                        return false;
                    };
                    game.state[game.permanent_object(*id).unwrap()].name
                        == "Lightning, Security Sergeant"
                })
                .expect("give Lightning to the opponent");
            env.step(target as i64).unwrap();
            let resolution = before_resolution(env, false);
            let mut after = follow(&resolution, &[("resolve", 0)]);
            assert_eq!(
                after.fixture_game_mut().state.cast_permissions.grants.len(),
                n - n.div_ceil(4)
            );
            let before_expiry = super::until(after.fork().unwrap(), "end-step response", |env| {
                let game = env.fixture_game_mut();
                game.state.turn.current_step_kind() == super::StepKind::End
                    && game.state.priority.consecutive_passes == 1
                    && game.state.stack_objects.is_empty()
            });
            let mut next_turn = follow(&before_expiry, &[("resolve", 0)]);
            assert_eq!(
                next_turn
                    .fixture_game_mut()
                    .state
                    .cast_permissions
                    .grants
                    .len(),
                n / 2
            );
            vec![
                ("hideaway-cast-window".into(), window),
                ("resolution".into(), resolution),
                ("after-control-change".into(), after),
                ("before-expiry".into(), before_expiry),
            ]
        }
        "fin_town_affinity_pricing" => {
            let env = advance_to(
                cast(root, "Fate of the Sun-Cryst"),
                ActionSpaceKind::ChooseTarget,
            );
            assert_eq!(env.action_count().unwrap(), n);
            vec![("fate-target".into(), env)]
        }
        _ => unreachable!(),
    };
    points.extend(following);
    points
}
