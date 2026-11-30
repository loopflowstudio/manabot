use super::*;
use crate::{agent::continuation::ContinuationFrame, cards::content_pack::default_content_pack};
use crate::{
    agent::{env::Env, observation::KeywordData},
    state::player::PlayerConfig,
};
use serde_json::json;
use std::collections::BTreeMap;

fn initial_observation() -> Observation {
    let players =
        ["a", "b"].map(|name| PlayerConfig::new(name, BTreeMap::from([("Forest".into(), 20)])));
    Env::new(42, true, false).reset(players.to_vec()).unwrap().0
}
fn board(kind: Space) -> Observation {
    let mut obs = initial_observation();
    obs.agent.id = 10;
    obs.opponent.id = 20;
    obs.turn.active_player_id = 10;
    obs.turn.turn_number = 3;
    obs.turn.step = StepKind::Main;
    obs.agent_cards.clear();
    obs.opponent_cards.clear();
    obs.recent_events.clear();
    obs.continuation.clear();
    obs.action_space.action_space_type = kind;
    obs.action_space.actions.clear();
    obs
}
fn offer(kind: Action, focus: &[i32], declared: Option<bool>) -> ActionOption {
    ActionOption {
        action_type: kind,
        focus: focus.to_vec(),
        declared,
        description: None,
        mode_index: None,
        name_definition: None,
        name_index: None,
        name_group: None,
        ability_index: None,
        continuation_index: None,
        pays_directly: false,
        is_mana_ability: false,
        announces_x: false,
        division_amount: None,
        spell_profile: 0,
        route_mana_value: None,
        quota_type: None,
        play_route: None,
    }
}
fn definition(name: &str) -> i32 {
    default_content_pack().definition_id(name).unwrap().0 as i32
}
fn card(id: i32, name: &str, mv: u8) -> CardData {
    let mut c = initial_observation().agent_cards.remove(0);
    c.id = id;
    c.registry_key = definition(name);
    c.owner_id = 10;
    c.name = name.into();
    c.mana_cost.mana_value = mv;
    c.card_types.is_land = false;
    c.zone = ZoneType::Hand;
    c
}
fn creature(id: i32, owner: i32, power: i32, toughness: i32) -> PermanentData {
    serde_json::from_value(
        json!({"id":id,"registry_key":-1,"controller_id":owner,"tapped":false,
        "damage":0,"is_summoning_sick":false,"plus1_counters":0,"cant_be_blocked_this_turn":false,
        "power":power,"toughness":toughness,"is_animated":true,"has_exile_link":false,
        "exile_if_dies_this_turn":false,"temp_subtypes":[],"keywords":KeywordData::default()}),
    )
    .unwrap()
}
fn choose(obs: &Observation) -> usize {
    Heuristic::default().select_action(obs, None).unwrap()
}
fn attack(obs: &mut Observation, id: i32) {
    obs.action_space.actions = vec![
        offer(Action::DeclareAttacker, &[id], Some(true)),
        offer(Action::DeclareAttacker, &[id], Some(false)),
    ];
}

#[test]
fn heuristic_per_seat_memory_is_independent_and_forked() {
    use crate::agent::player_policy::PlayerPolicy;
    let players = ["a", "b"]
        .map(|name| PlayerConfig::new(name, BTreeMap::from([("Forest".into(), 20)])))
        .to_vec();
    let mut env = Env::new(42, true, false);
    env.reset(players.clone()).unwrap();
    let mut obs = board(Space::PayOrNot);
    obs.action_space.actions = vec![
        offer(Action::PayCost, &[], None),
        offer(Action::DeclineChoice, &[], None),
    ];
    PlayerPolicy::Heuristic { max_actions: None }
        .select_action(&mut env, &obs)
        .unwrap();
    assert!(env.heuristics[0].is_some());
    assert!(env.heuristics[1].is_none());
    obs.agent.player_index = 1;
    PlayerPolicy::Heuristic { max_actions: None }
        .select_action(&mut env, &obs)
        .unwrap();
    assert!(env.heuristics[1].is_some());
    let fork = env.fork().unwrap();
    env.reset(players).unwrap();
    assert!(env.heuristics.iter().all(Option::is_none));
    assert!(fork.heuristics.iter().all(Option::is_some));
}

#[test]
fn heuristic_per_seat_scalar_vector_parity_and_terminal_rewards() {
    use crate::agent::{player_policy::PlayerPolicy, vector_env::VectorEnv};
    let players = ["a", "b"]
        .map(|name| {
            PlayerConfig::new(
                name,
                BTreeMap::from([("Forest".into(), 8), ("Llanowar Elves".into(), 4)]),
            )
        })
        .to_vec();
    for policies in [
        [
            PlayerPolicy::Agent,
            PlayerPolicy::Heuristic { max_actions: None },
        ],
        [
            PlayerPolicy::Heuristic { max_actions: None },
            PlayerPolicy::Agent,
        ],
        [
            PlayerPolicy::Random,
            PlayerPolicy::Heuristic { max_actions: None },
        ],
        [
            PlayerPolicy::Heuristic { max_actions: None },
            PlayerPolicy::Heuristic { max_actions: None },
        ],
    ] {
        let mut scalar = Env::new(213, true, false).with_player_policies(policies);
        let mut vector = VectorEnv::new(1, 213, true, policies);
        let (mut obs, _) = scalar.reset(players.clone()).unwrap();
        let batch = vector.reset_all(players.clone()).unwrap();
        assert_eq!(obs.to_json(), batch[0].0.to_json());
        let mut finished = false;
        for _ in 0..1024 {
            let chooser = obs.agent.player_index as usize;
            let action = if policies[chooser] == PlayerPolicy::Agent {
                0
            } else {
                -1
            };
            let (next, reward, done, truncated, info) = scalar.step(action).unwrap();
            let batch = vector.step(&[action]).unwrap();
            assert_eq!(reward, batch[0].reward);
            assert_eq!(done, batch[0].terminated);
            assert_eq!(truncated, batch[0].truncated);
            if done {
                if let Some(crate::infra::profiler::InfoValue::Int(winner)) =
                    info.get("winner_index")
                {
                    assert_eq!(
                        reward,
                        if *winner as usize == chooser {
                            1.0
                        } else {
                            -1.0
                        }
                    );
                }
                finished = true;
                break;
            }
            assert_eq!(next.to_json(), batch[0].obs.to_json());
            obs = next;
        }
        assert!(finished, "bounded fixture must finish: {policies:?}");
    }
}

#[test]
fn heuristic_builtin_steps_retain_live_event_parity() {
    use crate::agent::player_policy::PlayerPolicy;
    let setup = crate::cards::setups::authored_setup("elemental-world-v2").unwrap();
    let players = ["elemental_ur", "elemental_gw"]
        .map(|key| setup.player_config(key, key).unwrap())
        .to_vec();
    let mut builtins = Env::new(213, true, false)
        .with_player_policies([PlayerPolicy::Heuristic { max_actions: None }; 2]);
    let mut manual = Env::new(213, true, false);
    builtins.reset(players.clone()).unwrap();
    let (mut obs, _) = manual.reset(players).unwrap();
    let mut selectors = [Heuristic::default(), Heuristic::default()];
    for _ in 0..256 {
        let chooser = obs.agent.player_index as usize;
        let index = selectors[chooser].select_action(&obs, None).unwrap();
        let expected = manual.step(index as i64).unwrap();
        let actual = builtins.step(-1).unwrap();
        assert_eq!(actual.0.to_json(), expected.0.to_json());
        assert_eq!(
            (actual.1, actual.2, actual.3),
            (expected.1, expected.2, expected.3)
        );
        obs = expected.0;
        if expected.2 || expected.3 {
            break;
        }
    }
}

#[test]
fn heuristic_opening_mulligans_starts_and_bottoms_by_hand_quality() {
    let mut obs = board(Space::Modal);
    let spells = [
        card(1, "Gray Ogre", 3),
        card(2, "Lightning Bolt", 1),
        card(3, "Llanowar Elves", 2),
    ];
    obs.agent_cards.extend(spells.clone());
    let mut keep = offer(Action::ChooseMode, &[], None);
    keep.mode_index = Some(0);
    let mut mulligan = keep.clone();
    mulligan.mode_index = Some(1);
    obs.action_space.actions = vec![keep, mulligan];
    obs.continuation = vec![ContinuationFrame {
        kind: 15,
        decision: 1,
        mode: Some(0),
        ..Default::default()
    }];
    assert_eq!(choose(&obs), 1);
    for i in 4..8 {
        let mut forest = card(i, "Forest", 0);
        forest.card_types.is_land = true;
        obs.agent_cards.push(forest);
    }
    assert_eq!(choose(&obs), 0);
    obs.continuation[0].decision = 4;
    obs.continuation[0].active_clause = Some(1);
    obs.action_space.action_space_type = Space::LookAndSelect;
    obs.action_space.actions = [2, 1, 4]
        .map(|id| offer(Action::SelectCard, &[id], None))
        .to_vec();
    assert_eq!(choose(&obs), 2);
    obs.agent_cards.retain(|c| c.id < 6);
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_double_blocks_menace_before_declining_identical_copies() {
    let mut obs = board(Space::DeclareBlocker);
    obs.turn.step = StepKind::DeclareBlockers;
    obs.turn.active_player_id = 20;
    let mut enemy = creature(40, 20, 4, 2);
    enemy.attacking = true;
    enemy.keywords.menace = true;
    obs.opponent_permanents.push(enemy);
    // The search may use any two. Prompt the copy that it did not plan first.
    obs.agent_permanents = [1, 2, 3].map(|id| creature(id, 10, 1, 1)).to_vec();
    obs.agent.life = 4;
    let mut selector = Heuristic::default();
    for (id, expected) in [(3, 0), (1, 0), (2, 1)] {
        obs.action_space.actions = vec![
            offer(Action::DeclareBlocker, &[id, 40], Some(true)),
            offer(Action::DeclareBlocker, &[id], Some(false)),
        ];
        assert_eq!(selector.select_action(&obs, None).unwrap(), expected);
        obs.agent_permanents
            .iter_mut()
            .find(|p| p.id == id)
            .unwrap()
            .blocking = (expected == 0).then_some(40);
    }
}

#[test]
fn heuristic_attacks_for_lethal_and_respects_a_lethal_return_swing() {
    let mut obs = board(Space::DeclareAttacker);
    obs.turn.step = StepKind::DeclareAttackers;
    obs.agent_permanents = vec![creature(1, 10, 4, 4), creature(2, 10, 4, 4)];
    obs.opponent_permanents = vec![creature(3, 20, 2, 2)];
    obs.opponent.life = 4;
    attack(&mut obs, 1);
    let mut selector = Heuristic::default();
    assert_eq!(selector.select_action(&obs, None).unwrap(), 0);
    obs.agent_permanents[0].attacking = true;
    attack(&mut obs, 2);
    assert_eq!(selector.select_action(&obs, None).unwrap(), 0);

    obs.agent_permanents.truncate(1);
    obs.agent_permanents[0].attacking = false;
    obs.opponent_permanents[0].tapped = true;
    obs.opponent.life = 20;
    obs.agent.life = 2;
    attack(&mut obs, 1);
    assert_eq!(choose(&obs), 1);
    obs.agent_permanents[0].keywords.vigilance = true;
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_takes_a_profitable_first_strike_deathtouch_block() {
    let mut obs = board(Space::DeclareBlocker);
    obs.turn.step = StepKind::DeclareBlockers;
    obs.turn.active_player_id = 20;
    let mut attacker = creature(2, 20, 4, 4);
    attacker.attacking = true;
    obs.opponent_permanents.push(attacker);
    let mut blocker = creature(1, 10, 1, 1);
    blocker.keywords.first_strike = true;
    blocker.keywords.deathtouch = true;
    obs.agent_permanents.push(blocker);
    obs.action_space.actions = vec![
        offer(Action::DeclareBlocker, &[1, 2], Some(true)),
        offer(Action::DeclareBlocker, &[1], Some(false)),
    ];
    assert_eq!(choose(&obs), 0);
    obs.agent_permanents[0].keywords.deathtouch = false;
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_typed_profiles_preserve_kicker_and_lesson_damage() {
    let fire = profile(definition("Firebending Lesson"), 0).unwrap();
    assert_eq!(fire.spell(false).damage.amount(0, 0, 0, 0), 2);
    assert_eq!(fire.spell(true).damage.amount(0, 0, 0, 0), 5);
    let combustion = &profile(definition("Combustion Technique"), 0)
        .unwrap()
        .spell;
    assert_eq!(combustion.damage.amount(2, 0, 0, 0), 4);
    assert!(
        profile(definition("Counterspell"), 0)
            .unwrap()
            .spell
            .counter
    );
}

fn priority_offers(obs: &mut Observation, spells: &[i32]) {
    obs.action_space.actions = std::iter::once(offer(Action::PriorityPassPriority, &[], None))
        .chain(
            spells
                .iter()
                .map(|&id| offer(Action::PriorityCastSpell, &[id], None)),
        )
        .collect();
}

#[test]
fn heuristic_priority_packs_two_casts_before_the_more_expensive_draw() {
    let mut obs = board(Space::Priority);
    obs.turn.step = StepKind::PostcombatMain;
    obs.agent.mana = [2, 2, 0, 0, 0, 0];
    obs.agent_cards = vec![
        card(1, "Waterbending Lesson", 4),
        card(2, "First-Time Flyer", 2),
        card(3, "First-Time Flyer", 2),
    ];
    priority_offers(&mut obs, &[1, 2, 3]);
    assert_eq!(choose(&obs), 2);
}

#[test]
fn heuristic_priority_holds_removal_for_a_threat_or_a_lane() {
    let mut obs = board(Space::Priority);
    obs.agent.mana = [0, 0, 4, 0, 0, 0];
    obs.agent_cards = vec![card(1, "Sold Out", 4)];
    priority_offers(&mut obs, &[1]);
    obs.opponent_permanents = vec![creature(2, 20, 0, 1)];
    assert_eq!(choose(&obs), 0);
    obs.opponent_permanents[0] = creature(2, 20, 4, 5);
    obs.agent_permanents.push(creature(3, 10, 3, 3));
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_priority_uses_a_trick_when_it_changes_combat() {
    let mut obs = board(Space::Priority);
    obs.turn.step = StepKind::DeclareBlockers;
    obs.agent_cards = vec![card(1, "Giant Growth", 1)];
    obs.agent.mana[4] = 1;
    priority_offers(&mut obs, &[1]);
    obs.agent_permanents = vec![creature(2, 10, 2, 2)];
    obs.agent_permanents[0].attacking = true;
    obs.agent_permanents[0].blocked = true;
    obs.opponent_permanents = vec![creature(3, 20, 6, 6)];
    obs.opponent_permanents[0].blocking = Some(2);
    assert_eq!(choose(&obs), 0);
    obs.opponent_permanents[0].toughness = 4;
    obs.opponent_permanents[0].power = 4;
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_priority_equips_once_for_an_attack() {
    let mut obs = board(Space::Priority);
    obs.agent.mana[0] = 2;
    let mut staff = creature(1, 10, 0, 0);
    staff.registry_key = definition("Glider Staff");
    staff.is_animated = false;
    staff.characteristics.card_types.is_artifact = true;
    obs.agent_permanents = vec![staff, creature(2, 10, 2, 2)];
    let mut equip = offer(Action::PriorityActivateAbility, &[1], None);
    equip.ability_index = Some(0);
    obs.action_space.actions = vec![offer(Action::PriorityPassPriority, &[], None), equip];
    assert_eq!(choose(&obs), 1);
    obs.agent_permanents[0].attached_to = Some(2);
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_modal_uses_the_mode_that_can_kill_the_current_attacker() {
    let mut obs = board(Space::Modal);
    obs.agent_cards = vec![card(1, "Airbender's Reversal", 2)];
    obs.opponent_permanents = vec![creature(3, 20, 4, 4)];
    obs.opponent_permanents[0].attacking = true;
    obs.continuation = vec![ContinuationFrame {
        kind: 4,
        source: crate::agent::continuation::VisibleReference {
            object: Some(1),
            definition: Some(definition("Airbender's Reversal") as u32),
            ..Default::default()
        },
        ..Default::default()
    }];
    obs.action_space.actions = [1, 0]
        .map(|i| {
            let mut action = offer(Action::ChooseMode, &[], None);
            action.mode_index = Some(i);
            action
        })
        .to_vec();
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_prefix_and_empty_errors() {
    let mut obs = board(Space::Modal);
    obs.action_space.actions = vec![
        offer(Action::DeclineChoice, &[], None),
        offer(Action::ChooseMode, &[], None),
    ];
    let mut h = Heuristic::default();
    assert_eq!(h.select_action(&obs, None).unwrap(), 1);
    assert_eq!(h.select_action(&obs, Some(1)).unwrap(), 0);
    assert!(h.select_action(&obs, Some(0)).is_err());
    obs.action_space.actions.clear();
    assert!(h.select_action(&obs, None).is_err());
}

#[test]
#[ignore = "requires the local trophy deals emitted by experiments.native_heuristic_v4"]
fn heuristic_v4_vs_v3() {
    use crate::state::player::{DecklistDisclosure, GameSetup};
    use std::time::Instant;

    let path = std::env::var_os("MTG529_TROPHY_GAMES").expect("set MTG529_TROPHY_GAMES");
    let games: Vec<(u64, [PlayerConfig; 2])> =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut outcomes = [0; 3];
    let started = Instant::now();
    for (i, (seed, players)) in games.into_iter().enumerate() {
        let challenger = i % 2;
        let mut env = Env::new(seed, true, false);
        let (mut obs, _) = env
            .reset(GameSetup {
                decklists: DecklistDisclosure::Closed.into(),
                ..Vec::from(players).into()
            })
            .unwrap();
        let mut old = v3::Heuristic::default();
        let mut new = Heuristic::default();
        for turn in 0..10_000 {
            let choice = if obs.agent.player_index as usize == challenger {
                new.select_action(&obs, Some(64))
            } else {
                old.select_action(&obs, Some(64))
            }
            .unwrap();
            let (next, _, done, truncated, _) = env.step(choice as i64).unwrap();
            assert!(!truncated);
            if done {
                match env.winner_index() {
                    Some(winner) => outcomes[usize::from(winner != challenger)] += 1,
                    None => outcomes[2] += 1,
                }
                break;
            }
            assert!(turn < 9_999, "trophy game {i} did not terminate");
            obs = next;
        }
        if (i + 1) % 32 == 0 {
            println!("{} games: {outcomes:?} in {:?}", i + 1, started.elapsed());
        }
    }
    println!(
        "v4 versus v3 (wins, losses, draws): {outcomes:?} in {:?}",
        started.elapsed()
    );
}
