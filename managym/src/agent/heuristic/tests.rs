use super::{knowledge::profile, *};
use crate::{
    agent::{
        action::ActionSpaceKind as Space,
        continuation::{kind, obligation, opening, ContinuationFrame},
        env::Env,
        observation::CharacteristicsData,
    },
    cards::content_pack::default_content_pack,
    flow::decision::Decision,
    state::{
        ability::{Effect, ObjectSelector},
        player::PlayerConfig,
        predicate::CardPredicate,
    },
};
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
        name_group_artifact_only: false,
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
pub(super) fn creature(id: i32, controller_id: i32, power: i32, toughness: i32) -> PermanentData {
    PermanentData {
        id,
        controller_id,
        registry_key: -1,
        is_animated: true,
        characteristics: CharacteristicsData {
            power,
            toughness,
            ..Default::default()
        },
        ..Default::default()
    }
}
fn choose(obs: &Observation) -> usize {
    Heuristic::default().select_action(obs, None).unwrap()
}

fn choose_with_timing(obs: &Observation, timing: RemovalTiming) -> usize {
    Heuristic::default()
        .select_with_timing(obs, None, timing)
        .unwrap()
}
fn attack(obs: &mut Observation, id: i32) {
    obs.action_space.actions = vec![
        offer(Action::DeclareAttacker, &[id], Some(true)),
        offer(Action::DeclareAttacker, &[id], Some(false)),
    ];
}

#[test]
fn heuristic_tla_removal_targets_the_opponent_even_with_a_better_friendly_creature() {
    for name in [
        "Lost Days",
        "Path to Redemption",
        "Watery Grasp",
        "Jet's Brainwashing",
        "Firebending Lesson",
        "Airbending Lesson",
    ] {
        let mut obs = spell_prompt(Space::ChooseTarget, name);
        obs.continuation[0].kicked = name == "Jet's Brainwashing";
        obs.agent_permanents.push(creature(101, 10, 6, 6));
        let mut victim = creature(102, 20, 3, 2);
        victim.tapped = true;
        obs.opponent_permanents.push(victim);
        obs.action_space.actions = vec![
            offer(Action::ChooseTarget, &[101], None),
            offer(Action::ChooseTarget, &[102], None),
        ];
        assert_eq!(choose(&obs), 1, "{name}");
    }
}

#[test]
fn heuristic_cracks_clues_when_its_mana_would_go_unused() {
    let mut obs = board(Space::Priority);
    obs.turn.active_player_id = 20;
    obs.turn.step = StepKind::End;
    obs.agent.mana[0] = 2;
    let clue = PermanentData {
        id: 101,
        owner_id: 10,
        controller_id: 10,
        registry_key: default_content_pack().token_id("token.clue").unwrap().0 as i32,
        is_token: true,
        ..Default::default()
    };
    obs.agent_permanents.push(clue);
    obs.agent_permanents[0]
        .characteristics
        .card_types
        .is_artifact = true;
    let mut crack = offer(Action::PriorityActivateAbility, &[101], None);
    crack.ability_index = Some(0);
    obs.action_space.actions = vec![offer(Action::PriorityPassPriority, &[], None), crack];
    assert_eq!(choose(&obs), 1);
    obs.turn.step = StepKind::Main;
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_scries_and_surveils_for_land_drops() {
    let mut obs = board(Space::Scry);
    let mut land = card(30, "Forest", 0);
    land.card_types.is_land = true;
    land.zone = ZoneType::Library;
    obs.agent_cards.push(land);
    obs.action_space.actions = vec![
        offer(Action::ScryKeep, &[30], None),
        offer(Action::ScryBottom, &[30], None),
    ];
    assert_eq!(choose(&obs), 0);
    for id in 31..37 {
        let mut land = card(id, "Forest", 0);
        land.card_types.is_land = true;
        obs.agent_cards.push(land);
    }
    assert_eq!(choose(&obs), 1);
    obs.action_space.action_space_type = Space::LookAndSelect;
    obs.action_space.actions = vec![
        offer(Action::DeclineChoice, &[], None),
        offer(Action::SelectCard, &[30], None),
    ];
    obs.continuation.push(ContinuationFrame {
        kind: kind::OBLIGATION,
        decision: obligation::SURVEIL,
        controller: obs.agent.player_index as usize,
        ..Default::default()
    });
    assert_eq!(choose(&obs), 1);
    obs.agent_cards.truncate(1);
    assert_eq!(choose(&obs), 0);
}

fn modes(through: usize, focus: &[i32], announces_x: bool) -> Vec<ActionOption> {
    (0..=through)
        .map(|amount| {
            let mut action = offer(Action::ChooseMode, focus, None);
            action.mode_index = Some(amount);
            action.announces_x = announces_x;
            action
        })
        .collect()
}

#[test]
fn heuristic_assigns_lethal_damage_to_both_blockers_and_tramples() {
    let mut obs = board(Space::Modal);
    obs.turn.step = StepKind::CombatDamage;
    let mut attacker = creature(101, 10, 5, 5);
    attacker.characteristics.keywords.trample = true;
    obs.agent_permanents = vec![attacker];
    for id in [102, 103] {
        let mut blocker = creature(id, 20, 2, 2);
        blocker.blocking = Some(101);
        obs.opponent_permanents.push(blocker);
    }
    obs.continuation.push(ContinuationFrame {
        kind: kind::OBLIGATION,
        decision: obligation::ASSIGN_COMBAT_DAMAGE,
        controller: obs.agent.player_index as usize,
        ..Default::default()
    });
    let mut heuristic = Heuristic::default();
    obs.action_space.actions = modes(5, &[101, 102], false);
    assert_eq!(heuristic.select_action(&obs, None).unwrap(), 2);
    obs.action_space.actions = modes(3, &[101, 103], false).split_off(2);
    assert_eq!(
        obs.action_space.actions[heuristic.select_action(&obs, None).unwrap()].mode_index,
        Some(2)
    );
}

#[test]
fn heuristic_announces_x_for_tokens_and_limits_a_sweeper_to_its_victims() {
    let mut obs = board(Space::Modal);
    obs.action_space.actions = modes(6, &[], true);
    let mut enemy = creature(101, 20, 3, 3);
    enemy.characteristics.mana_cost.mana_value = 3;
    let mut friend = creature(102, 10, 5, 5);
    friend.characteristics.mana_cost.mana_value = 5;
    obs.opponent_permanents.push(enemy);
    obs.agent_permanents.push(friend);
    for (name, expected) in [("Day of Black Sun", 3), ("United Front", 6)] {
        obs.continuation = vec![ContinuationFrame {
            kind: kind::ANNOUNCEMENT,
            controller: obs.agent.player_index as usize,
            source: crate::agent::continuation::VisibleReference {
                definition: Some(definition(name) as u32),
                ..Default::default()
            },
            ..Default::default()
        }];
        assert_eq!(choose(&obs), expected, "{name}");
    }
}

#[test]
fn heuristic_declares_identical_attackers_in_reverse_id_order() {
    let mut obs = board(Space::DeclareAttacker);
    obs.opponent.life = 4;
    obs.agent_permanents = vec![creature(101, 10, 2, 2), creature(102, 10, 2, 2)];
    let mut heuristic = Heuristic::default();
    attack(&mut obs, 102);
    assert_eq!(heuristic.select_action(&obs, None).unwrap(), 0);
    obs.agent_permanents[1].tapped = true;
    obs.agent_permanents[1].attacking = true;
    attack(&mut obs, 101);
    assert_eq!(heuristic.select_action(&obs, None).unwrap(), 0);
}

#[test]
fn heuristic_crackback_omits_stunned_and_beset_creatures() {
    let mut obs = board(Space::DeclareAttacker);
    obs.agent.life = 4;
    obs.opponent.life = 9;
    obs.agent_permanents = vec![creature(101, 10, 5, 6)];
    let mut enemy = creature(102, 20, 4, 4);
    enemy.tapped = true;
    obs.opponent_permanents = vec![enemy];
    attack(&mut obs, 101);
    assert_eq!(choose(&obs), 1);
    obs.opponent_permanents[0].counters.insert("stun".into(), 1);
    assert_eq!(choose(&obs), 0);
    obs.opponent_permanents[0].counters.clear();
    obs.agent_permanents.push(PermanentData {
        id: 103,
        registry_key: definition("Watery Grasp"),
        attached_to: Some(102),
        ..Default::default()
    });
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_kicks_only_when_the_extra_damage_changes_the_kill() {
    let mut obs = board(Space::PayOrNot);
    obs.agent_cards.push(card(30, "Firebending Lesson", 1));
    obs.action_space.focus = vec![30];
    obs.continuation.push(ContinuationFrame {
        kind: kind::ANNOUNCEMENT,
        controller: obs.agent.player_index as usize,
        source: crate::agent::continuation::VisibleReference {
            object: Some(30),
            ..Default::default()
        },
        ..Default::default()
    });
    obs.action_space.actions = vec![
        offer(Action::PayCost, &[30], None),
        offer(Action::DeclineChoice, &[30], None),
    ];
    obs.opponent_permanents.push(creature(101, 20, 3, 2));
    assert_eq!(choose(&obs), 1);
    obs.opponent_permanents[0].characteristics.toughness = 3;
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_airbends_the_opponent_with_less_value_on_reentry() {
    let mut obs = spell_prompt(Space::ChooseTarget, "Airbending Lesson");
    let mut etb = creature(101, 20, 3, 3);
    etb.registry_key = definition("Messenger Hawk");
    etb.characteristics.mana_cost.mana_value = 5;
    obs.opponent_permanents = vec![etb, creature(102, 20, 3, 3)];
    obs.action_space.actions = vec![
        offer(Action::ChooseTarget, &[101], None),
        offer(Action::ChooseTarget, &[102], None),
    ];
    assert_eq!(choose(&obs), 1);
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
        kind: kind::OPENING,
        decision: opening::KEEP_OR_MULLIGAN,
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
    obs.continuation[0].decision = opening::BOTTOM;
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
fn heuristic_uses_land_search_and_can_cast_for_value_at_own_end_step() {
    let mut obs = board(Space::Priority);
    obs.turn.step = StepKind::PostcombatMain;
    obs.agent.mana[3] = 2;
    obs.agent_cards.push(card(1, "Aang's Journey", 2));
    priority_offers(&mut obs, &[1]);
    assert_eq!(choose(&obs), 1);
    obs.turn.step = StepKind::End;
    obs.agent.mana[3] = 3;
    obs.agent_cards[0] = card(1, "Solstice Revelations", 3);
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_deploys_a_bouncing_vehicle_before_combat_and_can_animate_it() {
    let mut obs = board(Space::Priority);
    obs.agent.mana[1] = 3;
    obs.agent_cards.push(card(1, "Invasion Submersible", 3));
    obs.agent_permanents = vec![creature(101, 10, 2, 2), creature(102, 10, 3, 3)];
    obs.opponent_permanents.push(creature(103, 20, 3, 3));
    priority_offers(&mut obs, &[1]);
    assert_eq!(choose(&obs), 1);
    obs.agent_permanents.push(PermanentData {
        id: 104,
        registry_key: definition("Invasion Submersible"),
        ..Default::default()
    });
    let mut animate = offer(Action::PriorityActivateAbility, &[104], None);
    animate.ability_index = Some(0);
    obs.action_space.actions = vec![offer(Action::PriorityPassPriority, &[], None), animate];
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_combines_two_creatures_to_kill_with_allies_at_last() {
    let mut obs = board(Space::Priority);
    obs.agent.mana[4] = 3;
    obs.agent_cards.push(card(1, "Allies at Last", 3));
    obs.agent_permanents = vec![creature(101, 10, 2, 2), creature(102, 10, 2, 2)];
    obs.opponent_permanents.push(creature(103, 20, 4, 4));
    priority_offers(&mut obs, &[1]);
    assert_eq!(choose(&obs), 1);
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
    obs.turn.active_player_id = 20;
    obs.turn.step = StepKind::End;
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1);
    obs.action_space.action_space_type = Space::ChooseTarget;
    let reference = |id| crate::agent::continuation::VisibleReference {
        object: Some(id),
        ..Default::default()
    };
    obs.continuation = vec![ContinuationFrame {
        kind: kind::ANNOUNCEMENT,
        controller: obs.agent.player_index as usize,
        source: reference(1),
        active_clause: Some(0),
        targets: vec![crate::agent::continuation::ClauseTarget {
            reference: reference(101),
            clause: 0,
            legal_at_resolution_start: None,
            division: 0,
        }],
        ..Default::default()
    }];
    obs.action_space.actions = vec![
        offer(Action::DeclineChoice, &[], None),
        offer(Action::ChooseTarget, &[102], None),
    ];
    assert_eq!(choose(&obs), 1);
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1);
}

#[test]
fn heuristic_sacrifices_the_cheaper_permanent_in_a_cast_cost() {
    let mut obs = board(Space::LookAndSelect);
    let mut friend = creature(101, 10, 3, 3);
    friend.object_id = Some(31);
    obs.agent_permanents = vec![
        friend,
        PermanentData {
            id: 102,
            object_id: Some(32),
            controller_id: 10,
            ..Default::default()
        },
    ];
    obs.continuation.push(ContinuationFrame {
        kind: kind::ANNOUNCEMENT,
        controller: obs.agent.player_index as usize,
        ..Default::default()
    });
    obs.action_space.actions = vec![
        offer(Action::SelectCard, &[31], None),
        offer(Action::SelectCard, &[32], None),
    ];
    assert_eq!(choose(&obs), 1);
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
fn instant_removal_waits_for_attackers_or_a_worthy_end_step_target() {
    let mut obs = board(Space::Priority);
    obs.agent_cards = vec![card(1, "Sold Out", 4)];
    priority_offers(&mut obs, &[1]);
    obs.opponent_permanents = vec![creature(2, 20, 4, 5)];
    assert_eq!(choose(&obs), 1);
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
    obs.turn.active_player_id = 20;
    obs.turn.step = StepKind::BeginningOfCombat;
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
    for step in [
        StepKind::DeclareAttackers,
        StepKind::DeclareBlockers,
        StepKind::FirstStrikeCombatDamage,
    ] {
        obs.turn.step = step;
        obs.opponent_permanents[0].attacking = false;
        assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
        obs.opponent_permanents[0].attacking = true;
        assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1);
    }
    obs.turn.step = StepKind::End;
    obs.opponent_permanents[0].attacking = false;
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1);
    obs.opponent_permanents[0] = creature(2, 20, 0, 1);
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
}

#[test]
fn holding_instant_removal_preserves_the_cast_and_target_ranking() {
    for (name, toughness) in [
        ("Lightning Strike", 3),
        ("Lost Days", 4),
        ("Sandbenders' Storm", 5),
    ] {
        let mut obs = board(Space::Priority);
        obs.opponent.life = 10;
        obs.agent_cards = vec![card(1, name, 4)];
        obs.opponent_permanents = vec![creature(2, 20, toughness, toughness)];
        priority_offers(&mut obs, &[1]);
        assert_eq!(choose(&obs), 1, "{name}");
        assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0, "{name}");
        obs.turn.active_player_id = 20;
        obs.turn.step = StepKind::End;
        assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1, "{name}");
    }
    let mut obs = board(Space::Priority);
    obs.agent_cards = vec![card(1, "Lightning Strike", 2)];
    obs.opponent.life = 3;
    obs.opponent_permanents = vec![creature(2, 20, 3, 3)];
    priority_offers(&mut obs, &[1]);
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1);

    let mut obs = spell_prompt(Space::ChooseTarget, "Lost Days");
    obs.turn.active_player_id = 20;
    obs.turn.step = StepKind::DeclareAttackers;
    obs.opponent_permanents = vec![creature(2, 20, 4, 4), creature(3, 20, 8, 8)];
    obs.opponent_permanents[0].attacking = true;
    obs.action_space.actions = [3, 2]
        .map(|id| offer(Action::ChooseTarget, &[id], None))
        .to_vec();
    assert_eq!(choose(&obs), 0);
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 1);
}

#[test]
fn instant_removal_respects_self_and_ally_attack_triggers() {
    let mut obs = board(Space::Priority);
    obs.turn.active_player_id = 20;
    obs.turn.step = StepKind::BeginningOfCombat;
    obs.agent_cards = vec![card(1, "Sold Out", 4)];
    priority_offers(&mut obs, &[1]);
    let mut target = creature(2, 20, 3, 3);
    target.registry_key = definition("Fire Nation Cadets");
    obs.opponent_permanents = vec![target];
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
    obs.opponent.graveyard_lessons = 1;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        1
    );
    obs.opponent_permanents[0].tapped = true;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
    obs.opponent_permanents[0].registry_key = definition("Fire Navy Trebuchet");
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
    obs.opponent_permanents.push(creature(3, 20, 2, 2));
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        1
    );
    obs.opponent_permanents[0].abilities_lost = true;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
}

#[test]
fn instant_removal_checks_public_blue_sources_and_open_mana() {
    let mut obs = board(Space::Priority);
    obs.decklists_closed = true;
    obs.turn.active_player_id = 20;
    obs.turn.step = StepKind::Upkeep;
    obs.agent_cards = vec![card(1, "Sold Out", 4)];
    priority_offers(&mut obs, &[1]);
    obs.opponent_permanents = vec![creature(2, 20, 4, 4)];
    let mut blue = card(3, "Island", 0);
    blue.owner_id = 20;
    obs.opponent_cards = vec![blue];
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
    obs.opponent_cards[0].zone = ZoneType::Graveyard;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        1
    );
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
    obs.opponent.mana[0] = 1;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
    obs.opponent.mana[0] = 0;
    obs.opponent_cards[0].registry_key = definition("Jasmine Dragon Tea Shop");
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
    obs.opponent_permanents.push(PermanentData {
        registry_key: definition("Island"),
        tapped: true,
        ..Default::default()
    });
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        1
    );
    obs.opponent_permanents[1].tapped = false;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
}

#[test]
fn clearing_one_blocker_only_opens_attacks_it_can_profitably_unblock() {
    let mut obs = board(Space::Priority);
    obs.turn.step = StepKind::BeginningOfCombat;
    obs.agent_cards = vec![card(1, "Sold Out", 4)];
    obs.agent_permanents = vec![creature(10, 10, 2, 3)];
    obs.opponent_permanents = vec![creature(2, 20, 1, 4), creature(3, 20, 3, 2)];
    priority_offers(&mut obs, &[1]);
    let relief = |obs: &Observation| {
        let board = Board {
            raw: obs,
            actions: &obs.action_space.actions,
            removal_timing: RemovalTiming::HoldWithExceptions,
        };
        combat::blocker_relief(&board, &obs.opponent_permanents[0])
    };
    assert_eq!(relief(&obs), 0.0);
    obs.opponent_permanents = vec![creature(2, 20, 4, 2), creature(3, 20, 1, 3)];
    assert!(relief(&obs) > 0.0);
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        1
    );
    assert_eq!(choose_with_timing(&obs, RemovalTiming::Hold), 0);
    obs.agent_permanents.push(PermanentData {
        registry_key: definition("Path to Redemption"),
        attached_to: Some(2),
        ..Default::default()
    });
    assert_eq!(relief(&obs), 0.0);
    obs.opponent_permanents[1].tapped = true;
    assert_eq!(
        choose_with_timing(&obs, RemovalTiming::HoldWithExceptions),
        0
    );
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
        kind: kind::ANNOUNCEMENT,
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

fn spell_prompt(space: Space, name: &str) -> Observation {
    let mut obs = board(space);
    obs.continuation.push(ContinuationFrame {
        kind: kind::ANNOUNCEMENT,
        source: crate::agent::continuation::VisibleReference {
            definition: Some(definition(name) as u32),
            ..Default::default()
        },
        ..Default::default()
    });
    obs
}

#[test]
fn heuristic_target_clauses_value_both_azula_modes_together() {
    let mut obs = spell_prompt(Space::Modal, "Azula Always Lies");
    obs.agent_permanents.push(creature(101, 10, 3, 3));
    obs.opponent_permanents.push(creature(102, 20, 1, 1));
    obs.action_space.actions = modes(2, &[], false);
    assert_eq!(choose(&obs), 2);

    obs.action_space.action_space_type = Space::ChooseTarget;
    obs.action_space.actions = [101, 102]
        .map(|id| offer(Action::ChooseTarget, &[id], None))
        .to_vec();
    obs.continuation[0].mode = Some(2);
    obs.continuation[0].active_clause = Some(0);
    assert_eq!(choose(&obs), 1);
    obs.continuation[0].active_clause = Some(1);
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_target_clauses_riot_buffs_the_agents_creatures() {
    let mut obs = spell_prompt(Space::ChooseTarget, "How to Start a Riot");
    obs.agent_permanents.push(creature(101, 10, 3, 3));
    obs.opponent_permanents.push(creature(102, 20, 3, 3));
    obs.continuation[0].active_clause = Some(1);
    obs.action_space.actions = [obs.opponent.id, obs.agent.id]
        .map(|id| offer(Action::ChooseTarget, &[id], None))
        .to_vec();
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_target_clauses_haiku_untaps_a_friendly_land() {
    let mut obs = spell_prompt(Space::ChooseTarget, "Sokka's Haiku");
    for (id, owner, tapped) in [(101, 10, false), (102, 10, true), (103, 20, true)] {
        let mut land = PermanentData {
            id,
            registry_key: definition("Island"),
            controller_id: owner,
            tapped,
            ..Default::default()
        };
        land.characteristics.card_types.is_land = true;
        if owner == obs.agent.id {
            obs.agent_permanents.push(land);
        } else {
            obs.opponent_permanents.push(land);
        }
    }
    obs.continuation[0].active_clause = Some(1);
    obs.action_space.actions = [103, 101, 102]
        .map(|id| offer(Action::ChooseTarget, &[id], None))
        .to_vec();
    assert_eq!(choose(&obs), 2);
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
fn heuristic_resolution_payment_uses_the_cheapest_mana_source() {
    let mut obs = board(Space::PayOrNot);
    obs.continuation.push(ContinuationFrame {
        kind: kind::OBLIGATION,
        decision: obligation::PAYMENT,
        can_decline: true,
        ..Default::default()
    });
    let mut elf = creature(101, 10, 1, 1);
    elf.registry_key = definition("Llanowar Elves");
    let mut land = PermanentData {
        id: 102,
        registry_key: definition("Forest"),
        controller_id: 10,
        ..Default::default()
    };
    land.characteristics.card_types.is_land = true;
    obs.agent_permanents = vec![elf, land];
    obs.action_space.actions = [101, 102]
        .into_iter()
        .map(|id| {
            let mut action = offer(Action::TapForCost, &[id], None);
            action.is_mana_ability = true;
            action
        })
        .chain([offer(Action::DeclineChoice, &[], None)])
        .collect();
    assert_eq!(choose(&obs), 1);
    obs.action_space
        .actions
        .push(offer(Action::PayCost, &[], None));
    assert_eq!(choose(&obs), 3);
}

#[test]
fn heuristic_mana_upfront_taps_the_cheapest_creature() {
    let mut obs = board(Space::LookAndSelect);
    obs.continuation.push(ContinuationFrame {
        kind: kind::OBLIGATION,
        decision: obligation::MANA_UPFRONT,
        mode: Some(1),
        ..Default::default()
    });
    let mut small = creature(101, 10, 1, 1);
    small.object_id = Some(30);
    let mut big = creature(102, 10, 5, 5);
    big.object_id = Some(31);
    obs.agent_permanents = vec![small, big];
    obs.action_space.actions = vec![
        offer(Action::SelectCard, &[31], None),
        offer(Action::SelectCard, &[30], None),
    ];
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_untaps_the_best_tapped_creature_and_sacrifices_the_cheapest() {
    let players = ["a", "b"].map(|name| PlayerConfig::new(name, [("Forest".into(), 20)].into()));
    let mut env = Env::new(42, true, false);
    env.reset(players.to_vec()).unwrap();
    let game = env.fixture_game_mut();
    game.keep_opening_hands();
    let player = game.agent_player();
    let mut obs = board(Space::LookAndSelect);
    for (id, size, tapped) in [(101, 1, true), (102, 4, true), (103, 6, false)] {
        let mut p = creature(id, 10, size, size);
        p.object_id = Some(id - 70);
        p.tapped = tapped;
        obs.agent_permanents.push(p);
        obs.action_space
            .actions
            .push(offer(Action::SelectCard, &[id - 70], None));
    }
    let predicate = CardPredicate::creature();
    let what = ObjectSelector::chosen(predicate.clone());
    for (effect, expected) in [
        (Effect::Untap { what: what.clone() }, 1),
        (Effect::Prepare { what: what.clone() }, 2),
        (
            Effect::Sacrifice {
                what,
                optional: false,
            },
            0,
        ),
    ] {
        game.suspend_rule_decision(Decision::ChooseObject {
            player,
            predicate: predicate.clone(),
            excluded: Vec::new(),
            optional: false,
            effect: Box::new(effect),
        });
        obs.continuation = game.continuation_frames(player);
        assert_eq!(choose(&obs), expected);
    }
}

#[test]
fn heuristic_uncertain_targeting_spares_friendly_permanents() {
    let mut obs = board(Space::ChooseTarget);
    obs.agent_permanents.push(creature(101, 10, 6, 6));
    obs.opponent_permanents.push(creature(102, 20, 2, 2));
    obs.action_space.actions = vec![
        offer(Action::ChooseTarget, &[101], None),
        offer(Action::ChooseTarget, &[102], None),
        offer(Action::DeclineChoice, &[], None),
    ];
    assert_eq!(choose(&obs), 1);
    // The catalog source is known, but does not explain this target.
    obs.continuation.push(ContinuationFrame {
        kind: kind::ANNOUNCEMENT,
        source: crate::agent::continuation::VisibleReference {
            definition: Some(definition("Forest") as u32),
            ..Default::default()
        },
        ..Default::default()
    });
    assert_eq!(choose(&obs), 1);
    obs.action_space.actions.remove(1);
    assert_eq!(choose(&obs), 1);
}

#[test]
fn heuristic_replans_when_a_second_combat_starts_in_the_same_turn() {
    let mut obs = board(Space::DeclareAttacker);
    obs.turn.step = StepKind::DeclareAttackers;
    obs.opponent.life = 2;
    obs.agent_permanents.push(creature(101, 10, 2, 2));
    attack(&mut obs, 101);
    let mut heuristic = Heuristic::default();
    assert_eq!(heuristic.select_action(&obs, None).unwrap(), 0);
    // No decisions reached this chooser between declarations. The creature
    // untapped for extra combat and is again offered as the first attacker.
    assert_eq!(heuristic.select_action(&obs, None).unwrap(), 0);
}

#[test]
fn heuristic_combat_damage_plan_uses_only_the_capped_amounts() {
    let mut obs = board(Space::Modal);
    obs.turn.step = StepKind::CombatDamage;
    obs.agent_permanents.push(creature(101, 10, 5, 5));
    for (id, power, toughness) in [(102, 1, 2), (103, 7, 3)] {
        let mut p = creature(id, 20, power, toughness);
        p.blocking = Some(101);
        obs.opponent_permanents.push(p);
    }
    obs.continuation.push(ContinuationFrame {
        kind: kind::OBLIGATION,
        decision: obligation::ASSIGN_COMBAT_DAMAGE,
        ..Default::default()
    });
    obs.action_space.actions = modes(5, &[101, 102], false);
    assert_eq!(choose(&obs), 2);
    assert_eq!(
        Heuristic::default().select_action(&obs, Some(4)).unwrap(),
        0
    );
}

#[test]
fn heuristic_manual_mana_tap_shares_autotapper_followup_and_reluctance() {
    use crate::state::mana::ManaCost;

    let basic = |id: i32, name: &str| {
        let mut p = PermanentData {
            id,
            controller_id: 10,
            registry_key: definition(name),
            ..Default::default()
        };
        p.card_types.is_land = true;
        p
    };
    let mut obs = board(Space::PayOrNot);
    let mut elf = creature(103, 10, 1, 1);
    elf.registry_key = definition("Llanowar Elves");
    obs.agent_permanents
        .extend([basic(101, "Mountain"), basic(102, "Island"), elf]);

    // Holding Lightning Bolt ({R}): paying {1} should tap the Island (index 1),
    // keeping Mountain ({R}) untapped for Bolt and Llanowar Elves untapped as a creature.
    let mut bolt = card(201, "Lightning Bolt", 1);
    bolt.mana_cost = ManaCost::parse("{R}");
    obs.agent_cards.push(bolt);

    let generic_one = ManaCost::parse("{1}");
    obs.continuation.push(ContinuationFrame {
        kind: kind::OBLIGATION,
        decision: obligation::PAYMENT,
        controller: 0,
        cost: Some(generic_one.cost),
        ..Default::default()
    });
    for id in [101, 102, 103] {
        let mut opt = offer(Action::TapForCost, &[id], None);
        opt.is_mana_ability = true;
        obs.action_space.actions.push(opt);
    }
    assert_eq!(choose(&obs), 1);

    // Without Bolt in hand, paying {1} still avoids tapping Llanowar Elves
    // when a basic land can pay (even if Llanowar Elves is offered first).
    obs.agent_cards.clear();
    obs.action_space.actions.clear();
    for id in [103, 102] {
        let mut opt = offer(Action::TapForCost, &[id], None);
        opt.is_mana_ability = true;
        obs.action_space.actions.push(opt);
    }
    assert_eq!(choose(&obs), 1);
}
