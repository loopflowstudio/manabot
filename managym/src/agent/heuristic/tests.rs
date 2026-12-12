use super::{knowledge::profile, *};
use crate::state::card::Keyword;
use crate::{
    agent::{action::ActionSpaceKind as Space, env::Env, observation::CharacteristicsData},
    cards::content_pack::default_content_pack,
    decision_view::{
        ClauseTarget, DecisionHolder, DecisionProgram, HolderStep, OpeningStep, ProgramHolder,
        SuspendedDecision, VisibleReference,
    },
    flow::decision::{Decision, DecisionKind},
    state::{
        ability::{Effect, ObjectSelector},
        game_object::PlayerId,
        player::PlayerConfig,
        predicate::CardPredicate,
    },
};
use std::collections::BTreeMap;

fn players() -> Vec<PlayerConfig> {
    ["a", "b"]
        .map(|name| PlayerConfig::new(name, BTreeMap::from([("Forest".into(), 20)])))
        .to_vec()
}
fn initial_observation() -> Observation {
    Env::new(42, true, false).reset(players()).unwrap().0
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
    obs.decision = Some(Box::default());
    obs.action_space.action_space_type = kind;
    obs.action_space.actions.clear();
    obs
}
fn holder(obs: &mut Observation) -> &mut DecisionHolder {
    &mut obs.decision.as_mut().expect("live holder").0
}
fn program(obs: &mut Observation) -> &mut DecisionProgram {
    holder(obs).programs.last_mut().expect("deciding program")
}
fn announce(obs: &mut Observation, source: VisibleReference) {
    let mut announcement =
        DecisionProgram::new(ProgramHolder::Announcement, PlayerId(0), PlayerId(0));
    announcement.source = source;
    holder(obs).step = HolderStep::Announcement;
    holder(obs).programs = vec![announcement];
}
fn obliged(obs: &mut Observation, kind: DecisionKind) {
    holder(obs).step = HolderStep::Obligation;
    holder(obs).suspended = vec![suspended(kind)];
}
fn suspended(kind: DecisionKind) -> SuspendedDecision {
    SuspendedDecision {
        player: PlayerId(0),
        kind,
        chosen_object_action: None,
        kept_on_top: Vec::new(),
        each_player: false,
        ordered_end: None,
        source: VisibleReference::default(),
        ability: None,
        context: None,
        can_decline: false,
        count: None,
        cost: None,
        waterbend: false,
        paying_object: None,
        mana_outputs: Vec::new(),
    }
}
fn defined(name: &str) -> VisibleReference {
    VisibleReference {
        definition: Some(definition(name) as u32),
        ..Default::default()
    }
}
fn seen(object: i32) -> VisibleReference {
    VisibleReference {
        object: Some(object),
        ..Default::default()
    }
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
        program(&mut obs).kicked = name == "Jet's Brainwashing";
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
    obliged(&mut obs, DecisionKind::Surveil);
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
    attacker.characteristics.keywords.0.insert(Keyword::Trample);
    obs.agent_permanents = vec![attacker];
    for id in [102, 103] {
        let mut blocker = creature(id, 20, 2, 2);
        blocker.blocking = Some(101);
        obs.opponent_permanents.push(blocker);
    }
    obliged(&mut obs, DecisionKind::AssignCombatDamage);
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
        announce(&mut obs, defined(name));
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
    announce(&mut obs, seen(30));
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
    use crate::agent::observation_encoder::{object_coordinates, ObservationEncoderConfig};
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
    let limits = ObservationEncoderConfig::default().layout.limits;
    for _ in 0..256 {
        let coordinates = object_coordinates(&obs, limits).unwrap();
        for id in obs.action_space.focus.iter().chain(
            obs.action_space
                .actions
                .iter()
                .flat_map(|action| &action.focus),
        ) {
            assert!(
                coordinates.contains_key(id),
                "focus {id} has no visible row"
            );
        }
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
    holder(&mut obs).step = HolderStep::Opening(OpeningStep::KeepOrMulligan { mulligans: 0 });
    assert_eq!(choose(&obs), 1);
    for i in 4..8 {
        let mut forest = card(i, "Forest", 0);
        forest.card_types.is_land = true;
        obs.agent_cards.push(forest);
    }
    assert_eq!(choose(&obs), 0);
    holder(&mut obs).step = HolderStep::Opening(OpeningStep::Bottom { remaining: 1 });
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
    enemy.keywords.0.insert(Keyword::Menace);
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
    obs.agent_permanents[0]
        .keywords
        .0
        .insert(Keyword::Vigilance);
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
    blocker.keywords.0.insert(Keyword::FirstStrike);
    blocker.keywords.0.insert(Keyword::Deathtouch);
    obs.agent_permanents.push(blocker);
    obs.action_space.actions = vec![
        offer(Action::DeclareBlocker, &[1, 2], Some(true)),
        offer(Action::DeclareBlocker, &[1], Some(false)),
    ];
    assert_eq!(choose(&obs), 0);
    obs.agent_permanents[0]
        .keywords
        .0
        .remove(Keyword::Deathtouch);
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

#[test]
fn heuristic_counter_tax_reads_the_announced_x() {
    let tax = |name: &str, x: i32| profile(definition(name), 0).unwrap().spell.counter_tax(x);
    assert_eq!(tax("Counterspell", 3), None);
    assert_eq!(tax("It'll Quench Ya!", 0), Some(2));
    // Syncopate counters "unless its controller pays {X}": a tax of X, and
    // with X = 0 a tax every controller pays.
    assert_eq!(tax("Syncopate", 0), Some(0));
    assert_eq!(tax("Syncopate", 4), Some(4));
    // Swallowed by Leviathan reads its {X} from the graveyard as it resolves.
    let leviathan = profile(definition("Swallowed by Leviathan"), 0).unwrap();
    assert!(leviathan.spell.counter_tax_x.is_some());
    assert_eq!(leviathan.spell.counter_tax(3), Some(3));
    assert!(profile(definition("Syncopate"), 0)
        .unwrap()
        .spell
        .counter_tax_x
        .is_none());
}

/// Swallowed by Leviathan against a live spell: its tax is the caster's
/// graveyard (`fin::swallowed_by_leviathan_surveils_two_before_computing_graveyard_counter_tax`
/// pins the engine's side), so it is worth casting only once that outgrows
/// the opponent's open mana.
#[test]
fn heuristic_casts_swallowed_by_leviathan_only_when_the_graveyard_tax_bites() {
    use crate::state::{mana::Mana, zone::ZoneType};

    let (me, them) = (PlayerId(0), PlayerId(1));
    let position = |graveyard: usize| {
        let deck = |name: &str| {
            BTreeMap::from([
                (name.to_string(), 4),
                ("Gray Ogre".into(), 16),
                ("Island".into(), 20),
            ])
        };
        let mut game = crate::Game::new(
            vec![
                PlayerConfig::new("a", deck("Swallowed by Leviathan")),
                PlayerConfig::new("b", deck("Lightning Bolt")),
            ],
            608,
            false,
        );
        game.keep_opening_hands();
        game.scenario_clear_hand(me);
        game.scenario_force_card_in_hand(me, "Swallowed by Leviathan")
            .unwrap();
        for _ in 0..graveyard {
            let top = *game
                .state
                .zones
                .zone_objects(ZoneType::Library, me)
                .last()
                .unwrap();
            game.move_object(top, ZoneType::Graveyard);
        }
        game.scenario_force_card_in_hand(them, "Gray Ogre").unwrap();
        let ogre = *game
            .state
            .zones
            .zone_objects(ZoneType::Hand, them)
            .iter()
            .rfind(|object| game.state[**object].name == "Gray Ogre")
            .unwrap();
        game.announce_spell_on_stack(them, ogre, Default::default())
            .unwrap();
        game.state.players[me.0].mana_pool = Mana::parse("UUU").into();
        game.state.players[them.0].mana_pool = Mana::parse("CC").into();
        game.refresh_priority_actions(me);
        game
    };
    let casts = |game: &crate::Game| {
        let obs = Observation::for_player(game, me);
        let chosen = Heuristic::default().select_action(&obs, None).unwrap();
        obs.action_space.actions[chosen].action_type == Action::PriorityCastSpell
    };
    // Two open mana pays a tax of none; three cards in the graveyard ask {3}.
    assert!(!casts(&position(0)));
    assert!(casts(&position(3)));
    // At {2} the opponent can just pay, as the engine would ask.
    assert!(!casts(&position(2)));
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
    obs.action_space.action_space_type = Space::ChooseTarget;
    announce(&mut obs, seen(1));
    program(&mut obs).active_clause = Some(0);
    program(&mut obs).targets = vec![ClauseTarget {
        reference: seen(101),
        clause: 0,
        legal_at_resolution_start: None,
        division: 0,
    }];
    obs.action_space.actions = vec![
        offer(Action::DeclineChoice, &[], None),
        offer(Action::ChooseTarget, &[102], None),
    ];
    assert_eq!(choose(&obs), 1);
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
    announce(&mut obs, VisibleReference::default());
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
    let mut reversal = defined("Airbender's Reversal");
    reversal.object = Some(1);
    announce(&mut obs, reversal);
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
    announce(&mut obs, defined(name));
    obs
}

#[test]
fn heuristic_target_clauses_value_both_azula_modes_together() {
    let mut obs = spell_prompt(Space::Modal, "Azula Always Lies");
    obs.agent_permanents.push(creature(101, 10, 3, 3));
    obs.opponent_permanents.push(creature(102, 20, 1, 1));
    obs.action_space.actions = modes(1, &[], false);
    assert_eq!(choose(&obs), 0);
    obs.action_space.actions = vec![
        modes(1, &[], false).pop().unwrap(),
        offer(Action::DeclineChoice, &[], None),
    ];
    assert_eq!(choose(&obs), 0);

    obs.action_space.action_space_type = Space::ChooseTarget;
    obs.action_space.actions = [101, 102]
        .map(|id| offer(Action::ChooseTarget, &[id], None))
        .to_vec();
    program(&mut obs).chosen_modes = vec![0, 1];
    program(&mut obs).active_clause = Some(0);
    assert_eq!(choose(&obs), 1);
    program(&mut obs).active_clause = Some(1);
    assert_eq!(choose(&obs), 0);
}

#[test]
fn heuristic_target_clauses_riot_buffs_the_agents_creatures() {
    let mut obs = spell_prompt(Space::ChooseTarget, "How to Start a Riot");
    obs.agent_permanents.push(creature(101, 10, 3, 3));
    obs.opponent_permanents.push(creature(102, 20, 3, 3));
    program(&mut obs).active_clause = Some(1);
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
    program(&mut obs).active_clause = Some(1);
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
    obliged(&mut obs, DecisionKind::Payment);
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
    obliged(&mut obs, DecisionKind::ManaUpfront);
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
                who: crate::state::ability::PlayerSelector::You,
                what,
                optional: false,
                exploit: false,
            },
            0,
        ),
    ] {
        game.suspend_rule_decision(Decision::ChooseObject {
            player,
            clause: crate::state::ability::ObjectClause::permanent_you_control(predicate.clone()),
            excluded: Vec::new(),
            optional: false,
            effect: Box::new(effect),
        });
        obs.decision = Some(Box::new(game.try_decision_holder(player).unwrap()));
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
    announce(&mut obs, defined("Forest"));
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
    obliged(&mut obs, DecisionKind::AssignCombatDamage);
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
    obliged(&mut obs, DecisionKind::Payment);
    holder(&mut obs).suspended = vec![SuspendedDecision {
        cost: Some(generic_one),
        ..suspended(DecisionKind::Payment)
    }];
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

fn mana_fixture(names: &[&str]) -> (Env, PlayerId) {
    let mut deck = BTreeMap::from([("Plains".into(), 24)]);
    deck.extend(names.iter().map(|name| ((*name).to_owned(), 1)));
    let mut env = Env::new(42, true, false);
    env.reset(vec![
        PlayerConfig::new("a", deck.clone()),
        PlayerConfig::new("b", deck),
    ])
    .unwrap();
    let game = env.fixture_game_mut();
    game.keep_opening_hands();
    let player = game.active_player();
    game.state.turn.current_phase = 1;
    game.state.turn.current_step = 0;
    game.state.priority.holder = player;
    game.scenario_clear_hand(player);
    (env, player)
}

#[test]
fn heuristic_surviving_mana_casts_with_magus_of_the_moon() {
    use crate::state::mana::Color;

    let (mut env, player) = mana_fixture(&["Magus of the Moon", "Dark Depths", "Raging Goblin"]);
    let game = env.fixture_game_mut();
    for name in ["Magus of the Moon", "Dark Depths"] {
        game.scenario_force_battlefield(player, name, true).unwrap();
    }
    game.scenario_force_card_in_hand(player, "Raging Goblin")
        .unwrap();
    game.refresh_priority_actions(player);

    let view = env.decision_view(player.0).unwrap();
    let obs = env.observation_for_player(player.0).unwrap();
    for permanents in [&view.board.agent_permanents, &obs.agent_permanents] {
        let visible = mana::Mana::visible([0; 6], permanents);
        assert_eq!(visible.total, 1);
        assert_eq!(visible.color_capacity(Color::Red), 1);
    }
    let cast = Heuristic::default()
        .select_action_from_view(&view, None)
        .unwrap();
    assert_eq!(view.offers[cast].action_type, Action::PriorityCastSpell);
    assert_eq!(choose(&obs), cast);
    env.step(cast as i64).unwrap();
}

#[test]
fn heuristic_surviving_mana_pays_with_imprisoned_land_and_saves_red() {
    use crate::{
        flow::decision::EffectFrame,
        state::{
            ability::{EffectValue, PaymentCost},
            mana::{Color, ManaCost},
            player::ManaFloats,
        },
    };

    let (mut env, player) = mana_fixture(&[
        "Mountain",
        "Gray Ogre",
        "Imprisoned in the Moon",
        "Lightning Bolt",
    ]);
    let game = env.fixture_game_mut();
    // Keep both legal sources offered even when either can cover the whole cost.
    game.mana_floats[player.0] = ManaFloats::Usable;
    game.scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let aura = game
        .scenario_force_battlefield(player, "Imprisoned in the Moon", true)
        .unwrap();
    assert!(game.attach_permanent_to(aura, ogre));
    game.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    game.run_frame(EffectFrame::new(
        player,
        vec![Effect::OptionalPayment {
            cost: Box::new(PaymentCost::Mana(ManaCost::parse("{1}"))),
            if_paid: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            if_declined: Vec::new(),
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());

    let payment = env.decision_view(player.0).unwrap();
    let ogre = payment
        .board
        .agent_permanents
        .iter()
        .find(|p| p.abilities_lost)
        .unwrap();
    assert_eq!(mana::permanent_mana_colors(ogre), Color::Colorless.bit());
    assert_eq!(
        payment.offers.iter().filter(|a| a.is_mana_ability).count(),
        2
    );
    let tap = Heuristic::default()
        .select_action_from_view(&payment, None)
        .unwrap();
    assert!(payment.offers[tap].is_mana_ability, "{:?}", payment.offers);
    assert_eq!(payment.offers[tap].focus, [ogre.id]);
    env.step(tap as i64).unwrap();
}

#[test]
fn heuristic_source_reluctance_excludes_plain_intrinsic_mana() {
    use crate::{
        flow::{decision::EffectFrame, mana::Reluctance},
        state::{
            ability::{EffectValue, PaymentCost},
            card::ActivatedAbilityDefinition,
            effect::{EffectDuration, Modification},
            mana::ManaCost,
            player::ManaFloats,
        },
    };

    let (mut env, player) = mana_fixture(&["Magus of the Moon", "Dark Depths", "Mountain"]);
    let game = env.fixture_game_mut();
    let depths = game
        .scenario_force_battlefield(player, "Dark Depths", true)
        .unwrap();
    game.scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    game.scenario_force_battlefield(player, "Magus of the Moon", true)
        .unwrap();
    game.refresh_priority_actions(player);
    let view = env.decision_view(player.0).unwrap();
    let lands: Vec<_> = view
        .board
        .agent_permanents
        .iter()
        .filter(|p| p.card_types.is_land)
        .map(choices::source_reluctance)
        .collect();
    assert_eq!(lands, [Reluctance::Land, Reluctance::BasicLand]);

    let game = env.fixture_game_mut();
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(depths).unwrap()],
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            mana_cost: ManaCost::parse("1"),
            effects: vec![Effect::draw_cards(EffectValue::Fixed(1))],
            ..Default::default()
        })),
        EffectDuration::Indefinite,
    );
    game.refresh_priority_actions(player);
    let view = env.decision_view(player.0).unwrap();
    let land = view
        .board
        .agent_permanents
        .iter()
        .find(|p| p.abilities_lost)
        .unwrap();
    assert_eq!(choices::source_reluctance(land), Reluctance::UtilityLand);

    for order in [
        ["Gray Ogre", "Secret Tunnel"],
        ["Secret Tunnel", "Gray Ogre"],
    ] {
        let (mut env, player) =
            mana_fixture(&["Gray Ogre", "Secret Tunnel", "Imprisoned in the Moon"]);
        let game = env.fixture_game_mut();
        game.mana_floats[player.0] = ManaFloats::Usable;
        let sources =
            order.map(|name| game.scenario_force_battlefield(player, name, true).unwrap());
        let aura = game
            .scenario_force_battlefield(player, "Imprisoned in the Moon", true)
            .unwrap();
        assert!(game.attach_permanent_to(aura, sources[usize::from(order[1] == "Gray Ogre")]));
        game.run_frame(EffectFrame::new(
            player,
            vec![Effect::OptionalPayment {
                cost: Box::new(PaymentCost::Mana(ManaCost::parse("1"))),
                if_paid: vec![Effect::draw_cards(EffectValue::Fixed(1))],
                if_declined: Vec::new(),
            }],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());

        let view = env.decision_view(player.0).unwrap();
        let land = view
            .board
            .agent_permanents
            .iter()
            .find(|p| p.abilities_lost)
            .unwrap();
        assert_eq!(choices::source_reluctance(land), Reluctance::Land);
        assert_eq!(view.offers.iter().filter(|a| a.is_mana_ability).count(), 2);
        let tap = Heuristic::default()
            .select_action_from_view(&view, None)
            .unwrap();
        assert!(view.offers[tap].is_mana_ability);
        assert_eq!(view.offers[tap].focus, [land.id]);
        env.step(tap as i64).unwrap();
    }
}

#[test]
fn heuristic_surviving_mana_respects_honest_work_summoning_sickness() {
    use crate::state::mana::Color;

    for ready in [false, true] {
        let (mut env, player) = mana_fixture(&["Honest Work", "Llanowar Elves"]);
        let game = env.fixture_game_mut();
        let elf = game
            .scenario_force_battlefield(player, "Llanowar Elves", ready)
            .unwrap();
        let aura = game
            .scenario_force_battlefield(player, "Honest Work", true)
            .unwrap();
        assert!(game.attach_permanent_to(aura, elf));
        game.refresh_priority_actions(player);

        let view = env.decision_view(player.0).unwrap();
        let merchant = view
            .board
            .agent_permanents
            .iter()
            .find(|p| p.abilities_lost)
            .unwrap();
        assert_eq!(
            mana::permanent_mana_colors(merchant),
            Color::Colorless.bit()
        );
        assert_eq!(mana::fixed_mana_output(merchant).is_some(), ready);
        let visible = mana::Mana::visible(view.board.agent.mana, &view.board.agent_permanents);
        assert_eq!(visible.color_capacity(Color::Colorless), i32::from(ready));
    }
}

#[test]
fn heuristic_surviving_mana_counts_a_modal_land_once_and_an_empty_land_zero() {
    use crate::state::{
        ability::PaymentCost,
        card::ActivatedAbilityDefinition,
        mana::{Color, Mana},
        payment::How,
    };

    let mut land = PermanentData {
        abilities_lost: true,
        registry_key: definition("Forest"),
        ..Default::default()
    };
    land.card_types.is_land = true;
    let visible = |p: &PermanentData| mana::Mana::visible([0; 6], std::slice::from_ref(p));
    assert_eq!(visible(&land).total, 0);

    land.remaining_activations.push(ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::mana_choice([Mana::parse("R"), Mana::parse("U")])],
        ..Default::default()
    });
    assert!(mana::fixed_mana_output(&land).is_none());
    let visible = visible(&land);
    assert_eq!(visible.total, 1);
    assert_eq!(visible.color_capacity(Color::Red), 1);
    assert_eq!(visible.color_capacity(Color::Blue), 1);
}

#[test]
fn heuristic_refuses_an_observation_that_lost_its_holder() {
    let obs = initial_observation();
    let rebuilt: Observation = serde_json::from_str(&obs.to_json()).unwrap();
    assert!(Heuristic::default().select_action(&obs, None).is_ok());
    assert!(Heuristic::default().select_action(&rebuilt, None).is_err());
}
