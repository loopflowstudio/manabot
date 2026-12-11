use managym::state::ability::PaymentCost;
use managym::state::payment::How;
use managym::{
    agent::{
        action::ActionType,
        observation::{Observation, StackObjectKindData},
    },
    flow::turn::StepKind,
    state::zone::ZoneType,
};

use crate::support::{game::*, inspect::pt_modifications};

#[test]
fn cr_601_2f_own_reduction_precedes_training_grounds_floor() {
    use crate::support::{
        inspect::top_activation,
        play::{activate, offers_ability, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
    };

    let mut s =
        five_color_unfunded_setup(&["The Dominion Bracelet", "Gray Ogre", "Training Grounds"]);
    let bracelet = s.force_permanent_on_battlefield(0, "The Dominion Bracelet");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Training Grounds");

    s.set_player_mana_pool(0, "1");
    activate(&mut s, bracelet, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 11);
    assert_eq!(s.game().characteristics(ogre).power, 14);

    // The Bracelet's {15} ability drops to {1} before Training Grounds
    // sees it. Applying Training Grounds first would make it free.
    assert!(!offers_ability(&mut s, ogre, 0));
    s.set_player_mana_pool(0, "1");
    activate(&mut s, ogre, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(top_activation(&s).paid.total(), 1);
}

#[test]
fn cr_602_prices_targeted_activation_after_announcing_x() {
    use crate::support::{
        inspect::{card_of, mode_labels, offered_targets, top_activation},
        play::{activate, choose_mode, spend_colorless},
    };
    use managym::state::{
        ability::{Effect, EffectValue, TargetRequirement, TargetSpec},
        card::ActivatedAbilityDefinition,
        cost_modification::{CostModification, CostSubject},
        game_object::Target,
        mana::ManaCost,
    };

    let mut s = five_color_unfunded_setup(&["Gray Ogre", "Hill Giant", "Training Grounds"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Training Grounds");
    let source = card_of(&s, ogre);
    s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{X}"),
        cost_modifications: vec![CostModification::reduce(CostSubject::This, 2)],
        effects: vec![Effect::TargetClause {
            requirement: Box::new(TargetRequirement::one(TargetSpec::creature())),
            effects: vec![Effect::gain_life(EffectValue::X)],
        }],
        ..Default::default()
    }];

    s.set_player_mana_pool(0, "1");
    activate(&mut s, ogre, 0);
    assert_eq!(
        mode_labels(&s),
        ["X = 0", "X = 1", "X = 2", "X = 3", "X = 4", "X = 5"]
    );
    // A previously offered X must still be payable when chosen.
    s.set_player_mana_pool(0, "0");
    assert_eq!(s.game_mut().step(5).unwrap_err().0, "illegal value of X");
    s.set_player_mana_pool(0, "1");
    choose_mode(&mut s, 3);
    assert!(offered_targets(&s).contains(&Target::Permanent(giant)));
    assert!(s.choose_target(Target::Permanent(giant)));
    spend_colorless(&mut s);
    // The ability's own reduction leaves {1} before Training Grounds applies.
    assert_eq!(top_activation(&s).paid.total(), 1);
}

#[test]
fn cr_601_2f_equip_target_reduction_follows_training_grounds_floor() {
    use crate::support::{
        inspect::{card_of, offered_targets, top_activation},
        play::activate,
    };
    use managym::state::{card::CardType, game_object::Target};

    let mut s = five_color_unfunded_setup(&[
        "Training Grounds",
        "Goblin Plate Mail",
        "Dwarven Mauler",
        "Gray Ogre",
    ]);
    s.force_permanent_on_battlefield(0, "Training Grounds");
    let equipment = s.force_permanent_on_battlefield(0, "Goblin Plate Mail");
    let mauler = s.force_permanent_on_battlefield(0, "Dwarven Mauler");
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let source = card_of(&s, equipment);
    s.game_mut().state[source]
        .types
        .types
        .insert(CardType::Creature);
    s.game_mut().state[source].toughness = Some(1);

    // Training Grounds leaves {2}. Only the Mauler removes the rest.
    activate(&mut s, equipment, 0);
    assert_eq!(offered_targets(&s), [Target::Permanent(mauler)]);
    assert!(s.choose_target(Target::Permanent(mauler)));
    assert_eq!(top_activation(&s).paid.total(), 0);
}

#[test]
fn cr_601_2f_kili_offers_a_free_alternative_only_for_the_first_equip() {
    use crate::support::{
        inspect::{mode_labels, top_activation},
        play::{activate, choose_mode, offers_ability, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&["Kíli the Resourceful", "My Precious", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Kíli the Resourceful");
    let precious = s.force_permanent_on_battlefield(0, "My Precious");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.players[0].enduring_story = true;
    s.set_player_mana_pool(0, "2");
    activate(&mut s, precious, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(mode_labels(&s), ["Pay {2}, Pay 2 life", "Pay {0}"]);
    choose_mode(&mut s, 1);
    let paid = &top_activation(&s).paid;
    assert_eq!((paid.total(), paid.life()), (0, 0));
    settle(&mut s);

    s.set_player_mana_pool(0, "");
    assert!(!offers_ability(&mut s, precious, 0));
}

fn setup_shivan_with_mountains(seed: u64, mountain_count: usize) -> Scenario {
    let mut s = Scenario::new(
        deck_of("Mountain", "Shivan Dragon"),
        deck(&[("Mountain", 40)]),
        seed,
    );
    let shivan = s.force_permanent_on_battlefield(0, "Shivan Dragon");
    s.game_mut().state.permanents[shivan]
        .as_mut()
        .expect("shivan should exist")
        .without_continuous_control = false;
    for _ in 0..mountain_count {
        let _ = s.force_permanent_on_battlefield(0, "Mountain");
    }
    s.advance_to_active_step(0, StepKind::Main);
    s
}

/// CR 602 — Activated ability appears as a priority action when costs are payable.
#[test]
fn cr_602_can_activate_shivan_when_red_mana_is_available() {
    let s = setup_shivan_with_mountains(60201, 1);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|action| action.action_type() == ActionType::PriorityActivateAbility));
}

/// Negative: without payable mana, activation action is not offered.
#[test]
fn cr_602_cannot_activate_without_available_red_mana() {
    let s = setup_shivan_with_mountains(60202, 0);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|action| action.action_type() == ActionType::PriorityActivateAbility));
}

/// Activation uses the stack and resolves only after both players pass priority.
#[test]
fn cr_602_activation_uses_stack_and_resolves_after_passes() {
    let mut s = setup_shivan_with_mountains(60203, 1);
    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.zone_size(0, ZoneType::Stack), 0);

    let shivan = s.battlefield_permanents_named(0, "Shivan Dragon")[0];
    let base_temp_power = pt_modifications(&s, shivan).0;
    s.pass_priority();
    s.pass_priority();

    let boosted_temp_power = pt_modifications(&s, shivan).0;
    assert_eq!(boosted_temp_power, base_temp_power + 1);
}

/// Multiple activations stack and resolve in LIFO order, accumulating +N/+0.
#[test]
fn cr_602_multiple_activations_stack_and_accumulate() {
    let mut s = setup_shivan_with_mountains(60204, 2);
    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));

    let observation = Observation::new(s.game(), &[]);
    assert_eq!(observation.stack_objects.len(), 2);
    assert_eq!(
        observation.stack_objects[0].kind,
        StackObjectKindData::ActivatedAbility
    );
    assert_eq!(
        observation.stack_objects[1].kind,
        StackObjectKindData::ActivatedAbility
    );

    let shivan = s.battlefield_permanents_named(0, "Shivan Dragon")[0];
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();
    s.pass_priority();

    let temp_power = pt_modifications(&s, shivan).0;
    assert_eq!(temp_power, 2);
}

/// Until-EOT buff expires in cleanup.
#[test]
fn cr_602_shivan_buff_expires_in_cleanup() {
    let mut s = setup_shivan_with_mountains(60205, 1);
    let shivan = s.battlefield_permanents_named(0, "Shivan Dragon")[0];

    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(pt_modifications(&s, shivan).0, 1);

    s.advance_to_active_step(0, StepKind::Cleanup);
    assert_eq!(pt_modifications(&s, shivan).0, 0);
}

/// If the source leaves before resolution, the activation resolves with no effect.
#[test]
fn cr_602_source_leaves_before_resolution_no_effect() {
    let mut s = setup_shivan_with_mountains(60206, 1);
    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));

    let shivan = s.battlefield_permanents_named(0, "Shivan Dragon")[0];
    let shivan_card = s.game().state.permanents[shivan]
        .as_ref()
        .expect("shivan should exist")
        .object;
    s.game_mut().state.place_object(
        shivan_card,
        managym::state::game_object::PlayerId(0),
        ZoneType::Graveyard,
    );
    s.game_mut().state.object_to_permanent[(shivan_card).slot()] = None;
    s.game_mut().state.permanents[shivan] = None;

    s.pass_priority();
    s.pass_priority();
    assert!(s
        .battlefield_permanents_named(0, "Shivan Dragon")
        .is_empty());
}

/// Observation exposes activated abilities on stack with metadata and stable semantics.
#[test]
fn cr_602_observation_exposes_stack_object_metadata_for_ability() {
    let mut s = setup_shivan_with_mountains(60207, 1);
    let shivan_perm = s.battlefield_permanents_named(0, "Shivan Dragon")[0];
    let shivan_obj_id = s.game().state.permanents[shivan_perm]
        .as_ref()
        .expect("shivan should exist")
        .id
        .0 as i32;
    let shivan_card = s.game().state.permanents[shivan_perm]
        .as_ref()
        .expect("shivan should exist")
        .object;
    let shivan_registry_key = s.game().state[shivan_card].registry_key.0 as i32;
    let controller_id = s.game().state.players[0].id.0 as i32;

    assert!(s.take_action_by_type(ActionType::PriorityActivateAbility));
    let observation = Observation::new(s.game(), &[]);

    assert_eq!(observation.stack_objects.len(), 1);
    let stack_object = &observation.stack_objects[0];
    assert_eq!(stack_object.kind, StackObjectKindData::ActivatedAbility);
    assert_eq!(stack_object.controller_id, controller_id);
    assert_eq!(stack_object.source_card_registry_key, shivan_registry_key);
    assert_eq!(stack_object.source_permanent_id, Some(shivan_obj_id));
    assert_eq!(stack_object.ability_index, Some(0));
    assert!(stack_object.targets.is_empty());
}

/// Two abilities on the same source must survive observation and encoding.
#[test]
fn cr_602_policy_preserves_ability_index_and_resolution() {
    use managym::{
        agent::{
            action::Action, observation_encoder::ObservationEncoderConfig,
            observation_layout::action, observation_rows::InputRows,
        },
        state::{
            ability::{Effect, ObjectSelector},
            effect::Modification,
        },
    };
    for chosen in 0..2 {
        let mut s = setup_shivan_with_mountains(60220, 1);
        let shivan = s.battlefield_permanents_named(0, "Shivan Dragon")[0];
        let object = s.game().state.permanents[shivan].as_ref().unwrap().object;
        // Detach this scenario's printed definition; no production card is added.
        let mut second = s.game().state[object].activated_abilities[0].clone();
        second.effects = vec![Effect::until_end_of_turn(
            ObjectSelector::This,
            Modification::pump(0, 1),
        )];
        s.game_mut().state[object].activated_abilities.push(second);
        s.game_mut().scenario_refresh_priority().unwrap();
        let indices: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .enumerate()
            .filter_map(|(i, action)| {
                matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == shivan)
                    .then_some(i)
            })
            .collect();
        assert_eq!(indices.len(), 2);
        let obs = Observation::new(s.game(), &[]);
        let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
        for (ability, &index) in indices.iter().enumerate() {
            assert_eq!(obs.action_space.actions[index].ability_index, Some(ability));
            assert_eq!(
                encoded.row("actions", index)[action::ABILITY],
                (ability + 1) as f32
            );
        }
        assert_eq!(
            obs.action_space.actions[indices[0]].focus,
            obs.action_space.actions[indices[1]].focus
        );
        s.step_action(indices[chosen]);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(
            pt_modifications(&s, shivan),
            if chosen == 0 { (1, 0) } else { (0, 1) }
        );
    }
}

/// CR 602.2b, 601.2c: an ability that needs two targets is not offered while
/// only one legal target exists.
#[test]
fn activation_needs_as_many_legal_targets_as_its_clause_minimum() {
    use crate::support::{inspect::card_of, play::offers_ability};
    use managym::state::{
        ability::{Effect, TargetRequirement, TargetSpec},
        card::ActivatedAbilityDefinition,
    };
    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let object = card_of(&s, ogre);
    s.game_mut().state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: vec![Effect::TargetClause {
            requirement: Box::new(TargetRequirement {
                min: 2,
                max: 2,
                ..TargetRequirement::one(TargetSpec::creature_you_control())
            }),
            effects: Vec::new(),
        }],
        ..Default::default()
    }];
    assert!(
        !offers_ability(&mut s, ogre, 0),
        "one creature, two targets"
    );
    s.force_permanent_on_battlefield(0, "Hill Giant");
    assert!(offers_ability(&mut s, ogre, 0));
}

#[test]
fn second_activation_clause_excludes_the_creature_chosen_first() {
    use crate::support::{
        inspect::{card_of, offered_targets},
        play::activate,
    };
    use managym::state::{
        ability::{Effect, TargetRelation, TargetRequirement, TargetSpec},
        card::ActivatedAbilityDefinition,
        game_object::Target,
    };

    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let source = card_of(&s, ogre);
    let creature = TargetRequirement::one(TargetSpec::creature());
    s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: [
            creature.clone(),
            TargetRequirement {
                relation: Some(TargetRelation::DistinctFromEarlier),
                ..creature
            },
        ]
        .into_iter()
        .map(|requirement| Effect::TargetClause {
            requirement: Box::new(requirement),
            effects: vec![],
        })
        .collect(),
        ..Default::default()
    }];

    activate(&mut s, ogre, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(offered_targets(&s), [Target::Permanent(giant)]);
}

#[test]
fn hand_activation_can_discard_its_source_to_pay_a_matching_cost() {
    use crate::support::{
        inspect::{now, zone_of},
        play::{activate_card, select_card, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            ability::Effect,
            card::{ActivatedAbilityDefinition, ActivationZone},
            game_object::PlayerId,
            predicate::CardPredicate,
            stack_object::StackObject,
        },
    };

    let mut s = five_color_unfunded_setup(&["Danitha, Sword of Hope"]);
    let source = force_new_card_in_hand(&mut s, 0, "Danitha, Sword of Hope");
    force_new_card_in_hand(&mut s, 0, "Plains");
    s.game_mut().state[source].activated_abilities = vec![ActivatedAbilityDefinition {
        zone: ActivationZone::Hand,
        costs: vec![managym::state::ability::PaymentCost::DiscardMatching(
            Box::new(CardPredicate {
                supertype: Some("legendary".into()),
                ..Default::default()
            }),
        )],
        effects: vec![Effect::draw_cards(1.into())],
        ..Default::default()
    }];

    activate_card(&mut s, source, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert_eq!(
        s.action_space().actions,
        [Action::SelectCard {
            player: PlayerId(0),
            object: source,
        }]
    );
    select_card(&mut s, source);
    let [StackObject::ActivatedAbility(ability)] = s.game().state.stack_objects.as_slice() else {
        panic!("expected the paid activation");
    };
    assert_eq!(ability.source_object, now(&s, source));
    assert_eq!(zone_of(&s, source), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(s.game().state.turn.history[0].cards_drawn, 1);
}

#[test]
fn cr_602_1a_activation_pays_two_mana_and_taps_before_resolution() {
    use crate::support::{
        inspect::{card_of, tapped},
        play::{activate, offers_ability, settle},
    };
    use managym::state::{ability::Effect, card::ActivatedAbilityDefinition, mana::ManaCost};

    let mut s = five_color_unfunded_setup(&["Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let object = card_of(&s, artifact);
    let object = &mut s.game_mut().state[object];
    object.mana_abilities.clear();
    object.activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{2}"),
        costs: vec![PaymentCost::source(How::Tapped)],
        effects: vec![Effect::gain_life(1)],
        ..Default::default()
    }];
    s.set_player_mana_pool(0, "U");
    assert!(!offers_ability(&mut s, artifact, 0));
    s.set_player_mana_pool(0, "UU");
    assert!(offers_ability(&mut s, artifact, 0));
    activate(&mut s, artifact, 0);
    assert!(tapped(&s, artifact));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.assert_life(0, 20);

    s.set_player_mana_pool(0, "CC");
    assert!(!offers_ability(&mut s, artifact, 0));
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_115_1a_a_cycling_trigger_targets_independently_of_its_sorcery() {
    use crate::support::{
        game::{five_color_setup, move_to_hand},
        inspect::{top_spell, zone_of},
        play::{activate_card, cast_card, resolve_top, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{
            ability::{Ability, Effect, ObjectSelector, PaymentCost, TargetSpec, TriggerCondition},
            card::{ActivatedAbilityDefinition, ActivationZone},
            effect::Modification,
            game_object::Target,
            mana::ManaCost,
            zone::ZoneType,
        },
    };
    let mut s = five_color_setup(&["Day of Judgment", "Bear Cub"]);
    let sorcery = move_to_hand(&mut s, "Day of Judgment");
    let definition = &mut s.game_mut().state[sorcery];
    definition.spell_effects = vec![Effect::draw_cards(2.into())].into();
    definition
        .activated_abilities
        .push(ActivatedAbilityDefinition {
            zone: ActivationZone::Hand,
            costs: vec![PaymentCost::source(managym::state::payment::How::Discarded)],
            cycling: true,
            mana_cost: ManaCost::parse("{2}"),
            effects: vec![Effect::draw_cards(1.into())],
            ..Default::default()
        });
    definition.abilities.push(Ability::Triggered {
        condition: TriggerCondition::YouCycleThis,
        intervening_if: None,
        program: vec![Effect::until_end_of_turn(
            ObjectSelector::target(TargetSpec::creature()),
            Modification::pump(-1, -1),
        )]
        .into(),
    });
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let mut cast = s.clone();
    cast_card(&mut cast, sorcery);
    spend_colorless(&mut cast);
    assert!(top_spell(&cast).answers.chosen.is_empty());

    activate_card(&mut s, sorcery, 0);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, sorcery), Some(ZoneType::Graveyard));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(bear)));
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(s.game().characteristics(bear).pt(), (1, 1));
    s.assert_zone_size(0, ZoneType::Hand, 0);
    resolve_top(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 1);
}

/// CR 602.5b — a use restriction follows the ability, not its position among
/// the object's abilities.
#[test]
fn cr_602_5b_once_each_turn_survives_an_earlier_grant_ending() {
    use crate::support::play::{activate, offers_ability, settle};
    use managym::state::{
        ability::Effect,
        card::{ActivatedAbilityDefinition, ActivationRestrictions},
        effect::{Affected, EffectDuration, Modification},
        game_object::PlayerId,
        permanent::CounterKind,
    };

    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Charge, 1);
    let gain = |life: i32| {
        Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
            effects: vec![Effect::gain_life(life)],
            restrictions: ActivationRestrictions::once_each_turn(),
            ..Default::default()
        }))
    };
    // The earlier grant lasts only while the Ogre has a charge counter.
    let affected = s.game().state.permanents[ogre].as_ref().unwrap().object;
    s.game_mut().apply_continuous(
        None,
        PlayerId(0),
        [Affected::Object(affected)],
        gain(1),
        EffectDuration::WhileAffectedHasCounter(CounterKind::Charge),
    );
    until_end_of_turn(&mut s, ogre, gain(2));

    assert!(offers_ability(&mut s, ogre, 1));
    activate(&mut s, ogre, 1);
    settle(&mut s);
    s.assert_life(0, 22);
    set_counters(&mut s, ogre, CounterKind::Charge, 0);

    assert!(
        !offers_ability(&mut s, ogre, 0),
        "the used ability is spent"
    );
    until_end_of_turn(&mut s, ogre, gain(3));
    assert!(offers_ability(&mut s, ogre, 1), "a new ability is unused");
}

/// CR 602.5b, 702.177a — a once-per-object mark also follows its ability.
#[test]
fn cr_602_5b_once_per_object_limits_survive_an_earlier_grant_ending() {
    use crate::support::play::{activate, offers_ability, settle};
    use managym::state::{
        ability::Effect,
        card::{ActivatedAbilityDefinition, ActivationRestrictions},
        effect::{Affected, EffectDuration, Modification},
        game_object::PlayerId,
        permanent::CounterKind,
    };

    for (exhaust, once_only) in [(true, false), (false, true)] {
        let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        set_counters(&mut s, ogre, CounterKind::Charge, 1);
        let gain = |life: i32| {
            Modification::GrantActivated(Box::new(ActivatedAbilityDefinition {
                effects: vec![Effect::gain_life(life)],
                restrictions: ActivationRestrictions {
                    exhaust,
                    once_only,
                    ..Default::default()
                },
                ..Default::default()
            }))
        };
        let affected = s.game().state.permanents[ogre].as_ref().unwrap().object;
        s.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [Affected::Object(affected)],
            gain(1),
            EffectDuration::WhileAffectedHasCounter(CounterKind::Charge),
        );
        until_end_of_turn(&mut s, ogre, gain(2));
        activate(&mut s, ogre, 1);
        settle(&mut s);
        set_counters(&mut s, ogre, CounterKind::Charge, 0);
        assert!(!offers_ability(&mut s, ogre, 0), "still spent");
    }
}
