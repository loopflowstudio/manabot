use managym::state::ability::Actor;
use managym::state::ability::TriggerCondition;
use managym::state::ability::TurnStep;
use managym::state::ability::{Program, TriggerRuleBody};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::{
        trigger::{PendingTrigger, TriggerId},
        turn::StepKind,
    },
    state::{
        ability::Modes,
        card::Keyword,
        game_object::{AbilitySource, ObjectId, ObjectLookupError, PermanentId, PlayerId, Target},
        zone::ZoneType,
    },
};

use crate::support::game::*;
use crate::support::inspect::{card_of, counters, now, owned_card, permanent_of, tapped, zone_of};
use crate::support::play::{
    bolt, cast, cast_card, cast_clone_as, choose, earthbend_forest, pass_until, resolve_top, settle,
};

/// CR 603.7c, 700.4: the watcher still fires if the same permanent becomes
/// a noncreature before it goes from the battlefield to the graveyard.
#[test]
fn cr_603_7c_earthbend_returns_land_that_stopped_being_a_creature() {
    let mut s = five_color_setup(&["Badgermole Cub", "Imprisoned in the Moon", "Meteor Sword"]);
    let forest = earthbend_forest(&mut s);
    let original = card_of(&s, forest);

    cast(&mut s, "Imprisoned in the Moon");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    assert!(!s.game().characteristics(forest).is_creature());
    assert_eq!(s.game().permanent_object(forest), Some(original));

    s.set_player_mana_pool(0, "7");
    cast(&mut s, "Meteor Sword");
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(forest)));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, original), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.stack_objects.len(), 1, "earthbend return");
    assert!(s.game().state.delayed_triggers.is_empty());

    settle(&mut s);
    let returned = permanent_of(&s, original).expect("earthbend returns the Forest");
    assert_ne!(returned, forest);
    assert!(tapped(&s, returned));
    assert_eq!(counters(&s, returned), 0);
}

#[test]
fn cr_603_7c_earthbend_watcher_expires_when_the_land_returns_to_hand() {
    let mut s = five_color_setup(&["Badgermole Cub", "Unsummon"]);
    let forest = earthbend_forest(&mut s);
    let original = card_of(&s, forest);
    cast(&mut s, "Unsummon");
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    let in_hand = now(&s, original);
    assert_eq!(s.game().state.zones.zone_of(in_hand), Some(ZoneType::Hand));
    assert!(s.game().state.delayed_triggers.is_empty());

    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == in_hand),
    );
    assert!(permanent_of(&s, in_hand).is_some());
    let graveyard = move_card(&mut s, in_hand, ZoneType::Graveyard);
    s.pass_priority();
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(
        s.game().state.zones.zone_of(graveyard),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn cr_603_7c_earthbend_returns_land_that_lost_its_abilities() {
    let mut s = five_color_setup(&["Badgermole Cub", "Honest Work", "Lightning Bolt"]);
    let forest = earthbend_forest(&mut s);
    let original = card_of(&s, forest);
    assert!(s
        .game()
        .characteristics(forest)
        .keywords
        .has(Keyword::Haste));

    s.advance_to_active_step(1, StepKind::Main);
    s.set_player_mana_pool(1, "U");
    let aura = move_from_library(&mut s, 1, "Honest Work", ZoneType::Hand);
    cast_card(&mut s, aura);
    assert!(s.choose_target(Target::Permanent(forest)));
    settle(&mut s);
    let merchant = s.game().characteristics(forest);
    assert_eq!(merchant.name, "Humble Merchant");
    assert!(!merchant.keywords.has(Keyword::Haste));
    assert_eq!(counters(&s, forest), 0);
    assert_eq!(s.game().state.delayed_triggers.len(), 1);
    s.pass_priority();
    bolt(&mut s, forest);
    assert_eq!(zone_of(&s, original), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.stack_objects.len(), 1, "earthbend return");
    settle(&mut s);
    let returned = permanent_of(&s, original).expect("earthbend returns the Forest after death");
    assert_ne!(returned, forest);
    assert!(tapped(&s, returned));
    let characteristics = s.game().characteristics(returned);
    assert_eq!(characteristics.name, "Forest");
    assert!(!characteristics.is_animated);
}

fn put_owned_card_on_battlefield(s: &mut Scenario, player: usize, name: &str) -> PermanentId {
    let object_id = owned_card(s, player, name);
    let game = s.game_mut();
    let object_id = game.move_object(object_id, ZoneType::Battlefield);
    // Drain events and triggers so the engine doesn't process ETB triggers from setup
    game.state.pending_events.clear();
    game.state.pending_triggers.clear();
    game.state.observation_events.clear();
    game.state
        .permanent_of(object_id)
        .expect("permanent should exist after move_object")
}

fn count_cards_named(s: &Scenario, player: usize, zone: ZoneType, name: &str) -> usize {
    s.game()
        .state
        .zones
        .zone_objects(zone, PlayerId(player))
        .iter()
        .filter(|object_id| s.game().state[*object_id].name == name)
        .count()
}

fn cast_manowar_and_reach_target_choice(s: &mut Scenario) {
    let islands: Vec<ObjectId> = s
        .game()
        .state
        .latest_objects()
        .filter(|(_, object)| object.owner == PlayerId(0) && object.name == "Island")
        .map(|(idx, _)| idx)
        .take(3)
        .collect();
    assert_eq!(islands.len(), 3, "expected at least three Islands in deck");
    for island in islands {
        s.game_mut()
            .state
            .place_object(island, PlayerId(0), ZoneType::Hand);
    }
    let manowar = owned_card(s, 0, "Man-o'-War");
    s.game_mut()
        .state
        .place_object(manowar, PlayerId(0), ZoneType::Hand);

    for land_drop in 0..3 {
        s.advance_to_active_step(0, StepKind::Main);
        assert!(s.take_action_by_type(managym::agent::action::ActionType::PriorityPlayLand));
        if land_drop < 2 {
            s.pass_priority();
            s.pass_priority();
        }
    }

    assert!(s.take_action_by_type(managym::agent::action::ActionType::PriorityCastSpell));
    s.pass_priority();
    s.pass_priority();

    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
}

/// CR 603.6a — Man-o'-War's ETB trigger returns a targeted creature to hand.
#[test]
fn cr_603_6a_manowar_etb_returns_target_creature() {
    let mut s = Scenario::new(deck_of("Island", "Man-o'-War"), deck(&[("Island", 40)]), 81);
    cast_manowar_and_reach_target_choice(&mut s);

    let hand_before = count_cards_named(&s, 0, ZoneType::Hand, "Man-o'-War");
    s.choose_target_named("Man-o'-War");
    s.pass_priority();
    s.pass_priority();

    assert!(s.battlefield_permanents_named(0, "Man-o'-War").is_empty());
    assert_eq!(
        count_cards_named(&s, 0, ZoneType::Hand, "Man-o'-War"),
        hand_before + 1
    );
}

/// CR 603.3, 117.3d — Trigger goes on the stack and players receive priority before it resolves.
#[test]
fn cr_603_3_trigger_uses_stack_and_response_window() {
    let mut s = Scenario::new(deck_of("Island", "Man-o'-War"), deck(&[("Island", 40)]), 82);
    cast_manowar_and_reach_target_choice(&mut s);

    s.choose_target_named("Man-o'-War");

    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));

    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

/// CR 603.3b — Pending triggers are ordered APNAP when put on the stack.
#[test]
fn cr_603_3b_pending_triggers_flush_in_apnap_order() {
    let mut s = Scenario::new(
        deck_of("Island", "Man-o'-War"),
        deck_of("Island", "Man-o'-War"),
        83,
    );
    let _target = put_owned_card_on_battlefield(&mut s, 0, "Man-o'-War");

    let p0_source = owned_card(&s, 0, "Man-o'-War");
    let p1_source = owned_card(&s, 1, "Man-o'-War");
    s.game_mut().state.pending_triggers = vec![
        PendingTrigger::new(
            TriggerId(0),
            PlayerId(1),
            AbilitySource::new(p1_source, None),
            0,
        ),
        PendingTrigger::new(
            TriggerId(1),
            PlayerId(0),
            AbilitySource::new(p0_source, None),
            0,
        ),
    ];

    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));

    s.advance_default_action();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
}

/// CR 608.2b — If a triggered ability's target becomes illegal, it does nothing.
#[test]
fn cr_608_2b_trigger_with_illegal_target_does_nothing() {
    let mut s = Scenario::new(deck_of("Island", "Man-o'-War"), deck(&[("Island", 40)]), 84);
    cast_manowar_and_reach_target_choice(&mut s);

    let hand_before = count_cards_named(&s, 0, ZoneType::Hand, "Man-o'-War");
    s.choose_target_named("Man-o'-War");

    let target = s
        .battlefield_permanents_named(0, "Man-o'-War")
        .into_iter()
        .next()
        .expect("man-o'-war should be on battlefield");
    s.game_mut().state.permanents[target]
        .as_mut()
        .expect("target permanent should still exist")
        .damage = 2;

    s.pass_priority();
    s.pass_priority();

    assert!(s.battlefield_permanents_named(0, "Man-o'-War").is_empty());
    assert_eq!(
        count_cards_named(&s, 0, ZoneType::Hand, "Man-o'-War"),
        hand_before
    );
    assert_eq!(
        count_cards_named(&s, 0, ZoneType::Graveyard, "Man-o'-War"),
        1
    );
}

/// CR 400.7, 608.2b — leaving and returning does not make the new object the
/// target of an ability that selected the old object.
#[test]
fn cr_400_7_manowar_target_does_not_follow_reentered_card() {
    let mut s = Scenario::new(
        deck_of("Island", "Man-o'-War"),
        deck(&[("Island", 40)]),
        400_704,
    );
    cast_manowar_and_reach_target_choice(&mut s);
    s.choose_target_named("Man-o'-War");

    let old_permanent = s.battlefield_permanents_named(0, "Man-o'-War")[0];
    let object = s.game().state.permanents[old_permanent]
        .as_ref()
        .expect("old permanent")
        .object;
    let old_ref = s
        .game()
        .state
        .live(now(&s, object))
        .expect("old object ref");

    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    // Ignore the new object's own ETB trigger; this scenario is specifically
    // resolving the already-stacked trigger that targeted the old object.
    s.game_mut().state.pending_triggers.clear();
    let new_ref = s
        .game()
        .state
        .live(now(&s, object))
        .expect("new object ref");
    let new_permanent = permanent_of(&s, object).expect("new permanent");

    assert_ne!(old_ref, new_ref);
    assert_eq!(
        s.game().state.card_id(old_ref),
        s.game().state.card_id(new_ref)
    );
    assert_eq!(
        s.game().lookup_current_permanent(old_ref),
        Err(ObjectLookupError::Stale)
    );

    s.pass_priority();
    s.pass_priority();

    assert_eq!(
        permanent_of(&s, object),
        Some(new_permanent),
        "the new incarnation must remain on the battlefield"
    );
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
}

/// CR 117.5, 704.3, 603.3 — SBAs are checked before pending triggers are flushed.
#[test]
fn cr_603_trigger_flush_happens_after_sba_check() {
    let mut s = Scenario::new(deck_of("Island", "Man-o'-War"), deck(&[("Island", 40)]), 85);

    let dying_permanent = put_owned_card_on_battlefield(&mut s, 0, "Man-o'-War");
    s.game_mut().state.permanents[dying_permanent]
        .as_mut()
        .expect("dying permanent should exist")
        .damage = 2;

    let source = owned_card(&s, 0, "Man-o'-War");
    s.game_mut()
        .state
        .pending_triggers
        .push(PendingTrigger::new(
            TriggerId(0),
            PlayerId(0),
            AbilitySource::new(source, None),
            0,
        ));

    s.pass_priority();

    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
    assert_eq!(
        count_cards_named(&s, 0, ZoneType::Graveyard, "Man-o'-War"),
        1
    );
}

/// CR 700.2a, 603.3c: a triggered ability's mode that needs two targets is
/// not offered while only one legal target exists.
#[test]
fn trigger_mode_needs_as_many_legal_targets_as_its_clause_minimum() {
    use crate::support::{inspect::card_of, play::cast};
    use managym::{
        agent::action::Action,
        state::{
            ability::{Ability, Actor, Effect, TargetRequirement, TargetSpec, TriggerCondition},
            player::ManaPayment,
            predicate::CardPredicate,
        },
    };
    let modes = |s: &Scenario| {
        let mut s = s.clone();
        cast(&mut s, "Llanowar Elves");
        let offered: Vec<usize> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|a| match a {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .collect();
        offered
    };
    let mut s = five_color_setup(&["Hill Giant", "Gray Ogre", "Llanowar Elves"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let object = card_of(&s, giant);
    s.game_mut().state[object].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
        intervening_if: None,
        program: Program::Modes(Modes {
            modes: vec![
                vec![Effect::TargetClause {
                    requirement: Box::new(TargetRequirement {
                        min: 2,
                        max: 2,
                        ..TargetRequirement::one(TargetSpec::creature_opponent_controls())
                    }),
                    effects: Vec::new(),
                }],
                vec![Effect::gain_life(1)],
            ],
            min: 0,
            up_to: None,
            unchosen: false,
            unchosen_this_turn: false,
            allow_repeat: false,
            when_kicked: None,
            costs: Vec::new(),
        }),
    }];
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(modes(&s), [1], "one opposing creature, two targets");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    assert_eq!(modes(&s), [0, 1]);
}

/// CR 700.2b, 603.4: a printed modal trigger resolves its chosen mode as that
/// printed ability. It keeps its intervening "if", rechecked on resolution,
/// and its stack row describes the printed ability, not a delayed one.
#[test]
fn chosen_mode_trigger_keeps_its_printed_ability_and_intervening_if() {
    use crate::support::{
        game::move_card,
        inspect::card_of,
        play::{cast, choose_mode, resolve_top},
    };
    use managym::{
        agent::observation::Observation,
        state::{
            ability::{Ability, Actor, Condition, Effect, ObjectSelector, TriggerCondition},
            player::ManaPayment,
            predicate::CardPredicate,
        },
    };
    let mut s = five_color_setup(&["Hill Giant", "Gray Ogre", "Llanowar Elves"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let object = card_of(&s, giant);
    s.game_mut().state[object].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::casts(Actor::You, CardPredicate::creature()),
        intervening_if: Some(Condition::at_least(
            ObjectSelector::each_you_control(CardPredicate::creature()).count(),
            2,
        )),
        program: Program::Modes(Modes {
            modes: vec![vec![Effect::gain_life(1)], vec![Effect::gain_life(2)]],
            min: 0,
            up_to: None,
            unchosen: false,
            unchosen_this_turn: false,
            allow_repeat: false,
            when_kicked: None,
            costs: Vec::new(),
        }),
    }];
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    cast(&mut s, "Llanowar Elves");
    choose_mode(&mut s, 1);
    assert_eq!(
        s.game().state.stack_objects.len(),
        2,
        "Elves and the trigger"
    );
    let descriptions: Vec<String> = Observation::for_player(s.game(), PlayerId(0))
        .stack_objects
        .iter()
        .filter_map(|row| row.description.clone())
        .collect();
    let [description] = descriptions.as_slice() else {
        panic!("one described ability: {descriptions:?}");
    };
    assert!(description.contains("Hill Giant"), "{description}");
    assert!(!description.contains("delayed ability"), "{description}");
    assert!(description.contains("gain 2 life"), "{description}");
    assert!(!description.contains("gain 1 life"), "{description}");
    let modes: Vec<Option<usize>> = Observation::for_player(s.game(), PlayerId(0))
        .stack_objects
        .iter()
        .filter(|row| row.description.is_some())
        .map(|row| row.chosen_mode)
        .collect();
    assert_eq!(modes, vec![Some(1)], "the stack row names the chosen mode");
    let spell = s.game().state.stack_objects[0].id();
    let life = s.life(0);

    let mut kept = s.clone();
    resolve_top(&mut kept);
    assert_eq!(kept.life(0), life + 2, "the chosen mode");

    move_card(&mut s, ogre_card, ZoneType::Graveyard);
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(s.game().state.stack_objects[0].id(), spell);
    assert_eq!(
        s.life(0),
        life,
        "one creature left: the intervening if fails"
    );
}

#[test]
fn granted_targeted_trigger_spends_on_firing_even_if_it_does_not_resolve() {
    use crate::support::{
        inspect::{card_of, counters, offered_targets},
        play::settle,
    };
    use managym::{
        agent::observation::Observation,
        cards::{content_pack::default_content_pack, tokens::rules_tokens},
        state::{
            ability::{
                Ability, Actor, Condition, Effect, ObjectSelector, TargetRequirement, TargetSpec,
                TriggerCondition, TurnStep,
            },
            effect::Modification,
            game_object::Target,
            permanent::CounterKind,
            predicate::CardPredicate,
        },
    };

    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant"]);
    let source = s.force_permanent_on_battlefield(0, "Hill Giant");
    let other = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let condition = Condition::at_least(
        ObjectSelector::each_you_control(CardPredicate::creature()).count(),
        2,
    );
    let effects = vec![Effect::TargetClause {
        requirement: Box::new(TargetRequirement::one(
            TargetSpec::creature_opponent_controls(),
        )),
        effects: vec![Effect::OnNthResolutionThisTurn {
            n: 1,
            effect: Box::new(Effect::put_counters(
                ObjectSelector::target(TargetSpec::creature_opponent_controls()),
                CounterKind::PlusOnePlusOne,
                1,
            )),
        }],
    }];
    until_end_of_turn(
        &mut s,
        source,
        Modification::GrantTriggered(Box::new(Ability::Triggered {
            condition: TriggerCondition::OnceEachTurn {
                condition: Box::new(TriggerCondition::beginning_of(TurnStep::End, Actor::You)),
            },
            intervening_if: Some(condition.clone()),
            program: effects.clone().into(),
        })),
    );
    let expected_program = rules_tokens(
        &TriggerRuleBody {
            intervening_if: Some(condition),
            program: effects.into(),
        },
        default_content_pack(),
    )
    .unwrap();
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(offered_targets(&s), vec![Target::Permanent(target)]);
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let placing = obs.continuation.iter().find(|f| f.kind == 8).unwrap();
    assert_eq!(placing.program, expected_program);
    assert!(s.choose_target(Target::Permanent(target)));
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let stacked = obs.continuation.iter().find(|f| f.kind == 3).unwrap();
    assert_eq!(stacked.program, expected_program);
    let managym::state::stack_object::StackObject::TriggeredAbility(trigger) =
        &s.game().state.stack_objects[0]
    else {
        panic!("expected the granted trigger");
    };
    let key = trigger.ability_key().unwrap();
    assert_eq!(
        s.game().state.turn.ability_uses_this_turn.get(&key),
        Some(1)
    );
    let mut held = s.clone();
    settle(&mut held);
    assert_eq!(counters(&held, target), 1);
    assert_eq!(
        held.game()
            .state
            .turn
            .ability_resolutions_this_turn
            .get(&key)
            .unwrap(),
        1
    );

    let other = card_of(&s, other);
    move_card(&mut s, other, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(counters(&s, target), 0);
    assert_eq!(
        s.game().state.turn.ability_uses_this_turn.get(&key),
        Some(1)
    );
    assert!(s.game().state.turn.ability_resolutions_this_turn.is_empty());
}

#[test]
fn delayed_modal_trigger_places_and_projects_its_chosen_mode_and_target() {
    use crate::support::{
        inspect::{card_of, counters, offered_targets},
        play::{choose_mode, settle},
    };
    use managym::{
        agent::observation::Observation,
        flow::trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent},
        state::{
            ability::{
                DelayedExpiry, DelayedFrequency, Effect, ObjectSelector, TargetRequirement,
                TargetSpec,
            },
            game_object::Target,
            permanent::CounterKind,
        },
    };

    let mut s = five_color_setup(&["Gray Ogre"]);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let object = card_of(&s, source);
    s.game_mut().state.delayed_triggers.push(DelayedTrigger {
        departed: None,
        event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::End,
            Actor::You,
        ))),
        controller: PlayerId(0),
        source_identity: AbilitySource::new(object, Some(object)),
        remembered: Vec::new(),
        effects: DelayedEffects::new(Program::Modes(Modes {
            modes: vec![
                vec![Effect::gain_life(1)],
                vec![
                    Effect::TargetClause {
                        requirement: Box::new(TargetRequirement::one(
                            TargetSpec::creature_opponent_controls(),
                        )),
                        effects: vec![Effect::put_counters(
                            ObjectSelector::target(TargetSpec::creature_opponent_controls()),
                            CounterKind::PlusOnePlusOne,
                            1,
                        )],
                    },
                    Effect::gain_life(2),
                ],
            ],
            min: 0,
            up_to: None,
            unchosen: false,
            unchosen_this_turn: false,
            allow_repeat: false,
            when_kicked: None,
            costs: Vec::new(),
        })),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::ThisTurn,
        x: 0,
    });
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.game().state.stack_objects.is_empty());
    choose_mode(&mut s, 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(offered_targets(&s), vec![Target::Permanent(target)]);
    assert!(s.choose_target(Target::Permanent(target)));
    let obs = Observation::for_player(s.game(), PlayerId(0));
    let row = obs.stack_objects.last().expect("the delayed trigger");
    assert_eq!(row.chosen_mode, Some(1));
    let frame = obs.continuation.iter().find(|f| f.kind == 3).unwrap();
    assert_eq!(frame.mode, Some(1));
    let text = frame.program_description.as_deref().unwrap();
    assert!(text.contains("gain 2 life"), "{text}");
    assert!(!text.contains("gain 1 life"), "{text}");
    let life = s.life(0);
    let mut departed = s.clone();
    let target_card = card_of(&departed, target);
    move_card(&mut departed, target_card, ZoneType::Graveyard);
    settle(&mut departed);
    departed.assert_life(0, life);

    settle(&mut s);
    s.assert_life(0, life + 2);
    assert_eq!(counters(&s, target), 1);
}

#[test]
fn catalog_placement_choices_belong_to_the_program_on_the_stack() {
    use managym::cards::content_pack::default_content_pack;
    use serde_json::Value;

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Placement {
        Spell,
        Trigger,
        Stack,
        Resolution,
    }
    use Placement::{Resolution, Spell, Stack, Trigger};

    fn check_program_field(value: &Value, field: &str, program: Placement, name: &str) {
        for (key, child) in value.as_object().expect("program fields") {
            check(child, if key == field { program } else { Resolution }, name);
        }
    }

    // Walk the serialized rules so buried grants and trigger creators begin
    // their own programs, even inside a resolution-only instruction.
    fn check(value: &Value, program: Placement, name: &str) {
        match value {
            Value::Array(items) => {
                for item in items {
                    check(item, program, name);
                }
            }
            Value::Object(fields) => {
                assert!(
                    program != Resolution
                        || !fields.get("TargetClause").is_some_and(Value::is_object),
                    "{name}: TargetClause must be a direct instruction after mode selection"
                );
                for (field, child) in fields {
                    match field.as_str() {
                        "Triggered" | "WhenYouDo" | "CreateDelayedTrigger" => {
                            check_program_field(child, "effects", Trigger, name);
                        }
                        "spell_effects" => check(child, Spell, name),
                        "Modes" if matches!(program, Trigger | Spell) => {
                            check_program_field(child, "modes", Stack, name);
                        }
                        "activated_abilities" => {
                            for ability in child.as_array().expect("activated abilities") {
                                check_program_field(ability, "effects", Stack, name);
                            }
                        }
                        "GrantActivated" | "AttachedHas" => {
                            check_program_field(child, "effects", Stack, name);
                        }
                        _ => check(child, Resolution, name),
                    }
                }
            }
            _ => {}
        }
    }

    for card in default_content_pack().definitions() {
        check(
            &serde_json::to_value(card).unwrap(),
            Resolution,
            card.registry_name(),
        );
    }
}

/// Ordinary `Per::Batch` attack triggers bind their matching attackers onto
/// `ObjectSelector::Remembered`, and `DelayedEvent::Whenever` matches any
/// `TriggerCondition` through the same shared matcher.
#[test]
fn batch_attack_trigger_binds_remembered_and_delayed_whenever_uses_shared_matcher() {
    use crate::support::{
        inspect::card_of,
        play::{choose, settle},
    };
    use managym::{
        agent::action::Action,
        flow::{
            combat::AttackTarget,
            trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent},
        },
        state::{
            ability::{
                Ability, Actor, AttackSize, AttackedKind, DelayedExpiry, DelayedFrequency, Effect,
                ObjectSelector, Per, TriggerCondition, TriggerSubject,
            },
            effect::Modification,
            predicate::CardPredicate,
        },
    };
    let mut s = five_color_setup(&["Gray Ogre", "Hill Giant", "Ajani, Caller of the Pride"]);
    let watcher = s.force_permanent_on_battlefield(0, "Hill Giant");
    let watcher_obj = card_of(&s, watcher);
    let ogre_a = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_b = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre_a);
    clear_summoning_sickness(&mut s, ogre_b);
    let opp_pw = s.force_permanent_on_battlefield(1, "Ajani, Caller of the Pride");
    set_counters(
        &mut s,
        opp_pw,
        managym::state::permanent::CounterKind::Loyalty,
        4,
    );
    let opp_pw_obj = card_of(&s, opp_pw);

    // Printed Per::Batch attack trigger reading Remembered buffs only player-attackers.
    s.game_mut().state[watcher_obj].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::Attacks {
            subject: TriggerSubject::any(CardPredicate::creature()),
            per: Per::Batch,
            attackers: AttackSize::Any,
            attacked: Actor::Opponent,
            attacked_kind: AttackedKind::Player,
            nth: None,
        },
        intervening_if: None,
        program: vec![Effect::until_end_of_turn(
            ObjectSelector::Remembered,
            Modification::pump(1, 0),
        )]
        .into(),
    }];
    // Delayed Whenever trigger matching an opponent's planeswalker attack via TriggerCondition.
    s.game_mut().state.delayed_triggers.push(DelayedTrigger {
        departed: None,
        event: DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::Attacks {
            subject: TriggerSubject::any(CardPredicate::creature()),
            per: Per::Object,
            attackers: AttackSize::Any,
            attacked: Actor::Opponent,
            attacked_kind: AttackedKind::Any,
            nth: None,
        })),
        controller: PlayerId(0),
        source_identity: AbilitySource::new(watcher_obj, Some(watcher_obj)),
        remembered: Vec::new(),
        effects: DelayedEffects::new(vec![Effect::until_end_of_turn(
            ObjectSelector::Triggering,
            Modification::pump(0, 2),
        )]),
        frequency: DelayedFrequency::EachMatch,
        expiry: DelayedExpiry::ThisTurn,
        x: 0,
    });

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
        let offered = match s.action_space().actions[0] {
            Action::DeclareAttacker { permanent, .. } => permanent,
            _ => unreachable!(),
        };
        if offered == ogre_a {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Player(_)), .. } if *permanent == ogre_a),
            );
        } else if offered == ogre_b {
            choose(
                &mut s,
                |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == ogre_b && *obj == opp_pw_obj),
            );
        } else {
            choose(&mut s, |a| {
                matches!(a, Action::DeclareAttacker { attack: None, .. })
            });
        }
    }
    settle(&mut s);
    // ogre_a attacked the opponent: +1/+0 from printed batch Remembered AND +0/+2 from delayed Whenever.
    assert_eq!(s.game().characteristics(ogre_a).pt(), (3, 4));
    // ogre_b attacked the planeswalker: NOT in printed batch Remembered, YES in delayed Whenever (+0/+2).
    assert_eq!(s.game().characteristics(ogre_b).pt(), (2, 4));
}

/// An attack trigger with an "up to one target" clause and no chosen target
/// must not fall back to the attacking creature for object verbs, player
/// readings, or target conditions.
#[test]
fn attack_trigger_with_no_chosen_target_does_not_fall_back_to_attacker() {
    use crate::support::{
        inspect::card_of,
        play::{attack_with, pass_until, settle},
    };
    use managym::{
        agent::action::ActionType,
        state::{
            ability::{
                Ability, Condition, Effect, ObjectSelector, Per, PlayerSelector, TargetRequirement,
                TargetSpec, TriggerCondition, TriggerSubject,
            },
            predicate::CardPredicate,
        },
    };

    for with_opponent_creature in [false, true] {
        let mut s = five_color_setup(&["Hill Giant", "Gray Ogre"]);
        let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
        let giant_card = card_of(&s, giant);
        let spec = TargetSpec::creature_opponent_controls();
        s.game_mut().state[giant_card].abilities = vec![Ability::Triggered {
            condition: TriggerCondition::attacks(TriggerSubject::This, Per::Object),
            intervening_if: None,
            program: vec![Effect::TargetClause {
                requirement: Box::new(TargetRequirement::up_to(1, spec.clone())),
                effects: vec![
                    Effect::If {
                        condition: Box::new(Condition::target_matches(CardPredicate::creature())),
                        then: vec![Effect::gain_life(4)],
                        otherwise: vec![],
                    },
                    Effect::deal_damage(
                        3,
                        ObjectSelector::Players(PlayerSelector::TargetController),
                    ),
                    Effect::exile(ObjectSelector::target(spec)),
                ],
            }]
            .into(),
        }];
        let ogre = with_opponent_creature.then(|| s.force_permanent_on_battlefield(1, "Gray Ogre"));
        clear_summoning_sickness(&mut s, giant);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, giant);
        if with_opponent_creature {
            pass_until(&mut s, ActionSpaceKind::ChooseTarget);
            assert!(s.take_action_by_type(ActionType::DeclineChoice));
        }
        settle(&mut s);

        assert_eq!(s.battlefield_permanents_named(0, "Hill Giant"), vec![giant]);
        s.assert_life(0, 20);
        s.assert_life(1, 20);
        s.assert_zone_size(0, ZoneType::Exile, 0);
        s.assert_zone_size(1, ZoneType::Exile, 0);
        if let Some(ogre) = ogre {
            assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre"), vec![ogre]);
        }
    }
}

#[test]
fn blight_priest_and_conqueror_chain_until_opponent_loses() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle, target_opponent},
    };

    let mut s = five_color_setup(&[
        "Bloodthirsty Conqueror",
        "Marauding Blight-Priest",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Bloodthirsty Conqueror");
    s.force_permanent_on_battlefield(0, "Marauding Blight-Priest");
    s.game_mut().state.players[1].life = 6;
    cast(&mut s, "Lightning Bolt");
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(s.game().winner_index(), Some(0));
    s.assert_life(1, 0);
    s.assert_life(0, 25);
}

#[test]
fn driver_of_the_dead_can_target_a_creature_that_died_alongside_it() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, pass_until, settle, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Driver of the Dead", "Diregraf Ghoul", "Day of Judgment"]);
    s.game_mut().skip_trivial = false;
    let driver = s.force_permanent_on_battlefield(0, "Driver of the Dead");
    let ghoul = s.force_permanent_on_battlefield(0, "Diregraf Ghoul");
    let driver_card = card_of(&s, driver);
    let ghoul_card = card_of(&s, ghoul);
    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert_eq!(zone_of(&s, driver_card), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ghoul_card), Some(ZoneType::Graveyard));
    assert!(
        s.choose_target(Target::GraveyardCard(crate::support::inspect::now(
            &s, ghoul_card
        )))
    );
    settle(&mut s);
    assert_eq!(zone_of(&s, ghoul_card), Some(ZoneType::Battlefield));
}

#[test]
fn doubling_season_doubles_a_familiars_return_with_revival_counters() {
    use crate::support::{
        game::{five_color_setup, move_card, set_counters},
        inspect::{card_of, counters_of, permanent_of},
        play::{resolve_until_priority, settle},
    };
    use managym::{
        flow::turn::StepKind,
        state::{permanent::CounterKind::Revival, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Nine-Lives Familiar", "Doubling Season"]);
    s.force_permanent_on_battlefield(0, "Doubling Season");
    let familiar = s.force_permanent_on_battlefield(0, "Nine-Lives Familiar");
    set_counters(&mut s, familiar, Revival, 5);
    let card = card_of(&s, familiar);
    move_card(&mut s, card, ZoneType::Graveyard);
    resolve_until_priority(&mut s);
    settle(&mut s);
    s.advance_to_step(StepKind::End);
    settle(&mut s);
    assert_eq!(counters_of(&s, permanent_of(&s, card).unwrap(), Revival), 8);
}

#[test]
fn a_transferred_chandra_token_is_sacrificed_by_its_new_controller() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent,
        play::{activate, settle, target_opponent},
    };
    use managym::{
        flow::turn::StepKind,
        state::game_object::{PlayerId, Target},
    };

    let mut s = five_color_setup(&["Chandra, Flameshaper", "Humble Defector"]);
    let chandra = s.force_permanent_on_battlefield(0, "Chandra, Flameshaper");
    let original = s.force_permanent_on_battlefield(0, "Humble Defector");
    activate(&mut s, chandra, 1);
    assert!(s.choose_target(Target::Permanent(original)));
    settle(&mut s);
    let copy = s
        .battlefield_permanents_named(0, "Humble Defector")
        .into_iter()
        .find(|&id| id != original)
        .unwrap();
    assert!(s
        .game()
        .characteristics(copy)
        .keywords
        .has(managym::state::card::Keyword::Haste));
    activate(&mut s, copy, 0);
    target_opponent(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, copy).controller, PlayerId(1));

    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Humble Defector")
        .is_empty());
    assert_eq!(
        s.battlefield_permanents_named(0, "Humble Defector"),
        [original]
    );
}

#[test]
fn demonic_pact_keeps_three_used_modes_when_harmless_offering_gives_it_away() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent,
        play::{cast, choose_mode, settle, spend_colorless, target_opponent},
    };
    use managym::{
        flow::turn::StepKind,
        state::game_object::{PlayerId, Target},
    };

    let mut s = five_color_setup(&["Demonic Pact", "Harmless Offering"]);
    let pact = s.force_permanent_on_battlefield(0, "Demonic Pact");
    for mode in 0..3 {
        if mode != 0 {
            s.advance_to_active_step(1, StepKind::Upkeep);
        }
        s.advance_to_active_step(0, StepKind::Upkeep);
        choose_mode(&mut s, mode);
        if mode < 2 {
            target_opponent(&mut s);
        }
        settle(&mut s);
    }
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2R");
    cast(&mut s, "Harmless Offering");
    target_opponent(&mut s);
    assert!(s.choose_target(Target::Permanent(pact)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, pact).controller, PlayerId(1));
    s.advance_to_active_step(1, StepKind::Upkeep);
    settle(&mut s);
    assert_eq!(s.game().winner_index(), Some(0));
}

#[test]
fn erudite_wizard_triggers_once_when_arcane_epiphany_draws_cards_two_through_four() {
    use crate::support::{
        game::five_color_setup,
        inspect::counters_of,
        play::{cast, settle, spend_colorless},
    };
    use managym::{flow::turn::StepKind, state::permanent::CounterKind::PlusOnePlusOne};

    let mut s = five_color_setup(&["Erudite Wizard", "Arcane Epiphany"]);
    let wizard = s.force_permanent_on_battlefield(0, "Erudite Wizard");
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "2UU");
    cast(&mut s, "Arcane Epiphany");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(counters_of(&s, wizard, PlusOnePlusOne), 1);
}

#[test]
fn ordeal_of_nylea_checks_counters_only_when_its_attack_trigger_resolves() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, set_counters},
        inspect::zone_of,
        play::{attack_with, cast, resolve_top, settle, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::Target, permanent::CounterKind::PlusOnePlusOne, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Heroes' Bane", "Ordeal of Nylea"]);
    let bane = s.force_permanent_on_battlefield(0, "Heroes' Bane");
    set_counters(&mut s, bane, PlusOnePlusOne, 4);
    clear_summoning_sickness(&mut s, bane);
    let ordeal = cast(&mut s, "Ordeal of Nylea");
    assert!(s.choose_target(Target::Permanent(bane)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ordeal), Some(ZoneType::Battlefield));

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, bane);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, ordeal), Some(ZoneType::Graveyard));
}

/// CR 113.3d, 717.2a — "as long as ..., this has [a triggered ability]" is a
/// static ability, so the object has no such ability while the gate is false.
#[test]
fn cr_113_3d_unmet_possession_gate_grants_no_triggered_ability() {
    let mut s = five_color_setup(&["Fire Nation Cadets", "Leader's Talent", "It'll Quench Ya!"]);
    let cadets = s.force_permanent_on_battlefield(0, "Fire Nation Cadets");
    let talent = s.force_permanent_on_battlefield(0, "Leader's Talent");
    s.game_mut().scenario_refresh_priority().unwrap();

    let had = |id| s.game().characteristics(id).triggered_abilities.len();
    // No Lesson in the graveyard; a level 1 Class has only its first ability.
    assert_eq!((had(cadets), had(talent)), (0, 1));

    // Gates met: both objects have the granted abilities.
    let lesson = crate::support::inspect::owned_card(&s, 0, "It'll Quench Ya!");
    s.game_mut()
        .state
        .place_object(lesson, PlayerId(0), ZoneType::Graveyard);
    s.game_mut().state.permanents[talent]
        .as_mut()
        .unwrap()
        .class_level = 3;
    s.game_mut().scenario_refresh_priority().unwrap();
    let had = |s: &Scenario, id| s.game().characteristics(id).triggered_abilities.len();
    assert_eq!((had(&s, cadets), had(&s, talent)), (1, 3));

    // They are abilities of the object, so losing all abilities removes them.
    for id in [cadets, talent] {
        let affected = s.game().affected_permanent(id).unwrap();
        s.game_mut().apply_continuous(
            None,
            PlayerId(0),
            [affected],
            managym::state::effect::Modification::LoseAllAbilities,
            managym::state::effect::EffectDuration::Indefinite,
        );
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!((had(&s, cadets), had(&s, talent)), (0, 0));

    // CR 707.2 + 113.3d: copying a permanent whose gate is met copies the
    // static ability, not the layer-6 granted trigger — a copy whose controller
    // lacks a Lesson in their graveyard has no triggered ability.
    let mut copy_s = five_color_setup(&["Fire Nation Cadets", "Clone", "It'll Quench Ya!"]);
    let opp_cadets = copy_s.force_permanent_on_battlefield(1, "Fire Nation Cadets");
    let opp_lesson = owned_card(&copy_s, 1, "It'll Quench Ya!");
    copy_s
        .game_mut()
        .state
        .place_object(opp_lesson, PlayerId(1), ZoneType::Graveyard);
    copy_s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        copy_s
            .game()
            .characteristics(opp_cadets)
            .triggered_abilities
            .len(),
        1
    );

    let clone_obj = cast_clone_as(&mut copy_s, opp_cadets);
    let clone_perm = permanent_of(&copy_s, clone_obj).unwrap();
    assert_eq!(
        copy_s
            .game()
            .characteristics(clone_perm)
            .triggered_abilities
            .len(),
        0
    );

    let my_lesson = owned_card(&copy_s, 0, "It'll Quench Ya!");
    copy_s
        .game_mut()
        .state
        .place_object(my_lesson, PlayerId(0), ZoneType::Graveyard);
    copy_s.game_mut().scenario_refresh_priority().unwrap();
    assert_eq!(
        copy_s
            .game()
            .characteristics(clone_perm)
            .triggered_abilities
            .len(),
        1
    );
}
