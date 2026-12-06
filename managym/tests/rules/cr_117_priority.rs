use managym::{
    agent::action::{Action, ActionSpaceKind, ActionType},
    flow::{
        game::PendingChoice,
        turn::{PlayerControl, StepKind},
    },
    state::{
        ability::{
            Ability, Actor, CastFrom, CastWindow, Effect, ObjectSelector, PlayerControlDuration,
            TargetSpec, TriggerCondition,
        },
        game_object::PlayerId,
        player::ManaPayment,
        predicate::CardPredicate,
        stack_object::StackObject,
        target::Target,
        zone::ZoneType,
    },
};

use crate::support::{
    game::*,
    inspect::{card_of, library_card, now, top_activation, top_spell, zone_of},
    play::{
        activate, cast, cast_card, choose, choose_entry_value, choose_mode, pay_rest, resolve_top,
        select_card, tap_for_mana,
    },
};

fn assert_priority(s: &Scenario, player: usize, passes: usize) {
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(player)));
    assert_eq!(s.game().state.priority.holder, PlayerId(player));
    assert_eq!(s.game().state.priority.consecutive_passes, passes);
}

/// CR 117.3a — The active player receives priority at the start of a main phase.
#[test]
fn cr_117_3a_active_player_gets_priority_first() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 21);

    s.advance_to_step(StepKind::Main);

    assert_priority(&s, 0, 0);
}

/// CR 117.4 — If all players pass in succession on an empty stack, the game advances.
#[test]
fn cr_117_4_all_passes_with_empty_stack_advances_step() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 22);

    s.advance_to_active_step(0, StepKind::Main);
    s.pass_priority();
    s.pass_priority();

    assert_eq!(s.current_step(), StepKind::BeginningOfCombat);
}

/// Negative: nonactive player does not get sorcery-speed actions on opponent's turn.
#[test]
fn cr_117_negative_nonactive_player_has_only_pass_priority() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Mountain", 40)]), 23);

    s.advance_to_active_step(0, StepKind::Main);
    s.pass_priority();

    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    s.assert_action_not_available(ActionType::PriorityPlayLand);
    s.assert_action_not_available(ActionType::PriorityCastSpell);
    s.assert_action_available(ActionType::PriorityPassPriority);
}

#[test]
fn cr_117_3b_active_player_gets_priority_after_opponent_copies_a_spell() {
    let mut s = response_priority_setup(&["Opt", "Fork"]);
    let opt = cast(&mut s, "Opt");
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    let fork = force_new_card_in_hand(&mut s, 1, "Fork");
    cast_card(&mut s, fork);
    resolve_top(&mut s);

    let [StackObject::Spell(original), StackObject::Spell(copy)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("Opt and its copy should be on the stack");
    };
    assert_eq!(original.object, now(&s, opt));
    assert_eq!(s.game().state[copy.object].name, "Opt");
    assert_eq!(copy.controller, PlayerId(1));
    assert_priority(&s, 0, 0);
}

#[test]
fn cr_117_3c_nonactive_player_keeps_priority_after_casting() {
    use crate::support::{inspect::top_spell, play::cast_card};
    use managym::state::{player::ManaPayment, target::Target};

    let mut s = five_color_unfunded_setup(&["Lightning Bolt"]);
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;
    s.set_player_mana_pool(1, "R");
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));

    assert_eq!(top_spell(&s).controller, PlayerId(1));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
}

#[test]
fn cr_117_3c_nonactive_caster_can_respond_to_their_own_spell() {
    for skip_trivial in [false, true] {
        let mut s = five_color_unfunded_setup(&["Opt", "Lightning Bolt"]);
        let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
        let opt = force_new_card_in_hand(&mut s, 1, "Opt");
        force_new_card_in_hand(&mut s, 0, "Opt");
        s.set_player_mana_pool(0, "U");
        s.set_player_mana_pool(1, "RU");
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.game_mut().skip_trivial = skip_trivial;

        s.pass_priority();
        assert_priority(&s, 1, 1);
        cast_card(&mut s, opt);
        assert_priority(&s, 1, 0);
        cast_card(&mut s, bolt);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        assert_eq!(top_spell(&s).object, now(&s, bolt));

        if !skip_trivial {
            assert_priority(&s, 1, 0);
            s.pass_priority();
        }
        assert_priority(&s, 0, 1);
        s.pass_priority();
        s.assert_life(0, 17);
        assert_eq!(top_spell(&s).object, now(&s, opt));
        assert_priority(&s, 0, 0);
    }
}

#[test]
fn cr_117_5_cast_trigger_does_not_take_priority_from_the_caster() {
    let mut s = five_color_unfunded_setup(&["Opt", "Monastery Swiftspear"]);
    s.force_permanent_on_battlefield(1, "Monastery Swiftspear");
    let opt = force_new_card_in_hand(&mut s, 1, "Opt");
    s.set_player_mana_pool(1, "U");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;

    s.pass_priority();
    cast_card(&mut s, opt);

    let [StackObject::Spell(_), StackObject::TriggeredAbility(prowess)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("prowess should be on the stack above Opt");
    };
    assert_eq!(prowess.controller, PlayerId(1));
    assert_priority(&s, 1, 0);
    resolve_top(&mut s);
    assert_priority(&s, 0, 0);
    assert_eq!(top_spell(&s).object, now(&s, opt));
}

#[test]
fn cr_117_5_apnap_trigger_order_and_targets_keep_the_casters_priority() {
    let mut s =
        five_color_unfunded_setup(&["Opt", "Gray Ogre", "Hill Giant", "Monastery Swiftspear"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let swiftspear = s.force_permanent_on_battlefield(1, "Monastery Swiftspear");
    let active_sources = [card_of(&s, ogre), card_of(&s, giant)];
    let nonactive_source = card_of(&s, swiftspear);
    for source in active_sources {
        inject_ability(
            &mut s,
            source,
            Ability::Triggered {
                condition: TriggerCondition::casts(Actor::Opponent, CardPredicate::default()),
                intervening_if: None,
                program: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Target(TargetSpec::creature()),
                )]
                .into(),
            },
        );
    }
    let opt = force_new_card_in_hand(&mut s, 1, "Opt");
    s.set_player_mana_pool(1, "U");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;

    s.pass_priority();
    cast_card(&mut s, opt);
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.action_space().actions.len(), 2);
    s.step_action(0);
    for target in [Target::Permanent(giant), Target::Permanent(ogre)] {
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        assert_eq!(s.action_space().player, Some(PlayerId(0)));
        assert_eq!(s.game().state.priority.holder, PlayerId(1));
        assert!(s.choose_target(target));
    }

    let [StackObject::Spell(spell), StackObject::TriggeredAbility(first), StackObject::TriggeredAbility(second), StackObject::TriggeredAbility(prowess)] =
        s.game().state.stack_objects.as_slice()
    else {
        panic!("expected Opt, the two active-player triggers, then prowess");
    };
    assert_eq!(spell.object, now(&s, opt));
    assert_eq!(
        [first.controller, second.controller, prowess.controller],
        [PlayerId(0), PlayerId(0), PlayerId(1)]
    );
    assert!(active_sources.contains(&first.source_object()));
    assert!(active_sources.contains(&second.source_object()));
    assert_ne!(first.source_object(), second.source_object());
    assert_eq!(first.targets, [Target::Permanent(giant)]);
    assert_eq!(second.targets, [Target::Permanent(ogre)]);
    assert_eq!(prowess.source_object(), nonactive_source);
    assert_priority(&s, 1, 0);
}

#[test]
fn cr_117_3c_nonactive_battlefield_activation_and_its_trigger_keep_priority() {
    let mut s = five_color_unfunded_setup(&["Shivan Dragon", "Elrond, Moon-Reader"]);
    let dragon = s.force_permanent_on_battlefield(1, "Shivan Dragon");
    s.force_permanent_on_battlefield(1, "Elrond, Moon-Reader");
    s.set_player_mana_pool(1, "R");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;

    s.pass_priority();
    activate(&mut s, dragon, 0);

    assert_eq!(top_activation(&s).controller, PlayerId(1));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [
            StackObject::ActivatedAbility(_),
            StackObject::TriggeredAbility(_)
        ]
    ));
    assert_priority(&s, 1, 0);
    resolve_top(&mut s);
    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_priority(&s, 0, 0);
    assert_eq!(s.game().characteristics(dragon).pt(), (6, 5));
}

#[test]
fn cr_117_3c_nonactive_cycler_keeps_priority() {
    let mut s = five_color_unfunded_setup(&["Capital City"]);
    let city = force_new_card_in_hand(&mut s, 1, "Capital City");
    s.set_player_mana_pool(1, "2");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;

    s.pass_priority();
    choose(
        &mut s,
        |a| matches!(a, Action::ActivateCardAbility { object, .. } if *object == city),
    );

    assert_eq!(zone_of(&s, city), Some(ZoneType::Graveyard));
    assert_eq!(top_activation(&s).controller, PlayerId(1));
    assert_priority(&s, 1, 0);
}

#[test]
fn cr_117_3c_nonactive_mana_choice_restarts_the_pass_count() {
    let mut s = five_color_unfunded_setup(&["Barrels of Blasting Jelly"]);
    let barrels = s.force_permanent_on_battlefield(1, "Barrels of Blasting Jelly");
    s.force_permanent_on_battlefield(1, "Mountain");
    s.set_player_mana_pool(1, "1");
    s.allow_priority_floats();
    s.pass_priority();
    assert_priority(&s, 1, 1);
    activate(&mut s, barrels, 0);
    assert!(s.take_action_by_type(ActionType::PayCost));
    choose_mode(&mut s, 0);

    assert_priority(&s, 1, 0);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 1);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn cr_117_3c_mana_during_payment_leaves_passes_until_the_cast_commits() {
    let mut root = five_color_unfunded_setup(&["Pop Quiz"]);
    let quiz = force_new_card_in_hand(&mut root, 1, "Pop Quiz");
    let island = root.force_permanent_on_battlefield(1, "Island");
    let forest = root.force_permanent_on_battlefield(1, "Forest");
    let mountain = root.force_permanent_on_battlefield(1, "Mountain");
    root.game_mut().create_token("token.treasure", PlayerId(1));
    let treasure = root.battlefield_permanents_named(1, "Treasure Token")[0];
    root.allow_priority_floats();
    root.pass_priority();
    assert_priority(&root, 1, 1);
    cast_card(&mut root, quiz);

    for choice_mana in [false, true] {
        let mut s = root.clone();
        if choice_mana {
            activate(&mut s, treasure, 0);
            choose_mode(&mut s, 1); // Blue
        } else {
            choose(
                &mut s,
                |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == island),
            );
        }

        assert!(matches!(
            s.game().pending_choice,
            Some(PendingChoice::Pay {
                player: PlayerId(1),
                ..
            })
        ));
        assert_eq!(s.game().state.priority.holder, PlayerId(1));
        assert_eq!(
            s.game().state.priority.consecutive_passes,
            1,
            "choice_mana={choice_mana}"
        );

        tap_for_mana(&mut s, forest);
        tap_for_mana(&mut s, mountain);
        pay_rest(&mut s);
        assert_eq!(top_spell(&s).object, now(&s, quiz));
        assert_priority(&s, 1, 0);
    }
}

#[test]
fn cr_117_3c_mana_ability_keeps_priority_through_its_sacrifice_trigger() {
    let mut s = five_color_unfunded_setup(&["Mayhem Devil"]);
    let devil = s.force_permanent_on_battlefield(0, "Mayhem Devil");
    s.game_mut().create_token("token.treasure", PlayerId(1));
    let treasure = s.battlefield_permanents_named(1, "Treasure Token")[0];
    s.allow_priority_floats();
    s.pass_priority();
    assert_priority(&s, 1, 1);

    activate(&mut s, treasure, 0);
    choose_mode(&mut s, 1);
    assert!(s
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());
    assert_eq!(s.game().state.players[1].mana_pool.total(), 1);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(s.choose_target(Target::Player(PlayerId(1))));

    let [StackObject::TriggeredAbility(trigger)] = s.game().state.stack_objects.as_slice() else {
        panic!("only the sacrifice trigger should use the stack");
    };
    assert_eq!(trigger.source_object(), card_of(&s, devil));
    assert_eq!(trigger.targets, [Target::Player(PlayerId(1))]);
    assert_priority(&s, 1, 0);
}

#[test]
fn cr_117_3c_controlled_caster_keeps_priority_while_the_controller_chooses() {
    let mut s = five_color_unfunded_setup(&["Opt"]);
    let opt = force_new_card_in_hand(&mut s, 1, "Opt");
    s.set_player_mana_pool(1, "U");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    // Install control directly: printed control intervals start on the subject's turn.
    s.game_mut().state.turn.player_controls.push(PlayerControl {
        player: PlayerId(1),
        controller: PlayerId(0),
        duration: PlayerControlDuration::NextTurn,
        active: true,
    });
    s.pass_priority();
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.game().state.priority.holder, PlayerId(1));
    assert_eq!(s.game().state.priority.consecutive_passes, 1);

    cast_card(&mut s, opt);

    assert_eq!(top_spell(&s).controller, PlayerId(1));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(s.game().state.priority.holder, PlayerId(1));
    assert_eq!(s.game().state.priority.consecutive_passes, 0);
}

#[test]
fn cr_117_3c_turning_a_manifest_face_up_keeps_priority_through_sbas_and_triggers() {
    let mut s = five_color_unfunded_setup(&["Elrond, Moon-Reader", "Bastion of Remembrance"]);
    let original = s.force_permanent_on_battlefield(1, "Elrond, Moon-Reader");
    let original = card_of(&s, original);
    s.force_permanent_on_battlefield(1, "Bastion of Remembrance");
    let card = library_card(&s, 1, "Elrond, Moon-Reader");
    let manifest = s.game_mut().manifest(card, PlayerId(1));
    s.set_player_mana_pool(1, "2U");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;

    s.pass_priority();
    assert_priority(&s, 1, 1);
    choose(
        &mut s,
        |a| matches!(a, Action::TurnFaceUp { object, .. } if *object == manifest),
    );

    assert_eq!(s.game().state[manifest].name, "Elrond, Moon-Reader");
    assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
    assert!(s.game().state.stack_objects.is_empty());
    select_card(&mut s, manifest);
    assert_eq!(zone_of(&s, original), Some(ZoneType::Graveyard));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    assert_priority(&s, 1, 0);
}

// A nonactive mana activation lets the active player get priority back with one pass.
fn return_priority_to_active_player(s: &mut Scenario) {
    let mountain = s.force_permanent_on_battlefield(1, "Mountain");
    s.allow_priority_floats();
    s.pass_priority();
    assert_priority(s, 1, 1);
    tap_for_mana(s, mountain);
    assert_priority(s, 1, 0);
    assert_eq!(s.game().state.players[1].mana_pool.total(), 1);
    s.pass_priority();
    assert_priority(s, 0, 1);
}

#[test]
fn cr_117_3c_land_play_resets_passes_after_its_entry_choice() {
    let mut s = five_color_unfunded_setup(&["Crossroads Village"]);
    let village = move_to_hand(&mut s, "Crossroads Village");
    return_priority_to_active_player(&mut s);
    choose(
        &mut s,
        |a| matches!(a, Action::PlayLand { object, .. } if *object == village),
    );
    assert_ne!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.game().state.priority.consecutive_passes, 1);
    choose_entry_value(&mut s, "Green");

    assert_eq!(zone_of(&s, village), Some(ZoneType::Battlefield));
    assert_priority(&s, 0, 0);
}

#[test]
fn cr_117_3c_foretell_resets_passes_after_exiling_the_card() {
    let mut s = five_color_unfunded_setup(&["Sozin's Comet"]);
    let comet = move_to_hand(&mut s, "Sozin's Comet");
    s.set_player_mana_pool(0, "2");
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    return_priority_to_active_player(&mut s);
    choose(
        &mut s,
        |a| matches!(a, Action::Foretell { object, .. } if *object == comet),
    );

    assert_eq!(zone_of(&s, comet), Some(ZoneType::Exile));
    assert_priority(&s, 0, 0);
}

#[test]
fn cr_117_3b_active_player_gets_priority_after_nonactive_spell_fizzles() {
    let mut s = five_color_unfunded_setup(&["Lightning Bolt", "Unsummon", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    let unsummon = force_new_card_in_hand(&mut s, 0, "Unsummon");
    s.set_player_mana_pool(0, "U");
    s.set_player_mana_pool(1, "R");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];

    s.pass_priority();
    cast_card(&mut s, bolt);
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    cast_card(&mut s, unsummon);
    assert!(s.choose_target(Target::Permanent(ogre)));
    resolve_top(&mut s);
    assert_priority(&s, 0, 0);

    resolve_top(&mut s);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    assert_priority(&s, 0, 0);
}

#[test]
fn cr_117_3b_a_cast_during_resolution_does_not_open_priority() {
    let mut s = five_color_unfunded_setup(&["Opt", "Lightning Bolt"]);
    let opt = force_new_card_in_hand(&mut s, 1, "Opt");
    let bolt = force_new_card_in_hand(&mut s, 1, "Lightning Bolt");
    s.game_mut().state[opt].spell_effects = vec![
        Effect::MayCast(CastWindow::new(CastFrom::Hand).free()),
        Effect::gain_life(2),
    ];
    s.set_player_mana_pool(1, "U");
    s.game_mut().mana_payment[1] = ManaPayment::Auto;

    s.pass_priority();
    cast_card(&mut s, opt);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    select_card(&mut s, bolt);
    assert!(s.choose_target(Target::Player(PlayerId(0))));

    s.assert_life(1, 22);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    assert_eq!(top_spell(&s).object, now(&s, bolt));
    assert_priority(&s, 0, 0);
}

#[test]
fn cr_510_3_and_4_active_player_gets_priority_after_each_damage_step() {
    for attacker in ["Gray Ogre", "Fencing Ace"] {
        let mut s = five_color_unfunded_setup(&[attacker]);
        let creature = s.force_permanent_on_battlefield(0, attacker);
        let mountain = s.force_permanent_on_battlefield(1, "Mountain");
        s.allow_priority_floats();
        clear_summoning_sickness(&mut s, creature);
        s.advance_to_step(StepKind::DeclareAttackers);
        s.declare_attack();
        s.advance_to_step(StepKind::CombatDamage);

        if attacker == "Fencing Ace" {
            s.assert_life(1, 19);
            assert_priority(&s, 0, 0);
            s.pass_priority();
            tap_for_mana(&mut s, mountain);
            assert_priority(&s, 1, 0);
            s.pass_priority();
            s.pass_priority();
        }

        assert_eq!(s.current_step(), StepKind::CombatDamage);
        s.assert_life(1, 18);
        assert_priority(&s, 0, 0);
    }
}
