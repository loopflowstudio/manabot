//! Tests for cards filed in `src/bfz.rs`, in card order.

/// Felidar Cub is sacrificed, with no mana, to destroy an enchantment; an
/// artifact is no target.
#[test]
fn felidar_cub_sacrifices_itself_to_destroy_an_enchantment() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, has_action, zone_of},
        play::{activate, settle},
    };
    use managym::{
        agent::action::Action,
        state::{game_object::Target, zone::ZoneType},
    };
    let mut s = five_color_unfunded_setup(&["Felidar Cub", "Vampiric Rites", "Sol Ring"]);
    let cub = s.force_permanent_on_battlefield(0, "Felidar Cub");
    let cub_card = card_of(&s, cub);
    let rites = s.force_permanent_on_battlefield(1, "Vampiric Rites");
    let rites_card = card_of(&s, rites);
    let ring = s.force_permanent_on_battlefield(1, "Sol Ring");
    activate(&mut s, cub, 0);
    assert!(!has_action(&s, |a| {
        matches!(a, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == ring)
    }));
    assert!(s.choose_target(Target::Permanent(rites)));
    assert_eq!(zone_of(&s, cub_card), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, rites_card), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[ring].is_some());
}

/// Hedron Archive taps for {C}{C}, or pays {2}, its tap and itself to draw two
/// cards; its own mana cannot pay for the ability that taps it.
#[test]
fn hedron_archive_taps_for_two_colorless_or_is_sacrificed_to_draw_two() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, force_new_card_in_hand},
        inspect::{card_of, has_action, tapped, top_spell, zone_of},
        play::{activate, cast_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_unfunded_setup(&["Hedron Archive", "Prophetic Prism"]);
    let archive = s.force_permanent_on_battlefield(0, "Hedron Archive");
    let archive_card = card_of(&s, archive);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!has_action(&s, |a| {
        matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == archive)
    }));
    let prism = force_new_card_in_hand(&mut s, 0, "Prophetic Prism");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, prism);
    assert_eq!(top_spell(&s).spent.total(), 2);
    assert!(tapped(&s, archive));
    settle(&mut s);

    s.game_mut().state.permanents[archive]
        .as_mut()
        .unwrap()
        .tapped = false;
    force_lands(&mut s, 0, "Mountain", 2);
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, archive, 0);
    assert_eq!(zone_of(&s, archive_card), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2);
}

/// Vampiric Rites pays {1}{B} and a sacrificed creature of the player's choice
/// for 1 life and a card; with no creature it cannot be activated.
#[test]
fn vampiric_rites_sacrifices_a_chosen_creature_for_a_life_and_a_card() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands},
        inspect::{card_of, has_action, zone_of},
        play::{activate, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_unfunded_setup(&["Vampiric Rites", "Gray Ogre", "Hill Giant"]);
    let rites = s.force_permanent_on_battlefield(0, "Vampiric Rites");
    force_lands(&mut s, 0, "Swamp", 4);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    let offered = |s: &crate::support::game::Scenario| {
        has_action(
            s,
            |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == rites),
        )
    };
    assert!(!offered(&s), "no creature to sacrifice");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let giant_card = card_of(&s, giant);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(offered(&s));
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, rites, 0);
    select_card(&mut s, giant_card);
    assert_eq!(zone_of(&s, giant_card), Some(ZoneType::Graveyard));
    settle(&mut s);
    s.assert_life(0, 21);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert!(s.game().state.permanents[ogre].is_some());
    assert_eq!(s.untapped_permanents_named(0, "Swamp"), 2);
}

#[test]
fn foundations_5e_sure_strike() {
    use managym::state::card::Keyword;
    crate::assert_targeted_pump(
        "Sure Strike",
        "Gray Ogre",
        0,
        (5, 2),
        &[Keyword::FirstStrike],
        0,
        0,
    );
}

#[test]
fn cr_601_3a_void_winnower_allows_odd_x_rolling_thunder() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{can_cast, top_spell},
        play::{cast_card, choose_mode, spend_colorless},
    };
    use managym::{
        agent::action::Action,
        state::game_object::{PlayerId, Target},
    };

    let mut s = five_color_unfunded_setup(&["Void Winnower", "Rolling Thunder", "Runeclaw Bear"]);
    let thunder = move_to_hand(&mut s, "Rolling Thunder");
    let bear = move_to_hand(&mut s, "Runeclaw Bear");
    let mut controller = s.clone();
    controller.force_permanent_on_battlefield(0, "Void Winnower");
    controller.set_player_mana_pool(0, "1G");
    controller.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&controller, bear));

    s.force_permanent_on_battlefield(1, "Void Winnower");
    s.set_player_mana_pool(0, "RR");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, thunder));
    s.set_player_mana_pool(0, "4RRG");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_cast(&s, thunder));
    assert!(!can_cast(&s, bear));
    cast_card(&mut s, thunder);
    let values: Vec<_> = s
        .action_space()
        .actions
        .iter()
        .filter_map(|action| match action {
            Action::ChooseMode { mode, .. } => Some(*mode),
            _ => None,
        })
        .collect();
    assert_eq!(values, [1, 3, 5]);
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    // A single target takes all three damage.
    if crate::support::inspect::has_action(&s, |a| matches!(a, Action::ChooseMode { mode: 3, .. }))
    {
        choose_mode(&mut s, 3);
    }
    if crate::support::inspect::has_action(&s, |a| matches!(a, Action::Decline { .. })) {
        crate::support::play::choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    }
    spend_colorless(&mut s);
    assert_eq!(top_spell(&s).x, 3);
    crate::support::play::settle(&mut s);
    s.assert_life(1, 17);
}

#[test]
fn source_relative_cast_prohibition_filters_announced_x() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::card_of,
        play::cast_card,
    };
    use managym::{
        agent::action::Action,
        state::{
            ability::Actor,
            card::StaticAbility,
            mana::Color,
            permanent::EntryChoice,
            predicate::{CardPredicate, SourceRelation},
        },
    };

    for (color, permitted) in [(Color::White, &[1][..]), (Color::Red, &[0, 1][..])] {
        let mut s = five_color_unfunded_setup(&["Void Winnower", "Rolling Thunder"]);
        let thunder = move_to_hand(&mut s, "Rolling Thunder");
        let source = s.force_permanent_on_battlefield(1, "Void Winnower");
        let object = card_of(&s, source);
        s.game_mut().state.permanents[source]
            .as_mut()
            .unwrap()
            .chosen = Some(std::sync::Arc::new(EntryChoice::Color(color)));
        s.game_mut().state[object].statics = vec![StaticAbility::CantCast {
            who: Actor::Opponent,
            spells: CardPredicate {
                even_mana_value: true,
                ..Default::default()
            }
            .and_not(CardPredicate::default().with_source(SourceRelation::ChosenColor)),
        }];
        s.set_player_mana_pool(0, "1RR");
        s.game_mut().scenario_refresh_priority().unwrap();
        cast_card(&mut s, thunder);
        let values: Vec<_> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .collect();
        assert_eq!(values, permitted);
    }
}

#[test]
fn void_winnower_keeps_only_even_mana_value_opposing_creatures_from_blocking() {
    use crate::support::game::clear_summoning_sickness;
    use managym::flow::turn::StepKind;

    use managym::{
        experience::{PermanentRestriction, RestrictionView},
        state::game_object::PlayerId,
    };

    for controller in [0, 1] {
        let mut s = crate::support::game::five_color_setup(&[
            "Void Winnower",
            "Runeclaw Bear",
            "Llanowar Elves",
            "Hill Giant",
        ]);
        s.force_permanent_on_battlefield(controller, "Void Winnower");
        let attacker = s.force_permanent_on_battlefield(0, "Hill Giant");
        let bear = s.force_permanent_on_battlefield(1, "Runeclaw Bear");
        let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
        clear_summoning_sickness(&mut s, attacker);
        s.advance_to_step(StepKind::DeclareAttackers);
        crate::support::play::attack_with(&mut s, attacker);
        let blocks = crate::walk_block_declaration(&mut s);
        let offered = |creature| {
            blocks
                .iter()
                .any(|(blocker, targets)| *blocker == creature && targets.contains(&attacker))
        };
        assert_eq!(offered(bear), controller == 1);
        assert!(offered(elves));
        let bear_id = s.game().state.permanents[bear].as_ref().unwrap().id.0;
        for viewer in [PlayerId(0), PlayerId(1)] {
            let details = s.game().permanent_details(viewer);
            let expected = (controller == 0).then_some(RestrictionView {
                kind: PermanentRestriction::CantBlock,
                source: Some("Void Winnower".into()),
            });
            assert_eq!(
                details[&bear_id].restrictions.as_slice(),
                expected.as_slice()
            );
        }
    }
}

/// An animated Vampiric Rites may sacrifice itself to its own ability: the
/// ability is on the stack from its announcement (CR 602.2a), so the cost
/// leaves it there with the source it was announced from.
#[test]
fn animated_vampiric_rites_sacrifices_itself_to_its_own_ability() {
    use crate::support::{
        game::{animate, five_color_unfunded_setup, force_lands, set_counters},
        inspect::{card_of, zone_of},
        play::{activate, select_card, settle},
    };
    use managym::state::{
        permanent::CounterKind, player::ManaPayment, stack_object::StackObject, zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&["Vampiric Rites", "Gray Ogre"]);
    let rites = s.force_permanent_on_battlefield(0, "Vampiric Rites");
    animate(&mut s, rites);
    set_counters(&mut s, rites, CounterKind::PlusOnePlusOne, 1);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let rites_card = card_of(&s, rites);
    force_lands(&mut s, 0, "Swamp", 2);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.game_mut().scenario_refresh_priority().unwrap();
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, rites, 0);
    let [StackObject::ActivatedAbility(announced)] = &s.game().state.stack_objects[..] else {
        panic!("the announced ability is on the stack")
    };
    assert_eq!(announced.source_object, rites_card);
    select_card(&mut s, rites_card);
    assert_eq!(zone_of(&s, rites_card), Some(ZoneType::Graveyard));
    let [StackObject::ActivatedAbility(paid)] = &s.game().state.stack_objects[..] else {
        panic!("the paid ability stays on the stack")
    };
    assert_eq!(paid.source_object, rites_card);
    settle(&mut s);
    s.assert_life(0, 21);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);
    assert!(s.game().state.permanents[ogre].is_some());
}
