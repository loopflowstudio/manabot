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
fn void_winnower_checks_mana_value_not_the_taxed_or_discounted_price() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{can_cast, top_spell},
        play::{cast_card, pay_rest},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_unfunded_setup(&[
        "Void Winnower",
        "Altar's Reap",
        "Thunderscape Familiar",
        "Thalia, Guardian of Thraben",
        "Unsummon",
    ]);
    let familiar = s.force_permanent_on_battlefield(0, "Thunderscape Familiar");
    let reap = move_to_hand(&mut s, "Altar's Reap");
    s.set_player_mana_pool(0, "B");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(
        can_cast(&s, reap),
        "Familiar reduces the total cost to one black mana"
    );
    s.force_permanent_on_battlefield(1, "Void Winnower");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_cast(&s, reap), "Reap still has mana value two");

    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let unsummon = move_to_hand(&mut s, "Unsummon");
    s.set_player_mana_pool(0, "1U");
    cast_card(&mut s, unsummon);
    assert!(s.choose_target(Target::Permanent(familiar)));
    pay_rest(&mut s);
    assert_eq!(
        top_spell(&s).spent.total(),
        2,
        "Unsummon still has mana value one"
    );
}

#[test]
fn void_winnower_counts_x_as_zero_on_the_battlefield() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, set_counters},
        inspect::library_card,
        play::attack_with,
    };
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, permanent::CounterKind},
    };

    let mut s = five_color_unfunded_setup(&[
        "Void Winnower",
        "Wildwood Scourge",
        "Fblthp, Knows the Way",
        "Gray Ogre",
    ]);
    let winnower = s.force_permanent_on_battlefield(0, "Void Winnower");
    let scourge = s.force_permanent_on_battlefield(1, "Wildwood Scourge");
    set_counters(&mut s, scourge, CounterKind::PlusOnePlusOne, 3);
    let fblthp = s.force_permanent_on_battlefield(1, "Fblthp, Knows the Way");
    set_counters(&mut s, fblthp, CounterKind::PlusOnePlusOne, 3);
    let ogre = library_card(&s, 1, "Gray Ogre");
    let manifest = s.game_mut().manifest(ogre, PlayerId(1));
    let manifest = s.game().lookup_current_permanent(manifest).unwrap();
    clear_summoning_sickness(&mut s, winnower);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, winnower);
    let blocks = crate::walk_block_declaration(&mut s);
    assert!(blocks
        .iter()
        .any(|(id, targets)| *id == scourge && targets.contains(&winnower)));
    assert!(blocks
        .iter()
        .all(|(id, _)| *id != fblthp && *id != manifest));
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
            effect::Modification,
            mana::Color,
            permanent::ValueChoice,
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
            .chosen = Some(std::sync::Arc::new(ValueChoice::Color(color)));
        s.game_mut().state[object].statics = vec![StaticAbility::PlayerHas {
            who: Actor::Opponent,
            modification: Box::new(Modification::CantCast(Box::new(
                CardPredicate {
                    even_mana_value: true,
                    ..Default::default()
                }
                .and_not(CardPredicate::default().with_source(SourceRelation::ChosenColor)),
            ))),
            condition: None,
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
                amount: None,
            });
            assert_eq!(
                details[&bear_id].restrictions.as_slice(),
                expected.as_slice()
            );
        }
    }
}

/// A creature that can't block, under an opposing Void Winnower and a "can't
/// block this turn" effect, shows its own restriction once beside Void
/// Winnower's.
#[test]
fn void_winnower_beside_a_creature_that_cant_block_reports_each_source_once() {
    use crate::support::{
        cards::cant_block_sources,
        game::{five_color_setup, until_end_of_turn},
    };
    use managym::state::{card::Restriction, effect::Modification};
    let mut s = five_color_setup(&["Void Winnower", "Vampire Interloper"]);
    s.force_permanent_on_battlefield(0, "Void Winnower");
    // Mana value 2: Void Winnower keeps it from blocking too.
    let interloper = s.force_permanent_on_battlefield(1, "Vampire Interloper");
    until_end_of_turn(
        &mut s,
        interloper,
        Modification::Restriction(Restriction::CantBlock),
    );
    let mut sources = cant_block_sources(&s, interloper);
    sources.sort();
    assert_eq!(sources, [None, Some("Void Winnower".to_owned())]);
}

#[test]
fn stasis_snare_exiles_its_target_until_it_leaves_and_binds_both_appearances() {
    crate::support::cards::assert_linked_exile_departure("Stasis Snare", false, 0);
}

#[test]
fn stasis_snare_breaks_attachments_and_returns_a_new_nontoken_object() {
    use crate::support::{
        game::{five_color_setup, move_card, set_counters},
        inspect::{card_of, counters, now, permanent, permanent_of, zone_of},
        play::{settle, stack_departures},
    };
    use managym::state::{
        game_object::{AttachmentTarget, PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    };

    for token in [false, true] {
        let mut s =
            five_color_setup(&["Stasis Snare", "Gray Ogre", "Pacifism", "Trusty Boomerang"]);
        let creature = if token {
            s.game_mut()
                .create_token("token.soldier", PlayerId(1))
                .unwrap()
        } else {
            s.force_permanent_on_battlefield(1, "Gray Ogre")
        };
        let card = card_of(&s, creature);
        let aura = s.force_permanent_on_battlefield(1, "Pacifism");
        let equipment = s.force_permanent_on_battlefield(1, "Trusty Boomerang");
        let aura_card = card_of(&s, aura);
        for attached in [aura, equipment] {
            s.game_mut().state.permanents[attached]
                .as_mut()
                .unwrap()
                .attached_to = Some(AttachmentTarget::Permanent(card));
        }
        set_counters(&mut s, creature, CounterKind::PlusOnePlusOne, 1);
        let snare = crate::support::game::enter_battlefield(&mut s, "Stasis Snare");
        stack_departures(&mut s);
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(&mut s);
        assert_eq!(zone_of(&s, card), (!token).then_some(ZoneType::Exile));
        assert_eq!(zone_of(&s, aura_card), Some(ZoneType::Graveyard));
        assert_eq!(permanent(&s, equipment).attached_to, None);
        let exiled = (!token).then(|| now(&s, card));
        let source = card_of(&s, snare);
        move_card(&mut s, source, ZoneType::Hand);
        settle(&mut s);
        if token {
            assert_eq!(zone_of(&s, card), None);
        } else {
            assert_ne!(now(&s, card), card);
            assert_ne!(Some(now(&s, card)), exiled);
            assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
            assert_eq!(counters(&s, permanent_of(&s, card).unwrap()), 0);
        }
    }
}

#[test]
fn shambling_vent_enters_tapped_and_pays_either_color() {
    crate::support::play::tapped_dual_land_pays_either_color("Shambling Vent", "WB", |_, _| {});
}

/// 2015-08-25 and 2010-03-01 rulings: colorless until animated, still a land,
/// and no creature entered the battlefield.
#[test]
fn shambling_vent_becomes_an_elemental_until_end_of_turn() {
    crate::support::play::manland_becomes_an_elemental(
        "Shambling Vent",
        "1WB",
        (2, 3),
        &[
            managym::state::mana::Color::White,
            managym::state::mana::Color::Black,
        ],
        &[managym::state::card::Keyword::Lifelink],
    );
}

#[test]
fn shambling_vent_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Shambling Vent", 1, "1WB");
}

#[test]
fn shambling_vent_sets_base_power_under_counters_and_switches() {
    crate::support::play::manland_sets_base_pt("Shambling Vent", "1WB", (2, 3));
}

#[test]
fn lumbering_falls_enters_tapped_and_pays_either_color() {
    crate::support::play::tapped_dual_land_pays_either_color("Lumbering Falls", "GU", |_, _| {});
}

/// 2015-08-25 and 2010-03-01 rulings: colorless until animated, still a land,
/// and no creature entered the battlefield.
#[test]
fn lumbering_falls_becomes_an_elemental_until_end_of_turn() {
    crate::support::play::manland_becomes_an_elemental(
        "Lumbering Falls",
        "2UG",
        (3, 3),
        &[
            managym::state::mana::Color::Green,
            managym::state::mana::Color::Blue,
        ],
        &[managym::state::card::Keyword::Hexproof],
    );
}

#[test]
fn lumbering_falls_summoning_sickness_binds_once_it_is_a_creature() {
    crate::support::play::manland_summoning_sickness("Lumbering Falls", 1, "2UG");
}

#[test]
fn lumbering_falls_sets_base_power_under_counters_and_switches() {
    crate::support::play::manland_sets_base_pt("Lumbering Falls", "2UG", (3, 3));
}

/// 2015-08-25 ruling: a second activation's lifelink gains nothing more.
#[test]
fn shambling_vent_lifelink_does_not_stack() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        play::{animate_land, attack_with, pass_until},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

    let mut s = five_color_setup(&["Shambling Vent"]);
    let vent = s.force_permanent_on_battlefield(0, "Shambling Vent");
    clear_summoning_sickness(&mut s, vent);
    animate_land(&mut s, vent, 1, "1WB");
    animate_land(&mut s, vent, 1, "1WB");
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, vent);
    s.advance_to_step(StepKind::PostcombatMain);
    assert_eq!((s.life(0), s.life(1)), (22, 18));
}

#[test]
fn bring_to_light_exiles_a_cheap_card_by_colors_spent_then_casts_it_free() {
    use crate::support::play::{cast_owned, select_card, settle, spend_colorless};
    let mut s = crate::support::game::five_color_setup(&["Bring to Light", "Llanowar Elves"]);
    let elves = crate::support::inspect::library_card(&s, 0, "Llanowar Elves");
    cast_owned(&mut s, "Bring to Light");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, elves);
    settle(&mut s);
    assert_ne!(
        crate::support::inspect::zone_of(&s, elves),
        Some(managym::state::zone::ZoneType::Library)
    );
}
