//! Tests for cards filed in `src/rix.rs`, in card order.

/// Fanatical Firebrand has haste, so it pays its own {T} the turn it arrives,
/// and is sacrificed to deal 1 damage.
#[test]
fn fanatical_firebrand_taps_and_sacrifices_itself_for_one_damage() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };
    let mut s = five_color_unfunded_setup(&["Fanatical Firebrand"]);
    let firebrand = s.force_permanent_on_battlefield(0, "Fanatical Firebrand");
    s.game_mut().state.permanents[firebrand]
        .as_mut()
        .unwrap()
        .without_continuous_control = true;
    let firebrand_card = card_of(&s, firebrand);
    activate(&mut s, firebrand, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert_eq!(zone_of(&s, firebrand_card), Some(ZoneType::Graveyard));
    settle(&mut s);
    s.assert_life(1, 19);
}

/// Thrashing Brontodon pays {1} and itself to destroy an artifact or
/// enchantment, never a creature.
#[test]
fn thrashing_brontodon_sacrifices_itself_to_destroy_an_artifact() {
    crate::support::play::sacrifices_itself_to_destroy_an_artifact("Thrashing Brontodon", "Forest");
}

/// Brass's Bounty makes one Treasure for each land its caster controls as
/// it resolves; the opponent's lands do not count.
#[test]
fn brasss_bounty_makes_a_treasure_for_each_land_you_control() {
    use crate::support::{
        game::{five_color_setup, force_lands},
        play::{cast, settle},
    };
    let mut s = five_color_setup(&["Brass's Bounty"]);
    force_lands(&mut s, 0, "Mountain", 3);
    force_lands(&mut s, 1, "Forest", 2);
    let lands = s.zone_size(0, managym::state::zone::ZoneType::Battlefield);
    cast(&mut s, "Brass's Bounty");
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(0, "Treasure Token").len(),
        lands
    );
    assert!(s
        .battlefield_permanents_named(1, "Treasure Token")
        .is_empty());
}

/// Ghalta costs {X} less where X is the total power of its caster's
/// creatures, reducing generic mana only: twelve power leaves {G}{G}, six
/// leaves {4}{G}{G}, and the opponent's creatures reduce nothing.
#[test]
fn ghalta_costs_less_by_the_total_power_of_your_creatures() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::castable,
    };
    let mut s = five_color_setup(&["Ghalta, Primal Hunger", "Hill Giant"]);
    for _ in 0..4 {
        s.force_permanent_on_battlefield(1, "Hill Giant");
    }
    let ghalta = force_new_card_in_hand(&mut s, 0, "Ghalta, Primal Hunger");
    s.set_player_mana_pool(0, "GG");
    assert!(!castable(&mut s, ghalta), "opponent's power");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    assert!(!castable(&mut s, ghalta), "six power");
    s.set_player_mana_pool(0, "4GG");
    assert!(castable(&mut s, ghalta), "six power and {{4}}{{G}}{{G}}");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "GG");
    assert!(castable(&mut s, ghalta), "twelve power");
    s.set_player_mana_pool(0, "G");
    assert!(
        !castable(&mut s, ghalta),
        "the second green pip is still required"
    );
}

#[test]
fn token_producer_gleaming_barrier() {
    use crate::support::{game::five_color_setup, play::enter_and_settle};
    let mut s = five_color_setup(&["Gleaming Barrier"]);
    let barrier = enter_and_settle(&mut s, "Gleaming Barrier");
    assert!(s
        .battlefield_permanents_named(0, "Treasure Token")
        .is_empty());
    crate::support::play::move_and_settle(
        &mut s,
        barrier,
        managym::state::zone::ZoneType::Graveyard,
    );
    assert_eq!(s.battlefield_permanents_named(0, "Treasure Token").len(), 1);
}

#[test]
fn printed_creature_swab_goblin() {
    crate::printed_creature_combat("Swab Goblin", 2, 2, &[]);
}

#[test]
fn printed_creature_zetalpa_primal_dawn() {
    use managym::state::card::Keyword;
    crate::printed_creature_combat(
        "Zetalpa, Primal Dawn",
        4,
        8,
        &[
            Keyword::Flying,
            Keyword::Indestructible,
            Keyword::Vigilance,
            Keyword::Trample,
            Keyword::DoubleStrike,
        ],
    );
}

#[test]
fn foundations_5e_moment_of_craving() {
    crate::assert_targeted_pump("Moment of Craving", "Hill Giant", 1, (1, 1), &[], 2, 0);
}

#[test]
fn foundations_5e_moment_of_triumph() {
    crate::assert_targeted_pump("Moment of Triumph", "Gray Ogre", 0, (4, 4), &[], 2, 0);
}

/// "This creature has flying as long as it's attacking": flying from the
/// declaration until combat ends.
#[test]
fn foundations_5f_kitesail_corsair() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::keywords,
        play::attack_with,
    };
    use managym::{flow::turn::StepKind, state::card::Keyword};
    let mut s = five_color_setup(&["Kitesail Corsair"]);
    let corsair = s.force_permanent_on_battlefield(0, "Kitesail Corsair");
    clear_summoning_sickness(&mut s, corsair);
    assert!(!keywords(&s, corsair).has(Keyword::Flying));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, corsair);
    assert!(keywords(&s, corsair).has(Keyword::Flying));
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    assert!(!keywords(&s, corsair).has(Keyword::Flying));
}

#[test]
fn etali_casts_exiled_spells_in_either_order_or_stops() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_lands, move_from_library, pin_top},
        inspect::{library_card, now, top_spell, zone_of},
        play::{attack_with, choose},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            card::SpellProfile,
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };
    for (bite_first, stop) in [(true, false), (false, false), (true, true)] {
        let mut s = five_color_unfunded_setup(&[
            "Etali, Primal Storm",
            "Twinmaw Stormbrood",
            "Gray Ogre",
            "Counterspell",
        ]);
        let counter = move_from_library(&mut s, 1, "Counterspell", ZoneType::Hand);
        force_lands(&mut s, 1, "Island", 2);
        let etali = s.force_permanent_on_battlefield(0, "Etali, Primal Storm");
        s.game_mut().state.permanents[etali]
            .as_mut()
            .unwrap()
            .without_continuous_control = false;
        let dragon = pin_top(&mut s, &["Twinmaw Stormbrood"])[0];
        let ogre = library_card(&s, 1, "Gray Ogre");
        s.game_mut()
            .state
            .zones
            .reposition(ZoneType::Library, PlayerId(1), ogre, usize::MAX);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, etali);
        s.pass_priority();
        s.pass_priority();
        let (dragon, ogre) = (now(&s, dragon), now(&s, ogre));
        assert_eq!(s.action_space().actions.len(), 4);
        for bite in [bite_first, !bite_first] {
            if stop && !bite {
                choose(&mut s, |a| matches!(a, Action::Decline { .. }));
                assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
                break;
            }
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            if bite {
                choose(
                    &mut s,
                    |a| matches!(a, Action::CastSpell { object, profile: SpellProfile::Omen, .. } if *object == dragon),
                );
                assert!(s.choose_target(Target::Permanent(etali)));
            } else {
                choose(
                    &mut s,
                    |a| matches!(a, Action::SelectCard { object, .. } if *object == ogre),
                );
            }
            assert_eq!(top_spell(&s).controller, PlayerId(0));
            assert!(top_spell(&s).spent.is_empty());
            assert_eq!(
                top_spell(&s).profile,
                if bite {
                    SpellProfile::Omen
                } else {
                    SpellProfile::Front
                }
            );
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(s.game().state.stack_objects.len(), if stop { 1 } else { 2 });
        if stop {
            s.pass_priority();
            choose(
                &mut s,
                |a| matches!(a, Action::CastSpell { object, .. } if *object == counter),
            );
            let bite = now(&s, dragon);
            assert!(s.choose_target(Target::StackSpell(bite)));
            while !s.game().state.stack_objects.is_empty() {
                assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
                s.pass_priority();
            }
            assert_eq!(zone_of(&s, dragon), Some(ZoneType::Graveyard));
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
            assert!(s.game().state.cast_caller.is_none());
            s.advance_to_active_step(0, StepKind::PostcombatMain);
            s.advance_to_active_step(0, StepKind::DeclareAttackers);
            for player in 0..2 {
                crate::support::game::pin_library_top(&mut s, player, &["Forest"]);
            }
            attack_with(&mut s, etali);
            s.pass_priority();
            s.pass_priority();
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
        }
    }
}

/// Etali exiles both top cards; lands are never offered, so two lands leave
/// nothing to cast and one spell is the only offer.
#[test]
fn etali_offers_only_the_exiled_nonland_cards() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, pin_library_top},
        inspect::{now, zone_of},
        play::{attack_with, choose, settle},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };
    for bolt in [false, true] {
        let mut s = five_color_unfunded_setup(&["Etali, Primal Storm", "Lightning Bolt"]);
        let etali = s.force_permanent_on_battlefield(0, "Etali, Primal Storm");
        clear_summoning_sickness(&mut s, etali);
        let top = if bolt { "Lightning Bolt" } else { "Forest" };
        let mine = pin_library_top(&mut s, 0, &[top])[0];
        let theirs = pin_library_top(&mut s, 1, &["Forest"])[0];
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, etali);
        s.pass_priority();
        s.pass_priority();
        if bolt {
            assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
            let bolt = now(&s, mine);
            choose(
                &mut s,
                |a| matches!(a, Action::SelectCard { object, .. } if *object == bolt),
            );
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        assert_eq!(zone_of(&s, now(&s, theirs)), Some(ZoneType::Exile));
        settle(&mut s);
        s.advance_to_active_step(0, StepKind::PostcombatMain);
        s.assert_life(1, if bolt { 20 - 6 - 3 } else { 20 - 6 });
        // A fresh trigger doesn't offer any of the cards left in exile.
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        pin_library_top(&mut s, 0, &["Forest"]);
        pin_library_top(&mut s, 1, &["Forest"]);
        attack_with(&mut s, etali);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert_eq!(zone_of(&s, theirs), Some(ZoneType::Exile));
    }
}

#[test]
fn etali_casts_during_resolution_and_later_spells_can_target_earlier_spells() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, pin_library_top},
        inspect::{can_cast, keywords, now, offered_cards, offered_targets, top_spell, zone_of},
        play::{attack_with, choose, resolve_top, select_card},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{
            card::Keyword,
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    for (first, second) in [
        ("Lightning Bolt", "Negate"),
        ("Raging Goblin", "Unflinching Courage"),
    ] {
        let mut s = five_color_unfunded_setup(&["Etali, Primal Storm", first, second]);
        let etali = s.force_permanent_on_battlefield(0, "Etali, Primal Storm");
        clear_summoning_sickness(&mut s, etali);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let earlier = pin_library_top(&mut s, 0, &[first])[0];
        let later = pin_library_top(&mut s, 1, &[second])[0];
        attack_with(&mut s, etali);
        resolve_top(&mut s);
        let mut declined = s.clone();
        choose(&mut declined, |a| matches!(a, Action::Decline { .. }));
        declined.advance_to_active_step(0, StepKind::PostcombatMain);
        assert_eq!(zone_of(&declined, earlier), Some(ZoneType::Exile));
        assert!(!can_cast(&declined, earlier));
        if second == "Negate" {
            assert!(
                !offered_cards(&s).contains(&now(&s, later)),
                "Negate initially has no spell to target"
            );
        }
        select_card(&mut s, earlier);
        if first == "Lightning Bolt" {
            assert!(s.choose_target(Target::Player(PlayerId(1))));
        }
        assert_eq!(s.current_step(), StepKind::DeclareAttackers);
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let spell = now(&s, earlier);
        assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
        select_card(&mut s, later);
        if second == "Negate" {
            assert_eq!(offered_targets(&s), [Target::StackSpell(spell)]);
            assert!(s.choose_target(Target::StackSpell(spell)));
            assert_eq!(top_spell(&s).spent.total(), 0);
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, earlier), Some(ZoneType::Graveyard));
            s.assert_life(1, 20);
        } else {
            assert!(!offered_targets(&s).contains(&Target::StackSpell(spell)));
            assert_eq!(offered_targets(&s), [Target::Permanent(etali)]);
            assert!(s.choose_target(Target::Permanent(etali)));
            resolve_top(&mut s);
            assert_eq!(zone_of(&s, earlier), Some(ZoneType::Stack));
            resolve_top(&mut s);
            let goblin = s.battlefield_permanents_named(0, first)[0];
            assert!(keywords(&s, goblin).has(Keyword::Haste));
            assert!(
                !s.game().state.permanents[goblin]
                    .as_ref()
                    .unwrap()
                    .attacking
            );
        }
        assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    }
}

#[test]
fn etali_free_casts_force_x_to_zero_and_keep_additional_costs() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_unfunded_setup, pin_library_top},
        inspect::{card_of, now, offered_cards, top_spell, zone_of},
        play::{attack_with, choose, resolve_top, select_card, target_opponent},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        flow::turn::StepKind,
        state::{card::SpellProfile, player::ManaPayment, zone::ZoneType},
    };

    for name in [
        "Exsanguinate",
        "Altar's Reap",
        "Alchemist's Retrieval",
        "Burst Lightning",
    ] {
        let mut s = five_color_unfunded_setup(&["Etali, Primal Storm", name, "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let etali = s.force_permanent_on_battlefield(0, "Etali, Primal Storm");
        clear_summoning_sickness(&mut s, etali);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let sacrifice = card_of(&s, ogre);
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        let card = pin_library_top(&mut s, 0, &[name])[0];
        pin_library_top(&mut s, 1, &["Forest"]);
        s.set_player_mana_pool(0, "8UBR");
        attack_with(&mut s, etali);
        resolve_top(&mut s);
        assert_eq!(offered_cards(&s), [now(&s, card)]);
        select_card(&mut s, card);
        match name {
            "Altar's Reap" => {
                assert!(offered_cards(&s).contains(&sacrifice));
                select_card(&mut s, sacrifice);
                assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
            }
            "Alchemist's Retrieval" => {
                assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
                assert!(s.choose_target(managym::state::game_object::Target::Permanent(ogre)));
            }
            "Burst Lightning" => {
                choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
                target_opponent(&mut s);
            }
            _ => assert_eq!(s.action_space().kind, ActionSpaceKind::Priority),
        }
        let spell = top_spell(&s);
        assert_eq!(spell.object, now(&s, card));
        assert_eq!(spell.x, 0);
        assert_eq!(spell.profile, SpellProfile::Front);
        assert_eq!(
            spell.spent.total(),
            if name == "Burst Lightning" { 4 } else { 0 }
        );
        assert_eq!(spell.kicked, name == "Burst Lightning");
    }
}

#[test]
fn ghalta_counts_negative_power_but_a_negative_total_cannot_increase_its_cost() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand, until_end_of_turn},
        play::castable,
    };
    use managym::state::effect::Modification;

    let mut s = five_color_unfunded_setup(&["Ghalta, Primal Hunger", "Hill Giant", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    until_end_of_turn(&mut s, ogre, Modification::pump(-4, 0));
    let ghalta = move_to_hand(&mut s, "Ghalta, Primal Hunger");
    s.set_player_mana_pool(0, "10GG");
    assert!(castable(&mut s, ghalta));
    s.set_player_mana_pool(0, "9GG");
    assert!(!castable(&mut s, ghalta));
    s.force_permanent_on_battlefield(0, "Hill Giant");
    s.set_player_mana_pool(0, "7GG");
    assert!(!castable(&mut s, ghalta), "3 plus -2 is 1");
    s.set_player_mana_pool(0, "9GG");
    assert!(castable(&mut s, ghalta));
}

#[test]
fn ghalta_keeps_its_discount_after_sacrificing_a_creature_for_mana() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_to_hand},
        inspect::{card_of, top_spell, zone_of},
        play::{activate, cast_card, choose_mode, pay_rest, select_card},
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_unfunded_setup(&[
        "Ghalta, Primal Hunger",
        "Bolg's Company",
        "Swab Goblin",
        "Gray Ogre",
    ]);
    let company = s.force_permanent_on_battlefield(0, "Bolg's Company");
    let goblin = s.force_permanent_on_battlefield(0, "Swab Goblin");
    let sacrificed = card_of(&s, goblin);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "2GG");
    let ghalta = move_to_hand(&mut s, "Ghalta, Primal Hunger");
    cast_card(&mut s, ghalta);
    activate(&mut s, company, 0);
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        select_card(&mut s, sacrificed);
    }
    if s.action_space().kind == ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    if s.game().state.stack_objects.is_empty() {
        pay_rest(&mut s);
    }
    assert_eq!(zone_of(&s, sacrificed), Some(ZoneType::Graveyard));
    assert_eq!(top_spell(&s).spent.total(), 6);
}

#[test]
fn ghalta_reduces_the_taxed_alternative_cost_without_changing_its_mana_value() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_card, move_to_hand},
        inspect::{card_of, top_spell},
        play::{cast_card, castable},
    };
    use managym::flow::cast_permission::PlayGrant;
    use managym::state::{
        ability::Actor,
        cost_modification::{CostModification, CostSubject},
        game_object::PlayerId,
        mana::ManaCost,
        permission::{PlayCost, PlayDuration, PlayTerms},
        player::ManaPayment,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&[
        "Ghalta, Primal Hunger",
        "Thalia, Guardian of Thraben",
        "Hill Giant",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Hill Giant");
    let thalia = s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    let tax = card_of(&s, thalia);
    s.game_mut().state[tax].statics = vec![CostModification::increase(
        CostSubject::spells(CardPredicate::creature()),
        ManaCost::parse("{1}"),
    )
    .who(Actor::AnyPlayer)
    .into()];
    let ghalta = move_to_hand(&mut s, "Ghalta, Primal Hunger");
    let ghalta = move_card(&mut s, ghalta, ZoneType::Exile);
    s.game_mut().state.cast_permissions.grant(PlayGrant::new(
        ghalta,
        PlayerId(0),
        PlayDuration::ThisTurn,
        PlayTerms {
            cost: PlayCost::Mana(ManaCost::parse("{2}{G}")),
            ..Default::default()
        },
    ));
    s.set_player_mana_pool(0, "1");
    assert!(!castable(&mut s, ghalta));
    s.set_player_mana_pool(0, "G");
    cast_card(&mut s, ghalta);
    let spell = top_spell(&s);
    assert_eq!(spell.spent.total(), 1);
    assert_eq!(s.game().state[spell.object].mana_value_with_x(spell.x), 12);
}

#[test]
fn an_illegal_creature_target_cancels_the_moments_and_fleeting_distraction() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{card_of, hand},
        play::{cast, settle},
    };
    use managym::state::{game_object::Target, player::ManaPayment, zone::ZoneType};

    for name in [
        "Moment of Craving",
        "Moment of Triumph",
        "Fleeting Distraction",
    ] {
        let mut s = five_color_setup(&[name, "Gray Ogre"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let card = card_of(&s, ogre);
        cast(&mut s, name);
        assert!(s.choose_target(Target::Permanent(ogre)));
        let hand_size = hand(&s, 0).len();
        move_card(&mut s, card, ZoneType::Hand);
        settle(&mut s);
        s.assert_life(0, 20);
        assert_eq!(hand(&s, 0).len(), hand_size, "{name}");
    }
}

#[test]
fn moment_of_craving_triggers_a_pridemate_it_also_kills() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{cast, resolve_top, settle},
    };
    use managym::state::{
        game_object::Target, player::ManaPayment, stack_object::StackObject, zone::ZoneType,
    };

    let mut s = five_color_setup(&["Moment of Craving", "Ajani's Pridemate"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let pridemate = s.force_permanent_on_battlefield(0, "Ajani's Pridemate");
    let card = card_of(&s, pridemate);
    cast(&mut s, "Moment of Craving");
    assert!(s.choose_target(Target::Permanent(pridemate)));
    resolve_top(&mut s);
    s.assert_life(0, 22);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn zetalpa_tramples_over_a_blocker_lost_to_first_strike() {
    use crate::support::{
        game::{clear_summoning_sickness, combat_priority_setup},
        inspect::{card_of, zone_of},
        play::attack_with,
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = combat_priority_setup(&["Zetalpa, Primal Dawn", "Wind Drake"]);
    let zetalpa = s.force_permanent_on_battlefield(0, "Zetalpa, Primal Dawn");
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    let blocker = card_of(&s, drake);
    clear_summoning_sickness(&mut s, zetalpa);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, zetalpa);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_until(
        |s| zone_of(s, blocker) == Some(ZoneType::Graveyard),
        "first strike kills the blocker".into(),
    );
    s.assert_life(1, 18);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    s.assert_life(1, 14);
}

#[test]
fn kitesail_corsair_can_attack_under_a_flyer_restriction_and_triggers_teo() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{card_of, keywords},
        play::attack_with,
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            card::{Keyword, Restriction, StaticAbility, StaticRestriction, StaticScope},
            predicate::CardPredicate,
            stack_object::StackObject,
        },
    };

    let mut s = five_color_setup(&["Kitesail Corsair", "Teo, Spirited Glider", "Wind Drake"]);
    let corsair = s.force_permanent_on_battlefield(0, "Kitesail Corsair");
    let teo = s.force_permanent_on_battlefield(0, "Teo, Spirited Glider");
    let drake = s.force_permanent_on_battlefield(0, "Wind Drake");
    // Supply a nonattacking source for the rule: creatures with flying can't attack.
    let shield = s.force_permanent_on_battlefield(1, "Forest");
    let card = card_of(&s, shield);
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::Restriction(StaticRestriction {
            scope: StaticScope::matching(
                Default::default(),
                CardPredicate {
                    keyword: Some(Keyword::Flying),
                    ..CardPredicate::creature()
                },
                false,
            ),
            kind: Restriction::CantAttack,
            unless: None,
        }));
    for creature in [corsair, teo, drake] {
        clear_summoning_sickness(&mut s, creature);
    }
    assert!(!keywords(&s, corsair).has(Keyword::Flying));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert!(s.action_space().actions.iter().all(|action| !matches!(
        action, managym::agent::action::Action::DeclareAttacker { permanent, attack: Some(_), .. } if *permanent != corsair
    )));
    attack_with(&mut s, corsair);
    assert!(keywords(&s, corsair).has(Keyword::Flying));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
}

/// Each time Silverclad Ferocidons is dealt damage (even non-lethal) the
/// opponent chooses and sacrifices one of their own permanents; yours stay.
#[test]
fn silverclad_ferocidons_makes_the_opponent_choose_a_sacrifice_when_dealt_damage() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, permanent_of, zone_of},
        play::{bolt, select_card, settle},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Silverclad Ferocidons",
        "Gray Ogre",
        "Hill Giant",
        "Lightning Bolt",
    ]);
    let dino = s.force_permanent_on_battlefield(0, "Silverclad Ferocidons");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let keep = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let lose = s.force_permanent_on_battlefield(1, "Hill Giant");
    let (mine_c, keep_c, lose_c) = (card_of(&s, mine), card_of(&s, keep), card_of(&s, lose));
    bolt(&mut s, dino);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, lose_c);
    settle(&mut s);
    assert!(
        permanent_of(&s, card_of(&s, dino)).is_some(),
        "8/5 survives 3 damage"
    );
    assert_eq!(zone_of(&s, lose_c), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, keep_c), Some(ZoneType::Battlefield));
    assert_eq!(zone_of(&s, mine_c), Some(ZoneType::Battlefield));
}

/// Drive combat until the opponent is asked to pick a sacrifice.
fn silverclad_double_block(
    blockers: [&str; 2],
) -> (
    crate::support::game::Scenario,
    [managym::state::game_object::ObjectId; 3],
    managym::state::game_object::PermanentId,
) {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::card_of,
        play::attack_with,
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};
    let mut s = five_color_setup(&[
        "Silverclad Ferocidons",
        "Gray Ogre",
        "Craw Wurm",
        "Sol Ring",
    ]);
    let dino = s.force_permanent_on_battlefield(0, "Silverclad Ferocidons");
    clear_summoning_sickness(&mut s, dino);
    let a = s.force_permanent_on_battlefield(1, blockers[0]);
    let b = s.force_permanent_on_battlefield(1, blockers[1]);
    let bystander = s.force_permanent_on_battlefield(1, "Sol Ring");
    let cards = [card_of(&s, a), card_of(&s, b), card_of(&s, bystander)];
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dino);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.declare_block();
    for _ in 0..30 {
        if !crate::support::inspect::offered_cards(&s).is_empty() {
            break;
        }
        match s.action_space().kind {
            ActionSpaceKind::Priority => s.pass_priority(),
            _ => s.step_action(0),
        }
    }
    assert!(!crate::support::inspect::offered_cards(&s).is_empty());
    (s, cards, dino)
}

/// Two blockers deal damage in one event: enrage triggers once, so the
/// opponent sacrifices exactly one permanent.
#[test]
fn silverclad_ferocidons_double_block_damage_triggers_enrage_once() {
    use crate::support::{
        inspect::offered_cards,
        play::{select_card, settle},
    };
    let (mut s, [_, _, bystander], dino) = silverclad_double_block(["Gray Ogre", "Gray Ogre"]);
    assert!(
        s.game().state.permanents[dino].is_some(),
        "8/5 survives 4 damage"
    );
    assert!(!offered_cards(&s).is_empty());
    select_card(&mut s, bystander);
    settle(&mut s);
    assert!(
        crate::support::inspect::offered_cards(&s).is_empty(),
        "one sacrifice only"
    );
}

/// Lethal damage still triggers enrage; the dead dinosaur and the blockers it
/// killed simultaneously are gone before the opponent picks a sacrifice.
#[test]
fn silverclad_ferocidons_killed_with_its_blockers_still_makes_the_opponent_sacrifice() {
    use crate::support::{
        inspect::{offered_cards, zone_of},
        play::{select_card, settle},
    };
    use managym::state::zone::ZoneType;
    let (mut s, [wurm, ogre, bystander], dino) =
        silverclad_double_block(["Craw Wurm", "Gray Ogre"]);
    assert!(
        s.game().state.permanents[dino].is_none(),
        "9 damage kills the dinosaur"
    );
    let offered = offered_cards(&s);
    for blocker in [wurm, ogre] {
        if zone_of(&s, blocker) == Some(ZoneType::Graveyard) {
            assert!(!offered.contains(&blocker), "a dead blocker is not offered");
        }
    }
    assert!(offered.contains(&bystander));
    select_card(&mut s, bystander);
    settle(&mut s);
    assert_eq!(zone_of(&s, bystander), Some(ZoneType::Graveyard));
}

#[test]
fn bombard_deals_four_only_to_a_target_creature() {
    use crate::support::{
        game::five_color_setup,
        inspect::{offered_targets, permanent},
        play::{cast, pay_rest, settle},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Bombard", "Wall of Stone", "Lumen-Class Frigate"]);
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.force_permanent_on_battlefield(1, "Lumen-Class Frigate");
    cast(&mut s, "Bombard");
    assert_eq!(offered_targets(&s), vec![Target::Permanent(wall)]);
    assert!(s.choose_target(Target::Permanent(wall)));
    pay_rest(&mut s);
    settle(&mut s);
    assert_eq!(permanent(&s, wall).damage, 4);
    s.assert_life(1, 20);
}
