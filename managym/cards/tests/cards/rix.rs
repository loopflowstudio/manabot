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
        .summoning_sick = true;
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
            .summoning_sick = false;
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
    }
}
