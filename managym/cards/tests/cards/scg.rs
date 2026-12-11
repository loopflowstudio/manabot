//! Scourge card behavior.

#[test]
fn stifle_counters_the_ability_and_the_sacrifice_stays_paid() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        inspect::{card_of, offered_targets, zone_of},
        play::{activate, cast, cast_card, castable, play_land, select_card, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Stifle",
        "Goblin Bombardment",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let bombardment = s.force_permanent_on_battlefield(0, "Goblin Bombardment");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let fodder = card_of(&s, ogre);
    let stifle = force_new_card_in_hand(&mut s, 0, "Stifle");
    play_land(&mut s, "Island");
    assert!(s.game().state.stack_objects.is_empty());
    assert!(!castable(&mut s, stifle));
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(!castable(&mut s, stifle));
    activate(&mut s, bombardment, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    select_card(&mut s, fodder);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    let ability = Target::StackAbility(s.game().state.stack_objects.last().unwrap().id());
    cast_card(&mut s, stifle);
    assert_eq!(offered_targets(&s), vec![ability]);
    assert!(s.choose_target(ability));
    settle(&mut s);
    s.assert_life(1, 17);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
}

#[test]
fn foundations_5d_fierce_empath() {
    crate::assert_optional_revealed_search(
        "Fierce Empath",
        &["Shivan Dragon", "Rune-Scarred Demon"],
        &["Gray Ogre", "Blasphemous Edict"],
    );
}

#[test]
fn dragon_mage_combat_damage_discards_both_hands_and_draws_seven() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
        inspect::{hand, zone_of},
        play::{attack_with, settle},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Dragon Mage", "Gray Ogre", "Hill Giant"]);
    let dragon = s.force_permanent_on_battlefield(0, "Dragon Mage");
    clear_summoning_sickness(&mut s, dragon);
    let p0_old = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let p1_old = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, dragon);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    settle(&mut s);
    assert_eq!(s.life(1), 15);
    assert_eq!(zone_of(&s, p0_old), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, p1_old), Some(ZoneType::Graveyard));
    assert_eq!(hand(&s, 0).len(), 7);
    assert_eq!(hand(&s, 1).len(), 7);
}

#[test]
fn dragon_mage_checks_both_failed_draws_after_the_trigger_finishes() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, move_card},
        inspect::{hand, library},
        play::{attack_with, resolve_top},
    };
    use managym::{flow::turn::StepKind, state::zone::ZoneType};

    for (counts, winner) in [([7, 6], Some(0)), ([6, 7], Some(1)), ([6, 6], None)] {
        let mut s = five_color_setup(&["Dragon Mage"]);
        let dragon = s.force_permanent_on_battlefield(0, "Dragon Mage");
        clear_summoning_sickness(&mut s, dragon);
        for (seat, count) in counts.into_iter().enumerate() {
            for card in library(&s, seat).into_iter().skip(count) {
                move_card(&mut s, card, ZoneType::Exile);
            }
        }
        s.advance_to_active_step(0, StepKind::DeclareAttackers);
        attack_with(&mut s, dragon);
        s.advance_to_active_step(0, StepKind::CombatDamage);
        assert_eq!(s.game().state.stack_objects.len(), 1);
        assert!(!s.game().is_game_over());
        resolve_top(&mut s);
        assert!(s.game().is_game_over());
        assert_eq!(s.game().winner_index(), winner);
        for (seat, count) in counts.into_iter().enumerate() {
            assert_eq!(hand(&s, seat).len(), count);
        }
    }
}

#[test]
fn sliver_overlord_finds_slivers_and_keeps_stolen_ones() {
    use crate::support::{
        game::five_color_setup,
        inspect::{library_card, now, zone_of},
        play::{activate, pass_until, select_card, settle, spend_colorless},
    };
    use managym::{
        agent::action::ActionSpaceKind,
        flow::turn::StepKind,
        state::{game_object::Target, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Sliver Overlord", "Mutavault", "Taurean Mauler"]);
    let overlord = s.force_permanent_on_battlefield(0, "Sliver Overlord");
    let mauler = s.force_permanent_on_battlefield(1, "Taurean Mauler");
    let found = library_card(&s, 0, "Taurean Mauler");
    s.set_player_mana_pool(0, "3");
    activate(&mut s, overlord, 0);
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, found);
    settle(&mut s);
    assert_eq!(zone_of(&s, now(&s, found)), Some(ZoneType::Hand));
    s.set_player_mana_pool(0, "3");
    activate(&mut s, overlord, 1);
    assert!(s.choose_target(Target::Permanent(mauler)));
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(
        s.battlefield_permanents_named(0, "Taurean Mauler"),
        [mauler]
    );
}
