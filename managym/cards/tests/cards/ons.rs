//! Tests for cards filed in `src/ons.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::{keywords, permanent, tapped},
    play::{cast_owned, settle},
};
use managym::{
    flow::turn::StepKind,
    state::{card::Keyword, game_object::PlayerId},
};

#[test]
fn goblin_sharpshooter_untaps_when_a_creature_dies_but_skips_its_untap_step() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{activate, bolt},
    };
    use managym::state::game_object::Target;

    let mut s = five_color_setup(&["Goblin Sharpshooter", "Gray Ogre", "Lightning Bolt"]);
    let shooter = s.force_permanent_on_battlefield(0, "Goblin Sharpshooter");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, shooter);
    activate(&mut s, shooter, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 19);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(tapped(&s, shooter));

    bolt(&mut s, ogre);
    settle(&mut s);
    assert!(!tapped(&s, shooter));
    activate(&mut s, shooter, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    s.assert_life(1, 18);
}

#[test]
fn insurrection_untaps_and_steals_every_creature_with_haste_this_turn() {
    let mut s = five_color_setup(&["Insurrection", "Gray Ogre"]);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[theirs]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_owned(&mut s, "Insurrection");
    settle(&mut s);
    assert!(!tapped(&s, theirs));
    assert_eq!(permanent(&s, theirs).controller, PlayerId(0));
    assert_eq!(permanent(&s, mine).controller, PlayerId(0));
    assert!(keywords(&s, theirs).has(Keyword::Haste));
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(permanent(&s, theirs).controller, PlayerId(1));
}

#[test]
fn gratuitous_violence_checks_the_departed_firebrands_effective_type_and_controller() {
    use crate::support::{
        game::{move_card, until_end_of_turn},
        inspect::card_of,
        play::{activate, fork_choosing},
    };
    use managym::{
        agent::action::Action,
        state::{card::CardType, effect::Modification, game_object::Target, zone::ZoneType},
    };

    for (controller, creature, damage) in [(0, true, 2), (0, false, 1), (1, true, 1)] {
        let mut s = five_color_setup(&["Gratuitous Violence", "Fanatical Firebrand"]);
        s.force_permanent_on_battlefield(0, "Gratuitous Violence");
        s.advance_to_active_step(controller, StepKind::Main);
        let firebrand = s.force_permanent_on_battlefield(controller, "Fanatical Firebrand");
        let source = card_of(&s, firebrand);
        let artifact = Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        };
        if !creature {
            until_end_of_turn(&mut s, firebrand, artifact.clone());
        }
        activate(&mut s, firebrand, 0);
        assert!(s.choose_target(Target::Player(PlayerId(0))));
        assert_eq!(
            s.game()
                .object_lki(source)
                .unwrap()
                .battlefield
                .types
                .is_creature(),
            creature
        );
        let mut returned = fork_choosing(&s, |a| matches!(a, Action::PassPriority { .. }));
        let new_source = move_card(&mut returned, source, ZoneType::Battlefield);
        assert_ne!(source, new_source);
        let new_permanent = returned
            .game()
            .lookup_current_permanent(new_source)
            .unwrap();
        if creature {
            until_end_of_turn(&mut returned, new_permanent, artifact);
        }
        assert_ne!(
            returned.game().characteristics(new_permanent).is_creature(),
            creature
        );
        for branch in [&mut s, &mut returned] {
            settle(branch);
            branch.assert_life(0, 20 - damage);
        }
    }
}

#[test]
fn gratuitous_violence_leaves_a_friendly_lightning_bolt_at_three_damage() {
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Gratuitous Violence", "Lightning Bolt", "Wall of Stone"]);
    s.force_permanent_on_battlefield(0, "Gratuitous Violence");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    cast_owned(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(wall)));
    settle(&mut s);
    assert_eq!(permanent(&s, wall).damage, 3);
}

#[test]
fn gratuitous_violence_doubles_a_creatures_entry_damage_to_a_friendly_permanent() {
    use crate::support::play::{cast, pass_until, spend_colorless};
    use managym::{agent::action::ActionSpaceKind, state::game_object::Target};

    let mut s = five_color_setup(&["Gratuitous Violence", "Mongoose Lizard", "Wall of Stone"]);
    s.force_permanent_on_battlefield(0, "Gratuitous Violence");
    let wall = s.force_permanent_on_battlefield(0, "Wall of Stone");
    cast(&mut s, "Mongoose Lizard");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(wall)));
    settle(&mut s);
    assert_eq!(permanent(&s, wall).damage, 2);
}

#[test]
fn foundations_permanent_arcanis_the_omnipotent() {
    use crate::support::game::{five_color_setup, ready};
    use crate::support::inspect::{card_of, zone_of};
    use crate::support::play::{activate, settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Arcanis the Omnipotent"]);
    let source = s.force_permanent_on_battlefield(0, "Arcanis the Omnipotent");
    ready(&mut s, "Arcanis the Omnipotent");
    let card = card_of(&s, source);
    let hand = s.zone_size(0, ZoneType::Hand);
    activate(&mut s, source, 0);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 3);
    s.set_player_mana_pool(0, "2UU");
    activate(&mut s, source, 1);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    let mut removed = s.clone();
    crate::support::game::move_card(&mut removed, card, ZoneType::Graveyard);
    let mut returned = removed.clone();
    let new_card = crate::support::game::move_card(&mut returned, card, ZoneType::Battlefield);
    assert_ne!(new_card, card);
    settle(&mut returned);
    assert!(returned.game().lookup_current_permanent(new_card).is_ok());
    settle(&mut removed);
    assert_eq!(zone_of(&removed, card), Some(ZoneType::Graveyard));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
    for zone in [ZoneType::Hand, ZoneType::Graveyard, ZoneType::Exile] {
        let mut off_board = s.clone();
        let object = crate::support::game::move_card(&mut off_board, card, zone);
        off_board.set_player_mana_pool(0, "2UU");
        off_board.game_mut().scenario_refresh_priority().unwrap();
        assert!(!crate::support::inspect::has_action(
            &off_board,
            |a| matches!(
                a, managym::agent::action::Action::ActivateCardAbility { object: source, .. } if *source == object
            )
        ));
    }
}

#[test]
fn cr_615_10_daunting_defender_prevents_damage_to_its_own_clerics() {
    use crate::support::{
        game::five_color_setup,
        inspect::permanent,
        play::{cast, settle, spend_colorless},
    };

    let mut s = five_color_setup(&[
        "Daunting Defender",
        "Pyroclasm",
        "Ayli, Eternal Pilgrim",
        "Hill Giant",
    ]);
    let defender = s.force_permanent_on_battlefield(0, "Daunting Defender");
    let ours = s.force_permanent_on_battlefield(0, "Ayli, Eternal Pilgrim");
    let theirs = s.force_permanent_on_battlefield(1, "Ayli, Eternal Pilgrim");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Pyroclasm");
    spend_colorless(&mut s);
    settle(&mut s);
    for id in [defender, ours] {
        assert_eq!(permanent(&s, id).damage, 1);
    }
    for id in [theirs, giant] {
        assert_eq!(permanent(&s, id).damage, 2);
    }
}

/// Gratuitous Violence doubles combat damage a creature you control deals to
/// a player.
#[test]
fn gratuitous_violence_doubles_combat_damage_to_a_player() {
    use crate::support::{
        game::clear_summoning_sickness,
        play::{attack_with, pass_until},
    };
    use managym::agent::action::ActionSpaceKind;
    let mut s = five_color_setup(&["Gratuitous Violence", "Runeclaw Bear"]);
    s.force_permanent_on_battlefield(0, "Gratuitous Violence");
    let bear = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    clear_summoning_sickness(&mut s, bear);
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, bear);
    s.advance_to_active_step(0, StepKind::PostcombatMain);
    s.assert_life(1, 16);
}

/// Glory Seeker is a vanilla 2/2.
#[test]
fn glory_seeker_is_a_vanilla_two_two() {
    crate::printed_creature_combat("Glory Seeker", 2, 2, &[]);
}

/// Steely Resolve: creatures of the chosen type on both sides have shroud;
/// other creatures stay targetable.
#[test]
fn steely_resolve_gives_shroud_to_the_chosen_type_on_both_sides() {
    use crate::support::play::choose_entry_value;

    let mut s = five_color_setup(&["Steely Resolve", "Gray Ogre", "Goblin Sharpshooter"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let bears = s.force_permanent_on_battlefield(1, "Goblin Sharpshooter");
    crate::support::play::cast(&mut s, "Steely Resolve");
    crate::support::play::spend_colorless(&mut s);
    crate::support::play::resolve_top(&mut s);
    choose_entry_value(&mut s, "Ogre");
    settle(&mut s);
    assert!(keywords(&s, ogre).has(Keyword::Shroud));
    assert!(keywords(&s, theirs).has(Keyword::Shroud));
    assert!(!keywords(&s, bears).has(Keyword::Shroud));
}
