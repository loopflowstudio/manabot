//! Tests for cards filed in `src/soi.rs`, in card order.

use crate::support::inspect::permanent_of;
use crate::support::{
    game::five_color_setup,
    inspect::{assert_choice_contract, library_card, permanent_named},
    play::{activate_first, pass_until, play_and_settle, select_card, settle},
};
use managym::agent::action::ActionSpaceKind;

#[test]
fn cr_707_9e_second_entry_copy_supersedes_altered_egos_counters() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{counters, now},
        play::{cast, choose_mode, resolve_top, spend_colorless},
    };
    use managym::{agent::action::ActionType, state::game_object::Target};

    let mut s =
        five_color_unfunded_setup(&["Altered Ego", "Clone", "Hill Giant", "Anthem of Champions"]);
    s.force_permanent_on_battlefield(0, "Anthem of Champions");
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "3U");
    let clone = cast(&mut s, "Clone");
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    let clone = permanent_of(&s, clone).unwrap();

    s.set_player_mana_pool(0, "4GU");
    let ego = cast(&mut s, "Altered Ego");
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let mut direct = s.clone();
    assert!(direct.choose_target(Target::Permanent(giant)));
    assert_eq!(counters(&direct, permanent_of(&direct, ego).unwrap()), 2);

    assert!(s.choose_target(Target::Permanent(clone)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(s.game().state[now(&s, ego)].name, "Clone");
    assert_choice_contract(&s);
    let mut declined = s.clone();
    assert!(declined.take_action_by_type(ActionType::DeclineChoice));
    let kept = permanent_of(&declined, ego).unwrap();
    assert_eq!(declined.game().characteristics(kept).name, "Clone");
    assert_eq!(counters(&declined, kept), 2);

    assert!(s.choose_target(Target::Permanent(giant)));
    let copied = permanent_of(&s, ego).unwrap();
    assert_eq!(s.game().characteristics(copied).name, "Hill Giant");
    assert_eq!(counters(&s, copied), 0);
}

/// Altered Ego's counters are part of its copy exception, so declining to
/// copy leaves a 0/0 that dies.
#[test]
fn altered_ego_without_a_copy_enters_without_counters_and_dies() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::zone_of,
        play::{cast, choose_mode, settle, spend_colorless},
    };
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Altered Ego"]);
    s.set_player_mana_pool(0, "5GU");
    let ego = cast(&mut s, "Altered Ego");
    choose_mode(&mut s, 3);
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, ego), Some(ZoneType::Graveyard));
}

#[test]
fn fetch_land_counts_the_found_land_and_triggers_tracker_twice() {
    let mut s = five_color_setup(&["Fabled Passage", "Tireless Tracker"]);
    for _ in 0..3 {
        s.force_permanent_on_battlefield(0, "Forest");
    }
    play_and_settle(&mut s, "Tireless Tracker");
    play_and_settle(&mut s, "Fabled Passage");
    s.pass_priority();
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
    let fetch = permanent_named(&s, "Fabled Passage");
    activate_first(&mut s, fetch);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_choice_contract(&s);
    let found = library_card(&s, 0, "Forest");
    select_card(&mut s, found);
    settle(&mut s);
    let id = permanent_of(&s, found).unwrap();
    assert!(!s.game().state.permanents[id].as_ref().unwrap().tapped);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 2);
}

#[test]
fn tireless_tracker_counts_both_clues_and_their_sacrifice_only_once_each() {
    use crate::support::{
        inspect::{card_of, counters, zone_of},
        play::{cast, offers_ability, play_land, resolve_top},
    };
    use managym::state::{
        card::CardType,
        game_object::{ObjectKind, Target},
        player::ManaPayment,
        subtype::{subtype_category, SubtypeCategory},
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Tireless Tracker", "Copy Artifact", "Deadly Dispute"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let tracker = s.force_permanent_on_battlefield(0, "Tireless Tracker");
    play_land(&mut s, "Forest");
    settle(&mut s);
    let clue = permanent_named(&s, "Clue Token");
    assert_eq!(subtype_category("Clue"), Some(SubtypeCategory::Artifact));
    assert!(s
        .game()
        .characteristics(clue)
        .types
        .types
        .contains(&CardType::Artifact));

    let copied = cast(&mut s, "Copy Artifact");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(clue)));
    settle(&mut s);
    let copy = permanent_of(&s, copied).unwrap();
    assert_ne!(s.game().state[card_of(&s, copy)].kind(), ObjectKind::Token);
    assert!(s.game().characteristics(copy).has_subtype("Clue"));

    assert!(offers_ability(&mut s, copy, 0));
    let copied_clue = card_of(&s, copy);
    cast(&mut s, "Deadly Dispute");
    select_card(&mut s, copied_clue);
    settle(&mut s);
    assert_eq!(zone_of(&s, copied), Some(ZoneType::Graveyard));
    assert!(!offers_ability(&mut s, copy, 0));
    assert_eq!(
        counters(&s, tracker),
        1,
        "a Clue sacrificed for a different cost"
    );

    activate_first(&mut s, clue);
    settle(&mut s);
    assert!(!offers_ability(&mut s, clue, 0));
    assert_eq!(counters(&s, tracker), 2);
}

#[test]
fn panther_pounce_does_not_investigate_if_all_its_targets_are_illegal() {
    use crate::support::{
        game::force_new_card_in_hand,
        inspect::zone_of,
        play::{cast, cast_card},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        player::ManaPayment,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Panther Pounce", "Gray Ogre", "Teferi's Protection"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let protection = force_new_card_in_hand(&mut s, 1, "Teferi's Protection");
    let pounce = cast(&mut s, "Panther Pounce");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.set_player_mana_pool(1, "2W");
    s.pass_priority();
    cast_card(&mut s, protection);
    settle(&mut s);
    assert_eq!(zone_of(&s, pounce), Some(ZoneType::Graveyard));
    for player in [0, 1] {
        assert!(s
            .battlefield_permanents_named(player, "Clue Token")
            .is_empty());
    }
}

#[test]
fn fevered_visions_draws_each_end_step_and_burns_an_opponent_with_four_cards() {
    use crate::support::play::resolve_everything;
    use managym::{
        flow::turn::StepKind,
        state::{game_object::PlayerId, zone::ZoneType},
    };
    for (held, life) in [(3, 18), (2, 20)] {
        let mut s = five_color_setup(&["Fevered Visions"]);
        s.force_permanent_on_battlefield(0, "Fevered Visions");
        s.advance_to_active_step(0, StepKind::End);
        let hand = s.zone_size(0, ZoneType::Hand);
        resolve_everything(&mut s);
        // Your own end step: you draw and take no damage, whatever your hand.
        s.assert_zone_size(0, ZoneType::Hand, hand + 1);
        s.assert_life(0, 20);
        s.advance_to_active_step(1, StepKind::End);
        s.game_mut().scenario_clear_hand(PlayerId(1));
        for _ in 0..held {
            crate::support::game::move_from_library(&mut s, 1, "Island", ZoneType::Hand);
        }
        resolve_everything(&mut s);
        s.assert_zone_size(1, ZoneType::Hand, held + 1);
        s.assert_life(1, life);
    }
}

/// "When this creature enters or dies, mill two cards": two separate
/// triggers, each milling its controller's library.
#[test]
fn foundations_5f_crow_of_dark_tidings() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{enter_and_settle, move_and_settle};
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&["Crow of Dark Tidings"]);
    let library = s.zone_size(0, ZoneType::Library);
    let crow = enter_and_settle(&mut s, "Crow of Dark Tidings");
    s.assert_zone_size(0, ZoneType::Library, library - 3);
    s.assert_zone_size(0, ZoneType::Graveyard, 2);
    s.assert_zone_size(1, ZoneType::Graveyard, 0);
    move_and_settle(&mut s, crow, ZoneType::Graveyard);
    s.assert_zone_size(0, ZoneType::Library, library - 5);
    s.assert_zone_size(0, ZoneType::Graveyard, 5);
}

#[test]
fn tireless_tracker_ignores_lands_entering_under_an_opponents_control() {
    use crate::support::play::move_and_settle;
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Tireless Tracker"]);
    s.force_permanent_on_battlefield(0, "Tireless Tracker");
    let theirs = library_card(&s, 1, "Forest");
    move_and_settle(&mut s, theirs, ZoneType::Battlefield);
    assert!(s.battlefield_permanents_named(0, "Clue Token").is_empty());
    assert!(s.battlefield_permanents_named(1, "Clue Token").is_empty());
    let ours = library_card(&s, 0, "Forest");
    move_and_settle(&mut s, ours, ZoneType::Battlefield);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

/// Altered Ego copying an X creature: the copied "enters with X counters"
/// reads the X chosen for Ego's spell (CR 107.3m) on top of Ego's own X
/// counters. The permanent's mana value still treats X as zero.
#[test]
fn altered_ego_copying_an_x_creature_reads_its_own_spells_x_twice() {
    use crate::support::{
        game::{five_color_unfunded_setup, set_counters},
        inspect::{counters, current_object},
        play::{cast, choose_mode, resolve_top, settle, spend_colorless},
    };
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_unfunded_setup(&["Altered Ego", "Wildwood Scourge"]);
    let scourge = s.force_permanent_on_battlefield(1, "Wildwood Scourge");
    set_counters(&mut s, scourge, CounterKind::PlusOnePlusOne, 2);
    s.set_player_mana_pool(0, "5GU");
    let ego = cast(&mut s, "Altered Ego");
    choose_mode(&mut s, 3);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(scourge)));
    settle(&mut s);
    let copy = permanent_of(&s, ego).unwrap();
    assert_eq!(s.game().characteristics(copy).name, "Wildwood Scourge");
    assert_eq!(counters(&s, copy), 6);
    assert_eq!(current_object(&s, ego).mana_value_with_x(0), 1);
    assert_eq!(s.game().characteristics(copy).pt(), (6, 6));
    assert_eq!(s.game().characteristics(scourge).pt(), (2, 2));
}

#[test]
fn altered_ego_only_copies_the_showing_face_and_cannot_return_transformed() {
    use crate::support::{
        game::{set_counters, until_end_of_turn},
        inspect::{current_object, zone_of},
        play::{cast, choose_mode, resolve_top, spend_colorless},
    };
    use managym::{
        flow::{turn::StepKind, zones::TransformCause},
        state::{
            effect::Modification, game_object::Target, permanent::CounterKind, zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Altered Ego", "Instigator Gang", "The Legend of Kuruk"]);
    let gang = s.force_permanent_on_battlefield(0, "Instigator Gang");
    s.game_mut()
        .transform_permanent(gang, TransformCause::Instruction);
    assert_eq!(s.game().characteristics(gang).name, "Wildblood Pack");
    let cast_as = |s: &mut crate::support::game::Scenario, donor| {
        let ego = cast(s, "Altered Ego");
        choose_mode(s, 0);
        spend_colorless(s);
        resolve_top(s);
        assert!(s.choose_target(Target::Permanent(donor)));
        settle(s);
        ego
    };
    let back_copy = cast_as(&mut s, gang);
    let back_copy = permanent_of(&s, back_copy).unwrap();
    assert_eq!(s.game().characteristics(back_copy).name, "Wildblood Pack");
    s.game_mut()
        .transform_permanent(back_copy, TransformCause::Instruction);
    assert_eq!(s.game().characteristics(back_copy).name, "Wildblood Pack");

    let kuruk = s.force_permanent_on_battlefield(0, "The Legend of Kuruk");
    until_end_of_turn(&mut s, kuruk, Modification::BecomeCreature);
    until_end_of_turn(
        &mut s,
        kuruk,
        Modification::SetBasePt {
            power: Some(2),
            toughness: Some(2),
        },
    );
    let saga_copy = cast_as(&mut s, kuruk);
    let saga = permanent_of(&s, saga_copy).unwrap();
    assert_eq!(s.game().characteristics(saga).name, "The Legend of Kuruk");
    set_counters(&mut s, saga, CounterKind::Lore, 2);
    s.advance_to_active_step(0, StepKind::Main);
    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    settle(&mut s);
    assert_eq!(zone_of(&s, saga_copy), Some(ZoneType::Exile));
    assert_eq!(current_object(&s, saga_copy).name, "Altered Ego");
}
