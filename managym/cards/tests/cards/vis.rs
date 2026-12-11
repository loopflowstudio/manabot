//! Tests for cards filed in `src/vis.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    play::{cast_owned, choose_mode, settle},
};
use managym::state::zone::ZoneType;

#[test]
fn prosperity_has_each_player_draw_x() {
    let mut s = five_color_setup(&["Prosperity"]);
    s.set_player_mana_pool(0, "2U");
    cast_owned(&mut s, "Prosperity");
    let hands = [
        s.zone_size(0, ZoneType::Hand),
        s.zone_size(1, ZoneType::Hand),
    ];
    choose_mode(&mut s, 2);
    settle(&mut s);
    // Prosperity left the hand as it was announced (CR 601.2a).
    s.assert_zone_size(0, ZoneType::Hand, hands[0] + 2);
    s.assert_zone_size(1, ZoneType::Hand, hands[1] + 2);
}

#[test]
fn prosperity_draws_the_game_when_both_libraries_run_out() {
    use crate::support::{
        game::{move_card, move_to_hand},
        inspect::library,
        play::cast_card,
    };

    let mut s = five_color_setup(&["Prosperity"]);
    let prosperity = move_to_hand(&mut s, "Prosperity");
    for player in 0..2 {
        for card in library(&s, player).into_iter().skip(1) {
            move_card(&mut s, card, ZoneType::Exile);
        }
    }
    s.set_player_mana_pool(0, "2U");
    cast_card(&mut s, prosperity);
    let hands = [0, 1].map(|player| s.zone_size(player, ZoneType::Hand));
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert!(s.game().is_game_over());
    assert_eq!(s.game().winner_index(), None);
    for (player, before) in hands.into_iter().enumerate() {
        s.assert_zone_size(player, ZoneType::Hand, before + 1);
    }
}

/// Emerald Charm untaps a permanent, destroys a non-Aura enchantment (not an
/// Aura) or removes a creature's flying for the turn.
#[test]
fn emerald_charm_modes_untap_destroy_non_auras_and_remove_flying() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, keywords, tapped, zone_of},
        play::{cast, choose_mode, settle},
    };
    use managym::state::{card::Keyword, game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&[
        "Emerald Charm",
        "Wind Drake",
        "Intruder Alarm",
        "Pacifism",
        "Gray Ogre",
    ]);
    let drake = s.force_permanent_on_battlefield(1, "Wind Drake");
    let alarm = s.force_permanent_on_battlefield(1, "Intruder Alarm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let pacifism = s.force_permanent_on_battlefield(1, "Pacifism");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;

    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert!(!tapped(&s, ogre));

    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 1);
    assert!(!s.choose_target(Target::Permanent(pacifism)));
    assert!(s.choose_target(Target::Permanent(alarm)));
    let alarm_card = card_of(&s, alarm);
    settle(&mut s);
    assert_eq!(zone_of(&s, alarm_card), Some(ZoneType::Graveyard));

    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 2);
    assert!(s.choose_target(Target::Permanent(drake)));
    settle(&mut s);
    assert!(!keywords(&s, drake).has(Keyword::Flying));
}

/// Man-o'-War returns a creature to its owner's hand when it enters, itself
/// included when it is the only creature.
#[test]
fn man_o_war_bounces_a_creature_even_itself() {
    use crate::support::{
        game::five_color_setup,
        inspect::{card_of, zone_of},
        play::{enter_until_target, settle},
    };
    use managym::state::{game_object::Target, zone::ZoneType};
    let mut s = five_color_setup(&["Man-o'-War", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);
    enter_until_target(&mut s, "Man-o'-War");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Hand));

    let mut s = five_color_setup(&["Man-o'-War"]);
    let id = enter_until_target(&mut s, "Man-o'-War");
    let man = crate::support::inspect::permanent_of(&s, id).unwrap();
    assert!(s.choose_target(Target::Permanent(man)));
    settle(&mut s);
    assert_eq!(zone_of(&s, id), Some(ZoneType::Hand));
}

#[test]
fn vampiric_tutor_puts_the_found_card_on_top_and_costs_two_life() {
    use crate::support::play::{select_card, spend_colorless};
    let mut s = five_color_setup(&["Vampiric Tutor", "Craw Wurm"]);
    let wurm = crate::support::inspect::library_card(&s, 0, "Craw Wurm");
    cast_owned(&mut s, "Vampiric Tutor");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, wurm);
    settle(&mut s);
    assert_eq!(crate::support::inspect::library_top(&s, 0), wurm);
    assert_eq!(s.life(0), 18);
}
