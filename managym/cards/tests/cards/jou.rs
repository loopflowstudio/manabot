//! Tests for cards filed in `src/jou.rs`, in card order.

use crate::support::play::temple_scries_one_and_pays_either_color;

/// Journey into Nyx's two Temples enter tapped, scry 1 as they enter (the
/// top card stays or goes to the bottom, as chosen) and pay either of their
/// two colors, and no other.
#[test]
fn temples_enter_tapped_scry_one_and_supply_either_color() {
    for (name, colors) in [("Temple of Epiphany", "UR"), ("Temple of Malady", "BG")] {
        temple_scries_one_and_pays_either_color(name, colors);
    }
}

/// Dictate of Kruphix has flash, and each player draws an additional card in
/// their own draw step, its controller included.
#[test]
fn dictate_of_kruphix_adds_a_draw_to_each_players_draw_step() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast_card, castable},
    };
    use managym::{
        flow::turn::StepKind,
        state::{player::ManaPayment, zone::ZoneType},
    };
    let mut s = five_color_setup(&["Dictate of Kruphix", "Gray Ogre"]);
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let dictate = force_new_card_in_hand(&mut s, 0, "Dictate of Kruphix");
    cast_card(&mut s, ogre);
    assert!(castable(&mut s, dictate), "flash");
    let mut s = five_color_setup(&["Dictate of Kruphix"]);
    s.force_permanent_on_battlefield(0, "Dictate of Kruphix");
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.zone_size(1, ZoneType::Hand), 2);
    s.advance_to_active_step(0, StepKind::Main);
    assert_eq!(s.zone_size(0, ZoneType::Hand), 2);
}

#[test]
fn banishing_light_exiles_its_target_until_it_leaves_and_binds_both_appearances() {
    crate::support::cards::assert_linked_exile_departure("Banishing Light", false, 0);
}

#[test]
fn banishing_light_returns_an_aura_only_if_its_owner_can_choose_a_legal_host() {
    crate::support::cards::assert_linked_exiled_aura_return("Banishing Light");
}

#[test]
fn mana_confluence_pays_one_life_for_any_color() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        inspect::can_cast,
        play::{cast_card, settle},
    };

    for spell in [
        "Healer's Hawk",
        "Wind Drake",
        "Typhoid Rats",
        "Raging Goblin",
        "Llanowar Elves",
    ] {
        let mut s = five_color_unfunded_setup(&["Mana Confluence", spell]);
        s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
        for _ in 0..if spell == "Wind Drake" { 3 } else { 1 } {
            s.force_permanent_on_battlefield(0, "Mana Confluence");
        }
        let card = force_new_card_in_hand(&mut s, 0, spell);
        s.game_mut().scenario_refresh_priority().unwrap();
        assert!(can_cast(&s, card), "{spell}");
        cast_card(&mut s, card);
        settle(&mut s);
        s.assert_life(0, if spell == "Wind Drake" { 17 } else { 19 });
    }
}
