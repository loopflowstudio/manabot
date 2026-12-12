//! Tests for cards filed in `src/cn2.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    play::{cast_owned, choose_mode, settle, spend_colorless},
};

fn tremors(x: usize) -> crate::support::game::Scenario {
    let mut s = five_color_setup(&[
        "Subterranean Tremors",
        "Gray Ogre",
        "Giant Spider",
        "Wind Drake",
        "Sol Ring",
    ]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Wind Drake");
    s.force_permanent_on_battlefield(1, "Sol Ring");
    s.set_player_mana_pool(0, "RRRRRRRRR");
    cast_owned(&mut s, "Subterranean Tremors");
    choose_mode(&mut s, x);
    spend_colorless(&mut s);
    settle(&mut s);
    s
}

#[test]
fn subterranean_tremors_spares_fliers_and_only_four_or_more_destroys_artifacts() {
    let small = tremors(3);
    assert!(small
        .battlefield_permanents_named(1, "Gray Ogre")
        .is_empty());
    assert_eq!(small.battlefield_permanents_named(1, "Wind Drake").len(), 1);
    assert_eq!(small.battlefield_permanents_named(1, "Sol Ring").len(), 1);
    let four = tremors(4);
    assert!(four.battlefield_permanents_named(1, "Sol Ring").is_empty());
    assert!(four
        .battlefield_permanents_named(0, "Lizard Token")
        .is_empty());
}

#[test]
fn subterranean_tremors_with_eight_makes_a_lizard() {
    let s = tremors(8);
    assert_eq!(s.battlefield_permanents_named(0, "Lizard Token").len(), 1);
}
