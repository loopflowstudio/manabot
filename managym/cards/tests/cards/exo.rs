//! Tests for cards filed in `src/exo.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    play::{cast_owned, settle},
};

/// The sacrifice is an additional cost, so the creature is gone before the mana is added.
#[test]
fn culling_the_weak_sacrifices_a_creature_for_four_black_mana() {
    let mut s = five_color_setup(&["Culling the Weak", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "B");
    cast_owned(&mut s, "Culling the Weak");
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Gray Ogre").is_empty());
    assert_eq!(s.game().state.players[0].mana_pool.total(), 4);
}
