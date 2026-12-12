//! Tests for cards filed in `src/ltr.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::zone_of,
    play::{cast, cast_only, settle, spend_colorless},
};
use managym::state::{game_object::Target, zone::ZoneType};

/// Reprieve removes the spell from the stack, so it never resolves, and draws.
#[test]
fn reprieve_returns_the_spell_to_its_owners_hand_and_draws() {
    let mut s = five_color_setup(&["Craw Wurm", "Reprieve"]);
    let wurm = cast(&mut s, "Craw Wurm");
    spend_colorless(&mut s);
    s.force_card_in_hand(1, "Reprieve");
    s.game_mut().scenario_refresh_priority().unwrap();
    s.pass_priority();
    let hand = s.zone_size(1, ZoneType::Hand);
    cast_only(&mut s);
    assert!(s.choose_target(Target::StackSpell(wurm)));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(zone_of(&s, wurm), Some(ZoneType::Hand));
    assert!(s.battlefield_permanents_named(0, "Craw Wurm").is_empty());
    assert_eq!(s.zone_size(1, ZoneType::Hand), hand);
}
