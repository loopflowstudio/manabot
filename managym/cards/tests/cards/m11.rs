//! Tests for cards filed in `src/m11.rs`.

use crate::support::{
    game::{five_color_setup, move_card, move_to_hand},
    inspect::{can_activate, can_activate_card, permanent_of, tapped},
    play::{activate_card, settle},
};
use managym::state::zone::ZoneType;

#[test]
fn cr_113_6m_reassembling_skeleton_activates_only_from_graveyard() {
    let mut s = five_color_setup(&["Reassembling Skeleton"]);
    let card = move_to_hand(&mut s, "Reassembling Skeleton");
    assert!(!can_activate_card(&s, card));

    let exiled = move_card(&mut s, card, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate_card(&s, exiled));

    let graveyard = move_card(&mut s, exiled, ZoneType::Graveyard);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_activate_card(&s, graveyard));
    activate_card(&mut s, graveyard, 0);
    settle(&mut s);
    let entered = permanent_of(&s, graveyard).expect("Skeleton returned");
    assert!(tapped(&s, entered));
    // Untap it so the absence of an offer cannot be attributed to tap status.
    s.game_mut().state.permanents[entered]
        .as_mut()
        .unwrap()
        .tapped = false;
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!can_activate(&s, entered));
}
