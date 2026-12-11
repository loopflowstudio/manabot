//! Tests for cards filed in `src/arn.rs`, in card order.

use crate::support::game::{
    clear_hand, clear_summoning_sickness, five_color_setup, force_new_card_in_hand,
};

#[test]
fn library_of_alexandria_draws_only_with_exactly_seven_cards_in_hand() {
    let mut s = five_color_setup(&["Library of Alexandria", "Gray Ogre", "Craw Wurm"]);
    let library = s.force_permanent_on_battlefield(0, "Library of Alexandria");
    clear_summoning_sickness(&mut s, library);
    clear_hand(&mut s, 0);
    let drawable = |s: &crate::support::game::Scenario| {
        crate::support::inspect::offer_labels(s)
            .iter()
            .filter(|label| *label == "PriorityActivateAbility")
            .count()
    };
    for name in ["Gray Ogre", "Craw Wurm"] {
        for _ in 0..3 {
            force_new_card_in_hand(&mut s, 0, name);
        }
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    let mana_only = drawable(&s);
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(drawable(&s) > mana_only);
}
