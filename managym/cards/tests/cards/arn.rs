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

#[test]
fn library_of_alexandria_ability_can_be_answered_by_a_second_library_at_seven_cards() {
    use crate::support::play::{activate, settle};
    let mut s = five_color_setup(&["Library of Alexandria", "Gray Ogre", "Craw Wurm"]);
    let first = s.force_permanent_on_battlefield(0, "Library of Alexandria");
    clear_summoning_sickness(&mut s, first);
    let second = s.force_permanent_on_battlefield(0, "Library of Alexandria");
    clear_summoning_sickness(&mut s, second);
    assert_ne!(first, second);
    clear_hand(&mut s, 0);
    for name in ["Gray Ogre", "Craw Wurm"] {
        for _ in 0..3 {
            force_new_card_in_hand(&mut s, 0, name);
        }
    }
    force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    let hand = s.zone_size(0, managym::state::zone::ZoneType::Hand);
    assert_eq!(hand, 7);
    s.game_mut().scenario_refresh_priority().unwrap();
    activate(&mut s, first, 0);
    activate(&mut s, second, 0);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    settle(&mut s);
    assert_eq!(
        s.zone_size(0, managym::state::zone::ZoneType::Hand),
        hand + 2
    );
}
