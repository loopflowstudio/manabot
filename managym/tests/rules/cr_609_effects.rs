//! Instructions do as much as possible with the objects available (CR 609.3).

use crate::support::{
    game::{five_color_setup, move_card, move_from_library, move_to_hand, Scenario},
    inspect::{library, zone_of},
    play::{cast_card, resolve_top, select_card, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    state::{
        ability::{Effect, ObjectSelector},
        game_object::ObjectId,
        zone::ZoneType,
    },
};

fn resolve_effect_spell(s: &mut Scenario, spell: ObjectId, effect: Effect) {
    s.game_mut().state[spell].spell_effects = vec![effect];
    cast_card(s, spell);
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn cr_609_3_discard_and_library_moves_do_as_much_as_possible() {
    let mut s = five_color_setup(&["Day of Judgment"]);
    let only_card = move_from_library(&mut s, 0, "Mountain", ZoneType::Hand);
    let spell = move_to_hand(&mut s, "Day of Judgment");
    resolve_effect_spell(
        &mut s,
        spell,
        Effect::Discard {
            what: ObjectSelector::You,
            count: 2.into(),
        },
    );
    if s.action_space().kind == ActionSpaceKind::Discard {
        select_card(&mut s, only_card);
    }
    assert_eq!(zone_of(&s, only_card), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Hand, 0);

    // Keep the second spell and precisely one card in the library.
    let spell = move_from_library(&mut s, 0, "Day of Judgment", ZoneType::Hand);
    let cards = library(&s, 0);
    let (only_card, rest) = cards.split_first().unwrap();
    for &card in rest {
        move_card(&mut s, card, ZoneType::Exile);
    }
    resolve_effect_spell(
        &mut s,
        spell,
        Effect::move_to(
            ObjectSelector::LibraryTop(Box::new(2.into())),
            ZoneType::Graveyard,
        ),
    );
    assert_eq!(zone_of(&s, *only_card), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Library, 0);
    assert!(!s.game().is_game_over());
}
