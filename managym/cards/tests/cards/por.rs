//! Tests for cards filed in `src/por.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::{library_card, library_top, offered_cards},
    play::{cast_owned, select_card, settle, spend_colorless},
};

#[test]
fn cruel_tutor_puts_the_found_card_on_top_and_costs_two_life() {
    let mut s = five_color_setup(&["Cruel Tutor", "Gray Ogre"]);
    let ogre = library_card(&s, 0, "Gray Ogre");
    cast_owned(&mut s, "Cruel Tutor");
    spend_colorless(&mut s);
    for _ in 0..4 {
        if offered_cards(&s).contains(&ogre) {
            break;
        }
        s.pass_priority();
    }
    select_card(&mut s, ogre);
    settle(&mut s);
    assert_eq!(library_top(&s, 0), ogre);
    s.assert_life(0, 18);
    // The caster saw what they put on top; the unrevealed card stays private.
    let definition = s.game().state[ogre].definition_id;
    let known = &s.game().state.players[0].known_library;
    assert_eq!(known.own.get(&0), Some(&definition));
    assert!(known.public.is_empty());
}

/// Wood Elves finds any Forest card, nonbasic Dryad Arbor included, and
/// puts it onto the battlefield untapped.
#[test]
fn wood_elves_puts_any_forest_card_onto_the_battlefield_untapped() {
    use crate::support::{
        game::move_card,
        inspect::{permanent_of, tapped},
        play::pass_until,
    };
    use managym::{agent::action::ActionSpaceKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Wood Elves", "Dryad Arbor"]);
    let elves = library_card(&s, 0, "Wood Elves");
    move_card(&mut s, elves, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let offered = offered_cards(&s);
    let names: std::collections::BTreeSet<_> = offered
        .iter()
        .map(|card| s.game().state[*card].name.clone())
        .collect();
    assert_eq!(
        names,
        ["Dryad Arbor".to_string(), "Forest".to_string()]
            .into_iter()
            .collect()
    );
    let arbor = *offered
        .iter()
        .find(|card| s.game().state[**card].name == "Dryad Arbor")
        .unwrap();
    select_card(&mut s, arbor);
    settle(&mut s);
    let arbor = permanent_of(&s, arbor).expect("on the battlefield");
    assert!(!tapped(&s, arbor));
}
