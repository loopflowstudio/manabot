//! Tests for cards filed in `src/s99.rs`, in card order.

use crate::support::{
    game::{five_color_unfunded_setup, move_card, move_to_hand},
    inspect::{counters_of, library, library_card, offered_cards, zone_of},
    play::{cast, cast_card, command, resolve_top, settle},
};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind},
        observation::Observation,
    },
    flow::event::GameEvent,
    search_state::witness,
    state::{
        game_object::PlayerId, permanent::CounterKind, player::DecklistDisclosure, zone::ZoneType,
    },
};

#[test]
fn grim_tutor_requires_a_card_choice_and_puts_it_into_hand_privately() {
    let mut s =
        five_color_unfunded_setup(&["Grim Tutor", "Wan Shi Tong, Librarian", "Embercleave"]);
    s.game_mut().state.disclosure = DecklistDisclosure::Closed;
    let librarian = s.force_permanent_on_battlefield(1, "Wan Shi Tong, Librarian");
    let selected = library_card(&s, 0, "Embercleave");
    s.set_player_mana_pool(0, "1BB");
    cast(&mut s, "Grim Tutor");
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    assert!(offered_cards(&s).contains(&selected));
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert!(other.action_space.actions.is_empty());
    assert!(other
        .opponent_cards
        .iter()
        .all(|c| c.zone != ZoneType::Library));
    assert_eq!(s.life(0), 20);

    let rng_before = witness(s.game()).diagnostics.rng_probe;
    command(
        &mut s,
        |a| matches!(a, Action::SelectCard { object, .. } if *object == selected),
    );
    assert_eq!(zone_of(&s, selected), Some(ZoneType::Hand));
    assert_ne!(witness(s.game()).diagnostics.rng_probe, rng_before);
    assert_eq!(s.life(0), 17);
    let other = Observation::for_player(s.game(), PlayerId(1));
    assert!(other.opponent_cards.iter().all(|c| c.name != "Embercleave"));
    settle(&mut s);
    assert_eq!(counters_of(&s, librarian, CounterKind::PlusOnePlusOne), 1);
}

#[test]
fn grim_tutor_still_searches_and_loses_life_with_an_empty_library() {
    let mut s = five_color_unfunded_setup(&["Grim Tutor"]);
    let tutor = move_to_hand(&mut s, "Grim Tutor");
    for card in library(&s, 0) {
        move_card(&mut s, card, ZoneType::Exile);
    }
    s.drain_events();
    s.set_player_mana_pool(0, "1BB");
    cast_card(&mut s, tutor);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.life(0), 17);
    assert_eq!(
        s.game()
            .state
            .events
            .iter()
            .filter(|event| matches!(
                event,
                GameEvent::LibrarySearched {
                    player: PlayerId(0)
                }
            ))
            .count(),
        1,
    );
}
