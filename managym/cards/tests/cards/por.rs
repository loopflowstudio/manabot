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
/// puts it onto the battlefield untapped, but a qualified library search
/// need not find an available Forest (CR 701.23b).
#[test]
fn wood_elves_puts_any_forest_card_onto_the_battlefield_untapped() {
    use crate::support::{
        game::move_card,
        inspect::{permanent_of, tapped, zone_of},
        play::{command, pass_until},
    };
    use managym::{
        agent::action::{Action, ActionSpaceKind},
        state::zone::ZoneType,
    };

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
    let forest = library_card(&s, 0, "Forest");
    let mut fail_to_find = s.clone();
    command(&mut fail_to_find, |a| matches!(a, Action::Decline { .. }));
    settle(&mut fail_to_find);
    for card in [arbor, forest] {
        assert_eq!(zone_of(&fail_to_find, card), Some(ZoneType::Library));
    }

    select_card(&mut s, arbor);
    settle(&mut s);
    let arbor = permanent_of(&s, arbor).expect("on the battlefield");
    assert!(!tapped(&s, arbor));
}

/// "Then shuffle and put that card on top" is one instruction (CR 701.24b):
/// Melek, Izzet Paragon never reveals a card the shuffle left on top beneath
/// the found card, a found card already on top stays the same object with no
/// second reveal, and replaying the selection Command reproduces the game.
#[test]
fn cr_701_24b_cruel_tutor_never_shows_melek_the_shuffled_top() {
    use crate::support::{
        game::pin_top,
        inspect::now,
        play::{command, spend_colorless},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::event::GameEvent,
        search_state::witness,
        state::{game_object::PlayerId, zone::ZoneType},
    };

    let mut s = five_color_setup(&[
        "Cruel Tutor",
        "Melek, Izzet Paragon",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
    let [top] = pin_top(&mut s, &["Lightning Bolt"]).try_into().unwrap();
    s.game_mut().scenario_refresh_priority().unwrap();
    let ogre = library_card(&s, 0, "Gray Ogre");
    assert_ne!(ogre, top);
    cast_owned(&mut s, "Cruel Tutor");
    spend_colorless(&mut s);
    for _ in 0..4 {
        if offered_cards(&s).contains(&ogre) {
            break;
        }
        s.pass_priority();
    }
    let reveals = |s: &crate::support::game::Scenario, cursor: usize| -> Vec<_> {
        s.game()
            .state
            .events
            .iter()
            .skip(cursor)
            .filter_map(|event| match *event {
                GameEvent::CardRevealed {
                    owner: PlayerId(0),
                    definition,
                } => Some(definition),
                _ => None,
            })
            .collect()
    };
    let cursor = s.game().state.events.len();
    let selects = |object| move |action: &Action| matches!(action, Action::SelectCard { object: chosen, .. } if *chosen == object);

    // Already on top: nothing about the top changes.
    let mut same = s.clone();
    command(&mut same, selects(top));
    settle(&mut same);
    assert_eq!(library_top(&same, 0), top);
    assert!(reveals(&same, cursor).is_empty());

    // Buried: only the found card is ever revealed on top.
    let snapshot = s.snapshot();
    let (_, spent) = command(&mut s, selects(ogre));
    settle(&mut s);
    let ogre_definition = s.game().state[ogre].definition_id;
    assert_eq!(library_top(&s, 0), ogre);
    assert_eq!(reveals(&s, cursor), [ogre_definition]);
    assert_ne!(
        now(&s, top),
        top,
        "the shuffled revealed top is a new object"
    );
    for viewer in [PlayerId(0), PlayerId(1)] {
        let view = Observation::for_player(s.game(), viewer);
        let (player, cards) = if viewer == PlayerId(0) {
            (view.agent, view.agent_cards)
        } else {
            (view.opponent, view.opponent_cards)
        };
        assert_eq!(
            player.known_library.keys().copied().collect::<Vec<_>>(),
            [0]
        );
        assert_eq!(player.known_library.get(&0), Some(&ogre_definition.0));
        assert_eq!(
            cards
                .iter()
                .filter(|card| card.zone == ZoneType::Library)
                .map(|card| card.id)
                .collect::<Vec<_>>(),
            [s.game().state[ogre].id.0 as i32]
        );
    }

    let mut replayed = s.clone();
    replayed.restore(&snapshot);
    replayed
        .game_mut()
        .execute_semantic_command(&spent)
        .unwrap();
    settle(&mut replayed);
    assert_eq!(witness(replayed.game()), witness(s.game()));
    assert_eq!(reveals(&replayed, cursor), reveals(&s, cursor));
}

/// Raging Goblin's haste lets it attack the turn it enters.
#[test]
fn raging_goblin_attacks_the_turn_it_enters() {
    crate::printed_creature_combat(
        "Raging Goblin",
        1,
        1,
        &[managym::state::card::Keyword::Haste],
    );
}

/// Wind Drake is a 2/2 flyer that connects past the defender's ground creature.
#[test]
fn wind_drake_flies_over_a_ground_blocker() {
    crate::printed_creature_combat("Wind Drake", 2, 2, &[managym::state::card::Keyword::Flying]);
}
