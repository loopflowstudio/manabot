//! Tempest card behavior.

#[test]
fn foundations_spell_overrun() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle};
    use managym::flow::turn::StepKind;
    use managym::state::card::Keyword;
    let mut s = five_color_setup(&["Overrun", "Hill Giant"]);
    let subject = s.force_permanent_on_battlefield(0, "Hill Giant");
    cast(&mut s, "Overrun");
    settle(&mut s);
    assert_eq!(s.game().characteristics(subject).pt(), (6, 6));
    assert!(s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Trample));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(subject).pt(), (3, 3));
    assert!(!s
        .game()
        .characteristics(subject)
        .keywords
        .has(Keyword::Trample));
}

#[test]
fn cr_701_23c_lobotomy_searches_an_empty_hands_owner_without_a_name() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top},
    };
    use managym::{
        agent::{action::Action, observation::Observation},
        flow::{decision::Decision, event::GameEvent},
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let owner = PlayerId(1);
    let mut s = five_color_setup(&["Lobotomy", "Gray Ogre"]);
    let library_before = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, owner)
        .to_vec();
    s.assert_zone_size(1, ZoneType::Hand, 0);
    s.set_player_mana_pool(0, "2UB");
    cast(&mut s, "Lobotomy");
    assert!(s.choose_target(Target::Player(owner)));
    resolve_top(&mut s);
    let suspended = s.game().state.suspended_decision.as_ref().unwrap();
    assert!(matches!(
        suspended.decision,
        Decision::SearchNamed { name: None, .. }
    ));
    let observation = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        observation
            .opponent_cards
            .iter()
            .filter(|card| card.zone == ZoneType::Library)
            .count(),
        library_before.len()
    );
    assert!(matches!(
        &s.action_space().actions[..],
        [Action::Decline { .. }]
    ));
    assert!(s.drain_events().iter().any(|event| matches!(
        event, GameEvent::LibrarySearched { player } if *player == owner
    )));
    s.step_action(0);

    let library_after = s
        .game()
        .state
        .zones
        .zone_objects(ZoneType::Library, owner)
        .to_vec();
    assert_ne!(library_after, library_before);
    assert_eq!(library_after.len(), library_before.len());
    s.assert_zone_size(1, ZoneType::Exile, 0);
}

#[test]
fn lobotomy_uses_the_selected_nonbasic_cards_name() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::zone_of,
        play::{cast, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        flow::decision::Decision,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Lobotomy", "Gray Ogre"]);
    let basic = move_from_library(&mut s, 1, "Island", ZoneType::Hand);
    let chosen = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    let public_match = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "2UB");
    cast(&mut s, "Lobotomy");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);
    assert!(matches!(
        &s.action_space().actions[..],
        [Action::SelectCard { object, .. }] if *object == chosen
    ));
    s.step_action(0);

    let decision = &s.game().state.suspended_decision.as_ref().unwrap().decision;
    assert!(matches!(
        decision,
        Decision::SearchNamed { name: Some(name), .. } if name == "Gray Ogre"
    ));
    settle(&mut s);
    assert_eq!(zone_of(&s, public_match), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, basic), Some(ZoneType::Hand));
}
