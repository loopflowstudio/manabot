//! Tempest card behavior.

#[test]
fn goblin_bombardment_sacrifices_before_dealing_damage() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{card_of, zone_of},
        play::{activate, select_card, settle},
    };
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_unfunded_setup(&["Goblin Bombardment", "Gray Ogre", "Hill Giant"]);
    let enchantment = s.force_permanent_on_battlefield(0, "Goblin Bombardment");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let fodder = card_of(&s, giant);
    activate(&mut s, enchantment, 0);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    select_card(&mut s, fodder);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[ogre].is_some());
    s.assert_life(1, 20);
    settle(&mut s);
    s.assert_life(1, 19);
}

#[test]
fn cr_707_4_shapeshifter_keeps_giant_growth_when_it_changes_copy() {
    use crate::support::{
        game::five_color_setup,
        inspect::card_of,
        play::{cast, settle},
    };
    use managym::{flow::turn::StepKind, state::game_object::Target};

    let mut s = five_color_setup(&["Unstable Shapeshifter", "Giant Growth", "Hill Giant"]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    let object = card_of(&s, shifter);
    s.set_player_mana_pool(0, "3GR");
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(shifter)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(shifter).pt(), (3, 4));
    cast(&mut s, "Hill Giant");
    settle(&mut s);
    let view = s.game().characteristics(shifter);
    assert_eq!(view.name, "Hill Giant");
    assert_eq!(view.pt(), (6, 6));
    assert_eq!(card_of(&s, shifter), object);
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(shifter).pt(), (3, 3));
}

#[test]
fn cr_707_9a_clone_inherits_shapeshifters_retained_trigger() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent, permanent_of},
        play::{cast, choose_entry_value, resolve_top, settle},
    };
    use managym::state::{game_object::Target, mana::Color, permanent::EntryChoice};

    let mut s = five_color_setup(&[
        "Unstable Shapeshifter",
        "Quirion Elves",
        "Clone",
        "Hill Giant",
    ]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    s.set_player_mana_pool(0, "1G");
    cast(&mut s, "Quirion Elves");
    resolve_top(&mut s);
    choose_entry_value(&mut s, "Blue");
    settle(&mut s);
    assert_eq!(s.game().characteristics(shifter).name, "Quirion Elves");
    assert!(permanent(&s, shifter).chosen.is_none());

    s.set_player_mana_pool(0, "3U");
    let clone = cast(&mut s, "Clone");
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(shifter)));
    choose_entry_value(&mut s, "Red");
    settle(&mut s);
    let clone = permanent_of(&s, clone).expect("Clone entered");
    assert_eq!(s.game().characteristics(clone).name, "Quirion Elves");
    assert_eq!(
        permanent(&s, clone).chosen.as_deref(),
        Some(&EntryChoice::Color(Color::Red))
    );

    s.set_player_mana_pool(0, "3R");
    cast(&mut s, "Hill Giant");
    settle(&mut s);
    assert_eq!(s.game().characteristics(clone).name, "Hill Giant");
}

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
    let late = s.force_permanent_on_battlefield(0, "Hill Giant");
    assert_ne!(late, subject);
    assert_eq!(s.game().characteristics(late).pt(), (3, 3));
    assert!(!s
        .game()
        .characteristics(late)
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

    let caster = PlayerId(0);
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
        Decision::SearchNamed {
            player,
            owner: searched_owner,
            name: None,
            ..
        } if player == caster && searched_owner == owner
    ));
    let observation = Observation::for_player(s.game(), caster);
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
    s.step_action(0);
    assert!(
        !s.drain_events()
            .iter()
            .any(|event| matches!(event, GameEvent::LibrarySearched { .. })),
        "neither player searched their own library"
    );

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

/// "Artifacts and lands enter tapped" applies to every player's artifacts
/// and lands, cards and tokens alike, and to nothing else: Eye of Ugin and
/// the opponent's Island enter tapped, a Treasure token enters tapped,
/// while Gray Ogre and a Saproling token enter untapped.
#[test]
fn root_maze_makes_every_artifact_and_land_enter_tapped() {
    use crate::support::{
        game::{five_color_setup, move_card},
        inspect::{library_card, tapped},
        play::{enter_and_settle, settle},
    };
    use managym::state::{game_object::PlayerId, zone::ZoneType};

    let mut s = five_color_setup(&["Root Maze", "Eye of Ugin", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Root Maze");
    enter_and_settle(&mut s, "Eye of Ugin");
    enter_and_settle(&mut s, "Gray Ogre");
    let island = library_card(&s, 1, "Island");
    move_card(&mut s, island, ZoneType::Battlefield);
    let treasure = s
        .game_mut()
        .create_token("token.treasure", PlayerId(0))
        .unwrap();
    let saproling = s
        .game_mut()
        .create_token("token.saproling", PlayerId(0))
        .unwrap();
    settle(&mut s);

    let eye = s.battlefield_permanents_named(0, "Eye of Ugin")[0];
    let ogre = s.battlefield_permanents_named(0, "Gray Ogre")[0];
    let theirs = s.battlefield_permanents_named(1, "Island")[0];
    assert!(tapped(&s, eye), "a land");
    assert!(tapped(&s, theirs), "the opponent's land");
    assert!(tapped(&s, treasure), "an artifact token");
    assert!(!tapped(&s, ogre), "a creature");
    assert!(!tapped(&s, saproling), "a creature token");
}

/// Rolling Thunder announces X and divides that much damage among any number
/// of targets.
#[test]
fn rolling_thunder_divides_x_damage_among_chosen_targets() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, choose_mode, settle},
    };
    use managym::{
        agent::action::ActionType,
        state::game_object::{PlayerId, Target},
    };
    let mut s = five_color_setup(&["Rolling Thunder", "Hill Giant"]);
    let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.set_player_mana_pool(0, "3RR");
    cast(&mut s, "Rolling Thunder");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    assert!(s.choose_target(Target::Permanent(giant)));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 1);
}
