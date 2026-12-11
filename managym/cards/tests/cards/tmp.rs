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
    use managym::state::{game_object::Target, mana::Color, permanent::ValueChoice};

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
        Some(&ValueChoice::Color(Color::Red))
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
fn lobotomy_chooses_one_name_and_requires_only_public_matches() {
    use crate::support::{
        game::{five_color_setup, move_from_library},
        inspect::{card_of, offered_cards, zone_of},
        play::{cast, choose, resolve_top, select_card, settle},
    };
    use managym::{
        agent::action::Action,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&["Lobotomy", "Gray Ogre", "Hill Giant"]);
    let creature = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let battlefield_match = card_of(&s, creature);
    let basic = move_from_library(&mut s, 1, "Island", ZoneType::Hand);
    let other = move_from_library(&mut s, 1, "Hill Giant", ZoneType::Hand);
    let chosen = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Hand);
    let public_match = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    let library_match = crate::support::inspect::library_card(&s, 1, "Gray Ogre");
    assert_ne!(library_match, battlefield_match);
    s.set_player_mana_pool(0, "2UB");
    cast(&mut s, "Lobotomy");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);
    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 2);
    assert!([chosen, other].iter().all(|card| offered.contains(card)));
    select_card(&mut s, chosen);

    let offered = offered_cards(&s);
    assert_eq!(offered.len(), 3);
    assert!([chosen, public_match, library_match]
        .iter()
        .all(|card| offered.contains(card)));
    let can_stop = |a: &Action| matches!(a, Action::Decline { .. });
    assert!(!s.action_space().actions.iter().any(can_stop));
    select_card(&mut s, public_match);
    assert_eq!(zone_of(&s, public_match), Some(ZoneType::Exile));

    for take_private_matches in [false, true] {
        let mut branch = s.clone();
        if take_private_matches {
            for card in [chosen, library_match] {
                select_card(&mut branch, card);
                assert_eq!(zone_of(&branch, card), Some(ZoneType::Exile));
            }
        }
        choose(&mut branch, can_stop);
        settle(&mut branch);
        assert_eq!(
            zone_of(&branch, battlefield_match),
            Some(ZoneType::Battlefield)
        );
        assert_eq!(zone_of(&branch, basic), Some(ZoneType::Hand));
        assert_eq!(zone_of(&branch, other), Some(ZoneType::Hand));
        if !take_private_matches {
            assert_eq!(zone_of(&branch, chosen), Some(ZoneType::Hand));
            assert_eq!(zone_of(&branch, library_match), Some(ZoneType::Library));
        }
    }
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
    assert_eq!(
        s.action_space().actions.len(),
        2,
        "both targets must receive damage"
    );
    choose_mode(&mut s, 2);
    settle(&mut s);
    assert_eq!(s.life(1), 18);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 1);
}

#[test]
fn rolling_thunder_at_zero_cannot_choose_targets() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::top_spell,
        play::{cast, choose_mode, settle},
    };
    use managym::agent::action::ActionSpaceKind;

    let mut s = five_color_unfunded_setup(&["Rolling Thunder"]);
    s.set_player_mana_pool(0, "1RR");
    cast(&mut s, "Rolling Thunder");
    choose_mode(&mut s, 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(top_spell(&s).answers.chosen.is_empty());
    assert_eq!(top_spell(&s).x, 0);
    settle(&mut s);
    s.assert_life(1, 20);
}

#[test]
fn rolling_thunder_keeps_its_division_with_copied_or_illegal_targets() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::{now, permanent, zone_of},
        play::{cast, choose, choose_mode, resolve_top, settle},
    };
    use managym::{
        agent::action::Action,
        flow::event::GameEvent,
        state::{
            game_object::{PlayerId, Target},
            zone::ZoneType,
        },
    };

    let mut s = five_color_unfunded_setup(&[
        "Rolling Thunder",
        "Fork",
        "Unsummon",
        "Hill Giant",
        "Gray Ogre",
    ]);
    let first = s.force_permanent_on_battlefield(1, "Hill Giant");
    let second = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "3RR");
    let thunder = cast(&mut s, "Rolling Thunder");
    choose_mode(&mut s, 3);
    assert!(s.choose_target(Target::Permanent(first)));
    assert!(s.choose_target(Target::Permanent(second)));
    choose(&mut s, |a| matches!(a, Action::Decline { .. }));
    choose_mode(&mut s, 2);

    let mut copied = s.clone();
    copied.set_player_mana_pool(0, "RR");
    cast(&mut copied, "Fork");
    let original = now(&copied, thunder);
    assert!(copied.choose_target(Target::StackSpell(original)));
    resolve_top(&mut copied);
    assert!(copied.choose_target(Target::Player(PlayerId(1))));
    choose(&mut copied, |a| matches!(a, Action::Decline { .. }));
    resolve_top(&mut copied);
    copied.assert_life(1, 18);
    assert_eq!(permanent(&copied, first).damage, 0);
    assert_eq!(permanent(&copied, second).damage, 1);

    s.set_player_mana_pool(0, "UU");
    for all_illegal in [false, true] {
        let mut branch = s.clone();
        for target in [first, second]
            .into_iter()
            .take(if all_illegal { 2 } else { 1 })
        {
            cast(&mut branch, "Unsummon");
            assert!(branch.choose_target(Target::Permanent(target)));
            resolve_top(&mut branch);
        }
        let spell = now(&branch, thunder);
        branch.drain_events();
        settle(&mut branch);
        let resolved = branch.drain_events().iter().any(
            |event| matches!(event, GameEvent::SpellResolved { object_id } if *object_id == spell),
        );
        assert_eq!(resolved, !all_illegal);
        assert_eq!(zone_of(&branch, thunder), Some(ZoneType::Graveyard));
        if !all_illegal {
            assert_eq!(permanent(&branch, second).damage, 1);
        }
    }
}

#[test]
fn shapeshifter_copies_a_shrouded_creature_without_replaying_entry() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
        zone::ZoneType,
    };

    let mut s = five_color_setup(&["Unstable Shapeshifter", "Wall of Omens"]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    let wall = cast(&mut s, "Wall of Omens");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let wall = crate::support::inspect::permanent_of(&s, wall).unwrap();
    until_end_of_turn(
        &mut s,
        wall,
        Modification::AddKeywords(Keywords::of(&[Keyword::Shroud])),
    );
    let before = s.zone_size(0, ZoneType::Hand);
    settle(&mut s);
    let view = s.game().characteristics(shifter);
    assert_eq!(view.name, "Wall of Omens");
    assert!(!view.keywords.has(Keyword::Shroud));
    s.assert_zone_size(0, ZoneType::Hand, before + 1);
}

#[test]
fn shapeshifter_recalculates_copied_power_and_toughness() {
    use crate::support::{
        game::{five_color_setup, plant_in_graveyard},
        play::play_and_settle,
    };

    let mut s = five_color_setup(&[
        "Unstable Shapeshifter",
        "Tarmogoyf",
        "Gray Ogre",
        "Lightning Bolt",
    ]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    plant_in_graveyard(&mut s, 0, "Gray Ogre");
    play_and_settle(&mut s, "Tarmogoyf");
    assert_eq!(s.game().characteristics(shifter).pt(), (1, 2));
    plant_in_graveyard(&mut s, 0, "Lightning Bolt");
    assert_eq!(s.game().characteristics(shifter).pt(), (2, 3));
}

#[test]
fn shapeshifter_copies_both_triggers_then_returns_to_one() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, resolve_top, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Unstable Shapeshifter", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    cast(&mut s, "Unstable Shapeshifter");
    settle(&mut s);
    assert_eq!(s.game().characteristics(first).triggered_abilities.len(), 2);

    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(
        s.action_space().kind,
        managym::agent::action::ActionSpaceKind::OrderTriggers
    );
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    let host = crate::support::inspect::card_of(&s, first);
    assert_eq!(
        s.game()
            .state
            .stack_objects
            .iter()
            .filter(|ability| ability.source_object() == Some(host))
            .count(),
        2,
    );
    settle(&mut s);
    let view = s.game().characteristics(first);
    assert_eq!(view.name, "Gray Ogre");
    assert_eq!(view.triggered_abilities.len(), 1);
}

#[test]
fn shapeshifter_loses_its_retained_trigger_to_an_earlier_ability_loss() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        play::{cast, resolve_top, settle, spend_colorless},
    };
    use managym::state::effect::Modification;

    let mut s = five_color_setup(&["Unstable Shapeshifter", "Gray Ogre", "Hill Giant"]);
    let shifter = s.force_permanent_on_battlefield(0, "Unstable Shapeshifter");
    cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    until_end_of_turn(&mut s, shifter, Modification::LoseAllAbilities);
    settle(&mut s);
    let view = s.game().characteristics(shifter);
    assert_eq!(view.name, "Gray Ogre");
    assert!(view.triggered_abilities.is_empty());
    cast(&mut s, "Hill Giant");
    settle(&mut s);
    assert_eq!(s.game().characteristics(shifter).name, "Gray Ogre");
}

#[test]
fn reflecting_pool_adds_only_types_other_lands_could_produce() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::mana::Mana;

    let mut s =
        five_color_unfunded_setup(&["Reflecting Pool", "Forest", "Island", "Plaza of Heroes"]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(1, "Island");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // Two Pools alone help each other with nothing, and an opponent's lands
    // don't count (CR 106.7). Activating stays legal.
    assert_eq!(offered(&s), [Mana::default()]);
    s.allow_priority_floats();
    assert!(crate::support::play::offers_ability(&mut s, pool, 0));
    // A tapped land still counts.
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    s.game_mut().state.permanents[forest]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert_eq!(offered(&s), [Mana::parse("G")]);
    // Plaza's restriction is dropped and its colorless is a type too.
    s.force_permanent_on_battlefield(0, "Plaza of Heroes");
    assert_eq!(offered(&s), ["W", "U", "B", "R", "G", "C"].map(Mana::parse));
}

/// Rulings: a conditional ability counts while its condition is false, and a
/// land's changed types change what it could produce (CR 106.7, 305.6).
#[test]
fn reflecting_pool_ignores_activation_conditions_and_follows_land_types() {
    use crate::support::{
        game::five_color_setup,
        play::{cast, settle},
    };
    use managym::state::mana::Mana;

    let mut s = five_color_setup(&["Reflecting Pool", "Sunbillow Verge", "Energybending"]);
    let pool = s.force_permanent_on_battlefield(0, "Reflecting Pool");
    s.force_permanent_on_battlefield(0, "Sunbillow Verge");
    let offered = |s: &crate::support::game::Scenario| {
        s.game().characteristics(pool).activated_abilities[0]
            .mana_choices()
            .unwrap()
    };
    // The Verge's {R} needs a Mountain or Plains, which nobody controls.
    assert_eq!(offered(&s), ["W", "R"].map(Mana::parse));
    s.set_player_mana_pool(0, "CC");
    cast(&mut s, "Energybending");
    settle(&mut s);
    assert_eq!(offered(&s), ["W", "U", "B", "R", "G"].map(Mana::parse));
}

/// One tap is {C}{C} and 2 damage.
#[test]
fn ancient_tomb_makes_two_colorless_and_deals_two_damage() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, settle},
    };

    let mut s = five_color_unfunded_setup(&["Ancient Tomb", "Divination"]);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    s.force_permanent_on_battlefield(0, "Ancient Tomb");
    let divination = force_new_card_in_hand(&mut s, 0, "Divination");
    s.set_player_mana_pool(0, "U");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, divination);
    s.assert_life(0, 18);
    settle(&mut s);
}

/// Pool pays with the types it reads: unrestricted, and without the other
/// land's life gain.
#[test]
fn reflecting_pool_pays_with_borrowed_types() {
    use crate::support::{
        game::{five_color_unfunded_setup, force_new_card_in_hand},
        play::{cast_card, castable, pay_rest, settle},
    };
    use managym::state::player::ManaPayment;

    let cases: [(&str, &str, bool); 4] = [
        ("Forest", "Runeclaw Bear", true),
        ("Plains", "Llanowar Elves", false),
        ("Plaza of Heroes", "Llanowar Elves", true),
        ("Grove of the Burnwillows", "Llanowar Elves", true),
    ];
    for (land, spell, payable) in cases {
        let mut s = five_color_unfunded_setup(&["Reflecting Pool", land, spell]);
        s.game_mut().mana_payment = [ManaPayment::Auto; 2];
        s.force_permanent_on_battlefield(0, "Reflecting Pool");
        let other = s.force_permanent_on_battlefield(0, land);
        // A tapped Grove still lends its types and leaves Pool to pay.
        s.game_mut().state.permanents[other]
            .as_mut()
            .unwrap()
            .tapped = land == "Grove of the Burnwillows";
        let card = force_new_card_in_hand(&mut s, 0, spell);
        assert_eq!(castable(&mut s, card), payable, "{land}");
        if payable {
            cast_card(&mut s, card);
            pay_rest(&mut s);
            settle(&mut s);
            assert_eq!(s.battlefield_permanents_named(0, spell).len(), 1);
            assert_eq!(s.life(1), 20);
        }
    }
}
