//! Urza's Destiny card behavior.

use crate::support::{
    cards::blink_with_ascension,
    game::{controlled_permanents_named, five_color_setup, move_to_hand, Scenario},
    inspect::{card_of, now, permanent, permanent_of, zone_of},
    play::{cast, cast_card, resolve_top, settle, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    flow::{decision::Decision, turn::StepKind},
    state::{
        ability::{Effect, ObjectSelector},
        card::CardType,
        effect::Modification,
        game_object::Target,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

#[test]
fn emperor_crocodile_triggers_while_its_only_companion_is_in_exile() {
    let mut s = five_color_setup(&["Emperor Crocodile", "Airbender Ascension", "Gray Ogre"]);
    let crocodile = s.force_permanent_on_battlefield(0, "Emperor Crocodile");
    let crocodile = card_of(&s, crocodile);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);

    blink_with_ascension(&mut s, ogre);
    assert_ne!(permanent_of(&s, ogre_card).expect("Ogre returned"), ogre);
    assert_eq!(zone_of(&s, crocodile), Some(ZoneType::Battlefield));
    settle(&mut s);
    assert_eq!(zone_of(&s, crocodile), Some(ZoneType::Graveyard));
}

#[test]
fn emperor_crocodile_capture_survives_clone_entry_choice_and_exact_restore() {
    let mut s = five_color_setup(&[
        "Emperor Crocodile",
        "Airbender Ascension",
        "Clone",
        "Gray Ogre",
    ]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let clone = cast(&mut s, "Clone");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    let crocodile = s.force_permanent_on_battlefield(0, "Emperor Crocodile");
    let crocodile = card_of(&s, crocodile);
    let copy = permanent_of(&s, clone).expect("Clone entered as Gray Ogre");
    blink_with_ascension(&mut s, copy);
    assert!(matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|s| &s.decision),
        Some(Decision::EnterAsCopy { .. })
    ));
    let [StackObject::TriggeredAbility(blink)] = s.game().state.stack_objects.as_slice() else {
        panic!("Airbender Ascension's trigger stays on the stack during Clone's choice")
    };
    let ascension = s.battlefield_permanents_named(0, "Airbender Ascension")[0];
    assert_eq!(blink.source_ref(), Some(permanent(&s, ascension).object));
    let blink_id = blink.id;
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Exile));
    let [capture] = s.game().state.pending_triggers.as_slice() else {
        panic!("one Crocodile occurrence while Clone is in exile")
    };
    assert_eq!(capture.source_ref(), Some(crocodile));

    s.assert_exact_restore(|line| {
        assert_eq!(line.game().state.stack_objects[0].id(), blink_id);
        assert!(line.choose_target(Target::Permanent(ogre)));
        assert_ne!(permanent_of(line, clone).expect("Clone returned"), copy);
        assert!(line
            .game()
            .state
            .stack_objects
            .iter()
            .all(|item| item.id() != blink_id));
        settle(line);
        assert_eq!(zone_of(line, crocodile), Some(ZoneType::Graveyard));
    });
}

#[test]
fn emperor_crocodile_does_not_trigger_when_a_wipe_also_kills_its_companion() {
    let mut s = five_color_setup(&["Emperor Crocodile", "Gray Ogre", "Day of Judgment"]);
    // Visiting the companion first would leave Crocodile alone if the batch
    // exposed its individual moves.
    let [ogre, crocodile] = ["Gray Ogre", "Emperor Crocodile"].map(|name| {
        let permanent = s.force_permanent_on_battlefield(0, name);
        card_of(&s, permanent)
    });

    cast(&mut s, "Day of Judgment");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, crocodile), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn emperor_crocodile_captures_a_type_change_and_triggers_for_each_appearance() {
    let mut s = five_color_setup(&["Emperor Crocodile", "Gray Ogre", "Day of Judgment"]);
    let crocodile = s.force_permanent_on_battlefield(0, "Emperor Crocodile");
    let original = card_of(&s, crocodile);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let change_ogre_to = |kind| {
        Effect::until_end_of_turn(
            controlled_permanents_named("Gray Ogre"),
            Modification::SetTypes {
                types: vec![kind],
                subtypes: Vec::new(),
            },
        )
    };
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        change_ogre_to(CardType::Artifact),
        Effect::exile(controlled_permanents_named("Emperor Crocodile")),
        Effect::put_onto_battlefield(ObjectSelector::Moved, false),
        change_ogre_to(CardType::Creature),
    ]
    .into();
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);

    let returned = now(&s, original);
    assert_eq!(zone_of(&s, returned), Some(ZoneType::Battlefield));
    assert_ne!(original, returned);
    assert!(s.game().characteristics(ogre).is_creature());
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    let placing = s.game().state.trigger_placement.as_ref().unwrap();
    let sources: Vec<_> = placing.remaining.iter().map(|t| t.source_ref()).collect();
    assert_eq!(sources, [Some(original), Some(returned)]);
    settle(&mut s);
    assert_eq!(zone_of(&s, returned), Some(ZoneType::Graveyard));
}

#[test]
fn cr_701_23b_splinter_requires_the_public_match() {
    use crate::support::game::{clear_hand, move_from_library};
    use managym::agent::action::{Action, ActionType};

    let mut s = Scenario::new(
        crate::support::game::deck_of("Forest", "Splinter"),
        crate::support::game::deck(&[("Island", 36), ("Howling Mine", 4)]),
        161,
    );
    s.advance_to_active_step(0, StepKind::Main);
    clear_hand(&mut s, 1);
    let target = s.force_permanent_on_battlefield(1, "Howling Mine");
    let mine = card_of(&s, target);
    let graveyard = move_from_library(&mut s, 1, "Howling Mine", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "2GG");
    cast(&mut s, "Splinter");
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(&mut s);

    assert_eq!(zone_of(&s, mine), Some(ZoneType::Exile));
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|action| !matches!(action, Action::Decline { .. })));
    let public_offer = s
        .action_space()
        .actions
        .iter()
        .position(
            |action| matches!(action, Action::SelectCard { object, .. } if *object == graveyard),
        )
        .unwrap();
    s.step_action(public_offer);
    assert_eq!(zone_of(&s, graveyard), Some(ZoneType::Exile));

    for hidden_matches in 0..=2 {
        let mut branch = s.clone();
        for _ in 0..hidden_matches {
            let index = branch
                .action_space()
                .actions
                .iter()
                .position(|action| matches!(action, Action::SelectCard { .. }))
                .unwrap();
            branch.step_action(index);
        }
        assert!(branch.take_action_by_type(ActionType::DeclineChoice));
        branch.assert_zone_size(1, ZoneType::Exile, 2 + hidden_matches);
    }
}

#[test]
fn splinter_exiles_a_temporary_artifact_and_searches_by_name_not_type() {
    use crate::support::{
        game::{five_color_unfunded_setup, move_from_library},
        inspect::offered_cards,
        play::{choose_mode, pay_rest, select_card},
    };

    let mut s = five_color_unfunded_setup(&["Splinter", "Gray Ogre", "Stone by Sunlight"]);
    let target = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let untouched = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let graveyard = move_from_library(&mut s, 1, "Gray Ogre", ZoneType::Graveyard);
    s.set_player_mana_pool(0, "1W");
    cast(&mut s, "Stone by Sunlight");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(target)));
    pay_rest(&mut s);
    resolve_top(&mut s);
    assert!(s.game().characteristics(target).types.is_artifact());
    s.set_player_mana_pool(0, "2GG");
    cast(&mut s, "Splinter");
    assert!(s.choose_target(Target::Permanent(target)));
    pay_rest(&mut s);
    let card = card_of(&s, target);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
    assert!(offered_cards(&s).contains(&graveyard));
    assert!(
        s.action_space()
            .actions
            .iter()
            .all(|action| !matches!(action, managym::agent::action::Action::Decline { .. })),
        "a nonartifact card with the name is mandatory"
    );
    select_card(&mut s, graveyard);
    settle(&mut s);
    assert_eq!(zone_of(&s, graveyard), Some(ZoneType::Exile));
    assert_eq!(
        zone_of(&s, card_of(&s, untouched)),
        Some(ZoneType::Battlefield)
    );
}
