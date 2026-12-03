//! Urza's Destiny card behavior.

use crate::support::{
    game::{five_color_setup, move_to_hand, set_counters, Scenario},
    inspect::{card_of, permanent_of, zone_of},
    play::{cast, cast_card, resolve_top, settle, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    flow::{decision::Decision, turn::StepKind},
    state::{
        ability::{Effect, ObjectSelector, Scope},
        card::CardType,
        effect::Modification,
        game_object::{PermanentId, Target},
        permanent::CounterKind,
        predicate::CardPredicate,
        zone::ZoneType,
    },
};

fn start_ascension_blink(s: &mut Scenario, target: PermanentId) {
    let ascension = s.force_permanent_on_battlefield(0, "Airbender Ascension");
    set_counters(s, ascension, CounterKind::Quest, 4);
    s.advance_to_active_step(0, StepKind::End);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(target)));
    resolve_top(s);
}

#[test]
fn emperor_crocodile_triggers_while_its_only_companion_is_in_exile() {
    let mut s = five_color_setup(&["Emperor Crocodile", "Airbender Ascension", "Gray Ogre"]);
    let crocodile = s.force_permanent_on_battlefield(0, "Emperor Crocodile");
    let crocodile = card_of(&s, crocodile);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre_card = card_of(&s, ogre);

    start_ascension_blink(&mut s, ogre);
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
    start_ascension_blink(&mut s, copy);
    assert!(matches!(
        s.game()
            .state
            .suspended_decision
            .as_ref()
            .map(|s| &s.decision),
        Some(Decision::EnterAsCopy { .. })
    ));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, clone), Some(ZoneType::Exile));
    let [capture] = s.game().state.pending_triggers.as_slice() else {
        panic!("one Crocodile occurrence while Clone is in exile")
    };
    assert_eq!(capture.source_ref(), Some(crocodile));

    let snapshot = s.snapshot();
    let mut restored = s.clone();
    restored.restore(&snapshot);
    assert_eq!(snapshot.state_digest(), restored.snapshot().state_digest());
    for line in [&mut s, &mut restored] {
        assert!(line.choose_target(Target::Permanent(ogre)));
        assert_ne!(permanent_of(line, clone).expect("Clone returned"), copy);
        settle(line);
        assert_eq!(zone_of(line, crocodile), Some(ZoneType::Graveyard));
    }
    assert_eq!(
        s.snapshot().state_digest(),
        restored.snapshot().state_digest()
    );
}

#[test]
fn emperor_crocodile_does_not_trigger_when_a_wipe_also_kills_its_companion() {
    let mut s = five_color_setup(&["Emperor Crocodile", "Gray Ogre", "Day of Judgment"]);
    let crocodile = s.force_permanent_on_battlefield(0, "Emperor Crocodile");
    let crocodile = card_of(&s, crocodile);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let ogre = card_of(&s, ogre);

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
    let named = |name: &str| {
        ObjectSelector::each(
            Scope::YouControl,
            CardPredicate {
                named: Some(name.into()),
                ..Default::default()
            },
        )
    };
    let change_ogre_to = |kind| {
        Effect::until_end_of_turn(
            named("Gray Ogre"),
            Modification::SetTypes {
                types: vec![kind],
                subtypes: Vec::new(),
            },
        )
    };
    let spell = move_to_hand(&mut s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        change_ogre_to(CardType::Artifact),
        Effect::exile(named("Emperor Crocodile")),
        Effect::put_onto_battlefield(ObjectSelector::Moved, false),
        change_ogre_to(CardType::Creature),
    ];
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);

    let returned = permanent_of(&s, original).expect("Crocodile returned");
    let returned = card_of(&s, returned);
    assert_ne!(original, returned);
    assert!(s.game().characteristics(ogre).is_creature());
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    let placing = s.game().state.trigger_placement.as_ref().unwrap();
    let sources: Vec<_> = placing.remaining.iter().map(|t| t.source_ref()).collect();
    assert_eq!(sources.len(), 2);
    assert!(sources.contains(&Some(original)) && sources.contains(&Some(returned)));
    settle(&mut s);
    assert_eq!(zone_of(&s, returned), Some(ZoneType::Graveyard));
}

#[test]
fn cr_701_23b_splinter_requires_the_public_match() {
    use crate::support::game::{clear_hand, move_from_library, Scenario};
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
