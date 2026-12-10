use crate::support::{
    game::{move_to_hand, response_priority_setup, Scenario},
    play::resolve_top,
};
use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

fn destroy_creatures_and_artifacts_then_end_turn(s: &mut Scenario) {
    use crate::support::play::cast_card;
    use managym::state::{
        ability::{Effect, ObjectClause, ObjectSelector},
        card::CardType,
        predicate::CardPredicate,
    };

    let spell = move_to_hand(s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::destroy(ObjectSelector::each(ObjectClause::permanent(
            CardPredicate {
                card_types_any: vec![CardType::Creature, CardType::Artifact],
                ..Default::default()
            },
        ))),
        Effect::EndTheTurn,
    ]
    .into();
    cast_card(s, spell);
    resolve_top(s);
}

#[test]
fn cr_725_1f_death_during_end_the_turn_opens_cleanup_priority() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{bolt, settle},
    };
    use managym::state::{
        card::{Keyword, Keywords, StaticAbility, StaticScope},
        effect::Modification,
        game_object::PlayerId,
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    };

    let mut s = response_priority_setup(&[
        "Day of Judgment",
        "Curious Farm Animals",
        "Lightning Bolt",
        "Sol Ring",
    ]);
    let animals = s.force_permanent_on_battlefield(0, "Curious Farm Animals");
    let card = card_of(&s, animals);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let ring = card_of(&s, ring);
    s.game_mut().state[ring]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate::creature()),
            None,
            vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::Indestructible,
            ]))],
        ));
    bolt(&mut s, animals);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));

    destroy_creatures_and_artifacts_then_end_turn(&mut s);

    assert_eq!(zone_of(&s, ring), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    settle(&mut s);
    s.assert_life(0, 23);
}

/// Ending the turn again from the cleanup priority window exiles the waiting
/// dies trigger and starts a new cleanup step that gives no priority.
#[test]
fn cr_725_1d_ending_the_turn_during_cleanup_starts_a_new_cleanup() {
    use crate::support::{
        inspect::{card_of, zone_of},
        play::{activate, bolt},
    };
    use managym::state::{
        card::{Keyword, Keywords, StaticAbility, StaticScope},
        effect::Modification,
        predicate::CardPredicate,
        zone::ZoneType,
    };

    let mut s = response_priority_setup(&[
        "Day of Judgment",
        "Curious Farm Animals",
        "Lightning Bolt",
        "Sol Ring",
        "Sundial of the Infinite",
    ]);
    let animals = s.force_permanent_on_battlefield(0, "Curious Farm Animals");
    let card = card_of(&s, animals);
    let ring = s.force_permanent_on_battlefield(0, "Sol Ring");
    let ring = card_of(&s, ring);
    s.game_mut().state[ring]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::all(CardPredicate::creature()),
            None,
            vec![Modification::AddKeywords(Keywords::of(&[
                Keyword::Indestructible,
            ]))],
        ));
    bolt(&mut s, animals);
    let turn = s.game().state.turn.turn_number;
    destroy_creatures_and_artifacts_then_end_turn(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(s.current_step(), StepKind::Cleanup);
    assert_eq!(s.game().state.stack_objects.len(), 1);

    let sundial = s.force_permanent_on_battlefield(0, "Sundial of the Infinite");
    s.force_permanent_on_battlefield(0, "Plains");
    activate(&mut s, sundial, 0);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    s.pass_priority();
    s.pass_priority();

    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(s.game().state.turn.turn_number, turn + 1);
    assert_eq!(s.active_player(), 1);
    s.assert_life(0, 20);
}

#[test]
fn cr_725_1a_end_the_turn_discards_triggers_from_earlier_instructions() {
    use crate::support::inspect::{card_of, zone_of};
    use managym::state::zone::ZoneType;

    let mut s = response_priority_setup(&["Day of Judgment", "Curious Farm Animals"]);
    let animals = s.force_permanent_on_battlefield(0, "Curious Farm Animals");
    let card = card_of(&s, animals);
    destroy_creatures_and_artifacts_then_end_turn(&mut s);

    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    assert_eq!(s.active_player(), 1);
    assert!(s.game().state.stack_objects.is_empty());
    s.assert_life(0, 20);
}
