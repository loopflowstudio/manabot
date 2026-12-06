//! Instructions do as much as possible with the objects available (CR 609.3).

use crate::support::{
    game::{five_color_setup, move_card, move_from_library, move_to_hand, Scenario},
    inspect::{card_of, counters, library, zone_of},
    play::{cast_card, resolve_top, select_card, settle, spend_colorless},
};
use managym::{
    agent::action::ActionSpaceKind,
    state::{
        ability::{
            Ability, Actor, Condition, Effect, ObjectSelector, TargetSpec, TriggerCondition,
            TriggerSubject,
        },
        card::ReplacementEffect,
        game_object::{ObjectId, PlayerId},
        permanent::CounterKind,
        predicate::CardPredicate,
        target::Target,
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

#[test]
fn cr_122_5_and_609_3_move_counters() {
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre", "Runeclaw Bear"]);
    let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let dest = s.force_permanent_on_battlefield(0, "Runeclaw Bear");
    let source_obj = card_of(&s, source);
    let dest_obj = card_of(&s, dest);

    // Watch LastCounterRemoved on source and PutsCountersOn on dest.
    s.game_mut().state[source_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::LastCounterRemoved {
                subject: TriggerSubject::This,
                kind: CounterKind::PlusOnePlusOne,
            },
            intervening_if: None,
            program: vec![Effect::GainLife { amount: 5.into() }].into(),
        });
    s.game_mut().state[dest_obj]
        .abilities
        .push(Ability::Triggered {
            condition: TriggerCondition::PutsCountersOn {
                who: Actor::AnyPlayer,
                kind: Some(CounterKind::PlusOnePlusOne),
                subject: TriggerSubject::This,
            },
            intervening_if: None,
            program: vec![Effect::GainLife { amount: 3.into() }].into(),
        });
    s.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, 2);
    s.game_mut().scenario_refresh_priority().unwrap();

    // Moving onto the same permanent does nothing (CR 122.5): no triggers, no counter history.
    let mut same = s.clone();
    let spell = move_to_hand(&mut same, "Day of Judgment");
    same.game_mut().state[spell].spell_effects = vec![Effect::MoveCounters {
        from: ObjectSelector::Target(TargetSpec::creature()),
        to: ObjectSelector::Target(TargetSpec::creature()),
        kind: CounterKind::PlusOnePlusOne,
        count: 2.into(),
    }];
    cast_card(&mut same, spell);
    assert!(same.choose_target(Target::Permanent(source)));
    spend_colorless(&mut same);
    settle(&mut same);
    assert_eq!(counters(&same, source), 2);
    same.assert_life(0, 20);
    assert!(
        !same
            .game()
            .state
            .turn
            .put_counter_on(PlayerId(0), source_obj, None)
    );

    // Moving more counters than available moves all available (CR 609.3), applies
    // ModifyCounters replacement on placement, fires both removal & placement triggers,
    // and records counters_put_this_turn on the recipient (CR 122.6).
    let mut clamped = s.clone();
    clamped.game_mut().state[dest_obj]
        .replacement_effects
        .push(ReplacementEffect::ModifyCounters {
            kind: Some(CounterKind::PlusOnePlusOne),
            predicate: CardPredicate::creature(),
            multiplier: 2,
            additional: 0,
            effects_only: true,
        });
    let spell = move_to_hand(&mut clamped, "Day of Judgment");
    clamped.game_mut().state[spell].spell_effects = vec![Effect::MoveCounters {
        from: ObjectSelector::each_you_control(CardPredicate::subtype("Ogre")),
        to: ObjectSelector::each_you_control(CardPredicate::subtype("Bear")),
        kind: CounterKind::PlusOnePlusOne,
        count: 5.into(),
    }];
    cast_card(&mut clamped, spell);
    spend_colorless(&mut clamped);
    settle(&mut clamped);
    assert_eq!(counters(&clamped, source), 0);
    // 2 removed from source, doubled to 4 placed on dest.
    assert_eq!(counters(&clamped, dest), 4);
    // Both LastCounterRemoved (+5) and PutsCountersOn (+3) fired.
    clamped.assert_life(0, 28);
    assert!(clamped.game().state.turn.put_counter_on(
        PlayerId(0),
        dest_obj,
        Some(CounterKind::PlusOnePlusOne),
    ));
    assert!(
        clamped
            .game()
            .state
            .turn
            .put_counter_on(PlayerId(0), dest_obj, None)
    );
    assert!(
        !clamped
            .game()
            .state
            .turn
            .put_counter_on(PlayerId(0), dest_obj, Some(CounterKind::Lore))
    );

    // Moving 0 available counters does nothing and fires no triggers.
    let mut empty = s.clone();
    empty.game_mut().state.permanents[source]
        .as_mut()
        .unwrap()
        .change_counters(CounterKind::PlusOnePlusOne, -2);
    let spell = move_to_hand(&mut empty, "Day of Judgment");
    empty.game_mut().state[spell].spell_effects = vec![Effect::MoveCounters {
        from: ObjectSelector::each_you_control(CardPredicate::subtype("Ogre")),
        to: ObjectSelector::each_you_control(CardPredicate::subtype("Bear")),
        kind: CounterKind::PlusOnePlusOne,
        count: 2.into(),
    }];
    cast_card(&mut empty, spell);
    spend_colorless(&mut empty);
    settle(&mut empty);
    assert_eq!(counters(&empty, dest), 0);
    empty.assert_life(0, 20);
    assert!(
        !empty
            .game()
            .state
            .turn
            .put_counter_on(PlayerId(0), dest_obj, None)
    );
    // Suppress unused import warning if Condition isn't used elsewhere in this file.
    let _ = Condition::PutCounterOnSourceThisTurn { kind: None };
}
