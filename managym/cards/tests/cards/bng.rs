//! Tests for cards filed in `src/bng.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    play::{cast, settle},
};
use managym::state::game_object::Target;

#[test]
fn searing_blood_hits_the_controller_only_when_the_creature_dies() {
    for (victim, life) in [("Gray Ogre", 17), ("Agent of Treachery", 20)] {
        let mut s = five_color_setup(&["Searing Blood", victim]);
        let creature = s.force_permanent_on_battlefield(1, victim);
        cast(&mut s, "Searing Blood");
        assert!(s.choose_target(Target::Permanent(creature)));
        settle(&mut s);
        s.assert_life(1, life);
        s.assert_life(0, 20);
    }
}

#[test]
fn searing_blood_uses_the_controller_at_death_not_at_resolution() {
    use crate::support::play::spend_colorless;

    let mut s = five_color_setup(&[
        "Searing Blood",
        "Agent of Treachery",
        "Insurrection",
        "Lightning Bolt",
    ]);
    let creature = s.force_permanent_on_battlefield(1, "Agent of Treachery");
    cast(&mut s, "Searing Blood");
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(&mut s);
    s.assert_life(1, 20);
    s.set_player_mana_pool(0, "5RRRR");
    cast(&mut s, "Insurrection");
    spend_colorless(&mut s);
    settle(&mut s);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(creature)));
    settle(&mut s);
    s.assert_life(0, 17);
    s.assert_life(1, 20);
}

/// Born of the Gods' three Temples enter tapped, scry 1 as they enter (the
/// top card stays or goes to the bottom, as chosen) and pay either of their
/// two colors, and no other.
#[test]
fn temples_enter_tapped_scry_one_and_supply_either_color() {
    for (name, colors) in [
        ("Temple of Enlightenment", "WU"),
        ("Temple of Malice", "BR"),
        ("Temple of Plenty", "GW"),
    ] {
        crate::support::play::temple_scries_one_and_pays_either_color(name, colors);
    }
}

#[test]
fn cr_611_2e_arbiter_entrant_triggers_an_enchantment_entry() {
    use crate::support::{
        game::{inject_ability, pin_top},
        inspect::{card_of, counters_of, library_top, permanent_of, zone_of},
        play::{choose_mode, resolve_top, spend_colorless},
    };
    use managym::{
        flow::turn::StepKind,
        state::{
            ability::{Ability, Effect, ObjectSelector, TriggerSubject},
            card::CardType,
            permanent::CounterKind,
            predicate::CardPredicate,
            zone::ZoneType,
        },
    };

    let mut s = five_color_setup(&[
        "Arbiter of the Ideal",
        "Gray Ogre",
        "Hill Giant",
        "Heartless Act",
    ]);
    let arbiter = s.force_permanent_on_battlefield(0, "Arbiter of the Ideal");
    let watcher = s.force_permanent_on_battlefield(0, "Hill Giant");
    let source = card_of(&s, watcher);
    inject_ability(
        &mut s,
        source,
        Ability::when_enters(
            TriggerSubject::any(CardPredicate::card_type(CardType::Enchantment)),
            vec![Effect::put_counters(
                ObjectSelector::This,
                CounterKind::PlusOnePlusOne,
                1,
            )],
        ),
    );
    s.game_mut().state.permanents[arbiter]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(1, StepKind::Main);
    let mut ineligible = s.clone();
    let instant = pin_top(&mut ineligible, &["Heartless Act"])[0];
    ineligible.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut ineligible);
    assert!(ineligible.game().state.stack_objects.is_empty());
    assert_eq!(library_top(&ineligible, 0), instant);

    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    let definition = s.game().state[top].definition_id;
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [managym::state::stack_object::StackObject::TriggeredAbility(
            _
        )]
    ));
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Library));
    assert!(s.drain_events().iter().any(|event| matches!(
        event, managym::flow::event::GameEvent::CardRevealed { definition: shown, .. } if *shown == definition
    )));

    let mut declined = s.clone();
    choose_mode(&mut declined, 1);
    assert_eq!(zone_of(&declined, top), Some(ZoneType::Library));
    assert_eq!(library_top(&declined, 0), top);
    assert_eq!(
        counters_of(&declined, watcher, CounterKind::PlusOnePlusOne),
        0
    );

    choose_mode(&mut s, 0);
    settle(&mut s);
    let ogre = permanent_of(&s, top).unwrap();
    let view = s.game().characteristics(ogre);
    assert!(view.types.types.contains(&CardType::Enchantment));
    assert!(view.is_creature());
    assert_eq!(counters_of(&s, ogre, CounterKind::Manifestation), 1);
    assert_eq!(counters_of(&s, watcher, CounterKind::PlusOnePlusOne), 1);

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1B");
    cast(&mut s, "Heartless Act");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(Target::Permanent(ogre)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    if s.action_space().kind == managym::agent::action::ActionSpaceKind::Modal {
        choose_mode(&mut s, 0);
    }
    settle(&mut s);
    assert_eq!(counters_of(&s, ogre, CounterKind::Manifestation), 0);
    assert!(s.game().characteristics(ogre).types.is_enchantment());
}

#[test]
fn arbiter_reveals_on_untapping_by_a_spell_not_on_entry() {
    use crate::support::{
        game::pin_top,
        inspect::{library_top, permanent_named, tapped, zone_of},
        play::{enter_and_settle, resolve_top, spend_colorless},
    };
    use managym::{
        flow::event::GameEvent,
        state::{player::ManaPayment, zone::ZoneType},
    };

    let mut s = five_color_setup(&["Arbiter of the Ideal", "Witch's Web", "Searing Blood"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let top = pin_top(&mut s, &["Searing Blood"])[0];
    let definition = s.game().state[top].definition_id;
    enter_and_settle(&mut s, "Arbiter of the Ideal");
    let arbiter = permanent_named(&s, "Arbiter of the Ideal");
    let revealed = |event: &GameEvent| {
        matches!(
            event, GameEvent::CardRevealed { definition: shown, .. } if *shown == definition
        )
    };
    assert!(!s.drain_events().iter().any(revealed));

    s.game_mut().state.permanents[arbiter]
        .as_mut()
        .unwrap()
        .tapped = true;
    cast(&mut s, "Witch's Web");
    assert!(s.choose_target(Target::Permanent(arbiter)));
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(!tapped(&s, arbiter));
    resolve_top(&mut s);
    assert!(s.drain_events().iter().any(revealed));
    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, top), Some(ZoneType::Library));
    assert_eq!(library_top(&s, 0), top);

    s.game_mut().state.permanents[arbiter]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.advance_to_active_step(1, managym::flow::turn::StepKind::Main);
    s.advance_to_active_step(0, managym::flow::turn::StepKind::Upkeep);
    assert!(!tapped(&s, arbiter));
    resolve_top(&mut s);
    assert!(s.drain_events().iter().any(revealed));
    assert_eq!(library_top(&s, 0), top);
}
