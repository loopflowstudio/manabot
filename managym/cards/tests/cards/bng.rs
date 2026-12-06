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
        inspect::{card_of, counters_of, permanent_of, zone_of},
        play::{choose_mode, resolve_top},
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

    let mut s = five_color_setup(&["Arbiter of the Ideal", "Gray Ogre", "Hill Giant"]);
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
    let top = pin_top(&mut s, &["Gray Ogre"])[0];
    s.advance_to_active_step(0, StepKind::Upkeep);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Library));

    let mut declined = s.clone();
    choose_mode(&mut declined, 1);
    assert_eq!(zone_of(&declined, top), Some(ZoneType::Library));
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
}
