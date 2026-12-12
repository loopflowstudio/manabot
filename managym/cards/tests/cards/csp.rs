//! Tests for cards filed in `src/csp.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::{permanent_of, zone_of};
use crate::support::{
    game::{five_color_setup, set_counters},
    inspect::{counters_of, keywords, permanent_named},
    play::{activate, settle},
};
use managym::state::{card::Keyword, permanent::CounterKind, zone::ZoneType};

/// Dark Depths enters with ten ice counters; removing the last one triggers
/// once, sacrificing it for Marit Lage.
#[test]
fn dark_depths_becomes_marit_lage_when_its_last_ice_counter_is_removed() {
    let mut s = five_color_setup(&["Dark Depths"]);
    let object = crate::support::inspect::library_card(&s, 0, "Dark Depths");
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    let depths = permanent_of(&s, object).unwrap();
    assert_eq!(counters_of(&s, depths, CounterKind::Ice), 10);
    assert!(s.game().characteristics(depths).mana_abilities.is_empty());
    activate(&mut s, depths, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, depths, CounterKind::Ice), 9);
    set_counters(&mut s, depths, CounterKind::Ice, 1);
    activate(&mut s, depths, 0);
    settle(&mut s);
    assert_eq!(zone_of(&s, object), Some(ZoneType::Graveyard));
    let lage = permanent_named(&s, "Marit Lage");
    let view = s.game().characteristics(lage);
    assert_eq!(view.pt(), (20, 20));
    assert!(keywords(&s, lage).has(Keyword::Flying));
    assert!(keywords(&s, lage).has(Keyword::Indestructible));
    assert_eq!(s.battlefield_permanents_named(0, "Marit Lage").len(), 1);
}

#[test]
fn foundations_spell_flashfreeze() {
    crate::check_counterspell("Flashfreeze", "Gray Ogre", "Sol Ring");
}

#[test]
fn foundations_5e_deathmark() {
    use crate::support::game::five_color_setup;
    use crate::support::inspect::{card_of, offered_targets, zone_of};
    use crate::support::play::{cast, settle};
    use managym::state::game_object::Target;
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Deathmark",
        "Savannah Lions",
        "Llanowar Elves",
        "Gray Ogre",
        "Lathril, Blade of the Elves",
    ]);
    let lions = s.force_permanent_on_battlefield(1, "Savannah Lions");
    let elves = s.force_permanent_on_battlefield(1, "Llanowar Elves");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let lathril = s.force_permanent_on_battlefield(1, "Lathril, Blade of the Elves");
    let card = card_of(&s, lathril);
    cast(&mut s, "Deathmark");
    let offers = offered_targets(&s);
    assert!(offers.contains(&Target::Permanent(lions)));
    assert!(offers.contains(&Target::Permanent(elves)));
    assert!(!offers.contains(&Target::Permanent(ogre)));
    assert!(s.choose_target(Target::Permanent(lathril)));
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
}

#[test]
fn dark_depths_retriggers_after_a_counter_but_cannot_sacrifice_a_departed_land() {
    use crate::support::{
        game::{force_new_card_in_hand, move_card},
        inspect::card_of,
        play::{cast_card, choose_mode, resolve_top},
    };
    use managym::state::{game_object::Target, stack_object::StackObject};

    let mut s = five_color_setup(&["Dark Depths", "Consign to Memory"]);
    let depths = s.force_permanent_on_battlefield(0, "Dark Depths");
    let object = card_of(&s, depths);
    set_counters(&mut s, depths, CounterKind::Ice, 1);
    activate(&mut s, depths, 0);
    crate::support::play::spend_colorless(&mut s);
    resolve_top(&mut s);
    let stack = &s.game().state.stack_objects;
    assert!(matches!(
        stack.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    let first = stack[0].id();

    let consign = force_new_card_in_hand(&mut s, 1, "Consign to Memory");
    s.pass_priority();
    cast_card(&mut s, consign);
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::StackAbility(first)));
    resolve_top(&mut s);
    let stack = &s.game().state.stack_objects;
    assert!(matches!(
        stack.as_slice(),
        [StackObject::TriggeredAbility(_)]
    ));
    assert_ne!(stack[0].id(), first);

    let mut stays = s.clone();
    settle(&mut stays);
    assert_eq!(stays.battlefield_permanents_named(0, "Marit Lage").len(), 1);
    move_card(&mut s, object, ZoneType::Exile);
    s.game_mut().scenario_refresh_priority().unwrap();
    settle(&mut s);
    assert!(s.battlefield_permanents_named(0, "Marit Lage").is_empty());
}

/// Fury of the Horde pitches two red cards (CR 118.9) and adds an additional
/// combat followed by a main phase after this main phase (CR 500.8).
#[test]
fn fury_of_the_horde_exiles_two_red_cards_for_an_extra_combat() {
    use crate::support::game::{clear_hand, five_color_unfunded_setup, move_to_hand};
    use crate::support::inspect::{offer_labels, zone_of};
    use crate::support::play::{cast_card, choose, select_card, settle};
    use managym::agent::action::Action;
    use managym::state::zone::ZoneType;

    let mut s = five_color_unfunded_setup(&["Fury of the Horde", "Gray Ogre", "Hill Giant"]);
    clear_hand(&mut s, 0);
    let fury = move_to_hand(&mut s, "Fury of the Horde");
    let first = move_to_hand(&mut s, "Gray Ogre");
    let second = move_to_hand(&mut s, "Hill Giant");
    cast_card(&mut s, fury);
    if offer_labels(&s).iter().any(|l| l.contains("exile")) {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    select_card(&mut s, first);
    select_card(&mut s, second);
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, second), Some(ZoneType::Exile));
    let turn = &s.game().state.turn;
    assert_eq!(turn.additional_combats.len(), 1);
    assert!(turn.additional_combats[0].followed_by_main);
}

#[test]
fn fury_of_the_horde_cannot_pitch_with_fewer_than_two_other_red_cards() {
    use crate::support::game::{clear_hand, five_color_unfunded_setup, move_to_hand};
    use crate::support::play::castable;

    let mut s = five_color_unfunded_setup(&["Fury of the Horde", "Gray Ogre", "Llanowar Elves"]);
    clear_hand(&mut s, 0);
    let fury = move_to_hand(&mut s, "Fury of the Horde");
    move_to_hand(&mut s, "Gray Ogre");
    move_to_hand(&mut s, "Llanowar Elves");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!castable(&mut s, fury));
}

/// Pitching two red cards changes the cost, not the timing: a sorcery stays
/// uncastable during combat (CR 118.9c, 117.1a).
#[test]
fn fury_of_the_horde_alternative_cost_keeps_sorcery_timing() {
    use crate::support::game::{clear_summoning_sickness, combat_priority_setup, move_to_hand};
    use crate::support::play::{attack_with_group, castable, pass_until};
    use managym::agent::action::ActionSpaceKind;

    let mut s = combat_priority_setup(&["Fury of the Horde", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let fury = move_to_hand(&mut s, "Fury of the Horde");
    move_to_hand(&mut s, "Hill Giant");
    move_to_hand(&mut s, "Hill Giant");
    assert!(castable(&mut s, fury), "main phase with two red cards");
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with_group(&mut s, &[ogre]);
    pass_until(&mut s, ActionSpaceKind::Priority);
    assert!(!castable(&mut s, fury), "combat");
}

/// Outside a main phase Fury of the Horde only untaps the creatures that
/// attacked; no combat phase is added (CR 500.8).
#[test]
fn fury_of_the_horde_outside_a_main_phase_only_untaps_attackers() {
    use crate::support::game::{clear_summoning_sickness, combat_priority_setup, move_to_hand};
    use crate::support::inspect::tapped;
    use crate::support::play::{attack_with, cast_card, pass_until};
    use managym::agent::action::ActionSpaceKind;

    let mut s = combat_priority_setup(&["Fury of the Horde", "Gray Ogre", "High Fae Trickster"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let bystander = s.force_permanent_on_battlefield(0, "High Fae Trickster");
    s.game_mut().state.permanents[bystander]
        .as_mut()
        .unwrap()
        .tapped = true;
    pass_until(&mut s, ActionSpaceKind::DeclareAttacker);
    attack_with(&mut s, ogre);
    assert!(tapped(&s, ogre));
    s.set_player_mana_pool(0, "5RR");
    let fury = move_to_hand(&mut s, "Fury of the Horde");
    cast_card(&mut s, fury);
    settle(&mut s);
    assert!(!tapped(&s, ogre));
    assert!(tapped(&s, bystander), "only creatures that attacked untap");
    assert!(s.game().state.turn.additional_combats.is_empty());
}

/// CR 118.9d: an alternative cost does not remove cost increases, so Thalia's
/// {1} tax is still paid when pitching two red cards.
#[test]
fn fury_of_the_horde_still_pays_a_cost_increase_when_pitching() {
    use crate::support::game::{clear_hand, five_color_unfunded_setup, move_to_hand};
    use crate::support::play::castable;

    let mut s = five_color_unfunded_setup(&[
        "Fury of the Horde",
        "Gray Ogre",
        "Hill Giant",
        "Thalia, Guardian of Thraben",
    ]);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    clear_hand(&mut s, 0);
    let fury = move_to_hand(&mut s, "Fury of the Horde");
    move_to_hand(&mut s, "Gray Ogre");
    move_to_hand(&mut s, "Hill Giant");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(!castable(&mut s, fury), "the one-mana tax is unpaid");
    s.set_player_mana_pool(0, "1");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(castable(&mut s, fury));
}
