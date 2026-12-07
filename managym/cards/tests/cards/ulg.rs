//! Tests for cards filed in `src/ulg.rs`, in card order.

use crate::support::inspect::{permanent_of, zone_of};
use crate::support::{
    game::{five_color_setup, Scenario},
    inspect::tapped,
    play::{activate, bolt, cast, cast_card, enter_and_settle, settle},
};
use managym::{
    agent::{action::ActionSpaceKind, observation::Observation},
    flow::turn::StepKind,
    state::{
        card::Keyword,
        game_object::{PlayerId, Target},
        mana::Color,
        zone::ZoneType,
    },
};

#[test]
fn rancor_grants_trample_and_returns_only_from_the_battlefield() {
    let mut s = five_color_setup(&["Rancor", "Gray Ogre", "Lightning Bolt"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let rancor = cast(&mut s, "Rancor");
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    let creature = s.game().characteristics(ogre);
    assert_eq!(creature.pt(), (4, 2));
    assert!(creature.keywords.has(Keyword::Trample));
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, rancor), Some(ZoneType::Hand));

    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast_card(&mut s, rancor);
    assert!(s.choose_target(Target::Permanent(ogre)));
    bolt(&mut s, ogre);
    settle(&mut s);
    assert_eq!(zone_of(&s, rancor), Some(ZoneType::Graveyard));
}

#[test]
fn treetop_village_enters_tapped_and_becomes_a_3_3_green_ape_until_end_of_turn() {
    let mut s = five_color_setup(&["Treetop Village"]);
    let object = enter_and_settle(&mut s, "Treetop Village");
    let village = permanent_of(&s, object).unwrap();
    assert!(tapped(&s, village));
    activate(&mut s, village, 0);
    settle(&mut s);
    let view = s.game().characteristics(village);
    assert!(view.is_creature() && view.is_land());
    assert_eq!((view.power, view.toughness), (3, 3));
    assert!(view.creature_types.contains("Ape"));
    assert!(view.keywords.has(Keyword::Trample));
    assert_eq!(
        view.colors.iter().copied().collect::<Vec<_>>(),
        vec![Color::Green]
    );
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert!(!s.game().characteristics(village).is_creature());
}

/// CR 302.6: a land animated on the turn it came under its controller's
/// control cannot attack; one controlled since the turn began can. The
/// observation reports sickness only while it is a creature without haste.
#[test]
fn treetop_village_animated_the_turn_it_enters_cannot_attack() {
    let mut s = five_color_setup(&["Treetop Village"]);
    s.allow_priority_floats();
    let object = enter_and_settle(&mut s, "Treetop Village");
    let village = permanent_of(&s, object).unwrap();
    s.game_mut().state.permanents[village]
        .as_mut()
        .unwrap()
        .tapped = false;
    let id = s.game().state.permanents[village].as_ref().unwrap().id.0 as i32;
    let sick = |s: &Scenario| {
        Observation::for_player(s.game(), PlayerId(0))
            .agent_permanents
            .iter()
            .find(|row| row.id == id)
            .map(|row| row.is_summoning_sick)
    };
    let can_tap = |s: &mut Scenario| {
        use managym::agent::action::Action;
        s.game_mut().scenario_refresh_priority().unwrap();
        s.action_space().actions.iter().any(|action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == village))
    };
    assert_eq!(sick(&s), Some(false), "a land is never sick");
    assert!(can_tap(&mut s));
    activate(&mut s, village, 0);
    settle(&mut s);
    assert_eq!(sick(&s), Some(true), "an Ape that entered this turn");
    assert!(!can_tap(&mut s));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_ne!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);

    s.advance_to_active_step(0, StepKind::Main);
    s.set_player_mana_pool(0, "1G");
    activate(&mut s, village, 0);
    settle(&mut s);
    assert!(can_tap(&mut s));
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
}

#[test]
fn treetop_village_reanimation_overwrites_base_size_but_keeps_modifiers() {
    use crate::support::game::{set_counters, until_end_of_turn};
    use managym::state::{effect::Modification, permanent::CounterKind};
    let mut s = five_color_setup(&["Treetop Village"]);
    let village = s.force_permanent_on_battlefield(0, "Treetop Village");
    activate(&mut s, village, 0);
    settle(&mut s);
    until_end_of_turn(
        &mut s,
        village,
        Modification::SetBasePt {
            power: Some(5),
            toughness: Some(5),
        },
    );
    set_counters(&mut s, village, CounterKind::PlusOnePlusOne, 1);
    assert_eq!(s.game().characteristics(village).pt(), (6, 6));
    activate(&mut s, village, 0);
    settle(&mut s);
    assert_eq!(s.game().characteristics(village).pt(), (4, 4));
}
