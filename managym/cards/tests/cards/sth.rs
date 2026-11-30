//! Tests for cards filed in `src/sth.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::{card_of, tapped, zone_of},
    play::{cast, enter_and_settle, select_card, settle, spend_colorless},
};
use managym::{
    flow::turn::StepKind,
    state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    },
};

#[test]
fn fling_deals_the_sacrificed_creatures_last_known_power() {
    let mut s = five_color_setup(&["Fling", "Giant Growth", "Gray Ogre", "Hill Giant"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let giant = s.force_permanent_on_battlefield(0, "Hill Giant");
    let fodder = card_of(&s, giant);
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(giant)));
    settle(&mut s);

    cast(&mut s, "Fling");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    select_card(&mut s, fodder);
    spend_colorless(&mut s);
    assert_eq!(zone_of(&s, fodder), Some(ZoneType::Graveyard));
    assert!(s.game().state.permanents[ogre].is_some());
    s.assert_life(1, 20);
    settle(&mut s);
    s.assert_life(1, 14);
}

#[test]
fn intruder_alarm_stops_untapping_until_a_creature_enters() {
    let mut s = five_color_setup(&["Intruder Alarm", "Gray Ogre"]);
    s.force_permanent_on_battlefield(0, "Intruder Alarm");
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let island = s.force_permanent_on_battlefield(1, "Island");
    for id in [ogre, island] {
        s.game_mut().state.permanents[id].as_mut().unwrap().tapped = true;
    }
    s.game_mut().scenario_refresh_priority().unwrap();
    s.advance_to_active_step(1, StepKind::Main);
    assert!(tapped(&s, ogre), "creatures don't untap");
    assert!(!tapped(&s, island), "lands still untap");
    s.advance_to_active_step(0, StepKind::Main);
    enter_and_settle(&mut s, "Gray Ogre");
    settle(&mut s);
    assert!(!tapped(&s, ogre));
}
