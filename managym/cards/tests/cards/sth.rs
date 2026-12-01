//! Tests for cards filed in `src/sth.rs`, in card order.

use crate::support::{
    game::five_color_setup,
    inspect::tapped,
    play::{enter_and_settle, settle},
};
use managym::flow::turn::StepKind;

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

#[test]
fn cr_608_2k_wall_of_tears_returns_a_blocked_noncreature() {
    use crate::support::{
        game::{clear_summoning_sickness, until_end_of_turn},
        inspect::{card_of, zone_of},
        play::resolve_top,
    };
    use managym::state::{card::CardType, effect::Modification, zone::ZoneType};

    let mut s = five_color_setup(&["Wall of Tears", "Bear Cub"]);
    let cub = s.force_permanent_on_battlefield(0, "Bear Cub");
    let card = card_of(&s, cub);
    s.force_permanent_on_battlefield(1, "Wall of Tears");
    clear_summoning_sickness(&mut s, cub);
    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_step(StepKind::DeclareBlockers);
    s.declare_block();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    until_end_of_turn(
        &mut s,
        cub,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    assert!(!s.game().characteristics(cub).is_creature());
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Battlefield));
    s.advance_to_step(StepKind::EndOfCombat);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Hand));
}
