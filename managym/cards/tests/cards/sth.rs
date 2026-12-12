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

#[test]
fn intruder_alarm_triggers_for_each_creature_in_the_same_entry_batch() {
    use crate::support::{
        inspect::card_of,
        play::{cast, resolve_top, spend_colorless},
    };

    let mut s = five_color_setup(&["Intruder Alarm", "Dragon Fodder"]);
    let alarm = s.force_permanent_on_battlefield(0, "Intruder Alarm");
    cast(&mut s, "Dragon Fodder");
    spend_colorless(&mut s);
    resolve_top(&mut s);
    while s.action_space().kind == managym::agent::action::ActionSpaceKind::OrderTriggers {
        s.step_action(0);
    }
    let stack = &s.game().state.stack_objects;
    assert_eq!(stack.len(), 2);
    assert!(stack
        .iter()
        .all(|trigger| trigger.source_object() == Some(card_of(&s, alarm))));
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

#[test]
fn cr_707_10_fling_copy_uses_the_original_sacrifice() {
    use crate::support::{
        game::{five_color_setup, until_end_of_turn},
        inspect::{card_of, top_spell, zone_of},
        play::{cast, choose, resolve_top, select_card, settle, spend_colorless, target_opponent},
    };
    use managym::{
        agent::action::Action,
        state::{effect::Modification, game_object::Target, zone::ZoneType},
    };

    for copier in ["Teach by Example", "Fork"] {
        let mut s = five_color_setup(&["Fling", copier, "Gray Ogre"]);
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let sacrifice = card_of(&s, ogre);
        until_end_of_turn(&mut s, ogre, Modification::pump(3, 0));
        if copier == "Teach by Example" {
            s.set_player_mana_pool(0, "UU");
            cast(&mut s, copier);
            settle(&mut s);
        }
        s.set_player_mana_pool(0, "1R");
        cast(&mut s, "Fling");
        target_opponent(&mut s);
        if zone_of(&s, sacrifice) != Some(ZoneType::Graveyard) {
            select_card(&mut s, sacrifice);
        }
        spend_colorless(&mut s);
        assert_eq!(zone_of(&s, sacrifice), Some(ZoneType::Graveyard));
        if copier == "Fork" {
            let fling = top_spell(&s).object;
            s.set_player_mana_pool(0, "RR");
            cast(&mut s, copier);
            assert!(s.choose_target(Target::StackSpell(fling)));
        }
        resolve_top(&mut s);
        choose(&mut s, |a| matches!(a, Action::Decline { .. }));
        assert_eq!(s.game().state.stack_objects.len(), 2);
        assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
        resolve_top(&mut s);
        s.assert_life(1, 15);
        resolve_top(&mut s);
        s.assert_life(1, 10);
    }
}

/// Mulch puts the revealed lands into the hand and the rest into the
/// graveyard.
#[test]
fn mulch_keeps_the_lands_of_the_top_four() {
    use crate::support::{
        game::pin_top,
        inspect::{now, zone_of},
        play::{cast, spend_colorless},
    };
    use managym::state::zone::ZoneType::{Graveyard, Hand};
    for top in [
        ["Forest", "Gray Ogre", "Island", "Hill Giant"],
        ["Gray Ogre", "Hill Giant", "Gray Ogre", "Hill Giant"],
    ] {
        let mut s = five_color_setup(&["Mulch", "Gray Ogre", "Hill Giant"]);
        let cards = pin_top(&mut s, &top);
        cast(&mut s, "Mulch");
        spend_colorless(&mut s);
        settle(&mut s);
        for (name, card) in top.iter().zip(cards) {
            let expected = if ["Forest", "Island"].contains(name) {
                Hand
            } else {
                Graveyard
            };
            assert_eq!(zone_of(&s, now(&s, card)), Some(expected), "{name}");
        }
    }
}

/// Youthful Knight is a 2/1 first striker.
#[test]
fn youthful_knight_attacks_with_first_strike() {
    crate::printed_creature_combat(
        "Youthful Knight",
        2,
        1,
        &[managym::state::card::Keyword::FirstStrike],
    );
}

#[test]
fn shock_deals_two_damage_to_any_target() {
    let mut s = five_color_setup(&["Shock"]);
    cast(&mut s, "Shock");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    spend_colorless(&mut s);
    settle(&mut s);
    s.assert_life(1, 18);
}

/// 2004-10-04 ruling: playing a land triggers Burgeoning; putting one onto the
/// battlefield does not.
#[test]
fn burgeoning_answers_a_land_play_but_not_a_put_land() {
    use crate::support::{
        game::{clear_hand, five_color_setup, force_new_card_in_hand, move_from_library},
        play::{pass_until, play_land_as, select_card, settle},
    };
    use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind, state::zone::ZoneType};

    let mut s = five_color_setup(&["Burgeoning"]);
    clear_hand(&mut s, 0);
    s.force_permanent_on_battlefield(0, "Burgeoning");
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    s.advance_to_active_step(1, StepKind::Main);
    move_from_library(&mut s, 1, "Island", ZoneType::Battlefield);
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(s.game().state.pending_triggers.is_empty());
    assert!(s.game().state.stack_objects.is_empty());

    play_land_as(&mut s, 1, "Island");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    select_card(&mut s, forest);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Forest").len(), 1);
}

/// Horn of Greed: whichever player plays a land draws a card; a land put onto
/// the battlefield by an effect does not count as playing it.
#[test]
fn horn_of_greed_draws_for_the_player_who_plays_a_land() {
    use crate::support::play::play_land;

    let mut s = five_color_setup(&["Horn of Greed", "Forest"]);
    s.force_permanent_on_battlefield(0, "Horn of Greed");
    let hand = s.zone_size(0, ZoneType::Hand);
    play_land(&mut s, "Forest");
    settle(&mut s);
    // The land left the hand and a card was drawn.
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1);

    let hand = s.zone_size(0, ZoneType::Hand);
    enter_and_settle(&mut s, "Forest");
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand);
}
