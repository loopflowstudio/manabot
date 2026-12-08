//! Tests for cards filed in `src/mkc.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand, move_card},
    play::{attack_with_group, cast_card, settle},
};
use managym::flow::turn::StepKind;
use managym::{
    flow::turn::ExtraTurn,
    state::{game_object::PlayerId, player::ManaPayment, zone::ZoneType},
};

/// Trouble in Pairs for seat 0; seat 1's turn is under way.
fn pairs_during_opponent_turn() -> crate::support::game::Scenario {
    let mut s = five_color_setup(&["Trouble in Pairs", "Gray Ogre", "Think Twice"]);
    s.force_permanent_on_battlefield(0, "Trouble in Pairs");
    s.advance_to_active_step(1, StepKind::Upkeep);
    s
}

#[test]
fn an_opponents_extra_turn_is_skipped_when_it_would_begin() {
    let mut s = pairs_during_opponent_turn();
    let turn = s.game().state.turn.turn_number;
    s.game_mut()
        .state
        .turn
        .extra_turns
        .push(ExtraTurn::plain(PlayerId(1)));
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().state.turn.turn_number, turn + 1);
    assert!(s.game().state.turn.extra_turns.is_empty());
}

/// CR 614.10: the extra turn stays queued, so removing the enchantment
/// before it would begin lets the opponent take it.
#[test]
fn removing_trouble_in_pairs_first_lets_the_extra_turn_happen() {
    let mut s = pairs_during_opponent_turn();
    let turn = s.game().state.turn.turn_number;
    s.game_mut()
        .state
        .turn
        .extra_turns
        .push(ExtraTurn::plain(PlayerId(1)));
    let pairs = crate::support::inspect::permanent_named(&s, "Trouble in Pairs");
    let card = crate::support::inspect::card_of(&s, pairs);
    move_card(&mut s, card, ZoneType::Graveyard);
    s.advance_to_active_step(0, StepKind::Upkeep);
    assert_eq!(s.game().state.turn.turn_number, turn + 2);
}

#[test]
fn its_controllers_own_extra_turn_is_not_skipped() {
    let mut s = five_color_setup(&["Trouble in Pairs"]);
    s.force_permanent_on_battlefield(0, "Trouble in Pairs");
    let turn = s.game().state.turn.turn_number;
    s.game_mut()
        .state
        .turn
        .extra_turns
        .push(ExtraTurn::plain(PlayerId(0)));
    s.advance_until(
        |s| s.game().state.turn.turn_number == turn + 1,
        "next turn".into(),
    );
    assert_eq!(s.active_player(), 0);
}

#[test]
fn two_attackers_at_you_draw_a_card_but_one_does_not() {
    for (attackers, drawn) in [(2, 1), (1, 0)] {
        let mut s = five_color_setup(&["Trouble in Pairs", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Trouble in Pairs");
        let ogres: Vec<_> = (0..attackers)
            .map(|_| {
                let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
                clear_summoning_sickness(&mut s, ogre);
                ogre
            })
            .collect();
        s.advance_to_active_step(1, StepKind::DeclareAttackers);
        let hand = s.zone_size(0, ZoneType::Hand);
        attack_with_group(&mut s, &ogres);
        settle(&mut s);
        assert_eq!(s.zone_size(0, ZoneType::Hand), hand + drawn);
    }
}

#[test]
fn an_opponents_second_draw_and_second_spell_each_turn_draw_a_card() {
    let mut s = pairs_during_opponent_turn();
    s.game_mut().mana_payment[1] = ManaPayment::Auto;
    s.advance_to_active_step(1, StepKind::Main);
    let hand = s.zone_size(0, ZoneType::Hand);
    // Think Twice is the first spell; the card it draws is the second draw.
    let first = force_new_card_in_hand(&mut s, 1, "Think Twice");
    s.set_player_mana_pool(1, "2UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, first);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1, "second draw");
    let second = force_new_card_in_hand(&mut s, 1, "Think Twice");
    s.set_player_mana_pool(1, "2UU");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, second);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 2, "second spell");
}
