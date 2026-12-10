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

/// Casting counts, not resolving: the opponent's countered first spell still
/// makes the next one their second this turn.
#[test]
fn a_countered_spell_still_counts_toward_the_second_spell_trigger() {
    use crate::support::inspect::{top_spell, zone_of};
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&[
        "Trouble in Pairs",
        "Gray Ogre",
        "Think Twice",
        "Counterspell",
    ]);
    s.force_permanent_on_battlefield(0, "Trouble in Pairs");
    s.game_mut().mana_payment = [ManaPayment::Auto; 2];
    s.advance_to_active_step(1, StepKind::Main);
    let first = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    s.set_player_mana_pool(1, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, first);
    let target = top_spell(&s).object;
    let counter = force_new_card_in_hand(&mut s, 0, "Counterspell");
    s.set_player_mana_pool(0, "UU");
    s.pass_priority();
    cast_card(&mut s, counter);
    assert!(s.choose_target(Target::StackSpell(target)));
    settle(&mut s);
    assert_eq!(zone_of(&s, first), Some(ZoneType::Graveyard), "countered");
    let hand = s.zone_size(0, ZoneType::Hand);
    let second = force_new_card_in_hand(&mut s, 1, "Gray Ogre");
    s.set_player_mana_pool(1, "2R");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, second);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), hand + 1, "second cast");
}

/// Each combat is its own attack: two creatures attacking in an additional
/// combat draw again.
#[test]
fn a_second_attack_with_two_creatures_in_one_turn_triggers_again() {
    use crate::support::play::pay_rest;
    use managym::agent::action::{Action, ActionSpaceKind};
    let mut s = five_color_setup(&["Trouble in Pairs", "Gray Ogre", "Waves of Aggression"]);
    s.force_permanent_on_battlefield(0, "Trouble in Pairs");
    for _ in 0..4 {
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        clear_summoning_sickness(&mut s, ogre);
    }
    s.advance_to_active_step(1, StepKind::Main);
    s.game_mut().mana_payment[1] = ManaPayment::Auto;
    let waves = force_new_card_in_hand(&mut s, 1, "Waves of Aggression");
    s.set_player_mana_pool(1, "2WWWW");
    s.game_mut().scenario_refresh_priority().unwrap();
    cast_card(&mut s, waves);
    pay_rest(&mut s);
    settle(&mut s);
    let hand = s.zone_size(0, ZoneType::Hand);
    let mut combats = 0;
    for _ in 0..80 {
        if s.action_space().kind == ActionSpaceKind::DeclareAttacker {
            let mut declared = 0;
            while s.action_space().kind == ActionSpaceKind::DeclareAttacker {
                let attack = s.action_space().actions.iter().position(|a| {
                    matches!(
                        a,
                        Action::DeclareAttacker {
                            attack: Some(_),
                            ..
                        }
                    )
                });
                match attack {
                    Some(index) if declared < 2 => {
                        s.step_action(index);
                        declared += 1;
                    }
                    _ => s.decline_attack(),
                }
            }
            assert_eq!(declared, 2);
            combats += 1;
            settle(&mut s);
            continue;
        }
        if combats == 2 {
            break;
        }
        s.pass_priority();
    }
    assert_eq!(combats, 2, "two combats");
    assert_eq!(
        s.zone_size(0, ZoneType::Hand),
        hand + 2,
        "one draw per attack"
    );
}
