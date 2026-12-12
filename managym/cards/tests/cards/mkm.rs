//! Tests for cards filed in `src/mkm.rs`, in card order.

use crate::support::game::{five_color_setup, move_card, set_counters};
use crate::support::inspect::{permanent_of, zone_of};
use crate::support::{
    game::{put_onto_battlefield, ur_lessons_setup},
    inspect::{card_of, counters},
    play::{activate, cast_owned, choose, pass_until, resolve_top, settle},
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        game_object::{PlayerId, Target},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

#[test]
fn proft_etb_draw_and_combat_counts_at_resolution() {
    let mut s = ur_lessons_setup();
    put_onto_battlefield(&mut s, 0, "Island");
    put_onto_battlefield(&mut s, 0, "Island");
    let gran = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    s.game_mut().draw_cards(PlayerId(0), 1);
    let object = cast_owned(&mut s, "Proft's Eidetic Memory");
    let before = s.zone_size(0, ZoneType::Hand);
    resolve_top(&mut s); // permanent enters, ETB on stack
    assert_eq!(zone_of(&s, object), Some(ZoneType::Battlefield));
    resolve_top(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(gran)));
    // Further draws in response count when the ability resolves (CR 608.2h).
    s.game_mut().draw_cards(PlayerId(0), 2);
    resolve_top(&mut s);
    assert_eq!(counters(&s, gran), 3);
    s.game_mut().draw_cards(PlayerId(0), 1);
    assert_eq!(
        counters(&s, gran),
        3,
        "the count does not track later draws"
    );
}

#[test]
fn proft_combat_requires_two_draws_and_own_turn() {
    for draws in [0, 1] {
        let mut s = ur_lessons_setup();
        put_onto_battlefield(&mut s, 0, "Proft's Eidetic Memory");
        put_onto_battlefield(&mut s, 0, "Gran-Gran");
        s.pass_priority();
        resolve_top(&mut s); // ETB
        s.game_mut().state.turn.history[0].cards_drawn = draws;
        s.advance_to_active_step(0, StepKind::BeginningOfCombat);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
        assert!(s.game().state.stack_objects.is_empty());
    }
    let mut s = ur_lessons_setup();
    put_onto_battlefield(&mut s, 1, "Proft's Eidetic Memory");
    put_onto_battlefield(&mut s, 1, "Gran-Gran");
    s.pass_priority();
    resolve_top(&mut s);
    s.game_mut().state.turn.history[1].cards_drawn = 3;
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn proft_hand_limit_only_while_controlled_and_legend_rule_for_both_card_types() {
    for name in ["Gran-Gran", "Proft's Eidetic Memory"] {
        let mut s = ur_lessons_setup();
        let first = put_onto_battlefield(&mut s, 0, name);
        let second = put_onto_battlefield(&mut s, 0, name);
        let first_card = card_of(&s, first);
        let second_card = card_of(&s, second);
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::LegendRule);
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a, Action::SelectCard { object, .. } if *object == second_card))
            .unwrap();
        s.step_action(index);
        assert_eq!(zone_of(&s, first_card), Some(ZoneType::Graveyard));
        assert_eq!(zone_of(&s, second_card), Some(ZoneType::Battlefield));
    }
    let mut s = ur_lessons_setup();
    let proft = put_onto_battlefield(&mut s, 0, "Proft's Eidetic Memory");
    s.pass_priority();
    resolve_top(&mut s);
    s.game_mut().draw_cards(PlayerId(0), 5);
    let before = s.zone_size(0, ZoneType::Hand);
    assert!(before > 7);
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before);
    let object = card_of(&s, proft);
    move_card(&mut s, object, ZoneType::Hand);
    s.advance_to_active_step(0, StepKind::End);
    resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    while s.action_space().kind == ActionSpaceKind::Discard {
        s.step_action(0);
    }
    assert_eq!(s.zone_size(0, ZoneType::Hand), 7);
}

#[test]
fn proft_has_no_effect_if_its_only_target_leaves() {
    let mut s = ur_lessons_setup();
    put_onto_battlefield(&mut s, 0, "Proft's Eidetic Memory");
    let gran = put_onto_battlefield(&mut s, 0, "Gran-Gran");
    s.pass_priority();
    resolve_top(&mut s);
    s.game_mut().state.turn.history[0].cards_drawn = 3;
    s.advance_to_active_step(0, StepKind::BeginningOfCombat);
    assert!(s.choose_target(Target::Permanent(gran)));
    let object = card_of(&s, gran);
    let object = move_card(&mut s, object, ZoneType::Hand);
    let object = move_card(&mut s, object, ZoneType::Battlefield);
    let new = permanent_of(&s, object).unwrap();
    resolve_top(&mut s);
    assert_eq!(counters(&s, new), 0);
}

#[test]
fn foundations_spell_make_your_move() {
    use managym::state::zone::ZoneType;
    crate::check_targeted_removal(
        "Make Your Move",
        "Craw Wurm",
        "Gray Ogre",
        ZoneType::Graveyard,
    );
}

/// Warleader's Call pumps your creatures and pings each opponent once per
/// creature of yours that enters; an opponent's creature entering does not.
#[test]
fn warleaders_call_pumps_and_pings_once_per_entering_creature() {
    use crate::support::{
        game::five_color_setup,
        play::{enter_and_settle, settle},
    };
    let mut s = five_color_setup(&["Warleader's Call", "Gray Ogre", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Warleader's Call");
    let ogre = enter_and_settle(&mut s, "Gray Ogre");
    settle(&mut s);
    s.assert_life(1, 19);
    let ogre = permanent_of(&s, ogre).unwrap();
    assert_eq!(s.game().characteristics(ogre).pt(), (3, 3));
    s.advance_to_active_step(1, StepKind::Main);
    let theirs = s.force_permanent_on_battlefield(1, "Hill Giant");
    assert_eq!(s.game().characteristics(theirs).pt(), (3, 3));
    s.assert_life(0, 20);
    s.assert_life(1, 19);
}

/// Warleader's Call pings once for each creature of yours that enters, even
/// simultaneously (Dragon Fodder's two Goblins), and an opposing creature
/// entering through the real zone-change path does not.
#[test]
fn warleaders_call_counts_simultaneous_entries_and_ignores_opposing_ones() {
    use crate::support::{
        game::{five_color_setup, force_new_card_in_hand},
        play::{cast_card, move_and_settle, settle, spend_colorless},
    };
    let mut s = five_color_setup(&["Warleader's Call", "Dragon Fodder", "Hill Giant"]);
    s.force_permanent_on_battlefield(0, "Warleader's Call");
    let fodder = force_new_card_in_hand(&mut s, 0, "Dragon Fodder");
    s.set_player_mana_pool(0, "1R");
    cast_card(&mut s, fodder);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Goblin Token").len(), 2);
    s.assert_life(1, 18);
    s.assert_life(0, 20);

    let giant = force_new_card_in_hand(&mut s, 1, "Hill Giant");
    move_and_settle(&mut s, giant, ZoneType::Battlefield);
    s.assert_life(0, 20);
    s.assert_life(1, 18);
}

/// Escape Tunnel's first ability fetches a basic land onto the battlefield
/// tapped, at the cost of the Tunnel itself.
#[test]
fn escape_tunnel_fetches_a_tapped_basic_land() {
    let mut s = five_color_setup(&["Escape Tunnel"]);
    let tunnel = s.force_permanent_on_battlefield(0, "Escape Tunnel");
    let before = s.battlefield_permanents_named(0, "Forest").len();
    activate(&mut s, tunnel, 0);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    choose(&mut s, |a| matches!(a, Action::SelectCard { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[tunnel].is_none(), "sacrificed");
    let lands = s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .filter(|p| p.controller == PlayerId(0) && p.tapped)
        .count();
    assert!(lands >= 1, "the fetched land entered tapped");
    assert!(s.battlefield_permanents_named(0, "Forest").len() >= before);
}

/// Escape Tunnel's second ability needs power 2 or less on resolution: a
/// target pumped past 2 in response is not made unblockable.
#[test]
fn escape_tunnel_unblockable_checks_power_on_resolution() {
    for pump in [false, true] {
        let mut s = five_color_setup(&["Escape Tunnel", "Gray Ogre"]);
        let tunnel = s.force_permanent_on_battlefield(0, "Escape Tunnel");
        let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
        activate(&mut s, tunnel, 1);
        assert!(s.choose_target(Target::Permanent(ogre)));
        if pump {
            set_counters(&mut s, ogre, CounterKind::PlusOnePlusOne, 1);
        }
        settle(&mut s);
        let blockable = !s.game().cant_be_blocked(ogre);
        assert_eq!(blockable, pump, "pumped {pump}");
    }
}

#[test]
fn undercity_sewers_enters_tapped_surveils_and_taps_for_blue_or_black() {
    use crate::support::{inspect::tapped, play::play_and_settle};
    let mut s = five_color_setup(&["Undercity Sewers"]);
    play_and_settle(&mut s, "Undercity Sewers");
    let sewers = crate::support::inspect::permanent_named(&s, "Undercity Sewers");
    assert!(tapped(&s, sewers), "This land enters tapped");
    crate::assert_surveil_one(&mut s);
    crate::support::play::tapped_dual_land_pays_either_color("Undercity Sewers", "UB", |s, _| {
        crate::support::play::settle(s)
    });
}

#[test]
fn deduce_draws_then_investigates() {
    let mut s = five_color_setup(&["Deduce"]);
    let before = s.zone_size(0, ZoneType::Hand);
    cast_owned(&mut s, "Deduce");
    crate::support::play::spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.zone_size(0, ZoneType::Hand), before + 1);
    assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1);
}

#[test]
fn pick_your_poison_flying_mode_only_takes_a_flyer() {
    use crate::support::play::{choose_mode, spend_colorless};
    let mut s = five_color_setup(&["Pick Your Poison", "Gray Ogre", "Wind Drake"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Wind Drake");
    cast_owned(&mut s, "Pick Your Poison");
    choose_mode(&mut s, 2);
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Wind Drake").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}
