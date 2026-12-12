//! Tests for cards filed in `src/rex.rs`, in card order.

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, force_new_card_in_hand},
    inspect::counters_of,
    play::{attack_with, cast_card, select_card, settle},
};
use managym::{flow::turn::StepKind, state::permanent::CounterKind};

fn cohort(names: &[&str]) -> crate::support::game::Scenario {
    let mut s = five_color_setup(names);
    s.game_mut().mana_payment = [managym::state::player::ManaPayment::Auto; 2];
    s
}

fn cast(s: &mut crate::support::game::Scenario, name: &str) {
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let card = force_new_card_in_hand(s, 0, name);
    cast_card(s, card);
    settle(s);
}

fn named(s: &crate::support::game::Scenario, player: usize, name: &str) -> usize {
    s.battlefield_permanents_named(player, name).len()
}

/// Destroy all tapped creatures (either side); untapped ones survive.
#[test]
fn dont_move_destroys_every_tapped_creature_and_spares_untapped_ones() {
    let mut s = cohort(&["Don't Move", "Gray Ogre", "Hill Giant"]);
    let tapped_ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let tapped_giant = s.force_permanent_on_battlefield(1, "Hill Giant");
    s.game_mut().state.permanents[tapped_ogre]
        .as_mut()
        .unwrap()
        .tapped = true;
    s.game_mut().state.permanents[tapped_giant]
        .as_mut()
        .unwrap()
        .tapped = true;
    cast(&mut s, "Don't Move");
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    assert_eq!(named(&s, 1, "Hill Giant"), 0);
    assert_eq!(named(&s, 1, "Gray Ogre"), 1);
}

/// Until your next turn, a creature that becomes tapped (here by attacking)
/// is destroyed.
#[test]
fn dont_move_destroys_a_creature_that_becomes_tapped_afterwards() {
    let mut s = cohort(&["Don't Move", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    cast(&mut s, "Don't Move");
    assert_eq!(named(&s, 0, "Gray Ogre"), 1);
    clear_summoning_sickness(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    settle(&mut s);
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
}

/// CR 702.82a: each creature given up adds three counters, and the attack
/// trigger sends the excess damage past the creature to its controller.
#[test]
fn ravenous_tyrannosaurus_devours_creatures_and_overflows_attack_damage() {
    let mut s = cohort(&["Ravenous Tyrannosaurus", "Gray Ogre", "Wall of Stone"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.set_player_mana_pool(0, "20WWWWUUUUBBBBRRRRGGGG");
    let card = force_new_card_in_hand(&mut s, 0, "Ravenous Tyrannosaurus");
    cast_card(&mut s, card);
    let ogre_card = crate::support::inspect::card_of(&s, ogre);
    for _ in 0..8 {
        if s.game()
            .decision_context(managym::state::game_object::PlayerId(0))
            .is_some_and(|c| c.stage == "as_enters_sacrifice")
        {
            select_card(&mut s, ogre_card);
            break;
        }
        s.step_action(0);
    }
    settle(&mut s);
    assert_eq!(named(&s, 0, "Gray Ogre"), 0);
    let rex = s.battlefield_permanents_named(0, "Ravenous Tyrannosaurus")[0];
    assert_eq!(counters_of(&s, rex, CounterKind::PlusOnePlusOne), 3);
    clear_summoning_sickness(&mut s, rex);
    let before = s.game().state.players[1].life;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rex);
    for _ in 0..6 {
        s.step_action(0);
    }
    settle(&mut s);
    // 9 damage to a 0/8 wall: 8 lethal, 1 excess to its controller.
    assert!(s.game().state.permanents[wall].is_none());
    assert_eq!(s.game().state.players[1].life, before - 1);
}

/// Devour only sacrifices creatures already on the battlefield: a creature
/// entering at the same time (here, with Genesis Wave) is not one of them.
#[test]
fn ravenous_tyrannosaurus_cannot_devour_a_creature_entering_with_it() {
    use crate::support::{cards::resolve_genesis_wave_into, game::five_color_unfunded_setup};
    let mut s = five_color_unfunded_setup(&["Genesis Wave", "Ravenous Tyrannosaurus", "Gray Ogre"]);
    s.set_player_mana_pool(0, "6GGG");
    resolve_genesis_wave_into(&mut s, &["Ravenous Tyrannosaurus", "Gray Ogre"], 6);
    assert_eq!(named(&s, 0, "Gray Ogre"), 1);
    let rex = s.battlefield_permanents_named(0, "Ravenous Tyrannosaurus")[0];
    assert_eq!(counters_of(&s, rex, CounterKind::PlusOnePlusOne), 0);
}

/// Lethal damage is toughness minus damage already marked; the target takes
/// all of the damage and its controller takes the excess, together.
#[test]
fn ravenous_tyrannosaurus_excess_damage_accounts_for_damage_already_marked() {
    let mut s = cohort(&["Ravenous Tyrannosaurus", "Wall of Stone"]);
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.game_mut().state.permanents[wall].as_mut().unwrap().damage = 3;
    let rex = s.force_permanent_on_battlefield(0, "Ravenous Tyrannosaurus");
    clear_summoning_sickness(&mut s, rex);
    let before = s.game().state.players[1].life;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rex);
    for _ in 0..6 {
        s.step_action(0);
    }
    settle(&mut s);
    // 6 damage to a 0/8 wall with 3 marked: 5 lethal, 1 excess.
    assert!(s.game().state.permanents[wall].is_none());
    assert_eq!(s.game().state.players[1].life, before - 1);
}

/// CR 120.10: lethal damage ignores indestructible, so an indestructible
/// creature survives while its controller still takes the excess.
#[test]
fn ravenous_tyrannosaurus_excess_damage_ignores_indestructible() {
    let mut s = cohort(&["Ravenous Tyrannosaurus", "Hazoret, Godseeker"]);
    let hazoret = s.force_permanent_on_battlefield(1, "Hazoret, Godseeker");
    let rex = s.force_permanent_on_battlefield(0, "Ravenous Tyrannosaurus");
    clear_summoning_sickness(&mut s, rex);
    let before = s.game().state.players[1].life;
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, rex);
    for _ in 0..6 {
        s.step_action(0);
    }
    settle(&mut s);
    // 6 damage to a 5/3: 3 lethal, 3 excess; Hazoret is indestructible.
    assert!(s.game().state.permanents[hazoret].is_some());
    assert_eq!(s.game().state.players[1].life, before - 3);
}

/// A creature that enters tapped never "becomes tapped", so a Don't Move
/// already in effect leaves it alone.
#[test]
fn dont_move_ignores_a_creature_that_enters_tapped() {
    let mut s = cohort(&["Don't Move", "Diregraf Ghoul"]);
    cast(&mut s, "Don't Move");
    cast(&mut s, "Diregraf Ghoul");
    assert_eq!(named(&s, 0, "Diregraf Ghoul"), 1);
}

fn rex_attacks_wall(
    s: &mut crate::support::game::Scenario,
    rex: managym::state::game_object::PermanentId,
) {
    clear_summoning_sickness(s, rex);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(s, rex);
    for _ in 0..6 {
        s.step_action(0);
    }
    settle(s);
}

/// CR 120.4a, 702.2c: with deathtouch the lethal share is 1, so the rest of
/// the damage is excess and the wall still dies.
#[test]
fn ravenous_tyrannosaurus_with_deathtouch_sends_all_but_one_damage_to_the_controller() {
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };
    let mut s = cohort(&["Ravenous Tyrannosaurus", "Wall of Stone"]);
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    let rex = s.force_permanent_on_battlefield(0, "Ravenous Tyrannosaurus");
    crate::support::game::until_end_of_turn(
        &mut s,
        rex,
        Modification::AddKeywords(Keywords::of(&[Keyword::Deathtouch])),
    );
    let before = s.game().state.players[1].life;
    rex_attacks_wall(&mut s, rex);
    assert!(s.game().state.permanents[wall].is_none());
    // 6 damage: 1 lethal to the wall, 5 excess to its controller.
    assert_eq!(s.game().state.players[1].life, before - 5);
}

/// CR 120.4a, 614.1: the lethal/excess split is fixed before Fiery
/// Emancipation triples each share (3 marked damage on a 0/8 wall: 5 + 1
/// becomes 15 + 3, not 18 - 5).
#[test]
fn ravenous_tyrannosaurus_excess_is_split_before_fiery_emancipation_triples() {
    let mut s = cohort(&[
        "Ravenous Tyrannosaurus",
        "Wall of Stone",
        "Fiery Emancipation",
    ]);
    s.force_permanent_on_battlefield(0, "Fiery Emancipation");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Stone");
    s.game_mut().state.permanents[wall].as_mut().unwrap().damage = 3;
    let rex = s.force_permanent_on_battlefield(0, "Ravenous Tyrannosaurus");
    let before = s.game().state.players[1].life;
    rex_attacks_wall(&mut s, rex);
    assert!(s.game().state.permanents[wall].is_none());
    assert_eq!(s.game().state.players[1].life, before - 3);
}
