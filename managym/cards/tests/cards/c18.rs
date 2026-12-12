//! Tests for cards filed in `data/c18.json`, in card order.

use crate::support::{
    game::{
        clear_summoning_sickness, combat_priority_setup, force_new_card_in_hand,
        put_onto_battlefield, set_counters,
    },
    inspect::{tapped, zone_of},
    play::{activate_card, attack_with, castable, choose, settle},
};
use managym::{
    agent::action::Action,
    flow::turn::StepKind,
    state::{game_object::AttackTarget, permanent::CounterKind, zone::ZoneType},
};

const YURIKO: &str = "Yuriko, the Tiger's Shadow";

/// Put Yuriko in hand with {U}{B} up and an unblocked Serra Angel attacking.
fn unblocked_angel() -> (
    crate::support::game::Scenario,
    managym::state::game_object::PermanentId,
) {
    let mut s = combat_priority_setup(&[YURIKO, "Serra Angel", "Gray Ogre", "Ajani Resolute"]);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, angel);
    (s, angel)
}

fn ninjutsu(s: &mut crate::support::game::Scenario) -> managym::state::game_object::ObjectId {
    let yuriko = force_new_card_in_hand(s, 0, YURIKO);
    s.set_player_mana_pool(0, "UB");
    s.game_mut().scenario_refresh_priority().unwrap();
    yuriko
}

/// CR 702.49a: ninjutsu returns an unblocked attacker and puts Yuriko onto the
/// battlefield tapped and attacking the same defender.
#[test]
fn yuriko_ninjutsu_replaces_an_unblocked_attacker() {
    let (mut s, angel) = unblocked_angel();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let defender = s.game().state.combat.as_ref().unwrap().defender(angel);
    let yuriko = ninjutsu(&mut s);
    activate_card(&mut s, yuriko, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let on_field = s.battlefield_permanents_named(0, YURIKO);
    assert_eq!(on_field.len(), 1, "Yuriko entered");
    assert!(tapped(&s, on_field[0]));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert_eq!(combat.defender(on_field[0]), defender);
    assert!(s.game().state.permanents[angel].is_none(), "Angel returned");
}

/// CR 702.49a: a blocked attacker can't be returned, so ninjutsu is unavailable.
#[test]
fn yuriko_ninjutsu_needs_an_unblocked_attacker() {
    let mut s = combat_priority_setup(&[YURIKO, "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    let yuriko = ninjutsu(&mut s);
    assert!(
        !s.action_space().actions.iter().any(|a| matches!(
            a,
            Action::ActivateCardAbility { object, .. } if *object == yuriko
        )),
        "its only attacker is blocked"
    );
    assert!(!castable(&mut s, yuriko));
}

/// CR 702.49a: it can't be activated before blockers are declared.
#[test]
fn yuriko_ninjutsu_is_unavailable_with_no_attackers() {
    let mut s = combat_priority_setup(&[YURIKO, "Gray Ogre"]);
    let yuriko = ninjutsu(&mut s);
    assert!(!s.action_space().actions.iter().any(|a| matches!(
        a,
        Action::ActivateCardAbility { object, .. } if *object == yuriko
    )));
}

/// CR 509.1h: an attacker is unblocked only once blockers are declared, so
/// ninjutsu is not offered during the declare attackers step.
#[test]
fn yuriko_ninjutsu_is_unavailable_before_blockers() {
    let mut s = combat_priority_setup(&[YURIKO, "Gray Ogre"]);
    let mine = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, mine);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mine);
    let yuriko = ninjutsu(&mut s);
    assert!(!s.action_space().actions.iter().any(|a| matches!(
        a,
        Action::ActivateCardAbility { object, .. } if *object == yuriko
    )));
}

/// CR 508.4a: Yuriko enters attacking the returned creature's planeswalker.
#[test]
fn yuriko_ninjutsu_attacks_the_same_planeswalker() {
    let mut s = combat_priority_setup(&[YURIKO, "Serra Angel", "Ajani Resolute"]);
    let walker = put_onto_battlefield(&mut s, 1, "Ajani Resolute");
    let walker_object = s.game().permanent_object(walker).unwrap();
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == angel && *obj == walker_object),
    );
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let yuriko = ninjutsu(&mut s);
    activate_card(&mut s, yuriko, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let ninja = s.battlefield_permanents_named(0, YURIKO)[0];
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().defender(ninja),
        Some(AttackTarget::Permanent(walker_object))
    );
}

/// CR 702.49a: the stacked ninjutsu ability names the defender Yuriko will
/// attack, and the revealed card is visible to the opponent.
#[test]
fn yuriko_ninjutsu_on_the_stack_names_its_defender() {
    use managym::{agent::observation::Observation, state::game_object::PlayerId};
    let (mut s, _angel) = unblocked_angel();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let yuriko = ninjutsu(&mut s);
    activate_card(&mut s, yuriko, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    for viewer in [0, 1] {
        let observation = Observation::for_player(s.game(), PlayerId(viewer));
        assert_eq!(
            observation.stack_objects[0].sneak_defender,
            Some(s.game().state.players[1].id.0 as i32),
            "viewer {viewer}"
        );
    }
    let definition = s.game().state[yuriko].definition_id;
    let seen = Observation::for_player(s.game(), PlayerId(1));
    assert_eq!(seen.opponent.known_hand.get(&definition.0), Some(&1));
}

/// CR 508.4a: if the defender is gone by resolution, Yuriko enters tapped but
/// not attacking.
#[test]
fn yuriko_ninjutsu_does_not_attack_a_planeswalker_that_left() {
    let mut s = combat_priority_setup(&[YURIKO, "Serra Angel", "Ajani Resolute"]);
    let walker = put_onto_battlefield(&mut s, 1, "Ajani Resolute");
    let walker_object = s.game().permanent_object(walker).unwrap();
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    choose(
        &mut s,
        |a| matches!(a, Action::DeclareAttacker { permanent, attack: Some(AttackTarget::Permanent(obj)), .. } if *permanent == angel && *obj == walker_object),
    );
    settle(&mut s);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let yuriko = ninjutsu(&mut s);
    activate_card(&mut s, yuriko, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    set_counters(&mut s, walker, CounterKind::Loyalty, 0);
    settle(&mut s);
    let ninja = s.battlefield_permanents_named(0, YURIKO)[0];
    assert!(tapped(&s, ninja));
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().defender(ninja),
        None
    );
    assert_eq!(zone_of(&s, yuriko), Some(ZoneType::Battlefield));
}

/// Yuriko's trigger: a Ninja dealing combat damage reveals the top card into
/// hand and each opponent loses life equal to its mana value.
#[test]
fn yuriko_trigger_takes_the_top_card_and_drains_its_mana_value() {
    let (mut s, _angel) = unblocked_angel();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let yuriko = ninjutsu(&mut s);
    activate_card(&mut s, yuriko, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let top = crate::support::game::pin_top(&mut s, &["Gray Ogre"])[0];
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(zone_of(&s, top), Some(ZoneType::Hand));
    // 1 combat damage, then 3 life for Gray Ogre's mana value.
    assert_eq!(s.life(1), 20 - 1 - 3);
}

/// CR 702.49a: ninjutsu is still available after blockers, during combat damage.
#[test]
fn yuriko_ninjutsu_is_available_at_combat_damage() {
    let (mut s, _angel) = unblocked_angel();
    s.advance_to_active_step(0, StepKind::CombatDamage);
    let yuriko = ninjutsu(&mut s);
    assert!(s.action_space().actions.iter().any(|a| matches!(
        a,
        Action::ActivateCardAbility { object, .. } if *object == yuriko
    )));
}

/// CR 702.49a: ninjutsu is still available at end of combat.
#[test]
fn yuriko_ninjutsu_is_available_at_end_of_combat() {
    let (mut s, _angel) = unblocked_angel();
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    let yuriko = ninjutsu(&mut s);
    assert!(s.action_space().actions.iter().any(|a| matches!(
        a,
        Action::ActivateCardAbility { object, .. } if *object == yuriko
    )));
}

/// CR 702.49a: ninjutsu can be used again in the same combat, returning the
/// attacking Yuriko to hand for a second copy (Forge/XMage `testMultipleUsage`).
#[test]
fn yuriko_ninjutsu_can_be_used_twice_in_one_combat() {
    let (mut s, angel) = unblocked_angel();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let first = ninjutsu(&mut s);
    activate_card(&mut s, first, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    assert!(s.game().state.permanents[angel].is_none(), "Angel returned");
    let second = ninjutsu(&mut s);
    activate_card(&mut s, second, 0);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let on_field = s.battlefield_permanents_named(0, YURIKO);
    assert_eq!(on_field.len(), 1);
    assert!(tapped(&s, on_field[0]));
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .defender(on_field[0])
        .is_some());
}

/// Yuriko enters attacking but was never declared as an attacker, so
/// "whenever you attack" and "whenever a creature attacks" abilities do not
/// fire for it: Adeline's Human count stays at the one made on declaration.
#[test]
fn yuriko_ninjutsu_does_not_trigger_attack_abilities() {
    let mut s = combat_priority_setup(&[YURIKO, "Serra Angel", "Adeline, Resplendent Cathar"]);
    s.force_permanent_on_battlefield(0, "Adeline, Resplendent Cathar");
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, angel);
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Human Token").len(), 1);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    let yuriko = ninjutsu(&mut s);
    activate_card(&mut s, yuriko, 0);
    let returned = s.game().permanent_object(angel).unwrap();
    crate::support::play::select_card(&mut s, returned);
    choose(&mut s, |a| matches!(a, Action::PayCost { .. }));
    settle(&mut s);
    let ninja = s.battlefield_permanents_named(0, YURIKO)[0];
    assert!(s
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .defender(ninja)
        .is_some());
    assert_eq!(
        s.battlefield_permanents_named(0, "Human Token").len(),
        1,
        "no second attack trigger"
    );
}
