#[test]
fn cr_614_12_orb_of_dreams_does_not_tap_its_own_entry() {
    use crate::support::{
        game::five_color_setup,
        inspect::{permanent_of, tapped},
        play::{cast, settle, spend_colorless},
    };

    let mut s = five_color_setup(&["Orb of Dreams", "Gray Ogre"]);
    let orb = cast(&mut s, "Orb of Dreams");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(!tapped(&s, permanent_of(&s, orb).unwrap()));
    let ogre = cast(&mut s, "Gray Ogre");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(tapped(&s, permanent_of(&s, ogre).unwrap()));
}

#[test]
fn umezawas_jitte_charges_on_combat_damage_and_spends_one_per_mode() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup},
        inspect::{counters_of, permanent_of},
        play::{activate, attack_with, settle},
    };
    use managym::flow::turn::StepKind;
    use managym::state::{game_object::Target, permanent::CounterKind};

    let mut s = five_color_setup(&["Umezawa's Jitte", "Gray Ogre", "Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    clear_summoning_sickness(&mut s, ogre);
    let jitte = s.force_permanent_on_battlefield(0, "Umezawa's Jitte");
    let bears = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.set_player_mana_pool(0, "2");
    activate(&mut s, jitte, 3);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, ogre);
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    settle(&mut s);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 2);

    let life = s.life(0);
    activate(&mut s, jitte, 2);
    settle(&mut s);
    assert_eq!(s.life(0), life + 2);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 1);

    activate(&mut s, jitte, 1);
    assert!(s.choose_target(Target::Permanent(bears)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(bears).pt(), (1, 1));
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 0);
    assert!(permanent_of(&s, crate::support::inspect::card_of(&s, jitte)).is_some());
}

use crate::support::{
    game::{clear_summoning_sickness, five_color_setup, set_counters, Scenario},
    inspect::{card_of, counters_of, zone_of},
    play::{activate, attack_with, choose_mode, settle},
};
use managym::{
    flow::turn::StepKind,
    state::{
        game_object::{AttachmentTarget, PermanentId},
        permanent::CounterKind,
        zone::ZoneType,
    },
};

#[test]
fn jitte_trample_combat_damage_triggers_once() {
    let mut s = five_color_setup(&["Umezawa's Jitte", "War Mammoth", "Gray Ogre"]);
    let jitte = s.force_permanent_on_battlefield(0, "Umezawa's Jitte");
    let mammoth = s.force_permanent_on_battlefield(0, "War Mammoth");
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let blocker_card = card_of(&s, blocker);
    jitte_attach(&mut s, jitte, mammoth);
    clear_summoning_sickness(&mut s, mammoth);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, mammoth);
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s.declare_block();
    s.advance_to_active_step(0, StepKind::CombatDamage);
    choose_mode(&mut s, 2); // Assign lethal to the blocker and 1 to the player.
    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(zone_of(&s, blocker_card), Some(ZoneType::Graveyard));
    assert_eq!(s.life(1), 19);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 2);
}

#[test]
fn jitte_double_strike_triggers_twice() {
    let mut s = five_color_setup(&["Umezawa's Jitte", "Raging Redcap"]);
    let jitte = s.force_permanent_on_battlefield(0, "Umezawa's Jitte");
    let redcap = s.force_permanent_on_battlefield(0, "Raging Redcap");
    jitte_attach(&mut s, jitte, redcap);
    clear_summoning_sickness(&mut s, redcap);

    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    attack_with(&mut s, redcap);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(s.current_step(), StepKind::CombatDamage);
    assert_eq!(s.life(1), 19);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 2);

    s.advance_to_active_step(0, StepKind::EndOfCombat);
    assert_eq!(s.life(1), 18);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 4);
}

fn jitte_attach(s: &mut Scenario, jitte: PermanentId, to: PermanentId) {
    let donor = card_of(s, to);
    s.game_mut().state.permanents[jitte]
        .as_mut()
        .unwrap()
        .attached_to = Some(AttachmentTarget::Permanent(donor));
}

fn jitte_setup() -> (Scenario, PermanentId, [PermanentId; 2]) {
    let mut s = five_color_setup(&["Umezawa's Jitte", "Gray Ogre", "Gray Ogre"]);
    let first = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let second = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let jitte = s.force_permanent_on_battlefield(0, "Umezawa's Jitte");
    set_counters(&mut s, jitte, CounterKind::Charge, 1);
    (s, jitte, [first, second])
}

/// Ruling: the +2/+2 mode does not target, so it resolves for whatever
/// creature the Jitte is attached to at resolution, or for the creature it
/// last equipped if it left the battlefield (CR 608.2h, 113.7a).
#[test]
fn jitte_plus_two_resolves_unequipped_without_effect() {
    let (mut s, jitte, [first, second]) = jitte_setup();
    activate(&mut s, jitte, 0);
    settle(&mut s);
    assert_eq!(counters_of(&s, jitte, CounterKind::Charge), 0);
    assert_eq!(s.game().characteristics(first).pt(), (2, 2));
    assert_eq!(s.game().characteristics(second).pt(), (2, 2));
}

#[test]
fn jitte_plus_two_follows_the_jitte_to_a_new_creature() {
    let (mut s, jitte, [first, second]) = jitte_setup();
    jitte_attach(&mut s, jitte, first);
    activate(&mut s, jitte, 0);
    jitte_attach(&mut s, jitte, second);
    settle(&mut s);
    assert_eq!(s.game().characteristics(first).pt(), (2, 2));
    assert_eq!(s.game().characteristics(second).pt(), (4, 4));
}

#[test]
fn jitte_plus_two_uses_last_known_equipped_creature_when_the_jitte_left() {
    let (mut s, jitte, [first, second]) = jitte_setup();
    jitte_attach(&mut s, jitte, first);
    activate(&mut s, jitte, 0);
    let card = card_of(&s, jitte);
    crate::support::game::move_card(&mut s, card, ZoneType::Graveyard);
    settle(&mut s);
    assert_eq!(s.game().characteristics(first).pt(), (4, 4));
    assert_eq!(s.game().characteristics(second).pt(), (2, 2));
}
