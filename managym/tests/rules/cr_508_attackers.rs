use managym::{
    agent::action::ActionSpaceKind,
    flow::{
        combat::AttackTarget,
        turn::{AdditionalCombat, StepKind},
    },
    state::game_object::PlayerId,
};

use crate::support::{
    game::*,
    play::{cast, resolve_top},
};

/// CR 508.1 — Eligible creatures can be declared as attackers.
#[test]
fn cr_508_1_creature_can_be_declared_as_attacker() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 40)]),
        81,
    );
    s.setup_attacker_ready();

    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    s.declare_attack();

    let elf = s
        .battlefield_permanents_named(0, "Llanowar Elves")
        .into_iter()
        .next()
        .expect("attacking elf should remain on battlefield");
    let perm = s.game().state.permanents[elf]
        .as_ref()
        .expect("permanent should exist");
    assert!(perm.attacking);
    assert!(perm.tapped);
}

/// Negative: summoning-sick creatures are not legal attackers.
#[test]
fn cr_508_negative_summoning_sick_creature_not_offered_as_attacker() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 40)]),
        82,
    );
    s.play_land_and_cast_creature(0, "Forest", "Llanowar Elves");

    s.advance_to_active_step(0, StepKind::DeclareAttackers);

    assert_ne!(s.action_space().kind, ActionSpaceKind::DeclareAttacker);
    assert!(s
        .game()
        .state
        .permanents
        .iter()
        .flatten()
        .all(|permanent| !permanent.attacking));
}

/// CR 508.1 — Choosing "not attacking" leaves a creature out of combat.
#[test]
fn cr_508_1_decline_attack_keeps_creature_not_attacking() {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 40)]),
        81,
    );
    s.setup_attacker_ready();
    s.decline_attack();

    let elf = s
        .battlefield_permanents_named(0, "Llanowar Elves")
        .into_iter()
        .next()
        .expect("elf should remain on battlefield");
    let perm = s.game().state.permanents[elf]
        .as_ref()
        .expect("permanent should exist");
    assert!(!perm.attacking);
}

#[test]
fn cr_508_2a_recoloring_an_attacker_does_not_retroactively_trigger() {
    use crate::support::{
        game::{clear_summoning_sickness, five_color_setup, inject_ability, until_end_of_turn},
        inspect::card_of,
        play::{attack_with, resolve_top},
    };
    use managym::state::{
        ability::{Ability, Actor, Effect, ObjectSelector, Per, TriggerCondition, TriggerSubject},
        effect::Modification,
        mana::Color,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Wall of Tears", "Bear Cub"]);
    let source = s.force_permanent_on_battlefield(1, "Wall of Tears");
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    let source_card = card_of(&s, source);
    let bear_card = card_of(&s, bear);
    inject_ability(
        &mut s,
        source_card,
        Ability::Triggered {
            condition: TriggerCondition::attacks(
                TriggerSubject::matching(
                    Actor::AnyPlayer,
                    CardPredicate {
                        colors_any: vec![Color::Green],
                        ..CardPredicate::creature()
                    },
                    false,
                ),
                Per::Object,
            ),
            intervening_if: None,
            effects: vec![Effect::at_end_of_combat(
                ObjectSelector::Triggering,
                vec![Effect::destroy(ObjectSelector::Remembered)],
            )],
        },
    );
    clear_summoning_sickness(&mut s, bear);
    for color in [Color::Blue, Color::Green] {
        let mut branch = s.clone();
        until_end_of_turn(&mut branch, bear, Modification::SetColors([color].into()));
        branch.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut branch, bear);
        assert_eq!(
            branch.game().state.stack_objects.len(),
            usize::from(color == Color::Green)
        );
        until_end_of_turn(
            &mut branch,
            bear,
            Modification::SetColors([Color::Green].into()),
        );
        if color == Color::Green {
            resolve_top(&mut branch);
        }
        branch.advance_to_step(StepKind::DeclareBlockers);
        branch.decline_block();
        branch.advance_to_step(StepKind::EndOfCombat);
        assert_eq!(
            branch.game().state.stack_objects.len(),
            usize::from(color == Color::Green)
        );
        if color == Color::Green {
            resolve_top(&mut branch);
        }
        assert_eq!(
            crate::support::inspect::zone_of(&branch, bear_card),
            Some(if color == Color::Green {
                managym::state::zone::ZoneType::Graveyard
            } else {
                managym::state::zone::ZoneType::Battlefield
            })
        );
    }
}

#[test]
fn cr_508_8_empty_combat_goes_directly_to_end_of_combat() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Island", 40)]), 1);
    s.advance_to_step(StepKind::BeginningOfCombat);

    for next in [
        StepKind::DeclareAttackers,
        StepKind::EndOfCombat,
        StepKind::PostcombatMain,
    ] {
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.current_step(), next);
    }
}

#[test]
fn cr_508_8_phased_out_attacker_counts_only_in_its_combat() {
    let mut s = five_color_unfunded_setup(&["Bear Cub", "Teferi's Protection"]);
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    clear_summoning_sickness(&mut s, bear);
    s.game_mut()
        .state
        .turn
        .additional_combats
        .push(AdditionalCombat { attackers: None });
    s.advance_to_step(StepKind::DeclareAttackers);
    s.declare_attack();
    s.set_player_mana_pool(0, "2W");
    cast(&mut s, "Teferi's Protection");
    resolve_top(&mut s);

    assert_eq!(s.current_step(), StepKind::DeclareAttackers);
    let state = &s.game().state;
    assert!(s.game().is_phased_out(bear));
    assert!(state.combat.as_ref().unwrap().attack_targets.is_empty());
    let mut without_removal = s.clone();
    without_removal
        .game_mut()
        .state
        .combat
        .as_mut()
        .unwrap()
        .attacker_removed = false;
    assert_ne!(
        state.deterministic_hash(),
        without_removal.game().state.deterministic_hash()
    );

    for next in [
        StepKind::DeclareBlockers,
        StepKind::CombatDamage,
        StepKind::EndOfCombat,
        StepKind::BeginningOfCombat,
        StepKind::DeclareAttackers,
        StepKind::EndOfCombat,
    ] {
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.current_step(), next);
    }
}

#[test]
fn cr_508_8_creature_entering_attacking_keeps_blockers_and_damage() {
    let mut s = Scenario::new(deck(&[("Mountain", 40)]), deck(&[("Island", 40)]), 1);
    s.advance_to_step(StepKind::DeclareAttackers);
    s.game_mut()
        .create_token_attacking(
            "token.goblin_1_1_r",
            PlayerId(0),
            AttackTarget::Player(PlayerId(1)),
        )
        .unwrap();

    for next in [StepKind::DeclareBlockers, StepKind::CombatDamage] {
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.current_step(), next);
    }
    s.assert_life(1, 19);
}
