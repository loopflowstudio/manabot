use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

use crate::support::game::*;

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
        ability::{
            Ability, Actor, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, ObjectSelector,
            Per, TriggerCondition, TriggerSubject, TurnStep,
        },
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
            effects: vec![Effect::CreateDelayedTrigger {
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::EndOfCombat,
                    Actor::AnyPlayer,
                ))),
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                remember: Some(ObjectSelector::Triggering),
                effects: vec![Effect::destroy(ObjectSelector::Remembered)],
            }],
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
