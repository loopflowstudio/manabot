use managym::{agent::action::ActionSpaceKind, flow::turn::StepKind};

use crate::support::game::*;

fn setup_combat_with_available_blocker() -> Scenario {
    let mut s = Scenario::new(
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        deck(&[("Forest", 24), ("Llanowar Elves", 36)]),
        91,
    );
    s.play_land_and_cast_creature(0, "Forest", "Llanowar Elves");
    s.advance_to_active_step(1, StepKind::Main);
    s.play_land_and_cast_creature(1, "Forest", "Llanowar Elves");
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    s.declare_attack();
    s.advance_to_active_step(0, StepKind::DeclareBlockers);
    s
}

/// CR 509.1 — Defending player may declare blockers for attacking creatures.
#[test]
fn cr_509_1_declared_blocker_is_recorded_on_attacker() {
    let mut s = setup_combat_with_available_blocker();

    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareBlocker);
    s.declare_block();

    let combat = s
        .game()
        .state
        .combat
        .as_ref()
        .expect("combat state should exist");
    let attacker = combat
        .attackers()
        .next()
        .expect("one attacker should exist");
    let blockers = combat
        .attacker_to_blockers
        .get(&attacker)
        .expect("attacker should have blocker list");
    assert_eq!(blockers.len(), 1);
}

/// Negative: choosing "no block" keeps attacker unblocked.
#[test]
fn cr_509_negative_decline_block_leaves_attacker_unblocked() {
    let mut s = setup_combat_with_available_blocker();
    s.decline_block();

    let combat = s
        .game()
        .state
        .combat
        .as_ref()
        .expect("combat state should exist");
    let attacker = combat
        .attackers()
        .next()
        .expect("one attacker should exist");
    let blockers = combat
        .attacker_to_blockers
        .get(&attacker)
        .expect("attacker should have blocker list");
    assert!(blockers.is_empty());
}

#[test]
fn cr_509_1c_required_blocker_and_second_creature_must_block_menace() {
    use crate::support::{inspect::card_of, play::attack_with};
    use managym::{
        agent::action::Action,
        state::card::{Restriction, StaticAbility, StaticRestriction, StaticScope},
    };
    let mut s = five_color_setup(&["Runeclaw Bear", "Gray Ogre", "Canyon Crawler"]);
    let attacker = s.force_permanent_on_battlefield(0, "Canyon Crawler");
    until_end_of_turn(
        &mut s,
        attacker,
        managym::state::effect::Modification::AddKeywords(managym::state::card::Keywords::of(&[
            managym::state::card::Keyword::Menace,
        ])),
    );
    let forced = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Runeclaw Bear");
    let card = card_of(&s, forced);
    s.game_mut().state[card]
        .statics
        .push(StaticAbility::Restriction(StaticRestriction {
            scope: StaticScope::This,
            kind: Restriction::BlocksEachCombat,
            unless: None,
        }));
    clear_summoning_sickness(&mut s, attacker);
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with(&mut s, attacker);
    s.advance_to_step(StepKind::DeclareBlockers);
    for _ in 0..2 {
        assert!(s.action_space().actions.iter().all(|action|
            matches!(action, Action::DeclareBlocker { attacker: Some(target), .. } if *target == attacker)
        ));
        s.declare_block();
    }
    assert_eq!(
        s.game().state.combat.as_ref().unwrap().attacker_to_blockers[&attacker].len(),
        2
    );
}

#[test]
fn cr_509_3f_recoloring_a_blocker_does_not_retroactively_trigger() {
    use crate::support::{inspect::card_of, play::resolve_top};
    use managym::state::{
        ability::{
            Ability, Actor, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect, ObjectSelector,
            TriggerCondition, TriggerSubject, TurnStep,
        },
        effect::Modification,
        mana::Color,
        predicate::CardPredicate,
    };

    let mut s = five_color_setup(&["Bear Cub", "Wall of Tears"]);
    let bear = s.force_permanent_on_battlefield(0, "Bear Cub");
    let wall = s.force_permanent_on_battlefield(1, "Wall of Tears");
    let bear_card = card_of(&s, bear);
    let wall_card = card_of(&s, wall);
    // The blocker only represents the creature in this generic example.
    s.game_mut().state[wall_card].abilities.clear();
    inject_ability(
        &mut s,
        bear_card,
        Ability::Triggered {
            condition: TriggerCondition::BecomesBlocked {
                subject: TriggerSubject::This,
                by: CardPredicate {
                    colors_any: vec![Color::White],
                    ..Default::default()
                },
            },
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
    for color in [Color::Black, Color::White] {
        let mut branch = s.clone();
        until_end_of_turn(&mut branch, wall, Modification::SetColors([color].into()));
        branch.advance_to_step(StepKind::DeclareAttackers);
        branch.declare_attack();
        branch.advance_to_step(StepKind::DeclareBlockers);
        branch.declare_block();
        assert_eq!(
            branch.game().state.stack_objects.len(),
            usize::from(color == Color::White)
        );
        until_end_of_turn(
            &mut branch,
            wall,
            Modification::SetColors([Color::White].into()),
        );
        if color == Color::White {
            resolve_top(&mut branch);
        }
        branch.advance_to_step(StepKind::EndOfCombat);
        assert_eq!(
            branch.game().state.stack_objects.len(),
            usize::from(color == Color::White)
        );
        if color == Color::White {
            resolve_top(&mut branch);
        }
        let zone = if color == Color::White {
            managym::state::zone::ZoneType::Graveyard
        } else {
            managym::state::zone::ZoneType::Battlefield
        };
        assert_eq!(
            crate::support::inspect::zone_of(&branch, wall_card),
            Some(zone)
        );
    }
}
