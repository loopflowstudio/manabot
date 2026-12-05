use managym::{
    agent::{action::ActionSpaceKind, observation::Observation},
    flow::turn::StepKind,
    state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        game_object::{PermanentId, PlayerId, Target},
        permanent::CounterKind,
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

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
        ability::{Ability, Effect, ObjectSelector, TriggerCondition, TriggerSubject},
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
                by: Some(CardPredicate {
                    colors_any: vec![Color::White],
                    ..Default::default()
                }),
            },
            intervening_if: None,
            effects: vec![Effect::at_end_of_combat(
                ObjectSelector::Triggering,
                vec![Effect::destroy(ObjectSelector::Remembered)],
            )],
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

#[test]
fn cr_509_3_becomes_blocked_distinguishes_plain_and_per_blocker_triggers() {
    use crate::support::{
        inspect::card_of,
        play::{attack_with, pass_until},
    };
    use managym::state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        predicate::CardPredicate,
    };

    let mut setup = five_color_setup(&["Bear Cub", "Gray Ogre", "Runeclaw Bear"]);
    let attacker = setup.force_permanent_on_battlefield(0, "Bear Cub");
    let attacker_card = card_of(&setup, attacker);
    let first = setup.force_permanent_on_battlefield(1, "Gray Ogre");
    let second = setup.force_permanent_on_battlefield(1, "Runeclaw Bear");
    clear_summoning_sickness(&mut setup, attacker);

    for (by, expected) in [
        (None, [attacker].as_slice()),
        (Some(CardPredicate::default()), [first, second].as_slice()),
    ] {
        let mut s = setup.clone();
        inject_ability(
            &mut s,
            attacker_card,
            Ability::Triggered {
                condition: TriggerCondition::BecomesBlocked {
                    subject: TriggerSubject::This,
                    by,
                },
                intervening_if: None,
                effects: vec![Effect::gain_life(1)],
            },
        );
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, attacker);
        s.advance_to_step(StepKind::DeclareBlockers);
        s.declare_block();
        s.declare_block();
        pass_until(&mut s, ActionSpaceKind::Priority);

        assert_block_trigger_contexts(&s, expected);
    }
}

#[test]
fn cr_509_3_blocks_distinguishes_plain_and_per_attacker_triggers() {
    use crate::support::{
        inspect::card_of,
        play::{attack_with, pass_until},
    };
    use managym::state::{
        ability::{Ability, Effect, TriggerCondition, TriggerSubject},
        mana::Color,
        predicate::CardPredicate,
    };

    let mut setup = five_color_setup(&["Bear Cub", "Gray Ogre"]);
    let attacker = setup.force_permanent_on_battlefield(0, "Bear Cub");
    let blocker = setup.force_permanent_on_battlefield(1, "Gray Ogre");
    let blocker_card = card_of(&setup, blocker);
    clear_summoning_sickness(&mut setup, attacker);

    let white = CardPredicate {
        colors_any: vec![Color::White],
        ..Default::default()
    };
    for (predicate, expected) in [
        (None, [blocker].as_slice()),
        (Some(CardPredicate::default()), [attacker].as_slice()),
        (Some(white), [].as_slice()),
    ] {
        let mut s = setup.clone();
        inject_ability(
            &mut s,
            blocker_card,
            Ability::Triggered {
                condition: TriggerCondition::Blocks {
                    subject: TriggerSubject::This,
                    attacker: predicate,
                },
                intervening_if: None,
                effects: vec![Effect::gain_life(1)],
            },
        );
        s.advance_to_step(StepKind::DeclareAttackers);
        attack_with(&mut s, attacker);
        s.advance_to_step(StepKind::DeclareBlockers);
        s.declare_block();
        pass_until(&mut s, ActionSpaceKind::Priority);

        assert_block_trigger_contexts(&s, expected);
    }
}

fn assert_block_trigger_contexts(s: &Scenario, expected: &[PermanentId]) {
    let stack = &s.game().state.stack_objects;
    assert_eq!(stack.len(), expected.len());
    for &permanent in expected {
        assert!(
            stack.iter().any(|item| matches!(
                item,
                StackObject::TriggeredAbility(trigger)
                    if trigger.context == Some(Target::Permanent(permanent))
            )),
            "missing block trigger bound to {permanent:?}"
        );
    }
}

fn effect_block_fixture() -> (Scenario, [PermanentId; 2], PermanentId) {
    use crate::support::{inspect::card_of, play::attack_with_group};

    let mut s = five_color_unfunded_setup(&["Bear Cub", "Hill Giant", "Gray Ogre"]);
    let attackers = [
        s.force_permanent_on_battlefield(0, "Bear Cub"),
        s.force_permanent_on_battlefield(0, "Hill Giant"),
    ];
    let blocker = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let subject = TriggerSubject::any(CardPredicate::creature());
    let every_creature = Some(CardPredicate::creature());
    let card = card_of(&s, attackers[1]);
    s.game_mut().state[card].abilities = [
        TriggerCondition::Blocks {
            subject: subject.clone(),
            attacker: None,
        },
        TriggerCondition::Blocks {
            subject: subject.clone(),
            attacker: every_creature.clone(),
        },
        TriggerCondition::BecomesBlocked {
            subject: subject.clone(),
            by: None,
        },
        TriggerCondition::BecomesBlocked {
            subject,
            by: every_creature,
        },
    ]
    .into_iter()
    .map(|condition| Ability::Triggered {
        condition,
        intervening_if: None,
        effects: vec![Effect::gain_life(1)],
    })
    .collect();

    for attacker in attackers {
        clear_summoning_sickness(&mut s, attacker);
    }
    s.advance_to_step(StepKind::DeclareAttackers);
    attack_with_group(&mut s, &attackers);
    s.advance_to_step(StepKind::DeclareBlockers);
    (s, attackers, blocker)
}

fn assert_block_occurrences(s: &Scenario, expected: &[(usize, PermanentId, PlayerId)]) {
    let mut actual: Vec<_> = s
        .game()
        .state
        .pending_triggers
        .iter()
        .map(|trigger| {
            let Some(Target::Permanent(id)) = trigger.context else {
                panic!("expected a combatant binding: {trigger:?}");
            };
            (
                trigger.ability_index,
                id,
                trigger.player.expect("combatant's controller"),
            )
        })
        .collect();
    actual.sort_unstable();
    let mut expected = expected.to_vec();
    expected.sort_unstable();
    assert_eq!(actual, expected);
}

#[test]
fn cr_509_effect_block_captures_all_four_forms_once_per_occurrence() {
    let (mut s, [first, second], blocker) = effect_block_fixture();
    s.decline_block();
    let noncreature = s.force_permanent_on_battlefield(1, "Mountain");
    assert!(!s.game_mut().make_creature_block(noncreature, first));
    assert!(!s.game_mut().make_creature_block(second, first));
    s.game_mut().state.permanents[blocker]
        .as_mut()
        .unwrap()
        .tapped = true;
    assert!(s.game_mut().make_creature_block(blocker, first));
    assert!(!s.game_mut().make_creature_block(blocker, first));
    assert!(!s.game_mut().make_attacker_blocked(first));
    assert!(!s.game_mut().make_creature_block(blocker, second));
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(!combat.is_blocked(second));
    assert!(combat.attacker_to_blockers[&second].is_empty());
    let extra = s
        .game_mut()
        .create_token("token.soldier", PlayerId(1))
        .unwrap();
    assert!(s.game_mut().make_creature_block(extra, first));
    assert!(
        s.game().state.stack_objects.is_empty(),
        "trigger placement waits for priority"
    );
    assert_block_occurrences(
        &s,
        &[
            (0, blocker, PlayerId(1)),
            (1, first, PlayerId(0)),
            (2, first, PlayerId(0)),
            (3, blocker, PlayerId(1)),
            (0, extra, PlayerId(1)),
            (1, first, PlayerId(0)),
            (3, extra, PlayerId(1)),
        ],
    );
}

#[test]
fn cr_509_orphaned_blocker_stays_blocking_and_changes_the_hash() {
    use crate::support::play::{choose, settle};
    use managym::{agent::action::Action, state::effect::Modification};

    let (mut s, [departing, other], blocker) = effect_block_fixture();
    choose(&mut s, |action| {
        matches!(action,
        Action::DeclareBlocker { attacker: Some(attacker), .. } if *attacker == departing)
    });
    settle(&mut s);
    until_end_of_turn(&mut s, departing, Modification::PhasedOut);
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(combat.is_blocking(blocker));
    assert!(!combat.attacker_to_blockers.contains_key(&departing));
    let mut without_orphan = s.clone();
    without_orphan
        .game_mut()
        .state
        .combat
        .as_mut()
        .unwrap()
        .orphaned_blockers
        .clear();
    assert_ne!(
        s.game().state.deterministic_hash(),
        without_orphan.game().state.deterministic_hash()
    );
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        view.opponent_permanents
            .iter()
            .find(|p| p.id == public_id(&s, blocker))
            .unwrap()
            .blocking,
        None
    );

    let first_assignment = s.game().state.pending_triggers.len();
    assert!(!s.game_mut().make_attacker_blocked(departing));
    assert!(!s.game_mut().make_creature_block(blocker, departing));
    assert!(s.game_mut().make_creature_block(blocker, other));
    let mut later: Vec<_> = s.game().state.pending_triggers[first_assignment..]
        .iter()
        .map(|trigger| trigger.ability_index)
        .collect();
    later.sort_unstable();
    assert_eq!(later, [1, 2, 3]);
}

#[test]
fn cr_509_effect_blocks_ignore_departed_attackers_in_retained_combat_rows() {
    let (mut s, [departing, other], blocker) = effect_block_fixture();
    s.decline_block();
    let mut unblocked = s.clone();
    let object = unblocked.game().permanent_object(departing).unwrap();
    unblocked
        .game_mut()
        .move_object(object, ZoneType::Graveyard);
    assert!(!unblocked.game_mut().make_attacker_blocked(departing));
    assert!(!unblocked.game_mut().make_creature_block(blocker, departing));
    let token = unblocked
        .game_mut()
        .create_token_blocking("token.soldier", PlayerId(1), departing)
        .unwrap();
    assert!(!unblocked
        .game()
        .state
        .combat
        .as_ref()
        .unwrap()
        .is_blocking(token));

    assert!(s.game_mut().make_creature_block(blocker, departing));
    let object = s.game().permanent_object(departing).unwrap();
    s.game_mut().move_object(object, ZoneType::Graveyard);
    let first_assignment = s.game().state.pending_triggers.len();
    assert!(s.game_mut().make_creature_block(blocker, other));
    let mut later: Vec<_> = s.game().state.pending_triggers[first_assignment..]
        .iter()
        .map(|trigger| trigger.ability_index)
        .collect();
    later.sort_unstable();
    assert_eq!(later, [1, 2, 3]);
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert_eq!(
        view.opponent_permanents
            .iter()
            .find(|p| p.id == public_id(&s, blocker))
            .unwrap()
            .blocking,
        Some(public_id(&s, other))
    );
}

#[test]
fn cr_509_token_entering_blocking_only_triggers_the_attacker_side() {
    let (mut s, [attacker, _], _) = effect_block_fixture();
    s.decline_block();
    let first = s
        .game_mut()
        .create_token_blocking("token.soldier", PlayerId(1), attacker)
        .unwrap();
    let second = s
        .game_mut()
        .create_token_blocking("token.soldier", PlayerId(1), attacker)
        .unwrap();
    for (key, controller) in [("token.food", PlayerId(1)), ("token.soldier", PlayerId(0))] {
        let entrant = s
            .game_mut()
            .create_token_blocking(key, controller, attacker)
            .unwrap();
        assert!(!s.game().state.combat.as_ref().unwrap().is_blocking(entrant));
    }
    assert_block_occurrences(
        &s,
        &[
            (2, attacker, PlayerId(0)),
            (3, first, PlayerId(1)),
            (3, second, PlayerId(1)),
        ],
    );
    for viewer in [PlayerId(0), PlayerId(1)] {
        let view = Observation::for_player(s.game(), viewer);
        let permanents = view
            .agent_permanents
            .iter()
            .chain(&view.opponent_permanents);
        assert!(permanents
            .clone()
            .any(|p| p.id == public_id(&s, attacker) && p.blocked));
        for blocker in [first, second] {
            assert!(permanents
                .clone()
                .any(|p| p.id == public_id(&s, blocker)
                    && p.blocking == Some(public_id(&s, attacker))));
        }
    }
}

fn public_id(s: &Scenario, id: PermanentId) -> i32 {
    s.game().state.permanents[id].as_ref().unwrap().id.0 as i32
}

#[test]
fn cr_509_effect_routes_wait_for_completed_blocker_declaration() {
    let (mut s, [attacker, _], blocker) = effect_block_fixture();
    assert_eq!(s.action_space().kind, ActionSpaceKind::DeclareBlocker);
    assert!(!s.game_mut().make_creature_block(blocker, attacker));
    assert!(!s.game_mut().make_attacker_blocked(attacker));
    let token = s
        .game_mut()
        .create_token_blocking("token.soldier", PlayerId(1), attacker)
        .unwrap();
    let combat = s.game().state.combat.as_ref().unwrap();
    assert!(!combat.is_blocking(token));
    assert!(!combat.is_blocked(attacker));
    assert_block_occurrences(&s, &[]);
    s.decline_block();
    assert!(s.game().state.turn.turn_based_actions_complete);
    assert!(s.game_mut().make_attacker_blocked(attacker));
    assert!(!s.game_mut().make_attacker_blocked(attacker));
    assert_block_occurrences(&s, &[(2, attacker, PlayerId(0))]);
    let view = Observation::for_player(s.game(), PlayerId(0));
    assert!(view
        .agent_permanents
        .iter()
        .any(|p| p.id == public_id(&s, attacker) && p.blocked));
    assert!(view
        .opponent_permanents
        .iter()
        .all(|p| p.blocking.is_none()));
}

#[test]
fn cr_509_effect_block_trigger_resolves_on_counterpart_and_chosen_target() {
    use crate::support::{
        inspect::card_of,
        play::{pass_until, resolve_top},
    };
    use managym::state::ability::{
        EffectValue, ObjectSelector, PlayerSelector, TargetRequirement, TargetSpec,
    };

    let (mut s, [attacker, source], blocker) = effect_block_fixture();
    let source_card = card_of(&s, source);
    let spec = TargetSpec::creature_you_control();
    s.game_mut().state[source_card].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::BecomesBlocked {
            subject: TriggerSubject::any(CardPredicate::creature()),
            by: Some(CardPredicate::creature()),
        },
        intervening_if: None,
        effects: vec![Effect::TargetClause {
            requirement: TargetRequirement::one(spec.clone()),
            effects: vec![
                Effect::exile(ObjectSelector::Triggering),
                Effect::DealDamageToPlayer {
                    by: None,
                    player: PlayerSelector::TriggeringPlayer,
                    amount: EffectValue::Fixed(3),
                },
                Effect::put_counters(ObjectSelector::Target(spec), CounterKind::PlusOnePlusOne, 1),
            ],
        }],
    }];
    let blocker_card = card_of(&s, blocker);
    s.decline_block();
    assert!(s.game_mut().make_creature_block(blocker, attacker));
    s.pass_priority();
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    assert!(s.choose_target(Target::Permanent(source)));
    pass_until(&mut s, ActionSpaceKind::Priority);
    resolve_top(&mut s);
    assert_eq!(
        crate::support::inspect::zone_of(&s, blocker_card),
        Some(ZoneType::Exile)
    );
    s.assert_life(0, 20);
    s.assert_life(1, 17);
    assert_eq!(
        s.game().state.permanents[source]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        1
    );
}

#[test]
fn cr_509_blockerless_attacker_only_damages_defender_with_trample() {
    use crate::support::inspect::card_of;
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };

    let (mut s, [attacker, other], _) = effect_block_fixture();
    let observer = card_of(&s, other);
    s.game_mut().state[observer].abilities.clear();
    s.decline_block();
    assert!(s.game_mut().make_attacker_blocked(attacker));
    assert!(s.game_mut().make_attacker_blocked(other));
    for (trample, remaining) in [(false, 20), (true, 18)] {
        let mut s = s.clone();
        if trample {
            until_end_of_turn(
                &mut s,
                attacker,
                Modification::AddKeywords(Keywords::of(&[Keyword::Trample])),
            );
        }
        s.advance_to_step(StepKind::EndOfCombat);
        s.assert_life(1, remaining);
    }
}

#[test]
fn cr_509_effect_and_entering_blockers_deal_and_receive_combat_damage() {
    use crate::support::inspect::{card_of, zone_of};
    use managym::state::{
        card::{Keyword, Keywords},
        effect::Modification,
    };

    let (mut s, [bear, giant], ogre) = effect_block_fixture();
    let giant_card = card_of(&s, giant);
    let ogre_card = card_of(&s, ogre);
    s.game_mut().state[giant_card].abilities.clear();
    s.decline_block();
    until_end_of_turn(
        &mut s,
        ogre,
        Modification::AddKeywords(Keywords::of(&[Keyword::FirstStrike])),
    );
    assert!(s.game_mut().make_creature_block(ogre, giant));
    let soldier = s
        .game_mut()
        .create_token_blocking("token.soldier_1_1_w", PlayerId(1), bear)
        .unwrap();
    s.advance_to_step(StepKind::EndOfCombat);
    assert!(!s.game().state.permanents[soldier].is_some());
    assert_eq!(zone_of(&s, ogre_card), Some(ZoneType::Graveyard));
    assert_eq!(s.game().state.permanents[bear].as_ref().unwrap().damage, 1);
    assert_eq!(s.game().state.permanents[giant].as_ref().unwrap().damage, 2);
    s.assert_life(1, 20);
}
