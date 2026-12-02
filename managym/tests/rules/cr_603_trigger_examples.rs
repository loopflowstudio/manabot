use crate::support::{
    game::{five_color_setup, inject_ability, move_to_hand, until_end_of_turn, Scenario},
    inspect::{card_of, permanent_of, tapped, zone_of},
    play::{
        activate, cast, cast_card, choose, enter_and_settle, pass_until, play_land, resolve_top,
        settle, spend_colorless, tap_for_mana,
    },
};
use managym::{
    agent::action::{Action, ActionSpaceKind},
    flow::turn::StepKind,
    state::{
        ability::{
            Ability, DelayedEvent, Effect, ObjectSelector, PlayerSelector, Scope,
            TargetRequirement, TargetSpec, TriggerCondition, TriggerSubject,
        },
        card::{ActivatedAbilityDefinition, CardType, StaticAbility, StaticScope},
        effect::Modification,
        game_object::{ObjectId, PermanentId, PlayerId, PublicId, Target},
        predicate::CardPredicate,
        stack_object::StackObject,
        zone::ZoneType,
    },
};

fn watch(s: &mut Scenario, source: PermanentId, condition: TriggerCondition) {
    let card = card_of(s, source);
    inject_ability(
        s,
        card,
        Ability::Triggered {
            condition,
            intervening_if: None,
            effects: vec![Effect::gain_life(1)],
        },
    );
}

fn destroy_permanent_types(s: &mut Scenario, card_types_any: Vec<CardType>) {
    let spell = move_to_hand(s, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::destroy(ObjectSelector::each(
        Scope::Battlefield,
        CardPredicate {
            card_types_any,
            ..Default::default()
        },
    ))];
    cast_card(s, spell);
    spend_colorless(s);
    resolve_top(s);
}

#[test]
fn cr_603_2c_each_land_destroyed_in_the_batch_triggers() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        artifact,
        TriggerCondition::Dies {
            subject: TriggerSubject::any(CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            }),
        },
    );
    let lands = [
        s.force_permanent_on_battlefield(0, "Forest"),
        s.force_permanent_on_battlefield(1, "Island"),
        s.force_permanent_on_battlefield(1, "Swamp"),
    ]
    .map(|land| card_of(&s, land));

    destroy_permanent_types(&mut s, vec![CardType::Land]);
    for card in lands {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    settle(&mut s);
    s.assert_life(0, 23);
}

fn tap_spell(s: &mut Scenario, name: &str, source: PermanentId, tap: bool) {
    let spell = move_to_hand(s, name);
    let target = ObjectSelector::Target(TargetSpec::Creature);
    s.game_mut().state[spell].spell_effects = vec![if tap {
        Effect::tap(target)
    } else {
        Effect::untap(target)
    }];
    cast_card(s, spell);
    assert!(s.choose_target(Target::Permanent(source)));
    resolve_top(s);
}

#[test]
fn cr_603_2e_entering_tapped_is_not_becoming_tapped() {
    let mut s = five_color_setup(&["Sol Ring", "Scoured Barrens"]);
    let watcher = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        watcher,
        TriggerCondition::BecomesTapped {
            subject: TriggerSubject::any(CardPredicate::default()),
        },
    );
    let land = play_land(&mut s, "Scoured Barrens");
    assert!(tapped(&s, land));
    settle(&mut s);
    // Scoured Barrens itself grants one life on entry.
    s.assert_life(0, 21);

    s.advance_to_active_step(1, StepKind::Main);
    s.advance_to_active_step(0, StepKind::Main);
    assert!(!tapped(&s, land));
    s.allow_priority_floats();
    tap_for_mana(&mut s, land);
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn cr_603_2g_prevented_damage_does_not_trigger() {
    use crate::support::game::player_effect;
    use managym::state::effect::EffectDuration;

    for protected in [false, true] {
        let mut s = five_color_setup(&["Gray Ogre"]);
        let source = s.force_permanent_on_battlefield(0, "Gray Ogre");
        let card = card_of(&s, source);
        s.game_mut().state[card].activated_abilities = vec![ActivatedAbilityDefinition {
            effects: vec![Effect::DealDamageToPlayer {
                player: PlayerSelector::EachOpponent,
                amount: 1.into(),
            }],
            ..Default::default()
        }];
        watch(&mut s, source, TriggerCondition::SourceDealsDamage);
        if protected {
            player_effect(
                &mut s,
                1,
                Modification::ProtectionFromEverything,
                EffectDuration::EndOfTurn,
            );
        }
        activate(&mut s, source, 0);
        settle(&mut s);
        s.assert_life(0, if protected { 20 } else { 21 });
        s.assert_life(1, if protected { 20 } else { 19 });
    }
}

#[test]
fn cr_603_6b_entry_uses_continuous_types_and_abilities() {
    let mut animate = five_color_setup(&["Sol Ring", "Forest"]);
    let watcher = animate.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut animate,
        watcher,
        TriggerCondition::EntersTheBattlefield {
            subject: TriggerSubject::any(CardPredicate::creature()),
        },
    );
    let source = card_of(&animate, watcher);
    animate.game_mut().state[source]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::All(CardPredicate {
                card_type: Some(CardType::Land),
                ..Default::default()
            }),
            None,
            vec![
                Modification::BecomeCreature,
                Modification::SetBasePt {
                    power: Some(2.into()),
                    toughness: Some(2.into()),
                },
            ],
        ));
    let land = play_land(&mut animate, "Forest");
    assert!(animate.game().characteristics(land).is_creature());
    settle(&mut animate);
    animate.assert_life(0, 21);

    for suppress in [false, true] {
        let mut s = five_color_setup(&["Sol Ring", "Helpful Hunter"]);
        if suppress {
            let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
            let source = card_of(&s, artifact);
            s.game_mut().state[source]
                .statics
                .push(StaticAbility::continuous(
                    StaticScope::All(CardPredicate::creature()),
                    None,
                    vec![Modification::LoseAllAbilities],
                ));
        }
        let hunter = cast(&mut s, "Helpful Hunter");
        settle(&mut s);
        assert!(permanent_of(&s, hunter).is_some());
        s.assert_zone_size(0, ZoneType::Hand, usize::from(!suppress));
    }
}

fn install_delayed_activation(
    s: &mut Scenario,
    source: PermanentId,
    event: DelayedEvent,
    effects: Vec<Effect>,
) {
    let card = card_of(s, source);
    s.game_mut().state[card].activated_abilities = vec![ActivatedAbilityDefinition {
        effects: vec![Effect::when_next(event, ObjectSelector::This, effects)],
        ..Default::default()
    }];
    activate(s, source, 0);
}

#[test]
fn cr_603_7a_delayed_leave_cannot_see_departure_before_creation() {
    let mut s = five_color_setup(&["Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    install_delayed_activation(
        &mut s,
        ogre,
        DelayedEvent::Whenever(Box::new(TriggerCondition::LeavesTheBattlefield {
            subject: TriggerSubject::This,
        })),
        vec![Effect::gain_life(1)],
    );

    let mut after_creation = s.clone();
    for departed_before_creation in [true, false] {
        let branch = if departed_before_creation {
            &mut s
        } else {
            &mut after_creation
        };
        if !departed_before_creation {
            resolve_top(branch);
        }
        cast(branch, "Unsummon");
        assert!(branch.choose_target(Target::Permanent(ogre)));
        settle(branch);
        assert_eq!(zone_of(branch, card), Some(ZoneType::Hand));
        branch.assert_life(0, if departed_before_creation { 20 } else { 21 });
    }
}

#[test]
fn cr_603_7a_delayed_untap_waits_for_a_later_untap() {
    let mut s = five_color_setup(&["Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    install_delayed_activation(
        &mut s,
        ogre,
        DelayedEvent::Whenever(Box::new(TriggerCondition::BecomesUntapped {
            subject: TriggerSubject::This,
        })),
        vec![Effect::gain_life(1)],
    );

    tap_spell(&mut s, "Unsummon", ogre, false);
    assert!(!tapped(&s, ogre));
    settle(&mut s);
    s.assert_life(0, 20);
    tap_spell(&mut s, "Unsummon", ogre, true);
    assert!(tapped(&s, ogre));
    tap_spell(&mut s, "Unsummon", ogre, false);
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_603_7c_delayed_exile_tracks_an_object_across_type_changes_only() {
    let mut s = five_color_setup(&["Gray Ogre", "Unsummon"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let card = card_of(&s, ogre);
    install_delayed_activation(
        &mut s,
        ogre,
        DelayedEvent::EndStep { your_turn: false },
        vec![Effect::exile(ObjectSelector::Remembered)],
    );
    settle(&mut s);

    let mut returned = s.clone();
    cast(&mut returned, "Unsummon");
    assert!(returned.choose_target(Target::Permanent(ogre)));
    settle(&mut returned);
    cast_card(&mut returned, card);
    settle(&mut returned);
    assert_ne!(permanent_of(&returned, card), Some(ogre));
    returned.advance_to_active_step(0, StepKind::End);
    settle(&mut returned);
    assert_eq!(zone_of(&returned, card), Some(ZoneType::Battlefield));

    until_end_of_turn(
        &mut s,
        ogre,
        Modification::SetTypes {
            types: vec![CardType::Artifact],
            subtypes: vec![],
        },
    );
    assert!(!s.game().characteristics(ogre).is_creature());
    s.advance_to_active_step(0, StepKind::End);
    settle(&mut s);
    assert_eq!(zone_of(&s, card), Some(ZoneType::Exile));
}

#[test]
fn cr_603_10a_dying_artifact_sees_both_creatures_die() {
    let mut s = five_color_setup(&["Day of Judgment", "Sol Ring", "Gray Ogre", "Bear Cub"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch(
        &mut s,
        artifact,
        TriggerCondition::Dies {
            subject: TriggerSubject::any(CardPredicate::creature()),
        },
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let bear = s.force_permanent_on_battlefield(1, "Bear Cub");
    let objects = [artifact, ogre, bear].map(|id| card_of(&s, id));
    destroy_permanent_types(
        &mut s,
        vec![
            CardType::Artifact,
            CardType::Creature,
            CardType::Enchantment,
        ],
    );
    for card in objects {
        assert_eq!(zone_of(&s, card), Some(ZoneType::Graveyard));
    }
    settle(&mut s);
    s.assert_life(0, 22);
}

#[test]
fn cr_603_8_empty_hand_triggers_once_and_detects_transient_emptiness() {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, artifact);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                0,
            )),
            effects: vec![Effect::DrawCards { count: 1.into() }],
        },
    );
    let forest = move_to_hand(&mut s, "Forest");
    let mut discard = s.clone();

    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    s.assert_zone_size(0, ZoneType::Hand, 0);
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    assert_eq!(s.game().state.stack_objects.len(), 1);
    s.pass_priority();
    s.assert_zone_size(0, ZoneType::Hand, 1);
    assert!(s.game().state.stack_objects.is_empty());

    let spell = force_new_card_in_hand(&mut discard, 0, "Day of Judgment");
    discard.game_mut().state[spell].spell_effects = vec![
        Effect::DiscardHand {
            who: PlayerSelector::You,
        },
        Effect::DrawCards {
            count: ObjectSelector::CardsThisWay.count(),
        },
    ];
    cast_card(&mut discard, spell);
    spend_colorless(&mut discard);
    discard.assert_zone_size(0, ZoneType::Hand, 1);
    assert_eq!(discard.game().state.stack_objects.len(), 1);
    resolve_top(&mut discard);
    assert_eq!(zone_of(&discard, forest), Some(ZoneType::Graveyard));
    discard.assert_zone_size(0, ZoneType::Hand, 1);
    assert_eq!(discard.game().state.stack_objects.len(), 1);
    resolve_top(&mut discard);
    discard.assert_zone_size(0, ZoneType::Hand, 2);
    assert!(discard.game().state.stack_objects.is_empty());
}

/// The controller deciding inside a resolution sees the state trigger that
/// fired earlier in it (kind 7, waiting for priority) once, and the
/// resolution's root frame is the child of the resolving spell's stack frame.
#[test]
fn cr_603_8_waiting_state_trigger_is_projected_during_a_later_choice() {
    use crate::support::game::force_new_card_in_hand;
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, artifact);
    move_to_hand(&mut s, "Forest");
    let spell = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::DiscardHand {
            who: PlayerSelector::You,
        },
        Effect::DrawCards { count: 1.into() },
        Effect::Scry { count: 1 },
    ];
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                0,
            )),
            effects: vec![Effect::DrawCards { count: 1.into() }],
        },
    );
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    assert!(
        s.game().state.suspended_decision.is_some(),
        "Scry is pending"
    );
    assert_eq!(s.game().state.pending_triggers.len(), 1);

    let sol_ring = s.game().state[source].definition_id.0;
    let frames = s.game().continuation_frames(PlayerId(0));
    let waiting: Vec<_> = frames.iter().filter(|frame| frame.kind == 7).collect();
    assert_eq!(waiting.len(), 1, "{frames:#?}");
    assert_eq!(waiting[0].source.definition, Some(sol_ring));
    assert_eq!(waiting[0].parent, None);
    // Frame 0 is the resolving spell; the resolution hangs beneath it.
    assert_eq!(frames[0].kind, 1);
    assert_eq!(frames[1].kind, 5);
    assert_eq!(frames[1].parent, Some(0));
    // The opponent sees neither private frame.
    assert!(s
        .game()
        .continuation_frames(PlayerId(1))
        .iter()
        .all(|frame| frame.kind != 7 && frame.kind != 5));
    // Academy's decision context names the waiting occurrence once, for its
    // controller only.
    let pending = s.game().decision_context(PlayerId(0)).unwrap().pending;
    let waiting: Vec<_> = pending
        .iter()
        .filter(|line| line.starts_with("Triggered, waiting"))
        .collect();
    assert_eq!(waiting.len(), 1, "{pending:#?}");
    assert!(waiting[0].contains("Sol Ring"), "{pending:#?}");
    let other = s.game().decision_context(PlayerId(1)).unwrap();
    assert!(other.pending.is_empty(), "{:#?}", other.pending);
}

fn watch_hand_size(s: &mut Scenario, source: PermanentId, cards: i32, effects: Vec<Effect>) {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let card = card_of(s, source);
    inject_ability(
        s,
        card,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                cards,
            )),
            effects,
        },
    );
}

#[test]
fn cr_603_8_resolving_state_trigger_does_not_trigger_again_between_its_instructions() {
    let mut s = five_color_setup(&["Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch_hand_size(
        &mut s,
        artifact,
        0,
        vec![Effect::gain_life(1), Effect::DrawCards { count: 1.into() }],
    );
    let forest = move_to_hand(&mut s, "Forest");
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    assert_eq!(s.game().state.stack_objects.len(), 1);
    resolve_top(&mut s);
    // The hand stays empty after the life gain, but the occurrence is still
    // resolving (CR 608.2n), so it does not trigger again.
    s.assert_life(0, 21);
    s.assert_zone_size(0, ZoneType::Hand, 1);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

#[test]
fn cr_603_8_state_trigger_sees_each_card_of_a_multiple_draw() {
    use crate::support::game::force_new_card_in_hand;

    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch_hand_size(&mut s, artifact, 2, vec![Effect::gain_life(1)]);
    let spell = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![Effect::DrawCards { count: 3.into() }];
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 0);
    resolve_top(&mut s);
    // CR 121.2: the hand held two cards between the second and third draw.
    s.assert_zone_size(0, ZoneType::Hand, 3);
    assert!(matches!(
        s.game().state.stack_objects.as_slice(),
        [managym::state::stack_object::StackObject::TriggeredAbility(
            _
        )]
    ));
    resolve_top(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_603_8_another_state_trigger_fires_during_a_resolving_one_which_then_rearms() {
    let mut s = five_color_setup(&["Sol Ring"]);
    let empty = s.force_permanent_on_battlefield(0, "Sol Ring");
    let single = s.force_permanent_on_battlefield(0, "Sol Ring");
    // The Forest is in hand before the watchers exist.
    let forest = move_to_hand(&mut s, "Forest");
    watch_hand_size(
        &mut s,
        empty,
        0,
        vec![
            Effect::DrawCards { count: 1.into() },
            Effect::DiscardHand {
                who: PlayerSelector::You,
            },
        ],
    );
    watch_hand_size(&mut s, single, 1, vec![Effect::gain_life(1)]);
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    // Playing the only card empties the hand; one occurrence goes on the stack.
    let [(resolved, from)] = stacked_triggers(&s)[..] else {
        panic!("one empty-hand occurrence");
    };
    assert_eq!(from, Some(card_of(&s, empty)));
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    // The hand held one card between the draw and the discard, so the other
    // state trigger fired (CR 603.8). The hand is empty again once the first
    // occurrence has left the stack, so it triggers anew.
    s.assert_zone_size(0, ZoneType::Hand, 0);
    s.assert_life(0, 20);
    let mut sources: Vec<_> = stacked_triggers(&s)
        .into_iter()
        .map(|(id, source)| {
            assert_ne!(id, resolved, "a new occurrence, not the resolved one");
            source
        })
        .collect();
    sources.sort();
    let mut expected = vec![Some(card_of(&s, empty)), Some(card_of(&s, single))];
    expected.sort();
    assert_eq!(sources, expected);
}

/// Each triggered ability on the stack: its stack id and exact source.
fn stacked_triggers(s: &Scenario) -> Vec<(PublicId, Option<ObjectId>)> {
    s.game()
        .state
        .stack_objects
        .iter()
        .map(|item| match item {
            StackObject::TriggeredAbility(trigger) => (trigger.id, trigger.source_ref()),
            other => panic!("expected only triggered abilities, found {other:?}"),
        })
        .collect()
}

/// A Gray Ogre whose activated ability does `effects`; abilities with a
/// stack target choose it when activated.
fn ogre_ability(s: &mut Scenario, seat: usize, effects: Vec<Effect>) -> PermanentId {
    let ogre = s.force_permanent_on_battlefield(seat, "Gray Ogre");
    let card = card_of(s, ogre);
    s.game_mut().state[card].activated_abilities = vec![ActivatedAbilityDefinition {
        effects,
        ..Default::default()
    }];
    ogre
}

#[test]
fn cr_603_8_countered_state_trigger_triggers_again_before_the_counter_finishes() {
    let mut s = five_color_setup(&["Sol Ring", "Gray Ogre"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch_hand_size(&mut s, artifact, 0, vec![Effect::gain_life(1)]);
    let counter = ogre_ability(
        &mut s,
        0,
        vec![
            Effect::CounterAbility {
                what: ObjectSelector::Target(TargetSpec::Ability),
            },
            Effect::DrawCards { count: 1.into() },
        ],
    );
    let forest = move_to_hand(&mut s, "Forest");
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    let [(countered, _)] = stacked_triggers(&s)[..] else {
        panic!("one empty-hand occurrence");
    };
    activate(&mut s, counter, 0);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::StackAbility(countered)));
    }
    resolve_top(&mut s);
    pass_until(&mut s, ActionSpaceKind::Priority);
    // The hand was still empty when the occurrence left the stack, so it
    // triggered again before the draw (CR 603.8).
    s.assert_zone_size(0, ZoneType::Hand, 1);
    let [(rearmed, source)] = stacked_triggers(&s)[..] else {
        panic!("the countered state trigger fires again");
    };
    assert_ne!(rearmed, countered);
    assert_eq!(source, Some(card_of(&s, artifact)));
}

#[test]
fn cr_608_2n_a_spell_cast_during_an_ability_can_target_that_ability() {
    use crate::support::game::force_new_card_in_hand;

    let mut s = five_color_setup(&["Lightning Bolt", "Gray Ogre"]);
    let ogre = ogre_ability(
        &mut s,
        0,
        vec![
            Effect::CastFromHandFree {
                predicate: CardPredicate {
                    card_type: Some(CardType::Instant),
                    ..Default::default()
                },
            },
            Effect::DrawCards { count: 1.into() },
        ],
    );
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    s.game_mut().state[bolt].targeting = vec![TargetRequirement::one(TargetSpec::Ability)];
    s.game_mut().state[bolt].spell_effects = vec![Effect::CounterAbility {
        what: ObjectSelector::Target(TargetSpec::Ability),
    }];
    activate(&mut s, ogre, 0);
    let resolving = s.game().state.stack_objects.last().unwrap().id();
    resolve_top(&mut s);
    // The resolving ability is still on the stack (CR 608.2n), the only
    // legal target of the spell offered during it.
    let casts = |action: &Action| {
        matches!(action, Action::CastSpell { object, .. } | Action::SelectCard { object, .. }
            if *object == bolt)
    };
    assert!(s.action_space().actions.iter().any(casts));
    let mut declined = s.clone();

    choose(&mut s, casts);
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::StackAbility(resolving)));
    }
    settle(&mut s);
    // The ability finished, drawing, before the spell resolved without its target.
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Hand, 1);

    choose(&mut declined, |action| {
        matches!(action, Action::Decline { .. })
    });
    settle(&mut declined);
    assert_eq!(zone_of(&declined, bolt), Some(ZoneType::Hand));
    declined.assert_zone_size(0, ZoneType::Hand, 2);
}

#[test]
fn cr_603_8_life_paid_for_each_mana_ability_of_a_payment_is_seen() {
    use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
    use managym::state::{
        ability::{CompareOp, Condition, EffectValue},
        mana::ManaCost,
    };

    let mut s = five_color_unfunded_setup(&["Sol Ring", "Sunbaked Canyon", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, artifact);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::LifeTotal(PlayerSelector::You),
                CompareOp::Eq,
                19,
            )),
            effects: vec![Effect::gain_life(4)],
        },
    );
    let canyons = [
        s.force_permanent_on_battlefield(0, "Sunbaked Canyon"),
        s.force_permanent_on_battlefield(0, "Sunbaked Canyon"),
    ];
    let spell = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.game_mut().state[spell].mana_cost = Some(ManaCost::parse("{R}{R}"));
    s.game_mut().state[spell].spell_effects = Vec::new();
    cast_card(&mut s, spell);
    for canyon in canyons {
        tap_for_mana(&mut s, canyon);
    }
    assert_eq!(zone_of(&s, spell), Some(ZoneType::Stack));
    s.assert_life(0, 18);
    // Life was 19 between the two activations (CR 603.8).
    settle(&mut s);
    s.assert_life(0, 22);
}

/// Tapping a Forest for mana pays its cost before its output reaches the
/// pool (CR 602.2b, 605.3b): a watcher for "a tapped land and no unspent
/// mana" sees the paid tap before the green mana arrives.
#[test]
fn cr_603_8_a_mana_ability_tap_cost_is_seen_before_its_output() {
    use crate::support::game::five_color_unfunded_setup;
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let forest = s.force_permanent_on_battlefield(0, "Forest");
    watch(
        &mut s,
        ogre,
        TriggerCondition::State(Condition::AllOf(vec![
            Condition::compare(
                EffectValue::BattlefieldMatching {
                    predicate: CardPredicate {
                        card_type: Some(CardType::Land),
                        tapped: true,
                        ..Default::default()
                    },
                },
                CompareOp::Ge,
                1,
            ),
            Condition::Not(Box::new(Condition::UnspentManaAtLeast { count: 1 })),
        ])),
    );
    s.allow_priority_floats();
    tap_for_mana(&mut s, forest);
    assert_eq!(s.game().state.players[0].mana_pool.total(), 1);
    settle(&mut s);
    s.assert_life(0, 21);
}

#[test]
fn cr_603_8_mana_produced_for_a_payment_is_seen_before_it_is_spent() {
    use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
    use managym::state::ability::Condition;

    let mut s = five_color_unfunded_setup(&["Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Forest");
    watch(
        &mut s,
        ogre,
        TriggerCondition::State(Condition::UnspentManaAtLeast { count: 1 }),
    );
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    cast_card(&mut s, elves);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Stack));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    // The Forest's {G} was in the pool before the payment spent it.
    settle(&mut s);
    s.assert_life(0, 21);
}

/// Gray Ogre ({2}{R}) paid from three of four basic lands of different types, with a watcher that
/// gains 1 life when `watched` mana is unspent. Tapping the lands one at a
/// time (`by_hand`) or paying the cost at once both leave every unit in the
/// pool until the cost is paid (CR 601.2g-h). Returns seat 0's life.
fn life_after_paying_ogre(watched: u32, by_hand: bool) -> i32 {
    use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
    use managym::state::ability::Condition;

    let mut s = five_color_unfunded_setup(&["Gray Ogre"]);
    let watcher = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let mountain = s.force_permanent_on_battlefield(0, "Mountain");
    let others = [
        s.force_permanent_on_battlefield(0, "Forest"),
        s.force_permanent_on_battlefield(0, "Swamp"),
        s.force_permanent_on_battlefield(0, "Island"),
    ];
    watch(
        &mut s,
        watcher,
        TriggerCondition::State(Condition::UnspentManaAtLeast { count: watched }),
    );
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    cast_card(&mut s, ogre);
    if by_hand {
        for land in [mountain, others[0], others[1]] {
            tap_for_mana(&mut s, land);
        }
    } else {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Stack));
    assert_eq!(s.game().state.players[0].mana_pool.total(), 0);
    settle(&mut s);
    s.life(0)
}

/// CR 601.2g-h, 603.8: mana made one land at a time waits in the pool until
/// the cost is paid, so a watcher of three unspent mana sees all three
/// whether the lands are tapped by hand or by paying the cost.
#[test]
fn cr_601_2g_mana_tapped_by_hand_waits_in_the_pool_until_spent() {
    for by_hand in [true, false] {
        assert_eq!(life_after_paying_ogre(3, by_hand), 21, "by hand: {by_hand}");
        // Control: the pool never holds a fourth unit.
        assert_eq!(life_after_paying_ogre(4, by_hand), 20, "by hand: {by_hand}");
    }
}

/// Mana made while paying for Llanowar Elves, with a watcher that also asks
/// for `cards` in hand. Returns seat 0's life once the payment settles.
fn mana_for_elves_with_hand_of(cards: i32) -> i32 {
    use crate::support::game::{five_color_unfunded_setup, force_new_card_in_hand};
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_unfunded_setup(&["Gray Ogre", "Llanowar Elves"]);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.force_permanent_on_battlefield(0, "Forest");
    let elves = force_new_card_in_hand(&mut s, 0, "Llanowar Elves");
    watch_state(
        &mut s,
        ogre,
        Condition::AllOf(vec![
            Condition::UnspentManaAtLeast { count: 1 },
            Condition::compare(EffectValue::CardsInHand, CompareOp::Eq, cards),
        ]),
    );
    cast_card(&mut s, elves);
    if s.action_space().kind != ActionSpaceKind::Priority {
        choose(&mut s, |action| matches!(action, Action::PayCost { .. }));
    }
    assert_eq!(zone_of(&s, elves), Some(ZoneType::Stack));
    settle(&mut s);
    s.life(0)
}

/// CR 601.2a, 603.8: the Elves became the spell on the stack before its
/// cost was paid, so the Forest's mana is made with an empty hand.
#[test]
fn cr_601_2a_mana_for_a_spell_is_made_after_the_card_left_the_hand() {
    assert_eq!(mana_for_elves_with_hand_of(0), 21);
    // Control: the hand never holds the Elves while mana is in the pool.
    assert_eq!(mana_for_elves_with_hand_of(1), 20);
}

#[test]
fn cr_603_8_the_board_before_a_linked_return_is_seen() {
    use managym::state::ability::{CompareOp, Condition};

    let mut s = five_color_setup(&[
        "Sol Ring",
        "Banishing Light",
        "Day of Judgment",
        "Gray Ogre",
    ]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let source = card_of(&s, artifact);
    let creatures = ObjectSelector::each(
        Scope::Battlefield,
        CardPredicate {
            card_type: Some(CardType::Creature),
            ..Default::default()
        },
    );
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                creatures.count(),
                CompareOp::Eq,
                0,
            )),
            effects: vec![Effect::gain_life(1)],
        },
    );
    s.force_permanent_on_battlefield(0, "Gray Ogre");
    let exiled = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let exiled = card_of(&s, exiled);
    enter_and_settle(&mut s, "Banishing Light");
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Exile));

    destroy_permanent_types(&mut s, vec![CardType::Creature, CardType::Enchantment]);
    // The exiled Ogre returns as a later one-shot effect (CR 610.3), after
    // the board held no creature.
    assert_eq!(zone_of(&s, exiled), Some(ZoneType::Battlefield));
    settle(&mut s);
    s.assert_life(0, 21);
}

/// Cast a spell from seat 0 whose only instruction is `effect`.
fn cast_effect(s: &mut Scenario, effect: Effect, targeting: Vec<TargetRequirement>) {
    use crate::support::game::force_new_card_in_hand;

    let spell = force_new_card_in_hand(s, 0, "Day of Judgment");
    s.game_mut().state[spell].targeting = targeting;
    s.game_mut().state[spell].spell_effects = vec![effect];
    cast_card(s, spell);
}

#[test]
fn cr_603_8_a_named_search_exiles_its_picks_together() {
    use crate::support::game::force_new_card_in_hand;

    let mut s = five_color_setup(&["Sol Ring", "Gray Ogre", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(1, "Sol Ring");
    let ogres = [
        force_new_card_in_hand(&mut s, 1, "Gray Ogre"),
        force_new_card_in_hand(&mut s, 1, "Gray Ogre"),
    ];
    watch_hand_size(&mut s, artifact, 1, vec![Effect::gain_life(1)]);
    cast_effect(
        &mut s,
        Effect::ExileNamed {
            name: "Gray Ogre".into(),
            count: 2,
        },
        vec![TargetRequirement::one(TargetSpec::Player)],
    );
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Player(managym::state::game_object::PlayerId(1))));
    }
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let picks = |s: &Scenario| -> Vec<ObjectId> {
        s.action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::SelectCard { object, .. } => Some(*object),
                _ => None,
            })
            .collect()
    };
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == ogres[0]),
    );
    // The first pick waits in hand for the second and is not offered again.
    assert_eq!(zone_of(&s, ogres[0]), Some(ZoneType::Hand));
    assert!(!picks(&s).contains(&ogres[0]));
    assert!(picks(&s).contains(&ogres[1]));
    let restored = s.clone();
    assert_eq!(picks(&restored), picks(&s));
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == ogres[1]),
    );
    settle(&mut s);
    // Both left the hand at once: it never held exactly one card.
    for ogre in ogres {
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Exile));
    }
    s.assert_life(1, 20);
}

#[test]
fn cr_603_8_cards_selected_together_reach_the_hand_together() {
    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch_hand_size(&mut s, artifact, 2, vec![Effect::gain_life(1)]);
    cast_effect(
        &mut s,
        Effect::LookAndSelect {
            random_order: true,
            reveal: false,
            to_battlefield: false,
            look: 3.into(),
            min_select: 0,
            max_select: 3,
            predicate: CardPredicate::default(),
            max_mana_value: None,
        },
        Vec::new(),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    for _ in 0..3 {
        choose(&mut s, |action| matches!(action, Action::SelectCard { .. }));
    }
    settle(&mut s);
    // The hand went from none to three; it never held exactly two.
    s.assert_zone_size(0, ZoneType::Hand, 3);
    s.assert_life(0, 20);
}

#[test]
fn cr_603_8_a_granted_state_ability_triggers() {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let forest = move_to_hand(&mut s, "Forest");
    let source = card_of(&s, artifact);
    s.game_mut().state[source]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::This,
            None,
            vec![Modification::GrantTriggered(Box::new(Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::State(Condition::compare(
                    EffectValue::CardsInHand,
                    CompareOp::Eq,
                    0,
                )),
                effects: vec![Effect::gain_life(1), Effect::DrawCards { count: 1.into() }],
            }))],
        ));
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    let [(_, from)] = stacked_triggers(&s)[..] else {
        panic!("one granted occurrence");
    };
    assert_eq!(from, Some(source));
    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_zone_size(0, ZoneType::Hand, 1);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn cr_603_4_a_false_intervening_if_stops_a_state_trigger() {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let forest = move_to_hand(&mut s, "Forest");
    let source = card_of(&s, artifact);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: Some(Condition::compare(
                EffectValue::LifeTotal(PlayerSelector::You),
                CompareOp::Eq,
                5,
            )),
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                0,
            )),
            effects: vec![Effect::gain_life(1)],
        },
    );
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
}

#[test]
fn cr_603_2d_an_additional_time_doubles_a_state_trigger() {
    let mut s = five_color_setup(&["Katara, the Fearless"]);
    // Katara is an Ally, so her own state ability triggers an additional time.
    let katara = s.force_permanent_on_battlefield(0, "Katara, the Fearless");
    let forest = move_to_hand(&mut s, "Forest");
    watch_hand_size(&mut s, katara, 0, vec![Effect::gain_life(1)]);
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    // Two occurrences from Katara, waiting for her controller to order them.
    let state = &s.game().state;
    let placement = state.trigger_placement.as_deref();
    let waiting: Vec<_> = state
        .pending_triggers
        .iter()
        .chain(
            placement
                .into_iter()
                .flat_map(|p| p.remaining.iter().chain(&p.placing)),
        )
        .collect();
    assert_eq!(waiting.len() + state.stack_objects.len(), 2);
    assert!(waiting
        .iter()
        .all(|trigger| trigger.source_ref() == Some(card_of(&s, katara))));
}

/// A watcher on `source` that gains 1 life whenever `condition` holds.
fn watch_state(
    s: &mut Scenario,
    source: PermanentId,
    condition: managym::state::ability::Condition,
) {
    watch(s, source, TriggerCondition::State(condition));
}

#[test]
fn cr_603_8_a_drawn_card_is_counted_before_state_triggers_look() {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let drawn = s.game().state.turn.history[0].cards_drawn;
    cast_effect(&mut s, Effect::DrawCards { count: 1.into() }, Vec::new());
    spend_colorless(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 0);
    // "One card in hand and no new draw" holds only for a card that has
    // moved but is not yet counted as drawn.
    watch_state(
        &mut s,
        artifact,
        Condition::AllOf(vec![
            Condition::compare(EffectValue::CardsInHand, CompareOp::Eq, 1),
            Condition::Not(Box::new(Condition::CardsDrawnAtLeast { count: drawn + 1 })),
        ]),
    );
    resolve_top(&mut s);
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 1);
    assert!(s.game().state.stack_objects.is_empty());
    assert!(s.game().state.pending_triggers.is_empty());
    s.assert_life(0, 20);
}

#[test]
fn cr_701_9a_cards_discarded_together_leave_the_hand_together() {
    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let forests = [
        move_to_hand(&mut s, "Forest"),
        move_to_hand(&mut s, "Forest"),
    ];
    watch_hand_size(&mut s, artifact, 1, vec![Effect::gain_life(1)]);
    cast_effect(
        &mut s,
        Effect::Discard {
            what: ObjectSelector::You,
            count: 2,
        },
        Vec::new(),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == forests[0]),
    );
    // The first choice stays in hand and is not offered again.
    assert_eq!(zone_of(&s, forests[0]), Some(ZoneType::Hand));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    assert!(!s.action_space().actions.iter().any(
        |action| matches!(action, Action::SelectCard { object, .. } if *object == forests[0])
    ));
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == forests[1]),
    );
    settle(&mut s);
    // The hand went from two cards to none; it never held exactly one.
    s.assert_zone_size(0, ZoneType::Hand, 0);
    s.assert_zone_size(0, ZoneType::Graveyard, 3);
    s.assert_life(0, 20);
}

#[test]
fn cr_701_9a_a_token_in_hand_does_not_hold_a_discard_open() {
    use crate::support::game::force_new_card_in_hand;

    let mut s = five_color_setup(&["Day of Judgment"]);
    let forest = move_to_hand(&mut s, "Forest");
    let spell = force_new_card_in_hand(&mut s, 0, "Day of Judgment");
    s.game_mut().state[spell].spell_effects = vec![
        Effect::create_tokens("token.bear", 1),
        Effect::return_to_hand(ObjectSelector::CreatedThisWay),
        Effect::Discard {
            what: ObjectSelector::You,
            count: 2,
        },
    ];
    cast_card(&mut s, spell);
    spend_colorless(&mut s);
    resolve_top(&mut s);
    // The returned token is in hand but is no card: Forest is the only
    // card to discard, and choosing it finishes the discard.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Discard);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == forest),
    );
    assert_ne!(s.action_space().kind, ActionSpaceKind::Discard);
    assert!(!s.action_space().actions.is_empty());
    settle(&mut s);
    assert_eq!(zone_of(&s, forest), Some(ZoneType::Graveyard));
    s.assert_zone_size(0, ZoneType::Hand, 0);
}

#[test]
fn cr_603_8_cards_put_into_hand_by_one_instruction_arrive_as_one_action() {
    let mut s = five_color_setup(&["Sol Ring", "Day of Judgment"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    watch_hand_size(&mut s, artifact, 2, vec![Effect::gain_life(1)]);
    cast_effect(&mut s, Effect::PutTopCardsInHand { count: 3 }, Vec::new());
    spend_colorless(&mut s);
    resolve_top(&mut s);
    settle(&mut s);
    // Accumulate Wisdom's cards are put into hand by one action: the hand
    // never held exactly two.
    s.assert_zone_size(0, ZoneType::Hand, 3);
    s.assert_life(0, 20);
}

#[test]
fn cr_603_8_distributed_counters_are_put_on_together() {
    use managym::state::{ability::Condition, permanent::CounterKind};

    let mut s = five_color_setup(&["Gray Ogre", "Day of Judgment"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.game_mut().state.permanents[ogre].as_mut().unwrap().tapped = true;
    let exactly_one = Condition::AllOf(vec![
        Condition::SourceCountersAtLeast {
            kind: CounterKind::PlusOnePlusOne,
            count: 1,
        },
        Condition::Not(Box::new(Condition::SourceCountersAtLeast {
            kind: CounterKind::PlusOnePlusOne,
            count: 2,
        })),
    ]);
    watch(&mut s, ogre, TriggerCondition::State(exactly_one));
    cast_effect(
        &mut s,
        Effect::DistributeCountersToTappedOpponentCreatures {
            kind: CounterKind::PlusOnePlusOne,
            count: 2,
        },
        Vec::new(),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let ogre_object = card_of(&s, ogre);
    let place = |s: &mut Scenario| {
        choose(
            s,
            |action| matches!(action, Action::SelectCard { object, .. } if *object == ogre_object),
        )
    };
    place(&mut s);
    // The first placement waits for the second.
    let counters = |s: &Scenario| {
        s.game().state.permanents[ogre]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne)
    };
    assert_eq!(counters(&s), 0);
    place(&mut s);
    settle(&mut s);
    // Both counters arrived at once: the Ogre never had exactly one.
    assert_eq!(counters(&s), 2);
    s.assert_life(1, 20);
}

#[test]
fn cr_603_8_counters_chosen_for_removal_leave_together() {
    use crate::support::{game::set_counters, play::choose_mode};
    use managym::state::{ability::Condition, permanent::CounterKind};

    let mut s = five_color_setup(&["Gray Ogre", "Day of Judgment"]);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    set_counters(&mut s, ogre, CounterKind::Page, 2);
    let exactly_one = Condition::AllOf(vec![
        Condition::SourceCountersAtLeast {
            kind: CounterKind::Page,
            count: 1,
        },
        Condition::Not(Box::new(Condition::SourceCountersAtLeast {
            kind: CounterKind::Page,
            count: 2,
        })),
    ]);
    // The watcher clears the counters so its state does not hold again.
    let source = card_of(&s, ogre);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            condition: TriggerCondition::State(exactly_one),
            intervening_if: None,
            effects: vec![
                Effect::gain_life(1),
                Effect::RemoveAllCounters {
                    from: ObjectSelector::This,
                },
            ],
        },
    );
    // Mabel, Bitter Recluse: "remove up to three counters from target creature".
    cast_effect(
        &mut s,
        Effect::RemoveCounters {
            from: ObjectSelector::Target(TargetSpec::Creature),
            up_to: 3,
            chosen: None,
        },
        vec![TargetRequirement::one(TargetSpec::Creature)],
    );
    if s.action_space().kind == ActionSpaceKind::ChooseTarget {
        assert!(s.choose_target(Target::Permanent(ogre)));
    }
    spend_colorless(&mut s);
    resolve_top(&mut s);
    let pages = |s: &Scenario| {
        s.game().state.permanents[ogre]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Page)
    };
    // Modes: remove a page counter, or stop.
    choose_mode(&mut s, 0);
    assert_eq!(pages(&s), 2, "the first pick waits for the rest");
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
    assert!(s.game().state.pending_triggers.is_empty());
    let mut stop = s.clone();
    choose_mode(&mut s, 0);
    settle(&mut s);
    assert_eq!(pages(&s), 0);
    s.assert_life(1, 20);
    // Stopping after one pick removes one counter: the Ogre has exactly one.
    choose_mode(&mut stop, 1);
    assert_eq!(pages(&stop), 1);
    settle(&mut stop);
    stop.assert_life(1, 21);
}

/// A private two-card look with Clone selected, stopped at Clone's copy
/// choice: Clone on top when `clone_first`, else beneath Wind Drake.
fn clone_waits_at_its_entry_choice(
    clone_first: bool,
) -> (Scenario, ObjectId, ObjectId, PermanentId) {
    if clone_first {
        inspected_pick_waits(["Clone", "Wind Drake"], 0)
    } else {
        inspected_pick_waits(["Wind Drake", "Clone"], 1)
    }
}

/// A private look at the top two cards, `names` top first, with the card at
/// rank `pick` (a Clone) selected and stopped at its copy choice: the pick,
/// the other inspected card and a Gray Ogre to copy.
fn inspected_pick_waits(
    names: [&str; 2],
    pick: usize,
) -> (Scenario, ObjectId, ObjectId, PermanentId) {
    inspected_pick_waits_revealing(names, pick, false)
}

/// [`inspected_pick_waits`], with the top card of the library continuously
/// revealed by Garruk's Horde when `revealed_top`.
fn inspected_pick_waits_revealing(
    names: [&str; 2],
    pick: usize,
    revealed_top: bool,
) -> (Scenario, ObjectId, ObjectId, PermanentId) {
    use crate::support::game::pin_top;

    let mut deck = vec!["Clone", "Wind Drake", "Gray Ogre", "Day of Judgment"];
    if revealed_top {
        deck.push("Garruk's Horde");
    }
    let mut s = five_color_setup(&deck);
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    if revealed_top {
        s.force_permanent_on_battlefield(0, "Garruk's Horde");
    }
    let pinned = pin_top(&mut s, &names);
    if revealed_top {
        s.game_mut().scenario_refresh_priority().unwrap();
    }
    let (clone, drake) = (pinned[pick], pinned[1 - pick]);
    cast_effect(
        &mut s,
        Effect::LookAndSelect {
            random_order: true,
            reveal: false,
            to_battlefield: true,
            look: 2.into(),
            min_select: 0,
            max_select: 1,
            predicate: CardPredicate::default(),
            max_mana_value: None,
        },
        Vec::new(),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == clone),
    );
    if s.action_space().kind == ActionSpaceKind::LookAndSelect {
        choose(&mut s, |action| matches!(action, Action::Decline { .. }));
    }
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    (s, clone, drake, ogre)
}

#[test]
fn cr_603_8_the_rest_stay_on_top_until_the_entry_choices_finish() {
    use crate::support::inspect::library;

    let (mut s, clone, drake, ogre) = clone_waits_at_its_entry_choice(true);
    // At Clone's copy choice Clone has not yet entered (CR 614.12) and the
    // unchosen Wind Drake is still directly beneath it.
    assert!(library(&s, 0).ends_with(&[drake, clone]));
    let mut fork = s.clone();
    for s in [&mut s, &mut fork] {
        assert!(s.choose_target(Target::Permanent(ogre)));
        settle(s);
        assert_eq!(library(s, 0).first(), Some(&drake), "then on the bottom");
        assert!(permanent_of(s, clone).is_some());
    }
    assert_eq!(library(&s, 0), library(&fork, 0));
}

/// The opponent sees Clone enter from a private look of two but not where
/// it lay: two roots that differ only in Clone's rank look the same to it,
/// and the worlds it samples from either place Clone at both ranks. Every
/// sampled world puts the other inspected card on the bottom.
#[test]
fn cr_603_8_a_sampled_inspection_does_not_reveal_the_entrants_rank() {
    use crate::support::inspect::library;
    use managym::possible_worlds::viewer_observation;

    let roots = [true, false].map(clone_waits_at_its_entry_choice);
    assert_eq!(
        viewer_observation(roots[0].0.game(), PlayerId(1)),
        viewer_observation(roots[1].0.game(), PlayerId(1)),
    );
    for (root, clone, _, ogre) in &roots {
        let mut ranks = [0; 2];
        for seed in 0..16 {
            let mut sampled = root.clone();
            sampled.game_mut().determinize(PlayerId(1), seed).unwrap();
            let top = library(&sampled, 0);
            let rank = top.iter().rev().position(|object| object == clone).unwrap();
            ranks[rank] += 1;
            // The other inspected card: beneath Clone, or above it.
            let rest = top[top.len() - 2 + rank];
            assert!(sampled.choose_target(Target::Permanent(*ogre)));
            settle(&mut sampled);
            assert!(permanent_of(&sampled, *clone).is_some());
            assert_eq!(
                library(&sampled, 0).first(),
                Some(&rest),
                "the inspected rest"
            );
        }
        assert!(ranks.iter().all(|count| *count > 0), "{ranks:?}");
    }

    // A viewer who knows the top card keeps every rank where it is.
    for (root, clone, drake, _) in &roots {
        let mut root = root.clone();
        let top = *library(&root, 0).last().unwrap();
        let definition = root.game().state[top].retained_base().0;
        root.game_mut().state.players[0]
            .known_library
            .public
            .insert(0, definition);
        for seed in 0..8 {
            let mut sampled = root.clone();
            sampled.game_mut().determinize(PlayerId(1), seed).unwrap();
            let sampled_top = *library(&sampled, 0).last().unwrap();
            if top == *clone {
                // A Clone on top: the entrant, or another Clone beneath it.
                assert_eq!(sampled.game().state[sampled_top].name, "Clone");
            } else {
                assert_ne!(sampled_top, *clone);
                assert_eq!(
                    sampled.game().state[sampled_top].name,
                    root.game().state[*drake].name
                );
            }
        }
    }
}

/// Two Clones on top, either one selected, and the opponent knows the top
/// card is a Clone. That printing does not say which copy entered: both
/// roots look the same to the opponent, every sampled world keeps a Clone
/// on top, and the entrant that lay second is sampled on top too.
#[test]
fn cr_603_8_a_known_printing_does_not_say_which_copy_entered() {
    use crate::support::inspect::library;
    use managym::possible_worlds::viewer_observation;

    let roots = [0, 1].map(|pick| {
        let (mut s, clone, _, ogre) = inspected_pick_waits(["Clone", "Clone"], pick);
        let top = *library(&s, 0).last().unwrap();
        let definition = s.game().state[top].retained_base().0;
        s.game_mut().state.players[0]
            .known_library
            .public
            .insert(0, definition);
        (s, clone, ogre)
    });
    // The entrant is a different physical card in each root; beyond its
    // own identity the opponent sees the same thing, unseen counts included.
    let seen = |s: &Scenario| {
        let mut observation = viewer_observation(s.game(), PlayerId(1));
        observation["identity"]["viewer_state_hash"] = serde_json::Value::Null;
        observation["viewer_state"]["opponent_cards"][0]["id"] = serde_json::Value::Null;
        observation
    };
    assert_eq!(seen(&roots[0].0), seen(&roots[1].0));
    for (pick, (root, clone, ogre)) in roots.iter().enumerate() {
        let mut entrant_on_top = 0;
        for seed in 0..16 {
            let mut sampled = root.clone();
            sampled.game_mut().determinize(PlayerId(1), seed).unwrap();
            let top = *library(&sampled, 0).last().unwrap();
            assert_eq!(sampled.game().state[top].name, "Clone");
            entrant_on_top += usize::from(top == *clone);
            assert!(sampled.choose_target(Target::Permanent(*ogre)));
            settle(&mut sampled);
            assert!(permanent_of(&sampled, *clone).is_some());
        }
        assert!(entrant_on_top > 0, "pick {pick}");
    }
}

/// Two Clones on top, the top one continuously revealed by Garruk's Horde,
/// and the second one selected and waiting on its copy choice. The
/// opponent sees which physical Clone is on top (CR 401.5–6), so every
/// world it samples keeps that card there and its card rows unchanged; the
/// entrant still enters and the revealed Clone, the rest, goes to the
/// bottom (CR 614.12).
#[test]
fn cr_401_5_a_continuously_revealed_top_keeps_its_card_in_sampled_worlds() {
    use crate::support::inspect::library;
    use managym::agent::observation::Observation;

    let (root, entrant, revealed, ogre) =
        inspected_pick_waits_revealing(["Clone", "Clone"], 1, true);
    assert_eq!(library(&root, 0).last(), Some(&revealed));
    let rows = |s: &Scenario| {
        serde_json::to_value(Observation::for_player(s.game(), PlayerId(1)).opponent_cards).unwrap()
    };
    let public = rows(&root);
    for seed in 0..16 {
        let mut sampled = root.clone();
        sampled.game_mut().determinize(PlayerId(1), seed).unwrap();
        assert_eq!(library(&sampled, 0).last(), Some(&revealed), "seed {seed}");
        assert_eq!(rows(&sampled), public, "seed {seed}");
        assert!(sampled.choose_target(Target::Permanent(ogre)));
        settle(&mut sampled);
        assert!(permanent_of(&sampled, entrant).is_some());
        let bottom = library(&sampled, 0)[0];
        assert_eq!(
            sampled.game().state.card_of(bottom),
            root.game().state.card_of(revealed),
            "seed {seed}: the revealed Clone is the rest"
        );
    }
}

/// A pick waiting in a private look-and-select stays a pick of the resolving
/// spell's predicate in a world sampled by the other seat, including
/// predicates that compare with the spell itself ("with the same name").
fn sampled_pick_keeps_its_source_relative_predicate(same_name: bool) {
    use crate::support::{game::pin_top, inspect::hand};

    let namesake = CardPredicate::namesake();
    let (predicate, top) = if same_name {
        (namesake, "Day of Judgment")
    } else {
        let other = CardPredicate {
            none_of: vec![namesake],
            ..Default::default()
        };
        (other, "Gray Ogre")
    };
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
    let [first, _] = pin_top(&mut s, &[top, top])[..] else {
        unreachable!()
    };
    cast_effect(
        &mut s,
        Effect::LookAndSelect {
            random_order: true,
            reveal: false,
            to_battlefield: false,
            look: 2.into(),
            min_select: 0,
            max_select: 2,
            predicate,
            max_mana_value: None,
        },
        Vec::new(),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(
        &mut s,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == first),
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
    let mut fork = s.clone();
    fork.game_mut().determinize(PlayerId(1), 0).unwrap();
    for s in [&mut s, &mut fork] {
        choose(s, |action| matches!(action, Action::Decline { .. }));
        settle(s);
        let names: Vec<_> = hand(s, 0)
            .iter()
            .map(|card| s.game().state[*card].name.clone())
            .collect();
        assert_eq!(names.len(), 1, "{names:?}");
        assert_eq!(
            names[0] == "Day of Judgment",
            same_name,
            "the kept pick is still an eligible card: {names:?}"
        );
    }
}

#[test]
fn cr_603_8_a_sampled_pick_keeps_the_same_name_as_its_spell() {
    sampled_pick_keeps_its_source_relative_predicate(true);
}

#[test]
fn cr_603_8_a_sampled_pick_keeps_a_different_name_from_its_spell() {
    sampled_pick_keeps_its_source_relative_predicate(false);
}

/// A library pick remembered by a delayed ability keeps the comparison its
/// spell made ("with the same name as this spell", or not), after the
/// spell has left the stack, in an exact copy and in a world the opponent
/// samples.
fn remembered_pick_keeps_its_source_relative_predicate(same_name: bool) {
    use crate::support::{game::pin_top, inspect::hand};
    use managym::state::ability::{DelayedExpiry, DelayedFrequency};

    let namesake = CardPredicate::namesake();
    let (predicate, top) = if same_name {
        (namesake, "Day of Judgment")
    } else {
        let other = CardPredicate {
            none_of: vec![namesake],
            ..Default::default()
        };
        (other, "Gray Ogre")
    };
    let mut s = five_color_setup(&["Day of Judgment", "Gray Ogre"]);
    pin_top(&mut s, &[top, top]);
    cast_effect(
        &mut s,
        Effect::SelectCards {
            from: ObjectSelector::Zone(ZoneType::Library),
            predicate,
            max_mana_value: None,
            min: 1,
            max: 1.into(),
            if_declined: Vec::new(),
            effects: vec![Effect::CreateDelayedTrigger {
                event: DelayedEvent::EndStep { your_turn: true },
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                remember: Some(ObjectSelector::Selected),
                effects: vec![Effect::return_to_hand(ObjectSelector::Remembered)],
            }],
        },
        Vec::new(),
    );
    spend_colorless(&mut s);
    resolve_top(&mut s);
    choose(&mut s, |action| matches!(action, Action::SelectCard { .. }));
    settle(&mut s);
    let binding = &s.game().state.delayed_triggers[0].remembered[0];
    let selection = binding.selection.as_ref().unwrap();
    assert!(!selection.predicate.reads_source(), "{selection:?}");
    let mut exact = s.clone();
    let mut sampled = s.clone();
    sampled.game_mut().determinize(PlayerId(1), 0).unwrap();
    for s in [&mut s, &mut exact, &mut sampled] {
        s.advance_to_active_step(0, StepKind::End);
        settle(s);
        let names: Vec<_> = hand(s, 0)
            .iter()
            .map(|card| s.game().state[*card].name.clone())
            .collect();
        assert_eq!(names.len(), 1, "{names:?}");
        assert_eq!(names[0] == "Day of Judgment", same_name, "{names:?}");
    }
}

#[test]
fn cr_603_8_a_remembered_pick_keeps_the_same_name_as_its_spell() {
    remembered_pick_keeps_its_source_relative_predicate(true);
}

#[test]
fn cr_603_8_a_remembered_pick_keeps_a_different_name_from_its_spell() {
    remembered_pick_keeps_its_source_relative_predicate(false);
}

#[test]
fn cr_603_8_two_grants_from_one_effect_are_two_abilities() {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    let forest = move_to_hand(&mut s, "Forest");
    let source = card_of(&s, artifact);
    let grant = |cards: i32| {
        Modification::GrantTriggered(Box::new(Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                cards,
            )),
            effects: vec![
                Effect::DrawCards { count: 1.into() },
                Effect::Scry { count: 1 },
            ],
        }))
    };
    s.game_mut().state[source]
        .statics
        .push(StaticAbility::continuous(
            StaticScope::This,
            None,
            vec![grant(0), grant(1)],
        ));
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    assert_eq!(stacked_triggers(&s).len(), 1, "the empty-hand grant");
    resolve_top(&mut s);
    // The first grant's draw leaves one card in hand: the second grant is
    // its own ability and triggers while the first waits at Scry.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Scry);
    assert_eq!(stacked_triggers(&s).len(), 1);
    let waiting = &s.game().state.pending_triggers;
    assert_eq!(waiting.len(), 1);
    assert_eq!(waiting[0].source_ref(), Some(source));
    // The waiting line describes the grant that triggered, by its own event.
    let pending = s.game().decision_context(PlayerId(0)).unwrap().pending;
    let lines: Vec<_> = pending
        .iter()
        .filter(|line| line.starts_with("Triggered, waiting"))
        .collect();
    assert_eq!(lines.len(), 1, "{pending:#?}");
    assert!(!lines[0].contains("delayed ability"), "{pending:#?}");
    assert!(
        lines[0].contains("Sol Ring — When the number of cards in your hand = 1:"),
        "{pending:#?}"
    );
    let other = s.game().decision_context(PlayerId(1)).unwrap();
    assert!(other.pending.is_empty(), "{:#?}", other.pending);
    // The resolving grant on the stack is described by its own event too.
    let stacked: Vec<_> =
        managym::agent::observation::Observation::for_player(s.game(), PlayerId(1))
            .stack_objects
            .iter()
            .filter_map(|row| row.description.clone())
            .collect();
    assert_eq!(stacked.len(), 1, "{stacked:?}");
    assert!(
        stacked[0].contains("When the number of cards in your hand = 0:"),
        "{stacked:?}"
    );
    settle(&mut s);
    s.assert_zone_size(0, ZoneType::Hand, 2);
}

/// An empty-hand state trigger on player 0's Sol Ring with one required
/// creature target, after the last land in hand is played.
fn empty_hand_targeting_a_creature(once_each_turn: bool, creature: bool) -> Scenario {
    empty_hand_watchers(once_each_turn, creature, &[])
}

/// [`empty_hand_targeting_a_creature`] with more empty-hand abilities on the
/// same Sol Ring, one per program in `also`.
fn empty_hand_watchers(once_each_turn: bool, creature: bool, also: &[Vec<Effect>]) -> Scenario {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring", "Gray Ogre"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    if creature {
        s.force_permanent_on_battlefield(1, "Gray Ogre");
    }
    let forest = move_to_hand(&mut s, "Forest");
    let mut condition = TriggerCondition::State(Condition::compare(
        EffectValue::CardsInHand,
        CompareOp::Eq,
        0,
    ));
    if once_each_turn {
        condition = TriggerCondition::OnceEachTurn {
            condition: Box::new(condition),
        };
    }
    let source = card_of(&s, artifact);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition,
            effects: vec![Effect::TargetClause {
                requirement: TargetRequirement::one(TargetSpec::Creature),
                effects: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::Creature,
                ))],
            }],
        },
    );
    for effects in also {
        inject_ability(
            &mut s,
            source,
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::State(Condition::compare(
                    EffectValue::CardsInHand,
                    CompareOp::Eq,
                    0,
                )),
                effects: effects.clone(),
            },
        );
    }
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    s
}

#[test]
fn cr_104_4b_a_state_trigger_that_never_finds_a_target_is_a_mandatory_loop() {
    let s = empty_hand_targeting_a_creature(false, false);
    assert!(s.game().state.mandatory_loop_draw());
}

fn destroy_target_creature() -> Vec<Effect> {
    vec![Effect::TargetClause {
        requirement: TargetRequirement::one(TargetSpec::Creature),
        effects: vec![Effect::destroy(ObjectSelector::Target(
            TargetSpec::Creature,
        ))],
    }]
}

/// Two mandatory copies with no legal target are both removed whichever
/// order they are put in (CR 603.3d), so ordering them is no choice: the
/// repetition is a mandatory loop (CR 104.4b) without an ordering prompt.
#[test]
fn cr_104_4b_two_target_less_state_triggers_loop_whatever_their_order() {
    let s = empty_hand_watchers(false, false, &[destroy_target_creature()]);
    assert!(
        s.game().state.mandatory_loop_draw(),
        "{:?}",
        s.action_space().kind
    );
}

/// A round where one trigger can be put on the stack is not a loop.
#[test]
fn cr_603_3d_a_placeable_trigger_beside_a_target_less_one_is_stacked() {
    let s = empty_hand_watchers(true, false, &[vec![Effect::gain_life(1)]]);
    assert!(!s.game().is_game_over());
    assert_eq!(stacked_triggers(&s).len(), 1);
}

/// A modal trigger whose only mode destroys a target creature, or with
/// `also` as a second mode.
fn modal_destroy_target_creature(also: Option<Vec<Effect>>) -> Vec<Effect> {
    vec![Effect::TriggerModes {
        modes: std::iter::once(destroy_target_creature())
            .chain(also)
            .collect(),
        min: 0,
        up_to: None,
        unchosen: false,
    }]
}

/// Mandatory modal triggers with no mode that has a legal target are
/// removed as they would be put on the stack (CR 700.2a, 603.3d): ordering
/// them is no choice, so their repetition is a mandatory loop.
#[test]
fn cr_700_2a_modal_triggers_without_a_legal_mode_loop_whatever_their_order() {
    let s = empty_hand_watchers(
        false,
        false,
        &[
            modal_destroy_target_creature(None),
            modal_destroy_target_creature(None),
        ],
    );
    assert!(
        s.game().state.mandatory_loop_draw(),
        "{:?}",
        s.action_space().kind
    );
}

/// A modal trigger with one placeable mode keeps its choices.
#[test]
fn cr_700_2a_a_modal_trigger_with_a_placeable_mode_is_kept() {
    let s = empty_hand_watchers(
        false,
        false,
        &[modal_destroy_target_creature(Some(vec![
            Effect::gain_life(1),
        ]))],
    );
    assert!(!s.game().is_game_over());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Modal);
}

/// The nonactive player's unplaceable triggers are removed before their
/// own group is ordered, not only the active player's (CR 603.3b, 603.3d).
#[test]
fn cr_603_3d_the_nonactive_players_target_less_triggers_loop_without_an_order() {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring"]);
    let artifact = s.force_permanent_on_battlefield(1, "Sol Ring");
    let forest = move_to_hand(&mut s, "Forest");
    let source = card_of(&s, artifact);
    for _ in 0..2 {
        inject_ability(
            &mut s,
            source,
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::State(Condition::compare(
                    EffectValue::Objects {
                        of: Box::new(ObjectSelector::each(
                            Scope::Battlefield,
                            CardPredicate {
                                card_type: Some(CardType::Land),
                                ..Default::default()
                            },
                        )),
                        predicate: None,
                        in_zone: None,
                    },
                    CompareOp::Ge,
                    1,
                )),
                effects: destroy_target_creature(),
            },
        );
    }
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    assert!(
        s.game().state.mandatory_loop_draw(),
        "{:?}",
        s.action_space().kind
    );
}

/// "Counter target activated or triggered ability."
fn counter_target_ability() -> Vec<Effect> {
    vec![Effect::TargetClause {
        requirement: TargetRequirement::one(TargetSpec::Ability),
        effects: vec![Effect::CounterAbility {
            what: ObjectSelector::Target(TargetSpec::Ability),
        }],
    }]
}

/// Abilities that need an ability to target, with nothing on the stack and
/// nothing placeable to supply one, are removed whatever their order
/// (CR 603.3d): their repetition is a mandatory loop (CR 104.4b).
#[test]
fn cr_104_4b_triggers_that_can_only_target_each_other_loop_without_an_order() {
    let s = empty_hand_watchers(
        false,
        false,
        &[counter_target_ability(), counter_target_ability()],
    );
    assert!(
        s.game().state.mandatory_loop_draw(),
        "{:?}",
        s.action_space().kind
    );
}

/// A placeable ability can supply the target of one put on the stack after
/// it, so their order is a real choice, including the losing order.
#[test]
fn cr_603_3b_an_ability_that_can_target_a_placeable_one_keeps_the_order_choice() {
    let s = empty_hand_watchers(
        true,
        false,
        &[counter_target_ability(), vec![Effect::gain_life(1)]],
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
}

/// "Destroy two target creatures" with one creature on the battlefield
/// cannot be put on the stack (CR 115.5, 603.3d), so it offers no partial
/// target choice; its repetition is a mandatory loop (CR 104.4b).
#[test]
fn cr_603_3d_a_trigger_short_of_its_minimum_targets_offers_no_target() {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Sol Ring", "Gray Ogre"]);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let forest = move_to_hand(&mut s, "Forest");
    let source = card_of(&s, artifact);
    inject_ability(
        &mut s,
        source,
        Ability::Triggered {
            intervening_if: None,
            condition: TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                0,
            )),
            effects: vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 2,
                    max: 2,
                    ..TargetRequirement::one(TargetSpec::Creature)
                },
                effects: vec![Effect::destroy(ObjectSelector::Target(
                    TargetSpec::Creature,
                ))],
            }],
        },
    );
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    assert!(
        s.game().state.mandatory_loop_draw(),
        "{:?}",
        s.action_space().kind
    );
}

/// Once-each-turn empty-hand abilities on one Sol Ring, one per program in
/// `abilities`, with `creatures` on the opponent's battlefield; playing the
/// last land in hand triggers them all.
fn once_each_turn_empty_hand(creatures: &[&str], abilities: &[Vec<Effect>]) -> Scenario {
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut names = vec!["Sol Ring"];
    names.extend(creatures);
    names.dedup();
    let mut s = five_color_setup(&names);
    let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
    for creature in creatures {
        s.force_permanent_on_battlefield(1, creature);
    }
    let forest = move_to_hand(&mut s, "Forest");
    let source = card_of(&s, artifact);
    for effects in abilities {
        inject_ability(
            &mut s,
            source,
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::State(Condition::compare(
                        EffectValue::CardsInHand,
                        CompareOp::Eq,
                        0,
                    ))),
                },
                effects: effects.clone(),
            },
        );
    }
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    s
}

/// "Destroy up to `max` target creatures" (at least one), then
/// "counter target ability" under `relation`.
fn creatures_then_ability(
    max: usize,
    relation: Option<managym::state::ability::TargetRelation>,
) -> Vec<Effect> {
    vec![
        Effect::TargetClause {
            requirement: TargetRequirement {
                max,
                ..TargetRequirement::one(TargetSpec::Creature)
            },
            effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Creature,
            ))],
        },
        Effect::TargetClause {
            requirement: TargetRequirement {
                relation,
                ..TargetRequirement::one(TargetSpec::Ability)
            },
            effects: vec![Effect::CounterAbility {
                what: ObjectSelector::Target(TargetSpec::Ability),
            }],
        },
    ]
}

/// A later ability-target clause that must differ from the creature chosen
/// first still counts the life-gain ability as a possible target when
/// deciding whether the creature can be chosen (CR 603.3b): placing the
/// life gain first gives the second ability both targets, so the order is
/// a choice.
#[test]
fn cr_603_3b_a_distinct_ability_target_after_a_creature_keeps_the_order_choice() {
    use managym::state::ability::TargetRelation;

    let s = once_each_turn_empty_hand(
        &["Gray Ogre"],
        &[
            vec![Effect::gain_life(1)],
            creatures_then_ability(1, Some(TargetRelation::DistinctFromEarlier)),
        ],
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 2);
}

/// Two distinct ability targets cannot come from one other placeable
/// ability (CR 115.3, 603.3d), so that trigger is removed in every order and
/// the life gain is placed without an order choice.
#[test]
fn cr_603_3d_two_ability_targets_with_one_possible_ability_are_removed() {
    let s = once_each_turn_empty_hand(
        &[],
        &[
            vec![Effect::gain_life(1)],
            vec![Effect::TargetClause {
                requirement: TargetRequirement {
                    min: 2,
                    max: 2,
                    ..TargetRequirement::one(TargetSpec::Ability)
                },
                effects: vec![Effect::CounterAbility {
                    what: ObjectSelector::Target(TargetSpec::Ability),
                }],
            }],
        ],
    );
    assert_ne!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

/// A trigger that can never find its required ability target is removed
/// without trying every combination of its many creature targets first:
/// the check is over sets of targets, and an impossible independent clause
/// fails before any are chosen (CR 603.3d).
#[test]
fn cr_603_3d_an_impossible_clause_rejects_many_creature_targets_at_once() {
    let started = std::time::Instant::now();
    let mut creatures = ["Gray Ogre"; 8];
    creatures[4..].fill("Hill Giant");
    let s = once_each_turn_empty_hand(&creatures, &[creatures_then_ability(8, None)]);
    assert_eq!(s.game().state.stack_objects.len(), 0);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 4);
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn cr_603_8_a_once_each_turn_state_trigger_without_a_target_ends_placement() {
    let s = empty_hand_targeting_a_creature(true, false);
    assert!(!s.game().is_game_over());
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert!(s.game().state.stack_objects.is_empty());
}

#[test]
fn cr_603_8_a_state_trigger_with_a_legal_target_offers_it() {
    let mut s = empty_hand_targeting_a_creature(false, true);
    assert!(!s.game().is_game_over());
    // The ordinary target offer.
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    s.step_action(0);
    assert_eq!(stacked_triggers(&s).len(), 1);
}

/// An empty-hand state trigger on a graveyard Gray Ogre (CR 113.6k),
/// shaped by `wrap`, after the last land in hand is played.
fn graveyard_empty_hand_trigger(
    wrap: fn(TriggerCondition) -> TriggerCondition,
    effects: Vec<Effect>,
) -> (Scenario, ObjectId) {
    use crate::support::game::plant_in_graveyard;
    use managym::state::ability::{CompareOp, Condition, EffectValue};

    let mut s = five_color_setup(&["Gray Ogre"]);
    let ogre = plant_in_graveyard(&mut s, 0, "Gray Ogre");
    let forest = move_to_hand(&mut s, "Forest");
    inject_ability(
        &mut s,
        ogre,
        Ability::Triggered {
            intervening_if: None,
            condition: wrap(TriggerCondition::State(Condition::compare(
                EffectValue::CardsInHand,
                CompareOp::Eq,
                0,
            ))),
            effects,
        },
    );
    choose(
        &mut s,
        |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
    );
    let sources: Vec<_> = stacked_triggers(&s)
        .into_iter()
        .map(|(_, from)| from)
        .collect();
    assert_eq!(
        sources,
        [Some(ogre)],
        "one occurrence from the graveyard Ogre"
    );
    (s, ogre)
}

fn in_graveyard(condition: TriggerCondition) -> TriggerCondition {
    TriggerCondition::InGraveyard {
        condition: Box::new(condition),
    }
}

fn once_each_turn(condition: TriggerCondition) -> TriggerCondition {
    TriggerCondition::OnceEachTurn {
        condition: Box::new(condition),
    }
}

#[test]
fn cr_113_6k_a_graveyard_state_trigger_triggers_once() {
    let (mut s, _) = graveyard_empty_hand_trigger(
        in_graveyard,
        vec![Effect::gain_life(1), Effect::DrawCards { count: 1.into() }],
    );
    settle(&mut s);
    s.assert_life(0, 21);
    s.assert_zone_size(0, ZoneType::Hand, 1);
}

#[test]
fn cr_113_6k_a_once_each_turn_graveyard_state_trigger_in_either_nesting() {
    for wrap in [
        (|c| once_each_turn(in_graveyard(c))) as fn(TriggerCondition) -> TriggerCondition,
        |c| in_graveyard(once_each_turn(c)),
    ] {
        let (mut s, ogre) = graveyard_empty_hand_trigger(wrap, vec![Effect::gain_life(1)]);
        settle(&mut s);
        // The hand is still empty after it resolves, but the graveyard
        // Ogre's once-each-turn clock is spent.
        s.assert_zone_size(0, ZoneType::Hand, 0);
        assert_eq!(zone_of(&s, ogre), Some(ZoneType::Graveyard));
        assert!(s.game().state.stack_objects.is_empty());
        assert!(s.game().state.pending_triggers.is_empty());
        s.assert_life(0, 21);
    }
}

/// "Counter two target abilities": one clause of two distinct abilities.
fn counter_two_target_abilities() -> Vec<Effect> {
    vec![Effect::TargetClause {
        requirement: TargetRequirement {
            min: 2,
            max: 2,
            ..TargetRequirement::one(TargetSpec::Ability)
        },
        effects: vec![Effect::CounterAbility {
            what: ObjectSelector::Target(TargetSpec::Ability),
        }],
    }]
}

/// Choose the waiting trigger of the lowest ability index in an order
/// choice: the first of `once_each_turn_empty_hand`'s programs left.
fn order_first_injected(s: &mut Scenario) {
    let placement = s.game().state.trigger_placement.as_deref().unwrap();
    let first = placement
        .remaining
        .iter()
        .filter(|t| placement.in_current_group(t))
        .min_by_key(|t| t.ability_index)
        .unwrap()
        .id;
    choose(
        s,
        |action| matches!(action, Action::ChooseTrigger { trigger_id, .. } if *trigger_id == first),
    );
}

/// An ability that becomes placeable only after another of its group is
/// placed still counts toward a third's ability targets (CR 603.3b): life
/// gain A first, then B countering A, then C countering both is legal, so C
/// is kept and all three are offered in the order choice. Without B, C has
/// one possible target and is removed
/// (`cr_603_3d_two_ability_targets_with_one_possible_ability_are_removed`).
#[test]
fn cr_603_3b_an_ability_placeable_after_another_supplies_a_third() {
    let mut s = once_each_turn_empty_hand(
        &[],
        &[
            vec![Effect::gain_life(1)],
            counter_target_ability(),
            counter_two_target_abilities(),
        ],
    );
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    assert_eq!(s.action_space().actions.len(), 3);
    order_first_injected(&mut s);
    // B and C remain; B targets the stacked life gain.
    assert_eq!(s.action_space().kind, ActionSpaceKind::OrderTriggers);
    order_first_injected(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
    s.step_action(0);
    // C takes both stacked abilities.
    for _ in 0..2 {
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        s.step_action(0);
    }
    assert_eq!(stacked_triggers(&s).len(), 3);
}

/// "Destroy two target creatures, then up to one target Equipment attached
/// to one of them" as a required second clause: with the Equipment on the
/// Ogre, the pair {Ogre, Giant} is legal whichever creature is chosen first
/// (CR 115.5, 603.3d), so the ability is kept and offers both. With no
/// Equipment attached it is removed.
#[test]
fn cr_603_3d_an_attachment_clause_reads_the_completed_host_pair() {
    use managym::state::ability::TargetRelation;

    let effects = vec![
        Effect::TargetClause {
            requirement: TargetRequirement {
                min: 2,
                max: 2,
                ..TargetRequirement::one(TargetSpec::Creature)
            },
            effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Creature,
            ))],
        },
        Effect::TargetClause {
            requirement: TargetRequirement {
                relation: Some(TargetRelation::AttachedToEarlier(0)),
                ..TargetRequirement::one(TargetSpec::Permanent {
                    predicate: CardPredicate {
                        subtype: Some("Equipment".into()),
                        ..Default::default()
                    },
                })
            },
            effects: vec![Effect::destroy(ObjectSelector::Target(
                TargetSpec::Permanent {
                    predicate: CardPredicate {
                        subtype: Some("Equipment".into()),
                        ..Default::default()
                    },
                },
            ))],
        },
    ];
    for attached in [true, false] {
        use managym::state::ability::{CompareOp, Condition, EffectValue};

        let mut s = five_color_setup(&["Sol Ring", "Gray Ogre", "Hill Giant", "Trusty Boomerang"]);
        let artifact = s.force_permanent_on_battlefield(0, "Sol Ring");
        let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
        let giant = s.force_permanent_on_battlefield(1, "Hill Giant");
        let boomerang = s.force_permanent_on_battlefield(1, "Trusty Boomerang");
        if attached {
            let host = s.game().permanent_object(ogre);
            s.game_mut().state.permanents[boomerang]
                .as_mut()
                .unwrap()
                .attached_to = host;
        }
        let forest = move_to_hand(&mut s, "Forest");
        let source = card_of(&s, artifact);
        inject_ability(
            &mut s,
            source,
            Ability::Triggered {
                intervening_if: None,
                condition: TriggerCondition::OnceEachTurn {
                    condition: Box::new(TriggerCondition::State(Condition::compare(
                        EffectValue::CardsInHand,
                        CompareOp::Eq,
                        0,
                    ))),
                },
                effects: effects.clone(),
            },
        );
        choose(
            &mut s,
            |action| matches!(action, Action::PlayLand { object, .. } if *object == forest),
        );
        if !attached {
            assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
            assert!(s.game().state.stack_objects.is_empty());
            continue;
        }
        assert_eq!(s.action_space().kind, ActionSpaceKind::ChooseTarget);
        let mut offered: Vec<Target> = s
            .action_space()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ChooseTarget { target, .. } => Some(*target),
                _ => None,
            })
            .collect();
        offered.sort();
        let mut creatures = vec![Target::Permanent(ogre), Target::Permanent(giant)];
        creatures.sort();
        assert_eq!(offered, creatures);
        assert!(s.choose_target(Target::Permanent(giant)));
        assert!(s.choose_target(Target::Permanent(ogre)));
        assert!(s.choose_target(Target::Permanent(boomerang)));
        assert_eq!(stacked_triggers(&s).len(), 1);
    }
}
