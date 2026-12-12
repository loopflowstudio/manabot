//! Bounded CR 608.2b witnesses. Synthetic programs isolate resolution semantics;
//! they do not assert these combinations are reachable in an admitted deck.

use crate::state::ability::Actor;
use crate::state::ability::TriggerCondition;
use crate::state::ability::TriggerSubject;
use crate::state::ability::TurnStep;
use crate::state::card::TextSwap;
use crate::state::cost_modification::{CostModification, CostSubject};
use crate::state::permission::{PlayCost, PlayDuration, PlayFace, PlayKeyword, PlayTerms};
use crate::state::stack_object::TargetAnswers;

use std::collections::BTreeMap;

use sha2::{Digest, Sha256};

use crate::state::ability::DamageKind;
use crate::state::{
    ability::{CastFrom, CastWindow, PaymentCost},
    payment::How,
};
use crate::{
    agent::action::Action,
    cards::content_pack::default_content_pack,
    decision::Command,
    flow::{
        cast_permission::FaceDownViewer, event::GameEvent, game::Game, statics::Asker,
        turn::StepKind,
    },
    state::{
        ability::{
            AbilityKey, Aggregate, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect,
            EffectValue, ExileStop, InlineTrigger, LibraryEnd, ObjectClause, ObjectProperty,
            ObjectSelector, Program, TargetRequirement, TargetSpec, TriggerCarrier, ValueNeeds,
        },
        card::{
            ActivatedAbilityDefinition, CardType, EffectiveActivation, EntryScope, Keyword,
            Keywords,
        },
        effect::{CopyException, EffectDuration, Modification},
        game_object::{ObjectId, ObjectKind, PermanentId, PlayerId, Target},
        permanent::CounterKind,
        player::PlayerConfig,
        predicate::{CardPredicate, SourceRelation},
        stack_object::{ActivatedAbilityOnStack, StackObject, TriggeredAbilityOnStack},
        zone::ZoneType,
    },
};

#[derive(Clone, Copy, Debug)]
enum Entry {
    Spell,
    Activated,
    Triggered,
}
const ENTRIES: [Entry; 3] = [Entry::Spell, Entry::Activated, Entry::Triggered];

#[test]
fn this_selects_only_a_live_unphased_source_for_an_activation() {
    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    stack(
        &mut game,
        Entry::Activated,
        player,
        vec![Effect::exile(ObjectSelector::This)],
        vec![],
        vec![],
    );
    let source = game.state.stack_objects[0].source_object().unwrap();
    let mut phased = game.clone();
    phased.phase_out([phased.lookup_current_permanent(source).unwrap()]);
    phased.resolve_top_of_stack();
    assert_eq!(
        phased.state.zones.zone_of(source),
        Some(ZoneType::Battlefield)
    );

    let graveyard = game.move_object(source, ZoneType::Graveyard);
    game.resolve_top_of_stack();
    assert_eq!(
        game.state.zones.zone_of(graveyard),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn this_does_not_follow_the_activations_sacrifice_cost() {
    let mut game = preparation_position(&["Gray Ogre"]);
    let player = game.active_player();
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.permanent_object(source).unwrap();
    game.state[object].activated_abilities = vec![ActivatedAbilityDefinition {
        costs: vec![PaymentCost::source(How::Sacrificed)],
        effects: vec![Effect::exile(ObjectSelector::This)],
        ..Default::default()
    }];
    game.publish_action_space(game.priority_action_space(player));
    checked_command(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: source,
            ability_index: 0,
        },
    );
    assert_eq!(game.state.stack_objects.len(), 1);
    let graveyard = game.state.now(object);
    game.resolve_top_of_stack();
    assert_eq!(
        game.state.zones.zone_of(graveyard),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn death_batch_follows_departure_only_if_the_source_matched() {
    use crate::state::ability::{Ability, Per, TriggerCondition, TriggerSubject};

    for matches_source in [false, true] {
        let player = PlayerId(0);
        let (mut game, source, _) = fixture(player);
        let object = game.permanent_object(source).unwrap();
        let another = TriggerSubject::another(CardPredicate::creature());
        game.state[object].abilities = vec![Ability::Triggered {
            condition: TriggerCondition::Dies {
                subject: if matches_source {
                    TriggerSubject::ThisOr(Box::new(another))
                } else {
                    another
                },
                per: Per::Batch,
            },
            intervening_if: None,
            program: vec![Effect::exile(ObjectSelector::This)].into(),
        }];
        game.run_frame(super::EffectFrame::new(
            player,
            vec![Effect::destroy(ObjectSelector::each(
                ObjectClause::creature(),
            ))],
        ));
        assert!(game.flush_triggers().is_none());
        assert_eq!(game.state.stack_objects.len(), 1);
        game.resolve_top_of_stack();
        assert_eq!(
            game.state.zones.zone_of(game.state.now(object)),
            Some(if matches_source {
                ZoneType::Exile
            } else {
                ZoneType::Graveyard
            })
        );
    }
}

#[test]
fn this_or_dies_trigger_does_not_follow_departure_after_another_creature_dies() {
    use crate::state::ability::{Ability, TriggerCondition, TriggerSubject};

    let player = PlayerId(0);
    let (mut game, source, other) = fixture(player);
    let source = game.permanent_object(source).unwrap();
    let other = game.permanent_object(other).unwrap();
    game.state[source].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::ThisOr(Box::new(
            TriggerSubject::another(CardPredicate::creature()),
        ))),
        intervening_if: None,
        program: vec![Effect::return_to_hand(ObjectSelector::This)].into(),
    }];
    game.move_object(other, ZoneType::Graveyard);
    assert!(game.flush_triggers().is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
    let exile = game.move_object(source, ZoneType::Exile);
    game.resolve_top_of_stack();
    assert_eq!(game.state.zones.zone_of(exile), Some(ZoneType::Exile));
}

#[test]
fn delayed_whenever_can_follow_departure_but_end_step_cannot() {
    use crate::flow::trigger::{DelayedEffects, DelayedTrigger, DelayedTriggerEvent};
    use crate::state::{
        ability::{TriggerCondition, TriggerSubject},
        game_object::AbilitySource,
    };

    for follows_departure in [false, true] {
        let player = PlayerId(0);
        let (mut game, source, _) = fixture(player);
        let source = game.permanent_object(source).unwrap();
        game.add_delayed_trigger(DelayedTrigger {
            departed: None,
            source_identity: AbilitySource::exact(source),
            controller: player,
            event: if follows_departure {
                DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::dies(
                    TriggerSubject::This,
                )))
            } else {
                DelayedTriggerEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::End,
                    Actor::AnyPlayer,
                )))
            },
            effects: DelayedEffects::new(vec![Effect::exile(ObjectSelector::This)]),
            remembered: vec![],
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::Never,
            x: 0,
        });
        let graveyard = game.move_object(source, ZoneType::Graveyard);
        if !follows_departure {
            game.emit(GameEvent::StepStarted {
                step: StepKind::End,
            });
            game.process_game_events();
        }
        assert!(game.flush_triggers().is_none());
        assert_eq!(game.state.stack_objects.len(), 1);
        game.resolve_top_of_stack();
        assert_eq!(
            game.state.zones.zone_of(game.state.now(graveyard)),
            Some(if follows_departure {
                ZoneType::Exile
            } else {
                ZoneType::Graveyard
            }),
        );
    }
}

#[test]
fn reflexive_trigger_does_not_inherit_follows_departure() {
    use crate::state::ability::{Ability, TriggerCondition, TriggerSubject};

    let player = PlayerId(0);
    let (mut game, source, _) = fixture(player);
    let object = game.permanent_object(source).unwrap();
    let controller = game.state[object].owner;
    game.state[object].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::dies(TriggerSubject::This),
        intervening_if: None,
        program: vec![
            Effect::gain_life(ObjectSelector::This.count()),
            Effect::WhenYouDo {
                x: None,
                program: vec![Effect::exile(ObjectSelector::This)].into(),
            },
        ]
        .into(),
    }];
    let life = game.state.players[controller.0].life;
    let graveyard = game.move_object(object, ZoneType::Graveyard);
    assert!(game.flush_triggers().is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
    game.resolve_top_of_stack();
    assert_eq!(game.state.players[controller.0].life, life + 1);
    assert!(game.flush_triggers().is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
    game.resolve_top_of_stack();
    assert_eq!(
        game.state.zones.zone_of(graveyard),
        Some(ZoneType::Graveyard)
    );
}

#[test]
fn attached_death_trigger_follows_departure_for_auras_not_equipment() {
    use crate::state::ability::{Ability, TriggerCondition, TriggerSubject};

    for name in ["Angelic Destiny", "Goldvein Pick"] {
        let mut game = preparation_position(&[name, "Gray Ogre"]);
        let player = game.active_player();
        let attachment = game.scenario_force_battlefield(player, name, true).unwrap();
        let host = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        assert!(game.attach_permanent_to(attachment, host));
        let source = game.permanent_object(attachment).unwrap();
        game.state[source].abilities = vec![Ability::Triggered {
            condition: TriggerCondition::dies(TriggerSubject::Attached),
            intervening_if: None,
            program: vec![Effect::return_to_hand(ObjectSelector::This)].into(),
        }];
        let host = game.permanent_object(host).unwrap();
        if name == "Angelic Destiny" {
            game.run_frame(super::EffectFrame::new(
                player,
                vec![Effect::destroy(ObjectSelector::each(
                    ObjectClause::permanent(CardPredicate::default()),
                ))],
            ));
        } else {
            game.move_object(host, ZoneType::Graveyard);
        }
        assert!(game.flush_triggers().is_none());
        assert_eq!(game.state.stack_objects.len(), 1);
        if name == "Goldvein Pick" {
            game.move_object(source, ZoneType::Graveyard);
        }
        game.resolve_top_of_stack();
        assert_eq!(
            game.state.zones.zone_of(game.state.now(source)),
            Some(if name == "Angelic Destiny" {
                ZoneType::Hand
            } else {
                ZoneType::Graveyard
            }),
        );
    }
}

fn fixture(controller: PlayerId) -> (Game, PermanentId, PermanentId) {
    let deck = BTreeMap::from([
        ("Gray Ogre".into(), 12),
        ("Lightning Bolt".into(), 4),
        ("Mountain".into(), 24),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        608_2026,
        false,
    );
    game.keep_opening_hands();
    let opponent = PlayerId(1 - controller.0);
    let first = game
        .scenario_force_battlefield(opponent, "Gray Ogre", true)
        .unwrap();
    let second = game
        .scenario_force_battlefield(opponent, "Gray Ogre", true)
        .unwrap();
    (game, first, second)
}

#[test]
fn distinct_names_checks_the_retained_slots_and_ignores_missing_names() {
    use crate::state::ability::TargetsTogether::DistinctNames;

    let player = PlayerId(0);
    let (mut game, first, second) = fixture(player);
    let object = game.permanent_object(first).unwrap();
    let graveyard = game.move_object(object, ZoneType::Graveyard);
    let exile = game.move_object(graveyard, ZoneType::Exile);
    game.state[exile].name.clear();
    let departed = Target::Permanent(first);
    let live = Target::Permanent(second);
    let nameless = Target::ExiledCard(exile);
    let stale = Target::GraveyardCard(graveyard);
    let requirement = TargetRequirement {
        together: Some(DistinctNames),
        ..TargetRequirement::one(TargetSpec::creature())
    };

    for (prefix, candidate, legal) in [
        (vec![departed], live, false),
        (vec![departed, live], nameless, false),
        (vec![departed, nameless], stale, true),
        (vec![nameless, stale], live, true),
    ] {
        let chosen = prefix.iter().copied();
        let can_add = game.clause_target_filter(&requirement, player, 0, chosen.clone());
        assert_eq!(can_add(candidate), legal);
        assert_eq!(
            game.targets_hold_together(DistinctNames, chosen.chain([candidate])),
            legal
        );
    }
}

#[test]
fn departed_spell_is_shared_through_placement_copy_and_reflexive_resolution() {
    use crate::flow::trigger::TriggerPlacement;
    use crate::state::game_object::AbilitySource;
    use std::sync::Arc;

    let player = PlayerId(0);
    let (mut game, ogre, _) = fixture(player);
    let source = AbilitySource::exact(game.permanent_object(ogre).unwrap());
    stack(&mut game, Entry::Spell, player, vec![], vec![], vec![]);
    let spell = game.state.stack_objects[0].source_object().unwrap();
    let context = Some(Target::StackSpell(spell));
    let copy_program =
        || InlineTrigger::new(TriggerCarrier::Delayed, vec![Effect::CopyTriggeringObject]);
    for _ in 0..3 {
        game.enqueue_inline_trigger(source, player, copy_program(), context);
    }
    let placing = game.state.pending_triggers_mut().pop();
    let remaining = vec![game.state.pending_triggers_mut().pop().unwrap()];
    *game.state.trigger_placement_mut() = Some(Box::new(TriggerPlacement {
        remaining,
        placing,
        active: player,
        group: 0,
    }));
    game.enqueue_inline_trigger(source, player, copy_program(), None);
    stack(
        &mut game,
        Entry::Triggered,
        player,
        vec![Effect::WhenYouDo {
            x: None,
            program: vec![Effect::CopyTriggeringObject].into(),
        }],
        vec![],
        vec![],
    );
    let StackObject::TriggeredAbility(parent) = &mut game.state.stack_objects[1] else {
        unreachable!();
    };
    parent.context = context;
    let parent_id = parent.id;
    game.move_object(spell, ZoneType::Graveyard);

    let StackObject::TriggeredAbility(parent) = &game.state.stack_objects[0] else {
        unreachable!();
    };
    let copy = parent.departed.as_ref().unwrap();
    let placement = game.state.trigger_placement.as_ref().unwrap();
    for waiting in [
        &game.state.pending_triggers[0],
        &placement.remaining[0],
        placement.placing.as_ref().unwrap(),
    ] {
        assert!(Arc::ptr_eq(waiting.departed.as_ref().unwrap(), copy));
    }
    assert!(game.state.pending_triggers[1].departed.is_none());
    let copy = Arc::downgrade(copy);
    assert_eq!(copy.strong_count(), 4);

    let hash = game.state.deterministic_hash();
    let mut fork = game.clone();
    fork.state.pending_triggers[0].departed = None;
    assert_ne!(hash, fork.state.deterministic_hash());
    drop(fork);
    game.state.pending_triggers_mut().clear();
    game.state
        .trigger_placement_mut()
        .as_mut()
        .unwrap()
        .remaining
        .clear();
    assert!(game.flush_triggers().is_none());
    assert_eq!(copy.strong_count(), 2, "placement moves the snapshot");

    let Target::StackAbility(duplicate) = game
        .copy_stack_object(Target::StackAbility(parent_id), player, &[], None)
        .unwrap()
    else {
        unreachable!();
    };
    assert_eq!(
        copy.strong_count(),
        3,
        "an ability copy shares the snapshot"
    );
    game.counter_ability(parent_id, None);
    assert_eq!(copy.strong_count(), 2);
    game.resolve_top_of_stack();
    assert_eq!(
        copy.strong_count(),
        2,
        "the reflexive trigger replaces its parent as owner"
    );
    assert!(game
        .stack_index_of(Target::StackAbility(duplicate))
        .is_none());
    assert!(game.flush_triggers().is_none());
    game.resolve_top_of_stack();
    assert!(matches!(
        game.state.stack_objects.last(),
        Some(StackObject::Spell(_))
    ));
    assert_eq!(
        copy.strong_count(),
        1,
        "the last ordinary trigger still owns the snapshot"
    );
}

fn stack(
    game: &mut Game,
    entry: Entry,
    controller: PlayerId,
    mut effects: Vec<Effect>,
    targets: Vec<Target>,
    indices: Vec<usize>,
) {
    if matches!(entry, Entry::Spell) {
        let object_id = game
            .state
            .latest_objects()
            .find(|(_, object)| object.owner == controller && object.name == "Lightning Bolt")
            .unwrap()
            .0;
        // Lightning Bolt is only a vessel for the synthetic program.
        game.state[object_id].spell_effects = effects.into();
        game.push_spell_to_stack(
            game.latest_appearance(object_id).unwrap(),
            controller,
            TargetAnswers {
                chosen: targets,
                clauses: indices,
                divisions: Vec::new(),
            },
            Default::default(),
        )
        .unwrap();
        return;
    }
    let source = game
        .scenario_force_battlefield(controller, "Gray Ogre", true)
        .unwrap();
    let source_object = game.state.permanents[source].as_ref().unwrap().object;
    let source_ref = game.permanent_object(source).unwrap();
    let source_definition_id = game.state[source_object].definition_id;
    let id = game.state.id_gen.next_id();
    let object = match entry {
        Entry::Activated => {
            // Activated announcements currently expose one clause. Multi-clause
            // cases below use the spell/trigger paths that can announce them.
            assert_eq!(effects.len(), 1);
            game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
                effects: vec![effects.remove(0)],
                ..Default::default()
            }];
            StackObject::ActivatedAbility(ActivatedAbilityOnStack {
                copiable_ability: None,
                effects: game.state[source_object].activated_abilities[0]
                    .effects
                    .clone(),
                program: false,
                cant_be_copied: false,
                source_transforms: 0,
                inherited_from: None,
                id,
                controller,
                source_definition_id,
                source_object,
                ability_index: 0,
                answers: managym_state::stack_object::TargetAnswers {
                    chosen: targets,
                    clauses: Vec::new(),
                    divisions: Vec::new(),
                },
                attached: None,
                x: 0,
                loyalty_change: None,
                linked_set: None,
                acquired: None,
                paid: Default::default(),
            })
        }
        Entry::Triggered => StackObject::TriggeredAbility(TriggeredAbilityOnStack {
            follows_departure: false,
            inherited_from: None,
            source_face: Some(game.state[source_object].copiable_definition()),
            kicked: false,
            triggering_amount: 0,
            program: false,
            remembered: Vec::new(),
            source_transforms: 0,
            id,
            controller,
            source_identity: Some(crate::state::game_object::AbilitySource::new(
                source_object,
                Some(source_ref),
            )),
            source_lki: None,
            source_definition_id: Some(source_definition_id),
            ability_index: 0,
            answers: managym_state::stack_object::TargetAnswers {
                chosen: targets,
                clauses: indices,
                divisions: Vec::new(),
            },
            context: None,
            departed: None,
            player: None,
            chosen_modes: Vec::new(),
            inline: Some(Box::new(InlineTrigger::new(
                TriggerCarrier::Delayed,
                effects,
            ))),
            acquired: None,
            x: 0,
            spent: Default::default(),
        }),
        Entry::Spell => unreachable!(),
    };
    game.push_to_stack(object);
}

fn clause(spec: TargetSpec, effects: Vec<Effect>) -> Effect {
    Effect::TargetClause {
        requirement: Box::new(TargetRequirement::one(spec)),
        effects,
    }
}

fn damage() -> Effect {
    Effect::deal_damage(1, ObjectSelector::target(TargetSpec::creature()))
}

fn hexproof_keywords() -> Keywords {
    Keywords::of(&[Keyword::Hexproof])
}

/// Grant (or remove the grant of) hexproof until end of turn.
fn hexproof(game: &mut Game, id: PermanentId, value: bool) {
    let grant = Modification::AddKeywords(hexproof_keywords());
    let affected = game.affected_permanent(id).unwrap();
    if value {
        game.apply_continuous(
            None,
            PlayerId(0),
            [affected],
            grant,
            EffectDuration::EndOfTurn,
        );
    } else {
        game.state
            .effects
            .retain(|effect| effect.affected != affected || effect.modification != grant);
    }
}

fn pause() -> Effect {
    Effect::ChooseOne {
        options: vec![vec![], vec![Effect::gain_life(2)]],
    }
}

/// The v16 bytes keep the two names an activated ability's source had as a
/// row and an exact reference, both read from its one stored id.
#[test]
fn activated_ability_records_both_v16_source_projections_from_one_object() {
    let (mut game, _, _) = fixture(PlayerId(0));
    stack(
        &mut game,
        Entry::Activated,
        PlayerId(0),
        vec![Effect::gain_life(2)],
        Vec::new(),
        Vec::new(),
    );
    let Some(StackObject::ActivatedAbility(ability)) = game.state.stack_objects.last() else {
        panic!("activated ability on the stack");
    };
    let source = ability.source_object();
    let value = serde_json::to_value(ability).unwrap();
    assert_eq!(value["source_card"], serde_json::json!(source.slot()));
    assert_eq!(
        value["source_ref"],
        serde_json::json!({"entity": source.slot(), "incarnation": source.generation()})
    );
    let text = serde_json::to_string(ability).unwrap();
    let position = |key: &str| text.find(key).unwrap();
    assert!(position("\"source_card_registry_key\"") < position("\"source_card\""));
    assert!(position("\"source_card\"") < position("\"source_ref\""));
    assert!(position("\"source_ref\"") < position("\"ability_index\""));
}

#[test]
fn resolution_keeps_eligibility_after_hexproof_and_across_choice_clones() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for entry in ENTRIES {
            let (mut game, victim, _) = fixture(controller);
            stack(
                &mut game,
                entry,
                controller,
                vec![clause(
                    TargetSpec::creature(),
                    vec![
                        Effect::until_end_of_turn(
                            ObjectSelector::target(TargetSpec::creature()),
                            Modification::AddKeywords(hexproof_keywords()),
                        ),
                        pause(),
                        damage(),
                    ],
                )],
                vec![Target::Permanent(victim)],
                vec![0],
            );
            game.resolve_top_of_stack();
            assert!(game.characteristics(victim).keywords.has(Keyword::Hexproof));
            assert_eq!(game.state.permanents[victim].as_ref().unwrap().damage, 0);
            let space = game.suspended_decision_action_space().unwrap();
            let choice = space
                .actions
                .iter()
                .position(|a| matches!(a, Action::ChooseMode { mode: 0, .. }))
                .unwrap();
            game.publish_action_space(space);
            let captured = game.capture_decision(controller, 0).unwrap();
            let targets = &captured
                .frames
                .iter()
                .find(|f| f.kind == 5)
                .unwrap()
                .targets;
            assert_eq!(targets[0].legal_at_resolution_start, Some(true));
            assert!(game
                .continuation_frames(PlayerId(1 - controller.0))
                .iter()
                .all(|f| f.kind <= 3));
            let mut fork = game.clone();
            assert_eq!(
                fork.capture_decision(controller, 0).unwrap().digest,
                captured.digest
            );
            let before = game.state.deterministic_hash();
            let root = game.clone();
            game.step(choice).unwrap();
            assert_eq!(
                game.state.permanents[victim].as_ref().unwrap().damage,
                1,
                "{entry:?}"
            );
            assert!(game.state.suspended_decision.is_none());
            let after = game.state.deterministic_hash();
            fork.step(choice).unwrap();
            assert_eq!(fork.state.deterministic_hash(), after);
            assert_eq!(
                root.capture_decision(controller, 0).unwrap().digest,
                captured.digest
            );
            assert_eq!(root.state.deterministic_hash(), before);
        }
    }
}

#[test]
fn resolution_all_invalid_suppresses_every_effect_but_mixed_slots_remain_fixed() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for entry in ENTRIES {
            for all_invalid in [false, true] {
                let (mut game, first, second) = fixture(controller);
                stack(
                    &mut game,
                    entry,
                    controller,
                    vec![Effect::TargetClause {
                        requirement: Box::new(TargetRequirement::up_to(2, TargetSpec::creature())),
                        effects: vec![
                            pause(),
                            Effect::ForEachTarget {
                                effects: vec![damage()],
                            },
                            Effect::gain_life(7),
                        ],
                    }],
                    vec![Target::Permanent(first), Target::Permanent(second)],
                    vec![0, 0],
                );
                hexproof(&mut game, first, true);
                hexproof(&mut game, second, all_invalid);
                game.resolve_top_of_stack();
                if !all_invalid {
                    // Becoming legal after entry cannot revive an illegal slot.
                    hexproof(&mut game, first, false);
                    game.execute_decision_action(&Action::ChooseMode {
                        player: controller,
                        mode: 0,
                    })
                    .unwrap();
                }
                assert!(game.state.suspended_decision.is_none());
                assert!(game.state.stack_objects.is_empty());
                assert_eq!(game.state.permanents[first].as_ref().unwrap().damage, 0);
                assert_eq!(
                    game.state.permanents[second].as_ref().unwrap().damage,
                    i32::from(!all_invalid)
                );
                assert_eq!(
                    game.state.players[controller.0].life,
                    if all_invalid { 20 } else { 27 }
                );
            }
        }
    }
}

#[test]
fn resolution_same_object_can_be_illegal_for_only_one_clause() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for entry in [Entry::Spell, Entry::Triggered] {
            let (mut game, victim, _) = fixture(controller);
            let owner = PlayerId(1 - controller.0);
            stack(
                &mut game,
                entry,
                controller,
                vec![
                    clause(TargetSpec::creature_opponent_controls(), vec![damage()]),
                    clause(
                        TargetSpec::creature(),
                        vec![Effect::put_counters(
                            ObjectSelector::target(TargetSpec::creature()),
                            CounterKind::PlusOnePlusOne,
                            2,
                        )],
                    ),
                ],
                vec![Target::Permanent(victim); 2],
                vec![0, 1],
            );
            // A response changes control: the same physical target remains legal
            // for the unrestricted clause. Outcome is specified independently.
            game.state.permanents[victim].as_mut().unwrap().controller = controller;
            game.resolve_top_of_stack();
            let permanent = game.state.permanents[victim].as_ref().unwrap();
            assert_eq!(permanent.damage, 0);
            assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 2);
            assert_eq!(game.state[permanent.object].owner, owner);
        }
    }
}

#[test]
fn resolution_characteristics_changed_by_earlier_instruction_do_not_retarget() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for entry in ENTRIES {
            let (mut game, _, _) = fixture(controller);
            let land = game
                .scenario_force_battlefield(controller, "Mountain", true)
                .unwrap();
            let spec = TargetSpec::permanent_you_control(CardPredicate::noncreature());
            stack(
                &mut game,
                entry,
                controller,
                vec![clause(
                    spec.clone(),
                    vec![
                        Effect::Earthbend {
                            count: EffectValue::Fixed(1),
                            what: ObjectSelector::target(spec.clone()),
                        },
                        Effect::put_counters(
                            ObjectSelector::target(spec),
                            CounterKind::PlusOnePlusOne,
                            2,
                        ),
                    ],
                )],
                vec![Target::Permanent(land)],
                vec![0],
            );
            game.resolve_top_of_stack();
            let characteristics = game.characteristics(land);
            assert!(characteristics.is_animated);
            assert!(characteristics.is_creature());
            assert_eq!(characteristics.pt(), (3, 3));
            assert!(characteristics.keywords.has(Keyword::Haste));
            let permanent = game.state.permanents[land].as_ref().unwrap();
            assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 3);
        }
    }
}

#[test]
fn resolution_zero_optional_targets_and_untargeted_effects_resolve() {
    use crate::state::ability::Condition;

    for controller in [PlayerId(0), PlayerId(1)] {
        for entry in ENTRIES {
            for targeted in [false, true] {
                let (mut game, _, _) = fixture(controller);
                let effects = vec![if targeted {
                    Effect::TargetClause {
                        requirement: Box::new(TargetRequirement::up_to(1, TargetSpec::creature())),
                        effects: vec![
                            damage(),
                            Effect::If {
                                condition: Box::new(Condition::AllTargetsLegal),
                                then: vec![Effect::gain_life(1)],
                                otherwise: vec![Effect::gain_life(7)],
                            },
                        ],
                    }
                } else {
                    Effect::gain_life(7)
                }];
                stack(&mut game, entry, controller, effects, vec![], vec![]);
                game.resolve_top_of_stack();
                assert_eq!(game.state.players[controller.0].life, 27);
                assert!(game.state.stack_objects.is_empty());
            }
        }
    }
}

#[test]
fn resolution_does_not_follow_departed_permanent_or_graveyard_incarnation() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for entry in ENTRIES {
            let (mut game, victim, _) = fixture(controller);
            let object_id = game.state.permanents[victim].as_ref().unwrap().object;
            stack(
                &mut game,
                entry,
                controller,
                vec![clause(
                    TargetSpec::creature(),
                    vec![
                        Effect::return_to_hand(ObjectSelector::target(TargetSpec::creature())),
                        pause(),
                        damage(),
                    ],
                )],
                vec![Target::Permanent(victim)],
                vec![0],
            );
            game.resolve_top_of_stack();
            assert_eq!(
                game.state.zones.zone_of(game.state.now(object_id)),
                Some(ZoneType::Hand)
            );
            // The first instruction moved the original object. A synthetic
            // reentry during the choice must not let the suffix find the card.
            let object_id = game.move_object(game.state.now(object_id), ZoneType::Battlefield);
            let replacement = game.state.permanent_of(object_id).unwrap();
            assert_ne!(victim, replacement);
            let space = game.suspended_decision_action_space().unwrap();
            game.publish_action_space(space);
            let frames = game.continuation_frames(controller);
            let slot = &frames.iter().find(|f| f.kind == 5).unwrap().targets[0];
            assert_eq!(slot.legal_at_resolution_start, Some(true));
            assert_eq!(slot.reference.object, None);
            game.execute_decision_action(&Action::ChooseMode {
                player: controller,
                mode: 0,
            })
            .unwrap();
            assert_eq!(
                game.state.permanents[replacement].as_ref().unwrap().damage,
                0
            );

            let (mut game, _, _) = fixture(controller);
            let object_id = game
                .state
                .latest_objects()
                .find(|(_, c)| c.owner == controller && c.name == "Mountain")
                .unwrap()
                .0;
            let object_id = game.move_object(object_id, ZoneType::Graveyard);
            let original = game.state.now(object_id);
            let spec = TargetSpec::graveyard_card_you_own(CardPredicate::default());
            stack(
                &mut game,
                entry,
                controller,
                vec![clause(
                    spec.clone(),
                    vec![
                        Effect::return_to_hand(ObjectSelector::target(spec.clone())),
                        pause(),
                        Effect::return_to_hand(ObjectSelector::target(spec)),
                    ],
                )],
                vec![Target::GraveyardCard(original)],
                vec![0],
            );
            game.resolve_top_of_stack();
            assert_eq!(
                game.state.zones.zone_of(game.state.now(object_id)),
                Some(ZoneType::Hand)
            );
            let object_id = game.move_object(game.state.now(object_id), ZoneType::Graveyard);
            assert_ne!(game.state.live(object_id), Some(original));
            let space = game.suspended_decision_action_space().unwrap();
            game.publish_action_space(space);
            let frames = game.continuation_frames(controller);
            let slot = &frames.iter().find(|f| f.kind == 5).unwrap().targets[0];
            assert_eq!(slot.legal_at_resolution_start, Some(true));
            assert_eq!(slot.reference.object, None);
            game.execute_decision_action(&Action::ChooseMode {
                player: controller,
                mode: 0,
            })
            .unwrap();
            assert_eq!(
                game.state.zones.zone_of(game.state.now(object_id)),
                Some(ZoneType::Graveyard)
            );
        }
    }
}

#[test]
fn resolution_positional_power_damage_never_substitutes_an_illegal_victim() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for invalid_victim in [false, true] {
            let (mut game, victim, _) = fixture(controller);
            let attacker = game
                .scenario_force_battlefield(controller, "Gray Ogre", true)
                .unwrap();
            // This is the existing Allies at Last instruction, with its explicit
            // two-clause targeting contract and untargeted suffix for observation.
            stack(
                &mut game,
                Entry::Spell,
                controller,
                vec![
                    Effect::DealDamage {
                        amount: ObjectSelector::Affected
                            .property(ObjectProperty::Power, Aggregate::Sum),
                        what: ObjectSelector::ClauseTarget(1),
                        by: Some(ObjectSelector::ClauseTarget(0)),
                    },
                    Effect::gain_life(7),
                ],
                vec![Target::Permanent(attacker), Target::Permanent(victim)],
                vec![0, 1],
            );
            let spell_card = match game.state.stack_objects.last().unwrap() {
                StackObject::Spell(spell) => spell.object,
                _ => unreachable!(),
            };
            let declared = [
                TargetRequirement::up_to(2, TargetSpec::creature_you_control()),
                TargetRequirement::one(TargetSpec::creature_opponent_controls()),
            ];
            game.state[spell_card]
                .spell_effects
                .effects_mut()
                .unwrap()
                .splice(0..0, declared.map(Effect::declare_target));
            hexproof(&mut game, victim, invalid_victim);
            if !invalid_victim {
                game.state.permanents[attacker].as_mut().unwrap().controller =
                    PlayerId(1 - controller.0);
            }
            game.resolve_top_of_stack();
            assert_eq!(game.state.permanents[victim].as_ref().unwrap().damage, 0);
            assert_eq!(game.state.permanents[attacker].as_ref().unwrap().damage, 0);
            assert_eq!(game.state.players[controller.0].life, 27);
        }
    }
}

/// Identical present characteristics cannot reconstruct an earlier eligibility check.
/// Exported captures are portable evidence for the Python text/reference encoder proof.
#[test]
fn resolution_eligibility_distinguishes_identical_present_observations() {
    use crate::agent::{
        observation::Observation, observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    };
    let mut evidence = Vec::new();
    for controller in [PlayerId(0), PlayerId(1)] {
        let mut observations = Vec::new();
        for legal in [true, false] {
            let (mut game, first, second) = fixture(controller);
            stack(
                &mut game,
                Entry::Spell,
                controller,
                vec![
                    clause(
                        TargetSpec::creature(),
                        vec![Effect::until_end_of_turn(
                            ObjectSelector::target(TargetSpec::creature()),
                            Modification::AddKeywords(hexproof_keywords()),
                        )],
                    ),
                    clause(TargetSpec::creature(), vec![pause(), damage()]),
                ],
                vec![Target::Permanent(first), Target::Permanent(second)],
                vec![0, 1],
            );
            if !legal {
                // The first target gains the same hexproof record in response,
                // so the present state matches the legal case's after its
                // grant resolves.
                let Some(StackObject::Spell(spell)) = game.state.stack_objects.last() else {
                    unreachable!()
                };
                let bolt = spell.object;
                let affected = game.affected_permanent(first).unwrap();
                game.apply_continuous(
                    Some(bolt),
                    controller,
                    [affected],
                    Modification::AddKeywords(hexproof_keywords()),
                    EffectDuration::EndOfTurn,
                );
            }
            // Public stack targets have not been evaluated yet.
            assert!(game
                .continuation_frames(controller)
                .iter()
                .flat_map(|f| &f.targets)
                .all(|t| t.legal_at_resolution_start.is_none()));
            game.resolve_top_of_stack();
            let space = game.suspended_decision_action_space().unwrap();
            game.publish_action_space(space);
            let obs = Observation::for_player(&game, controller);
            let frame = obs.continuation.iter().find(|f| f.kind == 5).unwrap();
            assert_eq!(
                frame
                    .targets
                    .iter()
                    .map(|t| (t.clause, t.legal_at_resolution_start))
                    .collect::<Vec<_>>(),
                vec![(0, Some(legal)), (1, Some(true))]
            );
            let capture = game.capture_decision(controller, 0).unwrap();
            let other = game.continuation_frames(PlayerId(1 - controller.0));
            assert!(other.iter().all(|f| f.kind <= 3));
            let native = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
            let target_rows = native
                .rows("relations")
                .into_iter()
                .filter(|r| r[0] == 2.0 && r[3] == 5.0)
                .collect::<Vec<_>>();
            assert_eq!(target_rows.len(), 2);
            assert_eq!(target_rows[0][32], if legal { 1.0 } else { 2.0 });
            assert_eq!(target_rows[1][32], 1.0);
            evidence
                .push(serde_json::json!({"legal": legal, "capture": capture, "relations": native.cells("relations")}));
            observations.push(obs.to_json());
        }
        assert_eq!(observations[0], observations[1]);
    }
    if let Ok(path) = std::env::var("RESOLUTION_ELIGIBILITY_EVIDENCE") {
        std::fs::write(path, serde_json::to_string_pretty(&evidence).unwrap()).unwrap();
    }
}

/// Effect::Counter reaches an ability only as the clause's chosen target:
/// given one as a trigger context, it leaves the ability on the stack.
#[test]
fn counter_spell_cannot_affect_an_ability() {
    let (mut game, first, _) = fixture(PlayerId(0));
    stack(
        &mut game,
        Entry::Activated,
        PlayerId(1),
        vec![damage()],
        vec![Target::Permanent(first)],
        vec![0],
    );
    let ability = game.state.stack_objects[0].id();
    let source = game
        .scenario_force_battlefield(PlayerId(0), "Gray Ogre", true)
        .unwrap();
    let source_object = game.state.permanents[source].as_ref().unwrap().object;
    let id = game.state.id_gen.next_id();
    game.push_to_stack(StackObject::TriggeredAbility(TriggeredAbilityOnStack {
        follows_departure: false,
        inherited_from: None,
        source_face: Some(game.state[source_object].copiable_definition()),
        kicked: false,
        triggering_amount: 0,
        program: false,
        remembered: Vec::new(),
        source_transforms: 0,
        id,
        controller: PlayerId(0),
        source_identity: Some(crate::state::game_object::AbilitySource::new(
            source_object,
            game.permanent_object(source),
        )),
        source_lki: None,
        source_definition_id: Some(game.state[source_object].definition_id),
        ability_index: 0,
        answers: Default::default(),
        context: Some(Target::StackAbility(ability)),
        departed: None,
        player: None,
        chosen_modes: Vec::new(),
        inline: Some(Box::new(InlineTrigger::new(
            TriggerCarrier::Delayed,
            vec![Effect::Counter {
                what: ObjectSelector::target(TargetSpec::spell()),
                exile_if: None,
            }],
        ))),
        acquired: None,
        x: 0,
        spent: Default::default(),
    }));
    game.resolve_top_of_stack();
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(game.state.stack_objects[0].id(), ability);
}

/// Effect::Counter removes a targeted ability from the stack and
/// announces GameEvent::AbilityCountered; it offers no spell as a target.
#[test]
fn counter_ability_counters_an_ability_and_cannot_target_a_spell() {
    let (mut game, first, _) = fixture(PlayerId(0));
    stack(
        &mut game,
        Entry::Activated,
        PlayerId(1),
        vec![damage()],
        vec![Target::Permanent(first)],
        vec![0],
    );
    let ability = game.state.stack_objects[0].id();
    let spec = TargetSpec::ability();
    assert_eq!(
        game.legal_targets_for_spec(&spec, PlayerId(0)),
        vec![Target::StackAbility(ability)]
    );
    stack(
        &mut game,
        Entry::Spell,
        PlayerId(0),
        vec![Effect::Counter {
            what: ObjectSelector::target(spec.clone()),
            exile_if: None,
        }],
        vec![Target::StackAbility(ability)],
        vec![0],
    );
    let Some(StackObject::Spell(counter)) = game.state.stack_objects.last() else {
        panic!("the counter is a spell");
    };
    let counter = counter.object;
    assert!(!game.test_target_is_legal(Target::StackSpell(counter), &spec, PlayerId(0)));
    assert!(!game
        .legal_targets_for_spec(&spec, PlayerId(0))
        .contains(&Target::StackSpell(counter)));
    game.drain_events();
    game.resolve_top_of_stack();
    assert!(game.state.stack_objects.is_empty());
    assert!(game.drain_events().iter().any(|event| matches!(
        event,
        crate::flow::event::GameEvent::AbilityCountered { ability: countered, controller: PlayerId(1), by: Some(by), .. }
            if *countered == ability && *by == counter
    )));
}

#[test]
fn counter_uses_every_legal_slot_in_the_named_clause() {
    let (mut game, first, _) = fixture(PlayerId(0));
    for entry in [
        Entry::Activated,
        Entry::Triggered,
        Entry::Triggered,
        Entry::Spell,
    ] {
        stack(
            &mut game,
            entry,
            PlayerId(1),
            vec![damage()],
            vec![Target::Permanent(first)],
            vec![0],
        );
    }
    let targets: Vec<_> = game
        .state
        .stack_objects
        .iter()
        .map(StackObject::as_target)
        .collect();
    let [unselected_clause, first_ability, second_ability, spell] = targets[..] else {
        unreachable!();
    };
    let spec = TargetSpec::spell_or_ability();
    stack(
        &mut game,
        Entry::Spell,
        PlayerId(0),
        vec![
            clause(spec.clone(), vec![]),
            Effect::TargetClause {
                requirement: Box::new(TargetRequirement::up_to(3, spec)),
                effects: vec![Effect::Counter {
                    what: ObjectSelector::ClauseTarget(1),
                    exile_if: None,
                }],
            },
        ],
        vec![unselected_clause, spell, first_ability, second_ability],
        vec![0, 1, 1, 1],
    );
    game.resolve_top_of_stack();
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(game.state.stack_objects[0].as_target(), unselected_clause);
}

/// Two chosen stack targets in one clause: a single-object effect picks neither.
#[test]
fn single_stack_object_effects_do_nothing_on_several_targets() {
    let effects: [fn(ObjectSelector) -> Effect; 3] = [
        |what| Effect::CounterUnlessPays {
            what,
            cost: Box::new(PaymentCost::Mana(crate::state::mana::ManaCost::parse(
                "{1}",
            ))),
            x: None,
            exile_if: None,
            if_paid: Vec::new(),
        },
        |what| Effect::CopySpell {
            what,
            exceptions: Vec::new(),
            targets: crate::state::ability::CopyTargets::MayChooseNew,
        },
        |what| Effect::ChangeTarget {
            what,
            may_keep: false,
        },
    ];
    for build in effects {
        let (mut game, first, _) = fixture(PlayerId(0));
        for _ in 0..2 {
            stack(
                &mut game,
                Entry::Triggered,
                PlayerId(1),
                vec![damage()],
                vec![Target::Permanent(first)],
                vec![0],
            );
        }
        let both: Vec<_> = game
            .state
            .stack_objects
            .iter()
            .map(StackObject::as_target)
            .collect();
        let spec = TargetSpec::spell_or_ability();
        stack(
            &mut game,
            Entry::Spell,
            PlayerId(0),
            vec![
                clause(spec.clone(), vec![]),
                Effect::TargetClause {
                    requirement: Box::new(TargetRequirement::up_to(2, spec)),
                    effects: vec![build(ObjectSelector::ClauseTarget(1))],
                },
            ],
            [both[0], both[0], both[1]].to_vec(),
            vec![0, 1, 1],
        );
        game.resolve_top_of_stack();
        assert!(game.state.suspended_decision.is_none());
        let after: Vec<_> = game
            .state
            .stack_objects
            .iter()
            .map(StackObject::as_target)
            .collect();
        assert_eq!(after, both);
    }
}

/// A triggering ability on the stack is countered by `Counter { Triggering }`.
#[test]
fn counter_counters_a_triggering_stack_ability() {
    let (mut game, first, _) = fixture(PlayerId(0));
    stack(
        &mut game,
        Entry::Activated,
        PlayerId(1),
        vec![damage()],
        vec![Target::Permanent(first)],
        vec![0],
    );
    let ability = game.state.stack_objects[0].as_target();
    stack(
        &mut game,
        Entry::Triggered,
        PlayerId(0),
        vec![Effect::Counter {
            what: ObjectSelector::Triggering,
            exile_if: None,
        }],
        Vec::new(),
        Vec::new(),
    );
    let Some(StackObject::TriggeredAbility(trigger)) = game.state.stack_objects.last_mut() else {
        panic!("the trigger is on the stack");
    };
    trigger.context = Some(ability);
    game.resolve_top_of_stack();
    assert!(game.state.stack_objects.is_empty());
}

/// A declined optional spell target does nothing: it never falls back to the triggering spell.
#[test]
fn counter_unless_pays_with_a_declined_target_ignores_the_triggering_spell() {
    let (mut game, first, _) = fixture(PlayerId(0));
    stack(
        &mut game,
        Entry::Spell,
        PlayerId(1),
        vec![damage()],
        vec![Target::Permanent(first)],
        vec![0],
    );
    let spell = game.state.stack_objects[0].as_target();
    let spec = TargetSpec::spell();
    stack(
        &mut game,
        Entry::Triggered,
        PlayerId(0),
        vec![Effect::TargetClause {
            requirement: Box::new(TargetRequirement::up_to(1, spec.clone())),
            effects: vec![Effect::CounterUnlessPays {
                what: ObjectSelector::target(spec),
                cost: Box::new(PaymentCost::Mana(crate::state::mana::ManaCost::parse(
                    "{1}",
                ))),
                x: None,
                exile_if: None,
                if_paid: Vec::new(),
            }],
        }],
        Vec::new(),
        Vec::new(),
    );
    let Some(StackObject::TriggeredAbility(trigger)) = game.state.stack_objects.last_mut() else {
        panic!("the trigger is on the stack");
    };
    trigger.context = Some(spell);
    game.resolve_top_of_stack();
    assert!(game.state.suspended_decision.is_none());
    assert_eq!(game.state.stack_objects.len(), 1);
    assert_eq!(game.state.stack_objects[0].as_target(), spell);
}

/// `ClauseTarget(1)` retargets clause 1's stack object, not clause 0's.
#[test]
fn change_target_acts_on_the_named_clause() {
    use crate::flow::{decision::Decision, retarget::Retargeted};
    let (mut game, first, _) = fixture(PlayerId(0));
    for _ in 0..2 {
        stack(
            &mut game,
            Entry::Triggered,
            PlayerId(1),
            vec![damage()],
            vec![Target::Permanent(first)],
            vec![0],
        );
    }
    let [zero, one] = [0, 1].map(|i| game.state.stack_objects[i].as_target());
    let spec = TargetSpec::spell_or_ability();
    stack(
        &mut game,
        Entry::Spell,
        PlayerId(0),
        vec![
            clause(spec.clone(), vec![]),
            Effect::TargetClause {
                requirement: Box::new(TargetRequirement::one(spec)),
                effects: vec![Effect::ChangeTarget {
                    what: ObjectSelector::ClauseTarget(1),
                    may_keep: false,
                }],
            },
        ],
        vec![zero, one],
        vec![0, 1],
    );
    game.resolve_top_of_stack();
    let suspended = game
        .state
        .suspended_decision
        .as_ref()
        .expect("retarget offered");
    let Decision::Retarget { object, .. } = &suspended.decision else {
        panic!("expected retarget, got {:?}", suspended.decision);
    };
    assert_eq!(*object, Retargeted::Stack(one));
}

#[test]
fn except_target_excludes_the_whole_active_legal_clause_only() {
    use crate::state::ability::Except;
    let player = PlayerId(0);
    let (mut game, first, second) = fixture(player);
    let protected = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let other_clause = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let spec = TargetSpec::creature();
    stack(
        &mut game,
        Entry::Spell,
        player,
        vec![
            clause(spec.clone(), vec![]),
            Effect::TargetClause {
                requirement: Box::new(TargetRequirement::up_to(3, spec)),
                effects: vec![Effect::deal_damage(
                    1,
                    ObjectSelector::Each {
                        clause: Box::new(ObjectClause::creature()),
                        controller: None,
                        except: Some(Except::Target),
                        max_mana_value: None,
                        exact_mana_value: None,
                        max_toughness: None,
                    },
                )],
            },
        ],
        [other_clause, first, protected, second]
            .map(Target::Permanent)
            .to_vec(),
        vec![0, 1, 1, 1],
    );
    hexproof(&mut game, protected, true);
    game.resolve_top_of_stack();
    assert_eq!(
        [first, second, protected, other_clause]
            .map(|id| game.state.permanents[id].as_ref().unwrap().damage),
        [0, 0, 1, 1],
    );
}

/// A spell target spec offers no ability: none is legal for `TargetSpec::spell()`.
#[test]
fn counter_spell_cannot_target_an_ability() {
    let (mut game, first, _) = fixture(PlayerId(0));
    stack(
        &mut game,
        Entry::Triggered,
        PlayerId(1),
        vec![damage()],
        vec![Target::Permanent(first)],
        vec![0],
    );
    let ability = game.state.stack_objects[0].id();
    assert!(game
        .legal_targets_for_spec(&TargetSpec::spell(), PlayerId(0))
        .is_empty());
    assert!(!game.test_target_is_legal(
        Target::StackAbility(ability),
        &TargetSpec::spell(),
        PlayerId(0)
    ));
}

#[test]
fn spell_and_ability_target_offers_share_newest_first_order() {
    let (mut game, first, _) = fixture(PlayerId(0));
    let target = Target::Permanent(first);
    for (entry, player) in [
        (Entry::Spell, PlayerId(0)),
        (Entry::Triggered, PlayerId(1)),
        (Entry::Spell, PlayerId(1)),
    ] {
        stack(
            &mut game,
            entry,
            player,
            vec![damage()],
            vec![target],
            vec![0],
        );
    }
    let oldest = game.state.stack_objects[0].as_target();
    let middle = game.state.stack_objects[1].as_target();
    let newest = game.state.stack_objects[2].as_target();
    assert_eq!(
        game.legal_targets_for_spec(&TargetSpec::spell_or_ability(), PlayerId(0)),
        vec![newest, middle, oldest]
    );
    assert_eq!(
        game.legal_targets_for_spec(
            &TargetSpec::spell_or_ability_with_single_target(),
            PlayerId(0)
        ),
        vec![newest, middle, oldest]
    );
}

/// The selector is evaluated at creation; expiry and a response-time blink
/// cannot make its effects follow the physical card into another incarnation.
#[test]
fn delayed_capture_survives_placement_and_choice_forks_without_following_reentry() {
    for controller in [PlayerId(0), PlayerId(1)] {
        for leave_before_firing in [false, true] {
            let (mut game, subject, other) = fixture(controller);
            let subject_object = game.state.permanents[subject].as_ref().unwrap().object;
            let captured = game.permanent_object(subject).unwrap();
            stack(
                &mut game,
                Entry::Triggered,
                controller,
                vec![Effect::CreateDelayedTrigger {
                    intervening_if: None,
                    x: None,
                    event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                        TurnStep::End,
                        Actor::AnyPlayer,
                    ))),
                    frequency: DelayedFrequency::Once,
                    expiry: DelayedExpiry::Never,
                    remember: Some(ObjectSelector::target(TargetSpec::creature())),
                    program: vec![
                        pause(),
                        Effect::Tap {
                            what: ObjectSelector::Remembered,
                        },
                    ]
                    .into(),
                }],
                vec![Target::Permanent(subject)],
                vec![0],
            );
            game.resolve_top_of_stack();
            assert_eq!(
                game.state.delayed_triggers[0].remembered[0].object,
                captured
            );
            let source = game.state.delayed_triggers[0].source_object();
            let mut different = game.clone();
            different.state.delayed_triggers[0].remembered[0].object =
                game.permanent_object(other).unwrap();
            assert_ne!(
                game.state.deterministic_hash(),
                different.state.deterministic_hash()
            );
            // Source departure does not discard the ability or its controller.
            game.move_object(source, ZoneType::Graveyard);
            if leave_before_firing {
                let subject_object = game.move_object(subject_object, ZoneType::Exile);
                game.move_object(subject_object, ZoneType::Battlefield);
            }
            game.emit(GameEvent::StepStarted {
                step: StepKind::End,
            });
            game.process_game_events();
            assert!(game.state.delayed_triggers.is_empty(), "one shot");
            assert_eq!(
                game.state.pending_triggers[0].remembered[0].object,
                captured
            );
            assert!(game.flush_triggers().is_none());
            let frame = game
                .continuation_frames(controller)
                .into_iter()
                .find(|f| f.kind == 3)
                .unwrap();
            assert_eq!(frame.remembered.len(), 1);
            assert!(frame.context.is_none(), "step events supply no object");
            game.resolve_top_of_stack();
            assert_eq!(
                game.state
                    .suspended_decision
                    .as_ref()
                    .unwrap()
                    .frame
                    .remembered[0]
                    .object,
                captured
            );
            if !leave_before_firing {
                let subject_object = game.move_object(subject_object, ZoneType::Exile);
                game.move_object(subject_object, ZoneType::Battlefield);
            }
            let new_subject = game
                .state
                .permanent_of(game.state.now(subject_object))
                .unwrap();
            assert_ne!(game.permanent_object(new_subject).unwrap(), captured);
            let space = game.suspended_decision_action_space().unwrap();
            assert_eq!(space.player, Some(controller));
            let choice = space
                .actions
                .iter()
                .position(|a| matches!(a, Action::ChooseMode { mode: 0, .. }))
                .unwrap();
            game.publish_action_space(space);
            let before = game.capture_decision(controller, 0).unwrap();
            let mut replay = game.clone();
            assert_eq!(
                replay.capture_decision(controller, 0).unwrap().digest,
                before.digest
            );
            game.step(choice).unwrap();
            replay.step(choice).unwrap();
            assert_eq!(
                game.state.deterministic_hash(),
                replay.state.deterministic_hash()
            );
            assert!(!game.state.permanents[new_subject].as_ref().unwrap().tapped);
        }
    }
}

#[test]
fn delayed_capture_keeps_event_context_and_original_controller_after_source_changes() {
    for controller in [PlayerId(0), PlayerId(1)] {
        let (mut game, subject, _) = fixture(controller);
        let remembered = game.permanent_object(subject).unwrap();
        stack(
            &mut game,
            Entry::Triggered,
            controller,
            vec![Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::casts(
                    Actor::You,
                    Default::default(),
                ))),
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::ThisTurn,
                remember: Some(ObjectSelector::target(TargetSpec::creature())),
                program: vec![
                    pause(),
                    Effect::Tap {
                        what: ObjectSelector::Remembered,
                    },
                    // Reading the triggering spell binds it as context.
                    Effect::tap(ObjectSelector::Triggering),
                    Effect::gain_life(3),
                ]
                .into(),
            }],
            vec![Target::Permanent(subject)],
            vec![0],
        );
        game.resolve_top_of_stack();
        let source = game.state.delayed_triggers[0].source_object();
        let source_permanent = game.state.permanent_of(game.state.now(source)).unwrap();
        let affected = game.affected_permanent(source_permanent);
        game.apply_continuous(
            None,
            PlayerId(1 - controller.0),
            affected,
            crate::state::effect::Modification::Control,
            crate::state::effect::EffectDuration::Indefinite,
        );
        game.move_object(source, ZoneType::Graveyard);
        stack(&mut game, Entry::Spell, controller, vec![], vec![], vec![]);
        let StackObject::Spell(spell) = game.state.stack_objects.last().unwrap() else {
            panic!("spell")
        };
        let cast = spell.object;
        game.emit(GameEvent::SpellCast {
            object_id: cast,
            targets: vec![],
            caster: controller,
            spend_before: 0,
            spend_after: 0,
        });
        game.process_game_events();
        assert!(game.state.delayed_triggers.is_empty());
        let pending = &game.state.pending_triggers[0];
        assert_eq!(pending.remembered[0].object, remembered);
        assert_eq!(pending.context, Some(Target::StackSpell(cast)));
        assert!(game.flush_triggers().is_none());
        game.resolve_top_of_stack();
        let suspended = game.state.suspended_decision.as_ref().unwrap();
        assert_eq!(suspended.frame.remembered[0].object, remembered);
        assert_eq!(suspended.frame.context, Some(Target::StackSpell(cast)));
        let space = game.suspended_decision_action_space().unwrap();
        assert_eq!(
            space.player,
            Some(controller),
            "source's later controller does not own this ability"
        );
        let choice = space
            .actions
            .iter()
            .position(|a| matches!(a, Action::ChooseMode { mode: 0, .. }))
            .unwrap();
        game.publish_action_space(space);
        let life = game.state.players[controller.0].life;
        game.step(choice).unwrap();
        assert!(game.state.permanents[subject].as_ref().unwrap().tapped);
        assert_eq!(game.state.players[controller.0].life, life + 3);
    }
}

#[test]
fn delayed_capture_projects_only_viewer_visible_incarnations() {
    use crate::agent::continuation::VisibleReference;

    let (mut game, subject, _) = fixture(PlayerId(0));
    let object_id = game.state.permanents[subject].as_ref().unwrap().object;
    stack(
        &mut game,
        Entry::Triggered,
        PlayerId(0),
        vec![
            Effect::return_to_hand(ObjectSelector::target(TargetSpec::creature())),
            Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::End,
                    Actor::AnyPlayer,
                ))),
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                remember: Some(ObjectSelector::Moved),
                program: vec![Effect::exile(ObjectSelector::Remembered)].into(),
            },
        ],
        vec![Target::Permanent(subject)],
        vec![0],
    );
    game.resolve_top_of_stack();
    let captured = game.state.now(object_id);
    assert_eq!(
        game.state.delayed_triggers[0].remembered[0].object,
        captured
    );
    for viewer in [PlayerId(0), PlayerId(1)] {
        let frame = game
            .continuation_frames(viewer)
            .into_iter()
            .find(|frame| frame.kind == 10)
            .unwrap();
        assert_eq!(frame.remembered.len(), 1);
        if viewer == PlayerId(0) {
            assert_eq!(frame.remembered[0], VisibleReference::default());
        } else {
            assert!(frame.remembered[0].object.is_some());
            assert_eq!(
                frame.remembered[0].definition,
                Some(game.state[game.state.now(object_id)].definition_id.0)
            );
        }
    }
}

fn completed_private_capture(player: PlayerId) -> Game {
    let (mut root, _, _) = fixture(player);
    let capture = Effect::CreateDelayedTrigger {
        intervening_if: None,
        x: None,
        event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::End,
            Actor::AnyPlayer,
        ))),
        frequency: DelayedFrequency::Once,
        expiry: DelayedExpiry::Never,
        remember: Some(ObjectSelector::Selected),
        program: vec![pause(), Effect::exile(ObjectSelector::Remembered)].into(),
    };
    stack(
        &mut root,
        Entry::Triggered,
        player,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::Zone(ZoneType::Hand),
            predicate: Box::new(CardPredicate::default()),
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 1,
            max: 1.into(),
            // Two occurrences alias one selected subject; they must receive one
            // joint assignment even when their execution lifetimes diverge.
            effects: vec![capture.clone(), capture],
            if_declined: Vec::new(),
            slot_per_color: false,
        }],
        Vec::new(),
        Vec::new(),
    );
    root.resolve_top_of_stack();
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let first_select = root
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::SelectCard { .. }))
        .unwrap()
        .clone();
    checked_command(&mut root, first_select);
    assert!(root.state.suspended_decision.is_none());
    assert_eq!(root.state.delayed_triggers.len(), 2);
    root
}

#[test]
fn hidden_selection_completed_capture_stays_in_sampled_hand() {
    use crate::possible_worlds::PossibleWorldSpace;
    for player in [PlayerId(0), PlayerId(1)] {
        let mut root = completed_private_capture(player);
        let original = root.state.delayed_triggers[0].remembered[0].object;
        let mut stages = vec![root.clone()];
        root.emit(GameEvent::StepStarted {
            step: StepKind::End,
        });
        root.process_game_events();
        assert_eq!(root.state.pending_triggers.len(), 2);
        stages.push(root.clone());
        let order = root.flush_triggers().unwrap();
        root.publish_action_space(order);
        stages.push(root.clone());
        let trigger = root.state.trigger_placement.as_ref().unwrap().remaining[0].id;
        root.choose_trigger(player, trigger).unwrap();
        assert!(root
            .state
            .trigger_placement
            .as_ref()
            .unwrap()
            .placing
            .is_some());
        stages.push(root.clone());
        assert!(root.flush_triggers().is_none());
        stages.push(root.clone());
        root.resolve_top_of_stack();
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        stages.push(root);
        for (stage, root) in stages.iter().enumerate() {
            for viewer in [player, PlayerId(1 - player.0)] {
                let space = PossibleWorldSpace::for_viewer(root, viewer);
                let mut sampled = root.clone();
                sampled.determinize(viewer, 0).unwrap();
                let materialized = space.materialize(root, &space.worlds()[0], 0).unwrap();
                let before = root.continuation_frames(viewer);
                for branch in [sampled, materialized] {
                    let objects: Vec<_> = branch
                        .captured_bindings()
                        .map(|binding| binding.object)
                        .collect();
                    // The resolving trigger retains its capture both on the
                    // stack and in the suspended frame.
                    let resolving_alias = usize::from(root.state.suspended_decision.is_some());
                    assert_eq!(objects.len(), 2 + resolving_alias, "stage {stage}");
                    let object = objects[0];
                    assert!(
                        objects.iter().all(|&alias| alias == object),
                        "aliases, stage {stage}"
                    );
                    assert_eq!(branch.state.live(branch.state.now(object)), Some(object));
                    assert_eq!(
                        branch.state.zones.zone_of(branch.state.now(object)),
                        Some(ZoneType::Hand)
                    );
                    if viewer == player {
                        assert_eq!(object, original);
                    }
                    assert_eq!(
                        branch.continuation_frames(viewer),
                        before,
                        "private identity, stage {stage}"
                    );
                }
            }
        }
    }
}

#[test]
fn hidden_selection_capture_does_not_follow_a_later_incarnation() {
    use crate::possible_worlds::PossibleWorldSpace;
    let player = PlayerId(1);
    let viewer = PlayerId(0);
    let mut root = completed_private_capture(player);
    let original = root.state.delayed_triggers[0].remembered[0].object;
    let object_id = original;
    let object_id = root.move_object(object_id, ZoneType::Graveyard);
    let object_id = root.move_object(object_id, ZoneType::Hand);
    assert_ne!(root.state.live(root.state.now(object_id)), Some(original));
    assert!(!root.hidden_commitments(viewer).constrains());
    let space = PossibleWorldSpace::for_viewer(&root, viewer);
    let mut sampled = root.clone();
    sampled.determinize(viewer, 0).unwrap();
    let materialized = space.materialize(&root, &space.worlds()[0], 0).unwrap();
    for mut branch in [sampled, materialized] {
        assert_eq!(
            branch.state.delayed_triggers[0].remembered[0].object,
            original
        );
        branch.emit(GameEvent::StepStarted {
            step: StepKind::End,
        });
        branch.process_game_events();
        let order = branch.flush_triggers().unwrap();
        branch.publish_action_space(order);
        let trigger = branch.state.trigger_placement.as_ref().unwrap().remaining[0].id;
        branch.choose_trigger(player, trigger).unwrap();
        assert!(branch.flush_triggers().is_none());
        branch.resolve_top_of_stack();
        branch.publish_action_space(branch.suspended_decision_action_space().unwrap());
        let exile_count = branch.state.zones.size(ZoneType::Exile, player);
        checked_command(&mut branch, Action::ChooseMode { player, mode: 0 });
        assert_eq!(
            branch.state.zones.size(ZoneType::Exile, player),
            exile_count
        );
    }
}

#[test]
fn hidden_selection_moved_capture_uses_its_new_zone() {
    let player = PlayerId(1);
    let viewer = PlayerId(0);
    let (mut root, _, _) = fixture(player);
    stack(
        &mut root,
        Entry::Triggered,
        player,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::Zone(ZoneType::Hand),
            predicate: Box::new(CardPredicate::default()),
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 1,
            max: 1.into(),
            if_declined: Vec::new(),
            effects: vec![
                Effect::put_in_library(ObjectSelector::Selected, LibraryEnd::Bottom),
                Effect::CreateDelayedTrigger {
                    intervening_if: None,
                    x: None,
                    event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                        TurnStep::End,
                        Actor::AnyPlayer,
                    ))),
                    frequency: DelayedFrequency::Once,
                    expiry: DelayedExpiry::Never,
                    remember: Some(ObjectSelector::Moved),
                    program: vec![Effect::exile(ObjectSelector::Remembered)].into(),
                },
            ],
            slot_per_color: false,
        }],
        Vec::new(),
        Vec::new(),
    );
    root.resolve_top_of_stack();
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let first_select = root
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::SelectCard { .. }))
        .unwrap()
        .clone();
    checked_command(&mut root, first_select);
    assert_eq!(
        root.state.delayed_triggers[0].remembered[0]
            .selection
            .as_ref()
            .unwrap()
            .zone,
        ZoneType::Library
    );
    let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&root, viewer);
    let mut sampled = root.clone();
    sampled.determinize(viewer, 0).unwrap();
    for branch in [
        sampled,
        space.materialize(&root, &space.worlds()[0], 0).unwrap(),
    ] {
        let object = branch.state.delayed_triggers[0].remembered[0].object;
        assert_eq!(
            branch.state.zones.zone_of(branch.state.now(object)),
            Some(ZoneType::Library)
        );
    }
}

#[test]
fn hidden_selection_known_capture_pins_the_exact_copy_after_control_expires() {
    use crate::flow::turn::PlayerControl;
    use crate::state::ability::PlayerControlDuration;
    let player = PlayerId(1);
    let viewer = PlayerId(0);
    let mut root = completed_private_capture(player);
    // Re-capture through the rules instruction while the viewer controls this
    // player, then expire control. The known exact subject survives that expiry.
    root.state.turn.player_controls.push(PlayerControl {
        player,
        controller: viewer,
        duration: PlayerControlDuration::NextTurn,
        active: true,
    });
    let original = root.state.delayed_triggers[0].remembered[0].object;
    let mut frame = super::EffectFrame::new(player, Vec::new());
    frame.remembered = root.state.delayed_triggers[0].remembered.clone();
    let known = root.capture_bindings(&ObjectSelector::Remembered, &frame);
    for trigger in &mut root.state.delayed_triggers {
        trigger.remembered = known.clone();
    }
    root.state.turn.player_controls.clear();
    let before = root.state.deterministic_hash();
    let mut different = root.clone();
    different.state.delayed_triggers[0].remembered[0].known_to[viewer.0] = false;
    assert_ne!(
        before,
        different.state.deterministic_hash(),
        "knowledge is canonical state"
    );
    let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&root, viewer);
    let mut sampled = root.clone();
    sampled.determinize(viewer, 0).unwrap();
    for branch in [
        sampled,
        space.materialize(&root, &space.worlds()[0], 0).unwrap(),
    ] {
        assert_eq!(
            branch.state.delayed_triggers[0].remembered[0].object,
            original
        );
        assert_eq!(
            branch.state.zones.zone_of(branch.state.now(original)),
            Some(ZoneType::Hand)
        );
    }
}

#[test]
fn hidden_selection_from_remembered_keeps_decision_and_child_aliases() {
    let player = PlayerId(1);
    let viewer = PlayerId(0);
    let mut root = completed_private_capture(player);
    for trigger in &mut root.state.delayed_triggers {
        trigger.effects = crate::flow::trigger::DelayedEffects::new(vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::Remembered,
            predicate: Box::new(CardPredicate::default()),
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 1,
            max: 1.into(),
            if_declined: Vec::new(),
            effects: vec![
                Effect::ForPlayer {
                    player: crate::state::ability::PlayerSelector::EachOpponent,
                    effects: vec![pause()],
                },
                Effect::exile(ObjectSelector::Selected),
            ],
            slot_per_color: false,
        }]);
    }
    root.emit(GameEvent::StepStarted {
        step: StepKind::End,
    });
    root.process_game_events();
    let order = root.flush_triggers().unwrap();
    root.publish_action_space(order);
    let trigger = root.state.trigger_placement.as_ref().unwrap().remaining[0].id;
    root.choose_trigger(player, trigger).unwrap();
    assert!(root.flush_triggers().is_none());
    root.resolve_top_of_stack();
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let choosing = root.clone();
    let object_id = root
        .state
        .suspended_decision
        .as_ref()
        .unwrap()
        .frame
        .remembered[0]
        .object;
    checked_command(
        &mut root,
        Action::SelectCard {
            player,
            object: object_id,
        },
    );
    for (selected, source) in [(false, choosing), (true, root)] {
        let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&source, viewer);
        let mut sampled = source.clone();
        sampled.determinize(viewer, 0).unwrap();
        for mut branch in [
            sampled,
            space
                .materialize_index(
                    &source,
                    0,
                    0,
                    if selected {
                        crate::possible_worlds::MaterializeMode::PreserveViewerRoot
                    } else {
                        crate::possible_worlds::MaterializeMode::RefreshOpponentCommitment
                    },
                )
                .unwrap(),
        ] {
            let frame = &branch.state.suspended_decision.as_ref().unwrap().frame;
            let captured = frame.remembered[0].object;
            if selected {
                assert_eq!(frame.selected, vec![captured]);
            } else {
                let super::Decision::SelectObjects { candidates, .. } =
                    &branch.state.suspended_decision.as_ref().unwrap().decision
                else {
                    panic!("selection")
                };
                assert_eq!(candidates, &vec![captured]);
                checked_command(
                    &mut branch,
                    Action::SelectCard {
                        player,
                        object: captured,
                    },
                );
            }
            checked_command(
                &mut branch,
                Action::ChooseMode {
                    player: viewer,
                    mode: 0,
                },
            );
            assert_eq!(
                branch.state.zones.zone_of(branch.state.now(captured)),
                Some(ZoneType::Exile)
            );
        }
    }
}

fn delay_life_gain(
    game: &mut Game,
    event: DelayedEvent,
    frequency: DelayedFrequency,
    expiry: DelayedExpiry,
) {
    stack(
        game,
        Entry::Triggered,
        PlayerId(0),
        vec![Effect::CreateDelayedTrigger {
            intervening_if: None,
            x: None,
            event,
            frequency,
            expiry,
            remember: None,
            program: vec![Effect::gain_life(3)].into(),
        }],
        vec![],
        vec![],
    );
    game.resolve_top_of_stack();
}

#[test]
fn copied_island_death_uses_departure_type_for_morbid_and_delayed_watchers() {
    let deck = BTreeMap::from([("Island".into(), 20), ("Gray Ogre".into(), 20)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        418,
        false,
    );
    let ogre = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let island = game
        .scenario_force_battlefield(PlayerId(1), "Island", true)
        .unwrap();
    let object = game.state.permanents[island].as_ref().unwrap().object;
    let original = game.state[game.state.permanents[ogre].as_ref().unwrap().object].clone();
    game.state[object].become_copy_of(&original, &[]);
    delay_life_gain(
        &mut game,
        DelayedEvent::Whenever(Box::new(TriggerCondition::dies(TriggerSubject::matching(
            Actor::AnyPlayer,
            CardPredicate::creature(),
            false,
        )))),
        DelayedFrequency::Once,
        DelayedExpiry::ThisTurn,
    );
    for zone in [ZoneType::Exile, ZoneType::Graveyard] {
        let mut branch = game.clone();
        branch.move_object(object, zone);
        branch.process_game_events();
        assert!(branch.flush_triggers().is_none());
        let died = zone == ZoneType::Graveyard;
        assert_eq!(branch.state.turn.creature_died_this_turn(), died);
        assert_eq!(branch.state.stack_objects.len(), usize::from(died));
        let hash = branch.state.deterministic_hash();
        branch.state.turn.history[1].creatures_died = u16::from(!died);
        assert_ne!(branch.state.deterministic_hash(), hash);
    }
}

/// The same matcher composes with either firing policy and either expiry.
/// These bounded synthetic effects exercise the real resolver and occurrence queue.
#[test]
fn delayed_lifetime_composes_frequency_and_expiry_independently() {
    for event in [
        DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::Upkeep,
            Actor::AnyPlayer,
        ))),
        DelayedEvent::Whenever(Box::new(TriggerCondition::dies(TriggerSubject::matching(
            Actor::AnyPlayer,
            CardPredicate::creature(),
            false,
        )))),
    ] {
        for frequency in [DelayedFrequency::Once, DelayedFrequency::EachMatch] {
            for expiry in [DelayedExpiry::ThisTurn, DelayedExpiry::Never] {
                let (mut game, first, second) = fixture(PlayerId(0));
                delay_life_gain(&mut game, event.clone(), frequency, expiry);
                let root = game.state.deterministic_hash();
                let mut changed = game.clone();
                changed.state.delayed_triggers[0].frequency = if frequency == DelayedFrequency::Once
                {
                    DelayedFrequency::EachMatch
                } else {
                    DelayedFrequency::Once
                };
                assert_ne!(root, changed.state.deterministic_hash());
                let mut changed = game.clone();
                changed.state.delayed_triggers[0].expiry = if expiry == DelayedExpiry::ThisTurn {
                    DelayedExpiry::Never
                } else {
                    DelayedExpiry::ThisTurn
                };
                assert_ne!(root, changed.state.deterministic_hash());
                let mut fork = game.clone();
                for current in [&mut game, &mut fork] {
                    let life = current.state.players[0].life;
                    for subject in [first, second] {
                        if event
                            == DelayedEvent::Whenever(Box::new(TriggerCondition::dies(
                                TriggerSubject::matching(
                                    Actor::AnyPlayer,
                                    CardPredicate::creature(),
                                    false,
                                ),
                            )))
                        {
                            let object = current.state.permanents[subject].as_ref().unwrap().object;
                            current.move_object(object, ZoneType::Graveyard);
                        } else {
                            current.emit(GameEvent::StepStarted {
                                step: StepKind::Upkeep,
                            });
                        }
                        current.process_game_events();
                        assert!(current.flush_triggers().is_none());
                        if !current.state.stack_objects.is_empty() {
                            current.resolve_top_of_stack();
                        }
                    }
                    let repeats = frequency == DelayedFrequency::EachMatch;
                    assert_eq!(
                        current.state.players[0].life,
                        life + if repeats { 6 } else { 3 }
                    );
                    assert_eq!(current.state.delayed_triggers.len(), usize::from(repeats));
                    current.end_turn_modifiers();
                    assert_eq!(
                        current.state.delayed_triggers.len(),
                        usize::from(repeats && expiry == DelayedExpiry::Never)
                    );
                }
                assert_eq!(
                    game.state.deterministic_hash(),
                    fork.state.deterministic_hash()
                );
                assert_ne!(root, game.state.deterministic_hash());
            }
        }
    }
}

#[test]
fn delayed_lifetime_no_match_expires_without_firing_next_turn() {
    for frequency in [DelayedFrequency::Once, DelayedFrequency::EachMatch] {
        for expiry in [DelayedExpiry::ThisTurn, DelayedExpiry::Never] {
            let (mut game, _, _) = fixture(PlayerId(0));
            delay_life_gain(
                &mut game,
                DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::End,
                    Actor::AnyPlayer,
                ))),
                frequency,
                expiry,
            );
            game.end_turn_modifiers();
            game.emit(GameEvent::StepStarted {
                step: StepKind::End,
            });
            game.process_game_events();
            assert_eq!(
                game.state.pending_triggers.len(),
                usize::from(expiry == DelayedExpiry::Never)
            );
        }
    }
}

#[test]
fn delayed_lifetime_countered_first_occurrence_does_not_rearm() {
    let (mut game, _, _) = fixture(PlayerId(0));
    delay_life_gain(
        &mut game,
        DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
            TurnStep::Upkeep,
            Actor::AnyPlayer,
        ))),
        DelayedFrequency::Once,
        DelayedExpiry::Never,
    );
    let life = game.state.players[0].life;
    game.emit(GameEvent::StepStarted {
        step: StepKind::Upkeep,
    });
    game.process_game_events();
    assert!(game.flush_triggers().is_none());
    let ability = game.state.stack_objects.last().unwrap().id();
    stack(
        &mut game,
        Entry::Spell,
        PlayerId(1),
        vec![Effect::Counter {
            what: ObjectSelector::target(TargetSpec::ability()),
            exile_if: None,
        }],
        vec![Target::StackAbility(ability)],
        vec![0],
    );
    game.resolve_top_of_stack();
    assert!(game.state.stack_objects.is_empty());
    game.emit(GameEvent::StepStarted {
        step: StepKind::Upkeep,
    });
    game.process_game_events();
    assert!(game.state.pending_triggers.is_empty());
    assert!(game.state.delayed_triggers.is_empty());
    assert_eq!(game.state.players[0].life, life);
}

#[test]
fn delayed_lifetime_expiry_preserves_queued_and_stacked_occurrences() {
    for place_before_cleanup in [false, true] {
        let (mut game, _, _) = fixture(PlayerId(0));
        delay_life_gain(
            &mut game,
            DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::End,
                Actor::AnyPlayer,
            ))),
            DelayedFrequency::EachMatch,
            DelayedExpiry::ThisTurn,
        );
        let life = game.state.players[0].life;
        game.emit(GameEvent::StepStarted {
            step: StepKind::End,
        });
        game.process_game_events();
        assert_eq!(game.state.pending_triggers.len(), 1);
        if place_before_cleanup {
            assert!(game.flush_triggers().is_none());
        }
        game.end_turn_modifiers();
        assert!(game.state.delayed_triggers.is_empty());
        if !place_before_cleanup {
            assert!(game.flush_triggers().is_none());
        }
        game.resolve_top_of_stack();
        assert_eq!(game.state.players[0].life, life + 3);
    }
}

#[test]
fn delayed_lifetime_death_watchers_retire_on_exact_object_departure() {
    for frequency in [DelayedFrequency::Once, DelayedFrequency::EachMatch] {
        for destination in [ZoneType::Hand, ZoneType::Graveyard] {
            let (mut game, subject, _) = fixture(PlayerId(0));
            let object = game.state.permanents[subject].as_ref().unwrap().object;
            stack(
                &mut game,
                Entry::Triggered,
                PlayerId(0),
                vec![Effect::CreateDelayedTrigger {
                    intervening_if: None,
                    x: None,
                    event: DelayedEvent::Dies,
                    frequency,
                    expiry: DelayedExpiry::Never,
                    remember: Some(ObjectSelector::target(TargetSpec::creature())),
                    program: vec![Effect::gain_life(3)].into(),
                }],
                vec![Target::Permanent(subject)],
                vec![0],
            );
            game.resolve_top_of_stack();
            game.move_object(object, destination);
            game.process_game_events();
            assert!(
                game.state.delayed_triggers.is_empty(),
                "retired even when repeating"
            );
            let expected = usize::from(destination == ZoneType::Graveyard);
            assert_eq!(game.state.pending_triggers.len(), expected);
            let object = game.move_object(object, ZoneType::Battlefield);
            game.move_object(object, ZoneType::Graveyard);
            game.process_game_events();
            assert_eq!(
                game.state.pending_triggers.len(),
                expected,
                "new incarnation is not watched"
            );
        }
    }
}

#[test]
fn nested_iteration_retains_choices_scopes_and_finalizes_once() {
    for controller in [PlayerId(0), PlayerId(1)] {
        let (mut game, first, second) = fixture(controller);
        let choose_damage = Effect::ChooseOne {
            options: vec![
                vec![damage()],
                vec![Effect::put_counters(
                    ObjectSelector::target(TargetSpec::creature()),
                    CounterKind::PlusOnePlusOne,
                    1,
                )],
            ],
        };
        stack(
            &mut game,
            Entry::Spell,
            controller,
            vec![Effect::TargetClause {
                requirement: Box::new(TargetRequirement::up_to(2, TargetSpec::creature())),
                effects: vec![
                    Effect::ForEachTarget {
                        effects: vec![Effect::ForEachTarget {
                            effects: vec![choose_damage],
                        }],
                    },
                    Effect::gain_life(3),
                ],
            }],
            vec![Target::Permanent(first), Target::Permanent(second)],
            vec![0, 0],
        );
        game.resolve_top_of_stack();
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let root = game.state.deterministic_hash();
        let frames = game.capture_decision(controller, 0).unwrap().frames;
        let scopes: Vec<_> = frames.iter().filter(|frame| frame.kind == 5).collect();
        assert_eq!(scopes.len(), 3, "root and both interrupted iterations");
        assert_eq!(scopes[0].targets.len(), 2);
        assert_eq!(scopes[1].targets.len(), 1);
        assert_eq!(game.state.stack_objects.len(), 1);
        for first_mode in [0, 1] {
            let mut branch = game.clone();
            for mode in [first_mode, 1 - first_mode] {
                checked_command(
                    &mut branch,
                    Action::ChooseMode {
                        player: controller,
                        mode,
                    },
                );
            }
            assert!(branch.state.suspended_decision.is_none());
            assert!(branch.state.stack_objects.is_empty());
            assert_eq!(branch.state.players[controller.0].life, 23);
            for (id, mode) in [(first, first_mode), (second, 1 - first_mode)] {
                let permanent = branch.state.permanents[id].as_ref().unwrap();
                assert_eq!(permanent.damage, i32::from(mode == 0));
                assert_eq!(
                    permanent.counter_count(CounterKind::PlusOnePlusOne),
                    i32::from(mode == 1)
                );
            }
            assert_eq!(
                branch
                    .state
                    .events
                    .iter()
                    .filter(|event| matches!(event, GameEvent::SpellResolved { .. }))
                    .count(),
                1
            );
            assert_eq!(game.state.deterministic_hash(), root, "retained fork root");
        }
    }
}

#[test]
fn nested_iteration_defers_state_based_actions_until_root_completion() {
    let controller = PlayerId(0);
    let (mut game, first, second) = fixture(controller);
    stack(
        &mut game,
        Entry::Spell,
        controller,
        vec![Effect::TargetClause {
            requirement: Box::new(TargetRequirement::up_to(2, TargetSpec::creature())),
            effects: vec![Effect::ForEachTarget {
                effects: vec![
                    Effect::deal_damage(2, ObjectSelector::target(TargetSpec::creature())),
                    pause(),
                ],
            }],
        }],
        vec![Target::Permanent(first), Target::Permanent(second)],
        vec![0, 0],
    );
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(game.state.permanents[first].as_ref().unwrap().damage, 2);
    assert_eq!(game.state.permanents[second].as_ref().unwrap().damage, 0);
    game.step(0).unwrap();
    assert!(game.state.suspended_decision.is_some());
    assert_eq!(game.state.permanents[first].as_ref().unwrap().damage, 2);
    assert_eq!(game.state.permanents[second].as_ref().unwrap().damage, 2);
    assert!(!game
        .state
        .events
        .iter()
        .any(|event| matches!(event, GameEvent::SpellResolved { .. })));
    game.step(0).unwrap();
    assert!(game.state.suspended_decision.is_none());
    assert!(game.state.permanents[first].is_none());
    assert!(game.state.permanents[second].is_none());
    assert_eq!(
        game.state
            .events
            .iter()
            .filter(|event| matches!(event, GameEvent::SpellResolved { .. }))
            .count(),
        1
    );
}

fn bound_command(game: &Game, action: Action) -> Command {
    let index = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(|candidate| *candidate == action)
        .expect("action must be a legal offer");
    let frame = game.semantic_decision_frame().unwrap();
    Command {
        command_id: format!("choice-{}", frame.revision),
        expected_revision: frame.revision,
        offer_id: frame.offers[index].id.0,
        object_preconditions: vec![],
    }
}

fn checked_command(game: &mut Game, action: Action) {
    let command = bound_command(game, action);
    let mut replay = game.clone();
    game.execute_semantic_command(&command).unwrap();
    replay.execute_semantic_command(&command).unwrap();
    assert_eq!(
        game.state.deterministic_hash(),
        replay.state.deterministic_hash()
    );
    let after = game.state.deterministic_hash();
    assert!(game.execute_semantic_command(&command).is_err());
    assert_eq!(game.state.deterministic_hash(), after);
}

#[test]
fn simultaneous_connives_finish_one_at_a_time_in_apnap_order() {
    use crate::flow::decision::Decision;

    let (mut game, _, _) = fixture(PlayerId(0));
    let active = game.active_player();
    let opponent = game.non_active_player();
    let first = game
        .scenario_force_battlefield(active, "Gray Ogre", true)
        .unwrap();
    let second = game
        .scenario_force_battlefield(active, "Gray Ogre", true)
        .unwrap();
    let third = game
        .scenario_force_battlefield(opponent, "Gray Ogre", true)
        .unwrap();
    game.scenario_force_card_in_hand(active, "Gray Ogre")
        .unwrap();
    let target = TargetSpec::creature();
    stack(
        &mut game,
        Entry::Spell,
        opponent,
        vec![
            Effect::TargetClause {
                requirement: Box::new(TargetRequirement::up_to(3, target.clone())),
                effects: vec![Effect::connive(ObjectSelector::Targets)],
            },
            Effect::gain_life(3),
        ],
        [third, first, second].map(Target::Permanent).to_vec(),
        vec![0, 0, 0],
    );
    let cursor = game.state.events.len();
    game.resolve_top_of_stack();
    assert!(matches!(
        &game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::ChooseConniver { player, candidates, .. }
            if *player == active && candidates == &[game.permanent_object(first).unwrap(),
                                                    game.permanent_object(second).unwrap()]
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    crate::scene::project(&game).expect("the next conniver choice projects");
    checked_command(
        &mut game,
        Action::ChooseMode {
            player: active,
            mode: 1,
        },
    );
    let counters = |game: &Game, id: PermanentId| {
        game.state.permanents[id]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne)
    };
    assert_eq!([first, second, third].map(|id| counters(&game, id)), [0; 3]);
    assert_eq!(game.action_space().unwrap().player, Some(active));
    assert!(!game
        .state
        .events
        .iter()
        .skip(cursor)
        .any(|e| matches!(e, GameEvent::Connived { .. })));
    let discard = game.action_space().unwrap().actions.iter()
        .find(|action| matches!(action, Action::SelectCard { object, .. } if game.state[*object].name == "Gray Ogre"))
        .unwrap().clone();
    checked_command(&mut game, discard);
    assert_eq!(
        [first, second, third].map(|id| counters(&game, id)),
        [0, 1, 0]
    );

    for player in [active, opponent] {
        let space = game.action_space().unwrap();
        assert_eq!(space.player, Some(player));
        assert_eq!(space.kind, crate::agent::action::ActionSpaceKind::Discard);
        let discard = space.actions[0].clone();
        checked_command(&mut game, discard);
    }
    let events: Vec<_> = game
        .state
        .events
        .iter()
        .skip(cursor)
        .filter_map(|e| match e {
            GameEvent::CardMoved {
                controller,
                discarded: true,
                ..
            } => Some((*controller, "discard")),
            GameEvent::Connived { player } => Some((*player, "connive")),
            _ => None,
        })
        .collect();
    assert_eq!(
        events,
        [
            (active, "discard"),
            (active, "connive"),
            (active, "discard"),
            (active, "connive"),
            (opponent, "discard"),
            (opponent, "connive"),
        ]
    );
    assert_eq!(game.state.players[opponent.0].life, 23);
    assert!(game.state.stack_objects.is_empty());
}

#[test]
fn simultaneous_damage_replacement_choices_follow_apnap_and_commit_lifelink_once() {
    use crate::{
        agent::observation::Observation,
        flow::{
            decision::{Decision, EffectFrame},
            proposed_event::{EventBinding, ProposedDamageTarget, ProposedEvent},
        },
        state::card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect},
    };

    for (emblem, skip_trivial) in [(false, true), (true, false)] {
        let seat0 = PlayerId(0);
        let seat1 = PlayerId(1);
        let (mut game, _, _) = fixture(seat0);
        let active = game.active_player();
        let other = game.next_player(active);
        let first_slot = game
            .scenario_force_battlefield(seat1, "Mountain", true)
            .unwrap();
        let second_slot = game
            .scenario_force_battlefield(seat0, "Mountain", true)
            .unwrap();
        assert!(first_slot.0 < second_slot.0);
        let doubler = game.permanent_object(second_slot).unwrap();
        let adder = if emblem {
            game.create_emblem("emblem.chandra_torch_of_defiance", seat1)
        } else {
            game.permanent_object(first_slot).unwrap()
        };
        let source_id = game
            .create_token("token.cat_1_1_w_lifelink", active)
            .unwrap();
        let source = game.permanent_object(source_id).unwrap();
        for (object, transform) in [
            (doubler, DamageTransform::Double),
            (adder, DamageTransform::add(EffectValue::Fixed(1))),
        ] {
            game.state[object].replacement_effects = vec![ReplacementEffect::ModifyDamage {
                source: DamageSource::any(),
                recipient: DamageRecipient::any(),
                kind: DamageKind::Noncombat,
                transform,
            }];
        }
        let mut frame = EffectFrame::new(active, vec![]);
        frame.batch = Some(game.event_batch(
            EventBinding::None,
            [other, active].map(|player| ProposedEvent::Damage {
                source: Some(source),
                target: ProposedDamageTarget::Player(player),
                combat: false,
                amount: 1,
            }),
        ));
        game.skip_trivial = skip_trivial;
        let mut single = game.clone();
        single.state[adder].replacement_effects.clear();
        single.run_frame(frame.clone());
        assert!(single.state.suspended_decision.is_none());
        assert_eq!(single.state.players[active.0].life, 22);
        assert_eq!(single.state.players[other.0].life, 18);

        game.run_frame(frame);
        game.tick().unwrap();

        for (player, mode) in [(active, 1), (other, 0)] {
            assert_eq!(game.state.players[0].life, 20);
            assert_eq!(game.state.players[1].life, 20);
            let suspended = game.state.suspended_decision.as_ref().unwrap();
            let Decision::OrderReplacement { candidates, .. } = &suspended.decision else {
                panic!("expected one replacement choice per damage recipient");
            };
            assert_eq!(
                candidates
                    .iter()
                    .map(|candidate| candidate.source())
                    .collect::<Vec<_>>(),
                [doubler, adder],
            );
            assert_eq!(game.action_space().unwrap().player, Some(player));
            assert_eq!(game.action_space().unwrap().actions.len(), 2);
            let view = Observation::for_player(&game, player);
            for (offer, object) in view.action_space.actions.iter().zip([doubler, adder]) {
                let display = game.observed_identity(object).unwrap().reference.entity;
                assert_eq!(offer.focus, [display.0 as i32]);
            }
            if emblem && player == active {
                assert_replacement_observation(&game, player, &view);
            }
            checked_command(&mut game, Action::ChooseMode { player, mode });
        }
        assert_eq!(game.state.players[active.0].life, 23);
        assert_eq!(game.state.players[other.0].life, 17);
        assert!(game.state.suspended_decision.is_none());
    }
}

fn assert_replacement_observation(
    game: &Game,
    player: PlayerId,
    view: &crate::agent::observation::Observation,
) {
    use crate::{
        agent::{
            observation_encoder::{FactKind, ObservationEncoderConfig},
            observation_layout::{action, fact, relation},
            observation_rows::InputRows,
        },
        cards::tokens::{name_value, TokenKind},
    };

    let context = game.decision_context(player).unwrap();
    assert_eq!(context.stage, "order_replacement");
    let (index, frame) = view.continuation.iter().enumerate().last().unwrap();
    assert_eq!(frame.decision, 29);
    let option = (TokenKind::Text as u16, name_value("replacement option"));
    let mut options = frame
        .effect_execution
        .split(|token| *token == option)
        .skip(1);
    for (index, transform) in ["DamageTransform::Double", "DamageTransform::Add"]
        .into_iter()
        .enumerate()
    {
        let tokens = options.next().unwrap();
        assert_eq!(tokens[0], (TokenKind::Integer as u16, index as i32));
        assert!(tokens.contains(&(TokenKind::Variant as u16, name_value(transform))));
    }
    assert!(options.next().is_none());

    let config = ObservationEncoderConfig::default();
    let rows = InputRows::read(view, &config).unwrap();
    let relations = rows.rows("relations");
    let decision: Vec<_> = relations
        .into_iter()
        .filter(|row| row[relation::FRAME] == (index + 1) as f32)
        .collect();
    assert_eq!(decision[0][relation::DECISION], 29.0);
    let [permanent, emblem, holder] = frame.effect_execution_references.as_slice() else {
        panic!("expected both sources and the player who holds the execution facts");
    };
    assert_eq!(holder.player, Some(player.0));
    for (i, reference) in [permanent, emblem].into_iter().enumerate() {
        let offer = &view.action_space.actions[i];
        assert_eq!(reference.object, offer.focus.first().copied());
        assert_eq!(rows.row("actions", i)[action::MODE], (i + 1) as f32);
        let source = rows.row("action_focus", i)[0];
        assert!(source >= 2.0);
        assert!(decision.iter().any(|row| row[relation::KIND] == 10.0
            && row[relation::ORDINAL] == (i + 1) as f32
            && row[relation::REFERENCE] == source + 1.0));
    }
    assert_ne!(rows.row("action_focus", 0), rows.row("action_focus", 1));

    let execution: Vec<_> = rows
        .rows("facts")
        .into_iter()
        .filter(|row| {
            row[fact::KIND] == FactKind::ContinuationProgram as u8 as f32
                && row[fact::ID_HIGH] == 0.0
                && row[fact::ID_HIGH + 1] == (index + 1) as f32
        })
        .map(|row| {
            let value = (row[fact::DETAIL_HIGH] as u32) << 16 | row[fact::DETAIL_HIGH + 1] as u32;
            (row[fact::VALUE] as u16, value as i32)
        })
        .collect();
    assert_eq!(execution, frame.effect_execution);
}

#[test]
fn manifest_dread_resumes_entry_replacements_before_milling_the_other_card() {
    use crate::{
        flow::decision::{Decision, EffectFrame},
        state::{
            ability::Condition,
            card::{GraveyardMover, ReplacementEffect, ReplacementZone},
        },
    };

    let player = PlayerId(0);
    let opponent = PlayerId(1);
    for two_cards in [false, true] {
        let (mut game, _, _) = fixture(player);
        let entering = game
            .library_from_top(player)
            .find(|&object| game.state[object].name == "Gray Ogre")
            .unwrap();
        let milled = game
            .library_from_top(player)
            .find(|&object| game.state[object].name == "Lightning Bolt")
            .unwrap();
        let own = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        let enemy = game
            .scenario_force_battlefield(opponent, "Mountain", true)
            .unwrap();
        for object in game.library_top_objects(player, usize::MAX) {
            if object != entering && !(two_cards && object == milled) {
                game.move_object(object, ZoneType::Exile);
            }
        }
        let own = game.permanent_object(own).unwrap();
        let enemy = game.permanent_object(enemy).unwrap();
        game.state[own].replacement_effects = vec![ReplacementEffect::EntersWithCounters {
            tapped_if: None,
            on: EntryScope::other_you_control(CardPredicate::creature()),
            kind: CounterKind::PlusOnePlusOne,
            count: 1.into(),
            // The Mountain grants the counter to the entering creature.
            condition: Some(Condition::SourceMatches(CardPredicate::card_type(
                CardType::Land,
            ))),
        }];
        game.state[enemy].replacement_effects = vec![ReplacementEffect::EntersTapped {
            on: EntryScope::opponents_control(CardPredicate::creature()),
        }];
        for source in [own, enemy] {
            game.state[source]
                .replacement_effects
                .push(ReplacementEffect::GraveyardInstead {
                    what: GraveyardMover::all_cards(CardPredicate {
                        card_type: Some(CardType::Instant),
                        ..Default::default()
                    }),
                    to: ReplacementZone::Exile,
                });
        }
        game.run_frame(EffectFrame::new(
            player,
            vec![Effect::ManifestDread, Effect::gain_life(3)],
        ));
        game.tick().unwrap();
        if two_cards {
            checked_command(
                &mut game,
                Action::SelectCard {
                    player,
                    object: entering,
                },
            );
        }
        assert!(matches!(
            &game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { candidates, .. } if candidates.len() == 2
        ));
        assert_eq!(game.state.zones.zone_of(entering), Some(ZoneType::Library));
        assert_eq!(game.state.players[player.0].life, 20);
        checked_command(&mut game, Action::ChooseMode { player, mode: 1 });
        let manifest = game.state.now(entering);
        assert!(game.state[manifest].is_face_down());
        let id = game.state.permanent_of(manifest).unwrap();
        let permanent = game.state.permanents[id].as_ref().unwrap();
        assert!(permanent.tapped);
        assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 1);
        if two_cards {
            assert_eq!(game.state.players[player.0].life, 20);
            assert_eq!(game.state.zones.zone_of(milled), Some(ZoneType::Library));
            assert!(matches!(
                &game.state.suspended_decision.as_ref().unwrap().decision,
                Decision::OrderReplacement { candidates, .. } if candidates.len() == 2
            ));
            checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
            assert_eq!(
                game.state.zones.zone_of(game.state.now(milled)),
                Some(ZoneType::Exile)
            );
        }
        assert_eq!(game.state.players[player.0].life, 23);
        assert!(game.state.suspended_decision.is_none());
    }
}

#[test]
fn surveil_kept_order_retains_private_choices_forks_and_suffix() {
    use crate::agent::observation::Observation;

    for player in [PlayerId(0), PlayerId(1)] {
        let (mut root, _, _) = fixture(player);
        // More than two kept cards exposes an intermediate ordered prefix.
        let looked = root.library_top_objects(player, 4);
        let original_refs: Vec<_> = looked
            .iter()
            .map(|object| root.state.live(root.state.now(*object)))
            .collect();
        stack(
            &mut root,
            Entry::Spell,
            player,
            vec![
                Effect::surveil(4),
                Effect::draw_cards(EffectValue::Fixed(1)),
            ],
            vec![],
            vec![],
        );
        root.resolve_top_of_stack();
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        checked_command(
            &mut root,
            Action::SelectCard {
                player,
                object: looked[0],
            },
        );
        assert_eq!(
            root.state.zones.zone_of(root.state.now(looked[0])),
            Some(ZoneType::Library),
            "selection is private until the partition commits"
        );
        checked_command(&mut root, Action::Decline { player });
        assert_eq!(
            root.state.zones.zone_of(root.state.now(looked[0])),
            Some(ZoneType::Graveyard)
        );
        let before = root.state.deterministic_hash();
        let hand = root.state.zones.size(ZoneType::Hand, player);
        let inspected = |game: &Game, viewer: PlayerId| {
            let observation = Observation::for_player(game, viewer);
            observation
                .agent_cards
                .into_iter()
                .chain(observation.opponent_cards)
                .filter(|object| object.zone == ZoneType::Library)
                .map(|object| object.id)
                .collect::<Vec<_>>()
        };
        assert_eq!(inspected(&root, player).len(), 3);
        assert!(inspected(&root, PlayerId(1 - player.0)).is_empty());
        assert_eq!(
            root.capture_decision(player, 0)
                .unwrap()
                .frames
                .last()
                .unwrap()
                .decision,
            27
        );
        assert_eq!(
            root.decision_context(player).unwrap().stage,
            "order_library_top"
        );
        for order in [
            [looked[3], looked[1], looked[2]],
            [looked[2], looked[3], looked[1]],
        ] {
            let mut branch = root.clone();
            for (index, object) in order.into_iter().enumerate() {
                assert!(!branch
                    .action_space()
                    .unwrap()
                    .actions
                    .iter()
                    .any(|action| matches!(action, Action::Decline { .. })));
                checked_command(&mut branch, Action::SelectCard { player, object });
                if index < 2 {
                    assert_eq!(
                        branch.state.zones.size(ZoneType::Hand, player),
                        hand,
                        "suffix waits for the complete order"
                    );
                    assert_eq!(branch.state.stack_objects.len(), 1);
                    assert_eq!(
                        inspected(&branch, player).len(),
                        3,
                        "chosen prefix stays visible"
                    );
                    assert!(inspected(&branch, PlayerId(1 - player.0)).is_empty());
                    let frames = branch.capture_decision(player, 0).unwrap().frames;
                    assert_eq!(frames.last().unwrap().mode, Some(index + 1));
                    let mut sampled = branch.clone();
                    sampled.determinize(player, 119).unwrap();
                    assert_eq!(
                        sampled.library_top_objects(player, 3),
                        branch.library_top_objects(player, 3)
                    );
                }
            }
            assert_eq!(
                branch.state.zones.zone_of(branch.state.now(order[0])),
                Some(ZoneType::Hand)
            );
            assert_eq!(branch.library_top_objects(player, 2), order[1..]);
            for object in &order[1..] {
                let index = looked
                    .iter()
                    .position(|candidate| candidate == object)
                    .unwrap();
                assert_eq!(
                    branch.state.live(branch.state.now(*object)),
                    original_refs[index],
                    "reorder is not a zone change"
                );
            }
            assert_eq!(branch.state.zones.size(ZoneType::Hand, player), hand + 1);
            assert!(branch.state.stack_objects.is_empty());
            assert!(branch.state.suspended_decision.is_none());
            assert_eq!(
                branch
                    .state
                    .events
                    .iter()
                    .filter(|event| matches!(event, GameEvent::SpellResolved { .. }))
                    .count(),
                1
            );
            assert_eq!(root.state.deterministic_hash(), before);
        }
    }
}

#[test]
fn cost_effect_completion_retains_output_and_parent_payment_across_choices() {
    use crate::flow::decision::{Decision, EffectFrame, ManaProduction, SuspendedResolution};
    use crate::flow::payment::{CostComponent, PaymentProgress};
    use crate::state::mana::{Mana, ManaCost};

    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.state.permanents[source].as_ref().unwrap().object;
    let source_ref = game.permanent_object(source).unwrap();
    let looked = game.library_top_objects(player, 2);
    let caller = SuspendedResolution {
        frame: EffectFrame::new(player, vec![Effect::gain_life(3)]),
        decision: Decision::ManaChoice {
            player,
            choices: vec![Mana::parse("U"), Mana::parse("B")],
            production: ManaProduction::Output {
                source: None,
                tapped: None,
                then: vec![],
            },
            resume: Some(Box::new(Decision::Payment(PaymentProgress::new(
                player,
                vec![CostComponent::mana(ManaCost::parse("{1}"))],
                vec![Effect::gain_life(2)],
                vec![],
            )))),
        },
    };
    let mut child = EffectFrame::new(player, vec![Effect::sacrifice_this(), Effect::surveil(2)]);
    child.bind_source(Some(object), Some(source_ref));
    // A rules-level child choice isolates completion ownership. Entry
    // replacement suspension is a separate event-batch integration witness.
    game.run_before_decision(child, caller.clone());
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(
        game.state.zones.zone_of(game.state.now(object)),
        Some(ZoneType::Graveyard)
    );
    let after_sacrifice = game.state.deterministic_hash();
    let frames = game.capture_decision(player, 0).unwrap().frames;
    let obligations: Vec<_> = frames
        .iter()
        .filter(|frame| frame.kind == 6)
        .map(|frame| frame.decision)
        .collect();
    assert_eq!(
        obligations,
        [1, 3, 22],
        "payment and output callers precede the active child"
    );
    assert_eq!(game.state.players[player.0].mana_pool.total(), 0);
    assert!(!game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .any(|action| matches!(action, Action::ChooseMode { .. })));
    let mut fork = game.clone();
    checked_command(&mut fork, Action::Decline { player });
    for object in looked.iter().rev() {
        checked_command(
            &mut fork,
            Action::SelectCard {
                player,
                object: *object,
            },
        );
    }
    assert_eq!(fork.state.suspended_decision, Some(caller));
    assert_eq!(
        fork.state.players[player.0].life, 20,
        "parent suffix has not executed"
    );
    assert_eq!(
        fork.state.players[player.0].mana_pool.total(),
        0,
        "output remains an explicit choice"
    );
    checked_command(&mut fork, Action::ChooseMode { player, mode: 0 });
    assert_eq!(fork.state.players[player.0].mana_pool, Mana::parse("U"));
    checked_command(&mut fork, Action::PayCost { player });
    assert_eq!(fork.state.players[player.0].mana_pool.total(), 0);
    assert_eq!(
        fork.state.players[player.0].life, 25,
        "paid branch and parent suffix each ran once"
    );
    assert_eq!(fork.state.events.iter().filter(|event| matches!(event, GameEvent::PermanentSacrificed { object_id: sacrificed, .. } if *sacrificed == object)).count(), 1);
    assert_eq!(game.state.deterministic_hash(), after_sacrifice);
}

/// A library reveal names one appearance, even if another watched card
/// shares its census bit or the same appearance occurs at multiple indices.
#[test]
fn a_library_reveal_names_every_watched_occurrence_of_only_that_object() {
    let (mut game, _, _) = fixture(PlayerId(0));
    let library: Vec<_> = [PlayerId(0), PlayerId(1)]
        .into_iter()
        .flat_map(|player| game.library_from_top(player))
        .collect();
    let (shown, hidden) = library
        .iter()
        .find_map(|&a| {
            library
                .iter()
                .find(|b| a.slot().abs_diff(b.slot()) == 64)
                .map(|&b| (a, b))
        })
        .expect("two library slots sharing their low six bits");

    game.reveal_cards(&[shown]);
    for count in [3, 19, 66] {
        let mut watch = vec![hidden; count];
        watch[0] = shown;
        watch[count - 1] = shown;
        for (object, named) in game.object_references(&watch) {
            assert_eq!(named, object == shown);
        }
    }
}

/// A player who ordered the top of their own library knows that order until
/// a draw, shuffle or move disturbs it: no sampled world may contradict it.
#[test]
fn own_ordered_library_top_survives_hidden_world_sampling() {
    for player in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(player);
        stack(
            &mut game,
            Entry::Spell,
            player,
            vec![Effect::surveil(4)],
            vec![],
            vec![],
        );
        game.resolve_top_of_stack();
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let observation = crate::agent::observation::Observation::for_player(&game, player);
        assert_eq!(
            observation
                .agent
                .unseen_counts
                .as_ref()
                .unwrap()
                .values()
                .sum::<u32>() as usize,
            game.state.zones.size(ZoneType::Library, player) - 4
        );
        checked_command(&mut game, Action::Decline { player });
        while game.state.suspended_decision.is_some() {
            let choice = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .rev()
                .find(|action| matches!(action, Action::SelectCard { .. }))
                .cloned()
                .expect("ordering offers a card");
            checked_command(&mut game, choice);
        }
        let definitions = |game: &Game| -> Vec<_> {
            game.library_top_objects(player, 4)
                .into_iter()
                .map(|object| game.state[object].definition_id)
                .collect()
        };
        let known = definitions(&game);
        game.refresh_priority_actions(player);
        let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&game, player);
        assert_eq!(
            crate::agent::observation::Observation::for_player(&game, player)
                .agent
                .known_library
                .len(),
            4
        );
        for seed in 0..64 {
            let mut sampled = game.clone();
            sampled.determinize(player, seed).unwrap();
            assert_eq!(
                definitions(&sampled),
                known,
                "seed {seed} sampled a library top its owner knows is impossible"
            );
            let materialized = space
                .materialize_index(
                    &game,
                    0,
                    seed,
                    crate::possible_worlds::MaterializeMode::PreserveViewerRoot,
                )
                .unwrap();
            assert_eq!(definitions(&materialized), known);
        }
        game.draw_cards(player, 1);
        for seed in 0..16 {
            let mut sampled = game.clone();
            sampled.determinize(player, seed).unwrap();
            assert_eq!(&definitions(&sampled)[..3], &known[1..]);
        }
        game.shuffle_library(player);
        assert!(game.state.players[player.0].known_library.is_empty());
    }
}

#[test]
fn retained_inspection_survives_nested_choices_and_hidden_world_sampling() {
    use crate::agent::observation::Observation;
    use crate::flow::decision::{Decision, EffectFrame, FrameCompletion, SuspendedResolution};

    for player in [PlayerId(0), PlayerId(1)] {
        let opponent = PlayerId(1 - player.0);
        let (mut game, _, _) = fixture(player);
        let looked = game.library_top_objects(player, 3);
        let caller = SuspendedResolution {
            frame: EffectFrame::new(player, vec![Effect::gain_life(2)]),
            decision: Decision::OrderLibrary {
                player,
                object_ids: looked.clone(),
                next: 0,
                end: LibraryEnd::Top,
            },
        };
        let mut parent = EffectFrame::new(opponent, vec![]);
        parent.completion = FrameCompletion::Decision(Box::new(caller.clone()));
        let mut child = EffectFrame::new(opponent, vec![pause()]);
        child.completion = FrameCompletion::Frame(Box::new(parent));
        game.run_frame(child);
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let visible_library = |game: &Game, viewer| {
            let obs = Observation::for_player(game, viewer);
            obs.agent_cards
                .into_iter()
                .chain(obs.opponent_cards)
                .filter(|object| object.zone == ZoneType::Library)
                .map(|object| object.id)
                .collect::<Vec<_>>()
        };
        let expected = looked
            .iter()
            .map(|object| game.state[*object].id.0 as i32)
            .collect::<Vec<_>>();
        assert_eq!(visible_library(&game, player), expected);
        assert!(visible_library(&game, opponent).is_empty());
        let original = game.state.deterministic_hash();
        let mut sampled = game.clone();
        sampled.determinize(player, 241).unwrap();
        assert_eq!(sampled.library_top_objects(player, 3), looked);
        assert_eq!(visible_library(&sampled, player), expected);
        checked_command(
            &mut sampled,
            Action::ChooseMode {
                player: opponent,
                mode: 0,
            },
        );
        assert_eq!(sampled.state.suspended_decision, Some(caller));
        for object in looked.iter().rev() {
            checked_command(
                &mut sampled,
                Action::SelectCard {
                    player,
                    object: *object,
                },
            );
        }
        assert_eq!(
            sampled.library_top_objects(player, 3),
            looked.into_iter().rev().collect::<Vec<_>>()
        );
        assert_eq!(sampled.state.players[player.0].life, 22);
        assert!(sampled.state.suspended_decision.is_none());
        assert!(
            visible_library(&sampled, player).is_empty(),
            "permission ends with its owner"
        );
        assert_eq!(game.state.deterministic_hash(), original);
    }
}

#[test]
fn retained_search_permission_preserves_decision_membership_until_caller_finishes() {
    use crate::agent::observation::Observation;
    use crate::flow::decision::{Decision, EffectFrame, SuspendedResolution};

    for player in [PlayerId(0), PlayerId(1)] {
        let opponent = PlayerId(1 - player.0);
        let (mut game, _, _) = fixture(player);
        let manifests = ["Gray Ogre", "Lightning Bolt"].map(|name| {
            let object = game
                .state
                .zone_cards(ZoneType::Library, opponent)
                .map(|card| game.state.object_of(card))
                .find(|&object| game.state[object].name == name)
                .unwrap();
            game.manifest(object, opponent)
        });
        let hand = game
            .state
            .zones
            .zone_objects(ZoneType::Hand, opponent)
            .to_vec();
        let library = game
            .state
            .zones
            .zone_objects(ZoneType::Library, opponent)
            .to_vec();
        let caller = SuspendedResolution {
            frame: EffectFrame::new(player, vec![]),
            decision: Decision::SearchNamed {
                player,
                owner: opponent,
                name: Some("Mountain".into()),
                remaining: Some(1),
                any_number: false,
            },
        };
        game.run_before_decision(EffectFrame::new(opponent, vec![pause()]), caller);
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        assert!(game.searches_private_zones(player, opponent));
        let obs = Observation::for_player(&game, player);
        assert_eq!(
            obs.opponent_cards
                .iter()
                .filter(|object| object.zone == ZoneType::Hand)
                .count(),
            hand.len()
        );
        assert_eq!(
            obs.opponent_cards
                .iter()
                .filter(|object| object.zone == ZoneType::Library)
                .count(),
            library.len()
        );
        let first_printing = game.state[manifests[0]].retained_base().0;
        assert!((242..258).any(|seed| {
            game.determinize(player, seed).unwrap();
            game.state[manifests[0]].retained_base().0 != first_printing
        }));
        assert_eq!(
            game.state
                .zones
                .zone_objects(ZoneType::Hand, opponent)
                .to_vec(),
            hand
        );
        assert_eq!(
            game.state
                .zones
                .zone_objects(ZoneType::Library, opponent)
                .to_vec(),
            library
        );
        checked_command(
            &mut game,
            Action::ChooseMode {
                player: opponent,
                mode: 0,
            },
        );
        assert!(game.searches_private_zones(player, opponent));
        checked_command(&mut game, Action::Decline { player });
        assert!(!game.searches_private_zones(player, opponent));
        let obs = Observation::for_player(&game, player);
        assert!(obs
            .opponent_cards
            .iter()
            .all(|object| object.zone != ZoneType::Hand && object.zone != ZoneType::Library));
    }
}

#[test]
fn hypothesize_decklist_library_only_search_redraws_unseen_hand_and_manifest() {
    use crate::{
        flow::decision::{EffectFrame, ResolutionTarget},
        possible_worlds::{HiddenHandConstraints, MaterializeMode, PossibleWorldSpace},
        state::{
            deck::Deck,
            player::{DecklistDisclosure, GameSetup},
        },
    };
    let owner = PlayerId(1);
    let viewer = PlayerId(0);
    let main = BTreeMap::from([("Gray Ogre".into(), 1), ("Mountain".into(), 19)]);
    for disclosure in [DecklistDisclosure::Open, DecklistDisclosure::Closed] {
        let mut setup = GameSetup::from(vec![
            PlayerConfig::new("viewer", BTreeMap::from([("Island".into(), 20)])),
            PlayerConfig::new("owner", main.clone()),
        ]);
        setup.decklists = disclosure.into();
        let mut source = Game::new(setup, 44, false);
        source.keep_opening_hands();
        let ogre = fixture_card(&source, owner, "Gray Ogre");
        source.state.place_object(ogre, owner, ZoneType::Library);
        let manifested = source.manifest(ogre, owner);
        let mountain = source.state.zones.zone_objects(ZoneType::Library, owner)[0];
        let _ = source
            .reveal_object_to_hand(
                source.latest_appearance(mountain).unwrap(),
                owner,
                Default::default(),
            )
            .unwrap();
        let mut search = EffectFrame::new(
            viewer,
            vec![Effect::SelectObjects {
                may: false,
                distinct_names: false,
                random: false,
                from: ObjectSelector::ZoneOf {
                    player: crate::state::ability::PlayerSelector::target(TargetSpec::opponent()),
                    zone: ZoneType::Library,
                },
                predicate: Box::new(CardPredicate::default()),
                max_total_mana_value: None,
                exact_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 0,
                max: 1.into(),
                effects: vec![Effect::exile(ObjectSelector::Selected)],
                if_declined: vec![],
                slot_per_color: false,
            }],
        );
        search.targets.push(ResolutionTarget {
            target: Target::Player(owner),
            requirement: 0,
            legal: true,
            division: 0,
        });
        source.run_frame(search);
        source.publish_action_space(source.suspended_decision_action_space().unwrap());
        let before = source.semantic_decision_frame().unwrap();
        let library = source
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .to_vec();
        let mut branch = if disclosure == DecklistDisclosure::Closed {
            let known = source.known_decklist(viewer).unwrap();
            assert!(source.determinize(viewer, 4).is_err());
            let mut hypothesis = main.clone();
            hypothesis.remove("Gray Ogre");
            hypothesis.insert("Hill Giant".into(), 1);
            source
                .hypothesize_decklist(&known, &Deck::new(hypothesis, BTreeMap::new()), 12)
                .unwrap()
        } else {
            source.clone()
        };
        let hidden_name = if disclosure == DecklistDisclosure::Closed {
            "Hill Giant"
        } else {
            "Gray Ogre"
        };
        let constraints = HiddenHandConstraints::for_viewer(&branch, viewer);
        assert_eq!(
            constraints.known_hand,
            BTreeMap::from([("Mountain".into(), 1)])
        );
        assert_eq!(constraints.pool[hidden_name], 1);
        assert_eq!(
            constraints.pool.values().sum::<u32>(),
            constraints.hand_size + 1
        );
        let space = PossibleWorldSpace::for_viewer(&branch, viewer);
        let world = space
            .worlds()
            .iter()
            .position(|world| world.hand.contains_key(hidden_name))
            .unwrap();
        let exact = space
            .materialize_index(&branch, world, 91, MaterializeMode::PreserveViewerRoot)
            .unwrap();
        let hand_has_hidden_name = |game: &Game| {
            game.state
                .zones
                .zone_objects(ZoneType::Hand, owner)
                .iter()
                .any(|object| game.state[*object].name == hidden_name)
        };
        assert!(hand_has_hidden_name(&exact));
        assert!((0..16).any(|seed| {
            branch.determinize(viewer, seed).unwrap();
            hand_has_hidden_name(&branch)
        }));
        for sampled in [branch, exact] {
            assert_eq!(
                sampled
                    .state
                    .zones
                    .zone_objects(ZoneType::Library, owner)
                    .to_vec(),
                library
            );
            assert_eq!(sampled.state[manifested].retained_base().1.name, "Mountain");
            assert_eq!(
                sampled.semantic_decision_frame().unwrap().fingerprint,
                before.fingerprint
            );
            assert!(sampled.hand_knowledge_holds(owner));
        }
    }
}

#[test]
fn hypothesize_decklist_private_look_can_decline_after_eligible_card_disappears() {
    use crate::{
        flow::decision::EffectFrame,
        state::{
            deck::Deck,
            player::{DecklistDisclosure, GameSetup},
        },
    };
    let owner = PlayerId(1);
    let viewer = PlayerId(0);
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("viewer", BTreeMap::from([("Island".into(), 20)])),
        PlayerConfig::new("owner", BTreeMap::from([("Gray Ogre".into(), 20)])),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut source = Game::new(setup, 7, false);
    source.keep_opening_hands();
    source.run_frame(EffectFrame::new(
        owner,
        vec![Effect::look_at_top(
            3,
            CardPredicate::creature(),
            1,
            1,
            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
            LibraryEnd::BottomRandom,
        )],
    ));
    source.publish_action_space(source.suspended_decision_action_space().unwrap());
    assert!(source
        .action_space()
        .unwrap()
        .actions
        .iter()
        .any(|action| matches!(action, Action::SelectCard { .. })));
    let known = source.known_decklist(viewer).unwrap();
    let deck = Deck::new(BTreeMap::from([("Mountain".into(), 20)]), BTreeMap::new());
    let mut branch = source.hypothesize_decklist(&known, &deck, 72).unwrap();
    assert_eq!(
        branch.action_space().unwrap().actions,
        [Action::Decline { player: owner }]
    );
    checked_command(&mut branch, Action::Decline { player: owner });
}

#[test]
fn hypothesize_decklist_and_determinize_refuse_an_unseen_discard_replacement() {
    use crate::{
        flow::{
            decision::{Decision, EffectFrame},
            proposed_event::{DiscardCause, EventBinding},
        },
        state::{
            card::{GraveyardMover, ReplacementEffect, ReplacementZone},
            deck::Deck,
            player::{DecklistDisclosure, GameSetup},
        },
    };
    let owner = PlayerId(1);
    let viewer = PlayerId(0);
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("viewer", BTreeMap::from([("Gray Ogre".into(), 20)])),
        PlayerConfig::new(
            "owner",
            BTreeMap::from([("Gray Ogre".into(), 19), ("Mountain".into(), 1)]),
        ),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut source = Game::new(setup, 7, false);
    source.keep_opening_hands();
    for to in [
        ReplacementZone::Exile,
        ReplacementZone::OwnerLibrary {
            end: None,
            reveal: false,
        },
    ] {
        let permanent = source
            .scenario_force_battlefield(viewer, "Gray Ogre", true)
            .unwrap();
        let object = source.permanent_object(permanent).unwrap();
        source.state[object]
            .replacement_effects
            .push(ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::all_cards(CardPredicate::creature()),
                to,
            });
        if to == ReplacementZone::Exile {
            source.state[object]
                .replacement_effects
                .push(ReplacementEffect::GraveyardInstead {
                    what: GraveyardMover::all_cards(CardPredicate {
                        card_type: Some(CardType::Land),
                        ..Default::default()
                    }),
                    to,
                });
        }
    }
    let land = fixture_card(&source, owner, "Mountain");
    let creature = source.library_from_top(viewer).next().unwrap();
    source.state.place_object(land, owner, ZoneType::Hand);
    source.state.place_object(creature, viewer, ZoneType::Hand);
    let mut frame = EffectFrame::new(owner, vec![]);
    frame.batch =
        Some(source.discard_batch(EventBinding::None, DiscardCause::Cleanup, [creature, land]));
    source.run_frame(frame);
    let suspended = source.state.suspended_decision.as_ref().unwrap();
    assert!(
        matches!(&suspended.decision, Decision::OrderReplacement { player, candidates } if *player == viewer && candidates.len() == 2)
    );
    let batch = suspended.frame.batch.as_ref().unwrap();
    assert_eq!(batch.cursor, 0);
    assert_eq!(batch.events[1].applied.len(), 1);
    assert_eq!(source.state.zones.zone_of(land), Some(ZoneType::Hand));
    source.publish_action_space(source.suspended_decision_action_space().unwrap());
    let known = source.known_decklist(viewer).unwrap();
    assert!(known.known_main.is_empty());
    let deck = Deck::new(BTreeMap::from([("Hill Giant".into(), 20)]), BTreeMap::new());
    let expected = "cannot sample while an unseen opponent card move is resolving replacements";
    assert!(matches!(
        source.hypothesize_decklist(&known, &deck, 11),
        Err(crate::known_decklist::HypothesisError::Agent(error)) if error.0 == expected
    ));
    source.state.disclosure = DecklistDisclosure::Open;
    assert_eq!(source.determinize(viewer, 11).unwrap_err().0, expected);
}

#[test]
fn hypothesize_decklist_and_determinize_refuse_retained_hidden_payments() {
    use crate::{
        flow::{
            decision::{
                Decision, EffectFrame, FrameCompletion, ManaProduction, SpendCompletion,
                SuspendedResolution,
            },
            game::PendingChoice,
            payment::{CostComponent, Operation, Payment},
        },
        known_decklist::HypothesisError,
        state::{card::ActivationZone, deck::Deck, player::DecklistDisclosure},
    };
    let viewer = PlayerId(0);
    let owner = PlayerId(1);
    let (mut source, _, _) = fixture(owner);
    let spell = fixture_card(&source, owner, "Lightning Bolt");
    source.state.place_object(spell, owner, ZoneType::Hand);
    let announce = |game: &mut Game, card| {
        let (object, cast) = game
            .announce_spell_on_stack(owner, card, Default::default())
            .unwrap();
        Payment {
            stage: Default::default(),
            operation: Operation::Spell {
                object,
                cast,
                next_spell_costs: Vec::new(),
            },
            owed: Vec::new(),
            receipt: Default::default(),
        }
    };
    let mut casting = source.clone();
    let payment = announce(&mut casting, spell);
    let activated = source
        .prepare_card_activated_ability(
            owner,
            source.state.card_of(spell).unwrap(),
            0,
            EffectiveActivation::printed(
                0,
                ActivatedAbilityDefinition {
                    zone: ActivationZone::Hand,
                    ..Default::default()
                },
            ),
            &Default::default(),
            0,
        )
        .unwrap();
    let deck = Deck::new(
        source.state.players[owner.0]
            .deck
            .iter()
            .fold(BTreeMap::new(), |mut counts, &card| {
                *counts
                    .entry(source.state[source.state.object_of(card)].name.clone())
                    .or_default() += 1;
                counts
            }),
        BTreeMap::new(),
    );
    let mana_spend = |completion| Decision::ManaSpend {
        player: owner,
        cost: Default::default(),
        spent: Default::default(),
        completion: Box::new(completion),
    };
    let casting_or_activating = "cannot sample while the opponent is casting or activating";
    for (label, root, completion, resume, expected) in [
        (
            "cost step",
            &casting,
            FrameCompletion::CostStep {
                payment: Box::new(payment.clone()),
                delve: None,
            },
            None,
            casting_or_activating,
        ),
        (
            "paid",
            &casting,
            FrameCompletion::StateBased {
                next: Box::new(FrameCompletion::Paid {
                    player: owner,
                    payment: payment.clone(),
                }),
            },
            None,
            casting_or_activating,
        ),
        (
            "activated",
            &source,
            FrameCompletion::Activated {
                ability: activated,
                source_after_cost: Some(spell),
                cycling: false,
                exhaust: false,
            },
            None,
            casting_or_activating,
        ),
        (
            "announced",
            &casting,
            FrameCompletion::Continue,
            Some(mana_spend(SpendCompletion::Announced(payment.clone()))),
            casting_or_activating,
        ),
        (
            "foretell",
            &source,
            FrameCompletion::Continue,
            Some(mana_spend(SpendCompletion::Foretell(
                source.state.card_of(spell).unwrap(),
            ))),
            "cannot sample while the opponent is foretelling",
        ),
    ] {
        let mut game = root.clone();
        game.state.disclosure = DecklistDisclosure::Closed;
        *game.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame: EffectFrame {
                completion,
                ..EffectFrame::new(owner, Vec::new())
            },
            decision: Decision::ManaChoice {
                player: owner,
                choices: vec![Default::default()],
                production: ManaProduction::Output {
                    source: None,
                    tapped: None,
                    then: vec![],
                },
                resume: resume.map(Box::new),
            },
        });
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        assert!(game.pending_choice.is_none(), "{label}");
        assert!(!game.pinned_objects(viewer).contains(&spell), "{label}");
        let known = game.known_decklist(viewer).unwrap();
        assert!(
            matches!(
                game.hypothesize_decklist(&known, &deck, 7),
                Err(HypothesisError::Agent(error)) if error.0 == expected
            ),
            "{label}"
        );
        game.state.disclosure = DecklistDisclosure::Open;
        assert_eq!(
            game.determinize(viewer, 7).unwrap_err().0,
            expected,
            "{label}"
        );
    }

    let check = |mut game: Game| {
        game.state.disclosure = DecklistDisclosure::Closed;
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        assert_eq!(game.action_space().unwrap().player, Some(viewer));
        let known = game.known_decklist(viewer).unwrap();
        assert!(matches!(
            game.hypothesize_decklist(&known, &deck, 7),
            Err(HypothesisError::Agent(error)) if error.0 == casting_or_activating
        ));
        game.state.disclosure = DecklistDisclosure::Open;
        assert_eq!(
            game.determinize(viewer, 7).unwrap_err().0,
            casting_or_activating
        );
    };
    let mana_choice = || Decision::ManaChoice {
        player: viewer,
        choices: vec![Default::default()],
        production: ManaProduction::Output {
            source: None,
            tapped: None,
            then: vec![],
        },
        resume: None,
    };
    let mut nested = casting;
    nested.pending_choice = Some(PendingChoice::Pay {
        player: owner,
        payment: Box::new(Payment {
            owed: vec![CostComponent::Mana {
                cost: crate::state::mana::ManaCost::parse("{R}"),
                help: Default::default(),
            }],
            ..payment.clone()
        }),
    });
    *nested.state.suspended_decision_mut() = Some(SuspendedResolution {
        frame: EffectFrame::new(owner, Vec::new()),
        decision: mana_choice(),
    });
    check(nested);

    let exiled = source.move_object(spell, ZoneType::Exile);
    record_foretold(&mut source, exiled, owner, None);
    assert!(source.hides_face_down_exile(exiled, viewer));
    for saved_caller in [false, true] {
        let mut game = source.clone();
        let payment = announce(&mut game, exiled);
        let paid = SuspendedResolution {
            frame: EffectFrame {
                completion: FrameCompletion::Paid {
                    player: owner,
                    payment,
                },
                ..EffectFrame::new(owner, Vec::new())
            },
            decision: mana_choice(),
        };
        if saved_caller {
            *game.state.cast_caller_mut() = Some(Box::new(paid));
            *game.state.suspended_decision_mut() = Some(SuspendedResolution {
                frame: EffectFrame::new(owner, Vec::new()),
                decision: mana_choice(),
            });
        } else {
            *game.state.suspended_decision_mut() = Some(paid);
        }
        check(game);
    }
}

#[test]
fn hypothesize_decklist_matching_detects_a_foretold_and_selected_copy_conflict() {
    use crate::{
        flow::decision::EffectFrame,
        known_decklist::HypothesisError,
        state::{
            deck::Deck,
            player::{DecklistDisclosure, GameSetup},
        },
    };
    let owner = PlayerId(1);
    let viewer = PlayerId(0);
    let deck = |comets: usize| {
        Deck::new(
            BTreeMap::from([
                ("Sozin's Comet".into(), comets),
                ("Mountain".into(), 20 - comets),
            ]),
            BTreeMap::new(),
        )
    };
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("viewer", BTreeMap::from([("Island".into(), 20)])),
        PlayerConfig::new("owner", deck(3).main),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut source = Game::new(setup, 12, false);
    source.keep_opening_hands();
    let comets: Vec<_> = source
        .state
        .latest_objects()
        .filter_map(|(object, state)| {
            (state.owner == owner && state.name == "Sozin's Comet").then_some(object)
        })
        .collect();
    source.state.place_object(comets[0], owner, ZoneType::Hand);
    source.complete_foretell(owner, source.state.card_of(comets[0]).unwrap());
    for &comet in &comets[1..] {
        source.state.place_object(comet, owner, ZoneType::Library);
    }
    source.run_frame(EffectFrame::new(
        owner,
        vec![Effect::search_library(
            CardPredicate {
                named: Some("Sozin's Comet".into()),
                ..Default::default()
            },
            2.into(),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
    ));
    source.publish_action_space(source.suspended_decision_action_space().unwrap());
    checked_command(
        &mut source,
        Action::SelectCard {
            player: owner,
            object: comets[1],
        },
    );
    let known = source.known_decklist(viewer).unwrap();
    assert!(known.known_main.is_empty());
    assert!(matches!(
        source.hypothesize_decklist(&known, &deck(1), 2),
        Err(HypothesisError::InfeasibleHypothesis)
    ));
    let mut branch = source.hypothesize_decklist(&known, &deck(2), 2).unwrap();
    checked_command(&mut branch, Action::Decline { player: owner });
    assert_eq!(
        branch
            .hidden_commitments(viewer)
            .hidden_slots(&branch, owner)
            .exile_counts(),
        (1, 0)
    );
    assert!(branch
        .state
        .zones
        .zone_objects(ZoneType::Hand, owner)
        .iter()
        .any(|object| branch.state[*object].name == "Sozin's Comet"));
}

#[test]
fn surveil_commits_the_partition_once_and_announces_only_after_kept_order() {
    for player in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(player);
        let objects = game.library_top_objects(player, 4);
        stack(
            &mut game,
            Entry::Spell,
            player,
            vec![Effect::surveil(4), Effect::gain_life(3)],
            vec![],
            vec![],
        );
        game.resolve_top_of_stack();
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let surveils = |game: &Game| {
            game.state
                .events
                .iter()
                .filter(|event| matches!(event, GameEvent::Surveilled { .. }))
                .count()
        };
        for object in &objects[..2] {
            checked_command(
                &mut game,
                Action::SelectCard {
                    player,
                    object: *object,
                },
            );
            assert_eq!(game.library_top_objects(player, 4), objects);
            assert_eq!(surveils(&game), 0);
            assert_eq!(game.state.players[player.0].life, 20);
        }
        checked_command(&mut game, Action::Decline { player });
        assert!(objects[..2].iter().all(|object| game
            .state
            .zones
            .zone_of(game.state.now(*object))
            == Some(ZoneType::Graveyard)));
        assert_eq!(surveils(&game), 0, "ordering is still part of surveil");
        let events_before = game.state.events.len();
        for object in objects[2..].iter().rev() {
            checked_command(
                &mut game,
                Action::SelectCard {
                    player,
                    object: *object,
                },
            );
        }
        assert_eq!(surveils(&game), 1);
        assert_eq!(game.state.players[player.0].life, 23);
        assert!(
            matches!(game.state.events[events_before], GameEvent::Surveilled { player: who } if who == player)
        );
        for object in &objects[..2] {
            assert_eq!(
                game.state
                    .events
                    .iter()
                    .filter(|event| matches!(event,
                GameEvent::CardMoved { departed: Some(moved), to: ZoneType::Graveyard, .. } if moved == object))
                    .count(),
                1
            );
        }
    }
}

#[test]
fn library_keyword_completion_handles_empty_libraries_and_zero_counts() {
    for scry in [false, true] {
        for count in [0, 2] {
            let (mut game, _, _) = fixture(PlayerId(0));
            for object in game.library_top_objects(PlayerId(0), usize::MAX) {
                game.move_object(object, ZoneType::Graveyard);
            }
            stack(
                &mut game,
                Entry::Spell,
                PlayerId(0),
                vec![if scry {
                    Effect::Scry { count }
                } else {
                    Effect::surveil(count as i32)
                }],
                vec![],
                vec![],
            );
            game.resolve_top_of_stack();
            assert!(game.state.suspended_decision.is_none());
            assert_eq!(
                game.state
                    .events
                    .iter()
                    .filter(|event| matches!(
                        event,
                        GameEvent::Scried { .. } | GameEvent::Surveilled { .. }
                    ))
                    .count(),
                usize::from(count > 0)
            );
        }
    }
}

#[test]
fn destruction_count_survives_a_child_returning_one_of_the_destroyed_creatures() {
    let player = PlayerId(0);
    let (mut game, first, _) = fixture(player);
    let victim = game.permanent_object(first).unwrap();
    stack(
        &mut game,
        Entry::Spell,
        player,
        vec![
            Effect::destroy(ObjectSelector::each(ObjectClause::creature())),
            Effect::SelectObjects {
                may: false,
                distinct_names: false,
                random: false,
                from: ObjectSelector::Moved,
                predicate: Box::new(CardPredicate::creature()),
                max_total_mana_value: None,
                exact_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 1,
                max: EffectValue::Fixed(1),
                effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
                if_declined: vec![],
                slot_per_color: false,
            },
            Effect::gain_life(ObjectSelector::Moved.count()),
        ],
        vec![],
        vec![],
    );
    game.resolve_top_of_stack();
    let choice = Action::SelectCard {
        player,
        object: game.state.now(victim),
    };
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    checked_command(&mut game, choice);
    assert_eq!(
        game.state.zones.zone_of(game.state.now(victim)),
        Some(ZoneType::Hand)
    );
    assert_eq!(game.state.players[player.0].life, 22);
}

#[test]
fn gain_control_binds_only_permanents_that_changed_controller() {
    use crate::state::ability::PlayerSelector;

    let player = PlayerId(0);
    let (mut game, first, second) = fixture(player);
    let own = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    stack(
        &mut game,
        Entry::Spell,
        player,
        vec![
            Effect::GainControl {
                player: PlayerSelector::You,
                what: ObjectSelector::each(ObjectClause::creature()),
                duration: EffectDuration::Indefinite,
            },
            Effect::put_counters(ObjectSelector::Moved, CounterKind::PlusOnePlusOne, 1),
        ],
        vec![],
        vec![],
    );
    game.resolve_top_of_stack();
    for (id, counters) in [(first, 1), (second, 1), (own, 0)] {
        let permanent = game.live_permanent(id);
        assert_eq!(permanent.controller, player);
        assert_eq!(
            permanent.counter_count(CounterKind::PlusOnePlusOne),
            counters
        );
        assert!(game
            .effects_on(id)
            .any(|effect| effect.modification == Modification::Control));
    }
}

#[test]
fn divided_counters_read_each_player_and_permanent_slot() {
    use super::{EffectFrame, ResolutionTarget};

    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let (mut game, creature, _) = fixture(you);
    let mut frame = EffectFrame::new(
        you,
        vec![Effect::put_counters(
            ObjectSelector::ClauseTarget(0),
            CounterKind::Charge,
            EffectValue::TargetDivision,
        )],
    );
    frame.targets = [
        (Target::Permanent(creature), 2, true),
        (Target::Player(opponent), 3, true),
        (Target::Player(you), 4, false),
    ]
    .map(|(target, division, legal)| ResolutionTarget {
        target,
        division,
        legal,
        requirement: 0,
    })
    .into();
    game.run_frame(frame);
    assert_eq!(
        game.state.permanents[creature]
            .as_ref()
            .unwrap()
            .counters
            .get(CounterKind::Charge),
        2
    );
    assert_eq!(game.state.players[0].counters.get(CounterKind::Charge), 0);
    assert_eq!(game.state.players[1].counters.get(CounterKind::Charge), 3);
}

#[test]
fn mill_uses_one_player_selector_and_skips_illegal_clause_slots() {
    use super::{EffectFrame, ResolutionTarget};
    use crate::state::ability::PlayerSelector;

    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let player_target = |target, requirement, legal| ResolutionTarget {
        target: Target::Player(target),
        requirement,
        legal,
        division: 0,
    };
    let mill = |player| Effect::MillCards {
        player,
        count: 2.into(),
    };
    for (effect, slots, expected) in [
        (Effect::mill(2), vec![], [2, 0]),
        (mill(PlayerSelector::EachPlayer), vec![], [2, 2]),
        (
            mill(PlayerSelector::target(TargetSpec::player())),
            vec![player_target(opponent, 0, true)],
            [0, 2],
        ),
        (
            mill(PlayerSelector::TargetClause(1)),
            vec![
                player_target(you, 0, true),
                player_target(you, 1, false),
                player_target(opponent, 1, true),
            ],
            [0, 2],
        ),
        (
            mill(PlayerSelector::TargetClause(1)),
            vec![player_target(opponent, 1, false)],
            [0, 0],
        ),
    ] {
        let (mut game, _, _) = fixture(you);
        let size = |game: &Game| {
            [you, opponent].map(|p| game.state.zones.zone_objects(ZoneType::Library, p).len())
        };
        let before = size(&game);
        let mut frame = EffectFrame::new(you, vec![effect]);
        frame.targets = slots;
        game.run_frame(frame);
        let after = size(&game);
        assert_eq!([before[0] - after[0], before[1] - after[1]], expected);
    }
}

/// CR 701.17b drops only the mill; the other options keep their own effects.
#[test]
fn choose_one_drops_an_unaffordable_mill_and_keeps_the_other_options() {
    let you = PlayerId(0);
    let size = |game: &Game, zone| game.state.zones.zone_objects(zone, you).len();
    for (mode, drawn) in [(0, 1), (1, 0)] {
        let (mut game, _, _) = fixture(you);
        for object in game.library_top_objects(you, usize::MAX).split_off(1) {
            game.move_object(object, ZoneType::Exile);
        }
        let hand = size(&game, ZoneType::Hand);
        game.run_frame(super::EffectFrame::new(
            you,
            vec![Effect::ChooseOne {
                options: vec![
                    vec![Effect::mill(2)],
                    vec![Effect::draw_cards(1.into())],
                    vec![],
                ],
            }],
        ));
        game.tick().unwrap();
        assert_eq!(game.action_space().unwrap().actions.len(), 2);
        checked_command(&mut game, Action::ChooseMode { player: you, mode });
        assert_eq!(size(&game, ZoneType::Hand), hand + drawn);
        assert_eq!(size(&game, ZoneType::Library), 1 - drawn);
        assert_eq!(size(&game, ZoneType::Graveyard), 0);
    }
}

#[test]
fn optional_effect_stage_follows_live_take_or_decline_choices() {
    use super::EffectFrame;

    let you = PlayerId(0);
    for (effect, stage) in [
        (
            Effect::May {
                effects: vec![Effect::mill(1)],
            },
            "optional_effect",
        ),
        (Effect::MayExileTriggeringWithSource, "optional_effect"),
        (
            Effect::RemoveCounters {
                from: ObjectSelector::Remembered,
                count: 1.into(),
                optional: true,
                chosen: None,
            },
            "optional_effect",
        ),
        (
            Effect::ChooseOne {
                options: vec![vec![], vec![Effect::gain_life(2)]],
            },
            "resolution_mode",
        ),
    ] {
        let (mut game, first, second) = fixture(you);
        let object = game.permanent_object(first).unwrap();
        let other = game.permanent_object(second).unwrap();
        let graveyard = game.move_object(other, ZoneType::Graveyard);
        game.change_counters(first, CounterKind::PlusOnePlusOne, 1);
        let mut frame = EffectFrame::new(you, vec![effect]);
        frame.context = Some(Target::GraveyardCard(graveyard));
        frame.remember_exact(object);

        game.run_frame(frame);
        game.tick().unwrap();
        assert_eq!(game.decision_context(you).unwrap().stage, stage);
        assert_eq!(game.action_space().unwrap().actions.len(), 2);
    }
}

#[test]
fn manifest_dread_preserves_known_library_below_top_two_and_hides_choice() {
    use super::EffectFrame;
    let you = PlayerId(0);
    for index in 0..2 {
        let (mut game, _, _) = fixture(you);
        let objects = game.library_top_objects(you, 6);
        let definition = |position: usize| game.state[objects[position]].definition_id;
        let (top, below, own) = (definition(0), definition(2), definition(3));
        let known = &mut game.state.players[0].known_library;
        known.public.insert(0, top);
        known.public.insert(2, below);
        known.own.insert(3, own);
        game.run_frame(EffectFrame::new(you, vec![Effect::ManifestDread]));
        game.tick().unwrap();
        checked_command(
            &mut game,
            Action::SelectCard {
                player: you,
                object: objects[index],
            },
        );
        let known = &game.state.players[0].known_library;
        assert_eq!(known.public.len(), 1, "manifest {index}");
        assert_eq!(known.public.get(&0), Some(&below));
        assert_eq!(known.own.len(), 1);
        assert_eq!(known.own.get(&1), Some(&own));
    }
}

/// The graveyard half of Manifest Dread pauses on a replacement order: the
/// inspector keeps the exact card it put there, and an unseen opponent cannot
/// sample around the hidden choice.
#[test]
fn manifest_dread_suspended_replacement_guards_sampling_and_clears_public_prefix() {
    use super::EffectFrame;
    use crate::flow::resolution::Decision;
    use crate::state::card::{GraveyardMover, ReplacementEffect, ReplacementZone};
    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let expected = "cannot sample while an unseen opponent card move is resolving replacements";
    for index in 0..2 {
        let (mut game, _, _) = fixture(you);
        for to in [
            ReplacementZone::Exile,
            ReplacementZone::OwnerLibrary {
                end: None,
                reveal: false,
            },
        ] {
            let source = game
                .scenario_force_battlefield(you, "Gray Ogre", true)
                .unwrap();
            let source = game.permanent_object(source).unwrap();
            game.state[source]
                .replacement_effects
                .push(ReplacementEffect::GraveyardInstead {
                    what: GraveyardMover::all_cards(CardPredicate::default()),
                    to,
                });
        }
        let objects = game.library_top_objects(you, 6);
        let top = game.state[objects[0]].definition_id;
        let below = game.state[objects[2]].definition_id;
        let known = &mut game.state.players[0].known_library;
        known.public.insert(0, top);
        known.public.insert(2, below);
        game.run_frame(EffectFrame::new(you, vec![Effect::ManifestDread]));
        game.tick().unwrap();
        checked_command(
            &mut game,
            Action::SelectCard {
                player: you,
                object: objects[index],
            },
        );
        assert!(matches!(
            game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { .. }
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let known = &game.state.players[0].known_library;
        // The manifest left; the pending graveyard card still sits on top.
        assert_eq!(
            known.public.iter().collect::<Vec<_>>(),
            vec![(&1, &below)],
            "choice {index}"
        );
        assert_eq!(game.determinize(opponent, 3).unwrap_err().0, expected);
        let known = game.known_decklist(opponent).unwrap();
        let deck = crate::state::deck::Deck::new(
            BTreeMap::from([("Hill Giant".into(), 20)]),
            BTreeMap::new(),
        );
        assert!(matches!(
            game.hypothesize_decklist(&known, &deck, 3),
            Err(crate::known_decklist::HypothesisError::Agent(error)) if error.0 == expected
        ));
        let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&game, opponent);
        assert!(space
            .materialize_index(
                &game,
                0,
                3,
                crate::possible_worlds::MaterializeMode::PreserveViewerRoot,
            )
            .is_err());
        let graveyard_card = objects[1 - index];
        let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&game, you);
        let materialized = space
            .materialize_index(
                &game,
                0,
                9,
                crate::possible_worlds::MaterializeMode::PreserveViewerRoot,
            )
            .unwrap();
        assert_eq!(
            materialized.state[graveyard_card].definition_id,
            game.state[graveyard_card].definition_id,
            "choice {index}"
        );
        assert_eq!(
            materialized.state.zones.zone_of(graveyard_card),
            Some(ZoneType::Library)
        );
        for seed in 0..6 {
            let mut branch = game.clone();
            branch.determinize(you, seed).unwrap();
            assert_eq!(
                branch.state.zones.zone_of(graveyard_card),
                Some(ZoneType::Library),
                "choice {index} seed {seed}"
            );
            assert_eq!(
                branch.state[graveyard_card].definition_id,
                game.state[graveyard_card].definition_id,
                "choice {index} seed {seed}"
            );
        }
    }
}

/// A forced one-card Manifest Dread has no private choice, so a face-down entry
/// replacement pause keeps the opponent's sampling open at rank 0 and the
/// commit clears the remembered top position.
#[test]
fn forced_manifest_dread_entry_replacement_allows_opponent_sampling() {
    use super::EffectFrame;
    use crate::flow::resolution::Decision;
    use crate::state::card::ReplacementEffect;
    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let (mut game, _, _) = fixture(you);
    let only = game.library_top_objects(you, 1)[0];
    for object in game.library_top_objects(you, usize::MAX) {
        if object != only {
            game.move_object(object, ZoneType::Exile);
        }
    }
    let definition = game.state[only].definition_id;
    game.state.players[0]
        .known_library
        .public
        .insert(0, definition);
    for (controller, on) in [
        (you, EntryScope::other_you_control(CardPredicate::default())),
        (
            opponent,
            EntryScope::opponents_control(CardPredicate::default()),
        ),
    ] {
        let source = game
            .scenario_force_battlefield(controller, "Gray Ogre", true)
            .unwrap();
        let source = game.permanent_object(source).unwrap();
        game.state[source].replacement_effects = vec![ReplacementEffect::EntersTapped { on }];
    }
    game.run_frame(EffectFrame::new(you, vec![Effect::ManifestDread]));
    game.tick().unwrap();
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(game.state.zones.zone_of(only), Some(ZoneType::Library));
    let branch = game.clone().determinize(opponent, 3);
    assert!(branch.is_ok(), "{branch:?}");
    let space = crate::possible_worlds::PossibleWorldSpace::for_viewer(&game, opponent);
    assert!(space
        .materialize_index(
            &game,
            0,
            3,
            crate::possible_worlds::MaterializeMode::PreserveViewerRoot,
        )
        .is_ok());
}

#[test]
fn two_card_manifest_dread_entry_replacement_pins_owner_and_rejects_opponent_sampling() {
    use super::EffectFrame;
    use crate::flow::resolution::Decision;
    use crate::state::card::ReplacementEffect;
    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let (mut game, _, _) = fixture(you);
    let name = |game: &Game, wanted: &str| {
        game.library_from_top(you)
            .find(|&object| game.state[object].name == wanted)
            .unwrap()
    };
    let entering = name(&game, "Gray Ogre");
    let milled = name(&game, "Lightning Bolt");
    let looked = [entering, milled];
    for object in game.library_top_objects(you, usize::MAX) {
        if !looked.contains(&object) {
            game.move_object(object, ZoneType::Exile);
        }
    }
    for (controller, on) in [
        (you, EntryScope::other_you_control(CardPredicate::default())),
        (
            opponent,
            EntryScope::opponents_control(CardPredicate::default()),
        ),
    ] {
        let source = game
            .scenario_force_battlefield(controller, "Mountain", true)
            .unwrap();
        let source = game.permanent_object(source).unwrap();
        game.state[source].replacement_effects = vec![ReplacementEffect::EntersTapped { on }];
    }
    game.run_frame(EffectFrame::new(you, vec![Effect::ManifestDread]));
    game.tick().unwrap();
    checked_command(
        &mut game,
        Action::SelectCard {
            player: you,
            object: looked[0],
        },
    );
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert!(game.clone().determinize(opponent, 3).is_err());
    assert!(game.clone().determinize(you, 3).is_ok());
}

#[test]
fn mill_preserves_known_library() {
    use super::EffectFrame;
    let you = PlayerId(0);
    let (mut game, _, _) = fixture(you);
    let objects = game.library_top_objects(you, 6);
    let definition = |position: usize| game.state[objects[position]].definition_id;
    let (public, own) = (definition(3), definition(4));
    game.state.players[0].known_library.public.insert(3, public);
    game.state.players[0].known_library.own.insert(4, own);
    game.run_frame(EffectFrame::new(you, vec![Effect::mill(2)]));
    let known = &game.state.players[0].known_library;
    assert_eq!(known.public.get(&1), Some(&public));
    assert_eq!(known.own.get(&2), Some(&own));
    assert_eq!(known.public.len() + known.own.len(), 2);
    // Milling past a known card forgets only that card.
    game.run_frame(EffectFrame::new(you, vec![Effect::mill(2)]));
    let known = &game.state.players[0].known_library;
    assert!(known.public.is_empty());
    assert_eq!(known.own.get(&0), Some(&own));
    // The opponent's own memory is untouched.
    assert!(game.state.players[1].known_library.is_empty());
}

/// A shuffle replacement on the first milled card leaves it in the library
/// while later cards of the batch depart from below it; the departing card's
/// own position is shifted away mid-batch and the closing shuffle forgets order.
#[test]
fn mill_batch_with_a_shuffle_replacement_shifts_below_the_staying_card() {
    use super::EffectFrame;
    use crate::state::card::{GraveyardMover, ReplacementEffect, ReplacementZone};
    let you = PlayerId(0);
    let (mut game, _, _) = fixture(you);
    let objects = game.library_top_objects(you, 5);
    let definition = |game: &Game, position: usize| game.state[objects[position]].definition_id;
    for (position, object) in [(0, objects[0]), (1, objects[1]), (2, objects[2])] {
        let definition = game.state[object].definition_id;
        game.state.players[0]
            .known_library
            .public
            .insert(position, definition);
    }
    let own = definition(&game, 4);
    game.state.players[0].known_library.own.insert(4, own);
    game.state[objects[0]]
        .replacement_effects
        .push(ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::This,
            to: ReplacementZone::OwnerLibrary {
                end: None,
                reveal: true,
            },
        });
    game.run_frame(EffectFrame::new(you, vec![Effect::mill(3)]));
    assert!(game.state.suspended_decision.is_none());
    assert_eq!(game.state.zones.size(ZoneType::Graveyard, you), 2);
    assert!(
        game.state.players[0].known_library.is_empty(),
        "the closing shuffle forgets the remembered order"
    );
}

/// Milling through a graveyard-to-exile replacement is still a top departure,
/// and each viewer keeps only the shifted facts they were allowed to know.
#[test]
fn exile_redirected_mill_shifts_known_library_and_keeps_viewer_privacy() {
    use super::EffectFrame;
    use crate::agent::observation::Observation;
    use crate::state::card::{GraveyardMover, ReplacementEffect, ReplacementZone};
    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let (mut game, _, _) = fixture(you);
    let objects = game.library_top_objects(you, 6);
    let public = game.state[objects[3]].definition_id;
    let own = game.state[objects[4]].definition_id;
    game.state.players[0].known_library.public.insert(3, public);
    game.state.players[0].known_library.own.insert(4, own);
    let source = game
        .scenario_force_battlefield(opponent, "Gray Ogre", true)
        .unwrap();
    let source = game.permanent_object(source).unwrap();
    game.state[source]
        .replacement_effects
        .push(ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::all_cards(CardPredicate::default()),
            to: ReplacementZone::Exile,
        });
    game.run_frame(EffectFrame::new(you, vec![Effect::mill(2)]));
    for object in &objects[..2] {
        let now = game.state.now(*object);
        assert_eq!(game.state.zones.zone_of(now), Some(ZoneType::Exile));
    }
    let known = &game.state.players[0].known_library;
    assert_eq!(known.public.get(&1), Some(&public));
    assert_eq!(known.own.get(&2), Some(&own));
    assert_eq!(
        game.library_facts(you, you),
        BTreeMap::from([(1, public), (2, own)])
    );
    assert_eq!(
        game.library_facts(you, opponent),
        BTreeMap::from([(1, public)])
    );
    game.refresh_priority_actions(opponent);
    let seen = Observation::for_player(&game, opponent);
    assert_eq!(
        seen.opponent.known_library,
        BTreeMap::from([(1, public.0 as u32)])
    );
}

/// `ExileUntil` and `EachLibraryTop` remove a top prefix one card at a time,
/// so cards remembered below it keep their order at shifted positions.
#[test]
fn top_exiles_shift_known_library_below_the_exiled_prefix() {
    use super::EffectFrame;
    use crate::state::ability::PlayerSelector;
    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let (mut game, _, _) = fixture(you);
    let top = game.library_top_objects(you, 12);
    let hit = top
        .iter()
        .position(|object| game.state[*object].types.is_creature())
        .unwrap();
    let (public, own) = (
        game.state[top[hit + 1]].definition_id,
        game.state[top[hit + 2]].definition_id,
    );
    game.state.players[0]
        .known_library
        .public
        .insert(hit + 1, public);
    game.state.players[0].known_library.own.insert(hit + 2, own);
    game.run_frame(EffectFrame::new(
        you,
        vec![Effect::ExileUntil {
            max_mana_value: None,
            player: PlayerSelector::You,
            until: Box::new(ExileStop::Card(CardPredicate::creature())),
            effects: vec![],
            linked: false,
        }],
    ));
    let known = &game.state.players[0].known_library;
    assert_eq!(known.public, BTreeMap::from([(0, public)]));
    assert_eq!(known.own, BTreeMap::from([(1, own)]));

    let (mut game, _, _) = fixture(you);
    let both = [you, opponent].map(|player| game.library_top_objects(player, 3));
    for (player, objects) in [you, opponent].into_iter().zip(&both) {
        let definition = game.state[objects[1]].definition_id;
        game.state.players[player.0]
            .known_library
            .public
            .insert(1, definition);
    }
    let own = game.state[both[0][2]].definition_id;
    game.state.players[0].known_library.own.insert(2, own);
    game.run_frame(EffectFrame::new(
        you,
        vec![Effect::MayCast(Box::new(
            CastWindow::new(CastFrom::EachLibraryTop).free(),
        ))],
    ));
    for (player, objects) in [you, opponent].into_iter().zip(&both) {
        let known = &game.state.players[player.0].known_library;
        assert_eq!(
            known.public,
            BTreeMap::from([(0, game.state[objects[1]].definition_id)])
        );
    }
    assert_eq!(
        game.state.players[0].known_library.own,
        BTreeMap::from([(1, own)])
    );
}

/// An `EachPlayer` mill suspended on the first player's replacement choice
/// keeps the other player's unevaluated top moves out of the sampler's way;
/// once the unseen opponent's own card is the evaluated mover, sampling refuses.
#[test]
fn suspended_each_player_mill_samples_only_before_the_unseen_mover() {
    use super::EffectFrame;
    use crate::{
        flow::decision::Decision,
        possible_worlds::PossibleWorldSpace,
        state::card::{GraveyardMover, ReplacementEffect, ReplacementZone},
    };
    let expected = "cannot sample while an unseen opponent card move is resolving replacements";
    for viewer in [PlayerId(0), PlayerId(1)] {
        let opponent = PlayerId(1 - viewer.0);
        let (mut game, _, _) = fixture(opponent);
        for to in [
            ReplacementZone::Exile,
            ReplacementZone::OwnerLibrary {
                end: None,
                reveal: false,
            },
        ] {
            let source = game
                .scenario_force_battlefield(opponent, "Gray Ogre", true)
                .unwrap();
            let source = game.permanent_object(source).unwrap();
            game.state[source]
                .replacement_effects
                .push(ReplacementEffect::GraveyardInstead {
                    what: GraveyardMover::all_cards(CardPredicate::default()),
                    to,
                });
        }
        // Forcing the sources onto the battlefield took cards from the library.
        let theirs = game.library_top_objects(opponent, 6);
        let fact = game.state[theirs[5]].definition_id;
        game.state.players[opponent.0]
            .known_library
            .public
            .insert(5, fact);
        // Player 0 mills first; the suspension belongs to whoever comes first.
        game.run_frame(EffectFrame::new(
            PlayerId(0),
            vec![Effect::MillCards {
                player: crate::state::ability::PlayerSelector::EachPlayer,
                count: 2.into(),
            }],
        ));
        assert!(matches!(
            game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { .. }
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        if viewer == PlayerId(1) {
            assert_eq!(game.determinize(viewer, 3).unwrap_err().0, expected);
            continue;
        }
        let before = game.library_facts(opponent, viewer);
        assert_eq!(before.get(&5), Some(&fact));
        assert!(!PossibleWorldSpace::for_viewer(&game, viewer)
            .worlds()
            .is_empty());
        for seed in 0..8 {
            let mut branch = game.clone();
            branch.determinize(viewer, seed).unwrap();
            assert_eq!(
                branch.library_facts(opponent, viewer),
                before,
                "seed {seed}"
            );
        }
    }
}

#[test]
fn selected_cards_bind_exact_objects_and_keep_the_callers_mill_result() {
    for player in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(player);
        let milled = game.library_top_objects(player, 3);
        let select = |min, max, effects| Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            from: ObjectSelector::CardsThisWay,
            predicate: Box::new(CardPredicate::default()),
            min,
            max: EffectValue::Fixed(max),
            effects,
            if_declined: vec![],
            slot_per_color: false,
        };
        stack(
            &mut game,
            Entry::Spell,
            player,
            vec![
                Effect::mill(3),
                select(
                    1,
                    2,
                    vec![
                        Effect::return_to_hand(ObjectSelector::Selected),
                        pause(),
                        // The selected graveyard incarnation has departed. This
                        // must not move the same physical card out of its hand.
                        Effect::exile(ObjectSelector::Selected),
                    ],
                ),
                select(0, 1, vec![Effect::return_to_hand(ObjectSelector::Selected)]),
                Effect::gain_life(3),
            ],
            vec![],
            vec![],
        );
        game.resolve_top_of_stack();
        // The selection offers the graveyard objects the milled cards became.
        let milled: Vec<_> = milled
            .iter()
            .map(|object| game.state.now(*object))
            .collect();
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        assert!(!game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .any(|a| matches!(a, Action::Decline { .. })));
        checked_command(
            &mut game,
            Action::SelectCard {
                player,
                object: milled[0],
            },
        );
        assert_eq!(
            game.state.zones.zone_of(game.state.now(milled[0])),
            Some(ZoneType::Graveyard),
            "selection has not moved anything"
        );
        let root = game.state.deterministic_hash();
        let remaining = game.suspended_decision_action_space().unwrap();
        let repeated = Action::SelectCard {
            player,
            object: milled[0],
        };
        let error = game.execute_decision_action(&repeated).unwrap_err();
        assert_eq!(error.0, "not an available selection candidate");
        assert_eq!(game.state.deterministic_hash(), root);
        assert_eq!(game.suspended_decision_action_space().unwrap(), remaining);
        for second in [None, Some(milled[1])] {
            let mut fork = game.clone();
            checked_command(
                &mut fork,
                second.map_or(Action::Decline { player }, |object| Action::SelectCard {
                    player,
                    object,
                }),
            );
            assert_eq!(
                fork.state.zones.zone_of(fork.state.now(milled[0])),
                Some(ZoneType::Hand)
            );
            assert_eq!(fork.state.players[player.0].life, 20, "parent suffix waits");
            checked_command(&mut fork, Action::ChooseMode { player, mode: 0 });
            assert_eq!(
                fork.state.zones.zone_of(fork.state.now(milled[0])),
                Some(ZoneType::Hand),
                "selected refs never follow a moved incarnation"
            );
            let offered: Vec<_> = fork
                .action_space()
                .unwrap()
                .actions
                .iter()
                .filter_map(|action| match action {
                    Action::SelectCard { object, .. } => Some(*object),
                    _ => None,
                })
                .collect();
            assert!(!offered.contains(&milled[0]));
            assert_eq!(offered.contains(&milled[1]), second.is_none());
            assert!(
                offered.contains(&milled[2]),
                "parent still owns its original mill result"
            );
            checked_command(
                &mut fork,
                Action::SelectCard {
                    player,
                    object: milled[2],
                },
            );
            assert_eq!(
                fork.state.zones.zone_of(fork.state.now(milled[2])),
                Some(ZoneType::Hand)
            );
            assert_eq!(fork.state.players[player.0].life, 23);
            assert!(fork.state.suspended_decision.is_none());
            assert_eq!(
                fork.state
                    .events
                    .iter()
                    .filter(|e| matches!(e, GameEvent::SpellResolved { .. }))
                    .count(),
                1
            );
            assert_eq!(game.state.deterministic_hash(), root);
        }
    }
}

#[test]
fn keyword_completion_captures_triggers_before_the_callers_suffix_removes_sources() {
    use crate::state::ability::{Ability, Actor, KeywordAction, TriggerCondition};

    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    stack(
        &mut game,
        Entry::Triggered,
        player,
        vec![Effect::surveil(1), Effect::sacrifice_this()],
        vec![],
        vec![],
    );
    let source = match game.state.stack_objects.last().unwrap() {
        StackObject::TriggeredAbility(ability) => ability.source_object().unwrap(),
        _ => unreachable!(),
    };
    game.state[source].abilities = vec![Ability::Triggered {
        condition: TriggerCondition::Performs {
            who: Actor::You,
            any_of: vec![KeywordAction::Scry, KeywordAction::Surveil],
        },
        intervening_if: None,
        program: vec![Effect::gain_life(1)].into(),
    }];
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert!(game.state.pending_triggers.is_empty());
    checked_command(&mut game, Action::Decline { player });
    assert_eq!(
        game.state.zones.zone_of(game.state.now(source)),
        Some(ZoneType::Graveyard)
    );
    let occurrences = game
        .state
        .pending_triggers
        .iter()
        .filter(|t| t.source_object() == Some(source))
        .count()
        + game
            .state
            .stack_objects
            .iter()
            .filter(|object| {
                matches!(object,
            StackObject::TriggeredAbility(ability) if ability.source_object() == Some(source))
            })
            .count();
    assert_eq!(occurrences, 1, "completion matched before source departure");
    assert_eq!(
        game.state.players[0].life, 20,
        "queued occurrence has not resolved"
    );
}

#[test]
fn replaced_draws_finish_in_player_order_and_count_toward_the_same_instruction() {
    use crate::{
        flow::decision::EffectFrame,
        state::{
            ability::{Actor, PlayerSelector},
            card::ReplacementEffect,
        },
    };

    let (mut game, _, _) = fixture(PlayerId(0));
    let active = game.active_player();
    let other = PlayerId(1 - active.0);
    let source = game
        .scenario_force_battlefield(active, "Mountain", true)
        .unwrap();
    let source = game.permanent_object(source).unwrap();
    game.state[source].replacement_effects = vec![ReplacementEffect::DrawInstead {
        who: Actor::You,
        except_first_in_draw_step: false,
        effects: vec![Effect::draw_cards(2.into())],
    }];
    let life = game.state.players[other.0].life;
    game.drain_events();
    game.run_frame(EffectFrame::new(
        other,
        vec![
            Effect::DrawCards {
                who: PlayerSelector::EachPlayer,
                count: 2.into(),
            },
            Effect::gain_life(EffectValue::CardsDrawnThisWay),
        ],
    ));
    let players: Vec<_> = game
        .drain_events()
        .into_iter()
        .filter_map(|event| match event {
            GameEvent::CardDrawn { player, .. } => Some(player),
            _ => None,
        })
        .collect();
    assert_eq!(players, [active, active, active, active, other, other]);
    assert_eq!(game.state.players[other.0].life, life + 6);
}

#[test]
fn empty_draw_run_keeps_the_other_players_draws_owed() {
    use crate::{flow::decision::EffectFrame, state::ability::PlayerSelector};

    let (mut game, _, _) = fixture(PlayerId(0));
    let active = game.active_player();
    let other = PlayerId(1 - active.0);
    for object in game
        .state
        .zones
        .zone_objects(ZoneType::Library, active)
        .to_vec()
    {
        game.move_object(object, ZoneType::Graveyard);
    }
    let before = game.state.turn.history[other.0].cards_drawn;
    game.run_frame(EffectFrame::new(
        active,
        vec![Effect::DrawCards {
            who: PlayerSelector::EachPlayer,
            count: 2.into(),
        }],
    ));
    assert!(game.state.players[active.0].drew_when_empty);
    assert!(!game.state.players[other.0].drew_when_empty);
    assert_eq!(game.state.turn.history[other.0].cards_drawn, before + 2);
}

fn counter_replacement_drivers(game: &mut Game, player: PlayerId) {
    use crate::state::card::ReplacementEffect;
    for (multiplier, additional) in [(1, 1), (2, 0)] {
        let id = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        let object = game.state.permanents[id].as_ref().unwrap().object;
        game.state[object].replacement_effects = vec![ReplacementEffect::ModifyCounters {
            controlled_by: managym_state::ability::Actor::You,
            effects_only: false,
            kind: Some(CounterKind::PlusOnePlusOne),
            predicate: CardPredicate::default(),
            multiplier,
            additional,
            who: crate::state::ability::Actor::AnyPlayer,
        }];
    }
}

#[test]
fn retained_batch_counter_order_is_affected_players_choice_and_commits_once() {
    for caster in [PlayerId(0), PlayerId(1)] {
        let affected = PlayerId(1 - caster.0);
        let (mut root, first, second) = fixture(caster);
        counter_replacement_drivers(&mut root, affected);
        stack(
            &mut root,
            Entry::Spell,
            caster,
            vec![
                Effect::put_counters(
                    ObjectSelector::Each {
                        clause: Box::new(ObjectClause::permanent_opponent_controls(
                            CardPredicate {
                                card_type: Some(CardType::Creature),
                                ..Default::default()
                            },
                        )),
                        controller: None,
                        except: None,
                        max_mana_value: None,
                        exact_mana_value: None,
                        max_toughness: None,
                    },
                    CounterKind::PlusOnePlusOne,
                    1,
                ),
                Effect::gain_life(7),
            ],
            vec![],
            vec![],
        );
        root.resolve_top_of_stack();
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        let before = root.state.deterministic_hash();
        for (mode, expected) in [(0, 4), (1, 3)] {
            let mut game = root.clone();
            assert_eq!(game.action_space().unwrap().player, Some(affected));
            checked_command(
                &mut game,
                Action::ChooseMode {
                    player: affected,
                    mode,
                },
            );
            for id in [first, second] {
                assert_eq!(
                    game.state.permanents[id]
                        .as_ref()
                        .unwrap()
                        .counter_count(CounterKind::PlusOnePlusOne),
                    0,
                    "all proposals wait until the whole batch is ready"
                );
            }
            assert_eq!(game.state.players[caster.0].life, 20);
            checked_command(
                &mut game,
                Action::ChooseMode {
                    player: affected,
                    mode,
                },
            );
            for id in [first, second] {
                assert_eq!(
                    game.state.permanents[id]
                        .as_ref()
                        .unwrap()
                        .counter_count(CounterKind::PlusOnePlusOne),
                    expected
                );
                assert_eq!(game.state.events.iter().filter(|event| matches!(event, GameEvent::CountersPut { permanent, count, .. } if *permanent == id && *count == expected)).count(), 1);
            }
            assert_eq!(game.state.players[caster.0].life, 27);
            assert_eq!(
                game.state
                    .events
                    .iter()
                    .filter(|event| matches!(event, GameEvent::SpellResolved { .. }))
                    .count(),
                1
            );
        }
        assert_eq!(root.state.deterministic_hash(), before);
    }
}

/// An exiled object whose own entry replacement enables the counter drivers.
fn exiled_counter_entry(game: &mut Game, player: PlayerId) -> ObjectId {
    use crate::state::card::ReplacementEffect;

    let object = game
        .state
        .latest_objects()
        .find(|(index, object)| {
            object.owner == player
                && object.name == "Gray Ogre"
                && game.state.zones.zone_of(game.state.now(*index)) != Some(ZoneType::Battlefield)
        })
        .unwrap()
        .0;
    let object = game.move_object(object, ZoneType::Exile);
    game.state[object].replacement_effects = vec![ReplacementEffect::EntersWithCounters {
        tapped_if: None,
        on: EntryScope::This,
        count: 1.into(),
        condition: None,
        kind: CounterKind::PlusOnePlusOne,
    }];
    object
}

#[test]
fn retained_batch_rechecks_new_entry_replacements_without_reapplying_identity() {
    use crate::flow::decision::{EffectFrame, FrameCompletion};
    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    counter_replacement_drivers(&mut game, player);
    let object = exiled_counter_entry(&mut game, player);
    let mut frame = EffectFrame::new(
        player,
        vec![Effect::put_onto_battlefield(ObjectSelector::This, false)],
    );
    frame.bind_source(Some(object), game.state.live(game.state.now(object)));
    frame.completion = FrameCompletion::Continue;
    game.run_frame(frame);
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(
        game.state.zones.zone_of(game.state.now(object)),
        Some(ZoneType::Exile)
    );
    assert_eq!(
        game.action_space().unwrap().actions.len(),
        2,
        "own entry created counters, making both battlefield replacements applicable"
    );
    checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
    let id = game.state.permanent_of(game.state.now(object)).unwrap();
    assert_eq!(
        game.state.permanents[id]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        4
    );
    assert!(
        game.state.suspended_decision.is_none(),
        "each identity applies once"
    );
}

#[test]
fn retained_batch_inspection_finishes_entry_before_ordering() {
    use crate::flow::decision::{Decision, EffectFrame};

    let player = PlayerId(0);
    for max_select in [1, 2] {
        let (mut game, _, _) = fixture(player);
        counter_replacement_drivers(&mut game, player);
        let entrant = exiled_counter_entry(&mut game, player);
        let entrant = game.move_object(entrant, ZoneType::Library);
        let looked = game.library_top_objects(player, 4);
        assert_eq!(looked[0], entrant);
        game.run_frame(EffectFrame::new(
            player,
            vec![
                Effect::look_at_top(
                    4,
                    CardPredicate::default(),
                    0,
                    max_select,
                    Effect::put_onto_battlefield(ObjectSelector::Selected, false),
                    LibraryEnd::Bottom,
                ),
                Effect::gain_life(3),
            ],
        ));
        // The chosen cards enter together once the selection is complete.
        for object in &looked[..max_select] {
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            checked_command(
                &mut game,
                Action::SelectCard {
                    player,
                    object: *object,
                },
            );
        }
        assert_eq!(
            game.state.zones.zone_of(game.state.now(entrant)),
            Some(ZoneType::Library)
        );
        assert!(matches!(
            game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { .. }
        ));
        checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
        assert_eq!(
            game.state.zones.zone_of(game.state.now(entrant)),
            Some(ZoneType::Battlefield)
        );
        assert!(matches!(
            game.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderLibrary {
                end: LibraryEnd::Bottom,
                ..
            }
        ));
        for object in looked[max_select..].iter().rev() {
            assert_eq!(game.state.players[player.0].life, 20, "suffix still waits");
            checked_command(
                &mut game,
                Action::SelectCard {
                    player,
                    object: *object,
                },
            );
        }
        assert_eq!(game.state.players[player.0].life, 23);
        assert!(game.state.suspended_decision.is_none());
        assert!(looked[..max_select].iter().all(|object| game
            .state
            .zones
            .zone_of(game.state.now(*object))
            == Some(ZoneType::Battlefield)));
    }
}

#[test]
fn retained_batch_linked_entry_suspends_actual_mana_cost_completion() {
    use crate::flow::decision::{Decision, EffectFrame, SuspendedResolution};
    use crate::flow::payment::{CostComponent, PaymentProgress};
    use crate::flow::trigger::ExileLink;
    use crate::state::mana::{Mana, ManaCost};
    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    counter_replacement_drivers(&mut game, player);
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let source_object = game.state.permanents[source].as_ref().unwrap().object;
    let source_ref = game.permanent_object(source).unwrap();
    game.state[source_object].activated_abilities = vec![ActivatedAbilityDefinition {
        mana_cost: ManaCost::parse("{1}"),
        costs: vec![
            PaymentCost::source(How::Tapped),
            PaymentCost::source(How::Sacrificed),
            PaymentCost::Life(2),
        ],
        effects: vec![Effect::ChooseOne {
            options: vec![
                vec![Effect::add_mana(Mana::parse("U"))],
                vec![Effect::add_mana(Mana::parse("B"))],
            ],
        }],
        ..Default::default()
    }];
    game.state[source_object].abilities = vec![crate::state::ability::Ability::Triggered {
        condition: crate::state::ability::TriggerCondition::BecomesTapped {
            subject: crate::state::ability::TriggerSubject::This,
            toward: None,
            per: managym_state::ability::Per::Object,
            first_this_turn: false,
        },
        program: vec![Effect::gain_life(9)].into(),
        intervening_if: None,
    }];
    let returned = exiled_counter_entry(&mut game, player);
    let returned_ref = game.state.now(returned);
    let source_def = game.state[source_object].definition_id;
    game.state.exile_links.push(ExileLink {
        source: source_ref,
        ability_set: crate::state::ability::AbilitySet::Printed(source_def),
        exiled_object: returned_ref,
        turn: 0,
        return_to: Some(crate::state::zone::ZoneType::Battlefield),
    });
    game.state.players[player.0].mana_pool = Mana::parse("R").into();
    game.state.suspended_decision = Some(SuspendedResolution {
        frame: EffectFrame::new(player, vec![Effect::gain_life(3)]),
        decision: Decision::Payment(PaymentProgress::new(
            player,
            vec![CostComponent::mana(ManaCost::parse("{U}"))],
            vec![Effect::gain_life(2)],
            vec![],
        )),
    });
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    checked_command(
        &mut game,
        Action::ActivateAbility {
            player,
            permanent: source,
            ability_index: 0,
        },
    );
    assert_eq!(
        game.state.zones.zone_of(game.state.now(source_object)),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(
        game.state.zones.zone_of(game.state.now(returned)),
        Some(ZoneType::Exile)
    );
    assert_eq!(game.state.players[player.0].life, 18);
    assert_eq!(
        game.state.pending_triggers.len(),
        1,
        "the paid tap's trigger is retained before its source leaves"
    );
    assert!(
        game.state.stack_objects.is_empty(),
        "replacement choice does not place triggers"
    );

    assert_eq!(game.state.players[player.0].mana_pool.total(), 0);
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::ManaChoice { .. }
    ));
    assert_eq!(
        game.state.players[player.0].mana_pool.total(),
        0,
        "output still needs its ordinary choice"
    );
    checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
    checked_command(&mut game, Action::PayCost { player });
    assert_eq!(game.state.players[player.0].life, 23);
    assert_eq!(game.state.players[player.0].mana_pool.total(), 0);
    assert_eq!(game.state.events.iter().filter(|event| matches!(event, GameEvent::PermanentSacrificed { object_id: object, .. } if *object == source_object)).count(), 1);
    assert_eq!(game.state.events.iter().filter(|event| matches!(event, GameEvent::CardMoved { departed: Some(object), to: ZoneType::Battlefield, .. } if *object == returned_ref)).count(), 1);
}

#[test]
fn partly_paid_counter_removal_cost_cannot_be_declined() {
    use crate::flow::decision::{Decision, EffectFrame, SuspendedResolution};
    use crate::flow::payment::{CostComponent, PaymentProgress};
    let player = PlayerId(0);
    const BOUNTY: &str = "H.M.S. Bounty, Unlikely Timeship";
    let deck = BTreeMap::from([(BOUNTY.into(), 4), ("Mountain".into(), 36)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        608_2026,
        false,
    );
    game.keep_opening_hands();
    let bounty = game
        .scenario_force_battlefield(player, BOUNTY, true)
        .unwrap();
    let bounty_object = game.permanent_object(bounty).unwrap();
    game.state.change_counters(bounty, CounterKind::Charge, 8);
    assert!(game.characteristics(bounty).is_creature());
    game.state.suspended_decision = Some(SuspendedResolution {
        frame: EffectFrame::new(player, Vec::new()),
        decision: Decision::Payment(PaymentProgress::new(
            player,
            vec![CostComponent::RemoveCounters {
                from: ObjectSelector::each_you_control(CardPredicate::creature()),
                kind: Some(CounterKind::Charge),
                remaining: 2,
                choosing_from: None,
                eligible: Vec::new(),
            }],
            vec![Effect::gain_life(3)],
            vec![],
        )),
    });
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    let declines = |game: &Game| {
        game.action_space()
            .unwrap()
            .actions
            .iter()
            .any(|action| matches!(action, Action::Decline { .. }))
    };
    let eligible = |game: &Game| {
        let Decision::Payment(progress) = &game.state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("expected resolution payment");
        };
        let Some(CostComponent::RemoveCounters { eligible, .. }) = progress.current() else {
            panic!("expected counter removal");
        };
        eligible.clone()
    };
    assert!(eligible(&game).is_empty());
    assert!(declines(&game), "nothing is paid yet");
    checked_command(
        &mut game,
        Action::SelectCard {
            player,
            object: bounty_object,
        },
    );
    assert_eq!(
        game.state.permanents[bounty]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::Charge),
        7
    );
    assert!(
        !declines(&game),
        "one counter is gone; the payer is committed"
    );
    assert_eq!(eligible(&game), vec![bounty_object]);
    assert!(!game.characteristics(bounty).is_creature());
    checked_command(
        &mut game,
        Action::SelectCard {
            player,
            object: bounty_object,
        },
    );
    assert_eq!(game.state.players[player.0].life, 23);
}

#[test]
fn counter_removal_pins_eligible_objects_outside_the_current_object_choice() {
    use crate::flow::decision::{Decision, EffectFrame, SuspendedResolution};
    use crate::flow::payment::{CostComponent, PaymentProgress};
    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    let mut objects = Vec::new();
    for _ in 0..3 {
        let ogre = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        game.state
            .change_counters(ogre, CounterKind::PlusOnePlusOne, 1);
        objects.push(game.permanent_object(ogre).unwrap());
    }
    let [first, second, other]: [ObjectId; 3] = objects.try_into().unwrap();
    assert!(game.interchangeable_object_reps(&[second, other]).is_some());

    for (is_current, choosing_from) in [(true, None), (true, Some(first)), (false, None)] {
        let mut owed = Vec::new();
        if !is_current {
            owed.push(CostComponent::Discard);
        }
        owed.push(CostComponent::RemoveCounters {
            from: ObjectSelector::each_you_control(CardPredicate::creature()),
            kind: None,
            remaining: 2,
            choosing_from,
            eligible: vec![first, second],
        });
        game.state.suspended_decision = Some(SuspendedResolution {
            frame: EffectFrame::new(player, Vec::new()),
            decision: Decision::Payment(PaymentProgress::new(player, owed, vec![], vec![])),
        });
        if is_current && choosing_from.is_none() {
            let space = game.suspended_decision_action_space().unwrap();
            let (folded, _) = game.fold_action_space(space);
            assert_eq!(
                folded
                    .actions
                    .iter()
                    .filter(|action| matches!(action, Action::SelectCard { .. }))
                    .count(),
                1
            );
        } else {
            assert!(game.interchangeable_object_reps(&[second, other]).is_none());
        }
    }
}

#[test]
fn retained_batch_combat_defers_every_hit_until_all_replacements_are_chosen() {
    use crate::flow::combat::CombatState;
    use crate::state::{
        ability::Actor,
        card::{DamageRecipient, DamageSource, DamageTransform, ReplacementEffect},
    };
    let defender = PlayerId(1);
    let (mut root, first, second) = fixture(defender);
    for effect in [
        ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::player_or_their_permanents(Actor::You),
            kind: DamageKind::Any,
            transform: DamageTransform::Prevent(1),
        },
        ReplacementEffect::ModifyDamage {
            source: DamageSource::any(),
            recipient: DamageRecipient::player_or_their_permanents(Actor::You),
            kind: DamageKind::Any,
            transform: DamageTransform::Double,
        },
    ] {
        let id = root
            .scenario_force_battlefield(defender, "Mountain", true)
            .unwrap();
        let object = root.state.permanents[id].as_ref().unwrap().object;
        root.state[object].replacement_effects = vec![effect];
    }
    root.state.combat = Some(Box::new(CombatState {
        attack_targets: [first, second]
            .map(|id| {
                (
                    id,
                    Some(crate::flow::combat::AttackTarget::Player(defender)),
                )
            })
            .to_vec(),
        ..Default::default()
    }));
    root.resolve_combat_damage();
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    for (mode, life) in [(0, 16), (1, 14)] {
        let mut game = root.clone();
        checked_command(
            &mut game,
            Action::ChooseMode {
                player: defender,
                mode,
            },
        );
        assert_eq!(game.state.players[defender.0].life, 20);
        checked_command(
            &mut game,
            Action::ChooseMode {
                player: defender,
                mode,
            },
        );
        assert_eq!(game.state.players[defender.0].life, life);
        let mut batches = game.state.events.iter().filter_map(|event| match event {
            GameEvent::CombatDamageToPlayers { hits } => Some(hits),
            _ => None,
        });
        let expected = [first, second].map(|id| crate::flow::event::CombatPlayerHit {
            source: game.permanent_object(id).unwrap(),
            recipient: defender,
            amount: (20 - life) / 2,
        });
        assert_eq!(batches.next().unwrap().as_slice(), expected);
        assert!(batches.next().is_none());
    }
}

#[test]
fn retained_batch_state_based_departure_retains_linked_entry_and_lki() {
    use crate::flow::{sba::SbaProgress, trigger::ExileLink};
    let player = PlayerId(0);
    let (mut game, source, _) = fixture(player);
    counter_replacement_drivers(&mut game, player);
    let source_object = game.state.permanents[source].as_ref().unwrap().object;
    let source_ref = game.permanent_object(source).unwrap();
    let returned = exiled_counter_entry(&mut game, player);
    let returned_ref = game.state.now(returned);
    let source_def = game.state[source_object].definition_id;
    game.state.exile_links.push(ExileLink {
        source: source_ref,
        ability_set: crate::state::ability::AbilitySet::Printed(source_def),
        exiled_object: returned_ref,
        turn: 0,
        return_to: Some(crate::state::zone::ZoneType::Battlefield),
    });
    game.state.permanents[source].as_mut().unwrap().damage = 2;
    assert_eq!(game.perform_state_based_actions(), SbaProgress::Pending);
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(
        game.state.zones.zone_of(game.state.now(source_object)),
        Some(ZoneType::Graveyard)
    );
    assert_eq!(game.object_lki(source_ref).unwrap().power, 2);
    assert_eq!(
        game.state.zones.zone_of(game.state.now(returned)),
        Some(ZoneType::Exile)
    );
    checked_command(&mut game, Action::ChooseMode { player, mode: 1 });
    let id = game.state.permanent_of(game.state.now(returned)).unwrap();
    assert_eq!(
        game.state.permanents[id]
            .as_ref()
            .unwrap()
            .counter_count(CounterKind::PlusOnePlusOne),
        3
    );
    assert_eq!(game.perform_state_based_actions(), SbaProgress::Stable);
    assert_eq!(game.state.events.iter().filter(|event| matches!(event, GameEvent::CardMoved { departed: Some(object), from: Some(ZoneType::Battlefield), .. } if *object == source_ref)).count(), 1);
}

#[test]
fn hidden_selection_partial_discard_survives_both_samplers_and_divergent_commands() {
    use crate::{
        flow::decision::{Decision, EffectFrame},
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
    };

    for player in [PlayerId(0), PlayerId(1)] {
        let viewer = PlayerId(1 - player.0);
        let (mut root, _, _) = fixture(player);
        let hand = root
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .to_vec();
        assert!(hand.len() >= 2);
        root.run_frame(EffectFrame::new(
            player,
            vec![Effect::discard_draw(2, 1), Effect::gain_life(3)],
        ));
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        let first_select = root
            .action_space()
            .unwrap()
            .actions
            .iter()
            .find(|action| matches!(action, Action::SelectCard { .. }))
            .unwrap()
            .clone();
        checked_command(&mut root, first_select);
        assert_eq!(
            root.state.zones.size(ZoneType::Hand, player),
            hand.len(),
            "partial selection commits no zone moves"
        );
        let original = root.state.deterministic_hash();
        let mut known = root.clone();
        known.determinize(player, 241).unwrap();
        assert_eq!(
            known.state.suspended_decision, root.state.suspended_decision,
            "the choosing viewer retains exact choices"
        );
        let space = PossibleWorldSpace::for_viewer(&root, viewer);
        let mut materialized = space
            .materialize_index(&root, 0, 17, MaterializeMode::RefreshOpponentCommitment)
            .unwrap();
        let mut sampled = root.clone();
        sampled.determinize(viewer, 91).unwrap();
        for branch in [&mut materialized, &mut sampled] {
            let Decision::SelectObjects {
                selected,
                candidates,
                pool,
                ..
            } = &branch.state.suspended_decision.as_ref().unwrap().decision
            else {
                panic!("selection retained");
            };
            assert_eq!(selected.len(), 1, "a prior choice cannot disappear");
            assert!(candidates.iter().all(|object| branch.state.zones.contains(
                *object,
                ZoneType::Hand,
                player
            )));
            assert!(selected.iter().all(|object| candidates.contains(object)));
            assert_eq!(*pool, branch.selection_zone_objects(player, ZoneType::Hand));
            let first = selected[0];
            let second = branch
                .action_space()
                .unwrap()
                .actions
                .iter()
                .find_map(|action| match action {
                    Action::SelectCard {
                        object: object_id, ..
                    } => Some(*object_id),
                    _ => None,
                })
                .unwrap();
            for choice in [
                Action::Decline { player },
                Action::SelectCard {
                    player,
                    object: second,
                },
            ] {
                let mut fork = branch.clone();
                let count = if matches!(choice, Action::Decline { .. }) {
                    1
                } else {
                    2
                };
                let graveyard = fork.state.zones.size(ZoneType::Graveyard, player);
                checked_command(&mut fork, choice);
                assert_eq!(
                    fork.state.zones.zone_of(fork.state.now(first)),
                    Some(ZoneType::Graveyard)
                );
                assert_eq!(
                    fork.state.zones.size(ZoneType::Graveyard, player),
                    graveyard + count
                );
                assert_eq!(
                    fork.state.zones.size(ZoneType::Hand, player),
                    hand.len(),
                    "draw once per committed discard"
                );
                assert_eq!(
                    fork.state.players[player.0].life, 23,
                    "one caller finalization"
                );
            }
        }
        assert_eq!(root.state.deterministic_hash(), original);
    }
}

#[test]
fn hidden_selection_child_and_saved_caller_share_one_sampled_binding() {
    use crate::{
        agent::observation::Observation,
        flow::decision::{Decision, EffectFrame, FrameCompletion, SuspendedResolution},
        possible_worlds::HiddenHandConstraints,
        state::ability::PlayerSelector,
    };
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, _, _) = fixture(player);
    let hand = root
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .to_vec();
    root.run_frame(EffectFrame::new(
        player,
        vec![
            Effect::SelectObjects {
                may: false,
                distinct_names: false,
                random: false,
                from: ObjectSelector::Zone(ZoneType::Hand),
                predicate: Box::new(CardPredicate::default()),
                max_total_mana_value: None,
                exact_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 1,
                max: 1.into(),
                effects: vec![
                    Effect::ForPlayer {
                        player: PlayerSelector::EachOpponent,
                        effects: vec![pause()],
                    },
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard),
                ],
                if_declined: vec![],
                slot_per_color: false,
            },
            Effect::gain_life(3),
        ],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let first_select = root
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find(|action| matches!(action, Action::SelectCard { .. }))
        .unwrap()
        .clone();
    checked_command(&mut root, first_select);
    // Retain the choice-bearing child beneath another scope and saved decision.
    let mut caller = root.state.suspended_decision_mut().take().unwrap();
    caller.frame.remembered = root.capture_bindings(&ObjectSelector::Selected, &caller.frame);
    let mut child = EffectFrame::new(viewer, vec![]);
    child.remembered = caller.frame.remembered.clone();
    child.selected = caller.frame.selected.clone();
    child.selected_from = caller.frame.selected_from.clone();
    child.completion = FrameCompletion::Decision(Box::new(caller));
    *root.state.suspended_decision_mut() = Some(SuspendedResolution {
        frame: child,
        decision: Decision::ChooseOption {
            player: viewer,
            options: vec![vec![], vec![Effect::gain_life(2)]],
        },
    });
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let hidden_before = Observation::for_player(&root, viewer);
    let constraints = HiddenHandConstraints::for_viewer(&root, viewer);
    let compatible = BTreeMap::from([("Mountain".to_string(), hand.len() as u32)]);
    let materialized = constraints
        .materialize_hand(&root, &compatible, 19)
        .unwrap();
    let mut sampled = root.clone();
    sampled.determinize(viewer, 107).unwrap();
    for mut branch in [materialized, sampled] {
        let suspended = branch.state.suspended_decision.as_ref().unwrap();
        let FrameCompletion::Decision(caller) = &suspended.frame.completion else {
            panic!("caller retained");
        };
        assert_eq!(
            suspended.frame.selected, caller.frame.selected,
            "inherited bindings remap together"
        );
        assert_eq!(
            suspended.frame.remembered[0].object,
            caller.frame.selected[0]
        );
        assert_eq!(caller.frame.remembered[0].object, caller.frame.selected[0]);
        let selected = caller.frame.selected[0];
        assert!(branch
            .state
            .zones
            .contains(selected, ZoneType::Hand, player));
        let hidden_after = Observation::for_player(&branch, viewer);
        assert_eq!(
            hidden_after.opponent_cards, hidden_before.opponent_cards,
            "private selection membership is not observation data"
        );
        checked_command(
            &mut branch,
            Action::ChooseMode {
                player: viewer,
                mode: 0,
            },
        );
        checked_command(
            &mut branch,
            Action::ChooseMode {
                player: viewer,
                mode: 0,
            },
        );
        assert_eq!(
            branch.state.zones.zone_of(branch.state.now(selected)),
            Some(ZoneType::Graveyard)
        );
        assert_eq!(branch.state.players[player.0].life, 23);
    }
}

#[test]
fn hidden_selection_library_commitments_survive_sampling_without_revealing_order() {
    use crate::{
        agent::observation::Observation,
        flow::decision::{Decision, EffectFrame},
        possible_worlds::{MaterializeError, MaterializeMode, PossibleWorld, PossibleWorldSpace},
    };
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, _, _) = fixture(player);
    // A restricted, partial search must leave at least its committed number
    // of eligible cards in the sampled library, even when its chooser is hidden.
    let bolts: Vec<_> = root
        .state
        .latest_objects()
        .filter(|(_, object)| object.owner == player && object.name == "Lightning Bolt")
        .map(|(index, _)| index)
        .collect();
    for object in &bolts {
        root.move_object(*object, ZoneType::Library);
    }
    while root.state.zones.size(ZoneType::Hand, player) < 7 {
        let object = root
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .find(|object| root.state[*object].name == "Mountain")
            .unwrap();
        root.move_object(object, ZoneType::Hand);
    }
    root.run_frame(EffectFrame::new(
        player,
        vec![
            Effect::search_library(
                CardPredicate {
                    card_type: Some(CardType::Instant),
                    ..Default::default()
                },
                2.into(),
                vec![Effect::return_to_hand(ObjectSelector::Selected)],
            ),
            Effect::gain_life(3),
        ],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    checked_command(
        &mut root,
        Action::SelectCard {
            player,
            object: bolts[0],
        },
    );
    let owner_before = Observation::for_player(&root, player);
    let mut known = root.clone();
    known.determinize(player, 13).unwrap();
    assert_eq!(
        Observation::for_player(&known, player).agent_cards,
        owner_before.agent_cards,
        "inspection reveals membership, never a shuffled draw order"
    );
    assert_eq!(
        known.state.suspended_decision,
        root.state.suspended_decision
    );
    let space = PossibleWorldSpace::for_viewer(&root, viewer);
    let hand_size = root.state.zones.size(ZoneType::Hand, player);
    let impossible = PossibleWorld {
        hand: BTreeMap::from([
            ("Lightning Bolt".into(), bolts.len() as u32),
            ("Mountain".into(), (hand_size - bolts.len()) as u32),
        ]),
        weight: 1,
    };
    assert!(
        matches!(
            space.materialize(&root, &impossible, 29),
            Err(MaterializeError::InconsistentWorld)
        ),
        "a world cannot erase a committed eligible selection"
    );
    assert!(
        space.worlds().iter().all(
            |world| world.hand.get("Lightning Bolt").copied().unwrap_or(0) < bolts.len() as u32
        ),
        "incompatible deals carry no probability mass"
    );
    let index = space
        .worlds()
        .iter()
        .position(|world| world.hand.get("Lightning Bolt").copied().unwrap_or(0) == 0)
        .unwrap();
    let materialized = space
        .materialize_index(&root, index, 31, MaterializeMode::RefreshOpponentCommitment)
        .unwrap();
    let mut sampled = root.clone();
    sampled.determinize(viewer, 7).unwrap();
    for mut branch in [sampled, materialized] {
        let Decision::SelectObjects { selected, .. } =
            &branch.state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("search retained");
        };
        assert_eq!(selected.len(), 1);
        let selected = selected[0];
        assert_eq!(
            branch.state.zones.zone_of(branch.state.now(selected)),
            Some(ZoneType::Library)
        );
        assert_eq!(branch.state[selected].name, "Lightning Bolt");
        assert!(Observation::for_player(&branch, viewer)
            .opponent_cards
            .iter()
            .all(|object| object.zone != ZoneType::Library && object.zone != ZoneType::Hand));
        checked_command(&mut branch, Action::Decline { player });
        assert_eq!(
            branch.state.zones.zone_of(branch.state.now(selected)),
            Some(ZoneType::Hand)
        );
        assert_eq!(
            branch.state.players[player.0]
                .known_hand
                .get(&branch.state[branch.state.now(selected)].definition_id),
            Some(&1)
        );
        assert_eq!(branch.state.events.iter().filter(|event| matches!(event, GameEvent::LibrarySearched { player: owner } if *owner == player)).count(), 1);
        assert_eq!(branch.state.players[player.0].life, 23);
    }
}

#[test]
fn hidden_selection_merchant_bottoms_source_before_linked_return_and_shuffles_after() {
    use crate::{
        flow::{
            decision::{Decision, EffectFrame},
            trigger::ExileLink,
        },
        state::ability::Ability,
    };
    let player = PlayerId(0);
    let deck = BTreeMap::from([
        ("Mountain".into(), 24),
        ("Gray Ogre".into(), 12),
        ("Unlucky Cabbage Merchant".into(), 4),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        241,
        false,
    );
    game.keep_opening_hands();
    let merchant = game
        .scenario_force_battlefield(player, "Unlucky Cabbage Merchant", true)
        .unwrap();
    let source = game.state.permanents[merchant].as_ref().unwrap().object;
    let source_ref = game.permanent_object(merchant).unwrap();
    counter_replacement_drivers(&mut game, player);
    let returned = exiled_counter_entry(&mut game, player);
    let returned_ref = game.state.now(returned);
    // The real Merchant program is the consumer; this constructed link isolates
    // a source departure whose consequent entry asks a replacement question.
    let source_def = game.state[source].definition_id;
    game.state.exile_links.push(ExileLink {
        source: source_ref,
        ability_set: crate::state::ability::AbilitySet::Printed(source_def),
        exiled_object: returned_ref,
        turn: 0,
        return_to: Some(crate::state::zone::ZoneType::Battlefield),
    });
    let Ability::Triggered {
        program: Program::Effects(effects),
        ..
    } = &game.state[source].abilities[1]
    else {
        panic!("expected an effect list")
    };
    let mut effects = effects.clone();
    effects.push(Effect::gain_life(3));
    let mut frame = EffectFrame::new(player, effects);
    frame.bind_source(Some(source), Some(source_ref));
    game.run_frame(frame);
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
    let library_before = game
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .to_vec();
    checked_command(&mut game, Action::Decline { player });
    // The Merchant is a new object on the bottom of its library.
    let mut expected_library = vec![game.state.now(source)];
    expected_library.extend(library_before);
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    assert_eq!(
        game.state
            .zones
            .zone_objects(ZoneType::Library, player)
            .to_vec(),
        expected_library,
        "bottom placement has committed; the shuffle must wait for linked entry"
    );
    assert_eq!(
        game.state.zones.zone_of(game.state.now(returned)),
        Some(ZoneType::Exile)
    );
    assert_eq!(game.state.players[player.0].life, 20);
    assert!(
        !game
            .state
            .events
            .iter()
            .any(|event| matches!(event, GameEvent::LibrarySearched { .. })),
        "search completion waits for its whole child scope"
    );
    for mode in [0, 1] {
        let mut fork = game.clone();
        checked_command(&mut fork, Action::ChooseMode { player, mode });
        assert_eq!(
            fork.state.zones.zone_of(fork.state.now(returned)),
            Some(ZoneType::Battlefield)
        );
        assert_eq!(
            fork.state.zones.zone_of(fork.state.now(source)),
            Some(ZoneType::Library)
        );
        assert_eq!(fork.state.players[player.0].life, 23);
        assert_eq!(
            fork.state
                .events
                .iter()
                .filter(|event| matches!(event, GameEvent::LibrarySearched { .. }))
                .count(),
            1
        );
        assert_eq!(
            fork.state.zones.size(ZoneType::Library, player),
            expected_library.len()
        );
    }
}

#[test]
fn hidden_selection_public_entry_is_pinned_through_both_samplers() {
    use crate::{
        agent::observation::Observation,
        flow::decision::{Decision, EffectFrame},
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
    };
    for zone in [ZoneType::Hand, ZoneType::Library] {
        let player = PlayerId(0);
        let viewer = PlayerId(1);
        let (mut root, _, _) = fixture(player);
        counter_replacement_drivers(&mut root, player);
        let entering = exiled_counter_entry(&mut root, player);
        let entering = root.move_object(entering, zone);
        root.run_frame(EffectFrame::new(
            player,
            vec![Effect::SelectObjects {
                may: false,
                distinct_names: false,
                random: false,
                from: ObjectSelector::Zone(zone),
                predicate: Box::new(CardPredicate::creature()),
                max_total_mana_value: None,
                exact_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                min: 0,
                max: 1.into(),
                effects: vec![Effect::put_onto_battlefield(
                    ObjectSelector::Selected,
                    false,
                )],
                if_declined: vec![],
                slot_per_color: false,
            }],
        ));
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        checked_command(
            &mut root,
            Action::SelectCard {
                player,
                object: entering,
            },
        );
        assert!(matches!(
            root.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { .. }
        ));
        assert!(
            Observation::for_player(&root, viewer)
                .opponent_cards
                .iter()
                .any(|object| object.id == root.state[entering].id.0 as i32 && object.zone == zone),
            "a precommit entrant is public during replacement choices"
        );
        let before = crate::search_state::witness(&root);
        for perspective in [player, viewer] {
            let bytes = Observation::for_player(&root, perspective).to_json();
            let expected = format!("{:x}", Sha256::digest(bytes.as_bytes()));
            assert_eq!(
                root.semantic_viewer_state_hash(perspective).unwrap(),
                expected
            );
            assert_eq!(
                root.semantic_observation(perspective)
                    .unwrap()
                    .identity
                    .viewer_state_hash,
                expected
            );
        }
        assert_eq!(crate::search_state::witness(&root), before);
        let space = PossibleWorldSpace::for_viewer(&root, viewer);
        let materialized = space
            .materialize_index(&root, 0, 31, MaterializeMode::RefreshOpponentCommitment)
            .unwrap();
        let mut sampled = root.clone();
        sampled.determinize(viewer, 11).unwrap();
        for mut branch in [sampled, materialized] {
            assert_eq!(
                branch.state.zones.zone_of(branch.state.now(entering)),
                Some(zone)
            );
            assert_eq!(
                branch
                    .state
                    .suspended_decision
                    .as_ref()
                    .unwrap()
                    .frame
                    .selected,
                root.state
                    .suspended_decision
                    .as_ref()
                    .unwrap()
                    .frame
                    .selected
            );
            checked_command(&mut branch, Action::ChooseMode { player, mode: 0 });
            assert_eq!(
                branch.state.zones.zone_of(branch.state.now(entering)),
                Some(ZoneType::Battlefield)
            );
        }
    }
}

#[test]
fn hidden_selection_foretold_measure_preserves_every_committed_slot() {
    use crate::{
        flow::decision::{Decision, EffectFrame},
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
        state::{card::StaticAbility, mana::ManaCost},
    };
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, _, _) = fixture(player);
    let object_ids: Vec<_> = root
        .state
        .latest_objects()
        .filter(|(_, object_id)| object_id.owner == player)
        .map(|(index, _)| index)
        .collect();
    let bolts: Vec<_> = object_ids
        .iter()
        .copied()
        .filter(|object_id| root.state[*object_id].name == "Lightning Bolt")
        .take(3)
        .collect();
    let ogres: Vec<_> = object_ids
        .iter()
        .copied()
        .filter(|object_id| root.state[*object_id].name == "Gray Ogre")
        .take(2)
        .collect();
    for object_id in object_ids {
        root.move_object(object_id, ZoneType::Graveyard);
    }
    // Two foretold slots can consume either of two names. With two of the
    // three instants already selected in the library, only 14 of the 20
    // ordered fills remain compatible: 2 Ogre/Ogre and 12 Ogre/Bolt fills.
    for object_id in bolts.iter().chain(&ogres) {
        let current = root.state.now(*object_id);
        root.state[current]
            .statics
            .push(StaticAbility::Foretell(ManaCost::parse("{1}")));
        root.move_object(
            current,
            if bolts.contains(object_id) {
                ZoneType::Library
            } else {
                ZoneType::Exile
            },
        );
    }
    // The library and exile objects those cards are now.
    let current = |objects: &[ObjectId]| -> Vec<ObjectId> {
        objects
            .iter()
            .map(|object| root.state.now(*object))
            .collect()
    };
    let (bolts, ogres) = (current(&bolts), current(&ogres));
    for object_id in &ogres {
        let object = root.state.live(*object_id).unwrap();
        record_foretold(&mut root, object, player, None);
    }
    // The constructed root starts with unknown library positions. The
    // visible setup moves above would otherwise disclose all three Bolts.
    assert_eq!(root.state.players[player.0].known_library.public.len(), 3);
    root.state.players[player.0].known_library.forget_order();
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::search_library(
            CardPredicate {
                card_type: Some(CardType::Instant),
                ..Default::default()
            },
            3.into(),
            vec![Effect::return_to_hand(ObjectSelector::Selected)],
        )],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    for object_id in &bolts[..2] {
        checked_command(
            &mut root,
            Action::SelectCard {
                player,
                object: *object_id,
            },
        );
    }
    let space = PossibleWorldSpace::for_viewer(&root, viewer);
    assert_eq!(space.worlds().len(), 1);
    assert_eq!(
        space.total_weight(),
        14,
        "count compatible physical deals, not subset choices"
    );
    for seed in 0..8 {
        let exact = space
            .materialize_index(&root, 0, seed, MaterializeMode::RefreshOpponentCommitment)
            .unwrap();
        let mut sampled = root.clone();
        sampled.determinize(viewer, seed).unwrap();
        for mut branch in [exact, sampled] {
            let Decision::SelectObjects { selected, .. } =
                &branch.state.suspended_decision.as_ref().unwrap().decision
            else {
                panic!("selection remains pending");
            };
            assert_eq!(selected.len(), 2);
            for object in selected {
                let object_id = *object;
                assert_eq!(branch.state[object_id].name, "Lightning Bolt");
                assert!(branch
                    .state
                    .zones
                    .contains(object_id, ZoneType::Library, player));
            }
            checked_command(&mut branch, Action::Decline { player });
            assert_eq!(branch.state.zones.size(ZoneType::Hand, player), 2);
            assert_eq!(
                branch
                    .hidden_commitments(viewer)
                    .hidden_slots(&branch, player)
                    .exile_counts(),
                (2, 0)
            );
            assert!(branch
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .iter()
                .all(|object_id| branch.state[*object_id].name == "Lightning Bolt"));
        }
    }
}

#[test]
fn retained_creation_precedes_allocation_and_preserves_copy_entry_terms() {
    use crate::flow::decision::{EffectFrame, FrameCompletion};
    use crate::state::card::ReplacementEffect;
    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    let source = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let object = game.state.permanents[source].as_ref().unwrap().object;
    game.state[object].replacement_effects = vec![ReplacementEffect::EntersWithCounters {
        tapped_if: None,
        on: EntryScope::This,
        count: 1.into(),
        condition: None,
        kind: CounterKind::PlusOnePlusOne,
    }];
    for multiplier in [2, 3] {
        let id = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        let object = game.state.permanents[id].as_ref().unwrap().object;
        game.state[object].replacement_effects =
            vec![ReplacementEffect::MultiplyTokens { multiplier }];
    }
    counter_replacement_drivers(&mut game, player);
    let mut frame = EffectFrame::new(
        player,
        vec![
            Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::This,
                exceptions: vec![CopyException::SetBasePt {
                    power: Some(EffectValue::Fixed(4)),
                    toughness: Some(EffectValue::Fixed(5)),
                }],
                tapped: false,
                tapped_and_attacking: false,
            },
            Effect::gain_life(3),
        ],
    );
    frame.bind_source(Some(object), game.permanent_object(source));
    frame.completion = FrameCompletion::Continue;
    let cards_before = game.state.objects.len();
    game.run_frame(frame);
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(
        game.state.objects.len(),
        cards_before,
        "no allocation before creation choice"
    );
    let measure = |game: &Game| {
        use crate::agent::observation::Observation;
        use crate::agent::{
            observation_encoder::ObservationEncoderConfig, observation_limits::ObservationLimits,
            observation_rows::InputRows,
        };
        let obs = Observation::for_player(game, player);
        let mut config = ObservationEncoderConfig::default();
        config.layout.limits.facts = 4096;
        let encoded = InputRows::read(&obs, &config).unwrap();
        let facts = encoded.count("facts");
        let relations = encoded.count("relations");
        serde_json::json!({
            "facts": facts,
            "relations": relations,
            "default_overflow": facts > ObservationLimits::default().facts,
        })
    };
    let mut occupancy = vec![measure(&game)];
    let root = crate::search_state::witness(&game);
    let mut replay = game.clone();
    for (branch_index, branch) in [&mut game, &mut replay].into_iter().enumerate() {
        checked_command(branch, Action::ChooseMode { player, mode: 0 });
        assert_eq!(branch.state.objects.len(), cards_before + 6);
        for _ in 0..6 {
            if branch_index == 0 {
                occupancy.push(measure(branch));
            }
            assert_eq!(branch.state.players[0].life, 20, "suffix waits for entries");
            assert!(branch
                .state
                .latest_objects()
                .skip(cards_before)
                .all(|(id, _)| branch.state.zones.zone_of(branch.state.now(id)).is_none()));
            checked_command(branch, Action::ChooseMode { player, mode: 0 });
        }
        let tokens: Vec<_> = branch
            .state
            .latest_objects()
            .skip(cards_before)
            .map(|(id, object)| {
                assert_eq!(object.kind(), ObjectKind::Token);
                branch.state.permanent_of(branch.state.now(id)).unwrap()
            })
            .collect();
        for token in tokens {
            let permanent = branch.state.permanents[token].as_ref().unwrap();
            assert_eq!(permanent.counter_count(CounterKind::PlusOnePlusOne), 4);
            assert_eq!(branch.characteristics(token).pt(), (8, 9));
        }
        assert_eq!(branch.state.players[0].life, 23);
    }
    assert_eq!(
        crate::search_state::witness(&game),
        crate::search_state::witness(&replay)
    );
    assert_ne!(crate::search_state::witness(&game), root);
    if let Ok(path) = std::env::var("TOKEN_CREATION_OCCUPANCY") {
        std::fs::write(path, serde_json::to_string_pretty(&occupancy).unwrap()).unwrap();
    }
}

#[test]
fn hidden_selection_library_inspections_preserve_known_prefixes_and_refresh_unknown_ones() {
    use crate::{
        flow::decision::EffectFrame,
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
    };
    for effect in [
        Effect::Scry { count: 3 },
        Effect::surveil(3),
        Effect::look_at_top(
            3,
            CardPredicate::default(),
            1,
            1,
            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
            LibraryEnd::Bottom,
        ),
    ] {
        let player = PlayerId(0);
        let viewer = PlayerId(1);
        let (mut root, _, _) = fixture(player);
        root.run_frame(EffectFrame::new(player, vec![effect]));
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        let before = root
            .state
            .suspended_decision
            .as_ref()
            .unwrap()
            .decision
            .library_inspection()
            .unwrap()
            .1
            .to_vec();
        let mut known = root.clone();
        known.determinize(player, 241).unwrap();
        assert_eq!(known.library_top_objects(player, 3), before);
        assert_eq!(
            known.state.suspended_decision,
            root.state.suspended_decision
        );
        let mut unknown = root.clone();
        unknown.determinize(viewer, 241).unwrap();
        let space = PossibleWorldSpace::for_viewer(&root, viewer);
        let materialized = space
            .materialize_index(&root, 0, 241, MaterializeMode::RefreshOpponentCommitment)
            .unwrap();
        for mut branch in [unknown, materialized] {
            let looked = branch
                .state
                .suspended_decision
                .as_ref()
                .unwrap()
                .decision
                .library_inspection()
                .unwrap()
                .1
                .to_vec();
            assert_eq!(looked.len(), 3);
            assert_eq!(looked, branch.library_top_objects(player, 3));
            assert_ne!(
                looked, before,
                "the unknown prefix is sampled, not secretly pinned"
            );
            assert!(looked.iter().all(|object| branch.state.zones.contains(
                *object,
                ZoneType::Library,
                player
            )));
            let observation = crate::agent::observation::Observation::for_player(&branch, viewer);
            assert!(!observation
                .agent_cards
                .iter()
                .chain(&observation.opponent_cards)
                .any(|object| object.zone == ZoneType::Library));
            let action = branch.action_space().unwrap().actions[0].clone();
            checked_command(&mut branch, action);
        }
    }
}

/// A look at the library's top keeps its predicate in the selection
/// domain: an opponent's resampled prefix offers exactly the cards that
/// qualify, and declines when none does.
#[test]
fn hidden_library_top_selection_rereads_candidates_in_a_resampled_prefix() {
    use crate::flow::decision::{Decision, EffectFrame, SelectionDomain};
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, _, _) = fixture(player);
    let creature = |game: &Game, object: ObjectId| game.state[object].name == "Gray Ogre";
    let top = root.library_top_objects(player, 3);
    assert!(top.iter().any(|&object| creature(&root, object)));
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::look_at_top(
            3,
            CardPredicate::creature(),
            1,
            1,
            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
            LibraryEnd::Bottom,
        )],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let (mut empty, mut offered) = (false, false);
    for seed in 0..64 {
        let mut branch = root.clone();
        branch.determinize(viewer, seed).unwrap();
        let Decision::SelectObjects {
            from: Some(SelectionDomain::LibraryTop(_)),
            pool,
            candidates,
            min,
            ..
        } = &branch.state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("a pending look at the library's top");
        };
        assert_eq!(*pool, branch.library_top_objects(player, 3));
        let qualifying: Vec<_> = pool
            .iter()
            .copied()
            .filter(|&object| creature(&branch, object))
            .collect();
        assert_eq!(*candidates, qualifying);
        let actions = &branch.action_space().unwrap().actions;
        let declines = actions
            .iter()
            .any(|action| matches!(action, Action::Decline { .. }));
        if qualifying.is_empty() {
            empty = true;
            assert_eq!(*min, 0);
            assert!(declines, "a prefix with no creature declines");
        } else {
            offered = true;
            assert_eq!(*min, 1);
            assert!(!declines);
            for object in qualifying {
                assert!(actions.contains(&Action::SelectCard { player, object }));
            }
        }
        if empty && offered {
            return;
        }
    }
    panic!("sampled prefixes cover both a creature and none");
}

/// A slotted choice from a hidden hand keeps its slots in every sampled
/// world: the opponent's resampled hand offers exactly the cards that fill
/// some slot, and a total mana value budget excludes the cards over it.
#[test]
fn hidden_hand_slotted_selection_rereads_candidates_in_a_resampled_hand() {
    use crate::flow::decision::{Decision, EffectFrame};
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, _, _) = fixture(player);
    // A land matches only the ninth slot.
    let mut slots = vec![CardPredicate::creature(); 8];
    slots.push(CardPredicate::land());
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::SelectObjects {
            may: true,
            distinct_names: false,
            random: false,
            from: ObjectSelector::Zone(ZoneType::Hand),
            predicate: Box::new(CardPredicate::default()),
            max_total_mana_value: Some(Box::new(EffectValue::Fixed(2))),
            exact_mana_value: None,
            slots: slots.clone(),
            max_mana_value: None,
            min: 0,
            max: 2.into(),
            effects: Vec::new(),
            if_declined: Vec::new(),
            slot_per_color: false,
        }],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let mut offered = false;
    for seed in 0..32 {
        let mut branch = root.clone();
        branch.determinize(viewer, seed).unwrap();
        let Decision::SelectObjects { candidates, .. } =
            &branch.state.suspended_decision.as_ref().unwrap().decision
        else {
            panic!("a pending hand selection");
        };
        let hand = branch
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .to_vec();
        for &object in &hand {
            let fills = slots
                .iter()
                .any(|slot| branch.object_matches_predicate(object, slot, Asker::SourceNotKept))
                && branch.object_mana_value(object) <= 2;
            assert_eq!(candidates.contains(&object), fills);
            offered |= fills;
        }
    }
    assert!(offered, "some sampled hand holds a land or cheap creature");
}

/// A resolved mana-value bound joins the selection predicate; a bound
/// below zero admits no card, and zero admits only lands.
#[test]
fn selection_mana_value_bound_below_zero_admits_no_card() {
    use crate::flow::decision::{Decision, EffectFrame};
    let player = PlayerId(0);
    for (limit, offered) in [(-1, false), (0, true)] {
        let (mut game, _, _) = fixture(player);
        game.run_frame(EffectFrame::new(
            player,
            vec![Effect::SelectObjects {
                may: false,
                distinct_names: false,
                random: false,
                from: ObjectSelector::Zone(ZoneType::Library),
                predicate: Box::new(CardPredicate::default()),
                max_total_mana_value: None,
                exact_mana_value: None,
                slots: Vec::new(),
                max_mana_value: Some(Box::new(EffectValue::Fixed(limit))),
                min: 1,
                max: 1.into(),
                effects: Vec::new(),
                if_declined: Vec::new(),
                slot_per_color: false,
            }],
        ));
        let pending = game
            .state
            .suspended_decision
            .as_ref()
            .map(|suspended| &suspended.decision);
        assert_eq!(pending.is_some(), offered, "limit {limit}");
        if let Some(Decision::SelectObjects { candidates, .. }) = pending {
            assert!(!candidates.is_empty());
            assert!(candidates
                .iter()
                .all(|&object| game.state[object].name == "Mountain"));
        }
    }
}

#[test]
fn resolution_casts_offer_and_execute_cleave_only_when_paying() {
    use crate::{
        flow::decision::EffectFrame,
        state::{card::SpellProfile, mana::Mana, permission::PlayCost, player::ManaPayment},
    };
    let player = PlayerId(0);
    for free in [true, false] {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("caster", BTreeMap::from([("Inspired Idea".into(), 40)])),
                PlayerConfig::new("opponent", BTreeMap::from([("Island".into(), 40)])),
            ],
            608,
            false,
        );
        game.keep_opening_hands();
        let object = game.library_top_objects(player, 1)[0];
        game.mana_payment[player.0] = ManaPayment::Auto;
        game.state.players[player.0].mana_pool = Mana::parse("3UU").into();
        let window = CastWindow {
            cost: if free {
                PlayCost::WithoutPayingManaCost
            } else {
                PlayCost::Normal
            },
            ..CastWindow::new(CastFrom::LibraryTop)
        };
        game.run_frame(EffectFrame::new(
            player,
            vec![Effect::MayCast(Box::new(window))],
        ));
        let space = game.suspended_decision_action_space().unwrap();
        let front = Action::SelectCard { player, object };
        let cleaved = Action::CastSpell {
            player,
            object,
            profile: SpellProfile::Swapped(TextSwap::Cleave),
            route: None,
        };
        assert!(space.actions.contains(&front));
        assert_eq!(space.actions.contains(&cleaved), !free);
        game.publish_action_space(space);
        checked_command(&mut game, if free { front } else { cleaved });
        let Some(StackObject::Spell(spell)) = game.state.stack_objects.last() else {
            panic!("Inspired Idea should be on the stack");
        };
        assert_eq!(
            spell.profile,
            if free {
                SpellProfile::Front
            } else {
                SpellProfile::Swapped(TextSwap::Cleave)
            }
        );
        assert_eq!(
            game.state.players[player.0].mana_pool.total(),
            if free { 5 } else { 0 }
        );
    }
}

/// A pending free cast of the looked-at top card keeps that exact card for
/// its chooser, or the offered cast would name a card no longer on top.
#[test]
fn determinize_keeps_a_pending_library_top_cast_for_its_chooser() {
    use crate::flow::decision::EffectFrame;
    let player = PlayerId(0);
    let (mut root, _, _) = fixture(player);
    let castable = root
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .iter()
        .copied()
        .find(|object| root.state[*object].types.is_creature())
        .unwrap();
    root.state
        .zones
        .reposition(ZoneType::Library, player, castable, usize::MAX);
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::MayCast(Box::new(
            CastWindow::new(CastFrom::LibraryTop).free(),
        ))],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    for seed in 0..16 {
        let mut branch = root.clone();
        branch.determinize(player, seed).unwrap();
        assert_eq!(branch.library_top_objects(player, 1), vec![castable]);
        assert_eq!(
            branch.state.suspended_decision,
            root.state.suspended_decision
        );
        let action = branch.action_space().unwrap().actions[0].clone();
        checked_command(&mut branch, action);
    }
}

/// Equal current choices can retain different work. These are constructed
/// positions, serialized for the Python model witness below.
#[test]
fn effect_execution_inputs_separate_results_iteration_and_completion() {
    use crate::agent::observation::Observation;
    use crate::agent::observation_encoder::{ObservationEncodeError, ObservationEncoderConfig};
    use crate::agent::observation_layout::relation;
    use crate::agent::observation_rows::InputRows;
    use crate::flow::decision::{
        Decision, EffectFrame, FrameCompletion, ResolutionTarget, SuspendedResolution,
        TargetIteration,
    };
    use crate::flow::proposed_event::{
        CounterProvenance, EventBinding, EventCause, ProposedEvent, TokenSource, ZoneEntry,
    };
    let player = PlayerId(0);
    let (base, first, second) = fixture(player);
    // Match the object coordinates in the Python execution evidence fixture.
    let mut config = ObservationEncoderConfig::default();
    config.layout.limits.permanents_per_player = 40;
    config.layout.limits.relations = 64;
    let mut evidence = Vec::new();
    for case in [
        "selected",
        "iteration",
        "completion",
        "counter_cause",
        "token_count",
        "departed_source",
    ] {
        let mut observations = Vec::new();
        let mut inputs = Vec::new();
        let mut private = Vec::new();
        for choice in 0..2 {
            let mut game = base.clone();
            let subject = if choice == 0 { first } else { second };
            let mut frame = EffectFrame::new(player, vec![Effect::gain_life(1)]);
            match case {
                "selected" => {
                    frame.selected.push(game.permanent_object(subject).unwrap());
                    frame.queue = vec![Effect::Tap {
                        what: ObjectSelector::Selected,
                    }]
                    .into();
                }
                "iteration" => {
                    frame.iteration = Some(TargetIteration {
                        remaining: vec![ResolutionTarget {
                            target: Target::Permanent(subject),
                            requirement: 0,
                            legal: true,
                            division: 0,
                        }]
                        .into(),
                        effects: vec![Effect::Tap {
                            what: ObjectSelector::Targets,
                        }],
                    })
                }
                "completion" => {
                    frame.completion = FrameCompletion::Event {
                        event: if choice == 0 {
                            GameEvent::Scried { player }
                        } else {
                            GameEvent::Surveilled { player }
                        },
                        frame: Box::new(EffectFrame::new(player, vec![])),
                    }
                }
                "counter_cause" => {
                    frame.batch = Some(game.event_batch(
                        crate::flow::proposed_event::EventBinding::None,
                        [ProposedEvent::CounterChange {
                            provenance: CounterProvenance::new(if choice == 0 {
                                EventCause::Effect
                            } else {
                                EventCause::TurnAction
                            }),
                            target: game.permanent_object(first).unwrap(),
                            kind: CounterKind::PlusOnePlusOne,
                            delta: 1,
                            by: Some(player),
                        }],
                    ))
                }
                "token_count" => {
                    frame.batch = Some(game.event_batch(
                        EventBinding::Created { attacking: false },
                        [ProposedEvent::CreateTokens {
                            definition: Box::new(TokenSource::Registered {
                                key: "token.food".into(),
                                base_pt: None,
                            }),
                            controller: player,
                            count: choice + 1,
                            added: None,
                            entry: ZoneEntry::default(),
                        }],
                    ));
                }
                "departed_source" => {
                    let object = game.state.permanents[first].as_ref().unwrap().object;
                    let source = game.permanent_object(first).unwrap();
                    let object = game.move_object(object, ZoneType::Graveyard);
                    let mut lki = game.object_lki(source).unwrap().clone();
                    // Two possible histories with the same present board and
                    // offers, but a consequential captured power of 2 versus 3.
                    lki.power += choice;
                    game.record_object_lki(lki);
                    frame.bind_source(Some(object), Some(source));
                    frame.queue = vec![Effect::gain_life(
                        ObjectSelector::This.property(ObjectProperty::Power, Aggregate::Sum),
                    )]
                    .into();
                    frame.completion = FrameCompletion::Event {
                        event: GameEvent::Scried { player },
                        frame: Box::new(EffectFrame::new(player, vec![])),
                    };
                }
                _ => unreachable!(),
            }
            game.state.suspended_decision = Some(SuspendedResolution {
                frame,
                decision: Decision::ChooseOption {
                    player,
                    options: vec![vec![], vec![Effect::gain_life(2)]],
                },
            });
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            crate::scene::tests::check_execution_choice(&game, case, choice, first, second);
            let obs = Observation::for_player(&game, player);
            let input = InputRows::read(&obs, &config).unwrap();
            let relations: Vec<_> = input
                .rows("relations")
                .into_iter()
                .flat_map(|row| row[..relation::SPELL_PROFILE].iter().copied())
                .collect();
            let mut small = config;
            small.layout.limits.facts = 1;
            assert!(matches!(
                InputRows::read(&obs, &small),
                Err(ObservationEncodeError::Capacity { field: "facts", .. })
            ));
            let capture = game.capture_decision(player, 0).unwrap();
            evidence.push(
                serde_json::json!({"case":case,"choice":choice,"capture":capture,
                "facts": input.cells("facts"), "relations": relations}),
            );
            assert_eq!(
                game.clone().capture_decision(player, 0).unwrap().digest,
                capture.digest
            );
            private.push(game.continuation_frames(PlayerId(1)));
            observations.push(obs.to_json());
            inputs.push(input);
        }
        assert_eq!(
            observations[0], observations[1],
            "same present offers: {case}"
        );
        assert_eq!(
            private[0], private[1],
            "opponent cannot inspect private execution: {case}"
        );
        assert!(
            inputs[0].rows("facts") != inputs[1].rows("facts")
                || inputs[0].rows("relations") != inputs[1].rows("relations"),
            "retained distinction: {case}"
        );
    }
    if let Ok(path) = std::env::var("EFFECT_EXECUTION_EVIDENCE") {
        std::fs::write(path, serde_json::to_string(&evidence).unwrap()).unwrap();
    }
}

/// A secret choice from inspected positions reveals the count moved, not the
/// position it came from. Knowledge hooks must consume that public scope,
/// rather than the true object's index in the library.
#[test]
fn hidden_knowledge_private_selection_does_not_disclose_departing_position() {
    use crate::{agent::observation::Observation, flow::decision::EffectFrame};

    for player in [PlayerId(0), PlayerId(1)] {
        let viewer = PlayerId(1 - player.0);
        let (mut root, _, _) = fixture(player);
        // Publicly place three cards on top before the private inspection.
        // A knowledge implementation must retain these exact positions.
        let mut visible = Vec::new();
        for name in ["Gray Ogre", "Lightning Bolt", "Mountain"] {
            let object = root
                .state
                .zones
                .zone_objects(ZoneType::Library, player)
                .iter()
                .copied()
                .find(|object| root.state[*object].name == name)
                .expect("fixture has each definition in the library");
            visible.push(root.move_object(object, ZoneType::Graveyard));
        }
        for object in visible {
            root.move_object(object, ZoneType::Library);
        }
        assert_eq!(root.state.players[player.0].known_library.public.len(), 3);
        root.run_frame(EffectFrame::new(
            player,
            vec![Effect::look_at_top(
                3,
                CardPredicate::default(),
                1,
                2,
                Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                LibraryEnd::Bottom,
            )],
        ));
        root.publish_action_space(root.suspended_decision_action_space().unwrap());
        let inspected = root.library_top_objects(player, 3);
        let mut observations = Vec::new();
        for selected in &inspected {
            let mut branch = root.clone();
            checked_command(
                &mut branch,
                Action::SelectCard {
                    player,
                    object: *selected,
                },
            );
            checked_command(&mut branch, Action::Decline { player });
            assert!(branch.state.zones.contains(
                branch.state.zones.successor(*selected).unwrap(),
                ZoneType::Hand,
                player,
            ));
            assert!(branch.state.suspended_decision.is_some());
            observations.push(Observation::for_player(&branch, viewer).to_json());
        }
        assert_eq!(observations[0], observations[1]);
        assert_eq!(observations[1], observations[2]);
    }
}

#[test]
fn hidden_knowledge_public_positions_survive_both_samplers_and_private_refresh() {
    use crate::{agent::observation::Observation, possible_worlds::PossibleWorldSpace};
    for owner in [PlayerId(0), PlayerId(1)] {
        let viewer = PlayerId(1 - owner.0);
        let (mut game, _, _) = fixture(owner);
        let mut visible = Vec::new();
        for name in ["Lightning Bolt", "Mountain"] {
            let object = game
                .state
                .zones
                .zone_objects(ZoneType::Library, owner)
                .iter()
                .copied()
                .find(|object| game.state[*object].name == name)
                .unwrap();
            visible.push(game.move_object(object, ZoneType::Graveyard));
        }
        for object in visible {
            game.move_object(object, ZoneType::Library);
        }
        game.refresh_priority_actions(viewer);
        let original = Observation::for_player(&game, viewer);
        assert_eq!(original.opponent.known_library.len(), 2);
        let space = PossibleWorldSpace::for_viewer(&game, viewer);
        assert_eq!(space.projection().known_library.values().sum::<u32>(), 2);
        let before = game.state.deterministic_hash();
        for seed in 0..16 {
            let mut sampled = game.clone();
            sampled.determinize(viewer, seed).unwrap();
            assert_eq!(
                Observation::for_player(&sampled, viewer)
                    .opponent
                    .known_library,
                original.opponent.known_library
            );
            let knowledge = &sampled.state.players[owner.0].known_library;
            assert_eq!(knowledge.own, knowledge.public);
            sampled.determinize(owner, seed).unwrap();
            sampled.assert_library_knowledge();
        }
        for index in 0..space.worlds().len() {
            let mut branch = space
                .materialize_index(
                    &game,
                    index,
                    index as u64,
                    crate::possible_worlds::MaterializeMode::PreserveViewerRoot,
                )
                .unwrap();
            assert_eq!(
                Observation::for_player(&branch, viewer)
                    .opponent
                    .known_library,
                original.opponent.known_library
            );
            branch.determinize(owner, index as u64).unwrap();
            branch.assert_library_knowledge();
        }
        assert_eq!(game.state.deterministic_hash(), before);
        let definition = game.state[game.library_top_objects(owner, 1)[0]].definition_id;
        let count = game.state.players[owner.0]
            .known_hand
            .get(&definition)
            .copied()
            .unwrap_or(0);
        game.draw_cards(owner, 1);
        assert_eq!(
            game.state.players[owner.0].known_hand.get(&definition),
            Some(&(count + 1))
        );
        assert_eq!(
            Observation::for_player(&game, viewer)
                .opponent
                .known_library
                .len(),
            1
        );
        game.shuffle_library(owner);
        assert!(game.state.players[owner.0].known_library.is_empty());
        assert_eq!(
            game.state.players[owner.0].known_hand.get(&definition),
            Some(&(count + 1))
        );
    }
}

#[test]
fn hidden_knowledge_secret_hand_departure_weakens_each_minimum_without_identifying_it() {
    for owner in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(owner);
        game.remember_hand(owner);
        let before = game.state.players[owner.0].known_hand.clone();
        let hand = game
            .state
            .zones
            .zone_objects(ZoneType::Hand, owner)
            .to_vec();
        let mut views = Vec::new();
        for object in hand {
            let mut branch = game.clone();
            branch.move_object(object, ZoneType::Library);
            let expected: BTreeMap<_, _> = before
                .iter()
                .filter_map(|(definition, count)| (*count > 1).then_some((*definition, count - 1)))
                .collect();
            assert_eq!(branch.state.players[owner.0].known_hand, expected);
            views.push(
                crate::agent::observation::Observation::for_player(&branch, PlayerId(1 - owner.0))
                    .to_json(),
            );
        }
        assert!(views.windows(2).all(|pair| pair[0] == pair[1]));
    }
}

#[test]
fn hidden_knowledge_private_cap_keeps_complete_public_facts() {
    for owner in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(owner);
        let objects = game.library_top_objects(owner, 30);
        let public: BTreeMap<_, _> = objects
            .iter()
            .enumerate()
            .skip(10)
            .take(10)
            .map(|(position, object)| (position, game.state[*object].definition_id))
            .collect();
        let private: BTreeMap<_, _> = objects
            .iter()
            .enumerate()
            .skip(20)
            .take(10)
            .map(|(position, object)| (position, game.state[*object].definition_id))
            .collect();
        game.state.players[owner.0].known_library.public = public.clone();
        game.state.players[owner.0].known_library.own = private;
        game.remember_library_objects(owner, &objects[..1]);
        assert_eq!(game.state.players[owner.0].known_library.public, public);
        let facts = game.library_facts(owner, owner);
        assert_eq!(facts.len(), 20);
        assert!(public
            .iter()
            .all(|(position, definition)| facts.get(position) == Some(definition)));
        for seed in 0..16 {
            let mut branch = game.clone();
            branch.determinize(owner, seed).unwrap();
            branch.assert_library_knowledge();
            assert_eq!(branch.library_facts(owner, owner), facts);
        }
    }
}

#[test]
fn hidden_knowledge_public_prefix_survives_a_pending_inspection() {
    use crate::{
        agent::observation::Observation,
        flow::decision::EffectFrame,
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
    };
    for (owner, reveal) in [PlayerId(0), PlayerId(1)]
        .into_iter()
        .flat_map(|owner| [false, true].map(|reveal| (owner, reveal)))
    {
        let viewer = PlayerId(1 - owner.0);
        let (mut game, _, _) = fixture(owner);
        let mut visible = Vec::new();
        for name in ["Gray Ogre", "Lightning Bolt", "Mountain"] {
            let object = game
                .state
                .zones
                .zone_objects(ZoneType::Library, owner)
                .iter()
                .copied()
                .find(|object| game.state[*object].name == name)
                .unwrap();
            visible.push(game.move_object(object, ZoneType::Graveyard));
        }
        for object in visible {
            game.move_object(object, ZoneType::Library);
        }
        game.run_frame(EffectFrame::new(
            owner,
            vec![if reveal {
                Effect::look_at_top(
                    3,
                    CardPredicate::default(),
                    1,
                    2,
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Hand),
                    LibraryEnd::Bottom,
                )
            } else {
                Effect::surveil(3)
            }],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let known = Observation::for_player(&game, viewer)
            .opponent
            .known_library;
        assert_eq!(known.len(), 3);
        for seed in 0..16 {
            let mut branch = game.clone();
            branch.determinize(viewer, seed).unwrap();
            assert_eq!(
                Observation::for_player(&branch, viewer)
                    .opponent
                    .known_library,
                known
            );
        }
        let space = PossibleWorldSpace::for_viewer(&game, viewer);
        for index in 0..space.worlds().len() {
            let branch = space
                .materialize_index(
                    &game,
                    index,
                    index as u64,
                    MaterializeMode::RefreshOpponentCommitment,
                )
                .unwrap();
            assert_eq!(
                Observation::for_player(&branch, viewer)
                    .opponent
                    .known_library,
                known
            );
        }
    }
}

#[test]
fn hidden_knowledge_transient_departures_cannot_leave_false_hidden_zone_facts() {
    for owner in [PlayerId(0), PlayerId(1)] {
        for zone in [ZoneType::Library, ZoneType::Hand] {
            let (mut game, _, _) = fixture(owner);
            let inspected = game.library_top_objects(owner, 3);
            game.remember_library_objects(owner, &inspected);
            game.remember_hand(owner);
            let expected_hand = game.state.players[owner.0].known_hand.clone();
            let token = game.create_token("token.ally", owner).unwrap();
            let object = game.permanent_object(token).unwrap();
            game.move_object(object, zone);
            game.finish_state_based_batch();
            game.assert_library_knowledge();
            if zone == ZoneType::Library {
                assert_eq!(game.library_facts(owner, owner).len(), 3);
            }
            assert_eq!(game.state.players[owner.0].known_hand, expected_hand);
        }
    }
}

#[test]
fn hidden_knowledge_forced_single_bottom_is_remembered() {
    use crate::flow::decision::EffectFrame;
    for owner in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(owner);
        let top = game.library_top_objects(owner, 1)[0];
        let definition = game.state[top].definition_id;
        game.run_frame(EffectFrame::new(
            owner,
            vec![Effect::look_at_top(
                1,
                CardPredicate::default(),
                0,
                1,
                Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                LibraryEnd::Bottom,
            )],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        checked_command(&mut game, Action::Decline { player: owner });
        let bottom = game.state.zones.size(ZoneType::Library, owner) - 1;
        assert_eq!(
            game.library_facts(owner, owner).get(&bottom),
            Some(&definition)
        );
        assert!(game.library_facts(owner, PlayerId(1 - owner.0)).is_empty());
    }
}

#[test]
fn hidden_knowledge_search_reveals_do_not_displace_a_known_top() {
    use crate::flow::decision::EffectFrame;
    use crate::possible_worlds::{MaterializeMode, PossibleWorldSpace};
    for owner in [PlayerId(0), PlayerId(1)] {
        let viewer = PlayerId(1 - owner.0);
        let (mut game, _, _) = fixture(owner);
        let top = game.library_top_objects(owner, 1)[0];
        let definition = game.state[top].definition_id;
        game.state
            .known_library_mut(owner)
            .public
            .insert(0, definition);
        game.run_frame(EffectFrame::new(
            owner,
            vec![Effect::search_distinct_names(
                CardPredicate::default(),
                EffectValue::Fixed(2),
                vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
            )],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        for seed in 0..8 {
            let mut branch = game.clone();
            branch.determinize(viewer, seed).unwrap();
            assert_eq!(
                branch.library_facts(owner, viewer).get(&0),
                Some(&definition)
            );
        }
        let space = PossibleWorldSpace::for_viewer(&game, viewer);
        space
            .materialize_index(&game, 0, 7, MaterializeMode::RefreshOpponentCommitment)
            .unwrap();
        let selected = game
            .state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .iter()
            .copied()
            .find(|object| game.state[*object].definition_id != definition)
            .unwrap();
        checked_command(
            &mut game,
            Action::SelectCard {
                player: owner,
                object: selected,
            },
        );
        // A private selection in progress is an ordinary library search:
        // sampling keeps the chosen card and the public top fact.
        for (seed, perspective) in (0..8).flat_map(|seed| [(seed, viewer), (seed, owner)]) {
            let mut branch = game.clone();
            branch.determinize(perspective, seed).unwrap();
            assert_eq!(
                branch.library_facts(owner, perspective).get(&0),
                Some(&definition)
            );
        }
    }
}

/// Resolve through the printed ability, with the same stack placement and
/// counter operations that priority uses.
fn history_game(name: &str) -> (Game, PermanentId) {
    let deck = BTreeMap::from([(name.to_owned(), 12), ("Forest".to_owned(), 28)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        608_2026,
        false,
    );
    game.keep_opening_hands();
    let permanent = game
        .scenario_force_battlefield(PlayerId(0), name, true)
        .unwrap();
    (game, permanent)
}

#[test]
fn cat_collector_two_gains_before_matching_create_one_cat() {
    let (mut game, _) = history_game("Cat Collector");
    let player = PlayerId(0);
    game.state.turn.active_player = player;
    assert_eq!(game.commit_life_change(player, 3), 3);
    assert_eq!(game.commit_life_change(player, 2), 2);
    let ordinals: Vec<_> = game
        .state
        .pending_events
        .iter()
        .filter_map(|event| match event {
            GameEvent::LifeChanged { gain_ordinal, .. } => Some(*gain_ordinal),
            _ => None,
        })
        .collect();
    assert_eq!(ordinals, [1, 2]);
    game.process_game_events();
    assert_eq!(game.state.turn.history[0].life_gains, 2);
    assert_eq!(game.state.pending_triggers.len(), 1);
    assert!(game.flush_triggers().is_none());
    game.resolve_top_of_stack();
    assert_eq!(
        game.iter_battlefield_permanents(player)
            .filter(|&id| game.state[game.permanent_object(id).unwrap()].name == "Cat Token")
            .count(),
        1
    );

    for (active, expected_triggers) in [(PlayerId(1), 0), (player, 1)] {
        while game.active_player() != active {
            game.state.turn.advance_step();
        }
        assert_eq!(game.state.turn.history[player.0].life_gains, 0);
        game.gain_life(player, 1);
        assert_eq!(game.state.pending_triggers.len(), expected_triggers);
    }
}

#[test]
fn venom_connoisseur_only_resolved_triggers_advance_their_source() {
    let (mut game, source) = history_game("Venom Connoisseur");
    let player = PlayerId(0);
    let original = game.permanent_object(source).unwrap();
    let trigger = |game: &mut Game| {
        game.create_token("token.ally", player);
        game.process_game_events();
        assert!(game.flush_triggers().is_none());
        game.state.stack_objects.last().unwrap().id()
    };
    let countered = trigger(&mut game);
    game.counter_ability(countered, None);
    assert!(game.state.turn.ability_resolutions_this_turn.is_empty());
    trigger(&mut game);
    game.resolve_top_of_stack();
    assert!(game
        .characteristics(source)
        .keywords
        .has(Keyword::Deathtouch));
    trigger(&mut game);
    let exiled = game.move_object(original, ZoneType::Exile);
    let returned = game.move_object(exiled, ZoneType::Battlefield);
    let countered = trigger(&mut game);
    game.counter_ability(countered, None);
    let counts = &game.state.turn.ability_resolutions_this_turn;
    assert_eq!(counts.len(), 1);
    assert_eq!(
        counts.get(&AbilityKey::printed(
            original,
            game.state[returned].definition_id,
            0
        )),
        Some(1)
    );
    trigger(&mut game);
    let observation = crate::agent::observation::Observation::for_player(&game, player);
    assert_eq!(
        observation
            .stack_objects
            .iter()
            .map(|row| row.ability_resolutions)
            .collect::<Vec<_>>(),
        [0, 1]
    );
    assert_ne!(
        observation.stack_objects[0].source_permanent_id,
        observation.stack_objects[1].source_permanent_id
    );
    game.resolve_top_of_stack();
    let ability = game.state[returned].definition_id;
    let count = |game: &Game, source| {
        game.state
            .turn
            .ability_resolutions_this_turn
            .get(&AbilityKey::printed(source, ability, 0))
            .unwrap()
    };
    assert_eq!((count(&game, original), count(&game, returned)), (1, 1));
    let ally = game
        .iter_battlefield_permanents(player)
        .find(|&id| game.state[game.permanent_object(id).unwrap()].name == "Ally Token")
        .unwrap();
    assert!(!game.characteristics(ally).keywords.has(Keyword::Deathtouch));
    game.resolve_top_of_stack();
    assert_eq!((count(&game, original), count(&game, returned)), (2, 1));
    assert!(game.characteristics(ally).keywords.has(Keyword::Deathtouch));
}

#[test]
fn delayed_trigger_does_not_report_its_sources_printed_slot_zero_count() {
    use crate::agent::observation::Observation;
    use crate::state::game_object::AbilitySource;

    let (mut game, source) = history_game("Venom Connoisseur");
    let player = PlayerId(0);
    let object = game.permanent_object(source).unwrap();
    game.create_token("token.ally", player);
    game.process_game_events();
    assert!(game.flush_triggers().is_none());
    game.resolve_top_of_stack();
    assert_eq!(game.state.turn.ability_resolutions_this_turn.len(), 1);

    game.enqueue_inline_trigger(
        AbilitySource::exact(object),
        player,
        InlineTrigger::new(TriggerCarrier::Delayed, vec![Effect::gain_life(1)]),
        None,
    );
    assert!(game.flush_triggers().is_none());
    let obs = Observation::for_player(&game, player);
    assert_eq!(obs.stack_objects[0].ability_resolutions, 0);
}

#[test]
fn separate_printed_abilities_on_one_source_each_resolve_for_the_first_time() {
    let (mut game, permanent) = history_game("Venom Connoisseur");
    let source = game.permanent_object(permanent).unwrap();
    let original = game.state[source].abilities[0].clone();
    game.state[source].abilities.push(original);
    game.create_token("token.ally", PlayerId(0));
    game.process_game_events();
    let choices = game
        .flush_triggers()
        .expect("two printed triggers to order");
    assert_eq!(choices.actions.len(), 2);
    game.publish_action_space(choices.clone());
    checked_command(&mut game, choices.actions[0].clone());
    while !game.state.stack_objects.is_empty() {
        game.resolve_top_of_stack();
    }
    let face = game.state[source].definition_id;
    let counts = &game.state.turn.ability_resolutions_this_turn;
    assert_eq!(counts.get(&AbilityKey::printed(source, face, 0)), Some(1));
    assert_eq!(counts.get(&AbilityKey::printed(source, face, 1)), Some(1));
}

/// CR 725.1a-f. A loss-of-toughness or lethal-damage SBA must happen
/// before cleanup can clear damage, even when a legend choice interrupts
/// that batch. Only the second of these identical death triggers survives.
#[test]
fn end_turn_resumes_its_state_based_check_before_cleanup() {
    use crate::agent::action::ActionSpaceKind;
    let player = PlayerId(0);
    let deck = BTreeMap::from([
        ("Curious Farm Animals".into(), 4),
        ("Fire Lord Azula".into(), 4),
        ("Lightning Bolt".into(), 4),
        ("Time Stop".into(), 4),
        ("Mountain".into(), 24),
    ]);
    let config = PlayerConfig::new("player", deck);
    let mut game = Game::new(vec![config.clone(), config], 725, false);
    for seat in [PlayerId(0), PlayerId(1)] {
        checked_command(
            &mut game,
            Action::ChooseMode {
                player: seat,
                mode: 0,
            },
        );
    }
    assert!(matches!(
        game.state.procedure,
        crate::flow::game::GameProcedure::Playing
    ));
    let step = game.state.turn.current_step_kind();
    let first = game
        .scenario_force_battlefield(player, "Curious Farm Animals", true)
        .unwrap();
    let second = game
        .scenario_force_battlefield(player, "Curious Farm Animals", true)
        .unwrap();
    let first_object = game.permanent_object(first).unwrap();
    game.move_object(first_object, ZoneType::Graveyard);
    assert_eq!(game.state.pending_triggers.len(), 1);
    game.state.permanents[second].as_mut().unwrap().damage = 1;

    let legends = [0, 1].map(|_| {
        game.scenario_force_battlefield(player, "Fire Lord Azula", true)
            .unwrap()
    });
    // Distinguish the two copies so both legend-rule keep choices stay offered.
    game.state.permanents[legends[1]].as_mut().unwrap().tapped = true;
    let spell = |game: &mut Game, name: &str| {
        let object = game
            .state
            .latest_objects()
            .find(|(_, o)| o.owner == player && o.name == name)
            .unwrap()
            .0;
        game.announce_spell_on_stack(player, object, Default::default())
            .unwrap()
            .0
    };
    let bolt = spell(&mut game, "Lightning Bolt");
    let Some(Target::StackSpell(copy)) =
        game.copy_stack_object(Target::StackSpell(bolt), player, &[], None)
    else {
        panic!("expected a spell copy");
    };
    spell(&mut game, "Time Stop");
    let grant_frame = crate::flow::decision::EffectFrame::new(
        player,
        Effect::exile_top_to_play(1, crate::state::permission::PlayDuration::ThisTurn),
    );
    game.run_frame(grant_frame);
    let playable = game
        .exile_playable_objects(player, &game.layer_board().play_rules[player.0])
        .next()
        .unwrap();
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(
        game.action_space().unwrap().kind,
        ActionSpaceKind::LegendRule
    );
    assert_eq!(game.state.turn.current_step_kind(), step);
    assert!(game.state.stack_objects.is_empty());
    assert!(game.state.pending_triggers.is_empty());
    assert!(game
        .decision_context(player)
        .unwrap()
        .pending
        .iter()
        .any(|line| line.contains("turn is ending")));
    assert!(game.play_grants_on(playable).next().is_some());
    let copy_in_exile = game.state.zones.successor(copy).unwrap();
    assert_eq!(
        game.state.zones.zone_of(copy_in_exile),
        Some(ZoneType::Exile)
    );

    let root = game.state.deterministic_hash();
    for keep in legends {
        let mut fork = game.clone();
        let keep_object = fork.permanent_object(keep).unwrap();
        checked_command(
            &mut fork,
            Action::SelectCard {
                player,
                object: keep_object,
            },
        );
        assert_eq!(fork.state.turn.current_step_kind(), StepKind::Cleanup);
        assert!(fork.state.permanents[keep].is_some());
        assert!(fork.state.permanents[second].is_none());
        assert_eq!(fork.state.zones.zone_of(copy_in_exile), None);
        assert!(
            fork.play_grants_on(playable).next().is_none(),
            "this-turn play permission expires before cleanup priority"
        );
        assert_eq!(fork.state.stack_objects.len(), 1);
        assert_eq!(fork.action_space().unwrap().kind, ActionSpaceKind::Priority);
        fork.resolve_top_of_stack();
        assert_eq!(fork.state.players[player.0].life, 23);
        assert_eq!(game.state.deterministic_hash(), root);
    }
}

#[test]
fn snapshot_shuffle_keeps_inspections_and_random_bottom_placements_until_a_rules_shuffle() {
    use crate::flow::decision::EffectFrame;
    use rand::RngCore;
    for owner in [PlayerId(0), PlayerId(1)] {
        let (mut game, _, _) = fixture(owner);
        game.run_frame(EffectFrame::new(
            owner,
            vec![Effect::look_at_top(
                12,
                CardPredicate::default(),
                0,
                1,
                Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
                LibraryEnd::BottomRandom,
            )],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        let inspected = game.library_top_objects(owner, 12);
        let space = game.action_space().cloned();
        let mut sibling = game.clone();
        game.shuffle_unseen_libraries(101);
        sibling.shuffle_unseen_libraries(101);
        assert_eq!(game.library_top_objects(owner, 12), inspected);
        assert_eq!(game.action_space(), space.as_ref());
        checked_command(&mut game, Action::Decline { player: owner });
        checked_command(&mut sibling, Action::Decline { player: owner });
        let order = |game: &Game| {
            game.state
                .zones
                .zone_objects(ZoneType::Library, owner)
                .to_vec()
        };
        let before = order(&game);
        let mut sorted_bottom = before[..12].to_vec();
        sorted_bottom.sort();
        let mut sorted_inspected = inspected;
        sorted_inspected.sort();
        assert_eq!(sorted_bottom, sorted_inspected);
        assert!(game.state.players[owner.0].known_library.is_empty());
        let rng = game.state.rng.clone().next_u64();
        game.shuffle_unseen_libraries(77);
        sibling.shuffle_unseen_libraries(77);
        let after = order(&game);
        assert_eq!(after, order(&sibling));
        assert_eq!(&after[..12], &before[..12]);
        assert_ne!(after[12..], before[12..]);
        assert_eq!(game.state.rng.clone().next_u64(), rng);
        let drawn = game.state.card_of(*after.last().unwrap()).unwrap();
        game.draw_cards(owner, 1);
        assert!(game
            .state
            .zone_cards(ZoneType::Hand, owner)
            .any(|card| card == drawn));

        game.shuffle_library(owner);
        let fresh = order(&game);
        game.shuffle_unseen_libraries(77);
        let reshuffled = order(&game);
        assert!(fresh
            .iter()
            .zip(reshuffled)
            .any(|(old, new)| sorted_bottom.contains(old) && *old != new));
    }
}

#[test]
fn snapshot_shuffle_holds_the_searched_library_and_releases_private_facts_in_a_new_deal() {
    use crate::flow::decision::EffectFrame;
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut game, _, _) = fixture(owner);
    let order = |game: &Game, seat| {
        game.state
            .zones
            .zone_objects(ZoneType::Library, seat)
            .to_vec()
    };
    game.remember_library_objects(owner, &order(&game, owner));
    game.run_frame(EffectFrame::new(
        viewer,
        vec![Effect::search_distinct_names(
            CardPredicate::default(),
            EffectValue::Fixed(2),
            vec![Effect::move_to(ObjectSelector::Selected, ZoneType::Hand)],
        )],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    let searched = order(&game, viewer);
    let frozen = order(&game, owner);
    game.shuffle_unseen_libraries(82);
    assert_eq!(order(&game, viewer), searched);
    assert_eq!(order(&game, owner), frozen);
    game.determinize(viewer, 35).unwrap();
    let before = order(&game, owner);
    game.shuffle_unseen_libraries(82);
    assert_ne!(order(&game, owner), before);
    let fixed = order(&game, viewer);
    game.shuffle_unseen_libraries(83);
    assert_eq!(order(&game, viewer), fixed);
}

#[test]
fn snapshot_shuffle_preserves_a_visible_top_after_the_look_permission_ends() {
    let owner = PlayerId(0);
    let mut game = Game::new(
        ["a", "b"]
            .map(|name| {
                PlayerConfig::new(
                    name,
                    BTreeMap::from([
                        ("Hakoda, Selfless Commander".into(), 1),
                        ("Mountain".into(), 32),
                    ]),
                )
            })
            .to_vec(),
        42,
        false,
    );
    let hakoda = game
        .scenario_force_battlefield(owner, "Hakoda, Selfless Commander", true)
        .unwrap();
    // Injection skips the instruction boundary that reconciles top access.
    game.refresh_visible_library_tops();
    game.refresh_priority_actions(owner);
    let top = game.library_top_objects(owner, 1);
    game.move_object(game.permanent_object(hakoda).unwrap(), ZoneType::Graveyard);
    assert!(!game.looks_at_library_top(owner));
    // An unrelated bottom placement forgets bounded facts, including the top.
    let bottom = game.library_top_objects(owner, 2)[1];
    game.reorder_in_library(game.latest_appearance(bottom).unwrap(), LibraryEnd::Bottom);
    assert!(game.library_facts(owner, owner).is_empty());
    game.shuffle_unseen_libraries(7);
    assert_eq!(game.library_top_objects(owner, 1), top);
    assert_eq!(
        game.state.zones.zone_objects(ZoneType::Library, owner)[0],
        bottom
    );
}

#[test]
fn snapshot_constrained_determinize_retry_preserves_live_capture() {
    use crate::flow::decision::EffectFrame;
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let deck = BTreeMap::from([("Mountain".into(), 24), ("Lightning Bolt".into(), 1)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("a", deck.clone()),
            PlayerConfig::new("b", deck),
        ],
        42,
        true,
    );
    let has_bolt = |g: &Game| {
        g.state
            .zones
            .zone_objects(ZoneType::Hand, owner)
            .iter()
            .any(|object| g.state[*object].name == "Lightning Bolt")
    };
    if !has_bolt(&game) {
        game.scenario_force_card_in_hand(owner, "Lightning Bolt")
            .unwrap();
    }
    // The unconstrained first deal puts the only eligible card in the
    // library. A mandatory selection in the hand must therefore retry.
    let seed = (0..8)
        .find(|seed| {
            let mut ordinary = game.clone();
            ordinary.determinize(viewer, *seed).unwrap();
            !has_bolt(&ordinary)
        })
        .unwrap();
    game.run_frame(EffectFrame::new(
        owner,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            from: ObjectSelector::Zone(ZoneType::Hand),
            predicate: Box::new(CardPredicate {
                card_type: Some(CardType::Instant),
                ..Default::default()
            }),
            min: 1,
            max: 1.into(),
            effects: Vec::new(),
            if_declined: Vec::new(),
            slot_per_color: false,
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    game.decision_memory_enabled = true;
    game.decision_memory_include_own = true;
    game.determinize(viewer, seed).unwrap();
    assert!(has_bolt(&game));
    game.step(0).unwrap();
    game.step(0).unwrap();
    assert!(game.decision_memory.iter().all(|log| !log.is_empty()));
}

#[test]
fn snapshot_shuffle_preserves_a_declined_library_cast() {
    use crate::flow::decision::EffectFrame;
    let owner = PlayerId(1);
    let (mut game, _, _) = fixture(owner);
    let object = game
        .library_from_top(owner)
        .find(|id| game.state[*id].types.is_creature())
        .unwrap();
    game.state
        .zones
        .reposition(ZoneType::Library, owner, object, usize::MAX);
    game.run_frame(EffectFrame::new(
        owner,
        vec![Effect::MayCast(Box::new(
            CastWindow::new(CastFrom::LibraryTop).free(),
        ))],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    checked_command(&mut game, Action::Decline { player: owner });
    game.shuffle_unseen_libraries(12);
    assert_eq!(game.library_top_objects(owner, 1), [object]);
}

#[test]
fn daybound_on_a_detached_face_and_its_temporary_copy_establishes_day() {
    use crate::state::ability::DayNight;

    let player = PlayerId(0);
    let (mut game, ogre, _) = fixture(player);
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].keywords.insert(Keyword::Daybound);
    let mut printed = game.clone();
    assert!(printed.sync_day_night());
    assert_eq!(printed.state.turn.day_night, Some(DayNight::Day));

    let copied = game.copiable_values(object);
    game.move_object(object, ZoneType::Graveyard);
    let land = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    assert!(!game.sync_day_night());
    assert_eq!(game.state.turn.day_night, None);
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(land).unwrap()],
        Modification::Copy(copied.into()),
        EffectDuration::EndOfTurn,
    );
    game.sync_day_night();
    assert_eq!(game.state.turn.day_night, Some(DayNight::Day));
}

#[test]
fn basic_supertype_follows_a_temporary_copy_and_its_departure() {
    let player = PlayerId(0);
    let (mut game, ogre, _) = fixture(player);
    let object = game.permanent_object(ogre).unwrap();
    let mountain = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let copied = game.copiable_values(game.permanent_object(mountain).unwrap());
    let nonbasic = CardPredicate::nonbasic();
    assert!(game.recorded_object_matches_predicate(object, &nonbasic, Asker::Rules));

    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(ogre).unwrap()],
        Modification::Copy(copied.into()),
        EffectDuration::EndOfTurn,
    );
    let basic = CardPredicate::basic_land();
    assert!(game.recorded_object_matches_predicate(object, &basic, Asker::Rules));
    assert!(!game.recorded_object_matches_predicate(object, &nonbasic, Asker::Rules));

    let graveyard = game.move_object(object, ZoneType::Graveyard);
    assert!(game.recorded_object_matches_predicate(object, &basic, Asker::Rules));
    assert!(!game.recorded_object_matches_predicate(object, &nonbasic, Asker::Rules));
    assert!(game.recorded_object_matches_predicate(graveyard, &nonbasic, Asker::Rules));
}

/// CR 608.2h, 707.8a: a token copy of a departed creature uses the copiable
/// values it last had. A front-face-up transforming card leaves no snapshot,
/// yet its copy is a transforming token; a single-faced copy of that face
/// (CR 712.7) leaves one that cannot transform.
#[test]
fn departed_copy_source_keeps_catalog_faces_only_on_a_transforming_card() {
    use crate::flow::decision::{EffectFrame, FrameCompletion};
    let player = PlayerId(0);
    let deck = BTreeMap::from([
        ("Cecil, Dark Knight".into(), 4),
        ("Gray Ogre".into(), 4),
        ("Mountain".into(), 32),
    ]);
    let token_after = |copy_cecil: bool| {
        let mut game = Game::new(
            vec![
                PlayerConfig::new("p0", deck.clone()),
                PlayerConfig::new("p1", deck.clone()),
            ],
            608_2027,
            false,
        );
        game.keep_opening_hands();
        let cecil = game
            .scenario_force_battlefield(player, "Cecil, Dark Knight", true)
            .unwrap();
        let mut source = cecil;
        if copy_cecil {
            source = game
                .scenario_force_battlefield(player, "Gray Ogre", true)
                .unwrap();
            let template = game.state[game.permanent_object(cecil).unwrap()].clone();
            let object = game.permanent_object(source).unwrap();
            game.state[object].become_copy_of(&template, &[]);
        }
        let object = game.permanent_object(source).unwrap();
        let mut frame = EffectFrame::new(
            player,
            vec![Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::This,
                exceptions: Vec::new(),
                tapped: false,
                tapped_and_attacking: false,
            }],
        );
        frame.bind_source(Some(object), Some(object));
        frame.completion = FrameCompletion::Continue;
        game.move_object(object, ZoneType::Graveyard);
        game.run_frame(frame);
        let (token, _) = game
            .state
            .latest_objects()
            .find(|(_, object)| object.kind() == ObjectKind::Token)
            .expect("token copy");
        let token = game.state.permanent_of(game.state.now(token)).unwrap();
        assert_eq!(game.characteristics(token).name, "Cecil, Dark Knight");
        game.transform_permanent(token, crate::flow::zones::TransformCause::Instruction);
        game.characteristics(token).name.clone()
    };
    assert_eq!(token_after(false), "Cecil, Redeemed Paladin");
    assert_eq!(token_after(true), "Cecil, Dark Knight");
}

/// A root whose `player` has moved every card to the graveyard, so tests can
/// place exactly the hidden cards they need.
fn emptied_root(player: PlayerId) -> (Game, Vec<ObjectId>) {
    let (mut root, _, _) = fixture(player);
    let objects: Vec<_> = root
        .state
        .latest_objects()
        .filter(|(_, object)| object.owner == player)
        .map(|(id, _)| id)
        .collect();
    for object in &objects {
        root.move_object(*object, ZoneType::Graveyard);
    }
    let objects = objects
        .iter()
        .map(|object| root.state.now(*object))
        .collect();
    (root, objects)
}

fn named(root: &Game, objects: &[ObjectId], name: &str, count: usize) -> Vec<ObjectId> {
    objects
        .iter()
        .copied()
        .filter(|object| root.state[*object].name == name)
        .take(count)
        .collect()
}

/// The printing behind `owner`'s one face-down manifest.
fn manifest_printing(game: &Game, owner: PlayerId) -> String {
    let mut printings = game
        .state
        .permanents
        .iter()
        .flatten()
        .filter_map(|permanent| {
            let object = &game.state[permanent.object];
            (object.is_face_down() && object.owner == owner)
                .then(|| object.retained_base().1.name.clone())
        });
    let printing = printings.next().expect("one manifest");
    assert!(printings.next().is_none());
    printing
}

/// A pending library selection holds one creature and still needs another,
/// so both of the opponent's creatures must stay in their library. The space
/// counts only manifest fills that leave them there, and every sampler
/// realizes such a world on its first draw.
#[test]
fn hidden_selection_manifest_fill_leaves_the_committed_library_cards() {
    use crate::{
        flow::decision::{Decision, EffectFrame},
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
    };
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, objects) = emptied_root(player);
    let ogres = named(&root, &objects, "Gray Ogre", 2);
    let mountains = named(&root, &objects, "Mountain", 2);
    for object in ogres.iter().chain(&mountains) {
        root.move_object(*object, ZoneType::Library);
    }
    root.state.players[player.0].known_library.forget_order();
    let library = root.state.now(mountains[0]);
    root.manifest(library, player);
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            from: ObjectSelector::Zone(ZoneType::Library),
            predicate: Box::new(CardPredicate {
                card_type: Some(CardType::Creature),
                ..Default::default()
            }),
            min: 2,
            max: EffectValue::Fixed(2),
            effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
            if_declined: vec![],
            slot_per_color: false,
        }],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let ogre = root.state.now(ogres[0]);
    checked_command(
        &mut root,
        Action::SelectCard {
            player,
            object: ogre,
        },
    );

    let space = PossibleWorldSpace::for_viewer(&root, viewer);
    assert_eq!(space.worlds().len(), 1);
    // Either Mountain may back the manifest; neither Ogre can.
    assert_eq!(space.total_weight(), 2);
    for seed in 0..8 {
        let exact = space
            .materialize_index(&root, 0, seed, MaterializeMode::RefreshOpponentCommitment)
            .expect("a positive-weight world materializes on the first draw");
        let mut sampled = root.clone();
        sampled.determinize(viewer, seed).unwrap();
        for branch in [exact, sampled] {
            assert_eq!(manifest_printing(&branch, player), "Mountain");
            let Decision::SelectObjects { selected, .. } =
                &branch.state.suspended_decision.as_ref().unwrap().decision
            else {
                panic!("selection remains pending");
            };
            assert_eq!(selected.len(), 1);
            assert_eq!(branch.state[selected[0]].name, "Gray Ogre");
            assert!(branch
                .state
                .zones
                .contains(selected[0], ZoneType::Library, player));
        }
    }
}

/// `player` holds `library` (in hidden order) after manifesting its sole
/// Forest, then selects two cards of `card_type` from it and has picked one
/// `picked` so far.
fn sole_forest_manifest_selecting(card_type: CardType, library: &[&str], picked: &str) -> Game {
    use crate::flow::decision::EffectFrame;
    let player = PlayerId(0);
    let deck = BTreeMap::from([
        ("Gray Ogre".into(), 12),
        ("Forest".into(), 4),
        ("Mountain".into(), 24),
    ]);
    let mut root = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        608_2028,
        false,
    );
    root.keep_opening_hands();
    let objects: Vec<_> = root
        .state
        .latest_objects()
        .filter(|(_, object)| object.owner == player)
        .map(|(id, _)| id)
        .collect();
    let objects: Vec<_> = objects
        .into_iter()
        .map(|object| root.move_object(object, ZoneType::Graveyard))
        .collect();
    let mut taken = Vec::new();
    for name in library.iter().copied().chain(["Forest"]) {
        let object = objects
            .iter()
            .copied()
            .find(|object| root.state[*object].name == name && !taken.contains(object))
            .unwrap();
        taken.push(object);
    }
    let moved: Vec<_> = taken
        .iter()
        .map(|object| root.move_object(*object, ZoneType::Library))
        .collect();
    root.manifest(*moved.last().unwrap(), player);
    root.state.players[player.0].known_library.forget_order();
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            from: ObjectSelector::Zone(ZoneType::Library),
            predicate: Box::new(CardPredicate {
                card_type: Some(card_type),
                ..Default::default()
            }),
            min: 2,
            max: EffectValue::Fixed(2),
            effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
            if_declined: vec![],
            slot_per_color: false,
        }],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let object = moved[library.iter().position(|name| *name == picked).unwrap()];
    checked_command(&mut root, Action::SelectCard { player, object });
    root
}

/// Every printing that backs the manifest in some sampled branch. Each draw
/// must realize its world on the first attempt.
fn sampled_manifest_printings(root: &Game) -> std::collections::BTreeSet<String> {
    use crate::possible_worlds::{MaterializeMode, PossibleWorldSpace};
    let viewer = PlayerId(1);
    let space = PossibleWorldSpace::for_viewer(root, viewer);
    let mut printings = std::collections::BTreeSet::new();
    for seed in 0..24 {
        let exact = space
            .materialize_index(root, 0, seed, MaterializeMode::RefreshOpponentCommitment)
            .expect("a positive-weight world materializes on the first draw");
        let mut sampled = root.clone();
        sampled.determinize(viewer, seed).unwrap();
        for branch in [exact, sampled] {
            printings.insert(manifest_printing(&branch, PlayerId(0)));
        }
    }
    printings
}

/// A hidden slot is judged by its card's printing, not by the face-down 2/2
/// the sole Forest currently is: an Ogre cannot back the manifest while the
/// selection still needs a second library creature.
#[test]
fn a_manifested_forest_slot_is_not_a_library_creature() {
    use crate::possible_worlds::PossibleWorldSpace;
    let root = sole_forest_manifest_selecting(
        CardType::Creature,
        &["Gray Ogre", "Gray Ogre", "Mountain"],
        "Gray Ogre",
    );
    // The Forest or the Mountain backs the manifest; an Ogre fill would
    // leave only the Forest and Mountain beside the picked Ogre.
    let space = PossibleWorldSpace::for_viewer(&root, PlayerId(1));
    assert_eq!(space.total_weight(), 2);
    assert_eq!(
        sampled_manifest_printings(&root),
        ["Forest", "Mountain"].map(String::from).into()
    );
}

/// The same slot is a land: a Mountain may back the manifest because the
/// Forest's slot still offers the second library land.
#[test]
fn a_manifested_forest_slot_is_a_library_land() {
    use crate::possible_worlds::PossibleWorldSpace;
    let root = sole_forest_manifest_selecting(
        CardType::Land,
        &["Mountain", "Mountain", "Gray Ogre"],
        "Mountain",
    );
    // Forest 1, Ogre 1, and either Mountain copy 2: every fill is feasible.
    let space = PossibleWorldSpace::for_viewer(&root, PlayerId(1));
    assert_eq!(space.total_weight(), 4);
    assert_eq!(
        sampled_manifest_printings(&root),
        ["Forest", "Gray Ogre", "Mountain"].map(String::from).into()
    );
}

/// With one foretold slot over two foretell cards and one manifest, the
/// manifest is a uniform draw from the cards foretell left: the Ogre backs it
/// half the time, never the two thirds a shared shuffled prefix gives it.
#[test]
fn foretold_and_manifest_slots_fill_without_prefix_bias() {
    use crate::state::{card::StaticAbility, mana::ManaCost};
    let player = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut root, objects) = emptied_root(player);
    let bolts = named(&root, &objects, "Lightning Bolt", 2);
    for (bolt, zone) in bolts.iter().zip([ZoneType::Exile, ZoneType::Hand]) {
        root.state[*bolt]
            .statics
            .push(StaticAbility::Foretell(ManaCost::parse("{1}")));
        root.move_object(*bolt, zone);
    }
    let foretold = root.state.now(bolts[0]);
    let foretold = root.state.live(foretold).unwrap();
    record_foretold(&mut root, foretold, player, None);
    let ogre = named(&root, &objects, "Gray Ogre", 1)[0];
    let ogre = root.move_object(ogre, ZoneType::Library);
    root.manifest(ogre, player);
    root.state.players[player.0].known_library.forget_order();
    root.state.players[player.0].known_hand.clear();

    let samples = 400;
    let ogre_manifests = (0..samples)
        .filter(|seed| {
            let mut sampled = root.clone();
            sampled.determinize(viewer, *seed).unwrap();
            assert_eq!(
                sampled
                    .hidden_commitments(viewer)
                    .hidden_slots(&sampled, player)
                    .exile_counts()
                    .0,
                1
            );
            manifest_printing(&sampled, player) == "Gray Ogre"
        })
        .count();
    let share = ogre_manifests as f64 / samples as f64;
    assert!((share - 0.5).abs() < 0.08, "Ogre manifest share {share}");
}

/// Exhaust the labeled deals in slot order, with the foretold slots first.
/// Labels below `bearers` can fill them. The library top is the last slot.
fn foretold_deals(bearers: usize, cards: usize, slots: usize) -> Vec<Vec<usize>> {
    fn enumerate(deals: &mut Vec<Vec<usize>>, deal: &mut [usize], left: usize) {
        if left == 0 {
            deals.push(deal.to_vec());
            return;
        }
        for i in 0..left {
            deal.swap(i, left - 1);
            enumerate(deals, deal, left - 1);
            deal.swap(i, left - 1);
        }
    }
    let mut deals = Vec::new();
    enumerate(&mut deals, &mut (0..cards).collect::<Vec<_>>(), cards);
    deals.retain(|deal| deal[..slots].iter().all(|&card| card < bearers));
    deals
}

/// Test printings with foretell are Bolts; unrestricted non-bearers are Ogres.
/// Constructed-position foretell of an exiled appearance, as
/// `complete_foretell` leaves it: face down, seen by its owner, castable by
/// `player` for its foretell cost.
fn record_foretold(game: &mut Game, exiled: ObjectId, player: PlayerId, after_turn: Option<u32>) {
    use crate::flow::cast_permission::{FaceDownExile, PlayGrant};
    let owner = game.state[exiled].owner;
    game.state.cast_permissions.face_down.push(FaceDownExile {
        viewer: Some(FaceDownViewer::Player(owner)),
        ..FaceDownExile::new(exiled)
    });
    game.state.cast_permissions.grants.push(PlayGrant {
        granted_turn: after_turn,
        keyword: Some(PlayKeyword::Foretold),
        ..PlayGrant::new(
            exiled,
            player,
            PlayDuration::WhileInZone,
            PlayTerms {
                cost: PlayCost::Foretell,
                face: PlayFace::FrontOnly,
                ..PlayTerms::default()
            },
        )
    });
}

fn foretold_deal_root(slots: usize, bearers: usize, others: usize, hand: bool) -> Game {
    use crate::state::{card::StaticAbility, mana::ManaCost};
    let owner = PlayerId(0);
    let (mut root, objects) = emptied_root(owner);
    let bolts = named(&root, &objects, "Lightning Bolt", bearers);
    let ogres = named(&root, &objects, "Gray Ogre", others);
    for (i, bolt) in bolts.into_iter().enumerate() {
        root.state[bolt]
            .statics
            .push(StaticAbility::Foretell(ManaCost::parse("{1}")));
        if i < slots {
            let exiled = root.move_object(bolt, ZoneType::Exile);
            record_foretold(&mut root, exiled, owner, Some(i as u32));
        } else {
            root.move_object(bolt, ZoneType::Library);
        }
    }
    for (i, ogre) in ogres.into_iter().enumerate() {
        root.move_object(
            ogre,
            if hand && i == 0 {
                ZoneType::Hand
            } else {
                ZoneType::Library
            },
        );
    }
    root.state.players[owner.0].known_library.forget_order();
    root.state.players[owner.0].known_hand.clear();
    root
}

const HIDDEN_DEAL_DRAWS: u64 = 400;

fn assert_deal_share(observed: usize, deals: &[Vec<usize>], includes: impl Fn(&[usize]) -> bool) {
    let expected = deals.iter().filter(|deal| includes(deal)).count() as f64 / deals.len() as f64;
    let actual = observed as f64 / HIDDEN_DEAL_DRAWS as f64;
    assert!(
        (actual - expected).abs() < 0.08,
        "share {actual}, expected {expected}"
    );
}

fn check_sampled_foretold_deals(slots: usize, bearers: usize, others: usize) {
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let root = foretold_deal_root(slots, bearers, others, true);
    let deals = foretold_deals(bearers, bearers + others, slots);
    let mut ogre_in_hand = 0;
    let mut bolt_on_top = 0;
    for seed in 0..HIDDEN_DEAL_DRAWS {
        let mut branch = root.clone();
        branch.determinize(viewer, seed).unwrap();
        let hand = branch.state.zones.zone_objects(ZoneType::Hand, owner);
        ogre_in_hand += usize::from(branch.state[hand[0]].name == "Gray Ogre");
        let top = branch.library_from_top(owner).next().unwrap();
        bolt_on_top += usize::from(branch.state[top].name == "Lightning Bolt");
    }
    assert_deal_share(ogre_in_hand, &deals, |deal| deal[slots] >= bearers);
    assert_deal_share(bolt_on_top, &deals, |deal| *deal.last().unwrap() < bearers);
}

#[test]
fn sampled_foretold_deal_matches_labeled_hand_and_library_frequencies() {
    check_sampled_foretold_deals(1, 2, 1);
}

#[test]
fn sampled_two_foretold_slots_match_labeled_hand_and_library_frequencies() {
    check_sampled_foretold_deals(2, 3, 2);
}

fn materialized_bolt_on_top(
    root: &Game,
    space: &crate::possible_worlds::PossibleWorldSpace,
    index: usize,
) -> usize {
    (0..HIDDEN_DEAL_DRAWS)
        .filter(|&seed| {
            let branch = space
                .materialize_index(
                    root,
                    index,
                    seed,
                    crate::possible_worlds::MaterializeMode::RefreshOpponentCommitment,
                )
                .unwrap();
            let top = branch.library_from_top(space.opponent()).next().unwrap();
            branch.state[top].name == "Lightning Bolt"
        })
        .count()
}

#[test]
fn materialized_foretold_deals_match_labeled_library_frequencies() {
    use crate::possible_worlds::PossibleWorldSpace;
    let viewer = PlayerId(1);
    let root = foretold_deal_root(2, 3, 2, true);
    let space = PossibleWorldSpace::for_viewer(&root, viewer);
    let index = space
        .worlds()
        .iter()
        .position(|world| world.hand.contains_key("Gray Ogre"))
        .unwrap();
    let mut deals = foretold_deals(3, 5, 2);
    deals.retain(|deal| deal[2] >= 3);
    // The world weight leaves out the two orders of the remaining library.
    assert_eq!(space.worlds()[index].weight, deals.len() as u128 / 2);
    let bolt_on_top = materialized_bolt_on_top(&root, &space, index);
    assert_deal_share(bolt_on_top, &deals, |deal| deal[4] < 3);
}

#[test]
fn constrained_foretold_deals_match_labeled_library_frequencies() {
    use crate::{flow::decision::EffectFrame, possible_worlds::PossibleWorldSpace};
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let mut root = foretold_deal_root(1, 2, 1, false);
    root.run_frame(EffectFrame::new(
        owner,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            from: ObjectSelector::Zone(ZoneType::Library),
            predicate: Box::new(CardPredicate::default()),
            min: 1,
            max: EffectValue::Fixed(2),
            effects: vec![Effect::return_to_hand(ObjectSelector::Selected)],
            if_declined: vec![],
            slot_per_color: false,
        }],
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let ogre = root
        .library_from_top(owner)
        .find(|&object| root.state[object].name == "Gray Ogre")
        .unwrap();
    checked_command(
        &mut root,
        Action::SelectCard {
            player: owner,
            object: ogre,
        },
    );
    assert!(root.hidden_commitments(viewer).constrains());

    let space = PossibleWorldSpace::for_viewer(&root, viewer);
    assert_eq!(space.worlds().len(), 1);
    let deals = foretold_deals(2, 3, 1);
    let bolt_on_top = materialized_bolt_on_top(&root, &space, 0);
    assert_deal_share(bolt_on_top, &deals, |deal| deal[2] < 2);
}

#[test]
fn sampled_foretold_cards_permute_between_distinct_grants() {
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let root = foretold_deal_root(2, 2, 0, false);
    let slots = root.hidden_face_down_exile(owner, viewer);
    let mut swapped = root.clone();
    swapped
        .state
        .zones
        .exchange_face_down_exile(owner, &[(slots[0], slots[1]), (slots[1], slots[0])]);
    for grant in &mut swapped.state.cast_permissions.grants {
        grant.object = slots[1 - grant.after_turn().unwrap() as usize];
    }
    let assignment = |game: &Game| {
        game.state
            .cast_permissions
            .grants
            .iter()
            .map(|grant| (grant.after_turn(), grant.object))
            .collect::<Vec<_>>()
    };
    let mut first_stayed = 0;
    for seed in 0..HIDDEN_DEAL_DRAWS {
        let mut branch = root.clone();
        let mut other = swapped.clone();
        branch.determinize(viewer, seed).unwrap();
        other.determinize(viewer, seed).unwrap();
        let actual = assignment(&branch);
        assert_eq!(actual[0].0, Some(0));
        assert_eq!(branch.hidden_face_down_exile(owner, viewer)[0], actual[0].1);
        first_stayed += usize::from(actual[0].1 == slots[0]);
        assert_eq!(actual, assignment(&other), "seed {seed}");
    }
    assert_deal_share(first_stayed, &foretold_deals(2, 2, 2), |deal| deal[0] == 0);
}

#[test]
fn sampled_known_library_redeals_a_manifest_the_owner_cannot_see() {
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let owner = PlayerId(0);
    let (mut root, objects) = emptied_root(owner);
    let ogre = named(&root, &objects, "Gray Ogre", 1)[0];
    let mountain = named(&root, &objects, "Mountain", 1)[0];
    let ogre = root.move_object(ogre, ZoneType::Library);
    root.move_object(mountain, ZoneType::Library);
    let manifest = root.manifest(ogre, PlayerId(1));
    root.state.players[owner.0].known_library.forget_order();
    assert_eq!(
        root.hidden_manifests(owner, owner).collect::<Vec<_>>(),
        [manifest]
    );
    let commitments = root.hidden_commitments(owner);
    let ogre_backing = (0..HIDDEN_DEAL_DRAWS)
        .filter(|&seed| {
            let mut branch = root.clone();
            branch.sample_hidden_zones(owner, &commitments, &mut ChaCha8Rng::seed_from_u64(seed));
            let top = branch.library_from_top(owner).next().unwrap();
            let backing = &branch.state[manifest].retained_base().1.name;
            assert_ne!(&branch.state[top].name, backing);
            backing == "Gray Ogre"
        })
        .count();
    assert_deal_share(ogre_backing, &foretold_deals(0, 2, 0), |deal| deal[0] == 0);
}

#[test]
fn sampled_known_library_keeps_a_pinned_card_out_of_a_hidden_manifest() {
    use crate::flow::{
        decision::{Decision, EffectFrame},
        proposed_event::{EventBinding, ZoneEntry},
    };
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    let owner = PlayerId(0);
    let (mut root, objects) = emptied_root(owner);
    counter_replacement_drivers(&mut root, owner);
    let ogre = named(&root, &objects, "Gray Ogre", 1)[0];
    let bolt = named(&root, &objects, "Lightning Bolt", 1)[0];
    let bolt = root.move_object(bolt, ZoneType::Library);
    let manifest = root.manifest(bolt, PlayerId(1));
    let ogre = root.move_object(ogre, ZoneType::Library);
    let printing = root.state[ogre].definition_id;
    root.state.players[owner.0].known_library.forget_order();
    let mut entry = ZoneEntry::default();
    entry.counters.change(CounterKind::PlusOnePlusOne, 1);
    let mut frame = EffectFrame::new(owner, vec![]);
    frame.batch = Some(root.event_batch(
        EventBinding::None,
        [root.zone_move_proposal(ogre, ZoneType::Battlefield, entry)],
    ));
    root.run_frame(frame);
    assert!(matches!(
        root.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    assert!(root.library_facts(owner, owner).is_empty());
    assert_eq!(
        root.hidden_manifests(owner, owner).collect::<Vec<_>>(),
        [manifest]
    );
    let commitments = root.hidden_commitments(owner);
    assert_eq!(commitments.pinned_library_objects(&root, owner), [ogre]);

    for seed in 0..16 {
        let mut branch = root.clone();
        branch.sample_hidden_zones(owner, &commitments, &mut ChaCha8Rng::seed_from_u64(seed));
        assert_eq!(
            branch.library_from_top(owner).collect::<Vec<_>>(),
            [ogre],
            "seed {seed}"
        );
        assert_eq!(branch.state[ogre].definition_id, printing, "seed {seed}");
        assert_eq!(
            branch.state[manifest].retained_base().1.name,
            "Lightning Bolt"
        );
    }
}

#[test]
fn sampled_foretold_and_unrestricted_slots_share_the_same_deal() {
    use crate::flow::cast_permission::PlayGrant;

    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let mut root = foretold_deal_root(1, 2, 3, true);
    let [bearer, other] = ["Lightning Bolt", "Gray Ogre"].map(|name| {
        root.library_from_top(owner)
            .find(|&object| root.state[object].name == name)
            .unwrap()
    });
    root.manifest(bearer, owner);
    let exiled = root
        .move_object_with_entry(
            root.latest_appearance(other).unwrap(),
            ZoneType::Exile,
            crate::flow::proposed_event::ZoneEntry {
                face_down: true,
                ..Default::default()
            },
        )
        .unwrap()
        .arrival
        .into_id();
    root.let_look_at_face_down(exiled, FaceDownViewer::Player(owner), None);
    root.state.cast_permissions.grants.push(PlayGrant::new(
        exiled,
        owner,
        PlayDuration::WhileInZone,
        PlayTerms::default(),
    ));
    let mut bolt_fills = [0; 4];
    for seed in 0..HIDDEN_DEAL_DRAWS {
        let mut branch = root.clone();
        branch.determinize(viewer, seed).unwrap();
        let exile = branch.hidden_face_down_exile(owner, viewer);
        let hand = branch.state.zones.zone_objects(ZoneType::Hand, owner);
        let top = branch.library_from_top(owner).next().unwrap();
        assert_eq!(branch.state[exile[0]].name, "Lightning Bolt");
        assert!(branch.is_foretold(exile[0]));
        assert!(!branch.is_foretold(exile[1]));
        for (count, is_bolt) in bolt_fills.iter_mut().zip([
            branch.state[exile[1]].name == "Lightning Bolt",
            manifest_printing(&branch, owner) == "Lightning Bolt",
            branch.state[hand[0]].name == "Lightning Bolt",
            branch.state[top].name == "Lightning Bolt",
        ]) {
            *count += usize::from(is_bolt);
        }
    }
    let deals = foretold_deals(2, 5, 1);
    for (slot, count) in (1..).zip(bolt_fills) {
        assert_deal_share(count, &deals, |deal| deal[slot] < 2);
    }
}

/// A departed face-down manifest's token copy pauses on two token-creation
/// replacements. The suspended creation frame holds the manifest's anonymous last
/// known information and the nameless copy; every pause captures and encodes
/// for both players, and the token enters as the public 2/2 (CR 708.2, 707.2).
#[test]
fn a_departed_manifests_token_copy_captures_through_replacement_pauses() {
    use crate::flow::decision::{EffectFrame, FrameCompletion};
    use crate::state::card::ReplacementEffect;
    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    for multiplier in [2, 3] {
        let id = game
            .scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        let object = game.state.permanents[id].as_ref().unwrap().object;
        game.state[object].replacement_effects =
            vec![ReplacementEffect::MultiplyTokens { multiplier }];
    }
    let card = *game
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .iter()
        .find(|object| game.state[**object].name == "Gray Ogre")
        .unwrap();
    let manifest = game.manifest(card, player);
    let mut frame = EffectFrame::new(
        player,
        vec![
            Effect::CreateTokenCopy {
                count: 1.into(),
                of: ObjectSelector::This,
                exceptions: Vec::new(),
                tapped: false,
                tapped_and_attacking: false,
            },
            Effect::gain_life(3),
        ],
    );
    frame.bind_source(Some(manifest), Some(manifest));
    frame.completion = FrameCompletion::Continue;
    game.move_object(manifest, ZoneType::Graveyard);
    assert_eq!(
        game.object_lki(manifest).unwrap().definition_id,
        crate::state::card::CardDefId::ANONYMOUS
    );
    game.run_frame(frame);
    let check = |game: &Game| {
        use crate::agent::observation::Observation;
        use crate::agent::{
            observation_encoder::ObservationEncoderConfig, observation_rows::InputRows,
        };
        let space = game.action_space().unwrap();
        assert!(
            space.focus.is_empty(),
            "off-stack focus cannot name the departed manifest"
        );
        game.capture_decision(player, 8).expect("captures");
        for viewer in [player, PlayerId(1)] {
            InputRows::read(
                &Observation::for_player(game, viewer),
                &ObservationEncoderConfig::default(),
            )
            .expect("encodes");
        }
    };
    let mut pauses = 0;
    while game.state.suspended_decision.is_some() {
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        check(&game);
        checked_command(&mut game, Action::ChooseMode { player, mode: 0 });
        pauses += 1;
    }
    assert_eq!(pauses, 1, "the creation order pauses");
    assert_eq!(game.state.players[0].life, 23);
    let tokens: Vec<_> = game
        .state
        .latest_objects()
        .filter(|(_, object)| object.kind() == ObjectKind::Token)
        .map(|(id, _)| game.state.permanent_of(game.state.now(id)).unwrap())
        .collect();
    assert_eq!(tokens.len(), 6);
    for token in tokens {
        let characteristics = game.characteristics(token);
        assert!(characteristics.name.is_empty());
        assert_eq!((characteristics.power, characteristics.toughness), (2, 2));
    }
}

fn pending_manifest_entry(owner: PlayerId, controller: PlayerId, name: &str) -> (Game, ObjectId) {
    use crate::{
        agent::observation::Observation,
        flow::{
            decision::{Decision, EffectFrame},
            proposed_event::{EntryFace, EventBinding, ZoneEntry},
        },
        state::permanent::Counters,
    };
    let (mut game, _, _) = fixture(owner);
    counter_replacement_drivers(&mut game, controller);
    let entering = game
        .library_from_top(owner)
        .find(|&object| game.state[object].name == name)
        .unwrap();
    let mut counters = Counters::default();
    counters.change(CounterKind::PlusOnePlusOne, 1);
    let entry = ZoneEntry {
        face: EntryFace::FaceDown,
        controller: Some(controller),
        counters,
        ..Default::default()
    };
    let mut frame = EffectFrame::new(owner, vec![Effect::gain_life(3)]);
    frame.batch = Some(game.event_batch(
        EventBinding::None,
        [game.zone_move_proposal(entering, ZoneType::Battlefield, entry)],
    ));
    let unseen = Observation::for_player(&game, owner).agent.unseen_counts;
    game.run_frame(frame);
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_eq!(
        Observation::for_player(&game, owner).agent.unseen_counts,
        unseen
    );
    (game, entering)
}

/// Before entry, neither the opponent's observation nor their closed-deck
/// hypothesis can identify the backing, even when they order replacements.
#[test]
fn hypothesize_decklist_keeps_a_pending_manifest_entry_hidden() {
    use crate::{
        agent::observation::Observation,
        state::{deck::Deck, player::DecklistDisclosure},
    };
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    for controller in [owner, viewer] {
        let sample = |name| {
            let (mut game, entering) = pending_manifest_entry(owner, controller, name);
            let opponent = Observation::for_player(&game, viewer);
            assert!(opponent
                .opponent_cards
                .iter()
                .all(|card| card.id != game.state[entering].id.0 as i32));
            assert!(game.pending_public_objects().is_empty());
            assert_eq!(game.pending_movers(), vec![entering]);
            assert!(!game.pinned_objects(owner).contains(&entering));
            assert!(!game.pinned_objects(viewer).contains(&entering));

            let mut sampled = game.clone();
            sampled.determinize(viewer, 0).unwrap();
            game.state.disclosure = DecklistDisclosure::Closed;
            let known = game.known_decklist(viewer).unwrap();
            let mut main = known.known_main.clone();
            main.insert(
                "Island".into(),
                known.main_size - main.values().sum::<usize>(),
            );
            let deck = Deck::new(main, BTreeMap::new());
            let branch = game.hypothesize_decklist(&known, &deck, 0).unwrap();
            let branch_digest = branch.state.deterministic_hash();
            assert_eq!(branch.state[branch.pending_movers()[0]].name, "Island");
            for mut dealt in [sampled, branch] {
                let [pending] = dealt.pending_movers()[..] else {
                    panic!("one retained move");
                };
                assert!(dealt
                    .state
                    .zones
                    .contains(pending, ZoneType::Library, owner));
                checked_command(
                    &mut dealt,
                    Action::ChooseMode {
                        player: controller,
                        mode: 0,
                    },
                );
                let arrived = dealt.state.now(pending);
                assert_eq!(
                    dealt.state.zones.zone_of(arrived),
                    Some(ZoneType::Battlefield)
                );
                assert!(dealt.state[arrived].is_face_down());
            }
            (opponent.to_json(), known, branch_digest)
        };
        assert_eq!(sample("Gray Ogre"), sample("Lightning Bolt"));
    }
}

#[test]
fn hypothesize_decklist_keeps_top_departures_at_their_library_ranks() {
    use crate::{
        flow::{
            decision::{Decision, EffectFrame},
            proposed_event::{EntryFace, EventBinding, ZoneEntry},
        },
        possible_worlds::{MaterializeMode, PossibleWorldSpace},
        state::{deck::Deck, permanent::Counters, player::DecklistDisclosure},
    };
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut game, _, _) = fixture(owner);
    counter_replacement_drivers(&mut game, owner);
    let mut revealed = Vec::new();
    for name in ["Lightning Bolt", "Mountain", "Gray Ogre"] {
        let card = game
            .library_from_top(owner)
            .find(|&object| game.state[object].name == name)
            .unwrap();
        revealed.push(game.move_object(card, ZoneType::Graveyard));
    }
    for public in revealed {
        game.move_object(public, ZoneType::Library);
    }
    let facts = game.library_facts(owner, viewer);
    assert_eq!(facts.len(), 3);
    let top = game.library_top_objects(owner, 2);
    let moves = top.iter().enumerate().map(|(rank, &object)| {
        let mut counters = Counters::default();
        if rank == 0 {
            counters.change(CounterKind::PlusOnePlusOne, 1);
        }
        game.zone_move_proposal(
            object,
            ZoneType::Battlefield,
            ZoneEntry {
                face: EntryFace::FaceDown,
                library_departure: crate::flow::proposed_event::LibraryDeparture::Top,
                counters,
                ..Default::default()
            },
        )
    });
    let mut frame = EffectFrame::new(owner, vec![]);
    frame.batch = Some(game.event_batch(EventBinding::None, moves));
    game.run_frame(frame);
    assert!(matches!(
        game.state.suspended_decision.as_ref().unwrap().decision,
        Decision::OrderReplacement { .. }
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert!(game
        .pinned_objects(viewer)
        .iter()
        .all(|object| !top.contains(object)));

    let mut sampled = game.clone();
    sampled.determinize(viewer, 7).unwrap();
    let exact = PossibleWorldSpace::for_viewer(&game, viewer)
        .materialize_index(&game, 0, 7, MaterializeMode::RefreshOpponentCommitment)
        .unwrap();
    game.state.disclosure = DecklistDisclosure::Closed;
    let known = game.known_decklist(viewer).unwrap();
    let mut main = known.known_main.clone();
    main.insert(
        "Island".into(),
        known.main_size - main.values().sum::<usize>(),
    );
    let hypothesis = game
        .hypothesize_decklist(&known, &Deck::new(main, BTreeMap::new()), 7)
        .unwrap();
    for mut branch in [sampled, exact, hypothesis] {
        let dealt_top = branch.library_top_objects(owner, 2);
        checked_command(
            &mut branch,
            Action::ChooseMode {
                player: owner,
                mode: 0,
            },
        );
        for (rank, object) in dealt_top.into_iter().enumerate() {
            let arrived = branch.state.now(object);
            assert_eq!(
                branch.state.zones.zone_of(arrived),
                Some(ZoneType::Battlefield)
            );
            assert!(branch.state[arrived].is_face_down());
            assert_eq!(branch.state[arrived].retained_base().0, facts[&rank]);
        }
        assert_eq!(
            branch.library_facts(owner, viewer),
            BTreeMap::from([(0, facts[&2])])
        );
    }
}

#[test]
fn hypothesize_decklist_reads_a_face_up_pending_entry_from_face_down_exile() {
    use crate::{
        flow::{
            cast_permission::PlayGrant,
            decision::{Decision, EffectFrame},
            proposed_event::{EntryFace, EventBinding, ZoneEntry},
        },
        state::{deck::Deck, permanent::Counters, player::DecklistDisclosure},
    };
    let owner = PlayerId(0);
    let viewer = PlayerId(1);
    let (mut game, _, _) = fixture(owner);
    counter_replacement_drivers(&mut game, owner);
    let card = game
        .library_from_top(owner)
        .find(|&object| game.state[object].name == "Gray Ogre")
        .unwrap();
    let exiled = game
        .move_object_with_entry(
            game.latest_appearance(card).unwrap(),
            ZoneType::Exile,
            ZoneEntry {
                face_down: true,
                ..Default::default()
            },
        )
        .unwrap()
        .arrival
        .into_id();
    game.let_look_at_face_down(exiled, FaceDownViewer::Player(owner), None);
    game.state.cast_permissions.grants.push(PlayGrant::new(
        exiled,
        owner,
        PlayDuration::WhileInZone,
        PlayTerms::default(),
    ));
    assert!(game.hides_face_down_exile(exiled, viewer));
    assert!(!game.sees_printing(exiled, viewer));
    for face in [EntryFace::Front, EntryFace::FaceDown] {
        let mut source = game.clone();
        let mut counters = Counters::default();
        counters.change(CounterKind::PlusOnePlusOne, 1);
        let mut frame = EffectFrame::new(owner, vec![]);
        frame.batch = Some(source.event_batch(
            EventBinding::None,
            [source.zone_move_proposal(
                exiled,
                ZoneType::Battlefield,
                ZoneEntry {
                    face,
                    counters,
                    ..Default::default()
                },
            )],
        ));
        source.run_frame(frame);
        assert!(matches!(
            source.state.suspended_decision.as_ref().unwrap().decision,
            Decision::OrderReplacement { .. }
        ));
        source.publish_action_space(source.suspended_decision_action_space().unwrap());
        let face_up = face == EntryFace::Front;
        assert_eq!(source.sees_printing(exiled, viewer), face_up);
        let open_sample = source.clone().determinize(viewer, 0);
        assert_eq!(open_sample.is_ok(), face_up);

        source.state.disclosure = DecklistDisclosure::Closed;
        let known = source.known_decklist(viewer).unwrap();
        assert_eq!(
            known.known_main.get("Gray Ogre").copied(),
            face_up.then_some(1)
        );
        let mut main = known.known_main.clone();
        main.insert(
            "Island".into(),
            known.main_size - main.values().sum::<usize>(),
        );
        let deck = Deck::new(main, BTreeMap::new());
        let branch = source.hypothesize_decklist(&known, &deck, 0);
        if face_up {
            assert_eq!(branch.unwrap().state[exiled].name, "Gray Ogre");
        } else {
            assert!(matches!(
                branch,
                Err(crate::known_decklist::HypothesisError::Agent(_))
            ));
        }
    }
}

#[test]
fn effect_value_keeps_target_lki_and_filters_aggregates_by_source_name() {
    use super::{AbilitySource, EffectFrame, ResolutionTarget};
    use crate::state::ability::{Aggregate, ObjectProperty};
    let player = PlayerId(0);
    let (mut game, first, other) = fixture(PlayerId(1));
    let source = game.permanent_object(first).unwrap();
    let target = game.permanent_object(other).unwrap();
    let mut frame = EffectFrame::new(player, vec![]);
    frame.source_identity = Some(AbilitySource::new(source, Some(source)));
    frame.targets = vec![ResolutionTarget {
        target: Target::Permanent(other),
        requirement: 0,
        legal: true,
        division: 0,
    }];
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(other).unwrap()],
        Modification::ModifyPt {
            power: 2,
            toughness: 1,
        },
        EffectDuration::EndOfTurn,
    );
    let namesakes = ObjectSelector::each_other_you_control(CardPredicate {
        source_relation: Some(SourceRelation::Namesake),
        ..CardPredicate::default()
    });
    assert_eq!(
        game.effect_value(
            &namesakes.property(ObjectProperty::Toughness, Aggregate::Max),
            &frame
        ),
        3
    );
    let object = game.move_object(target, ZoneType::Graveyard);
    game.move_object(object, ZoneType::Battlefield);
    for (property, expected) in [
        (ObjectProperty::Power, 4),
        (ObjectProperty::Toughness, 3),
        (ObjectProperty::ManaValue, 3),
    ] {
        assert_eq!(
            game.effect_value(
                &ObjectSelector::target(TargetSpec::creature())
                    .property(property, Aggregate::Sum)
                    .plus(1),
                &frame
            ),
            expected + 1
        );
    }

    // The departed slot still supplies LKI to its own clause, and an
    // occupied but illegal slot cannot contribute even when it is live.
    let illegal = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    frame.targets.extend([
        ResolutionTarget {
            target: Target::Permanent(first),
            requirement: 0,
            legal: true,
            division: 0,
        },
        ResolutionTarget {
            target: Target::Permanent(first),
            requirement: 1,
            legal: true,
            division: 0,
        },
        ResolutionTarget {
            target: Target::Permanent(illegal),
            requirement: 1,
            legal: false,
            division: 0,
        },
    ]);
    for (selector, power) in [
        (ObjectSelector::target(TargetSpec::creature()), 4),
        (ObjectSelector::Targets, 6),
        (ObjectSelector::ClauseTarget(1), 2),
        (ObjectSelector::AllTargets, 8),
    ] {
        assert_eq!(
            game.effect_value(
                &selector.property(ObjectProperty::Power, Aggregate::Sum),
                &frame
            ),
            power
        );
    }
}

#[test]
fn mana_symbol_predicate_agrees_with_the_permanent_property_before_and_after_departure() {
    use super::{EffectFrame, ResolutionTarget};
    use crate::state::mana::Color;

    let mut game = preparation_position(&["Wind Drake"]);
    let player = game.active_player();
    let drake = game
        .scenario_force_battlefield(player, "Wind Drake", true)
        .unwrap();
    let object = game.permanent_object(drake).unwrap();
    let predicate = CardPredicate {
        has_mana_symbol: Some(Color::Blue),
        ..Default::default()
    };
    let symbols = ObjectSelector::target(TargetSpec::creature())
        .property(ObjectProperty::ManaSymbols(Color::Blue), Aggregate::Sum);
    let mut frame = EffectFrame::new(player, vec![]);
    frame.targets.push(ResolutionTarget {
        target: Target::Permanent(drake),
        requirement: 0,
        legal: true,
        division: 0,
    });

    assert_eq!(game.effect_value(&symbols, &frame), 1);
    assert!(game.permanent_matches_predicate(drake, &predicate, Asker::Rules));

    game.move_object(object, ZoneType::Graveyard);
    let lki = game.object_lki(object).unwrap();
    assert_eq!(game.effect_value(&symbols, &frame), 0);
    assert!(!game.lki_matches_predicate(lki, &predicate, Asker::Rules));
}

#[test]
fn per_recipient_amount_keeps_cross_clause_property_and_recipient_shares() {
    use super::{EffectFrame, ResolutionTarget};

    let player = PlayerId(0);
    let (mut game, first, second) = fixture(player);
    game.apply_continuous(
        None,
        player,
        [game.affected_permanent(first).unwrap()],
        Modification::ModifyPt {
            power: 2,
            toughness: 0,
        },
        EffectDuration::EndOfTurn,
    );
    let mut frame = EffectFrame::new(player, vec![]);
    frame.targets = [first, second]
        .into_iter()
        .enumerate()
        .map(|(requirement, id)| ResolutionTarget {
            target: Target::Permanent(id),
            requirement,
            legal: true,
            division: [2, 3][requirement],
        })
        .collect();
    let recipient = Some(frame.targets[1]);
    let power = ObjectSelector::target(TargetSpec::creature())
        .property(ObjectProperty::Power, Aggregate::Sum);
    for (amount, expected) in [(power, 4), (EffectValue::TargetDivision, 3)] {
        assert_eq!(
            game.effect_value_in(&amount, &frame, recipient, Asker::Frame(&frame)),
            expected,
            "{amount:?}"
        );
    }
}

#[test]
fn per_recipient_amount_on_resolved_damage_and_counters() {
    let player = PlayerId(0);
    let spec = TargetSpec::creature();
    let power =
        ObjectSelector::target(spec.clone()).property(ObjectProperty::Power, Aggregate::Sum);
    let counter = CounterKind::PlusOnePlusOne;
    for same_clause in [false, true] {
        let (mut game, first, second) = fixture(player);
        // Keep both recipients alive so we can inspect marked damage.
        for (id, power) in [(first, 2), (second, 0)] {
            game.apply_continuous(
                None,
                player,
                [game.affected_permanent(id).unwrap()],
                Modification::ModifyPt {
                    power,
                    toughness: 4,
                },
                EffectDuration::EndOfTurn,
            );
        }
        let recipient = if same_clause {
            ObjectSelector::Targets
        } else {
            ObjectSelector::ClauseTarget(1)
        };
        let effects = vec![
            Effect::deal_damage(power.clone(), recipient.clone()),
            Effect::put_counters(recipient, counter, power.clone()),
        ];
        let (program, indices, expected) = if same_clause {
            (
                vec![Effect::TargetClause {
                    requirement: Box::new(TargetRequirement::up_to(2, spec.clone())),
                    effects,
                }],
                vec![0, 0],
                [(4, 4), (2, 2)],
            )
        } else {
            (
                vec![clause(spec.clone(), effects), clause(spec.clone(), vec![])],
                vec![0, 1],
                [(0, 0), (4, 4)],
            )
        };
        stack(
            &mut game,
            Entry::Spell,
            player,
            program,
            vec![Target::Permanent(first), Target::Permanent(second)],
            indices,
        );
        game.resolve_top_of_stack();
        assert_eq!(
            [first, second].map(|id| {
                let permanent = game.state.permanents[id].as_ref().unwrap();
                (permanent.damage, permanent.counter_count(counter))
            }),
            expected,
            "same clause: {same_clause}"
        );
    }
}

fn fixture_card(game: &Game, owner: PlayerId, name: &str) -> ObjectId {
    game.state
        .latest_objects()
        .find_map(|(id, card)| (card.owner == owner && card.name == name).then_some(id))
        .expect(name)
}

fn prepared_seed_sutures() -> (Game, [ObjectId; 2], [ObjectId; 2]) {
    use crate::state::mana::Mana;

    let deck = BTreeMap::from([
        ("Blossom-Blessed Angel".into(), 4),
        ("Emergency Phytomedic".into(), 4),
        ("Counterspell".into(), 4),
        ("Lightning Bolt".into(), 1),
        ("Plains".into(), 27),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("a", deck.clone()),
            PlayerConfig::new("b", deck),
        ],
        419,
        true,
    );
    game.keep_opening_hands();
    let player = game.active_player();
    let opponent = PlayerId(1 - player.0);
    game.state.turn.current_phase = 1;
    game.state.turn.current_step = 0;
    game.state.priority.holder = player;
    game.state.players[player.0].mana_pool = Mana::parse("WW").into();
    game.state.players[opponent.0].mana_pool = Mana::parse("UU").into();
    game.scenario_force_card_in_hand(opponent, "Counterspell")
        .unwrap();
    let sources = ["Blossom-Blessed Angel", "Emergency Phytomedic"].map(|name| {
        let object = fixture_card(&game, player, name);
        game.move_object(object, ZoneType::Battlefield)
    });
    let id = game.state.id_gen.next_id();
    let unrelated =
        game.create_spell_copy(game.state[sources[0]].clone(), id, player, ZoneType::Stack);
    let unrelated = game.move_object(unrelated, ZoneType::Exile);
    game.finish_action_step().unwrap();
    assert_eq!(game.state.zones.zone_of(unrelated), None);
    let copies = sources.map(|source| {
        let copy = game.prepared_copy(source).unwrap();
        assert_eq!(game.preparation_source(copy), Some(source));
        assert_eq!(game.state[copy].name, "Seed Suture");
        for viewer in [player, opponent] {
            let obs = crate::agent::observation::Observation::for_player(&game, viewer);
            let row = obs
                .agent_cards
                .iter()
                .chain(&obs.opponent_cards)
                .find(|row| row.id == game.state[copy].id.0 as i32)
                .unwrap();
            assert_eq!(
                row.cast_permissions[0].source_permanent_id,
                Some(
                    game.state.permanents[game.lookup_current_permanent(source).unwrap()]
                        .as_ref()
                        .unwrap()
                        .id
                        .0 as i32
                )
            );
        }
        copy
    });
    (game, sources, copies)
}

fn cast_offer(game: &Game, object: ObjectId) -> Option<Action> {
    game.action_space()
        .unwrap()
        .actions
        .iter()
        .find(
            |action| matches!(action, Action::CastSpell {object: offered,..} if *offered == object),
        )
        .cloned()
}

#[test]
fn prepared_seed_sutures_survive_priority_and_counter_independently() {
    let (game, sources, copies) = prepared_seed_sutures();
    let player = game.active_player();
    let observation = crate::agent::observation::Observation::for_player(&game, player);
    let config = crate::agent::observation_encoder::ObservationEncoderConfig::default();
    let encoded = crate::agent::observation_rows::InputRows::read(&observation, &config).unwrap();
    let joins = [0, 1].map(|i| {
        let copy = copies[i];
        let source = sources[i];
        let index = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(
                |action| matches!(action, Action::CastSpell { object, .. } if *object == copy),
            )
            .unwrap();
        let offer = &observation.action_space.actions[index];
        assert_eq!(
            offer.focus,
            [game.state[copy].id.0 as i32, game.state[source].id.0 as i32]
        );
        assert!(offer
            .description
            .as_ref()
            .unwrap()
            .contains(&game.state[source].name));
        let focus = encoded.row("action_focus", index);
        [focus[0], focus[1]]
    });
    assert!(joins.iter().flatten().all(|row| *row >= 0.0));
    assert_ne!(joins[0][0], joins[1][0]);
    assert_ne!(joins[0][1], joins[1][1]);
    for (chosen, other) in [(copies[0], copies[1]), (copies[1], copies[0])] {
        let mut fork = game.clone();
        checked_command(&mut fork, cast_offer(&game, chosen).unwrap());
        let target = Action::ChooseTarget {
            player,
            target: Target::Permanent(game.lookup_current_permanent(sources[0]).unwrap()),
        };
        checked_command(&mut fork, target.clone());
        let counter = fork.action_space().unwrap().actions.iter().find(|a| matches!(a,Action::CastSpell {object,..} if fork.state[*object].name == "Counterspell")).cloned().unwrap();
        checked_command(&mut fork, counter);
        assert!(fork.state.stack_objects.is_empty());
        assert!(fork.state.events.iter().any(|event| matches!(event, GameEvent::SpellCountered { object_id,.. } if object_id.slot()==chosen.slot())));
        assert!(cast_offer(&fork, chosen).is_none());
        let life = fork.state.players[player.0].life;
        let surviving_offer = cast_offer(&fork, other).expect("other Seed Suture remains castable");
        checked_command(&mut fork, surviving_offer);
        checked_command(&mut fork, target);
        assert_eq!(fork.state.players[player.0].life, life + 1);
        let permanent = fork.lookup_current_permanent(sources[0]).unwrap();
        assert_eq!(
            fork.state.permanents[permanent]
                .as_ref()
                .unwrap()
                .counter_count(CounterKind::PlusOnePlusOne),
            1
        );
    }
}

/// Copy exceptions and the copied mana value belong to the exact appearance,
/// even after the same physical card returns as a different copy.
#[test]
fn departed_copy_with_exception_keeps_its_face_predicates_and_hash() {
    let deck = BTreeMap::from([
        ("Gray Ogre".into(), 12),
        ("Clone".into(), 4),
        ("Mountain".into(), 24),
    ]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        707_2026,
        false,
    );
    game.keep_opening_hands();
    let ogre = game
        .scenario_force_battlefield(PlayerId(1), "Gray Ogre", true)
        .unwrap();
    let clone = game
        .scenario_force_battlefield(PlayerId(0), "Clone", true)
        .unwrap();
    let ogre = game.permanent_object(ogre).unwrap();
    let clone = game.permanent_object(clone).unwrap();
    let copied = game.state[ogre].clone();
    let face = copied.definition_id;
    let mut plain = game.clone();
    plain.state[clone].become_copy_of(&copied, &[]);
    plain.move_object(clone, ZoneType::Graveyard);
    game.state[clone].become_copy_of(
        &copied,
        &[CopyException::AddSubtypes(vec!["Wizard".into()])],
    );
    let graveyard = game.move_object(clone, ZoneType::Graveyard);
    assert_ne!(game.object_lki(clone), plain.object_lki(clone));
    assert_ne!(
        game.state.deterministic_hash(),
        plain.state.deterministic_hash()
    );

    let mountain = game
        .library_from_top(PlayerId(0))
        .find(|&object| game.state[object].name == "Mountain")
        .unwrap();
    let mountain = game.state[mountain].clone();
    let returned = game.move_object(graveyard, ZoneType::Battlefield);
    game.state[returned].become_copy_of(&mountain, &[]);
    assert_eq!(game.object_mana_value(returned), 0);
    assert_eq!(game.object_mana_value(clone), 3);
    let lki = game.object_lki(clone).unwrap();
    assert_eq!(lki.battlefield.name, "Gray Ogre");
    assert_eq!(lki.copiable.as_ref().unwrap().definition.name, "Gray Ogre");
    let mana_value = |min: u8, max: u8| CardPredicate {
        min_mana_value: Some(min),
        max_mana_value: Some(max),
        ..CardPredicate::creature()
    };
    assert!(game.lki_matches_predicate(lki, &mana_value(3, 3), Asker::Source(clone)));
    assert!(!game.lki_matches_predicate(lki, &mana_value(4, 4), Asker::Source(clone)));
    let wizard = CardPredicate {
        subtypes_any: vec!["Wizard".into()],
        ..CardPredicate::default()
    };
    assert!(game.lki_matches_predicate(lki, &wizard, Asker::Rules));
    assert!(!plain.recorded_object_matches_predicate(clone, &wizard, Asker::Rules));
    assert_eq!(
        game.source_face(clone, face).unwrap().subtypes,
        ["Ogre", "Wizard"]
    );
    assert_eq!(plain.source_face(clone, face).unwrap().subtypes, ["Ogre"]);
}

#[test]
fn departed_transformed_token_keeps_its_front_face_mana_value() {
    use crate::flow::zones::TransformCause;

    let player = PlayerId(0);
    let deck = BTreeMap::from([("Cecil, Dark Knight".into(), 4), ("Swamp".into(), 36)]);
    let mut game = Game::new(
        vec![
            PlayerConfig::new("p0", deck.clone()),
            PlayerConfig::new("p1", deck),
        ],
        712_2026,
        false,
    );
    game.keep_opening_hands();
    let cecil = game
        .scenario_force_battlefield(player, "Cecil, Dark Knight", true)
        .unwrap();
    let front = game.permanent_object(cecil).unwrap();
    let values = game.copiable_values(front);
    let entrant = game.prepare_token_copy(&values, player, &[]);
    assert!(game.state.object(entrant).is_err());
    assert_eq!(game.object_mana_value(entrant), 1);
    let token = game.move_object(entrant, ZoneType::Battlefield);
    let permanent = game.lookup_current_permanent(token).unwrap();
    game.transform_permanent(permanent, TransformCause::Instruction);
    assert_eq!(game.state[token].name, "Cecil, Redeemed Paladin");
    assert!(game.state[token].mana_cost.is_none());
    assert_eq!(game.object_mana_value(token), 1);
    game.move_object(token, ZoneType::Graveyard);
    let lki = game.object_lki(token).unwrap();
    assert_eq!(lki.battlefield.name, "Cecil, Redeemed Paladin");
    assert_eq!(game.object_mana_value(token), 1);
    assert!(game.lki_matches_predicate(lki, &CardPredicate::token(), Asker::Rules));
}

#[test]
fn departed_spell_keeps_announced_x_but_its_other_appearances_do_not() {
    use crate::{flow::game::CastChoices, state::mana::ManaCost};

    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    let bolt = fixture_card(&game, player, "Lightning Bolt");
    let hand = game.move_object(bolt, ZoneType::Hand);
    game.state[hand].mana_cost = Some(ManaCost::parse("{X}{R}"));
    let (spell, _) = game
        .announce_spell_on_stack(
            player,
            hand,
            CastChoices {
                x: 3,
                ..CastChoices::default()
            },
        )
        .unwrap();
    assert_eq!(game.object_mana_value(spell), 4);
    let moved = game
        .move_appearance(game.latest_appearance(spell).unwrap(), ZoneType::Graveyard)
        .unwrap();
    let departed = moved.departed.unwrap();
    assert_eq!(departed.id(), spell);
    assert_eq!(departed.spell_lki(&game).unwrap().mana_value, 4);
    let card = moved.arrival.into_id();
    assert_eq!(game.object_mana_value(card), 1);
    assert_eq!(game.object_mana_value(hand), 1);
    assert_eq!(game.object_mana_value(spell), 4);
}

#[test]
fn paid_exile_uses_exiled_card_or_battlefield_lki_for_all_reads() {
    use crate::{
        flow::{decision::EffectFrame, payment::CostComponent},
        state::payment::PaymentReceipt,
    };

    let player = PlayerId(0);
    for from in [ZoneType::Graveyard, ZoneType::Battlefield] {
        let (mut game, _, _) = fixture(player);
        let paid = game.move_object(fixture_card(&game, player, "Gray Ogre"), from);
        let copy = game.create_token("token.spirit", player).unwrap();
        let copy = game.permanent_object(copy).unwrap();
        let mut frame = EffectFrame::new(
            player,
            vec![Effect::BecomeCopy {
                what: ObjectSelector::Selected,
                of: ObjectSelector::Paid(How::Exiled),
                exceptions: Vec::new(),
                retain_ability: false,
                duration: None,
            }],
        );
        let mut cost = CostComponent::Exile {
            what: ObjectSelector::Selected,
        };
        let mut spent = PaymentReceipt::default();
        if from == ZoneType::Battlefield {
            let permanent = game.lookup_current_permanent(paid).unwrap();
            game.state.permanents[permanent]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, 2);
        }
        assert!(game.pay_cost_object(player, &mut cost, &mut spent, paid, vec![paid]));
        assert_eq!(spent.paid_as(How::Exiled).next(), Some(paid));
        let exiled = game.state.zones.successor(paid).unwrap();
        frame.spent = spent;
        frame.selected = vec![copy];
        let selector = ObjectSelector::Paid(How::Exiled);
        let (expected, power) = if from == ZoneType::Battlefield {
            (paid, 4)
        } else {
            (exiled, 2)
        };
        assert_eq!(game.select(&selector, &frame), [expected]);
        assert_eq!(
            game.effect_value(
                &selector.property(ObjectProperty::Power, Aggregate::Sum),
                &frame
            ),
            power
        );
        game.run_frame(frame);
        assert_eq!(game.copiable_printed(copy).name, "Gray Ogre");
    }
}

/// The source leaving ends the Layer 1 effect, but not until both members
/// of the destruction have captured what they were (CR 603.10a, 608.2h).
#[test]
fn simultaneous_departure_keeps_copiable_values_before_source_leaves() {
    use crate::flow::{
        decision::{EffectFrame, FrameCompletion},
        proposed_event::{EventBinding, ProposedEvent},
    };

    let player = PlayerId(1);
    let (mut game, source, _) = fixture(PlayerId(0));
    let source = game.permanent_object(source).unwrap();
    let ally = game.create_token("token.ally", player).unwrap();
    let ally = game.permanent_object(ally).unwrap();
    let mut frame = EffectFrame::new(
        player,
        vec![Effect::BecomeCopy {
            what: ObjectSelector::Selected,
            of: ObjectSelector::This,
            exceptions: vec![CopyException::AddSubtypes(vec!["Wizard".into()])],
            retain_ability: false,
            duration: Some(EffectDuration::WhileSourceOnBattlefield),
        }],
    );
    frame.bind_source(Some(source), Some(source));
    frame.selected = vec![ally];
    frame.completion = FrameCompletion::Continue;
    game.run_frame(frame);
    assert_eq!(game.copiable_printed(ally).subtypes, ["Ogre", "Wizard"]);

    let batch = game.event_batch(
        EventBinding::Destroyed,
        [source, ally].map(|target| ProposedEvent::destroy(target)),
    );
    game.complete_immediate_batch(batch);
    assert!(game.state.effects.copy_on(ally).is_none());
    let lki = game.object_lki(ally).unwrap();
    assert_eq!(lki.battlefield.subtypes, ["Ogre", "Wizard"]);
    assert_eq!(
        game.copiable_values_or_lki(ally)
            .unwrap()
            .definition
            .subtypes,
        ["Ogre", "Wizard"]
    );
}

#[test]
fn transferred_seed_suture_keeps_owner_and_follows_source_controller() {
    use crate::state::mana::Mana;

    let (mut game, sources, copies) = prepared_seed_sutures();
    let owner = game.active_player();
    let caster = PlayerId(1 - owner.0);
    let angel = game.lookup_current_permanent(sources[0]).unwrap();
    let stale = bound_command(&game, cast_offer(&game, copies[0]).unwrap());

    // Azula's fixed-player permission on a Counterspell shares the Angel as source.
    let fixed_spell = game
        .state
        .latest_objects()
        .find(|(_, o)| o.owner == owner && o.name == "Counterspell")
        .unwrap()
        .0;
    let fixed_spell = game.move_object(fixed_spell, ZoneType::Exile);
    game.grant_exile_linked(
        fixed_spell,
        owner,
        sources[0],
        PlayDuration::WhileControllingSource,
        PlayTerms {
            own_turn_only: true,
            flash: true,
            spending: Some(crate::state::mana::ManaSpending::AnyType),
            ..PlayTerms::default()
        },
    );
    assert!(game
        .play_grants_on(fixed_spell)
        .any(|(_, caster)| caster == owner));
    for viewer in [owner, caster] {
        let obs = crate::agent::observation::Observation::for_player(&game, viewer);
        for (object, follows) in [(copies[0], true), (fixed_spell, false)] {
            let row = obs
                .agent_cards
                .iter()
                .chain(&obs.opponent_cards)
                .find(|row| row.id == game.state[object].id.0 as i32)
                .unwrap();
            let grant = &row.cast_permissions[0];
            assert_eq!(grant.follows_source_controller, follows);
            assert_eq!(grant.player_id, game.state.players[owner.0].id.0 as i32);
            assert_eq!(
                grant.source_permanent_id,
                Some(game.state.permanents[angel].as_ref().unwrap().id.0 as i32)
            );
        }
    }
    let affected = game.affected_permanent(angel);
    game.apply_continuous(
        None,
        caster,
        affected,
        crate::state::effect::Modification::Control,
        crate::state::effect::EffectDuration::Indefinite,
    );
    game.finish_action_step().unwrap();
    assert!(cast_offer(&game, copies[0]).is_none());
    assert!(cast_offer(&game, copies[1]).is_some());
    assert!(game.play_grants_on(fixed_spell).next().is_none());

    game.state.turn.active_player = caster;
    game.state.priority.holder = caster;
    game.state.players[caster.0].mana_pool = Mana::parse("W").into();
    game.state.players[owner.0].mana_pool = Mana::parse("UU").into();
    game.scenario_force_card_in_hand(owner, "Counterspell")
        .unwrap();
    game.finish_action_step().unwrap();
    assert!(game.state.stack_objects.is_empty());
    assert!(game.play_grants_on(fixed_spell).next().is_none());
    assert!(cast_offer(&game, copies[1]).is_none());
    assert_eq!(game.state[copies[0]].owner, owner);
    for viewer in [owner, caster] {
        let obs = crate::agent::observation::Observation::for_player(&game, viewer);
        let fixed = obs
            .agent_cards
            .iter()
            .chain(&obs.opponent_cards)
            .find(|row| row.id == game.state[fixed_spell].id.0 as i32)
            .unwrap();
        assert!(fixed.cast_permissions.is_empty());
        for (copy, entitled) in copies.into_iter().zip([caster, owner]) {
            let row = obs
                .agent_cards
                .iter()
                .chain(&obs.opponent_cards)
                .find(|row| row.id == game.state[copy].id.0 as i32)
                .unwrap();
            assert_eq!(row.owner_id, game.state.players[owner.0].id.0 as i32);
            assert_eq!(
                row.cast_permissions[0].player_id,
                game.state.players[entitled.0].id.0 as i32
            );
        }
    }
    let before = game.state.deterministic_hash();
    assert!(matches!(
        game.execute_semantic_command(&stale),
        Err(crate::decision::SemanticError::StaleRevision { .. })
    ));
    assert_eq!(game.state.deterministic_hash(), before);
    let cast = bound_command(&game, cast_offer(&game, copies[0]).unwrap());
    game.execute_semantic_command(&cast).unwrap();
    let target = bound_command(
        &game,
        Action::ChooseTarget {
            player: caster,
            target: Target::Permanent(game.lookup_current_permanent(sources[0]).unwrap()),
        },
    );
    game.execute_semantic_command(&target).unwrap();
    let Some(StackObject::Spell(spell)) = game.state.stack_objects.last() else {
        panic!("opponent can respond to Seed Suture")
    };
    assert_eq!(spell.controller, caster);
    assert_eq!(spell.object.slot(), copies[0].slot());
    assert_eq!(spell.spent.mana().len(), 1);
    assert_eq!(
        spell.spent.mana()[0].color,
        crate::state::mana::Color::White as u8
    );
    assert_eq!(game.preparation_source(copies[1]), Some(sources[1]));
}

#[test]
fn returning_prepared_angel_rejects_departed_object_at_current_revision() {
    let (mut game, sources, copies) = prepared_seed_sutures();
    let player = game.active_player();
    game.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    game.state.players[player.0].mana_pool = crate::state::mana::Mana::parse("WR").into();
    game.finish_action_step().unwrap();
    let address = |game: &Game, object| {
        game.semantic_decision_frame()
            .unwrap()
            .object_candidates
            .into_iter()
            .find(|candidate| {
                game.semantic_object_candidates.borrow().get(candidate) == Some(&object)
            })
            .unwrap()
    };
    let departed = address(&game, sources[0]);
    let exiled = game.move_object(sources[0], ZoneType::Exile);
    let returned = game.move_object(exiled, ZoneType::Battlefield);
    game.finish_action_step().unwrap();
    assert_ne!(sources[0], returned);
    assert!(cast_offer(&game, copies[0]).is_none());
    let fresh = game
        .state
        .zones
        .zone_objects(ZoneType::Exile, game.active_player())
        .iter()
        .copied()
        .find(|copy| game.preparation_source(*copy) == Some(returned))
        .unwrap();
    let mut cast = bound_command(&game, cast_offer(&game, fresh).unwrap());
    cast.object_preconditions = vec![address(&game, returned)];
    let stale = Command {
        object_preconditions: vec![departed],
        ..cast.clone()
    };
    let before = game.state.deterministic_hash();
    assert!(matches!(
        game.execute_semantic_command(&stale),
        Err(crate::decision::SemanticError::StaleObject)
    ));
    assert_eq!(game.state.deterministic_hash(), before);
    game.execute_semantic_command(&cast).unwrap();
    let target = bound_command(
        &game,
        Action::ChooseTarget {
            player: game.active_player(),
            target: Target::Permanent(game.lookup_current_permanent(returned).unwrap()),
        },
    );
    game.execute_semantic_command(&target).unwrap();
    assert_eq!(game.preparation_source(copies[1]), Some(sources[1]));
}

fn preparation_position(names: &[&str]) -> Game {
    let mut deck = BTreeMap::from([("Plains".into(), 24)]);
    deck.extend(names.iter().map(|name| ((*name).to_owned(), 1)));
    let mut game = Game::new(
        vec![
            PlayerConfig::new("a", deck.clone()),
            PlayerConfig::new("b", deck),
        ],
        419,
        false,
    );
    game.keep_opening_hands();
    game.state.turn.current_phase = 1;
    game.state.turn.current_step = 0;
    game.state.priority.holder = game.active_player();
    game
}

#[test]
fn preparation_resolution_waypoint_preserves_existing_link_after_payment() {
    use crate::state::mana::Mana;
    let mut root = preparation_position(&["Skycoach Waypoint", "Blossom-Blessed Angel"]);
    let player = root.active_player();
    let waypoint = root
        .scenario_force_battlefield(player, "Skycoach Waypoint", true)
        .unwrap();
    let angel = root
        .scenario_force_battlefield(player, "Blossom-Blessed Angel", true)
        .unwrap();
    let source = root.permanent_object(angel).unwrap();
    root.state.players[player.0].mana_pool = Mana::parse("CCC").into();
    root.publish_action_space(root.priority_action_space(player));
    checked_command(
        &mut root,
        Action::ActivateAbility {
            player,
            permanent: waypoint,
            ability_index: 0,
        },
    );
    checked_command(
        &mut root,
        Action::ChooseTarget {
            player,
            target: Target::Permanent(angel),
        },
    );
    assert_eq!(root.state.stack_objects.len(), 1);
    assert!(root.state.permanents[waypoint].as_ref().unwrap().tapped);
    assert_eq!(root.pooled_mana(player).total(), 0);
    assert_eq!(root.prepared_copy(source), None);
    let mut fork = root.clone();
    use crate::flow::card_capture::{snapshots, CaptureMode, CardCapture};
    fork.card_capture = Some(Box::new(CardCapture::new(
        &fork,
        snapshots(&fork),
        CaptureMode::Cards,
    )));
    fork.prepare(angel);
    assert_eq!(fork.card_capture.as_ref().unwrap().moves.len(), 1);
    let grants = fork.state.cast_permissions.grants.clone();
    let exile = fork
        .state
        .zones
        .zone_objects(ZoneType::Exile, player)
        .to_vec();
    fork.resolve_top_of_stack();
    assert_eq!(fork.card_capture.as_ref().unwrap().moves.len(), 1);
    assert_eq!(fork.state.cast_permissions.grants, grants);
    assert_eq!(
        fork.state
            .zones
            .zone_objects(ZoneType::Exile, player)
            .to_vec(),
        exile
    );
    root.resolve_top_of_stack();
    assert_eq!(root.state.cast_permissions.grants.len(), 1);
    assert_eq!(
        root.preparation_source(root.prepared_copy(source).unwrap()),
        Some(source)
    );
}

#[test]
fn preparation_resolution_coursework_unprepares_only_the_attached_creature() {
    let mut game = preparation_position(&[
        "Blossom-Blessed Angel",
        "Emergency Phytomedic",
        "Infinite Coursework",
    ]);
    let player = game.active_player();
    let [angel, medic] = ["Blossom-Blessed Angel", "Emergency Phytomedic"].map(|name| {
        let object = fixture_card(&game, player, name);
        game.move_object(object, ZoneType::Battlefield)
    });
    let copies = [angel, medic].map(|source| game.prepared_copy(source).unwrap());
    let permanent = game.lookup_current_permanent(angel).unwrap();
    let aura = fixture_card(&game, player, "Infinite Coursework");
    game.push_spell_to_stack(
        game.latest_appearance(aura).unwrap(),
        player,
        TargetAnswers {
            chosen: vec![Target::Permanent(permanent)],
            clauses: vec![0],
            divisions: Vec::new(),
        },
        Default::default(),
    )
    .unwrap();
    game.resolve_top_of_stack();
    assert_eq!(game.prepared_copy(angel), Some(copies[0]));
    game.collect_waiting_triggers();
    game.flush_triggers();
    assert_eq!(game.state.stack_objects.len(), 1);
    game.resolve_top_of_stack();
    assert!(game.characteristics(permanent).abilities_lost);
    assert_eq!(game.prepared_copy(angel), None);
    assert_eq!(game.state.zones.zone_of(copies[0]), None);
    assert_eq!(game.prepared_copy(medic), Some(copies[1]));
    game.untap_all_permanents(player);
    assert!(game.state.permanents[permanent].as_ref().unwrap().tapped);
}

#[test]
fn preparation_resolution_upkeep_checks_each_sources_live_link_twice() {
    for name in [
        "Paradox Shaper",
        "Stingerquill Voxmancer",
        "Woodwork Prodigy",
    ] {
        let mut game = preparation_position(&[name]);
        let player = game.active_player();
        let permanent = game.scenario_force_battlefield(player, name, true).unwrap();
        let source = game.permanent_object(permanent).unwrap();
        let crate::state::ability::Ability::Triggered {
            program: Program::Effects(effects),
            ..
        } = &mut game.state[source].abilities[0]
        else {
            panic!("expected an effect list")
        };
        effects.push(Effect::OnNthResolutionThisTurn {
            n: 1,
            effect: Box::new(Effect::gain_life(1)),
        });
        game.emit(GameEvent::StepStarted {
            step: StepKind::Upkeep,
        });
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 1, "{name}");
        game.flush_triggers();
        let mut prepared = game.clone();
        prepared.prepare(permanent);
        let grants = prepared.state.cast_permissions.grants.clone();
        prepared.resolve_top_of_stack();
        assert_eq!(prepared.state.cast_permissions.grants, grants);
        // Idempotent preparation alone would also preserve the grant. The
        // rules count a resolution only on the branch passing the second check.
        let ability = AbilityKey::printed(source, game.state[source].definition_id, 0);
        assert!(!prepared
            .state
            .turn
            .ability_resolutions_this_turn
            .contains_key(&ability));
        game.resolve_top_of_stack();
        assert_eq!(
            game.state.turn.ability_resolutions_this_turn.get(&ability),
            Some(1)
        );
        assert_eq!(
            game.preparation_source(game.prepared_copy(source).unwrap()),
            Some(source)
        );
        game.emit(GameEvent::StepStarted {
            step: StepKind::Upkeep,
        });
        game.collect_waiting_triggers();
        assert!(game.state.pending_triggers.is_empty(), "{name}");
    }
}

#[test]
fn preparation_resolution_triggered_sources_create_their_printed_spells() {
    for (name, spell) in [
        ("Encouraging Aviator", "Jump"),
        ("Emeritus of Abundance", "Regrowth"),
        ("Abigale, Poet Laureate", "Heroic Stanza"),
        ("Emeritus of Conflict", "Lightning Bolt"),
        ("Scathing Shadelock", "Venomous Words"),
        ("Tam, Observant Sequencer", "Deep Sight"),
    ] {
        let mut game = preparation_position(&[name, "Gray Ogre", "Counterspell", "Lightning Bolt"]);
        let player = game.active_player();
        let permanent = game.scenario_force_battlefield(player, name, true).unwrap();
        let source = game.permanent_object(permanent).unwrap();
        match name {
            "Encouraging Aviator" | "Emeritus of Abundance" => {
                if name == "Emeritus of Abundance" {
                    for _ in 0..8 {
                        game.scenario_force_battlefield(player, "Plains", true)
                            .unwrap();
                    }
                }
                game.emit(GameEvent::AttackersDeclared {
                    permanent_defenders: None,
                    player,
                    attackers: vec![permanent],
                    total_power: 0,
                    earlier_max_power: 0,
                });
            }
            "Scathing Shadelock" => game.emit(GameEvent::StepStarted {
                step: StepKind::Main,
            }),
            "Tam, Observant Sequencer" => {
                let land = fixture_card(&game, player, "Plains");
                game.move_object(land, ZoneType::Battlefield);
            }
            _ => {
                let casts: &[&str] = if name == "Emeritus of Conflict" {
                    &["Lightning Bolt", "Counterspell", "Gray Ogre"]
                } else {
                    &["Gray Ogre"]
                };
                for card in casts {
                    // CR 601.2a: the announced spell is already on the stack.
                    let card = fixture_card(&game, player, card);
                    let (object, cast) = game
                        .announce_spell_on_stack(player, card, Default::default())
                        .unwrap();
                    let payment = crate::flow::payment::Payment {
                        stage: Default::default(),
                        operation: crate::flow::payment::Operation::Spell {
                            object,
                            cast,
                            next_spell_costs: Vec::new(),
                        },
                        owed: Vec::new(),
                        receipt: Default::default(),
                    };
                    game.commit_spell_payment(player, payment).unwrap();
                    game.collect_waiting_triggers();
                }
            }
        }
        game.collect_waiting_triggers();
        assert_eq!(game.state.pending_triggers.len(), 1, "{name}");
        game.flush_triggers();
        game.resolve_top_of_stack();
        let copy = game.prepared_copy(source).expect(name);
        assert_eq!(game.state[copy].name, spell);
    }
}

#[test]
fn preparation_resolution_tomekeeper_modes_target_a_creature_before_resolution() {
    let mut root = preparation_position(&["Biblioplex Tomekeeper", "Blossom-Blessed Angel"]);
    let player = root.active_player();
    let angel = root
        .scenario_force_battlefield(player, "Blossom-Blessed Angel", true)
        .unwrap();
    let source = root.permanent_object(angel).unwrap();
    let tome = fixture_card(&root, player, "Biblioplex Tomekeeper");
    root.move_object(tome, ZoneType::Battlefield);
    root.collect_waiting_triggers();
    let modes = root.flush_triggers().unwrap();
    assert_eq!(modes.actions.len(), 3);
    for mode in [0, 1] {
        let mut game = root.clone();
        if mode == 1 {
            game.prepare(angel);
        }
        game.choose_trigger_mode(player, mode).unwrap();
        assert!(game.flush_triggers().is_some());
        game.trigger_target_action(player, Some(Target::Permanent(angel)))
            .unwrap();
        game.flush_triggers();
        assert_eq!(game.state.stack_objects.len(), 1);
        game.resolve_top_of_stack();
        assert_eq!(game.prepared_copy(source).is_some(), mode == 0);
    }
}

#[test]
fn emeritus_of_truce_resolves_for_the_bound_player_and_source() {
    use crate::flow::card_capture::{snapshots, CaptureMode, CardCapture};
    let mut root = preparation_position(&["Emeritus of Truce", "Savannah Lions"]);
    let player = root.active_player();
    let opponent = PlayerId(1 - player.0);
    let lions = root
        .scenario_force_battlefield(opponent, "Savannah Lions", true)
        .unwrap();
    let card = fixture_card(&root, player, "Emeritus of Truce");
    let source = root.move_object(card, ZoneType::Battlefield);
    root.collect_waiting_triggers();
    assert_eq!(root.flush_triggers().unwrap().actions.len(), 2);
    for recipient in [player, opponent] {
        let mut pending = root.clone();
        pending
            .trigger_target_action(player, Some(Target::Player(recipient)))
            .unwrap();
        pending.flush_triggers();
        for blink in [false, true] {
            let mut game = pending.clone();
            if blink {
                let exile = game.move_object(source, ZoneType::Exile);
                let returned = game.move_object(exile, ZoneType::Battlefield);
                game.collect_waiting_triggers();
                game.flush_triggers().unwrap();
                game.trigger_target_action(player, Some(Target::Player(opponent)))
                    .unwrap();
                game.flush_triggers();
                assert_eq!(game.state.stack_objects.len(), 2);
                game.resolve_top_of_stack();
                assert!(game.prepared_copy(returned).is_some());
                // Leave a qualifying but unprepared new appearance on one fork.
                // Idempotent prepare would otherwise hide a stale source lookup.
                if recipient == opponent {
                    game.unprepare(returned);
                }
            }
            let grants = game.state.cast_permissions.grants.clone();
            game.card_capture = Some(Box::new(CardCapture::new(
                &game,
                snapshots(&game),
                CaptureMode::Cards,
            )));
            let mut restored = game.rollback_snapshot();
            game.resolve_top_of_stack();
            restored.resolve_top_of_stack();
            assert!(game.state.stack_objects.is_empty());
            assert!(restored.state.stack_objects.is_empty());
            let moves = &game.card_capture.as_ref().unwrap().moves;
            let recipients: Vec<_> = moves
                .iter()
                .filter(|m| {
                    m.object.name == "Inkling Token" && m.object.zone == Some(ZoneType::Battlefield)
                })
                .map(|m| m.controller)
                .collect();
            assert_eq!(recipients, [recipient.0]);
            assert_eq!(
                game.state.cast_permissions.grants,
                restored.state.cast_permissions.grants
            );
            assert_eq!(moves, &restored.card_capture.as_ref().unwrap().moves);
            if blink {
                assert_eq!(game.state.cast_permissions.grants, grants);
            } else if recipient == player {
                assert_eq!(game.prepared_copy(source), None);
            } else {
                let copy = game.prepared_copy(source).unwrap();
                let object = game.permanent_object(lions).unwrap();
                game.state.players[player.0].mana_pool =
                    crate::state::mana::Mana::parse("W").into();
                game.publish_action_space(game.priority_action_space(player));
                let cast = cast_offer(&game, copy).unwrap();
                checked_command(&mut game, cast);
                checked_command(
                    &mut game,
                    Action::ChooseTarget {
                        player,
                        target: Target::Permanent(lions),
                    },
                );
                let life = game.state.players[opponent.0].life;
                game.resolve_top_of_stack();
                assert_eq!(
                    game.state
                        .zones
                        .zone_of(game.state.zones.successor(object).unwrap()),
                    Some(ZoneType::Exile)
                );
                assert_eq!(game.state.players[opponent.0].life, life + 2);
            }
        }
    }
}

#[test]
fn full_board_with_four_of_each_emblem_per_seat() {
    let (mut game, _, _) = fixture(PlayerId(0));
    for seat in [PlayerId(0), PlayerId(1)] {
        for _ in 0..10 {
            game.scenario_force_battlefield(seat, "Gray Ogre", true)
                .unwrap();
        }
        for emblem in default_content_pack()
            .definitions()
            .filter(|row| row.kind == ObjectKind::Emblem)
        {
            for _ in 0..4 {
                game.create_emblem(emblem.key, seat);
            }
        }
    }
    for seat in [PlayerId(0), PlayerId(1)] {
        assert_eq!(
            game.state.zones.size(ZoneType::Command, seat),
            4 * default_content_pack()
                .definitions()
                .filter(|row| row.kind == ObjectKind::Emblem)
                .count()
        );
        for id in game.iter_battlefield_permanents(seat) {
            assert_eq!(game.object_pt(game.permanent_object(id).unwrap()), (18, 18));
        }
    }
}

#[test]
fn effect_value_reads_chosen_type_before_entry() {
    use crate::state::permanent::ValueChoice;

    let controller = PlayerId(0);
    let (mut game, ogre, _) = fixture(PlayerId(1));
    let object = game.permanent_object(ogre).unwrap();
    game.state[object].subtypes = vec!["Wizard".into()];
    let mut frame = super::EffectFrame::new(controller, vec![]);
    frame.bind_source(Some(object), Some(object));
    let value = ObjectSelector::each_you_control(
        CardPredicate::creature()
            .with_source(crate::state::predicate::SourceRelation::ChosenSubtype),
    )
    .count()
    .times(2);
    assert_eq!(
        game.effect_value_in(
            &value,
            &frame,
            None,
            Asker::Entering(object, &ValueChoice::CreatureType("Wizard".into()))
        ),
        2
    );
    assert_eq!(
        game.effect_value_in(
            &value,
            &frame,
            None,
            Asker::Entering(object, &ValueChoice::CreatureType("Giant".into()))
        ),
        0
    );
}

#[test]
fn effect_value_respects_resolution_and_static_bindings() {
    use super::{GameValueEnv, TriggeringContext, ValueNeeds};
    use crate::flow::value::{assert_read_availability, read_value};

    let controller = PlayerId(0);
    let (game, source, _) = fixture(controller);
    let source = game.permanent_object(source).unwrap();
    let frame = super::EffectFrame::new(controller, vec![]);
    assert_read_availability(
        &GameValueEnv::resolving(&game, &frame),
        ValueNeeds::RESOLUTION,
    );

    let cost = GameValueEnv::bound(&game, controller, Some(source), None);
    assert_read_availability(&cost, ValueNeeds::SOURCE);
    let pricing = GameValueEnv {
        cast_spell: Some(&game.state[source]),
        ..cost
    };
    assert_read_availability(&pricing, ValueNeeds::SOURCE.union(ValueNeeds::CAST_SPELL));
    let discount = EffectValue::SharedCardTypesWithExiledWithSource.plus(1);
    assert_eq!(read_value(&pricing, &discount), Some(1));
    assert_eq!(read_value(&cost, &discount), None);
    let intervening = GameValueEnv {
        triggering: Some(TriggeringContext(None)),
        ..cost
    };
    assert_read_availability(
        &intervening,
        ValueNeeds::SOURCE.union(ValueNeeds::TRIGGERING),
    );
    let triggering = ObjectSelector::Triggering.count();
    assert_eq!(read_value(&cost, &triggering), None);
    assert_eq!(read_value(&intervening, &triggering), Some(0));
    assert_eq!(
        read_value(&cost, &ObjectSelector::Attached.count()),
        Some(0)
    );
}

#[test]
fn effect_value_counts_sacrificed_tokens_with_their_departure_characteristics() {
    let controller = PlayerId(0);
    let (mut game, _, _) = fixture(controller);
    let ally = game.create_token("token.ally", controller).unwrap();
    game.create_token("token.clue", controller).unwrap();
    game.scenario_force_battlefield(controller, "Gray Ogre", true)
        .unwrap();
    let token = game.permanent_object(ally).unwrap();
    let life = game.state.players[controller.0].life;
    let creatures = ObjectSelector::Moved.matching(CardPredicate::creature());
    game.run_frame(super::EffectFrame::new(
        controller,
        vec![
            Effect::Sacrifice {
                who: crate::state::ability::PlayerSelector::You,
                what: ObjectSelector::each_you_control(CardPredicate::default()),
                optional: false,
                exploit: false,
            },
            Effect::gain_life(creatures.clone().count()),
            Effect::gain_life(creatures.property(ObjectProperty::Toughness, Aggregate::Sum)),
        ],
    ));

    assert!(game.state.live(token).is_none());
    // Two creatures, with toughness 1 and 2. The Clue contributes to neither.
    assert_eq!(game.state.players[controller.0].life, life + 2 + 3);
}

#[test]
fn effect_value_reads_an_attachment_in_static_amounts() {
    use crate::state::ability::{Aggregate, ObjectProperty};

    let controller = PlayerId(0);
    let (mut game, source, creature) = fixture(PlayerId(1));
    let object = game.permanent_object(source).unwrap();
    let value = ObjectSelector::Matching {
        of: Box::new(ObjectSelector::Attached),
        predicate: Box::new(CardPredicate::creature()),
        in_zone: None,
    }
    .property(ObjectProperty::Power, Aggregate::Sum)
    .non_negative();

    assert_eq!(game.bound_value(&value, controller, Some(object), None), 0);
    game.attach_permanent_to(source, creature);
    assert_eq!(game.bound_value(&value, controller, Some(object), None), 2);
    game.move_object(
        game.permanent_object(creature).unwrap(),
        ZoneType::Graveyard,
    );
    assert_eq!(game.bound_value(&value, controller, Some(object), None), 0);
}

#[test]
fn effect_value_delayed_counter_binds_only_departed_source_properties() {
    use crate::state::ability::{
        Aggregate, EntryCounters, ObjectProperty, PlayerSelector, TurnCount,
    };

    let controller = PlayerId(0);
    let source_count = ObjectSelector::This
        .property(ObjectProperty::Power, Aggregate::Sum)
        .non_negative();
    let life_gained =
        EffectValue::this_turn_count(PlayerSelector::EachOpponent, TurnCount::LifeGained);
    let count = source_count.floor_at(life_gained.clone());
    for departed in [false, true] {
        let (mut game, _, _) = fixture(controller);
        let mut entry = Effect::put_onto_battlefield(ObjectSelector::Remembered, false);
        let Effect::Move { with_counters, .. } = &mut entry else {
            unreachable!()
        };
        *with_counters = vec![EntryCounters {
            kind: CounterKind::PlusOnePlusOne,
            count: count.clone(),
        }];
        stack(
            &mut game,
            Entry::Triggered,
            controller,
            vec![Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::End,
                    Actor::AnyPlayer,
                ))),
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                remember: None,
                program: vec![entry].into(),
            }],
            vec![],
            vec![],
        );
        if departed {
            let StackObject::TriggeredAbility(trigger) = &game.state.stack_objects[0] else {
                unreachable!()
            };
            game.move_object(
                trigger.source_identity.unwrap().object(),
                ZoneType::Graveyard,
            );
        }
        game.resolve_top_of_stack();

        let Program::Effects(effects) = &game.state.delayed_triggers[0].effects.body().program
        else {
            panic!("expected an effect list")
        };
        let [Effect::Move { with_counters, .. }] = effects.as_slice() else {
            unreachable!()
        };
        let [entry] = with_counters.as_slice() else {
            unreachable!()
        };
        let expected = if departed {
            EffectValue::Fixed(2).floor_at(life_gained.clone())
        } else {
            count.clone()
        };
        assert_eq!(entry.count, expected);
    }
}

#[test]
fn effect_value_comparison_depends_on_earlier_type_changes() {
    use crate::state::{
        ability::Condition,
        card::{CardTypes, StaticAbility, StaticScope},
    };

    let (mut game, reader, producer) = fixture(PlayerId(1));
    let reader_object = game.permanent_object(reader).unwrap();
    let producer_object = game.permanent_object(producer).unwrap();
    for object in [reader_object, producer_object] {
        game.state[object].types = CardTypes::new([CardType::Enchantment]);
    }
    let count = ObjectSelector::Matching {
        of: Box::new(ObjectSelector::each_you_control(CardPredicate::default())),
        predicate: Box::new(CardPredicate::card_type(CardType::Artifact)),
        in_zone: None,
    }
    .count()
    .non_negative();
    assert!(count.needs().fits(ValueNeeds::default()));
    game.state[reader_object].statics = vec![StaticAbility::continuous(
        StaticScope::This,
        Some(Condition::at_least(count, 1)),
        vec![Modification::AddTypes(vec![CardType::Land])],
    )];
    assert!(!game.characteristics(reader).types.is_land());

    // The older land-producing effect depends on the newer artifact effect
    // in layer 4. The latter changes whether the count meets its threshold.
    game.state[producer_object].statics = vec![StaticAbility::continuous(
        StaticScope::This,
        None,
        vec![Modification::AddTypes(vec![CardType::Artifact])],
    )];
    assert!(game.characteristics(producer).types.is_artifact());
    assert!(game.characteristics(reader).types.is_land());
}

#[test]
fn effect_value_prices_the_great_henge_by_greatest_creature_power() {
    use crate::flow::game::CastChoices;
    use crate::state::mana::ManaCost;

    let controller = PlayerId(0);
    let mut game = Game::new(
        vec![
            PlayerConfig::new(
                "a",
                BTreeMap::from([("The Great Henge".into(), 1), ("Gray Ogre".into(), 39)]),
            ),
            PlayerConfig::new("b", BTreeMap::from([("Mountain".into(), 40)])),
        ],
        622,
        false,
    );
    game.keep_opening_hands();
    let in_hand = |game: &Game| {
        game.state
            .zones
            .zone_objects(ZoneType::Hand, controller)
            .iter()
            .copied()
            .find(|object| game.state[*object].name == "The Great Henge")
    };
    if in_hand(&game).is_none() {
        game.scenario_force_card_in_hand(controller, "The Great Henge")
            .unwrap();
    }
    let henge = in_hand(&game).unwrap();
    let price = |game: &Game| {
        game.effective_spell_cost(controller, henge, CastChoices::default(), None)
            .unwrap()
            .cost
    };

    assert_eq!(price(&game), ManaCost::parse("{7}{G}{G}").cost);
    let ogre = game
        .scenario_force_battlefield(controller, "Gray Ogre", true)
        .unwrap();
    assert_eq!(price(&game), ManaCost::parse("{5}{G}{G}").cost);
    game.apply_continuous(
        None,
        controller,
        [game.affected_permanent(ogre).unwrap()],
        Modification::ModifyPt {
            power: -3,
            toughness: 0,
        },
        EffectDuration::EndOfTurn,
    );
    assert_eq!(price(&game), ManaCost::parse("{7}{G}{G}").cost);
}

#[test]
fn effect_value_prices_own_and_granted_discounts_with_their_sources() {
    use crate::flow::game::CastChoices;
    use crate::state::{ability::Condition, mana::ManaCost};

    let player = PlayerId(0);
    let (mut game, _, _) = fixture(player);
    let source_value = ObjectSelector::This.property(ObjectProperty::ManaValue, Aggregate::Sum);
    game.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    let spell = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .find(|object| game.state[*object].name == "Lightning Bolt")
        .unwrap();
    game.state[spell].mana_cost = Some(ManaCost::parse("{2}{R}"));
    game.state[spell].statics =
        vec![
            CostModification::reduce(CostSubject::This, source_value.clone())
                .when(Condition::at_least(source_value.clone(), 3))
                .into(),
        ];
    let ogre = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let ogre = game.permanent_object(ogre).unwrap();
    let condition = Condition::at_least(source_value.clone(), 3);
    game.state[ogre].statics = vec![CostModification::reduce(
        CostSubject::spells(CardPredicate::creature()),
        source_value.minus(2),
    )
    .when(condition)
    .into()];

    let cost = game
        .effective_spell_cost(player, spell, CastChoices::default(), None)
        .unwrap();
    // The Bolt receives only its own discount.
    assert_eq!(cost.cost, ManaCost::parse("{R}").cost);
    game.scenario_force_card_in_hand(player, "Gray Ogre")
        .unwrap();
    let other = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .find(|object| game.state[*object].name == "Gray Ogre")
        .unwrap();
    let cost = game
        .effective_spell_cost(player, other, CastChoices::default(), None)
        .unwrap();
    assert_eq!(cost.cost, ManaCost::parse("{1}{R}").cost);
}

#[cfg(debug_assertions)]
#[test]
#[should_panic(expected = "unavailable value read")]
fn effect_value_rejects_a_resolution_only_read_in_a_static_expression() {
    let (game, _, _) = fixture(PlayerId(0));
    let value = EffectValue::X.plus(1);
    assert!(!value.needs().fits(ValueNeeds::default()));
    game.controller_value(&value, PlayerId(0));
}

#[test]
fn namesake_predicate_uses_source_across_zones_and_in_effect_values() {
    use crate::flow::decision::EffectFrame;
    use crate::state::ability::Condition;
    use crate::state::game_object::AbilitySource;

    let player = PlayerId(0);
    let (mut game, source, other) = fixture(player);
    let source = game.permanent_object(source).unwrap();
    let other = game.permanent_object(other).unwrap();
    let moved = game.move_object(other, ZoneType::Graveyard);
    let predicate = CardPredicate::namesake();

    assert!(game.object_matches_predicate(moved, &predicate, Asker::Source(source)));
    assert!(game.condition_holds(
        &Condition::SourceMatches(predicate.clone()),
        player,
        None,
        Some(moved),
        None,
    ));

    let mut frame = EffectFrame::new(PlayerId(1), vec![]);
    frame.source_identity = Some(AbilitySource::exact(source));
    let amount = ObjectSelector::each_you_control(predicate).count();
    assert_eq!(game.effect_value(&amount, &frame), 1);
}

#[test]
fn namesake_predicate_keeps_departed_source_while_library_choice_is_pending() {
    use crate::flow::decision::EffectFrame;

    let player = PlayerId(1);
    let (mut game, source, _) = fixture(PlayerId(0));
    let source = game.permanent_object(source).unwrap();
    game.move_object(source, ZoneType::Graveyard);

    let mut frame = EffectFrame::new(
        player,
        vec![Effect::look_at_top(
            40,
            CardPredicate::namesake(),
            1,
            1,
            Effect::put_in_hand_unrevealed(ObjectSelector::Selected),
            LibraryEnd::BottomRandom,
        )],
    );
    frame.bind_source(Some(source), None);
    game.run_frame(frame);

    let space = game.suspended_decision_action_space().unwrap();
    assert!(!space.actions.is_empty());
    for action in &space.actions {
        let Action::SelectCard { object, .. } = *action else {
            panic!("expected a namesake choice, got {action:?}");
        };
        assert_eq!(game.state[object].name, "Gray Ogre");
    }
    let action = space.actions[0].clone();
    let Action::SelectCard { object, .. } = action else {
        unreachable!()
    };
    game.publish_action_space(space);
    checked_command(&mut game, action);
    let moved = game.state.now(object);
    assert_eq!(game.state.zones.zone_of(moved), Some(ZoneType::Hand));
}

#[test]
fn random_bottom_of_one_revealed_top_returns_its_new_appearance() {
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    let top = game.reveal_library_top(owner).unwrap();
    game.state
        .library_top_exposure_mut(owner)
        .revealed
        .insert(top);
    let mut placed = [top];
    let definition = game.state[top].definition_id;
    game.place_library_order(owner, &mut placed, LibraryEnd::BottomRandom);
    let library = game.state.zones.zone_objects(ZoneType::Library, owner);
    assert_ne!(placed[0], top);
    assert_eq!(placed[0], library[0]);
    assert_eq!(
        game.state.players[owner.0]
            .known_library
            .public
            .get(&(library.len() - 1)),
        Some(&definition)
    );
}

/// Keep only the top `keep` cards of `owner`'s library.
fn trim_library(game: &mut Game, owner: PlayerId, keep: usize) {
    let rest: Vec<_> = game.library_from_top(owner).skip(keep).collect();
    for object in rest {
        game.move_object(object, ZoneType::Exile);
    }
}

fn appearance(game: &Game, object: ObjectId) -> ObjectId {
    game.state.object_of(game.state.card_id(object).unwrap())
}

#[test]
fn instruction_reveal_retires_on_a_shuffle_even_at_its_old_rank() {
    use crate::flow::decision::EffectFrame;
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    trim_library(&mut game, owner, 1);
    let top = game.library_from_top(owner).next().unwrap();
    game.run_frame(EffectFrame::new(
        owner,
        vec![Effect::RevealLibraryTop, Effect::ShuffleLibrary],
    ));
    let after = appearance(&game, top);
    assert_eq!(game.library_from_top(owner).next(), Some(after));
    assert_ne!(
        after, top,
        "a shuffled revealed card is a new object (CR 701.20d)"
    );
    assert!(game.state.library_top_exposure.is_none());
}

#[test]
fn instruction_reveals_end_with_their_instruction() {
    use crate::flow::decision::EffectFrame;
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    trim_library(&mut game, owner, 1);
    let top = game.library_from_top(owner).next().unwrap();
    game.run_frame(EffectFrame::new(owner, vec![Effect::RevealLibraryTop]));
    assert!(!game.has_instruction_reveals());
    assert!(game.state.library_top_exposure.is_none());
    game.shuffle_library(owner);
    assert_eq!(
        appearance(&game, top),
        top,
        "a later shuffle sees no reveal"
    );
}

#[test]
fn a_privately_seen_card_keeps_its_appearance_when_reordered() {
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    let top = game.library_from_top(owner).next().unwrap();
    let mut placed = [top];
    game.place_library_order(owner, &mut placed, LibraryEnd::BottomRandom);
    assert_eq!(placed, [top]);
    assert_eq!(
        game.state.zones.zone_objects(ZoneType::Library, owner)[0],
        top
    );
}

#[test]
fn a_revealed_card_shifted_by_another_placement_stays_revealed() {
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    let top = game.library_from_top(owner).next().unwrap();
    let buried = game.library_from_top(owner).nth(5).unwrap();
    game.reveal_in_library(&[top]);
    let mut placed = [buried];
    game.place_library_order(owner, &mut placed, LibraryEnd::Top);
    assert_eq!(placed, [buried]);
    assert_eq!(game.library_from_top(owner).nth(1), Some(top));
    assert!(game.was_revealed_in_library(owner, top));
}

#[test]
fn bottom_placement_retires_revealed_cards_by_where_the_whole_operation_leaves_them() {
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    let library = |game: &Game| {
        game.state
            .zones
            .zone_objects(ZoneType::Library, owner)
            .to_vec()
    };
    let (lowest, second) = (library(&game)[0], library(&game)[1]);
    game.reveal_in_library(&[lowest, second]);

    // Put back in their order: each is placed, neither moves.
    let mut same = [second, lowest];
    game.place_library_order(owner, &mut same, LibraryEnd::Bottom);
    assert_eq!(same, [second, lowest]);
    assert_eq!(library(&game)[..2], [lowest, second]);

    // Swapped: both are reordered.
    let mut swapped = [lowest, second];
    game.place_library_order(owner, &mut swapped, LibraryEnd::Bottom);
    assert_ne!(swapped[0], lowest);
    assert_ne!(swapped[1], second);
    assert_eq!(library(&game)[..2], [swapped[1], swapped[0]]);
    assert_eq!(game.state.card_id(swapped[0]), game.state.card_id(lowest));

    // Placed first at the bottom, then pushed up by the next placement.
    let top = game.library_from_top(owner).next().unwrap();
    let bottom = library(&game)[0];
    game.reveal_in_library(&[bottom]);
    let mut pushed = [bottom, top];
    game.place_library_order(owner, &mut pushed, LibraryEnd::Bottom);
    assert_ne!(pushed[0], bottom);
    assert_eq!(library(&game)[..2], [top, pushed[0]]);
}

#[test]
fn a_replacement_shuffle_retires_a_card_revealed_earlier_in_the_instruction() {
    use crate::{
        flow::decision::EffectFrame,
        state::card::{GraveyardMover, ReplacementEffect, ReplacementZone},
    };
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    let find = |game: &Game, name: &str| {
        game.library_from_top(owner)
            .find(|object| game.state[*object].name == name)
            .unwrap()
    };
    let (ogre, mountain) = (find(&game, "Gray Ogre"), find(&game, "Mountain"));
    for object in [ogre, mountain] {
        game.state
            .zones
            .reposition(ZoneType::Library, owner, object, usize::MAX);
    }
    game.state[ogre]
        .replacement_effects
        .push(ReplacementEffect::GraveyardInstead {
            what: GraveyardMover::This,
            to: ReplacementZone::OwnerLibrary {
                end: None,
                reveal: true,
            },
        });
    game.run_frame(EffectFrame::new(
        owner,
        vec![Effect::RevealUntil {
            predicate: Box::new(CardPredicate::creature()),
            count: crate::state::ability::EffectValue::Fixed(1),
            effects: vec![Effect::move_to(
                ObjectSelector::Selected,
                ZoneType::Graveyard,
            )],
        }],
    ));
    let after = appearance(&game, mountain);
    assert_eq!(game.state.zones.zone_of(after), Some(ZoneType::Library));
    assert_ne!(
        after, mountain,
        "the passed card was revealed when shuffled"
    );
    assert_eq!(
        game.state.zones.zone_of(appearance(&game, ogre)),
        Some(ZoneType::Library)
    );
}

#[test]
fn random_bottom_arrivals_take_the_bottom_in_one_hidden_order() {
    let player = PlayerId(1);
    let (mut root, _, _) = fixture(player);
    let hand = root
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .to_vec();
    assert!(hand.len() > 1);
    let cards: std::collections::BTreeSet<_> = hand
        .iter()
        .map(|object| root.state.card_id(*object).unwrap())
        .collect();
    stack(
        &mut root,
        Entry::Triggered,
        player,
        vec![Effect::put_in_library(
            ObjectSelector::Zone(ZoneType::Hand),
            LibraryEnd::BottomRandom,
        )],
        Vec::new(),
        Vec::new(),
    );
    let mut fork = root.clone();
    for game in [&mut root, &mut fork] {
        game.resolve_top_of_stack();
    }
    let library = root.state.zones.zone_objects(ZoneType::Library, player);
    assert_eq!(
        library,
        fork.state.zones.zone_objects(ZoneType::Library, player)
    );
    let bottom: std::collections::BTreeSet<_> = library
        .iter()
        .take(hand.len())
        .map(|object| root.state.card_id(*object).unwrap())
        .collect();
    assert_eq!(bottom, cards, "the arrivals take the bottom together");
    assert!(
        root.state.players[player.0].known_library.is_empty(),
        "nobody learns a random order"
    );
}

fn shuffle_and_place_selected(game: &mut Game, owner: PlayerId, selected: ObjectId, reveal: bool) {
    use crate::flow::decision::EffectFrame;
    let reveal = reveal.then_some(Effect::Reveal {
        what: ObjectSelector::Selected,
    });
    let place = Effect::shuffle_and_place(ObjectSelector::Selected, LibraryEnd::Top);
    let mut frame = EffectFrame::new(owner, reveal.into_iter().chain([place]).collect());
    frame.selected = vec![selected];
    game.run_frame(frame);
}

#[test]
fn cr_701_24b_shuffle_and_place_shuffles_only_the_other_cards() {
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    trim_library(&mut game, owner, 8);
    let chosen = game.library_from_top(owner).nth(4).unwrap();
    let cards = |game: &Game| -> Vec<_> {
        game.library_from_top(owner)
            .map(|object| game.state.card_id(object).unwrap())
            .collect()
    };
    // The same seed shuffling a library of only the other seven cards.
    let mut direct = game.clone();
    direct.move_object(chosen, ZoneType::Exile);
    direct.shuffle_library(owner);

    shuffle_and_place_selected(&mut game, owner, chosen, false);
    let after = cards(&game);
    assert_eq!(after[0], game.state.card_id(chosen).unwrap());
    assert_eq!(after[1..], cards(&direct));
    assert_eq!(
        game.library_from_top(owner).next(),
        Some(chosen),
        "an unrevealed card keeps its appearance"
    );
}

#[test]
fn cr_701_24b_shuffle_and_place_retires_the_shuffled_reveals_and_a_moved_selection() {
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    trim_library(&mut game, owner, 8);
    let top = game.library_from_top(owner).next().unwrap();
    let buried = game.library_from_top(owner).nth(4).unwrap();

    // Selecting the card already on top: it never moves, so it stays the
    // same object; the shuffled card revealed earlier is a new one.
    let mut stays = game.clone();
    stays.reveal_in_library(&[buried]);
    shuffle_and_place_selected(&mut stays, owner, top, true);
    assert_eq!(stays.library_from_top(owner).next(), Some(top));
    assert_ne!(appearance(&stays, buried), buried);
    assert!(stays.state.library_top_exposure.is_none());

    // A revealed buried card placed on top changed rank, as did the
    // shuffled top card revealed earlier (CR 701.20d).
    game.reveal_in_library(&[top]);
    shuffle_and_place_selected(&mut game, owner, buried, true);
    let placed = appearance(&game, buried);
    assert_eq!(game.library_from_top(owner).next(), Some(placed));
    assert_ne!(placed, buried);
    assert_ne!(appearance(&game, top), top);
    assert!(game.state.library_order_pins[owner.0].contains(&placed));
}

#[test]
fn cr_701_24b_shuffle_and_place_without_a_selection_shuffles_everything() {
    use crate::flow::decision::EffectFrame;
    let owner = PlayerId(0);
    let (mut game, _, _) = fixture(owner);
    let mut direct = game.clone();
    direct.shuffle_library(owner);
    game.run_frame(EffectFrame::new(
        owner,
        vec![Effect::shuffle_and_place(
            ObjectSelector::Selected,
            LibraryEnd::Top,
        )],
    ));
    assert_eq!(
        game.library_from_top(owner).collect::<Vec<_>>(),
        direct.library_from_top(owner).collect::<Vec<_>>()
    );
}

/// CR 702.179d: the speed trigger belongs to the player, triggers once per
/// turn, and its intervening "if" rechecks on resolution.
#[test]
fn speed_trigger_has_no_source_and_fires_once_per_turn() {
    let active = PlayerId(0);
    let (mut game, _, _) = fixture(active);
    assert_eq!(game.active_player(), active);
    game.set_player_speed(active, 1);
    game.change_life(PlayerId(1), -1);
    game.process_game_events();
    assert_eq!(game.state.pending_triggers.len(), 1);
    let pending = &game.state.pending_triggers[0];
    assert_eq!(
        (pending.source_identity, pending.controller),
        (None, active)
    );
    assert!(game.state.turn.history[active.0].speed_trigger_fired);
    // A second loss the same turn does not trigger again.
    game.change_life(PlayerId(1), -1);
    game.process_game_events();
    assert_eq!(game.state.pending_triggers.len(), 1);
    // The active player's own life loss never triggers it.
    game.change_life(active, -1);
    game.process_game_events();
    assert_eq!(game.state.pending_triggers.len(), 1);
    let _ = game.flush_triggers();
    assert_eq!(game.state.stack_objects.len(), 1);
    let json = serde_json::to_value(&game.state.stack_objects[0]).unwrap();
    assert!(json.get("source_card").is_none());
    game.resolve_top_of_stack();
    assert_eq!(game.state.players[active.0].speed, 2);
}

#[test]
fn speed_trigger_needs_speed_below_four() {
    let active = PlayerId(0);
    for speed in [0, 4] {
        let (mut game, _, _) = fixture(active);
        game.set_player_speed(active, speed);
        game.change_life(PlayerId(1), -1);
        game.process_game_events();
        assert!(game.state.pending_triggers.is_empty(), "speed {speed}");
    }
}

/// CR 702.179d + 114: "target triggered ability" can target the source-less
/// speed trigger unless the spec restricts the ability's source.
#[test]
fn unrestricted_ability_target_admits_the_source_less_speed_trigger() {
    use crate::state::ability::{AbilityTarget, TargetSpec};
    use crate::state::target::Target;
    let active = PlayerId(0);
    let (mut game, _, _) = fixture(active);
    game.set_player_speed(active, 1);
    game.change_life(PlayerId(1), -1);
    game.process_game_events();
    let _ = game.flush_triggers();
    let id = game.state.stack_objects[0].id();
    assert!(game.state.stack_objects[0].source_object().is_none());
    let spec = TargetSpec {
        abilities: Some(AbilityTarget::default()),
        ..Default::default()
    };
    let opponent = game.face_targeting_source(PlayerId(1), &Default::default());
    assert!(game.target_is_legal(Target::StackAbility(id), &spec, &opponent, Asker::Rules));
}

#[test]
fn zone_of_library_search_counts_only_the_controllers_own_library() {
    use crate::{
        flow::decision::{EffectFrame, ResolutionTarget},
        state::{ability::PlayerSelector, player::GameSetup},
    };
    let search = |game: &mut Game, who: PlayerSelector, target: Option<PlayerId>| {
        let mut frame = EffectFrame::new(
            PlayerId(0),
            vec![Effect::SelectObjects {
                may: false,
                distinct_names: false,
                random: false,
                from: ObjectSelector::ZoneOf {
                    player: who,
                    zone: ZoneType::Library,
                },
                predicate: Box::new(CardPredicate::default()),
                max_total_mana_value: None,
                slots: Vec::new(),
                max_mana_value: None,
                exact_mana_value: None,
                min: 0,
                max: 1.into(),
                effects: vec![Effect::exile(ObjectSelector::Selected)],
                if_declined: vec![],
                slot_per_color: false,
            }],
        );
        if let Some(player) = target {
            frame.targets.push(ResolutionTarget {
                target: Target::Player(player),
                requirement: 0,
                legal: true,
                division: 0,
            });
        }
        game.run_frame(frame);
        let suspended = game.state.suspended_decision.is_some();
        if suspended {
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            checked_command(
                game,
                Action::Decline {
                    player: PlayerId(0),
                },
            );
        }
        let searched = game
            .state
            .events
            .iter()
            .filter(|event| matches!(event, GameEvent::LibrarySearched { .. }))
            .count();
        (searched, suspended)
    };
    let fresh = || {
        let setup = GameSetup::from(vec![
            PlayerConfig::new("a", BTreeMap::from([("Mountain".into(), 20)])),
            PlayerConfig::new("b", BTreeMap::from([("Island".into(), 20)])),
        ]);
        let mut game = Game::new(setup, 7, false);
        game.keep_opening_hands();
        game
    };
    let target = |who: PlayerId| (PlayerSelector::target(TargetSpec::player()), Some(who));

    let mut game = fresh();
    let (selector, who) = target(PlayerId(0));
    let (searched, suspended) = search(&mut game, selector, who);
    assert!(suspended, "yourself: the library offers cards");
    assert_eq!(searched, 1, "searching your own library is a search");

    let mut game = fresh();
    let (selector, who) = target(PlayerId(1));
    let (searched, suspended) = search(&mut game, selector, who);
    assert!(suspended, "an opponent's library offers cards");
    assert_eq!(searched, 0, "Bribery-style looks are not searches");

    let mut game = fresh();
    let (searched, suspended) = search(&mut game, PlayerSelector::EachPlayer, None);
    assert!(!suspended, "a multi-player selection selects no cards");
    assert_eq!(searched, 0);
}

fn mill_modifiers_on_opponents_ogre(
    game: &mut Game,
    ogre: PermanentId,
    modifiers: &[(i32, i32)],
    exile_instead: bool,
) {
    use crate::state::{
        ability::Actor,
        card::{GraveyardMover, ReplacementEffect, ReplacementZone},
    };
    let object = game.permanent_object(ogre).unwrap();
    for &(multiplier, additional) in modifiers {
        game.state[object]
            .replacement_effects
            .push(ReplacementEffect::ModifyMill {
                who: Actor::You,
                multiplier,
                additional,
            });
    }
    if exile_instead {
        game.state[object]
            .replacement_effects
            .push(ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::all_cards(CardPredicate::default()),
                to: ReplacementZone::Exile,
            });
    }
    game.process_game_events();
}

#[test]
fn each_player_mill_orders_one_seat_and_names_no_card_until_all_orders_finish() {
    use super::EffectFrame;
    use crate::state::ability::PlayerSelector;

    let you = PlayerId(0);
    let opponent = PlayerId(1);
    let zone = |game: &Game, zone, player| game.state.zones.zone_objects(zone, player).len();
    let (mut root, ogre, _) = fixture(you);
    mill_modifiers_on_opponents_ogre(&mut root, ogre, &[(2, 0), (1, 4)], true);
    root.run_frame(EffectFrame::new(
        you,
        vec![Effect::MillCards {
            player: PlayerSelector::EachPlayer,
            count: 2.into(),
        }],
    ));
    // The seat with competing modifiers chooses; the other seat's exile
    // replacement has not run, so no card has moved anywhere.
    let Some(suspended) = root.state.suspended_decision.as_ref() else {
        panic!("competing mill modifiers must prompt");
    };
    assert!(matches!(
        &suspended.decision,
        crate::flow::decision::Decision::OrderReplacement { player, candidates }
            if *player == opponent && candidates.len() == 2
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let library = [you, opponent].map(|p| zone(&root, ZoneType::Library, p));
    for player in [you, opponent] {
        assert_eq!(zone(&root, ZoneType::Graveyard, player), 0);
        assert_eq!(zone(&root, ZoneType::Exile, player), 0);
    }
    root.determinize(you, 11).unwrap();

    let mut milled = std::collections::BTreeSet::new();
    for mode in 0..2 {
        let mut game = root.clone();
        checked_command(
            &mut game,
            Action::ChooseMode {
                player: opponent,
                mode,
            },
        );
        assert!(game.state.suspended_decision.is_none());
        // CR 616.1g: each expanded move still meets the exile replacement.
        assert_eq!(zone(&game, ZoneType::Exile, you), 2);
        assert_eq!(zone(&game, ZoneType::Library, you), library[0] - 2);
        let count = zone(&game, ZoneType::Exile, opponent);
        assert_eq!(zone(&game, ZoneType::Library, opponent), library[1] - count);
        for player in [you, opponent] {
            assert_eq!(zone(&game, ZoneType::Graveyard, player), 0);
        }
        milled.insert(count);
    }
    assert_eq!(milled, std::collections::BTreeSet::from([8, 12]));
}

#[test]
fn milled_cards_bind_this_way_and_a_zeroed_mill_stays_zero() {
    use super::EffectFrame;

    let you = PlayerId(1);
    let hand = |game: &Game| game.state.zones.zone_objects(ZoneType::Hand, you).len();
    let (mut root, ogre, _) = fixture(PlayerId(0));
    // The fixture's ogres sit on the other seat, which therefore mills.
    mill_modifiers_on_opponents_ogre(&mut root, ogre, &[(1, -2), (1, 4)], false);
    let before = hand(&root);
    root.run_frame(EffectFrame::new(
        you,
        vec![
            Effect::mill(2),
            Effect::return_to_hand(ObjectSelector::CardsThisWay),
        ],
    ));
    assert!(matches!(
        &root.state.suspended_decision.as_ref().unwrap().decision,
        crate::flow::decision::Decision::OrderReplacement { candidates, .. } if candidates.len() == 2
    ));
    root.publish_action_space(root.suspended_decision_action_space().unwrap());
    let mut returned = std::collections::BTreeSet::new();
    for mode in 0..2 {
        let mut game = root.clone();
        checked_command(&mut game, Action::ChooseMode { player: you, mode });
        assert!(game.state.suspended_decision.is_none());
        returned.insert(hand(&game) - before);
    }
    // -2 first leaves nothing for +4 to revive (CR 614.7); +4 first leaves 4.
    assert_eq!(returned, std::collections::BTreeSet::from([0, 4]));
}
