use super::*;
use crate::agent::action::Action;
use crate::state::ability::{InlineTrigger, TriggerCarrier};

fn resolution_env(card: &str, decision_memory: bool) -> Env {
    let mut env = Env::new(42, false, false).with_decision_memory(decision_memory);
    let deck = BTreeMap::from([(card.into(), 12), ("Mountain".into(), 28)]);
    env.reset(vec![
        PlayerConfig::new("a", deck.clone()),
        PlayerConfig::new("b", deck),
    ])
    .unwrap();
    env.game.as_mut().unwrap().keep_opening_hands();
    env
}

fn take_action(env: &mut Env, matches: impl Fn(&Action) -> bool) {
    let space = env.game.as_ref().unwrap().action_space().unwrap();
    let index = space
        .actions
        .iter()
        .position(matches)
        .unwrap_or_else(|| panic!("expected action in {space:?}"));
    env.step(index as i64).unwrap();
}

fn pass_priority_round(env: &mut Env) {
    for _ in 0..2 {
        take_action(env, |action| matches!(action, Action::PassPriority { .. }));
    }
}

fn keep_on_top(env: &mut Env) {
    take_action(env, |action| {
        matches!(
            action,
            Action::ScryCard {
                to_bottom: false,
                ..
            }
        )
    });
}

fn assert_scry_restore(mut env: Env, stack_len: usize, resume: impl Fn(&mut Env)) {
    let snapshot = env.snapshot().unwrap();
    let metadata = snapshot.metadata();
    assert_eq!(metadata.stack_len, stack_len);
    assert_eq!(metadata.action_kind, Some(ActionSpaceKind::Scry));
    let mut restored = snapshot.restore(RestoreOptions::exact(None)).unwrap();
    for branch in [&mut env, &mut restored] {
        assert_eq!(branch.state_digest().unwrap(), snapshot.state_digest());
        resume(branch);
    }
    assert_eq!(
        env.state_digest().unwrap(),
        restored.state_digest().unwrap()
    );
}

fn assert_resolving_ability_projection(
    env: &Env,
    id: crate::state::game_object::PublicId,
    stack_slot: usize,
) {
    use crate::{
        agent::{
            continuation::kind,
            observation::StackObjectKindData,
            observation_encoder::{object_coordinates, FactKind, ObservationEncoderConfig},
            observation_layout::{fact, relation, stack},
            observation_rows::InputRows,
        },
        cards::tokens::{name_value, TokenKind},
        state::stack_object::StackObject,
    };
    let game = env.game.as_ref().unwrap();
    let entry = game
        .state
        .stack_objects
        .iter()
        .rev()
        .nth(stack_slot)
        .unwrap();
    assert_eq!(entry.id(), id);
    let (stack_kind, frame_kind, stack_flag) = match entry {
        StackObject::ActivatedAbility(_) => (
            StackObjectKindData::ActivatedAbility,
            kind::ACTIVATED_ABILITY,
            stack::ACTIVATED_ABILITY,
        ),
        StackObject::TriggeredAbility(_) => (
            StackObjectKindData::TriggeredAbility,
            kind::TRIGGERED_ABILITY,
            stack::TRIGGERED_ABILITY,
        ),
        entry => panic!("expected an ability, got {entry:?}"),
    };
    let viewer = game.action_space().unwrap().player.unwrap();
    let obs = env.observation_for_player(viewer.0).unwrap();
    let opponent = env
        .observation_for_player(game.next_player(viewer).0)
        .unwrap();
    for obs in [&obs, &opponent] {
        assert_eq!(obs.stack_objects[stack_slot].stack_object_id, id.0 as i32);
        assert_eq!(obs.stack_objects[stack_slot].kind, stack_kind);
        assert_eq!(obs.continuation[stack_slot].kind, frame_kind);
    }
    let marker = (TokenKind::Text as u16, name_value("finish ability"));
    let (index, resolution, ordinal) = obs
        .continuation
        .iter()
        .enumerate()
        .find_map(|(i, frame)| {
            let ordinal = frame
                .effect_execution
                .iter()
                .position(|token| *token == marker)?;
            Some((i, frame, ordinal))
        })
        .expect("the resolution frame names its final step");
    assert_eq!(resolution.kind, kind::RESOLUTION);
    let reference = resolution
        .effect_execution_references
        .iter()
        .position(|reference| reference.object == Some(id.0 as i32))
        .expect("the final step references the resolving stack entry");

    let config = ObservationEncoderConfig::default();
    let rows = InputRows::read(&obs, &config).unwrap();
    assert_eq!(rows.row("stack", stack_slot)[stack_flag], 1.0);
    let objects = object_coordinates(&obs, config.layout.limits).unwrap();
    let frame = (index + 1) as f32;
    assert!(rows.rows("relations").iter().any(|row| {
        row[relation::FRAME] == frame
            && row[relation::KIND] == 10.0
            && row[relation::ORDINAL] == (reference + 1) as f32
            && row[relation::REFERENCE] == (objects[&(id.0 as i32)] + 1) as f32
    }));
    let detail = marker.1 as u32;
    assert!(rows.rows("facts").iter().any(|row| {
        row[fact::KIND] == FactKind::ContinuationProgram as u8 as f32
            && row[fact::ID_HIGH] == 0.0
            && row[fact::ID_HIGH + 1] == frame
            && row[fact::DETAIL_HIGH] == (detail >> 16) as f32
            && row[fact::DETAIL_HIGH + 1] == (detail & 65535) as f32
            && row[fact::VALUE] == f32::from(marker.0)
            && row[fact::VALUE + 1] == ordinal as f32
    }));
    crate::scene::tests::check_resolving_ability(
        game,
        stack_slot,
        entry.source_definition_id().unwrap(),
    );
}

#[test]
fn cr_608_activated_ability_stays_visible_through_scry_and_exact_restore() {
    let mut env = resolution_env("Mazemind Tome", true);
    let game = env.game.as_mut().unwrap();
    let player = game.action_space().unwrap().player.unwrap();
    let opponent = game.next_player(player);
    let tome = game
        .scenario_force_battlefield(player, "Mazemind Tome", true)
        .unwrap();
    let source = game.observed_object_id(game.permanent_object(tome).unwrap());
    game.scenario_refresh_priority().unwrap();
    take_action(&mut env, |action| {
        matches!(action,
            Action::ActivateAbility { permanent, ability_index: 0, .. } if *permanent == tome
        )
    });
    let id = env.game.as_ref().unwrap().state.stack_objects[0].id();
    pass_priority_round(&mut env);
    let before = env.game.as_ref().unwrap().library_top_objects(player, 1);
    assert_scry_restore(env, 1, |branch| {
        assert_resolving_ability_projection(branch, id, 0);
        take_action(branch, |action| {
            matches!(action,
                Action::ScryCard { object, to_bottom: true, .. } if *object == before[0]
            )
        });
        let game = branch.game.as_ref().unwrap();
        assert!(game.state.stack_objects.is_empty());
        assert_ne!(game.library_top_objects(player, 1), before);
        assert_eq!(game.action_space().unwrap().kind, ActionSpaceKind::Priority);
        let observation = branch.observation_for_player(opponent.0).unwrap();
        let record = observation.decision_memory.iter().last().unwrap();
        assert_eq!(record.kind, "Scry");
        assert!(
            record.response.iter().any(|reference| {
                reference.appearance == Some(source.0)
                    && reference.name.as_deref() == Some("Mazemind Tome")
            }),
            "the committed scry must name its resolving source"
        );
    });
}

#[test]
fn cr_608_emperor_crocodile_state_trigger_waits_until_its_ability_finishes() {
    use crate::state::{
        ability::{Ability, Effect},
        stack_object::StackObject,
    };

    let mut env = resolution_env("Emperor Crocodile", false);
    let game = env.game.as_mut().unwrap();
    let player = game.action_space().unwrap().player.unwrap();
    let crocodile = game
        .scenario_force_battlefield(player, "Emperor Crocodile", true)
        .unwrap();
    let source = game.permanent_object(crocodile).unwrap();
    let Ability::Triggered { program, .. } = &mut game.state[source].abilities[0];
    // Keep the printed condition and identity. Scry lets the resolution
    // suspend, and leaves the condition true after the ability finishes.
    *program = vec![Effect::Scry { count: 1 }].into();
    game.collect_waiting_triggers();
    game.collect_waiting_triggers();
    assert_eq!(game.state.pending_triggers.len(), 1);
    assert!(game.flush_triggers().is_none());
    let id = game.state.stack_objects[0].id();
    game.collect_waiting_triggers();
    assert!(game.state.pending_triggers.is_empty());
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    assert_scry_restore(env, 1, |branch| {
        let game = branch.game.as_mut().unwrap();
        assert!(matches!(
            game.state.stack_objects.as_slice(),
            [StackObject::TriggeredAbility(trigger)] if trigger.id == id
                && trigger.source_ref() == Some(source) && trigger.inline.is_none()
        ));
        game.collect_waiting_triggers();
        assert!(game.state.pending_triggers.is_empty());
        keep_on_top(branch);
        let game = branch.game.as_ref().unwrap();
        assert!(matches!(
            game.state.stack_objects.as_slice(),
            [StackObject::TriggeredAbility(trigger)] if trigger.id != id
                && trigger.source_ref() == Some(source)
        ));
        assert!(game.state.pending_triggers.is_empty());
    });
}

#[test]
fn cr_608_nested_cast_targets_the_resolving_trigger_before_its_final_step() {
    use crate::{
        flow::{
            event::GameEvent,
            trigger::{PendingTrigger, TriggerId},
        },
        state::{
            ability::{CastFrom, CastWindow, Effect, ObjectSelector},
            binding::{ObjectBinding, ZoneSelection},
            game_object::{AbilitySource, Target},
            stack_object::StackObject,
            zone::ZoneType,
        },
    };

    let mut env = resolution_env("Sublime Epiphany", false);
    let game = env.game.as_mut().unwrap();
    let player = game.action_space().unwrap().player.unwrap();
    let source = game
        .scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    let source = game.permanent_object(source).unwrap();
    game.scenario_force_card_in_hand(player, "Sublime Epiphany")
        .unwrap();
    let opponent = game.next_player(player);
    let remembered = game.state.zones.zone_objects(ZoneType::Hand, opponent)[0];
    let mut known_to = [false; 2];
    known_to[opponent.0] = true;
    // Pause both in the nested cast and after it, with the spell on top.
    game.state.pending_triggers.push(PendingTrigger {
        remembered: vec![ObjectBinding {
            object: remembered,
            selection: Some(ZoneSelection {
                owner: opponent,
                zone: ZoneType::Hand,
                predicate: Default::default(),
            }),
            known_to,
        }],
        inline: Some(Box::new(InlineTrigger::new(
            TriggerCarrier::Delayed,
            vec![
                Effect::MayCast(Box::new(CastWindow::new(CastFrom::Hand).free())),
                Effect::Scry { count: 1 },
                Effect::exile(ObjectSelector::Remembered),
            ],
        ))),
        ..PendingTrigger::new(
            TriggerId(0),
            player,
            AbilitySource::new(source, Some(source)),
            0,
        )
    });
    assert!(game.flush_triggers().is_none());
    let id = game.state.stack_objects[0].id();
    game.resolve_top_of_stack();
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    let spell = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find_map(|action| match action {
            Action::SelectCard { object, .. } if game.state[*object].name == "Sublime Epiphany" => {
                Some(*object)
            }
            _ => None,
        })
        .expect("Sublime Epiphany can target the resolving trigger");
    let card = game.state.card_of(spell).unwrap();
    take_action(
        &mut env,
        |action| matches!(action, Action::SelectCard { object, .. } if *object == spell),
    );
    let game = env.game.as_ref().unwrap();
    let [StackObject::TriggeredAbility(trigger), StackObject::Spell(announced)] =
        game.state.stack_objects.as_slice()
    else {
        panic!("the trigger stays on the stack during the cast");
    };
    assert_eq!(announced.object, game.state.object_of(card));
    let caller = game
        .state
        .cast_caller
        .as_ref()
        .expect("the cast saves its caller");
    assert_eq!(trigger.remembered, caller.frame.remembered);
    assert_eq!(trigger.remembered[0].object, remembered);
    assert_resolving_ability_projection(&env, id, 1);

    let (sampled, subject) = (0..4)
        .find_map(|seed| {
            let mut branch = game.clone();
            branch.determinize(player, seed).unwrap();
            let [StackObject::TriggeredAbility(trigger), StackObject::Spell(_)] =
                branch.state.stack_objects.as_slice()
            else {
                panic!("the sampled occurrence stays on the stack");
            };
            let subject = trigger.remembered[0].object;
            (subject != remembered).then_some((branch, subject))
        })
        .expect("one sampled world assigns a different hidden witness");
    assert_eq!(
        sampled.state.cast_caller.as_ref().unwrap().frame.remembered[0].object,
        subject
    );
    assert!(sampled
        .state
        .zones
        .contains(subject, ZoneType::Hand, opponent));

    take_action(&mut env, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    take_action(&mut env, |action| matches!(action, Action::Decline { .. }));
    take_action(
        &mut env,
        |action| matches!(action, Action::ChooseTarget { target: Target::StackAbility(target), .. } if *target == id),
    );
    assert_scry_restore(env, 2, |branch| {
        assert_resolving_ability_projection(branch, id, 1);
        keep_on_top(branch);
        let game = branch.game.as_ref().unwrap();
        let [StackObject::Spell(counter)] = game.state.stack_objects.as_slice() else {
            panic!("only the nested spell remains");
        };
        assert_eq!(counter.answers.chosen, [Target::StackAbility(id)]);
        let counter = counter.object;
        assert_eq!(
            game.state
                .zones
                .zone_of(game.state.zones.successor(remembered).unwrap()),
            Some(ZoneType::Exile)
        );
        pass_priority_round(branch);
        let game = branch.game.as_ref().unwrap();
        assert!(game.state.stack_objects.is_empty());
        assert!(game.state.events.iter().any(|event| matches!(
            event, GameEvent::SpellCountered { object_id, by: None } if *object_id == counter
        )));
        assert_eq!(
            game.state.zones.zone_of(game.state.object_of(card)),
            Some(ZoneType::Graveyard)
        );
    });
}
