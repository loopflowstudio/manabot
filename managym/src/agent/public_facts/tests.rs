use super::groups::{
    group_facts, PublicGroup, PublicGroupError, PublicGroupKind, PublicGroupSlice,
};
use super::*;
use crate::agent::observation_encoder::ObservationEncodeError;
use crate::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        game_object::Target,
        player::{DecklistMode, GameSetup, PlayerConfig},
        zone::ZoneType,
    },
};

fn ready_game(skip_trivial: bool, decklists: DecklistMode) -> Game {
    let deck: std::collections::BTreeMap<String, usize> = [
        ("Mountain".into(), 12),
        ("Island".into(), 4),
        ("Forest".into(), 4),
        ("Hill Giant".into(), 4),
        ("Lightning Bolt".into(), 4),
        ("Gray Ogre".into(), 4),
        ("Shared Roots".into(), 4),
        ("Giant Koi".into(), 1),
        ("Impact Tremors".into(), 2),
        ("Uncharted Haven".into(), 1),
    ]
    .into();
    let mut setup: GameSetup = vec![
        PlayerConfig::new("first", deck.clone()),
        PlayerConfig::new("second", deck),
    ]
    .into();
    setup.decklists = decklists;
    let mut game = Game::new(setup, 7, false);
    game.keep_opening_hands();
    for player in [PlayerId(0), PlayerId(1)] {
        game.scenario_clear_hand(player);
        game.scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
    }
    game.state.turn.current_phase = 1;
    game.state.turn.current_step = 0;
    game.skip_trivial = skip_trivial;
    game.restart_priority_round();
    game.publish_action_space(game.priority_action_space(game.active_player()));
    game
}

fn choose(game: &mut Game, chooser: impl Fn(&Action) -> bool) {
    let action = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(chooser)
        .unwrap();
    game.step(action).unwrap();
}

fn pass(game: &mut Game) {
    choose(game, |action| matches!(action, Action::PassPriority { .. }));
}

fn board_at(log: &PublicFactLog, id: u32) -> &PublicBoard {
    log.boards_since(id).next().unwrap()
}

fn full_slice(game: &Game, viewer: PlayerId) -> PublicGroupSlice<'_> {
    game.public_groups(Some(0), viewer, Default::default())
        .unwrap()
}

fn stream(game: &Game) -> (&PublicFactLog, Vec<PublicGroup<'_>>) {
    let log = game.public_facts.as_deref().unwrap();
    (log, group_facts(log.facts_since(0)))
}

#[test]
fn public_facts_trigger_groups_follow_committed_order() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    for _ in 0..2 {
        game.scenario_force_battlefield(player, "Impact Tremors", true)
            .unwrap();
    }
    game.enable_public_facts();
    game.create_token("token.goblin_1_1_r", player).unwrap();
    game.tick().unwrap();
    let [first, second] = game.action_space().unwrap().actions.as_slice() else {
        panic!("expected a trigger order choice");
    };
    let offered_sources = [first, second].map(|action| {
        let Action::ChooseTrigger { trigger_id, .. } = action else {
            panic!("expected a trigger offer");
        };
        game.state
            .trigger_placement
            .as_ref()
            .unwrap()
            .remaining
            .iter()
            .find(|trigger| trigger.id == *trigger_id)
            .unwrap()
            .source_lki
            .as_ref()
            .unwrap()
            .presentation_id
            .0 as i32
    });
    let reversed = second.clone();
    choose(&mut game, |action| *action == reversed);
    game.tick().unwrap();
    let (log, groups) = stream(&game);
    let ordered: Vec<_> = groups
        .iter()
        .filter_map(|group| {
            let fact = group.fact;
            let PublicFactKind::TriggerPlaced { actor, ability } = fact.kind else {
                return None;
            };
            assert_eq!(actor, player);
            let before = board_at(log, group.boards.before);
            let stack = &board_at(log, group.boards.after).observation.stack_objects;
            assert_eq!(before.observation.stack_objects.len() + 1, stack.len());
            let subject = fact.roles[0].object.0 as i32;
            assert_eq!(ability.0 as i32, subject);
            assert_eq!(stack[0].stack_object_id, subject);
            stack[0].source_permanent_id
        })
        .collect();
    assert_eq!(ordered, [offered_sources[1], offered_sources[0]]);
    let slice = full_slice(&game, player);
    assert_eq!(slice.group_header.len(), 2);
    assert!(slice
        .group_header
        .iter()
        .all(|header| { header.0 == PublicGroupKind::Stack as i32 && header.6 == 0 }));
}

#[test]
fn public_facts_retarget_commits_only_the_final_target() {
    use crate::flow::decision::EffectFrame;
    use crate::state::stack_object::StackObject;

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let opponent = game.non_active_player();
    game.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    announce_bolt(&mut game, opponent);
    let StackObject::Spell(spell) = game.state.stack_objects.last().unwrap() else {
        panic!("expected Bolt")
    };
    let object = Target::StackSpell(spell.object);
    let spell_id = spell.id;
    game.enable_public_facts();
    let decision = game
        .next_retarget(player, object, Vec::new(), false)
        .unwrap();
    game.continue_resolution(EffectFrame::new(player, Vec::new()), Some(decision));
    game.tick().unwrap();
    assert!(stream(&game).1.is_empty());
    choose(
        &mut game,
        |action| matches!(action, Action::ChooseTarget { target: Target::Player(target), .. } if *target == player),
    );
    let (log, groups) = stream(&game);
    let [group] = groups.as_slice() else {
        panic!("expected one target commit")
    };
    assert!(matches!(
        group.fact.kind,
        PublicFactKind::Choice {
            choice: PublicChoice::TargetsChosen,
            ..
        }
    ));
    let target_id = game.state.players[player.0].id;
    assert_eq!(
        group.fact.roles,
        [
            RoleBinding::new(spell_id, PublicRole::Subject, 0),
            RoleBinding::new(target_id, PublicRole::Target, 0),
        ]
    );
    let board = board_at(log, group.boards.after);
    assert_eq!(
        board.observation.stack_objects.last().unwrap().targets[0].player_id,
        Some(target_id.0 as i32)
    );
}

#[test]
fn public_facts_off_board_activation_uses_only_a_visible_source() {
    let mut root = ready_game(false, DecklistMode::Closed);
    let player = root.active_player();
    root.scenario_force_card_in_hand(player, "Giant Koi")
        .unwrap();
    let object = root.state.zones.zone_objects(ZoneType::Hand, player)[0];
    let printing = root.state[object].definition_id.0 as i32;
    root.state
        .mana_pool_mut(player)
        .add(&crate::state::mana::Mana::parse("2"), None);
    for discard_source in [false, true] {
        let mut game = root.clone();
        game.state[object].activated_abilities[0].discard_source = discard_source;
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        choose(
            &mut game,
            |action| matches!(action, Action::ActivateCardAbility { object: chosen, .. } if *chosen == object),
        );
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one activation")
        };
        assert_eq!(
            full_slice(&game, player).group_header[0].0,
            PublicGroupKind::Stack as i32
        );
        let stack = &board_at(log, group.boards.after).observation.stack_objects[0];
        assert_eq!(
            stack.source_card_registry_key,
            if discard_source { printing } else { -1 }
        );
        assert_eq!(stack.source_permanent_id.is_some(), discard_source);
        assert_eq!(stack.ability_index, discard_source.then_some(0));
    }
}

#[test]
fn public_facts_turn_face_up_binds_the_revealed_permanent() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.scenario_force_card_in_hand(player, "Gray Ogre")
        .unwrap();
    let card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
    let printing = game.state[card].definition_id;
    let manifest = game.manifest(card, player);
    game.state
        .mana_pool_mut(player)
        .add(&crate::state::mana::Mana::parse("2R"), None);
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    choose(
        &mut game,
        |action| matches!(action, Action::TurnFaceUp { object, .. } if *object == manifest),
    );
    if game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .any(|action| matches!(action, Action::PayCost { .. }))
    {
        choose(&mut game, |action| matches!(action, Action::PayCost { .. }));
    }
    let (log, groups) = stream(&game);
    let [group] = groups.as_slice() else {
        panic!("expected one face-up commit")
    };
    assert!(matches!(
        group.fact.kind,
        PublicFactKind::Choice {
            choice: PublicChoice::TurnedFaceUp,
            amount: 3,
            ..
        }
    ));
    let role = group.fact.roles[0];
    assert_eq!(role.role, PublicRole::Subject);
    let before = board_at(log, group.boards.before);
    let after = board_at(log, group.boards.after);
    assert_eq!(before.definition(role.object), Some(None));
    assert_eq!(after.definition(role.object), Some(Some(printing)));
    let slice = full_slice(&game, player);
    assert!(slice.group_roles[0].0 > 0);
}

#[test]
fn public_facts_land_entry_choice_commits_on_the_final_board() {
    let mut root = ready_game(false, DecklistMode::Closed);
    let player = root.active_player();
    root.scenario_force_card_in_hand(player, "Uncharted Haven")
        .unwrap();
    root.scenario_refresh_priority().unwrap();
    root.enable_public_facts();
    choose(&mut root, |action| {
        matches!(action, Action::PlayLand { .. })
    });
    assert!(stream(&root).1.is_empty());
    let boards = [0, 1].map(|index| {
        let mut game = root.fork_with_public_facts();
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == index),
        );
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one land play")
        };
        let slice = full_slice(&game, player);
        assert_eq!(slice.group_header[0].0, PublicGroupKind::PlayLand as i32);
        let before = board_at(log, group.boards.before);
        let board = board_at(log, group.boards.after);
        assert_eq!(before.lands_played, 0);
        assert_eq!(board.lands_played, 1);
        let subject = group.fact.roles[0].object.0 as i32;
        let row = board
            .observation
            .agent_permanents
            .iter()
            .chain(&board.observation.opponent_permanents)
            .find(|row| row.id == subject || row.object_id == Some(subject))
            .unwrap();
        assert!(row.tapped);
        assert!(slice.group_roles[0].0 > 0);
        board.clone()
    });
    assert_ne!(boards[0], boards[1]);
}

#[test]
fn public_facts_departure_expires_effects_before_the_board_cut() {
    use crate::state::effect::{Affected, EffectDuration, Modification};

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let source = game
        .permanent_object(game.battlefield_permanents(player)[0])
        .unwrap();
    let target = game
        .permanent_object(game.battlefield_permanents(game.non_active_player())[0])
        .unwrap();
    let modification = Modification::ModifyPt {
        power: 1,
        toughness: 1,
    };
    game.record_continuous(
        None,
        None,
        player,
        [Affected::Object(source)],
        modification.clone(),
        EffectDuration::EndOfTurn,
    );
    game.record_continuous(
        None,
        Some(source),
        player,
        [Affected::Object(target)],
        modification.clone(),
        EffectDuration::WhileYouControlSource,
    );
    game.record_continuous(
        None,
        None,
        player,
        [Affected::Object(target)],
        modification,
        EffectDuration::EndOfTurn,
    );
    game.enable_public_facts();
    game.move_object(source, ZoneType::Graveyard);

    let (log, groups) = stream(&game);
    assert!(groups.is_empty());
    assert_eq!(log.boards.len, 1);
    let departure = log
        .facts_since(0)
        .find(|fact| {
            matches!(
                fact.kind,
                PublicFactKind::Changed {
                    event: EventKind::CardMoved,
                    ..
                }
            )
        })
        .unwrap();
    assert!(departure.boards.is_none());
    assert_eq!(
        board_at(log, 0)
            .observation
            .shared_effects
            .as_ref()
            .unwrap()
            .len(),
        3
    );
    game.tick().unwrap();
    pass(&mut game);
    let (log, groups) = stream(&game);
    let next = groups.last().unwrap().boards.after;
    let after = board_at(log, next);
    let remaining = after.observation.shared_effects.as_ref().unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].members[0].order, 0);
    packed_groups(&game, player);
}

#[test]
fn public_facts_reveals_export_only_the_printing() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let object = game.library_top_objects(player, 1)[0];
    let definition = game.state[object].definition_id;
    game.enable_public_facts();
    game.reveal_object_to_hand(object, player, Default::default());
    let (_, groups) = stream(&game);
    assert!(groups[0].fact.roles.is_empty());
    let slice = full_slice(&game, player);
    let header = slice.group_header[0];
    assert_eq!(header.0, PublicGroupKind::Choice as i32);
    assert_eq!(header.6, PublicChoice::Revealed as u32);
    assert_eq!(header.9, definition.0 + 1);
    assert!(slice
        .boards
        .iter()
        .all(|board| board.agent_cards.is_empty()));
}

#[test]
fn public_facts_fixed_modes_commit_even_without_a_board_change() {
    use crate::{flow::decision::EffectFrame, state::ability::Effect};

    let mut root = ready_game(false, DecklistMode::Closed);
    let player = root.active_player();
    root.enable_public_facts();
    root.run_frame(EffectFrame::new(
        player,
        vec![Effect::Modal {
            modes: vec![vec![], vec![]],
        }],
    ));
    root.tick().unwrap();
    for mode in [0, 1] {
        let mut game = root.fork_with_public_facts();
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseMode { mode: choice, .. } if *choice == mode),
        );
        let (_, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one mode commit")
        };
        assert!(matches!(group.fact.kind, PublicFactKind::Choice {
            choice: PublicChoice::ModeChosen, amount, ..
        } if amount == mode as u32));
        assert_eq!(group.boards.before, group.boards.after);
    }
}

#[test]
fn public_facts_card_name_uses_the_public_row_and_ignores_navigation() {
    use crate::{
        flow::decision::{EffectFrame, ResolutionTarget},
        state::ability::Effect,
    };

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let target = game.non_active_player();
    game.enable_public_facts();
    let mut frame = EffectFrame::new(
        player,
        vec![Effect::NameAndExileFromTargetPlayer { count: 1 }],
    );
    frame.targets.push(ResolutionTarget {
        share: 0,
        target: Target::Player(target),
        requirement: 0,
        legal: true,
        division: 0,
    });
    game.run_frame(frame);
    game.tick().unwrap();
    choose(&mut game, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    assert!(stream(&game).1.is_empty());
    let row = match &game.state.suspended_decision.as_ref().unwrap().decision {
        crate::flow::decision::Decision::NameCard { scope, .. } => scope.start,
        _ => panic!("expected naming"),
    };
    choose(&mut game, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
    let (_, groups) = stream(&game);
    assert!(matches!(groups[0].fact.kind, PublicFactKind::Choice {
        actor, choice: PublicChoice::CardNamed, amount, ..
    } if actor == player && amount as usize == row + 1));
}

#[test]
fn public_facts_passes_ignore_hidden_legality_and_dispatch() {
    let mut samples = Vec::new();
    for skip_trivial in [false, true] {
        for hand in ["Gray Ogre", "Lightning Bolt"] {
            let mut game = ready_game(skip_trivial, DecklistMode::Closed);
            let opponent = game.non_active_player();
            let active = game.active_player();
            game.scenario_force_card_in_hand(opponent, hand).unwrap();
            assert_eq!(
                game.priority_action_space(opponent)
                    .actions
                    .iter()
                    .any(|a| matches!(a, Action::CastSpell { .. })),
                hand == "Lightning Bolt",
            );
            // Stop at both ends of the tested exchange, even in the
            // trivial-eliding games. Only the opponent's pass can elide.
            game.state.players[active.0].mana_pool = crate::state::mana::Mana::parse("R").into();
            game.scenario_force_card_in_hand(active, "Lightning Bolt")
                .unwrap();
            game.scenario_refresh_priority().unwrap();
            game.enable_public_facts();
            pass(&mut game);
            if game.action_space().unwrap().player == Some(opponent) {
                pass(&mut game);
            }
            // The active player gets priority at beginning of combat and
            // R has emptied. Compare exactly the first exchange and its board.
            let log = game.public_facts.unwrap();
            let facts: Vec<_> = log.facts_since(0).take(2).cloned().collect();
            assert_eq!(
                facts.iter().map(|fact| fact.kind).collect::<Vec<_>>(),
                [active, opponent].map(|actor| PublicFactKind::Passed(PublicPass {
                    actor,
                    step: StepKind::Main
                })),
            );
            assert_eq!(
                facts[0].boards.unwrap().after,
                facts[1].boards.unwrap().after
            );
            samples.push((facts, board_at(&log, 0).clone()));
        }
    }
    assert!(samples.iter().all(|sample| *sample == samples[0]));
}

#[test]
fn public_facts_projection_survives_resampling() {
    let mut root = ready_game(false, DecklistMode::Open);
    let viewer = root.active_player();
    let opponent = root.non_active_player();
    root.scenario_force_card_in_hand(opponent, "Lightning Bolt")
        .unwrap();
    root.scenario_force_card_in_hand(opponent, "Gray Ogre")
        .unwrap();
    let private = Observation::for_player(&root, opponent);
    let public = Observation::public(&root);
    assert_eq!(public.agent.player_index, 0);
    assert_eq!(public.opponent.player_index, 1);
    assert!(public.agent_cards.is_empty() && public.opponent_cards.is_empty());
    assert!(public.action_space.actions.is_empty());
    assert!(public.continuation.is_empty());
    assert!(public.agent.unseen_counts.is_none() && public.opponent.unseen_counts.is_none());

    let mut changed_hand = false;
    for seed in 0..8 {
        let mut sampled = root.clone();
        sampled.determinize(viewer, seed).unwrap();
        changed_hand |=
            Observation::for_player(&sampled, opponent).agent_cards != private.agent_cards;
        assert_eq!(Observation::public(&sampled), Observation::public(&root));
        let actor = sampled.action_space().unwrap().player.unwrap();
        sampled.enable_public_facts();
        sampled.record_public_pass(actor);
        let mut same_actor = root.clone();
        same_actor.enable_public_facts();
        same_actor.record_public_pass(actor);
        assert_eq!(
            packed_groups(&sampled, viewer),
            packed_groups(&same_actor, viewer)
        );
    }
    assert!(
        changed_hand,
        "the control should change what the opponent sees"
    );

    root.state.disclosure = crate::state::player::DecklistDisclosure::Closed;
    let closed = Observation::public(&root);
    assert!(closed.agent.main_counts.is_none() && closed.opponent.main_counts.is_none());
    assert!(closed.agent.sideboard_counts.is_none() && closed.opponent.sideboard_counts.is_none());
}

#[test]
fn public_facts_pass_groups_cross_steps_and_preserve_cursors() {
    let mut game = ready_game(false, DecklistMode::Closed);
    game.enable_public_facts();
    let active = game.active_player();
    let other = game.non_active_player();

    pass(&mut game);
    let cut = game.public_facts.as_ref().unwrap().cursor();
    assert_eq!(cut, 1);
    pass(&mut game);
    pass(&mut game);
    let (log, groups) = stream(&game);
    let [group] = groups.as_slice() else {
        panic!("expected one pass run")
    };
    assert_eq!(group.fact.id, 0);
    assert_eq!(group.boards.after, 0);

    assert_eq!(
        group.passes,
        [
            PublicPass {
                actor: active,
                step: StepKind::Main
            },
            PublicPass {
                actor: other,
                step: StepKind::Main
            },
            PublicPass {
                actor: active,
                step: StepKind::BeginningOfCombat
            },
        ]
    );
    assert_eq!(log.last_decision_cursor[active.0], 2);
    assert_eq!(log.last_decision_cursor[other.0], 1);
    assert_eq!(
        log.facts_since(cut).map(|fact| fact.id).collect::<Vec<_>>(),
        [1, 2]
    );
    assert!(
        matches!(&group_facts(log.facts_since(cut))[..], [group] if group.fact.id == 1 && group.passes.len() == 2)
    );
    let suffix = game.public_groups(None, other, Default::default()).unwrap();
    assert_eq!(suffix.group_header[0].0, PublicGroupKind::PassRun as i32);
    assert_eq!(suffix.group_header[0].2, 3);
    assert_eq!(suffix.since, cut);
    assert_eq!(suffix.cursor, 3);
    assert_eq!(
        suffix.facts.iter().map(|fact| fact.id).collect::<Vec<_>>(),
        [1, 2]
    );
    assert_eq!(
        suffix.passes,
        [
            (StepKind::Main as i32, 0),
            (StepKind::BeginningOfCombat as i32, 1)
        ]
    );
    assert!(game.clone().public_facts.is_none());
    let mut fork = game.fork_with_public_facts();
    pass(&mut fork);
    assert!(fork.public_facts.as_ref().unwrap().cursor() > 3);
    assert_eq!(log.cursor(), 3);
    let mut snapshot = game.rollback_snapshot();
    pass(&mut game);
    std::mem::swap(&mut snapshot, &mut game);
    assert_eq!(game.public_facts.unwrap().cursor(), 3);
}

#[test]
fn public_facts_empty_slice_has_a_board_and_passes_split_on_public_changes() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.enable_public_facts();
    let slice = full_slice(&game, player);
    assert_eq!(slice.board_ids, [0]);
    assert_eq!(slice.boards.len(), 1);
    assert!(slice.group_header.is_empty());

    game.record_public_pass(player);
    game.change_life(player, -1);
    game.record_public_pass(game.non_active_player());
    let turn = game.state.turn.turn_number;
    game.state.turn.turn_number += 1;
    game.record_public_pass(player);
    let (log, groups) = stream(&game);
    assert_eq!(groups.len(), 3);
    assert!(groups.iter().all(|group| group.passes.len() == 1));
    assert_eq!(
        groups.iter().map(|group| group.closed).collect::<Vec<_>>(),
        [true, true, false]
    );
    let slice = full_slice(&game, player);
    assert_eq!(
        slice
            .group_header
            .iter()
            .map(|header| header.5)
            .collect::<Vec<_>>(),
        [turn, turn, turn + 1],
    );
    let second_pass = groups[1].fact.id;
    let third_pass = groups[2].fact.id;
    let suffix = game
        .public_groups(Some(second_pass), player, Default::default())
        .unwrap();
    assert_eq!(suffix.board_ids, [1, 2]);
    assert_eq!(
        suffix.group_positions,
        [
            (second_pass, second_pass, 0, 0),
            (third_pass, third_pass, 1, 1)
        ]
    );
    let end = game
        .public_groups(Some(log.cursor()), player, Default::default())
        .unwrap();
    assert_eq!(end.board_ids, [groups.last().unwrap().boards.after]);
    assert!(end.group_header.is_empty());
}

#[test]
fn public_facts_a_turn_fact_closes_the_open_tail_without_a_new_board() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.enable_public_facts();
    game.record_public_pass(player);
    assert!(!stream(&game).1[0].closed);
    game.emit_observation_event(GameEvent::TurnStarted {
        player: game.non_active_player(),
        turn_number: game.state.turn.turn_number + 1,
    });
    let (log, groups) = stream(&game);
    assert!(groups[0].closed);
    assert_eq!(groups[0].last_fact, 0);
    assert_eq!(log.cursor(), 2);
    assert_eq!(log.boards.len, 1);
}

#[test]
fn public_facts_keeps_all_roles_when_the_packed_limit_is_exceeded() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let subject = game.state.players[player.0].id;
    game.enable_public_facts();
    game.record_public_commit(
        PublicFactKind::AttackersDeclared { actor: player },
        None,
        (0..33)
            .map(|ordinal| RoleBinding::new(subject, PublicRole::Target, ordinal))
            .collect(),
    );
    let log = game.public_facts.as_ref().unwrap();
    assert_eq!(group_facts(log.facts_since(0))[0].fact.roles.len(), 33);
    assert!(matches!(
        game.public_groups(Some(0), player, Default::default()),
        Err(PublicGroupError::Encode(ObservationEncodeError::Capacity {
            field: "group_roles",
            capacity: 32,
            actual: 33,
        }))
    ));
}

#[test]
fn public_facts_cast_board_has_spell_and_target_before_resolution() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let opponent = game.non_active_player();
    game.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    choose(&mut game, |action| {
        matches!(action, Action::CastSpell { .. })
    });
    assert_eq!(
        game.public_facts.as_ref().unwrap().cursor(),
        0,
        "announcement is private"
    );
    assert_eq!(
        game.action_space().unwrap().kind,
        ActionSpaceKind::ChooseTarget
    );
    choose(
        &mut game,
        |action| matches!(action, Action::ChooseTarget { target: Target::Player(p), .. } if *p == opponent),
    );
    if game.action_space().unwrap().kind != ActionSpaceKind::Priority {
        choose(&mut game, |action| {
            matches!(action, Action::TapForMana { .. } | Action::PayCost { .. })
        });
    }
    let (log, groups) = stream(&game);
    let [group] = groups.as_slice() else {
        panic!("expected one committed cast, got {groups:?}");
    };
    assert_eq!(
        full_slice(&game, player).group_header[0].0,
        PublicGroupKind::Stack as i32
    );
    assert_eq!(group.fact.id, 0);
    assert_eq!(
        group
            .fact
            .roles
            .iter()
            .map(|row| row.role)
            .collect::<Vec<_>>(),
        [PublicRole::Subject, PublicRole::Target, PublicRole::Paid]
    );
    let board = &board_at(log, group.boards.after).observation;
    let spell = &board.stack_objects[0];
    assert_eq!(
        spell.spell.as_ref().unwrap().characteristics.name,
        "Lightning Bolt"
    );
    assert_eq!(
        spell.targets[0].player_id,
        Some(game.state.players[opponent.0].id.0 as i32)
    );
    let permanents = if player.0 == 0 {
        &board.agent_permanents
    } else {
        &board.opponent_permanents
    };
    assert!(permanents[0].tapped);
    assert_eq!(game.state.players[opponent.0].life, 20);
}

#[test]
fn public_facts_now_shows_the_resolved_permanent() {
    use crate::state::player::ManaPayment;

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    for _ in 0..2 {
        game.scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
    }
    game.scenario_force_card_in_hand(player, "Gray Ogre")
        .unwrap();
    game.mana_payment[player.0] = ManaPayment::Auto;
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();

    choose(&mut game, |action| {
        matches!(action, Action::CastSpell { .. })
    });
    let announced = full_slice(&game, player);
    assert_eq!(announced.boards.len(), announced.board_ids.len());
    assert_eq!(announced.boards.len() - 1, announced.group_positions[0].3);
    let announced_ids = announced.board_ids;

    pass(&mut game);
    pass(&mut game);
    let resolved = full_slice(&game, player);
    assert!(!resolved.game_over);
    assert_eq!(resolved.board_ids, announced_ids);
    assert_eq!(resolved.boards.len(), resolved.board_ids.len() + 1);
    let committed = &resolved.boards[resolved.group_positions[0].3];
    let now = resolved.boards.last().unwrap();
    assert_eq!(committed.stack_objects.len(), 1);
    assert_eq!(committed.agent_permanents.len(), 3);
    assert!(now.stack_objects.is_empty());
    assert_eq!(now.agent_permanents.len(), 4);

    let empty = game
        .public_groups(Some(resolved.cursor), player, Default::default())
        .unwrap();
    assert!(empty.group_header.is_empty());
    assert!(empty.facts.is_empty());
    assert!(empty.board_ids.is_empty());
    assert_eq!(empty.boards.as_slice(), std::slice::from_ref(now));
    assert_eq!(
        empty.lands_played,
        [resolved.lands_played[resolved.boards.len() - 1]]
    );
}

#[test]
fn public_facts_now_reports_the_winner_and_closes_lethal_combat() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let attacker = game.active_player();
    let defender = game.non_active_player();
    game.scenario_force_battlefield(attacker, "Gray Ogre", true)
        .unwrap();
    game.scenario_set_life(defender, 2);
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();

    pass(&mut game);
    pass(&mut game);
    let combat = full_slice(&game, attacker);
    assert_eq!(combat.boards.len(), combat.board_ids.len() + 1);
    assert_eq!(
        combat.boards.last().unwrap().turn.step,
        StepKind::BeginningOfCombat
    );

    pass(&mut game);
    pass(&mut game);
    choose(&mut game, |action| {
        matches!(
            action,
            Action::DeclareAttacker {
                attack: Some(_),
                ..
            }
        )
    });
    for _ in 0..3 {
        pass(&mut game);
    }
    let live = full_slice(&game, attacker);
    assert!(!live.group_header.last().unwrap().10);

    let mut fork = game.fork_with_public_facts();
    pass(&mut fork);
    for viewer in [attacker, defender] {
        let finished = full_slice(&fork, viewer);
        assert!(finished.game_over);
        assert_eq!(finished.won, viewer == attacker);
        assert!(finished.group_header.last().unwrap().10);
        assert_eq!(finished.board_ids, live.board_ids);
        assert_eq!(finished.boards.len(), finished.board_ids.len() + 1);
        let now = finished.boards.last().unwrap();
        let loser = if viewer == attacker {
            &now.opponent
        } else {
            &now.agent
        };
        assert_eq!(loser.life, 0);
    }
    let original = full_slice(&game, defender);
    assert_eq!(original.boards.last().unwrap().agent.life, 2);
    assert!(!original.game_over);
    assert!(!original.group_header.last().unwrap().10);
}

fn shared_roots(findable: bool) -> (Vec<PublicFact>, PackedGroups) {
    let mut game = ready_game(true, DecklistMode::Closed);
    let player = game.active_player();
    let opponent = game.non_active_player();
    // Exchange the library's only candidate with a nonbasic card in hand.
    let mountains: Vec<_> = game
        .state
        .zones
        .zone_objects(ZoneType::Library, player)
        .iter()
        .copied()
        .filter(|&object| {
            matches!(
                game.state[object].name.as_str(),
                "Mountain" | "Island" | "Forest"
            )
        })
        .collect();
    for &mountain in &mountains {
        game.state.place_object(mountain, player, ZoneType::Hand);
    }
    game.scenario_force_card_in_hand(player, "Shared Roots")
        .unwrap();
    game.scenario_force_card_in_hand(player, "Gray Ogre")
        .unwrap();
    if findable {
        game.state
            .place_object(mountains[0], player, ZoneType::Library);
        game.scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
    }
    game.state.players[player.0].mana_pool = crate::state::mana::Mana::parse("1G").into();
    game.scenario_force_card_in_hand(opponent, "Lightning Bolt")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    let roots = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, player)
        .iter()
        .copied()
        .find(|&object| game.state[object].name == "Shared Roots")
        .unwrap();
    choose(
        &mut game,
        |action| matches!(action, Action::CastSpell { object, .. } if *object == roots),
    );
    assert_eq!(game.action_space().unwrap().player, Some(opponent));
    pass(&mut game);
    assert_eq!(
        game.action_space().unwrap().kind == ActionSpaceKind::LookAndSelect,
        findable
    );
    if findable {
        choose(&mut game, |action| matches!(action, Action::Decline { .. }));
    }
    let log = game.public_facts.as_ref().unwrap();
    assert_eq!(
        log.facts_since(0)
            .filter(|f| matches!(
                f.kind,
                PublicFactKind::Choice {
                    choice: PublicChoice::Searched,
                    ..
                }
            ))
            .count(),
        1,
    );
    (
        log.facts_since(0).cloned().collect(),
        packed_groups(&game, player),
    )
}

#[test]
fn public_facts_search_with_no_offer_and_decline_emit_the_same_stream() {
    assert_eq!(shared_roots(false), shared_roots(true));
}
#[derive(Debug, PartialEq, Eq)]
struct PackedGroups {
    roles: Vec<(i32, i32, u32)>,
    offsets: Vec<usize>,
    tables: Vec<(String, Vec<i32>, Vec<u8>)>,
}

fn packed_groups(game: &Game, viewer: PlayerId) -> PackedGroups {
    use crate::agent::{
        observation_encoder::{ActionOverflow, ObservationEncoderConfig},
        observation_layout::configured_arrays,
        observation_rows::PackedRows,
    };

    let config = ObservationEncoderConfig {
        layout: Default::default(),
        action_overflow: ActionOverflow::Error,
    };
    let slice = game
        .public_groups(Some(0), viewer, config.layout.limits)
        .unwrap();
    let mut rows = PackedRows::new(&configured_arrays(&config.layout).unwrap());
    for board in &slice.boards {
        rows.append(board, &config).unwrap();
    }
    PackedGroups {
        roles: slice.group_roles,
        offsets: slice.role_offsets,
        tables: rows
            .tables
            .into_iter()
            .map(|(name, table)| (name, table.offsets, table.values))
            .collect(),
    }
}

fn announce_bolt(game: &mut Game, target: PlayerId) {
    choose(game, |action| matches!(action, Action::CastSpell { .. }));
    choose(
        game,
        |action| matches!(action, Action::ChooseTarget { target: Target::Player(player), .. } if *player == target),
    );
}

#[test]
fn public_facts_payment_and_target_roles_match_public_spend() {
    use crate::state::player::{ManaFloats, ManaPayment};

    let mut root = ready_game(false, DecklistMode::Closed);
    let player = root.active_player();
    let opponent = root.non_active_player();
    let island = root
        .scenario_force_battlefield(player, "Island", true)
        .unwrap();
    let forest = root
        .scenario_force_battlefield(player, "Forest", true)
        .unwrap();
    for source in [island, forest] {
        let object = root.permanent_object(source).unwrap();
        root.state[object].mana_abilities = vec![crate::state::card::ManaAbility {
            mana: crate::state::mana::Mana::parse("R"),
        }];
    }
    root.mana_floats[player.0] = ManaFloats::All;
    root.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    root.scenario_refresh_priority().unwrap();
    root.enable_public_facts();

    let mut automatic = root.fork_with_public_facts();
    automatic.mana_payment[player.0] = ManaPayment::Auto;
    announce_bolt(&mut automatic, opponent);
    let automatic_log = automatic.public_facts.as_ref().unwrap();
    let automatic_cast = automatic_log
        .facts_since(0)
        .find(|fact| matches!(fact.kind, PublicFactKind::SpellCast { .. }))
        .unwrap();
    let paid = automatic_cast
        .roles
        .iter()
        .find(|role| role.role == PublicRole::Paid)
        .unwrap()
        .object;
    let offered_tap = |game: &Game, id| {
        game.battlefield_permanents(player)
            .into_iter()
            .find(|&permanent| game.permanent_event_ref(permanent).unwrap().entity == id)
            .unwrap()
    };
    let source = offered_tap(&automatic, paid);

    let mut manual = root.fork_with_public_facts();
    announce_bolt(&mut manual, opponent);
    assert_eq!(manual.public_facts.as_ref().unwrap().cursor(), 0);
    let rolled_back = manual.rollback_snapshot();
    choose(
        &mut manual,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
    );
    assert_eq!(
        packed_groups(&manual, opponent),
        packed_groups(&automatic, opponent)
    );

    let mut different = rolled_back;
    choose(
        &mut different,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent != source),
    );
    assert_ne!(
        packed_groups(&manual, opponent).roles,
        packed_groups(&different, opponent).roles
    );

    let mut different_target = root.fork_with_public_facts();
    announce_bolt(&mut different_target, player);
    choose(
        &mut different_target,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
    );
    assert_ne!(
        packed_groups(&manual, opponent).roles,
        packed_groups(&different_target, opponent).roles
    );

    // This time the source was tapped before announcement. Its mana still
    // pays, but treating it as an available pre-payment land would be wrong.
    let mut floated = root.fork_with_public_facts();
    choose(
        &mut floated,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
    );
    announce_bolt(&mut floated, opponent);
    if floated.pending_choice.is_some() {
        choose(&mut floated, |action| {
            matches!(action, Action::PayCost { .. })
        });
    }
    let log = floated.public_facts.as_ref().unwrap();
    let cast = log
        .facts_since(0)
        .find(|fact| matches!(fact.kind, PublicFactKind::SpellCast { .. }))
        .unwrap();
    assert_eq!(cast.mana_sources, [paid]);
    assert!(!cast.roles.iter().any(|role| role.role == PublicRole::Paid));
}

#[test]
fn public_facts_rollback_after_a_payment_tap_restores_board_and_journal() {
    use crate::state::player::ManaFloats;

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    for name in ["Mountain", "Mountain", "Forest", "Island"] {
        game.scenario_force_battlefield(player, name, true).unwrap();
    }
    game.scenario_force_card_in_hand(player, "Hill Giant")
        .unwrap();
    game.mana_floats[player.0] = ManaFloats::All;
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    let untouched = game.fork_with_public_facts();
    let snapshot = game.rollback_snapshot();
    choose(&mut game, |action| {
        matches!(action, Action::CastSpell { .. })
    });
    let permanent = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .find_map(|action| match action {
            Action::TapForMana { permanent, .. } => Some(*permanent),
            _ => None,
        })
        .unwrap();
    choose(
        &mut game,
        |action| matches!(action, Action::TapForMana { permanent: source, .. } if *source == permanent),
    );
    assert!(game.state.permanents[permanent].as_ref().unwrap().tapped);
    assert_eq!(game.public_facts.as_ref().unwrap().taps.len, 1);
    assert_eq!(game.public_facts.as_ref().unwrap().cursor(), 0);
    assert_eq!(game.public_facts.as_ref().unwrap().boards.len, 1);

    let mut restored = snapshot;
    let mut untouched = untouched;
    for branch in [&mut restored, &mut untouched] {
        assert!(!branch.state.permanents[permanent].as_ref().unwrap().tapped);
        pass(branch);
    }
    assert!(stream(&restored)
        .0
        .facts_since(0)
        .eq(stream(&untouched).0.facts_since(0)));
    assert_eq!(
        packed_groups(&restored, player),
        packed_groups(&untouched, player)
    );
}

#[test]
fn public_facts_sacrificed_source_joins_the_pre_payment_board() {
    use crate::state::mana::Mana;

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let target = game.non_active_player();
    let treasure = game.create_token("token.treasure", player).unwrap();
    let treasure_id = game.permanent_event_ref(treasure).unwrap().entity;
    let treasure_key = game
        .observed_source_definition(game.permanent_object(treasure).unwrap())
        .unwrap();
    let mountain = game.battlefield_permanents(player)[0];
    game.tap_permanent(mountain, false);
    game.scenario_force_card_in_hand(player, "Lightning Bolt")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    announce_bolt(&mut game, target);
    choose(
        &mut game,
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == treasure),
    );
    if game.paying().is_some() {
        let mode = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .filter_map(|action| match action {
                Action::ChooseMode { mode, .. } => Some(*mode),
                _ => None,
            })
            .next()
            .unwrap();
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseMode { mode: chosen, .. } if *chosen == mode),
        );
    }
    assert!(game.permanent_object(treasure).is_none());
    assert_eq!(game.state.players[player.0].mana_pool, Mana::default());
    let (_, groups) = stream(&game);
    let index = groups
        .iter()
        .position(|group| matches!(group.fact.kind, PublicFactKind::SpellCast { .. }))
        .unwrap();
    let cast = groups[index].fact;
    let role = cast
        .roles
        .iter()
        .position(|role| role.role == PublicRole::CostRemoved)
        .unwrap();
    assert_eq!(cast.roles[role].object, treasure_id);
    assert_eq!(cast.roles[role].definition, Some(treasure_key));
    let slice = full_slice(&game, target);
    let row = slice.role_offsets[index] + role;
    assert!(slice.group_roles[row].0 > 0);
    assert_eq!(slice.role_definitions[row], treasure_key.0 + 1);
}

#[test]
fn public_facts_foretell_hides_the_card_and_keeps_the_payment() {
    use crate::state::{card::StaticAbility, mana::ManaCost};

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.scenario_force_battlefield(player, "Mountain", true)
        .unwrap();
    for name in ["Gray Ogre", "Hill Giant"] {
        game.scenario_force_card_in_hand(player, name).unwrap();
        let object = game
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .find(|object| game.state[*object].name == name)
            .unwrap();
        game.state[object]
            .statics
            .push(StaticAbility::Foretell(ManaCost::parse("{1}")));
    }
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();

    let samples = ["Gray Ogre", "Hill Giant"].map(|name| {
        let mut branch = game.fork_with_public_facts();
        let object = branch.state.zones.zone_objects(ZoneType::Hand, player).iter().copied()
            .find(|object| branch.state[*object].name == name).unwrap();
        choose(&mut branch, |action| matches!(action, Action::Foretell { object: selected, .. } if *selected == object));
        let (log, groups) = stream(&branch);
        let [group] = groups.as_slice() else { panic!("expected one committed special action") };
        assert!(matches!(group.fact.kind, PublicFactKind::Choice {
            choice: PublicChoice::Foretold, amount: 2, ..
        }));
        assert_eq!(group.fact.roles.len(), 2);
        assert!(group.fact.roles.iter().all(|role| role.role == PublicRole::Paid));
        assert_eq!(branch.state.zones.size(ZoneType::Exile, player), 1);
        (log.facts_since(0).cloned().collect::<Vec<_>>(), packed_groups(&branch, player))
    });
    assert_eq!(samples[0], samples[1]);
}

#[test]
fn public_facts_resolution_payment_records_waterbend_taps() {
    use crate::{
        flow::decision::EffectFrame,
        state::ability::{Effect, PaymentCost},
    };

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let creature = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let creature_id = game.permanent_event_ref(creature).unwrap().entity;
    game.enable_public_facts();
    game.run_frame(EffectFrame::new(
        player,
        vec![Effect::OptionalPayment {
            cost: PaymentCost::Waterbend { generic: 1 },
            if_paid: Vec::new(),
            if_declined: Vec::new(),
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    choose(
        &mut game,
        |action| matches!(action, Action::WaterbendTap { permanent, .. } if *permanent == creature),
    );
    choose(&mut game, |action| matches!(action, Action::PayCost { .. }));

    let (_, groups) = stream(&game);
    let index = groups
        .iter()
        .position(|group| {
            matches!(
                group.fact.kind,
                PublicFactKind::Choice {
                    choice: PublicChoice::CostPaid,
                    ..
                }
            )
        })
        .unwrap();
    let paid = groups[index].fact;
    assert_eq!(paid.boards.unwrap().before, 0);
    assert_eq!(
        paid.roles,
        [RoleBinding::new(creature_id, PublicRole::Paid, 0)]
    );
    let slice = full_slice(&game, player);
    assert!(slice.group_roles[slice.role_offsets[index]].0 > 0);
}

#[test]
fn public_facts_priority_mana_modes_commit_the_chosen_pool() {
    use crate::state::{mana::Mana, player::ManaFloats};

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    // A Treasure provides a native mana choice, including a source that
    // has left the battlefield by the time its output commits.
    let treasure = game.create_token("token.treasure", player).unwrap();
    let id = game.permanent_event_ref(treasure).unwrap().entity;
    game.mana_floats[player.0] = ManaFloats::All;
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    choose(
        &mut game,
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == treasure),
    );
    assert!(stream(&game).1.is_empty());
    choose(&mut game, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    let (log, groups) = stream(&game);
    let [group] = groups.as_slice() else {
        panic!("expected one mana production")
    };
    assert!(matches!(
        group.fact.kind,
        PublicFactKind::Choice {
            choice: PublicChoice::ManaProduced,
            ..
        }
    ));
    let definition = board_at(log, group.boards.before)
        .definition(id)
        .flatten()
        .unwrap();
    assert_eq!(
        group.fact.roles,
        [RoleBinding {
            definition: Some(definition),
            ..RoleBinding::new(id, PublicRole::CostRemoved, 0)
        }]
    );
    assert_eq!(group.fact.mana_sources, [id]);
    let slice = full_slice(&game, player);
    assert!(slice.group_roles[0].0 > 0);
    assert_eq!(slice.role_definitions, [definition.0 + 1]);
    assert_eq!(game.state.players[player.0].mana_pool, Mana::parse("U"));
    assert!(group.boards.after > 0);
    assert_eq!(group_facts(log.facts_since(0)).len(), 1);
}

#[test]
fn public_facts_blocker_bindings_change_with_assignments() {
    let mut root = ready_game(false, DecklistMode::Closed);
    let attacker = root.active_player();
    let defender = root.non_active_player();
    let a = root
        .scenario_force_battlefield(attacker, "Gray Ogre", true)
        .unwrap();
    let b = root
        .scenario_force_battlefield(attacker, "Hill Giant", true)
        .unwrap();
    let c = root
        .scenario_force_battlefield(defender, "Gray Ogre", true)
        .unwrap();
    let d = root
        .scenario_force_battlefield(defender, "Hill Giant", true)
        .unwrap();
    root.scenario_refresh_priority().unwrap();
    root.enable_public_facts();
    for _ in 0..4 {
        pass(&mut root);
    }
    for _ in 0..2 {
        choose(&mut root, |action| {
            matches!(
                action,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    for _ in 0..2 {
        pass(&mut root);
    }

    let mut swapped = root.fork_with_public_facts();
    for (game, pairs) in [
        (&mut root, [(c, a), (d, b)]),
        (&mut swapped, [(c, b), (d, a)]),
    ] {
        for _ in 0..2 {
            choose(game, |action| {
                matches!(action, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
                if pairs.contains(&(*blocker, *attacker)))
            });
        }
    }
    let swaps = [&root, &swapped].map(|game| {
        let log = game.public_facts.as_ref().unwrap();
        let group = group_facts(log.facts_since(0))
            .into_iter()
            .find(|group| matches!(group.fact.kind, PublicFactKind::BlockersDeclared { .. }))
            .unwrap();
        let position = group.boards;
        let before = board_at(log, position.before);
        let after = board_at(log, position.after);
        let count_blocking = |board: &PublicBoard| {
            board
                .observation
                .agent_permanents
                .iter()
                .chain(&board.observation.opponent_permanents)
                .filter(|row| row.blocking.is_some())
                .count()
        };
        assert_eq!(count_blocking(before), 0);
        assert_eq!(count_blocking(after), 2);
        assert_eq!(group.fact.roles.len(), 4);
        assert_eq!(group.fact.roles[0].role, PublicRole::Blocker);
        assert_eq!(group.fact.roles[1].role, PublicRole::Blocked);
        packed_groups(game, defender).roles
    });
    assert_ne!(swaps[0], swaps[1]);
}

#[test]
fn public_facts_private_scry_order_is_invariant() {
    use crate::{
        flow::decision::{EffectFrame, FrameCompletion},
        state::ability::Effect,
    };

    let mut root = ready_game(false, DecklistMode::Closed);
    let player = root.active_player();
    let viewer = root.non_active_player();
    root.enable_public_facts();
    let pair = [false, true].map(|reverse| {
        let mut game = root.fork_with_public_facts();
        let mut frame = EffectFrame::new(player, vec![Effect::Scry { count: 2 }]);
        frame.completion = FrameCompletion::Continue;
        game.run_frame(frame);
        for _ in 0..2 {
            game.publish_action_space(game.suspended_decision_action_space().unwrap());
            let space = game.action_space().unwrap();
            let selected = if reverse { space.actions.len() - 2 } else { 0 };
            let action = space.actions[selected].clone();
            game.execute_action(&action).unwrap();
        }
        let log = game.public_facts.as_ref().unwrap();
        let facts: Vec<_> = log.facts_since(0).cloned().collect();
        assert!(matches!(
            facts.as_slice(),
            [PublicFact {
                kind: PublicFactKind::Choice {
                    choice: PublicChoice::Scried,
                    amount: 2,
                    amount2: 0,
                    ..
                },
                ..
            }]
        ));
        (facts, packed_groups(&game, viewer))
    });
    assert_eq!(pair[0], pair[1]);

    let mut branch = root.fork_with_public_facts();
    branch.run_frame(EffectFrame::new(player, vec![Effect::Scry { count: 2 }]));
    for to_bottom in [true, false] {
        branch.publish_action_space(branch.suspended_decision_action_space().unwrap());
        choose(
            &mut branch,
            |action| matches!(action, Action::ScryCard { to_bottom: bottom, .. } if *bottom == to_bottom),
        );
    }
    let header = full_slice(&branch, viewer).group_header[0];
    assert_eq!(
        (header.6, header.7, header.8),
        (PublicChoice::Scried as u32, 2, 1)
    );
}
#[test]
fn public_facts_mulligan_bottoming_keeps_only_the_public_count() {
    let deck = [("Mountain".into(), 20), ("Gray Ogre".into(), 20)].into();
    let mut game = Game::new(
        vec![
            PlayerConfig::new("first", deck),
            PlayerConfig::new("second", [("Mountain".into(), 40)].into()),
        ],
        7,
        false,
    );
    game.state.disclosure = crate::state::player::DecklistDisclosure::Closed;
    game.enable_public_facts();
    choose(&mut game, |action| {
        matches!(action, Action::ChooseMode { mode: 1, .. })
    });
    choose(&mut game, |action| {
        matches!(action, Action::ChooseMode { mode: 0, .. })
    });
    let pair =
        ["Mountain", "Gray Ogre"].map(|name| {
            let mut branch = game.fork_with_public_facts();
            let space = branch.action_space().unwrap();
            let index = space.actions.iter().position(|action| matches!(
            action, Action::SelectCard { object, .. } if branch.state[*object].name == name
        )).unwrap();
            branch.step(index).unwrap();
            let log = branch.public_facts.as_ref().unwrap();
            let facts = log.facts_since(0).cloned().collect::<Vec<_>>();
            assert!(matches!(
                facts.as_slice(),
                [
                    PublicFact {
                        kind: PublicFactKind::Choice {
                            choice: PublicChoice::Mulliganed,
                            amount: 1,
                            ..
                        },
                        ..
                    },
                    PublicFact {
                        kind: PublicFactKind::Choice {
                            choice: PublicChoice::Kept,
                            ..
                        },
                        ..
                    },
                ]
            ));
            (facts, packed_groups(&branch, PlayerId(1)))
        });
    assert_eq!(pair[0], pair[1]);
}

#[test]
fn public_facts_face_down_permanent_keeps_only_the_public_face() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    for name in ["Gray Ogre", "Hill Giant"] {
        game.scenario_force_card_in_hand(player, name).unwrap();
    }
    game.enable_public_facts();
    let pair = ["Gray Ogre", "Hill Giant"].map(|name| {
        let mut branch = game.fork_with_public_facts();
        let hand = branch.state.zones.zone_objects(ZoneType::Hand, player);
        let object = hand
            .iter()
            .copied()
            .find(|object| branch.state[*object].name == name)
            .unwrap();
        let permanent = branch.manifest(object, player);
        assert_eq!(branch.state[permanent].retained_base().1.name, name);
        let log = branch.public_facts.as_ref().unwrap();
        (
            log.facts_since(0).cloned().collect::<Vec<_>>(),
            packed_groups(&branch, player),
        )
    });
    assert_eq!(pair[0], pair[1]);
}

#[test]
fn public_facts_does_not_cut_during_a_face_down_exile_move() {
    use crate::flow::{cast_permission::PlayGrant, proposed_event::ZoneEntry};

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    for name in ["Gray Ogre", "Hill Giant"] {
        game.scenario_force_card_in_hand(player, name).unwrap();
    }
    game.enable_public_facts();
    let samples = ["Gray Ogre", "Hill Giant"].map(|name| {
        let mut branch = game.fork_with_public_facts();
        let object = branch
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .find(|object| branch.state[*object].name == name)
            .unwrap();
        let exiled = branch.move_object_with_entry(
            object,
            ZoneType::Exile,
            ZoneEntry {
                face_down: true,
                ..Default::default()
            },
        );
        assert!(!branch.is_face_down_in_exile(exiled));
        branch.change_life(player, -1);
        assert_eq!(stream(&branch).0.boards.len, 1);
        branch.state.cast_permissions.grant(PlayGrant {
            face_down: true,
            ..PlayGrant::new(exiled, player)
        });
        branch.record_public_pass(player);
        let log = branch.public_facts.as_ref().unwrap();
        assert_eq!(log.facts_since(0).count(), 3);
        assert!(log
            .boards_since(0)
            .all(|board| board.observation.agent_cards.is_empty()
                && board.observation.opponent_cards.is_empty()));
        (
            log.facts_since(0).cloned().collect::<Vec<_>>(),
            packed_groups(&branch, player),
        )
    });
    assert_eq!(samples[0], samples[1]);
}
