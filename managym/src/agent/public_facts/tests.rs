use super::groups::{PublicGroupHeader, PublicGroupKind, PublicGroupSlice};
use crate::state::permission::{PlayDuration, PlayTerms};

use super::*;
use crate::{
    agent::action::{Action, ActionSpaceKind},
    state::{
        game_object::Target,
        player::{DecklistMode, GameSetup, PlayerConfig},
        zone::ZoneType,
    },
};

fn ready_game(skip_trivial: bool, decklists: DecklistMode) -> Game {
    ready_game_with(skip_trivial, decklists, &[])
}

fn ready_game_with(skip_trivial: bool, decklists: DecklistMode, extra: &[(&str, usize)]) -> Game {
    let mut deck: std::collections::BTreeMap<String, usize> = [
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
    deck.extend(extra.iter().map(|&(name, count)| (name.into(), count)));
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

fn full_slice(game: &Game, viewer: PlayerId) -> PublicGroupSlice {
    game.public_groups(0, viewer, Default::default()).unwrap()
}

fn fact_log(game: &Game) -> &PublicFactLog {
    game.public_facts.as_deref().unwrap()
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
    let log = fact_log(&game);
    let ordered: Vec<_> = log
        .facts
        .iter()
        .filter_map(|fact| {
            if !matches!(fact.kind, PublicFactKind::Stack { mana: 0, x: 0 }) {
                return None;
            }
            assert_eq!(fact.actor, player);
            let stack = &log.boards[fact.board].observation.stack_objects;
            assert_eq!(stack[0].stack_object_id, fact.roles[0].object.0 as i32);
            Some((stack.len(), stack[0].source_permanent_id.unwrap()))
        })
        .collect();
    assert_eq!(ordered, [(1, offered_sources[1]), (2, offered_sources[0])]);
    let slice = full_slice(&game, player);
    assert_eq!(slice.group_header.len(), 2);
    assert!(slice
        .group_header
        .iter()
        .all(|header| { header.kind == PublicGroupKind::Stack as i32 && header.choice == 0 }));
}

#[test]
fn public_facts_off_board_activation_uses_only_a_visible_source() {
    use crate::state::{ability::PaymentCost, payment::How};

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
        if !discard_source {
            let discard = PaymentCost::source(How::Discarded);
            game.state[object].activated_abilities[0]
                .costs
                .retain(|cost| *cost != discard);
        }
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        choose(
            &mut game,
            |action| matches!(action, Action::ActivateCardAbility { object: chosen, .. } if *chosen == object),
        );
        let log = fact_log(&game);
        let [fact] = log.facts.as_slice() else {
            panic!("expected one activation")
        };
        assert_eq!(
            full_slice(&game, player).group_header[0].kind,
            PublicGroupKind::Stack as i32
        );
        let stack = &log.boards[fact.board].observation.stack_objects[0];
        assert_eq!(
            stack.source_card_registry_key,
            if discard_source { printing } else { -1 }
        );
        assert_eq!(stack.source_permanent_id.is_some(), discard_source);
        assert_eq!(stack.ability_index, discard_source.then_some(0));
    }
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
    assert!(fact_log(&root).facts.is_empty());
    let boards = [0, 1].map(|index| {
        let mut game = root.rollback_snapshot();
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == index),
        );
        let log = fact_log(&game);
        let [fact] = log.facts.as_slice() else {
            panic!("expected one land play")
        };
        let slice = full_slice(&game, player);
        assert_eq!(slice.group_header[0].kind, PublicGroupKind::PlayLand as i32);
        let board = &log.boards[fact.board];
        assert_eq!(board.lands_played, 1);
        let subject = fact.roles[0].object.0 as i32;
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
    assert_eq!(
        full_slice(&game, player).boards[0]
            .shared_effects
            .as_ref()
            .unwrap()
            .len(),
        3
    );
    game.move_object(source, ZoneType::Graveyard);

    let log = fact_log(&game);
    assert!(log.boards.is_empty());
    assert_eq!(log.cursor(), 0);
    game.tick().unwrap();
    pass(&mut game);
    let log = fact_log(&game);
    let next = log.facts.last().unwrap().board;
    let after = &log.boards[next];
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
    let _ = game
        .reveal_object_to_hand(
            game.latest_appearance(object).unwrap(),
            player,
            Default::default(),
        )
        .unwrap();
    assert!(fact_log(&game).facts[0].roles.is_empty());
    let slice = full_slice(&game, player);
    let header = slice.group_header[0];
    assert_eq!(header.kind, PublicGroupKind::Choice as i32);
    assert_eq!(header.choice, PublicChoice::Revealed as u32);
    assert_eq!(header.definition, definition.0 + 1);
    assert!(slice
        .boards
        .iter()
        .all(|board| board.agent_cards.is_empty()));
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
            let facts: Vec<_> = log.facts.iter().take(2).cloned().collect();
            assert_eq!(
                facts
                    .iter()
                    .map(|fact| (fact.kind, fact.actor, fact.step))
                    .collect::<Vec<_>>(),
                [active, opponent].map(|actor| (PublicFactKind::Passed, actor, StepKind::Main)),
            );
            assert_eq!(facts[0].board, facts[1].board);
            samples.push((facts, Arc::clone(&log.boards[0])));
        }
    }
    assert!(samples.iter().all(|sample| *sample == samples[0]));
}

#[test]
fn public_facts_empty_combat_omits_blockers_and_damage() {
    for skip_trivial in [false, true] {
        let mut game = ready_game(skip_trivial, DecklistMode::Closed);
        let active = game.active_player();
        game.scenario_force_card_in_hand(active, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();

        for step in [
            StepKind::Main,
            StepKind::BeginningOfCombat,
            StepKind::DeclareAttackers,
            StepKind::EndOfCombat,
        ] {
            assert_eq!(game.visible_step(), step);
            assert!(game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .any(|a| matches!(a, Action::CastSpell { .. })));
            pass(&mut game);
            if !skip_trivial {
                pass(&mut game);
            }
        }
        assert_eq!(game.visible_step(), StepKind::PostcombatMain);
        let skipped = [StepKind::DeclareBlockers, StepKind::CombatDamage];
        assert!(!game.state.events.iter().any(|event| matches!(event,
            GameEvent::StepStarted { step } if skipped.contains(step))));
        let facts = &fact_log(&game).facts;
        assert!(facts
            .iter()
            .any(|fact| fact.kind == PublicFactKind::AttackersDeclared));
        assert!(facts
            .iter()
            .all(|fact| fact.kind != PublicFactKind::BlockersDeclared
                && !skipped.contains(&fact.step)));
    }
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
    let cut = fact_log(&game).cursor();
    assert_eq!(cut, 1);
    pass(&mut game);
    pass(&mut game);
    let slice = full_slice(&game, active);
    let [run] = &slice.group_header[..] else {
        panic!("expected one pass run");
    };
    assert_eq!((run.first_fact, run.last_fact, run.board), (0, 2, 0));
    assert_eq!(
        slice.passes,
        [
            (StepKind::Main as i32, 0),
            (StepKind::Main as i32, 1),
            (StepKind::BeginningOfCombat as i32, 0),
        ]
    );
    let suffix = game.public_groups(cut, other, Default::default()).unwrap();
    assert_eq!(suffix.group_header[0].kind, PublicGroupKind::PassRun as i32);
    assert_eq!(suffix.group_header[0].passers, 3);
    assert_eq!(suffix.cursor, 3);
    let header = suffix.group_header[0];
    assert_eq!(
        (header.first_fact, header.last_fact, header.board),
        (cut, 2, 0)
    );
    assert_eq!(
        suffix.passes,
        [
            (StepKind::Main as i32, 0),
            (StepKind::BeginningOfCombat as i32, 1)
        ]
    );
    assert!(game.clone().public_facts.is_none());
    let mut fork = game.rollback_snapshot();
    pass(&mut fork);
    assert!(fact_log(&fork).cursor() > 3);
    assert_eq!(fact_log(&game).cursor(), 3);
    let mut snapshot = game.rollback_snapshot();
    pass(&mut game);
    std::mem::swap(&mut snapshot, &mut game);
    assert_eq!(game.public_facts.unwrap().cursor(), 3);
}

#[test]
fn public_facts_step_counters_fold_passes_but_scheduled_end_steps_cut() {
    for seat in [PlayerId(0), PlayerId(1)] {
        let mut game = ready_game(false, DecklistMode::Closed);
        game.state.turn.active_player = seat;
        let other = game.non_active_player();
        game.enable_public_facts();
        // PostcombatMain -> End: the end step begins between empty passes,
        // and so did this turn's combat phase.
        game.state.turn.current_phase = 3;
        game.record_public_pass(seat);
        game.record_public_pass(other);
        game.state.turn.history[seat.0].combat_phases += 1;
        game.state.turn.history[seat.0].end_steps += 1;
        game.state.turn.current_phase = 4;
        game.record_public_pass(seat);
        let slice = full_slice(&game, seat);
        let [run] = &slice.group_header[..] else {
            panic!("expected one pass run on seat {}'s turn", seat.0);
        };
        assert_eq!((run.first_fact, run.last_fact, run.board), (0, 2, 0));

        game.state.turn.additional_end_steps += 1;
        game.record_public_pass(other);
        let slice = full_slice(&game, seat);
        assert_eq!(slice.group_header.len(), 2);
        assert_eq!(slice.group_header[1].board, 1);
    }
}

#[test]
fn public_facts_passes_extend_only_the_last_commitment_on_a_shared_board() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let actor = game.active_player();
    for card in ["Mountain", "Island"] {
        game.scenario_force_card_in_hand(actor, card).unwrap();
    }
    game.enable_public_facts();
    game.reveal_hand(actor);
    pass(&mut game);

    let slice = full_slice(&game, actor);
    let ranges: Vec<_> = slice
        .group_header
        .iter()
        .map(|group| (group.board, group.first_fact, group.last_fact))
        .collect();
    assert_eq!(ranges, [(0, 0, 0), (0, 1, 2)]);
    assert_eq!(slice.pass_offsets, [0, 0, 1]);
    assert_eq!(slice.boards.len(), 2);
}

#[test]
fn public_facts_empty_slice_has_a_board_and_passes_split_on_public_changes() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.enable_public_facts();
    let slice = full_slice(&game, player);
    assert_eq!(slice.boards.len(), 1);
    assert!(slice.group_header.is_empty());

    game.record_public_pass(player);
    game.change_life(player, -1);
    game.record_public_pass(game.non_active_player());
    let turn = game.state.turn.turn_number;
    game.state.turn.turn_number += 1;
    game.record_public_pass(player);
    let slice = full_slice(&game, player);
    assert_eq!(slice.pass_offsets, [0, 1, 2, 3]);
    assert_eq!(
        slice
            .group_header
            .iter()
            .map(|header| header.turn)
            .collect::<Vec<_>>(),
        [turn, turn, turn + 1],
    );
    let second_pass = slice.group_header[1].first_fact;
    let third_pass = slice.group_header[2].first_fact;
    let suffix = game
        .public_groups(second_pass, player, Default::default())
        .unwrap();
    assert_eq!(suffix.boards, slice.boards[1..]);
    assert_eq!(
        suffix
            .group_header
            .iter()
            .map(|header| (header.first_fact, header.last_fact, header.board))
            .collect::<Vec<_>>(),
        [(second_pass, second_pass, 0), (third_pass, third_pass, 1)]
    );
    let end = game
        .public_groups(slice.cursor, player, Default::default())
        .unwrap();
    assert!(end.group_header.is_empty());
    assert_eq!(end.boards, slice.boards[3..]);
}

#[test]
fn public_facts_turn_change_closes_the_tail_without_appending_a_fact() {
    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.enable_public_facts();
    game.record_public_pass(player);
    let previous = full_slice(&game, player);
    assert!(!previous.tail_closed);

    game.state.turn.turn_number += 1;
    let next = full_slice(&game, player);
    assert!(next.tail_closed);
    assert_eq!(next.group_header, previous.group_header);
    assert_eq!(next.cursor, previous.cursor);
    assert_eq!(next.boards.len(), previous.boards.len());
    assert_eq!(next.boards[0], previous.boards[0]);
    assert_eq!(
        next.boards.last().unwrap().turn.turn_number,
        previous.group_header[0].turn + 1
    );
}

#[test]
fn public_facts_exports_all_roles_for_a_wide_declaration() {
    use super::groups::PublicGroupError;
    use crate::agent::{
        observation_encoder::ObservationEncodeError, observation_limits::ObservationLimits,
    };

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let attackers = 17;
    for _ in 0..attackers {
        game.create_token("token.goblin_1_1_r", player).unwrap();
    }
    game.mark_permanents_not_summoning_sick(player);
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    for _ in 0..4 {
        pass(&mut game);
    }
    for _ in 0..attackers {
        choose(&mut game, |action| {
            matches!(
                action,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
    }
    let slice = packed_groups(&game, player);
    let declaration = slice
        .headers
        .iter()
        .position(|header| header.kind == PublicGroupKind::DeclareAttackers as i32)
        .unwrap();
    let roles = &slice.roles[slice.offsets[declaration]..slice.offsets[declaration + 1]];
    assert_eq!(roles.len(), 2 * attackers);
    for (ordinal, pair) in roles.chunks_exact(2).enumerate() {
        assert!(pair[0].0 > 2);
        assert_eq!(
            (pair[0].1, pair[0].2),
            (PublicRole::Attacker as i32, ordinal as u32)
        );
        assert_eq!(pair[1], (2, PublicRole::Target as i32, ordinal as u32));
    }

    let limits = ObservationLimits {
        cards_per_player: i32::MAX as usize,
        ..Default::default()
    };
    assert!(matches!(
        game.public_groups(0, player, limits),
        Err(PublicGroupError::Encode(ObservationEncodeError::Capacity {
            field: "object coordinates",
            ..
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
    assert_eq!(fact_log(&game).cursor(), 0, "announcement is private");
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
    let log = fact_log(&game);
    let [fact] = log.facts.as_slice() else {
        panic!("expected one committed cast");
    };
    assert_eq!(
        full_slice(&game, player).group_header[0].kind,
        PublicGroupKind::Stack as i32
    );
    assert_eq!(fact.id, 0);
    assert_eq!(
        fact.roles.iter().map(|row| row.role).collect::<Vec<_>>(),
        [PublicRole::Subject, PublicRole::Target, PublicRole::Paid]
    );
    let board = &log.boards[fact.board].observation;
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
fn public_facts_modal_cast_commits_after_both_targets() {
    use crate::{
        agent::{continuation::kind, effect_execution::chosen_spell_modes},
        state::{player::ManaPayment, stack_object::StackObject},
    };

    let mut game = ready_game_with(
        false,
        DecklistMode::Closed,
        &[("Swamp", 1), ("Azula Always Lies", 1)],
    );
    let player = game.active_player();
    let opponent = game.non_active_player();
    game.mana_payment[player.0] = ManaPayment::Auto;
    game.scenario_force_battlefield(player, "Swamp", true)
        .unwrap();
    let friendly = game
        .scenario_force_battlefield(player, "Gray Ogre", true)
        .unwrap();
    let opposing = game
        .scenario_force_battlefield(opponent, "Hill Giant", true)
        .unwrap();
    game.scenario_force_card_in_hand(player, "Azula Always Lies")
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    choose(&mut game, |action| {
        matches!(action, Action::CastSpell { .. })
    });
    for index in [0, 1] {
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == index),
        );
    }
    let frames = game.continuation_frames(player);
    let announcement = frames
        .iter()
        .find(|frame| frame.kind == kind::ANNOUNCEMENT)
        .unwrap();
    assert_eq!(chosen_spell_modes(announcement).collect::<Vec<_>>(), [0, 1]);
    assert!(
        matches!(game.state.stack_objects.last(), Some(StackObject::Spell(spell))
        if spell.chosen_modes == [0, 1] && spell.answers.chosen.is_empty())
    );
    assert_eq!(fact_log(&game).cursor(), 0);

    for chosen in [opposing, friendly] {
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseTarget { target: Target::Permanent(id), .. } if *id == chosen),
        );
    }
    let log = fact_log(&game);
    let [fact] = log.facts.as_slice() else {
        panic!("expected one committed cast");
    };
    let spell = &log.boards[fact.board].observation.stack_objects[0];
    assert_eq!(spell.targets.len(), 2);
    assert!(spell.description.is_none());
    let viewer = Observation::for_player(&game, opponent);
    let text = viewer.stack_objects[0].description.as_deref().unwrap();
    assert!(text.contains("-1/-1") && text.contains("+1/+1"), "{text}");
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
    assert_eq!(announced.group_header[0].board, 0);
    assert_eq!(announced.boards.len(), 2);
    assert_eq!(announced.boards[0], announced.boards[1]);

    pass(&mut game);
    pass(&mut game);
    let resolved = full_slice(&game, player);
    assert!(!resolved.game_over);
    assert_eq!(resolved.boards.len(), announced.boards.len());
    let committed = &resolved.boards[resolved.group_header[0].board];
    assert_eq!(*committed, announced.boards[0]);
    let now = resolved.boards.last().unwrap();
    assert_eq!(committed.stack_objects.len(), 1);
    assert_eq!(committed.agent_permanents.len(), 3);
    assert!(now.stack_objects.is_empty());
    assert_eq!(now.agent_permanents.len(), 4);

    let empty = game
        .public_groups(resolved.cursor, player, Default::default())
        .unwrap();
    assert!(empty.group_header.is_empty());
    assert!(!empty.tail_closed);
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
    assert_eq!(combat.boards.len(), 2);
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
    assert!(!live.tail_closed);

    let mut fork = game.rollback_snapshot();
    pass(&mut fork);
    for viewer in [attacker, defender] {
        let finished = full_slice(&fork, viewer);
        assert!(finished.game_over);
        assert_eq!(finished.won, viewer == attacker);
        assert!(finished.tail_closed);
        assert_eq!(finished.boards.len(), live.boards.len());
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
    assert!(!original.tail_closed);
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
    let log = fact_log(&game);
    assert_eq!(
        log.facts
            .iter()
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
    (log.facts.clone(), packed_groups(&game, player))
}

#[test]
fn public_facts_search_with_no_offer_and_decline_emit_the_same_stream() {
    assert_eq!(shared_roots(false), shared_roots(true));
}
#[derive(Debug, PartialEq, Eq)]
struct PackedGroups {
    headers: Vec<PublicGroupHeader>,
    passes: Vec<(i32, usize)>,
    pass_offsets: Vec<usize>,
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
    let slice = game.public_groups(0, viewer, config.layout.limits).unwrap();
    let mut rows = PackedRows::new(&configured_arrays(&config.layout).unwrap());
    for board in &slice.boards {
        rows.append(board, &config).unwrap();
    }
    PackedGroups {
        headers: slice.group_header,
        passes: slice.passes,
        pass_offsets: slice.pass_offsets,
        roles: slice.group_roles,
        offsets: slice.role_offsets,
        tables: rows
            .into_tables()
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

    let mut automatic = root.rollback_snapshot();
    automatic.mana_payment[player.0] = ManaPayment::Auto;
    announce_bolt(&mut automatic, opponent);
    let automatic_log = fact_log(&automatic);
    let header = full_slice(&automatic, opponent).group_header[0];
    assert_eq!((header.amount, header.amount2), (1, 0));
    let automatic_cast = automatic_log
        .facts
        .iter()
        .find(|fact| matches!(fact.kind, PublicFactKind::Stack { .. }))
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
    let finish = |game: &mut Game| {
        assert_eq!(
            fact_log(game).cursor(),
            0,
            "production has not cast the spell"
        );
        assert_eq!(game.pooled_mana(player).total(), 1);
        choose(game, |action| matches!(action, Action::PayCost { .. }));
    };

    let mut manual = root.rollback_snapshot();
    announce_bolt(&mut manual, opponent);
    assert_eq!(fact_log(&manual).cursor(), 0);
    let rolled_back = manual.rollback_snapshot();
    choose(
        &mut manual,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
    );
    finish(&mut manual);
    assert_eq!(
        packed_groups(&manual, opponent),
        packed_groups(&automatic, opponent)
    );

    let mut different = rolled_back;
    choose(
        &mut different,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent != source),
    );
    finish(&mut different);
    assert_ne!(
        packed_groups(&manual, opponent).roles,
        packed_groups(&different, opponent).roles
    );

    let mut different_target = root.rollback_snapshot();
    announce_bolt(&mut different_target, player);
    choose(
        &mut different_target,
        |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
    );
    finish(&mut different_target);
    assert_ne!(
        packed_groups(&manual, opponent).roles,
        packed_groups(&different_target, opponent).roles
    );

    // Mana floated before the announcement still pays for the spell.
    let mut floated = root.rollback_snapshot();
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
    let log = fact_log(&floated);
    let cast = log
        .facts
        .iter()
        .find(|fact| matches!(fact.kind, PublicFactKind::Stack { .. }))
        .unwrap();
    assert_eq!(
        cast.roles
            .iter()
            .filter(|role| role.role == PublicRole::Paid)
            .copied()
            .collect::<Vec<_>>(),
        [RoleBinding::new(paid, PublicRole::Paid, 0)],
    );
    assert_eq!(
        packed_groups(&floated, opponent),
        packed_groups(&automatic, opponent)
    );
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
    let untouched = game.rollback_snapshot();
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
    assert_eq!(fact_log(&game).cursor(), 0);
    assert!(fact_log(&game).boards.is_empty());

    let mut restored = snapshot;
    let mut untouched = untouched;
    for branch in [&mut restored, &mut untouched] {
        assert!(!branch.state.permanents[permanent].as_ref().unwrap().tapped);
        pass(branch);
    }
    assert_eq!(fact_log(&restored).facts, fact_log(&untouched).facts);
    assert_eq!(
        packed_groups(&restored, player),
        packed_groups(&untouched, player)
    );
}

#[test]
fn public_facts_sacrificed_source_has_no_commit_board_role() {
    use crate::state::mana::Mana;

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let target = game.non_active_player();
    let treasure = game.create_token("token.treasure", player).unwrap();
    let treasure_id = game.permanent_event_ref(treasure).unwrap().entity;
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
    let slice = full_slice(&game, target);
    let index = slice
        .group_header
        .iter()
        .position(|header| header.kind == PublicGroupKind::Stack as i32)
        .unwrap();
    let cast = &fact_log(&game).facts[slice.group_header[index].first_fact as usize];
    assert!(cast.roles.iter().all(|role| role.object != treasure_id));
    let start = slice.role_offsets[index];
    let end = slice.role_offsets[index + 1];
    assert_eq!(
        slice.group_roles[start..end]
            .iter()
            .map(|role| role.1)
            .collect::<Vec<_>>(),
        [PublicRole::Subject as i32, PublicRole::Target as i32]
    );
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
            cost: Box::new(PaymentCost::waterbend(1)),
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

    let slice = full_slice(&game, player);
    let index = slice
        .group_header
        .iter()
        .position(|header| header.choice == PublicChoice::CostPaid as u32)
        .unwrap();
    let paid = &fact_log(&game).facts[slice.group_header[index].first_fact as usize];
    assert_eq!(
        paid.roles,
        [RoleBinding::new(creature_id, PublicRole::Paid, 0)]
    );
    assert!(slice.group_roles[slice.role_offsets[index]].0 > 0);
}

#[test]
fn public_facts_resolution_sacrifice_records_the_committed_board() {
    use crate::{
        flow::decision::EffectFrame,
        state::{
            ability::{Effect, PaymentCost},
            card::SacrificeCost,
            predicate::CardPredicate,
        },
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
            cost: Box::new(PaymentCost::Sacrifice(SacrificeCost {
                count: 1,
                predicate: CardPredicate::creature(),
                another: false,
                attached_to_source: false,
            })),
            if_paid: Vec::new(),
            if_declined: Vec::new(),
        }],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    choose(&mut game, |action| {
        matches!(action, Action::SelectCard { .. })
    });

    let slice = full_slice(&game, player);
    let [header] = &slice.group_header[..] else {
        panic!("expected one committed payment");
    };
    assert_eq!(header.choice, PublicChoice::CostPaid as u32);
    let board = &slice.boards[header.board];
    assert!(board
        .agent_permanents
        .iter()
        .all(|row| row.id != creature_id.0 as i32));
    assert!(board
        .agent_cards
        .iter()
        .any(|card| card.zone == ZoneType::Graveyard));
    assert!(slice.group_roles.is_empty());
}

#[test]
fn public_facts_priority_mana_is_visible_on_the_next_pass() {
    use crate::state::player::ManaFloats;

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    let treasure = game.create_token("token.treasure", player).unwrap();
    game.mana_floats[player.0] = ManaFloats::All;
    game.scenario_refresh_priority().unwrap();
    game.enable_public_facts();
    choose(
        &mut game,
        |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == treasure),
    );
    for mode in [1, 3] {
        let mut branch = game.rollback_snapshot();
        choose(
            &mut branch,
            |action| matches!(action, Action::ChooseMode { mode: selected, .. } if *selected == mode),
        );
        assert_eq!(full_slice(&branch, player).cursor, 0);

        pass(&mut branch);
        let slice = full_slice(&branch, player);
        assert_eq!(slice.group_header[0].kind, PublicGroupKind::PassRun as i32);
        let board = &slice.boards[slice.group_header[0].board];
        let mut mana = [0; 6];
        mana[mode] = 1;
        assert_eq!(board.agent.mana, mana);
    }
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

    let mut swapped = root.rollback_snapshot();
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
        let log = fact_log(game);
        let fact = log
            .facts
            .iter()
            .find(|fact| fact.kind == PublicFactKind::BlockersDeclared)
            .unwrap();
        let board = &log.boards[fact.board].observation;
        assert_eq!(
            board
                .agent_permanents
                .iter()
                .chain(&board.opponent_permanents)
                .filter(|row| row.blocking.is_some())
                .count(),
            2,
        );
        assert_eq!(fact.roles.len(), 4);
        assert_eq!(fact.roles[0].role, PublicRole::Blocker);
        assert_eq!(fact.roles[1].role, PublicRole::Blocked);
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
        let mut game = root.rollback_snapshot();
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
        let facts = fact_log(&game).facts.clone();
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

    let mut branch = root.rollback_snapshot();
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
        (header.choice, header.amount, header.amount2),
        (PublicChoice::Scried as u32, 2, 1)
    );
}
#[test]
fn public_facts_surveil_commits_counts_and_the_public_graveyard() {
    use crate::{
        flow::decision::EffectFrame,
        state::ability::{Effect, ObjectSelector},
    };

    let mut game = ready_game(false, DecklistMode::Closed);
    let player = game.active_player();
    game.enable_public_facts();
    game.run_frame(EffectFrame::new(
        player,
        vec![
            Effect::surveil(3),
            Effect::move_to(ObjectSelector::CardsThisWay, ZoneType::Hand),
        ],
    ));
    game.publish_action_space(game.suspended_decision_action_space().unwrap());
    choose(&mut game, |action| {
        matches!(action, Action::SelectCard { .. })
    });
    assert_eq!(full_slice(&game, player).cursor, 0);
    choose(&mut game, |action| matches!(action, Action::Decline { .. }));
    assert_eq!(full_slice(&game, player).cursor, 0);
    for _ in 0..2 {
        choose(&mut game, |action| {
            matches!(action, Action::SelectCard { .. })
        });
    }
    let slice = full_slice(&game, player);
    let [header] = &slice.group_header[..] else {
        panic!("expected one surveil");
    };
    assert_eq!(
        (header.choice, header.amount, header.amount2),
        (PublicChoice::Surveilled as u32, 3, 1),
    );
    let board = &slice.boards[slice.group_header[0].board];
    assert!(board
        .agent_cards
        .iter()
        .any(|card| card.zone == ZoneType::Graveyard));
    assert_eq!(game.state.zones.size(ZoneType::Hand, player), 1);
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
            let mut branch = game.rollback_snapshot();
            let space = branch.action_space().unwrap();
            let index = space.actions.iter().position(|action| matches!(
            action, Action::SelectCard { object, .. } if branch.state[*object].name == name
        )).unwrap();
            branch.step(index).unwrap();
            let facts = fact_log(&branch).facts.clone();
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
        let mut branch = game.rollback_snapshot();
        let hand = branch.state.zones.zone_objects(ZoneType::Hand, player);
        let object = hand
            .iter()
            .copied()
            .find(|object| branch.state[*object].name == name)
            .unwrap();
        let permanent = branch.manifest(object, player);
        assert_eq!(branch.state[permanent].retained_base().1.name, name);
        let log = fact_log(&branch);
        (log.facts.clone(), packed_groups(&branch, player))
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
        let mut branch = game.rollback_snapshot();
        let object = branch
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .find(|object| branch.state[*object].name == name)
            .unwrap();
        let exiled = branch
            .move_object_with_entry(
                branch.latest_appearance(object).unwrap(),
                ZoneType::Exile,
                ZoneEntry {
                    face_down: true,
                    ..Default::default()
                },
            )
            .unwrap()
            .arrival
            .into_id();
        assert!(branch.is_face_down_in_exile(exiled));
        branch.change_life(player, -1);
        assert!(fact_log(&branch).boards.is_empty());
        branch.state.cast_permissions.grant(PlayGrant::new(
            exiled,
            player,
            PlayDuration::WhileInZone,
            PlayTerms::default(),
        ));
        branch.record_public_pass(player);
        let log = fact_log(&branch);
        assert_eq!(log.cursor(), 1);
        assert!(log
            .boards
            .iter()
            .all(|board| board.observation.agent_cards.is_empty()
                && board.observation.opponent_cards.is_empty()));
        (log.facts.clone(), packed_groups(&branch, player))
    });
    assert_eq!(samples[0], samples[1]);
}
