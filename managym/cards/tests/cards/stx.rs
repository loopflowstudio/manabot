//! Tests for cards filed in `src/stx.rs`, in card order.

use crate::support::game::move_card;
use crate::support::inspect::{now, permanent_of, zone_of};
use crate::support::{
    game::{clear_hand, deck, five_color_setup, force_lands, Scenario},
    inspect::{hand, library, library_card, permanent, stack_spell_card},
    play::{cast, cast_and_resolve, cast_only, pass_until, settle, spend_colorless},
};
use managym::state::{card::Keyword, permanent::CounterKind};
use managym::{
    agent::{
        action::{Action, ActionSpaceKind, ActionType},
        decision_surface::PublicCommitment,
        observation::Observation,
    },
    decision::Command,
    flow::turn::StepKind,
    possible_worlds::{viewer_observation, MaterializeMode, PossibleWorldSpace},
    state::{
        game_object::{PermanentId, PlayerId, Target},
        stack_object::StackObject,
        zone::ZoneType,
    },
};
use std::collections::{BTreeMap, BTreeSet};

#[test]
fn divide_by_zero_bounces_spell_from_stack() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Divide by Zero", 16)]),
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        61,
    );
    force_lands(&mut s, 0, "Island", 3);
    force_lands(&mut s, 1, "Mountain", 3);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "Divide by Zero");
    s.force_card_in_hand(1, "Gray Ogre");
    s.advance_to_active_step(1, StepKind::Main);
    cast_only(&mut s); // P1 casts Gray Ogre
    s.pass_priority();
    cast_only(&mut s); // P0 responds with Divide by Zero
    let ogre = stack_spell_card(&s, "Gray Ogre");
    assert!(s.choose_target(Target::StackSpell(now(&s, ogre))));
    s.pass_priority();
    s.pass_priority();

    // The Ogre spell was bounced to its owner's hand, not countered.
    assert_eq!(zone_of(&s, ogre), Some(ZoneType::Hand));
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 0);
    // Learn rider.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Learn);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(s.game().state.stack_objects.len(), 0);
}

#[test]
fn divide_by_zero_returns_a_spell_copy_that_then_ceases_to_exist() {
    use crate::support::{game::response_priority_setup, inspect::top_spell, play::resolve_top};
    use managym::{flow::event::GameEvent, state::game_object::ObjectKind};

    let mut s = response_priority_setup(&["Lightning Bolt", "Fork", "Divide by Zero"]);
    s.game_mut().skip_trivial = false;
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    let original = top_spell(&s).object;
    cast(&mut s, "Fork");
    assert!(s.choose_target(Target::StackSpell(original)));
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    let copy = top_spell(&s).object;
    assert_eq!(s.game().state[copy].kind(), ObjectKind::Copy);

    cast(&mut s, "Divide by Zero");
    assert!(s.choose_target(Target::StackSpell(copy)));
    resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert!(s.game().state.events.iter().any(|event| matches!(
        event,
        GameEvent::CardMoved { departed: Some(departed), to: ZoneType::Hand, .. }
            if *departed == copy
    )));
    assert_eq!(zone_of(&s, copy), None);
    assert_eq!(top_spell(&s).object, original);
}

#[test]
fn divide_by_zero_bounces_permanent_but_not_lands() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Divide by Zero", 16)]),
        deck(&[("Mountain", 24), ("Gray Ogre", 16)]),
        62,
    );
    force_lands(&mut s, 0, "Island", 3);
    let ogre = s.force_permanent_on_battlefield(1, "Gray Ogre");
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(0, "Divide by Zero");
    s.advance_to_active_step(0, StepKind::Main);
    cast_only(&mut s);

    // Lands (mana value 0) are not legal targets; the Ogre is.
    let space = s.action_space().clone();
    assert_eq!(space.kind, ActionSpaceKind::ChooseTarget);
    assert_eq!(space.actions.len(), 1, "only the Gray Ogre is targetable");
    assert!(s.choose_target(Target::Permanent(ogre)));
    s.pass_priority();
    s.pass_priority();
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 0);
    assert_eq!(s.zone_size(1, ZoneType::Hand), 1);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
}

#[test]
fn targeted_combat_tricks_apply_through_play() {
    for name in ["Enthusiastic Study", "Octopus Form", "Fists of Flame"] {
        let mut s = five_color_setup(&[name, "Gnarled Professor"]);
        let target = s.force_permanent_on_battlefield(0, "Gnarled Professor");
        cast(&mut s, name);
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        let data = Observation::for_player(s.game(), PlayerId(0));
        let p = data
            .agent_permanents
            .iter()
            .find(|p| p.id == s.game().state.permanents[target].as_ref().unwrap().id.0 as i32)
            .unwrap();
        if name == "Octopus Form" {
            assert!(p.keywords.has(Keyword::Hexproof));
            assert_eq!(s.game().characteristics(target).power, 6);
        } else {
            assert!(p.keywords.has(Keyword::Trample));
            assert!(s.game().characteristics(target).power > 5);
        }
        if name == "Enthusiastic Study" {
            assert_eq!(s.game().characteristics(target).power, 8);
        }
    }
}

#[test]
fn eyetwitch_and_poxbearer_deaths_keep_their_different_rewards() {
    for name in ["Eyetwitch", "Pretending Poxbearers", "Knowledge Seeker"] {
        let mut s = five_color_setup(&[name, "Lightning Strike"]);
        let target = s.force_permanent_on_battlefield(0, name);
        cast(&mut s, "Lightning Strike");
        assert!(s.choose_target(Target::Permanent(target)));
        settle(&mut s);
        assert!(s.game().state.permanents[target].is_none());
        match name {
            "Pretending Poxbearers" => {
                assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 1)
            }
            "Knowledge Seeker" => {
                assert_eq!(s.battlefield_permanents_named(0, "Clue Token").len(), 1)
            }
            _ => assert_eq!(s.battlefield_permanents_named(0, "Ally Token").len(), 0),
        }
    }
}

#[test]
fn library_search_is_private_enters_tapped_and_continues_to_learn() {
    for (name, forest) in [("Field Trip", true), ("Shared Roots", false)] {
        let mut s = five_color_setup(&[name]);
        cast(&mut s, name);
        spend_colorless(&mut s);
        s.pass_priority();
        s.pass_priority();
        assert_eq!(s.action_space().kind, ActionSpaceKind::LookAndSelect);
        let owner = Observation::for_player(s.game(), PlayerId(0));
        let other = Observation::for_player(s.game(), PlayerId(1));
        assert!(owner
            .agent_cards
            .iter()
            .any(|c| c.zone == ZoneType::Library));
        assert!(other
            .opponent_cards
            .iter()
            .all(|c| c.zone != ZoneType::Library));
        let selected = s
            .action_space()
            .actions
            .iter()
            .find_map(|a| {
                if let Action::SelectCard { object, .. } = a {
                    Some(*object)
                } else {
                    None
                }
            })
            .unwrap();
        if forest {
            assert_eq!(s.game().state[selected].name, "Forest");
        }
        let index = s
            .action_space()
            .actions
            .iter()
            .position(|a| matches!(a,Action::SelectCard {object,..} if *object==selected))
            .unwrap();
        s.step_action(index);
        let id = permanent_of(&s, selected).unwrap();
        assert!(s.game().state.permanents[id].as_ref().unwrap().tapped);
        assert_eq!(
            s.action_space().kind,
            if forest {
                ActionSpaceKind::Learn
            } else {
                ActionSpaceKind::Priority
            }
        );
        settle(&mut s);
    }
}

#[test]
fn search_selection_or_decline_and_shuffle_restore_exactly_from_fork() {
    use managym::search_state::witness;
    let mut s = five_color_setup(&["Field Trip"]);
    cast(&mut s, "Field Trip");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    for select in [false, true] {
        let root = witness(s.game());
        let mut branch = s.game().clone();
        let mark = branch.clone();
        let index = branch
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|a| {
                if select {
                    matches!(a, Action::SelectCard { .. })
                } else {
                    matches!(a, Action::Decline { .. })
                }
            })
            .unwrap();
        branch.step(index).unwrap();
        assert_ne!(witness(&branch), root);
        branch = mark;
        assert_eq!(witness(&branch), root);
        assert_eq!(witness(s.game()), root);
    }
}

#[test]
fn resampled_private_search_choices_still_name_library_cards() {
    let mut s = five_color_setup(&["Field Trip"]);
    cast(&mut s, "Field Trip");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    for viewer in [PlayerId(0), PlayerId(1)] {
        for seed in 0..5 {
            let mut branch = s.game().clone();
            branch.determinize(viewer, seed).unwrap();
            let expected: BTreeSet<_> = branch
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0))
                .iter()
                .filter(|object| branch.state[**object].name == "Forest")
                .map(|object| branch.state[*object].id.0 as i32)
                .collect();
            let offered: BTreeSet<_> = branch
                .action_space()
                .unwrap()
                .actions
                .iter()
                .filter_map(|action| match action {
                    Action::SelectCard { object, .. } => Some(branch.state[*object].id.0 as i32),
                    _ => None,
                })
                .collect();
            assert_eq!(offered, expected);
            let owner = Observation::for_player(&branch, PlayerId(0));
            let visible = owner
                .agent_cards
                .iter()
                .filter(|object| object.zone == ZoneType::Library)
                .map(|object| object.id)
                .collect::<BTreeSet<_>>();
            let inspected = branch
                .state
                .zones
                .zone_objects(ZoneType::Library, PlayerId(0))
                .iter()
                .map(|object| branch.state[*object].id.0 as i32)
                .collect::<BTreeSet<_>>();
            assert_eq!(
                visible, inspected,
                "a search may inspect nonmatching library cards too"
            );
        }
    }
}

#[test]
fn library_search_semantic_command_replays_and_rejects_reuse_without_mutation() {
    use managym::decision::Command;
    use managym::search_state::witness;
    let mut s = five_color_setup(&["Field Trip"]);
    cast(&mut s, "Field Trip");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    let mut replay = s.game().clone();
    let frame = s.game().semantic_decision_frame().unwrap();
    let command = Command {
        command_id: "elemental-search".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[0].id.0,
        object_preconditions: vec![],
    };
    s.game_mut().execute_semantic_command(&command).unwrap();
    replay.execute_semantic_command(&command).unwrap();
    assert_eq!(witness(s.game()), witness(&replay));
    let after = witness(s.game());
    assert!(s.game_mut().execute_semantic_command(&command).is_err());
    assert_eq!(witness(s.game()), after);
}

#[test]
fn search_possible_worlds_refresh_private_candidates_without_exposing_library_cards() {
    use managym::possible_worlds::{MaterializeMode, PossibleWorldSpace};
    let mut s = five_color_setup(&["Field Trip"]);
    let hand = library_card(&s, 0, "Forest");
    move_card(&mut s, hand, ZoneType::Hand);
    cast(&mut s, "Field Trip");
    spend_colorless(&mut s);
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    let space = PossibleWorldSpace::for_viewer(s.game(), PlayerId(1));
    for index in 0..space.worlds().len() {
        let branch = space
            .materialize_index(
                s.game(),
                index,
                161,
                MaterializeMode::RefreshOpponentCommitment,
            )
            .unwrap();
        let observed = Observation::for_player(&branch, PlayerId(1));
        assert!(observed
            .opponent_cards
            .iter()
            .all(|object| object.zone != ZoneType::Library && object.zone != ZoneType::Hand));
        for action in &branch.action_space().unwrap().actions {
            if let Action::SelectCard { object, .. } = action {
                assert_eq!(branch.state.zones.zone_of(*object), Some(ZoneType::Library));
                assert_eq!(branch.state[*object].name, "Forest");
            }
        }
    }
}

#[test]
fn igneous_inspiration_deals_three_then_learns() {
    let mut s = Scenario::new(
        deck(&[("Mountain", 24), ("Igneous Inspiration", 16)]),
        deck(&[("Plains", 40)]),
        53,
    );
    force_lands(&mut s, 0, "Mountain", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Igneous Inspiration");
    s.advance_to_active_step(0, StepKind::Main);
    cast_only(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    s.pass_priority();
    s.pass_priority();
    s.assert_life(1, 17);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Learn);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
}

#[test]
fn pop_quiz_draws_then_learn_discard_draws() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Pop Quiz", 16)]),
        deck(&[("Plains", 40)]),
        51,
    );
    force_lands(&mut s, 0, "Island", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Pop Quiz");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    // "Draw a card" resolved, then the learn decision surfaces.
    let space = s.action_space();
    assert_eq!(space.kind, ActionSpaceKind::Learn);
    assert_eq!(space.player, Some(PlayerId(0)));
    // One action per hand card plus a decline.
    let hand_size = hand(&s, 0).len();
    assert_eq!(space.actions.len(), hand_size + 1);
    assert_eq!(
        space.actions.last().map(Action::action_type),
        Some(ActionType::DeclineChoice)
    );

    assert!(s.take_action_by_type(ActionType::LearnDiscard));
    // Discarded one, drew one: hand size unchanged; graveyard has the
    // discarded card + Pop Quiz.
    assert_eq!(hand(&s, 0).len(), hand_size);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 2);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
}

#[test]
fn pop_quiz_learn_can_be_declined_with_both_options_available() {
    let mut s = Scenario::with_sideboards(
        deck(&[("Island", 24), ("Pop Quiz", 16)]),
        deck(&[("Plains", 40)]),
        deck(&[("Yip Yip!", 1)]),
        BTreeMap::new(),
        52,
    );
    force_lands(&mut s, 0, "Island", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Pop Quiz");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Learn);
    for choice in [ActionType::LearnDiscard, ActionType::LearnTakeLesson] {
        assert!(s
            .action_space()
            .actions
            .iter()
            .any(|a| a.action_type() == choice));
    }
    let before = (hand(&s, 0), library(&s, 0));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!((hand(&s, 0), library(&s, 0)), before);
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1); // just Pop Quiz
}

#[test]
fn discard_then_draw_public_commitment_is_viewer_safe_and_authoritative() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Pop Quiz", 16)]),
        deck(&[("Plains", 40)]),
        52,
    );
    force_lands(&mut s, 0, "Island", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Pop Quiz");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    let root = s.game().clone();
    let frame = root.semantic_decision_frame().expect("discard frame");
    let non_actor = root
        .semantic_observation(PlayerId(1))
        .expect("non-actor Observation");
    assert!(non_actor.decision.is_none());
    assert!(non_actor.viewer_state["opponent_cards"]
        .as_array()
        .expect("opponent cards")
        .iter()
        .all(|object| object["zone"].as_i64() != Some(ZoneType::Hand as i64)));

    let (discard_id, discarded_card) = frame
        .offers
        .iter()
        .find_map(|offer| match &offer.public_commitment {
            Some(PublicCommitment::Discard { card: object }) => Some((offer.id.0, object.clone())),
            _ => None,
        })
        .expect("one hand card has a discard commitment");
    let decline_id = frame
        .offers
        .iter()
        .find(|offer| offer.public_commitment == Some(PublicCommitment::DeclineLearn))
        .expect("decline commitment")
        .id
        .0;

    let mut discard_branch = root.clone();
    let discard = discard_branch
        .execute_semantic_command(&Command {
            command_id: "public-commitment-discard".to_string(),
            expected_revision: frame.revision,
            offer_id: discard_id,
            object_preconditions: Vec::new(),
        })
        .expect("discard command executes");
    assert_eq!(
        discard.receipt.public_commitment,
        Some(PublicCommitment::Discard {
            card: discarded_card
        })
    );

    let mut decline_branch = root;
    let decline = decline_branch
        .execute_semantic_command(&Command {
            command_id: "public-commitment-decline".to_string(),
            expected_revision: frame.revision,
            offer_id: decline_id,
            object_preconditions: Vec::new(),
        })
        .expect("decline command executes");
    assert_eq!(
        decline.receipt.public_commitment,
        Some(PublicCommitment::DeclineLearn)
    );
}

#[test]
fn discard_public_commitment_materialization_rebuilds_hypothetical_hand() {
    let mut s = Scenario::new(
        deck(&[("Island", 24), ("Pop Quiz", 16)]),
        deck(&[("Plains", 40)]),
        53,
    );
    force_lands(&mut s, 0, "Island", 3);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Pop Quiz");
    s.advance_to_active_step(0, StepKind::Main);
    cast_and_resolve(&mut s);

    let root = s.game().clone();
    let root_witness = root.state.deterministic_hash();
    let root_cursor = root.semantic_event_cursor();
    let root_observation = viewer_observation(&root, PlayerId(1));
    let space = PossibleWorldSpace::for_viewer(&root, PlayerId(1));
    let world_index = space
        .worlds()
        .iter()
        .position(|world| world.hand.get("Island").copied().unwrap_or(0) > 0)
        .expect("one hypothesis contains Island");
    let world = &space.worlds()[world_index];
    let mut branch = space
        .materialize_index(
            &root,
            world_index,
            907,
            MaterializeMode::RefreshOpponentCommitment,
        )
        .expect("discard prompt materializes");
    let frame = branch.semantic_decision_frame().expect("refreshed frame");
    let mut commitments = BTreeMap::new();
    for offer in &frame.offers {
        if let Some(PublicCommitment::Discard { card: object }) = &offer.public_commitment {
            *commitments.entry(object.clone()).or_insert(0_u32) += 1;
        }
    }
    assert_eq!(commitments, world.hand);

    let island = frame
        .offers
        .iter()
        .find(|offer| {
            offer.public_commitment
                == Some(PublicCommitment::Discard {
                    card: "Island".to_string(),
                })
        })
        .expect("hypothetical Island offer");
    let transition = branch
        .execute_semantic_command(&Command {
            command_id: "materialized-public-commitment-discard".to_string(),
            expected_revision: frame.revision,
            offer_id: island.id.0,
            object_preconditions: Vec::new(),
        })
        .expect("hypothetical discard executes");
    assert_eq!(
        transition.receipt.public_commitment,
        Some(PublicCommitment::Discard {
            card: "Island".to_string()
        })
    );
    assert_eq!(root.state.deterministic_hash(), root_witness);
    assert_eq!(root.semantic_event_cursor(), root_cursor);
    assert_eq!(viewer_observation(&root, PlayerId(1)), root_observation);
}

#[test]
fn pop_quiz_learn_retrieves_owned_lesson_and_finalizes_once() {
    for lesson in [
        "Firebending Lesson",
        "It'll Quench Ya!",
        "Accumulate Wisdom",
        "Yip Yip!",
        "Fancy Footwork",
    ] {
        let mut s = Scenario::with_sideboards(
            deck(&[("Island", 24), ("Pop Quiz", 16)]),
            deck(&[("Plains", 40)]),
            deck(&[(lesson, 1)]),
            BTreeMap::new(),
            51,
        );
        force_lands(&mut s, 0, "Island", 3);
        clear_hand(&mut s, 0);
        s.force_card_in_hand(0, "Pop Quiz");
        s.advance_to_active_step(0, StepKind::Main);
        cast_and_resolve(&mut s);
        assert_eq!(s.action_space().kind, ActionSpaceKind::Learn);
        let card = s.game().state.players[0].sideboard[0];
        let library_before = library(&s, 0);
        let hand_before = hand(&s, 0).len();
        s.drain_events();
        assert!(s.take_action_by_type(ActionType::LearnTakeLesson));
        assert!(hand(&s, 0).contains(&s.game().state.object_of(card)));
        assert_eq!(hand(&s, 0).len(), hand_before + 1);
        assert_eq!(library(&s, 0), library_before);
        assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
        assert!(s.game().state.stack_objects.is_empty());
        let events = s.drain_events();
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(
                    event,
                    managym::flow::event::GameEvent::SpellResolved { .. }
                ))
                .count(),
            1
        );
        assert!(!events
            .iter()
            .any(|event| matches!(event, managym::flow::event::GameEvent::CardDrawn { .. })));
    }
}

#[test]
fn a_spent_lesson_is_still_in_the_game_and_not_offered_by_learn_again() {
    use crate::support::play::cast_card;

    let mut s = Scenario::with_sideboards(
        deck(&[
            ("Island", 20),
            ("Plains", 10),
            ("Pop Quiz", 8),
            ("Gray Ogre", 2),
        ]),
        deck(&[("Plains", 40)]),
        deck(&[("Yip Yip!", 1)]),
        BTreeMap::new(),
        52,
    );
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.advance_to_active_step(0, StepKind::Main);
    clear_hand(&mut s, 0);
    s.game_mut().mana_payment[0] = managym::state::player::ManaPayment::Auto;
    s.set_player_mana_pool(0, "2U");
    let lesson = s
        .game()
        .state
        .object_of(s.game().state.players[0].sideboard[0]);
    cast(&mut s, "Pop Quiz");
    crate::support::play::resolve_top(&mut s);
    assert!(s.take_action_by_type(ActionType::LearnTakeLesson));
    let in_hand = now(&s, lesson);
    s.set_player_mana_pool(0, "W");
    cast_card(&mut s, in_hand);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Graveyard));
    s.set_player_mana_pool(0, "2U");
    cast(&mut s, "Pop Quiz");
    crate::support::play::resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Learn);
    assert!(s
        .action_space()
        .actions
        .iter()
        .all(|a| a.action_type() != ActionType::LearnTakeLesson));
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(zone_of(&s, lesson), Some(ZoneType::Graveyard));
}

#[test]
fn professors_enter_and_offer_learn_before_priority_returns() {
    for name in ["Professor of Symbology", "Gnarled Professor"] {
        let mut s = five_color_setup(&[name]);
        cast(&mut s, name);
        spend_colorless(&mut s);
        pass_until(&mut s, ActionSpaceKind::Learn);
        assert_eq!(s.battlefield_permanents_named(0, name).len(), 1);
        settle(&mut s);
    }
}

/// Waterfall Aerialist with ward on player 0's battlefield; player 1 casts
/// Lightning Bolt at it and the ward trigger resolves to its pay-or-not.
fn ward_setup(seed: u64, p1_mountains: usize) -> (Scenario, PermanentId) {
    let mut s = Scenario::new(
        deck(&[
            ("Island", 12),
            ("Mountain", 12),
            ("Waterfall Aerialist", 8),
            ("Lightning Bolt", 8),
        ]),
        deck(&[("Mountain", 24), ("Lightning Bolt", 16)]),
        seed,
    );
    let aerialist = s.force_permanent_on_battlefield(0, "Waterfall Aerialist");
    force_lands(&mut s, 1, "Mountain", p1_mountains);
    clear_hand(&mut s, 0);
    clear_hand(&mut s, 1);
    s.force_card_in_hand(1, "Lightning Bolt");
    s.advance_to_active_step(1, StepKind::Main);
    cast_only(&mut s); // P1 casts Lightning Bolt
    s.choose_target_named("Waterfall Aerialist");
    // Ward trigger goes on the stack above the bolt; let it resolve.
    s.pass_priority();
    s.pass_priority();
    (s, aerialist)
}

#[test]
fn ward_asks_spell_controller_and_counters_on_decline() {
    let (mut s, aerialist) = ward_setup(101, 3);
    let space = s.action_space().clone();
    assert_eq!(space.kind, ActionSpaceKind::PayOrNot);
    assert_eq!(
        space.player,
        Some(PlayerId(1)),
        "the bolt's controller pays"
    );
    assert!(s.take_action_by_type(ActionType::DeclineChoice));

    // The bolt was countered.
    assert_eq!(s.game().state.stack_objects.len(), 0);
    assert_eq!(s.zone_size(1, ZoneType::Graveyard), 1);
    assert_eq!(permanent(&s, aerialist).damage, 0);
}

#[test]
fn ward_paid_lets_the_spell_resolve() {
    let (mut s, _aerialist) = ward_setup(102, 3);
    assert_eq!(s.action_space().kind, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::PayCost));
    s.pass_priority();
    s.pass_priority();
    // Bolt resolved: 3 damage kills the 3/1 Aerialist (lethal SBA).
    assert_eq!(
        s.battlefield_permanents_named(0, "Waterfall Aerialist")
            .len(),
        0
    );
    assert_eq!(s.zone_size(0, ZoneType::Graveyard), 1);
}

#[test]
fn each_targeted_aerialist_demands_its_own_ward_payment() {
    use managym::state::player::ManaPayment;

    for pay_both in [false, true] {
        let mut s = five_color_setup(&["Arc Trail", "Waterfall Aerialist"]);
        s.game_mut().mana_payment[0] = ManaPayment::Auto;
        let aerialists = [0, 1].map(|_| s.force_permanent_on_battlefield(1, "Waterfall Aerialist"));
        s.set_player_mana_pool(0, "5R");
        cast(&mut s, "Arc Trail");
        for target in aerialists {
            assert!(s.choose_target(Target::Permanent(target)));
        }
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert!(s.take_action_by_type(ActionType::PayCost));
        assert_eq!(s.game().state.players[0].mana_pool.total(), 2);
        pass_until(&mut s, ActionSpaceKind::PayOrNot);
        assert!(s.take_action_by_type(if pay_both {
            ActionType::PayCost
        } else {
            ActionType::DeclineChoice
        }));
        settle(&mut s);
        assert_eq!(
            s.battlefield_permanents_named(1, "Waterfall Aerialist")
                .len(),
            if pay_both { 0 } else { 2 }
        );
        assert_eq!(
            s.game().state.players[0].mana_pool.total(),
            if pay_both { 0 } else { 2 }
        );
    }
}

#[test]
fn ward_does_not_trigger_for_controllers_own_spell() {
    let mut s = Scenario::new(
        deck(&[
            ("Island", 12),
            ("Mountain", 12),
            ("Waterfall Aerialist", 8),
            ("Lightning Bolt", 8),
        ]),
        deck(&[("Plains", 40)]),
        103,
    );
    let _aerialist = s.force_permanent_on_battlefield(0, "Waterfall Aerialist");
    force_lands(&mut s, 0, "Mountain", 1);
    clear_hand(&mut s, 0);
    s.force_card_in_hand(0, "Lightning Bolt");
    s.advance_to_active_step(0, StepKind::Main);
    cast_only(&mut s);
    s.choose_target_named("Waterfall Aerialist");
    s.pass_priority();
    s.pass_priority();
    // No ward pay-or-not; the bolt resolved directly and killed the 3/1.
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(
        s.battlefield_permanents_named(0, "Waterfall Aerialist")
            .len(),
        0
    );
}

#[test]
fn foundations_5f_burrog_befuddler() {
    use crate::support::game::five_color_setup;
    use managym::flow::turn::StepKind;
    use managym::state::game_object::Target;
    let mut s = five_color_setup(&["Burrog Befuddler", "Gray Ogre"]);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    crate::enter_choosing(
        &mut s,
        "Burrog Befuddler",
        &[Target::Permanent(theirs)],
        Target::Permanent(theirs),
    );
    assert_eq!(s.game().characteristics(theirs).pt(), (1, 2));
    assert_eq!(s.game().characteristics(ours).pt(), (2, 2));
    s.advance_to_active_step(1, StepKind::Main);
    assert_eq!(s.game().characteristics(theirs).pt(), (2, 2));
}

/// "When this creature enters, you may search your library for a basic land
/// card, reveal it, then shuffle and put that card on top": only basic lands
/// are offered; the revealed card ends on top, publicly known there; declining
/// the search leaves the library alone, and finding nothing still shuffles.
#[test]
fn foundations_5f_campus_guide() {
    use crate::support::{
        game::{five_color_setup, put_onto_battlefield},
        inspect::{library, library_top, offered_cards},
        play::{choose_mode, fork_selecting, pass_until, settle},
    };
    use managym::{
        agent::action::ActionSpaceKind, flow::event::GameEvent, state::game_object::PlayerId,
    };
    let mut s = five_color_setup(&["Campus Guide", "Gray Ogre"]);
    put_onto_battlefield(&mut s, 0, "Campus Guide");
    pass_until(&mut s, ActionSpaceKind::Modal);
    let order = library(&s, 0);
    let mut decline = s.clone();
    choose_mode(&mut decline, 1);
    settle(&mut decline);
    assert_eq!(library(&decline, 0), order);

    choose_mode(&mut s, 0);
    let offered = offered_cards(&s);
    assert!(!offered.is_empty());
    assert!(offered
        .iter()
        .all(|id| s.game().state[*id].types.is_land() && s.game().state[*id].name != "Gray Ogre"));
    let mut fail = s.clone();
    settle(&mut fail);
    assert_ne!(library(&fail, 0), order, "finding nothing still shuffles");
    assert!(fail.game().state.players[0].known_library.public.is_empty());

    let forest = *offered
        .iter()
        .find(|id| s.game().state[**id].name == "Forest")
        .unwrap();
    let definition = s.game().state[forest].definition_id;
    let cursor = s.game().state.events.len();
    let mut fork = fork_selecting(&s, forest);
    settle(&mut fork);
    let top = library_top(&fork, 0);
    assert_eq!(top, crate::support::inspect::now(&fork, forest));
    assert_ne!(
        top, forest,
        "the revealed Forest moved to the top (CR 701.20d)"
    );
    assert!(fork.game().state.events.iter().skip(cursor).any(|event| matches!(
        event,
        GameEvent::CardRevealed { owner: PlayerId(0), definition: shown } if *shown == definition
    )));
    let known = &fork.game().state.players[0].known_library;
    assert_eq!(known.public.get(&0), Some(&definition));
    assert_eq!(known.own.get(&0), Some(&definition));
}

/// Campus Guide's search under Melek, Izzet Paragon (CR 701.24b): the
/// revealed Forest is the only card either instruction shows, whether it was
/// buried (a new object on top) or already on top (the same object, with no
/// second reveal from Melek).
#[test]
fn cr_701_24b_campus_guide_never_shows_melek_the_shuffled_top() {
    use crate::support::{
        game::{pin_top, put_onto_battlefield},
        inspect::library_top,
        play::{choose_mode, fork_selecting},
    };
    use managym::{flow::event::GameEvent, state::game_object::PlayerId};
    let reveals = |s: &Scenario, cursor: usize| -> Vec<_> {
        s.game()
            .state
            .events
            .iter()
            .skip(cursor)
            .filter_map(|event| match *event {
                GameEvent::CardRevealed {
                    owner: PlayerId(0),
                    definition,
                } => Some(definition),
                _ => None,
            })
            .collect()
    };
    let trigger = |on_top: bool| {
        let mut s = five_color_setup(&["Campus Guide", "Melek, Izzet Paragon", "Gray Ogre"]);
        s.force_permanent_on_battlefield(0, "Melek, Izzet Paragon");
        let [top] = pin_top(&mut s, &[if on_top { "Forest" } else { "Gray Ogre" }])
            .try_into()
            .unwrap();
        s.game_mut().scenario_refresh_priority().unwrap();
        put_onto_battlefield(&mut s, 0, "Campus Guide");
        pass_until(&mut s, ActionSpaceKind::Modal);
        choose_mode(&mut s, 0);
        (s, top)
    };

    let (s, top) = trigger(true);
    let definition = s.game().state[top].definition_id;
    let cursor = s.game().state.events.len();
    let mut same = fork_selecting(&s, top);
    settle(&mut same);
    assert_eq!(library_top(&same, 0), top);
    assert_eq!(reveals(&same, cursor), [definition]);

    let (s, ogre) = trigger(false);
    let forest = library_card(&s, 0, "Forest");
    let definition = s.game().state[forest].definition_id;
    let cursor = s.game().state.events.len();
    let mut found = fork_selecting(&s, forest);
    settle(&mut found);
    let placed = library_top(&found, 0);
    assert_eq!(placed, now(&found, forest));
    assert_ne!(placed, forest, "the revealed Forest changed rank");
    assert_ne!(now(&found, ogre), ogre, "the revealed Ogre was shuffled");
    assert!(reveals(&found, cursor)
        .iter()
        .all(|shown| *shown == definition));
}

#[test]
fn foundations_stack_copy_teach_waits_for_the_next_instant_or_sorcery() {
    use crate::support::play::resolve_top;
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&["Teach by Example", "Gray Ogre", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Teach by Example");
    settle(&mut s);
    cast(&mut s, "Gray Ogre");
    settle(&mut s);
    assert_eq!(s.battlefield_permanents_named(0, "Gray Ogre").len(), 1);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    resolve_top(&mut s);
    assert!(s.choose_target(Target::Player(PlayerId(0))));
    settle(&mut s);
    assert_eq!((s.life(0), s.life(1)), (17, 17));
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Player(PlayerId(1))));
    settle(&mut s);
    assert_eq!(s.life(1), 14);
}

#[test]
fn foundations_stack_copy_retained_ward_target_can_counter_the_copy() {
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&["Teach by Example", "Lightning Bolt", "Waterfall Aerialist"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let aerialist = s.force_permanent_on_battlefield(1, "Waterfall Aerialist");
    cast(&mut s, "Teach by Example");
    settle(&mut s);
    cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(aerialist)));
    // Opponent's ward goes above the active player's delayed copy trigger.
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    pass_until(&mut s, ActionSpaceKind::ChooseTarget);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    settle(&mut s);
    assert_eq!(
        s.battlefield_permanents_named(1, "Waterfall Aerialist"),
        [aerialist]
    );
}

#[test]
fn ward_keeps_the_original_mana_receipt_when_its_trigger_finishes() {
    use crate::support::inspect::top_spell;
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Lightning Bolt", "Waterfall Aerialist"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let aerialist = s.force_permanent_on_battlefield(1, "Waterfall Aerialist");
    let bolt = cast(&mut s, "Lightning Bolt");
    assert!(s.choose_target(Target::Permanent(aerialist)));
    let spell = top_spell(&s).object;
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));

    assert!(s.game().state.stack_objects.is_empty());
    assert_eq!(zone_of(&s, bolt), Some(ZoneType::Graveyard));
    let lki = &s.game().state.spell_lki[&spell];
    assert_eq!(lki.spent.total(), 1);
}

#[test]
fn ward_counter_preserves_the_copy_and_groups_later_forest_payments() {
    use crate::support::{
        game::five_color_unfunded_setup,
        inspect::top_spell,
        play::{activate, choose_mode, resolve_top},
    };
    use managym::state::player::ManaPayment;

    let mut s = five_color_unfunded_setup(&[
        "Teach by Example",
        "Giant Growth",
        "Emerald Charm",
        "Gray Ogre",
        "Sundial of the Infinite",
        "Waterfall Aerialist",
    ]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    let aerialist = s.force_permanent_on_battlefield(1, "Waterfall Aerialist");
    let ogre = s.force_permanent_on_battlefield(0, "Gray Ogre");
    s.set_player_mana_pool(0, "UU");
    cast(&mut s, "Teach by Example");
    settle(&mut s);

    let forests: [_; 3] = std::array::from_fn(|_| s.force_permanent_on_battlefield(0, "Forest"));
    let growth = cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(aerialist)));
    let spell = top_spell(&s).object;
    let paid_forest = forests
        .into_iter()
        .find(|&forest| permanent(&s, forest).tapped)
        .expect("Giant Growth was paid for with a Forest");
    pass_until(&mut s, ActionSpaceKind::PayOrNot);
    assert!(s.take_action_by_type(ActionType::DeclineChoice));
    assert_eq!(zone_of(&s, growth), Some(ZoneType::Graveyard));
    let [StackObject::TriggeredAbility(teach)] = s.game().state.stack_objects.as_slice() else {
        panic!("only Teach by Example's delayed trigger remains");
    };
    let copy = teach.departed.as_ref().expect("trigger retains the copy");
    let copied = copy.spell().expect("trigger retains a spell copy");
    assert_eq!(copied.spell.object, spell);
    assert_eq!(copied.spell.answers.chosen, [Target::Permanent(aerialist)]);
    assert!(copied.spell.spent.mana().is_empty());
    assert_eq!(s.game().state.spell_lki[&spell].spent.total(), 1);
    let copy = std::sync::Arc::downgrade(copy);

    let mut ended = s.clone();
    assert_eq!(copy.strong_count(), 2, "each fork owns the waiting copy");
    let sundial = ended.force_permanent_on_battlefield(0, "Sundial of the Infinite");
    activate(&mut ended, sundial, 0);
    resolve_top(&mut ended);
    assert!(ended.game().state.stack_objects.is_empty());
    assert_eq!(ended.game().state.spell_lki[&spell].spent.total(), 1);
    assert_eq!(
        copy.strong_count(),
        1,
        "ending the turn drops the fork's copy"
    );

    // Untap the original mana source while the first Growth's copy trigger waits.
    cast(&mut s, "Emerald Charm");
    choose_mode(&mut s, 0);
    assert!(s.choose_target(Target::Permanent(paid_forest)));
    resolve_top(&mut s);
    assert!(!permanent(&s, paid_forest).tapped);
    assert_eq!(s.untapped_permanents_named(0, "Forest"), 2);

    s.game_mut().mana_payment[0] = ManaPayment::Manual;
    cast(&mut s, "Giant Growth");
    assert!(s.choose_target(Target::Permanent(ogre)));
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    resolve_top(&mut s);

    resolve_top(&mut s);
    assert!(s.choose_target(Target::Permanent(ogre)));
    settle(&mut s);
    assert_eq!(s.game().characteristics(ogre).pt(), (8, 8));
    assert_eq!(
        copy.strong_count(),
        0,
        "finishing the trigger drops the copy"
    );
}

#[test]
fn foundations_stack_copy_teach_and_storm_do_not_count_their_copies_as_casts() {
    use managym::state::player::ManaPayment;
    let mut s = five_color_setup(&["Teach by Example", "Thousand-Year Storm", "Lightning Bolt"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    s.force_permanent_on_battlefield(0, "Thousand-Year Storm");
    cast(&mut s, "Teach by Example");
    settle(&mut s);
    // The first Bolt has one copy from each trigger. The second has two
    // from Storm, counting only Teach and the first Bolt as earlier casts.
    for life in [11, 2] {
        cast(&mut s, "Lightning Bolt");
        assert!(s.choose_target(Target::Player(PlayerId(1))));
        settle(&mut s);
        assert_eq!(s.life(1), life);
    }
}

#[test]
fn deadly_brew_both_players_choose_before_sacrificing_and_only_another_card_returns() {
    use crate::support::{
        game::move_from_library,
        inspect::{card_of, offered_cards},
        play::select_card,
    };
    let mut s = five_color_setup(&["Deadly Brew", "Gray Ogre", "Craw Wurm"]);
    let land = move_from_library(&mut s, 0, "Forest", ZoneType::Graveyard);
    let theirs = s.force_permanent_on_battlefield(1, "Gray Ogre");
    let theirs = card_of(&s, theirs);
    let root = s.snapshot();
    // Only the opponent sacrifices: a permanent card already in our graveyard stays there.
    cast(&mut s, "Deadly Brew");
    crate::support::play::resolve_top(&mut s);
    assert_eq!(s.action_space().kind, ActionSpaceKind::Priority);
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, land), Some(ZoneType::Graveyard));

    s.restore(&root);
    let ours = s.force_permanent_on_battlefield(0, "Gray Ogre");
    crate::make_planeswalker(&mut s, ours);
    crate::support::game::set_counters(
        &mut s,
        ours,
        managym::state::permanent::CounterKind::Loyalty,
        3,
    );
    let ours = card_of(&s, ours);
    let ours_kept = s.force_permanent_on_battlefield(0, "Craw Wurm");
    let theirs_kept = s.force_permanent_on_battlefield(1, "Craw Wurm");
    let (ours_kept, theirs_kept) = (card_of(&s, ours_kept), card_of(&s, theirs_kept));
    cast(&mut s, "Deadly Brew");
    pass_until(&mut s, ActionSpaceKind::LookAndSelect);
    assert_eq!(s.action_space().player, Some(PlayerId(0)));
    assert_eq!(offered_cards(&s), [ours, ours_kept]);
    assert!(!s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    select_card(&mut s, ours);
    assert_eq!(s.action_space().player, Some(PlayerId(1)));
    assert_eq!(zone_of(&s, ours), Some(ZoneType::Battlefield));
    assert_eq!(offered_cards(&s), [theirs, theirs_kept]);
    select_card(&mut s, theirs);
    assert_eq!(zone_of(&s, ours), Some(ZoneType::Graveyard));
    assert_eq!(zone_of(&s, theirs), Some(ZoneType::Graveyard));
    assert_eq!(offered_cards(&s), [land]);
    assert!(s
        .action_space()
        .actions
        .iter()
        .any(|a| matches!(a, Action::Decline { .. })));
    select_card(&mut s, land);
    settle(&mut s);
    assert_eq!(zone_of(&s, land), Some(ZoneType::Hand));
}

#[test]
fn teach_by_example_copies_a_targetless_spell() {
    use crate::support::{inspect::hand, play::resolve_top};
    use managym::state::player::ManaPayment;

    let mut s = five_color_setup(&["Teach by Example", "Divination"]);
    s.game_mut().mana_payment[0] = ManaPayment::Auto;
    cast(&mut s, "Teach by Example");
    settle(&mut s);
    cast(&mut s, "Divination");
    let before = hand(&s, 0).len();
    resolve_top(&mut s);
    assert_eq!(s.game().state.stack_objects.len(), 2);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 2);
    resolve_top(&mut s);
    assert_eq!(hand(&s, 0).len(), before + 4);
}

#[test]
fn codie_forbids_permanent_spells_and_cascades_from_the_next_cast() {
    use crate::support::game::{
        clear_summoning_sickness, five_color_setup, force_new_card_in_hand, pin_top,
    };
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, castable, settle, spend_colorless, tap_for_mana};
    use managym::state::{
        game_object::{PlayerId, Target},
        zone::ZoneType,
    };

    let mut s = five_color_setup(&[
        "Codie, Vociferous Codex",
        "Gray Ogre",
        "Think Twice",
        "Lightning Bolt",
        "Craw Wurm",
    ]);
    let codie = s.force_permanent_on_battlefield(0, "Codie, Vociferous Codex");
    clear_summoning_sickness(&mut s, codie);
    let ogre = force_new_card_in_hand(&mut s, 0, "Gray Ogre");
    assert!(!castable(&mut s, ogre));
    // Top down: a creature, an instant with equal mana value, then a cheaper one.
    let pinned = pin_top(&mut s, &["Craw Wurm", "Think Twice", "Lightning Bolt"]);
    s.allow_priority_floats();
    tap_for_mana(&mut s, codie);
    spend_colorless(&mut s);
    // The mana ability has one way to produce its mana.
    s.step_action(0);
    spend_colorless(&mut s);
    cast(&mut s, "Think Twice");
    spend_colorless(&mut s);
    settle(&mut s);
    // Mana value 3 finds only the Bolt; the others go to the bottom.
    assert_eq!(zone_of(&s, pinned[2]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, pinned[1]), Some(ZoneType::Library));
    let bolt = crate::support::inspect::now(&s, pinned[2]);
    crate::support::play::cast_card(&mut s, bolt);
    s.choose_target(Target::Player(PlayerId(1)));
    settle(&mut s);
    s.assert_life(1, 17);
}

/// Codie ready on an empty hand, its mana ability already activated unless
/// `activate` is false.
fn codie_table(
    extra: &[&str],
) -> (
    crate::support::game::Scenario,
    managym::state::game_object::PermanentId,
) {
    use crate::support::game::{clear_hand, clear_summoning_sickness, five_color_setup};
    let mut names = vec!["Codie, Vociferous Codex"];
    names.extend_from_slice(extra);
    let mut s = five_color_setup(&names);
    clear_hand(&mut s, 0);
    let codie = s.force_permanent_on_battlefield(0, "Codie, Vociferous Codex");
    clear_summoning_sickness(&mut s, codie);
    s.allow_priority_floats();
    (s, codie)
}

fn activate_codie(
    s: &mut crate::support::game::Scenario,
    codie: managym::state::game_object::PermanentId,
) {
    use crate::support::play::{spend_colorless, tap_for_mana};
    tap_for_mana(s, codie);
    spend_colorless(s);
    s.step_action(0);
    spend_colorless(s);
}

#[test]
fn codie_forbids_every_permanent_spell_but_not_lands_or_instants() {
    use crate::support::game::force_new_card_in_hand;
    use crate::support::inspect::can_play_land;
    use crate::support::play::castable;

    let (mut s, _) = codie_table(&[
        "Gray Ogre",
        "Sol Ring",
        "Pacifism",
        "Lightning Bolt",
        "Forest",
    ]);
    for permanent in ["Gray Ogre", "Sol Ring", "Pacifism"] {
        let card = force_new_card_in_hand(&mut s, 0, permanent);
        assert!(!castable(&mut s, card), "{permanent}");
    }
    let bolt = force_new_card_in_hand(&mut s, 0, "Lightning Bolt");
    assert!(castable(&mut s, bolt));
    let forest = force_new_card_in_hand(&mut s, 0, "Forest");
    s.game_mut().scenario_refresh_priority().unwrap();
    assert!(can_play_land(&s, forest));
}

#[test]
fn codie_mana_ability_uses_no_stack_and_its_trigger_resolves_before_the_spell() {
    use crate::support::game::pin_top;
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, spend_colorless};
    use managym::state::zone::ZoneType;

    let (mut s, codie) = codie_table(&["Think Twice", "Lightning Bolt"]);
    let pinned = pin_top(&mut s, &["Lightning Bolt"]);
    activate_codie(&mut s, codie);
    assert!(s.game().state.stack_objects.is_empty());
    cast(&mut s, "Think Twice");
    spend_colorless(&mut s);
    // The spell and Codie's trigger above it.
    assert_eq!(s.game().state.stack_objects.len(), 2);
    s.pass_priority();
    s.pass_priority();
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Exile));
    assert_eq!(s.game().state.stack_objects.len(), 1);
}

#[test]
fn codie_reads_the_mana_cost_not_the_cost_paid() {
    use crate::support::game::pin_top;
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, settle, spend_colorless};
    use managym::state::zone::ZoneType;

    let (mut s, codie) = codie_table(&[
        "Think Twice",
        "Lightning Bolt",
        "Thalia, Guardian of Thraben",
    ]);
    s.force_permanent_on_battlefield(1, "Thalia, Guardian of Thraben");
    activate_codie(&mut s, codie);
    let pinned = pin_top(&mut s, &["Think Twice", "Lightning Bolt"]);
    // Four mana is paid for a spell whose mana value is three.
    cast(&mut s, "Think Twice");
    spend_colorless(&mut s);
    settle(&mut s);
    assert_ne!(zone_of(&s, pinned[0]), Some(ZoneType::Exile));
    assert_eq!(zone_of(&s, pinned[1]), Some(ZoneType::Exile));
}

#[test]
fn codie_finding_nothing_leaves_the_whole_library() {
    use crate::support::play::{cast, settle, spend_colorless};
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;

    let (mut s, codie) = codie_table(&["Lightning Bolt"]);
    activate_codie(&mut s, codie);
    let before = s.game().state.zones.size(ZoneType::Library, PlayerId(0));
    cast(&mut s, "Lightning Bolt");
    s.choose_target(Target::Player(PlayerId(1)));
    spend_colorless(&mut s);
    // The cast took the only Bolt out of the library.
    let after_cast = s.game().state.zones.size(ZoneType::Library, PlayerId(0));
    settle(&mut s);
    assert!(after_cast <= before);
    assert_eq!(
        s.game().state.zones.size(ZoneType::Library, PlayerId(0)),
        after_cast
    );
    assert_eq!(s.game().state.zones.size(ZoneType::Exile, PlayerId(0)), 0);
}

#[test]
fn codie_found_card_left_uncast_stays_in_exile() {
    use crate::support::game::pin_top;
    use crate::support::inspect::zone_of;
    use crate::support::play::{cast, settle, spend_colorless};
    use managym::flow::turn::StepKind;
    use managym::state::zone::ZoneType;

    let (mut s, codie) = codie_table(&["Think Twice", "Lightning Bolt"]);
    activate_codie(&mut s, codie);
    let pinned = pin_top(&mut s, &["Lightning Bolt"]);
    cast(&mut s, "Think Twice");
    spend_colorless(&mut s);
    settle(&mut s);
    s.advance_to_active_step(1, StepKind::Upkeep);
    assert_eq!(zone_of(&s, pinned[0]), Some(ZoneType::Exile));
}

#[test]
fn archmage_emeritus_draws_for_a_cast_and_for_each_storm_copy() {
    use crate::support::game::five_color_setup;
    use crate::support::play::{cast, settle, spend_colorless};
    use managym::state::game_object::{PlayerId, Target};
    use managym::state::zone::ZoneType;

    let mut s = five_color_setup(&["Archmage Emeritus", "Brain Freeze", "Dark Ritual"]);
    s.force_permanent_on_battlefield(0, "Archmage Emeritus");
    let hand =
        |s: &crate::support::game::Scenario| s.game().state.zones.size(ZoneType::Hand, PlayerId(0));
    let start = hand(&s);
    cast(&mut s, "Dark Ritual");
    settle(&mut s);
    // The cast card came into the hand and left it; magecraft drew one.
    assert_eq!(hand(&s), start + 1);
    cast(&mut s, "Dark Ritual");
    settle(&mut s);
    assert_eq!(hand(&s), start + 2);
    cast(&mut s, "Brain Freeze");
    s.choose_target(Target::Player(PlayerId(1)));
    spend_colorless(&mut s);
    settle(&mut s);
    // One for casting Brain Freeze and one for each of its two storm copies.
    assert_eq!(hand(&s), start + 5);
}

#[test]
fn archmage_emeritus_draws_for_casting_a_card_copy_but_not_for_making_it() {
    use crate::support::game::{five_color_setup, force_new_card_in_hand};
    use crate::support::play::{cast_card, spend_colorless};
    use managym::agent::action::{Action, ActionSpaceKind};
    use managym::state::game_object::PlayerId;
    use managym::state::zone::ZoneType;

    for cast_the_copy in [false, true] {
        let mut s = five_color_setup(&["Archmage Emeritus", "Uldaros Theorix", "Dark Ritual"]);
        s.force_permanent_on_battlefield(0, "Archmage Emeritus");
        crate::support::game::plant_in_graveyard(&mut s, 0, "Dark Ritual");
        let uldaros = force_new_card_in_hand(&mut s, 0, "Uldaros Theorix");
        let library = |s: &crate::support::game::Scenario| {
            s.game().state.zones.size(ZoneType::Library, PlayerId(0))
        };
        let start = library(&s);
        cast_card(&mut s, uldaros);
        spend_colorless(&mut s);
        for _ in 0..40 {
            let actions = &s.action_space().actions;
            if s.action_space().kind == ActionSpaceKind::Priority
                && s.game().state.stack_objects.is_empty()
            {
                break;
            }
            let cast = actions
                .iter()
                .position(|a| matches!(a, Action::CastSpell { .. }));
            let decline = actions
                .iter()
                .position(|a| matches!(a, Action::Decline { .. }));
            let choice = match s.action_space().kind {
                ActionSpaceKind::Priority => actions.len() - 1,
                _ if cast_the_copy => cast.unwrap_or(0),
                _ => decline.unwrap_or(0),
            };
            s.step_action(choice);
        }
        assert_eq!(start - library(&s), usize::from(cast_the_copy));
    }
}

#[test]
fn fracture_destroys_artifact_enchantment_or_planeswalker_but_not_a_creature() {
    use crate::support::play::{cast, settle, spend_colorless};
    let mut s = five_color_setup(&["Fracture", "Gray Ogre", "Sol Ring"]);
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    s.force_permanent_on_battlefield(1, "Sol Ring");
    cast(&mut s, "Fracture");
    let offered = crate::support::inspect::offered_targets(&s);
    assert_eq!(offered.len(), 1, "{offered:?}");
    assert!(s.choose_target(offered[0].clone()));
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s.battlefield_permanents_named(1, "Sol Ring").is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
}

#[test]
fn culling_ritual_destroys_cheap_nonland_permanents_only() {
    use crate::support::play::{cast_owned, spend_colorless};
    let mut s = five_color_setup(&["Culling Ritual", "Llanowar Elves", "Gray Ogre"]);
    s.force_permanent_on_battlefield(1, "Llanowar Elves");
    s.force_permanent_on_battlefield(1, "Gray Ogre");
    let lands = s.zone_size(1, managym::state::zone::ZoneType::Battlefield);
    cast_owned(&mut s, "Culling Ritual");
    spend_colorless(&mut s);
    settle(&mut s);
    assert!(s
        .battlefield_permanents_named(1, "Llanowar Elves")
        .is_empty());
    assert_eq!(s.battlefield_permanents_named(1, "Gray Ogre").len(), 1);
    assert_eq!(
        s.zone_size(1, managym::state::zone::ZoneType::Battlefield),
        lands - 1
    );
}

#[test]
fn expressive_iteration_keeps_one_bottoms_one_and_exiles_one_playable() {
    use crate::support::{
        game::pin_top,
        play::{cast_owned, select_card, spend_colorless},
    };
    use managym::state::zone::ZoneType;
    let mut s = five_color_setup(&[
        "Expressive Iteration",
        "Craw Wurm",
        "Gray Ogre",
        "Llanowar Elves",
    ]);
    let top = pin_top(&mut s, &["Craw Wurm", "Gray Ogre", "Llanowar Elves"]);
    cast_owned(&mut s, "Expressive Iteration");
    spend_colorless(&mut s);
    s.pass_priority();
    s.pass_priority();
    select_card(&mut s, top[0]);
    select_card(&mut s, top[1]);
    settle(&mut s);
    assert_eq!(zone_of(&s, top[0]), Some(ZoneType::Hand));
    assert_eq!(zone_of(&s, top[1]), Some(ZoneType::Library));
    assert_eq!(zone_of(&s, top[2]), Some(ZoneType::Exile));
}

#[test]
fn crackle_with_power_deals_five_times_x_to_each_chosen_target() {
    use crate::support::play::{cast_owned, choose_mode, spend_colorless};
    let mut s = five_color_setup(&["Crackle with Power"]);
    s.set_player_mana_pool(0, "RRRRR");
    cast_owned(&mut s, "Crackle with Power");
    choose_mode(&mut s, 1);
    assert!(s.choose_target(managym::state::game_object::Target::Player(
        managym::state::game_object::PlayerId(1)
    )));
    spend_colorless(&mut s);
    settle(&mut s);
    assert_eq!(s.life(1), 15);
}

const STADIUM: &str = "Strixhaven Stadium";

fn stadium_attack(counters: i32) -> (Scenario, PermanentId) {
    let mut s = crate::support::game::combat_priority_setup(&[STADIUM, "Serra Angel"]);
    let stadium = s.force_permanent_on_battlefield(0, STADIUM);
    crate::support::game::set_counters(&mut s, stadium, CounterKind::Point, counters);
    let angel = s.force_permanent_on_battlefield(0, "Serra Angel");
    crate::support::game::clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(0, StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, angel);
    s.advance_to_active_step(0, StepKind::CombatDamage);
    settle(&mut s);
    (s, stadium)
}

/// Ruling 2021-04-16: a creature dealing combat damage to an opponent adds one
/// point counter.
#[test]
fn strixhaven_stadium_counts_combat_damage_to_an_opponent() {
    let (s, stadium) = stadium_attack(2);
    assert_eq!(
        crate::support::inspect::counters_of(&s, stadium, CounterKind::Point),
        3
    );
}

/// Ruling 2021-04-16: the tenth counter from combat damage removes them all and
/// the damaged opponent loses the game.
#[test]
fn strixhaven_stadium_tenth_counter_from_combat_damage_wins() {
    let (s, stadium) = stadium_attack(9);
    assert_eq!(
        crate::support::inspect::counters_of(&s, stadium, CounterKind::Point),
        0
    );
    s.assert_winner(0);
}

/// Ruling 2021-04-16: tapping for mana puts a counter but never checks for ten.
#[test]
fn strixhaven_stadium_mana_ability_never_wins() {
    let mut s = crate::support::game::combat_priority_setup(&[STADIUM]);
    let stadium = s.force_permanent_on_battlefield(0, STADIUM);
    crate::support::game::set_counters(&mut s, stadium, CounterKind::Point, 9);
    s.game_mut().scenario_refresh_priority().unwrap();
    crate::support::play::choose(
        &mut s,
        |a| matches!(a, Action::ActivateAbility { permanent, .. } if *permanent == stadium),
    );
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::counters_of(&s, stadium, CounterKind::Point),
        10
    );
    assert!(!s.game().is_game_over());
}

/// A creature dealing combat damage to you removes a point counter.
#[test]
fn strixhaven_stadium_loses_a_counter_per_creature_that_hits_you() {
    let mut s = crate::support::game::combat_priority_setup(&[STADIUM, "Serra Angel"]);
    let stadium = s.force_permanent_on_battlefield(0, STADIUM);
    crate::support::game::set_counters(&mut s, stadium, CounterKind::Point, 4);
    let angel = s.force_permanent_on_battlefield(1, "Serra Angel");
    crate::support::game::clear_summoning_sickness(&mut s, angel);
    s.advance_to_active_step(1, StepKind::DeclareAttackers);
    crate::support::play::attack_with(&mut s, angel);
    s.advance_to_active_step(1, StepKind::CombatDamage);
    settle(&mut s);
    assert_eq!(
        crate::support::inspect::counters_of(&s, stadium, CounterKind::Point),
        3
    );
}
