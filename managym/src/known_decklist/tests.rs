use super::*;
use crate::state::ability::Actor;
use crate::state::ability::TriggerCondition;
use crate::state::ability::TurnStep;
use crate::state::permission::{PlayDuration, PlayTerms};

use crate::state::ability::{PlayerQuantity, PlayerSelector};
use crate::state::zone::ZoneType;
use crate::{
    agent::action::Action,
    cards::{deck_admission::deck_definition, world_pool},
    flow::{
        cast_permission::FaceDownViewer,
        decision::{
            CastOffer, Decision, EffectFrame, Leftover, OfferedCards, SelectionDomain,
            SelectionOrigin,
        },
        event::GameEvent,
        proposed_event::{EntryFace, EventBinding, ZoneEntry},
        turn::{PhaseKind, PlayerControl},
    },
    state::{
        ability::{
            CastFrom, CastWindow, DelayedEvent, DelayedExpiry, DelayedFrequency, Effect,
            EffectValue, LibraryEnd, ObjectSelector, PlayerControlDuration,
        },
        binding::ZoneSelection,
        card::CardType,
        player::{DecklistDisclosure, GameSetup, PlayerConfig},
        predicate::CardPredicate,
    },
};

const VIEWER: PlayerId = PlayerId(0);
const OWNER: PlayerId = PlayerId(1);

fn counts(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
    entries
        .iter()
        .map(|&(name, count)| (name.into(), count))
        .collect()
}

fn game(main: &[(&str, usize)], sideboard: &[(&str, usize)]) -> Game {
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("viewer", counts(&[("Forest", 30)])),
        PlayerConfig::new("owner", counts(main)).with_sideboard(counts(sideboard)),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut game = Game::new(setup, 7, false);
    game.keep_opening_hands();
    game
}

fn choose(game: &mut Game, matches: impl Fn(&Action) -> bool) {
    let index = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .position(matches)
        .expect("the action is legal");
    game.step(index).unwrap();
}

fn main(game: &Game) -> BTreeMap<String, usize> {
    game.known_decklist(VIEWER).unwrap().known_main
}

#[test]
fn face_down_departure_to_hand_uses_the_owner_and_leaves_only_a_minimum() {
    let mut game = game(&[("Gray Ogre", 4), ("Island", 26)], &[]);
    game.scenario_clear_hand(OWNER);
    let backing = game
        .library_from_top(OWNER)
        .filter(|&object| game.state[object].name == "Gray Ogre")
        .max_by_key(|object| object.slot())
        .unwrap();
    // The viewer controls the manifest but loses permission to identify it
    // as a physical card when it goes back to the opponent's hand.
    let definition = game.state[backing].definition_id;
    let manifest = game.manifest(backing, VIEWER);
    let card = game.state.card_of(manifest).unwrap();
    game.take_observation_events();
    let arrival = game.move_object(manifest, ZoneType::Hand);
    let events = game.take_observation_events();
    assert!(matches!(
        events.as_slice(),
        [GameEvent::CardRevealed { owner: OWNER, definition: revealed },
         GameEvent::CardMoved { controller: VIEWER, object_id, .. }]
        if *revealed == definition && *object_id == arrival
    ));
    assert_eq!(game.state.players[OWNER.0].known_hand[&definition], 1);
    assert!(game.state.players[VIEWER.0].known_hand.is_empty());
    assert_eq!(main(&game), counts(&[("Gray Ogre", 1)]));
    assert!(game.visible_objects(VIEWER).opponent_hand().is_empty());

    game.state.disclosure = DecklistDisclosure::Open;
    game.scenario_refresh_priority().unwrap();
    game.determinize(VIEWER, 31).unwrap();
    assert!(game.hand_knowledge_holds(OWNER));
    assert_eq!(
        game.state.zones.zone_of(game.state.object_of(card)),
        Some(ZoneType::Library)
    );
}

#[test]
fn face_down_departure_to_library_keeps_the_placed_rank() {
    let mut root = game(&[("Island", 30)], &[]);
    let card = root.library_from_top(OWNER).next().unwrap();
    let definition = root.state[card].definition_id;
    let manifest = root.manifest(card, OWNER);
    root.take_observation_events();
    let bottom = root.library_from_top(OWNER).count();
    for (end, rank) in [
        (LibraryEnd::Top, 0),
        (LibraryEnd::Bottom, bottom),
        (LibraryEnd::FromTop(3), 2),
    ] {
        let mut game = root.clone();
        let proposal = game.zone_move_proposal(
            manifest,
            ZoneType::Library,
            ZoneEntry {
                library_end: Some(end),
                ..Default::default()
            },
        );
        assert!(game.apply_immediate_event(proposal));
        for viewer in [OWNER, VIEWER] {
            assert_eq!(
                game.library_facts(OWNER, viewer),
                BTreeMap::from([(rank, definition)])
            );
        }
        assert!(matches!(
            game.take_observation_events().as_slice(),
            [GameEvent::CardRevealed { owner: OWNER, definition: shown },
             GameEvent::CardMoved { to: ZoneType::Library, .. }] if *shown == definition
        ));
    }
}

#[test]
fn face_down_departure_to_graveyard_uses_the_replaced_destination() {
    use crate::state::card::{GraveyardMover, ReplacementEffect, ReplacementZone};

    for redirect in [
        None,
        Some(ReplacementZone::Exile),
        Some(ReplacementZone::OwnerLibrary {
            end: Some(LibraryEnd::Bottom),
            reveal: false,
        }),
        Some(ReplacementZone::OwnerLibrary {
            end: None,
            reveal: false,
        }),
        Some(ReplacementZone::OwnerLibrary {
            end: None,
            reveal: true,
        }),
    ] {
        let mut game = game(&[("Island", 30)], &[]);
        if let Some(to) = redirect {
            let emblem = game.create_emblem("emblem.chandra_torch_of_defiance", VIEWER);
            game.state[emblem].replacement_effects = vec![ReplacementEffect::GraveyardInstead {
                what: GraveyardMover::all_cards(CardPredicate::creature()),
                to,
                counter: None,
            }];
        }
        let card = game.library_from_top(OWNER).next().unwrap();
        let definition = game.state[card].definition_id;
        let manifest = game.manifest(card, OWNER);
        game.take_observation_events();
        let arrival = game.move_object(manifest, ZoneType::Graveyard);
        let expected_zone = match redirect {
            None => ZoneType::Graveyard,
            Some(ReplacementZone::Exile) => ZoneType::Exile,
            Some(ReplacementZone::OwnerLibrary { .. }) => ZoneType::Library,
        };
        assert_eq!(
            game.state.zones.zone_of(arrival),
            Some(expected_zone),
            "{redirect:?}"
        );
        let events = game.take_observation_events();
        let reveals = events
            .iter()
            .filter_map(|event| match event {
                GameEvent::CardRevealed { owner, definition } => Some((*owner, *definition)),
                _ => None,
            })
            .collect::<Vec<_>>();
        if expected_zone == ZoneType::Library {
            assert_eq!(reveals, [(OWNER, definition)], "{redirect:?}");
        } else {
            assert!(reveals.is_empty(), "{redirect:?}");
            assert_eq!(game.state[arrival].definition_id, definition);
            assert!(events.iter().any(|event| matches!(event,
                GameEvent::CardMoved { object_id, face_down: false, .. } if *object_id == arrival
            )));
        }
        let facts = if matches!(
            redirect,
            Some(ReplacementZone::OwnerLibrary {
                end: Some(LibraryEnd::Bottom),
                ..
            })
        ) {
            BTreeMap::from([(game.library_from_top(OWNER).count() - 1, definition)])
        } else {
            BTreeMap::new()
        };
        assert_eq!(game.library_facts(OWNER, VIEWER), facts);
        assert_eq!(game.library_facts(OWNER, OWNER), facts);
        assert!(game.state.players[OWNER.0].known_hand.is_empty());
        assert_eq!(main(&game), counts(&[("Island", 1)]));
    }
}

#[test]
fn simultaneous_face_down_departures_keep_copy_counts_after_order_or_visibility_is_lost() {
    use crate::agent::observation::{EventEntityKind, EventType, Observation};

    for (zone, count) in [
        (ZoneType::Exile, 1),
        (ZoneType::Exile, 2),
        (ZoneType::Library, 2),
    ] {
        let mut game = game(&[("Island", 30)], &[]);
        let cards: Vec<_> = game.library_from_top(OWNER).take(count).collect();
        let definition = game.state[cards[0]].definition_id;
        let manifests: Vec<_> = cards
            .into_iter()
            .map(|card| game.manifest(card, OWNER))
            .collect();
        game.take_observation_events();
        let proposals = manifests.into_iter().map(|object| {
            game.zone_move_proposal(
                object,
                zone,
                ZoneEntry {
                    face_down: zone == ZoneType::Exile,
                    library_end: (zone == ZoneType::Library).then_some(LibraryEnd::BottomRandom),
                    ..Default::default()
                },
            )
        });
        let batch = game.event_batch(EventBinding::None, proposals);
        game.complete_immediate_batch(batch);
        assert_eq!(main(&game), counts(&[("Island", count)]));
        assert!(game.library_facts(OWNER, VIEWER).is_empty());
        assert!(game.library_facts(OWNER, OWNER).is_empty());
        let events = game.take_observation_events();
        let moves: Vec<_> = events
            .iter()
            .flat_map(|event| Observation::event_data(&game, event, VIEWER))
            .filter(|row| {
                [EventType::CardMoved as i32, EventType::CardRevealed as i32]
                    .contains(&row.event_type)
            })
            .collect();
        assert_eq!(moves.len(), count * 2);
        for pair in moves.chunks_exact(2) {
            let reveal = &pair[0];
            let moved = &pair[1];
            assert_eq!(reveal.event_type, EventType::CardRevealed as i32);
            assert_eq!(
                (
                    reveal.source_kind,
                    reveal.source_id,
                    reveal.source_incarnation
                ),
                (EventEntityKind::Definition as i32, definition.0 as i32, -1)
            );
            assert_eq!(moved.event_type, EventType::CardMoved as i32);
            assert_eq!(
                (moved.source_kind, moved.source_id, moved.source_incarnation),
                (EventEntityKind::None as i32, -1, -1)
            );
        }
    }
}

#[test]
fn known_decklist_keeps_a_land_played_then_shuffled() {
    let mut game = game(&[("Island", 30)], &[]);
    assert!(main(&game).is_empty());
    let land = (0..50)
        .find_map(|_| {
            let play = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .find_map(|act| match act {
                    Action::PlayLand { player, object, .. } if *player == OWNER => {
                        game.state.card_of(*object)
                    }
                    _ => None,
                });
            if play.is_none() {
                choose(&mut game, |act| matches!(act, Action::PassPriority { .. }));
            }
            play
        })
        .expect("the opponent gets a main phase");
    choose(&mut game, |act| matches!(act, Action::PlayLand { .. }));
    assert_eq!(main(&game), counts(&[("Island", 1)]));

    let object = game.state.object_of(land);
    game.move_object(object, ZoneType::Library);
    game.shuffle_library(OWNER);
    assert!(game.library_facts(OWNER, VIEWER).is_empty());
    assert_eq!(main(&game), counts(&[("Island", 1)]));

    // Seeing that same card again proves no second copy.
    let object = game.state.object_of(land);
    game.move_object(object, ZoneType::Graveyard);
    assert_eq!(main(&game), counts(&[("Island", 1)]));
}

#[test]
fn known_decklist_deduplicates_a_revealed_hand_departure() {
    let mut game = game(&[("Island", 30)], &[]);
    let hand = game
        .state
        .zones
        .zone_objects(ZoneType::Hand, OWNER)
        .to_vec();
    game.reveal_hand(OWNER);
    assert_eq!(main(&game), counts(&[("Island", hand.len())]));
    for &object in &hand {
        game.move_object(object, ZoneType::Graveyard);
        assert_eq!(main(&game), counts(&[("Island", hand.len())]));
    }
    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::ShuffleGraveyardIntoLibrary],
    ));
    assert!(game.state.players[OWNER.0].known_hand.is_empty());
    assert!(game.library_facts(OWNER, VIEWER).is_empty());
    assert_eq!(main(&game), counts(&[("Island", hand.len())]));
}

#[test]
fn telepathy_keeps_deck_evidence_after_the_hand_closes() {
    use crate::agent::observation::Observation;

    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("viewer", counts(&[("Forest", 29), ("Telepathy", 1)])),
        PlayerConfig::new("owner", counts(&[("Island", 30)])),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut game = Game::new(setup, 7, false);
    game.keep_opening_hands();
    assert!(game.visible_objects(VIEWER).opponent_hand().is_empty());
    assert!(main(&game).is_empty());
    let telepathy = game
        .scenario_force_battlefield(VIEWER, "Telepathy", true)
        .unwrap();
    game.scenario_refresh_priority().unwrap();
    let seven = game.visible_objects(VIEWER).opponent_hand().to_vec();
    assert_eq!(seven.len(), 7);
    assert!(game.visible_objects(OWNER).opponent_hand().is_empty());
    assert_eq!(
        Observation::for_player(&game, VIEWER)
            .opponent_cards
            .iter()
            .filter(|card| card.zone == ZoneType::Hand)
            .count(),
        seven.len()
    );
    assert_eq!(main(&game), counts(&[("Island", 7)]));

    game.draw_cards(OWNER, 1);
    let eight = game.visible_objects(VIEWER).opponent_hand().to_vec();
    assert_eq!(eight.len(), 8);
    assert!(seven.iter().all(|object| eight.contains(object)));
    let known = game.known_decklist(VIEWER).unwrap();
    let hypothesis = Deck::new(counts(&[("Island", 8), ("Forest", 22)]), counts(&[]));
    let sampled = game.hypothesize_decklist(&known, &hypothesis, 19).unwrap();
    assert_eq!(sampled.visible_objects(VIEWER).opponent_hand(), eight);
    let constraints = crate::possible_worlds::HiddenHandConstraints::for_viewer(&sampled, VIEWER);
    assert_eq!(constraints.known_hand.get("Island"), Some(&8));
    let world = constraints
        .materialize_hand(&sampled, &constraints.known_hand, 20)
        .unwrap();
    assert_eq!(world.visible_objects(VIEWER).opponent_hand(), eight);

    game.move_object(
        game.permanent_object(telepathy).unwrap(),
        ZoneType::Graveyard,
    );
    assert!(game.visible_objects(VIEWER).opponent_hand().is_empty());
    let known = game.known_decklist(VIEWER).unwrap();
    assert_eq!(known.known_main, counts(&[("Island", 8)]));
    let forest_only = Deck::new(counts(&[("Forest", 30)]), counts(&[]));
    assert!(matches!(
        game.hypothesize_decklist(&known, &forest_only, 19),
        Err(HypothesisError::InvalidDeck(_))
    ));
}

#[test]
fn known_decklist_keeps_selected_cards_revealed_then_shuffled_in_one_resolution() {
    let mut game = game(&[("Island", 30)], &[]);
    let top = game.reveal_library_top(OWNER).unwrap();
    assert_eq!(main(&game), counts(&[("Island", 1)]));
    let old = game.known_decklist(VIEWER).unwrap();
    let deck = Deck::new(counts(&[("Island", 30)]), counts(&[]));

    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::LibraryTop(Box::new(2.into())),
            predicate: Box::new(CardPredicate::default()),
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 2,
            max: 2.into(),
            effects: vec![
                Effect::Reveal {
                    what: ObjectSelector::Selected,
                },
                Effect::ShuffleLibrary,
            ],
            if_declined: Vec::new(),
            slot_per_color: false,
        }],
    ));
    game.tick().unwrap();
    choose(&mut game, |act| matches!(act, Action::SelectCard { .. }));
    choose(&mut game, |act| matches!(act, Action::SelectCard { .. }));
    assert!(game.library_facts(OWNER, VIEWER).is_empty());
    // Shuffling ends the revealed appearance (CR 701.20d); the card stays.
    let card = game.state.object_of(game.state.card_id(top).unwrap());
    assert_ne!(card, top);
    assert!(game.state.zones.contains(card, ZoneType::Library, OWNER));
    assert_eq!(main(&game), counts(&[("Island", 2)]));
    assert!(matches!(
        game.hypothesize_decklist(&old, &deck, 3),
        Err(HypothesisError::StaleSource)
    ));
    let known = game.known_decklist(VIEWER).unwrap();
    let impossible = Deck::new(counts(&[("Island", 1), ("Forest", 29)]), counts(&[]));
    assert!(matches!(
        game.hypothesize_decklist(&known, &impossible, 3),
        Err(HypothesisError::InvalidDeck(_))
    ));
}

#[test]
fn known_decklist_keeps_reveal_until_cards_put_back_in_random_order() {
    let mut game = game(&[("Island", 30)], &[]);
    let library_size = game.library_from_top(OWNER).count();
    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::reveal_until_to(
            CardPredicate {
                named: Some("Forest".into()),
                ..Default::default()
            },
            ZoneType::Hand,
        )],
    ));
    assert!(game.library_facts(OWNER, VIEWER).is_empty());
    assert_eq!(main(&game), counts(&[("Island", library_size)]));
}

#[test]
fn known_decklist_keeps_a_viewers_temporary_opponent_library_inspection() {
    let mut game = game(&[("Island", 30)], &[]);
    let library: Vec<_> = game.library_from_top(OWNER).collect();
    assert!(main(&game).is_empty());
    game.suspend_rule_decision(Decision::SelectObjects {
        look: None,
        origin: SelectionOrigin::Library,
        may: false,
        distinct_names: false,
        player: VIEWER,
        from: Some(SelectionDomain::Zone(std::sync::Arc::new(ZoneSelection {
            owner: OWNER,
            zone: ZoneType::Library,
            predicate: CardPredicate::default(),
        }))),
        pool: library.clone(),
        candidates: library.clone(),
        selected: Vec::new(),
        max_total_mana_value: None,
        slots: None,
        min: 0,
        max: 1,
        effects: Vec::new(),
        if_declined: Vec::new(),
        walk: None,
    });
    game.tick().unwrap();
    assert_eq!(main(&game), counts(&[("Island", library.len())]));
    let visible = game.visible_objects(VIEWER);
    assert!(visible.library(VIEWER).is_empty());
    assert_eq!(visible.library(OWNER).len(), library.len());
    assert!(library
        .iter()
        .all(|&card| visible.reference(card).object.is_some()));
    assert!(game.visible_objects(OWNER).library(OWNER).is_empty());
    choose(&mut game, |act| matches!(act, Action::Decline { .. }));
    assert!(game.state.suspended_decision.is_none());
    assert!(game.visible_objects(VIEWER).library(OWNER).is_empty());
    assert!(game.library_facts(OWNER, VIEWER).is_empty());
    assert_eq!(main(&game), counts(&[("Island", library.len())]));
}

#[test]
fn hypothesize_decklist_keeps_revealed_distinct_search_results_in_the_library() {
    let mut game = game(&[("Island", 15), ("Mountain", 15)], &[]);
    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::search_distinct_names(
            CardPredicate::card_type(CardType::Land),
            EffectValue::Fixed(2),
            vec![Effect::OpponentChoosesRevealed {
                from: ObjectSelector::Selected,
                count: 1,
                effects: vec![
                    Effect::move_to(ObjectSelector::Selected, ZoneType::Graveyard),
                    Effect::put_onto_battlefield(ObjectSelector::Unselected, true),
                ],
            }],
        )],
    ));
    game.tick().unwrap();
    choose(&mut game, |act| matches!(act, Action::SelectCard { .. }));

    // The selection is private until the opponent's choice reveals it.
    assert!(game.known_decklist(VIEWER).unwrap().known_main.is_empty());
    let deck = Deck::new(
        counts(&[("Island", 1), ("Mountain", 1), ("Swamp", 28)]),
        counts(&[]),
    );

    choose(&mut game, |act| matches!(act, Action::SelectCard { .. }));
    let known = game.known_decklist(VIEWER).unwrap();
    assert_eq!(known.known_main, counts(&[("Island", 1), ("Mountain", 1)]));
    let visible = game.visible_objects(VIEWER);
    let exact = visible.library(OWNER);
    assert_eq!(exact.len(), 2);
    let frame = game.semantic_decision_frame().unwrap();
    for seed in 0..8 {
        let mut branch = game.hypothesize_decklist(&known, &deck, seed).unwrap();
        assert_eq!(branch.visible_objects(VIEWER).library(OWNER), exact);
        assert_eq!(
            branch.semantic_decision_frame().unwrap().fingerprint,
            frame.fingerprint
        );
        assert!(exact
            .iter()
            .all(|&object| branch.visible_reference(object, VIEWER).object.is_some()));
        assert!(branch
            .state
            .zones
            .zone_objects(ZoneType::Hand, OWNER)
            .iter()
            .all(|&object| branch.state[object].name == "Swamp"));
        choose(&mut branch, |act| matches!(act, Action::SelectCard { .. }));
    }
}

#[test]
fn hypothesize_decklist_keeps_the_visible_top_of_a_controlled_players_library() {
    let mut game = game(&[("Island", 29), ("Hakoda, Selfless Commander", 1)], &[]);
    game.scenario_force_battlefield(OWNER, "Hakoda, Selfless Commander", true)
        .unwrap();
    game.state.turn.player_controls.push(PlayerControl {
        player: OWNER,
        controller: VIEWER,
        duration: PlayerControlDuration::NextTurn,
        active: true,
    });
    game.refresh_priority_actions(VIEWER);
    assert!(game.state.suspended_decision.is_none());
    let top = game.library_from_top(OWNER).next().unwrap();
    assert_eq!(game.state[top].name, "Island");
    assert!(game.visible_reference(top, VIEWER).object.is_some());
    let known = game.known_decklist(VIEWER).unwrap();
    let islands = game.state.zones.size(ZoneType::Hand, OWNER) + 1;
    assert_eq!(
        known.known_main,
        counts(&[("Island", islands), ("Hakoda, Selfless Commander", 1)])
    );
    let deck = Deck::new(
        counts(&[
            ("Island", islands),
            ("Hakoda, Selfless Commander", 1),
            ("Swamp", 29 - islands),
        ]),
        counts(&[]),
    );
    let branch = game.hypothesize_decklist(&known, &deck, 3).unwrap();
    assert_eq!(branch.library_from_top(OWNER).next(), Some(top));
    assert_eq!(branch.state[top].name, "Island");
    assert_eq!(branch.known_decklist(VIEWER).unwrap(), known);
}

#[test]
fn known_decklist_keeps_control_evidence_after_early_cleanup() {
    let mut game = game(&[("Island", 30)], &[]);
    let top = game.library_from_top(OWNER).next().unwrap();
    let manifest = game.manifest(top, OWNER);
    game.state.turn.active_player = OWNER;
    game.state.turn.current_phase = PhaseKind::Combat as usize;
    game.state.turn.current_step = 0;
    game.state.turn.player_controls.push(PlayerControl {
        player: OWNER,
        controller: VIEWER,
        duration: PlayerControlDuration::NextCombat,
        active: true,
    });
    game.refresh_priority_actions(OWNER);
    let hand_size = game.state.zones.size(ZoneType::Hand, OWNER);
    assert_eq!(main(&game), counts(&[("Island", hand_size + 1)]));

    // No decision is published between the second manifest and early cleanup.
    let top = game.library_from_top(OWNER).next().unwrap();
    game.manifest(top, OWNER);
    game.end_step_for_cleanup();
    assert_eq!(game.decision_controller(OWNER), OWNER);
    assert!(!game.sees_printing(manifest, VIEWER));
    assert_eq!(main(&game), counts(&[("Island", hand_size + 2)]));
}

#[test]
fn known_decklist_keeps_a_printing_after_its_capture_expires() {
    let mut game = game(&[("Island", 30)], &[]);
    let top = game.library_from_top(OWNER).next().unwrap();
    let source = game.library_from_top(VIEWER).next().unwrap();
    let manifest = game.manifest(top, OWNER);
    game.state.turn.player_controls.push(PlayerControl {
        player: OWNER,
        controller: VIEWER,
        duration: PlayerControlDuration::NextTurn,
        active: true,
    });
    let mut frame = EffectFrame::new(
        OWNER,
        vec![Effect::CreateDelayedTrigger {
            intervening_if: None,
            x: None,
            event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                TurnStep::Upkeep,
                Actor::AnyPlayer,
            ))),
            frequency: DelayedFrequency::Once,
            expiry: DelayedExpiry::ThisTurn,
            remember: Some(ObjectSelector::Moved),
            program: vec![Effect::exile(ObjectSelector::Remembered)].into(),
        }],
    );
    frame.bind_source(Some(source), Some(source));
    frame.moved.push(manifest);
    game.run_frame(frame);
    game.state.turn.player_controls.clear();
    assert!(!game.sees_printing(manifest, VIEWER));
    assert_eq!(game.known_captures(VIEWER).collect::<Vec<_>>(), [manifest]);
    game.refresh_priority_actions(VIEWER);
    assert!(game.state.suspended_decision.is_none());
    assert_eq!(main(&game), counts(&[("Island", 1)]));

    game.end_turn_modifiers();
    game.refresh_priority_actions(VIEWER);
    assert!(game.known_captures(VIEWER).next().is_none());
    assert_eq!(main(&game), counts(&[("Island", 1)]));
}

#[test]
fn known_decklist_keeps_a_printing_after_a_conditioned_look_stops_showing_it() {
    use crate::state::ability::Condition;

    let mut game = game(&[("Island", 30)], &[]);
    let top = game.library_from_top(OWNER).next().unwrap();
    let exiled = game
        .move_object_with_entry(
            game.latest_appearance(top).unwrap(),
            ZoneType::Exile,
            ZoneEntry {
                face_down: true,
                ..Default::default()
            },
        )
        .unwrap()
        .arrival
        .into_id();
    game.let_look_at_face_down(
        exiled,
        FaceDownViewer::Player(VIEWER),
        Some(Condition::at_least(
            EffectValue::player(PlayerSelector::You, PlayerQuantity::LifeTotal),
            20,
        )),
    );
    game.refresh_priority_actions(VIEWER);
    assert!(game.state.suspended_decision.is_none());
    assert!(game.sees_printing(exiled, VIEWER));
    assert_eq!(main(&game), counts(&[("Island", 1)]));

    game.change_life(VIEWER, -1);
    game.refresh_priority_actions(VIEWER);
    assert!(game.hides_face_down_exile(exiled, VIEWER));
    assert_eq!(main(&game), counts(&[("Island", 1)]));
}

#[test]
fn hypothesize_decklist_keeps_known_captures_without_revealing_unknown_backings() {
    let mut game = game(&[("Gray Ogre", 2), ("Island", 28)], &[]);
    let ogres: Vec<_> = game.state.players[OWNER.0]
        .deck
        .iter()
        .map(|&card| game.state.object_of(card))
        .filter(|&object| game.state[object].name == "Gray Ogre")
        .collect();
    let manifest = game.manifest(ogres[0], OWNER);
    game.move_object(ogres[1], ZoneType::Graveyard);
    let capture = |game: &mut Game| {
        let source = game.library_from_top(VIEWER).next().unwrap();
        let mut frame = EffectFrame::new(
            OWNER,
            vec![Effect::CreateDelayedTrigger {
                intervening_if: None,
                x: None,
                event: DelayedEvent::Whenever(Box::new(TriggerCondition::beginning_of(
                    TurnStep::Upkeep,
                    Actor::AnyPlayer,
                ))),
                frequency: DelayedFrequency::Once,
                expiry: DelayedExpiry::Never,
                remember: Some(ObjectSelector::Moved),
                program: vec![Effect::exile(ObjectSelector::Remembered)].into(),
            }],
        );
        frame.bind_source(Some(source), Some(source));
        frame.moved.push(manifest);
        game.run_frame(frame);
    };
    capture(&mut game);
    assert!(game.visible_reference(manifest, VIEWER).object.is_some());
    assert_eq!(main(&game), counts(&[("Gray Ogre", 1)]));
    let deck = Deck::new(counts(&[("Gray Ogre", 1), ("Swamp", 29)]), counts(&[]));
    let known = game.known_decklist(VIEWER).unwrap();
    let branch = game.hypothesize_decklist(&known, &deck, 7).unwrap();
    assert_eq!(branch.state[manifest].retained_base().1.name, "Swamp");
    assert_eq!(
        branch.state.delayed_triggers[0].remembered[0].object,
        manifest
    );

    game.state.turn.player_controls.push(PlayerControl {
        player: OWNER,
        controller: VIEWER,
        duration: PlayerControlDuration::NextTurn,
        active: true,
    });
    capture(&mut game);
    // Isolate retained capture evidence from the control interval's ledger.
    game.state.turn.player_controls.clear();
    assert!(!game.sees_printing(manifest, VIEWER));
    let known = game.known_decklist(VIEWER).unwrap();
    assert_eq!(known.known_main, counts(&[("Gray Ogre", 2)]));
    assert!(matches!(
        game.hypothesize_decklist(&known, &deck, 7),
        Err(HypothesisError::InvalidDeck(_))
    ));

    // A pending private selection exercises the feasibility matcher, where
    // the captured manifest must be excluded from both pool and fill slots.
    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::SelectObjects {
            may: false,
            distinct_names: false,
            random: false,
            from: ObjectSelector::Zone(ZoneType::Library),
            predicate: Box::new(CardPredicate::default()),
            max_total_mana_value: None,
            exact_mana_value: None,
            slots: Vec::new(),
            max_mana_value: None,
            min: 1,
            max: 1.into(),
            effects: Vec::new(),
            if_declined: Vec::new(),
            slot_per_color: false,
        }],
    ));
    game.tick().unwrap();
    let known = game.known_decklist(VIEWER).unwrap();
    let deck = Deck::new(counts(&[("Gray Ogre", 2), ("Swamp", 28)]), counts(&[]));
    let branch = game.hypothesize_decklist(&known, &deck, 7).unwrap();
    assert_eq!(branch.state[manifest].retained_base().1.name, "Gray Ogre");
    assert_eq!(
        branch.state.delayed_triggers[1].remembered[0].object,
        manifest
    );
    use crate::possible_worlds::{MaterializeMode, PossibleWorldSpace};
    let space = PossibleWorldSpace::for_viewer(&branch, VIEWER);
    let exact = space
        .materialize_index(&branch, 0, 7, MaterializeMode::RefreshOpponentCommitment)
        .unwrap();
    assert_eq!(exact.state[manifest].retained_base().1.name, "Gray Ogre");
}

#[test]
fn hypothesize_decklist_rebinds_an_opponents_private_library_top_cast() {
    let mut game = game(&[("Gray Ogre", 30)], &[]);
    let old_top = game.library_from_top(OWNER).next().unwrap();
    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::MayCast(Box::new(
            CastWindow::new(CastFrom::LibraryTop).free(),
        ))],
    ));
    game.tick().unwrap();
    let known = game.known_decklist(VIEWER).unwrap();
    assert!(known.known_main.is_empty());
    let deck = Deck::new(counts(&[("Hill Giant", 30)]), counts(&[]));

    let mut moved = false;
    for seed in 0..8 {
        let mut branch = game.hypothesize_decklist(&known, &deck, seed).unwrap();
        let top = branch.library_from_top(OWNER).next().unwrap();
        moved |= top != old_top;
        let suspended = branch.state.suspended_decision.as_ref().unwrap();
        assert!(matches!(
            suspended.decision,
            Decision::CastDuringResolution {
                offer: CastOffer {
                    cards: OfferedCards::Library(ref objects),
                    ..
                },
                ..
            } if objects.as_slice() == [top]
        ));
        assert_eq!(branch.state[top].name, "Hill Giant");
        choose(
            &mut branch,
            |act| matches!(act, Action::SelectCard { object, .. } if *object == top),
        );
    }
    assert!(moved, "the fixture must replace the inspected object");
}

#[test]
fn hypothesize_decklist_rebinds_the_bottom_leftover_of_a_looked_library_cast() {
    let mut game = game(&[("Gray Ogre", 30)], &[]);
    game.run_frame(EffectFrame::new(
        OWNER,
        vec![Effect::MayCast(Box::new(
            CastWindow::new(CastFrom::LookLibraryTop(Box::new(3.into()))).free(),
        ))],
    ));
    game.tick().unwrap();
    let known = game.known_decklist(VIEWER).unwrap();
    let deck = Deck::new(counts(&[("Hill Giant", 30)]), counts(&[]));

    for seed in 0..4 {
        let mut branch = game.hypothesize_decklist(&known, &deck, seed).unwrap();
        let looked: Vec<_> = branch.library_from_top(OWNER).take(3).collect();
        let suspended = branch.state.suspended_decision.as_ref().unwrap();
        let Decision::CastDuringResolution { offer, .. } = &suspended.decision else {
            panic!("the look-at cast offer stays suspended");
        };
        assert!(matches!(&offer.cards, OfferedCards::Library(o) if *o == looked));
        assert!(matches!(&offer.leftover, Leftover::Bottom(b) if *b == looked));

        choose(&mut branch, |act| matches!(act, Action::Decline { .. }));
        let library: Vec<_> = branch.library_from_top(OWNER).collect();
        let bottom: Vec<_> = library[library.len() - 3..].to_vec();
        let mut expected = looked.clone();
        expected.sort();
        let mut actual = bottom;
        actual.sort();
        assert_eq!(actual, expected, "uncast cards go to the bottom");
    }
}

#[test]
fn hypothesize_decklist_keeps_the_exact_offers_over_an_exposed_opponent_hand() {
    let deck = Deck::new(counts(&[("Island", 23), ("Gray Ogre", 7)]), counts(&[]));
    for discard in [false, true] {
        let mut game = game(&[("Island", 23), ("Gray Ogre", 7)], &[]);
        let hand = game.selection_zone_objects(OWNER, ZoneType::Hand);
        assert!(hand
            .iter()
            .any(|&object| game.state[object].name == "Gray Ogre"));
        let decision = if discard {
            game.reveal_hand(OWNER);
            Decision::DiscardFromRevealedHand {
                player: VIEWER,
                owner: OWNER,
                predicate: CardPredicate::creature(),
                optional: false,
            }
        } else {
            Decision::SelectObjects {
                look: None,
                origin: SelectionOrigin::Hand,
                may: false,
                distinct_names: false,
                player: VIEWER,
                from: Some(SelectionDomain::Zone(std::sync::Arc::new(ZoneSelection {
                    owner: OWNER,
                    zone: ZoneType::Hand,
                    predicate: CardPredicate::default(),
                }))),
                pool: hand.clone(),
                candidates: hand.clone(),
                selected: Vec::new(),
                max_total_mana_value: None,
                slots: None,
                min: 0,
                max: 1,
                effects: Vec::new(),
                if_declined: Vec::new(),
                walk: None,
            }
        };
        game.suspend_rule_decision(decision);
        game.tick().unwrap();

        let mut expected = BTreeMap::new();
        for &object in &hand {
            *expected.entry(game.state[object].name.clone()).or_default() += 1;
        }
        let known = game.known_decklist(VIEWER).unwrap();
        assert_eq!(known.known_main, expected);
        let exposed = game.visible_objects(VIEWER).opponent_hand().to_vec();
        assert!(!exposed.is_empty());
        assert!(exposed
            .iter()
            .all(|&object| game.visible_reference(object, VIEWER).object.is_some()));

        let branch = game.hypothesize_decklist(&known, &deck, 3).unwrap();
        assert_eq!(branch.known_decklist(VIEWER).unwrap(), known);
        assert_eq!(
            branch.semantic_decision_frame().unwrap().fingerprint,
            game.semantic_decision_frame().unwrap().fingerprint,
        );
        assert_eq!(branch.visible_objects(VIEWER).opponent_hand(), exposed);
    }
}

#[test]
fn known_decklist_separates_learned_copies_from_the_same_name_in_main() {
    const LESSON: &str = "Firebending Lesson";
    let mut game = game(&[("Island", 29), (LESSON, 1)], &[(LESSON, 1)]);
    let side = game.state.players[OWNER.0].sideboard[0];
    let card = game.state.players[OWNER.0]
        .deck
        .iter()
        .copied()
        .find(|&card| game.state[game.state.object_of(card)].name == LESSON)
        .unwrap();
    let object = game.state.object_of(card);
    if game.state.zones.contains(object, ZoneType::Hand, OWNER) {
        game.move_object(object, ZoneType::Library);
    }
    assert!(main(&game).is_empty());
    game.run_frame(EffectFrame::new(OWNER, vec![Effect::Learn]));
    game.tick().unwrap();
    choose(&mut game, |act| {
        matches!(act, Action::LearnTakeLesson { .. })
    });
    let known = game.known_decklist(VIEWER).unwrap();
    assert!(known.known_main.is_empty());
    assert_eq!(known.known_sideboard, counts(&[(LESSON, 1)]));

    let public = game.move_object(game.state.object_of(card), ZoneType::Graveyard);
    assert_eq!(main(&game), counts(&[(LESSON, 1)]));
    game.move_object(public, ZoneType::Library);
    game.move_object(game.state.object_of(side), ZoneType::Library);
    game.shuffle_library(OWNER);
    let known = game.known_decklist(VIEWER).unwrap();
    assert_eq!(known.known_main, counts(&[(LESSON, 1)]));
    assert_eq!(known.known_sideboard, counts(&[(LESSON, 1)]));
}

#[test]
fn known_decklist_preserves_rosters_when_manifest_backings_cross_them() {
    const LESSON: &str = "Firebending Lesson";
    let mut source = game(&[("Island", 15)], &[(LESSON, 1)]);
    source.state.disclosure = DecklistDisclosure::Open;
    source.run_frame(EffectFrame::new(OWNER, vec![Effect::Learn]));
    source.tick().unwrap();
    choose(&mut source, |act| {
        matches!(act, Action::LearnTakeLesson { .. })
    });

    let player = &source.state.players[OWNER.0];
    let lesson = source.state.object_of(player.sideboard[0]);
    let cards: BTreeSet<_> = player
        .deck
        .iter()
        .chain(player.sideboard.iter())
        .copied()
        .collect();
    source.manifest(lesson, OWNER);
    for _ in 0..3 {
        let top = source.library_from_top(OWNER).next().unwrap();
        source.manifest(top, OWNER);
    }
    let mut changed = false;
    for seed in 0..16 {
        let mut branch = source.clone();
        branch.determinize(VIEWER, seed).unwrap();
        let player = &branch.state.players[OWNER.0];
        let side = player.sideboard[0];
        changed |= branch.state.object_of(side) != lesson;
        assert_eq!(
            branch.state[branch.state.object_of(side)]
                .retained_base()
                .1
                .name,
            LESSON
        );
        assert_eq!(
            player
                .deck
                .iter()
                .chain(player.sideboard.iter())
                .copied()
                .collect::<BTreeSet<_>>(),
            cards
        );
    }
    assert!(changed, "the redraw exercised a cross-roster exchange");
}

#[test]
fn known_decklist_skips_tokens_spell_copies_and_hidden_cards() {
    let mut game = game(&[("Sozin's Comet", 30)], &[]);
    let hand = game.state.zones.zone_objects(ZoneType::Hand, OWNER)[0];
    let top = game.library_from_top(OWNER).next().unwrap();
    let card = game.state.card_of(hand).unwrap();
    game.create_token("token.spirit", OWNER).unwrap();
    game.create_emblem("emblem.chandra_torch_of_defiance", OWNER);
    let id = game.state.id_gen.next_id();
    game.create_spell_copy(game.state[hand].clone(), id, OWNER, ZoneType::Stack);
    let manifested = game.manifest(top, OWNER);
    assert!(game.state[manifested].is_face_down());
    game.complete_foretell(OWNER, card);
    assert!(game.is_foretold(game.state.object_of(card)));
    game.remember_decklist(OWNER, &[]);
    assert!(main(&game).is_empty());
}

#[test]
fn known_decklist_counts_the_printing_of_a_copy_of_a_nameless_permanent() {
    let mut game = game(&[("Island", 29), ("Clone", 1)], &[]);
    let top = game.library_from_top(VIEWER).next().unwrap();
    game.manifest(top, VIEWER);
    let card = game.state.players[OWNER.0]
        .deck
        .iter()
        .copied()
        .find(|&card| game.state[game.state.object_of(card)].name == "Clone")
        .unwrap();
    let mut frame = EffectFrame::new(OWNER, Vec::new());
    frame.batch = Some(game.event_batch(
        EventBinding::None,
        [game.zone_move_proposal(
            game.state.object_of(card),
            ZoneType::Battlefield,
            ZoneEntry::default(),
        )],
    ));
    game.run_frame(frame);
    game.tick().unwrap();
    choose(&mut game, |act| matches!(act, Action::ChooseTarget { .. }));
    let object = game.state.object_of(card);
    assert!(game.state[object].name.is_empty());
    assert!(!game.state[object].is_face_down());
    assert_eq!(main(&game), counts(&[("Clone", 1)]));

    game.take_observation_events();
    game.move_object(object, ZoneType::Hand);
    assert!(game.state.players[OWNER.0].known_hand.is_empty());
    assert_eq!(main(&game), counts(&[("Clone", 1)]));
    assert!(!game
        .take_observation_events()
        .iter()
        .any(|event| matches!(event, GameEvent::CardRevealed { .. })));
}

#[test]
fn known_decklist_counts_both_physical_cards_in_a_meld() {
    const FIRST: &str = "Vanille, Cheerful l'Cie";
    const SECOND: &str = "Fang, Fearless l'Cie";
    let mut game = game(&[("Island", 28), (FIRST, 1), (SECOND, 1)], &[]);
    let mut exile = |name| {
        let object = game.state.players[OWNER.0]
            .deck
            .iter()
            .find_map(|&card| {
                let object = game.state.object_of(card);
                (game.state[object].name == name).then_some(object)
            })
            .unwrap();
        game.move_object(object, ZoneType::Exile)
    };
    let first = exile(FIRST);
    let second = exile(SECOND);
    let partner = game.state.card_of(second).unwrap();
    let result = default_content_pack()
        .definition_id("Ragnarok, Divine Deliverance")
        .unwrap();
    let melded = game
        .move_object_with_entry(
            game.latest_appearance(first).unwrap(),
            ZoneType::Battlefield,
            ZoneEntry {
                face: EntryFace::Melded { partner, result },
                ..Default::default()
            },
        )
        .unwrap()
        .arrival
        .into_id();
    assert_eq!(game.state.object_of(partner), melded);
    assert_eq!(main(&game), counts(&[(FIRST, 1), (SECOND, 1)]));
    let mut frame = EffectFrame::new(OWNER, Vec::new());
    frame.batch = Some(game.event_batch(
        EventBinding::None,
        [game.zone_move_proposal(melded, ZoneType::Library, ZoneEntry::default())],
    ));
    game.run_frame(frame);
    game.tick().unwrap();
    choose(&mut game, |act| {
        matches!(act, Action::ChooseMode { mode: 0, .. })
    });
    game.shuffle_library(OWNER);
    assert_eq!(main(&game), counts(&[(FIRST, 1), (SECOND, 1)]));
}

#[test]
fn hidden_slot_classes_reports_foretold_and_ignores_other_face_down_exile() {
    use crate::flow::cast_permission::PlayGrant;

    let mut game = game(&[("Sozin's Comet", 15), ("Island", 15)], &[]);
    let top = game.library_from_top(OWNER).next().unwrap();
    let exiled = game
        .move_object_with_entry(
            game.latest_appearance(top).unwrap(),
            ZoneType::Exile,
            ZoneEntry {
                face_down: true,
                ..Default::default()
            },
        )
        .unwrap()
        .arrival
        .into_id();
    game.let_look_at_face_down(exiled, FaceDownViewer::Player(OWNER), None);
    game.state.cast_permissions.grants.push(PlayGrant::new(
        exiled,
        OWNER,
        PlayDuration::WhileInZone,
        PlayTerms::default(),
    ));
    assert!(game.hides_face_down_exile(exiled, VIEWER));
    assert!(!game.is_foretold(exiled));
    assert!(game.hidden_slot_classes(VIEWER).unwrap().is_empty());

    let comet = game.state.players[OWNER.0]
        .deck
        .iter()
        .copied()
        .find(|&card| {
            let object = game.state.object_of(card);
            game.state[object].name == "Sozin's Comet"
                && game.state.zones.zone_of(object) != Some(ZoneType::Exile)
        })
        .unwrap();
    let comet_object = game.state.object_of(comet);
    if game.state.zones.zone_of(comet_object) != Some(ZoneType::Hand) {
        game.move_object(comet_object, ZoneType::Hand);
    }
    game.complete_foretell(OWNER, comet);
    let classes = game.hidden_slot_classes(VIEWER).unwrap();
    assert_eq!(classes.len(), 1);
    assert_eq!(classes[0].kind, "foretold");
    assert_eq!(classes[0].count, 1);
    assert!(classes[0].candidates.contains(&"Sozin's Comet".to_string()));
    for candidate in &classes[0].candidates {
        let row = deck_definition(world_pool(), candidate).unwrap();
        assert!(is_foretell_bearer(row.card_def_id));
    }
    assert!(classes[0]
        .candidates
        .windows(2)
        .all(|pair| pair[0] < pair[1]));
    assert!(game.hidden_slot_classes(PlayerId(2)).is_err());
}

#[test]
fn hidden_slot_classes_credits_unlocated_seen_foretell_bearer() {
    let mut game = game(&[("Sozin's Comet", 1), ("Island", 29)], &[]);
    let comet = game.state.players[OWNER.0]
        .deck
        .iter()
        .copied()
        .find(|&card| game.state[game.state.object_of(card)].name == "Sozin's Comet")
        .unwrap();
    let comet_object = game.state.object_of(comet);
    game.remember_decklist(OWNER, &[comet_object]);
    if game.state.zones.zone_of(comet_object) != Some(ZoneType::Hand) {
        game.move_object(comet_object, ZoneType::Hand);
    }
    game.complete_foretell(OWNER, comet);
    let known = game.known_decklist(VIEWER).unwrap();
    assert_eq!(known.known_main, counts(&[("Sozin's Comet", 1)]));
    assert!(game.hidden_slot_classes(VIEWER).unwrap().is_empty());

    let one_copy = Deck::new(
        counts(&[("Sozin's Comet", 1), ("Island", 29)]),
        BTreeMap::new(),
    );
    game.hypothesize_decklist(&known, &one_copy, 1).unwrap();
}

#[test]
fn hidden_slot_classes_requires_extra_copy_when_seen_bearer_is_located() {
    let mut game = game(&[("Sozin's Comet", 2), ("Island", 28)], &[]);
    let comets: Vec<_> = game.state.players[OWNER.0]
        .deck
        .iter()
        .copied()
        .filter(|&card| game.state[game.state.object_of(card)].name == "Sozin's Comet")
        .collect();
    assert_eq!(comets.len(), 2);
    game.move_object(game.state.object_of(comets[0]), ZoneType::Graveyard);
    let second_object = game.state.object_of(comets[1]);
    if game.state.zones.zone_of(second_object) != Some(ZoneType::Hand) {
        game.move_object(second_object, ZoneType::Hand);
    }
    game.complete_foretell(OWNER, comets[1]);
    assert_eq!(main(&game), counts(&[("Sozin's Comet", 1)]));
    let classes = game.hidden_slot_classes(VIEWER).unwrap();
    assert_eq!(classes.len(), 1);
    assert_eq!(classes[0].kind, "foretold");
    assert_eq!(classes[0].count, 1);
}
