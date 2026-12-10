// decklist_disclosure.rs
// Open and closed decklists: what each viewer's observation carries, and
// that hidden-information sampling refuses a closed opponent.

use std::collections::BTreeMap;

use managym::{
    agent::{
        action::ActionSpaceKind,
        env::{BranchMode, RestoreOptions},
        observation::{EventData, EventEntityKind, EventType, Observation, PlayerData},
        observation_encoder::{ObservationEncodeError, ObservationEncoderConfig},
        observation_layout::configured_arrays,
        observation_rows::{InputRows, PackedRows},
        vector_env::ObservationWriteError,
    },
    cards::setups::authored_setup,
    decision::Command,
    possible_worlds::HiddenHandConstraints,
    state::{
        game_object::{CardId, PlayerId},
        player::{DecklistDisclosure, DecklistMode, GameSetup, ManaFloats},
        zone::ZoneType,
    },
    Env, Game, PlayerConfig,
};

fn configs(disclosure: DecklistDisclosure) -> GameSetup {
    let pack = authored_setup("two_deck").unwrap();
    GameSetup {
        players: ["ur_lessons", "gw_allies"]
            .iter()
            .map(|key| pack.player_config(key, key).unwrap())
            .collect(),
        decklists: disclosure.into(),
        mana_floats: [ManaFloats::Off; 2],
        mana_payment: Default::default(),
    }
}

fn by_name(game: &Game, counts: &BTreeMap<u32, u32>) -> BTreeMap<String, u32> {
    counts
        .iter()
        .map(|(definition, count)| {
            let object = game
                .state
                .objects
                .iter()
                .find(|object| object.definition_id.0 == *definition)
                .expect("definition has a card");
            (object.name.clone(), *count)
        })
        .collect()
}

fn assert_known(player: &PlayerData, config: &PlayerConfig, unseen: u32) {
    let main = player.main_counts.as_ref().expect("main deck known");
    assert_eq!(
        main.values().sum::<u32>() as usize,
        config.deck.main.values().sum::<usize>()
    );
    let sideboard = player.sideboard_counts.as_ref().expect("sideboard known");
    assert_eq!(
        sideboard.values().sum::<u32>() as usize,
        config.deck.sideboard.values().sum::<usize>()
    );
    assert_eq!(player.remaining_sideboard_counts.as_ref(), Some(sideboard));
    let unseen_counts = player.unseen_counts.as_ref().expect("unseen known");
    assert_eq!(unseen_counts.values().sum::<u32>(), unseen);
}

#[test]
fn open_decklists_show_both_lists_to_both_viewers() {
    let configs = configs(DecklistDisclosure::Open);
    let game = Game::new(configs.clone(), 7, true);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let opponent = PlayerId(1 - viewer.0);
        let obs = Observation::for_player(&game, viewer);
        let zones = &game.state.zones;
        assert_known(
            &obs.agent,
            &configs[viewer.0],
            zones.size(ZoneType::Library, viewer) as u32,
        );
        assert_known(
            &obs.opponent,
            &configs[opponent.0],
            (zones.size(ZoneType::Library, opponent) + zones.size(ZoneType::Hand, opponent)) as u32,
        );
        // Before any reveal, the opponent's unseen counts are exactly the
        // possible-world pool.
        assert_eq!(
            by_name(&game, obs.opponent.unseen_counts.as_ref().unwrap()),
            HiddenHandConstraints::for_viewer(&game, viewer).pool
        );
    }
}

#[test]
fn a_revealed_hand_card_leaves_unseen_counts_but_stays_in_the_pool() {
    let mut game = Game::new(configs(DecklistDisclosure::Open), 7, true);
    let (viewer, opponent) = (PlayerId(0), PlayerId(1));
    let revealed = &game.state[game.state.zones.zone_objects(ZoneType::Hand, opponent)[0]];
    let (definition, name) = (revealed.definition_id, revealed.name.clone());
    game.state.players[opponent.0]
        .known_hand
        .insert(definition, 1);

    // The unseen counts plus the revealed copy are the possible-world pool.
    let obs = Observation::for_player(&game, viewer);
    let mut unseen = by_name(&game, obs.opponent.unseen_counts.as_ref().unwrap());
    *unseen.entry(name).or_default() += 1;
    assert_eq!(
        unseen,
        HiddenHandConstraints::for_viewer(&game, viewer).pool
    );
    // A player's own unseen counts stay its library.
    let own = Observation::for_player(&game, opponent)
        .agent
        .unseen_counts
        .unwrap();
    assert_eq!(
        own.values().sum::<u32>(),
        game.state.zones.size(ZoneType::Library, opponent) as u32
    );
}

#[test]
fn closed_decklists_hide_the_opponents_lists_but_never_ones_own() {
    let configs = configs(DecklistDisclosure::Closed);
    let game = Game::new(configs.clone(), 7, true);
    for viewer in [PlayerId(0), PlayerId(1)] {
        let obs = Observation::for_player(&game, viewer);
        assert_known(
            &obs.agent,
            &configs[viewer.0],
            game.state.zones.size(ZoneType::Library, viewer) as u32,
        );
        assert_eq!(obs.opponent.main_counts, None);
        assert_eq!(obs.opponent.unseen_counts, None);
        assert_eq!(obs.opponent.sideboard_counts, None);
        assert_eq!(obs.opponent.remaining_sideboard_counts, None);
        let json = obs.to_json().to_string();
        assert_eq!(json.matches("\"main_counts\"").count(), 1);
        assert_eq!(json.matches("\"sideboard_counts\"").count(), 1);
    }
}

fn assert_deck_blocks(game: &Game, deck_size: usize) {
    for (seat, player) in game.state.players.iter().enumerate() {
        let mut deck = player.deck.to_vec();
        deck.sort_unstable_by_key(|&card| game.state.object_of(card).slot());
        assert_eq!(deck.len(), deck_size);
        for (index, card) in deck.into_iter().enumerate() {
            let slot = seat * deck_size + index;
            assert_eq!(game.state.object_of(card).slot(), slot);
            // Players take the first two public IDs, so the slot and ID
            // distributions have the same offsets for every physical copy.
            assert_eq!(game.state.cards[card].public_id.0 as usize, 2 + slot);
        }
    }
}

fn assert_visible_forest(game: &mut Game, forest: CardId) {
    let id = game.state.cards[forest].public_id.0 as i32;
    let object = game.state.object_of(forest);
    game.move_object(object, ZoneType::Battlefield);

    let viewer = PlayerId(0);
    let view = Observation::for_player(game, viewer);
    let [land] = view.opponent_permanents.as_slice() else {
        panic!("expected one opposing Forest");
    };
    assert_eq!(land.characteristics.name, "Forest");
    assert_eq!(land.object_id, Some(id));

    // The acting view also carries the committed move.
    assert_eq!(game.agent_player(), viewer);
    let events = game.take_observation_events();
    let view = Observation::new(game, &events);
    let movement = view
        .recent_events
        .iter()
        .find(|event| {
            event.event_type == EventType::CardMoved as i32
                && event.to_zone == ZoneType::Battlefield as i32
        })
        .expect("viewer sees the land enter");
    assert_eq!(movement.source_kind, EventEntityKind::Card as i32);
    assert_eq!(movement.source_id, object.slot() as i32);
}

fn card_moves(
    obs: &Observation,
    controller: i32,
    from: ZoneType,
    to: ZoneType,
) -> impl Iterator<Item = &EventData> {
    obs.recent_events.iter().filter(move |event| {
        event.event_type == EventType::CardMoved as i32
            && event.controller_id == controller
            && event.from_zone == from as i32
            && event.to_zone == to as i32
    })
}

#[test]
fn london_mulligan_preserves_moves_without_exposing_opponent_slots() {
    for disclosure in [DecklistDisclosure::Open, DecklistDisclosure::Closed] {
        let mut env = Env::new(42, true, false);
        env.reset(configs(disclosure)).unwrap();
        env.step(1).unwrap();
        let (obs, ..) = env.step(1).unwrap();
        assert_eq!(obs.agent.player_index, 0);
        assert_eq!(
            obs.action_space.action_space_type,
            ActionSpaceKind::LookAndSelect
        );

        let hidden = |event: &EventData| {
            (event.source_kind, event.source_id, event.source_incarnation)
                == (EventEntityKind::None as i32, -1, -1)
        };
        for (from, to) in [
            (ZoneType::Hand, ZoneType::Library),
            (ZoneType::Library, ZoneType::Hand),
        ] {
            let own: Vec<_> = card_moves(&obs, 0, from, to).collect();
            let opponent: Vec<_> = card_moves(&obs, 1, from, to).collect();
            assert_eq!(own.len(), 7, "{disclosure:?} {from:?} -> {to:?}");
            assert_eq!(opponent.len(), 7, "{disclosure:?} {from:?} -> {to:?}");
            assert!(own.into_iter().all(|event| {
                event.source_kind == EventEntityKind::Card as i32
                    && event.source_id >= 0
                    && event.source_incarnation == -1
            }));
            assert!(opponent.into_iter().all(hidden));
        }

        for controller in [0, 1] {
            let (obs, ..) = env.step(0).unwrap();
            assert_eq!(obs.agent.player_index, 1 - controller);
            let bottomed: Vec<_> =
                card_moves(&obs, controller, ZoneType::Hand, ZoneType::Library).collect();
            let [event] = bottomed.as_slice() else {
                panic!("expected one opponent bottoming move, got {bottomed:?}");
            };
            assert!(hidden(event), "{event:?}");
        }
    }
}

#[test]
fn decision_events_keep_each_view_through_forks_and_sampling() {
    let mut env = Env::new(42, true, false);
    env.enable_decision_events();
    env.reset(configs(DecklistDisclosure::Open)).unwrap();
    env.step(1).unwrap();
    env.step(1).unwrap();
    env.step(0).unwrap();
    let frame = env.semantic_decision_frame().unwrap();
    let bottom = Command {
        command_id: "bottom".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[0].id.0,
        object_preconditions: vec![],
    };
    let mut receipt_only = env.fork().unwrap();
    let executed = receipt_only.execute_semantic_command(&bottom).unwrap();
    let (transition, stepped, ..) = env.step_semantic_command(&bottom).unwrap();
    assert_eq!(executed.receipt.events, transition.receipt.events);
    let chooser = stepped.agent.player_index as usize;
    let waiting = 1 - chooser;
    let waiting_view = env.observation_for_player_with_events(waiting).unwrap();
    let bottomed = card_moves(
        &waiting_view,
        waiting as i32,
        ZoneType::Hand,
        ZoneType::Library,
    )
    .next()
    .unwrap();
    assert_eq!(bottomed.source_kind, EventEntityKind::Card as i32);
    let bottomed = card_moves(&stepped, waiting as i32, ZoneType::Hand, ZoneType::Library)
        .next()
        .unwrap();
    assert_eq!(bottomed.source_kind, EventEntityKind::None as i32);

    let assert_views = |position: &Env| {
        assert_eq!(position.current_agent_index(), Some(chooser));
        assert_eq!(
            position.decision_observation().unwrap().recent_events,
            stepped.recent_events
        );
        assert_eq!(
            position
                .observation_for_player_with_events(waiting)
                .unwrap()
                .recent_events,
            waiting_view.recent_events
        );
    };
    assert_views(&env);
    assert_views(&receipt_only);
    let mut fork = env.fork().unwrap();
    assert_views(&fork);
    fork.determinize(chooser, 7).unwrap();
    assert_views(&fork);
    let shuffled = env
        .snapshot()
        .unwrap()
        .restore(RestoreOptions {
            mode: BranchMode::ShuffleLibraries { seed: 9 },
            ..RestoreOptions::default()
        })
        .unwrap();
    assert_views(&shuffled);
}

#[test]
fn public_land_moves_keep_the_opponents_card_slot() {
    let mut game = Game::new(configs(DecklistDisclosure::Closed), 7, true);
    let opponent = PlayerId(1);
    let object = game
        .state
        .zones
        .zone_objects(ZoneType::Library, opponent)
        .iter()
        .copied()
        .find(|&object| game.state[object].types.is_land())
        .expect("opponent has a land in the library");
    let mut object = game.move_object(object, ZoneType::Hand);
    game.take_observation_events();
    assert_eq!(game.agent_player(), PlayerId(0));

    for (from, to) in [
        (ZoneType::Hand, ZoneType::Battlefield),
        (ZoneType::Battlefield, ZoneType::Hand),
    ] {
        object = game.move_object(object, to);
        let events = game.take_observation_events();
        let obs = Observation::new(&game, &events);
        let moves: Vec<_> = card_moves(&obs, 1, from, to).collect();
        let [event] = moves.as_slice() else {
            panic!("expected one opponent move, got {moves:?}");
        };
        assert_eq!(
            (event.source_kind, event.source_id, event.source_incarnation),
            (EventEntityKind::Card as i32, object.slot() as i32, -1)
        );
    }
}

#[test]
fn closed_card_ids_do_not_rank_the_unseen_list() {
    const HALF: usize = 20;
    const DECK_SIZE: usize = 2 * HALF;
    for (unseen, open_lower_share) in [("Evolving Wilds", 0.0), ("Island", 1.0)] {
        let mut setup = GameSetup::from(vec![
            PlayerConfig::new("viewer", BTreeMap::from([("Mountain".into(), DECK_SIZE)])),
            PlayerConfig::new(
                "opponent",
                BTreeMap::from([("Forest".into(), HALF), (unseen.into(), HALF)]),
            ),
        ]);
        for (disclosure, seeds) in [
            (DecklistDisclosure::Open, 1),
            (DecklistDisclosure::Closed, 64),
        ] {
            setup.decklists = disclosure.into();
            let mut lower = 0;
            for seed in 0..seeds {
                let mut game = Game::new(setup.clone(), seed, true);
                assert_deck_blocks(&game, DECK_SIZE);
                let mut forests: Vec<_> = game.state.players[1]
                    .deck
                    .iter()
                    .copied()
                    .filter(|&card| game.state[game.state.object_of(card)].name == "Forest")
                    .collect();
                assert_eq!(forests.len(), HALF);
                let slot = |card| game.state.object_of(card).slot();
                forests.sort_unstable_by_key(|&card| slot(card));
                let span = slot(forests[HALF - 1]) - slot(forests[0]);
                assert_eq!(
                    span == HALF - 1,
                    disclosure.is_open(),
                    "{unseen}, seed {seed}"
                );
                lower += forests
                    .iter()
                    .filter(|&&card| slot(card) < DECK_SIZE + HALF)
                    .count();
                if seed == 0 {
                    assert_visible_forest(&mut game, forests[0]);
                }
            }
            let share = lower as f64 / (seeds as usize * HALF) as f64;
            if disclosure.is_open() {
                assert_eq!(share, open_lower_share, "{unseen}");
            } else {
                assert!((0.45..=0.55).contains(&share), "{unseen}: {share}");
            }
        }
    }
}

fn zone_names(game: &Game, seat: PlayerId, zone: ZoneType) -> Vec<&str> {
    game.state
        .zones
        .zone_objects(zone, seat)
        .iter()
        .map(|&object| game.state[object].name.as_str())
        .collect()
}

#[test]
fn closed_allocation_preserves_the_deal_and_sideboard_order() {
    let mut shuffled = [false; 2];
    for seed in 0..8 {
        let open = Game::new(configs(DecklistDisclosure::Open), seed, true);
        let closed = Game::new(configs(DecklistDisclosure::Closed), seed, true);
        for seat in [PlayerId(0), PlayerId(1)] {
            for zone in [ZoneType::Hand, ZoneType::Library] {
                assert_eq!(
                    zone_names(&open, seat, zone),
                    zone_names(&closed, seat, zone),
                    "seed {seed}, {seat:?}, {zone:?}"
                );
            }
            let open = Observation::for_player(&open, seat).agent_sideboard;
            let closed = Observation::for_player(&closed, seat).agent_sideboard;
            assert!(open.iter().map(|card| &card.name).is_sorted());
            assert!(open
                .windows(2)
                .all(|pair| pair[0].candidate_id < pair[1].candidate_id));
            assert!(open
                .iter()
                .map(|card| &card.name)
                .eq(closed.iter().map(|card| &card.name)));
            shuffled[seat.0] |= !closed.iter().map(|card| card.candidate_id).is_sorted();
        }
    }
    assert_eq!(shuffled, [true; 2]);
}

#[test]
fn decklist_rows_encode_known_lists_and_zero_for_a_closed_opponent() {
    let config = ObservationEncoderConfig::default();
    for disclosure in [DecklistDisclosure::Open, DecklistDisclosure::Closed] {
        let game = Game::new(configs(disclosure), 7, true);
        let obs = Observation::for_player(&game, PlayerId(0));
        let encoded = InputRows::read(&obs, &config).unwrap();
        let (agent, opponent) = (encoded.seat("decklists", 0), encoded.seat("decklists", 1));
        let main_total = |rows: &[Vec<f32>]| -> f32 { rows.iter().map(|row| row[1]).sum() };
        assert_eq!(main_total(agent), 41.0);
        assert!(agent.iter().all(|row| row[0] > 0.0));
        assert!(agent.windows(2).all(|pair| pair[0][0] < pair[1][0]));
        match disclosure {
            DecklistDisclosure::Open => assert_eq!(main_total(opponent), 40.0),
            DecklistDisclosure::Closed => assert!(opponent.is_empty()),
        }
    }
}

#[test]
fn packed_decklists_match_both_viewers_across_disclosure_and_capacity_failure() {
    let config = ObservationEncoderConfig::default();
    let arrays = configured_arrays(&config.layout).unwrap();
    let mut actual = PackedRows::new(&arrays);
    let mut expected = PackedRows::new(&arrays);
    for disclosure in [DecklistDisclosure::Open, DecklistDisclosure::Closed] {
        let mut game = Game::new(configs(disclosure), 7, true);
        for owner in [PlayerId(0), PlayerId(1)] {
            let hand = game.state.zones.zone_objects(ZoneType::Hand, owner)[0];
            let known = game.state[hand].definition_id;
            game.state.players[owner.0].known_hand.insert(known, 1);
            let top = game.state.zones.top(ZoneType::Library, owner).unwrap();
            let known = game.state[top].definition_id;
            game.state.players[owner.0]
                .known_library
                .own
                .insert(0, known);
        }
        for viewer in [PlayerId(0), PlayerId(1)] {
            let obs = Observation::for_player(&game, viewer);
            let mut limited = config;
            // Card rows fit. The decklist fails after those rows have been written.
            limited.layout.limits.cards_per_player =
                obs.agent_cards.len() + obs.agent_sideboard.len();
            let error = PackedRows::new(&arrays).append(&obs, &limited).unwrap_err();
            assert!(matches!(
                &error,
                ObservationEncodeError::Capacity {
                    field: "decklist definitions",
                    ..
                }
            ));
            let direct = actual.append_game(&game, viewer, &limited).unwrap_err();
            assert!(matches!(direct, ObservationWriteError::Encoding(e) if e == error));
            expected.append(&obs, &config).unwrap();
            actual.append_game(&game, viewer, &config).unwrap();
            for (name, table) in expected.tables() {
                assert_eq!(
                    actual.table(name).offsets,
                    table.offsets,
                    "{name} {viewer:?} {disclosure:?}"
                );
                assert_eq!(
                    actual.table(name).values,
                    table.values,
                    "{name} {viewer:?} {disclosure:?}"
                );
            }
        }
    }
}

#[test]
fn closed_opponent_refuses_hidden_information_sampling() {
    let mut env = Env::new(7, true, false);
    env.reset(configs(DecklistDisclosure::Closed)).unwrap();
    for viewer in [0, 1] {
        for error in [
            env.possible_world_space(viewer).err(),
            env.hidden_hand_constraints(viewer).err(),
        ] {
            assert!(error.expect("refused").0.starts_with("decklist closed"));
        }
    }
    assert!(env
        .determinize(0, 3)
        .unwrap_err()
        .0
        .starts_with("decklist closed"));
    assert!(env
        .flat_mc_scores(1, 1, 3, 10)
        .unwrap_err()
        .0
        .starts_with("decklist closed"));

    let mut open = Env::new(7, true, false);
    open.reset(configs(DecklistDisclosure::Open)).unwrap();
    open.possible_world_space(0).unwrap();
    open.determinize(0, 3).unwrap();
}

#[test]
fn mixed_game_disclosure_is_seeded_and_independent_of_the_deal() {
    let mut seen = [false; 2];
    for seed in 0..8 {
        let mut setup = configs(DecklistDisclosure::Closed);
        setup.decklists = DecklistMode::Mixed;
        let game = Game::new(setup, seed, true);
        let disclosure = game.state.disclosure;
        seen[usize::from(disclosure.is_open())] = true;
        let control = Game::new(configs(disclosure), seed, true);
        for seat in [PlayerId(0), PlayerId(1)] {
            let view = Observation::for_player(&game, seat);
            assert_eq!(view.decklists_closed, !disclosure.is_open());
            assert_eq!(
                view.to_json(),
                Observation::for_player(&control, seat).to_json()
            );
        }
    }
    assert_eq!(seen, [true, true]);
}
