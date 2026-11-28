// decklist_disclosure.rs
// Open and closed decklists: what each viewer's observation carries, and
// that hidden-information sampling refuses a closed opponent.

use managym::state::player::ManaFloats;
use std::collections::BTreeMap;

use managym::{
    agent::{
        observation::{EventEntityKind, EventType, Observation, PlayerData},
        observation_encoder::{encode, ObservationEncoderConfig, DECKLIST_DIM},
    },
    cards::setups::authored_setup,
    possible_worlds::HiddenHandConstraints,
    state::{
        game_object::PlayerId,
        player::{DecklistDisclosure, DecklistMode, GameSetup},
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

#[test]
fn closed_card_ids_do_not_rank_the_unseen_list() {
    let (viewer, opponent) = (PlayerId(0), PlayerId(1));
    let deck_size = 40;
    let half = deck_size / 2;
    for (unseen, open_lower_share) in [("Evolving Wilds", 0.0), ("Island", 1.0)] {
        for disclosure in [DecklistDisclosure::Open, DecklistDisclosure::Closed] {
            let mut setup = GameSetup::from(vec![
                PlayerConfig::new("viewer", BTreeMap::from([("Mountain".into(), deck_size)])),
                PlayerConfig::new(
                    "opponent",
                    BTreeMap::from([("Forest".into(), half), (unseen.into(), half)]),
                ),
            ]);
            setup.decklists = disclosure.into();
            let seeds = if disclosure.is_open() { 1 } else { 64 };
            let mut lower = [0; 2];
            let mut contiguous = [0; 2];
            for seed in 0..seeds {
                let mut game = Game::new(setup.clone(), seed, true);
                let offset = |seat, card| {
                    let block_start = seat * deck_size;
                    [
                        game.state.cards[card].public_id.0 as usize - 2 - block_start,
                        game.state.object_of(card).slot() - block_start,
                    ]
                };
                for (seat, player) in game.state.players.iter().enumerate() {
                    let offsets: Vec<_> =
                        player.deck.iter().map(|&card| offset(seat, card)).collect();
                    for axis in 0..2 {
                        let mut rows: Vec<_> = offsets.iter().map(|row| row[axis]).collect();
                        rows.sort_unstable();
                        assert!(rows.into_iter().eq(0..deck_size));
                    }
                }

                let forests: Vec<_> = game.state.players[opponent.0]
                    .deck
                    .iter()
                    .copied()
                    .filter(|&card| game.state[game.state.object_of(card)].name == "Forest")
                    .collect();
                assert_eq!(forests.len(), half);
                for axis in 0..2 {
                    let mut rows: Vec<_> = forests
                        .iter()
                        .map(|&card| offset(opponent.0, card)[axis])
                        .collect();
                    rows.sort_unstable();
                    lower[axis] += rows.iter().filter(|&&row| row < half).count();
                    contiguous[axis] += usize::from(rows[half - 1] - rows[0] == half - 1);
                }

                if seed == 0 {
                    let forest = forests[0];
                    let [id_offset, slot_offset] = offset(opponent.0, forest);
                    let moved =
                        game.move_object(game.state.object_of(forest), ZoneType::Battlefield);
                    assert_eq!(moved.slot(), deck_size + slot_offset);
                    let view = Observation::for_player(&game, viewer);
                    assert_eq!(view.opponent_permanents.len(), 1);
                    let land = &view.opponent_permanents[0];
                    assert_eq!(land.characteristics.name, "Forest");
                    assert_eq!(land.object_id, Some((2 + deck_size + id_offset) as i32));

                    // The acting view carries the committed event window.
                    assert_eq!(game.agent_player(), viewer);
                    let events = game.take_observation_events();
                    let view = Observation::new(&game, &events);
                    let movement = view
                        .recent_events
                        .iter()
                        .find(|event| {
                            event.event_type == EventType::CardMoved as i32
                                && event.to_zone == ZoneType::Battlefield as i32
                        })
                        .expect("viewer sees the land enter");
                    assert_eq!(movement.source_kind, EventEntityKind::Card as i32);
                    assert_eq!(movement.source_id, (deck_size + slot_offset) as i32);
                }
            }
            for count in lower {
                let share = count as f64 / (seeds as usize * half) as f64;
                if disclosure.is_open() {
                    assert_eq!(share, open_lower_share, "{unseen}");
                } else {
                    assert!((0.45..=0.55).contains(&share), "{unseen}: {share}");
                }
            }
            assert_eq!(contiguous, [usize::from(disclosure.is_open()); 2]);
        }
    }
}

#[test]
fn closed_and_open_deal_the_same_names() {
    for seed in 0..8 {
        let open = Game::new(configs(DecklistDisclosure::Open), seed, true);
        let closed = Game::new(configs(DecklistDisclosure::Closed), seed, true);
        for seat in [PlayerId(0), PlayerId(1)] {
            for zone in [ZoneType::Hand, ZoneType::Library] {
                let open_names = open
                    .state
                    .zones
                    .zone_objects(zone, seat)
                    .iter()
                    .map(|id| &open.state[*id].name);
                let closed_names = closed
                    .state
                    .zones
                    .zone_objects(zone, seat)
                    .iter()
                    .map(|id| &closed.state[*id].name);
                assert!(
                    open_names.eq(closed_names),
                    "seed {seed}, {seat:?}, {zone:?}"
                );
            }
        }
    }
}

#[test]
fn closed_sideboard_keeps_name_order_for_the_owner_but_shuffles_ids() {
    let mut shuffled = [false; 2];
    for seed in 0..8 {
        let open = Game::new(configs(DecklistDisclosure::Open), seed, true);
        let closed = Game::new(configs(DecklistDisclosure::Closed), seed, true);
        for seat in [PlayerId(0), PlayerId(1)] {
            let open_view = Observation::for_player(&open, seat);
            let closed_view = Observation::for_player(&closed, seat);
            let open_sideboard = &open_view.agent_sideboard;
            let closed_sideboard = &closed_view.agent_sideboard;
            assert!(open_sideboard
                .iter()
                .map(|card| &card.name)
                .eq(closed_sideboard.iter().map(|card| &card.name),));
            assert!(open_sideboard.windows(2).all(|pair| {
                pair[0].name <= pair[1].name && pair[0].candidate_id < pair[1].candidate_id
            }));
            shuffled[seat.0] |= closed_sideboard
                .windows(2)
                .any(|pair| pair[0].candidate_id > pair[1].candidate_id);
        }
    }
    assert_eq!(shuffled, [true; 2]);
}

#[test]
fn decklist_rows_encode_known_lists_and_zero_for_a_closed_opponent() {
    let config = ObservationEncoderConfig::default();
    let width = config.max_cards_per_player * DECKLIST_DIM;
    for disclosure in [DecklistDisclosure::Open, DecklistDisclosure::Closed] {
        let game = Game::new(configs(disclosure), 7, true);
        let obs = Observation::for_player(&game, PlayerId(0));
        let encoded = encode(&obs, &config).unwrap();
        let (agent, opponent) = encoded.decklists.split_at(width);
        let main_total =
            |rows: &[f32]| -> f32 { rows.chunks(DECKLIST_DIM).map(|row| row[1]).sum() };
        assert_eq!(main_total(agent), 41.0);
        assert!(agent
            .chunks(DECKLIST_DIM)
            .take_while(|row| row[0] > 0.0)
            .collect::<Vec<_>>()
            .windows(2)
            .all(|pair| pair[0][0] < pair[1][0]));
        match disclosure {
            DecklistDisclosure::Open => assert_eq!(main_total(opponent), 40.0),
            DecklistDisclosure::Closed => assert!(opponent.iter().all(|value| *value == 0.0)),
        }
    }
}

#[test]
fn closed_opponent_refuses_hidden_information_sampling() {
    let mut env = Env::new(7, true, false, false);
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

    let mut open = Env::new(7, true, false, false);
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
