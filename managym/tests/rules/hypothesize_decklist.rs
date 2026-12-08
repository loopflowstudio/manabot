use super::*;
use crate::{
    agent::{
        action::{Action, ActionSpaceKind},
        observation_encoder::ObservationEncoderConfig,
        observation_rows::InputRows,
    },
    cards::setups::authored_setup,
    decision::{Command, SemanticError},
    known_decklist::HypothesisError,
    state::{hash, player::DecklistDisclosure},
};
use rand::RngCore;

fn setup(disclosure: DecklistDisclosure) -> GameSetup {
    let pack = authored_setup("two_deck").unwrap();
    let players = ["ur_lessons", "gw_allies"]
        .iter()
        .map(|key| pack.player_config(key, key).unwrap())
        .collect::<Vec<_>>();
    let mut setup = GameSetup::from(players);
    setup.decklists = disclosure.into();
    setup
}

fn midgame(disclosure: DecklistDisclosure) -> Env {
    let mut env = Env::new(7, true, false)
        .with_decision_memory_include_own(true)
        .with_player_policies([
            PlayerPolicy::Agent,
            PlayerPolicy::Heuristic { max_actions: None },
        ]);
    env.reset(setup(disclosure)).unwrap();
    for _ in 0..80 {
        let game = env.game.as_ref().unwrap();
        assert!(!game.is_game_over());
        let space = game.action_space().unwrap();
        assert_eq!(space.player, Some(PlayerId(0)));
        if game.state.turn.turn_number >= 3 && space.kind == ActionSpaceKind::Priority {
            return env;
        }
        let action = space
            .actions
            .iter()
            .position(|action| matches!(action, Action::PlayLand { .. }))
            .unwrap_or(0);
        env.step(action as i64).unwrap();
    }
    panic!("fixture must reach a midgame priority decision");
}

fn alternate_truth(env: &Env, known: &KnownDecklist) -> Env {
    let mut alternate = env
        .snapshot()
        .unwrap()
        .restore(RestoreOptions::default())
        .unwrap();
    let game = alternate.game.as_mut().unwrap();
    let content = default_content_pack();
    let definitions = ["Swamp", "Mountain"].map(|name| content.definition_id(name).unwrap());
    let mut hidden = game.unseen_objects(known.opponent, known.viewer);
    hidden.extend(
        game.state.players[known.opponent.0]
            .sideboard
            .iter()
            .filter_map(|&card| {
                let object = game.state.object_of(card);
                game.state.zones.zone_of(object).is_none().then_some(object)
            }),
    );
    for (index, object) in hidden.into_iter().enumerate() {
        if game.is_foretold(object) {
            continue;
        }
        let id = definitions[index % definitions.len()];
        let row = content.definition(id).unwrap();
        game.assign_sampled_printing(object, id, Arc::clone(&row.printed));
    }
    if !game.is_game_over() && game.action_space().unwrap().player == Some(known.opponent) {
        // Recompute the mutated truth's offers at the same binding revision.
        let (space, aliases) = game.fold_action_space(game.priority_action_space(known.opponent));
        let published = game.published_decision.as_mut().unwrap();
        published.space = space;
        published.aliases = aliases;
    }
    alternate
}

fn state_digest(game: &Game) -> String {
    hash::state_digest(
        &game.state,
        game.action_space(),
        game.pending_choice.as_ref(),
        game.skip_trivial,
        game.skip_trivial_count,
    )
}

fn assert_same_game(left: &Game, right: &Game) {
    assert_eq!(state_digest(left), state_digest(right));
    assert_eq!(format!("{:?}", left.state), format!("{:?}", right.state));
    assert_eq!(left.decision_memory, right.decision_memory);
    assert_eq!(
        format!("{:?}", left.published_decision),
        format!("{:?}", right.published_decision)
    );
    assert_eq!(
        left.semantic_object_candidates,
        right.semantic_object_candidates
    );
    assert_eq!(left.decision_epoch, right.decision_epoch);
    let mut left_rng = left.state.rng.clone();
    let mut right_rng = right.state.rng.clone();
    for _ in 0..8 {
        assert_eq!(left_rng.next_u64(), right_rng.next_u64());
    }
}

#[test]
fn hypothesize_decklist_replaces_hidden_truth_at_every_root() {
    let mut source = midgame(DecklistDisclosure::Closed);
    assert!(source.heuristics[1].is_some());
    let viewer = PlayerId(0);
    let actor = ["viewer", "opponent", "terminal"];
    for root in actor {
        match root {
            "opponent" => {
                let game = source.game.as_mut().unwrap();
                for _ in 0..32 {
                    if game.action_space().unwrap().player == Some(PlayerId(1)) {
                        break;
                    }
                    game.step(0).unwrap();
                }
                assert_eq!(game.action_space().unwrap().player, Some(PlayerId(1)));
                assert_eq!(game.action_space().unwrap().kind, ActionSpaceKind::Priority);
            }
            "terminal" => {
                source
                    .game
                    .as_mut()
                    .unwrap()
                    .random_playout(2048, None)
                    .unwrap();
                assert!(source.is_game_over());
            }
            _ => {
                assert_eq!(source.current_agent_index(), Some(0));
            }
        }
        let known = source.known_decklist(viewer.0).unwrap();
        assert!(
            !known.known_main.is_empty(),
            "fixture has public opponent cards"
        );
        // Terminal play may reveal additional cards, so start with a fresh
        // completion of each root's known counts.
        let mut main = known.known_main.clone();
        let missing = known.main_size - main.values().sum::<usize>();
        for (name, count) in [("Island", missing / 2), ("Mountain", missing - missing / 2)] {
            if count > 0 {
                *main.entry(name.into()).or_default() += count;
            }
        }
        let mut sideboard = known.known_sideboard.clone();
        let missing = known.sideboard_size - sideboard.values().sum::<usize>();
        if missing > 0 {
            *sideboard.entry("Mountain".into()).or_default() += missing;
        }
        let deck = Deck::new(main, sideboard);
        let alternate = alternate_truth(&source, &known);
        assert_eq!(alternate.known_decklist(viewer.0).unwrap(), known, "{root}");

        let seed = 5;
        let mut branch = source.hypothesize_decklist(&known, &deck, seed).unwrap();
        let other = alternate.hypothesize_decklist(&known, &deck, seed).unwrap();
        let game = source.game.as_ref().unwrap();
        assert_same_game(branch.game.as_ref().unwrap(), other.game.as_ref().unwrap());
        assert!(branch.reset_setup.is_none() && other.reset_setup.is_none());
        assert!(branch.heuristics[1].is_none() && other.heuristics[1].is_none());
        for position in [&branch, &other] {
            let view = position
                .observation_for_player_with_events(viewer.0)
                .unwrap();
            assert!(view.recent_events.is_empty());
        }
        assert_eq!(branch.seed(), seed);
        assert_eq!(other.seed(), seed);
        assert_eq!(branch.snapshot().unwrap().seed(), seed);
        assert_eq!(other.snapshot().unwrap().seed(), seed);

        let mut invalid = deck.clone();
        invalid.main.insert("Invented card".into(), 1);
        for env in [&source, &alternate] {
            assert!(matches!(
                env.hypothesize_decklist(&known, &invalid, seed),
                Err(HypothesisError::InvalidDeck(_))
            ));
        }
        let observation = branch.observation_for_player(0).unwrap();
        assert_eq!(observation.opponent.main_counts, None);
        let config = ObservationEncoderConfig::default();
        let encoded = InputRows::read(&observation, &config).unwrap();
        assert!(encoded.seat("decklists", 1).is_empty());

        if root == "viewer" {
            assert!(!game.decision_memory[1].is_empty());
            assert!(branch.game.as_ref().unwrap().decision_memory[1].is_empty());
            assert_eq!(
                game.decision_memory[0],
                branch.game.as_ref().unwrap().decision_memory[0]
            );

            let wrong = game
                .hypothesis_sorted_by_old_printing(&known, &deck, seed)
                .unwrap();
            let wrong_other = alternate
                .game
                .as_ref()
                .unwrap()
                .hypothesis_sorted_by_old_printing(&known, &deck, seed)
                .unwrap();
            assert_ne!(state_digest(&wrong), state_digest(&wrong_other));

            assert!(source.flat_mc_scores(1, 1, 3, 10).is_err());
            assert!(source.flat_mc_scores_fixed_world(1, 3, 10).is_err());
            assert!(source.rollout_pool(1, 1, 3, 10).is_err());
            assert!(source.hidden_hand_constraints(0).is_err());
            assert!(source.possible_world_space(0).is_err());
            assert!(branch.hidden_hand_constraints(1).is_err());
            assert!(!branch.hidden_hand_constraints(0).unwrap().pool.is_empty());
            assert!(branch.flat_mc_scores(1, 1, 3, 10).unwrap().simulations > 0);
            assert!(
                branch
                    .flat_mc_scores_fixed_world(1, 3, 10)
                    .unwrap()
                    .simulations
                    > 0
            );
            branch.rollout_pool(1, 1, 3, 10).unwrap();
            branch.possible_world_space(0).unwrap();
            let snapshot = branch.snapshot().unwrap();
            assert!(snapshot.to_replay_json().is_err());
            snapshot
                .restore(RestoreOptions {
                    mode: BranchMode::Determinize { viewer: 0, seed: 3 },
                    ..Default::default()
                })
                .unwrap();
            branch.determinize(0, 3).unwrap();
        } else if root == "opponent" {
            assert!(branch.flat_mc_scores_fixed_world(1, 3, 10).is_err());
            let frame = game.semantic_decision_frame().unwrap();
            let next = branch
                .game
                .as_ref()
                .unwrap()
                .semantic_decision_frame()
                .unwrap();
            assert_eq!(next.revision, frame.revision + 1);
            let old = Command {
                command_id: "before-hypothesis".into(),
                expected_revision: frame.revision,
                offer_id: frame.offers[0].id.0,
                object_preconditions: Vec::new(),
            };
            assert!(matches!(
                branch.game.as_mut().unwrap().execute_semantic_command(&old),
                Err(SemanticError::StaleRevision { .. })
            ));
        }
    }
}

#[test]
fn open_deck_hypothesis_scrubs_private_player_history() {
    let source = midgame(DecklistDisclosure::Open);
    let known = source.known_decklist(0).unwrap();
    assert!(known.complete);
    let deck = &source.player_configs()[1].deck;
    let branch = source.hypothesize_decklist(&known, deck, 5).unwrap();
    assert!(branch.heuristics[1].is_none());
    assert!(branch.game.as_ref().unwrap().decision_memory[1].is_empty());
    assert!(branch.player_configs().is_empty());
    assert!(branch
        .observation_for_player(0)
        .unwrap()
        .opponent
        .main_counts
        .is_some());

    let mut mismatched = deck.clone();
    mismatched.sideboard = BTreeMap::from([("Island".into(), known.sideboard_size)]);
    assert!(matches!(
        source.hypothesize_decklist(&known, &mismatched, 5),
        Err(HypothesisError::InvalidDeck(_))
    ));
}

#[test]
fn hypothesize_decklist_rejects_a_deck_without_a_printing_for_foretell() {
    let deck = BTreeMap::from([("Sozin's Comet".into(), 20)]);
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("hero", BTreeMap::from([("Island".into(), 20)])),
        PlayerConfig::new("opponent", deck.clone()),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut source = Env::new(7, true, false);
    source.reset(setup).unwrap();
    let game = source.game.as_mut().unwrap();
    let opponent = PlayerId(1);
    let object = game.state.zones.zone_objects(ZoneType::Hand, opponent)[0];
    let card = game.state.card_of(object).unwrap();
    game.complete_foretell(opponent, card);

    let known = source.known_decklist(0).unwrap();
    assert!(known.known_main.is_empty());
    let alternate = alternate_truth(&source, &known);
    assert_eq!(alternate.known_decklist(0).unwrap(), known);
    let infeasible = Deck::new(BTreeMap::from([("Mountain".into(), 20)]), BTreeMap::new());
    for env in [&source, &alternate] {
        assert!(matches!(
            env.hypothesize_decklist(&known, &infeasible, 5),
            Err(HypothesisError::InfeasibleHypothesis)
        ));
    }
    let feasible = Deck::new(deck, BTreeMap::new());
    let branch = source.hypothesize_decklist(&known, &feasible, 5).unwrap();
    let game = branch.game.as_ref().unwrap();
    assert_eq!(
        game.hidden_commitments(PlayerId(0))
            .hidden_slots(game, opponent)
            .exile_counts(),
        (1, 0)
    );
}

#[test]
fn hypothesize_decklist_and_determinize_refuse_an_opponent_mid_cast() {
    let mut game = Game::new(
        vec![
            PlayerConfig::new("hero", BTreeMap::from([("Island".into(), 30)])),
            PlayerConfig::new(
                "opponent",
                BTreeMap::from([("Mountain".into(), 24), ("Lightning Bolt".into(), 16)]),
            ),
        ],
        7,
        true,
    );
    let viewer = PlayerId(0);
    let opponent = PlayerId(1);
    for _ in 0..80 {
        let space = game.action_space().unwrap();
        if space.player == Some(opponent) && game.pending_choice.is_some() {
            let deck = Deck::new(
                BTreeMap::from([("Mountain".into(), 24), ("Lightning Bolt".into(), 16)]),
                BTreeMap::new(),
            );
            let known = game.known_decklist(viewer).unwrap();
            let expected = "cannot sample while the opponent is casting or activating";
            assert_eq!(game.determinize(viewer, 5).unwrap_err().0, expected);
            assert!(matches!(
                game.hypothesize_decklist(&known, &deck, 5),
                Err(HypothesisError::Agent(error)) if error.0 == expected
            ));
            return;
        }
        let index = space
            .actions
            .iter()
            .position(|action| matches!(action, Action::PlayLand { .. } | Action::CastSpell { .. }))
            .unwrap_or(0);
        game.step(index).unwrap();
    }
    panic!("fixture must reach an opponent casting choice");
}

#[test]
fn hypothesize_decklist_distinguishes_an_unlucky_seed_from_an_impossible_deal() {
    use crate::{
        flow::decision::EffectFrame,
        state::{ability::Effect, binding::ZoneSelection, predicate::CardPredicate},
    };
    let owner = PlayerId(1);
    let viewer = PlayerId(0);
    let deck = Deck::new(
        BTreeMap::from([("Hill Giant".into(), 7), ("Mountain".into(), 33)]),
        BTreeMap::new(),
    );
    let mut setup = GameSetup::from(vec![
        PlayerConfig::new("viewer", BTreeMap::from([("Island".into(), 40)])),
        PlayerConfig::new("owner", deck.main.clone()),
    ]);
    setup.decklists = DecklistDisclosure::Closed.into();
    let mut source = Game::new(setup, 64, false);
    source.keep_opening_hands();
    for object in source
        .state
        .zones
        .zone_objects(ZoneType::Hand, owner)
        .to_vec()
    {
        source.state.place_object(object, owner, ZoneType::Library);
    }
    let giants: Vec<_> = source
        .state
        .zone_cards(ZoneType::Library, owner)
        .map(|card| source.state.object_of(card))
        .filter(|&object| source.state[object].name == "Hill Giant")
        .collect();
    for &giant in &giants {
        source.state.place_object(giant, owner, ZoneType::Hand);
    }
    // The real hidden deal is a witness. A redraw needs all seven creatures
    // in the seven hand slots to resume this already-completed selection.
    let mut frame = EffectFrame::new(
        viewer,
        vec![Effect::choose_one(vec![vec![], vec![Effect::gain_life(2)]])],
    );
    frame.selected = giants;
    frame.selected_from = Some(
        ZoneSelection {
            owner,
            zone: ZoneType::Hand,
            predicate: CardPredicate::creature(),
        }
        .into(),
    );
    source.run_frame(frame);
    source.publish_action_space(source.suspended_decision_action_space().unwrap());
    assert_eq!(source.action_space().unwrap().player, Some(viewer));
    let known = source.known_decklist(viewer).unwrap();
    assert!(matches!(
        source.hypothesize_decklist(&known, &deck, 5),
        Err(HypothesisError::SamplingExhausted)
    ));
    source.hypothesized_for = crate::known_decklist::HypothesisSeat::from_player(viewer);
    let before = source.state.deterministic_hash();
    assert!(matches!(
        source.determinize_checked(viewer, 5),
        Err(crate::flow::search::DeterminizeError::Exhausted(_))
    ));
    assert_eq!(source.state.deterministic_hash(), before);
    let mut env = Env::new(64, false, false);
    env.game = Some(source);
    assert!(matches!(
        env.flat_mc_scores_checked(1, 1, 5, 10),
        Err(crate::flow::search::DeterminizeError::Exhausted(_))
    ));
    assert!(matches!(
        env.rollout_pool_checked(1, 1, 5, 10),
        Err(crate::flow::search::DeterminizeError::Exhausted(_))
    ));
    let snapshot = env.snapshot().unwrap();
    let options = RestoreOptions {
        mode: BranchMode::Determinize {
            viewer: viewer.0,
            seed: 5,
        },
        ..RestoreOptions::default()
    };
    assert!(matches!(
        snapshot.restore_checked(options),
        Err(crate::flow::search::DeterminizeError::Exhausted(_))
    ));
}
