// setup.rs
// Game construction and initialization.

use rand::{seq::SliceRandom, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::{
    agent::action::AgentError,
    cards::{content_pack::default_content_pack, deck_admission::admit_submitted},
    flow::{
        card_capture::{snapshots, CaptureMode, CardCapture},
        game::{Game, GameState, TrackedState},
        priority::PriorityState,
        statistics::Statistics,
        turn::TurnState,
    },
    state::{
        game_object::{Card, CardId, CardVec, IdGenerator, ObjectVec, PermanentVec, PlayerId},
        player::{DecklistDisclosure, GameSetup, Player},
        zone::{ZoneManager, ZoneType},
    },
};

#[cfg(test)]
thread_local! {
    pub(crate) static CONSTRUCTIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    pub(crate) static FAIL_CONSTRUCTION: std::cell::Cell<Option<u64>> = const { std::cell::Cell::new(None) };
}

impl Game {
    /// A match on the catalog. Panics when a deck submitted to the world fails
    /// admission; [`crate::agent::env::Env::reset`] checks that first.
    pub fn new(player_configs: impl Into<GameSetup>, seed: u64, skip_trivial: bool) -> Self {
        Self::construct(&player_configs.into(), seed, skip_trivial, None, false)
            .expect("game setup produces an opening decision")
    }

    #[cfg(test)]
    pub(crate) fn new_capturing(
        player_configs: impl Into<GameSetup>,
        seed: u64,
        skip_trivial: bool,
    ) -> Self {
        Self::construct(
            &player_configs.into(),
            seed,
            skip_trivial,
            Some(CaptureMode::Cards),
            false,
        )
        .unwrap()
    }

    pub(crate) fn construct(
        player_configs: &GameSetup,
        seed: u64,
        skip_trivial: bool,
        capture: Option<CaptureMode>,
        statistics: bool,
    ) -> Result<Self, AgentError> {
        #[cfg(test)]
        CONSTRUCTIONS.set(CONSTRUCTIONS.get() + 1);
        admit_submitted(player_configs)
            .unwrap_or_else(|error| panic!("submitted deck is not admitted: {error}"));
        let mut game = Self::undealt(player_configs, seed, skip_trivial);

        for player in [PlayerId(0), PlayerId(1)] {
            // Use the original, eventless opening draw (CR 103.3, 103.5).
            let state = &mut *game.state;
            state
                .zones
                .shuffle(ZoneType::Library, player, &mut state.rng);
            for _ in 0..7 {
                if let Some(object) = state.zones.top(ZoneType::Library, player) {
                    state
                        .zones
                        .place(&state.objects, object, player, ZoneType::Hand);
                }
            }
        }
        game.state.turn.turn_number = 0;
        if capture.is_some() || statistics {
            let initial = snapshots(&game);
            if statistics {
                game.statistics = Some(Box::new(Statistics::new(&initial, true)));
            }
            game.card_capture =
                capture.map(|mode| Box::new(CardCapture::new(&game, initial.clone(), mode)));
            game.capture_originals = Some(std::sync::Arc::new(
                initial.into_iter().map(|card| (card.copy, card)).collect(),
            ));
        }
        #[cfg(test)]
        if FAIL_CONSTRUCTION.get() == Some(seed) {
            FAIL_CONSTRUCTION.set(None);
            return Err(AgentError("stalled opening".into()));
        }
        game.tick()?;
        Ok(game)
    }

    /// Shared roster allocation before an opening deal or position injection.
    pub(super) fn undealt(player_configs: &GameSetup, seed: u64, skip_trivial: bool) -> Self {
        let disclosure = player_configs.decklists.resolve(seed);
        let content = default_content_pack();
        assert_eq!(player_configs.len(), 2, "game supports exactly two players");

        let mut id_gen = IdGenerator::default();

        let mut players = [
            Player::new(id_gen.next_id(), 0, player_configs[0].name.clone()),
            Player::new(id_gen.next_id(), 1, player_configs[1].name.clone()),
        ];

        let mut cards = Vec::new();
        let mut objects = ObjectVec::default();
        let mut object_to_permanent = ObjectVec::default();
        let mut zones = ZoneManager::default();

        // Allocate both main decks before either sideboard. Each section and
        // seat has a fixed stream, independent of the other rosters' sizes.
        for sideboard in [false, true] {
            for (seat, config) in player_configs.iter().enumerate() {
                let (counts, roster, stream) = if sideboard {
                    (
                        &config.deck.sideboard,
                        &mut players[seat].sideboard,
                        2 + seat,
                    )
                } else {
                    (&config.deck.main, &mut players[seat].deck, seat)
                };
                let names = counts.iter().flat_map(|(name, &qty)| {
                    assert!(
                        !sideboard || qty > 0,
                        "sideboard count must be positive: {name}"
                    );
                    std::iter::repeat_n(name.as_str(), qty)
                });
                *roster = allocate_roster(names, disclosure, seed, stream as u64, |name| {
                    let object = content
                        .instantiate(name, PlayerId(seat), id_gen.next_id())
                        .unwrap_or_else(|| {
                            let section = if sideboard { "sideboard" } else { "decklist" };
                            panic!("unknown card in {section}: {name}")
                        });
                    let object_id = zones.allocate();
                    cards.push(Card::of(&object));
                    objects.push(object);
                    object_to_permanent.push(None);
                    objects
                        .card_id(object_id)
                        .expect("deck entries must be cards")
                })
                .into();
            }
        }

        for player in [PlayerId(0), PlayerId(1)] {
            for &card in players[player.0].deck.iter() {
                zones.place(&objects, zones.object_of(card), player, ZoneType::Library);
            }
        }

        use super::history_reads::HistoryReads;
        let pool_history_reads = if disclosure.is_open() {
            let mut reads = HistoryReads::default();
            for card in &cards {
                reads.include(HistoryReads::definition(card.definition));
            }
            reads
        } else {
            HistoryReads::ALL
        };

        let pool_morph_or_suspend = !disclosure.is_open()
            || objects.iter().any(|object| {
                let (_, printed) = object.retained_definition();
                printed.may_morph_or_suspend()
            });

        Self {
            pool_history_reads,
            pool_morph_or_suspend,
            derived: Default::default(),
            payment_cache: Default::default(),
            staged_announced: Default::default(),
            state: TrackedState::new(GameState {
                procedure: crate::flow::game::GameProcedure::OpeningHands(Default::default()),
                cards: CardVec::new(cards),
                objects,
                permanents: PermanentVec::default(),
                object_to_permanent,
                object_lki: Default::default(),
                spell_lki: Default::default(),
                players,
                disclosure,
                zones,
                library_order_pins: Default::default(),
                library_top_exposure: None,
                library_top_announcement: None,
                turn: TurnState::new(PlayerId(0)),
                priority: PriorityState::default(),
                stack_objects: Vec::new(),
                combat: None,
                events: Default::default(),
                pending_events: Default::default(),
                observation_events: Default::default(),
                pending_triggers: Vec::new(),
                trigger_placement: None,
                delayed_triggers: Vec::new(),
                exile_links: Vec::new(),
                object_counters: Default::default(),
                effects: crate::state::effect::EffectRecords::default(),
                cast_permissions: Default::default(),
                suspended_decision: None,
                cast_caller: None,
                trigger_enqueue_counter: 0,
                rng: ChaCha8Rng::seed_from_u64(seed),
                id_gen,
            }),
            policy_history: Default::default(),
            decision_memory: Default::default(),
            decision_memory_enabled: false,
            record_viewer_history: true,
            decision_memory_include_own: false,
            hypothesized_for: Default::default(),
            seen: None,
            skip_trivial,
            mana_floats: player_configs.mana_floats,
            mana_payment: player_configs.mana_payment,
            published_decision: None,
            decision_epoch: 0,
            semantic_object_candidates: Default::default(),
            pending_choice: None,
            skip_trivial_count: 0,
            skipped_priority_passes: 0,
            card_capture: None,
            #[cfg(any(test, feature = "python"))]
            external_trigger_batch: None,
            committed_choices: None,
            statistics: None,
            ability_coverage: None,
            presentation: None,
            public_facts: None,
            capture_drawing: None,
            capture_originals: Default::default(),
        }
    }
}

/// Allocate physical cards in viewer-safe order and return the canonical name
/// order used to deal libraries and offer sideboard choices.
fn allocate_roster<'a>(
    names: impl Iterator<Item = &'a str>,
    disclosure: DecklistDisclosure,
    seed: u64,
    stream: u64,
    mut allocate: impl FnMut(&'a str) -> CardId,
) -> Vec<CardId> {
    if disclosure.is_open() {
        return names.map(allocate).collect();
    }

    let mut copies: Vec<_> = names.enumerate().collect();
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ u64::from_be_bytes(*b"cardslot"));
    rng.set_stream(stream);
    copies.shuffle(&mut rng);

    let mut roster = vec![None; copies.len()];
    for (index, name) in copies {
        roster[index] = Some(allocate(name));
    }
    roster
        .into_iter()
        .map(|card| card.expect("every roster entry allocated"))
        .collect()
}
