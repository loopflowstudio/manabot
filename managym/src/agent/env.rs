#[cfg(feature = "python")]
use crate::agent::decision_surface::DecisionSubmission;
#[cfg(feature = "python")]
use crate::agent::observation_limits::ObservationLimits;
#[cfg(feature = "python")]
#[doc(hidden)]
pub use crate::agent::public_facts::groups::{PublicGroupError, PublicGroupSlice};
#[cfg(feature = "python")]
use crate::search_state::{identity, SearchStateIdentity};
use crate::state::player::{ManaFloats, ManaPayment};
use crate::{
    agent::{
        action::AgentError, decision_surface::DecisionSurface, heuristic::Heuristic,
        observation::Observation, player_policy::PlayerPolicy,
    },
    cards::{
        content_pack::{default_content_pack, ContentPackManifest},
        names::NameVocabulary,
    },
    decision::{
        Command as SemanticCommand, DecisionFrame, Observation as SemanticObservation,
        SemanticTransition,
    },
    decision_view::DecisionView,
    flow::{
        card_capture::CaptureMode,
        event::GameEvent,
        game::Game,
        search::{mix_seed, DeterminizeError},
        state_edit::GameStateEdit,
    },
    infra::profiler::{empty_info_dict, insert_info, InfoDict, InfoValue, Profiler},
    known_decklist::{HiddenSlotClass, HypothesisError, KnownDecklist},
    possible_worlds::{MaterializeMode, PossibleWorldSpace, PossibleWorldSpaceProjection},
    search_state::{try_witness, SearchStateWitness},
    state::{
        deck::Deck,
        game_object::PlayerId,
        player::{DecklistDisclosure, GameSetup, PlayerConfig},
        zone::ZoneType,
    },
};
use rand::Rng;
use std::{
    collections::BTreeMap,
    ops::ControlFlow,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

/// Detached authoritative hand for one native seat at the read boundary.
/// Never attach this to viewer observations, decision captures or policy inputs.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
pub struct HandSnapshot {
    pub player: usize,
    pub game_id: u64,
    pub seed: u64,
    pub revision: u64,
    pub cards: BTreeMap<String, usize>,
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl HandSnapshot {
    fn __repr__(&self) -> String {
        format!(
            "HandSnapshot(player={}, game_id={}, seed={}, revision={}, cards={:?})",
            self.player, self.game_id, self.seed, self.revision, self.cards
        )
    }
}

// A live game's lifetime token never enters replay or world hashes.
// Process-wide allocation distinguishes resets, vector replacements and branches.
static GAME_GENERATION: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
std::thread_local! {
    pub(super) static FRAME_PROJECTIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    pub(super) static PANIC_AFTER_GAME_STEP: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn current_agent(game: &Game) -> Result<PlayerId, AgentError> {
    game.action_space()
        .ok_or_else(|| AgentError("no active action space".to_string()))?
        .player
        .ok_or_else(|| AgentError("no agent player in current action space".to_string()))
}

pub(super) type Step<T> = (T, f64, bool, bool, InfoDict);

fn scalar_view(game: &Game, events: &[GameEvent]) -> Result<Observation, AgentError> {
    Observation::try_new(game, events)
}

// Built-in policies consume the full scalar view even when the eventual
// external chooser receives a packed observation.
fn chooser_view<T>(
    external: Option<usize>,
    project: impl Fn(&Game, &[GameEvent]) -> Result<T, AgentError>,
) -> impl Fn(&Game, &[GameEvent]) -> Result<ControlFlow<T, PlayerId>, AgentError> {
    move |game, events| {
        if !game.is_game_over() && external.is_some_and(|seat| seat != game.agent_player().0) {
            Ok(ControlFlow::Continue(game.agent_player()))
        } else {
            project(game, events).map(ControlFlow::Break)
        }
    }
}

fn finish_game_step<T>(
    game: &mut Game,
    agent: PlayerId,
    done: bool,
    retain_events: Option<&mut Vec<GameEvent>>,
    project: impl FnOnce(&Game, &[GameEvent]) -> Result<T, AgentError>,
) -> Result<Step<T>, AgentError> {
    #[cfg(feature = "benchmark")]
    let _timer = crate::benchmark_search::Timer::new("returned_observation_build");
    let events = game.take_observation_events();
    let observation = project(game, &events)?;
    if let Some(retained) = retain_events {
        *retained = events;
    }

    let (reward, info) = game_step_outcome(game, agent, done);
    Ok((observation, reward, done, false, info))
}

fn game_step_outcome(game: &Game, agent: PlayerId, done: bool) -> (f64, InfoDict) {
    let mut reward = 0.0;
    let mut info = empty_info_dict();
    if done {
        if let Some(winner) = game.winner_index() {
            reward = if winner == agent.0 { 1.0 } else { -1.0 };
            insert_info(&mut info, "winner_index", InfoValue::Int(winner as i64));
            insert_info(
                &mut info,
                "winner_name",
                InfoValue::String(game.state.players[winner].name.to_string()),
            );
        } else {
            insert_info(
                &mut info,
                "winner_name",
                InfoValue::String("draw".to_string()),
            );
            if game.state.mandatory_loop_draw() {
                insert_info(
                    &mut info,
                    "draw_reason",
                    InfoValue::String("mandatory_loop".to_string()),
                );
            }
        }
        for i in 0..2 {
            if let Some(reason) = game.state.loss(i).and_then(|loss| loss.reason()) {
                insert_info(
                    &mut info,
                    format!("p{i}_loss_reason"),
                    InfoValue::String(reason.to_string()),
                );
            }
        }
    }

    (reward, info)
}

/// Result of a flat Monte Carlo evaluation of the current action space.
#[derive(Clone, Debug)]
pub struct FlatMcResult {
    /// Mean playout score per legal action (win = 1.0, loss = 0.0,
    /// draw/step-cap = 0.5), for the player holding the current decision.
    pub scores: Vec<f64>,
    /// Total playouts performed (actions x worlds x rollouts).
    pub simulations: u64,
    /// Playouts that hit the step cap without terminating.
    pub cap_hits: u64,
}

mod provenance;
mod snapshot;
#[cfg(test)]
mod state_edit_tests;
use provenance::{GameProvenance, Intervention, RecordedAction};
pub use snapshot::{BranchMode, GameSnapshot, RestoreOptions, SnapshotMetadata};

#[cfg(feature = "python")]
#[doc(hidden)]
pub fn external_announced(
    env: &Env,
    id: u32,
) -> Result<(usize, Vec<usize>, Vec<usize>), AgentError> {
    use crate::state::stack_object::StackObject;
    let game = env
        .game
        .as_ref()
        .ok_or_else(|| AgentError("committed external play is missing".into()))?;
    let item = game
        .state
        .stack_objects
        .iter()
        .find(|item| item.id().0 == id)
        .ok_or_else(|| AgentError("committed external play is missing".into()))?;
    let target_clauses = (0..item.targets().len())
        .map(|i| item.target_clause(i))
        .collect();
    let modes = match item {
        StackObject::Spell(spell) => spell.chosen_modes.clone(),
        StackObject::TriggeredAbility(trigger) => trigger.chosen_modes.clone(),
        StackObject::ActivatedAbility(_) => Vec::new(),
    };
    Ok((
        game.stack_target_requirements(item, None).len(),
        target_clauses,
        modes,
    ))
}

#[cfg(feature = "python")]
#[doc(hidden)]
pub fn external_placed_triggers(env: &Env) -> Option<Vec<(u32, u32)>> {
    let game = env.game.as_ref()?;
    game.external_trigger_batch.as_ref()?.finished(game)
}

#[derive(Debug)]
pub struct Env {
    game: Option<Game>,
    pub(crate) heuristics: [Option<Box<Heuristic>>; 2],
    player_policies: [PlayerPolicy; 2],
    // The chooser at the failing operation, even if a step already advanced state.
    pub(super) gameplay_seat: Option<usize>,
    // Retain the batch before viewer projection so each policy seat gets its own view.
    last_step_events: Vec<GameEvent>,
    decision_events: bool,
    provenance: Option<GameProvenance>,
    slot_replay: Option<Box<provenance::SlotReplay>>,
    reset_setup: Option<Arc<GameSetup>>,
    collect_statistics: bool,
    retained_statistics: Vec<crate::flow::statistics::GameStatistics>,
    drained_generation: Option<u64>,
    pub(crate) record_terminal: bool,
    capture: Option<CaptureMode>,
    capture_choices: bool,
    retained_exposure: Vec<String>,
    skip_trivial: bool,
    decision_memory_enabled: bool,
    decision_memory_include_own: bool,
    /// Configured seed for the next reset.
    seed: u64,
    /// Originating reset seed, independent of pending resets and branch RNG seeds.
    reset_seed: u64,
    pub profiler: Profiler,
    possible_world_space_constructions: AtomicU64,
    pub(crate) capture_generation: u64,
}

#[derive(Default)]
pub(crate) struct GameRecording {
    statistics: Option<crate::flow::statistics::GameStatistics>,
    exposure: Option<String>,
}

#[cfg(feature = "python")]
#[doc(hidden)]
pub struct ClosedDeckWorlds {
    pub viewer: usize,
    pub offer_count: usize,
    pub snapshots: Vec<Arc<GameSnapshot>>,
}

/// One canonical space prepared for bounded materialization against the same
/// live `Env` root. It retains no source snapshot and never re-enumerates.
#[derive(Debug)]
pub struct PreparedPossibleWorldMaterializer {
    space: PossibleWorldSpace,
    space_identity: String,
    expected_space_identity: String,
    max_batch_size: usize,
    construction_count: u64,
}

impl PreparedPossibleWorldMaterializer {
    pub fn viewer(&self) -> usize {
        self.space.viewer().0
    }

    pub fn space_identity(&self) -> &str {
        &self.space_identity
    }

    pub fn support_size(&self) -> usize {
        self.space.worlds().len()
    }

    pub fn max_batch_size(&self) -> usize {
        self.max_batch_size
    }

    pub fn construction_count(&self) -> u64 {
        self.construction_count
    }

    pub fn materialize_indexes(
        &self,
        source: &Env,
        world_indexes: &[usize],
        seeds: &[u64],
        refresh_opponent_commitment: bool,
    ) -> Result<Vec<Env>, AgentError> {
        if self.space_identity != self.expected_space_identity {
            return Err(AgentError(
                "prepared possible-world space identity changed".to_string(),
            ));
        }
        let game = source.game.as_ref().ok_or_else(|| {
            AgentError("prepared materializer source called before reset".to_string())
        })?;
        let mode = if refresh_opponent_commitment {
            MaterializeMode::RefreshOpponentCommitment
        } else {
            MaterializeMode::PreserveViewerRoot
        };
        let games = self
            .space
            .materialize_indexes(game, world_indexes, seeds, mode, self.max_batch_size)
            .map_err(|error| {
                AgentError(format!("prepared possible-world materializer: {error}"))
            })?;
        Ok(games
            .into_iter()
            .map(|game| source.branch_from_game(game))
            .collect())
    }
}

impl Env {
    /// Identifies the current game for checking whether a capture is still live.
    #[cfg(feature = "python")]
    pub fn capture_generation(&self) -> u64 {
        self.capture_generation
    }

    pub fn set_profiler_enabled(&mut self, enabled: bool) {
        if self.profiler.is_enabled() != enabled {
            self.profiler = Profiler::new(enabled, 64);
        }
    }

    pub fn new(seed: u64, skip_trivial: bool, enable_profiler: bool) -> Self {
        Self {
            game: None,
            heuristics: [None, None],
            last_step_events: Vec::new(),
            decision_events: false,
            player_policies: [PlayerPolicy::Agent; 2],
            gameplay_seat: None,
            provenance: None,
            slot_replay: None,
            reset_setup: None,
            collect_statistics: false,
            retained_statistics: Vec::new(),
            drained_generation: None,
            record_terminal: false,
            capture: None,
            capture_choices: false,
            retained_exposure: Vec::new(),
            skip_trivial,
            decision_memory_enabled: false,
            decision_memory_include_own: false,
            seed,
            reset_seed: seed,
            profiler: Profiler::new(enable_profiler, 64),
            possible_world_space_constructions: AtomicU64::new(0),
            capture_generation: 0,
        }
    }

    fn construct_possible_world_space(
        &self,
        game: &Game,
        viewer: PlayerId,
    ) -> Result<PossibleWorldSpace, AgentError> {
        game.require_sampling_authority(viewer)?;
        game.require_sampleable_prompt(viewer)?;
        self.possible_world_space_constructions
            .fetch_add(1, Ordering::Relaxed);
        Ok(PossibleWorldSpace::for_viewer(game, viewer))
    }

    fn branch_from_game(&self, mut game: Game) -> Env {
        game.decision_memory = game
            .decision_memory
            .each_ref()
            .map(|log| log.fork_lineage());
        // Materialized worlds have no replay prefix. Exact forks restore theirs.
        Env {
            game: Some(game),
            heuristics: self.heuristics.clone(),
            last_step_events: self.last_step_events.clone(),
            decision_events: self.decision_events,
            player_policies: self.player_policies,
            reset_seed: self.reset_seed,
            reset_setup: self.reset_setup.clone(),
            decision_memory_enabled: self.decision_memory_enabled,
            decision_memory_include_own: self.decision_memory_include_own,
            capture_generation: GAME_GENERATION.fetch_add(1, Ordering::Relaxed),
            ..Self::new(self.seed, self.skip_trivial, false)
        }
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn from_external_position(
        decision: crate::flow::external_position::ExternalDecision,
        setup: GameSetup,
        seed: u64,
    ) -> Result<
        (
            Self,
            crate::flow::external_position::PositionPublicIds,
            crate::flow::external_position::PositionLoss,
        ),
        AgentError,
    > {
        let (game, ids, loss) = Game::from_external_position(decision, &setup, seed)?;
        let ids = ids.public_ids(&game);
        Ok((
            Self {
                game: Some(game),
                reset_setup: Some(Arc::new(setup)),
                capture_generation: GAME_GENERATION.fetch_add(1, Ordering::Relaxed),
                ..Self::new(seed, false, false)
            },
            ids,
            loss,
        ))
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn reconstruct_external_decision(
        &self,
        seed: u64,
    ) -> Result<
        (
            Self,
            crate::flow::external_position::PositionPublicIds,
            crate::flow::external_position::PositionLoss,
        ),
        AgentError,
    > {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env must be reset".into()))?;
        let setup = self
            .reset_setup
            .as_ref()
            .ok_or_else(|| AgentError("env has no deck setup".into()))?;
        let decision = crate::flow::external_position::ExternalDecision::from_game(game)?;
        Self::from_external_position(decision, setup.as_ref().clone(), seed)
    }

    pub fn possible_world_space_construction_count(&self) -> u64 {
        self.possible_world_space_constructions
            .load(Ordering::Relaxed)
    }

    pub fn reset(
        &mut self,
        player_configs: impl Into<GameSetup>,
    ) -> Result<(Observation, InfoDict), AgentError> {
        self.prepare_root(player_configs.into(), self.player_policies)?;
        self.open_game()
    }

    /// Admit the setup and retire the previous game before attempting gameplay.
    pub(super) fn prepare_root(
        &mut self,
        mut player_configs: GameSetup,
        player_policies: [PlayerPolicy; 2],
    ) -> Result<(), AgentError> {
        if player_configs.len() != 2 {
            return Err(AgentError(format!(
                "expected exactly 2 player configs, got {}",
                player_configs.len()
            )));
        }
        player_configs.decklists = player_configs.decklists.resolve(self.seed).into();
        // Game creation panics on these; reject them as errors first.
        crate::cards::deck_admission::admit_submitted(&player_configs)
            .map_err(|error| AgentError(error.to_string()))?;
        let content = default_content_pack();
        for player in player_configs.iter() {
            for name in player.deck.main.keys() {
                if content.definition_id(name).is_none() {
                    return Err(AgentError(format!("unknown card in decklist: {name}")));
                }
            }
            for (name, count) in &player.deck.sideboard {
                if *count == 0 || content.definition_id(name).is_none() {
                    return Err(AgentError(format!("invalid sideboard card: {name}")));
                }
            }
        }
        let evidence = self.current_recording()?;
        self.retained_exposure.extend(evidence.exposure);
        self.retained_statistics.extend(evidence.statistics);
        self.capture_generation = GAME_GENERATION.fetch_add(1, Ordering::Relaxed);
        self.reset_seed = self.seed;
        self.reset_setup = Some(Arc::new(player_configs));
        self.player_policies = player_policies;
        self.game = None;
        self.last_step_events.clear();
        self.forget_provenance();
        self.heuristics = [None, None];
        self.gameplay_seat = None;
        Ok(())
    }

    /// Construct the admitted game and play through to its first external choice.
    pub(super) fn open_game(&mut self) -> Result<(Observation, InfoDict), AgentError> {
        let _scope = self.profiler.track("env_reset");
        let setup = self.reset_setup.as_ref().expect("admitted reset setup");
        let mut game = Game::construct(
            setup,
            self.seed,
            self.skip_trivial,
            self.capture,
            self.collect_statistics,
        )?;
        game.decision_memory_enabled =
            self.decision_memory_enabled || self.decision_memory_include_own;
        game.decision_memory_include_own = self.decision_memory_include_own;
        game.committed_choices = self.capture_choices.then(Arc::default);
        self.provenance = Some(GameProvenance {
            setup: setup.clone(),
            skip_trivial: self.skip_trivial,
            player_policies: self.player_policies,
            decision_memory: game.decision_memory_enabled,
            decision_memory_include_own: self.decision_memory_include_own,
            actions: Arc::default(),
            interventions: Arc::default(),
        });
        let events = game.take_observation_events();
        let project = chooser_view(self.external_seat(), scalar_view);
        let observation = project(&game, &events)?;
        self.game = Some(game);
        drop(_scope);
        self.remember_step_events(events);
        let (observation, _, _, _, info) =
            self.settle_players((observation, 0.0, false, false, empty_info_dict()), project)?;
        Ok((observation, info))
    }

    /// Recording belongs to a fresh game. A restored branch has no game sinks,
    /// even when its slot will enable them again at the next reset.
    pub(crate) fn current_recording(&self) -> Result<GameRecording, AgentError> {
        let exposure = if self.capture == Some(CaptureMode::Exposure)
            && self
                .game
                .as_ref()
                .is_some_and(|game| game.card_capture.is_some())
        {
            Some(self.exposure_json()?)
        } else {
            None
        };
        let statistics = (self.drained_generation != Some(self.capture_generation))
            .then(|| self.statistics())
            .flatten();
        Ok(GameRecording {
            exposure,
            statistics,
        })
    }

    pub fn enable_decision_events(&mut self) {
        self.decision_events = true;
    }

    fn retains_step_events(&self) -> bool {
        self.decision_events || self.player_policies.iter().any(PlayerPolicy::is_heuristic)
    }

    pub(crate) fn replacement_root(&self, seed: u64, policies: [PlayerPolicy; 2]) -> Self {
        let mut next = Self::new(seed, self.skip_trivial, self.profiler.is_enabled())
            .with_player_policies(policies)
            .with_decision_memory(self.decision_memory_enabled)
            .with_decision_memory_include_own(self.decision_memory_include_own);
        next.decision_events = self.decision_events;
        next.collect_statistics = self.collect_statistics;
        next.capture = self.capture;
        next
    }

    /// Publish a prepared slot, moving undrained evidence only after admission.
    pub(crate) fn replace_slot(&mut self, mut next: Self, evidence: GameRecording) {
        next.decision_events = self.decision_events;
        next.collect_statistics = self.collect_statistics;
        next.capture = self.capture;
        next.record_terminal = self.record_terminal;
        std::mem::swap(&mut next.profiler, &mut self.profiler);
        next.retained_statistics = std::mem::take(&mut self.retained_statistics);
        next.retained_statistics.extend(evidence.statistics);
        next.retained_exposure = std::mem::take(&mut self.retained_exposure);
        next.retained_exposure.extend(evidence.exposure);
        *self = next;
    }

    pub fn enable_statistics(&mut self) -> Result<(), AgentError> {
        if self.game.is_some() {
            return Err(AgentError("statistics must be enabled before reset".into()));
        }
        self.collect_statistics = true;
        Ok(())
    }

    pub fn statistics(&self) -> Option<crate::flow::statistics::GameStatistics> {
        let game = self.game.as_ref()?;
        let stats = game.statistics.as_ref()?;
        Some(crate::flow::statistics::GameStatistics {
            seed: self.reset_seed,
            generation: self.capture_generation,
            stream: 0,
            terminal: game.is_game_over(),
            winner: game.winner_index(),
            cards: stats.rows(),
        })
    }

    pub fn take_statistics(&mut self) -> Vec<crate::flow::statistics::GameStatistics> {
        if self.is_game_over() && self.drained_generation != Some(self.capture_generation) {
            if let Some(summary) = self.statistics() {
                self.retained_statistics.push(summary);
                self.drained_generation = Some(self.capture_generation);
            }
        }
        std::mem::take(&mut self.retained_statistics)
    }

    /// Must be enabled before reset so setup facts cannot be missed.
    pub fn enable_card_capture(&mut self) -> Result<(), AgentError> {
        if self.game.is_some() {
            return Err(AgentError(
                "card capture must be enabled before reset".into(),
            ));
        }
        self.capture.get_or_insert(CaptureMode::Cards);
        Ok(())
    }

    /// Training uses the same card capture, adding consumed choices and completed frames.
    pub fn enable_exposure_capture(&mut self) -> Result<(), AgentError> {
        self.enable_card_capture()?;
        self.capture = Some(CaptureMode::Exposure);
        Ok(())
    }

    /// Capture published choices from the opening onward, including native seats.
    pub fn enable_choice_capture(&mut self) -> Result<(), AgentError> {
        if self.game.is_some() {
            return Err(AgentError(
                "choice capture must be enabled before reset".into(),
            ));
        }
        self.capture_choices = true;
        Ok(())
    }

    /// Published choices in execution order as (acting seat, action index).
    /// Each reset starts a fresh log. Forks leave the log with its source game.
    pub fn committed_choices(&self) -> Result<&[(usize, usize)], AgentError> {
        self.game
            .as_ref()
            .and_then(|game| game.committed_choices.as_ref())
            .map(|choices| choices.as_slice())
            .ok_or_else(|| AgentError("choice capture unavailable".into()))
    }

    pub fn exposure_json(&self) -> Result<String, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("capture before reset".into()))?;
        serde_json::to_string(&serde_json::json!({
            "seed": self.reset_seed,
            "terminal": game.is_game_over(),
            "trace": self.provenance,
            "cards": self.card_capture_value()?,
        }))
        .map_err(|e| AgentError(e.to_string()))
    }

    pub fn take_exposure(&mut self) -> Vec<String> {
        std::mem::take(&mut self.retained_exposure)
    }

    pub fn card_capture_json(&self) -> Result<String, AgentError> {
        serde_json::to_string(&self.card_capture_value()?).map_err(|e| AgentError(e.to_string()))
    }

    fn card_capture_value(&self) -> Result<serde_json::Value, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("capture before reset".into()))?;
        let capture = game
            .card_capture
            .as_ref()
            .ok_or_else(|| AgentError("card capture unavailable".into()))?;
        Ok(serde_json::json!({
            "capture": capture,
            "final_cards": crate::flow::card_capture::snapshots(game),
            "turn": game.state.turn.turn_number,
        }))
    }

    pub fn set_seed(&mut self, seed: u64) {
        self.seed = seed;
    }

    /// Configured seed for the next reset.
    pub fn seed(&self) -> u64 {
        self.seed
    }

    /// Seed the live game was reset with; a pending `set_seed` does not change it.
    pub(crate) fn reset_seed(&self) -> u64 {
        self.reset_seed
    }

    /// The current game's resolved disclosure; open before the first reset.
    pub fn decklists(&self) -> DecklistDisclosure {
        self.game
            .as_ref()
            .map_or_else(DecklistDisclosure::default, |game| game.state.disclosure)
    }

    pub fn mana_payment(&self) -> [ManaPayment; 2] {
        self.game
            .as_ref()
            .map_or([ManaPayment::Manual; 2], |game| game.mana_payment)
    }

    pub fn mana_floats(&self) -> [ManaFloats; 2] {
        self.game
            .as_ref()
            .map_or([ManaFloats::Off; 2], |game| game.mana_floats)
    }

    /// Setups this game was reset with; empty before the first reset.
    pub fn player_configs(&self) -> &[PlayerConfig] {
        self.reset_setup
            .as_deref()
            .map_or(&[], |s| s.players.as_slice())
    }

    /// Number of trivial decision points auto-collapsed by `skip_trivial`
    /// since the current game began. Resets to zero on `reset`.
    pub fn skip_trivial_count(&self) -> usize {
        self.game.as_ref().map_or(0, |game| {
            game.skip_trivial_count + game.skipped_priority_passes
        })
    }

    /// Training-only error context. Public scalar/API errors do not expose
    /// hidden cards. The snapshot may be partially mutated by the failed step;
    /// the reset input and successful prefix reconstruct its pre-action root.
    pub(crate) fn vector_failure_context(&self, action: i64) -> String {
        serde_json::json!({
            "schema": "managym-native-failure-v1",
            "match_state_hash_version": crate::MATCH_STATE_HASH_VERSION,
            "content_digest": default_content_pack().content_digest(),
            "seed": self.reset_seed,
            "skip_trivial": self.skip_trivial,
            "trace": self.provenance,
            "failed_action_index": action,
            "post_error_state": self.game.as_ref().map(|game| game.state.deterministic_hash_value()),
            "post_error_pending_choice": self.game.as_ref().map(|game| &game.pending_choice),
            "post_error_offers": self.game.as_ref().and_then(|game| game.action_space()),
        }).to_string()
    }

    /// Opt in to viewer-safe decision capture before constructing a game.
    pub fn with_decision_memory(mut self, enabled: bool) -> Self {
        assert!(
            self.game.is_none(),
            "decision history must be configured before reset"
        );
        self.decision_memory_enabled = enabled;
        self
    }

    pub fn with_decision_memory_include_own(mut self, enabled: bool) -> Self {
        assert!(
            self.game.is_none(),
            "decision history must be configured before reset"
        );
        self.decision_memory_include_own = enabled;
        self
    }

    /// Set chooser policies without changing game configuration or world identity.
    pub fn with_player_policies(mut self, policies: [PlayerPolicy; 2]) -> Self {
        if self.player_policies != policies && self.game.is_some() {
            self.forget_provenance();
        }
        self.player_policies = policies;
        self
    }

    #[cfg(any(feature = "python", test))]
    pub(super) fn player_policies(&self) -> [PlayerPolicy; 2] {
        self.player_policies
    }

    /// A negative action requests one built-in decision. Mixed games then settle
    /// built-ins until an external chooser or terminal; two built-ins step once.
    pub fn step(
        &mut self,
        action: i64,
    ) -> Result<(Observation, f64, bool, bool, InfoDict), AgentError> {
        self.step_projected(action, scalar_view)
    }

    #[cfg(any(test, feature = "python", feature = "benchmark"))]
    pub(super) fn step_rows(
        &mut self,
        action: i64,
    ) -> Result<Step<super::observation_rows::ProjectedRows>, AgentError> {
        self.step_projected(action, super::observation_rows::ProjectedRows::acting)
    }

    fn step_projected<T>(
        &mut self,
        action: i64,
        project: impl Fn(&Game, &[GameEvent]) -> Result<T, AgentError>,
    ) -> Result<Step<T>, AgentError> {
        self.gameplay_seat = self.current_agent_index();
        let chooser = self
            .gameplay_seat
            .ok_or_else(|| AgentError("no active chooser".into()))?;
        let external_action = action;
        let policy = self.player_policies[chooser];
        let action = if policy == PlayerPolicy::Agent {
            if action == -1 {
                return Err(AgentError(format!(
                    "external chooser (seat {chooser}) requires an action index"
                )));
            }
            action
        } else {
            if action != -1 {
                return Err(AgentError(
                    "built-in chooser requires action=None (vector: -1)".into(),
                ));
            }
            policy.select_for_step(self, chooser)?
        };
        let result = self.step_and_settle(chooser, action, project)?;
        if let Some(trace) = &mut self.provenance {
            trace.push(RecordedAction::Index(external_action));
        } else if let Some(replay) = &mut self.slot_replay {
            replay
                .local_actions
                .push(RecordedAction::Index(external_action));
        }
        Ok(result)
    }

    fn step_and_settle<T>(
        &mut self,
        chooser: usize,
        action: i64,
        project: impl Fn(&Game, &[GameEvent]) -> Result<T, AgentError>,
    ) -> Result<Step<T>, AgentError> {
        let Some(external) = self.external_seat() else {
            return self.step_once(action, project);
        };
        let project = chooser_view(Some(external), project);
        let mut result = self.step_once(action, &project)?;
        if external != chooser {
            result.1 = -result.1;
        }
        self.settle_players(result, project)
    }

    /// The agent seat of a mixed game; None when both or neither seat is external.
    fn external_seat(&self) -> Option<usize> {
        match self
            .player_policies
            .map(|policy| policy == PlayerPolicy::Agent)
        {
            [true, false] => Some(0),
            [false, true] => Some(1),
            _ => None,
        }
    }

    /// Play a mixed game's built-in decisions until its external seat chooses
    /// or the game ends, crediting each reward to the external seat.
    fn settle_players<T>(
        &mut self,
        mut result: Step<ControlFlow<T, PlayerId>>,
        project: impl Fn(&Game, &[GameEvent]) -> Result<ControlFlow<T, PlayerId>, AgentError>,
    ) -> Result<Step<T>, AgentError> {
        for _ in 0..10_000 {
            let (view, reward, terminated, truncated, info) = result;
            match view {
                ControlFlow::Break(view) => return Ok((view, reward, terminated, truncated, info)),
                ControlFlow::Continue(PlayerId(chooser)) => {
                    self.gameplay_seat = Some(chooser);
                    let action = self.player_policies[chooser].select_for_step(self, chooser)?;
                    result = self.step_once(action, &project)?;
                    result.1 = -result.1;
                }
            }
        }
        Err(AgentError(
            "exceeded 10000 built-in decisions without an external chooser".into(),
        ))
    }

    fn step_once<T>(
        &mut self,
        action: i64,
        project: impl FnOnce(&Game, &[GameEvent]) -> Result<T, AgentError>,
    ) -> Result<Step<T>, AgentError> {
        let retain_events = self.retains_step_events();
        let _scope = self.profiler.track("env_step");
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("env.step called before reset".to_string()))?;

        if game.is_game_over() {
            return Err(AgentError("env.step called after game over".to_string()));
        }

        let action_space = game
            .action_space()
            .ok_or_else(|| AgentError("no active action space".to_string()))?;
        let agent = action_space
            .player
            .ok_or_else(|| AgentError("no agent player in current action space".to_string()))?;
        self.gameplay_seat = Some(agent.0);
        let action_count = action_space.actions.len();
        let out_of_bounds = || {
            AgentError(format!(
                "Action index {action} out of bounds: {action_count}"
            ))
        };
        let action = match usize::try_from(action) {
            Ok(index) if index < action_count => index,
            _ => return Err(out_of_bounds()),
        };

        let done = game.step(action)?;
        #[cfg(test)]
        if PANIC_AFTER_GAME_STEP.replace(false) {
            panic!("injected panic after gameplay");
        }
        let mut result = finish_game_step(
            game,
            agent,
            done,
            retain_events.then_some(&mut self.last_step_events),
            project,
        )?;
        if done {
            self.add_profiler_info(&mut result.4);
        }
        Ok(result)
    }

    pub(crate) fn heuristic(&mut self, seat: usize) -> &mut Heuristic {
        self.heuristics[seat].get_or_insert_with(Default::default)
    }

    /// The current decision as `viewer` may read it. See [`DecisionView`].
    pub fn decision_view(&self, viewer: usize) -> Result<DecisionView, AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("env.decision_view called before reset".to_string()))?
            .try_decision_view(PlayerId(viewer))
    }

    /// [`Env::decision_view`]'s board and offers in the `Observation` shape the
    /// Academy projection renders: no continuation frames or history.
    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn decision_board(&self, viewer: usize) -> Result<Observation, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.decision_surface_view called before reset".into()))?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(format!(
                "player index {viewer} is out of bounds"
            )));
        }
        Observation::try_board(game, PlayerId(viewer))
    }

    /// Current chooser view preserving the last step's emitted events, matching
    /// what scalar `Env::reset` / `Env::step` returns to external callers.
    pub fn decision_observation(&self) -> Result<Observation, AgentError> {
        let chooser = self.current_agent_index().unwrap_or(0);
        if self.decision_events {
            self.observation_for_player_with_events(chooser)
        } else {
            self.observation_for_player(chooser)
        }
    }

    fn require_external_chooser(&self) -> Result<(), AgentError> {
        if self
            .current_agent_index()
            .is_some_and(|seat| self.player_policies[seat] != PlayerPolicy::Agent)
        {
            return Err(AgentError(
                "built-in chooser requires native stepping".into(),
            ));
        }
        Ok(())
    }

    /// Project the action-aligned decision surface for the current prompt.
    pub fn decision_surface(&self) -> Result<DecisionSurface, AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("env.decision_surface called before reset".to_string()))?
            .decision_surface()
            .map_err(|error| AgentError(error.to_string()))
    }

    /// Apply one prompt-bound submission against an action-aligned decision surface.
    #[cfg(feature = "python")]
    pub fn apply_offer_submission(
        &mut self,
        offers: &DecisionSurface,
        submission: &DecisionSubmission,
    ) -> Result<(Observation, f64, bool, bool, InfoDict, usize), AgentError> {
        self.require_external_chooser()?;
        let retain_events = self.retains_step_events();
        let mut result = {
            let game = self.game.as_mut().ok_or_else(|| {
                AgentError("env.apply_offer_submission called before reset".to_string())
            })?;
            let agent = current_agent(game)?;
            let done = game
                .apply_offer_submission(offers, submission)
                .map_err(|error| AgentError(error.to_string()))?;
            finish_game_step(
                game,
                agent,
                done,
                retain_events.then_some(&mut self.last_step_events),
                scalar_view,
            )?
        };
        if result.2 {
            self.add_profiler_info(&mut result.4);
        }
        self.forget_provenance();
        let (observation, reward, terminated, truncated, info) = result;
        Ok((observation, reward, terminated, truncated, info, 1))
    }

    /// Project the current shared semantic decision frame. See
    /// [`Game::semantic_decision_frame`].
    pub fn semantic_decision_frame(&self) -> Result<DecisionFrame, AgentError> {
        #[cfg(test)]
        FRAME_PROJECTIONS.set(FRAME_PROJECTIONS.get() + 1);
        self.game
            .as_ref()
            .ok_or_else(|| {
                AgentError("env.semantic_decision_frame called before reset".to_string())
            })?
            .semantic_decision_frame()
            .map_err(|error| AgentError(error.to_string()))
    }

    pub fn payment_preview(
        &self,
        viewer: usize,
        revision: u64,
        fingerprint: &str,
        action_index: usize,
    ) -> Result<crate::flow::mana::PaymentPreview, AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .payment_preview(PlayerId(viewer), revision, fingerprint, action_index)
    }

    /// Active decision for `viewer` (defaults to the current actor); see [`Game::decision`].
    pub fn decision(
        &self,
        viewer: Option<usize>,
    ) -> Result<Option<crate::flow::decision_group::ActiveDecision>, AgentError> {
        if let Some(seat) = viewer {
            if seat >= 2 {
                return Err(AgentError("viewer out of bounds".into()));
            }
        }
        Ok(self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .decision(viewer.map(PlayerId)))
    }

    /// Read-only preview of a single or grouped choice; see [`Game::preview`].
    pub fn preview(
        &self,
        at: Option<&crate::flow::decision_group::DecisionAddress>,
        choice: &crate::flow::decision_group::DecisionChoice,
    ) -> Result<crate::flow::decision_group::DecisionPreview, AgentError> {
        if let Some(address) = at {
            if address.viewer >= 2 {
                return Err(AgentError("viewer out of bounds".into()));
            }
        }
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .preview(at, choice)
    }

    /// Validate `choice` on a clone, execute all compiled sequential steps
    /// atomically, drain observation events, and settle any built-in opponent
    /// policies so mixed-policy envs match manual `Env::step` identically.
    pub fn submit(
        &mut self,
        at: Option<&crate::flow::decision_group::DecisionAddress>,
        choice: &crate::flow::decision_group::DecisionChoice,
    ) -> Result<(Observation, f64, bool, bool, InfoDict), AgentError> {
        self.require_external_chooser()?;
        let preview = self.preview(at, choice)?;
        preview.require_submittable()?;
        let project = chooser_view(self.external_seat(), scalar_view);
        let mut last_result = None;
        for step in &preview.steps {
            self.game
                .as_ref()
                .ok_or_else(|| AgentError("no active game".into()))?
                .verify_step(step)?;
            let result = self.step_once(step.action_index as i64, &project)?;
            if let Some(trace) = &mut self.provenance {
                trace.push(RecordedAction::Index(step.action_index as i64));
            }
            last_result = Some(result);
        }
        self.settle_players(last_result.expect("preview.steps is non-empty"), project)
    }

    /// Tell the current game's facts until it ends; see
    /// [`crate::flow::presentation`].
    pub fn enable_presentation(&mut self) -> Result<(), AgentError> {
        self.game
            .as_mut()
            .ok_or_else(|| AgentError("no active game".into()))?
            .enable_presentation();
        Ok(())
    }

    pub fn presentation_facts(
        &self,
        viewer: usize,
    ) -> Result<Vec<crate::flow::presentation::PresentationFact>, AgentError> {
        if viewer >= 2 {
            return Err(AgentError("viewer out of bounds".into()));
        }
        Ok(self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .presentation_facts(PlayerId(viewer)))
    }

    pub fn take_presentation_positions(&mut self) -> Result<Vec<Env>, AgentError> {
        let positions = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("no active game".into()))?
            .take_presentation_positions();
        Ok(positions
            .into_iter()
            .map(|game| self.branch_from_game(game))
            .collect())
    }

    /// Public event identities used to explain a committed transition.
    pub fn presentation_subjects(
        &self,
    ) -> Result<std::collections::BTreeMap<String, crate::experience::SubjectRef>, AgentError> {
        Ok(self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .presentation_subjects())
    }

    pub fn decision_offer_subjects(
        &self,
        viewer: usize,
    ) -> Result<Vec<Vec<crate::experience::OfferSubjectView>>, AgentError> {
        if viewer >= 2 {
            return Err(AgentError("viewer out of bounds".into()));
        }
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .try_decision_offer_subjects(PlayerId(viewer))
    }

    pub fn player_controls(&self) -> Result<Vec<crate::experience::PlayerControlView>, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.player_controls called before reset".into()))?;
        Ok(game.player_control_views())
    }

    pub fn permanent_details(
        &self,
        viewer: usize,
    ) -> Result<std::collections::BTreeMap<u32, crate::experience::PermanentDetails>, AgentError>
    {
        if viewer >= 2 {
            return Err(AgentError("viewer out of bounds".into()));
        }
        Ok(self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .permanent_details(PlayerId(viewer)))
    }

    pub fn decision_context(
        &self,
        viewer: usize,
    ) -> Result<Option<crate::experience::DecisionContextView>, AgentError> {
        if viewer >= 2 {
            return Err(AgentError("viewer out of bounds".into()));
        }
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .try_decision_context(PlayerId(viewer))
    }

    /// Identical for both viewers: only committed public turn/phase state.
    pub fn public_schedule(&self) -> Result<crate::experience::ScheduleView, AgentError> {
        Ok(self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .state
            .turn
            .public_schedule())
    }

    pub fn capture_decision(
        &self,
        viewer: usize,
        history_capacity: usize,
    ) -> Result<crate::decision_capture::DecisionCapture, AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("no active game".into()))?
            .capture_decision(PlayerId(viewer), history_capacity)
            .map_err(|error| AgentError(error.to_string()))
    }

    /// Project the composite viewer-safe semantic observation for `viewer`.
    /// See [`Game::semantic_observation`].
    pub fn semantic_observation(&self, viewer: usize) -> Result<SemanticObservation, AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("env.semantic_observation called before reset".to_string()))?
            .semantic_observation(PlayerId(viewer))
            .map_err(|error| AgentError(error.to_string()))
    }

    /// The exact semantic observation identity, without its composite envelope.
    pub fn semantic_viewer_state_hash(&self, viewer: usize) -> Result<String, AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("env.semantic_viewer_state_hash called before reset".into()))?
            .semantic_viewer_state_hash(PlayerId(viewer))
            .map_err(|error| AgentError(error.to_string()))
    }

    /// Project hidden-hand constraints without enumerating compatible hands.
    pub fn hidden_hand_constraints(
        &self,
        viewer: usize,
    ) -> Result<crate::possible_worlds::HiddenHandConstraints, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.hidden_hand_constraints called before reset".to_string())
        })?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(
                "hidden_hand_constraints: invalid viewer".to_string(),
            ));
        }
        game.require_sampling_authority(PlayerId(viewer))?;
        game.require_sampleable_prompt(PlayerId(viewer))?;
        Ok(crate::possible_worlds::HiddenHandConstraints::for_viewer(
            game,
            PlayerId(viewer),
        ))
    }

    /// Canonical viewer-relative possible-world space. Enumeration, exact
    /// physical-deal weights, ordering, and identity all remain managym-owned.
    pub fn possible_world_space(
        &self,
        viewer: usize,
    ) -> Result<PossibleWorldSpaceProjection, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.possible_world_space called before reset".to_string())
        })?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(format!(
                "possible_world_space: viewer {viewer} out of range"
            )));
        }
        Ok(self
            .construct_possible_world_space(game, PlayerId(viewer))?
            .projection())
    }

    pub fn possible_world_support(
        &self,
        viewer: usize,
        space_identity: &str,
        query: crate::possible_worlds::WorldQueryWire,
    ) -> Result<crate::possible_worlds::SupportReceiptProjection, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.possible_world_support called before reset".to_string())
        })?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(format!(
                "possible_world_support: viewer {viewer} out of range"
            )));
        }
        let space = self.construct_possible_world_space(game, PlayerId(viewer))?;
        if space.identity() != space_identity {
            return Err(AgentError(
                "possible_world_support: space identity mismatch".to_string(),
            ));
        }
        Ok(space.support_projection(query))
    }

    pub fn possible_world_condition(
        &self,
        viewer: usize,
        space_identity: &str,
        query: crate::possible_worlds::WorldQueryWire,
    ) -> Result<crate::possible_worlds::ConditioningReceiptProjection, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.possible_world_condition called before reset".to_string())
        })?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(format!(
                "possible_world_condition: viewer {viewer} out of range"
            )));
        }
        let space = self.construct_possible_world_space(game, PlayerId(viewer))?;
        if space.identity() != space_identity {
            return Err(AgentError(
                "possible_world_condition: space identity mismatch".to_string(),
            ));
        }
        space
            .condition_projection(query)
            .map_err(|error| AgentError(format!("possible_world_condition: {error:?}")))
    }

    /// The opponent deck facts currently available to this viewer.
    pub fn known_decklist(&self, viewer: usize) -> Result<KnownDecklist, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.known_decklist called before reset".into()))?;
        game.known_decklist(PlayerId(viewer))
    }

    /// Viewer-safe class requirements over hidden opponent slots beyond `known_decklist(viewer)`.
    pub fn hidden_slot_classes(&self, viewer: usize) -> Result<Vec<HiddenSlotClass>, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.hidden_slot_classes called before reset".into()))?;
        game.hidden_slot_classes(PlayerId(viewer))
    }

    /// Deal a search branch from the viewer's deck hypothesis.
    pub fn hypothesize_decklist(
        &self,
        known: &KnownDecklist,
        deck: &Deck,
        seed: u64,
    ) -> Result<Env, HypothesisError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.hypothesize_decklist called before reset".into()))?;
        let mut branch = self.branch_from_game(game.hypothesize_decklist(known, deck, seed)?);
        branch.heuristics[known.opponent.0] = None;
        branch.last_step_events.clear();
        branch.reset_setup = None;
        branch.reset_seed = seed;
        branch.seed = seed;
        Ok(branch)
    }

    #[cfg(feature = "python")]
    pub(super) fn sample_closed_deck_worlds(
        &self,
        deck: &Deck,
        hypothesis_seed: u64,
        world_seeds: &[u64],
    ) -> Option<ClosedDeckWorlds> {
        let game = self.game.as_ref()?;
        if game.is_game_over() {
            return None;
        }
        // Reading offers for search must not issue object candidate addresses
        // on the live game. Only the detached worlds need semantic frames.
        let live = game.decision_projection(game.action_space()?).ok()?;
        let viewer = usize::from(live.actor);
        let hidden = self
            .hypothesize_decklist(&self.known_decklist(viewer).ok()?, deck, hypothesis_seed)
            .ok()?;
        let frame = hidden.semantic_decision_frame().ok()?;
        if frame.actor != live.actor || frame.offers != live.offers {
            return None;
        }
        let viewer_hash = hidden.semantic_viewer_state_hash(viewer).ok()?;
        let mut worlds = Vec::with_capacity(world_seeds.len());
        for &seed in world_seeds {
            let mut world = hidden.fork().ok()?;
            world.determinize_checked(viewer, seed).ok()?;
            if world.semantic_viewer_state_hash(viewer).ok()? != viewer_hash
                || world.semantic_decision_frame().ok()?.offers != frame.offers
            {
                return None;
            }
            worlds.push(Arc::new(world.snapshot().ok()?));
        }
        Some(ClosedDeckWorlds {
            viewer,
            offer_count: frame.offers.len(),
            snapshots: worlds,
        })
    }

    /// Direct sampled-hand materialization; never enumerates possible worlds.
    pub fn materialize_sampled_hand(
        &self,
        viewer: usize,
        source_json: &str,
        hand: &std::collections::BTreeMap<String, u32>,
        seed: u64,
    ) -> Result<Env, AgentError> {
        let constraints = self.hidden_hand_constraints(viewer)?;
        let expected: serde_json::Value = serde_json::from_str(source_json)
            .map_err(|error| AgentError(format!("invalid hand constraints: {error}")))?;
        if serde_json::to_value(&constraints).map_err(|error| AgentError(error.to_string()))?
            != expected
        {
            return Err(AgentError(
                "sampled hand constraints are stale or inconsistent".to_string(),
            ));
        }
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("sampled hand before reset".to_string()))?;
        let branch = constraints
            .materialize_hand(game, hand, seed)
            .map_err(|error| AgentError(format!("sampled hand: {error}")))?;
        Ok(self.branch_from_game(branch))
    }

    /// Materialize one canonical world index into an isolated branch. The
    /// supplied identity must match the current source exactly.
    pub fn materialize_possible_world(
        &self,
        viewer: usize,
        space_identity: &str,
        world_index: usize,
        seed: u64,
        refresh_opponent_commitment: bool,
    ) -> Result<Env, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.materialize_possible_world called before reset".to_string())
        })?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(format!(
                "materialize_possible_world: viewer {viewer} out of range"
            )));
        }
        let space = self.construct_possible_world_space(game, PlayerId(viewer))?;
        if space.identity() != space_identity {
            return Err(AgentError(
                "materialize_possible_world: space identity mismatch".to_string(),
            ));
        }
        let mode = if refresh_opponent_commitment {
            MaterializeMode::RefreshOpponentCommitment
        } else {
            MaterializeMode::PreserveViewerRoot
        };
        let branch_game = space
            .materialize_index(game, world_index, seed, mode)
            .map_err(|error| AgentError(format!("materialize_possible_world: {error}")))?;
        Ok(self.branch_from_game(branch_game))
    }

    /// Enumerate and bind one canonical space to this live source. Later batch
    /// calls validate the same root and index the retained rows directly.
    pub fn prepare_possible_world_materializer(
        &self,
        viewer: usize,
        expected_space_identity: &str,
        max_batch_size: usize,
    ) -> Result<PreparedPossibleWorldMaterializer, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("prepare_possible_world_materializer called before reset".to_string())
        })?;
        if viewer >= game.state.players.len() {
            return Err(AgentError(format!(
                "prepare_possible_world_materializer: viewer {viewer} out of range"
            )));
        }
        if expected_space_identity.is_empty() {
            return Err(AgentError(
                "prepare_possible_world_materializer: expected identity must not be empty"
                    .to_string(),
            ));
        }
        if max_batch_size == 0 {
            return Err(AgentError(
                "prepare_possible_world_materializer: max batch size must be positive".to_string(),
            ));
        }
        let before = self.possible_world_space_construction_count();
        let space = self.construct_possible_world_space(game, PlayerId(viewer))?;
        let space_identity = space.identity();
        if space_identity != expected_space_identity {
            return Err(AgentError(
                "prepare_possible_world_materializer: space identity mismatch".to_string(),
            ));
        }
        let construction_count = self.possible_world_space_construction_count() - before;
        debug_assert_eq!(construction_count, 1);
        Ok(PreparedPossibleWorldMaterializer {
            space,
            expected_space_identity: expected_space_identity.to_string(),
            space_identity,
            max_batch_size,
            construction_count,
        })
    }

    /// Validate and apply one revision-bound semantic Command atomically,
    /// returning the fail-closed receipt and next observation. See
    /// [`Game::execute_semantic_command`].
    pub fn execute_semantic_command(
        &mut self,
        command: &SemanticCommand,
    ) -> Result<SemanticTransition, AgentError> {
        let (transition, events) = self.commit_command(command)?;
        self.remember_step_events(events);
        Ok(transition)
    }

    fn commit_command(
        &mut self,
        command: &SemanticCommand,
    ) -> Result<(SemanticTransition, Vec<GameEvent>), AgentError> {
        self.require_external_chooser()?;
        let result = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("env.execute_semantic_command called before reset".into()))?
            .execute_semantic_command_with_events(command)
            .map_err(|error| AgentError(error.to_string()))?;
        if let Some(trace) = &mut self.provenance {
            trace.push(RecordedAction::Command(
                serde_json::to_string(command).expect("Command serializes"),
            ));
        }
        Ok(result)
    }

    fn remember_step_events(&mut self, events: Vec<GameEvent>) {
        if self.retains_step_events() {
            self.last_step_events = events;
        }
    }

    pub fn step_semantic_command(
        &mut self,
        command: &SemanticCommand,
    ) -> Result<(SemanticTransition, Observation, f64, bool, bool, InfoDict), AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.step_semantic_command called before reset".into()))?;
        let actor = current_agent(game)?;
        let (transition, events) = self.commit_command(command)?;
        let game = self.game.as_ref().expect("committed game");
        let observation = Observation::try_new(game, &events)?;
        let done = observation.game_over;
        let (reward, info) = game_step_outcome(game, actor, done);
        self.remember_step_events(events);
        Ok((transition, observation, reward, done, false, info))
    }

    /// Whether the current game captures decision memory, even if its logs are empty.
    pub fn decision_memory_enabled(&self) -> Result<bool, AgentError> {
        self.game
            .as_ref()
            .map(|game| game.decision_memory_enabled)
            .ok_or_else(|| AgentError("env.decision_memory_enabled called before reset".into()))
    }

    /// Whether decision memory includes the viewing player's own choices.
    pub fn decision_memory_include_own(&self) -> Result<bool, AgentError> {
        self.game
            .as_ref()
            .map(|game| game.decision_memory_include_own)
            .ok_or_else(|| AgentError("env.decision_memory_include_own called before reset".into()))
    }

    /// Transport-only counts for both viewer logs. Pair with capture_generation;
    /// neither seeds nor policy observations authorize append-only reuse.
    pub fn decision_memory_cursors(&self) -> Result<[[u64; 5]; 2], AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.decision_memory_cursors called before reset".into()))?;
        Ok(std::array::from_fn(|viewer| {
            let log = &game.decision_memory[viewer];
            [
                log.len() as u64,
                log.detail_count() as u64,
                log.reference_count() as u64,
                log.member_count() as u64,
                log.tail_version(),
            ]
        }))
    }

    pub fn decision_memory_counts(&self) -> Result<[[usize; 4]; 2], AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.decision_memory_counts called before reset".into()))?;
        Ok(std::array::from_fn(|viewer| {
            let log = &game.decision_memory[viewer];
            [
                log.len(),
                log.detail_count(),
                log.reference_count(),
                log.member_count(),
            ]
        }))
    }

    pub fn semantic_event_cursor(&self) -> Result<u64, AgentError> {
        self.game
            .as_ref()
            .map(Game::semantic_event_cursor)
            .ok_or_else(|| AgentError("env.semantic_event_cursor called before reset".to_string()))
    }

    /// Stable-key digest of the match state, referenced definitions, and legal choices.
    ///
    /// The structured ABI can commit one logical choice where the legacy ABI
    /// publishes several intermediate prompts. Those paths intentionally have
    /// different decision epochs even when they reach the same rules state,
    /// legal action, and pending choice. Exact search-fork admission uses
    /// `search_state::snapshot`, which includes that authority epoch.
    pub fn state_digest(&self) -> Result<String, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.state_digest called before reset".to_string()))?;
        Ok(game.state_digest_over(default_content_pack()))
    }

    pub fn info(&self) -> InfoDict {
        let _scope = self.profiler.track("env_info");
        let mut info = empty_info_dict();
        self.add_profiler_info(&mut info);

        info
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn scene(
        &self,
        limit: usize,
        card_frames: bool,
    ) -> Result<crate::Scene, crate::SceneReadError> {
        let game = self.game.as_ref().ok_or_else(|| {
            crate::scene::SceneReadError::projection("Scene requires an active game")
        })?;
        crate::scene::project_with_offer_limit(game, limit, card_frames)?.admit()
    }

    /// Manifest of the catalog this match runs on.
    pub fn content_pack_manifest(&self) -> Result<ContentPackManifest, AgentError> {
        self.game.as_ref().ok_or_else(|| {
            AgentError("env.content_pack_manifest called before reset".to_string())
        })?;
        Ok(default_content_pack().manifest())
    }

    pub fn export_profile_baseline(&self) -> String {
        if self.profiler.is_enabled() {
            self.profiler.export_baseline()
        } else {
            String::new()
        }
    }

    pub fn compare_profile(&self, baseline: &str) -> String {
        if self.profiler.is_enabled() {
            self.profiler.compare_to_baseline(baseline)
        } else {
            "Profiler not enabled".to_string()
        }
    }

    /// Independent copy of this env's game for search rollouts.
    ///
    /// Profiling is disabled on the fork; stepping the
    /// fork never mutates the original.
    pub fn fork(&self) -> Result<Env, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.fork called before reset".to_string()))?;
        let mut branch = self.branch_from_game(game.clone());
        branch.provenance = self.provenance.clone();
        if game.decision_memory_enabled {
            branch.apply_intervention(Intervention::SetDecisionMemory { enabled: false })?;
        }
        Ok(branch)
    }

    /// Production search fork: an exact full clone of the match.
    pub fn selected_fork(&self) -> Result<Env, AgentError> {
        self.fork()
    }

    pub fn selected_determinize(
        &mut self,
        perspective: usize,
        seed: u64,
    ) -> Result<(), AgentError> {
        self.determinize(perspective, seed)
    }

    pub fn selected_reseed_rollout(&mut self, seed: u64) -> Result<(), AgentError> {
        self.apply_intervention(Intervention::Reseed { seed })
    }

    /// Apply one counterfactual batch and observe the refreshed decision as its chooser.
    pub fn edit_game_state(
        &mut self,
        edits: impl Into<Arc<[GameStateEdit]>>,
    ) -> Result<Observation, AgentError> {
        self.apply_intervention(Intervention::GameStateEdits {
            edits: edits.into(),
        })?;
        let game = self.game.as_ref().expect("edited live game");
        Observation::try_for_player(game, game.agent_player())
    }

    pub fn restore_frame_candidates(
        &self,
        take: impl FnOnce(&str) -> Result<bool, AgentError>,
    ) -> Result<(), AgentError> {
        self.game
            .as_ref()
            .ok_or_else(|| AgentError("cannot restore frame candidates before reset".into()))?
            .restore_frame_candidates(take)
    }

    /// Replay the operation payload of a retained boundary intervention.
    #[cfg(feature = "python")]
    pub fn apply_intervention_json(&mut self, raw: &str) -> Result<(), AgentError> {
        let op = serde_json::from_str(raw)
            .map_err(|e| AgentError(format!("invalid snapshot intervention: {e}")))?;
        self.apply_intervention(op)
    }

    fn apply_intervention(&mut self, op: Intervention) -> Result<(), AgentError> {
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("intervention before reset".into()))?;
        match op {
            Intervention::Reseed { seed } => game.reseed(seed),
            Intervention::ShuffleLibraries { seed } => game.shuffle_unseen_libraries(seed),
            Intervention::Determinize { viewer, seed } => {
                return self.determinize(viewer, seed);
            }
            Intervention::SetDecisionMemory { enabled } => {
                game.decision_memory_enabled = enabled;
                self.decision_memory_enabled = enabled;
            }
            Intervention::ForceAction { action } => {
                let chooser = self
                    .current_agent_index()
                    .ok_or_else(|| AgentError("no active chooser".into()))?;
                if self.player_policies[chooser] == PlayerPolicy::Agent {
                    return Err(AgentError(
                        "force_action requires a built-in chooser".into(),
                    ));
                }
                self.step_and_settle(chooser, action as i64, scalar_view)?;
            }
            Intervention::GameStateEdits { ref edits } => {
                game.edit_game_state(edits)?;
                if edits.is_empty() {
                    return Ok(());
                }
                self.last_step_events.clear();
            }
        }
        self.record_intervention(op);
        Ok(())
    }

    fn record_intervention(&mut self, op: Intervention) {
        if let Some(trace) = &mut self.provenance {
            trace.record_intervention(op);
        }
    }

    /// Recompute pre-Command identity from the current authority, without views.
    #[cfg(feature = "python")]
    pub fn selected_identity(&self) -> Result<SearchStateIdentity, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.selected_identity called before reset".to_string()))?;
        Ok(identity(game))
    }

    pub fn selected_witness(&self) -> Result<SearchStateWitness, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.selected_witness called before reset".to_string()))?;
        try_witness(game)
    }

    /// Complete native support, independent of any policy tensor cutoff.
    pub fn current_action_summary(&self) -> (usize, String) {
        self.game
            .as_ref()
            .and_then(|game| game.action_space())
            .map_or((0, "None".into()), |space| {
                (space.actions.len(), format!("{:?}", space.kind))
            })
    }

    pub fn selected_revision(&self) -> Result<u64, AgentError> {
        self.game
            .as_ref()
            .map(|game| game.decision_epoch)
            .ok_or_else(|| AgentError("env.selected_revision called before reset".to_string()))
    }

    /// Detached authoritative hand contents for a native seat at this read.
    /// Hidden information, separate from observations, captures and policy inputs.
    pub fn hand_snapshot(&self, player: usize) -> Result<HandSnapshot, AgentError> {
        let cards = self.hand_counts(player)?;
        Ok(HandSnapshot {
            player,
            game_id: self.capture_generation,
            seed: self.reset_seed,
            revision: self.selected_revision()?,
            cards,
        })
    }

    /// Privileged read of the native seat's complete hand zone,
    /// without constructing a viewer observation or applying disclosure rules.
    fn hand_counts(&self, player: usize) -> Result<BTreeMap<String, usize>, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env must be reset before reading hand snapshots".into()))?;
        if player >= game.state.players.len() {
            return Err(AgentError("hand snapshot player must be 0 or 1".into()));
        }
        let mut counts = BTreeMap::new();
        for object in game
            .state
            .zones
            .zone_objects(ZoneType::Hand, PlayerId(player))
            .iter()
        {
            *counts.entry(game.state[*object].name.clone()).or_insert(0) += 1;
        }
        Ok(counts)
    }

    #[cfg(test)]
    pub(super) fn scenario_control_player(&mut self, player: usize, controller: usize) {
        use crate::{flow::turn::PlayerControl, state::ability::PlayerControlDuration};

        let game = self.fixture_game_mut();
        game.state.turn.player_controls.push(PlayerControl {
            player: PlayerId(player),
            controller: PlayerId(controller),
            duration: PlayerControlDuration::NextTurn,
            active: true,
        });
        game.scenario_refresh_priority().unwrap();
    }

    /// Kind of the current action space, if any.
    pub fn action_space_kind(&self) -> Option<crate::agent::action::ActionSpaceKind> {
        self.game
            .as_ref()
            .and_then(|game| game.action_space())
            .map(|space| space.kind)
    }

    /// Number of legal actions in the current action space.
    pub fn action_count(&self) -> Result<usize, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.action_count called before reset".to_string()))?;
        let action_space = game
            .action_space()
            .ok_or_else(|| AgentError("no active action space".to_string()))?;
        Ok(action_space.actions.len())
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn acting_player_clocks(&self) -> Option<[i64; 3]> {
        let turn = &self.game.as_ref()?.state.turn;
        let seat = self.current_agent_index()?;
        Some([
            i64::from(turn.own_turn_round(seat)),
            i64::from(turn.phase_segments_completed[seat]),
            i64::from(turn.turn_number),
        ])
    }

    /// Player index holding the current decision, if any.
    pub fn current_agent_index(&self) -> Option<usize> {
        self.game
            .as_ref()
            .and_then(|game| game.action_space())
            .and_then(|space| space.player)
            .map(|player| player.0)
    }

    /// Project the current state for one fixed player without following the
    /// acting seat. Study branches use this after a counterfactual command so
    /// an opponent decision cannot turn into an opponent-private observation.
    pub fn observation_for_player(&self, player_index: usize) -> Result<Observation, AgentError> {
        self.project_player_observation(player_index, &[])
    }

    #[cfg(any(feature = "python", feature = "benchmark"))]
    pub fn append_observation_for_player(
        &self,
        player: usize,
        rows: &mut super::observation_rows::PackedRows,
        config: &super::observation_encoder::ObservationEncoderConfig,
    ) -> Result<(), super::vector_env::ObservationWriteError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.observation_for_player called before reset".to_string())
        })?;
        rows.append_game(game, PlayerId(player), config)
    }

    /// Fixed-player policy view of the most recent live transition.
    #[doc(hidden)]
    pub fn observation_for_player_with_events(
        &self,
        player_index: usize,
    ) -> Result<Observation, AgentError> {
        self.project_player_observation(player_index, &self.last_step_events)
    }

    fn project_player_observation(
        &self,
        player_index: usize,
        events: &[GameEvent],
    ) -> Result<Observation, AgentError> {
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.observation_for_player called before reset".to_string())
        })?;
        if player_index >= game.state.players.len() {
            return Err(AgentError(format!(
                "player index {player_index} is out of bounds"
            )));
        }
        Observation::try_for_player_with_events(game, PlayerId(player_index), events)
    }

    pub fn is_game_over(&self) -> bool {
        self.game.as_ref().is_some_and(|game| game.is_game_over())
    }

    pub fn winner_index(&self) -> Option<usize> {
        self.game.as_ref().and_then(|game| game.winner_index())
    }

    /// Start collecting public facts on the current game.
    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn enable_public_facts(&mut self) -> Result<(), AgentError> {
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("env must be reset".into()))?;
        game.enable_public_facts();
        Ok(())
    }

    /// Project a fact suffix and the current public board for a fixed seat.
    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn public_groups(
        &self,
        since: u32,
        viewer: usize,
        limits: ObservationLimits,
    ) -> Result<PublicGroupSlice, PublicGroupError> {
        self.game
            .as_ref()
            .ok_or(PublicGroupError::EnvNotReset)?
            .public_groups(since, PlayerId(viewer), limits)
    }

    // ------------------------------------------------------------------
    // Scenario / state-injection surface (flow/scenario.rs).
    //
    // FOR TEST AND MEASUREMENT HARNESSES ONLY: bypasses the rules engine.
    // Typical use: reset, inject at the first priority decision, then call
    // scenario_refresh to recompute the action space and observation. The
    // naming fixture requires and republishes an existing naming decision.
    // ------------------------------------------------------------------

    fn scenario_game_mut(&mut self, method: &str) -> Result<&mut Game, AgentError> {
        if self.game.as_ref().is_some_and(|game| game.is_game_over()) {
            return Err(AgentError(format!("env.{method} called after game over")));
        }
        self.forget_provenance();
        self.game
            .as_mut()
            .ok_or_else(|| AgentError(format!("env.{method} called before reset")))
    }

    /// Constructed-position access for native measurement and card tests,
    /// absent from Python/wheels. The caller must refresh priority after
    /// changing its constructed board.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn fixture_game_mut(&mut self) -> &mut Game {
        self.scenario_game_mut("fixture_game_mut").unwrap()
    }

    fn scenario_player(player: usize) -> Result<PlayerId, AgentError> {
        if player > 1 {
            return Err(AgentError(format!(
                "scenario: player {player} out of range"
            )));
        }
        Ok(PlayerId(player))
    }

    pub fn scenario_naming_vocabulary(&mut self) -> Result<Arc<NameVocabulary>, AgentError> {
        self.scenario_game_mut("scenario_naming_vocabulary")?
            .scenario_naming_vocabulary()
    }

    pub fn scenario_set_life(&mut self, player: usize, life: i32) -> Result<(), AgentError> {
        let player = Self::scenario_player(player)?;
        self.scenario_game_mut("scenario_set_life")?
            .scenario_set_life(player, life);
        Ok(())
    }

    pub fn scenario_clear_hand(&mut self, player: usize) -> Result<(), AgentError> {
        let player = Self::scenario_player(player)?;
        self.scenario_game_mut("scenario_clear_hand")?
            .scenario_clear_hand(player);
        Ok(())
    }

    pub fn scenario_force_card_in_hand(
        &mut self,
        player: usize,
        name: &str,
    ) -> Result<(), AgentError> {
        let player = Self::scenario_player(player)?;
        self.scenario_game_mut("scenario_force_card_in_hand")?
            .scenario_force_card_in_hand(player, name)
    }

    pub fn scenario_force_battlefield(
        &mut self,
        player: usize,
        name: &str,
        ready: bool,
    ) -> Result<usize, AgentError> {
        let player = Self::scenario_player(player)?;
        self.scenario_game_mut("scenario_force_battlefield")?
            .scenario_force_battlefield(player, name, ready)
            .map(|permanent| permanent.0)
    }

    /// Recompute the current priority action space after injections and
    /// return a fresh observation of the repaired state.
    pub fn scenario_refresh(&mut self) -> Result<Observation, AgentError> {
        self.last_step_events.clear();
        let game = self.scenario_game_mut("scenario_refresh")?;
        game.scenario_refresh_priority()?;
        // A constructed position tells nothing: it starts with no events.
        game.take_presentation_positions();
        Observation::try_new(game, &[])
    }

    /// Resample hidden information from `perspective`'s point of view.
    /// See [`Game::determinize`].
    pub fn determinize(&mut self, perspective: usize, seed: u64) -> Result<(), AgentError> {
        self.determinize_checked(perspective, seed)
            .map_err(AgentError::from)
    }

    pub fn determinize_checked(
        &mut self,
        perspective: usize,
        seed: u64,
    ) -> Result<(), DeterminizeError> {
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("intervention before reset".into()))?;
        game.determinize_checked(PlayerId(perspective), seed)?;
        self.record_intervention(Intervention::Determinize {
            viewer: perspective,
            seed,
        });
        Ok(())
    }

    /// Reseed the game RNG and play both sides uniformly-random-legal to
    /// terminal. Returns the winner index, or None on draw / step cap.
    pub fn random_playout(
        &mut self,
        seed: u64,
        max_steps: usize,
    ) -> Result<Option<usize>, AgentError> {
        self.forget_provenance();
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("env.random_playout called before reset".to_string()))?;
        self.last_step_events.clear();
        game.reseed(seed);
        game.random_playout(max_steps, None)
    }

    /// Flat determinized Monte Carlo evaluation of the current action space.
    ///
    /// For each of `worlds` determinizations (sampled from the perspective of
    /// the player holding the decision), every legal action is applied to a
    /// clone of the world and scored by `rollouts` uniformly-random playouts
    /// (win 1.0 / loss 0.0 / draw-or-cap 0.5). Worlds are shared across
    /// actions (common random numbers) to reduce comparison variance.
    pub fn flat_mc_scores(
        &self,
        worlds: usize,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> Result<FlatMcResult, AgentError> {
        self.flat_mc_scores_checked(worlds, rollouts, seed, max_steps)
            .map_err(AgentError::from)
    }

    pub fn flat_mc_scores_checked(
        &self,
        worlds: usize,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> Result<FlatMcResult, DeterminizeError> {
        self.flat_mc_scores_prepared(
            worlds,
            rollouts,
            max_steps,
            false,
            |game, hero, world_index| {
                let world_seed = mix_seed(seed, world_index as u64);
                let mut world = game.fork_unobserved();
                world.determinize_checked(hero, world_seed)?;
                Ok((std::borrow::Cow::Owned(world), world_seed))
            },
        )
    }

    /// Score the current world without resampling any hidden cards.
    pub fn flat_mc_scores_fixed_world(
        &self,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> Result<FlatMcResult, AgentError> {
        self.flat_mc_scores_prepared(1, rollouts, max_steps, false, |game, _, _| {
            Ok((std::borrow::Cow::Borrowed(game), seed))
        })
        .map_err(AgentError::from)
    }

    /// Flat MC over canonical possible-world indexes sampled by manabot.
    /// Hand rows and installation remain private to managym.
    pub fn flat_mc_scores_for_worlds(
        &self,
        viewer: usize,
        space_identity: &str,
        world_indexes: &[usize],
        world_seeds: &[u64],
        rollouts: usize,
        max_steps: usize,
    ) -> Result<FlatMcResult, AgentError> {
        if world_indexes.is_empty() {
            return Err(AgentError(
                "flat_mc_scores_for_worlds requires at least one world".to_string(),
            ));
        }
        if world_indexes.len() != world_seeds.len() {
            return Err(AgentError(format!(
                "flat_mc_scores_for_worlds received {} worlds and {} seeds",
                world_indexes.len(),
                world_seeds.len()
            )));
        }
        let game = self.game.as_ref().ok_or_else(|| {
            AgentError("env.flat_mc_scores_for_worlds called before reset".to_string())
        })?;
        let actor = current_agent(game)?;
        if actor.0 != viewer {
            return Err(AgentError(format!(
                "flat_mc_scores_for_worlds viewer {viewer} is not acting player {}",
                actor.0
            )));
        }
        game.require_sampling_authority(actor)?;
        game.require_sampleable_prompt(actor)?;
        let space = PossibleWorldSpace::for_viewer(game, actor);
        if space.identity() != space_identity {
            return Err(AgentError(
                "flat_mc_scores_for_worlds: space identity mismatch".to_string(),
            ));
        }
        self.flat_mc_scores_prepared(
            world_indexes.len(),
            rollouts,
            max_steps,
            true,
            |source, _hero, sample_index| {
                let world_seed = world_seeds[sample_index];
                let world = space
                    .materialize_index(
                        source,
                        world_indexes[sample_index],
                        world_seed,
                        MaterializeMode::PreserveViewerRoot,
                    )
                    .map_err(|error| AgentError(format!("flat_mc_scores_for_worlds: {error}")))?;
                Ok((std::borrow::Cow::Owned(world), world_seed))
            },
        )
        .map_err(AgentError::from)
    }

    fn flat_mc_scores_prepared<F>(
        &self,
        worlds: usize,
        rollouts: usize,
        max_steps: usize,
        share_rollout_streams: bool,
        mut prepare: F,
    ) -> Result<FlatMcResult, DeterminizeError>
    where
        F: FnMut(
            &Game,
            PlayerId,
            usize,
        ) -> Result<(std::borrow::Cow<'_, Game>, u64), DeterminizeError>,
    {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.flat_mc_scores called before reset".to_string()))?;
        if game.is_game_over() {
            return Err(AgentError("env.flat_mc_scores called after game over".to_string()).into());
        }
        let action_space = game
            .action_space()
            .ok_or_else(|| AgentError("no active action space".to_string()))?;
        let hero = action_space
            .player
            .ok_or_else(|| AgentError("no agent player in current action space".to_string()))?;
        game.require_sampling_authority(hero)?;
        let num_actions = action_space.actions.len();
        if num_actions == 0 {
            return Err(AgentError("no valid actions available".to_string()).into());
        }

        let mut totals = vec![0.0f64; num_actions];
        let mut simulations = 0u64;
        let mut cap_hits = 0u64;

        for world_index in 0..worlds {
            let (world, world_seed) = prepare(game, hero, world_index)?;
            for (action, total) in totals.iter_mut().enumerate() {
                for rollout in 0..rollouts {
                    let stream = if share_rollout_streams {
                        rollout + 1
                    } else {
                        action * rollouts + rollout + 1
                    };
                    let (outcome, hit_cap) = world.action_playout(
                        action,
                        mix_seed(world_seed, stream as u64),
                        max_steps,
                    )?;
                    cap_hits += u64::from(hit_cap);
                    simulations += 1;
                    *total += match outcome {
                        Some(winner) if winner == hero.0 => 1.0,
                        Some(_) => 0.0,
                        None => 0.5,
                    };
                }
            }
        }

        let denominator = (worlds * rollouts).max(1) as f64;
        Ok(FlatMcResult {
            scores: totals.into_iter().map(|t| t / denominator).collect(),
            simulations,
            cap_hits,
        })
    }

    /// Build a batched rollout pool from the current decision point.
    /// See [`crate::agent::rollout_pool::RolloutPool`].
    pub fn rollout_pool(
        &self,
        worlds: usize,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> Result<crate::agent::rollout_pool::RolloutPool, AgentError> {
        self.rollout_pool_checked(worlds, rollouts, seed, max_steps)
            .map_err(AgentError::from)
    }

    pub fn rollout_pool_checked(
        &self,
        worlds: usize,
        rollouts: usize,
        seed: u64,
        max_steps: usize,
    ) -> Result<crate::agent::rollout_pool::RolloutPool, DeterminizeError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("env.rollout_pool called before reset".to_string()))?;
        crate::agent::rollout_pool::RolloutPool::from_game_checked(
            game, worlds, rollouts, seed, max_steps,
        )
    }

    pub fn random_action_index(&mut self) -> Result<usize, AgentError> {
        let action = self.sample_action_index()?;
        self.forget_provenance();
        Ok(action)
    }

    pub(super) fn forget_provenance(&mut self) {
        self.provenance = None;
        self.slot_replay = None;
    }

    pub(super) fn sample_action_index(&mut self) -> Result<usize, AgentError> {
        let game = self
            .game
            .as_mut()
            .ok_or_else(|| AgentError("env.random_action_index called before reset".to_string()))?;
        let action_space = game
            .action_space()
            .ok_or_else(|| AgentError("no active action space".to_string()))?;
        let count = action_space.actions.len();
        if count == 0 {
            return Err(AgentError("no valid actions available".to_string()));
        }
        Ok(game.state.rng_mut().gen_range(0..count))
    }

    fn add_profiler_info(&self, info: &mut InfoDict) {
        let mut out = empty_info_dict();
        if self.profiler.is_enabled() {
            for (name, stats) in self.profiler.get_stats() {
                let mut scoped = empty_info_dict();
                insert_info(
                    &mut scoped,
                    "total_time",
                    InfoValue::Float(stats.total_time),
                );
                insert_info(&mut scoped, "count", InfoValue::Int(stats.count as i64));
                insert_info(&mut out, name, InfoValue::Map(scoped));
            }
        }
        insert_info(info, "profiler", InfoValue::Map(out));
    }
}

#[cfg(test)]
#[test]
fn choice_capture_tracks_live_commitments_and_resets() {
    let setup = || {
        ["a", "b"]
            .map(|name| {
                PlayerConfig::new(
                    name,
                    BTreeMap::from([("Mountain".into(), 8), ("Gray Ogre".into(), 4)]),
                )
            })
            .to_vec()
    };
    let mut env =
        Env::new(7, true, false).with_player_policies([PlayerPolicy::Random, PlayerPolicy::Agent]);
    env.enable_choice_capture().unwrap();
    env.reset(setup()).unwrap();
    let opening = env.committed_choices().unwrap().to_vec();
    assert!(!opening.is_empty());
    assert!(opening.iter().all(|&(seat, _)| seat == 0));
    assert_eq!(env.current_agent_index(), Some(1));
    assert!(env.enable_choice_capture().is_err());
    assert!(env.step(i64::MAX).is_err());
    assert_eq!(env.committed_choices().unwrap(), opening);

    let frame = env.semantic_decision_frame().unwrap();
    let command = SemanticCommand {
        command_id: "choice-capture".into(),
        expected_revision: frame.revision,
        offer_id: frame.offers[0].id.0,
        object_preconditions: vec![],
    };
    env.execute_semantic_command(&command).unwrap();
    let mut expected = opening.clone();
    expected.push((1, 0));
    assert_eq!(env.committed_choices().unwrap(), expected);
    assert!(env.execute_semantic_command(&command).is_err());
    assert_eq!(env.committed_choices().unwrap(), expected);
    assert!(env.fork().unwrap().committed_choices().is_err());
    assert!(env
        .snapshot()
        .unwrap()
        .restore(RestoreOptions::default())
        .unwrap()
        .committed_choices()
        .is_err());

    env.reset(setup()).unwrap();
    assert_eq!(env.committed_choices().unwrap(), opening);
}

#[cfg(test)]
mod terminal_tests {
    use super::*;

    #[test]
    fn instructed_outcomes_pay_both_seats() {
        let root =
            crate::match_fixtures::build_fixture("interactive-midgame-48-opening-v1").unwrap();
        for winner in [0, 1] {
            for explicit_win in [false, true] {
                let mut game = root.clone();
                let loser = 1 - winner;
                if explicit_win {
                    game.win_game(PlayerId(winner));
                } else {
                    game.lose_game(PlayerId(loser));
                }
                for seat in 0..2 {
                    let done = game.is_game_over();
                    let (_, reward, done, _, info) =
                        finish_game_step(&mut game, PlayerId(seat), done, None, scalar_view)
                            .unwrap();
                    assert!(done);
                    assert_eq!(reward, if seat == winner { 1.0 } else { -1.0 });
                    assert_eq!(info["winner_index"], InfoValue::Int(winner as i64));
                    if !explicit_win {
                        assert_eq!(
                            info[&format!("p{loser}_loss_reason")],
                            InfoValue::String("instructed_loss".into())
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn terminal_rewards_and_reasons_read_the_committed_batch() {
        let root =
            crate::match_fixtures::build_fixture("interactive-midgame-48-opening-v1").unwrap();
        for simultaneous in [false, true] {
            let mut game = root.clone();
            game.state.players[1]
                .counters
                .change(crate::state::permanent::CounterKind::Poison, 10);
            if simultaneous {
                game.state.players[0].life = 0;
                game.state.players[0].drew_when_empty = true;
            }
            let mut fork = game.clone();
            for position in [&mut game, &mut fork] {
                position.perform_state_based_actions();
                for seat in 0..2 {
                    let (_, reward, done, _, info) = finish_game_step(
                        position,
                        PlayerId(seat),
                        position.is_game_over(),
                        None,
                        scalar_view,
                    )
                    .unwrap();
                    assert!(done);
                    assert_eq!(
                        reward,
                        if simultaneous {
                            0.0
                        } else if seat == 0 {
                            1.0
                        } else {
                            -1.0
                        }
                    );
                    assert_eq!(info["p1_loss_reason"], InfoValue::String("poison".into()));
                    if simultaneous {
                        let causes = position.state.loss(0).unwrap();
                        assert!(causes.life_total && causes.deck_empty);
                        assert_eq!(
                            info["p0_loss_reason"],
                            InfoValue::String("deck_empty".into())
                        );
                    }
                }
            }
            assert_eq!(
                game.state.deterministic_hash(),
                fork.state.deterministic_hash()
            );
        }
    }
}

#[cfg(test)]
mod hand_snapshot_tests {
    use std::collections::{BTreeMap, BTreeSet};

    use super::Env;
    use crate::state::player::PlayerConfig;

    fn configs() -> Vec<PlayerConfig> {
        ["hero", "villain"]
            .into_iter()
            .map(|name| {
                PlayerConfig::new(
                    name,
                    BTreeMap::from([("Mountain".into(), 8), ("Gray Ogre".into(), 4)]),
                )
            })
            .collect()
    }

    #[test]
    fn hand_snapshot_retains_live_seed_until_successful_reset() {
        let mut env = Env::new(42, true, false);
        env.reset(configs()).unwrap();
        let original = env.hand_snapshot(1).unwrap();
        let witness = env.selected_witness().unwrap();
        env.set_seed(99);
        assert_eq!(env.hand_snapshot(1).unwrap(), original);
        assert_eq!(env.selected_witness().unwrap(), witness);
        let mut invalid = configs();
        invalid[0] = PlayerConfig::new("invalid", BTreeMap::from([("Not a card".into(), 8)]))
            .submit_to_world();
        assert!(env.reset(invalid).is_err());
        assert_eq!(env.hand_snapshot(1).unwrap(), original);

        env.reset(configs()).unwrap();
        let reset = env.hand_snapshot(1).unwrap();
        assert_eq!(reset.seed, 99);
        assert_ne!(reset.game_id, original.game_id);
        let mut reference = Env::new(99, true, false);
        reference.reset(configs()).unwrap();
        assert_eq!(reset.cards, reference.hand_snapshot(1).unwrap().cards);
        assert_eq!(
            env.selected_witness().unwrap(),
            reference.selected_witness().unwrap()
        );
    }

    #[test]
    fn hand_snapshot_forks_have_distinct_lifetimes_without_changing_replay_state() {
        let mut env = Env::new(42, true, false);
        env.reset(configs()).unwrap();
        let original = env.hand_snapshot(1).unwrap();
        let witness = env.selected_witness().unwrap();
        env.set_seed(99);
        let mut ids = BTreeSet::from([original.game_id]);
        for mut branch in [
            env.fork().unwrap(),
            env.fork().unwrap(),
            env.selected_fork().unwrap(),
            env.selected_fork().unwrap(),
        ] {
            let snapshot = branch.hand_snapshot(1).unwrap();
            assert!(ids.insert(snapshot.game_id));
            assert_eq!(snapshot.seed, 42);
            assert_eq!(snapshot.cards, original.cards);
            assert_eq!(snapshot.revision, original.revision);
            assert_eq!(branch.selected_witness().unwrap(), witness);
            assert_eq!(branch.reset_seed(), 42);
            branch.selected_reseed_rollout(123).unwrap();
            assert_eq!(branch.hand_snapshot(1).unwrap(), snapshot);
            branch.step(0).unwrap();
            assert_eq!(branch.hand_snapshot(1).unwrap().game_id, snapshot.game_id);
            assert_eq!(env.hand_snapshot(1).unwrap(), original);
            branch.reset(configs()).unwrap();
            let reset = branch.hand_snapshot(1).unwrap();
            assert!(ids.insert(reset.game_id));
            assert_eq!(reset.seed, 99);
        }
        assert_eq!(env.selected_witness().unwrap(), witness);
    }

    #[test]
    fn hand_snapshot_materializations_keep_reset_seed_and_distinct_lifetimes() {
        let mut env = Env::new(42, true, false);
        env.reset(configs()).unwrap();
        let original = env.hand_snapshot(1).unwrap();
        let witness = env.selected_witness().unwrap();
        let constraints = serde_json::to_string(&env.hidden_hand_constraints(0).unwrap()).unwrap();
        let hand = original
            .cards
            .iter()
            .map(|(name, &count)| (name.clone(), count as u32))
            .collect();
        let space = env.possible_world_space(0).unwrap();
        env.set_seed(99);
        let prepared = env
            .prepare_possible_world_materializer(0, &space.identity, 2)
            .unwrap();
        let mut branches = prepared
            .materialize_indexes(&env, &[0, 0], &[123, 123], false)
            .unwrap();
        for _ in 0..2 {
            branches.push(
                env.materialize_possible_world(0, &space.identity, 0, 123, false)
                    .unwrap(),
            );
            branches.push(
                env.materialize_sampled_hand(0, &constraints, &hand, 456)
                    .unwrap(),
            );
        }
        assert_eq!(
            branches[0].selected_witness().unwrap(),
            branches[1].selected_witness().unwrap()
        );
        assert_eq!(
            branches[0].selected_witness().unwrap(),
            branches[2].selected_witness().unwrap()
        );
        let mut ids = BTreeSet::from([original.game_id]);
        for mut branch in branches {
            let snapshot = branch.hand_snapshot(1).unwrap();
            assert!(ids.insert(snapshot.game_id));
            assert_eq!(snapshot.seed, 42);
            assert_eq!(snapshot.cards.values().sum::<usize>(), 7);
            branch.step(0).unwrap();
            assert_eq!(branch.hand_snapshot(1).unwrap().game_id, snapshot.game_id);
            assert_eq!(env.hand_snapshot(1).unwrap(), original);
        }
        assert_eq!(env.selected_witness().unwrap(), witness);
        assert_eq!(
            env.possible_world_space(0).unwrap().identity,
            space.identity
        );
    }
}

#[cfg(test)]
mod content_pack_contract_tests {
    use std::collections::BTreeMap;

    use super::{default_content_pack, Env};
    use crate::{cards::content_pack::CONTENT_PACK_SCHEMA_VERSION, state::player::PlayerConfig};

    fn interactive_deck() -> BTreeMap<String, usize> {
        BTreeMap::from([
            ("Island".to_string(), 12),
            ("Mountain".to_string(), 12),
            ("Gray Ogre".to_string(), 6),
            ("Wind Drake".to_string(), 6),
            ("Man-o'-War".to_string(), 4),
            ("Raging Goblin".to_string(), 4),
            ("Lightning Bolt".to_string(), 6),
            ("Counterspell".to_string(), 4),
            ("Ancestral Recall".to_string(), 3),
            ("Pyroclasm".to_string(), 3),
        ])
    }

    fn configs() -> Vec<PlayerConfig> {
        vec![
            PlayerConfig::new("hero", interactive_deck()),
            PlayerConfig::new("villain", interactive_deck()),
        ]
    }

    #[test]
    fn content_pack_contract_covers_env_roots_siblings_and_rollout_slots() {
        let absent = Env::new(1, true, false);
        let error = absent
            .fork()
            .expect_err("an environment without a match has no content pack");
        assert_eq!(error.0, "env.fork called before reset");
        let error = absent
            .content_pack_manifest()
            .expect_err("an environment without a match has no manifest");
        assert_eq!(error.0, "env.content_pack_manifest called before reset");

        let mut first = Env::new(11, true, false);
        let mut second = Env::new(12, true, false);
        first.reset(configs()).expect("first reset");
        second.reset(configs()).expect("second reset");

        let admitted = default_content_pack();
        let expected_digest = admitted.content_digest();
        let first_game = first.game.as_ref().expect("first game");
        let second_game = second.game.as_ref().expect("second game");
        assert_eq!(admitted.schema_version, CONTENT_PACK_SCHEMA_VERSION);
        for (first_card, second_card) in first_game
            .state
            .objects
            .iter()
            .zip(second_game.state.objects.iter())
        {
            assert!(first_card.shares_definition_with(second_card));
        }

        let manifest = first.content_pack_manifest().expect("content manifest");
        assert_eq!(manifest.schema_version, CONTENT_PACK_SCHEMA_VERSION);
        assert_eq!(manifest.content_digest, expected_digest);
        assert_eq!(manifest.definitions.len(), admitted.len());
        for entry in &manifest.definitions {
            let definition = admitted
                .definition(entry.card_def_id)
                .expect("manifest definition");
            assert_eq!(definition.registry_name(), entry.registry_name);
            assert_eq!(definition.key, entry.key.as_deref().unwrap_or(""));
        }

        let root_hash = first_game.state.deterministic_hash();
        let root_life = first_game.state.players[0].life;
        let mut changed = first.fork().expect("changed sibling");
        let untouched = first.fork().expect("untouched sibling");

        let action = changed.action_count().expect("changed action count");
        assert!(action > 0);
        changed.step(0).expect("legal branch action");
        changed.game.as_mut().expect("changed game").state.players[0].life -= 3;

        let root = first.game.as_ref().expect("root game");
        let changed_game = changed.game.as_ref().expect("changed game");
        let untouched_game = untouched.game.as_ref().expect("untouched game");
        assert_eq!(root.state.deterministic_hash(), root_hash);
        assert_eq!(untouched_game.state.deterministic_hash(), root_hash);
        assert_ne!(changed_game.state.deterministic_hash(), root_hash);
        assert_eq!(root.state.players[0].life, root_life);
        assert_eq!(untouched_game.state.players[0].life, root_life);
        assert_eq!(changed_game.state.players[0].life, root_life - 3);

        for branch in [changed_game, untouched_game] {
            for (root_card, branch_card) in
                root.state.objects.iter().zip(branch.state.objects.iter())
            {
                assert_eq!(root_card.definition_id, branch_card.definition_id);
                assert!(root_card.shares_definition_with(branch_card));
            }
        }
    }

    #[test]
    fn fixed_player_observation_does_not_follow_the_acting_seat() {
        let absent = Env::new(1, true, false);
        assert_eq!(
            absent
                .observation_for_player(0)
                .expect_err("an environment without a match has no projection")
                .0,
            "env.observation_for_player called before reset"
        );

        let mut env = Env::new(11, true, false);
        env.reset(configs()).expect("reset");
        let player_zero = env.observation_for_player(0).expect("player zero view");
        let player_one = env.observation_for_player(1).expect("player one view");

        assert_eq!(player_zero.agent.player_index, 0);
        assert_eq!(player_zero.opponent.player_index, 1);
        assert_eq!(player_one.agent.player_index, 1);
        assert_eq!(player_one.opponent.player_index, 0);
        assert!(player_zero
            .opponent_cards
            .iter()
            .all(|card| card.zone != crate::state::zone::ZoneType::Hand));
        assert!(player_one
            .opponent_cards
            .iter()
            .all(|card| card.zone != crate::state::zone::ZoneType::Hand));
        assert_eq!(
            env.observation_for_player(2)
                .expect_err("only two seats exist")
                .0,
            "player index 2 is out of bounds"
        );
    }
}

#[cfg(test)]
#[path = "../../tests/rules/hypothesize_decklist.rs"]
mod hypothesize_decklist_tests;
