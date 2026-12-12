//! Batched games with native reset-seed ownership and admitted per-game roster sampling.

#[cfg(any(test, feature = "python", feature = "benchmark"))]
use super::observation_rows::ProjectedRows;
use crate::state::player::{ManaFloats, ManaPayment};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
mod slots;
#[cfg(feature = "python")]
pub use slots::SlotLoadError;
pub use slots::{SlotLoad, SlotLoadResult};

use crate::{
    agent::{
        action::AgentError,
        env::{Env, HandSnapshot, Step},
        observation::Observation,
        observation_encoder::ObservationEncodeError,
        player_policy::PlayerPolicy,
    },
    infra::profiler::{InfoDict, InfoValue},
    state::player::{GameSetup, PlayerConfig},
};

/// Preserve encoder capacity errors across the buffer boundary. Pointer/shape
/// faults and malformed observation payloads are never disposable game outcomes.
#[derive(Debug)]
pub enum ObservationWriteError {
    Encoding(ObservationEncodeError),
    Buffer(AgentError),
}

impl ObservationWriteError {
    fn into_slot_failure(self, recover_capacity: bool) -> Result<InfoDict, Self> {
        match self {
            Self::Encoding(error @ ObservationEncodeError::Capacity { .. }) if recover_capacity => {
                Ok(InfoDict::from([
                    ("game_error".into(), InfoValue::String(error.to_string())),
                    (
                        "game_error_class".into(),
                        InfoValue::String("ObservationCapacity".into()),
                    ),
                    (
                        "game_error_kind".into(),
                        InfoValue::String("resource_limit".into()),
                    ),
                ]))
            }
            error => Err(error),
        }
    }
}

impl From<AgentError> for ObservationWriteError {
    fn from(error: AgentError) -> Self {
        Self::Buffer(error)
    }
}

impl From<ObservationEncodeError> for ObservationWriteError {
    fn from(error: ObservationEncodeError) -> Self {
        Self::Encoding(error)
    }
}

impl From<ObservationWriteError> for AgentError {
    fn from(error: ObservationWriteError) -> Self {
        match error {
            ObservationWriteError::Encoding(error) => Self(error.to_string()),
            ObservationWriteError::Buffer(error) => error,
        }
    }
}

#[derive(Debug)]
pub struct StepResult {
    pub obs: Observation,
    pub reward: f64,
    pub terminated: bool,
    pub truncated: bool,
    pub info: InfoDict,
}

/// Identity of one viewer-safe encoded row, paired with HandSnapshot at this boundary.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
pub struct ObservationRead {
    pub slot: usize,
    pub player: usize,
    pub game_id: u64,
    pub seed: u64,
    pub revision: u64,
}

/// One root sampler with explicit pair semantics and roster ownership.
#[derive(Debug, Default)]
struct RootRoster {
    players: Vec<PlayerConfig>,
    distinct: bool,
    groups: Vec<std::ops::Range<usize>>,
    group_weights: Vec<f64>,
    same_group_prob: f64,
    elemental: bool,
}

fn normalize_group_weights(weights: &[f64], groups: usize) -> Result<Vec<f64>, AgentError> {
    if weights.is_empty() || weights.len() != groups {
        return Err(AgentError("expected one weight per deck group".into()));
    }
    if weights.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(AgentError(
            "deck group weights must be finite and nonnegative".into(),
        ));
    }
    let max = weights.iter().copied().fold(0.0, f64::max);
    if max == 0.0 {
        return Err(AgentError(
            "deck group weights must have positive sum".into(),
        ));
    }
    // Scale before summing so large finite weights do not overflow.
    let sum: f64 = weights.iter().map(|w| w / max).sum();
    Ok(weights.iter().map(|w| (w / max) / sum).collect())
}

impl RootRoster {
    fn is_empty(&self) -> bool {
        self.players.is_empty()
    }

    fn pair(&self, seed: u64) -> (usize, usize) {
        if !self.groups.is_empty() {
            let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x67726f7570706169);
            if self.group_weights.is_empty() {
                let mut seat = || {
                    let group = rng.gen_range(0..self.groups.len());
                    rng.gen_range(self.groups[group].clone())
                };
                return (seat(), seat());
            }
            let first = self.draw_group(&mut rng);
            let second = if self.same_group_prob == 1.0
                || (self.same_group_prob > 0.0 && rng.gen::<f64>() < self.same_group_prob)
            {
                first
            } else {
                self.draw_group(&mut rng)
            };
            return (
                rng.gen_range(self.groups[first].clone()),
                rng.gen_range(self.groups[second].clone()),
            );
        }
        if !self.distinct {
            return uniform_pair(seed, self.players.len());
        }
        // uniform-distinct-v1: independent of shuffle/policy RNG. Drawing the
        // second index from N-1 makes every ordered non-mirror pair equiprobable.
        let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x6465636b70616972);
        let first = rng.gen_range(0..self.players.len());
        let second = rng.gen_range(0..self.players.len() - 1);
        (first, second + usize::from(second >= first))
    }

    fn draw_group(&self, rng: &mut ChaCha8Rng) -> usize {
        let mut draw = rng.gen::<f64>();
        let mut last_positive = 0;
        for (group, &weight) in self.group_weights.iter().enumerate() {
            if weight > 0.0 {
                if draw < weight {
                    return group;
                }
                draw -= weight;
                last_positive = group;
            }
        }
        // Rounded probabilities can leave a sliver at the end, never for a zero-weight group.
        last_positive
    }
}

#[derive(Debug, Copy, Clone, PartialEq, Eq)]
enum SlotState {
    Unset,
    /// Replacing an untouched opening with a snapshot returns its seed.
    FreshOpening {
        automatic_seed: bool,
    },
    Playing,
    Terminal,
    Poisoned,
}

fn isolate_gameplay<T>(
    env: &mut Env,
    play: impl FnOnce(&mut Env) -> Result<T, AgentError>,
) -> Result<T, InfoDict> {
    let (class, message) =
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| play(env))) {
            Ok(Ok(result)) => return Ok(result),
            Ok(Err(error)) => ("AgentError", error.to_string()),
            Err(payload) => (
                "NativePanic",
                payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "native gameplay panic".into()),
            ),
        };
    let mut info = InfoDict::from([
        ("game_error".into(), InfoValue::String(message)),
        ("game_error_class".into(), InfoValue::String(class.into())),
        (
            "game_error_trace".into(),
            InfoValue::String(std::backtrace::Backtrace::force_capture().to_string()),
        ),
    ]);
    if let Some(seat) = env.gameplay_seat {
        info.insert("game_error_seat".into(), InfoValue::Int(seat as i64));
    }
    Err(info)
}

fn decision_frame_json(env: &Env) -> Result<String, AgentError> {
    serde_json::to_string(&env.semantic_decision_frame()?).map_err(|e| AgentError(e.to_string()))
}

impl SlotState {
    fn readable(self) -> Result<(), AgentError> {
        match self {
            Self::Unset => Err(AgentError(
                "vector env must be reset before reading observations".into(),
            )),
            Self::Poisoned => Err(AgentError("cannot read a poisoned slot".into())),
            _ => Ok(()),
        }
    }
}

/// The same partition owns gameplay and the corresponding packed output rows.
#[derive(Clone, Copy)]
pub struct SlotRanges {
    threads: usize,
    width: usize,
    wider: usize,
}

impl SlotRanges {
    #[cfg(feature = "python")]
    pub fn partitions(self) -> usize {
        self.threads
    }

    fn start(self, range: usize) -> usize {
        range * self.width + range.min(self.wider)
    }

    fn slots(self, chunk: usize) -> std::ops::Range<usize> {
        self.start(chunk)..self.start(chunk + 1)
    }

    fn any_active(self, chunk: usize, mask: &[bool]) -> bool {
        mask[self.slots(chunk)].iter().any(|&active| active)
    }

    #[cfg(feature = "python")]
    pub fn active_count(self, mask: &[bool]) -> usize {
        (0..self.threads)
            .filter(|&chunk| self.any_active(chunk, mask))
            .count()
    }

    #[cfg(feature = "python")]
    pub fn owner(self, slot: usize) -> usize {
        let wide_slots = self.start(self.wider);
        if slot < wide_slots {
            slot / (self.width + 1)
        } else {
            self.wider + (slot - wide_slots) / self.width
        }
    }

    fn split<T>(self, mut items: &mut [T]) -> impl ExactSizeIterator<Item = &mut [T]> {
        (0..self.threads).map(move |range| {
            let width = self.width + usize::from(range < self.wider);
            let (head, tail) = std::mem::take(&mut items).split_at_mut(width);
            items = tail;
            head
        })
    }
}

/// Run disjoint contiguous ranges and rejoin in range order. The calling
/// thread owns the first range, including the entire serial path.
fn map_chunks<I: Send, T: Send>(
    chunks: impl Iterator<Item = I>,
    run: impl Fn(I) -> T + Sync,
) -> Vec<T> {
    let mut chunks = chunks.peekable();
    let Some(first) = chunks.next() else {
        return Vec::new();
    };
    if chunks.peek().is_none() {
        return vec![run(first)];
    }
    std::thread::scope(|scope| {
        let run = &run;
        let siblings: Vec<_> = chunks
            .map(|chunk| scope.spawn(move || run(chunk)))
            .collect();
        std::iter::once(run(first))
            .chain(siblings.into_iter().map(|task| task.join().unwrap()))
            .collect()
    })
}

fn join_rows<T, E>(chunks: Vec<Result<Vec<T>, E>>) -> Result<Vec<T>, E> {
    let mut chunks = chunks.into_iter();
    let mut rows = chunks.next().transpose()?.unwrap_or_default();
    for chunk in chunks {
        rows.append(&mut chunk?);
    }
    Ok(rows)
}

#[derive(Debug)]
pub struct VectorEnv {
    envs: Vec<Env>,
    player_configs: Vec<GameSetup>,
    player_policies: [PlayerPolicy; 2],
    next_seeds: Vec<u64>,
    seed_stride: u64,
    threads: usize,
    uniform_roster: RootRoster,
    skip_trivial: bool,
    decision_memory_enabled: bool,
    decision_memory_include_own: bool,
    slots: Vec<SlotState>,
}

impl VectorEnv {
    /// Untimed fixture restoration for matched, one-command benchmark samples.
    /// This API is absent from normal builds and never substitutes for stepping.
    #[cfg(feature = "benchmark")]
    pub fn benchmark_load_root(&mut self, root: &Env) -> Result<(), AgentError> {
        self.validate_ready_for_step()?;
        self.envs = (0..self.len())
            .map(|_| root.fork())
            .collect::<Result<_, _>>()?;
        self.player_policies = [PlayerPolicy::Agent; 2];
        Ok(())
    }

    /// Scenario-only large naming roots, written through the normal vector encoder.
    pub fn scenario_naming_vocabulary_into(
        &mut self,
        mut write: impl FnMut(usize, &Observation) -> Result<(), AgentError>,
    ) -> Result<(), AgentError> {
        self.validate_ready_for_step()?;
        for (index, env) in self.envs.iter_mut().enumerate() {
            env.scenario_naming_vocabulary()?;
            let obs = env.observation_for_player(
                env.current_agent_index()
                    .ok_or_else(|| AgentError("naming fixture has no chooser".into()))?,
            )?;
            write(index, &obs)?;
        }
        Ok(())
    }

    pub fn new(
        num_envs: usize,
        seed: u64,
        skip_trivial: bool,
        player_policies: [PlayerPolicy; 2],
    ) -> Self {
        let envs = (0..num_envs)
            .map(|idx| {
                Env::new(seed.saturating_add(idx as u64), skip_trivial, false)
                    .with_player_policies(player_policies)
            })
            .collect();
        let next_seeds = (0..num_envs)
            .map(|idx| seed.saturating_add(idx as u64))
            .collect();

        Self {
            envs,
            player_configs: Vec::new(),
            player_policies,
            next_seeds,
            seed_stride: num_envs.max(1) as u64,
            threads: 1,
            uniform_roster: RootRoster::default(),
            skip_trivial,
            decision_memory_enabled: false,
            decision_memory_include_own: false,
            slots: vec![SlotState::Unset; num_envs],
        }
    }

    pub fn next_fresh_seeds(&self) -> &[u64] {
        &self.next_seeds
    }

    pub fn decision_memory_enabled(&self) -> bool {
        self.decision_memory_enabled
    }

    pub fn with_decision_memory(mut self, enabled: bool) -> Self {
        self.decision_memory_enabled = enabled;
        self.envs = self
            .envs
            .into_iter()
            .map(|env| env.with_decision_memory(enabled))
            .collect();
        self
    }

    pub fn with_decision_memory_include_own(mut self, enabled: bool) -> Self {
        self.decision_memory_include_own = enabled;
        self.envs = self
            .envs
            .into_iter()
            .map(|env| env.with_decision_memory_include_own(enabled))
            .collect();
        self
    }

    pub fn enable_statistics(&mut self) -> Result<(), AgentError> {
        if !self.player_configs.is_empty() {
            return Err(AgentError("statistics must be enabled before reset".into()));
        }
        for env in &mut self.envs {
            env.enable_statistics()?;
        }
        Ok(())
    }

    pub fn statistics(&self) -> Vec<Option<crate::flow::statistics::GameStatistics>> {
        self.envs
            .iter()
            .enumerate()
            .map(|(stream, env)| {
                env.statistics().map(|mut s| {
                    s.stream = stream;
                    s
                })
            })
            .collect()
    }

    pub fn take_statistics(&mut self) -> Vec<crate::flow::statistics::GameStatistics> {
        self.envs
            .iter_mut()
            .enumerate()
            .flat_map(|(stream, env)| {
                env.take_statistics().into_iter().map(move |mut s| {
                    s.stream = stream;
                    s
                })
            })
            .collect()
    }

    pub fn enable_exposure_capture(&mut self) -> Result<(), AgentError> {
        if !self.player_configs.is_empty() {
            return Err(AgentError(
                "exposure capture must be enabled before reset".into(),
            ));
        }
        for env in &mut self.envs {
            env.enable_exposure_capture()?;
        }
        Ok(())
    }

    pub fn take_exposure(&mut self) -> Vec<Vec<String>> {
        self.envs.iter_mut().map(Env::take_exposure).collect()
    }

    /// Retain the last step's events for detached chooser views.
    pub fn enable_decision_events(&mut self) {
        for env in &mut self.envs {
            env.enable_decision_events();
        }
    }

    /// Detached chooser observations only for requested active streams.
    pub fn decision_observations(
        &self,
        active: &[bool],
    ) -> Result<Vec<Option<Observation>>, AgentError> {
        self.validate_actions_len(active.len())?;
        self.validate_ready_for_step()?;
        self.envs
            .iter()
            .zip(active)
            .map(|(env, on)| {
                if *on {
                    env.decision_observation().map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect()
    }

    pub fn current_exposure(&self) -> Result<Vec<String>, AgentError> {
        self.selected_exposure(None)
    }

    pub fn selected_exposure(&self, active: Option<&[bool]>) -> Result<Vec<String>, AgentError> {
        if let Some(mask) = active {
            self.validate_actions_len(mask.len())?;
        }
        self.envs
            .iter()
            .enumerate()
            .filter(|(slot, _)| active.is_none_or(|mask| mask[*slot]))
            .map(|(_, env)| env.exposure_json())
            .collect()
    }

    /// Configure only before allocation of roots; native authored setups are the authority.
    pub fn set_uniform_roster(&mut self, roster: Vec<PlayerConfig>) -> Result<(), AgentError> {
        if !self.player_configs.is_empty() {
            return Err(AgentError("uniform roster must be set before reset".into()));
        }
        let setup = crate::cards::setups::authored_setup("optional_payments")
            .map_err(|e| AgentError(e.to_string()))?;
        let expected: Vec<PlayerConfig> = setup
            .decks
            .iter()
            .map(|deck| setup.player_config(&deck.key, &deck.key).unwrap())
            .collect();
        if roster.len() != expected.len()
            || expected
                .iter()
                .any(|e| roster.iter().filter(|r| r.deck == e.deck).count() != 1)
        {
            return Err(AgentError(
                "uniform roster requires every exact Elemental setup once".into(),
            ));
        }
        self.uniform_roster = RootRoster {
            players: roster,
            elemental: true,
            ..RootRoster::default()
        };
        Ok(())
    }

    /// Replace the training decks sampled at subsequent roots.
    /// Independent draws include mirrors and preserve repeated population entries.
    ///
    /// Every deck is submitted to the world ([`crate::world::WORLD_POOL`]) and
    /// passes its native admission before the replacement takes effect; on any
    /// error the previous decks remain. Games already underway keep their
    /// decks. Membership never grants permission: game creation admits each
    /// submitted deck again.
    pub fn set_training_decks(
        &mut self,
        decks: Vec<PlayerConfig>,
        distinct_pairs: bool,
    ) -> Result<(), AgentError> {
        self.set_training_decks_with_groups(decks, distinct_pairs, &[], &[], 0.0)
    }

    pub fn set_training_decks_with_groups(
        &mut self,
        decks: Vec<PlayerConfig>,
        distinct_pairs: bool,
        group_sizes: &[usize],
        group_weights: &[f64],
        same_group_prob: f64,
    ) -> Result<(), AgentError> {
        let mut groups = Vec::with_capacity(group_sizes.len());
        let mut start = 0;
        for &size in group_sizes {
            if distinct_pairs || size == 0 || size > decks.len() - start {
                return Err(AgentError("invalid independent deck group size".into()));
            }
            groups.push(start..start + size);
            start += size;
        }
        if !groups.is_empty() && start != decks.len() {
            return Err(AgentError("deck groups must cover the roster".into()));
        }
        if !(0.0..=1.0).contains(&same_group_prob) {
            return Err(AgentError(
                "same_group_prob must be finite and between 0 and 1".into(),
            ));
        }
        if groups.is_empty() && (!group_weights.is_empty() || same_group_prob > 0.0) {
            return Err(AgentError("group sampling requires deck groups".into()));
        }
        let group_weights = if !group_weights.is_empty() {
            normalize_group_weights(group_weights, groups.len())?
        } else if same_group_prob > 0.0 {
            vec![1.0 / groups.len() as f64; groups.len()]
        } else {
            Vec::new()
        };
        if self.uniform_roster.elemental {
            return Err(AgentError(
                "the Elemental roster cannot be replaced by training decks".into(),
            ));
        }
        if decks.is_empty() || (distinct_pairs && decks.len() < 2) {
            return Err(AgentError(
                "uniform-distinct-v1 requires at least two training decks".into(),
            ));
        }
        let mut distinct = std::collections::BTreeSet::new();
        for player in &decks {
            if !player.submitted {
                return Err(AgentError(
                    "training decks must be submitted to the world".into(),
                ));
            }
            if let Some(message) = crate::cards::deck_admission::development_rejection(player) {
                return Err(AgentError(format!(
                    "training deck {}: {message}",
                    player.name
                )));
            }
            if distinct_pairs && !distinct.insert(&player.deck) {
                return Err(AgentError(
                    "training decks must be distinct normalized lists".into(),
                ));
            }
        }
        self.uniform_roster = RootRoster {
            players: decks,
            distinct: distinct_pairs,
            groups,
            group_weights,
            same_group_prob,
            elemental: false,
        };
        Ok(())
    }

    /// Replace group probabilities for later roots without changing any live game.
    pub fn set_group_weights(&mut self, weights: &[f64]) -> Result<(), AgentError> {
        let roster = &mut self.uniform_roster;
        if roster.groups.is_empty() {
            return Err(AgentError(
                "set_group_weights requires a grouped training roster".into(),
            ));
        }
        roster.group_weights = normalize_group_weights(weights, roster.groups.len())?;
        Ok(())
    }

    /// Each current game's resolved disclosure, never mixed.
    pub fn current_decklists(&self) -> Vec<crate::state::player::DecklistDisclosure> {
        self.envs.iter().map(Env::decklists).collect()
    }

    pub fn current_mana_payment(&self) -> Vec<[ManaPayment; 2]> {
        self.envs.iter().map(Env::mana_payment).collect()
    }

    pub fn current_mana_floats(&self) -> Vec<[ManaFloats; 2]> {
        self.envs.iter().map(Env::mana_floats).collect()
    }

    /// The setups each game was actually reset with, in seat order.
    pub fn current_player_configs(&self) -> Vec<Vec<PlayerConfig>> {
        self.envs
            .iter()
            .map(|env| env.player_configs().to_vec())
            .collect()
    }

    /// Current ordered indices when all games use decks from the fixed Elemental
    /// roster. A detached branch carries its own resolved seats and seed.
    pub fn current_matchup_indices(&self) -> Vec<(usize, usize)> {
        if !self.uniform_roster.elemental {
            return Vec::new();
        }
        let index = |player: &PlayerConfig| {
            self.uniform_roster
                .players
                .iter()
                .position(|p| p.deck == player.deck)
        };
        self.envs
            .iter()
            .map(|env| match env.player_configs() {
                [a, b] => Some((index(a)?, index(b)?)),
                _ => Some(self.uniform_roster.pair(env.seed())),
            })
            .collect::<Option<Vec<_>>>()
            .unwrap_or_default()
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn with_threads(mut self, threads: usize) -> Result<Self, AgentError> {
        if threads == 0 || threads > self.len().max(1) {
            return Err(AgentError("threads must be between 1 and num_envs".into()));
        }
        self.threads = threads;
        Ok(self)
    }

    pub fn slot_ranges(&self) -> SlotRanges {
        SlotRanges {
            threads: self.threads,
            width: self.len() / self.threads,
            wider: self.len() % self.threads,
        }
    }

    /// Override the reset stride before dealing the first vector roots.
    pub fn with_seed_stride(mut self, stride: u64) -> Result<Self, AgentError> {
        if stride < self.envs.len().max(1) as u64 {
            return Err(AgentError(
                "seed stride must cover all local streams".into(),
            ));
        }
        if !self.player_configs.is_empty() {
            return Err(AgentError("seed stride must be set before reset".into()));
        }
        self.seed_stride = stride;
        Ok(self)
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    /// Seeds of the current games, including parked terminals.
    pub fn current_game_seeds(&self) -> Vec<u64> {
        self.envs.iter().map(Env::seed).collect()
    }

    #[cfg(any(feature = "python", test))]
    pub fn current_player_policies(&self) -> Vec<[PlayerPolicy; 2]> {
        self.envs.iter().map(Env::player_policies).collect()
    }

    /// Opaque process-local game generations, changed by every reset or slot
    /// replacement (including a repeated seed). Never a replay or world identity.
    pub fn current_game_generations(&self) -> Vec<u64> {
        self.envs.iter().map(|env| env.capture_generation).collect()
    }

    pub fn decision_memory_cursors(&self) -> Result<Vec<[[u64; 5]; 2]>, AgentError> {
        self.envs.iter().map(Env::decision_memory_cursors).collect()
    }

    pub fn decision_memory_counts(&self) -> Result<Vec<[[usize; 4]; 2]>, AgentError> {
        self.envs.iter().map(Env::decision_memory_counts).collect()
    }

    pub fn enable_profiler(&mut self) {
        for env in &mut self.envs {
            env.set_profiler_enabled(true);
        }
    }

    pub fn disable_profiler(&mut self) {
        for env in &mut self.envs {
            env.set_profiler_enabled(false);
        }
    }

    pub fn profiler_enabled(&self) -> bool {
        self.envs.iter().any(|env| env.profiler.is_enabled())
    }

    /// Select terminal digest retention for the next step.
    pub fn record_games(&mut self, active: &[bool]) -> Result<(), AgentError> {
        self.validate_actions_len(active.len())?;
        for (env, selected) in self.envs.iter_mut().zip(active) {
            env.record_terminal = *selected;
        }
        Ok(())
    }

    /// Hash only selected games, preserving slot order without advancing RNG.
    pub fn state_digests(
        &self,
        active: Option<&[bool]>,
    ) -> Result<Vec<Option<String>>, AgentError> {
        if let Some(mask) = active {
            self.validate_actions_len(mask.len())?;
        }
        self.envs
            .iter()
            .enumerate()
            .map(|(index, env)| {
                if active.is_none_or(|mask| mask[index]) {
                    env.state_digest().map(Some)
                } else {
                    Ok(None)
                }
            })
            .collect()
    }

    /// Read all requested seats in slot order, including parked terminal hands.
    pub fn hand_snapshots(&self, players: &[usize]) -> Result<Vec<HandSnapshot>, AgentError> {
        if players.len() != self.len() {
            return Err(AgentError(format!(
                "expected {} hand snapshot players, got {}",
                self.len(),
                players.len()
            )));
        }
        self.validate_ready_for_step().map_err(|_| {
            AgentError("vector env must be reset before reading hand snapshots".to_string())
        })?;
        self.envs
            .iter()
            .zip(players)
            .map(|(env, &player)| env.hand_snapshot(player))
            .collect()
    }

    /// Project each requested native seat without advancing games or chooser state.
    /// The whole request is validated before the first write; an encoding failure
    /// can leave a written prefix, so callers must discard all rows on failure.
    pub fn write_observations_for_players(
        &self,
        players: &[Option<usize>],
        write: impl FnMut(usize, &Observation) -> Result<(), AgentError>,
    ) -> Result<Vec<ObservationRead>, AgentError> {
        let reads = self.observation_reads(players)?;
        let mut write = write;
        for read in &reads {
            write(
                read.slot,
                &self.envs[read.slot].observation_for_player(read.player)?,
            )?;
        }
        Ok(reads)
    }

    #[cfg(feature = "python")]
    pub fn read_observations_for_players(
        &mut self,
        players: &[Option<usize>],
        write: impl Fn(usize, &Observation) -> Result<(), ObservationWriteError> + Sync,
    ) -> Result<Vec<ObservationRead>, ObservationWriteError> {
        self.read_player_slots(players, |slot, env, player| {
            write(slot, &env.observation_for_player(player)?)
        })
    }

    #[cfg(feature = "python")]
    pub fn read_player_slots(
        &mut self,
        players: &[Option<usize>],
        write: impl Fn(usize, &Env, usize) -> Result<(), ObservationWriteError> + Sync,
    ) -> Result<Vec<ObservationRead>, ObservationWriteError> {
        let reads = self.observation_reads(players)?;
        let ranges = self.slot_ranges();
        let chunks = ranges
            .split(&mut self.envs)
            .enumerate()
            .filter(|(chunk, _)| players[ranges.slots(*chunk)].iter().any(Option::is_some));
        map_chunks(chunks, |(chunk, envs)| {
            for (slot, env) in ranges.slots(chunk).zip(envs) {
                if let Some(player) = players[slot] {
                    write(slot, env, player)?;
                }
            }
            Ok::<_, ObservationWriteError>(())
        })
        .into_iter()
        .collect::<Result<(), _>>()?;
        Ok(reads)
    }

    fn observation_reads(
        &self,
        players: &[Option<usize>],
    ) -> Result<Vec<ObservationRead>, AgentError> {
        if players.len() != self.len() {
            return Err(AgentError(format!(
                "expected {} observation players, got {}",
                self.len(),
                players.len()
            ))
            .into());
        }
        if players.iter().flatten().any(|&player| player > 1) {
            return Err(AgentError("observation player must be 0 or 1".into()).into());
        }
        players
            .iter()
            .enumerate()
            .filter_map(|(slot, player)| player.map(|player| (slot, player)))
            .map(|(slot, player)| {
                self.slots[slot].readable()?;
                let env = &self.envs[slot];
                Ok(ObservationRead {
                    slot,
                    player,
                    game_id: env.capture_generation,
                    seed: env.reset_seed(),
                    revision: env.selected_revision()?,
                })
            })
            .collect()
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn scene_rows(
        &mut self,
        active: &[bool],
        capacity: usize,
        overflow: crate::agent::observation_encoder::ActionOverflow,
        card_frames: bool,
    ) -> Result<Vec<Option<Result<crate::Scene, crate::SceneReadError>>>, ObservationWriteError>
    {
        self.validate_actions_len(active.len())?;
        self.map_active_slots(
            Some(active),
            || None,
            |_, env, state| {
                state.readable()?;
                let count = crate::agent::observation_encoder::policy_action_count(
                    env.action_count()?,
                    capacity,
                    overflow,
                )?;
                Ok(Some(env.scene(count, card_frames)))
            },
        )
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn scene_rows_for_players(
        &mut self,
        players: &[Option<usize>],
        capacity: usize,
        overflow: crate::agent::observation_encoder::ActionOverflow,
        card_frames: bool,
    ) -> Result<
        (
            Vec<ObservationRead>,
            Vec<Option<Result<crate::Scene, crate::SceneReadError>>>,
        ),
        ObservationWriteError,
    > {
        let reads = self.observation_reads(players)?;
        let active: Vec<bool> = players.iter().map(Option::is_some).collect();
        let scenes = self.map_active_slots(
            Some(&active),
            || None,
            |slot, env, state| {
                state.readable()?;
                let player = players[slot].ok_or_else(|| {
                    AgentError("active slot missing requested viewer".to_string())
                })?;
                let count = if env.current_agent_index() == Some(player) {
                    crate::agent::observation_encoder::policy_action_count(
                        env.action_count()?,
                        capacity,
                        overflow,
                    )?
                } else {
                    0
                };
                Ok::<_, ObservationWriteError>(Some(env.scene_for_player(
                    player,
                    count,
                    card_frames,
                )))
            },
        )?;
        Ok((reads, scenes))
    }

    /// Retain the exact surfaced offers before a strict batch can mutate any row.
    /// Paused streams need no frame and must not be queried for a live decision.
    pub fn semantic_decision_frames_json(
        &self,
        active: Option<&[bool]>,
    ) -> Result<Vec<Option<String>>, AgentError> {
        if let Some(mask) = active {
            self.validate_actions_len(mask.len())?;
        }
        self.envs
            .iter()
            .enumerate()
            .map(|(index, env)| {
                if active.is_some_and(|mask| !mask[index]) {
                    return Ok(None);
                }
                decision_frame_json(env).map(Some)
            })
            .collect()
    }

    /// Restore current roots before replaying their bounded legal action prefixes.
    /// Reset advances each native next-seed counter exactly as ordinary collection.
    pub fn reset_seeds_into<F>(
        &mut self,
        seeds: Vec<u64>,
        write: F,
    ) -> Result<Vec<InfoDict>, AgentError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), AgentError> + Sync,
    {
        self.reset_seeds_with_writer(seeds, |index, obs, reward, done, cut| {
            write(index, obs, reward, done, cut).map_err(Into::into)
        })
        .map_err(Into::into)
    }

    pub fn reset_seeds_with_writer(
        &mut self,
        seeds: Vec<u64>,
        write: impl Fn(usize, &Observation, f64, bool, bool) -> Result<(), ObservationWriteError> + Sync,
    ) -> Result<Vec<InfoDict>, ObservationWriteError> {
        self.validate_ready_for_step()?;
        self.reset_with_writer(
            self.player_configs.clone(),
            Some(seeds),
            None,
            false,
            |i, obs, terminal| write(i, obs.expect("strict reset"), 0.0, terminal, false),
        )
    }

    /// Per-env `skip_trivial` collapse counters for the current games.
    /// Each counter resets when its env's game resets.
    pub fn skip_trivial_counts(&self) -> Vec<usize> {
        self.envs.iter().map(Env::skip_trivial_count).collect()
    }

    /// Per-env index of the player holding the current decision (-1 if no
    /// decision is pending). With two `agent` policies both seats
    /// surface, so callers routing decisions to per-seat policies need this.
    pub fn current_agent_indices(&self) -> Vec<i64> {
        self.envs
            .iter()
            .zip(&self.slots)
            .map(|(env, state)| match state {
                SlotState::FreshOpening { .. } | SlotState::Playing => {
                    env.current_agent_index().map_or(-1, |i| i as i64)
                }
                _ => -1,
            })
            .collect()
    }

    /// Per-slot winning seat, or -1 when there is no terminal winner.
    pub fn winner_indices(&self) -> Vec<i64> {
        self.envs
            .iter()
            .zip(&self.slots)
            .map(|(env, state)| {
                if matches!(state, SlotState::Terminal) {
                    env.winner_index().map_or(-1, |i| i as i64)
                } else {
                    -1
                }
            })
            .collect()
    }

    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn acting_player_clocks(&self, slots: &[usize]) -> Result<Vec<[i64; 3]>, AgentError> {
        slots
            .iter()
            .map(|&slot| {
                self.envs
                    .get(slot)
                    .and_then(Env::acting_player_clocks)
                    .ok_or_else(|| AgentError(format!("no decision in slot {slot}")))
            })
            .collect()
    }

    pub fn current_action_summaries(&self) -> Vec<(usize, String)> {
        self.envs.iter().map(Env::current_action_summary).collect()
    }

    pub fn reset_all(
        &mut self,
        player_configs: impl Into<GameSetup>,
    ) -> Result<Vec<(Observation, InfoDict)>, AgentError> {
        let player_configs = player_configs.into();
        Self::validate_player_configs(player_configs.len())?;

        self.player_configs = vec![player_configs; self.envs.len()];
        self.reset_slots(None, false, |_, obs, _, info| {
            Ok((obs.expect("strict reset"), info))
        })
    }

    pub fn step(&mut self, actions: &[i64]) -> Result<Vec<StepResult>, AgentError> {
        self.validate_step(actions, None)?;
        self.map_active_slots(
            None,
            || unreachable!("unmasked step has no inactive slots"),
            |slot, env, state| {
                let (obs, reward, terminated, truncated, info) =
                    Self::step_slot(env, state, actions[slot], Env::step)?;
                Ok(StepResult {
                    obs,
                    reward,
                    terminated,
                    truncated,
                    info,
                })
            },
        )
    }

    pub fn reset_all_into<F>(
        &mut self,
        player_configs: impl Into<GameSetup>,
        write: F,
    ) -> Result<Vec<InfoDict>, AgentError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), AgentError> + Sync,
    {
        self.reset_each_into(vec![player_configs.into(); self.envs.len()], write)
    }

    /// Retain one exact setup per stream, for subsequent fresh loads.
    pub fn reset_each_into<F, S: Into<GameSetup>>(
        &mut self,
        player_configs: Vec<S>,
        write: F,
    ) -> Result<Vec<InfoDict>, AgentError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), AgentError> + Sync,
    {
        self.reset_each_into_at(player_configs, None, write)
    }

    /// Install the supplied roots directly. Each next game continues by the vector stride.
    pub fn reset_each_into_at<F, S: Into<GameSetup>>(
        &mut self,
        player_configs: Vec<S>,
        seeds: Option<Vec<u64>>,
        write: F,
    ) -> Result<Vec<InfoDict>, AgentError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), AgentError> + Sync,
    {
        self.reset_with_writer(player_configs, seeds, None, false, |i, obs, terminal| {
            write(i, obs.expect("strict reset"), 0.0, terminal, false).map_err(Into::into)
        })
        .map_err(Into::into)
    }

    pub fn reset_with_writer<F, S: Into<GameSetup>>(
        &mut self,
        player_configs: Vec<S>,
        seeds: Option<Vec<u64>>,
        player_policies: Option<Vec<[PlayerPolicy; 2]>>,
        isolated: bool,
        write: F,
    ) -> Result<Vec<InfoDict>, ObservationWriteError>
    where
        F: Fn(usize, Option<&Observation>, bool) -> Result<(), ObservationWriteError> + Sync,
    {
        let player_configs: Vec<GameSetup> = player_configs.into_iter().map(Into::into).collect();
        self.validate_actions_len(player_configs.len())?;
        for configs in &player_configs {
            Self::validate_player_configs(configs.len())?;
        }
        if let Some(policies) = &player_policies {
            self.validate_actions_len(policies.len())?;
        }
        if let Some(seeds) = seeds {
            self.validate_actions_len(seeds.len())?;
            self.next_seeds = seeds;
        }
        self.player_configs = player_configs;

        self.reset_slots(
            player_policies.as_deref(),
            isolated,
            |slot, obs, terminal, info| {
                write(slot, obs.as_ref(), terminal)?;
                Ok(info)
            },
        )
    }

    fn reset_slots<T: Send, E: From<AgentError> + Send>(
        &mut self,
        player_policies: Option<&[[PlayerPolicy; 2]]>,
        isolated: bool,
        write: impl Fn(usize, Option<Observation>, bool, InfoDict) -> Result<T, E> + Sync,
    ) -> Result<Vec<T>, E> {
        let ranges = self.slot_ranges();
        let roster = &self.uniform_roster;
        let setups = &self.player_configs;
        let default_policies = self.player_policies;
        let seed_stride = self.seed_stride;
        let chunks = ranges
            .split(&mut self.envs)
            .zip(ranges.split(&mut self.slots))
            .zip(ranges.split(&mut self.next_seeds))
            .enumerate();
        join_rows(map_chunks(chunks, |(chunk, ((envs, states), seeds))| {
            envs.iter_mut()
                .zip(states)
                .zip(seeds)
                .enumerate()
                .map(|(offset, ((env, state), next_seed))| {
                    let slot = ranges.start(chunk) + offset;
                    let policies = player_policies.map_or(default_policies, |pairs| pairs[slot]);
                    if *state == SlotState::Poisoned {
                        env.replace_slot(
                            env.replacement_root(*next_seed, policies),
                            Default::default(),
                        );
                    }
                    let (obs, info) = Self::deal_fresh_game(
                        roster,
                        env,
                        next_seed,
                        seed_stride,
                        &setups[slot],
                        policies,
                        isolated,
                    )?;
                    let terminal = env.is_game_over();
                    *state = if obs.is_none() {
                        SlotState::Poisoned
                    } else if terminal {
                        SlotState::Terminal
                    } else {
                        SlotState::FreshOpening {
                            automatic_seed: true,
                        }
                    };
                    write(slot, obs, *state == SlotState::Terminal, info)
                })
                .collect()
        }))
    }

    fn map_active_slots<T: Send, E: Send>(
        &mut self,
        active: Option<&[bool]>,
        inactive: impl Fn() -> T + Sync,
        run: impl Fn(usize, &mut Env, &mut SlotState) -> Result<T, E> + Sync,
    ) -> Result<Vec<T>, E> {
        let count = self.envs.len();
        let ranges = self.slot_ranges();
        let chunks = ranges
            .split(&mut self.envs)
            .zip(ranges.split(&mut self.slots))
            .enumerate()
            .filter(|(chunk, _)| active.is_none_or(|mask| ranges.any_active(*chunk, mask)));
        let chunks = map_chunks(chunks, |(chunk, (envs, states))| {
            let rows = ranges
                .slots(chunk)
                .zip(envs.iter_mut().zip(states))
                .map(|(slot, (env, state))| {
                    if active.is_none_or(|mask| mask[slot]) {
                        run(slot, env, state)
                    } else {
                        Ok(inactive())
                    }
                })
                .collect::<Result<Vec<_>, _>>();
            (ranges.start(chunk), rows)
        });
        // Preserve one outcome per slot, including gaps between active chunks.
        let mut rows = Vec::new();
        for (start, chunk) in chunks {
            let mut chunk = chunk?;
            if start == 0 {
                rows = chunk;
            } else {
                rows.resize_with(start, &inactive);
                rows.append(&mut chunk);
            }
        }
        rows.resize_with(count, inactive);
        Ok(rows)
    }

    pub fn step_into<F>(
        &mut self,
        actions: &[i64],
        active: Option<&[bool]>,
        write: F,
    ) -> Result<Vec<InfoDict>, AgentError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), AgentError> + Sync,
    {
        self.step_with_writer(actions, active, write)
            .map(|(infos, _)| infos)
    }

    pub fn step_with_writer<T: Default + Send, E: From<AgentError> + Send>(
        &mut self,
        actions: &[i64],
        active: Option<&[bool]>,
        write: impl Fn(usize, &Observation, f64, bool, bool) -> Result<T, E> + Sync,
    ) -> Result<(Vec<InfoDict>, Vec<T>), E> {
        self.write_steps(
            actions,
            active,
            Env::step,
            |slot, obs, reward, done, cut| write(slot, &obs, reward, done, cut),
        )
    }

    #[cfg(any(test, feature = "python", feature = "benchmark"))]
    #[doc(hidden)]
    pub fn step_packed<T: Default + Send>(
        &mut self,
        actions: &[i64],
        active: Option<&[bool]>,
        write: impl Fn(usize, ProjectedRows, f64, bool, bool) -> Result<T, ObservationWriteError> + Sync,
    ) -> Result<(Vec<InfoDict>, Vec<T>), ObservationWriteError> {
        self.write_steps(actions, active, Env::step_rows, write)
    }

    fn write_steps<O, T: Default + Send, E: From<AgentError> + Send>(
        &mut self,
        actions: &[i64],
        active: Option<&[bool]>,
        step: impl Fn(&mut Env, i64) -> Result<Step<O>, AgentError> + Sync,
        write: impl Fn(usize, O, f64, bool, bool) -> Result<T, E> + Sync,
    ) -> Result<(Vec<InfoDict>, Vec<T>), E> {
        self.validate_step(actions, active)?;
        let rows = self.map_active_slots(active, Default::default, |slot, env, state| {
            let (obs, reward, done, cut, info) = Self::step_slot(env, state, actions[slot], &step)?;
            let written = write(slot, obs, reward, done, cut)?;
            Ok::<_, E>((info, written))
        })?;
        Ok(rows.into_iter().unzip())
    }

    /// Settle each active gameplay call independently. Failed games are poisoned:
    /// callers must retain their inputs and replace them before stepping again.
    /// Only explicitly selected observation capacity failures may join gameplay
    /// failures. Reset, buffer integrity and malformed payload failures stay fatal.
    pub fn step_isolated_into<F>(
        &mut self,
        actions: &[i64],
        active: &[bool],
        recover_capacity: bool,
        write: F,
    ) -> Result<Vec<InfoDict>, AgentError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), ObservationWriteError> + Sync,
    {
        self.step_isolated_with_writer(actions, active, recover_capacity, write)
            .map_err(Into::into)
    }

    pub fn step_isolated_with_writer<F>(
        &mut self,
        actions: &[i64],
        active: &[bool],
        recover_capacity: bool,
        write: F,
    ) -> Result<Vec<InfoDict>, ObservationWriteError>
    where
        F: Fn(usize, &Observation, f64, bool, bool) -> Result<(), ObservationWriteError> + Sync,
    {
        self.write_isolated_steps(
            actions,
            active,
            recover_capacity,
            Env::step,
            |slot, obs, reward, done, cut| write(slot, &obs, reward, done, cut),
        )
    }

    #[cfg(any(test, feature = "python", feature = "benchmark"))]
    #[doc(hidden)]
    pub fn step_isolated_packed(
        &mut self,
        actions: &[i64],
        active: &[bool],
        recover_capacity: bool,
        write: impl Fn(usize, ProjectedRows, f64, bool, bool) -> Result<(), ObservationWriteError>
            + Sync,
    ) -> Result<Vec<InfoDict>, ObservationWriteError> {
        self.write_isolated_steps(actions, active, recover_capacity, Env::step_rows, write)
    }

    fn write_isolated_steps<O>(
        &mut self,
        actions: &[i64],
        active: &[bool],
        recover_capacity: bool,
        project_step: impl Fn(&mut Env, i64) -> Result<Step<O>, AgentError> + Sync,
        write: impl Fn(usize, O, f64, bool, bool) -> Result<(), ObservationWriteError> + Sync,
    ) -> Result<Vec<InfoDict>, ObservationWriteError> {
        self.validate_step(actions, Some(active))?;
        self.map_active_slots(Some(active), InfoDict::new, |index, env, state| {
            let boundary = env.isolated_step_boundary()?;
            // Only gameplay of a disposable slot is unwind-safe. Buffer integrity
            // errors still fail the batch and its caller owns the output.
            let step = isolate_gameplay(env, |env| {
                Self::step_slot(env, state, actions[index], &project_step)
            });
            let mut info = match step {
                Ok((obs, reward, done, cut, info)) => match write(index, obs, reward, done, cut) {
                    Ok(()) => return Ok(info),
                    Err(error) => error.into_slot_failure(recover_capacity)?,
                },
                Err(info) => info,
            };
            *state = SlotState::Poisoned;
            let before = env.replay_before_step(boundary)?;
            info.insert(
                "game_error_frame".into(),
                InfoValue::String(decision_frame_json(&before)?),
            );
            Ok(info)
        })
    }

    fn validate_player_configs(config_len: usize) -> Result<(), AgentError> {
        if config_len != 2 {
            return Err(AgentError(format!(
                "expected exactly 2 player configs, got {config_len}"
            )));
        }
        Ok(())
    }

    fn validate_actions_len(&self, actions_len: usize) -> Result<(), AgentError> {
        if actions_len != self.envs.len() {
            return Err(AgentError(format!(
                "expected {} actions, got {actions_len}",
                self.envs.len()
            )));
        }
        Ok(())
    }

    fn validate_ready_for_step(&self) -> Result<(), AgentError> {
        if self.player_configs.len() != self.envs.len() || self.player_configs.is_empty() {
            return Err(AgentError(
                "vector env must be reset before step".to_string(),
            ));
        }
        Ok(())
    }

    fn validate_step(&self, actions: &[i64], active: Option<&[bool]>) -> Result<(), AgentError> {
        self.validate_actions_len(actions.len())?;
        if let Some(mask) = active {
            self.validate_actions_len(mask.len())?;
        }
        for (slot, state) in self.slots.iter().enumerate() {
            if active.is_none_or(|mask| mask[slot])
                && matches!(
                    state,
                    SlotState::Terminal | SlotState::Poisoned | SlotState::Unset
                )
            {
                return Err(AgentError(format!(
                    "cannot step {state:?} slot {slot} before reset or replacement"
                )));
            }
        }
        Ok(())
    }

    fn step_slot<T>(
        env: &mut Env,
        state: &mut SlotState,
        action: i64,
        step: impl FnOnce(&mut Env, i64) -> Result<Step<T>, AgentError>,
    ) -> Result<Step<T>, AgentError> {
        *state = SlotState::Playing;
        let (obs, reward, terminated, truncated, mut info) =
            step(env, action).map_err(|error| {
                AgentError(format!(
                    "{}; native_failure={}",
                    error.0,
                    env.vector_failure_context(action)
                ))
            })?;
        if terminated || truncated {
            *state = SlotState::Terminal;
            info.insert(
                "skipped_decisions".into(),
                InfoValue::Int(env.skip_trivial_count() as i64),
            );
            if env.record_terminal {
                info.insert(
                    "record_terminal_digest".into(),
                    InfoValue::String(env.state_digest()?),
                );
            }
        }
        Ok((obs, reward, terminated, truncated, info))
    }

    fn deal_fresh_game(
        roster: &RootRoster,
        env: &mut Env,
        next_seed: &mut u64,
        seed_stride: u64,
        player_configs: &GameSetup,
        policies: [PlayerPolicy; 2],
        isolated: bool,
    ) -> Result<(Option<Observation>, InfoDict), AgentError> {
        let seed = *next_seed;
        *next_seed = seed.saturating_add(seed_stride);
        env.set_seed(seed);
        let configs = if roster.is_empty() {
            player_configs.clone()
        } else {
            let (a, b) = roster.pair(seed);
            GameSetup {
                players: vec![roster.players[a].clone(), roster.players[b].clone()],
                decklists: player_configs.decklists,
                mana_floats: player_configs.mana_floats,
                mana_payment: player_configs.mana_payment,
            }
        };
        env.prepare_root(configs, policies)?;
        if !isolated {
            return env.open_game().map(|(obs, info)| (Some(obs), info));
        }
        Ok(match isolate_gameplay(env, Env::open_game) {
            Ok((obs, info)) => (Some(obs), info),
            Err(info) => (None, info),
        })
    }
}

/// Separate domain from shuffling and policy RNG; rejection sampling avoids modulo bias.
fn uniform_pair(seed: u64, size: usize) -> (usize, usize) {
    assert!(size > 0);
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x656c656d70616972);
    (rng.gen_range(0..size), rng.gen_range(0..size))
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Mutex};

    use super::{slots::SlotLoadError, ObservationWriteError, SlotState};
    use crate::{
        agent::{
            action::AgentError,
            env::Env,
            observation_encoder::ObservationEncodeError,
            player_policy::PlayerPolicy,
            vector_env::{SlotLoad, VectorEnv},
        },
        flow::setup::FAIL_CONSTRUCTION,
        format,
        infra::profiler::InfoValue,
        state::{
            game_object::PlayerId,
            player::{GameSetup, PlayerConfig},
        },
    };

    fn frame_json(env: &Env) -> InfoValue {
        InfoValue::String(serde_json::to_string(&env.semantic_decision_frame().unwrap()).unwrap())
    }

    fn load_fresh(vector: &mut VectorEnv, slot: usize, setup: Option<GameSetup>) {
        vector
            .load_slots_into(
                &[SlotLoad::Fresh(slot, setup, None, None)],
                |_, _| Ok(()),
                |_, _, _| Ok(()),
            )
            .unwrap();
    }

    #[test]
    fn slot_load_preserves_write_and_result_order() {
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        let requests = [
            SlotLoad::Fresh(1, None, None, None),
            SlotLoad::Fresh(0, None, None, None),
        ];
        let mut visited = Vec::new();
        let loaded = vector
            .load_slots_into(
                &requests,
                |_, _| Ok(()),
                |slot, _, _| {
                    visited.push(slot);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(visited, [1, 0]);
        assert_eq!(
            loaded.iter().map(|(row, _)| row.slot).collect::<Vec<_>>(),
            [1, 0]
        );
    }

    #[test]
    fn slot_load_writer_failure_keeps_every_slot_available_for_retry() {
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        let setup: GameSetup = sample_player_configs().into();
        vector.reset_all(setup.clone()).unwrap();
        vector.step(&[0, 0]).unwrap();
        let games = vector.state_digests(None).unwrap();
        let setups = vector.player_configs.clone();
        let states = vector.slots.clone();
        let seeds = vector.current_game_seeds();
        let next_seeds = vector.next_fresh_seeds().to_vec();

        let mut replacement = setup;
        replacement.players.reverse();
        let requests = [
            SlotLoad::Fresh(1, Some(replacement.clone()), None, None),
            SlotLoad::Fresh(0, Some(replacement.clone()), None, None),
        ];
        let mut admitted = Vec::new();
        let mut written = Vec::new();
        let rejected = vector.load_slots_into(
            &requests,
            |slot, _| {
                admitted.push(slot);
                Ok(())
            },
            |slot, _, _| {
                written.push(slot);
                if slot == 0 {
                    return Err(AgentError("second slot write failed".into()).into());
                }
                Ok(())
            },
        );
        assert!(matches!(
            rejected,
            Err(ObservationWriteError::Buffer(AgentError(message)))
                if message == "second slot write failed"
        ));
        assert_eq!(admitted, [1, 0]);
        assert_eq!(written, [1, 0]);
        assert_eq!(vector.state_digests(None).unwrap(), games);
        assert_eq!(vector.player_configs, setups);
        assert_eq!(vector.slots, states);
        assert_eq!(vector.current_game_seeds(), seeds);
        assert_eq!(vector.next_fresh_seeds(), next_seeds);

        let loaded = vector
            .load_slots_into(&requests, |_, _| Ok(()), |_, _, _| Ok(()))
            .unwrap();
        assert_eq!(
            loaded.iter().map(|(row, _)| row.slot).collect::<Vec<_>>(),
            [1, 0]
        );
        assert_eq!(vector.current_game_seeds(), next_seeds);
        assert_eq!(vector.next_fresh_seeds(), [14, 15]);
        assert_eq!(vector.player_configs, [replacement.clone(), replacement]);
        assert_eq!(
            vector.slots,
            [SlotState::FreshOpening {
                automatic_seed: true
            }; 2]
        );
    }

    #[test]
    fn staged_slot_load_rejection_keeps_every_slot_available_for_retry() {
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        vector.step(&[0, 0]).unwrap();
        let games = vector.state_digests(None).unwrap();
        let states = vector.slots.clone();
        let next_seeds = vector.next_fresh_seeds().to_vec();
        let requests = [
            SlotLoad::Fresh(1, None, None, None),
            SlotLoad::Fresh(0, None, None, None),
        ];
        let admit = |pending: &mut Vec<_>, result: &super::SlotLoadResult, obs: Option<&_>| {
            assert!(obs.is_some());
            pending.push(result.slot);
            Ok(())
        };
        let rejected = vector.load_slots_staged(
            &requests,
            true,
            Vec::new(),
            admit,
            |pending| {
                assert_eq!(pending, [1, 0]);
                Err::<(), _>("could not finalize slot outputs")
            },
            |_| panic!("admission should succeed"),
        );
        assert!(matches!(rejected, Err("could not finalize slot outputs")));
        assert_eq!(vector.state_digests(None).unwrap(), games);
        assert_eq!(vector.slots, states);
        assert_eq!(vector.next_fresh_seeds(), next_seeds);

        let (loaded, admitted) = vector
            .load_slots_staged(
                &requests,
                true,
                Vec::new(),
                admit,
                Ok,
                std::convert::identity,
            )
            .unwrap();
        assert_eq!(admitted, [1, 0]);
        assert_eq!(
            loaded.iter().map(|(row, _)| row.slot).collect::<Vec<_>>(),
            admitted
        );
        assert_eq!(vector.current_game_seeds(), next_seeds);
    }

    #[test]
    fn disabled_profiler_stays_disabled_across_root_replacements() {
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        assert!(!vector.profiler_enabled());

        vector.enable_profiler();
        assert!(vector.envs.iter().all(|env| env.profiler.is_enabled()));
        vector.disable_profiler();

        vector.reset_all(sample_player_configs()).unwrap();
        load_fresh(&mut vector, 0, None);
        assert!(!vector.profiler_enabled());
    }

    #[test]
    fn isolated_construction_error_retains_the_attempted_opening() {
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        let setup: GameSetup = sample_player_configs().into();
        vector.reset_all(setup.clone()).unwrap();
        let mut replacement = setup.clone();
        replacement.players[0].name = "replacement".into();
        let policies = [PlayerPolicy::Random, PlayerPolicy::Agent];
        FAIL_CONSTRUCTION.set(Some(40));
        let info = vector
            .reset_with_writer(
                vec![replacement.clone(), setup.clone()],
                Some(vec![40, 41]),
                Some(vec![policies, [PlayerPolicy::Agent; 2]]),
                true,
                |slot, obs, _| {
                    assert_eq!(obs.is_none(), slot == 0);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(
            info[0]["game_error"],
            InfoValue::String("stalled opening".into())
        );
        assert!(!info[0].contains_key("game_error_seat"));
        assert!(!info[1].contains_key("game_error"));
        assert_eq!(vector.current_agent_indices(), [-1, 0]);
        assert_eq!(vector.current_game_seeds(), [40, 41]);
        assert_eq!(vector.current_player_configs()[0], replacement.players);
        assert_eq!(vector.current_player_policies()[0], policies);

        FAIL_CONSTRUCTION.set(Some(50));
        let (loaded, admitted) = vector
            .load_slots_staged(
                &[
                    SlotLoad::Fresh(0, None, Some(50), Some(policies)),
                    SlotLoad::Fresh(1, None, Some(51), None),
                ],
                true,
                Vec::new(),
                |pending, result, obs| {
                    pending.push((result.slot, obs.is_some()));
                    Ok(())
                },
                Ok,
                std::convert::identity,
            )
            .unwrap();
        assert_eq!(admitted, [(0, false), (1, true)]);
        assert_eq!(loaded[0].0.seed, 50);
        assert!(loaded[0].1.contains_key("game_error"));
        assert!(!loaded[1].1.contains_key("game_error"));
        assert_eq!(vector.current_agent_indices(), [-1, 0]);

        let mut invalid = setup;
        invalid.players[0]
            .deck
            .main
            .insert("Unknown card".into(), 1);
        let rejected = vector.load_slots_staged(
            &[SlotLoad::Fresh(1, Some(invalid), Some(60), None)],
            true,
            (),
            |_, _, _| panic!("invalid deck reached admission"),
            |_| -> Result<(), SlotLoadError> { panic!("invalid deck reached finalization") },
            std::convert::identity,
        );
        assert!(rejected.is_err());
        assert_eq!(vector.current_game_seeds(), [50, 51]);
    }

    #[test]
    fn isolated_heuristic_seats_report_the_failing_chooser() {
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        let setup: GameSetup = sample_player_configs().into();
        // The binding rejects zero; inject a selector error at the native boundary.
        let bad = PlayerPolicy::Heuristic {
            max_actions: Some(0),
        };
        let info = vector
            .reset_with_writer(
                vec![setup.clone(); 2],
                None,
                Some(vec![[bad, PlayerPolicy::Agent], [PlayerPolicy::Agent, bad]]),
                true,
                |slot, obs, terminal| {
                    assert_eq!(obs.is_none(), slot == 0);
                    assert!(!terminal);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(info[0]["game_error_seat"], InfoValue::Int(0));
        assert!(info[1].get("game_error").is_none());
        assert_eq!(vector.current_agent_indices(), [-1, 0]);

        let info = loop {
            let info = vector
                .step_isolated_into(&[0, 0], &[false, true], false, |_, _, _, _, _| Ok(()))
                .unwrap();
            if info[1].contains_key("game_error") {
                break info;
            }
            assert_eq!(vector.current_agent_indices(), [-1, 0]);
        };
        assert_eq!(info[1]["game_error_seat"], InfoValue::Int(1));

        let requests = [
            SlotLoad::Fresh(0, None, None, Some([bad, PlayerPolicy::Agent])),
            SlotLoad::Fresh(1, None, None, None),
        ];
        let (loaded, ()) = vector
            .load_slots_staged(
                &requests,
                true,
                (),
                |_, _, _| Ok(()),
                Ok,
                std::convert::identity,
            )
            .unwrap();
        assert_eq!(loaded[0].0.acting_player, None);
        assert!(!loaded[0].0.terminal);
        assert_eq!(loaded[0].1["game_error_seat"], InfoValue::Int(0));
        assert_eq!(loaded[1].0.acting_player, Some(0));
        assert_eq!(
            vector.current_player_policies()[1],
            [PlayerPolicy::Agent; 2]
        );
    }

    #[test]
    fn deferred_steps_construct_and_encode_only_requested_games() {
        use crate::flow::setup::CONSTRUCTIONS;
        let load = |vector: &mut VectorEnv, request: SlotLoad| {
            vector
                .load_slots_into(
                    &[request],
                    |_, _| Ok(()),
                    |_, _, terminal| {
                        assert!(!terminal);
                        Ok(())
                    },
                )
                .unwrap()
                .pop()
                .unwrap()
                .0
        };
        for isolated in [false, true] {
            let mut vector = VectorEnv::new(1, u64::MAX, true, [PlayerPolicy::Agent; 2]);
            let before = CONSTRUCTIONS.get();
            let players = ["a", "b"]
                .map(|name| PlayerConfig::new(name, BTreeMap::from([("Mountain".into(), 12)])));
            vector.reset_all(players.to_vec()).unwrap();
            let root = vector
                .snapshot_slots(&[true])
                .unwrap()
                .pop()
                .flatten()
                .unwrap();
            let branch = || SlotLoad::Snapshot(0, root.clone(), Default::default());
            load(&mut vector, branch());
            assert_eq!(vector.next_fresh_seeds(), [u64::MAX]);
            let writes = Mutex::new(0);
            let observe = |obs: &crate::agent::observation::Observation, done| {
                *writes.lock().unwrap() += 1;
                assert_eq!(obs.action_space.actions.is_empty(), done);
            };
            for steps in 1..=64 {
                if isolated {
                    vector
                        .step_isolated_into(&[0], &[true], false, |_, obs, _, done, _| {
                            observe(obs, done);
                            Ok(())
                        })
                        .unwrap();
                } else {
                    vector
                        .step_into(&[0], None, |_, obs, _, done, _| {
                            observe(obs, done);
                            Ok(())
                        })
                        .unwrap();
                }
                assert_eq!(*writes.lock().unwrap(), steps);
                if vector.current_agent_indices() == [-1] {
                    break;
                }
            }
            assert_eq!(vector.current_agent_indices(), [-1]);
            load(&mut vector, branch());
            vector
                .step_isolated_into(&[999], &[true], false, |_, _, _, _, _| {
                    panic!("a poisoned slot must not encode a replacement opening")
                })
                .unwrap();
            load(&mut vector, branch());
            assert_eq!(CONSTRUCTIONS.get() - before, 1);
            assert_eq!(
                load(&mut vector, SlotLoad::Fresh(0, None, None, None)).seed,
                u64::MAX
            );
            assert_eq!(CONSTRUCTIONS.get() - before, 2);
        }
    }

    #[test]
    fn decision_observations_keep_chooser_and_active_mask() {
        let mut vector = VectorEnv::new(2, 42, true, [PlayerPolicy::Agent; 2]);
        assert!(vector.decision_observations(&[true, false]).is_err());
        vector.reset_all(sample_player_configs()).unwrap();
        let before = vector.state_digests(None).unwrap();
        let observations = vector.decision_observations(&[true, false]).unwrap();
        assert_eq!(
            observations[0].as_ref().unwrap().agent.player_index,
            i32::try_from(vector.envs[0].current_agent_index().unwrap()).unwrap()
        );
        assert!(observations[1].is_none());
        assert_eq!(vector.state_digests(None).unwrap(), before);
        assert!(vector.decision_observations(&[true]).is_err());
    }

    #[test]
    fn state_digests_match_scalar_and_respect_mask() {
        let players = sample_player_configs();
        let mut vector = VectorEnv::new(2, 42, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(players.clone()).unwrap();
        let mut scalar = Env::new(42, true, false);
        scalar.reset(players).unwrap();
        let before = scalar.state_digest().unwrap();
        assert_eq!(
            vector.state_digests(Some(&[true, false])).unwrap(),
            vec![Some(before.clone()), None]
        );
        assert_eq!(vector.state_digests(None).unwrap()[0], Some(before));
        assert!(vector.state_digests(Some(&[true])).is_err());
    }

    #[test]
    fn fixed_seat_observations_validate_before_writing_and_preserve_control() {
        let mut vector = VectorEnv::new(2, 42, true, [PlayerPolicy::Agent; 2]);
        let mut writes = 0;
        assert!(vector
            .write_observations_for_players(&[Some(0), Some(1)], |_, _| {
                writes += 1;
                Ok(())
            })
            .is_err());
        vector
            .reset_all(vec![
                PlayerConfig::new("a", BTreeMap::from([("Mountain".into(), 20)])),
                PlayerConfig::new("b", BTreeMap::from([("Island".into(), 20)])),
            ])
            .unwrap();
        for _ in 0..2 {
            vector.envs[0].step(0).unwrap(); // Both seats keep.
        }
        for players in [vec![], vec![Some(0)], vec![Some(0), Some(2)]] {
            assert!(vector
                .write_observations_for_players(&players, |_, _| {
                    writes += 1;
                    Ok(())
                })
                .is_err());
        }
        assert_eq!(writes, 0);
        vector.envs[0].scenario_control_player(0, 1);
        assert_eq!(vector.envs[0].current_agent_index(), Some(1));
        // A pending seed belongs to the next reset, not to the game being read.
        vector.envs[1].set_seed(99);
        let before = vector.hand_snapshots(&[0, 1]).unwrap();
        let frames = vector.semantic_decision_frames_json(None).unwrap();
        for players in [[0, 1], [1, 0]] {
            let reads = vector
                .write_observations_for_players(&players.map(Some), |slot, obs| {
                    assert_eq!(
                        obs.to_json(),
                        vector.envs[slot]
                            .observation_for_player(players[slot])
                            .unwrap()
                            .to_json()
                    );
                    assert_eq!(
                        obs.action_space.actions.is_empty(),
                        vector.envs[slot].current_agent_index() != Some(players[slot])
                    );
                    writes += 1;
                    Ok(())
                })
                .unwrap();
            for (read, hand) in reads.iter().zip(vector.hand_snapshots(&players).unwrap()) {
                assert_eq!(read.player, players[read.slot]);
                assert_eq!(
                    (read.game_id, read.seed, read.revision),
                    (hand.game_id, hand.seed, hand.revision)
                );
            }
        }
        assert_eq!(writes, 4);
        assert_eq!(before, vector.hand_snapshots(&[0, 1]).unwrap());
        assert_eq!(frames, vector.semantic_decision_frames_json(None).unwrap());
    }

    #[test]
    fn hand_snapshots_keep_native_seats_when_another_player_chooses() {
        let mut vector = VectorEnv::new(1, 42, true, [PlayerPolicy::Agent; 2]);
        vector
            .reset_all(vec![
                PlayerConfig::new("a", BTreeMap::from([("Mountain".into(), 20)])),
                PlayerConfig::new("b", BTreeMap::from([("Island".into(), 20)])),
            ])
            .unwrap();
        let env = &mut vector.envs[0];
        for _ in 0..2 {
            env.step(0).unwrap(); // Both seats keep.
        }
        let before = [env.hand_snapshot(0).unwrap(), env.hand_snapshot(1).unwrap()];
        env.scenario_control_player(0, 1);
        assert_eq!(env.current_agent_index(), Some(1));
        for (player, previous) in before.iter().enumerate() {
            let scalar = vector.envs[0].hand_snapshot(player).unwrap();
            let batch = vector.hand_snapshots(&[player]).unwrap();
            assert_eq!(batch[0], scalar);
            assert_eq!(scalar.cards, previous.cards);
        }
        assert_eq!(before[0].cards, BTreeMap::from([("Mountain".into(), 7)]));
        assert_eq!(before[1].cards, BTreeMap::from([("Island".into(), 7)]));
    }

    #[test]
    fn hand_snapshots_are_complete_detached_native_seat_snapshots() {
        let players: Vec<_> = ["a", "b"]
            .into_iter()
            .map(|name| PlayerConfig::new(name, BTreeMap::from([("Mountain".into(), 100)])))
            .collect();
        let mut vector = VectorEnv::new(2, 42, true, [PlayerPolicy::Agent; 2]);
        assert!(vector.hand_snapshots(&[0, 1]).is_err());
        vector.reset_all(players).unwrap();
        assert!(vector.hand_snapshots(&[0]).is_err());
        assert!(vector.hand_snapshots(&[0, 2]).is_err());
        vector.envs[0].scenario_clear_hand(1).unwrap();
        vector.envs[1].scenario_clear_hand(0).unwrap();
        for _ in 0..70 {
            vector.envs[1]
                .scenario_force_card_in_hand(0, "Mountain")
                .unwrap();
        }
        let snapshots = vector.hand_snapshots(&[1, 0]).unwrap();
        for (slot, player) in [1, 0].into_iter().enumerate() {
            assert_eq!(
                snapshots[slot],
                vector.envs[slot].hand_snapshot(player).unwrap()
            );
        }
        assert!(snapshots[0].cards.is_empty());
        assert_eq!(
            snapshots[1].cards,
            BTreeMap::from([("Mountain".into(), 70)])
        );
        assert_eq!(snapshots[1].player, 0);
        vector.envs[1].scenario_clear_hand(0).unwrap();
        assert!(vector.hand_snapshots(&[1, 0]).unwrap()[1].cards.is_empty());
        assert_eq!(
            snapshots[1].cards,
            BTreeMap::from([("Mountain".into(), 70)])
        );
    }

    #[test]
    fn hand_snapshots_distinguish_same_seed_resets_reassignment_and_replacement() {
        let mut vector = VectorEnv::new(2, 42, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        let original = vector.hand_snapshots(&[0, 1]).unwrap();
        vector
            .reset_seeds_into(vec![42, 43], |_, _, _, _, _| Ok(()))
            .unwrap();
        let reset = vector.hand_snapshots(&[0, 1]).unwrap();
        for (before, after) in original.iter().zip(&reset) {
            assert_ne!(before.game_id, after.game_id);
            assert_eq!(before.seed, after.seed);
            assert_eq!(before.cards, after.cards);
        }
        load_fresh(&mut vector, 0, Some(sample_player_configs().into()));
        let reassigned = vector.hand_snapshots(&[0, 1]).unwrap();
        assert_ne!(reset[0].game_id, reassigned[0].game_id);
        assert_eq!(reassigned[0].seed, reset[0].seed + 2);
        assert_eq!(reset[1], reassigned[1]);
        load_fresh(&mut vector, 0, None);
        let replaced = vector.hand_snapshots(&[0, 1]).unwrap();
        assert_ne!(reassigned[0].game_id, replaced[0].game_id);
        assert_eq!(reassigned[1], replaced[1]);
    }

    #[test]
    fn exposure_capture_retains_old_seed_before_reset() {
        let players: Vec<_> = ["a", "b"]
            .into_iter()
            .map(|name| PlayerConfig::new(name, BTreeMap::from([("Mountain".into(), 20)])))
            .collect();
        let mut vector = VectorEnv::new(1, 245, true, [PlayerPolicy::Agent; 2]);
        vector.enable_exposure_capture().unwrap();
        vector.reset_all(players.clone()).unwrap();
        vector.step(&[0]).unwrap();
        vector.reset_all(players).unwrap();
        let retained = vector.take_exposure();
        assert_eq!(retained[0].len(), 1);
        let receipt: serde_json::Value = serde_json::from_str(&retained[0][0]).unwrap();
        assert_eq!(receipt["seed"], 245);
        assert_eq!(receipt["trace"]["actions"], serde_json::json!([0]));
        assert_eq!(
            receipt["cards"]["capture"]["exposure"]["choices"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
        assert_ne!(vector.current_game_seeds()[0], 245);
        assert!(vector.take_exposure()[0].is_empty());
    }

    #[test]
    fn first_legal_policy_prefix_keeps_vector_execution_identity() {
        use crate::agent::{
            observation_encoder::{ActionOverflow, ObservationEncoderConfig},
            observation_rows::InputRows,
        };
        let land_names: Vec<String> = format::eligible_cards()
            .filter(|card| card.types.is_land())
            .take(70)
            .map(|card| card.name.clone())
            .collect();
        assert_eq!(land_names.len(), 70);
        let mut deck: BTreeMap<String, usize> =
            land_names.iter().map(|name| (name.clone(), 1)).collect();
        *deck.entry("Mountain".into()).or_insert(0) += 30;
        let players: Vec<_> = ["a", "b"]
            .into_iter()
            .map(|name| PlayerConfig::new(name, deck.clone()))
            .collect();
        let mut vector = VectorEnv::new(1, 213, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(players).unwrap();
        for _ in 0..2 {
            vector.envs[0].step(0).unwrap(); // Both seats keep.
        }
        vector.envs[0].scenario_clear_hand(0).unwrap();
        for name in &land_names {
            vector.envs[0].scenario_force_card_in_hand(0, name).unwrap();
        }
        let observation = vector.envs[0].scenario_refresh().unwrap();
        assert_eq!(observation.action_space.actions.len(), 71);
        let mut config = ObservationEncoderConfig {
            action_overflow: ActionOverflow::FirstLegal,
            ..Default::default()
        };
        config.layout.limits.actions = 64;
        config.layout.limits.cards_per_player = 128;
        let encoded = InputRows::read(&observation, &config).unwrap();
        assert_eq!(encoded.count("actions"), 64);
        assert_eq!(
            vector.current_action_summaries(),
            vec![(71, "Priority".into())]
        );
        let mut scalar = vector.envs[0].fork().unwrap();
        let expected = scalar.step(63).unwrap().0;
        vector
            .step_into(&[63], None, |_, obs, _, _, _| {
                assert_eq!(obs.to_json(), expected.to_json());
                assert_eq!(
                    InputRows::read(obs, &config).unwrap().rows("actions"),
                    InputRows::read(&expected, &config).unwrap().rows("actions")
                );
                Ok(())
            })
            .unwrap();
        assert_eq!(
            vector.envs[0].selected_witness().unwrap(),
            scalar.selected_witness().unwrap()
        );
    }

    #[test]
    fn training_decks_are_admitted_distinct_replayable_and_replaceable() {
        let deck = |name: &str| {
            PlayerConfig::new(name, BTreeMap::from([(name.into(), 12)])).submit_to_world()
        };
        let decks: Vec<_> = ["Plains", "Mountain", "Forest"].map(deck).into();
        let mut vector = VectorEnv::new(2, 17402, true, [PlayerPolicy::Agent; 2]);
        assert!(vector
            .set_training_decks(vec![decks[0].clone(); 2], true)
            .is_err());
        let mut bad = decks.clone();
        bad[0].deck.main = BTreeMap::from([("Black Lotus".into(), 12)]);
        assert!(vector.set_training_decks(bad, true).is_err());
        vector.set_training_decks(decks.clone(), true).unwrap();
        vector.reset_all(decks[..2].to_vec()).unwrap();
        let seeds = vector.current_game_seeds();
        let actual = vector.current_player_configs();
        for (index, players) in actual.iter().enumerate() {
            assert_ne!(players[0].deck.main, players[1].deck.main);
            let mut scalar = Env::new(seeds[index], true, false);
            scalar.reset(players.clone()).unwrap();
            assert_eq!(
                scalar.state_digest().unwrap(),
                vector.envs[index].state_digest().unwrap()
            );
        }
        vector.reset_all(decks[..2].to_vec()).unwrap();
        assert_ne!(seeds, vector.current_game_seeds());
        vector
            .reset_seeds_into(seeds.clone(), |_, _, _, _, _| Ok(()))
            .unwrap();
        assert_eq!(actual, vector.current_player_configs());

        // A later root may use a deck nobody registered before training began.
        // An unadmitted replacement fails before any game and keeps prior decks.
        // A token is never a deck entry, even under its full name (CR 111.4).
        let mut generated = deck("Island");
        generated.deck.main.insert("Cat-Gator".into(), 1);
        let mut invalid = generated.clone();
        invalid.deck.main.insert("Ally Token".into(), 1);
        let error = vector
            .set_training_decks(vec![decks[0].clone(), invalid], true)
            .unwrap_err();
        assert!(format!("{error:?}").contains("Ally Token"), "{error:?}");
        vector
            .reset_seeds_into(seeds.clone(), |_, _, _, _, _| Ok(()))
            .unwrap();
        assert_eq!(actual, vector.current_player_configs());
        let replacement = vec![generated, deck("Swamp")];
        vector
            .set_training_decks(replacement.clone(), true)
            .unwrap();
        assert_eq!(actual, vector.current_player_configs());
        vector
            .reset_seeds_into(seeds, |_, _, _, _, _| Ok(()))
            .unwrap();
        for players in vector.current_player_configs() {
            assert!(players.iter().all(|player| replacement.contains(player)));
        }
        assert!(vector.current_matchup_indices().is_empty());
    }

    #[test]
    fn independent_training_decks_preserve_mirrors_entries_and_seed_recovery() {
        let mut first = PlayerConfig::new("event-a", BTreeMap::from([("Plains".into(), 12)]));
        first.submitted = true;
        let mut second = first.clone();
        second.name = "event-b".into();
        let decks = vec![first.clone(), second];
        let mut vector = VectorEnv::new(2, 21301, true, [PlayerPolicy::Agent; 2]);
        vector.set_training_decks(decks.clone(), false).unwrap();
        vector.reset_all(vec![first.clone(); 2]).unwrap();
        let seeds = vector.current_game_seeds();
        let actual = vector.current_player_configs();
        for (index, players) in actual.iter().enumerate() {
            let (a, b) = super::uniform_pair(seeds[index], decks.len());
            assert_eq!(players, &vec![decks[a].clone(), decks[b].clone()]);
            // Identical content in different events remains in the population.
            assert_eq!(players[0].deck, players[1].deck);
        }
        vector.reset_all(vec![first.clone(); 2]).unwrap();
        vector
            .reset_seeds_into(seeds, |_, _, _, _, _| Ok(()))
            .unwrap();
        assert_eq!(actual, vector.current_player_configs());
        assert!(vector.current_matchup_indices().is_empty());
        vector
            .set_training_decks(vec![first.clone()], false)
            .unwrap();
        vector.reset_all(vec![first.clone(); 2]).unwrap();
        assert!(vector
            .current_player_configs()
            .iter()
            .all(|pair| pair == &vec![first.clone(); 2]));
    }

    #[test]
    fn group_balanced_pairs_draw_each_seat_then_each_entry_independently() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        // One entry in the first group, three in the second. Every group
        // pairing has mass 1/4; each second-group entry has seat mass 1/6.
        let mut deck = PlayerConfig::new("trophy", BTreeMap::from([("Plains".into(), 12)]));
        deck.submitted = true;
        let mut vector = VectorEnv::new(1, 21301, true, [PlayerPolicy::Agent; 2]);
        vector
            .set_training_decks_with_groups(vec![deck; 4], false, &[1, 3], &[], 0.0)
            .unwrap();
        let roster = &vector.uniform_roster;
        let mut pairs = [[0; 2]; 2];
        let mut entries = [[0; 4]; 2];
        for seed in 0..4096 {
            let (a, b) = roster.pair(seed);
            let mut legacy = ChaCha8Rng::seed_from_u64(seed ^ 0x67726f7570706169);
            let mut legacy_seat = || match legacy.gen_range(0..2usize) {
                0 => legacy.gen_range(0..1usize),
                _ => legacy.gen_range(1..4usize),
            };
            assert_eq!((a, b), (legacy_seat(), legacy_seat()));
            pairs[usize::from(a != 0)][usize::from(b != 0)] += 1;
            entries[0][a] += 1;
            entries[1][b] += 1;
        }
        for count in pairs.into_iter().flatten() {
            assert!((900..1150).contains(&count));
        }
        for seat in entries {
            for count in &seat[1..] {
                assert!((580..790).contains(count));
            }
        }
    }

    #[test]
    fn weighted_pairs_keep_both_marginals_and_control_group_correlation() {
        let deck =
            PlayerConfig::new("trophy", BTreeMap::from([("Plains".into(), 12)])).submit_to_world();
        let mut vector = VectorEnv::new(1, 21301, true, [PlayerPolicy::Agent; 2]);
        for (prob, cross_bounds) in [(0.0, 1400..1670), (0.5, 650..875), (1.0, 0..1)] {
            vector
                .set_training_decks_with_groups(
                    vec![deck.clone(); 4],
                    false,
                    &[1, 2, 1],
                    &[3.0, 1.0, 0.0],
                    prob,
                )
                .unwrap();
            let mut first_group = [0; 2];
            let mut middle = 0;
            let mut cross = 0;
            for seed in 0..4096 {
                let (a, b) = vector.uniform_roster.pair(seed);
                assert!(a < 3 && b < 3);
                first_group[0] += usize::from(a == 0);
                first_group[1] += usize::from(b == 0);
                middle += usize::from(a == 1);
                cross += usize::from((a == 0) != (b == 0));
            }
            assert!(first_group.iter().all(|n| (2930..3220).contains(n)));
            assert!((425..600).contains(&middle));
            assert!(cross_bounds.contains(&cross), "prob={prob}, cross={cross}");
        }
    }

    fn sample_player_configs() -> Vec<PlayerConfig> {
        vec![
            PlayerConfig::new(
                "Hero",
                BTreeMap::from([
                    ("Mountain".to_string(), 12usize),
                    ("Forest".to_string(), 12usize),
                    ("Llanowar Elves".to_string(), 18usize),
                    ("Gray Ogre".to_string(), 18usize),
                ]),
            ),
            PlayerConfig::new(
                "Villain",
                BTreeMap::from([
                    ("Mountain".to_string(), 12usize),
                    ("Forest".to_string(), 12usize),
                    ("Llanowar Elves".to_string(), 18usize),
                    ("Gray Ogre".to_string(), 18usize),
                ]),
            ),
        ]
    }

    fn elemental_roster() -> Vec<PlayerConfig> {
        let setup = crate::cards::setups::authored_setup("optional_payments").unwrap();
        setup
            .decks
            .iter()
            .map(|d| setup.player_config(&d.key, &d.key).unwrap())
            .collect()
    }

    #[test]
    fn uniform_roots_cover_all_pairs_and_seats_with_exact_setups() {
        use std::collections::BTreeSet;
        let roster = elemental_roster();
        let mut reached = [BTreeSet::new(), BTreeSet::new()];
        let mut vector = VectorEnv::new(2, 174, true, [PlayerPolicy::Agent; 2]);
        let mut bad = roster.clone();
        bad[0].deck.sideboard.clear();
        assert!(vector.set_uniform_roster(bad).is_err());
        assert!(vector.set_uniform_roster(roster[..9].to_vec()).is_err());
        vector.set_uniform_roster(roster.clone()).unwrap();
        vector.reset_all(roster[..2].to_vec()).unwrap();
        for seed in 0..2000_u64 {
            let seeds = vec![seed * 2, seed * 2 + 1];
            let observed = Mutex::new(vec![String::new(); 2]);
            vector
                .reset_seeds_into(seeds.clone(), |index, obs, _, _, _| {
                    observed.lock().unwrap()[index] = format!("{obs:?}");
                    Ok(())
                })
                .unwrap();
            for (seat, pair) in vector.current_matchup_indices().into_iter().enumerate() {
                reached[seat].insert(pair);
                if seed < 100 {
                    let mut scalar = Env::new(seeds[seat], true, false);
                    let obs = scalar
                        .reset(vec![roster[pair.0].clone(), roster[pair.1].clone()])
                        .unwrap()
                        .0;
                    assert_eq!(format!("{obs:?}"), observed.lock().unwrap()[seat]);
                }
            }
        }
        assert_eq!(reached[0].len(), 100);
        assert_eq!(reached[1].len(), 100);
        assert!(vector.set_uniform_roster(roster.clone()).is_err());
        // Real terminal resets must select the next setup, not just report its index.
        let mut scalar: Vec<_> = vector
            .current_game_seeds()
            .iter()
            .zip(vector.current_matchup_indices())
            .map(|(seed, (a, b))| {
                let mut env = Env::new(*seed, true, false);
                env.reset(vec![roster[a].clone(), roster[b].clone()])
                    .unwrap();
                env
            })
            .collect();
        let mut terminals = 0;
        let mut changed = 0;
        for _ in 0..1200 {
            let previous = vector.current_matchup_indices();
            let results = vector.step(&[0, 0]).unwrap();
            for (slot, result) in results.iter().enumerate() {
                if result.terminated || result.truncated {
                    load_fresh(&mut vector, slot, None);
                }
            }
            let pairs = vector.current_matchup_indices();
            for index in 0..2 {
                let (obs, _, done, trunc, _) = scalar[index].step(0).unwrap();
                assert_eq!(format!("{:?}", results[index].obs), format!("{obs:?}"));
                if done || trunc {
                    terminals += 1;
                    changed += usize::from(previous[index] != pairs[index]);
                    scalar[index].set_seed(vector.current_game_seeds()[index]);
                    let (a, b) = pairs[index];
                    scalar[index]
                        .reset(vec![roster[a].clone(), roster[b].clone()])
                        .unwrap();
                }
            }
        }
        assert!(terminals > 0 && changed > 0);
    }

    #[test]
    fn fresh_load_preserves_recording_sinks_after_rejected_setup() {
        let mut vector = VectorEnv::new(1, 23, true, [PlayerPolicy::Agent; 2]);
        vector.enable_statistics().unwrap();
        vector.enable_exposure_capture().unwrap();
        vector.reset_all(sample_player_configs()).unwrap();
        let generation = vector.current_game_generations();
        assert!(vector
            .load_slots_into(
                &[SlotLoad::Fresh(
                    0,
                    Some(sample_player_configs().into()),
                    None,
                    None,
                )],
                |_, _| Err(AgentError("injected admission".into()).into()),
                |_, _, _| Ok(())
            )
            .is_err());
        assert_eq!(vector.current_game_generations(), generation);
        assert!(vector.take_exposure()[0].is_empty());
        assert!(vector.take_statistics().is_empty());
        load_fresh(&mut vector, 0, Some(sample_player_configs().into()));
        assert_eq!(vector.take_exposure()[0].len(), 1);
        let summaries = vector.take_statistics();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].generation, generation[0]);
        assert!(!summaries[0].terminal);
        assert!(vector.statistics()[0].is_some());
        vector.step(&[0]).unwrap();
        vector.reset_all(sample_player_configs()).unwrap();
        let receipt: serde_json::Value =
            serde_json::from_str(&vector.take_exposure()[0][0]).unwrap();
        assert_eq!(receipt["trace"]["actions"], serde_json::json!([0]));
    }

    #[test]
    fn fresh_setups_commit_only_after_admission_and_persist_on_the_slot() {
        let mut vector = VectorEnv::new(3, 23, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        vector.step(&[0; 3]).unwrap();
        let original = vector.player_configs.clone();
        let seeds = vector.current_game_seeds();
        let next = vector.next_seeds.clone();
        let mut swapped = sample_player_configs();
        swapped.reverse();
        let replacement = SlotLoad::Fresh(0, Some(swapped.clone().into()), None, None);
        let mut invalid = sample_player_configs();
        invalid[0].deck.main.insert("Not A Real Card".into(), 1);
        for bad in [invalid, vec![]] {
            assert!(vector
                .load_slots_into(
                    &[
                        replacement.clone(),
                        SlotLoad::Fresh(2, Some(bad.into()), None, None)
                    ],
                    |_, _| Ok(()),
                    |_, _, _| panic!("failed admission wrote a row")
                )
                .is_err());
        }
        assert_eq!(vector.player_configs, original);
        assert_eq!(vector.current_game_seeds(), seeds);
        assert_eq!(vector.next_seeds, next);
        load_fresh(&mut vector, 0, Some(swapped.clone().into()));
        assert_eq!(vector.current_game_seeds(), [26, 24, 25]);
        load_fresh(&mut vector, 0, None);
        assert_eq!(vector.current_game_seeds(), [29, 24, 25]);
        assert_eq!(vector.current_player_configs()[0], swapped);
    }

    #[test]
    fn fresh_load_with_explicit_seed_matches_scalar_deal() {
        let players = sample_player_configs();
        let mut vector = VectorEnv::new(2, 10, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(players.clone()).unwrap();
        let mut swapped = players.clone();
        swapped.reverse();
        let explicit_seed = 987654321u64;
        let loaded = vector
            .load_slots_into(
                &[SlotLoad::Fresh(
                    1,
                    Some(swapped.clone().into()),
                    Some(explicit_seed),
                    None,
                )],
                |_, _| Ok(()),
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(loaded[0].0.seed, explicit_seed);
        assert_eq!(vector.current_game_seeds(), [10, explicit_seed]);
        assert_eq!(vector.next_fresh_seeds(), [12, 13]);
        let mut scalar = Env::new(explicit_seed, true, false);
        scalar.reset(swapped).unwrap();
        assert_eq!(
            vector.state_digests(Some(&[false, true])).unwrap()[1],
            Some(scalar.state_digest().unwrap())
        );
        let snapshot = vector.envs[1].snapshot().unwrap();
        vector
            .load_slots_into(
                &[SlotLoad::Snapshot(1, snapshot.into(), Default::default())],
                |_, _| Ok(()),
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(vector.next_fresh_seeds(), [12, 13]);
        load_fresh(&mut vector, 1, None);
        assert_eq!(vector.current_game_seeds(), [10, 13]);
        assert_eq!(vector.next_fresh_seeds(), [12, 15]);
    }

    #[test]
    fn packed_steps_match_scalar_events_seats_and_terminal() {
        use crate::agent::{
            observation_encoder::ObservationEncoderConfig,
            observation_layout::configured_arrays,
            observation_rows::{PackedRows, ProjectedRows},
        };

        let config = ObservationEncoderConfig::default();
        let arrays = configured_arrays(&config.layout).unwrap();
        for policies in [
            [PlayerPolicy::Agent; 2],
            [
                PlayerPolicy::Heuristic { max_actions: None },
                PlayerPolicy::Agent,
            ],
        ] {
            for isolated in [false, true] {
                let mut vector = VectorEnv::new(1, 7, true, policies);
                let mut scalar = Env::new(7, true, false).with_player_policies(policies);
                let setup = ["a", "b"]
                    .map(|name| PlayerConfig::new(name, BTreeMap::from([("Mountain".into(), 12)])));
                if isolated {
                    vector.enable_decision_events();
                }
                vector.reset_all(setup.to_vec()).unwrap();
                scalar.reset(setup.to_vec()).unwrap();
                let mut seats = [false; 2];
                let mut saw_events = false;
                let mut ended = false;
                for _ in 0..64 {
                    let (obs, reward, done, cut, _) = scalar.step(0).unwrap();
                    seats[obs.agent.player_index as usize] = true;
                    let mut expected = PackedRows::new(&arrays);
                    expected.append(&obs, &config).unwrap();
                    saw_events |= !expected.table("events").values.is_empty();
                    let write = |slot, projected: ProjectedRows, r, d, c| {
                        assert_eq!((slot, r, d, c), (0, reward, done, cut));
                        let mut actual = PackedRows::new(&arrays);
                        projected.append_to(&mut actual, &config)?;
                        for (name, table) in expected.tables() {
                            assert_eq!(actual.table(name).offsets, table.offsets, "{name}");
                            assert_eq!(actual.table(name).values, table.values, "{name}");
                        }
                        Ok(())
                    };
                    let infos = if isolated {
                        vector
                            .step_isolated_packed(&[0], &[true], false, write)
                            .unwrap()
                    } else {
                        vector.step_packed(&[0], None, write).unwrap().0
                    };
                    assert!(!infos[0].contains_key("game_error"));
                    if isolated {
                        assert_eq!(
                            vector.envs[0].decision_observation().unwrap().recent_events,
                            obs.recent_events
                        );
                    }
                    if done {
                        ended = true;
                        break;
                    }
                }
                assert!(ended && saw_events);
                if policies == [PlayerPolicy::Agent; 2] {
                    assert_eq!(seats, [true; 2]);
                }
            }
        }
    }

    #[test]
    fn decision_events_survive_fresh_replacement_and_step() {
        let mut vector = VectorEnv::new(1, 42, true, [PlayerPolicy::Agent; 2]);
        vector.enable_decision_events();
        vector.reset_all(sample_player_configs()).unwrap();
        load_fresh(&mut vector, 0, None);
        let mut saw_events = false;
        for _ in 0..8 {
            let steps = vector.step(&[0]).unwrap();
            let expected = &steps[0].obs;
            let observed = vector.decision_observations(&[true]).unwrap();
            assert_eq!(
                observed[0].as_ref().unwrap().recent_events,
                expected.recent_events
            );
            saw_events |= !expected.recent_events.is_empty();
        }
        assert!(saw_events);
    }

    #[test]
    fn reset_all_and_step_batch() {
        let mut env = VectorEnv::new(3, 7, true, [PlayerPolicy::Agent; 2]);
        let reset = env
            .reset_all(sample_player_configs())
            .expect("reset_all should succeed");
        assert_eq!(reset.len(), 3);

        let stepped = env.step(&[0, 0, 0]).expect("step should succeed");
        assert_eq!(stepped.len(), 3);
    }

    #[test]
    fn isolated_panic_after_gameplay_recovers_only_the_attempted_frame() {
        use crate::agent::env::{FRAME_PROJECTIONS, PANIC_AFTER_GAME_STEP};

        let policies = [PlayerPolicy::Agent, PlayerPolicy::Random];
        let mut vector = VectorEnv::new(2, 37, true, policies);
        vector.reset_all(sample_player_configs()).unwrap();
        let mut oracle = Env::new(37, true, false).with_player_policies(policies);
        oracle.reset(sample_player_configs()).unwrap();
        for _ in 0..4 {
            vector
                .step_isolated_into(&[0; 2], &[true; 2], false, |_, _, _, _, _| Ok(()))
                .unwrap();
            oracle.step(0).unwrap();
        }
        assert_eq!(FRAME_PROJECTIONS.get(), 0);
        let expected = frame_json(&oracle);
        PANIC_AFTER_GAME_STEP.set(true);
        let info = vector
            .step_isolated_into(&[0; 2], &[true; 2], false, |slot, _, _, _, _| {
                assert_eq!(slot, 1);
                Ok(())
            })
            .unwrap();
        assert_eq!(
            info[0]["game_error_class"],
            InfoValue::String("NativePanic".into())
        );
        assert_eq!(info[0]["game_error_frame"], expected);
        assert_ne!(
            vector.envs[0].state_digest().unwrap(),
            oracle.state_digest().unwrap()
        );
        assert_eq!(FRAME_PROJECTIONS.get(), 2);
    }

    #[test]
    fn snapshot_slot_recovers_object_candidates_after_a_committed_suffix() {
        use crate::agent::env::RestoreOptions;

        let mut source = Env::new(7, true, false);
        source
            .reset(
                ["a", "b"]
                    .map(|name| {
                        PlayerConfig::new(
                            name,
                            BTreeMap::from([
                                ("Mountain".into(), 20),
                                ("Lightning Bolt".into(), 10),
                                ("Gray Ogre".into(), 10),
                            ]),
                        )
                    })
                    .to_vec(),
            )
            .unwrap();
        let game = source.fixture_game_mut();
        game.keep_opening_hands();
        for seat in [PlayerId(0), PlayerId(1)] {
            game.scenario_clear_hand(seat);
            game.scenario_force_card_in_hand(seat, "Lightning Bolt")
                .unwrap();
            game.scenario_force_battlefield(seat, "Mountain", true)
                .unwrap();
            game.scenario_force_battlefield(seat, "Gray Ogre", true)
                .unwrap();
        }
        game.scenario_refresh_priority().unwrap();
        let issued = source.semantic_decision_frame().unwrap();
        assert!(!issued.object_candidates.is_empty());
        let root = std::sync::Arc::new(source.snapshot().unwrap());
        let options = RestoreOptions::exact(Some(81));
        let mut oracle = root.restore(options.clone()).unwrap();
        let mut vector = VectorEnv::new(1, 71, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        vector
            .load_slots_into(
                &[SlotLoad::Snapshot(0, root, options)],
                |_, _| Ok(()),
                |_, _, _| Ok(()),
            )
            .unwrap();
        let pass = issued
            .offers
            .iter()
            .find(|offer| offer.verb == crate::agent::decision_surface::DecisionVerb::PassPriority)
            .unwrap()
            .id
            .0 as i64;
        oracle.step(pass).unwrap();
        vector.step(&[pass]).unwrap();
        let expected = oracle.semantic_decision_frame().unwrap();
        assert!(!expected.object_candidates.is_empty());
        assert_ne!(expected.fingerprint, issued.fingerprint);
        let info = vector
            .step_isolated_into(&[0], &[true], true, |_, _, _, _, _| {
                Err(ObservationEncodeError::Capacity {
                    field: "facts",
                    capacity: 2,
                    actual: 3,
                }
                .into())
            })
            .unwrap();
        assert_eq!(
            info[0]["game_error_frame"],
            InfoValue::String(serde_json::to_string(&expected).unwrap())
        );
    }

    #[test]
    fn isolated_encoding_recovers_only_opted_in_capacity_errors() {
        for recover in [false, true] {
            for kind in 0..3 {
                let mut vector = VectorEnv::new(3, 7, true, [PlayerPolicy::Agent; 2]);
                vector.reset_all(sample_player_configs()).unwrap();
                let mut control = VectorEnv::new(3, 7, true, [PlayerPolicy::Agent; 2]);
                control.reset_all(sample_player_configs()).unwrap();
                let result = vector.step_isolated_packed(
                    &[0; 3],
                    &[true; 3],
                    recover,
                    |index, _, _, _, _| {
                        if index != 1 {
                            return Ok(());
                        }
                        Err(match kind {
                            0 => ObservationEncodeError::Capacity {
                                field: "agent_permanents",
                                capacity: 40,
                                actual: 41,
                            }
                            .into(),
                            1 => ObservationEncodeError::InvalidShared("missing source").into(),
                            _ => AgentError("invalid buffer pointer".into()).into(),
                        })
                    },
                );
                if !recover || kind != 0 {
                    assert!(result.is_err());
                    continue;
                }
                let info = result.unwrap();
                assert!(
                    matches!(info[1].get("game_error_kind"), Some(InfoValue::String(kind)) if kind == "resource_limit")
                );
                assert_eq!(info[1]["game_error_frame"], frame_json(&control.envs[1]));
                assert!(!info[0].contains_key("game_error"));
                assert!(!info[2].contains_key("game_error"));
                control.step(&[0; 3]).unwrap();
                load_fresh(&mut vector, 1, None);
                assert_eq!(vector.current_game_seeds(), vec![7, 11, 9]);
                for index in [0, 2] {
                    assert_eq!(
                        vector.envs[index].state_digest().unwrap(),
                        control.envs[index].state_digest().unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn isolated_encoding_recovers_capacity_error_on_terminal_step() {
        let mut vector = VectorEnv::new(1, 7, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        let mut oracle = Env::new(7, true, false);
        oracle.reset(sample_player_configs()).unwrap();
        // A loaded journal already includes the action forced during restore.
        oracle.step(0).unwrap();
        let root = std::sync::Arc::new(oracle.snapshot().unwrap());
        let options = crate::agent::env::RestoreOptions {
            forced_first_action: Some(0),
            ..Default::default()
        };
        vector
            .load_slots_into(
                &[SlotLoad::Snapshot(0, root, options)],
                |_, _| Ok(()),
                |_, _, _| Ok(()),
            )
            .unwrap();
        oracle.step(0).unwrap();
        for _ in 0..500 {
            let expected = frame_json(&oracle);
            let (_, _, terminal, _, _) = oracle.step(0).unwrap();
            let infos = vector
                .step_isolated_into(
                    &[0],
                    &[true],
                    true,
                    |_index, _obs, _reward, terminated, truncated| {
                        if terminated || truncated {
                            Err(ObservationEncodeError::Capacity {
                                field: "damage relations",
                                capacity: 64,
                                actual: 65,
                            }
                            .into())
                        } else {
                            Ok(())
                        }
                    },
                )
                .unwrap();
            if terminal {
                assert_eq!(
                    infos[0]["game_error_class"],
                    InfoValue::String("ObservationCapacity".into())
                );
                assert_eq!(infos[0]["game_error_frame"], expected);
                assert_eq!(vector.slots[0], SlotState::Poisoned);
                load_fresh(&mut vector, 0, None);
                assert_ne!(vector.slots[0], SlotState::Poisoned);
                return;
            }
            assert!(!infos[0].contains_key("game_error"));
        }
        panic!("expected to reach a terminal step");
    }

    #[test]
    fn empty_non_terminal_action_space_is_a_slot_error() {
        use crate::flow::decision::{Decision, ManaProduction};

        for skip_trivial in [false, true] {
            let prepared_vector = || {
                let mut vector = VectorEnv::new(2, 7, skip_trivial, [PlayerPolicy::Agent; 2]);
                vector.reset_all(sample_player_configs()).unwrap();
                // Advance to the second keep, which will enter the malformed mana decision.
                vector.step(&[0, 0]).unwrap();
                vector.envs[0]
                    .fixture_game_mut()
                    .suspend_rule_decision(Decision::ManaChoice {
                        player: PlayerId(0),
                        choices: Vec::new(),
                        production: ManaProduction::Output {
                            source: None,
                            tapped: None,
                            then: vec![],
                        },
                        resume: None,
                    });
                vector
            };

            let expected = "empty non-terminal action space: Modal";
            let mut strict = prepared_vector();
            let pre_step_frame = frame_json(&strict.envs[0]);
            let error = strict
                .step_into(&[0, 0], None, |_, _, _, _, _| {
                    panic!("strict step must return the first slot error")
                })
                .unwrap_err();
            assert!(error.0.starts_with(expected), "{error}");
            assert!(!strict.envs[0].is_game_over());

            let mut isolated = prepared_vector();
            let writes = Mutex::new(Vec::new());
            let outcomes = isolated
                .step_isolated_into(&[0, 0], &[true; 2], false, |slot, obs, _, done, _| {
                    writes.lock().unwrap().push(slot);
                    assert!(!done);
                    assert!(!obs.action_space.actions.is_empty());
                    Ok(())
                })
                .unwrap();
            assert_eq!(*writes.lock().unwrap(), [1]);
            assert_eq!(outcomes[0]["game_error_frame"], pre_step_frame);
            assert_eq!(
                outcomes[0]["game_error_class"],
                InfoValue::String("AgentError".into())
            );
            assert!(matches!(
                &outcomes[0]["game_error"],
                InfoValue::String(message) if message.starts_with(expected)
            ));
            assert!(!outcomes[1].contains_key("game_error"));
            assert_eq!(
                isolated.slots,
                [super::SlotState::Poisoned, super::SlotState::Playing]
            );
        }
    }

    #[test]
    fn restored_manual_mana_payment_matches_scalar_while_sibling_advances() {
        use crate::agent::action::Action;

        let seed = 7;
        let configs = vec![
            PlayerConfig::new(
                "payer",
                BTreeMap::from([
                    ("Island".into(), 36),
                    ("Sokka, Bold Boomeranger".into(), 1),
                    ("Tarnished Citadel".into(), 1),
                    ("Airship Engine Room".into(), 1),
                    ("Heartbeat of Spring".into(), 1),
                ]),
            ),
            PlayerConfig::new("opponent", BTreeMap::from([("Forest".into(), 40)])),
        ];
        let mut payer = Env::new(seed, true, false);
        payer.reset(configs.clone()).unwrap();
        let game = payer.fixture_game_mut();
        game.keep_opening_hands();
        let player = game.active_player();
        assert_eq!(player, PlayerId(0));
        game.scenario_clear_hand(player);
        game.scenario_force_card_in_hand(player, "Sokka, Bold Boomeranger")
            .unwrap();
        let citadel = game
            .scenario_force_battlefield(player, "Tarnished Citadel", true)
            .unwrap();
        for card in ["Airship Engine Room", "Heartbeat of Spring"] {
            game.scenario_force_battlefield(player, card, true).unwrap();
        }
        game.scenario_set_life(player, 2);
        game.scenario_refresh_priority().unwrap();
        let cast = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(|action| matches!(action, Action::CastSpell { .. }))
            .expect("Sokka is castable with the two lands");
        let (_, _, done, _, _) = payer.step(cast as i64).unwrap();
        assert!(!done);

        let mut vector = VectorEnv::new(2, seed, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(configs.clone()).unwrap();
        let mut sibling = Env::new(seed + 1, true, false);
        sibling.reset(configs).unwrap();
        vector
            .load_slots_into(
                &[SlotLoad::Snapshot(
                    0,
                    payer.snapshot().unwrap().into(),
                    Default::default(),
                )],
                |_, _| Ok(()),
                |_, _, _| Ok(()),
            )
            .unwrap();
        assert_eq!(
            vector.state_digests(None).unwrap(),
            [
                Some(payer.state_digest().unwrap()),
                Some(sibling.state_digest().unwrap())
            ]
        );

        for action in [
            Action::ActivateAbility {
                player,
                permanent: citadel,
                ability_index: 0,
            },
            Action::ChooseMode { player, mode: 1 }, // Produce blue.
        ] {
            let index = payer
                .fixture_game_mut()
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|offer| *offer == action)
                .unwrap_or_else(|| panic!("missing payment action: {action:?}"));
            let actions = [index as i64, 0];
            let rows = Mutex::new(Vec::new());
            let info = vector
                .step_isolated_into(
                    &actions,
                    &[true; 2],
                    false,
                    |slot, obs, reward, done, truncated| {
                        rows.lock()
                            .unwrap()
                            .push((slot, obs.to_json(), reward, done, truncated));
                        Ok(())
                    },
                )
                .unwrap();
            assert!(info.iter().all(|info| !info.contains_key("game_error")));
            let (obs, reward, done, truncated, _) = payer.step(actions[0]).unwrap();
            let (next, next_reward, next_done, next_truncated, _) =
                sibling.step(actions[1]).unwrap();
            assert_eq!(
                rows.into_inner().unwrap(),
                [
                    (0, obs.to_json(), reward, done, truncated),
                    (1, next.to_json(), next_reward, next_done, next_truncated),
                ]
            );
            assert_eq!(
                vector.state_digests(None).unwrap(),
                [
                    Some(payer.state_digest().unwrap()),
                    Some(sibling.state_digest().unwrap())
                ]
            );
            assert_eq!(obs.agent.life, -1);
            if matches!(action, Action::ActivateAbility { .. }) {
                assert!(!done);
                assert_eq!(obs.action_space.actions.len(), 2); // Blue or red.
            } else {
                assert!(done);
                assert_eq!(obs.stack_objects.len(), 1);
                assert_eq!(payer.winner_index(), Some(1));
            }
        }
    }

    #[test]
    fn isolated_failure_preserves_successful_streams_and_seed_stride() {
        let mut vector = VectorEnv::new(3, 7, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        let mut control = VectorEnv::new(3, 7, true, [PlayerPolicy::Agent; 2]);
        control.reset_all(sample_player_configs()).unwrap();
        let rows = Mutex::new(Vec::new());
        let outcomes = vector
            .step_isolated_into(&[0, -1, 0], &[true; 3], false, |index, _, _, _, _| {
                rows.lock().unwrap().push(index);
                Ok(())
            })
            .unwrap();
        assert_eq!(*rows.lock().unwrap(), vec![0, 2]);
        assert!(!outcomes[0].contains_key("game_error"));
        assert!(outcomes[1].contains_key("game_error_frame"));
        assert!(!outcomes[2].contains_key("game_error"));
        control
            .step_into(&[0, 0, 0], Some(&[true, false, true]), |_, _, _, _, _| {
                Ok(())
            })
            .unwrap();
        for index in [0, 2] {
            assert_eq!(
                vector.envs[index].state_digest().unwrap(),
                control.envs[index].state_digest().unwrap()
            );
        }
        load_fresh(&mut vector, 1, None);
        assert_eq!(vector.current_game_seeds(), vec![7, 11, 9]);
        for index in [0, 2] {
            assert_eq!(
                vector.envs[index].state_digest().unwrap(),
                control.envs[index].state_digest().unwrap()
            );
        }
    }

    #[test]
    fn reset_skips_to_hero_turn_with_random_policy() {
        let mut env = VectorEnv::new(1, 11, true, [PlayerPolicy::Agent, PlayerPolicy::Random]);
        let reset = env
            .reset_all(sample_player_configs())
            .expect("reset_all should succeed");
        assert_eq!(reset[0].0.agent.player_index, 0);
    }

    #[test]
    fn terminal_step_parks_the_finished_game() {
        let mut env = VectorEnv::new(1, 23, true, [PlayerPolicy::Agent, PlayerPolicy::Random]);
        env.reset_all(sample_player_configs())
            .expect("reset_all should succeed");

        let mut found_terminal = false;
        for _ in 0..4000 {
            let results = env.step(&[0]).expect("step should succeed");
            let result = &results[0];
            assert_eq!(result.obs.agent.player_index, 0);
            if result.terminated {
                found_terminal = true;
                assert!(result.obs.game_over);
                assert_eq!(env.current_agent_indices(), [-1]);
                assert_eq!(env.next_fresh_seeds(), [24]);
                assert!(env.step(&[0]).unwrap_err().0.contains("Terminal slot 0"));
                break;
            }
        }

        assert!(found_terminal, "expected at least one terminal transition");
    }

    #[test]
    fn step_into_and_reset_all_into() {
        let mut env = VectorEnv::new(3, 31, true, [PlayerPolicy::Agent, PlayerPolicy::Random]);

        let reset_infos = env
            .reset_all_into(
                sample_player_configs(),
                |_, obs, reward, terminated, truncated| {
                    assert_eq!(obs.agent.player_index, 0);
                    assert_eq!(reward, 0.0);
                    assert!(!terminated);
                    assert!(!truncated);
                    Ok(())
                },
            )
            .expect("reset_all_into should succeed");
        assert_eq!(reset_infos.len(), 3);

        let step_infos = env
            .step_into(&[0, 0, 0], None, |_, _, _, _, _| Ok(()))
            .expect("step_into should succeed");
        assert_eq!(step_infos.len(), 3);
    }

    #[test]
    fn masked_step_preserves_paused_stream_and_ignores_its_action() {
        let mut paused = VectorEnv::new(2, 99, true, [PlayerPolicy::Agent; 2])
            .with_threads(2)
            .unwrap();
        let mut control = VectorEnv::new(2, 99, true, [PlayerPolicy::Agent; 2]);
        paused.reset_all(sample_player_configs()).unwrap();
        control.reset_all(sample_player_configs()).unwrap();
        let infos = paused
            .step_into(&[-999, 0], Some(&[false, true]), |index, _, _, _, _| {
                assert_eq!(index, 1);
                Ok(())
            })
            .unwrap();
        assert_eq!(infos.len(), 2);
        assert!(infos[0].is_empty());
        let infos = paused
            .step_into(&[-999, -999], Some(&[false; 2]), |_, _, _, _, _| {
                panic!("no rows should be written");
            })
            .unwrap();
        assert_eq!(infos.len(), 2);
        assert!(infos.iter().all(|info| info.is_empty()));
        let actual = paused.step(&[0, 0]).unwrap();
        let expected = control.step(&[0, 0]).unwrap();
        assert_eq!(
            format!("{:?}", actual[0].obs),
            format!("{:?}", expected[0].obs)
        );
        assert!(paused
            .step_into(&[0, 0], Some(&[true]), |_, _, _, _, _| Ok(()))
            .is_err());
    }

    #[test]
    fn restored_game_seeds_preserve_fresh_seed_stride() {
        let mut vector = VectorEnv::new(2, 1, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(sample_player_configs()).unwrap();
        let mut seeds = [33_u64, 71_u64];
        vector
            .reset_seeds_into(seeds.to_vec(), |_, _, _, _, _| Ok(()))
            .unwrap();
        let mut scalar = seeds.map(|seed| Env::new(seed, true, false));
        for env in &mut scalar {
            env.reset(sample_player_configs()).unwrap();
        }
        let mut terminals = 0;
        for _ in 0..1000 {
            let actual = vector.step(&[0, 0]).unwrap();
            for index in 0..2 {
                let (obs, _, done, truncated, _) = scalar[index].step(0).unwrap();
                assert_eq!(format!("{:?}", actual[index].obs), format!("{obs:?}"));
                if done || truncated {
                    terminals += 1;
                    seeds[index] += 2;
                    scalar[index].set_seed(seeds[index]);
                    scalar[index].reset(sample_player_configs()).unwrap();
                    load_fresh(&mut vector, index, None);
                }
            }
            assert_eq!(vector.current_game_seeds(), seeds);
        }
        assert!(terminals > 0);
    }

    #[test]
    fn vector_error_retains_exact_scalar_replay_inputs() {
        let configs = sample_player_configs();
        let mut vector = VectorEnv::new(1, 174, true, [PlayerPolicy::Agent; 2]);
        vector.reset_all(configs.clone()).unwrap();
        vector.step(&[0]).unwrap();
        let error = vector.step(&[999_999]).unwrap_err();
        let (_, encoded) = error
            .0
            .split_once("; native_failure=")
            .expect("private failure context");
        let context: serde_json::Value = serde_json::from_str(encoded).unwrap();
        assert_eq!(
            context["trace"]["player_configs"],
            serde_json::to_value(&configs).unwrap()
        );
        assert_eq!(context["failed_action_index"], 999_999);
        assert_eq!(
            context["match_state_hash_version"],
            crate::MATCH_STATE_HASH_VERSION
        );
        assert_eq!(
            context["content_digest"],
            crate::world::world_identity().card_digest
        );
        let mut scalar = Env::new(context["seed"].as_u64().unwrap(), true, false);
        scalar.reset(configs).unwrap();
        for action in context["trace"]["actions"].as_array().unwrap() {
            scalar.step(action.as_i64().unwrap()).unwrap();
        }
        let restored: serde_json::Value =
            serde_json::from_str(&scalar.vector_failure_context(999_999)).unwrap();
        assert_eq!(restored["post_error_state"], context["post_error_state"]);
        assert_eq!(restored["post_error_offers"], context["post_error_offers"]);
    }

    #[test]
    fn step_into_errors_are_returned_in_index_order() {
        let mut env = VectorEnv::new(3, 99, true, [PlayerPolicy::Agent; 2]);
        env.reset_all_into(sample_player_configs(), |_, _, _, _, _| Ok(()))
            .expect("reset_all_into should succeed");

        let err = env
            .step_into(&[0, 0, 0], None, |env_index, _, _, _, _| {
                if env_index >= 1 {
                    return Err(AgentError(format!("env error {env_index}")));
                }
                Ok(())
            })
            .expect_err("step_into should fail");
        assert_eq!(err.0, "env error 1");
    }

    #[test]
    fn masked_mixed_setups_match_scalar_games() {
        let configs: Vec<_> = (0..3)
            .map(|index| {
                let mut players = sample_player_configs();
                players[0].name = format!("Hero {index}");
                players[0].deck.main.insert("Mountain".into(), 12 + index);
                players[1]
                    .deck
                    .sideboard
                    .insert("Gray Ogre".into(), index + 1);
                players
            })
            .collect();
        let mut seeds = [33_u64, 34, 35];
        let mut scalar = seeds.map(|seed| Env::new(seed, true, false));
        for (env, setup) in scalar.iter_mut().zip(&configs) {
            env.reset(setup.clone()).unwrap();
        }
        let mut vector = VectorEnv::new(3, 33, true, [PlayerPolicy::Agent; 2]);
        vector
            .reset_each_into(configs.clone(), |_, _, _, _, _| Ok(()))
            .unwrap();
        let mut terminals = [0; 3];
        for step in 0..1000 {
            let active = [step % 3 != 0, true, step % 2 == 0];
            let actions = active.map(|enabled| if enabled { 0 } else { -999 });
            let observed = Mutex::new(Vec::new());
            vector
                .step_into(
                    &actions,
                    Some(&active),
                    |index, obs, reward, done, trunc| {
                        observed.lock().unwrap().push((
                            index,
                            format!("{obs:?}"),
                            reward,
                            done,
                            trunc,
                        ));
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(
                observed.lock().unwrap().len(),
                active.iter().filter(|x| **x).count()
            );
            for (index, actual, reward, done, trunc) in observed.into_inner().unwrap() {
                let (obs, expected_reward, expected_done, expected_trunc, _) =
                    scalar[index].step(0).unwrap();
                assert_eq!(
                    (reward, done, trunc),
                    (expected_reward, expected_done, expected_trunc)
                );
                assert_eq!(actual, format!("{obs:?}"));
                if done || trunc {
                    terminals[index] += 1;
                    seeds[index] += 3;
                    scalar[index].set_seed(seeds[index]);
                    scalar[index].reset(configs[index].clone()).unwrap();
                    load_fresh(&mut vector, index, None);
                }
            }
            assert_eq!(vector.current_game_seeds(), seeds);
        }
        assert!(terminals.iter().all(|count| *count > 0));
        assert_eq!(
            vector.player_configs,
            configs.into_iter().map(GameSetup::from).collect::<Vec<_>>()
        );
    }

    #[test]
    fn shards_preserve_global_seeds_through_fresh_load_and_restore() {
        let mut whole = VectorEnv::new(3, 19, true, [PlayerPolicy::Agent; 2]);
        let mut left = VectorEnv::new(2, 19, true, [PlayerPolicy::Agent; 2])
            .with_seed_stride(3)
            .unwrap();
        let mut right = VectorEnv::new(1, 21, true, [PlayerPolicy::Agent; 2])
            .with_seed_stride(3)
            .unwrap();
        for vector in [&mut whole, &mut left, &mut right] {
            vector.reset_all(sample_player_configs()).unwrap();
        }
        let mut terminals = 0;
        for step in 0..1000 {
            if step == 333 {
                for (vector, seeds) in [
                    (&mut whole, vec![45, 109, 1011]),
                    (&mut left, vec![45, 109]),
                    (&mut right, vec![1011]),
                ] {
                    vector
                        .reset_seeds_into(seeds, |_, _, _, _, _| Ok(()))
                        .unwrap();
                }
            }
            let expected = whole.step(&[0, 0, 0]).unwrap();
            let mut actual = left.step(&[0, 0]).unwrap();
            actual.extend(right.step(&[0]).unwrap());
            for (expected, actual) in expected.iter().zip(actual.iter()) {
                assert_eq!(format!("{:?}", expected.obs), format!("{:?}", actual.obs));
                assert_eq!(expected.reward, actual.reward);
                assert_eq!(expected.terminated, actual.terminated);
                assert_eq!(expected.truncated, actual.truncated);
                terminals += usize::from(actual.terminated);
            }
            for (slot, result) in expected.iter().enumerate() {
                if result.terminated || result.truncated {
                    load_fresh(&mut whole, slot, None);
                    if slot < 2 {
                        load_fresh(&mut left, slot, None);
                    } else {
                        load_fresh(&mut right, 0, None);
                    }
                }
            }
            let mut seeds = left.current_game_seeds();
            seeds.extend(right.current_game_seeds());
            assert_eq!(whole.current_game_seeds(), seeds);
        }
        assert!(terminals > 0);
        assert!(VectorEnv::new(2, 0, true, [PlayerPolicy::Agent; 2])
            .with_seed_stride(1)
            .is_err());
        assert!(left.with_seed_stride(3).is_err());
    }
}
