//! Detached slot reads and transactional loading of fresh games and branches.
use super::{map_chunks, ObservationWriteError, RootRoster, SlotState, VectorEnv};
use crate::{
    agent::{
        action::AgentError,
        env::{Env, GameRecording, GameSnapshot, RestoreOptions, SnapshotMetadata},
        observation::Observation,
        player_policy::PlayerPolicy,
    },
    flow::search::DeterminizeError,
    infra::profiler::{InfoDict, InfoValue},
    state::player::GameSetup,
};
use std::{collections::HashSet, sync::Arc};

#[cfg(feature = "python")]
use crate::{agent::env::ClosedDeckWorlds, state::deck::Deck};

/// Loading a branch never spends a fresh seed. A fresh load uses the slot's
/// next scheduled seed (or an explicit seed when supplied) and the vector's
/// ordinary roster sampler.
#[derive(Clone)]
pub enum SlotLoad {
    Fresh(
        usize,
        Option<GameSetup>,
        Option<u64>,
        Option<[PlayerPolicy; 2]>,
    ),
    Snapshot(usize, Arc<GameSnapshot>, RestoreOptions),
}

#[derive(Debug)]
pub enum SlotLoadError {
    Write(ObservationWriteError),
    Restore(DeterminizeError),
}

impl From<SlotLoadError> for ObservationWriteError {
    fn from(error: SlotLoadError) -> Self {
        match error {
            SlotLoadError::Write(error) => error,
            SlotLoadError::Restore(error) => AgentError::from(error).into(),
        }
    }
}

impl SlotLoad {
    pub fn with_slot(&self, slot: usize) -> Self {
        match self {
            Self::Fresh(_, setup, seed, policies) => {
                Self::Fresh(slot, setup.clone(), *seed, *policies)
            }
            Self::Snapshot(_, source, options) => {
                Self::Snapshot(slot, source.clone(), options.clone())
            }
        }
    }

    pub fn slot(&self) -> usize {
        match self {
            Self::Fresh(slot, ..) | Self::Snapshot(slot, ..) => *slot,
        }
    }
}

#[derive(Clone)]
#[cfg_attr(feature = "python", pyo3::pyclass(get_all, frozen))]
pub struct SlotLoadResult {
    pub slot: usize,
    pub generation: u64,
    pub seed: u64,
    pub acting_player: Option<usize>,
    pub terminal: bool,
    pub source_digest: Option<String>,
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl SlotLoadResult {
    fn with_slot(&self, slot: usize) -> Self {
        Self {
            slot,
            ..self.clone()
        }
    }
}

struct SlotReplacement {
    setup: Option<GameSetup>,
    result: SlotLoadResult,
    env: Env,
    obs: Option<Observation>,
    info: InfoDict,
    state: SlotState,
    next_seed: u64,
    recording: GameRecording,
}

struct SlotLoadContext<'a> {
    player_configs: &'a [GameSetup],
    player_policies: [PlayerPolicy; 2],
    next_seeds: &'a [u64],
    seed_stride: u64,
    roster: &'a RootRoster,
    skip_trivial: bool,
    memory: bool,
    memory_include_own: bool,
    observe_snapshots: bool,
}

impl VectorEnv {
    fn read_slots<T>(
        &self,
        mask: &[bool],
        read: impl Fn(&Env) -> Result<T, AgentError>,
    ) -> Result<Vec<Option<T>>, AgentError> {
        self.validate_actions_len(mask.len())?;
        mask.iter()
            .enumerate()
            .map(|(slot, &selected)| {
                if !selected {
                    return Ok(None);
                }
                self.slots[slot].readable()?;
                read(&self.envs[slot]).map(Some)
            })
            .collect()
    }

    #[cfg(feature = "python")]
    pub fn read_slots_parallel<T: Send>(
        &mut self,
        mask: &[bool],
        read: impl Fn(&Env) -> Result<T, AgentError> + Sync,
    ) -> Result<Vec<Option<T>>, AgentError> {
        self.validate_actions_len(mask.len())?;
        self.map_active_slots(
            Some(mask),
            || None,
            |_, env, state| {
                state.readable()?;
                read(env).map(Some)
            },
        )
    }

    pub fn snapshot_slots(
        &self,
        mask: &[bool],
    ) -> Result<Vec<Option<Arc<GameSnapshot>>>, AgentError> {
        self.read_slots(mask, |env| env.snapshot().map(Arc::new))
    }

    /// Sample detached worlds in request order. Invalid slots reject the call;
    /// an unsampleable decision rejects only that root.
    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn sample_closed_deck_worlds(
        &mut self,
        requests: &[(usize, Deck, u64, Vec<u64>)],
    ) -> Result<Vec<Option<ClosedDeckWorlds>>, AgentError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut available: Vec<_> = self.envs.iter_mut().map(Some).collect();
        let mut roots = Vec::with_capacity(requests.len());
        for (slot, deck, seed, world_seeds) in requests {
            let env = available
                .get_mut(*slot)
                .and_then(Option::take)
                .ok_or_else(|| AgentError(format!("invalid or duplicate slot {slot}")))?;
            self.slots[*slot].readable()?;
            roots.push((env, deck, *seed, world_seeds));
        }
        // Assign disjoint environments by request count, not vector capacity.
        // Sparse selections still use all available workers.
        let ranges = super::SlotRanges::new(roots.len(), self.threads.min(roots.len()));
        Ok(map_chunks(ranges.split(&mut roots), |chunk| {
            chunk
                .iter_mut()
                .map(|(env, deck, seed, worlds)| env.sample_closed_deck_worlds(deck, *seed, worlds))
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect())
    }

    pub fn slot_metadata(
        &self,
        mask: &[bool],
    ) -> Result<Vec<Option<SnapshotMetadata>>, AgentError> {
        self.read_slots(mask, Env::snapshot_metadata)
    }

    /// Prepare and admit every selected position before publishing the first row.
    /// The registered encoder validates against the same layout used for writing.
    /// Install the replacements only after all writes succeed in request order.
    /// The writer owns any external side effects it made before returning an error.
    pub fn load_slots_into(
        &mut self,
        requests: &[SlotLoad],
        mut validate: impl FnMut(usize, &Observation) -> Result<(), ObservationWriteError>,
        mut write: impl FnMut(usize, &Observation, bool) -> Result<(), ObservationWriteError>,
    ) -> Result<Vec<(SlotLoadResult, InfoDict)>, ObservationWriteError> {
        let replacements = self.prepare_slots(requests, false, true, |result, obs| {
            validate(result.slot, obs.expect("strict slot load"))
        })?;
        for next in &replacements {
            write(
                next.result.slot,
                next.obs.as_ref().expect("strict slot load"),
                next.result.terminal,
            )?;
        }
        Ok(self.install_slots(replacements))
    }

    /// Load branches that will be stepped before their first observation.
    #[cfg(feature = "python")]
    #[doc(hidden)]
    pub fn load_rollout_slots(&mut self, requests: &[SlotLoad]) -> Result<(), SlotLoadError> {
        if requests
            .iter()
            .any(|request| !matches!(request, SlotLoad::Snapshot(..)))
        {
            return Err(SlotLoadError::Write(
                AgentError("rollout slots require snapshots".into()).into(),
            ));
        }
        let replacements = self.prepare_slots(requests, false, false, |_, _| Ok(()))?;
        self.install_slots(replacements);
        Ok(())
    }

    /// Admit outputs in request order, then finalize the batch before any game
    /// is installed. The caller publishes the finalized output on success.
    #[cfg(any(feature = "python", test))]
    pub fn load_slots_staged<Pending, Output, Error>(
        &mut self,
        requests: &[SlotLoad],
        isolated: bool,
        mut pending: Pending,
        mut admit: impl FnMut(
            &mut Pending,
            &SlotLoadResult,
            Option<&Observation>,
        ) -> Result<(), ObservationWriteError>,
        finish: impl FnOnce(Pending) -> Result<Output, Error>,
        map_error: impl FnOnce(SlotLoadError) -> Error,
    ) -> Result<(Vec<(SlotLoadResult, InfoDict)>, Output), Error> {
        let replacements = self
            .prepare_slots(requests, isolated, true, |result, obs| {
                admit(&mut pending, result, obs)
            })
            .map_err(map_error)?;
        let output = finish(pending)?;
        Ok((self.install_slots(replacements), output))
    }

    fn install_slots(
        &mut self,
        replacements: Vec<SlotReplacement>,
    ) -> Vec<(SlotLoadResult, InfoDict)> {
        replacements
            .into_iter()
            .map(|next| {
                let slot = next.result.slot;
                self.envs[slot].replace_slot(next.env, next.recording);
                if let Some(setup) = next.setup {
                    self.player_configs[slot] = setup;
                }
                self.slots[slot] = next.state;
                self.next_seeds[slot] = next.next_seed;
                (next.result, next.info)
            })
            .collect()
    }

    fn prepare_slots(
        &mut self,
        requests: &[SlotLoad],
        isolated: bool,
        observe_snapshots: bool,
        mut validate: impl FnMut(
            &SlotLoadResult,
            Option<&Observation>,
        ) -> Result<(), ObservationWriteError>,
    ) -> Result<Vec<SlotReplacement>, SlotLoadError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        if requests
            .iter()
            .any(|request| matches!(request, SlotLoad::Fresh(..)))
        {
            self.validate_ready_for_step()
                .map_err(|error| SlotLoadError::Write(error.into()))?;
        }
        let mut seen = HashSet::with_capacity(requests.len());
        for request in requests {
            let slot = request.slot();
            if slot >= self.len() || !seen.insert(slot) {
                return Err(SlotLoadError::Write(
                    AgentError(format!("invalid or duplicate slot {slot}")).into(),
                ));
            }
        }
        let context = SlotLoadContext {
            player_configs: &self.player_configs,
            player_policies: self.player_policies,
            next_seeds: &self.next_seeds,
            seed_stride: self.seed_stride,
            roster: &self.uniform_roster,
            skip_trivial: self.skip_trivial,
            memory: self.decision_memory_enabled,
            memory_include_own: self.decision_memory_include_own,
            observe_snapshots,
        };
        let states = &self.slots;
        let mut admit = |next: Result<SlotReplacement, DeterminizeError>| {
            next.map_err(SlotLoadError::Restore).and_then(|next| {
                validate(&next.result, next.obs.as_ref()).map_err(SlotLoadError::Write)?;
                Ok(next)
            })
        };
        if self.threads == 1 || requests.len() == 1 {
            return requests
                .iter()
                .map(|request| {
                    let slot = request.slot();
                    admit(context.prepare(&self.envs[slot], states[slot], request, isolated))
                })
                .collect();
        }

        // Prepare disjoint games concurrently, then validate in caller order.
        // Any rejection still leaves every slot and its registered row untouched.
        let ranges = self.slot_ranges();
        let mut by_slot: Vec<_> = requests.iter().enumerate().collect();
        by_slot.sort_unstable_by_key(|(_, request)| request.slot());
        let chunks = ranges
            .split(&mut self.envs)
            .enumerate()
            .filter_map(|(chunk, envs)| {
                let start = ranges.start(chunk);
                let left = by_slot.partition_point(|(_, request)| request.slot() < start);
                let right =
                    by_slot.partition_point(|(_, request)| request.slot() < start + envs.len());
                (left < right).then_some((start, envs, &by_slot[left..right]))
            });
        let mut prepared: Vec<_> = map_chunks(chunks, |(start, envs, requests)| {
            requests
                .iter()
                .map(|&(index, request)| {
                    let slot = request.slot();
                    (
                        index,
                        context.prepare(&envs[slot - start], states[slot], request, isolated),
                    )
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect();
        prepared.sort_unstable_by_key(|(index, _)| *index);
        prepared.into_iter().map(|(_, next)| admit(next)).collect()
    }
}

impl SlotLoadContext<'_> {
    fn prepare(
        &self,
        previous: &Env,
        state: SlotState,
        request: &SlotLoad,
        isolated: bool,
    ) -> Result<SlotReplacement, DeterminizeError> {
        let slot = request.slot();
        let replaces_opening = matches!(request, SlotLoad::Snapshot(..))
            && matches!(state, SlotState::FreshOpening { .. });
        let rewind = replaces_opening
            && matches!(
                state,
                SlotState::FreshOpening {
                    automatic_seed: true
                }
            );
        let mut next_seed = self.next_seeds[slot];
        let (env, obs, mut info, state, source_digest) = match request {
            SlotLoad::Fresh(_, setup, explicit_seed, policies) => {
                if let Some(setup) = setup {
                    if !self.roster.is_empty() {
                        return Err(AgentError(
                            "per-slot setup conflicts with configured roster".into(),
                        )
                        .into());
                    }
                    VectorEnv::validate_player_configs(setup.len())?;
                }
                let mut dealt_seed = explicit_seed.unwrap_or(next_seed);
                let policies = policies.unwrap_or(self.player_policies);
                let mut env = previous.replacement_root(dealt_seed, policies);
                let (obs, info) = VectorEnv::deal_fresh_game(
                    self.roster,
                    &mut env,
                    &mut dealt_seed,
                    self.seed_stride,
                    setup.as_ref().unwrap_or(&self.player_configs[slot]),
                    policies,
                    isolated,
                )?;
                let automatic_seed = explicit_seed.is_none();
                if automatic_seed {
                    next_seed = dealt_seed;
                }
                let state = if obs.is_none() {
                    SlotState::Poisoned
                } else {
                    SlotState::FreshOpening { automatic_seed }
                };
                (env, obs, info, state, None)
            }
            SlotLoad::Snapshot(_, source, options) => {
                if !source.compatible(
                    options,
                    self.skip_trivial,
                    self.memory,
                    self.memory_include_own,
                ) {
                    return Err(AgentError(
                        "snapshot skip_trivial or decision memory differ from vector".into(),
                    )
                    .into());
                }
                let mut env = source.restore_checked(options.clone())?;
                env.retain_slot_root(source.clone(), options.clone());
                let obs = self
                    .observe_snapshots
                    .then(|| env.observation_for_player(env.current_agent_index().unwrap_or(0)))
                    .transpose()?;
                if rewind {
                    next_seed = previous.reset_seed();
                }
                (
                    env,
                    obs,
                    InfoDict::new(),
                    SlotState::Playing,
                    Some(source.state_digest().to_owned()),
                )
            }
        };
        let poisoned = state == SlotState::Poisoned;
        let terminal = !poisoned && env.is_game_over();
        if let Some(winner) = terminal.then(|| env.winner_index()).flatten() {
            info.insert("winner_index".into(), InfoValue::Int(winner as i64));
        }
        let result = SlotLoadResult {
            slot,
            generation: env.capture_generation,
            seed: env.reset_seed(),
            acting_player: if terminal || poisoned {
                None
            } else {
                env.current_agent_index()
            },
            terminal,
            source_digest,
        };
        let recording = if replaces_opening {
            Default::default()
        } else {
            previous.current_recording()?
        };
        Ok(SlotReplacement {
            setup: match request {
                SlotLoad::Fresh(_, setup, ..) => setup.clone(),
                SlotLoad::Snapshot(..) => None,
            },
            result,
            env,
            state: if terminal { SlotState::Terminal } else { state },
            obs,
            info,
            next_seed,
            recording,
        })
    }
}
