//! Detached slot reads and transactional loading of fresh games and branches.
use super::{ObservationWriteError, SlotState, VectorEnv};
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
pub(crate) enum SlotLoadError {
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

pub(crate) struct SlotReplacement {
    setup: Option<GameSetup>,
    result: SlotLoadResult,
    env: Env,
    obs: Option<Observation>,
    info: InfoDict,
    state: SlotState,
    next_seed: u64,
    recording: GameRecording,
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

    pub fn snapshot_slots(
        &self,
        mask: &[bool],
    ) -> Result<Vec<Option<Arc<GameSnapshot>>>, AgentError> {
        self.read_slots(mask, |env| env.snapshot().map(Arc::new))
    }

    pub fn slot_metadata(
        &self,
        mask: &[bool],
    ) -> Result<Vec<Option<SnapshotMetadata>>, AgentError> {
        self.read_slots(mask, Env::snapshot_metadata)
    }

    /// Prepare and admit every selected position before publishing the first row.
    /// The registered encoder validates against the same layout used for writing.
    pub fn load_slots_into(
        &mut self,
        requests: &[SlotLoad],
        mut validate: impl FnMut(usize, &Observation) -> Result<(), ObservationWriteError>,
        mut write: impl FnMut(usize, &Observation, bool) -> Result<(), ObservationWriteError>,
    ) -> Result<Vec<(SlotLoadResult, InfoDict)>, ObservationWriteError> {
        let prepared = self.prepare_slots(requests, false, |slot, obs| {
            validate(slot, obs.expect("strict slot load"))
        })?;
        self.publish_slots(prepared, |slot, obs, terminal| {
            write(slot, obs.expect("strict slot load"), terminal)
        })
    }

    pub(crate) fn prepare_slots(
        &self,
        requests: &[SlotLoad],
        isolated: bool,
        mut validate: impl FnMut(usize, Option<&Observation>) -> Result<(), ObservationWriteError>,
    ) -> Result<Vec<SlotReplacement>, SlotLoadError> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        self.validate_ready_for_step()
            .map_err(|error| SlotLoadError::Write(error.into()))?;
        let mut seen = HashSet::with_capacity(requests.len());
        for request in requests {
            let slot = request.slot();
            if slot >= self.len() || !seen.insert(slot) {
                return Err(SlotLoadError::Write(
                    AgentError(format!("invalid or duplicate slot {slot}")).into(),
                ));
            }
        }
        let mut prepared = Vec::with_capacity(requests.len());
        for request in requests {
            let next = self
                .prepare_slot(request, isolated)
                .map_err(SlotLoadError::Restore)?;
            validate(request.slot(), next.obs.as_ref()).map_err(SlotLoadError::Write)?;
            prepared.push(next);
        }
        Ok(prepared)
    }

    pub(crate) fn publish_slots(
        &mut self,
        prepared: Vec<SlotReplacement>,
        mut write: impl FnMut(usize, Option<&Observation>, bool) -> Result<(), ObservationWriteError>,
    ) -> Result<Vec<(SlotLoadResult, InfoDict)>, ObservationWriteError> {
        let mut results = Vec::with_capacity(prepared.len());
        for next in prepared {
            let slot = next.result.slot;
            write(slot, next.obs.as_ref(), next.result.terminal)?;
            self.envs[slot].replace_slot(next.env, next.recording);
            if let Some(setup) = next.setup {
                self.player_configs[slot] = setup;
            }
            self.slots[slot] = next.state;
            self.next_seeds[slot] = next.next_seed;
            results.push((next.result, next.info));
        }
        Ok(results)
    }

    fn prepare_slot(
        &self,
        request: &SlotLoad,
        isolated: bool,
    ) -> Result<SlotReplacement, DeterminizeError> {
        let slot = request.slot();
        let previous = &self.envs[slot];
        let replaces_opening = matches!(request, SlotLoad::Snapshot(..))
            && matches!(self.slots[slot], SlotState::FreshOpening { .. });
        let rewind = replaces_opening
            && matches!(
                self.slots[slot],
                SlotState::FreshOpening {
                    automatic_seed: true
                }
            );
        let mut next_seed = self.next_seeds[slot];
        let (env, obs, mut info, state, source_digest) = match request {
            SlotLoad::Fresh(_, setup, explicit_seed, policies) => {
                if let Some(setup) = setup {
                    if !self.uniform_roster.is_empty() {
                        return Err(AgentError(
                            "per-slot setup conflicts with configured roster".into(),
                        )
                        .into());
                    }
                    Self::validate_player_configs(setup.len())?;
                }
                let mut dealt_seed = explicit_seed.unwrap_or(next_seed);
                let policies = policies.unwrap_or(self.player_policies);
                let mut env = previous.replacement_root(dealt_seed, policies);
                let (obs, info) = Self::deal_fresh_game(
                    &self.uniform_roster,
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
                (
                    env,
                    obs,
                    info,
                    SlotState::FreshOpening { automatic_seed },
                    None,
                )
            }
            SlotLoad::Snapshot(_, source, options) => {
                if !source.compatible(
                    options,
                    self.skip_trivial,
                    self.decision_memory_enabled,
                    self.decision_memory_include_own,
                ) {
                    return Err(AgentError(
                        "snapshot skip_trivial or decision memory differ from vector".into(),
                    )
                    .into());
                }
                let env = source.restore_checked(options.clone())?;
                let obs = env.observation_for_player(env.current_agent_index().unwrap_or(0))?;
                if rewind {
                    next_seed = previous.reset_seed();
                }
                (
                    env,
                    Some(obs),
                    InfoDict::new(),
                    SlotState::Playing,
                    Some(source.state_digest().to_owned()),
                )
            }
        };
        let terminal = obs.is_some() && env.is_game_over();
        if let Some(winner) = terminal.then(|| env.winner_index()).flatten() {
            info.insert("winner_index".into(), InfoValue::Int(winner as i64));
        }
        let result = SlotLoadResult {
            slot,
            generation: env.capture_generation,
            seed: env.reset_seed(),
            acting_player: if terminal || obs.is_none() {
                None
            } else {
                env.current_agent_index()
            },
            terminal,
            source_digest,
        };
        let recording = if replaces_opening || self.slots[slot] == SlotState::Poisoned {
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
            state: if obs.is_none() {
                SlotState::Poisoned
            } else if terminal {
                SlotState::Terminal
            } else {
                state
            },
            obs,
            info,
            next_seed,
            recording,
        })
    }
}
