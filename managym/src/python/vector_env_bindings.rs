#![allow(clippy::useless_conversion)]
#![allow(unexpected_cfgs)]

use std::{
    slice,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

use managym_engine::deck_bindings::PyPlayerConfig;
use pyo3::{
    buffer::{Element, PyBuffer},
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
    types::{PyAny, PyDict, PyModule},
};

use super::observation_batch::{self, ObservationBatch};
use crate::{
    agent::{
        action::AgentError,
        env::{Env, HandSnapshot},
        observation::Observation,
        observation_encoder::{ActionOverflow, ObservationEncodeError, ObservationEncoderConfig},
        observation_rows::PackedRows,
        player_policy::PlayerPolicy,
        rollout_pool::RolloutPool,
        vector_env::{
            ObservationRead, ObservationWriteError, SlotLoad, SlotLoadError, SlotLoadResult,
            SlotRanges, VectorEnv,
        },
    },
    infra::profiler::InfoDict,
    python::{
        bindings::{map_agent_err, map_determinize_err, map_encode_err, PyObservation},
        convert::{info_dict_to_pydict, require_numpy_array},
        layout_bindings::ObservationLayout,
        snapshot_bindings::{PyGameSnapshot, PyRestoreOptions, PySnapshotMetadata},
    },
    state::{deck::Deck, player::PlayerConfig},
};

type PyResetResult = (PyObservation, PyObject);
type PyStepResult = (PyObservation, f64, bool, bool, PyObject);
type PyClosedDeckWorlds = (usize, usize, Vec<PyGameSnapshot>);

struct StepStateBuffers {
    shape: Vec<usize>,
    rewards: Py<PyAny>,
    terminated: Py<PyAny>,
    truncated: Py<PyAny>,
}

#[pyclass(name = "VectorEnv")]
pub struct PyVectorEnv {
    inner: VectorEnv,
    config: ObservationEncoderConfig,
    num_envs: usize,
    outcomes: Option<StepStateBuffers>,
    packed: Option<PackedVector>,
    last_info: Vec<InfoDict>,
    timings: BufferedCallTimings,
}

/// Published slot coordinates survive masked calls. Each successful call freezes
/// its writes together; replaced slots drop their previous batch reference.
struct PackedVector {
    layout: Py<ObservationLayout>,
    slots: Vec<Option<(Py<ObservationBatch>, usize)>>,
}

struct PackedWriters {
    ranges: SlotRanges,
    chunks: Vec<Mutex<PackedWrites>>,
}

impl PackedWriters {
    fn new(layout: &ObservationLayout, ranges: SlotRanges) -> Self {
        Self {
            ranges,
            chunks: (0..ranges.partitions())
                .map(|_| Mutex::new(PackedWrites::new(layout)))
                .collect(),
        }
    }

    fn append(
        &self,
        slot: usize,
        encode: impl FnOnce(&mut PackedRows) -> Result<(), ObservationWriteError>,
    ) -> Result<(), ObservationWriteError> {
        self.chunks[self.ranges.owner(slot)]
            .lock()
            .unwrap()
            .append(slot, encode)
    }

    fn finish(self) -> Result<PackedWrites, ObservationWriteError> {
        let mut chunks = self
            .chunks
            .into_iter()
            .map(|chunk| chunk.into_inner().unwrap());
        let mut first = chunks.next().expect("vector has at least one writer");
        if chunks.len() > 0 {
            let rest = chunks
                .map(|mut chunk| {
                    first.slots.append(&mut chunk.slots);
                    chunk.rows
                })
                .collect();
            first.rows = PackedRows::concatenate(first.rows, rest)?;
        }
        Ok(first)
    }
}

struct PackedWrites {
    rows: PackedRows,
    slots: Vec<usize>,
}

impl PackedWrites {
    fn new(layout: &ObservationLayout) -> Self {
        Self {
            rows: PackedRows::new(&layout.arrays),
            slots: Vec::new(),
        }
    }

    fn append(
        &mut self,
        slot: usize,
        encode: impl FnOnce(&mut PackedRows) -> Result<(), ObservationWriteError>,
    ) -> Result<(), ObservationWriteError> {
        encode(&mut self.rows)?;
        self.slots.push(slot);
        Ok(())
    }

    // Admission encodes in request order. Buffered batch coordinates are in
    // slot order, so move packed spans without re-encoding the observations.
    fn order_by_slot(&mut self, layout: &ObservationLayout) {
        if self.slots.is_sorted() {
            return;
        }
        let mut order: Vec<_> = (0..self.slots.len()).collect();
        order.sort_unstable_by_key(|&index| self.slots[index]);
        for (key, table) in self.rows.tables_mut() {
            let groups = if table.seat_axis { 2 } else { 1 };
            let stride = layout.packed[key].stride;
            let mut offsets = Vec::with_capacity(table.offsets.len());
            let mut values = Vec::with_capacity(table.values.len());
            let mut end = 0;
            offsets.push(end);
            for &index in &order {
                let start = index * groups;
                let span = &table.offsets[start..=start + groups];
                offsets.extend(span[1..].iter().map(|offset| end + (offset - span[0])));
                end += span[groups] - span[0];
                values.extend_from_slice(
                    &table.values[span[0] as usize * stride..span[groups] as usize * stride],
                );
            }
            table.offsets = offsets;
            table.values = values;
        }
        self.slots.sort_unstable();
    }

    fn freeze(
        self,
        py: Python<'_>,
        layout: &Py<ObservationLayout>,
        overflow: ActionOverflow,
    ) -> PyResult<Option<FrozenWrites>> {
        if self.slots.is_empty() {
            return Ok(None);
        }
        let batch = Py::new(
            py,
            observation_batch::freeze(
                py,
                layout.clone_ref(py),
                self.rows,
                self.slots.len(),
                overflow,
            ),
        )?;
        Ok(Some(FrozenWrites {
            batch,
            slots: self.slots,
        }))
    }
}

struct FrozenWrites {
    batch: Py<ObservationBatch>,
    slots: Vec<usize>,
}

impl FrozenWrites {
    fn publish(self, py: Python<'_>, slots: &mut [Option<(Py<ObservationBatch>, usize)>]) {
        for (index, slot) in self.slots.into_iter().enumerate() {
            slots[slot] = Some((self.batch.clone_ref(py), index));
        }
    }
}

struct PendingSlotLoad {
    rows: Option<PackedWrites>,
    openings: Vec<(usize, bool)>,
}

struct StagedSlotLoad {
    rows: Option<FrozenWrites>,
    outcomes: Vec<StepOutcomeWrite>,
}

impl StagedSlotLoad {
    fn publish(self, py: Python<'_>, packed: Option<&mut PackedVector>) {
        for outcome in self.outcomes {
            outcome.publish();
        }
        if let (Some(rows), Some(packed)) = (self.rows, packed) {
            rows.publish(py, &mut packed.slots);
        }
    }
}

#[pyclass(name = "SlotLoad", frozen)]
#[derive(Clone)]
struct PySlotLoad(SlotLoad);

#[pymethods]
impl PySlotLoad {
    #[getter]
    fn slot(&self) -> usize {
        self.0.slot()
    }

    fn with_slot(&self, slot: usize) -> Self {
        Self(self.0.with_slot(slot))
    }

    /// A fresh game using the setup already configured for this slot.
    #[getter]
    fn uses_slot_setup(&self) -> bool {
        matches!(self.0, SlotLoad::Fresh(_, None, ..))
    }

    /// Detached replay authority for a recording wrapper, including the intervention.
    #[getter]
    fn branch_root(&self) -> Option<(PyGameSnapshot, PyRestoreOptions)> {
        match &self.0 {
            SlotLoad::Fresh(..) => None,
            SlotLoad::Snapshot(_, source, options) => Some((
                PyGameSnapshot(source.clone()),
                PyRestoreOptions(options.clone()),
            )),
        }
    }

    #[staticmethod]
    #[pyo3(signature = (slot, player_configs=None, *, seed=None, player_policies=None))]
    fn fresh(
        slot: usize,
        player_configs: Option<Bound<'_, PyAny>>,
        seed: Option<u64>,
        player_policies: Option<Vec<String>>,
    ) -> PyResult<Self> {
        let setup = player_configs
            .as_ref()
            .map(super::bindings::game_setup)
            .transpose()?;
        let policies = player_policies.map(parse_policy_pair).transpose()?;
        Ok(Self(SlotLoad::Fresh(slot, setup, seed, policies)))
    }

    #[staticmethod]
    #[pyo3(signature = (slot, snapshot, options=None))]
    fn snapshot(
        slot: usize,
        snapshot: &PyGameSnapshot,
        options: Option<&PyRestoreOptions>,
    ) -> Self {
        Self(SlotLoad::Snapshot(
            slot,
            snapshot.0.clone(),
            options.map(|o| o.0.clone()).unwrap_or_default(),
        ))
    }
}

/// Cumulative wall time inside buffered calls: every step or reset, split into
/// stepping (all work in the call except encoding) and observation encoding.
#[derive(Default)]
struct BufferedCallTimings {
    stepping_nanos: u64,
    encoding_nanos: u64,
}

impl BufferedCallTimings {
    fn record(&mut self, started: Instant, encoding: u64) {
        self.encoding_nanos += encoding;
        self.stepping_nanos += (started.elapsed().as_nanos() as u64).saturating_sub(encoding);
    }
}

#[pymethods]
impl PyVectorEnv {
    #[cfg(feature = "benchmark")]
    fn _benchmark_allocations_start(&self) {
        crate::allocator::start();
    }

    #[cfg(feature = "benchmark")]
    fn _benchmark_allocations_stop(&self) -> (u64, u64) {
        crate::allocator::stop()
    }

    #[new]
    #[pyo3(signature = (num_envs, seed=0, skip_trivial=true, seed_stride=None, *, player_policies=None, decision_memory_include_own=false, decision_memory=false, decision_events=false, threads=1))]
    fn new(
        num_envs: usize,
        seed: u64,
        skip_trivial: bool,
        seed_stride: Option<u64>,
        player_policies: Option<Vec<String>>,
        decision_memory_include_own: bool,
        decision_memory: bool,
        decision_events: bool,
        threads: i64,
    ) -> PyResult<Self> {
        let policies = parse_player_policies(player_policies)?;
        let mut inner = VectorEnv::new(num_envs, seed, skip_trivial, policies)
            .with_threads(usize::try_from(threads).unwrap_or(0))
            .map_err(|err| PyValueError::new_err(err.to_string()))?
            .with_decision_memory(decision_memory)
            .with_decision_memory_include_own(decision_memory_include_own);
        if decision_events {
            inner.enable_decision_events();
        }
        if let Some(stride) = seed_stride {
            inner = inner.with_seed_stride(stride).map_err(map_agent_err)?;
        }

        Ok(Self {
            inner,
            config: ObservationEncoderConfig::default(),
            num_envs,
            outcomes: None,
            packed: None,
            last_info: Vec::new(),
            timings: BufferedCallTimings::default(),
        })
    }

    fn reset_all(
        &mut self,
        py: Python<'_>,
        player_configs: Bound<'_, PyAny>,
    ) -> PyResult<Vec<PyResetResult>> {
        let configs = super::bindings::game_setup(&player_configs)?;
        let results = py
            .allow_threads(|| self.inner.reset_all(configs))
            .map_err(map_agent_err)?;
        self.last_info = results.iter().map(|(_, info)| info.clone()).collect();

        Ok(results
            .into_iter()
            .map(|(obs, info)| {
                let py_dict = info_dict_to_pydict(py, &info);
                (PyObservation::from(obs), py_dict.into_any().unbind())
            })
            .collect())
    }

    fn step(&mut self, py: Python<'_>, actions: Vec<i64>) -> PyResult<Vec<PyStepResult>> {
        let results = py
            .allow_threads(|| self.inner.step(&actions))
            .map_err(map_agent_err)?;
        self.last_info = results.iter().map(|result| result.info.clone()).collect();

        Ok(results
            .into_iter()
            .map(|result| {
                let py_dict = info_dict_to_pydict(py, &result.info);
                (
                    PyObservation::from(result.obs),
                    result.reward,
                    result.terminated,
                    result.truncated,
                    py_dict.into_any().unbind(),
                )
            })
            .collect())
    }

    /// Advance all streams and return the exact emitted observations (including
    /// step events), rewards, termination and truncation in matching row order.
    #[pyo3(signature = (actions, layout, action_overflow="error"))]
    fn step_observation_batch(
        &mut self,
        py: Python<'_>,
        actions: Vec<i64>,
        layout: Py<ObservationLayout>,
        action_overflow: &str,
    ) -> PyResult<(
        super::observation_batch::ObservationBatch,
        Vec<f64>,
        Vec<bool>,
        Vec<bool>,
    )> {
        // compatibility: remove in 0.4.0 (retire-v11-flat)
        crate::agent::observation_limits::warn_retire_v11(py, "VectorEnv.step_observation_batch")?;
        let config = super::observation_batch::config(&layout.borrow(py), action_overflow)?;
        let writer = PackedWriters::new(&layout.borrow(py), self.inner.slot_ranges());
        let (infos, outcomes, writes) = py
            .allow_threads(|| {
                let (infos, outcomes) =
                    self.inner
                        .step_packed(&actions, None, |slot, obs, reward, done, cut| {
                            writer.append(slot, |rows| Ok(obs.append_to(rows, &config)?))?;
                            Ok::<_, ObservationWriteError>((reward, done, cut))
                        })?;
                Ok((infos, outcomes, writer.finish()?))
            })
            .map_err(map_write_error)?;
        self.last_info = infos;
        let (rewards, flags): (Vec<_>, Vec<_>) = outcomes
            .into_iter()
            .map(|(reward, done, cut)| (reward, (done, cut)))
            .unzip();
        let (terminated, truncated) = flags.into_iter().unzip();
        let batch = observation_batch::freeze(
            py,
            layout,
            writes.rows,
            writes.slots.len(),
            config.action_overflow,
        );
        Ok((batch, rewards, terminated, truncated))
    }

    /// Register step outcomes and select owned v11 observations for buffered calls.
    #[pyo3(signature = (state, layout, action_overflow="error"))]
    fn set_observation_layout(
        &mut self,
        py: Python<'_>,
        state: Bound<'_, PyDict>,
        layout: Py<ObservationLayout>,
        action_overflow: &str,
    ) -> PyResult<()> {
        // compatibility: remove in 0.4.0 (retire-v11-flat)
        crate::agent::observation_limits::warn_retire_v11(py, "VectorEnv.set_observation_layout")?;
        let config = observation_batch::config(&layout.borrow(py), action_overflow)?;
        self._set_step_outcomes(state)?;
        self.packed = Some(PackedVector {
            layout,
            slots: (0..self.num_envs).map(|_| None).collect(),
        });
        self.config = config;
        Ok(())
    }

    /// Register outcome buffers for a caller that reads each decision separately.
    fn _set_step_outcomes(&mut self, state: Bound<'_, PyDict>) -> PyResult<()> {
        if state.len() != 3 {
            return Err(PyValueError::new_err("expected three step outcome buffers"));
        }
        let outcomes = read_step_state(&state, &[self.num_envs])?;
        if self.inner.slot_ranges().partitions() > 1 {
            validate_disjoint_buffers(&state)?;
        }
        self.outcomes = Some(outcomes);
        self.packed = None;
        Ok(())
    }

    #[pyo3(signature = (active, capacity, action_overflow, card_frames=false))]
    fn _scene_rows(
        &mut self,
        py: Python<'_>,
        active: Vec<bool>,
        capacity: usize,
        action_overflow: &str,
        card_frames: bool,
    ) -> PyResult<(crate::PackedScenesHandle, Vec<(usize, String, String)>)> {
        if capacity == 0 {
            return Err(PyValueError::new_err(
                "Scene action capacity must be positive",
            ));
        }
        let overflow = action_overflow.parse().map_err(PyValueError::new_err)?;
        let (batch, errors) = py
            .allow_threads(|| {
                let scenes = self
                    .inner
                    .scene_rows(&active, capacity, overflow, card_frames)?;
                let mut errors = Vec::new();
                let batch = crate::PackedScenes::from_scenes(scenes.iter().enumerate().filter_map(
                    |(slot, result)| match result.as_ref()? {
                        Ok(scene) => Some(scene),
                        Err(error) => {
                            errors.push((slot, error.site(), error.to_string()));
                            None
                        }
                    },
                ));
                Ok((batch, errors))
            })
            .map_err(map_write_error)?;
        Ok((batch.into(), errors))
    }

    fn observation_rows(&self, py: Python<'_>) -> PyResult<Vec<(Py<ObservationBatch>, usize)>> {
        self.packed
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no registered observation layout"))?
            .slots
            .iter()
            .map(|slot| {
                slot.as_ref()
                    .map(|(batch, i)| (batch.clone_ref(py), *i))
                    .ok_or_else(|| PyValueError::new_err("vector has no encoded observation"))
            })
            .collect()
    }

    fn _active_observation_rows(
        &self,
        py: Python<'_>,
        active: Vec<bool>,
    ) -> PyResult<Vec<Option<(Py<ObservationBatch>, usize)>>> {
        if active.len() != self.num_envs {
            return Err(PyValueError::new_err(
                "active mask length must match environments",
            ));
        }
        let packed = self
            .packed
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no registered observation layout"))?;
        Ok(active
            .into_iter()
            .zip(&packed.slots)
            .map(|(active, row)| {
                row.as_ref()
                    .filter(|_| active)
                    .map(|(batch, i)| (batch.clone_ref(py), *i))
            })
            .collect())
    }

    fn observations_for_players(
        &mut self,
        py: Python<'_>,
        players: Vec<Option<usize>>,
    ) -> PyResult<(Vec<ObservationRead>, ObservationBatch)> {
        let packed = self
            .packed
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no registered observation layout"))?;
        let writer = PackedWriters::new(&packed.layout.borrow(py), self.inner.slot_ranges());
        let config = self.config;
        let inner = &mut self.inner;
        let (reads, writes) = py
            .allow_threads(move || {
                let reads = inner.read_player_slots(&players, |slot, env, player| {
                    writer.append(slot, |rows| {
                        env.append_observation_for_player(player, rows, &config)
                    })
                })?;
                Ok((reads, writer.finish()?))
            })
            .map_err(map_write_error)?;
        let batch = observation_batch::freeze(
            py,
            packed.layout.clone_ref(py),
            writes.rows,
            reads.len(),
            config.action_overflow,
        );
        Ok((reads, batch))
    }

    /// Scenario harness only; does not change deck admission or future resets.
    fn scenario_naming_vocabulary_into_buffers(&mut self, py: Python<'_>) -> PyResult<()> {
        self.run_into_buffers(py, None, move |inner, write_buffers, config| {
            inner.scenario_naming_vocabulary_into(|index, obs| {
                write_buffers
                    .write_encoded_row(index, 0.0, false, false, |rows| rows.append(obs, &config))
                    .map_err(AgentError::from)
            })?;
            Ok(vec![InfoDict::new(); inner.len()])
        })
    }

    fn reset_all_into_buffers(
        &mut self,
        py: Python<'_>,
        player_configs: Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let configs = super::bindings::game_setup(&player_configs)?;
        self.run_into_buffers(py, None, move |inner, write_buffers, config| {
            inner.reset_with_writer(
                vec![configs; inner.len()],
                None,
                None,
                false,
                |slot, obs, terminal| write_buffers.write_opening(slot, obs, terminal, &config),
            )
        })
    }

    #[pyo3(signature = (player_configs, *, seeds=None, player_policies=None, isolated=false))]
    fn reset_each_into_buffers(
        &mut self,
        py: Python<'_>,
        player_configs: Vec<Bound<'_, PyAny>>,
        seeds: Option<Vec<u64>>,
        player_policies: Option<Vec<Vec<String>>>,
        isolated: bool,
    ) -> PyResult<()> {
        let configs = player_configs
            .into_iter()
            .map(|row| super::bindings::game_setup(&row))
            .collect::<PyResult<Vec<_>>>()?;
        let policies = player_policies
            .map(|pairs| {
                pairs
                    .into_iter()
                    .map(parse_policy_pair)
                    .collect::<PyResult<Vec<_>>>()
            })
            .transpose()?;
        self.run_into_buffers(py, None, move |inner, write_buffers, config| {
            inner.reset_with_writer(configs, seeds, policies, isolated, |slot, obs, terminal| {
                write_buffers.write_opening(slot, obs, terminal, &config)
            })
        })
    }

    fn next_fresh_seeds(&self) -> Vec<u64> {
        self.inner.next_fresh_seeds().to_vec()
    }

    fn snapshot_slots(
        &mut self,
        py: Python<'_>,
        mask: Vec<bool>,
    ) -> PyResult<Vec<Option<PyGameSnapshot>>> {
        let inner = &mut self.inner;
        py.allow_threads(move || {
            inner.read_slots_parallel(&mask, |env| env.snapshot().map(Arc::new))
        })
        .map(|rows| {
            rows.into_iter()
                .map(|row| row.map(PyGameSnapshot))
                .collect()
        })
        .map_err(map_agent_err)
    }

    fn _sample_closed_deck_worlds(
        &mut self,
        py: Python<'_>,
        requests: Vec<(usize, Deck, u64, Vec<u64>)>,
    ) -> PyResult<Vec<Option<PyClosedDeckWorlds>>> {
        let rows = py
            .allow_threads(|| self.inner.sample_closed_deck_worlds(&requests))
            .map_err(map_agent_err)?;
        Ok(rows
            .into_iter()
            .map(|row| {
                row.map(|worlds| {
                    (
                        worlds.viewer,
                        worlds.offer_count,
                        worlds.snapshots.into_iter().map(PyGameSnapshot).collect(),
                    )
                })
            })
            .collect())
    }

    fn slot_metadata(
        &mut self,
        py: Python<'_>,
        mask: Vec<bool>,
    ) -> PyResult<Vec<Option<PySnapshotMetadata>>> {
        let inner = &mut self.inner;
        py.allow_threads(move || inner.read_slots_parallel(&mask, Env::snapshot_metadata))
            .map(|rows| {
                rows.into_iter()
                    .map(|row| row.map(PySnapshotMetadata))
                    .collect()
            })
            .map_err(map_agent_err)
    }

    #[pyo3(signature = (requests, *, isolated=false))]
    fn load_slots_into_buffers(
        &mut self,
        py: Python<'_>,
        requests: Vec<PySlotLoad>,
        isolated: bool,
    ) -> PyResult<Vec<SlotLoadResult>> {
        self.load_slots(py, requests, isolated, |_| Ok(()))
    }

    /// Replace branch states without publishing opening rows or outcomes.
    /// The next masked step publishes the frontier and its outcomes.
    fn _load_slots_unencoded(&mut self, py: Python<'_>, requests: Vec<PySlotLoad>) -> PyResult<()> {
        if self.outcomes.is_none() {
            return Err(unregistered_outcomes());
        }
        let started = Instant::now();
        let requests: Vec<_> = requests.into_iter().map(|request| request.0).collect();
        py.allow_threads(|| self.inner.load_rollout_slots(&requests))
            .map_err(map_slot_load_error)?;
        if let Some(packed) = self.packed.as_mut() {
            packed.slots.fill_with(|| None);
        }
        self.timings.record(started, 0);
        Ok(())
    }

    #[cfg(debug_assertions)]
    /// Exercise rejection between staged writes in the development extension.
    fn _reject_staged_slot_load(
        &mut self,
        py: Python<'_>,
        requests: Vec<PySlotLoad>,
    ) -> PyResult<Vec<SlotLoadResult>> {
        self.load_slots(py, requests, false, |staged| {
            if staged == 1 {
                return Err(PyRuntimeError::new_err("slot output staging rejected"));
            }
            Ok(())
        })
    }

    #[pyo3(signature = (actions, active=None))]
    fn step_into_buffers(
        &mut self,
        py: Python<'_>,
        actions: Vec<i64>,
        active: Option<Vec<bool>>,
    ) -> PyResult<()> {
        self.run_into_buffers(py, active.as_deref(), |inner, write_buffers, config| {
            if let Some(mask) = active.as_deref() {
                for (index, enabled) in mask.iter().enumerate() {
                    if !enabled {
                        write_buffers.write_step_state(index, 0.0, false, false)?;
                    }
                }
            }
            let (infos, _) = inner.step_packed(
                &actions,
                active.as_deref(),
                |env_index, obs, reward, terminated, truncated| {
                    write_buffers.write_encoded_row(
                        env_index,
                        reward,
                        terminated,
                        truncated,
                        |rows| obs.append_to(rows, &config),
                    )
                },
            )?;
            Ok(infos)
        })
    }

    /// Per-env `skip_trivial` collapse counters for the current games.
    /// Each counter resets when its env's game resets.
    fn skip_trivial_counts(&self) -> Vec<usize> {
        self.inner.skip_trivial_counts()
    }

    /// Per-env index of the player holding the current decision (-1 if no
    /// decision is pending).
    fn current_agent_indices(&self) -> Vec<i64> {
        self.inner.current_agent_indices()
    }

    fn winner_indices(&self) -> Vec<i64> {
        self.inner.winner_indices()
    }

    /// Own-turn, phase-segment and game-turn counters in requested slot order.
    fn _acting_player_clocks(&self, slots: Vec<usize>) -> PyResult<Vec<[i64; 3]>> {
        self.inner
            .acting_player_clocks(&slots)
            .map_err(map_agent_err)
    }

    fn set_uniform_roster(&mut self, roster: Vec<PyPlayerConfig>) -> PyResult<()> {
        self.inner
            .set_uniform_roster(roster.into_iter().map(PlayerConfig::from).collect())
            .map_err(map_agent_err)
    }

    #[pyo3(signature = (decks, distinct=true, *, group_sizes=None, group_weights=None, same_group_prob=0.0))]
    fn set_training_decks(
        &mut self,
        decks: Vec<PyPlayerConfig>,
        distinct: bool,
        group_sizes: Option<Vec<usize>>,
        group_weights: Option<Vec<f64>>,
        same_group_prob: f64,
    ) -> PyResult<()> {
        self.inner
            .set_training_decks_with_groups(
                decks.into_iter().map(PlayerConfig::from).collect(),
                distinct,
                group_sizes.as_deref().unwrap_or_default(),
                group_weights.as_deref().unwrap_or_default(),
                same_group_prob,
            )
            .map_err(map_agent_err)
    }

    fn set_group_weights(&mut self, weights: Vec<f64>) -> PyResult<()> {
        self.inner
            .set_group_weights(&weights)
            .map_err(map_agent_err)
    }

    fn current_player_configs(&self, py: Python<'_>) -> PyResult<Vec<PyObject>> {
        self.inner
            .current_player_configs()
            .into_iter()
            .zip(self.inner.current_decklists())
            .zip(self.inner.current_mana_floats())
            .zip(self.inner.current_mana_payment())
            .map(|(((players, disclosure), taps), payment)| {
                super::bindings::python_game_setup(py, players, disclosure, taps, payment)
            })
            .collect()
    }

    /// Each game's native policies, in seat order.
    fn current_player_policies(&self) -> Vec<(String, String)> {
        self.inner
            .current_player_policies()
            .into_iter()
            .map(|[a, b]| (a.to_string(), b.to_string()))
            .collect()
    }

    fn current_matchup_indices(&self) -> Vec<(usize, usize)> {
        self.inner.current_matchup_indices()
    }

    fn enable_profiler(&mut self) {
        self.inner.enable_profiler();
    }

    fn disable_profiler(&mut self) {
        self.inner.disable_profiler();
    }

    #[getter]
    fn profiler_enabled(&self) -> bool {
        self.inner.profiler_enabled()
    }

    fn record_games(&mut self, active: Vec<bool>) -> PyResult<()> {
        self.inner.record_games(&active).map_err(map_agent_err)
    }

    #[pyo3(signature = (active=None))]
    fn state_digests(&self, active: Option<Vec<bool>>) -> PyResult<Vec<Option<String>>> {
        self.inner
            .state_digests(active.as_deref())
            .map_err(map_agent_err)
    }

    fn current_game_seeds(&self) -> Vec<u64> {
        self.inner.current_game_seeds()
    }

    fn decision_memory_cursors(&self) -> PyResult<Vec<[[u64; 5]; 2]>> {
        self.inner.decision_memory_cursors().map_err(map_agent_err)
    }

    fn decision_memory_counts(&self) -> PyResult<Vec<[[usize; 4]; 2]>> {
        self.inner.decision_memory_counts().map_err(map_agent_err)
    }

    fn current_game_generations(&self) -> Vec<u64> {
        self.inner.current_game_generations()
    }

    fn hand_snapshots(&self, players: Vec<usize>) -> PyResult<Vec<HandSnapshot>> {
        self.inner.hand_snapshots(&players).map_err(map_agent_err)
    }

    fn current_action_summaries(&self) -> Vec<(usize, String)> {
        self.inner.current_action_summaries()
    }

    #[pyo3(signature = (active=None))]
    fn semantic_decision_frames_json(
        &self,
        active: Option<Vec<bool>>,
    ) -> PyResult<Vec<Option<String>>> {
        self.inner
            .semantic_decision_frames_json(active.as_deref())
            .map_err(map_agent_err)
    }

    #[pyo3(signature = (actions, active, recover_capacity=false))]
    fn step_isolated_into_buffers(
        &mut self,
        py: Python<'_>,
        actions: Vec<i64>,
        active: Vec<bool>,
        recover_capacity: bool,
    ) -> PyResult<()> {
        self.run_into_buffers(py, Some(&active), |inner, buffers, config| {
            // Never leave a preceding terminal flag on a failed/inactive row.
            for index in 0..inner.len() {
                buffers.write_step_state(index, 0.0, false, false)?;
            }
            let infos = inner.step_isolated_packed(
                &actions,
                &active,
                recover_capacity,
                |index, obs, reward, done, truncated| {
                    buffers.write_encoded_row(index, reward, done, truncated, |rows| {
                        obs.append_to(rows, &config)
                    })
                },
            )?;
            Ok(infos)
        })
    }

    fn reset_seeds_into_buffers(&mut self, py: Python<'_>, seeds: Vec<u64>) -> PyResult<()> {
        self.run_into_buffers(py, None, move |inner, write_buffers, config| {
            inner.reset_seeds_with_writer(seeds, |index, obs, reward, terminated, truncated| {
                write_buffers.write_encoded_row(index, reward, terminated, truncated, |rows| {
                    rows.append(obs, &config)
                })
            })
        })
    }

    fn enable_statistics(&mut self) -> PyResult<()> {
        self.inner.enable_statistics().map_err(map_agent_err)
    }

    fn statistics(&self, py: Python<'_>) -> PyResult<PyObject> {
        super::bindings::statistics_object(py, &self.inner.statistics(), "summaries")
    }

    fn take_statistics(&mut self, py: Python<'_>) -> PyResult<PyObject> {
        super::bindings::statistics_object(py, &self.inner.take_statistics(), "summaries")
    }

    fn enable_exposure_capture(&mut self) -> PyResult<()> {
        self.inner.enable_exposure_capture().map_err(map_agent_err)
    }

    fn take_exposure(&mut self) -> Vec<Vec<String>> {
        self.inner.take_exposure()
    }

    fn decision_observations(&self, active: Vec<bool>) -> PyResult<Vec<Option<PyObservation>>> {
        self.inner
            .decision_observations(&active)
            .map(|rows| {
                rows.into_iter()
                    .map(|row| row.map(PyObservation::from))
                    .collect()
            })
            .map_err(map_agent_err)
    }

    #[pyo3(signature = (active=None))]
    fn current_exposure(&self, active: Option<Vec<bool>>) -> PyResult<Vec<String>> {
        self.inner
            .selected_exposure(active.as_deref())
            .map_err(map_agent_err)
    }

    fn get_last_info(&self, py: Python<'_>) -> Vec<PyObject> {
        self.last_info
            .iter()
            .map(|info| info_dict_to_pydict(py, info).into_any().unbind())
            .collect()
    }

    /// Cumulative `(stepping_seconds, encoding_seconds)` of buffered calls.
    fn buffered_call_timings(&self) -> (f64, f64) {
        (
            self.timings.stepping_nanos as f64 / 1e9,
            self.timings.encoding_nanos as f64 / 1e9,
        )
    }
}

fn read_step_state(buffers: &Bound<'_, PyDict>, shape: &[usize]) -> PyResult<StepStateBuffers> {
    Ok(StepStateBuffers {
        shape: shape.to_vec(),
        rewards: require_numpy_array(buffers, "rewards", shape, "float64")?.unbind(),
        terminated: require_numpy_array(buffers, "terminated", shape, "uint8")?.unbind(),
        truncated: require_numpy_array(buffers, "truncated", shape, "uint8")?.unbind(),
    })
}

/// Threaded writers may enter different fields and slots concurrently.
fn validate_disjoint_buffers(buffers: &Bound<'_, PyDict>) -> PyResult<()> {
    fn extent<T: Element>(array: &Bound<'_, PyAny>) -> PyResult<(usize, usize)> {
        let buffer = PyBuffer::<T>::get_bound(array)?;
        let start = buffer.buf_ptr() as usize;
        Ok((start, start + buffer.len_bytes()))
    }

    let mut ranges = Vec::with_capacity(buffers.len());
    for (key, array) in buffers.iter() {
        let name = key.extract::<String>()?;
        let (start, end) = match name.as_str() {
            "terminated" | "truncated" => extent::<u8>(&array)?,
            "rewards" => extent::<f64>(&array)?,
            "action_focus" => extent::<i32>(&array)?,
            _ => extent::<f32>(&array)?,
        };
        if start != end {
            ranges.push((start, end, name));
        }
    }
    ranges.sort_unstable_by_key(|(start, _, _)| *start);
    for pair in ranges.windows(2) {
        if pair[1].0 < pair[0].1 {
            return Err(PyValueError::new_err(format!(
                "buffers '{}' and '{}' overlap",
                pair[0].2, pair[1].2
            )));
        }
    }
    Ok(())
}

fn unregistered_outcomes() -> PyErr {
    PyRuntimeError::new_err("set_observation_layout() must be called first")
}

fn map_slot_load_error(error: SlotLoadError) -> PyErr {
    match error {
        SlotLoadError::Write(error) => map_write_error(error),
        SlotLoadError::Restore(error) => map_determinize_err(error),
    }
}

fn map_write_error(error: ObservationWriteError) -> PyErr {
    match error {
        ObservationWriteError::Encoding(error) => map_encode_err(error),
        ObservationWriteError::Buffer(error) => map_agent_err(error),
    }
}

impl PyVectorEnv {
    fn load_slots(
        &mut self,
        py: Python<'_>,
        requests: Vec<PySlotLoad>,
        isolated: bool,
        check_output: impl Fn(usize) -> PyResult<()> + Send,
    ) -> PyResult<Vec<SlotLoadResult>> {
        let requests: Vec<_> = requests.into_iter().map(|request| request.0).collect();
        let state = self.outcomes.as_ref().ok_or_else(unregistered_outcomes)?;
        let started = Instant::now();
        let mut encoding = 0;
        let config = self.config;
        let inner = &mut self.inner;
        let layout = self
            .packed
            .as_ref()
            .map(|packed| packed.layout.clone_ref(py));
        let layout = layout.as_ref();
        let loaded = with_step_outcomes(py, state, |outcomes| {
            let pending = PendingSlotLoad {
                rows: layout.map(|layout| PackedWrites::new(&layout.borrow(py))),
                openings: Vec::with_capacity(requests.len()),
            };
            let (loaded, staged) = py.allow_threads(|| {
                inner.load_slots_staged(
                    &requests,
                    isolated,
                    pending,
                    |pending, result, obs| {
                        if let (Some(rows), Some(obs)) = (&mut pending.rows, obs) {
                            let started = Instant::now();
                            let encoded =
                                rows.append(result.slot, |rows| Ok(rows.append(obs, &config)?));
                            encoding += started.elapsed().as_nanos() as u64;
                            encoded?;
                        }
                        pending.openings.push((result.slot, result.terminal));
                        Ok(())
                    },
                    move |mut pending| {
                        pending.openings.sort_unstable_by_key(|&(slot, _)| slot);
                        let mut staged = Vec::with_capacity(pending.openings.len());
                        for (slot, terminal) in pending.openings {
                            check_output(staged.len())?;
                            staged.push(
                                outcomes
                                    .stage(slot, 0.0, terminal, false)
                                    .map_err(map_agent_err)?,
                            );
                        }
                        let rows = match pending.rows.zip(layout) {
                            Some((mut rows, layout)) => Python::with_gil(|py| {
                                rows.order_by_slot(&layout.borrow(py));
                                rows.freeze(py, layout, config.action_overflow)
                            })?,
                            None => None,
                        };
                        Ok(StagedSlotLoad {
                            rows,
                            outcomes: staged,
                        })
                    },
                    map_slot_load_error,
                )
            })?;
            staged.publish(py, self.packed.as_mut());
            Ok(loaded)
        });
        self.timings.record(started, encoding);
        let loaded = loaded?;
        self.last_info.resize_with(self.num_envs, InfoDict::new);
        Ok(loaded
            .into_iter()
            .map(|(result, info)| {
                self.last_info[result.slot] = info;
                result
            })
            .collect())
    }

    fn run_into_buffers(
        &mut self,
        py: Python<'_>,
        active: Option<&[bool]>,
        run: impl FnOnce(
                &mut VectorEnv,
                SendWriteBuffers,
                ObservationEncoderConfig,
            ) -> Result<Vec<InfoDict>, ObservationWriteError>
            + Send,
    ) -> PyResult<()> {
        if active.is_some_and(|mask| mask.len() != self.num_envs) {
            return Err(map_agent_err(AgentError(
                "active mask length must match environments".into(),
            )));
        }
        let ranges = self.inner.slot_ranges();
        let writers = active.map_or_else(|| ranges.partitions(), |mask| ranges.active_count(mask));
        let config = self.config;
        let inner = &mut self.inner;
        let state = self.outcomes.as_ref().ok_or_else(unregistered_outcomes)?;
        let started = Instant::now();
        let encoding_nanos = AtomicU64::new(0);
        let writer = self
            .packed
            .as_ref()
            .map(|packed| PackedWriters::new(&packed.layout.borrow(py), ranges));
        let result = with_step_outcomes(py, state, |outcomes| {
            let buffers = SendWriteBuffers {
                rows: writer.as_ref(),
                encoding_nanos: &encoding_nanos,
                outcomes,
            };
            py.allow_threads(|| run(inner, buffers, config))
                .map_err(map_write_error)
        });
        if result.is_ok() {
            if let (Some(packed), Some(writer)) = (self.packed.as_mut(), writer) {
                let writes = py
                    .allow_threads(move || writer.finish())
                    .map_err(map_write_error)?;
                if let Some(rows) = writes.freeze(py, &packed.layout, config.action_overflow)? {
                    rows.publish(py, &mut packed.slots);
                }
            }
        }
        let encoding = encoding_nanos.into_inner() / writers.max(1) as u64;
        self.timings.record(started, encoding);
        self.last_info = result?;
        Ok(())
    }
}

/// Batched policy-rollout pool for one flat-MC search decision.
///
/// Created via `Env.rollout_pool(...)`. All simulations of the decision run
/// simultaneously: `encode_active_batch()` / `step_active_batch(actions)`
/// return the active slot indices with one v11 batch of their observations,
/// so a policy network can pick every rollout action with one batched
/// forward pass per step.
#[pyclass(name = "RolloutPool")]
pub struct PyRolloutPool {
    inner: RolloutPool,
    config: ObservationEncoderConfig,
    packed_layout: Option<Py<ObservationLayout>>,
}

impl PyRolloutPool {
    pub fn from_inner(inner: RolloutPool) -> Self {
        Self {
            inner,
            config: ObservationEncoderConfig::default(),
            packed_layout: None,
        }
    }

    fn run_active_batch(
        &mut self,
        py: Python<'_>,
        run: impl FnOnce(
                &mut RolloutPool,
                &mut dyn FnMut(usize, &Observation) -> Result<(), AgentError>,
            ) -> Result<Vec<usize>, AgentError>
            + Send,
    ) -> PyResult<(Vec<usize>, ObservationBatch)> {
        let layout = self
            .packed_layout
            .as_ref()
            .ok_or_else(|| PyValueError::new_err("no registered observation layout"))?
            .clone_ref(py);
        let mut rows = PackedRows::new(&layout.borrow(py).arrays);
        let config = self.config;
        let inner = &mut self.inner;
        let mut encode_err = None;
        let active = py
            .allow_threads(|| {
                run(inner, &mut |_, obs| {
                    rows.append(obs, &config).map_err(|error| {
                        encode_err = Some(error);
                        AgentError(String::new())
                    })
                })
            })
            .map_err(|err| encode_err.map_or_else(|| map_agent_err(err), map_encode_err))?;
        let count = active.len();
        Ok((
            active,
            observation_batch::freeze(py, layout, rows, count, config.action_overflow),
        ))
    }
}

#[pymethods]
impl PyRolloutPool {
    #[getter]
    fn num_slots(&self) -> usize {
        self.inner.num_slots()
    }

    #[getter]
    fn num_actions(&self) -> usize {
        self.inner.num_actions()
    }

    #[getter]
    fn active_count(&self) -> usize {
        self.inner.active_count()
    }

    /// Index of the deciding player the pool scores for.
    #[getter]
    fn hero_index(&self) -> usize {
        self.inner.hero_index()
    }

    /// Acting player index per slot (-1 for slots no longer active). The
    /// encoded observation of an active slot is from this player's
    /// perspective — value-at-leaf scoring flips V for non-hero actors.
    fn acting_players(&self) -> Vec<i64> {
        self.inner.acting_players()
    }

    /// Root action index per slot (layout is (world, action, rollout)).
    fn root_actions(&self) -> Vec<usize> {
        self.inner.root_actions()
    }

    /// Register the v11 observation layout for typed CSR batch rollouts.
    #[pyo3(signature = (layout, action_overflow="error"))]
    fn set_observation_layout(
        &mut self,
        py: Python<'_>,
        layout: Py<ObservationLayout>,
        action_overflow: &str,
    ) -> PyResult<()> {
        // compatibility: remove in 0.4.0 (retire-v11-flat)
        crate::agent::observation_limits::warn_retire_v11(
            py,
            "RolloutPool.set_observation_layout",
        )?;
        let config = observation_batch::config(&layout.borrow(py), action_overflow)?;
        self.config = config;
        self.packed_layout = Some(layout);
        Ok(())
    }

    /// Encode observations for every active slot into one immutable v11 batch.
    fn encode_active_batch(&mut self, py: Python<'_>) -> PyResult<(Vec<usize>, ObservationBatch)> {
        self.run_active_batch(py, |inner, write| inner.encode_active_into(write))
    }

    /// Step every active slot and return the still-active indices with one v11 batch.
    fn step_active_batch(
        &mut self,
        py: Python<'_>,
        actions: Vec<i64>,
    ) -> PyResult<(Vec<usize>, ObservationBatch)> {
        self.run_active_batch(py, |inner, write| inner.step_active_into(&actions, write))
    }

    /// Finish all still-active slots with engine-side random play to
    /// terminal (hybrid rollouts). Returns the number of slots finished.
    fn finish_random(&mut self, py: Python<'_>) -> PyResult<usize> {
        let inner = &mut self.inner;
        py.allow_threads(|| inner.finish_random().map_err(map_agent_err))
    }

    /// (scores, simulations, cap_hits) — mean playout score per root action.
    fn scores(&self) -> (Vec<f64>, u64, u64) {
        self.inner.scores()
    }
}

pub fn register_vector_env_bindings(m: &Bound<'_, PyModule>) -> PyResult<()> {
    super::observation_batch::register(m)?;
    m.add_class::<PyVectorEnv>()?;
    m.add_class::<PySlotLoad>()?;
    m.add_class::<SlotLoadResult>()?;
    m.add_class::<PyRolloutPool>()
}

pub(crate) fn parse_player_policies(values: Option<Vec<String>>) -> PyResult<[PlayerPolicy; 2]> {
    let Some(values) = values else {
        return Ok([PlayerPolicy::Agent; 2]);
    };
    parse_policy_pair(values)
}

fn parse_policy_pair(values: Vec<String>) -> PyResult<[PlayerPolicy; 2]> {
    let [a, b]: [String; 2] = values
        .try_into()
        .map_err(|_| PyValueError::new_err("player_policies requires exactly two seats"))?;
    let parse = |name: String| {
        name.parse()
            .map_err(|error: AgentError| PyValueError::new_err(error.0))
    };
    Ok([parse(a)?, parse(b)?])
}

fn mutable_slice_from_buffer<'py, T: Element>(
    py: Python<'py>,
    buffer: &'py PyBuffer<T>,
    key: &'static str,
) -> PyResult<&'py mut [T]> {
    let cells = buffer.as_mut_slice(py).ok_or_else(|| {
        PyValueError::new_err(format!("buffer '{key}' must be writable and C-contiguous"))
    })?;
    let ptr = cells.as_ptr() as *mut T;
    let len = cells.len();
    // SAFETY: `as_mut_slice` guarantees writable C-contiguous storage for `T`.
    Ok(unsafe { slice::from_raw_parts_mut(ptr, len) })
}

fn typed_numpy_buffer<'py, T: Element>(
    py: Python<'py>,
    array: &'py Py<PyAny>,
    key: &'static str,
) -> PyResult<PyBuffer<T>> {
    PyBuffer::<T>::get_bound(array.bind(py))
        .map_err(|err| PyTypeError::new_err(format!("invalid buffer '{key}': {err}")))
}

fn send_slice_from_buffer<'py, T: Element>(
    py: Python<'py>,
    buffer: &'py PyBuffer<T>,
    key: &'static str,
) -> PyResult<SendSlice<T>> {
    let data = mutable_slice_from_buffer(py, buffer, key)?;
    Ok(SendSlice::from_mut_slice(data, key))
}

#[derive(Clone, Copy)]
struct SendSlice<T> {
    ptr: *mut T,
    len: usize,
    field: &'static str,
}

// SAFETY: SendSlice wraps a raw pointer into a Python-owned numpy buffer.
// The GIL is released before use (py.allow_threads), and each env index
// writes to disjoint rows, so no aliasing occurs.
unsafe impl<T> Send for SendSlice<T> {}
unsafe impl<T> Sync for SendSlice<T> {}

impl<T> SendSlice<T> {
    fn from_mut_slice(data: &mut [T], field: &'static str) -> Self {
        Self {
            ptr: data.as_mut_ptr(),
            len: data.len(),
            field,
        }
    }

    fn element_ptr(&self, index: usize) -> Result<*mut T, AgentError> {
        if index >= self.len {
            return Err(AgentError(format!(
                "index {index} for '{}' out of bounds (total={})",
                self.field, self.len
            )));
        }
        // SAFETY: bounds are checked above.
        Ok(unsafe { self.ptr.add(index) })
    }
}

struct SendWriteBuffers<'a> {
    rows: Option<&'a PackedWriters>,
    encoding_nanos: &'a AtomicU64,
    outcomes: StepOutcomeWriter,
}

struct StepOutcomeWriter {
    rewards: SendSlice<f64>,
    terminated: SendSlice<u8>,
    truncated: SendSlice<u8>,
}

struct StepOutcomeWrite {
    reward_ptr: *mut f64,
    terminated_ptr: *mut u8,
    truncated_ptr: *mut u8,
    reward: f64,
    terminated: bool,
    truncated: bool,
}

// SAFETY: The checked destinations point into the buffers held by
// with_step_outcomes, and different slots use disjoint destinations.
unsafe impl Send for StepOutcomeWrite {}

impl StepOutcomeWriter {
    fn stage(
        &self,
        slot: usize,
        reward: f64,
        terminated: bool,
        truncated: bool,
    ) -> Result<StepOutcomeWrite, AgentError> {
        Ok(StepOutcomeWrite {
            reward_ptr: self.rewards.element_ptr(slot)?,
            terminated_ptr: self.terminated.element_ptr(slot)?,
            truncated_ptr: self.truncated.element_ptr(slot)?,
            reward,
            terminated,
            truncated,
        })
    }
}

impl StepOutcomeWrite {
    fn publish(self) {
        // SAFETY: the checked destinations are still held by with_step_outcomes.
        unsafe {
            *self.reward_ptr = self.reward;
            *self.terminated_ptr = self.terminated as u8;
            *self.truncated_ptr = self.truncated as u8;
        }
    }
}

impl SendWriteBuffers<'_> {
    fn write_opening(
        &self,
        slot: usize,
        obs: Option<&Observation>,
        terminal: bool,
        config: &ObservationEncoderConfig,
    ) -> Result<(), ObservationWriteError> {
        match obs {
            Some(obs) => {
                self.write_encoded_row(slot, 0.0, terminal, false, |rows| rows.append(obs, config))
            }
            None => self
                .write_step_state(slot, 0.0, false, false)
                .map_err(ObservationWriteError::from),
        }
    }

    fn write_step_state(
        &self,
        env_index: usize,
        reward: f64,
        terminated: bool,
        truncated: bool,
    ) -> Result<(), AgentError> {
        self.outcomes
            .stage(env_index, reward, terminated, truncated)?
            .publish();
        Ok(())
    }

    fn write_encoded_row(
        &self,
        env_index: usize,
        reward: f64,
        terminated: bool,
        truncated: bool,
        encode: impl FnOnce(&mut PackedRows) -> Result<(), ObservationEncodeError>,
    ) -> Result<(), ObservationWriteError> {
        if let Some(rows) = self.rows {
            let started = Instant::now();
            let encoded = rows.append(env_index, |rows| Ok(encode(rows)?));
            self.encoding_nanos
                .fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
            encoded?;
        }
        self.write_step_state(env_index, reward, terminated, truncated)
            .map_err(ObservationWriteError::from)
    }
}

fn with_step_outcomes<R>(
    py: Python<'_>,
    step_state: &StepStateBuffers,
    run: impl FnOnce(StepOutcomeWriter) -> PyResult<R>,
) -> PyResult<R> {
    let rewards_buffer = typed_numpy_buffer::<f64>(py, &step_state.rewards, "rewards")?;
    let terminated_buffer = typed_numpy_buffer::<u8>(py, &step_state.terminated, "terminated")?;
    let truncated_buffer = typed_numpy_buffer::<u8>(py, &step_state.truncated, "truncated")?;
    for (key, shape) in [
        ("rewards", rewards_buffer.shape()),
        ("terminated", terminated_buffer.shape()),
        ("truncated", truncated_buffer.shape()),
    ] {
        if shape != step_state.shape {
            return Err(PyValueError::new_err(format!(
                "{key} shape changed after registration: expected {:?}, got {shape:?}",
                step_state.shape
            )));
        }
    }
    run(StepOutcomeWriter {
        rewards: send_slice_from_buffer(py, &rewards_buffer, "rewards")?,
        terminated: send_slice_from_buffer(py, &terminated_buffer, "terminated")?,
        truncated: send_slice_from_buffer(py, &truncated_buffer, "truncated")?,
    })
}
