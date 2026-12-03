//! Scalar adapter over the same viewer-observation selector used by VectorEnv.
// PyO3's generated wrappers trigger the same false positive as the other bindings.
#![allow(clippy::useless_conversion)]

use crate::{
    agent::{
        heuristic::{Heuristic, RemovalTiming},
        observation::Observation,
    },
    python::bindings::PyObservation,
};
use pyo3::{exceptions::PyValueError, prelude::*, types::PyModule};

#[pyclass(name = "Heuristic")]
pub struct PyHeuristic {
    inner: Heuristic,
    max_actions: Option<usize>,
    timing: RemovalTiming,
}
#[pymethods]
impl PyHeuristic {
    #[new]
    #[pyo3(signature = (max_actions=None))]
    fn new(max_actions: Option<usize>) -> PyResult<Self> {
        if max_actions == Some(0) {
            return Err(PyValueError::new_err(
                "heuristic max_actions must be positive",
            ));
        }
        Ok(Self {
            inner: Heuristic::default(),
            max_actions,
            timing: RemovalTiming::default(),
        })
    }
    fn select_action(&mut self, observation: &PyObservation) -> PyResult<usize> {
        let raw: Observation = observation.clone().into();
        self.inner
            .select_with_timing(&raw, self.max_actions, self.timing)
            .map_err(|e| PyValueError::new_err(e.0))
    }
    fn reset(&mut self) {
        self.inner.reset();
    }
}

fn removal_timing(name: &str) -> PyResult<RemovalTiming> {
    RemovalTiming::parse(name).ok_or_else(|| PyValueError::new_err("unsupported removal timing"))
}

#[pyfunction]
fn _heuristic_with_timing(max_actions: usize, timing: &str) -> PyResult<PyHeuristic> {
    let mut selector = PyHeuristic::new(Some(max_actions))?;
    selector.timing = removal_timing(timing)?;
    Ok(selector)
}

#[pyfunction]
fn _heuristic_removal_opportunities(
    observation: &PyObservation,
    timing: &str,
) -> PyResult<Vec<(i32, bool, bool)>> {
    let raw: Observation = observation.clone().into();
    Ok(Heuristic::removal_opportunities(
        &raw,
        removal_timing(timing)?,
    ))
}

pub(super) fn register_experiment(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.setattr(
        "_heuristic_with_timing",
        wrap_pyfunction!(_heuristic_with_timing, m)?,
    )?;
    m.setattr(
        "_heuristic_removal_opportunities",
        wrap_pyfunction!(_heuristic_removal_opportunities, m)?,
    )
}
