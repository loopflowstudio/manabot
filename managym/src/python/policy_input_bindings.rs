//! Bind one checkpoint to v11 input, then read immutable bytes without the GIL.
#![allow(clippy::useless_conversion)]

use super::layout_bindings::ObservationLayout;
use super::observation_batch::ObservationBatch;
use crate::agent::observation_encoder::InputLayout;
use crate::policy_input::{Admission, RecordVocabulary};
use pyo3::{exceptions::PyValueError, prelude::*};

#[pyclass(name = "_PolicyInput", frozen, module = "managym._managym")]
struct PolicyInput {
    layout: Py<ObservationLayout>,
    admission: Admission,
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Records {
    names: Vec<i64>,
    tokens: Vec<i64>,
    token_namespace: i32,
    name_namespace: i32,
    restriction_namespace: i32,
    ordinal_ids: Vec<i32>,
    name_ids: Vec<i32>,
    named_details: Vec<i32>,
    restriction: i32,
    programs: Vec<i32>,
    effect_program_tokens: Vec<i32>,
}

#[pyfunction]
#[pyo3(signature = (layout, *, definition_rows, definition_count, name_definitions, records, include_own, read_memory, read_events))]
#[allow(clippy::too_many_arguments)]
fn _policy_input(
    py: Python<'_>,
    layout: Py<ObservationLayout>,
    definition_rows: Option<Vec<i64>>,
    definition_count: usize,
    name_definitions: Vec<i64>,
    records: Option<Records>,
    include_own: bool,
    read_memory: bool,
    read_events: bool,
) -> PyResult<PolicyInput> {
    let records = records.map(|value| RecordVocabulary {
        names: value.names,
        tokens: value.tokens,
        token_namespace: value.token_namespace,
        name_namespace: value.name_namespace,
        restriction_namespace: value.restriction_namespace,
        ordinal_ids: value.ordinal_ids,
        name_ids: value.name_ids,
        named_details: value.named_details,
        restriction: value.restriction,
        programs: value.programs,
        effect_program_tokens: value.effect_program_tokens,
    });
    let admission = {
        let schema = layout.borrow(py);
        if schema.config.layout != InputLayout::OneToken {
            return Err(PyValueError::new_err(
                "native observation layout differs from policy",
            ));
        }
        Admission::new(
            &schema.arrays,
            definition_rows,
            definition_count,
            name_definitions,
            records,
            include_own,
            read_memory,
            read_events,
        )
        .map_err(PyValueError::new_err)?
    };
    Ok(PolicyInput { layout, admission })
}

#[pymethods]
impl PolicyInput {
    fn admit(&self, py: Python<'_>, batch: &ObservationBatch) -> PyResult<()> {
        if !batch.matches_layout(py, &self.layout.borrow(py)) {
            return Err(PyValueError::new_err(
                "native observation layout differs from policy",
            ));
        }
        let tables = batch.packed(py);
        py.allow_threads(|| self.admission.check(|key| tables[key]))
            .map_err(PyValueError::new_err)
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // add_function also appends to __all__, which managym re-exports.
    module.setattr("_policy_input", wrap_pyfunction!(_policy_input, module)?)
}
