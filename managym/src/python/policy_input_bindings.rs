//! Bind one checkpoint to v11 input, then read immutable bytes without the GIL.
#![allow(clippy::useless_conversion)]

use super::layout_bindings::ObservationLayout;
use super::observation_batch::ObservationBatch;
use crate::policy_input::{
    Admission, FloatSlab, Options, Projection, ProjectionConfig, RecordVocabulary,
};
use pyo3::{exceptions::PyValueError, ffi, prelude::*};
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::sync::Arc;

#[pyclass(name = "_PolicyInput", frozen, module = "managym._managym")]
struct PolicyInput {
    layout: Py<ObservationLayout>,
    admission: Admission,
    projection: Projection,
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

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct Readings {
    columns: BTreeMap<String, Vec<String>>,
    name_rows: Vec<i64>,
    token_rows: Vec<i64>,
    number_rows: Vec<i64>,
    record_buckets: u32,
    fact_counts: Vec<i32>,
    fact_divisors: BTreeMap<i32, f32>,
    fact_kinds: i32,
    log_counts: Vec<f32>,
    rank_scale: f32,
    min_bucket: usize,
    min_fact_bucket: usize,
}

#[pyfunction]
#[pyo3(signature = (layout, *, definition_rows, definition_count, name_definitions, records, readings, include_own, read_memory, read_events, explicit_joins, slices=None))]
#[allow(clippy::too_many_arguments)]
fn _policy_input(
    py: Python<'_>,
    layout: Py<ObservationLayout>,
    definition_rows: Option<Vec<i64>>,
    definition_count: usize,
    name_definitions: Vec<i64>,
    records: Records,
    readings: Readings,
    include_own: bool,
    read_memory: bool,
    read_events: bool,
    explicit_joins: bool,
    slices: Option<Vec<(crate::cards::tokens::printed_programs::CatalogSliceKey, i64)>>,
) -> PyResult<PolicyInput> {
    let vocabulary = Arc::new(RecordVocabulary {
        names: records.names,
        tokens: records.tokens,
        token_namespace: records.token_namespace,
        name_namespace: records.name_namespace,
        restriction_namespace: records.restriction_namespace,
        ordinal_ids: records.ordinal_ids,
        name_ids: records.name_ids,
        named_details: records.named_details,
        restriction: records.restriction,
        programs: records.programs,
        effect_program_tokens: records.effect_program_tokens,
    });
    let (admission, projection) = {
        let schema = layout.borrow(py);
        let admission = Admission::new(
            &schema.arrays,
            definition_rows,
            definition_count,
            name_definitions,
            (!readings.name_rows.is_empty()).then(|| Arc::clone(&vocabulary)),
            include_own,
            read_memory,
            read_events,
        )
        .map_err(PyValueError::new_err)?;
        let projection = Projection::new(
            &schema.arrays,
            ProjectionConfig {
                explicit_joins,
                slices: slices.unwrap_or_default().into_iter().collect(),
                readings: readings.columns,
                vocabulary,
                name_rows: readings.name_rows,
                token_rows: readings.token_rows,
                number_rows: readings.number_rows,
                record_buckets: readings.record_buckets,
                fact_counts: readings.fact_counts,
                fact_divisors: readings.fact_divisors,
                fact_kinds: readings.fact_kinds,
                log_counts: readings.log_counts,
                rank_scale: readings.rank_scale,
                min_bucket: readings.min_bucket,
                min_fact_bucket: readings.min_fact_bucket,
            },
        )
        .map_err(PyValueError::new_err)?;
        (admission, projection)
    };
    Ok(PolicyInput {
        layout,
        admission,
        projection,
    })
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct LayoutOptions {
    capacities: BTreeMap<String, usize>,
    remap: Option<Vec<i64>>,
    attention: String,
    facts: String,
    value_token: bool,
    memory: bool,
    select_programs: bool,
    belief: Option<(usize, Vec<Vec<(bool, bool)>>)>,
}

// Prepared arrays may be writable NumPy views. The owner only exposes its
// allocation and never reads, resizes or lends out references to its elements.
enum Slab {
    AlignedFloats(FloatSlab),
    Floats(Vec<f32>),
    Indexes(Vec<i64>),
    Groups(Vec<i32>),
    Masks(Vec<u8>),
}

#[pyclass(name = "_PreparedBuffer", module = "managym._managym")]
struct PreparedBuffer(Slab);

#[pymethods]
impl PreparedBuffer {
    unsafe fn __getbuffer__(
        mut slf: PyRefMut<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        fn region<T>(values: &mut Vec<T>) -> (*mut c_void, isize) {
            (
                values.as_mut_ptr().cast(),
                (values.len() * size_of::<T>()) as isize,
            )
        }
        let (pointer, length) = match &mut slf.0 {
            Slab::AlignedFloats(values) => {
                let (pointer, elements) = values.raw_parts();
                (pointer.cast(), (elements * size_of::<f32>()) as isize)
            }
            Slab::Floats(values) => region(values),
            Slab::Indexes(values) => region(values),
            Slab::Groups(values) => region(values),
            Slab::Masks(values) => region(values),
        };
        // The buffer holds a reference to this owner, keeping the pointer live
        // until all consumers release it. The initialized bytes permit writes.
        if ffi::PyBuffer_FillInfo(view, slf.as_ptr(), pointer, length, 0, flags) < 0 {
            Err(PyErr::fetch(slf.py()))
        } else {
            Ok(())
        }
    }
}

type CompactAttentionBuffers = ([Py<PreparedBuffer>; 3], usize);
type PreparedBuffers = (
    [Py<PreparedBuffer>; 4],
    Vec<(String, usize, usize, Vec<usize>)>,
    Vec<usize>,
    Vec<usize>,
    Option<Py<PreparedBuffer>>,
    Option<CompactAttentionBuffers>,
    bool,
);

#[pymethods]
impl PolicyInput {
    fn admit(&self, py: Python<'_>, batch: &ObservationBatch) -> PyResult<()> {
        self.check_layout(py, batch)?;
        let tables = batch.packed(py);
        py.allow_threads(|| self.admission.check(|key| tables[key]))
            .map_err(PyValueError::new_err)
    }

    fn prepare(
        &self,
        py: Python<'_>,
        batch: &ObservationBatch,
        options: LayoutOptions,
        admit: bool,
    ) -> PyResult<PreparedBuffers> {
        self.check_layout(py, batch)?;
        let tables = batch.packed(py);
        let options = Options {
            capacities: options.capacities,
            remap: options.remap,
            attention: options.attention,
            facts: options.facts,
            value_token: options.value_token,
            memory: options.memory,
            select_programs: options.select_programs,
            belief: options.belief,
        };
        let out = py
            .allow_threads(|| {
                if admit {
                    self.admission.check_prefix(|key| tables[key])?;
                }
                let prepared =
                    self.projection
                        .prepare(&tables, &self.admission, batch.row_count(), &options);
                if admit && prepared.is_err() {
                    // Invalid keys take the full admission path for the original
                    // sorted diagnostics, without repeating hot-path lookups.
                    self.admission.check(|key| tables[key])?;
                }
                prepared
            })
            .map_err(PyValueError::new_err)?;
        let slabs = [
            Py::new(py, PreparedBuffer(Slab::AlignedFloats(out.floats)))?,
            Py::new(py, PreparedBuffer(Slab::Indexes(out.indexes)))?,
            Py::new(py, PreparedBuffer(Slab::Groups(out.groups)))?,
            Py::new(py, PreparedBuffer(Slab::Masks(out.masks)))?,
        ];
        let arrays = out
            .arrays
            .into_iter()
            .map(|a| (a.name, a.dtype, a.start, a.shape))
            .collect();
        let definitions = out
            .definitions
            .map(|rows| Py::new(py, PreparedBuffer(Slab::Indexes(rows))))
            .transpose()?;
        let compact_attention = if let Some(compact) = out.compact_attention {
            Some((
                [
                    Py::new(py, PreparedBuffer(Slab::Indexes(compact.batches)))?,
                    Py::new(py, PreparedBuffer(Slab::Indexes(compact.slots)))?,
                    Py::new(py, PreparedBuffer(Slab::Floats(compact.key_mask)))?,
                ],
                compact.width,
            ))
        } else {
            None
        };
        Ok((
            slabs,
            arrays,
            out.fact_lengths,
            out.effect_lengths,
            definitions,
            compact_attention,
            out.legal_support,
        ))
    }
}

impl PolicyInput {
    fn check_layout(&self, py: Python<'_>, batch: &ObservationBatch) -> PyResult<()> {
        if !batch.matches_layout(py, &self.layout.borrow(py)) {
            return Err(PyValueError::new_err(
                "native observation layout differs from policy",
            ));
        }
        if self.projection.explicit_joins() {
            batch.check_retained_program_capacity(py)?;
            let layout = batch.layout(py);
            let layout = layout.borrow(py);
            for (table, column) in [
                ("facts", "program_role"),
                ("actions", "reads_own_program"),
                ("relations", "asks"),
                ("relations", "reads_own_program"),
            ] {
                if !layout.supplies_column(table, column) {
                    return Err(PyValueError::new_err(format!(
                        "explicit_joins requires packed column {table}.{column}"
                    )));
                }
            }
        }
        Ok(())
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // add_function also appends to __all__, which managym re-exports.
    module.setattr(
        "_PreparedBuffer",
        module.py().get_type_bound::<PreparedBuffer>(),
    )?;
    module.setattr("_policy_input", wrap_pyfunction!(_policy_input, module)?)
}
