//! Dictionary discovery of native observation encodings, without constructing an Env.
// PyO3's #[pyfunction] wrappers trigger false-positive `useless_conversion`.
#![allow(clippy::useless_conversion)]
use crate::agent::{
    observation_layout::{self as native_layout, ObservationLayoutConfig, ValueLayout},
    observation_limits::{observation_limits, CapacityRole, ObservationLimits},
};
use native_layout::ArrayLayout;
use pyo3::{
    exceptions::{PyDeprecationWarning, PyValueError},
    prelude::*,
    types::{PyDict, PyTuple},
};
use std::{
    collections::{hash_map::DefaultHasher, BTreeMap},
    hash::{Hash, Hasher},
};

macro_rules! bind_limits {
    ($($field:ident: $default:literal, $role:ident, [$($axis:literal),+];)+) => {
        #[pymethods]
        impl ObservationLimits {
            #[new]
            #[pyo3(signature = (*, $($field=$default),+))]
            fn new($($field: usize),+) -> PyResult<Self> {
                let limits = Self { $($field,)+ };
                limits.validate().map_err(PyValueError::new_err)?;
                Ok(limits)
            }

            fn as_dict(&self) -> BTreeMap<&'static str, usize> {
                BTreeMap::from([ $((stringify!($field), self.$field),)+ ])
            }

            fn __eq__(&self, other: &Self) -> bool {
                self == other
            }

            fn __hash__(&self) -> u64 {
                let mut hasher = DefaultHasher::new();
                self.hash(&mut hasher);
                hasher.finish()
            }

            fn __repr__(&self) -> String {
                let fields = [ $(format!("{}={}", stringify!($field), self.$field),)+ ];
                format!("ObservationLimits({})", fields.join(", "))
            }

            fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<PyObject> {
                let py = slf.py();
                let new = py.import_bound("copyreg")?.getattr("__newobj_ex__")?;
                Ok((new, (slf.get_type(), PyTuple::empty_bound(py), slf.borrow().as_dict())).into_py(py))
            }
        }
    };
}
observation_limits!(bind_limits);

fn value_dict<'py>(py: Python<'py>, layout: &ValueLayout) -> PyResult<Bound<'py, PyDict>> {
    let value = PyDict::new_bound(py);
    value.set_item("kind", layout.kind.name())?;
    if let Some(scale) = layout.kind.scale() {
        value.set_item("scale", scale)?;
    }
    if let Some(size) = layout.kind.size() {
        value.set_item("size", size)?;
    }
    value.set_item("encoding", layout.encoding)?;
    value.set_item("range", layout.range)?;
    Ok(value)
}

/// Column names, value encodings and fixed extents of each encoded array.
///
/// Variable axes have a caller-selected capacity; seats are viewer-relative.
#[pyfunction]
#[pyo3(signature = (*, policy_history=false, decision_memory=false))]
fn observation_layout(
    py: Python<'_>,
    policy_history: bool,
    decision_memory: bool,
) -> PyResult<PyObject> {
    let mut arrays = native_layout::observation_layout(policy_history);
    if decision_memory {
        arrays.extend(native_layout::decision_memory_layout());
    }
    arrays_dict(py, &arrays)
}

fn arrays_dict(py: Python<'_>, arrays: &BTreeMap<String, ArrayLayout>) -> PyResult<PyObject> {
    let out = PyDict::new_bound(py);
    for (key, array) in arrays {
        let value = PyDict::new_bound(py);
        value.set_item("axes", &array.axes)?;
        value.set_item("shape", &array.shape)?;
        value.set_item("dtype", array.dtype)?;
        let columns = PyDict::new_bound(py);
        for column in &array.columns {
            let metadata = value_dict(py, &column.value)?;
            metadata.set_item("index", column.index)?;
            columns.set_item(column.name, metadata)?;
        }
        value.set_item("columns", columns)?;
        value.set_item("row_kinds", &array.row_kinds)?;
        value.set_item("row_kind_names", &array.row_kind_names)?;
        if key == "effect_details" {
            let tokens: BTreeMap<_, _> = crate::agent::shared_effects::PROGRAM_DETAIL_KINDS
                .into_iter()
                .map(|(name, token)| (array.row_kind_names[name], token as u16))
                .collect();
            value.set_item("program_token_kinds", tokens)?;
        }
        if let Some(element) = &array.element {
            value.set_item("element", value_dict(py, element)?)?;
        }
        out.set_item(key, value)?;
    }
    Ok(out.into())
}

/// Physical row boundaries for a configured CSR table.
#[derive(Clone, Copy)]
pub struct PackedTableLayout {
    pub seat_axis: bool,
    pub capacity: usize,
    pub stride: usize,
}

impl PackedTableLayout {
    fn new(key: &str, array: &ArrayLayout) -> PyResult<Self> {
        let seat_axis = array.packed_seat_axis(key);
        let axis = usize::from(seat_axis);
        let capacity = array.shape[axis].expect("resolved capacity");
        let fields = array.packed_fields(key);
        let stride = if array.element.is_some() {
            array.shape[axis + 1..]
                .iter()
                .try_fold(fields[0].storage.bytes(), |bytes, extent| {
                    bytes.checked_mul(extent.expect("resolved extent"))
                })
                .ok_or_else(|| PyValueError::new_err("packed row stride exceeds address space"))?
        } else {
            fields.iter().map(|field| field.storage.bytes()).sum()
        };
        Ok(Self {
            seat_axis,
            capacity,
            stride,
        })
    }
}

/// Resolved policy input, shared by batch encoding and archive validation.
#[pyclass(frozen, module = "managym")]
#[derive(Clone)]
pub struct ObservationLayout {
    pub config: ObservationLayoutConfig,
    pub arrays: BTreeMap<String, ArrayLayout>,
    pub packed: BTreeMap<String, PackedTableLayout>,
    column_prefixes: BTreeMap<String, usize>,
}

impl ObservationLayout {
    pub fn from_config(config: ObservationLayoutConfig) -> PyResult<Self> {
        let arrays = native_layout::configured_arrays(&config).map_err(PyValueError::new_err)?;
        Self::from_arrays(config, arrays, BTreeMap::new())
    }

    pub(super) fn with_column_prefixes(
        mut self,
        column_prefixes: BTreeMap<String, usize>,
    ) -> PyResult<Self> {
        if column_prefixes.is_empty() {
            return Ok(self);
        }
        super::observation_batch::archive::validate_column_prefixes(
            &column_prefixes,
            self.config.policy_history,
        )?;
        for (key, &width) in &column_prefixes {
            if key == "retained_programs" && width == 0 {
                self.arrays.remove(key);
                continue;
            }
            let array = self
                .arrays
                .get_mut(key)
                .filter(|a| width < a.columns.len())
                .ok_or_else(|| PyValueError::new_err("invalid observation column prefix"))?;
            array.columns.truncate(width);
            *array.shape.last_mut().expect("feature axis") = Some(width);
        }
        Self::from_arrays(self.config, self.arrays, column_prefixes)
    }

    fn from_arrays(
        config: ObservationLayoutConfig,
        arrays: BTreeMap<String, ArrayLayout>,
        column_prefixes: BTreeMap<String, usize>,
    ) -> PyResult<Self> {
        let packed = arrays
            .iter()
            .filter(|(key, _)| !key.ends_with("_valid"))
            .map(|(key, array)| Ok((key.clone(), PackedTableLayout::new(key, array)?)))
            .collect::<PyResult<_>>()?;
        Ok(Self {
            config,
            arrays,
            packed,
            column_prefixes,
        })
    }

    pub(super) fn same_layout(&self, other: &Self) -> bool {
        self.config == other.config && self.column_prefixes == other.column_prefixes
    }
    fn accepts_extents(
        &self,
        array: &ArrayLayout,
        shape: impl ExactSizeIterator<Item = Option<usize>>,
        column_prefix: bool,
    ) -> bool {
        shape.len() == array.shape.len()
            && array
                .axes
                .iter()
                .zip(&array.shape)
                .zip(shape)
                .enumerate()
                .all(|(index, ((axis, expected), actual))| {
                    let Some(actual) = actual else { return false };
                    if self
                        .config
                        .limits
                        .axis(axis)
                        .is_some_and(|(_, role)| role == CapacityRole::RowLimit)
                    {
                        return actual > 0;
                    }
                    let expected = expected.expect("resolved extent");
                    if column_prefix && index + 1 == array.shape.len() && !array.columns.is_empty()
                    {
                        (1..=expected).contains(&actual)
                    } else {
                        actual == expected
                    }
                })
    }
}

#[pymethods]
impl ObservationLayout {
    #[new]
    #[pyo3(signature = (*, policy_input_version=11, policy_history=false, focus_objects=None, limits=None, max_focus_objects=None, max_cards_per_player=None, max_permanents_per_player=None, max_stack_objects=None, max_actions=None, max_events=None, max_facts=None, max_decision_records=None, max_decision_references=None, max_decision_reference_details=None, max_decision_members=None))]
    fn new(
        py: Python<'_>,
        policy_input_version: u8,
        policy_history: bool,
        focus_objects: Option<usize>,
        limits: Option<ObservationLimits>,
        max_focus_objects: Option<usize>,
        max_cards_per_player: Option<usize>,
        max_permanents_per_player: Option<usize>,
        max_stack_objects: Option<usize>,
        max_actions: Option<usize>,
        max_events: Option<usize>,
        max_facts: Option<usize>,
        max_decision_records: Option<usize>,
        max_decision_references: Option<usize>,
        max_decision_reference_details: Option<usize>,
        max_decision_members: Option<usize>,
    ) -> PyResult<Self> {
        if policy_input_version != 11 {
            return Err(PyValueError::new_err(format!("unsupported policy input v{policy_input_version}; v0.2.7 is the last release supporting v9-v10, and ac601834d is the last revision supporting v1-v8")));
        }
        // Compatibility graph for the flat layout keywords, removable in 0.4.0.
        let mut legacy = ObservationLimits::default();
        let overrides = [
            (&mut legacy.cards_per_player, max_cards_per_player),
            (&mut legacy.permanents_per_player, max_permanents_per_player),
            (&mut legacy.stack_objects, max_stack_objects),
            (&mut legacy.actions, max_actions),
            (&mut legacy.events, max_events),
            (&mut legacy.facts, max_facts),
            (&mut legacy.decision_records, max_decision_records),
            (&mut legacy.decision_references, max_decision_references),
            (
                &mut legacy.decision_reference_details,
                max_decision_reference_details,
            ),
            (&mut legacy.decision_members, max_decision_members),
        ];
        let flat_limits = overrides.iter().any(|(_, value)| value.is_some());
        if limits.is_some() && flat_limits {
            return Err(PyValueError::new_err(
                "limits and flat max_* limits cannot be combined",
            ));
        }
        if focus_objects.is_some() && max_focus_objects.is_some() {
            return Err(PyValueError::new_err(
                "focus_objects and max_focus_objects cannot be combined",
            ));
        }
        if flat_limits || max_focus_objects.is_some() {
            PyErr::warn_bound(
                py,
                &py.get_type_bound::<PyDeprecationWarning>(),
                "ObservationLayout max_* keywords are deprecated and will be removed in 0.4.0; use limits= and focus_objects=",
                1,
            )?;
        }
        for (field, value) in overrides {
            if let Some(value) = value {
                *field = value;
            }
        }
        Self::from_config(ObservationLayoutConfig {
            policy_history,
            limits: limits.unwrap_or(legacy),
            focus_objects: focus_objects
                .or(max_focus_objects)
                .unwrap_or_else(|| ObservationLayoutConfig::default().focus_objects),
        })
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.same_layout(other)
    }

    fn __hash__(&self) -> u64 {
        let mut hasher = DefaultHasher::new();
        self.config.hash(&mut hasher);
        self.column_prefixes.hash(&mut hasher);
        hasher.finish()
    }

    fn __repr__(&self) -> String {
        let history = if self.policy_history() {
            "True"
        } else {
            "False"
        };
        format!(
            "ObservationLayout(policy_history={}, focus_objects={}, limits={})",
            history,
            self.focus_objects(),
            self.limits().__repr__(),
        )
    }

    // Spaces travel with policies through deepcopy, pickle (all protocols) and spawned workers.
    fn __reduce__(slf: &Bound<'_, Self>) -> PyResult<PyObject> {
        let py = slf.py();
        let layout = slf.borrow();
        let c = layout.config;
        if !layout.column_prefixes.is_empty() {
            let restore = py
                .import_bound("managym._managym")?
                .getattr("_restore_observation_layout")?;
            return Ok((
                restore,
                (
                    c.policy_history,
                    c.focus_objects,
                    Py::new(py, c.limits)?,
                    layout.column_prefixes.clone(),
                ),
            )
                .into_py(py));
        }
        let kwargs = PyDict::new_bound(py);
        kwargs.set_item("policy_input_version", 11)?;
        kwargs.set_item("policy_history", c.policy_history)?;
        kwargs.set_item("focus_objects", c.focus_objects)?;
        kwargs.set_item("limits", Py::new(py, c.limits)?)?;
        let new = py.import_bound("copyreg")?.getattr("__newobj_ex__")?;
        Ok((new, (slf.get_type(), PyTuple::empty_bound(py), kwargs)).into_py(py))
    }

    #[getter]
    fn limits(&self) -> ObservationLimits {
        self.config.limits
    }

    #[getter]
    fn focus_objects(&self) -> usize {
        self.config.focus_objects
    }

    #[getter]
    fn policy_history(&self) -> bool {
        self.config.policy_history
    }

    /// Whether a saved shape agrees with the model's fixed axes.
    #[pyo3(signature = (key, shape, *, column_prefix=false))]
    fn accepts_shape(&self, key: &str, shape: Vec<usize>, column_prefix: bool) -> bool {
        self.arrays.get(key).is_some_and(|array| {
            self.accepts_extents(array, shape.into_iter().map(Some), column_prefix)
        })
    }

    /// Whether a layout supplies compatible model input and object coordinates.
    /// Archived feature tables may supply a prefix of the current columns.
    pub(super) fn accepts_layout(&self, other: &Self) -> bool {
        self.same_layout(other)
            || (self.config.policy_history == other.config.policy_history
                && self
                    .arrays
                    .keys()
                    .filter(|key| key.as_str() != "retained_programs")
                    .eq(other
                        .arrays
                        .keys()
                        .filter(|key| key.as_str() != "retained_programs"))
                && self
                    .arrays
                    .iter()
                    .filter(|(key, _)| key.as_str() != "retained_programs")
                    .all(|(key, array)| {
                        other.arrays.get(key).is_some_and(|source| {
                            array.axes == source.axes
                                && array.dtype == source.dtype
                                && self.accepts_extents(array, source.shape.iter().copied(), true)
                        })
                    }))
    }

    /// Whether this layout supplies the named logical feature column.
    pub(super) fn supplies_column(&self, key: &str, column: &str) -> bool {
        self.arrays
            .get(key)
            .is_some_and(|array| array.columns.iter().any(|field| field.name == column))
    }

    /// Buffers on each variable axis and their row dimensions before batching.
    #[getter]
    fn axis_buffers(&self) -> BTreeMap<&'static str, Vec<(String, usize)>> {
        let mut buffers = BTreeMap::new();
        for (key, array) in &self.arrays {
            if let Some((axis, dimension)) = crate::agent::observation_extents::row_axis(key, array)
            {
                buffers
                    .entry(axis)
                    .or_insert_with(Vec::new)
                    .push((key.clone(), dimension - 1));
            }
        }
        buffers
    }

    #[getter]
    fn arrays(&self, py: Python<'_>) -> PyResult<PyObject> {
        arrays_dict(py, &self.arrays)
    }

    /// Divisor of each fact kind's raw CSR payload in its logical v11 columns.
    #[getter]
    fn csr_fact_divisors(&self) -> BTreeMap<u8, u8> {
        crate::agent::observation_encoder::FactKind::ALL
            .into_iter()
            .map(|kind| (kind as u8, kind.payload_divisor()))
            .collect()
    }

    /// Physical fields of each v11 CSR record: name, NumPy dtype and logical column.
    #[getter]
    fn csr_fields(&self) -> BTreeMap<&str, Vec<(&str, &str, usize)>> {
        self.arrays
            .iter()
            .filter(|(key, _)| !key.ends_with("_valid"))
            .map(|(key, array)| {
                (
                    key.as_str(),
                    array
                        .packed_fields(key)
                        .into_iter()
                        .map(|f| (f.name, f.storage.dtype(), f.index))
                        .collect(),
                )
            })
            .collect()
    }

    #[getter]
    fn shapes(&self, py: Python<'_>) -> PyResult<PyObject> {
        let out = PyDict::new_bound(py);
        for (key, array) in &self.arrays {
            if key == "retained_programs" {
                continue;
            }
            out.set_item(
                key,
                PyTuple::new_bound(py, array.shape.iter().map(|extent| extent.unwrap())),
            )?;
        }
        Ok(out.into())
    }

    #[getter]
    fn dtypes(&self) -> BTreeMap<String, &str> {
        self.arrays
            .iter()
            .filter(|(key, _)| key.as_str() != "retained_programs")
            .map(|(k, a)| (k.clone(), a.dtype))
            .collect()
    }
}

#[pyfunction]
fn _restore_observation_layout(
    policy_history: bool,
    focus_objects: usize,
    limits: ObservationLimits,
    column_prefixes: BTreeMap<String, usize>,
) -> PyResult<ObservationLayout> {
    ObservationLayout::from_config(ObservationLayoutConfig {
        policy_history,
        focus_objects,
        limits,
    })?
    .with_column_prefixes(column_prefixes)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<ObservationLimits>()?;
    module.add_class::<ObservationLayout>()?;
    module.add_function(wrap_pyfunction!(observation_layout, module)?)?;
    module.setattr(
        "_restore_observation_layout",
        wrap_pyfunction!(_restore_observation_layout, module)?,
    )?;
    Ok(())
}
