//! Row capacities shared by v11 layout resolution and encoding.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CapacityRole {
    ObjectStride,
    RowLimit,
}

// One declaration supplies native defaults, axis resolution and Python fields.
macro_rules! observation_limits {
    ($declare:ident) => {
        $declare! {
            cards_per_player: 60, ObjectStride, ["card", "definition"];
            permanents_per_player: 256, ObjectStride, ["permanent"];
            stack_objects: 32, ObjectStride, ["stack"];
            actions: 512, RowLimit, ["action"];
            events: 32, RowLimit, ["event"];
            facts: 2048, RowLimit, ["fact"];
            relations: 1024, RowLimit, ["relation"];
            effects: 128, RowLimit, ["effect"];
            effect_details: 4096, RowLimit, ["detail"];
            effect_members: 2048, RowLimit, ["membership"];
            decision_records: 0, RowLimit, ["opponent_record"];
            decision_references: 0, RowLimit, ["opponent_reference"];
            decision_reference_details: 0, RowLimit, ["opponent_reference_detail"];
            decision_members: 0, RowLimit, ["opponent_member"];
        }
    };
}

macro_rules! declare_limits {
    ($($field:ident: $default:literal, $role:ident, [$($axis:literal),+];)+) => {
        /// Immutable row capacities used by a resolved v11 observation layout.
        #[cfg_attr(feature = "python", pyo3::pyclass(frozen, get_all, module = "managym"))]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct ObservationLimits {
            $(pub $field: usize,)+
        }

        impl Default for ObservationLimits {
            fn default() -> Self {
                Self { $($field: $default,)+ }
            }
        }

        impl ObservationLimits {
            pub fn axis(self, axis: &str) -> Option<(usize, CapacityRole)> {
                match axis {
                    $($($axis)|+ => Some((self.$field, CapacityRole::$role)),)+
                    _ => None,
                }
            }

            pub(crate) fn validate(self) -> Result<(), String> {
                $(
                    if $default != 0 && self.$field == 0 {
                        return Err(format!("{} capacity must be positive", stringify!($field)));
                    }
                )+
                let memory = self.decision_memory();
                if memory.contains(&0) && memory.iter().any(|&n| n != 0) {
                    return Err("decision memory requires all companion capacities".into());
                }
                Ok(())
            }
        }
    };
}
observation_limits!(declare_limits);

impl ObservationLimits {
    pub(crate) fn decision_memory(self) -> [usize; 4] {
        [
            self.decision_records,
            self.decision_references,
            self.decision_reference_details,
            self.decision_members,
        ]
    }
}

/// Warn the Python caller of a v11 flat policy input entry point.
// compatibility: remove in 0.4.0 (retire-v11-flat)
#[cfg(feature = "python")]
pub fn warn_retire_v11(py: pyo3::Python<'_>, name: &str) -> pyo3::PyResult<()> {
    pyo3::PyErr::warn_bound(
        py,
        &py.get_type_bound::<pyo3::exceptions::PyDeprecationWarning>(),
        &format!("{name} is deprecated: the v11 flat policy input is removed in 0.4.0; the Scene replacement is published in 0.4.0"),
        1,
    )
}

#[cfg(feature = "python")]
mod python {
    use super::{warn_retire_v11, ObservationLimits};
    use pyo3::{exceptions::PyValueError, prelude::*, types::PyTuple};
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
                #[allow(clippy::too_many_arguments)] // One keyword per native limit.
                fn new(py: Python<'_>, $($field: usize),+) -> PyResult<Self> {
                    // compatibility: remove in 0.4.0 (retire-v11-flat)
                    warn_retire_v11(py, "ObservationLimits")?;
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

                pub fn __repr__(&self) -> String {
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
}
