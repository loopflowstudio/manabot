//! Row capacities shared by v11 layout resolution and encoding.

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum CapacityRole {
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
            relations: 256, RowLimit, ["relation"];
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
#[cfg(feature = "python")]
pub(crate) use observation_limits;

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
            pub(crate) fn axis(self, axis: &str) -> Option<(usize, CapacityRole)> {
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
