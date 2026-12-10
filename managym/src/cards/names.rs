//! Immutable public naming vocabulary, independent of deck admission.
//!
//! Installed entries come from real catalog definitions. A validated vocabulary
//! can also contain names without executable definitions; a learning join never
//! manufactures a card. Decisions and forks share entries and serialize only
//! their digest, so witness generation never copies the whole vocabulary.

use crate::state::card::CardDefId;
use std::{collections::BTreeSet, sync::Arc};

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[cfg_attr(feature = "python", pyo3::pyclass(frozen))]
pub struct NameCandidate {
    pub name: String,
    pub definition: Option<CardDefId>,
}

#[cfg(feature = "python")]
#[pyo3::pymethods]
impl NameCandidate {
    #[new]
    #[pyo3(signature = (name, definition=None))]
    fn py_new(name: String, definition: Option<u32>) -> pyo3::PyResult<Self> {
        if name.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err("empty card name"));
        }
        Ok(Self {
            name,
            definition: definition.map(crate::state::card::CardDefId),
        })
    }

    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    #[getter]
    fn definition(&self) -> Option<u32> {
        self.definition.map(|id| id.0)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct NameVocabulary {
    digest: String,
    #[serde(skip)]
    entries: Vec<NameCandidate>,
    #[serde(skip)]
    artifacts: Vec<usize>,
    #[serde(skip)]
    nonlands: Vec<usize>,
    #[serde(skip)]
    lands: Vec<usize>,
}

impl NameVocabulary {
    /// Bind an already validated source. This enforces representation invariants,
    /// not Oracle legality; provenance and the accepted universe belong to callers.
    pub fn new(entries: Vec<NameCandidate>) -> Arc<Self> {
        let none = BTreeSet::new();
        Self::with_subsets(entries, &none, &none, &none)
    }

    pub(super) fn with_subsets(
        mut entries: Vec<NameCandidate>,
        artifact_names: &BTreeSet<&str>,
        nonland_names: &BTreeSet<&str>,
        land_names: &BTreeSet<&str>,
    ) -> Arc<Self> {
        entries.sort_by(|a, b| a.name.cmp(&b.name));
        assert!(!entries.is_empty(), "empty naming vocabulary");
        assert!(
            entries.iter().all(|entry| !entry.name.is_empty()),
            "empty card name"
        );
        assert!(
            entries.windows(2).all(|pair| pair[0].name != pair[1].name),
            "duplicate card name"
        );
        let digest = blake3::hash(&serde_json::to_vec(&entries).expect("names serialize"))
            .to_hex()
            .to_string();
        let artifacts = entries
            .iter()
            .enumerate()
            .filter_map(|(row, entry)| artifact_names.contains(entry.name.as_str()).then_some(row))
            .collect();
        let nonlands = entries
            .iter()
            .enumerate()
            .filter_map(|(row, entry)| nonland_names.contains(entry.name.as_str()).then_some(row))
            .collect();
        let lands = entries
            .iter()
            .enumerate()
            .filter_map(|(row, entry)| land_names.contains(entry.name.as_str()).then_some(row))
            .collect();
        Arc::new(Self {
            digest,
            entries,
            artifacts,
            nonlands,
            lands,
        })
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    pub fn get(&self, index: usize) -> Option<&NameCandidate> {
        self.entries.get(index)
    }
    pub fn iter(&self) -> impl Iterator<Item = &NameCandidate> {
        self.entries.iter()
    }

    pub(crate) fn contains(&self, name: &str) -> bool {
        self.find(name).is_some()
    }

    pub(crate) fn find(&self, name: &str) -> Option<&NameCandidate> {
        self.entries
            .binary_search_by(|entry| entry.name.as_str().cmp(name))
            .ok()
            .map(|row| &self.entries[row])
    }
}

/// Most options a naming prompt offers. Larger scopes publish groups first.
pub const NAME_BRANCHING: usize = 64;

/// Which catalog names a naming prompt may offer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub enum NameFilter {
    #[default]
    Any,
    /// Artifact card names.
    ArtifactOnly,
    /// Names of cards that are not lands (CR 201.4).
    Nonland,
    /// Land card names (CR 201.4).
    Land,
}

impl NameFilter {
    fn is_any(&self) -> bool {
        *self == Self::Any
    }
}

/// A span of eligible names in sorted order. Filtered scopes index the
/// catalog's matching subset while published offers use global catalog rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub struct NameScope {
    pub start: usize,
    pub end: usize,
    #[serde(skip_serializing_if = "NameFilter::is_any")]
    pub filter: NameFilter,
}

/// One option of a naming prompt: a narrower group, or a vocabulary row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NameOption {
    Group(NameScope),
    Name(usize),
}

impl NameScope {
    pub fn artifact_only(&self) -> bool {
        self.filter == NameFilter::ArtifactOnly
    }

    pub fn nonland_only(&self) -> bool {
        self.filter == NameFilter::Nonland
    }

    pub fn land_only(&self) -> bool {
        self.filter == NameFilter::Land
    }

    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Whether this scope's prompt offers names rather than groups.
    pub fn is_leaf(&self) -> bool {
        self.len() <= NAME_BRANCHING
    }

    /// Number of options published for this scope: names for a leaf, groups
    /// otherwise.
    pub fn option_count(&self) -> usize {
        self.option_count_with(NAME_BRANCHING)
    }

    /// Option `index` of this scope's prompt; `None` when out of range.
    pub fn option(&self, index: usize) -> Option<NameOption> {
        self.option_with(index, NAME_BRANCHING)
    }

    /// Children form a deterministic, balanced, complete partition: the depth
    /// needed is the smallest `d` with `len <= b^d`; the scope splits into
    /// `k = ceil(len / b^(d-1))` children whose sizes differ by at most one, so
    /// every child fits in `d - 1` further levels and every name is reachable
    /// through exactly one path. `b` is a parameter only so tests can exercise
    /// deep trees with real vocabularies; play always uses `NAME_BRANCHING`.
    pub(crate) fn option_count_with(&self, branching: usize) -> usize {
        let len = self.len();
        if len <= branching {
            return len;
        }
        let mut capacity = branching;
        while capacity * branching < len {
            capacity *= branching;
        }
        len.div_ceil(capacity)
    }

    pub(crate) fn option_with(&self, index: usize, branching: usize) -> Option<NameOption> {
        let count = self.option_count_with(branching);
        if index >= count {
            return None;
        }
        let len = self.len();
        Some(if len <= branching {
            NameOption::Name(self.start + index)
        } else {
            NameOption::Group(NameScope {
                start: self.start + index * len / count,
                end: self.start + (index + 1) * len / count,
                filter: self.filter,
            })
        })
    }
}

impl NameVocabulary {
    /// The whole vocabulary, the root naming prompt.
    pub fn root(&self) -> NameScope {
        NameScope {
            start: 0,
            end: self.len(),
            filter: NameFilter::Any,
        }
    }

    pub(crate) fn artifact_scope(&self) -> NameScope {
        NameScope {
            start: 0,
            end: self.artifacts.len(),
            filter: NameFilter::ArtifactOnly,
        }
    }

    pub(crate) fn nonland_scope(&self) -> NameScope {
        NameScope {
            start: 0,
            end: self.nonlands.len(),
            filter: NameFilter::Nonland,
        }
    }

    pub(crate) fn land_scope(&self) -> NameScope {
        NameScope {
            start: 0,
            end: self.lands.len(),
            filter: NameFilter::Land,
        }
    }

    /// Global name rows eligible for artifact-only naming, in catalog order.
    #[cfg(feature = "python")]
    pub fn artifact_rows(&self) -> &[usize] {
        &self.artifacts
    }

    fn catalog_row(&self, scope: NameScope, row: usize) -> usize {
        match scope.filter {
            NameFilter::Any => row,
            NameFilter::ArtifactOnly => self.artifacts[row],
            NameFilter::Nonland => self.nonlands[row],
            NameFilter::Land => self.lands[row],
        }
    }

    pub(crate) fn option(&self, scope: NameScope, index: usize) -> Option<NameOption> {
        Some(match scope.option(index)? {
            NameOption::Name(row) => NameOption::Name(self.catalog_row(scope, row)),
            group => group,
        })
    }

    pub(crate) fn bounds(&self, scope: NameScope) -> [usize; 2] {
        [
            self.catalog_row(scope, scope.start),
            self.catalog_row(scope, scope.end - 1),
        ]
    }
}
