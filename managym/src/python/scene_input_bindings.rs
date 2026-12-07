//! Prepare retained Scene decisions in Rust while Python releases the GIL.
#![allow(clippy::useless_conversion)]

use std::{collections::HashMap, sync::Arc};

use pyo3::{exceptions::PyValueError, prelude::*};

use super::policy_input_bindings::{slab_buffers, ArrayDescriptions, SlabBuffers};
use crate::{PackedScenesHandle, SceneCatalog, SceneEncoder, ScenePreparer, SceneReading};

type Word = (u16, i32);
type CardRules = Vec<Vec<Vec<Word>>>;

fn scene_encoder(name: &str) -> PyResult<SceneEncoder> {
    match name {
        "gru" => Ok(SceneEncoder::Gru),
        "separate-gru" => Ok(SceneEncoder::SeparateGru),
        "transformer" => Ok(SceneEncoder::Transformer),
        _ => Err(PyValueError::new_err(format!(
            "unknown Scene encoder {name}"
        ))),
    }
}

#[pyclass(name = "_SceneCatalog", frozen, module = "managym._managym")]
struct Catalog(Arc<SceneCatalog>);

#[pymethods]
impl Catalog {
    #[new]
    fn new(
        py: Python<'_>,
        words: HashMap<Word, i64>,
        card_rules: CardRules,
        log_counts: Vec<f32>,
    ) -> PyResult<Self> {
        py.allow_threads(|| SceneCatalog::new(words, card_rules, log_counts))
            .map(|catalog| Self(Arc::new(catalog)))
            .map_err(PyValueError::new_err)
    }

    fn card_bank(&self, py: Python<'_>) -> CardRules {
        py.allow_threads(|| self.0.card_bank())
    }

    fn prepare_card_batch(
        &self,
        py: Python<'_>,
        definitions: Vec<i32>,
        encoder: &str,
    ) -> PyResult<(SlabBuffers, ArrayDescriptions, Vec<usize>)> {
        let encoder = scene_encoder(encoder)?;
        let (slabs, steps) = py
            .allow_threads(|| self.0.prepare_card_batch(&definitions, encoder))
            .map_err(PyValueError::new_err)?;
        let (buffers, descriptions) = slab_buffers(py, slabs)?;
        Ok((buffers, descriptions, steps))
    }
}

#[pyclass(name = "_ScenePreparer", frozen, module = "managym._managym")]
struct Preparer(ScenePreparer);

type Prepared = (
    SlabBuffers,
    ArrayDescriptions,
    Vec<usize>,
    Vec<usize>,
    Vec<i32>,
    Option<Vec<usize>>,
);

#[pymethods]
impl Preparer {
    #[new]
    fn new(
        catalog: &Catalog,
        columns: Vec<(Word, Vec<String>)>,
        viewer_column: (Word, usize),
        card_frames: bool,
    ) -> PyResult<Self> {
        let columns = columns
            .into_iter()
            .map(|(kind, readings)| {
                let readings = readings
                    .iter()
                    .map(|name| SceneReading::parse(name))
                    .collect::<Result<_, _>>()?;
                Ok((kind, readings))
            })
            .collect::<Result<_, String>>()
            .map_err(PyValueError::new_err)?;
        ScenePreparer::new(Arc::clone(&catalog.0), columns, viewer_column, card_frames)
            .map(Self)
            .map_err(PyValueError::new_err)
    }

    fn prepare_rows(
        &self,
        py: Python<'_>,
        owners: Vec<Py<PackedScenesHandle>>,
        selection: Vec<(usize, usize)>,
        action_capacity: usize,
        encoder: &str,
        prepare_cards: bool,
    ) -> PyResult<Prepared> {
        let encoder = scene_encoder(encoder)?;
        let owners: Vec<_> = owners
            .iter()
            .map(|owner| Arc::clone(&owner.borrow(py).0))
            .collect();
        let out = py
            .allow_threads(|| {
                let owners: Vec<_> = owners.iter().map(Arc::as_ref).collect();
                self.0
                    .prepare_rows(&owners, &selection, action_capacity, encoder, prepare_cards)
            })
            .map_err(PyValueError::new_err)?;
        let (buffers, descriptions) = slab_buffers(py, out.slabs)?;
        Ok((
            buffers,
            descriptions,
            out.node_lengths,
            out.program_steps,
            out.card_definitions,
            out.card_steps,
        ))
    }
}

pub(super) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    module.setattr("_PackedScenes", py.get_type_bound::<PackedScenesHandle>())?;
    module.setattr("_SceneCatalog", py.get_type_bound::<Catalog>())?;
    module.setattr("_ScenePreparer", py.get_type_bound::<Preparer>())
}
