//! Scene transports the engine's viewer-safe decision graph to policy callers.
#[cfg(feature = "python")]
pub(crate) mod packed;
#[cfg(test)]
pub(crate) mod tests;

use crate::{
    agent::action::AgentError,
    flow::decision_view::{self, DecisionView},
    state::game_object::ObjectId,
    Game,
};
#[cfg(any(feature = "python", test))]
use decision_view::Edge;
use std::collections::HashMap;
#[cfg(feature = "python")]
use {
    decision_view::{Ask, Node},
    pyo3::prelude::*,
};

#[cfg_attr(feature = "python", pyclass(frozen, name = "_Scene"))]
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    view: DecisionView,
    // Learning reference metadata follows the published native slots.
    action_metadata: Vec<(i32, bool)>,
}

#[cfg(feature = "python")]
#[pymethods]
impl Scene {
    #[staticmethod]
    fn pack<'py>(
        py: Python<'py>,
        scenes: Vec<PyRef<'py, Self>>,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        packed::PackedScenes::from_scenes(scenes.iter().map(|scene| &**scene)).tables(py)
    }

    #[staticmethod]
    fn words() -> Vec<decision_view::Word> {
        decision_view::words()
    }

    #[staticmethod]
    fn columns() -> Vec<(decision_view::Word, Vec<decision_view::Column>)> {
        decision_view::columns()
    }

    #[getter]
    fn nodes(&self) -> Vec<Node> {
        self.view.nodes.clone()
    }

    #[getter]
    fn edges(&self) -> Vec<Edge> {
        self.view.edges.clone()
    }

    #[getter]
    fn turn(&self) -> usize {
        self.view.turn
    }

    #[getter]
    fn ask(&self) -> Ask {
        self.view.ask.clone()
    }
}

#[cfg(test)]
pub(crate) fn project(game: &Game) -> Result<Scene, AgentError> {
    project_with_offer_limit(game, usize::MAX)
}

pub(crate) fn project_with_offer_limit(game: &Game, limit: usize) -> Result<Scene, AgentError> {
    let (mut view, objects) = decision_view::project(game, limit)?;
    stack_objects(game, &mut view, objects);
    let action_metadata = game
        .action_space()
        .unwrap()
        .actions
        .iter()
        .take(limit)
        .map(|action| {
            (
                action.action_type() as i32,
                action.declared().unwrap_or(false),
            )
        })
        .collect();
    Ok(Scene {
        view,
        action_metadata,
    })
}

/// Only fold appearances that have no individual graph bindings. A rules
/// equivalence class may still have one member named by a published offer.
fn stack_objects(game: &Game, view: &mut DecisionView, objects: HashMap<ObjectId, usize>) {
    let mut bound = vec![false; view.nodes.len()];
    bound[view.ask.holder] = true;
    for edge in &view.edges {
        bound[edge.source] = true;
        bound[edge.target] = true;
    }
    let mut candidates: Vec<_> = objects
        .into_iter()
        .filter(|&(_, row)| !bound[row])
        .collect();
    candidates.sort_unstable_by_key(|&(_, row)| row);
    let objects: Vec<_> = candidates.iter().map(|&(object, _)| object).collect();
    let Some(reps) = game.interchangeable_object_reps(&objects) else {
        return;
    };
    let mut removed = vec![false; view.nodes.len()];
    for (i, rep) in reps.into_iter().enumerate() {
        let Some(rep) = rep else { continue };
        let (_, row) = candidates[i];
        let (_, representative) = candidates[rep];
        let node = &view.nodes[row];
        let first = &view.nodes[representative];
        if (node.definition, &node.data, &node.programs, node.certainty)
            == (
                first.definition,
                &first.data,
                &first.programs,
                first.certainty,
            )
        {
            view.nodes[representative].count += node.count;
            removed[row] = true;
        }
    }
    let mut next = 0;
    let indexes: Vec<_> = removed
        .iter()
        .map(|&removed| {
            let row = next;
            next += usize::from(!removed);
            row
        })
        .collect();
    let mut row = 0;
    view.nodes.retain(|_| {
        let keep = !removed[row];
        row += 1;
        keep
    });
    view.turn = indexes[view.turn];
    view.ask.holder = indexes[view.ask.holder];
    for edge in &mut view.edges {
        edge.source = indexes[edge.source];
        edge.target = indexes[edge.target];
    }
}
