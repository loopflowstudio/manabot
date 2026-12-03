//! Scene transports the engine's viewer-safe decision graph to policy callers.
#[cfg(feature = "python")]
pub(crate) mod packed;
#[cfg(test)]
pub(crate) mod tests;

use crate::{
    agent::action::AgentError,
    flow::decision_view::{self, DecisionView},
    Game,
};
#[cfg(any(feature = "python", test))]
use decision_view::Edge;
#[cfg(feature = "python")]
use {
    decision_view::{Ask, Node},
    pyo3::prelude::*,
};

#[cfg_attr(feature = "python", pyclass(frozen, name = "_Scene"))]
#[derive(Clone, Debug, PartialEq, Eq)]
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
    let view = decision_view::project(game, limit)?;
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
