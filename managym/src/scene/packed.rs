//! Flat Scene tables for the Python policy. Row and program ranges are
//! half-open. Node and action joins stay local to the decision.
use super::{Scene, Word};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::{collections::HashMap, mem::size_of_val};

#[derive(Default)]
pub struct PackedScenes {
    scenes: Vec<[i32; 9]>,
    nodes: Vec<[i32; 7]>,
    values: Vec<[i32; 1]>,
    node_programs: Vec<[i32; 1]>,
    edges: Vec<[i32; 10]>,
    offers: Vec<[i32; 7]>,
    operands: Vec<[i32; 3]>,
    focus: Vec<[i32; 1]>,
    program_offsets: Vec<[i32; 1]>,
    tokens: Vec<[i32; 2]>,
}

fn coordinate(index: usize) -> i32 {
    i32::try_from(index).expect("Scene table exceeds int32 coordinates")
}

impl PackedScenes {
    pub fn from_scenes<'a>(scenes: impl IntoIterator<Item = &'a Scene>) -> Self {
        let mut batch = Self {
            program_offsets: vec![[0]],
            ..Self::default()
        };
        let mut programs = HashMap::<&[Word], i32>::new();
        let mut intern = |program: &'a [Word], batch: &mut Self| {
            *programs.entry(program).or_insert_with(|| {
                let index = coordinate(batch.program_offsets.len() - 1);
                batch.tokens.extend(
                    program
                        .iter()
                        .map(|&(kind, value)| [i32::from(kind), value]),
                );
                batch.program_offsets.push([coordinate(batch.tokens.len())]);
                index
            })
        };
        for scene in scenes {
            let node_start = batch.nodes.len();
            for node in &scene.nodes {
                let program_start = coordinate(batch.node_programs.len());
                for program in &node.programs {
                    let index = intern(program, &mut batch);
                    batch.node_programs.push([index]);
                }
                let value_start = coordinate(batch.values.len());
                batch
                    .values
                    .extend(node.data.values().into_iter().map(|value| [value]));
                let (kind, value) = node.data.kind().word();
                batch.nodes.push([
                    i32::from(kind),
                    value,
                    node.definition.map_or(-1, |id| coordinate(id as usize)),
                    program_start,
                    coordinate(batch.node_programs.len()),
                    value_start,
                    coordinate(batch.values.len()),
                ]);
            }

            let edge_start = batch.edges.len();
            for edge in &scene.edges {
                let (kind, value) = edge.role;
                let (program, start, end) = edge.span.map_or((-1, 0, 0), |(start, end)| {
                    (
                        batch.node_programs[batch.nodes[node_start + edge.source][3] as usize][0],
                        coordinate(start),
                        coordinate(end),
                    )
                });
                batch.edges.push([
                    coordinate(edge.source),
                    coordinate(edge.target),
                    i32::from(kind),
                    value,
                    coordinate(edge.operand),
                    i32::from(edge.amount.is_some()),
                    edge.amount.unwrap_or_default(),
                    program,
                    start,
                    end,
                ]);
            }

            let offer_start = batch.offers.len();
            for offer in &scene.offers {
                let operand_start = coordinate(batch.operands.len());
                let focus_start = coordinate(batch.focus.len());
                for operand in &offer.operands {
                    let (kind, value) = operand.role;
                    let index = intern(&operand.program, &mut batch);
                    batch.operands.push([i32::from(kind), value, index]);
                }
                batch
                    .focus
                    .extend(offer.focus.iter().map(|&node| [coordinate(node)]));
                batch.offers.push([
                    coordinate(offer.action),
                    offer.action_type,
                    i32::from(offer.declared),
                    operand_start,
                    coordinate(batch.operands.len()),
                    focus_start,
                    coordinate(batch.focus.len()),
                ]);
            }
            let (kind, value) = scene.prompt_kind;
            batch.scenes.push([
                coordinate(node_start),
                coordinate(batch.nodes.len()),
                coordinate(edge_start),
                coordinate(batch.edges.len()),
                coordinate(offer_start),
                coordinate(batch.offers.len()),
                i32::from(kind),
                value,
                coordinate(scene.viewer),
            ]);
        }
        batch
    }

    pub fn tables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new_bound(py);
        put(&out, "scenes", &self.scenes)?;
        put(&out, "nodes", &self.nodes)?;
        put(&out, "values", &self.values)?;
        put(&out, "node_programs", &self.node_programs)?;
        put(&out, "edges", &self.edges)?;
        put(&out, "offers", &self.offers)?;
        put(&out, "operands", &self.operands)?;
        put(&out, "focus", &self.focus)?;
        put(&out, "program_offsets", &self.program_offsets)?;
        put(&out, "tokens", &self.tokens)?;
        Ok(out)
    }
}

fn put<const N: usize>(out: &Bound<'_, PyDict>, name: &str, rows: &[[i32; N]]) -> PyResult<()> {
    let bytes = PyBytes::new_bound_with(out.py(), size_of_val(rows), |bytes| {
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(rows.iter().flatten()) {
            chunk.copy_from_slice(&word.to_ne_bytes());
        }
        Ok(())
    })?;
    out.set_item(name, bytes)
}
