//! Flat Scene tables for the Python policy. Row and program ranges are
//! half-open. Node and action joins stay local to the decision.
use super::{Scene, Word};
#[cfg(feature = "python")]
use pyo3::{
    exceptions::{PyKeyError, PyValueError},
    ffi,
    prelude::*,
    types::{PyBytes, PyDict},
};
use std::collections::HashMap;
#[cfg(feature = "python")]
use std::{ffi::c_int, sync::Arc};

macro_rules! tables {
    ($($field:ident: $table:ident[$width:literal]),+ $(,)?) => {
        #[derive(Clone, Copy)]
        pub enum SceneTable {
            $($table),+
        }

        impl SceneTable {
            pub const ALL: [Self; 8] = [$(Self::$table),+];

            pub fn name(self) -> &'static str {
                match self {
                    $(Self::$table => stringify!($field)),+
                }
            }
        }

        #[derive(Default)]
        pub struct PackedScenes {
            $(pub(super) $field: Vec<[i32; $width]>),+
        }

        impl PackedScenes {
            pub fn from_raw_bytes(tables: [&[u8]; 8]) -> Result<Self, String> {
                let [$($field),+] = tables;
                let batch = Self {
                    $($field: read_rows($field, SceneTable::$table)?),+
                };
                let offsets = &batch.program_offsets;
                if offsets.first() != Some(&[0])
                    || offsets.last().map(|&[end]| end as usize) != Some(batch.tokens.len())
                    || !offsets.windows(2).all(|pair| pair[0] <= pair[1])
                {
                    return Err("invalid Scene program offsets".into());
                }
                Ok(batch)
            }

            pub fn table_words(&self, table: SceneTable) -> &[i32] {
                match table {
                    $(SceneTable::$table => self.$field.as_slice().as_flattened()),+
                }
            }
        }
    };
}

tables! {
    scenes: Scenes[10],
    nodes: Nodes[8],
    values: Values[1],
    node_programs: NodePrograms[1],
    edges: Edges[12],
    actions: Actions[2],
    program_offsets: ProgramOffsets[1],
    tokens: Tokens[2],
}

fn read_rows<const N: usize>(bytes: &[u8], table: SceneTable) -> Result<Vec<[i32; N]>, String> {
    let (words, partial_word) = bytes.as_chunks::<4>();
    let (rows, partial_row) = words.as_chunks::<N>();
    if !partial_word.is_empty() || !partial_row.is_empty() {
        return Err(format!("invalid Scene {} table length", table.name()));
    }
    Ok(rows.iter().map(|row| row.map(i32::from_ne_bytes)).collect())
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
                node.data.write_values(|value| batch.values.push([value]));
                let (kind, value) = node.data.kind().word();
                batch.nodes.push([
                    i32::from(kind),
                    value,
                    node.definition.map_or(-1, |id| coordinate(id as usize)),
                    program_start,
                    coordinate(batch.node_programs.len()),
                    value_start,
                    coordinate(batch.values.len()),
                    node.count.to_bits() as i32,
                ]);
            }

            let edge_start = batch.edges.len();
            for edge in &scene.edges {
                let (kind, value) = edge.kind;
                let (program, start, end) = edge.span.as_ref().map_or((-1, 0, 0), |span| {
                    let text_start = batch.nodes[node_start + edge.source][3] as usize;
                    (
                        batch.node_programs[text_start + span.text][0],
                        coordinate(span.start),
                        coordinate(span.end),
                    )
                });
                let (label_kind, label_value) = edge.label.map_or((0, 0), super::AnswerLabel::word);
                let literal = intern(&edge.literal, &mut batch);
                batch.edges.push([
                    coordinate(edge.source),
                    coordinate(edge.target),
                    i32::from(kind),
                    value,
                    coordinate(edge.slot),
                    program,
                    start,
                    end,
                    i32::from(label_kind),
                    label_value,
                    literal,
                    edge.offered.map_or(-1, coordinate),
                ]);
            }

            let action_start = batch.actions.len();
            batch.actions.extend(
                scene
                    .action_metadata
                    .iter()
                    .map(|&(kind, declared)| [kind, i32::from(declared)]),
            );
            batch.scenes.push([
                coordinate(node_start),
                coordinate(batch.nodes.len()),
                coordinate(edge_start),
                coordinate(batch.edges.len()),
                coordinate(action_start),
                coordinate(batch.actions.len()),
                coordinate(scene.turn),
                coordinate(scene.ask.holder),
                coordinate(scene.viewer.0),
                i32::from(scene.card_frames) | (i32::from(scene.writer_graph_changed) << 1),
            ]);
        }
        batch
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "_PackedScenes", frozen, module = "managym._managym")]
pub struct PackedScenesHandle(pub Arc<PackedScenes>);

#[cfg(feature = "python")]
impl From<PackedScenes> for PackedScenesHandle {
    fn from(batch: PackedScenes) -> Self {
        Self(Arc::new(batch))
    }
}

#[cfg(feature = "python")]
#[pymethods]
#[allow(clippy::useless_conversion)]
impl PackedScenesHandle {
    #[staticmethod]
    fn from_bytes(tables: &Bound<'_, PyDict>) -> PyResult<Self> {
        let bytes = SceneTable::ALL
            .into_iter()
            .map(|table| {
                let name = table.name();
                Ok(tables
                    .get_item(name)?
                    .ok_or_else(|| PyKeyError::new_err(name))?
                    .downcast_into::<PyBytes>()?)
            })
            .collect::<PyResult<Vec<_>>>()?;
        PackedScenes::from_raw_bytes(std::array::from_fn(|i| bytes[i].as_bytes()))
            .map(Self::from)
            .map_err(PyValueError::new_err)
    }

    fn table_view(&self, name: &str) -> PyResult<SceneTableView> {
        let table = SceneTable::ALL
            .into_iter()
            .find(|table| table.name() == name)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;
        Ok(SceneTableView(Arc::clone(&self.0), table))
    }

    fn tables<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new_bound(py);
        for table in SceneTable::ALL {
            let words = self.0.table_words(table);
            let bytes = PyBytes::new_bound_with(py, std::mem::size_of_val(words), |bytes| {
                for (chunk, word) in bytes.as_chunks_mut::<4>().0.iter_mut().zip(words) {
                    *chunk = word.to_ne_bytes();
                }
                Ok(())
            })?;
            out.set_item(table.name(), bytes)?;
        }
        Ok(out)
    }
}

#[cfg(feature = "python")]
#[pyclass(name = "_SceneTableView", frozen, module = "managym._managym")]
struct SceneTableView(Arc<PackedScenes>, SceneTable);

#[cfg(feature = "python")]
#[pymethods]
impl SceneTableView {
    unsafe fn __getbuffer__(
        slf: PyRef<'_, Self>,
        view: *mut ffi::Py_buffer,
        flags: c_int,
    ) -> PyResult<()> {
        let words = slf.0.table_words(slf.1);
        // The read-only Python view retains this Arc for the life of the buffer.
        let status = unsafe {
            ffi::PyBuffer_FillInfo(
                view,
                slf.as_ptr(),
                words.as_ptr().cast_mut().cast(),
                size_of_val(words) as isize,
                1,
                flags,
            )
        };
        if status < 0 {
            Err(PyErr::fetch(slf.py()))
        } else {
            Ok(())
        }
    }
}
