//! Bind checkpoint words and column readings once, then prepare selected packed
//! decisions in a shared coordinate space. Each output array belongs to a slab.

mod programs;
#[cfg(test)]
mod tests;

use std::{
    collections::{hash_map::Entry, HashMap},
    ops::Range,
    sync::Arc,
};

use super::{
    packed::PackedScenes,
    slabs::{FloatSlab, Slabs},
    Word,
};
use programs::{CardPrograms, Expansion, ProgramPool, Token};

pub use programs::SceneCatalog;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Encoder {
    Gru,
    SeparateGru,
    Transformer,
}

#[derive(Clone, Copy)]
pub enum SceneReading {
    AsIs,
    Log,
    Rank,
    OneHot(usize),
    Steps(usize),
    Skip,
}

impl SceneReading {
    pub fn parse(name: &str) -> Result<Self, String> {
        let unknown = || format!("unknown Scene input reading {name}");
        let size = |text: &str| {
            text.parse::<usize>()
                .ok()
                .filter(|&size| (1..usize::MAX).contains(&size))
                .ok_or_else(unknown)
        };
        Ok(match name {
            "as_is" | "fact_value_raw" => Self::AsIs,
            "log" => Self::Log,
            "rank" => Self::Rank,
            "lookup" | "mask" | "own" | "gather" => Self::Skip,
            name if name.starts_with("one_hot:") => Self::OneHot(size(&name[8..])?),
            name if name.starts_with("steps:") => Self::Steps(size(&name[6..])?),
            _ => return Err(unknown()),
        })
    }

    fn width(self) -> usize {
        match self {
            Self::OneHot(size) | Self::Steps(size) => size + 1,
            Self::Skip => 0,
            _ => 1,
        }
    }

    fn write(self, raw: i32, out: &mut [f32], catalog: &SceneCatalog) {
        let value = raw as f32;
        match self {
            Self::AsIs => out[0] = value,
            Self::Log => out[0] = catalog.log(f64::from(value)),
            Self::Rank => out[0] = value / 128.0,
            Self::OneHot(size) => {
                let code = (value as usize).min(size + 1);
                if let Some(index) = code.checked_sub(1) {
                    out[index] = 1.0;
                }
            }
            Self::Steps(size) => {
                out[0] = value;
                let count = ((f64::from(value) * 10.0).round_ties_even() as usize).min(size);
                out[1..1 + count].fill(1.0);
            }
            Self::Skip => {}
        }
    }
}

struct NodeLayout {
    word_row: i64,
    width: usize,
    readings: Vec<SceneReading>,
}

pub struct ScenePreparer {
    catalog: Arc<SceneCatalog>,
    columns: Vec<NodeLayout>,
    kinds: HashMap<Token, usize>,
    player_kind: usize,
    viewer_column: usize,
    card_frames: bool,
}

#[derive(Default)]
struct Reservation {
    floats: Vec<usize>,
    indexes: usize,
    masks: usize,
}

impl Reservation {
    fn allocate(self) -> Slabs {
        Slabs {
            floats: FloatSlab::for_arrays(self.floats.into_iter().map(|len| (1, len))),
            indexes: Vec::with_capacity(self.indexes),
            masks: Vec::with_capacity(self.masks),
            ..Slabs::default()
        }
    }
}

pub struct PreparedScene {
    pub slabs: Slabs,
    pub node_lengths: Vec<usize>,
    pub program_steps: Vec<usize>,
    pub card_definitions: Vec<i32>,
    pub card_steps: Option<Vec<usize>>,
}

impl ScenePreparer {
    pub fn new(
        catalog: Arc<SceneCatalog>,
        columns: Vec<(Word, Vec<SceneReading>)>,
        (player_kind, viewer_column): (Word, usize),
        card_frames: bool,
    ) -> Result<Self, String> {
        let mut layouts = Vec::with_capacity(columns.len());
        let mut kinds = HashMap::new();
        let token = |(kind, value): Word| [i32::from(kind), value];
        for (kind, readings) in columns {
            let key = token(kind);
            kinds.insert(key, layouts.len());
            let width = readings.iter().try_fold(0usize, |width, reading| {
                width
                    .checked_add(reading.width())
                    .ok_or("Scene reading width exceeds address space")
            })?;
            layouts.push(NodeLayout {
                word_row: catalog.word(key)?,
                width,
                readings,
            });
        }
        let player_kind = kinds
            .get(&token(player_kind))
            .copied()
            .filter(|&kind| viewer_column < layouts[kind].readings.len())
            .ok_or("Scene viewer column is absent from the vocabulary layout")?;
        Ok(Self {
            catalog,
            columns: layouts,
            kinds,
            player_kind,
            viewer_column,
            card_frames,
        })
    }

    pub fn prepare_rows(
        &self,
        owners: &[&PackedScenes],
        selection: &[(usize, usize)],
        action_capacity: usize,
        encoder: Encoder,
        prepare_cards: bool,
    ) -> Result<PreparedScene, String> {
        let mut programs = ProgramPool::new(&self.catalog, encoder);
        let mut graph = Graph::new(self, selection.len());
        let mut texts = Texts::default();
        for &(owner, row) in selection {
            let batch = owners.get(owner).ok_or("invalid Scene owner index")?;
            graph.add_scene(batch, owner, row, &mut programs, &mut texts)?;
        }
        let cards = (prepare_cards && !programs.definitions.is_empty())
            .then(|| CardPrograms::new(&self.catalog, &programs.definitions, encoder))
            .transpose()?;
        let mut reserved = graph.reservation(action_capacity)?;
        programs.reserve(&mut reserved);
        if let Some(cards) = &cards {
            cards.reserve(&mut reserved);
        }
        #[cfg(test)]
        let expected = (reserved.indexes, reserved.masks);
        let mut slabs = reserved.allocate();
        graph.write(&mut slabs, action_capacity);
        let program_steps = programs.write(&mut slabs, "programs");
        let card_steps = cards.map(|cards| cards.write(&mut slabs));
        #[cfg(test)]
        assert_eq!(expected, (slabs.indexes.len(), slabs.masks.len()));
        Ok(PreparedScene {
            slabs,
            node_lengths: graph.games.iter().map(|game| game.nodes.len()).collect(),
            program_steps,
            card_definitions: programs.definitions,
            card_steps,
        })
    }
}

impl SceneCatalog {
    pub fn prepare_card_batch(
        &self,
        definitions: &[i32],
        encoder: Encoder,
    ) -> Result<(Slabs, Vec<usize>), String> {
        let cards = CardPrograms::new(self, definitions, encoder)?;
        let mut reserved = Reservation::default();
        cards.reserve(&mut reserved);
        let mut slabs = reserved.allocate();
        let steps = cards.write(&mut slabs);
        Ok((slabs, steps))
    }
}

fn bounds(start: i32, end: i32, len: usize) -> Option<Range<usize>> {
    let range = start as usize..end as usize;
    (range.start <= range.end && range.end <= len).then_some(range)
}

fn section<T>(rows: &[T], start: i32, end: i32) -> Result<&[T], String> {
    bounds(start, end, rows.len())
        .map(|range| &rows[range])
        .ok_or_else(|| "invalid Scene table range".into())
}

#[derive(Default)]
struct Texts<'a> {
    programs: HashMap<(usize, i32), Source<'a>>,
    labels: HashMap<Token, i64>,
}

struct Source<'a> {
    tokens: &'a [Token],
    expansion: Option<Expansion>,
    full_row: Option<i64>,
}

impl<'a> Texts<'a> {
    fn reference(
        &mut self,
        catalog: &SceneCatalog,
        pool: &mut ProgramPool<'a>,
        batch: &'a PackedScenes,
        key: (usize, i32),
        span: Option<(i32, i32)>,
    ) -> Result<i64, String> {
        let program = match self.programs.entry(key) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                let offsets = batch
                    .program_offsets
                    .get(key.1 as usize..)
                    .and_then(|offsets| offsets.get(..2))
                    .ok_or("invalid Scene program index")?;
                let tokens = section(&batch.tokens, offsets[0][0], offsets[1][0])?;
                entry.insert(Source {
                    tokens,
                    expansion: Expansion::new(tokens, catalog)?,
                    full_row: None,
                })
            }
        };
        let len = program.tokens.len();
        let span = match span {
            Some((start, end)) => {
                bounds(start, end, len).ok_or("Scene instruction outside its source text")?
            }
            None => 0..len,
        };
        if span == (0..len) {
            if let Some(row) = program.full_row {
                return Ok(row);
            }
        }
        let full = span == (0..len);
        let row = pool.reference(program.tokens, program.expansion.as_ref(), span)?;
        if full {
            program.full_row = Some(row);
        }
        Ok(row)
    }

    fn label(&mut self, pool: &mut ProgramPool<'a>, word: Token) -> Result<i64, String> {
        if word[0] == 0 {
            return Ok(0);
        }
        Ok(match self.labels.entry(word) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => *entry.insert(pool.label(word)?),
        })
    }
}

struct Node<'a> {
    kind: usize,
    values: &'a [[i32; 1]],
    count: f32,
    card: i64,
    text_end: usize,
}

struct Edge {
    source: i32,
    target: i32,
    kind: i64,
    slot: i32,
    offered: i32,
    span: i64,
    label: i64,
    literal: i64,
}

struct Decision {
    nodes: Range<usize>,
    edges: Range<usize>,
    turn: i32,
    actions: usize,
}

struct Graph<'a> {
    layout: &'a ScenePreparer,
    games: Vec<Decision>,
    nodes: Vec<Node<'a>>,
    text: Vec<i64>,
    edges: Vec<Edge>,
    values_per_kind: Vec<usize>,
    viewers: Vec<i64>,
    offers: usize,
}

impl<'a> Graph<'a> {
    fn new(layout: &'a ScenePreparer, games: usize) -> Self {
        Self {
            layout,
            games: Vec::with_capacity(games),
            nodes: Vec::new(),
            text: Vec::new(),
            edges: Vec::new(),
            values_per_kind: vec![0; layout.columns.len()],
            viewers: Vec::with_capacity(games),
            offers: 0,
        }
    }

    fn add_scene(
        &mut self,
        batch: &'a PackedScenes,
        owner: usize,
        row: usize,
        pool: &mut ProgramPool<'a>,
        texts: &mut Texts<'a>,
    ) -> Result<(), String> {
        let &[ns, ne, es, ee, acs, ace, turn, _holder, _viewer, flags] =
            batch.scenes.get(row).ok_or("invalid Scene row index")?;
        if (flags & 1 != 0) != self.layout.card_frames {
            return Err("Scene rows and vocabulary have different card frame layouts".into());
        }
        let nodes = section(&batch.nodes, ns, ne)?;
        let edges = section(&batch.edges, es, ee)?;
        let actions = section(&batch.actions, acs, ace)?.len();
        if turn as usize >= nodes.len() {
            return Err("invalid Scene turn node".into());
        }
        let catalog = &self.layout.catalog;
        let node_base = self.nodes.len();
        let edge_base = self.edges.len();
        for &[code, value, definition, ps, pe, vs, ve, count] in nodes {
            let kind = *self
                .layout
                .kinds
                .get(&[code, value])
                .ok_or("Scene node kind is absent from the vocabulary layout")?;
            let layout = &self.layout.columns[kind];
            let raw = section(&batch.values, vs, ve)?
                .get(..layout.readings.len())
                .ok_or("invalid Scene node value width")?;
            if kind == self.layout.player_kind && raw[self.layout.viewer_column][0] != 0 {
                self.viewers.push(self.nodes.len() as i64);
            }
            for &[program] in section(&batch.node_programs, ps, pe)? {
                self.text
                    .push(texts.reference(catalog, pool, batch, (owner, program), None)?);
            }
            self.values_per_kind[kind] += 1;
            self.nodes.push(Node {
                kind,
                values: raw,
                count: f32::from_bits(count as u32),
                card: pool.card_row(definition),
                text_end: self.text.len(),
            });
        }
        for &[source, target, kind, value, slot, program, start, end, _, _, _, offered] in edges {
            if source as usize >= nodes.len() || target as usize >= nodes.len() {
                return Err("invalid Scene edge node index".into());
            }
            if offered >= 0 && offered as usize >= actions {
                return Err("invalid Scene offered action index".into());
            }
            let span = if program >= 0 {
                texts.reference(catalog, pool, batch, (owner, program), Some((start, end)))?
            } else {
                0
            };
            self.offers += usize::from(offered >= 0);
            self.edges.push(Edge {
                source,
                target,
                kind: catalog.word([kind, value])?,
                slot,
                offered,
                span,
                label: 0,
                literal: 0,
            });
        }
        for (edge, raw) in self.edges[edge_base..].iter_mut().zip(edges) {
            edge.literal = texts.reference(catalog, pool, batch, (owner, raw[10]), None)?;
        }
        for (edge, raw) in self.edges[edge_base..].iter_mut().zip(edges) {
            edge.label = texts.label(pool, [raw[8], raw[9]])?;
        }
        self.games.push(Decision {
            nodes: node_base..self.nodes.len(),
            edges: edge_base..self.edges.len(),
            turn,
            actions,
        });
        Ok(())
    }

    fn reservation(&self, action_capacity: usize) -> Result<Reservation, String> {
        let (b, n, e) = (self.games.len(), self.nodes.len(), self.edges.len());
        let mut floats = vec![n, e];
        floats.extend(
            self.layout
                .columns
                .iter()
                .zip(&self.values_per_kind)
                .map(|(layout, len)| layout.width * len),
        );
        let legal = b
            .checked_mul(action_capacity)
            .ok_or("Scene legal mask exceeds address space")?;
        Ok(Reservation {
            floats,
            indexes: 2 * self.text.len()
                + 4 * n
                + 6 * e
                + 2 * self.offers
                + 2 * b
                + 1
                + self.viewers.len(),
            masks: legal
                .checked_add(e)
                .ok_or("Scene masks exceed address space")?,
        })
    }

    fn write(&self, out: &mut Slabs, action_capacity: usize) {
        let (b, n, e) = (self.games.len(), self.nodes.len(), self.edges.len());
        let legal = out.mask("legal", &[b, action_capacity], 0);
        let offer_slots = out.index("offer_slots", &[self.offers], 0);
        out.put_indexes("node_text", &self.text);
        let text_node = out.index("text_node", &[self.text.len()], 0);
        let node_kind = out.index("node_kind", &[n], 0);
        let node_count = out.float("node_count", &[n], 0.0);
        let node_card = out.index("node_card", &[n], 0);
        let node_games = out.index("node_games", &[n], 0);
        let node_offsets = out.index("node_offsets", &[b + 1], 0);
        let turns = out.index("turns", &[b], 0);
        out.put_indexes("viewer_players", &self.viewers);

        let mut columns = Vec::with_capacity(self.layout.columns.len());
        for (kind, (layout, &len)) in self
            .layout
            .columns
            .iter()
            .zip(&self.values_per_kind)
            .enumerate()
        {
            let value_nodes = out.index(format!("value_nodes/{kind}"), &[len], 0);
            let node_values = out.float(format!("node_values/{kind}"), &[len, layout.width], 0.0);
            columns.push((value_nodes, node_values));
        }

        let edge_source = out.index("edge_source", &[e], 0);
        let edge_target = out.index("edge_target", &[e], 0);
        let edge_kind = out.index("edge_kind", &[e], 0);
        let edge_slot = out.float("edge_slot", &[e], 0.0);
        let edge_span = out.index("edge_span", &[e], 0);
        let edge_literal = out.index("edge_literal", &[e], 0);
        let edge_label = out.index("edge_label", &[e], 0);
        let edge_offered = out.mask("edge_offered", &[e], 0);
        let offer_edges = out.index("offer_edges", &[self.offers], 0);
        let mut previous_text = 0;
        let mut offer = 0;
        for (game, decision) in self.games.iter().enumerate() {
            let action_base = game * action_capacity;
            let start = legal + action_base;
            out.masks[start..start + decision.actions.min(action_capacity)].fill(1);
            let origin = decision.nodes.start as i64;
            out.indexes[turns + game] = origin + i64::from(decision.turn);
            out.indexes[node_offsets + game + 1] = decision.nodes.end as i64;
            for i in decision.nodes.clone() {
                let node = &self.nodes[i];
                let layout = &self.layout.columns[node.kind];
                out.indexes[node_games + i] = game as i64;
                out.indexes[node_kind + i] = layout.word_row;
                out.indexes[node_card + i] = node.card;
                out.floats[node_count + i] = node.count;
                out.indexes[text_node + previous_text..text_node + node.text_end].fill(i as i64);
                previous_text = node.text_end;
                let (value_node, mut value) = columns[node.kind];
                out.indexes[value_node] = i as i64;
                columns[node.kind] = (value_node + 1, value + layout.width);
                for (&reading, &[raw]) in layout.readings.iter().zip(node.values) {
                    let end = value + reading.width();
                    reading.write(raw, &mut out.floats[value..end], &self.layout.catalog);
                    value = end;
                }
            }
            for i in decision.edges.clone() {
                let edge = &self.edges[i];
                out.indexes[edge_source + i] = origin + i64::from(edge.source);
                out.indexes[edge_target + i] = origin + i64::from(edge.target);
                out.indexes[edge_kind + i] = edge.kind;
                out.floats[edge_slot + i] = edge.slot as f32 / 128.0;
                out.indexes[edge_span + i] = edge.span;
                out.indexes[edge_literal + i] = edge.literal;
                out.indexes[edge_label + i] = edge.label;
                if edge.offered >= 0 {
                    out.masks[edge_offered + i] = 1;
                    out.indexes[offer_edges + offer] = i as i64;
                    out.indexes[offer_slots + offer] = action_base as i64 + i64::from(edge.offered);
                    offer += 1;
                }
            }
        }
    }
}
