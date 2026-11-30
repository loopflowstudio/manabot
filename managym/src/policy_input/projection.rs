//! Read live records into the configuration-bound arrays a policy consumes.

mod attention;
mod objects;
mod records;
#[cfg(test)]
mod tests;

use super::{
    admission::{Admission, RecordVocabulary},
    readings::{Readings, Scales},
    slabs::{FloatSlab, Prepared},
    Field, Table,
};
use crate::agent::observation_layout::ArrayLayout;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

type Tables<'a> = BTreeMap<&'a str, Table<'a>>;

pub(crate) struct ProjectionConfig {
    pub readings: BTreeMap<String, Vec<String>>,
    pub vocabulary: Arc<RecordVocabulary>,
    pub name_rows: Vec<i64>,
    pub token_rows: Vec<i64>,
    pub number_rows: Vec<i64>,
    pub record_buckets: u32,
    pub fact_counts: Vec<i32>,
    pub fact_divisors: BTreeMap<i32, f32>,
    pub fact_kinds: i32,
    pub log_counts: Vec<f32>,
    pub rank_scale: f32,
    pub min_bucket: usize,
    pub min_fact_bucket: usize,
}

struct Schema {
    capacity: usize,
    fields: BTreeMap<&'static str, Field>,
    links: Vec<Field>,
    readings: Option<Readings>,
}

impl Schema {
    fn field(&self, name: &str) -> Field {
        self.fields[name]
    }

    fn numeric(&self) -> &Readings {
        self.readings.as_ref().expect("bound numeric input")
    }
}

pub(crate) struct Projection {
    schema: BTreeMap<String, Schema>,
    config: ProjectionConfig,
    scales: Scales,
    history: bool,
}

impl Projection {
    pub fn new(
        layout: &BTreeMap<String, ArrayLayout>,
        mut config: ProjectionConfig,
    ) -> Result<Self, String> {
        let mut schemas = BTreeMap::new();
        for (key, array) in layout {
            let axis = usize::from(array.packed_seat_axis(key));
            let mut offset = 0;
            let mut fields = BTreeMap::new();
            let mut logical = Vec::new();
            for packed in array.packed_fields(key) {
                let field = Field {
                    offset,
                    storage: packed.storage,
                };
                fields.insert(packed.name, field);
                let word = array
                    .columns
                    .get(packed.index + 1)
                    .is_some_and(|column| column.name.ends_with("_low"));
                if word {
                    logical.extend([(field, Some(16)), (field, Some(0))]);
                } else {
                    logical.push((field, None));
                }
                offset += packed.storage.bytes();
            }
            let mut links = Vec::new();
            let mut readings = None;
            if let Some(saved) = config.readings.get(key) {
                if saved.len() > logical.len() {
                    return Err(format!("saved readings exceed the packed {key} layout"));
                }
                if key.ends_with("_permanents") {
                    links.extend(
                        saved.iter().enumerate().filter_map(|(index, name)| {
                            (name == "gather").then(|| logical[index].0)
                        }),
                    );
                }
                let ordered;
                let source;
                let saved = if key == "facts" {
                    // Fact projection order predates the transport column order.
                    source = ["value", "value_2", "duration", "timestamp", "id"]
                        .map(|name| (fields[name], None));
                    ordered = ["value", "value_2", "duration", "timestamp", "id_high"]
                        .iter()
                        .take(if config.name_rows.is_empty() { 4 } else { 5 })
                        .map(|name| {
                            saved[array.columns.iter().position(|c| c.name == *name).unwrap()]
                                .clone()
                        })
                        .collect::<Vec<_>>();
                    logical = source.to_vec();
                    &ordered
                } else {
                    saved
                };
                readings = Some(Readings::bind(
                    &logical,
                    saved,
                    if key == "facts" { 2 } else { 0 },
                )?);
            }
            schemas.insert(
                key.clone(),
                Schema {
                    capacity: array.shape[axis].expect("resolved packed capacity"),
                    fields,
                    links,
                    readings,
                },
            );
        }
        let scales = Scales {
            rank: config.rank_scale,
            log_counts: std::mem::take(&mut config.log_counts),
        };
        Ok(Self {
            schema: schemas,
            config,
            scales,
            history: layout["events"]
                .columns
                .iter()
                .any(|column| column.name == "source_context"),
        })
    }
}

pub(crate) struct Options {
    pub capacities: BTreeMap<String, usize>,
    pub remap: Option<Vec<i64>>,
    pub attention: String,
    pub facts: String,
    pub value_token: bool,
    pub memory: bool,
    pub select_programs: bool,
    /// Width and (validity, acting-seat ownership) for external belief rows.
    pub belief: Option<(usize, Vec<Vec<(bool, bool)>>)>,
}

pub(super) const OBJECTS: [&str; 7] = [
    "agent_player",
    "opponent_player",
    "agent_cards",
    "opponent_cards",
    "agent_permanents",
    "opponent_permanents",
    "stack",
];

struct Batch<'a> {
    plan: &'a Projection,
    admission: &'a Admission,
    tables: &'a Tables<'a>,
    options: &'a Options,
    rows: usize,
    objects: usize,
    original_objects: usize,
    definitions: BTreeSet<i64>,
}

impl Projection {
    pub fn prepare(
        &self,
        tables: &Tables<'_>,
        admission: &Admission,
        rows: usize,
        options: &Options,
    ) -> Result<Prepared, String> {
        let capacity = |key| {
            options
                .capacities
                .get(key)
                .copied()
                .unwrap_or(self.schema[key].capacity)
        };
        if options.capacities.iter().any(|(key, &count)| {
            self.schema
                .get(key)
                .is_none_or(|schema| count > schema.capacity)
        }) {
            return Err("invalid packed policy input capacity".into());
        }
        let original_objects: usize = OBJECTS.iter().map(|&key| self.schema[key].capacity).sum();
        if options
            .remap
            .as_ref()
            .is_some_and(|map| map.len() != original_objects)
        {
            return Err("invalid packed policy input object remap".into());
        }
        let belief_width = if let Some((width, belief)) = &options.belief {
            if belief.len() != rows || belief.iter().any(|row| row.len() != *width) {
                return Err("belief rows differ from the policy input batch".into());
            }
            width + 1 // The global belief row is always valid.
        } else {
            0
        };
        let mut batch = Batch {
            plan: self,
            admission,
            tables,
            options,
            rows,
            objects: OBJECTS.iter().map(|&key| capacity(key)).sum::<usize>() + belief_width,
            original_objects,
            definitions: BTreeSet::new(),
        };
        // Reserve the feature arrays and their alignment padding together.
        let turn = self.schema["player_turn_state"].numeric().width;
        let object_features: usize = OBJECTS
            .iter()
            .enumerate()
            .map(|(i, &key)| match i {
                0 | 1 => capacity(key) * (self.schema[key].numeric().width + turn),
                2 | 3 => capacity(key) * (self.schema[key].numeric().width + 1),
                // Both seats share the agent permanent shape.
                4 => 2 * capacity(key) * self.schema[key].numeric().width,
                5 => 0,
                _ => capacity(key) * self.schema[key].numeric().width,
            })
            .sum();
        let links = self.schema["agent_permanents"].links.len();
        let other_floats = capacity("relations") * (self.schema["relations"].numeric().width + 3)
            + capacity("agent_permanents") * 2 * links
            + capacity("stack")
            + 2 * (capacity("known_hand") + capacity("known_library") + 4 * capacity("decklists"));
        let live_facts = tables["facts"].len();
        let fact_rows = match options.facts.as_str() {
            "live_rows" => live_facts,
            "bucketed_live_rows" => bucket(live_facts, usize::MAX, self.config.min_fact_bucket),
            _ => rows * capacity("facts"),
        };
        let live_floats = tables["actions"].len()
            * (self.schema["actions"].numeric().width + 4 + tables["action_focus"].stride / 4)
            + tables["effects"].len() * (self.schema["effects"].numeric().width + 2)
            + tables["effect_details"].len() * 2
            + fact_rows * (self.schema["facts"].numeric().width + 4)
            + live_facts; // At most one program number per live fact.
        let history_floats = if self.history {
            2 * capacity("events") + 1
        } else {
            0
        };
        // Objects, knowledge, relations, actions, facts (including program
        // numbers), and effects. Each link and history leaf has its own padding.
        let float_arrays = 8 + 3 + 4 + 6 + 6 + 5 + links + 3 * usize::from(self.history);
        let mut out = Prepared {
            legal_support: true,
            floats: FloatSlab::with_capacity(
                rows * (batch.objects + object_features + other_floats + history_floats)
                    + live_floats,
                float_arrays,
            ),
            ..Prepared::default()
        };
        #[cfg(test)]
        let reserved = out.floats.capacity_blocks();
        let valid = batch.objects(&mut out)?;
        batch.knowledge(&mut out)?;
        batch.relations(&mut out)?;
        batch.actions(&mut out)?;
        batch.facts(&mut out)?;
        batch.effects(&mut out)?;
        if self.history {
            batch.events(&mut out)?;
        }
        batch.attention(&mut out, valid)?;
        if options.select_programs && admission.has_definitions() {
            out.definitions = Some(batch.definitions.into_iter().collect());
        }
        #[cfg(test)]
        assert_eq!(out.floats.capacity_blocks(), reserved, "{rows} policy rows");
        Ok(out)
    }
}

impl<'a> Batch<'a> {
    fn capacity(&self, key: &str) -> usize {
        self.options
            .capacities
            .get(key)
            .copied()
            .unwrap_or(self.plan.schema[key].capacity)
    }

    fn definition(&mut self, id: i32) -> Result<i64, String> {
        let row = self.admission.definition_row(i64::from(id))?;
        if self.options.select_programs && row > 0 && self.admission.has_definitions() {
            self.definitions.insert(row);
        }
        Ok(row)
    }

    fn target(&self, batch: usize, id: i32, base: i32) -> Result<i64, String> {
        let index = (i64::from(id) - i64::from(base)).max(0) as usize;
        if index >= self.original_objects {
            return Err("invalid policy input object index".into());
        }
        let slot = self
            .options
            .remap
            .as_ref()
            .map_or(index as i64, |remap| remap[index]);
        Ok(batch as i64 * self.objects as i64 + slot)
    }

    fn groups(&self, key: &str, groups: usize, capacity: usize) -> Result<Table<'a>, String> {
        let table = self.tables[key];
        if (0..groups).any(|i| table.count(i) > capacity) {
            return Err(format!("packed policy input exceeds {key} capacity"));
        }
        Ok(table)
    }
}

fn bucket(need: usize, capacity: usize, minimum: usize) -> usize {
    capacity.min(minimum.max(need.next_power_of_two()))
}
