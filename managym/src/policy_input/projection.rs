//! Read live records into the configuration-bound arrays a policy consumes.

mod attention;
mod objects;
mod records;
mod slices;
#[cfg(test)]
mod tests;

use super::{
    admission::{Admission, RecordVocabulary},
    readings::{Readings, Scales},
    slabs::{FloatSlab, Prepared},
    Field, Table,
};
use crate::{
    agent::observation_layout::ArrayLayout, cards::tokens::printed_programs::CatalogSliceKey,
};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

type Tables<'a> = BTreeMap<&'a str, Table<'a>>;

pub(crate) struct ProjectionConfig {
    pub explicit_joins: bool,
    pub slices: BTreeMap<CatalogSliceKey, i64>,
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
    pub fn explicit_joins(&self) -> bool {
        self.config.explicit_joins
    }

    pub fn new(
        layout: &BTreeMap<String, ArrayLayout>,
        mut config: ProjectionConfig,
    ) -> Result<Self, String> {
        let mut schemas = BTreeMap::new();
        for (key, array) in layout {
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
    program_clauses: BTreeMap<(usize, i32), BTreeMap<i32, i64>>,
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
                .unwrap_or(tables[key].capacity)
        };
        if options.capacities.iter().any(|(key, &count)| {
            tables
                .get(key.as_str())
                .is_none_or(|table| count > table.capacity)
        }) {
            return Err("invalid packed policy input capacity".into());
        }
        let original_objects: usize = OBJECTS.iter().map(|&key| tables[key].capacity).sum();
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
            program_clauses: BTreeMap::new(),
        };
        let mut out = Prepared {
            legal_support: true,
            floats: batch.float_slab(),
            ..Prepared::default()
        };
        batch.facts(&mut out)?;
        // Retained clauses are known after facts. The stack keeps its
        // selectors whenever slice binding leaves a row without a program.
        let slices = self
            .explicit_joins()
            .then(|| batch.slices(&mut out))
            .transpose()?;
        batch.relations(&mut out, slices.as_ref())?;
        batch.actions(&mut out, slices.as_ref())?;
        let valid = batch.objects(&mut out, slices.map(|binding| binding.stack))?;
        batch.knowledge(&mut out)?;
        batch.effects(&mut out)?;
        if self.history {
            batch.events(&mut out)?;
        }
        batch.attention(&mut out, valid)?;
        if options.select_programs && admission.has_definitions() {
            out.definitions = Some(batch.definitions.into_iter().collect());
        }
        Ok(out)
    }
}

impl<'a> Batch<'a> {
    fn float_slab(&self) -> FloatSlab {
        let width = |key: &str| self.plan.schema[key].numeric().width;
        let slots = |key| self.rows * self.capacity(key);
        let permanents = 2 * slots("agent_permanents");
        let relations = slots("relations");
        let actions = self.tables["actions"].len();
        let effects = self.tables["effects"].len();
        // A saved fact vocabulary can omit rows. Reserve from the packed count
        // to avoid a second scan before projection.
        let live_facts =
            self.tables["facts"].len() + self.retained_programs().map_or(0, |table| table.len());
        let facts = match self.options.facts.as_str() {
            "live_rows" => live_facts,
            "bucketed_live_rows" => {
                bucket(live_facts, usize::MAX, self.plan.config.min_fact_bucket)
            }
            _ if self.retained_programs().is_some() => self.rows * self.tables["facts"].capacity,
            _ => slots("facts"),
        };
        let features = |key, extra| slots(key) * (width(key) + extra);
        let turn = width("player_turn_state");
        let focus = self.tables["action_focus"].stride / size_of::<i32>();
        let history = usize::from(self.plan.history);
        // (Number of leaves, floats per leaf). Round each leaf independently.
        FloatSlab::for_arrays([
            (1, self.rows * self.objects),
            (1, features("agent_player", turn)),
            (1, features("opponent_player", turn)),
            (1, features("agent_cards", 1)),
            (1, features("opponent_cards", 1)),
            (1, permanents * width("agent_permanents")),
            (self.plan.schema["agent_permanents"].links.len(), permanents),
            (1, slots("stack") * width("stack")),
            (1, slots("stack")),
            (1, 2 * slots("known_hand")),
            (1, 2 * slots("known_library")),
            (1, 2 * slots("decklists") * 4),
            (1, relations * width("relations")),
            (3, relations),
            (1, actions * width("actions")),
            (4, actions),
            (1, actions * focus),
            (1, facts * width("facts")),
            (4, facts),
            (1, live_facts), // At most one program number per live fact.
            (1, effects * width("effects")),
            (2, effects),
            (2, self.tables["effect_details"].len()),
            (2 * history, slots("events")),
            (history, self.rows),
        ])
    }

    fn retained_programs(&self) -> Option<Table<'a>> {
        self.plan
            .explicit_joins()
            .then(|| self.tables.get("retained_programs").copied())
            .flatten()
            .filter(|table| !table.values.is_empty())
    }

    fn capacity(&self, key: &str) -> usize {
        self.options
            .capacities
            .get(key)
            .copied()
            .unwrap_or(self.tables[key].capacity)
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

    fn stack_target(&self, row: usize, slot: i32) -> Result<i32, String> {
        use crate::agent::continuation::stack::{is_stack_ability, stack_frame_kind};

        let stack = self.tables["stack"];
        let object = stack.group(row).nth((i64::from(slot) - 1) as usize);
        let schema = &self.plan.schema["stack"];
        if !object.is_some_and(|object| {
            is_stack_ability(stack_frame_kind(
                schema.field("spell").integer(object),
                schema.field("activated_ability").integer(object),
                schema.field("triggered_ability").integer(object),
            ))
        }) {
            return Err("invalid continuation target stack row".into());
        }
        Ok((self.original_objects - stack.capacity) as i32 + slot)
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
