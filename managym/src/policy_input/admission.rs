//! Validate packed joins to a policy's immutable checkpoint vocabulary.
//! Encoded rows and pickle restoration already bind the physical row lengths.

use super::{Field, Table};
use crate::agent::observation_layout::{ArrayLayout, Storage};
use crate::cards::tokens::TokenKind;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

const RECORD_NAME_ERROR: &str = "policy received an id outside the record vocabulary";
const RECORD_TOKEN_ERROR: &str = "policy received a program token outside the vocabulary";

/// Name and program token keys are sorted composite (namespace, word) integers.
pub(crate) struct RecordVocabulary {
    pub names: Vec<i64>,
    pub tokens: Vec<i64>,
    pub token_namespace: i32,
    pub name_namespace: i32,
    pub restriction_namespace: i32,
    pub ordinal_ids: Vec<i32>,
    pub name_ids: Vec<i32>,
    pub named_details: Vec<i32>,
    pub restriction: i32,
    pub programs: Vec<i32>,
    pub effect_program_tokens: Vec<i32>,
}

struct NameFields {
    name: Field,
    definition: Field,
    first: Field,
    last: Field,
}

struct FactFields {
    kind: Field,
    id: Field,
    detail: Field,
    value: Field,
    source: Field,
}

struct EffectFields {
    modification: Field,
    source: Field,
    detail_kind: Field,
    detail_value: Field,
}

struct MemoryFields {
    definition: Field,
    field: Field,
    token_kind: Field,
    value: Field,
    chooser_role: Field,
    name: Field,
    kind: Field,
    choice_kind_present: Field,
    choice_kind: Field,
}

pub(crate) struct Admission {
    definition_rows: Option<Vec<i64>>,
    definition_count: usize,
    name_definitions: Vec<i64>,
    records: Option<Arc<RecordVocabulary>>,
    definitions: Vec<(&'static str, Vec<Field>)>,
    names: NameFields,
    facts: FactFields,
    effects: EffectFields,
    memory: Option<MemoryFields>,
    include_own: bool,
    read_memory: bool,
}

impl Admission {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layout: &BTreeMap<String, ArrayLayout>,
        definition_rows: Option<Vec<i64>>,
        definition_count: usize,
        name_definitions: Vec<i64>,
        records: Option<Arc<RecordVocabulary>>,
        include_own: bool,
        read_memory: bool,
        read_events: bool,
    ) -> Result<Self, String> {
        let field = |table, name| {
            let schema = layout
                .get(table)
                .ok_or_else(|| format!("missing packed policy input table {table}"))?;
            let field = Field::bind(schema, table, name)?;
            if field.storage == Storage::Float32 {
                return Err(format!(
                    "expected an integer policy input field {table}.{name}"
                ));
            }
            Ok(field)
        };
        let names = |name| field("name_candidates", name);
        let fact = |name| field("facts", name);
        let effect = |name| field("effects", name);
        let detail = |name| field("effect_details", name);
        let record = |name| field("decision_records", name);
        let reference_detail = |name| field("decision_reference_details", name);
        let mut definitions = vec![
            ("semantic_cards", vec![field("semantic_cards", "value")?]),
            (
                "agent_permanents",
                vec![field("agent_permanents", "definition")?],
            ),
            (
                "opponent_permanents",
                vec![field("opponent_permanents", "definition")?],
            ),
            ("stack", vec![field("stack", "definition")?]),
            (
                "relations",
                vec![
                    field("relations", "source_definition")?,
                    field("relations", "reference_definition")?,
                ],
            ),
        ];
        if definition_rows.is_some() {
            for table in [
                "known_hand",
                "known_library",
                "decklists",
                "name_candidates",
            ] {
                definitions.push((table, vec![field(table, "definition")?]));
            }
        }
        if read_events {
            definitions.push((
                "events",
                vec![
                    field("events", "source_definition")?,
                    field("events", "target_definition")?,
                ],
            ));
        }
        let memory = if layout.contains_key("decision_records") {
            Some(MemoryFields {
                definition: field("decision_references", "definition")?,
                field: reference_detail("field")?,
                token_kind: reference_detail("token_kind")?,
                value: reference_detail("value")?,
                chooser_role: record("chooser_role")?,
                name: record("name")?,
                kind: record("kind")?,
                choice_kind_present: record("choice_kind_present")?,
                choice_kind: record("choice_kind")?,
            })
        } else {
            None
        };
        Ok(Self {
            definition_rows,
            definition_count,
            name_definitions,
            records,
            definitions,
            names: NameFields {
                name: names("name")?,
                definition: names("definition")?,
                first: names("group_first")?,
                last: names("group_last")?,
            },
            facts: FactFields {
                kind: fact("kind")?,
                id: fact("id")?,
                detail: fact("detail")?,
                value: fact("value")?,
                source: fact("source_definition")?,
            },
            effects: EffectFields {
                modification: effect("modification")?,
                source: effect("source_definition")?,
                detail_kind: detail("kind")?,
                detail_value: detail("value")?,
            },
            memory,
            include_own,
            read_memory,
        })
    }

    pub fn check_prefix<'a>(&self, table: impl Fn(&str) -> Table<'a>) -> Result<(), String> {
        self.check_names(table("name_candidates"))?;
        if let Some(fields) = &self.memory {
            let headers = table("decision_records");
            if !self.include_own
                && headers
                    .rows()
                    .any(|row| fields.chooser_role.integer(row) == 1)
            {
                return Err("own-seat decision memory is disabled".into());
            }
            if headers
                .rows()
                .any(|row| fields.name.integer(row) as usize >= self.name_definitions.len())
            {
                return Err("invalid decision-memory name row".into());
            }
        }
        if let Some(fields) = &self.memory {
            let details = table("decision_reference_details");
            for row in table("decision_references").rows() {
                self.definition(i64::from(fields.definition.integer(row)))?;
            }
            for row in details.rows() {
                if fields.field.integer(row) == 0
                    && fields.token_kind.integer(row) == TokenKind::DefinitionRef as i32
                {
                    self.definition(i64::from(fields.value.integer(row) as u32) + 1)?;
                }
            }
            if self.read_memory {
                if let Some(vocabulary) = &self.records {
                    let headers = table("decision_records");
                    for (field, chosen) in [(fields.kind, false), (fields.choice_kind, true)] {
                        let mut names = MissingKeys::new(&vocabulary.names);
                        for row in headers.rows() {
                            if !chosen || fields.choice_kind_present.integer(row) != 0 {
                                names.check(vocabulary.token_namespace, field.integer(row));
                            }
                        }
                        names.result(RECORD_NAME_ERROR)?;
                    }
                    let mut tokens = MissingKeys::new(&vocabulary.tokens);
                    for row in details.rows().filter(|row| fields.field.integer(row) == 0) {
                        tokens.token(fields.token_kind.integer(row), fields.value.integer(row))?;
                    }
                    tokens.result(RECORD_TOKEN_ERROR)?;
                }
            }
        }
        Ok(())
    }

    pub fn check<'a>(&self, table: impl Fn(&str) -> Table<'a>) -> Result<(), String> {
        self.check_prefix(&table)?;
        for (key, fields) in &self.definitions {
            for row in table(key).rows() {
                for field in fields {
                    self.definition(i64::from(field.integer(row)))?;
                }
            }
        }
        if let Some(vocabulary) = &self.records {
            self.check_facts(table("facts"), vocabulary)?;
            self.check_effects(table("effects"), table("effect_details"), vocabulary)?;
        }
        Ok(())
    }

    pub fn has_definitions(&self) -> bool {
        self.definition_rows.is_some()
    }

    pub fn padding_definition(&self) -> i64 {
        self.definition_rows.as_ref().map_or(0, |rows| rows[0])
    }

    fn definition(&self, id: i64) -> Result<(), String> {
        self.definition_row(id).map(|_| ())
    }

    pub fn definition_row(&self, id: i64) -> Result<i64, String> {
        let id = id as usize;
        match &self.definition_rows {
            Some(rows) => rows
                .get(id)
                .copied()
                .filter(|&row| row >= 0)
                .ok_or_else(|| "policy received an unadmitted semantic definition".into()),
            None if id < self.definition_count => Ok(id as i64),
            None => Err("policy received an unadmitted card definition".into()),
        }
    }

    fn check_names(&self, candidates: Table<'_>) -> Result<(), String> {
        let fields = &self.names;
        let definition = |index: i32| {
            self.name_definitions
                .get(index as usize)
                .copied()
                .ok_or_else(|| "policy received an unadmitted card definition".to_owned())
        };
        for row in candidates.rows() {
            if definition(fields.name.integer(row))? != i64::from(fields.definition.integer(row)) {
                return Err("name candidate definition disagrees with vocabulary".into());
            }
            definition(fields.first.integer(row))?;
            definition(fields.last.integer(row))?;
        }
        Ok(())
    }

    fn check_facts(&self, facts: Table<'_>, vocabulary: &RecordVocabulary) -> Result<(), String> {
        let fields = &self.facts;
        let mut ids = MissingKeys::new(&vocabulary.names);
        let mut details = MissingKeys::new(&vocabulary.names);
        let mut tokens = MissingKeys::new(&vocabulary.tokens);
        let mut invalid_token_kind = false;
        for row in facts.rows() {
            let kind = fields.kind.integer(row);
            let detail = fields.detail.integer(row);
            let restriction = kind == vocabulary.restriction;
            let program = vocabulary.programs.contains(&kind);
            if kind > 0 && !vocabulary.ordinal_ids.contains(&kind) {
                let namespace = if vocabulary.name_ids.contains(&kind) {
                    vocabulary.name_namespace
                } else {
                    vocabulary.token_namespace
                };
                ids.check(namespace, fields.id.integer(row));
            }
            if restriction {
                details.check(vocabulary.restriction_namespace, detail);
            } else if vocabulary.named_details.contains(&kind) && detail != 0 {
                details.check(vocabulary.token_namespace, detail);
            } else if !program && detail != 0 {
                return Err("fact kind carries no detail".into());
            }
            if program {
                invalid_token_kind |= tokens.token(fields.value.integer(row), detail).is_err();
            }
        }
        ids.result(RECORD_NAME_ERROR)?;
        details.result(RECORD_NAME_ERROR)?;
        if invalid_token_kind {
            return Err("policy received an invalid program token kind".into());
        }
        tokens.result(RECORD_TOKEN_ERROR)?;
        for row in facts.rows() {
            self.definition(i64::from(fields.source.integer(row)))?;
        }
        Ok(())
    }

    fn check_effects(
        &self,
        effects: Table<'_>,
        details: Table<'_>,
        vocabulary: &RecordVocabulary,
    ) -> Result<(), String> {
        let fields = &self.effects;
        let mut modifications = MissingKeys::new(&vocabulary.names);
        for row in effects.rows() {
            modifications.check(vocabulary.token_namespace, fields.modification.integer(row));
        }
        modifications.result(RECORD_NAME_ERROR)?;
        for row in effects.rows() {
            self.definition(i64::from(fields.source.integer(row)))?;
        }
        let mut names = MissingKeys::new(&vocabulary.names);
        let mut tokens = MissingKeys::new(&vocabulary.tokens);
        for row in details.rows() {
            let kind = fields.detail_kind.integer(row);
            let token = vocabulary
                .effect_program_tokens
                .get(kind as usize)
                .ok_or_else(|| "invalid effect detail kind".to_owned())?;
            let value = fields.detail_value.integer(row);
            if *token == 0 {
                names.check(vocabulary.token_namespace, value);
            } else {
                tokens.token(*token, value)?;
            }
        }
        names.result(RECORD_NAME_ERROR)?;
        tokens.result(RECORD_TOKEN_ERROR)
    }
}

/// Keep the same sorted, bounded list of diagnostic keys as dense admission.
/// Valid inputs allocate no entries.
struct MissingKeys<'a> {
    vocabulary: &'a [i64],
    missing: BTreeSet<i64>,
}

impl<'a> MissingKeys<'a> {
    fn new(vocabulary: &'a [i64]) -> Self {
        Self {
            vocabulary,
            missing: BTreeSet::new(),
        }
    }

    fn check(&mut self, namespace: i32, word: i32) {
        let key = (i64::from(namespace) << 32) | i64::from(word as u32);
        if self.vocabulary.binary_search(&key).is_err() {
            self.missing.insert(key);
            if self.missing.len() > 8 {
                self.missing.pop_last();
            }
        }
    }

    fn token(&mut self, kind: i32, word: i32) -> Result<(), &'static str> {
        if !(TokenKind::Structure as i32..=TokenKind::ProgramKind as i32).contains(&kind) {
            return Err("policy received an invalid program token kind");
        }
        if !TokenKind::of(kind as u16).is_numeric() {
            self.check(kind, word);
        }
        Ok(())
    }

    fn result(self, message: &str) -> Result<(), String> {
        if self.missing.is_empty() {
            return Ok(());
        }
        let keys: Vec<_> = self
            .missing
            .into_iter()
            .map(|key| format!("({}, 0x{:08x})", key >> 32, key as u32))
            .collect();
        Err(format!("{message}; missing keys: {}", keys.join(", ")))
    }
}
