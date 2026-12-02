use super::{bucket, Batch, Prepared};
use crate::agent::{
    continuation::EXECUTION_REFERENCE, observation_encoder::FactKind,
    observation_layout::fact_program_role,
};
use crate::cards::tokens::{name_value, TokenKind};
use crate::policy_input::readings::FactReading;
use std::collections::{BTreeMap, BTreeSet};

fn numeric_token(kind: i32) -> bool {
    kind == TokenKind::Integer as i32 || kind == TokenKind::Boolean as i32
}

#[derive(Default)]
struct ExecutionReferences {
    frames: BTreeSet<i32>,
    slots: BTreeMap<(i32, i32), ReferenceSlot>,
}

struct ReferenceSlot {
    object: i32,
    definition: i32,
    marked: bool,
}

struct ClauseReference {
    object: i32,
    definition: i32,
    player: bool,
}

impl ExecutionReferences {
    fn read(batch: &Batch<'_>, row: usize) -> Result<Self, String> {
        let mut routes = Self::default();
        let schema = &batch.plan.schema["relations"];
        let [kind, frame, ordinal, object, definition] = [
            "kind",
            "frame",
            "ordinal",
            "reference",
            "reference_definition",
        ]
        .map(|name| schema.field(name));
        let cap = batch.capacity("relations");
        for record in batch.tables["relations"].group(row) {
            let frame = frame.integer(record);
            match kind.integer(record) {
                1 if frame > 0 && frame as usize <= cap => {
                    routes.frames.insert(frame);
                }
                EXECUTION_REFERENCE => {
                    let slot = ordinal.integer(record);
                    if slot <= 0
                        || routes
                            .slots
                            .insert(
                                (frame, slot),
                                ReferenceSlot {
                                    object: object.integer(record),
                                    definition: definition.integer(record),
                                    marked: false,
                                },
                            )
                            .is_some()
                    {
                        return Err("invalid or repeated effect execution reference slot".into());
                    }
                }
                _ => {}
            }
        }
        Ok(routes)
    }
}

impl Batch<'_> {
    fn record_name(&self, namespace: i32, word: i32) -> Result<i64, String> {
        let config = &self.plan.config;
        if config.name_rows.is_empty() {
            return Ok(i64::from(word as u32 % config.record_buckets));
        }
        let key = (i64::from(namespace) << 32) | i64::from(word as u32);
        config
            .vocabulary
            .names
            .binary_search(&key)
            .map(|index| config.name_rows[index])
            .map_err(|_| "policy received an id outside the record vocabulary".into())
    }

    fn record_token(&self, kind: i32, word: i32) -> Result<i64, String> {
        let config = &self.plan.config;
        if config.name_rows.is_empty() {
            return Ok(i64::from(word as u32 % config.record_buckets));
        }
        if !(TokenKind::Structure as i32..=TokenKind::ProgramKind as i32).contains(&kind) {
            return Err("policy received an invalid program token kind".into());
        }
        if TokenKind::of(kind as u16).is_numeric() {
            return Ok(config.number_rows[kind as usize]);
        }
        let key = (i64::from(kind) << 32) | i64::from(word as u32);
        config
            .vocabulary
            .tokens
            .binary_search(&key)
            .map(|index| config.token_rows[index])
            .map_err(|_| "policy received a program token outside the vocabulary".into())
    }

    fn clause_targets(
        &self,
        row: usize,
    ) -> Result<BTreeMap<(i32, i32), Vec<ClauseReference>>, String> {
        let schema = &self.plan.schema["relations"];
        let [kind, frame, clause, legal, object, definition, player, stack] = [
            "kind",
            "frame",
            "clause",
            "legal_at_resolution_start",
            "reference",
            "reference_definition",
            "reference_player",
            "stack",
        ]
        .map(|name| schema.field(name));
        let mut targets = BTreeMap::<_, Vec<_>>::new();
        let table = self.tables["relations"];
        for record in table.group(row) {
            if kind.integer(record) == 2 && legal.integer(record) != 2 {
                let slot = if stack.offset < table.stride {
                    stack.integer(record)
                } else {
                    0
                };
                let (object, definition) = if slot != 0 {
                    (self.stack_target(row, slot)?, 0)
                } else {
                    (object.integer(record), definition.integer(record))
                };
                targets
                    .entry((frame.integer(record), clause.integer(record)))
                    .or_default()
                    .push(ClauseReference {
                        object,
                        definition,
                        player: player.integer(record) != 0,
                    });
            }
        }
        Ok(targets)
    }

    fn program_reference(
        &mut self,
        row: usize,
        object: i32,
        definition: i32,
    ) -> Result<(i64, bool, i64), String> {
        let live = object > 0;
        Ok((
            self.target(row, object, 1)?,
            live,
            if live {
                0
            } else {
                self.definition(definition)?
            },
        ))
    }

    pub(super) fn facts(&mut self, out: &mut Prepared) -> Result<(), String> {
        let rows = self.tables["facts"];
        let retained = self.retained_programs();
        let count = |row| rows.count(row) + retained.map_or(0, |table| table.count(row));
        let cap = if retained.is_some() {
            bucket(
                (0..self.rows).map(count).max().unwrap_or(0),
                rows.capacity,
                self.capacity("facts"),
            )
        } else {
            self.capacity("facts")
        };
        let rows = self.groups("facts", self.rows, cap)?;
        let live_records = || {
            rows.rows().chain(retained.into_iter().flat_map(|table| {
                // All retained records use the same stride as the fact table.
                table.values.chunks_exact(table.stride)
            }))
        };
        let schema = &self.plan.schema["facts"];
        let config = &self.plan.config;
        let vocabulary = &config.vocabulary;
        let catalog = !config.name_rows.is_empty();
        let kind = schema.field("kind");
        let compact = matches!(
            self.options.facts.as_str(),
            "live_rows" | "bucketed_live_rows"
        );
        let known = |record: &[u8]| kind.integer(record) <= config.fact_kinds;
        let f = match self.options.facts.as_str() {
            "padded" => cap,
            "used_columns" => (0..self.rows).map(count).max().unwrap_or(0),
            "live_rows" => live_records().filter(|r| known(r)).count(),
            "bucketed_live_rows" => bucket(
                live_records().filter(|r| known(r)).count(),
                usize::MAX,
                config.min_fact_bucket,
            ),
            _ => return Err("unknown fact layout".into()),
        };
        let shape = [if compact { 1 } else { self.rows }, f];
        let kinds = out.index("facts/kinds", &shape, 0);
        let numeric = schema.numeric();
        let cols = out.float("facts/columns", &[shape[0], f, numeric.width], 0.0);
        let ids = out.index("facts/id_rows", &shape, 0);
        let id_mask = out.float("facts/id_mask", &shape, f32::from(!catalog));
        let details = out.index("facts/detail_rows", &shape, 0);
        let detail_mask = out.float("facts/detail_mask", &shape, f32::from(!catalog));
        let tokens = out.index("facts/token_rows", &shape, 0);
        let token_mask = out.float("facts/token_mask", &shape, 0.0);
        let sources = out.index("facts/source_rows", &shape, 0);
        let targets = out.index("facts/targets", &[shape[0] * f], 0);
        let linked = out.float("facts/linked", &shape, 0.0);
        let [ident, detail, source, object, value, ordinal] = [
            "id",
            "detail",
            "source_definition",
            "object",
            "value",
            "value_2",
        ]
        .map(|name| schema.field(name));
        let program_role = config.explicit_joins.then(|| schema.field("program_role"));
        let reference_stack = schema.field("reference_stack");
        let reference_stack = (config.explicit_joins && reference_stack.offset < rows.stride)
            .then_some(reference_stack);
        let frame_cap = self.capacity("relations");
        let mut live = 0;
        let mut program_tokens = Vec::new();
        let mut frame_tokens = Vec::new();
        let mut reference_tokens = Vec::new();
        let mut length = 0;
        let player_selector = config
            .explicit_joins
            .then(|| name_value("PlayerSelector::TargetClause"));
        for row in 0..self.rows {
            let base_count = rows.count(row);
            let mut previous_occurrence = None;
            let mut previous_token = None;
            let mut clause_targets = None;
            let mut execution = config
                .explicit_joins
                .then(|| ExecutionReferences::read(self, row))
                .transpose()?;
            if !compact {
                out.indexes[targets + row * f..][..f].fill(row as i64 * self.objects as i64);
            }
            for (slot, record) in rows
                .group(row)
                .chain(retained.into_iter().flat_map(|table| table.group(row)))
                .enumerate()
            {
                if slot == base_count {
                    previous_occurrence = None;
                    previous_token = None;
                }
                let k = kind.integer(record);
                let word = ident.integer(record);
                let detail = detail.integer(record);
                let source = source.integer(record);
                let ord = vocabulary.ordinal_ids.contains(&k);
                let named = k > 0 && !ord;
                let program = vocabulary.programs.contains(&k);
                let continuation =
                    config.explicit_joins && k == FactKind::ContinuationProgram as i32;
                let role = program_role.map_or(0, |field| field.integer(record));
                let stack = reference_stack.map_or(0, |field| field.integer(record));
                if stack != 0 && role != fact_program_role::REFERENCE_SLOT {
                    return Err("invalid execution stack target role".into());
                }
                let occurrence = match (continuation, role) {
                    (
                        true,
                        fact_program_role::SOURCE
                        | fact_program_role::CLAUSE_START
                        | fact_program_role::CLAUSE_REFERENCE,
                    ) => Some((word, fact_program_role::SOURCE)),
                    (true, fact_program_role::EXECUTION | fact_program_role::REFERENCE_SLOT) => {
                        Some((word, fact_program_role::EXECUTION))
                    }
                    (false, 0) => None,
                    _ => return Err("invalid continuation program role".into()),
                };
                let reference = matches!(
                    role,
                    fact_program_role::REFERENCE_SLOT | fact_program_role::CLAUSE_REFERENCE
                );
                let restriction = k == vocabulary.restriction;
                let named_detail =
                    restriction || (vocabulary.named_details.contains(&k) && detail != 0);
                let token_kind = value.integer(record);
                let (id, d, token, source) = if catalog {
                    let id = if named {
                        self.record_name(
                            if vocabulary.name_ids.contains(&k) {
                                vocabulary.name_namespace
                            } else {
                                vocabulary.token_namespace
                            },
                            word,
                        )?
                    } else {
                        0
                    };
                    let d = if named_detail {
                        self.record_name(
                            if restriction {
                                vocabulary.restriction_namespace
                            } else {
                                vocabulary.token_namespace
                            },
                            detail,
                        )?
                    } else {
                        if !program && detail != 0 {
                            return Err("fact kind carries no detail".into());
                        }
                        0
                    };
                    let token = if program {
                        self.record_token(token_kind, detail)?
                    } else {
                        0
                    };
                    (id, d, token, self.definition(source)?)
                } else {
                    let hashed = |word| i64::from(word as u32 % config.record_buckets);
                    (
                        hashed(if continuation { 0 } else { word }),
                        hashed(if reference { 0 } else { detail }),
                        0,
                        i64::from(source).rem_euclid(i64::from(config.record_buckets)),
                    )
                };
                if k > config.fact_kinds {
                    continue;
                }
                let i = if compact { live } else { row * f + slot };
                live += 1;
                let object = object.integer(record);
                out.indexes[kinds + i] = i64::from(k);
                out.indexes[ids + i] = id;
                out.indexes[details + i] = d;
                out.indexes[tokens + i] = token;
                out.indexes[sources + i] = source;
                out.indexes[targets + i] = self.target(row, object, 1)?;
                out.floats[linked + i] = f32::from(object > 0 && !continuation);
                if catalog {
                    out.floats[id_mask + i] = f32::from(named);
                    out.floats[detail_mask + i] = f32::from(named_detail);
                }
                let spec = FactReading {
                    divisor: config.fact_divisors.get(&k).copied().unwrap_or(1.0),
                    count: config.fact_counts.contains(&k),
                    program,
                    ordinal: if ord && !continuation { word as u32 } else { 0 },
                };
                let at = cols + i * numeric.width;
                numeric.read(
                    record,
                    &mut out.floats[at..at + numeric.width],
                    &self.plan.scales,
                    Some(&spec),
                    |_| false,
                );
                if continuation {
                    let execution = execution.as_mut().expect("bound execution routes");
                    if !execution.frames.contains(&word) {
                        return Err("continuation program has no frame header".into());
                    }
                    let token = program_tokens.len();
                    if occurrence == Some((word, fact_program_role::SOURCE)) {
                        let clauses = self.program_clauses.entry((row, word)).or_default();
                        if role == fact_program_role::CLAUSE_START {
                            clauses.insert(ordinal.integer(record), frame_tokens.len() as i64 + 1);
                        }
                    }
                    frame_tokens.push((i, (row * frame_cap) as i64 + i64::from(word) - 1));
                    if reference {
                        if token_kind != TokenKind::Integer as i32 {
                            return Err("effect execution reference is not an integer slot".into());
                        }
                        if role == fact_program_role::REFERENCE_SLOT {
                            let slot = execution
                                .slots
                                .get_mut(&(word, detail))
                                .ok_or("effect execution token has no matching reference slot")?;
                            slot.marked = true;
                            let (object, definition) = if stack != 0 {
                                (self.stack_target(row, stack)?, 0)
                            } else {
                                (slot.object, slot.definition)
                            };
                            let (object, live, definition) =
                                self.program_reference(row, object, definition)?;
                            reference_tokens.push((token, object, live, definition, 1));
                        } else {
                            let clause = detail
                                .checked_add(1)
                                .filter(|&clause| clause > 0)
                                .ok_or("invalid program clause reference")?;
                            if clause_targets.is_none() {
                                clause_targets = Some(self.clause_targets(row)?);
                            }
                            if let Some(targets) =
                                clause_targets.as_ref().unwrap().get(&(word, clause))
                            {
                                // Player selectors use the first eligible player in the clause.
                                // Object selectors pool the clause's eligible targets.
                                let targets: &[_] = if occurrence == previous_occurrence
                                    && previous_token
                                        == player_selector
                                            .map(|word| (TokenKind::Variant as i32, word))
                                {
                                    targets
                                        .iter()
                                        .find(|target| target.player)
                                        .map_or(&[], std::slice::from_ref)
                                } else {
                                    targets
                                };
                                let count = targets.len() as i64;
                                for target in targets {
                                    let (object, live, definition) = self.program_reference(
                                        row,
                                        target.object,
                                        target.definition,
                                    )?;
                                    reference_tokens.push((token, object, live, definition, count));
                                }
                            }
                        }
                    }
                }
                if program {
                    let starts = if occurrence.is_some() {
                        occurrence != previous_occurrence
                    } else {
                        ordinal.integer(record) == 0
                    };
                    if starts {
                        if length > 0 {
                            out.fact_lengths.push(length);
                            length = 0;
                        }
                    } else if length == 0 {
                        return Err("fact program does not start at ordinal zero".into());
                    }
                    length += 1;
                    out.floats[token_mask + i] = 1.0;
                    program_tokens.push((
                        i,
                        if !reference && numeric_token(token_kind) {
                            detail as f32
                        } else {
                            0.0
                        },
                    ));
                }
                previous_occurrence = occurrence;
                previous_token = program.then_some((token_kind, detail));
            }
            if execution.is_some_and(|execution| execution.slots.values().any(|slot| !slot.marked))
            {
                return Err("explicit_joins requires effect_execution_reference_positions for every execution reference slot".into());
            }
        }
        if length > 0 {
            out.fact_lengths.push(length);
        }
        if !program_tokens.is_empty() {
            let n = program_tokens.len();
            out.schedule("facts/programs/schedule", n, out.fact_lengths.len());
            let rows = out.index("facts/programs/rows", &[n], 0);
            let numbers = out.float("facts/programs/numbers", &[n], 0.0);
            let positions = out.index("facts/programs/positions", &[shape[0] * f], 0);
            let mask = out.mask("facts/programs/mask", &[shape[0] * f], 0);
            for (i, (fact, number)) in program_tokens.into_iter().enumerate() {
                out.indexes[rows + i] = fact as i64;
                out.floats[numbers + i] = number;
                out.indexes[positions + fact] = i as i64;
                out.masks[mask + fact] = 1;
            }
        }
        if !frame_tokens.is_empty() {
            let p = frame_tokens.len();
            let j = reference_tokens.len();
            let frame_rows = out.index("facts/programs/joins/frame_facts", &[p], 0);
            let frames = out.index("facts/programs/joins/frames", &[p], 0);
            let refs = out.index("facts/programs/joins/reference_tokens", &[j], 0);
            let objects = out.index("facts/programs/joins/reference_objects", &[j], 0);
            let masks = out.mask("facts/programs/joins/reference_object_mask", &[j], 0);
            let definitions = out.index("facts/programs/joins/reference_definitions", &[j], 0);
            let counts = out.index("facts/programs/joins/reference_counts", &[j], 0);
            for (i, (token, frame)) in frame_tokens.into_iter().enumerate() {
                out.indexes[frame_rows + i] = token as i64;
                out.indexes[frames + i] = frame;
            }
            for (i, (token, object, live, definition, count)) in
                reference_tokens.into_iter().enumerate()
            {
                out.indexes[refs + i] = token as i64;
                out.indexes[objects + i] = object;
                out.masks[masks + i] = u8::from(live);
                out.indexes[definitions + i] = definition;
                out.indexes[counts + i] = count;
            }
        }
        Ok(())
    }

    pub(super) fn effects(&mut self, out: &mut Prepared) -> Result<(), String> {
        let effects = self.groups("effects", self.rows, self.capacity("effects"))?;
        let details = self.groups("effect_details", self.rows, self.capacity("effect_details"))?;
        let members = self.groups("effect_members", self.rows, self.capacity("effect_members"))?;
        let (e, d, m) = (effects.len(), details.len(), members.len());
        if e == 0 && d == 0 && m == 0 {
            return Ok(());
        }
        let cfg = &self.plan.config;
        let vocab = &cfg.vocabulary;
        let schema = &self.plan.schema["effects"];
        let numeric = schema.numeric();
        let columns = out.float("effects/numeric", &[e, numeric.width], 0.0);
        let controller = out.index("effects/controller", &[e], 0);
        let controller_mask = out.float("effects/controller_mask", &[e], 0.0);
        let source_object = out.index("effects/source_object", &[e], 0);
        let source_mask = out.float("effects/source_object_mask", &[e], 0.0);
        let modifications = out.index("effects/modification_rows", &[e], 0);
        let sources = out.index("effects/source_rows", &[e], 0);
        let detail_rows = out.index("effects/detail_rows", &[d], 0);
        let detail_kinds = out.index("effects/detail_kinds", &[d], 0);
        let detail_numbers = out.float("effects/detail_numbers", &[d], 0.0);
        let detail_is_number = out.float("effects/detail_is_number", &[d], 0.0);
        let token_indexes = out.index("effects/token_indexes", &[e * 3 + d], 0);
        let routes = out.index("effects/routes", &[m], 0);
        let records = out.index("effects/member_records", &[m], 0);
        let fields = [
            "modification",
            "controller",
            "source",
            "source_definition",
            "detail_offset",
            "detail_count",
            "member_offset",
            "member_count",
        ]
        .map(|name| schema.field(name));
        let detail = &self.plan.schema["effect_details"];
        let kind = detail.field("kind");
        let value = detail.field("value");
        let member = self.plan.schema["effect_members"].field("object");
        let mut e_at = 0;
        let mut d_at = 0;
        let mut m_at = 0;
        let mut token = 0;
        for row in 0..self.rows {
            let mut detail_start = 0;
            let mut member_start = 0;
            let mut detail_rows_in = details.group(row);
            let mut member_rows_in = members.group(row);
            for record in effects.group(row) {
                let at = columns + e_at * numeric.width;
                numeric.read(
                    record,
                    &mut out.floats[at..at + numeric.width],
                    &self.plan.scales,
                    None,
                    |_| false,
                );
                let [word, owner, object, source, detail_at, detail_count, member_at, member_count] =
                    fields.map(|field| field.integer(record));
                out.indexes[controller + e_at] = self.target(row, owner, 1)?;
                out.floats[controller_mask + e_at] = f32::from(owner > 0);
                out.indexes[source_object + e_at] = self.target(row, object, 1)?;
                out.floats[source_mask + e_at] = f32::from(object > 0);
                out.indexes[modifications + e_at] =
                    self.record_name(vocab.token_namespace, word)?;
                out.indexes[sources + e_at] = if cfg.name_rows.is_empty() {
                    i64::from(source).rem_euclid(i64::from(cfg.record_buckets))
                } else {
                    self.definition(source)?
                };
                let d_count = detail_count as usize;
                let m_count = member_count as usize;
                if (d_count > 0 && detail_at as usize != detail_start)
                    || (m_count > 0 && member_at as usize != member_start)
                    || d_count > detail_rows_in.len()
                    || m_count > member_rows_in.len()
                {
                    return Err("invalid shared effect partition".into());
                }
                for header_part in 0..3 {
                    out.indexes[token_indexes + token] = (e_at * 3 + header_part) as i64;
                    token += 1;
                }
                out.effect_lengths.push(3 + d_count);
                for detail in detail_rows_in.by_ref().take(d_count) {
                    let kind = kind.integer(detail);
                    let word = value.integer(detail);
                    let program = *vocab
                        .effect_program_tokens
                        .get(kind as usize)
                        .ok_or("invalid effect detail kind")?;
                    out.indexes[detail_rows + d_at] = if program == 0 {
                        self.record_name(vocab.token_namespace, word)?
                    } else {
                        self.record_token(program, word)?
                    };
                    out.indexes[detail_kinds + d_at] = i64::from(kind);
                    out.floats[detail_numbers + d_at] = word as f32;
                    out.floats[detail_is_number + d_at] = f32::from(numeric_token(program));
                    out.indexes[token_indexes + token] = (e * 3 + d_at) as i64;
                    d_at += 1;
                    token += 1;
                }
                for edge in member_rows_in.by_ref().take(m_count) {
                    out.indexes[routes + m_at] = self.target(row, member.integer(edge), 1)?;
                    out.indexes[records + m_at] = e_at as i64;
                    m_at += 1;
                }
                detail_start += d_count;
                member_start += m_count;
                e_at += 1;
            }
            if detail_rows_in.len() > 0 || member_rows_in.len() > 0 {
                return Err("invalid shared effect partition".into());
            }
        }
        out.schedule("effects/schedule", e * 3 + d, e);
        Ok(())
    }
}
