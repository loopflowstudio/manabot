use super::{bucket, schedule, Batch, Prepared};
use crate::cards::tokens::TokenKind;
use crate::policy_input::readings::FactReading;

fn numeric_token(kind: i32) -> bool {
    kind == TokenKind::Integer as i32 || kind == TokenKind::Boolean as i32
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

    pub(super) fn facts(&mut self, out: &mut Prepared) -> Result<(), String> {
        let Prepared {
            slabs: out,
            fact_lengths,
            ..
        } = out;
        let cap = self.capacity("facts");
        let rows = self.groups("facts", self.rows, cap)?;
        let schema = &self.plan.schema["facts"];
        let config = &self.plan.config;
        let vocabulary = &config.vocabulary;
        let catalog = !config.name_rows.is_empty();
        let kind = schema.field("kind");
        let compact = self.options.facts == "bucketed_live_rows";
        let known = |record: &[u8]| kind.integer(record) <= config.fact_kinds;
        let f = match self.options.facts.as_str() {
            "padded" => cap,
            "used_columns" => (0..self.rows).map(|i| rows.count(i)).max().unwrap_or(0),
            "bucketed_live_rows" => bucket(
                rows.rows().filter(|r| known(r)).count(),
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
        let mut live = 0;
        let mut program_tokens = Vec::new();
        let mut length = 0;
        for row in 0..self.rows {
            if !compact {
                out.indexes[targets + row * f..][..f].fill(row as i64 * self.objects as i64);
            }
            for (slot, record) in rows.group(row).enumerate() {
                let k = kind.integer(record);
                let word = ident.integer(record);
                let detail = detail.integer(record);
                let source = source.integer(record);
                let ord = vocabulary.ordinal_ids.contains(&k);
                let named = k > 0 && !ord;
                let program = vocabulary.programs.contains(&k);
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
                        hashed(word),
                        hashed(detail),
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
                out.floats[linked + i] = f32::from(object > 0);
                if catalog {
                    out.floats[id_mask + i] = f32::from(named);
                    out.floats[detail_mask + i] = f32::from(named_detail);
                }
                let spec = FactReading {
                    divisor: config.fact_divisors.get(&k).copied().unwrap_or(1.0),
                    count: config.fact_counts.contains(&k),
                    program,
                    ordinal: if ord { word as u32 } else { 0 },
                };
                let at = cols + i * numeric.width;
                numeric.read(
                    record,
                    &mut out.floats[at..at + numeric.width],
                    &self.plan.scales,
                    Some(&spec),
                    None,
                );
                if program {
                    if ordinal.integer(record) == 0 {
                        if length > 0 {
                            fact_lengths.push(length);
                            length = 0;
                        }
                    } else if length == 0 {
                        return Err("fact program does not start at ordinal zero".into());
                    }
                    length += 1;
                    out.floats[token_mask + i] = 1.0;
                    program_tokens.push((
                        i,
                        if numeric_token(token_kind) {
                            detail as f32
                        } else {
                            0.0
                        },
                    ));
                }
            }
        }
        if length > 0 {
            fact_lengths.push(length);
        }
        if !program_tokens.is_empty() {
            let n = program_tokens.len();
            schedule(out, "facts/programs/schedule", n, fact_lengths.len());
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
        Ok(())
    }

    pub(super) fn effects(&mut self, out: &mut Prepared) -> Result<(), String> {
        let Prepared {
            slabs: out,
            effect_lengths,
            ..
        } = out;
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
                    None,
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
                effect_lengths.push(3 + d_count);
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
        schedule(out, "effects/schedule", e * 3 + d, e);
        Ok(())
    }
}
