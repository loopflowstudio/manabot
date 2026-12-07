//! Intern program content separately from the embedding rows that pool it.

use std::{
    borrow::Cow,
    cmp::Reverse,
    collections::{HashMap, HashSet},
    ops::Range,
};

use crate::cards::tokens::TokenKind;

use super::{Encoder, Reservation, Slabs};

pub(super) type Token = [i32; 2];
const INTEGER: i32 = TokenKind::Integer as i32;
const BOOLEAN: i32 = TokenKind::Boolean as i32;
const DEFINITION: i32 = TokenKind::DefinitionRef as i32;

pub struct SceneCatalog {
    words: HashMap<Token, i64>,
    definitions: Vec<Vec<usize>>,
    programs: Vec<StaticProgram>,
    definitions_in_text: HashMap<i32, Vec<Token>>,
    pub(super) log_counts: Vec<f32>,
}

struct StaticProgram {
    text: Vec<Token>,
    bound: Vec<(i64, f32)>,
}

impl SceneCatalog {
    pub fn new(
        words: HashMap<(u16, i32), i64>,
        card_rules: Vec<Vec<Vec<(u16, i32)>>>,
        log_counts: Vec<f32>,
    ) -> Result<Self, String> {
        let words = words
            .into_iter()
            .map(|((k, v), row)| ([i32::from(k), v], row))
            .collect();
        let references: HashSet<i32> = card_rules
            .iter()
            .flatten()
            .flatten()
            .filter_map(|&(kind, value)| (i32::from(kind) == DEFINITION).then_some(value))
            .collect();
        let definitions_in_text = references
            .into_iter()
            .map(|id| Ok((id, expand_definition(id, &card_rules)?)))
            .collect::<Result<_, String>>()?;
        let mut catalog = Self {
            words,
            definitions: Vec::with_capacity(card_rules.len()),
            programs: Vec::new(),
            definitions_in_text,
            log_counts,
        };
        let mut program_ids = HashMap::new();
        for rules in card_rules {
            let mut ids = Vec::with_capacity(rules.len());
            for rule in rules {
                let mut text = Vec::with_capacity(rule.len());
                for (kind, value) in rule {
                    if i32::from(kind) == DEFINITION {
                        text.extend_from_slice(&catalog.definitions_in_text[&value]);
                    } else {
                        text.push([i32::from(kind), value]);
                    }
                }
                let id = match program_ids.get(&text) {
                    Some(&id) => id,
                    None => {
                        let id = catalog.programs.len();
                        let bound = catalog.bind(&text)?;
                        program_ids.insert(text.clone(), id);
                        catalog.programs.push(StaticProgram { text, bound });
                        id
                    }
                };
                ids.push(id);
            }
            catalog.definitions.push(ids);
        }
        Ok(catalog)
    }

    #[cfg(feature = "python")]
    pub fn card_bank(&self) -> Vec<Vec<Vec<(u16, i32)>>> {
        self.definitions
            .iter()
            .map(|rules| {
                rules
                    .iter()
                    .map(|&id| {
                        self.programs[id]
                            .text
                            .iter()
                            .map(|&[kind, value]| (kind as u16, value))
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    pub(super) fn word(&self, [kind, value]: Token) -> Result<i64, String> {
        self.words
            .get(&[kind, value])
            .copied()
            .ok_or_else(|| format!("unadmitted Scene program word ({kind}, {value})"))
    }

    fn bind(&self, text: &[Token]) -> Result<Vec<(i64, f32)>, String> {
        text.iter()
            .map(|&[kind, value]| {
                if matches!(kind, INTEGER | BOOLEAN) {
                    Ok((self.word([kind, 0])?, self.log(f64::from(value))))
                } else {
                    Ok((self.word([kind, value])?, 0.0))
                }
            })
            .collect()
    }

    fn definition(&self, id: i32) -> Result<&[usize], String> {
        self.definitions
            .get(id as usize)
            .map(Vec::as_slice)
            .ok_or_else(|| unadmitted_definition(id))
    }

    fn append_word(&self, word: Token, text: &mut Vec<Token>) -> Result<(), String> {
        match word {
            [DEFINITION, id] => {
                if let Some(expanded) = self.definitions_in_text.get(&id) {
                    text.extend_from_slice(expanded);
                } else {
                    for &program in self.definition(id)? {
                        text.extend_from_slice(&self.programs[program].text);
                    }
                }
            }
            _ => text.push(word),
        }
        Ok(())
    }

    pub(super) fn log(&self, value: f64) -> f32 {
        let magnitude = value.abs();
        let index = magnitude as usize;
        let log = match self.log_counts.get(index) {
            Some(&log) if index as f64 == magnitude => log,
            _ => (magnitude.ln_1p() / 10.0) as f32,
        };
        log.copysign(value as f32)
    }
}

fn unadmitted_definition(id: i32) -> String {
    format!("unadmitted Scene definition reference {id}")
}

type Rules = [Vec<Vec<(u16, i32)>>];

fn expand_definition(root: i32, rules: &Rules) -> Result<Vec<Token>, String> {
    let tokens = |id: i32| {
        rules
            .get(id as usize)
            .map(|programs| programs.iter().flatten())
            .ok_or_else(|| unadmitted_definition(id))
    };
    // Only ancestors on the current expansion path trigger the cycle marker.
    let mut stack = vec![(root, tokens(root)?)];
    let mut ancestors = HashSet::from([root]);
    let mut expanded = Vec::new();
    while let Some((id, words)) = stack.last_mut() {
        match words.next() {
            Some(&(kind, value)) if i32::from(kind) != DEFINITION => {
                expanded.push([i32::from(kind), value]);
            }
            Some(&(_, next)) if ancestors.insert(next) => stack.push((next, tokens(next)?)),
            Some(_) => expanded.push([DEFINITION, 0]),
            None => {
                ancestors.remove(id);
                stack.pop();
            }
        }
    }
    Ok(expanded)
}

pub(super) struct Expansion {
    pub text: Vec<Token>,
    pub boundaries: Vec<usize>,
}

impl Expansion {
    pub fn new(source: &[Token], catalog: &SceneCatalog) -> Result<Option<Self>, String> {
        if !source.iter().any(|word| word[0] == DEFINITION) {
            return Ok(None);
        }
        let mut text = Vec::with_capacity(source.len());
        let mut boundaries = Vec::with_capacity(source.len() + 1);
        boundaries.push(0);
        for &word in source {
            catalog.append_word(word, &mut text)?;
            boundaries.push(text.len());
        }
        Ok(Some(Self { text, boundaries }))
    }
}

struct PoolRow {
    tokens: Range<usize>,
    divisor: usize,
}

pub(super) struct ProgramPool<'a> {
    catalog: &'a SceneCatalog,
    encoder: Encoder,
    programs: HashMap<Cow<'a, [Token]>, usize>,
    bound: Vec<Cow<'a, [(i64, f32)]>>,
    offsets: Vec<usize>,
    long: Vec<Range<usize>>,
    ranges: HashMap<(usize, usize, usize), usize>,
    rows: Vec<PoolRow>,
    cards: HashMap<i32, usize>,
    pub definitions: Vec<i32>,
    card_rows: Vec<i64>,
    pooled_tokens: usize,
}

impl<'a> ProgramPool<'a> {
    pub fn new(catalog: &'a SceneCatalog, encoder: Encoder) -> Self {
        Self {
            catalog,
            encoder,
            programs: HashMap::new(),
            bound: Vec::new(),
            offsets: vec![0],
            long: Vec::new(),
            ranges: HashMap::new(),
            rows: vec![PoolRow {
                tokens: 0..0,
                divisor: 1,
            }],
            cards: HashMap::new(),
            definitions: Vec::new(),
            card_rows: Vec::new(),
            pooled_tokens: 0,
        }
    }

    fn insert(&mut self, text: Cow<'a, [Token]>, bound: Cow<'a, [(i64, f32)]>) -> usize {
        let id = self.bound.len();
        let start = self.offsets[id];
        let end = start + text.len();
        if text.len() > 2 {
            self.long.push(start..end);
        }
        self.offsets.push(end);
        self.bound.push(bound);
        self.programs.insert(text, id);
        id
    }

    fn subrange(&mut self, program: usize, span: Range<usize>) -> i64 {
        let key = (program, span.start, span.end);
        *self.ranges.entry(key).or_insert_with(|| {
            let row = self.rows.len();
            let base = self.offsets[program];
            let divisor = if self.offsets[program + 1] - base > 2 {
                span.len()
            } else {
                1
            };
            self.rows.push(PoolRow {
                tokens: base + span.start..base + span.end,
                divisor,
            });
            self.pooled_tokens += span.len();
            row
        }) as i64
    }

    pub fn reference(
        &mut self,
        raw: &'a [Token],
        expansion: Option<&Expansion>,
        span: Range<usize>,
    ) -> Result<i64, String> {
        if let Some(expansion) = expansion {
            let span = expansion.boundaries[span.start]..expansion.boundaries[span.end];
            let (text, span) = self.select(&expansion.text, span);
            self.reference_text(text, None, span)
        } else {
            let (text, span) = self.select(raw, span);
            self.reference_text(text, Some(text), span)
        }
    }

    fn select<'b>(&self, text: &'b [Token], span: Range<usize>) -> (&'b [Token], Range<usize>) {
        if self.encoder == Encoder::SeparateGru {
            let text = &text[span];
            (text, 0..text.len())
        } else {
            (text, span)
        }
    }

    fn reference_text(
        &mut self,
        text: &[Token],
        borrowed: Option<&'a [Token]>,
        span: Range<usize>,
    ) -> Result<i64, String> {
        if span.is_empty() {
            return Ok(0);
        }
        let program = match self.programs.get(text) {
            Some(&id) => id,
            None => {
                let key = borrowed.map_or_else(|| Cow::Owned(text.to_vec()), Cow::Borrowed);
                self.insert(key, Cow::Owned(self.catalog.bind(text)?))
            }
        };
        Ok(self.subrange(program, span))
    }

    pub fn label(&mut self, word: Token) -> Result<i64, String> {
        let source = [word];
        let expansion = Expansion::new(&source, self.catalog)?;
        let text = expansion
            .as_ref()
            .map_or(source.as_slice(), |expanded| &expanded.text);
        self.reference_text(text, None, 0..text.len())
    }

    fn static_reference(&mut self, static_id: usize) -> i64 {
        let program = &self.catalog.programs[static_id];
        if program.text.is_empty() {
            return 0;
        }
        let id = match self.programs.get(program.text.as_slice()) {
            Some(&id) => id,
            None => self.insert(Cow::Borrowed(&program.text), Cow::Borrowed(&program.bound)),
        };
        self.subrange(id, 0..program.text.len())
    }

    pub fn card_row(&mut self, definition: i32) -> i64 {
        if definition < 0 {
            return 0;
        }
        *self.cards.entry(definition).or_insert_with(|| {
            let row = self.rows.len();
            self.rows.push(PoolRow {
                tokens: 0..0,
                divisor: 1,
            });
            self.definitions.push(definition);
            self.card_rows.push(row as i64);
            row
        }) as i64
    }

    pub fn reserve(&self, reserved: &mut Reservation) {
        let count = self.offsets[self.bound.len()];
        let long_tokens: usize = self.long.iter().map(Range::len).sum();
        reserved.floats.extend([count, self.rows.len()]);
        reserved.indexes +=
            count + self.pooled_tokens + self.rows.len() + 1 + self.card_rows.len() + long_tokens;
        if !self.long.is_empty() && self.encoder == Encoder::Transformer {
            reserved.indexes += self.long.len() + 1 + long_tokens;
        }
    }

    pub fn write(&self, out: &mut Slabs, prefix: &str) -> Vec<usize> {
        let name = |field| format!("{prefix}/{field}");
        let count = self.offsets[self.bound.len()];
        let words = out.index(name("words"), &[count], 0);
        let numbers = out.float(name("numbers"), &[count], 0.0);
        for (i, &(word, number)) in self
            .bound
            .iter()
            .flat_map(|tokens| tokens.iter())
            .enumerate()
        {
            out.indexes[words + i] = word;
            out.floats[numbers + i] = number;
        }
        let pool = out.index(name("pool_tokens"), &[self.pooled_tokens], 0);
        let offsets = out.index(name("pool_offsets"), &[self.rows.len() + 1], 0);
        let divisors = out.float(name("divisor"), &[self.rows.len()], 1.0);
        let mut token = 0;
        for (i, row) in self.rows.iter().enumerate() {
            for at in row.tokens.clone() {
                out.indexes[pool + token] = at as i64;
                token += 1;
            }
            out.indexes[offsets + i + 1] = token as i64;
            out.floats[divisors + i] = row.divisor as f32;
        }
        out.put_indexes(name("card_rows"), &self.card_rows);
        self.write_schedule(out, prefix)
    }

    fn write_schedule(&self, out: &mut Slabs, prefix: &str) -> Vec<usize> {
        if self.long.is_empty() {
            return Vec::new();
        }
        let len = self.long.iter().map(Range::len).sum();
        let gather = out.index(format!("{prefix}/gather"), &[len], 0);
        if self.encoder == Encoder::Transformer {
            let offsets = out.index(format!("{prefix}/offsets"), &[self.long.len() + 1], 0);
            let positions = out.index(format!("{prefix}/positions"), &[len], 0);
            let mut cursor = 0;
            for (i, range) in self.long.iter().enumerate() {
                for (position, at) in range.clone().enumerate() {
                    out.indexes[gather + cursor] = at as i64;
                    out.indexes[positions + cursor] = position as i64;
                    cursor += 1;
                }
                out.indexes[offsets + i + 1] = cursor as i64;
            }
            self.long.iter().map(Range::len).collect()
        } else {
            let mut order: Vec<_> = self.long.iter().collect();
            order.sort_by_key(|range| Reverse(range.len()));
            let mut sizes = Vec::new();
            let mut cursor = 0;
            for step in 0..order[0].len() {
                while order.last().is_some_and(|range| range.len() <= step) {
                    order.pop();
                }
                sizes.push(order.len());
                for range in &order {
                    out.indexes[gather + cursor] = (range.start + step) as i64;
                    cursor += 1;
                }
            }
            sizes
        }
    }
}

pub(super) struct CardPrograms<'a> {
    pool: ProgramPool<'a>,
    rows: Vec<i64>,
    slots: Vec<i64>,
}

impl<'a> CardPrograms<'a> {
    pub fn new(
        catalog: &'a SceneCatalog,
        definitions: &[i32],
        encoder: Encoder,
    ) -> Result<Self, String> {
        let mut pool = ProgramPool::new(catalog, encoder);
        let mut rows = Vec::new();
        let mut slots = Vec::new();
        let mut known = HashMap::new();
        for (slot, &id) in definitions.iter().enumerate() {
            for &program in catalog.definition(id)? {
                let row = *known
                    .entry(program)
                    .or_insert_with(|| pool.static_reference(program));
                rows.push(row);
                slots.push(slot as i64);
            }
        }
        Ok(Self { pool, rows, slots })
    }

    pub fn reserve(&self, reserved: &mut Reservation) {
        self.pool.reserve(reserved);
        reserved.indexes += self.rows.len() + self.slots.len();
    }

    pub fn write(&self, slabs: &mut Slabs) -> Vec<usize> {
        slabs.put_indexes("cards/program_rows", &self.rows);
        slabs.put_indexes("cards/card_slots", &self.slots);
        self.pool.write(slabs, "cards/programs")
    }
}
