use super::{Batch, Prepared, Slabs, OBJECTS};
use crate::policy_input::read_i32;

impl Batch<'_> {
    pub(super) fn objects(&mut self, out: &mut Slabs) -> Result<usize, String> {
        let b = self.rows;
        let c = self.capacity("agent_cards");
        let p = self.capacity("agent_permanents");
        let s = self.capacity("stack");
        let valid = out.float("validity", &[b, self.objects], 0.0);
        let ownership = out.mask("is_agent", &[b, self.objects], 0);
        let cards = out.index("card_rows", &[b, 2, c], self.admission.padding_definition());
        let permanent_rows = out.index(
            "permanent_rows",
            &[b, 2, p],
            self.admission.padding_definition(),
        );
        let stack_rows = out.index("stack_rows", &[b, s], self.admission.padding_definition());
        let stack_targets = out.index("stack_targets", &[b * s], 0);
        let stack_mask = out.float("stack_mask", &[b, s], 0.0);
        let permanent_width = self.plan.schema["agent_permanents"].numeric().width;
        let permanent = out.float("permanents", &[b, 2, p, permanent_width], 0.0);
        let links: Vec<_> = (0..self.plan.schema["agent_permanents"].links.len())
            .map(|i| {
                (
                    out.index(format!("link_targets/{i}"), &[b * 2 * p], 0),
                    out.float(format!("link_masks/{i}"), &[b, 2 * p], 0.0),
                )
            })
            .collect();
        let semantic = self.groups("semantic_cards", b * 2, c)?;
        let turn = self.groups("player_turn_state", b, 2)?;
        let card_turn = self.groups("card_turn_state", b * 2, c)?;
        let turn_readings = self.plan.schema["player_turn_state"].numeric();
        let mut start = 0;
        for (segment, key) in OBJECTS.into_iter().enumerate() {
            let cap = self.capacity(key);
            let schema = &self.plan.schema[key];
            let table = self.groups(key, b, cap)?;
            let numeric = schema.numeric();
            let definition = schema.fields.get("definition").copied();
            let stack_fields =
                (segment == 6).then(|| (schema.field("is_mine"), schema.field("source")));
            let seat = segment % 2;
            let width = numeric.width
                + match segment {
                    0 | 1 => turn_readings.width,
                    2 | 3 => 1,
                    _ => 0,
                };
            let features = match segment {
                0..=3 | 6 => out.float(key, &[b, cap, width], 0.0),
                _ => permanent,
            };
            for row in 0..b {
                let object_start = row * self.objects + start;
                let count = table.count(row);
                out.floats[valid + object_start..][..count].fill(1.0);
                if matches!(segment, 0 | 2 | 4) {
                    out.masks[ownership + object_start..][..cap].fill(1);
                }
                let (stride, seat_offset) = if matches!(segment, 4 | 5) {
                    (2, seat)
                } else {
                    (1, 0)
                };
                let offset = (row * stride + seat_offset) * cap;
                for (slot, record) in table.group(row).enumerate() {
                    let at = features + (offset + slot) * width;
                    numeric.read(
                        record,
                        &mut out.floats[at..at + width],
                        &self.plan.scales,
                        None,
                        None,
                    );
                    match segment {
                        4 | 5 => {
                            out.indexes[permanent_rows + offset + slot] = self.definition(
                                definition.expect("bound definition field").integer(record),
                            )?;
                            for (field, &(target, mask)) in schema.links.iter().zip(&links) {
                                let id = field.integer(record);
                                out.indexes[target + offset + slot] = self.target(row, id, 1)?;
                                out.floats[mask + offset + slot] = f32::from(id > 0);
                            }
                        }
                        6 => {
                            let (mine, source) = stack_fields.expect("bound stack fields");
                            out.masks[ownership + object_start + slot] =
                                u8::from(mine.integer(record) > 0);
                            out.indexes[stack_rows + offset + slot] = self.definition(
                                definition.expect("bound definition field").integer(record),
                            )?;
                            let id = source.integer(record);
                            out.indexes[stack_targets + offset + slot] = self.target(row, id, 1)?;
                            out.floats[stack_mask + offset + slot] = f32::from(id > 0);
                        }
                        _ => {}
                    }
                }
                match segment {
                    0 | 1 => {
                        let at = features + offset * width + numeric.width;
                        if let Some(record) = turn.group(row).nth(seat) {
                            turn_readings.read(
                                record,
                                &mut out.floats[at..at + turn_readings.width],
                                &self.plan.scales,
                                None,
                                None,
                            );
                        }
                    }
                    2 | 3 => {
                        let group = row * 2 + seat;
                        for (slot, rec) in semantic.group(group).enumerate() {
                            out.indexes[cards + group * c + slot] =
                                self.definition(read_i32(rec, 0))?;
                        }
                        for (slot, rec) in card_turn.group(group).enumerate() {
                            out.floats[features + (offset + slot) * width + numeric.width] =
                                f32::from(rec[0]);
                        }
                    }
                    4 | 5 => {
                        for &(target, _) in &links {
                            out.indexes[target + offset + count..][..cap - count]
                                .fill(row as i64 * self.objects as i64);
                        }
                    }
                    6 => out.indexes[stack_targets + offset + count..][..cap - count]
                        .fill(row as i64 * self.objects as i64),
                    _ => unreachable!(),
                }
            }
            start += cap;
        }
        if let Some((width, belief)) = &self.options.belief {
            for (row, entries) in belief.iter().enumerate() {
                let start = row * self.objects + start;
                for (slot, &(present, own)) in entries.iter().enumerate() {
                    out.floats[valid + start + slot] = f32::from(present);
                    out.masks[ownership + start + slot] = u8::from(own);
                }
                out.floats[valid + start + width] = 1.0;
            }
        }
        Ok(valid)
    }

    pub(super) fn knowledge(&mut self, out: &mut Slabs) -> Result<(), String> {
        for (key, ids, values, names) in [
            ("known_hand", "known_rows", "known_counts", &["count"][..]),
            (
                "known_library",
                "library_rows",
                "library_weights",
                &["position"][..],
            ),
            (
                "decklists",
                "deck_rows",
                "deck_counts",
                &["main", "unseen", "sideboard", "remaining_sideboard"][..],
            ),
        ] {
            let cap = self.capacity(key);
            let table = self.groups(key, self.rows * 2, cap)?;
            let shape = [self.rows, 2, cap, names.len()];
            let indexes = out.index(ids, &shape[..3], self.admission.padding_definition());
            let data = out.float(
                values,
                &shape[..if key == "decklists" { 4 } else { 3 }],
                0.0,
            );
            let schema = &self.plan.schema[key];
            let definition = schema.field("definition");
            let fields: Vec<_> = names.iter().map(|name| schema.field(name)).collect();
            for group in 0..self.rows * 2 {
                for (slot, record) in table.group(group).enumerate() {
                    let index = group * cap + slot;
                    out.indexes[indexes + index] = self.definition(definition.integer(record))?;
                    for (n, field) in fields.iter().enumerate() {
                        let value = field.number(record);
                        out.floats[data + index * fields.len() + n] = match key {
                            "known_library" => {
                                if value > 0.0 {
                                    1.0 / value
                                } else {
                                    0.0
                                }
                            }
                            "decklists" => value / 60.0,
                            _ => value,
                        };
                    }
                }
            }
        }
        Ok(())
    }

    pub(super) fn relations(&mut self, out: &mut Slabs) -> Result<(), String> {
        let cap = self.capacity("relations");
        let table = self.groups("relations", self.rows, cap)?;
        let shape = [self.rows, cap];
        let schema = &self.plan.schema["relations"];
        let numeric = schema.numeric();
        let feature = out.float("relation_features", &[self.rows, cap, numeric.width], 0.0);
        let valid = out.float("relation_valid", &shape, 0.0);
        let definitions = out.index(
            "relation_rows",
            &[self.rows, cap, 2],
            self.admission.padding_definition(),
        );
        let indexes = out.index("frame_indexes", &[self.rows * cap], 0);
        let links = ["source", "reference"].map(|name| schema.field(name));
        let targets =
            [0, 1].map(|i| out.index(format!("relation_objects/{i}"), &[self.rows * cap], 0));
        let masks = [0, 1].map(|i| out.float(format!("relation_object_masks/{i}"), &shape, 0.0));
        let defs = ["source_definition", "reference_definition"].map(|name| schema.field(name));
        let frame = schema.field("frame");
        let frame_kind = schema.field("frame_kind");
        let validity = schema.field("valid");
        for row in 0..self.rows {
            let start = row * cap;
            let count = table.count(row);
            out.indexes[indexes + start + count..][..cap - count].fill(start as i64);
            for target in targets {
                out.indexes[target + start + count..][..cap - count]
                    .fill(row as i64 * self.objects as i64);
            }
            for (slot, record) in table.group(row).enumerate() {
                let i = start + slot;
                let pending = matches!(frame_kind.integer(record), 7 | 8 | 10);
                let at = feature + i * numeric.width;
                numeric.read(
                    record,
                    &mut out.floats[at..at + numeric.width],
                    &self.plan.scales,
                    None,
                    pending.then_some((frame.offset, frame_kind.offset)),
                );
                out.floats[valid + i] = validity.number(record);
                out.indexes[indexes + i] =
                    start as i64 + i64::from(frame.integer(record)).saturating_sub(1).max(0);
                for pos in 0..2 {
                    let id = links[pos].integer(record);
                    out.indexes[targets[pos] + i] = self.target(row, id, 1)?;
                    out.floats[masks[pos] + i] = f32::from(id > 0);
                    out.indexes[definitions + i * 2 + pos] =
                        self.definition(defs[pos].integer(record))?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn actions(&mut self, out: &mut Prepared) -> Result<(), String> {
        let Prepared {
            slabs: out,
            legal_support,
            ..
        } = out;
        let cap = self.tables["actions"].capacity;
        let actions = self.groups("actions", self.rows, cap)?;
        let candidates = self.groups("name_candidates", self.rows, cap)?;
        let focus = self.groups("action_focus", self.rows, cap)?;
        let k = actions.len();
        let f = focus.stride / 4;
        let legal = out.mask("legal", &[self.rows, cap], 0);
        let positions = out.index("logit_positions", &[self.rows, cap], 0);
        let batches = out.index("legal_batches", &[k], 0);
        let slots = out.index("legal_slots", &[k], 0);
        let schema = &self.plan.schema["actions"];
        let numeric = schema.numeric();
        let features = out.float("action_features", &[k, numeric.width], 0.0);
        let frames = out.index("action_frames", &[k], 0);
        let frame_mask = out.float("action_frame_mask", &[k], 0.0);
        let name_rows = out.index("name_rows", &[k], 0);
        let name_mask = out.float("name_mask", &[k], 0.0);
        let first = out.index("group_first", &[k], 0);
        let last = out.index("group_last", &[k], 0);
        let group_mask = out.float("group_mask", &[k], 0.0);
        let group_counts = out.float("group_counts", &[k], 0.0);
        let definitions = out.index("candidate_rows", &[k], 0);
        let targets = out.index("focus", &[k, f], 0);
        let focus_mask = out.float("focus_mask", &[k, f], 0.0);
        let continuation = schema.field("continuation");
        let candidate = &self.plan.schema["name_candidates"];
        let artifact_only = candidate.fields.get("artifact_only").copied();
        let mut artifact_names = None;
        let names =
            ["name", "group_first", "group_last", "definition"].map(|name| candidate.field(name));
        let relation_count = self.capacity("relations");

        let mut i = 0;
        for row in 0..self.rows {
            let count = actions.count(row);
            if count != candidates.count(row) || count != focus.count(row) {
                return Err("packed action, focus and name rows do not align".into());
            }
            *legal_support &= count > 0;
            out.masks[legal + row * cap..][..count].fill(1);
            for (slot, ((action, name), focus)) in actions
                .group(row)
                .zip(candidates.group(row))
                .zip(focus.group(row))
                .enumerate()
            {
                out.indexes[positions + row * cap + slot] = i as i64;
                out.indexes[batches + i] = row as i64;
                out.indexes[slots + i] = slot as i64;
                let at = features + i * numeric.width;
                numeric.read(
                    action,
                    &mut out.floats[at..at + numeric.width],
                    &self.plan.scales,
                    None,
                    None,
                );
                let frame = continuation.integer(action);
                out.indexes[frames + i] =
                    (row * relation_count) as i64 + (i64::from(frame) - 1).max(0);
                out.floats[frame_mask + i] = f32::from(frame != 0);
                let [n, start, end, id] = names.map(|field| field.integer(name));
                out.indexes[name_rows + i] = i64::from(n);
                out.floats[name_mask + i] = f32::from(n > 0);
                let (lower, upper) = match artifact_only.map_or(0, |field| field.integer(name)) {
                    0 => ((i64::from(start) - 1).max(0), i64::from(end)),
                    1 if n == 0 && start > 0 && end >= start => {
                        let vocabulary = artifact_names.get_or_insert_with(|| {
                            crate::cards::content_pack::default_content_pack().name_candidates()
                        });
                        let artifact_rows = vocabulary.artifact_rows();
                        let find = |row: i32| {
                            artifact_rows
                                .binary_search(&((row - 1) as usize))
                                .map(|index| (vocabulary.len() + index) as i64)
                                .map_err(|_| "artifact group bounds must name printed artifacts")
                        };
                        (find(start)?, find(end)? + 1)
                    }
                    _ => return Err("invalid artifact naming group".into()),
                };
                out.indexes[first + i] = lower;
                out.indexes[last + i] = upper;
                out.floats[group_mask + i] = f32::from(start > 0);
                out.floats[group_counts + i] = (upper - lower).max(1) as f32;
                out.indexes[definitions + i] = self.definition(id)?;
                for at in 0..f {
                    let id = read_i32(focus, at * 4);
                    out.indexes[targets + i * f + at] = self.target(row, id, 0)?;
                    out.floats[focus_mask + i * f + at] = f32::from(id != -1);
                }
                i += 1;
            }
        }
        // Unrestricted groups use the dense prefix. Scoped groups use the
        // appended artifact subsequence of the same global embedding table.
        let artifact_rows = artifact_names
            .as_ref()
            .map_or(&[][..], |names| names.artifact_rows());
        let suffix = out.index("artifact_name_rows", &[artifact_rows.len()], 0);
        for (index, &row) in artifact_rows.iter().enumerate() {
            out.indexes[suffix + index] = row as i64 + 1;
        }
        Ok(())
    }

    pub(super) fn events(&mut self, out: &mut Slabs) -> Result<(), String> {
        let cap = self.capacity("events");
        let table = self.groups("events", self.rows, cap)?;
        let shape = [self.rows, cap];
        let pair = [self.rows, cap, 2];
        let kinds = out.index("events/kinds", &shape, 0);
        let amounts = out.float("events/amounts", &[self.rows, cap, 1], 0.0);
        let ages = out.float("events/ages", &shape, 0.0);
        let validity = out.mask("events/validity", &shape, 0);
        let counts = out.float("events/counts", &[self.rows, 1], 0.0);
        let definitions = out.index(
            "events/definitions",
            &pair,
            self.admission.padding_definition(),
        );
        let owners = out.index("events/owners", &pair, 0);
        let zones = out.index("events/zones", &pair, 0);
        let focus = out.index("events/focus", &pair, 0);
        let mask = out.mask("events/focus_mask", &pair, 0);
        let status = out.index("events/status", &pair, 0);
        let schema = &self.plan.schema["events"];
        let pairs = ["definition", "owner", "zone", "context", "status"]
            .map(|name| ["source", "target"].map(|role| schema.field(&format!("{role}_{name}"))));
        let kind = schema.field("kind");
        let amount = schema.field("amount");
        for row in 0..self.rows {
            let count = table.count(row);
            let start = row * cap;
            out.floats[counts + row] = count as f32;
            out.indexes[focus + 2 * (start + count)..][..2 * (cap - count)]
                .fill(row as i64 * self.objects as i64);
            for (slot, record) in table.group(row).enumerate() {
                let i = start + slot;
                out.indexes[kinds + i] = i64::from(kind.integer(record));
                out.floats[amounts + i] = amount.number(record) / 20.0;
                out.floats[ages + i] = (count - slot - 1) as f32;
                out.masks[validity + i] = 1;
                for pos in 0..2 {
                    let [definition, owner, zone, context, state] =
                        pairs.map(|fields| fields[pos].integer(record));
                    let i = i * 2 + pos;
                    out.indexes[definitions + i] = self.definition(definition)?;
                    out.indexes[owners + i] = i64::from(owner);
                    out.indexes[zones + i] = i64::from(zone);
                    out.indexes[focus + i] = self.target(row, context, 0)?;
                    out.masks[mask + i] = u8::from(context >= 0);
                    out.indexes[status + i] = i64::from(state);
                }
            }
        }
        Ok(())
    }
}
