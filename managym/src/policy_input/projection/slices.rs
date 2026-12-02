//! Bind printed coordinates and retained clause markers while all IDs are on the host.

use super::{Batch, Prepared, OBJECTS};
use crate::agent::continuation::{
    is_spell_resolution_link, kind, require_complete_stack_association, stack_frame_kind,
    stack_header_source_matches,
};
use crate::cards::tokens::printed_programs::{
    CatalogSliceKey, ACTIVATION_SLICE, SPELL_SLICE, TRIGGER_SLICE,
};
use crate::policy_input::read_i32;

#[derive(Default)]
struct FrameProgram {
    key: Option<CatalogSliceKey>,
    clause: i32,
    asks: i32,
    slice: i64,
}

pub(super) struct Slices {
    pub stack: usize,
    pub relations: usize,
    pub clauses: usize,
    pub actions: usize,
    pub spell_parents: Vec<SpellParent>,
}

pub(super) struct SpellParent {
    pub row: usize,
    pub frame: i32,
    pub parent: i32,
}

impl Batch<'_> {
    fn printed_slice(&self, key: CatalogSliceKey) -> i64 {
        self.plan.config.slices.get(&key).copied().unwrap_or(0)
    }

    fn focus_definition(&self, row: usize, mut slot: i32) -> Result<i32, String> {
        if slot < 0 {
            return Ok(0);
        }
        for (segment, key) in OBJECTS.into_iter().enumerate() {
            let table = self.tables[key];
            if slot as usize >= table.capacity {
                slot -= table.capacity as i32;
                continue;
            }
            let id = match segment {
                2 | 3 => self.tables["semantic_cards"]
                    .group(row * 2 + segment % 2)
                    .nth(slot as usize)
                    .map_or(0, |record| read_i32(record, 0)),
                4 | 5 => table.group(row).nth(slot as usize).map_or(0, |record| {
                    self.plan.schema[key].field("definition").integer(record)
                }),
                _ => 0,
            };
            return Ok(self.admission.definition_row(i64::from(id))? as i32);
        }
        Err("invalid action focus for printed program".into())
    }

    pub(super) fn slices(&self, out: &mut Prepared) -> Result<Slices, String> {
        let relation_cap = self.capacity("relations");
        let stack_cap = self.capacity("stack");
        let relations = self.groups("relations", self.rows, relation_cap)?;
        let actions = self.tables["actions"];
        let focus = self.tables["action_focus"];
        let stacks = self.groups("stack", self.rows, stack_cap)?;
        let stack_start = self.original_objects - stacks.capacity;
        let stack_rows = out.index("stack_slices", &[self.rows, stack_cap], 0);
        let relation_rows = out.index("relation_slices", &[self.rows, relation_cap, 2], 0);
        let clause_rows = out.index("relation_clause_tokens", &[self.rows, relation_cap], 0);
        let action_rows = out.index("action_slices", &[actions.len()], 0);
        let r = &self.plan.schema["relations"];
        let a = &self.plan.schema["actions"];
        let parent = r.field("parent");
        let source = r.field("source");
        let stack = r.field("stack");
        let stack_link = (stack.offset < relations.stride).then_some(stack);
        let resolution_definition = r.field("resolution_definition");
        let resolution = (r.field("resolution_triggered").offset < relations.stride).then(|| {
            [
                resolution_definition,
                r.field("resolution_ability"),
                r.field("resolution_mode"),
                r.field("resolution_triggered"),
            ]
        });
        let [spell_flag, activated_flag, triggered_flag, stack_definition, stack_ability, stack_mode, stack_source] =
            [
                "spell",
                "activated_ability",
                "triggered_ability",
                "definition",
                "ability",
                "mode",
                "source",
            ]
            .map(|name| self.plan.schema["stack"].field(name));
        let [relation_kind, frame_kind, frame, definition, ability, mode, profile, reads_own_program, asks, active_clause, target_clause] =
            [
                "kind",
                "frame_kind",
                "frame",
                "source_definition",
                "ability",
                "mode",
                "spell_profile",
                "reads_own_program",
                "asks",
                "active_clause",
                "clause",
            ]
            .map(|name| r.field(name));
        let [cast, activate, choose_mode, choose_target, continuation, action_ability, action_mode, action_profile, offer_misses] =
            [
                "cast_spell",
                "activate_ability",
                "choose_mode",
                "choose_target",
                "continuation",
                "ability",
                "mode",
                "spell_profile",
                "reads_own_program",
            ]
            .map(|name| a.field(name));

        let mut spell_parents = Vec::new();
        let mut stack_frames = Vec::new();
        let mut resolving_spells = Vec::new();
        for row in 0..self.rows {
            let mut frames = Vec::<FrameProgram>::new();
            let mut asking = None;
            let stack_count = stacks.count(row);
            stack_frames.clear();
            stack_frames.resize(stack_count, 0);
            let mut linked_frames = 0;

            for (slot, relation) in relations.group(row).enumerate() {
                let relation_kind = relation_kind.integer(relation);
                let id = frame.integer(relation);
                let frame_kind = frame_kind.integer(relation);
                let clauses = self.program_clauses.get(&(row, id));
                if matches!(relation_kind, 1 | 11) {
                    let ability = ability.integer(relation);
                    let profile = profile.integer(relation);
                    let mode = mode.integer(relation);
                    let source_definition = definition.integer(relation);
                    let mut program_definition = source_definition;
                    let coordinates = match frame_kind as u8 {
                        kind::ACTIVATED_ABILITY | kind::ANNOUNCEMENT if ability > 0 => {
                            Some((ACTIVATION_SLICE, ability - 1, 0))
                        }
                        kind::TRIGGERED_ABILITY | kind::WAITING_TRIGGER | kind::PLACING_TRIGGER
                            if ability > 0 =>
                        {
                            Some((TRIGGER_SLICE, ability - 1, mode))
                        }
                        kind::SPELL | kind::ANNOUNCEMENT => Some((SPELL_SLICE, profile, mode)),
                        kind::RESOLUTION => resolution.and_then(|fields| {
                            let [definition, ability, mode, triggered] =
                                fields.map(|field| field.integer(relation));
                            program_definition = definition;
                            (ability > 0).then(|| {
                                (
                                    if triggered != 0 {
                                        TRIGGER_SLICE
                                    } else {
                                        ACTIVATION_SLICE
                                    },
                                    ability - 1,
                                    mode,
                                )
                            })
                        }),
                        _ => None,
                    };
                    let key = if let Some((kind, selector, mode)) = coordinates.filter(|_| {
                        program_definition > 0
                            && reads_own_program.integer(relation) == 0
                            && clauses.is_none()
                    }) {
                        let definition = self
                            .admission
                            .definition_row(i64::from(program_definition))?;
                        Some([definition as i32, kind, selector, mode, 0])
                    } else {
                        None
                    };
                    let asks = asks.integer(relation);
                    if asks != 0 {
                        asking = Some(frames.len());
                    }
                    let slice = key.map_or(0, |key| self.printed_slice(key));
                    frames.push(FrameProgram {
                        key,
                        clause: active_clause.integer(relation),
                        asks,
                        slice,
                    });
                    let stack = stack_link.map_or(0, |link| link.integer(relation));
                    if stack != 0 {
                        let index = (i64::from(stack) - 1) as usize;
                        let Some(object) = stacks.group(row).nth(index) else {
                            return Err("invalid packed continuation stack association".into());
                        };
                        let stack_kind = stack_frame_kind(
                            spell_flag.integer(object),
                            activated_flag.integer(object),
                            triggered_flag.integer(object),
                        );
                        if relation_kind == 1 && frame_kind == i32::from(kind::RESOLUTION) {
                            if !is_spell_resolution_link(
                                stack_kind,
                                parent.integer(relation),
                                source.integer(relation),
                                stack_start,
                                stack,
                            ) {
                                return Err("invalid packed continuation stack association".into());
                            }
                            resolving_spells.push((id, index));
                        } else {
                            if relation_kind != 1
                                || stack_kind == 0
                                || stack_kind != frame_kind
                                || stack_definition.integer(object) != source_definition
                                || stack_ability.integer(object) != ability
                                || stack_mode.integer(object) != mode
                                || !stack_header_source_matches(
                                    stack_kind,
                                    source.integer(relation),
                                    stack_source.integer(object),
                                    stack_start,
                                    stack,
                                )
                                || stack_frames[index] != 0
                            {
                                return Err("invalid packed continuation stack association".into());
                            }
                            stack_frames[index] = id;
                            linked_frames += 1;
                            out.indexes[stack_rows + row * stack_cap + index] = slice;
                        }
                    }
                }
                let Some(program) = frames.get((i64::from(id) - 1) as usize) else {
                    continue;
                };
                let clause = match relation_kind {
                    1 => program.clause,
                    2 => target_clause.integer(relation),
                    _ => 0,
                };
                let index = row * relation_cap + slot;
                if relation_kind == 1 {
                    out.indexes[relation_rows + index * 2] = program.slice;
                }
                if clause > 0 {
                    if let Some(mut key) = program.key {
                        key[4] = clause;
                        out.indexes[relation_rows + index * 2 + 1] = self.printed_slice(key);
                    } else {
                        out.indexes[clause_rows + index] = clauses
                            .and_then(|positions| positions.values().nth(clause as usize - 1))
                            .copied()
                            .unwrap_or(0);
                    }
                }
            }
            require_complete_stack_association(
                linked_frames,
                stack_count,
                !resolving_spells.is_empty(),
            )?;
            spell_parents.extend(
                resolving_spells
                    .drain(..)
                    .map(|(frame, stack)| SpellParent {
                        row,
                        frame,
                        parent: stack_frames[stack],
                    }),
            );

            for (slot, (action, focus)) in actions.group(row).zip(focus.group(row)).enumerate() {
                let key = if offer_misses.integer(action) != 0 {
                    None
                } else if activate.integer(action) != 0 && action_ability.integer(action) > 0 {
                    let definition = self.focus_definition(row, read_i32(focus, 0))?;
                    Some([
                        definition,
                        ACTIVATION_SLICE,
                        action_ability.integer(action) - 1,
                        0,
                        0,
                    ])
                } else if cast.integer(action) != 0 {
                    let definition = self.focus_definition(row, read_i32(focus, 0))?;
                    Some([
                        definition,
                        SPELL_SLICE,
                        action_profile.integer(action),
                        0,
                        0,
                    ])
                } else if let Some(frame) =
                    frames.get((i64::from(continuation.integer(action)) - 1) as usize)
                {
                    frame.key
                } else if let Some(frame) = asking.and_then(|at| frames.get(at)) {
                    match frame.key {
                        Some(mut key) if frame.asks == 2 && choose_mode.integer(action) != 0 => {
                            key[3] = action_mode.integer(action);
                            Some(key)
                        }
                        Some(mut key) if frame.clause > 0 && choose_target.integer(action) != 0 => {
                            key[4] = frame.clause;
                            Some(key)
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                out.indexes[action_rows + actions.end(row) as usize + slot] =
                    key.map_or(0, |key| self.printed_slice(key));
            }
        }
        Ok(Slices {
            stack: stack_rows,
            relations: relation_rows,
            clauses: clause_rows,
            actions: action_rows,
            spell_parents,
        })
    }
}
