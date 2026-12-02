//! Bind continuation frames and their operands to the public stack.
use super::{kind, ContinuationFrame};
use crate::agent::observation::{StackObjectData, StackObjectKindData};

#[derive(Default)]
pub(crate) struct StackAssociations {
    /// Public stack identity to row, shared by headers, targets and execution operands.
    pub(crate) slots: std::collections::HashMap<i32, usize>,
    /// Owning continuation frame in stack order, absent for historical captures.
    pub(crate) frame_indexes: Option<Vec<usize>>,
}

impl StackAssociations {
    pub(super) fn join(&self, identity: Option<i32>) -> i64 {
        identity
            .and_then(|id| self.slots.get(&id))
            .map_or(0, |&slot| slot as i64 + 1)
    }
}

/// Each witnessed stack entry has exactly one owning frame. A resolution
/// link also witnesses the stack, but its frame only borrows the entry.
pub(crate) struct StackOwners(Vec<Option<usize>>);

impl StackOwners {
    pub(crate) fn new(entries: usize) -> Self {
        Self(vec![None; entries])
    }

    pub(crate) fn claim(&mut self, slot: usize, frame: usize) -> bool {
        self.0[slot].replace(frame).is_none()
    }

    pub(crate) fn finish(
        self,
        has_resolution_link: bool,
    ) -> Result<Option<Vec<usize>>, &'static str> {
        if !has_resolution_link && self.0.iter().all(Option::is_none) {
            return Ok(None);
        }
        let indexes = self
            .0
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("invalid continuation stack association: missing stack frame")?;
        Ok(Some(indexes))
    }
}

#[cfg(feature = "python")]
pub(crate) fn stack_frame_kind(spell: i32, activated: i32, triggered: i32) -> i32 {
    match (spell, activated, triggered) {
        (1, 0, 0) => i32::from(kind::SPELL),
        (0, 1, 0) => i32::from(kind::ACTIVATED_ABILITY),
        (0, 0, 1) => i32::from(kind::TRIGGERED_ABILITY),
        _ => 0,
    }
}

#[cfg(feature = "python")]
pub(crate) fn is_stack_ability(kind: i32) -> bool {
    kind == i32::from(kind::ACTIVATED_ABILITY) || kind == i32::from(kind::TRIGGERED_ABILITY)
}

#[cfg(feature = "python")]
fn is_stack_object_source(source: i32, stack_start: usize, slot: i32) -> bool {
    i64::from(source) == stack_start as i64 + i64::from(slot)
}

fn ability_sources_match(frame: Option<i32>, stack: Option<i32>) -> bool {
    // A departed source contributes its definition, checked with the other
    // program coordinates. Compare object identities when both are available.
    frame.zip(stack).is_none_or(|(frame, stack)| frame == stack)
}

#[cfg(feature = "python")]
pub(crate) struct PackedStackFrame {
    pub kind: i32,
    pub source: i32,
    /// Definition, ability and chosen mode in packed coordinates.
    pub program: [i32; 3],
}

#[cfg(feature = "python")]
impl PackedStackFrame {
    pub fn matches_header(&self, header: &Self, stack_start: usize, slot: i32) -> bool {
        self.kind != 0
            && self.kind == header.kind
            && self.program == header.program
            && if self.kind == i32::from(kind::SPELL) {
                is_stack_object_source(header.source, stack_start, slot)
            } else {
                ability_sources_match(
                    (header.source != 0).then_some(header.source),
                    (self.source != 0).then_some(self.source),
                )
            }
    }
}

#[cfg(feature = "python")]
pub(crate) fn is_spell_resolution_link(
    stack_kind: i32,
    parent: i32,
    source: i32,
    stack_start: usize,
    slot: i32,
) -> bool {
    stack_kind == i32::from(kind::SPELL)
        && parent == 0
        && is_stack_object_source(source, stack_start, slot)
}

/// Check that separately captured frames describe the same public stack.
pub(crate) fn stack_associations(
    stack: &[StackObjectData],
    frames: &[ContinuationFrame],
) -> Result<StackAssociations, String> {
    let mut associations = StackAssociations::default();
    let mut owners = StackOwners::new(stack.len());
    let mut resolving_spell = false;
    for (index, frame) in frames.iter().enumerate() {
        let mut last_position = None;
        for &(position, _) in &frame.effect_execution_stack_targets {
            let valid_slot = frame
                .effect_execution
                .get(position)
                .is_some_and(|&(kind, slot)| {
                    kind == crate::cards::tokens::TokenKind::Integer as u16
                        && (1..=frame.effect_execution_references.len()).contains(&(slot as usize))
                });
            if last_position.is_some_and(|last| last >= position)
                || !valid_slot
                || frame
                    .effect_execution_reference_positions
                    .binary_search(&position)
                    .is_err()
            {
                return Err("invalid execution stack target position".into());
            }
            last_position = Some(position);
        }
        for id in frame
            .targets
            .iter()
            .filter_map(|target| target.stack_object_id)
            .chain(
                frame
                    .effect_execution_stack_targets
                    .iter()
                    .map(|&(_, id)| id),
            )
        {
            let slot = stack
                .iter()
                .position(|object| {
                    object.stack_object_id == id && object.kind != StackObjectKindData::Spell
                })
                .ok_or_else(|| {
                    format!("invalid continuation stack association for targeted ability {id}")
                })?;
            associations.slots.insert(id, slot);
        }
        let Some(id) = frame.stack_object_id else {
            continue;
        };
        let invalid = || format!("invalid continuation stack association for object {id}");
        let (slot, object) = stack
            .iter()
            .enumerate()
            .find(|(_, object)| object.stack_object_id == id)
            .ok_or_else(invalid)?;
        associations.slots.insert(id, slot);
        let source_matches = match object.kind {
            StackObjectKindData::Spell => object
                .spell
                .as_ref()
                .is_some_and(|spell| frame.source.object == Some(spell.object_id)),
            _ => ability_sources_match(frame.source.object, object.source_permanent_id),
        };
        if !source_matches {
            return Err(invalid());
        }
        if frame.kind == kind::RESOLUTION {
            // A resolving spell borrows its stack entry from the owning spell frame.
            if frame.parent.is_some() || object.kind != StackObjectKindData::Spell {
                return Err(invalid());
            }
            resolving_spell = true;
            continue;
        }
        let expected_kind = match object.kind {
            StackObjectKindData::Spell => kind::SPELL,
            StackObjectKindData::ActivatedAbility => kind::ACTIVATED_ABILITY,
            StackObjectKindData::TriggeredAbility => kind::TRIGGERED_ABILITY,
        };
        if !owners.claim(slot, index)
            || frame.kind != expected_kind
            || frame.source.definition != u32::try_from(object.source_card_registry_key).ok()
            || frame.ability != object.ability_index.map(|index| index as usize)
            || frame.mode != object.chosen_mode
        {
            return Err(invalid());
        }
    }
    associations.frame_indexes = owners.finish(resolving_spell)?;
    Ok(associations)
}
