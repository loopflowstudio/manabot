//! Copying spells and abilities on the stack (CR 707.10) and changing their
//! targets (CR 115.7).
//!
//! A copy is a new stack object with the original's choices; a copied spell
//! is a new `ObjectKind::SpellCopy` object that ceases to exist off the
//! stack (CR 704.5e), or becomes a token as a permanent spell resolves.
//!
//! New targets are chosen through `Decision::Retarget`, one slot at a time,
//! from the stack object's controller's perspective, but judged as one
//! assignment (CR 115.7e): an unchanged target may stay even if illegal,
//! and every change must be legal and leave each target that was legal
//! still legal. A slot offers a change, or keeping its target, only when
//! some choice for the later slots completes a legal assignment, so swaps
//! and coupled changes are reachable. The stack object keeps its original
//! targets until the last slot is decided; a pending copy joins the stack only then.
//! The final assignment and its targeting events are published together.

use crate::{
    cards::content_pack::default_content_pack,
    flow::{decision::Decision, game::Game, resolution::TargetingSource},
    state::{
        ability::TargetRequirement,
        effect::CopyException,
        game_object::{Object, PlayerId, Target},
        stack_object::StackObject,
    },
};

/// A live stack object or a copy whose final targets have yet to be chosen.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(untagged)]
pub enum Retargeted {
    Stack(Target),
    Copy(Box<PendingCopy>),
}

/// The original stack choices and the copy's face with exceptions applied.
/// The copy receives its identity when its final targets go on the stack.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PendingCopy {
    pub(crate) stacked: StackObject,
    #[serde(serialize_with = "serialize_copy_face")]
    pub(crate) face: Option<Object>,
}

impl PendingCopy {
    pub(crate) fn original(&self) -> Target {
        self.stacked.as_target()
    }
}

fn serialize_copy_face<S: serde::Serializer>(
    face: &Option<Object>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serde::Serialize::serialize(
        &face
            .as_ref()
            .map(|object| default_content_pack().copiable_values(object)),
        serializer,
    )
}

/// A stack object's targets as a change of targets sees them.
struct TargetChange {
    original: Vec<Target>,
    /// The targeting clause of each slot.
    clauses: Vec<usize>,
    requirements: Vec<TargetRequirement>,
    x: i32,
    /// The legal objects each slot could change to, other than its own
    /// target and the stack object itself.
    candidates: Vec<Vec<Target>>,
    /// Whether each original target was legal in the original assignment.
    originally_legal: Vec<bool>,
}

impl Game {
    fn retargeted_stack_object<'a>(&'a self, object: &'a Retargeted) -> Option<&'a StackObject> {
        match object {
            Retargeted::Stack(target) => {
                Some(&self.state.stack_objects[self.stack_index_of(*target)?])
            }
            Retargeted::Copy(copy) => Some(&copy.stacked),
        }
    }

    pub(crate) fn inherited_target(&self, object: &Retargeted, slot: usize) -> Option<Target> {
        self.retargeted_stack_object(object)?
            .targets()
            .get(slot)
            .copied()
    }

    fn target_change(&self, object: &Retargeted) -> Option<TargetChange> {
        let stacked = self.retargeted_stack_object(object)?;
        let (face, live) = match object {
            Retargeted::Stack(target) => (None, Some(*target)),
            Retargeted::Copy(copy) => (copy.face.as_ref(), None),
        };
        let original = stacked.targets().to_vec();
        let indices = stacked.target_req_indices();
        // Single-clause activations store no indices.
        let clauses: Vec<usize> = (0..original.len())
            .map(|slot| indices.get(slot).copied().unwrap_or(0))
            .collect();
        let requirements = match (face, stacked) {
            (Some(face), StackObject::Spell(spell)) => {
                face.target_requirements_for_mode(spell.mode)
            }
            _ => self.stack_target_requirements(stacked),
        };
        let controller = stacked.controller();
        let source = stacked.effect_source();
        let targeting = face.map_or_else(
            || self.targeting_source(controller, source.object()),
            |face| TargetingSource::printed(controller, face),
        );
        let fits = |target, requirement: &TargetRequirement| match face {
            Some(face) => {
                self.target_fits_pending_spell_clause(target, requirement, &targeting, face)
            }
            None => self.target_fits_clause(target, requirement, &targeting, source),
        };
        let candidates = original
            .iter()
            .zip(&clauses)
            .map(|(current, clause)| {
                requirements
                    .get(*clause)
                    .map_or_else(Vec::new, |requirement| {
                        self.target_candidates(&requirement.spec, controller)
                            .into_iter()
                            .filter(|&target| {
                                target != *current
                                    && Some(target) != live
                                    && fits(target, requirement)
                            })
                            .collect()
                    })
            })
            .collect();
        let mut change = TargetChange {
            original,
            clauses,
            requirements,
            x: stacked.x(),
            candidates,
            originally_legal: Vec::new(),
        };
        change.originally_legal = (0..change.original.len())
            .map(|slot| {
                change
                    .requirements
                    .get(change.clauses[slot])
                    .is_some_and(|requirement| fits(change.original[slot], requirement))
                    && self.slot_rules_hold(&change, &change.original, slot)
            })
            .collect();
        Some(change)
    }

    /// The clause rules and relation of `slot` against the other slots
    /// `assignment` already holds.
    fn slot_rules_hold(&self, change: &TargetChange, assignment: &[Target], slot: usize) -> bool {
        let clause = change.clauses[slot];
        let Some(requirement) = change.requirements.get(clause) else {
            return false;
        };
        let target = assignment[slot];
        let others = || {
            assignment
                .iter()
                .enumerate()
                .filter(move |(other, _)| *other != slot)
                .map(|(other, target)| (change.clauses[other], *target))
        };
        let mates = others()
            .filter(|(other, _)| *other == clause)
            .map(|(_, target)| target);
        self.can_add_clause_target(requirement, change.x, mates, target)
            && self.relation_admits(requirement, clause, target, others())
    }

    /// Whether `slot` of `assignment` is acceptable: a change obeys every
    /// rule, and an unchanged target that was legal stays legal.
    fn slot_acceptable(&self, change: &TargetChange, assignment: &[Target], slot: usize) -> bool {
        (assignment[slot] == change.original[slot] && !change.originally_legal[slot])
            || self.slot_rules_hold(change, assignment, slot)
    }

    fn assignment_acceptable(&self, change: &TargetChange, assignment: &[Target]) -> bool {
        (0..assignment.len()).all(|slot| self.slot_acceptable(change, assignment, slot))
    }

    /// Whether some choice for the remaining slots completes `assignment`.
    /// Keeping is tried first, so the usual answer is found at once; each
    /// prefix is pruned by its last slot, as every rule is pairwise or
    /// grows with the clause.
    fn completes(&self, change: &TargetChange, assignment: &mut Vec<Target>) -> bool {
        let slot = assignment.len();
        if slot == change.original.len() {
            return self.assignment_acceptable(change, assignment);
        }
        for option in
            std::iter::once(change.original[slot]).chain(change.candidates[slot].iter().copied())
        {
            assignment.push(option);
            let found = self.slot_acceptable(change, assignment, slot)
                && self.completes(change, assignment);
            assignment.pop();
            if found {
                return true;
            }
        }
        false
    }

    fn candidate_admits_completion(
        &self,
        change: &TargetChange,
        chosen: &[Target],
        candidate: Target,
        may_keep: bool,
    ) -> bool {
        let slot = chosen.len();
        let mut assignment: Vec<Target> = chosen.iter().copied().chain([candidate]).collect();
        if may_keep {
            self.slot_acceptable(change, &assignment, slot)
                && self.completes(change, &mut assignment)
        } else {
            assignment.extend_from_slice(&change.original[slot + 1..]);
            self.assignment_acceptable(change, &assignment)
        }
    }

    /// The changes slot `chosen.len()` admits after `chosen`. With
    /// `may_keep` ("choose new targets") the later slots may change too;
    /// otherwise ("change the target") they keep their targets.
    fn retarget_changes(
        &self,
        change: &TargetChange,
        chosen: &[Target],
        may_keep: bool,
    ) -> Vec<Target> {
        let slot = chosen.len();
        let Some(candidates) = change.candidates.get(slot) else {
            return Vec::new();
        };
        candidates
            .iter()
            .copied()
            .filter(|&candidate| {
                self.candidate_admits_completion(change, chosen, candidate, may_keep)
            })
            .collect()
    }

    fn keep_admits_completion(&self, change: &TargetChange, chosen: &[Target]) -> bool {
        self.candidate_admits_completion(change, chosen, change.original[chosen.len()], true)
    }

    /// The targets slot `slot` of the stack object could change to while
    /// the earlier slots keep theirs and the later ones may change.
    #[cfg(test)]
    pub(crate) fn retarget_candidates(&self, object: Target, slot: usize) -> Vec<Target> {
        let Some(change) = self.target_change(&Retargeted::Stack(object)) else {
            return Vec::new();
        };
        if slot >= change.original.len() {
            return Vec::new();
        }
        self.retarget_changes(&change, &change.original[..slot], true)
    }

    /// The actions of `Decision::Retarget` after `chosen`: the changes the
    /// next slot admits, and whether it may keep its target.
    pub(crate) fn retarget_offer(
        &self,
        object: &Retargeted,
        chosen: &[Target],
        may_keep: bool,
    ) -> (Vec<Target>, bool) {
        let Some(change) = self.target_change(object) else {
            return (Vec::new(), false);
        };
        if chosen.len() >= change.original.len() {
            return (Vec::new(), false);
        }
        let keep = may_keep && self.keep_admits_completion(&change, chosen);
        (self.retarget_changes(&change, chosen, may_keep), keep)
    }

    /// Whether `target` is a legal change for slot `chosen.len()`.
    pub(crate) fn retarget_accepts(
        &self,
        object: &Retargeted,
        chosen: &[Target],
        target: Target,
        may_keep: bool,
    ) -> bool {
        let Some(change) = self.target_change(object) else {
            return false;
        };
        change
            .candidates
            .get(chosen.len())
            .is_some_and(|candidates| candidates.contains(&target))
            && self.candidate_admits_completion(&change, chosen, target, may_keep)
    }

    /// The inherited target at the next slot, if keeping it admits a legal completion.
    pub(super) fn retarget_keep(&self, object: &Retargeted, chosen: &[Target]) -> Option<Target> {
        let change = self.target_change(object)?;
        let &target = change.original.get(chosen.len())?;
        self.keep_admits_completion(&change, chosen)
            .then_some(target)
    }

    /// Skip forced slots and publish only when the entire assignment is ready.
    pub(super) fn next_retarget(
        &mut self,
        player: PlayerId,
        object: Retargeted,
        mut chosen: Vec<Target>,
        may_keep: bool,
    ) -> Option<Decision> {
        let change = self.target_change(&object)?;
        // "Change the target" ends after the first change. Every other
        // slot keeps its target, which was checked when this change was offered.
        let finishing_single_change = !may_keep && !chosen.is_empty();
        while chosen.len() < change.original.len() {
            if !finishing_single_change
                && !self.retarget_changes(&change, &chosen, may_keep).is_empty()
            {
                return Some(Decision::Retarget {
                    player,
                    object,
                    chosen,
                    may_keep,
                });
            }
            chosen.push(change.original[chosen.len()]);
        }
        match object {
            Retargeted::Copy(copy) => {
                self.publish_copy(*copy, chosen);
            }
            Retargeted::Stack(target) if may_keep || finishing_single_change => {
                self.publish_targets(target, chosen);
            }
            Retargeted::Stack(_) => {}
        }
        None
    }

    pub(super) fn choose_copy_targets(
        &mut self,
        object: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
    ) -> Option<Decision> {
        let copy = self.prepare_copy(object, controller, exceptions)?;
        self.next_retarget(
            controller,
            Retargeted::Copy(Box::new(copy)),
            Vec::new(),
            true,
        )
    }

    /// Write the final targets of a live object and emit events for its changes.
    fn publish_targets(&mut self, object: Target, targets: Vec<Target>) {
        let index = self
            .stack_index_of(object)
            .expect("retargeted stack object");
        let controller = self.state.stack_objects[index].controller();
        let slots = self.state.stack_objects[index].targets_mut();
        let targeted: Vec<Target> = targets
            .iter()
            .zip(slots.iter())
            .filter(|(new, old)| new != old)
            .map(|(new, _)| *new)
            .collect();
        slots.copy_from_slice(&targets);
        self.emit_permanents_targeted(&targeted, object, controller);
    }

    #[cfg(test)]
    pub(crate) fn copy_stack_object(
        &mut self,
        object: Target,
        controller: PlayerId,
    ) -> Option<Target> {
        let copy = self.prepare_copy(object, controller, &[])?;
        let targets = copy.stacked.targets().to_vec();
        Some(self.publish_copy(copy, targets))
    }

    fn copiable_stack_object(&self, object: Target) -> Option<(StackObject, Option<Object>)> {
        Some(match self.stack_index_of(object) {
            Some(index) => {
                let stacked = &self.state.stack_objects[index];
                let source = match stacked {
                    StackObject::Spell(spell) => Some(self.state[spell.object].clone()),
                    _ => None,
                };
                (stacked.clone(), source)
            }
            None => {
                let Target::StackSpell(object) = object else {
                    return None;
                };
                let lki = self.state.spell_lki.get(&object)?;
                let saved = lki.copiable.as_ref()?;
                let source = Object::from_copiable_values(
                    saved.spell.id,
                    saved.spell.controller,
                    &saved.values,
                );
                (StackObject::Spell(saved.spell.clone()), Some(source))
            }
        })
    }

    fn prepare_copy(
        &self,
        original: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
    ) -> Option<PendingCopy> {
        let (mut stacked, mut face) = self.copiable_stack_object(original)?;
        match &mut stacked {
            StackObject::Spell(spell) => {
                if !exceptions.is_empty() {
                    face.as_mut()
                        .expect("copiable spell has a face")
                        .apply_copy_exceptions(exceptions);
                }
                spell.spent = spell.spent.without_mana();
                // A stack copy was never cast using the original's permission.
                spell.flashback = false;
                spell.from_prepared = false;
                spell.exile_instead_of_graveyard = false;
                spell.controller = controller;
            }
            StackObject::ActivatedAbility(ability) => ability.controller = controller,
            StackObject::TriggeredAbility(triggered) => triggered.controller = controller,
        }
        Some(PendingCopy { stacked, face })
    }

    fn publish_copy(&mut self, copy: PendingCopy, targets: Vec<Target>) -> Target {
        let PendingCopy { mut stacked, face } = copy;
        let controller = stacked.controller();
        let id = self.state.id_gen_mut().next_id();
        match &mut stacked {
            StackObject::Spell(spell) => {
                spell.object = self.create_spell_copy(
                    face.expect("copiable spell has a face"),
                    id,
                    controller,
                );
                spell.id = id;
            }
            StackObject::ActivatedAbility(ability) => ability.id = id,
            StackObject::TriggeredAbility(triggered) => triggered.id = id,
        }
        stacked.targets_mut().copy_from_slice(&targets);
        let target = stacked.as_target();
        self.push_to_stack(stacked);
        self.emit_permanents_targeted(&targets, target, controller);
        target
    }

    /// Put each prescribed-target copy on the stack, bottom first.
    pub(super) fn publish_spell_copies(
        &mut self,
        spell: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
        targets: impl IntoIterator<Item = Target>,
    ) {
        for target in targets {
            let Some(copy) = self.prepare_copy(spell, controller, exceptions) else {
                break;
            };
            let count = copy.stacked.targets().len();
            self.publish_copy(copy, vec![target; count]);
        }
    }

    /// A prescribed target must fit every announced slot under the
    /// copy's controller and characteristics, even for a departed spell.
    pub(super) fn legal_spell_copy_targets(
        &self,
        spell: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
        candidates: impl IntoIterator<Item = Target>,
    ) -> Vec<Target> {
        let Some((stacked @ StackObject::Spell(_), Some(mut face))) =
            self.copiable_stack_object(spell)
        else {
            return Vec::new();
        };
        for exception in exceptions {
            exception.apply(&mut face);
        }
        let original = stacked.targets().to_vec();
        if original.is_empty() {
            return Vec::new();
        }
        let StackObject::Spell(spell) = &stacked else {
            unreachable!()
        };
        let change = TargetChange {
            clauses: (0..original.len())
                .map(|slot| spell.target_req_indices.get(slot).copied().unwrap_or(0))
                .collect(),
            requirements: face.target_requirements_for_mode(spell.mode),
            x: stacked.x(),
            original,
            candidates: Vec::new(),
            originally_legal: Vec::new(),
        };
        let targeting = TargetingSource::printed(controller, &face);
        candidates
            .into_iter()
            .filter(|target| {
                let assignment = vec![*target; change.original.len()];
                assignment.iter().enumerate().all(|(slot, target)| {
                    change
                        .requirements
                        .get(change.clauses[slot])
                        .is_some_and(|requirement| {
                            self.target_fits_pending_spell_clause(
                                *target,
                                requirement,
                                &targeting,
                                &face,
                            ) && self.slot_rules_hold(&change, &assignment, slot)
                        })
                })
            })
            .collect()
    }
}
