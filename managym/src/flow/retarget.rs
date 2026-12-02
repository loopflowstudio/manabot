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
//! targets until the last slot is decided; the final assignment and its
//! targeting events are then published together.

use crate::{
    flow::{decision::Decision, game::Game, resolution::TargetingSource},
    state::{
        ability::TargetRequirement,
        effect::CopyException,
        game_object::{AbilitySource, Object, PlayerId, Target},
        stack_object::StackObject,
    },
};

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
    fn target_change(&self, object: Target) -> Option<TargetChange> {
        let stacked = &self.state.stack_objects[self.stack_index_of(object)?];
        let original = stacked.targets().to_vec();
        let indices = stacked.target_req_indices();
        // Single-clause activations store no indices.
        let clauses: Vec<usize> = (0..original.len())
            .map(|slot| indices.get(slot).copied().unwrap_or(0))
            .collect();
        let requirements = self.stack_target_requirements(stacked);
        let controller = stacked.controller();
        let source: AbilitySource = stacked.effect_source();
        let candidates = original
            .iter()
            .zip(&clauses)
            .map(|(current, clause)| {
                requirements
                    .get(*clause)
                    .map_or_else(Vec::new, |requirement| {
                        self.legal_clause_targets(requirement, controller, source)
                            .filter(|target| target != current && *target != object)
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
        let targeting = self.targeting_source(controller, source.object());
        change.originally_legal = (0..change.original.len())
            .map(|slot| {
                change
                    .requirements
                    .get(change.clauses[slot])
                    .is_some_and(|requirement| {
                        self.target_fits_clause(
                            change.original[slot],
                            requirement,
                            &targeting,
                            source,
                        )
                    })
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
        let Some(change) = self.target_change(object) else {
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
        object: Target,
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
        object: Target,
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

    /// Whether keeping slot `chosen.len()`'s current target admits a legal
    /// completion for the remaining slots.
    pub(crate) fn retarget_may_keep(&self, object: Target, chosen: &[Target]) -> bool {
        let Some(change) = self.target_change(object) else {
            return false;
        };
        chosen.len() < change.original.len() && self.keep_admits_completion(&change, chosen)
    }

    /// The next `Decision::Retarget` after `chosen`, keeping each slot that
    /// offers no change. Once every slot of a copy (`may_keep`) is decided,
    /// publishes them and emits targeting events (CR 707.10c) for every target,
    /// including kept ones. "Change the target" (`may_keep` false) changes
    /// only the first slot that can change and leaves the rest untouched.
    pub(crate) fn next_retarget(
        &mut self,
        player: PlayerId,
        object: Target,
        mut chosen: Vec<Target>,
        may_keep: bool,
    ) -> Option<Decision> {
        let change = self.target_change(object)?;
        while chosen.len() < change.original.len() {
            if !self.retarget_changes(&change, &chosen, may_keep).is_empty() {
                return Some(Decision::Retarget {
                    player,
                    object,
                    chosen,
                    may_keep,
                });
            }
            chosen.push(change.original[chosen.len()]);
        }
        if may_keep {
            self.publish_targets(object, chosen, true);
        }
        None
    }

    /// Continue after a slot is decided: "choose new targets" moves to the
    /// next slot; "change the target" keeps every later target.
    pub(crate) fn retarget_after(
        &mut self,
        player: PlayerId,
        object: Target,
        mut chosen: Vec<Target>,
        may_keep: bool,
    ) -> Option<Decision> {
        if may_keep {
            return self.next_retarget(player, object, chosen, true);
        }
        let index = self
            .stack_index_of(object)
            .expect("retargeted stack object");
        chosen.extend_from_slice(&self.state.stack_objects[index].targets()[chosen.len()..]);
        self.publish_targets(object, chosen, false);
        None
    }

    /// Write the final targets of `object` and emit targeting events: for
    /// every target of a new copy, or for each changed target.
    pub(crate) fn publish_targets(&mut self, object: Target, targets: Vec<Target>, copy: bool) {
        let index = self
            .stack_index_of(object)
            .expect("retargeted stack object");
        let controller = self.state.stack_objects[index].controller();
        let slots = self.state.stack_objects[index].targets_mut();
        let targeted: Vec<Target> = targets
            .iter()
            .zip(slots.iter())
            .filter(|(new, old)| copy || new != old)
            .map(|(new, _)| *new)
            .collect();
        slots.copy_from_slice(&targets);
        self.emit_permanents_targeted(&targeted, object, controller);
    }

    /// Copy a spell or ability on the stack under `controller` (CR 707.10);
    /// returns the copy as a target.
    pub(crate) fn copy_stack_object(
        &mut self,
        object: Target,
        controller: PlayerId,
    ) -> Option<Target> {
        self.copy_stack_object_with_exceptions(object, controller, &[])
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

    pub(super) fn copy_stack_object_with_exceptions(
        &mut self,
        object: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
    ) -> Option<Target> {
        let (original, source) = self.copiable_stack_object(object)?;
        let id = self.state.id_gen_mut().next_id();
        let copy = match original {
            StackObject::Spell(mut spell) => {
                let mut source = source.expect("copiable spell has characteristics");
                if !exceptions.is_empty() {
                    source.apply_copy_exceptions(exceptions);
                }
                spell.object = self.create_spell_copy(source, id, controller);
                spell.spent = spell.spent.without_mana();
                // A stack copy was never cast using the original’s permission.
                spell.flashback = false;
                spell.from_prepared = false;
                spell.exile_instead_of_graveyard = false;
                spell.id = id;
                spell.controller = controller;
                StackObject::Spell(spell)
            }
            StackObject::ActivatedAbility(mut ability) => {
                ability.id = id;
                ability.controller = controller;
                StackObject::ActivatedAbility(ability)
            }
            StackObject::TriggeredAbility(mut triggered) => {
                triggered.id = id;
                triggered.controller = controller;
                StackObject::TriggeredAbility(triggered)
            }
        };
        let target = copy.as_target();
        self.push_to_stack(copy);
        Some(target)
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
            let Some(copy) = self.copy_stack_object_with_exceptions(spell, controller, exceptions)
            else {
                break;
            };
            let count = self
                .state
                .stack_objects
                .last()
                .expect("new stack copy")
                .targets()
                .len();
            self.publish_targets(copy, vec![target; count], true);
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
        let source = stacked.effect_source();
        candidates
            .into_iter()
            .filter(|target| {
                let assignment = vec![*target; change.original.len()];
                assignment.iter().enumerate().all(|(slot, target)| {
                    change
                        .requirements
                        .get(change.clauses[slot])
                        .is_some_and(|requirement| {
                            self.target_fits_clause(*target, requirement, &targeting, source)
                                && self.slot_rules_hold(&change, &assignment, slot)
                        })
                })
            })
            .collect()
    }
}
