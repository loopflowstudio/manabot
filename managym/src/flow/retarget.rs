//! Copying spells and abilities on the stack (CR 707.10) and changing their
//! targets (CR 115.7).
//!
//! A copy is a new stack object with the original's choices; a copied spell
//! is a new `ObjectKind::Copy` object that ceases to exist off the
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

use std::{borrow::Cow, sync::Arc};

use crate::{
    cards::content_pack::default_content_pack,
    flow::{
        decision::{Decision, EffectFrame},
        game::Game,
    },
    state::{
        ability::TargetRequirement,
        card::StaticAbility,
        effect::CopyException,
        game_object::{Object, PlayerId, Target},
        stack_object::{Departed, StackObject},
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
struct TargetChange<'a> {
    stacked: &'a StackObject,
    requirements: Cow<'a, [TargetRequirement]>,
    /// The legal objects each slot could change to, other than its own
    /// target and the stack object itself.
    candidates: Vec<Vec<Target>>,
    /// Whether each original target was legal in the original assignment.
    originally_legal: Vec<bool>,
}

impl Game {
    pub(crate) fn retargeted_stack_object<'a>(
        &'a self,
        object: &'a Retargeted,
    ) -> Option<&'a StackObject> {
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

    fn target_change<'a>(&'a self, object: &'a Retargeted) -> Option<TargetChange<'a>> {
        let stacked = self.retargeted_stack_object(object)?;
        let (face, live) = match object {
            Retargeted::Stack(target) => (None, Some(*target)),
            Retargeted::Copy(copy) => (copy.face.as_ref(), None),
        };
        let requirements = self.stack_target_requirements(stacked, face);
        let controller = stacked.controller();
        // A retargetable object always has a source; only an inherent player ability lacks one.
        let source = stacked.effect_source()?;
        let targeting = face.map_or_else(
            || self.targeting_source(controller, source.object()),
            |face| self.face_targeting_source(controller, face),
        );
        let fits = |target, requirement: &TargetRequirement| match face {
            Some(face) => self.target_fits_pending_spell_clause(
                target,
                requirement,
                &targeting,
                face,
                stacked.x(),
            ),
            None => self.target_fits_clause(
                target,
                requirement,
                &targeting,
                source,
                stacked.linked_set(),
                stacked.x(),
                stacked.spent(),
                stacked.follows_departure(),
            ),
        };
        let original = stacked.targets();
        let candidates = original
            .iter()
            .enumerate()
            .map(|(slot, current)| {
                requirements
                    .get(stacked.target_clause(slot))
                    .map_or_else(Vec::new, |requirement| {
                        self.target_candidates(
                            &requirement.spec,
                            controller,
                            Some(self.linked_with(source.object(), stacked.linked_set())),
                        )
                        .filter(|&target| {
                            target != *current && Some(target) != live && fits(target, requirement)
                        })
                        .collect()
                    })
            })
            .collect();
        let originally_legal = original
            .iter()
            .enumerate()
            .map(|(slot, &target)| {
                requirements
                    .get(stacked.target_clause(slot))
                    .is_some_and(|requirement| {
                        fits(target, requirement)
                            && self.slot_rules_hold(stacked, requirement, original, slot)
                    })
            })
            .collect();
        Some(TargetChange {
            stacked,
            requirements,
            candidates,
            originally_legal,
        })
    }

    /// Check a slot against the targets already assigned to this and the other clauses.
    fn slot_rules_hold(
        &self,
        stacked: &StackObject,
        requirement: &TargetRequirement,
        assignment: &[Target],
        slot: usize,
    ) -> bool {
        let clause = stacked.target_clause(slot);
        let target = assignment[slot];
        let others = || {
            assignment
                .iter()
                .enumerate()
                .filter(move |(other, _)| *other != slot)
                .map(|(other, target)| (stacked.target_clause(other), *target))
        };
        let mates = others()
            .filter(|(other, _)| *other == clause)
            .map(|(_, target)| target);
        let can_replace =
            self.clause_target_filter(requirement, stacked.controller(), stacked.x(), mates);
        can_replace(target) && self.relation_admits(requirement, clause, target, others())
    }

    /// Whether `slot` of `assignment` is acceptable: a change obeys every
    /// rule, and an unchanged target that was legal stays legal.
    fn slot_acceptable(
        &self,
        change: &TargetChange<'_>,
        assignment: &[Target],
        slot: usize,
    ) -> bool {
        (assignment[slot] == change.stacked.targets()[slot] && !change.originally_legal[slot])
            || change
                .requirements
                .get(change.stacked.target_clause(slot))
                .is_some_and(|requirement| {
                    self.slot_rules_hold(change.stacked, requirement, assignment, slot)
                })
    }

    fn assignment_acceptable(&self, change: &TargetChange<'_>, assignment: &[Target]) -> bool {
        (0..assignment.len()).all(|slot| self.slot_acceptable(change, assignment, slot))
    }

    /// Whether some choice for the remaining slots completes `assignment`.
    /// Keeping is tried first, so the usual answer is found at once; each
    /// prefix is pruned by its last slot, as every rule is pairwise or
    /// grows with the clause.
    fn completes(&self, change: &TargetChange<'_>, assignment: &mut Vec<Target>) -> bool {
        let slot = assignment.len();
        if slot == change.stacked.targets().len() {
            return self.assignment_acceptable(change, assignment);
        }
        for option in std::iter::once(change.stacked.targets()[slot])
            .chain(change.candidates[slot].iter().copied())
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
        change: &TargetChange<'_>,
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
            assignment.extend_from_slice(&change.stacked.targets()[slot + 1..]);
            self.assignment_acceptable(change, &assignment)
        }
    }

    /// The changes slot `chosen.len()` admits after `chosen`. With
    /// `may_keep` ("choose new targets") the later slots may change too;
    /// otherwise ("change the target") they keep their targets.
    fn retarget_changes<'a>(
        &'a self,
        change: &'a TargetChange<'a>,
        chosen: &'a [Target],
        may_keep: bool,
    ) -> impl Iterator<Item = Target> + 'a {
        change.candidates[chosen.len()]
            .iter()
            .copied()
            .filter(move |&candidate| {
                self.candidate_admits_completion(change, chosen, candidate, may_keep)
            })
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
        let Some(&inherited) = change.stacked.targets().get(chosen.len()) else {
            return (Vec::new(), false);
        };
        let keep = may_keep && self.candidate_admits_completion(&change, chosen, inherited, true);
        (
            self.retarget_changes(&change, chosen, may_keep).collect(),
            keep,
        )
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
        let &target = change.stacked.targets().get(chosen.len())?;
        self.candidate_admits_completion(&change, chosen, target, true)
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
        while chosen.len() < change.stacked.targets().len() {
            if !finishing_single_change
                && self
                    .retarget_changes(&change, &chosen, may_keep)
                    .next()
                    .is_some()
            {
                return Some(Decision::Retarget {
                    player,
                    object,
                    chosen,
                    may_keep,
                });
            }
            chosen.push(change.stacked.targets()[chosen.len()]);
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
        departed: Option<&Departed>,
    ) -> Option<Decision> {
        let copy = self.prepare_copy(object, controller, exceptions, departed)?;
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
        let slots = self.state.stack_objects_mut()[index].targets_mut();
        let targeted: Vec<Target> = targets
            .iter()
            .copied()
            .filter(|target| {
                matches!(target, Target::Permanent(_) | Target::Player(_))
                    && !slots.contains(target)
            })
            .collect();
        slots.copy_from_slice(&targets);
        self.emit_targeted(&targeted, object, controller);
    }

    /// Copy a stack object, keeping its targets (CR 707.10).
    pub(crate) fn copy_stack_object(
        &mut self,
        object: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
        departed: Option<&Departed>,
    ) -> Option<Target> {
        let copy = self.prepare_copy(object, controller, exceptions, departed)?;
        let targets = copy.stacked.targets().to_vec();
        Some(self.publish_copy(copy, targets))
    }

    pub(crate) fn frame_departed(&self, frame: &EffectFrame) -> Option<&Arc<Departed>> {
        let context = frame.context?;
        let id = frame.completion.resolving_ability()?;
        let index = self.stack_index_of(Target::StackAbility(id))?;
        let StackObject::TriggeredAbility(trigger) = &self.state.stack_objects[index] else {
            return None;
        };
        if trigger.context != Some(context) {
            return None;
        }
        trigger.departed.as_ref()
    }

    fn prepare_copy(
        &self,
        original: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
        departed: Option<&Departed>,
    ) -> Option<PendingCopy> {
        let (mut stacked, mut face) = match self.stack_index_of(original) {
            Some(index) => {
                let stacked = &self.state.stack_objects[index];
                let source = match stacked {
                    StackObject::Spell(spell) => Some(self.state[spell.object].clone()),
                    _ => None,
                };
                (stacked.clone(), source)
            }
            None => match (original, departed?) {
                (Target::StackSpell(object), Departed::Spell(saved))
                    if saved.spell.object == object =>
                {
                    let source = Object::from_copiable_values(
                        saved.spell.id,
                        saved.spell.controller,
                        &saved.values,
                    );
                    (StackObject::Spell(saved.spell.clone()), Some(source))
                }
                (Target::StackAbility(_), Departed::Ability(ability))
                    if ability.as_target() == original =>
                {
                    (ability.clone(), None)
                }
                _ => return None,
            },
        };
        // CR 101.2, 707.10: "can't be copied" beats the copying effect.
        if face
            .as_ref()
            .is_some_and(|face| face.statics.contains(&StaticAbility::CantBeCopied))
        {
            return None;
        }
        match &mut stacked {
            StackObject::ActivatedAbility(ability) if ability.cant_be_copied => return None,
            StackObject::Spell(spell) => {
                if !exceptions.is_empty() {
                    face.as_mut()
                        .expect("copiable spell has a face")
                        .apply_copy_exceptions(exceptions);
                }
                // A copy retains prepare-spell identity (CR 723.3d), but
                // it was never cast (CR 707.10) and does not inherit flashback's
                // exit replacement (CR 702.34a) or spell-bound entry counters.
                spell.spent = spell.spent.without_mana();
                spell
                    .spent
                    .clear_cast_keyword(crate::state::permission::PlayKeyword::Warp);
                spell
                    .spent
                    .clear_cast_keyword(crate::state::permission::PlayKeyword::Dash);
                spell.extra_entry_counters = None;
                spell.leave_stack = crate::state::permission::LeaveStack::Normal;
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
                    crate::state::zone::ZoneType::Stack,
                );
                spell.id = id;
            }
            StackObject::ActivatedAbility(ability) => {
                if let Some(sink) = &mut self.ability_coverage {
                    if let Some(key) = sink.abilities.get(&ability.id).copied() {
                        sink.abilities.insert(id, key);
                    }
                }
                ability.id = id;
            }
            StackObject::TriggeredAbility(triggered) => triggered.id = id,
        }
        stacked.targets_mut().copy_from_slice(&targets);
        let target = stacked.as_target();
        self.push_to_stack(stacked);
        self.emit_targeted(&targets, target, controller);
        if let Target::StackSpell(object_id) = target {
            // Only triggers hear it: the stack entry is what everyone sees.
            self.emit_trigger_event(crate::flow::event::GameEvent::SpellCopied {
                object_id,
                controller,
            });
        }
        target
    }

    /// Put each prescribed-target copy on the stack, bottom first.
    pub(super) fn publish_spell_copies(
        &mut self,
        spell: Target,
        controller: PlayerId,
        exceptions: &[CopyException],
        targets: impl IntoIterator<Item = Target>,
        departed: Option<&Departed>,
    ) {
        for target in targets {
            let Some(copy) = self.prepare_copy(spell, controller, exceptions, departed) else {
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
        departed: Option<&Departed>,
    ) -> Vec<Target> {
        let Some(PendingCopy {
            stacked,
            face: Some(face),
        }) = self.prepare_copy(spell, controller, exceptions, departed)
        else {
            return Vec::new();
        };
        let slots = stacked.targets().len();
        if slots == 0 {
            return Vec::new();
        }
        let requirements = self.stack_target_requirements(&stacked, Some(&face));
        let targeting = self.face_targeting_source(controller, &face);
        candidates
            .into_iter()
            .filter(|&target| {
                let assignment = vec![target; slots];
                (0..slots).all(|slot| {
                    requirements
                        .get(stacked.target_clause(slot))
                        .is_some_and(|requirement| {
                            self.target_fits_pending_spell_clause(
                                target,
                                requirement,
                                &targeting,
                                &face,
                                stacked.x(),
                            ) && self.slot_rules_hold(&stacked, requirement, &assignment, slot)
                        })
                })
            })
            .collect()
    }
}
