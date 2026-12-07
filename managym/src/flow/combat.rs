use std::collections::{BTreeMap, BTreeSet};

use crate::agent::action::{Action, ActionSpace, ActionSpaceKind};
use crate::state::game_object::{ObjectId, PermanentId, PlayerId};

#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum DeclarationKind {
    Attackers,
    Blockers,
}

impl ActionSpace {
    /// Every offer in a declaration concerns the same creature and rules player.
    pub(crate) fn declarer(&self) -> Option<(DeclarationKind, PlayerId, PermanentId)> {
        match (self.kind, self.actions.first()?) {
            (
                ActionSpaceKind::DeclareAttacker,
                &Action::DeclareAttacker {
                    player, permanent, ..
                },
            ) => Some((DeclarationKind::Attackers, player, permanent)),
            (
                ActionSpaceKind::DeclareBlocker,
                &Action::DeclareBlocker {
                    player, blocker, ..
                },
            ) => Some((DeclarationKind::Blockers, player, blocker)),
            _ => None,
        }
    }
}

pub use crate::state::game_object::AttackTarget;

impl crate::Game {
    /// CR 508.4a: a creature put onto the battlefield attacking needs its
    /// defender (a player, or a planeswalker or battle
    /// still on the battlefield).
    pub(crate) fn can_still_be_attacked(&self, defender: AttackTarget) -> bool {
        match defender {
            AttackTarget::Player(_) => true,
            AttackTarget::Permanent(object) => self.state.permanent_of(object).is_some(),
        }
    }
}

/// Player attacks and declines retain their historical action bytes.
pub(crate) fn serialize_attack<S: serde::Serializer>(
    attack: &Option<AttackTarget>,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    match attack {
        Some(AttackTarget::Permanent(object)) => {
            crate::state::game_object::exact(object, serializer)
        }
        _ => serializer.serialize_bool(attack.is_some()),
    }
}

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct CombatState {
    /// CR 510.4 remembers which combatants had first or double strike
    /// when the first damage step began, even if their abilities change.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub first_strikers: Vec<PermanentId>,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub regular_damage_step: bool,
    /// Attacking creatures and their current defender (`None` once a
    /// non-player defender has left combat, CR 506.4c).
    pub attack_targets: Vec<(PermanentId, Option<AttackTarget>)>,
    /// CR 508.8 still counts an attacker whose row was removed from combat.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attacker_removed: bool,
    /// CR 509.1g. Blockers whose attacker left are still blocking this combat.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub orphaned_blockers: Vec<PermanentId>,
    pub attacker_to_blockers: BTreeMap<PermanentId, Vec<PermanentId>>,
    /// Prefix already in combat before declaration (CR 508.4).
    pub already_attacking: usize,
    /// Attackers that became blocked in this combat (CR 509.1h).
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub blocked: Vec<PermanentId>,
    pub attackers_to_declare: Vec<PermanentId>,
    pub blockers_to_declare: Vec<PermanentId>,
    /// Creatures that declined to attack earlier in this declaration, cleared
    /// once declaration finishes. Breaks attack symmetry across prompts.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub declined_attackers: Vec<PermanentId>,
    /// Creatures that declined to block earlier in this declaration, cleared
    /// once declaration finishes. Breaks block symmetry across prompts.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub declined_blockers: Vec<PermanentId>,
    /// Already answered this step, but an edit detached the declaration.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub detached_declarers: BTreeSet<PermanentId>,
    /// This declaration's attack tax payment has begun (CR 508.1h); cleared
    /// once the declaration finishes.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub attack_tax_charged: bool,
}

impl CombatState {
    pub(super) fn completed_declarers(&self, role: DeclarationKind) -> BTreeSet<PermanentId> {
        match role {
            DeclarationKind::Attackers => self
                .attackers()
                .chain(self.declined_attackers.iter().copied())
                .collect(),
            DeclarationKind::Blockers => self
                .attacker_to_blockers
                .values()
                .flatten()
                .chain(&self.declined_blockers)
                .copied()
                .collect(),
        }
    }

    pub fn attackers(&self) -> impl ExactSizeIterator<Item = PermanentId> + '_ {
        self.attack_targets.iter().map(|&(attacker, _)| attacker)
    }

    pub(super) fn had_attackers(&self) -> bool {
        !self.attack_targets.is_empty() || self.attacker_removed
    }

    pub fn remove_defender(&mut self, object: ObjectId) {
        for (_, target) in &mut self.attack_targets {
            if *target == Some(AttackTarget::Permanent(object)) {
                *target = None;
            }
        }
    }

    pub fn defender(&self, attacker: PermanentId) -> Option<AttackTarget> {
        self.attack_targets
            .iter()
            .find(|(id, _)| *id == attacker)
            .and_then(|&(_, target)| target)
    }

    pub fn is_blocked(&self, attacker: PermanentId) -> bool {
        self.blocked.contains(&attacker)
    }

    /// CR 509.1h. Return whether this attacker changed from unblocked to blocked.
    pub(super) fn mark_blocked(&mut self, attacker: PermanentId) -> bool {
        if self.is_blocked(attacker) {
            return false;
        }
        self.blocked.push(attacker);
        true
    }

    pub(super) fn assign_blocker(&mut self, blocker: PermanentId, attacker: PermanentId) -> bool {
        self.attacker_to_blockers
            .entry(attacker)
            .or_default()
            .push(blocker);
        self.mark_blocked(attacker)
    }

    /// Whether a live permanent is recorded as a blocking creature.
    pub fn is_blocking(&self, blocker: PermanentId) -> bool {
        self.orphaned_blockers.contains(&blocker)
            || self
                .attacker_to_blockers
                .values()
                .any(|blockers| blockers.contains(&blocker))
    }

    pub fn remove_from_combat(&mut self, id: PermanentId) {
        if let Some(index) = self.attack_targets.iter().position(|&(p, _)| p == id) {
            self.attack_targets.remove(index);
            self.attacker_removed = true;
            self.already_attacking -= usize::from(index < self.already_attacking);
        }
        self.attackers_to_declare.retain(|&p| p != id);
        self.blockers_to_declare.retain(|&p| p != id);
        self.declined_attackers.retain(|&p| p != id);
        self.declined_blockers.retain(|&p| p != id);
        if let Some(blockers) = self.attacker_to_blockers.remove(&id) {
            for blocker in blockers {
                if !self.is_blocking(blocker) {
                    self.orphaned_blockers.push(blocker);
                }
            }
        }
        self.orphaned_blockers.retain(|&p| p != id);
        self.blocked.retain(|&p| p != id);
        for blockers in self.attacker_to_blockers.values_mut() {
            blockers.retain(|&p| p != id);
        }
    }
    pub fn in_first_strike_damage_step(&self) -> bool {
        !self.first_strikers.is_empty() && !self.regular_damage_step
    }
}
