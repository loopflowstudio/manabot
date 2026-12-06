//! Opt-in common-knowledge history. Rules commit facts in native seat order.
//! Boards are cut at commitments and passes. Groups are derived from a slice,
//! so appending a pass never alters a fact or its cursor.

use std::{collections::BTreeSet, sync::Arc};

#[cfg(any(feature = "python", test))]
pub(super) mod groups;
#[cfg(test)]
mod tests;

use super::observation::{Observation, PlayerData};
use crate::{
    flow::{
        event::{GameEvent, ObjectEventRef},
        game::Game,
        turn::StepKind,
    },
    state::{
        card::CardDefId,
        game_object::{ObjectId, PlayerId, PublicId, Target},
        payment::PaymentReceipt,
        stack_object::StackObject,
    },
};

/// One public board with only its live rows. Lands played is a turn total
/// outside the existing policy layout.
#[derive(Debug)]
#[cfg_attr(test, derive(PartialEq, Eq))]
struct PublicBoard {
    observation: Observation,
    lands_played: u32,
}

impl PublicBoard {
    fn capture(game: &Game) -> Self {
        Self {
            observation: Observation::public(game),
            lands_played: game.state.turn.lands_played,
        }
    }

    fn contains(&self, id: PublicId) -> bool {
        let id = id.0 as i32;
        let obs = &self.observation;
        obs.agent_permanents
            .iter()
            .chain(&obs.opponent_permanents)
            .any(|row| row.id == id || row.object_id == Some(id))
            || obs
                .agent_cards
                .iter()
                .chain(&obs.opponent_cards)
                .any(|row| row.id == id)
            || obs.stack_objects.iter().any(|row| {
                row.stack_object_id == id
                    || row
                        .spell
                        .as_ref()
                        .is_some_and(|spell| spell.object_id == id)
            })
    }

    fn same_position(&self, other: &Self) -> bool {
        let a = &self.observation;
        let b = &other.observation;
        // Phase and step travel on the pass descriptors. Everything here is
        // public at priority, including the untapped sources and land plays.
        a.turn.turn_number == b.turn.turn_number
            && a.turn.active_player_id == b.turn.active_player_id
            && a.turn.creature_died_this_turn == b.turn.creature_died_this_turn
            && self.lands_played == other.lands_played
            && same_player(&a.agent, &b.agent)
            && same_player(&a.opponent, &b.opponent)
            && a.agent_cards == b.agent_cards
            && a.opponent_cards == b.opponent_cards
            && a.agent_permanents == b.agent_permanents
            && a.opponent_permanents == b.opponent_permanents
            && a.stack_objects == b.stack_objects
            && a.shared_effects == b.shared_effects
    }
}

/// Player rows equal apart from the combat phases and end steps begun this
/// turn: those count step progression, which travels on pass descriptors like
/// the phase and step themselves. Everything else, including additional
/// combats and end steps still to come, cuts a new board.
fn same_player(a: &PlayerData, b: &PlayerData) -> bool {
    if a.turn_history == b.turn_history {
        return a == b;
    }
    let mut b = b.clone();
    b.turn_history.combat_phases = a.turn_history.combat_phases;
    b.turn_history.end_steps = a.turn_history.end_steps;
    *a == b
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
enum PublicRole {
    Subject = 1,
    Target,
    Paid,
    Attacker,
    Blocker,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct RoleBinding {
    object: PublicId,
    role: PublicRole,
    ordinal: u32,
}

impl RoleBinding {
    fn new(object: PublicId, role: PublicRole, ordinal: usize) -> Self {
        Self {
            object,
            role,
            ordinal: ordinal.try_into().expect("public role ordinal"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub(crate) enum PublicChoice {
    Searched = 1,
    Scried,
    Surveilled,
    Kept,
    Mulliganed,
    Revealed,
    CostPaid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PublicFactKind {
    Passed,
    LandPlayed,
    Stack {
        mana: u32,
        x: i32,
    },
    AttackersDeclared,
    BlockersDeclared,
    Choice {
        choice: PublicChoice,
        amount: u32,
        amount2: u32,
        definition: Option<CardDefId>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PublicFact {
    id: u32,
    board: usize,
    actor: PlayerId,
    step: StepKind,
    kind: PublicFactKind,
    roles: Vec<RoleBinding>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PublicFactLog {
    facts: Vec<PublicFact>,
    boards: Vec<Arc<PublicBoard>>,
    land_play: Option<(PlayerId, ObjectId)>,
    surveil: [Vec<(u32, u32)>; 2],
}

impl PublicFactLog {
    fn cursor(&self) -> u32 {
        self.facts
            .len()
            .try_into()
            .expect("public fact log exhausted")
    }

    fn cut_board(&mut self, board: PublicBoard) -> usize {
        if self
            .boards
            .last()
            .is_none_or(|last| !last.same_position(&board))
        {
            self.boards.push(Arc::new(board));
        }
        self.boards.len() - 1
    }

    fn commit(
        &mut self,
        actor: PlayerId,
        kind: PublicFactKind,
        board: PublicBoard,
        roles: Vec<RoleBinding>,
    ) {
        let step = board.observation.turn.step;
        let board = self.cut_board(board);
        self.facts.push(PublicFact {
            id: self.cursor(),
            board,
            actor,
            step,
            kind,
            roles,
        });
    }
}

/// A receipt identifies the exact appearances that paid. A departed object
/// can have the same public ID as a later card row, so require its live appearance.
fn paid_roles(game: &Game, receipt: &PaymentReceipt, board: &PublicBoard) -> Vec<RoleBinding> {
    receipt
        .mana_sources()
        .into_iter()
        .map(|origin| origin.object)
        .chain(receipt.contributions().iter().map(|paid| paid.object))
        .filter(|&object| game.state.object(object).is_ok())
        .filter_map(|object| {
            game.object_event_ref(object)
                .map(|reference| reference.entity)
        })
        .filter(|&id| board.contains(id))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .enumerate()
        .map(|(ordinal, id)| RoleBinding::new(id, PublicRole::Paid, ordinal))
        .collect()
}

impl Game {
    #[cfg(any(feature = "python", test))]
    pub(crate) fn enable_public_facts(&mut self) {
        self.public_facts.get_or_insert_default();
    }

    fn record_public_commit(
        &mut self,
        actor: PlayerId,
        kind: PublicFactKind,
        roles: Vec<RoleBinding>,
    ) {
        let board = PublicBoard::capture(self);
        self.public_facts
            .as_mut()
            .expect("capture enabled")
            .commit(actor, kind, board, roles);
    }

    pub(crate) fn record_public_pass(&mut self, actor: PlayerId) {
        if self.public_facts.is_some() {
            self.record_public_commit(actor, PublicFactKind::Passed, Vec::new());
        }
    }

    pub(crate) fn start_public_land_play(&mut self, actor: PlayerId, object: ObjectId) {
        if let Some(log) = &mut self.public_facts {
            log.land_play = Some((actor, object));
        }
    }

    pub(crate) fn record_public_choice(
        &mut self,
        actor: PlayerId,
        choice: PublicChoice,
        amount: u32,
        amount2: u32,
    ) {
        if self.public_facts.is_some() {
            self.record_public_commit(
                actor,
                PublicFactKind::Choice {
                    choice,
                    amount,
                    amount2,
                    definition: None,
                },
                Vec::new(),
            );
        }
    }

    pub(crate) fn stage_public_surveil(&mut self, actor: PlayerId, looked: u32, milled: u32) {
        if let Some(log) = &mut self.public_facts {
            log.surveil[actor.0].push((looked, milled));
        }
    }

    fn public_target_id(&self, target: Target) -> Option<PublicId> {
        match target {
            Target::Player(player) => Some(self.state.players[player.0].id),
            Target::Permanent(permanent) => Some(self.permanent_event_ref(permanent)?.entity),
            Target::StackSpell(object) => Some(self.spell_on_stack(object)?.id),
            Target::StackAbility(id) => Some(id),
            Target::GraveyardCard(object) | Target::ExiledCard(object) => {
                Observation::public_card_zone(self, object)?;
                Some(self.observed_object_id(object))
            }
        }
    }

    pub(crate) fn record_public_attackers(&mut self, actor: PlayerId, first: usize) {
        if self.public_facts.is_none() {
            return;
        }
        let mut roles = Vec::new();
        let combat = self.state.combat.as_ref().expect("declaring attackers");
        for (ordinal, &(attacker, target)) in combat.attack_targets[first..].iter().enumerate() {
            if let Some(attacker) = self.permanent_event_ref(attacker) {
                roles.push(RoleBinding::new(
                    attacker.entity,
                    PublicRole::Attacker,
                    ordinal,
                ));
            }
            let defender = target
                .and_then(|target| self.attack_target_subject(target))
                .and_then(|target| self.public_target_id(target));
            if let Some(defender) = defender {
                roles.push(RoleBinding::new(defender, PublicRole::Target, ordinal));
            }
        }
        self.record_public_commit(actor, PublicFactKind::AttackersDeclared, roles);
    }

    pub(crate) fn record_public_blockers(
        &mut self,
        actor: PlayerId,
        assignments: &[(ObjectEventRef, Vec<ObjectEventRef>)],
    ) {
        if self.public_facts.is_none() {
            return;
        }
        let roles = assignments
            .iter()
            .flat_map(|(attacker, blockers)| {
                blockers.iter().map(move |blocker| (attacker, blocker))
            })
            .enumerate()
            .flat_map(|(ordinal, (attacker, blocker))| {
                [
                    RoleBinding::new(blocker.entity, PublicRole::Blocker, ordinal),
                    RoleBinding::new(attacker.entity, PublicRole::Blocked, ordinal),
                ]
            })
            .collect();
        self.record_public_commit(actor, PublicFactKind::BlockersDeclared, roles);
    }

    /// Read the committed object's targets and its payment from the stack.
    pub(crate) fn record_public_stack(&mut self, actor: PlayerId, target: Target) {
        if self.public_facts.is_none() {
            return;
        }
        let index = self
            .stack_index_of(target)
            .expect("committed object on stack");
        let object = &self.state.stack_objects[index];
        let board = PublicBoard::capture(self);
        let mut roles = vec![RoleBinding::new(object.id(), PublicRole::Subject, 0)];
        for (ordinal, &target) in object.targets().iter().enumerate() {
            if let Some(id) = self.public_target_id(target) {
                roles.push(RoleBinding::new(id, PublicRole::Target, ordinal));
            }
        }
        let (receipt, x) = match object {
            StackObject::Spell(spell) => (Some(&spell.spent), i32::from(spell.x)),
            StackObject::ActivatedAbility(ability) => (Some(&ability.paid), ability.x),
            StackObject::TriggeredAbility(_) => (None, 0),
        };
        let mana = if let Some(receipt) = receipt {
            roles.extend(paid_roles(self, receipt, &board));
            u32::from(receipt.total())
        } else {
            0
        };
        self.public_facts.as_mut().unwrap().commit(
            actor,
            PublicFactKind::Stack { mana, x },
            board,
            roles,
        );
    }

    pub(crate) fn record_public_resolution_payment(
        &mut self,
        actor: PlayerId,
        receipt: &PaymentReceipt,
    ) {
        if self.public_facts.is_none() {
            return;
        }
        let kind = PublicFactKind::Choice {
            choice: PublicChoice::CostPaid,
            amount: u32::from(receipt.total()),
            amount2: 0,
            definition: None,
        };
        let board = PublicBoard::capture(self);
        let roles = paid_roles(self, receipt, &board);
        self.public_facts
            .as_mut()
            .unwrap()
            .commit(actor, kind, board, roles);
    }

    /// Rules events that commit a fact. Other events reach the reader through
    /// the next commitment, pass, or current public board.
    pub(crate) fn record_public_event(&mut self, event: &GameEvent) {
        match event {
            GameEvent::SpellCast {
                caster, object_id, ..
            } => {
                self.record_public_stack(*caster, Target::StackSpell(*object_id));
            }
            GameEvent::AbilityTriggered {
                controller,
                ability,
                ..
            } => {
                self.record_public_stack(*controller, Target::StackAbility(*ability));
            }
            GameEvent::LibrarySearched { player } => {
                self.record_public_choice(*player, PublicChoice::Searched, 0, 0);
            }
            GameEvent::Surveilled { player } => {
                let (looked, milled) = self.public_facts.as_mut().unwrap().surveil[player.0]
                    .pop()
                    .unwrap_or_default();
                self.record_public_choice(*player, PublicChoice::Surveilled, looked, milled);
            }
            GameEvent::CardMoved {
                object_id,
                departed,
                face_down,
                ..
            } => {
                let log = self.public_facts.as_mut().unwrap();
                if let Some((actor, object)) = log.land_play {
                    if Some(object) == *departed {
                        log.land_play = None;
                        if !*face_down {
                            let roles = Observation::public_card_zone(self, *object_id)
                                .map(|_| {
                                    RoleBinding::new(
                                        self.observed_object_id(*object_id),
                                        PublicRole::Subject,
                                        0,
                                    )
                                })
                                .into_iter()
                                .collect();
                            self.record_public_commit(actor, PublicFactKind::LandPlayed, roles);
                        }
                    }
                }
            }
            GameEvent::CardRevealed { owner, definition } => {
                self.record_public_commit(
                    *owner,
                    PublicFactKind::Choice {
                        choice: PublicChoice::Revealed,
                        amount: 0,
                        amount2: 0,
                        definition: Some(*definition),
                    },
                    Vec::new(),
                );
            }
            _ => {}
        }
    }
}
