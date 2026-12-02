//! Opt-in common-knowledge history. Rules commit facts in native seat order.
//! Boards are cut at commitments and passes. Groups are derived from a slice,
//! so appending a pass never alters a fact or its cursor.

use std::{collections::BTreeSet, sync::Arc};

pub(crate) mod groups;
#[cfg(test)]
mod tests;

use super::observation::Observation;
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

const CHUNK_SIZE: usize = 32;

#[derive(Clone, Debug)]
struct Journal<T> {
    tail: Option<Arc<Chunk<T>>>,
    len: u32,
}

impl<T> Default for Journal<T> {
    fn default() -> Self {
        Self { tail: None, len: 0 }
    }
}

#[derive(Clone, Debug)]
struct Chunk<T> {
    earlier: Option<Arc<Chunk<T>>>,
    rows: Vec<T>,
}

impl<T: Clone> Journal<T> {
    fn push(&mut self, row: T) -> u32 {
        if self
            .tail
            .as_ref()
            .is_none_or(|tail| tail.rows.len() == CHUNK_SIZE)
        {
            self.tail = Some(Arc::new(Chunk {
                earlier: self.tail.take(),
                rows: Vec::new(),
            }));
        }
        Arc::make_mut(self.tail.as_mut().expect("append chunk"))
            .rows
            .push(row);
        let id = self.len;
        self.len = id.checked_add(1).expect("public journal exhausted");
        id
    }

    fn last(&self) -> Option<&T> {
        self.tail.as_ref()?.rows.last()
    }

    fn since(&self, start: u32) -> impl Iterator<Item = &T> {
        let mut slices = Vec::new();
        let mut next = self.tail.as_deref();
        let mut end = self.len;
        while let Some(chunk) = next {
            if end <= start {
                break;
            }
            let begin = end - chunk.rows.len() as u32;
            slices.push(&chunk.rows[start.saturating_sub(begin) as usize..]);
            end = begin;
            next = chunk.earlier.as_deref();
        }
        slices.into_iter().rev().flatten()
    }
}

/// One public board with only its live rows. Lands played is a turn total
/// outside the existing policy layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PublicBoard {
    pub(crate) observation: Observation,
    pub(crate) lands_played: u32,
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

    fn same_pass_position(&self, other: &Self) -> bool {
        let a = &self.observation;
        let b = &other.observation;
        // Phase and step travel on the pass descriptors. Everything here is
        // public at priority, including the untapped sources and land plays.
        a.turn.turn_number == b.turn.turn_number
            && a.turn.active_player_id == b.turn.active_player_id
            && a.turn.creature_died_this_turn == b.turn.creature_died_this_turn
            && self.lands_played == other.lands_played
            && a.agent == b.agent
            && a.opponent == b.opponent
            && a.agent_cards == b.agent_cards
            && a.opponent_cards == b.opponent_cards
            && a.agent_permanents == b.agent_permanents
            && a.opponent_permanents == b.opponent_permanents
            && a.stack_objects == b.stack_objects
            && a.shared_effects == b.shared_effects
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PublicPass {
    pub(crate) actor: PlayerId,
    pub(crate) step: StepKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum PublicRole {
    Subject = 1,
    Target,
    Paid,
    Attacker,
    Blocker,
    Blocked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RoleBinding {
    pub(crate) object: PublicId,
    pub(crate) role: PublicRole,
    pub(crate) ordinal: u32,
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
pub(crate) enum PublicFactKind {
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
pub(crate) struct PublicFact {
    pub(crate) id: u32,
    pub(crate) board: u32,
    pub(crate) actor: PlayerId,
    pub(crate) step: StepKind,
    pub(crate) kind: PublicFactKind,
    pub(crate) roles: Vec<RoleBinding>,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PublicFactLog {
    facts: Journal<PublicFact>,
    boards: Journal<Arc<PublicBoard>>,
    land_play: Option<(PlayerId, ObjectId)>,
    surveil: [Vec<(u32, u32)>; 2],
}

impl PublicFactLog {
    pub(crate) fn cursor(&self) -> u32 {
        self.facts.len
    }

    pub(crate) fn facts_since(&self, since: u32) -> impl Iterator<Item = &PublicFact> {
        self.facts.since(since)
    }

    pub(crate) fn boards_since(&self, since: u32) -> impl Iterator<Item = &PublicBoard> {
        self.boards.since(since).map(Arc::as_ref)
    }

    fn cut_board(&mut self, board: Arc<PublicBoard>) -> u32 {
        if self
            .boards
            .last()
            .is_some_and(|last| last.same_pass_position(&board))
        {
            self.boards.len - 1
        } else {
            self.boards.push(board)
        }
    }

    fn commit(
        &mut self,
        actor: PlayerId,
        kind: PublicFactKind,
        board: PublicBoard,
        roles: Vec<RoleBinding>,
    ) {
        let step = board.observation.turn.step;
        let board = self.cut_board(Arc::new(board));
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
    pub(crate) fn enable_public_facts(&mut self) {
        if self.public_facts.is_none() {
            let mut log = PublicFactLog::default();
            log.cut_board(Arc::new(PublicBoard::capture(self)));
            self.public_facts = Some(Box::new(log));
        }
    }

    pub(crate) fn fork_with_public_facts(&self) -> Self {
        let mut fork = self.clone();
        fork.public_facts = self.public_facts.clone();
        fork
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
            Target::GraveyardCard(object) => {
                Observation::public_card_zone(self, object)?;
                Some(self.observed_object_id(object))
            }
        }
    }

    fn public_target_roles(
        &self,
        subject: Option<PublicId>,
        targets: &[Target],
    ) -> Vec<RoleBinding> {
        subject
            .map(|id| RoleBinding::new(id, PublicRole::Subject, 0))
            .into_iter()
            .chain(targets.iter().enumerate().filter_map(|(ordinal, &target)| {
                Some(RoleBinding::new(
                    self.public_target_id(target)?,
                    PublicRole::Target,
                    ordinal,
                ))
            }))
            .collect()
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

    pub(crate) fn record_public_activation(&mut self) {
        if self.public_facts.is_none() {
            return;
        }
        let Some(StackObject::ActivatedAbility(ability)) = self.state.stack_objects.last() else {
            unreachable!("just activated")
        };
        let kind = PublicFactKind::Stack {
            mana: u32::from(ability.paid.total()),
            x: ability.x,
        };
        let board = PublicBoard::capture(self);
        let mut roles = self.public_target_roles(Some(ability.id), &ability.targets);
        roles.extend(paid_roles(self, &ability.paid, &board));
        self.public_facts
            .as_mut()
            .unwrap()
            .commit(ability.controller, kind, board, roles);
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
                let spell = self
                    .spell_on_stack(*object_id)
                    .expect("cast spell on stack");
                let kind = PublicFactKind::Stack {
                    mana: u32::from(spell.spent.total()),
                    x: i32::from(spell.x),
                };
                let board = PublicBoard::capture(self);
                let mut roles = self.public_target_roles(Some(spell.id), &spell.targets);
                roles.extend(paid_roles(self, &spell.spent, &board));
                self.public_facts
                    .as_mut()
                    .unwrap()
                    .commit(*caster, kind, board, roles);
            }
            GameEvent::AbilityTriggered {
                controller,
                ability,
                ..
            } => {
                let targets = self
                    .state
                    .stack_objects
                    .iter()
                    .find(|object| object.id() == *ability)
                    .expect("trigger just placed")
                    .targets();
                let roles = self.public_target_roles(Some(*ability), targets);
                self.record_public_commit(
                    *controller,
                    PublicFactKind::Stack { mana: 0, x: 0 },
                    roles,
                );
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
