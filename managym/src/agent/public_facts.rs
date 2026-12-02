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
        event::{EventKind, GameEvent, ObjectEventRef},
        game::Game,
        turn::StepKind,
    },
    state::{
        card::CardDefId,
        game_object::{ObjectId, PermanentId, PlayerId, PublicId, Target},
        payment::{How, PaymentReceipt},
        zone::ZoneType,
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
pub struct PublicBoard {
    pub(crate) observation: Observation,
    pub(crate) lands_played: u32,
}

impl PublicBoard {
    pub(crate) fn capture(game: &Game) -> Self {
        Self {
            observation: Observation::public(game),
            lands_played: game.state.turn.lands_played,
        }
    }

    /// An anonymous public object has a row but no definition.
    fn definition(&self, id: PublicId) -> Option<Option<CardDefId>> {
        let id = id.0 as i32;
        let obs = &self.observation;
        obs.agent_permanents
            .iter()
            .chain(&obs.opponent_permanents)
            .find(|row| row.id == id || row.object_id == Some(id))
            .map(|row| row.registry_key)
            .or_else(|| {
                obs.agent_cards
                    .iter()
                    .chain(&obs.opponent_cards)
                    .find(|row| row.id == id)
                    .map(|row| row.registry_key)
            })
            .map(|key| u32::try_from(key).ok().map(CardDefId))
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PublicPass {
    pub(crate) actor: PlayerId,
    pub(crate) step: StepKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[repr(i32)]
pub(crate) enum PublicRole {
    Subject = 1,
    Target,
    Paid,
    Attacker,
    Blocker,
    Blocked,
    CostRemoved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct RoleBinding {
    pub(crate) object: PublicId,
    pub(crate) role: PublicRole,
    pub(crate) ordinal: u32,
    /// Public definition for a payment object that left the board.
    pub(crate) definition: Option<CardDefId>,
}

impl RoleBinding {
    fn new(object: PublicId, role: PublicRole, ordinal: usize) -> Self {
        Self {
            object,
            role,
            ordinal: ordinal.try_into().expect("public role ordinal"),
            definition: None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[repr(u32)]
pub(crate) enum PublicChoice {
    Searched = 1,
    Scried,
    Surveilled,
    Kept,
    Mulliganed,
    Foretold,
    TurnedFaceUp,
    ManaProduced,
    CostPaid,
    TargetsChosen,
    ModeChosen,
    CardNamed,
    Revealed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) enum PublicFactKind {
    Passed(PublicPass),
    LandPlayed {
        actor: PlayerId,
    },
    SpellCast {
        actor: PlayerId,
        spell: PublicId,
        x: i32,
        mana: u32,
    },
    Activated {
        actor: PlayerId,
        ability: PublicId,
        x: i32,
        mana: u32,
    },
    TriggerPlaced {
        actor: PlayerId,
        ability: PublicId,
    },
    AttackersDeclared {
        actor: PlayerId,
    },
    BlockersDeclared {
        actor: PlayerId,
    },
    Choice {
        actor: PlayerId,
        choice: PublicChoice,
        amount: u32,
        amount2: u32,
    },
    Revealed {
        actor: PlayerId,
        definition: CardDefId,
    },
    /// A committed rules consequence. Sensitive event fields never enter the journal.
    Changed {
        event: EventKind,
        actor: Option<PlayerId>,
        amount: i32,
        definition: Option<CardDefId>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PublicFactBoards {
    pub(crate) before: u32,
    pub(crate) after: u32,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub(crate) struct PublicFact {
    pub(crate) id: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) boards: Option<PublicFactBoards>,
    pub(crate) step: StepKind,
    pub(crate) kind: PublicFactKind,
    pub(crate) roles: Vec<RoleBinding>,
    /// Attribution includes mana floated before the operation. Only a tap
    /// that actually occurred during payment has a Paid binding.
    pub(crate) mana_sources: Vec<PublicId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PublicPayment {
    journal: Arc<()>,
    before: Arc<PublicBoard>,
    first_tap: u32,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct PublicFactLog {
    identity: Arc<()>,
    facts: Journal<PublicFact>,
    boards: Journal<Arc<PublicBoard>>,
    pub(crate) last_decision_cursor: [u32; 2],
    payment: Option<PublicPayment>,
    priority_mana: Option<(ObjectId, PublicPayment)>,
    taps: Journal<ObjectId>,
    land_play: Option<(PlayerId, ObjectId, Arc<PublicBoard>)>,
    declaration_before: Option<Arc<PublicBoard>>,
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
        kind: PublicFactKind,
        board: PublicBoard,
        before: Option<Arc<PublicBoard>>,
        roles: Vec<RoleBinding>,
        mana_sources: Vec<PublicId>,
    ) {
        let step = board.observation.turn.step;
        let before = before.map(|board| self.cut_board(board));
        let after = self.cut_board(Arc::new(board));
        self.facts.push(PublicFact {
            id: self.cursor(),
            boards: Some(PublicFactBoards {
                before: before.unwrap_or(after),
                after,
            }),
            step,
            kind,
            roles,
            mana_sources,
        });
    }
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

    pub(crate) fn public_board(&self) -> Option<Arc<PublicBoard>> {
        self.public_facts.as_ref()?;
        Some(Arc::new(PublicBoard::capture(self)))
    }

    fn record_public_commit(
        &mut self,
        kind: PublicFactKind,
        before: Option<Arc<PublicBoard>>,
        roles: Vec<RoleBinding>,
    ) {
        let board = PublicBoard::capture(self);
        self.public_facts.as_mut().expect("capture enabled").commit(
            kind,
            board,
            before,
            roles,
            Vec::new(),
        );
    }

    pub(crate) fn record_public_pass(&mut self, actor: PlayerId) {
        if self.public_facts.is_some() {
            let step = Observation::step(self);
            self.record_public_commit(
                PublicFactKind::Passed(PublicPass { actor, step }),
                None,
                Vec::new(),
            );
        }
    }

    pub(crate) fn start_public_land_play(&mut self, actor: PlayerId, object: ObjectId) {
        if let Some(before) = self.public_board() {
            self.public_facts.as_mut().unwrap().land_play = Some((actor, object, before));
        }
    }

    pub(crate) fn start_public_declaration(&mut self) {
        if let Some(before) = self.public_board() {
            self.public_facts.as_mut().unwrap().declaration_before = Some(before);
        }
    }

    pub(crate) fn start_public_payment(&mut self) {
        if let Some(payment) = self.public_payment() {
            self.public_facts.as_mut().unwrap().payment = Some(payment);
        }
    }

    pub(crate) fn public_payment(&self) -> Option<PublicPayment> {
        let log = self.public_facts.as_ref()?;
        Some(PublicPayment {
            journal: Arc::clone(&log.identity),
            before: Arc::new(PublicBoard::capture(self)),
            first_tap: log.taps.len,
        })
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
                PublicFactKind::Choice {
                    actor,
                    choice,
                    amount,
                    amount2,
                },
                None,
                Vec::new(),
            );
        }
    }

    pub(crate) fn stage_public_surveil(&mut self, actor: PlayerId, looked: u32, milled: u32) {
        if let Some(log) = &mut self.public_facts {
            log.surveil[actor.0].push((looked, milled));
        }
    }

    pub(crate) fn start_public_priority_mana(&mut self, permanent: PermanentId) {
        if self.public_facts.is_none()
            || self.pending_choice.is_some()
            || self.state.suspended_decision.is_some()
        {
            return;
        }
        if let (Some(source), Some(payment)) =
            (self.permanent_object(permanent), self.public_payment())
        {
            self.public_facts.as_mut().unwrap().priority_mana = Some((source, payment));
        }
    }

    pub(crate) fn record_public_mana_production(&mut self, actor: PlayerId) {
        let Some((source, payment)) = self
            .public_facts
            .as_mut()
            .and_then(|log| log.priority_mana.take())
        else {
            return;
        };
        self.record_public_payment(
            PublicFactKind::Choice {
                actor,
                choice: PublicChoice::ManaProduced,
                amount: 0,
                amount2: 0,
            },
            Vec::new(),
            &PaymentReceipt::default(),
            Some(payment),
            Some(source),
        );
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

    pub(crate) fn record_public_retarget(
        &mut self,
        actor: PlayerId,
        object: Target,
        targets: &[Target],
        before: Option<Arc<PublicBoard>>,
    ) {
        if self.public_facts.is_some() {
            let roles = self.public_target_roles(self.public_target_id(object), targets);
            self.record_public_commit(
                PublicFactKind::Choice {
                    actor,
                    choice: PublicChoice::TargetsChosen,
                    amount: 0,
                    amount2: 0,
                },
                before,
                roles,
            );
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
        let before = self
            .public_facts
            .as_mut()
            .unwrap()
            .declaration_before
            .take();
        self.record_public_commit(PublicFactKind::AttackersDeclared { actor }, before, roles);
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
        let before = self
            .public_facts
            .as_mut()
            .unwrap()
            .declaration_before
            .take();
        self.record_public_commit(PublicFactKind::BlockersDeclared { actor }, before, roles);
    }

    pub(crate) fn record_public_activation(&mut self) {
        if self.public_facts.is_none() {
            return;
        }
        let Some(crate::state::stack_object::StackObject::ActivatedAbility(ability)) =
            self.state.stack_objects.last()
        else {
            unreachable!("just activated")
        };
        let kind = PublicFactKind::Activated {
            actor: ability.controller,
            ability: ability.id,
            x: ability.x,
            mana: u32::from(ability.paid.total()),
        };
        let roles = self.public_target_roles(Some(ability.id), &ability.targets);
        let receipt = ability.paid.clone();
        self.record_public_announced_payment(kind, roles, &receipt);
    }

    fn record_public_announced_payment(
        &mut self,
        kind: PublicFactKind,
        roles: Vec<RoleBinding>,
        receipt: &PaymentReceipt,
    ) {
        if let Some(log) = &mut self.public_facts {
            let payment = log.payment.take();
            self.record_public_payment(kind, roles, receipt, payment, None);
        }
    }

    pub(crate) fn record_public_foretell(&mut self, actor: PlayerId, receipt: &PaymentReceipt) {
        self.record_public_announced_payment(
            PublicFactKind::Choice {
                actor,
                choice: PublicChoice::Foretold,
                amount: u32::from(receipt.total()),
                amount2: 0,
            },
            Vec::new(),
            receipt,
        );
    }

    pub(crate) fn record_public_resolution_payment(
        &mut self,
        actor: PlayerId,
        receipt: &PaymentReceipt,
        payment: Option<PublicPayment>,
    ) {
        if self.public_facts.is_none() {
            return;
        }
        self.record_public_payment(
            PublicFactKind::Choice {
                actor,
                choice: PublicChoice::CostPaid,
                amount: u32::from(receipt.total()),
                amount2: 0,
            },
            Vec::new(),
            receipt,
            payment,
            None,
        );
    }

    pub(crate) fn record_public_face_up(
        &mut self,
        actor: PlayerId,
        turned_up: Option<ObjectId>,
        receipt: &PaymentReceipt,
    ) {
        if self.public_facts.is_some() {
            let subject = turned_up.map(|object| self.observed_object_id(object));
            let roles = self.public_target_roles(subject, &[]);
            self.record_public_announced_payment(
                PublicFactKind::Choice {
                    actor,
                    choice: if subject.is_some() {
                        PublicChoice::TurnedFaceUp
                    } else {
                        PublicChoice::CostPaid
                    },
                    amount: u32::from(receipt.total()),
                    amount2: 0,
                },
                roles,
                receipt,
            );
        }
    }

    fn record_public_payment(
        &mut self,
        kind: PublicFactKind,
        mut roles: Vec<RoleBinding>,
        receipt: &PaymentReceipt,
        payment: Option<PublicPayment>,
        production_source: Option<ObjectId>,
    ) {
        let board = PublicBoard::capture(self);
        let log = self.public_facts.as_ref().expect("capture enabled");
        // An ordinary search clone can enable a new log mid-payment.
        let payment = payment.filter(|payment| Arc::ptr_eq(&payment.journal, &log.identity));
        let prior = payment.as_ref().map(|payment| payment.before.as_ref());
        let visible = |object| {
            self.object_event_ref(object)
                .map(|reference| reference.entity)
                .filter(|id| {
                    board.definition(*id).is_some()
                        || prior.is_some_and(|prior| prior.definition(*id).is_some())
                })
        };
        let source = production_source.and_then(visible);
        let mana_sources: BTreeSet<_> = receipt
            .mana_sources()
            .into_iter()
            .filter_map(|origin| visible(origin.object))
            .chain(source)
            .collect();
        let taps: BTreeSet<_> = payment
            .iter()
            .flat_map(|payment| log.taps.since(payment.first_tap))
            .filter_map(|&object| visible(object))
            .collect();
        // A source can appear in both the receipt and the actual taps. If
        // it left the board, bind it once against the pre-payment position.
        let removed: BTreeSet<_> = receipt
            .contributions()
            .iter()
            .filter(|paid| paid.how != How::Tapped)
            .filter_map(|paid| visible(paid.object))
            .chain(taps.iter().copied())
            .chain(mana_sources.iter().copied())
            .filter(|id| board.definition(*id).is_none())
            .collect();

        if let Some(id) = source.filter(|id| !removed.contains(id)) {
            roles.push(RoleBinding::new(id, PublicRole::Subject, 0));
        }
        roles.extend(
            taps.difference(&removed)
                .enumerate()
                .map(|(ordinal, &id)| RoleBinding::new(id, PublicRole::Paid, ordinal)),
        );
        roles.extend(
            removed
                .into_iter()
                .enumerate()
                .map(|(ordinal, id)| RoleBinding {
                    definition: prior.and_then(|prior| prior.definition(id)).flatten(),
                    ..RoleBinding::new(id, PublicRole::CostRemoved, ordinal)
                }),
        );
        self.public_facts.as_mut().expect("capture enabled").commit(
            kind,
            board,
            payment.map(|payment| payment.before),
            roles,
            mana_sources.into_iter().collect(),
        );
    }

    /// Exhaustive projection of the rules ledger. Presentation and trigger-only
    /// events have their own consumers. Hidden-zone moves expose no identity.
    pub(crate) fn record_public_event(
        &mut self,
        event: &GameEvent,
        before: Option<Arc<PublicBoard>>,
    ) {
        let mut roles = Vec::new();
        let (actor, amount, definition) = match event {
            GameEvent::SpellCast {
                caster,
                object_id,
                spend_before,
                spend_after,
                ..
            } => {
                let spell = self
                    .spell_on_stack(*object_id)
                    .expect("cast spell on stack");
                let roles = self.public_target_roles(Some(spell.id), &spell.targets);
                let receipt = spell.spent.clone();
                self.record_public_announced_payment(
                    PublicFactKind::SpellCast {
                        actor: *caster,
                        spell: spell.id,
                        x: i32::from(spell.x),
                        mana: spend_after - spend_before,
                    },
                    roles,
                    &receipt,
                );
                return;
            }
            GameEvent::LibrarySearched { player } | GameEvent::Surveilled { player } => {
                let (choice, amount, amount2) = if matches!(event, GameEvent::Surveilled { .. }) {
                    let (looked, milled) = self.public_facts.as_mut().unwrap().surveil[player.0]
                        .pop()
                        .unwrap_or_default();
                    (PublicChoice::Surveilled, looked, milled)
                } else {
                    (PublicChoice::Searched, 0, 0)
                };
                self.record_public_commit(
                    PublicFactKind::Choice {
                        actor: *player,
                        choice,
                        amount,
                        amount2,
                    },
                    before,
                    Vec::new(),
                );
                return;
            }
            GameEvent::CardMoved {
                object_id,
                departed,
                from,
                to,
                controller,
                face_down,
                ..
            } => {
                let log = self.public_facts.as_mut().expect("capture enabled");
                if log
                    .land_play
                    .as_ref()
                    .is_some_and(|(_, card, _)| Some(*card) == *departed)
                {
                    let (actor, _, before) = log.land_play.take().unwrap();
                    if !*face_down && Observation::public_card_zone(self, *object_id).is_some() {
                        roles.push(RoleBinding::new(
                            self.observed_object_id(*object_id),
                            PublicRole::Subject,
                            0,
                        ));
                    }
                    self.record_public_commit(
                        PublicFactKind::LandPlayed { actor },
                        Some(before),
                        roles,
                    );
                    return;
                }
                if log.payment.is_some()
                    || *to == ZoneType::Stack
                    || (matches!(from, None | Some(ZoneType::Hand | ZoneType::Library))
                        && matches!(to, ZoneType::Hand | ZoneType::Library))
                {
                    return;
                }
                let definition =
                    if *face_down || Observation::public_card_zone(self, *object_id).is_none() {
                        None
                    } else {
                        roles.push(RoleBinding::new(
                            self.observed_object_id(*object_id),
                            PublicRole::Subject,
                            0,
                        ));
                        self.observed_source_definition(*object_id)
                    };
                (Some(*controller), 0, definition)
            }
            GameEvent::PermanentTapped {
                permanent,
                for_mana,
            } => {
                let Some(object) = self.permanent_object(*permanent) else {
                    return;
                };
                let log = self.public_facts.as_mut().expect("capture enabled");
                // Attack taps are part of the complete declaration.
                if !for_mana
                    && self.state.permanents[*permanent]
                        .as_ref()
                        .is_some_and(|p| p.attacking)
                    && self
                        .state
                        .combat
                        .as_ref()
                        .is_some_and(|combat| !combat.attacker_to_blockers.contains_key(permanent))
                {
                    return;
                }
                log.taps.push(object);
                if log.payment.is_some() {
                    return;
                }
                if let Some(subject) = self.permanent_event_ref(*permanent) {
                    roles.push(RoleBinding::new(subject.entity, PublicRole::Subject, 0));
                }
                (None, 0, None)
            }
            GameEvent::CardRevealed { owner, definition } => {
                self.record_public_commit(
                    PublicFactKind::Revealed {
                        actor: *owner,
                        definition: *definition,
                    },
                    before,
                    Vec::new(),
                );
                return;
            }
            GameEvent::CardDrawn {
                player,
                nth_this_turn,
            } => (Some(*player), *nth_this_turn as i32, None),
            GameEvent::DamageDealt { target, amount, .. } => {
                let target = match *target {
                    crate::flow::event::DamageTarget::Permanent(id) => Target::Permanent(id),
                    crate::flow::event::DamageTarget::Player(id) => Target::Player(id),
                };
                if let Some(id) = self.public_target_id(target) {
                    roles.push(RoleBinding::new(id, PublicRole::Target, 0));
                }
                (None, *amount as i32, None)
            }
            GameEvent::LifeChanged {
                player, old, new, ..
            } => (Some(*player), new.saturating_sub(*old), None),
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
                    PublicFactKind::TriggerPlaced {
                        actor: *controller,
                        ability: *ability,
                    },
                    before,
                    roles,
                );
                return;
            }
            GameEvent::AbilityCountered {
                controller,
                ability,
                ..
            } => {
                roles.push(RoleBinding::new(*ability, PublicRole::Subject, 0));
                (Some(*controller), 0, None)
            }
            GameEvent::CountersPut {
                permanent,
                count,
                by,
                ..
            } => {
                if let Some(subject) = self.permanent_event_ref(*permanent) {
                    roles.push(RoleBinding::new(subject.entity, PublicRole::Subject, 0));
                }
                (Some(*by), *count, None)
            }
            GameEvent::PermanentUntapped { permanent } => {
                if let Some(subject) = self.permanent_event_ref(*permanent) {
                    roles.push(RoleBinding::new(subject.entity, PublicRole::Subject, 0));
                }
                (None, 0, None)
            }
            GameEvent::Bent { player, .. } | GameEvent::TurnStarted { player, .. } => {
                (Some(*player), 0, None)
            }
            GameEvent::PermanentsDied { objects } => {
                roles.extend(
                    objects
                        .iter()
                        .enumerate()
                        .map(|(i, object)| RoleBinding::new(object.entity, PublicRole::Subject, i)),
                );
                (None, 0, None)
            }
            GameEvent::SpellResolved { .. } | GameEvent::SpellCountered { .. } => (None, 0, None),
            // Duplicate views of another fact, or scheduling markers without a board change.
            GameEvent::AttackersDeclared { .. }
            | GameEvent::CombatAttackersDeclared { .. }
            | GameEvent::BlocksAssigned { .. }
            | GameEvent::BlockersDeclared { .. }
            | GameEvent::CombatDamageDealt { .. }
            | GameEvent::CombatDamageToPlayers { .. }
            | GameEvent::CombatDamageTotals { .. }
            | GameEvent::LoyaltyAbilityActivated { .. }
            | GameEvent::PermanentSacrificed { .. }
            | GameEvent::PermanentTargeted { .. }
            | GameEvent::Scried { .. }
            | GameEvent::CardsLeftGraveyard { .. }
            | GameEvent::CardCycled { .. }
            | GameEvent::SourceDealtDamage { .. }
            | GameEvent::StepStarted { .. } => return,
        };
        let step = Observation::step(self);
        let log = self.public_facts.as_mut().expect("capture enabled");
        log.facts.push(PublicFact {
            id: log.cursor(),
            boards: None,
            step,
            kind: PublicFactKind::Changed {
                event: event.kind(),
                actor,
                amount,
                definition,
            },
            roles,
            mana_sources: Vec::new(),
        });
    }
}
