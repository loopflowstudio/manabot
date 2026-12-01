//! Opt-in common-knowledge history. Rules commit facts in native seat order.
//! Boards are cut at commitments and passes. Groups are derived from a slice,
//! so appending a pass never alters a fact or its cursor.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{
    observation::Observation,
    observation_encoder::{object_coordinates, ObservationEncodeError},
    observation_limits::ObservationLimits,
};
use crate::{
    flow::{
        event::{EventKind, GameEvent},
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub(crate) enum PublicGroupKind {
    PlayLand = 1,
    Stack,
    DeclareAttackers,
    DeclareBlockers,
    Choice,
    PassRun,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct PublicGroup<'a> {
    pub(crate) kind: PublicGroupKind,
    pub(crate) fact: &'a PublicFact,
    pub(crate) last_fact: u32,
    pub(crate) passes: Vec<PublicPass>,
    pub(crate) passers: u8,
    pub(crate) closed: bool,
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

    pub(crate) fn groups_since(&self, since: u32) -> Vec<PublicGroup<'_>> {
        let mut groups: Vec<PublicGroup<'_>> = Vec::new();
        for fact in self.facts_since(since) {
            let mut passes = Vec::new();
            let mut passers = 0;
            let kind = match fact.kind {
                PublicFactKind::Passed(pass) => {
                    passers = 1 << pass.actor.0;
                    if let Some(prior) = groups.last_mut().filter(|prior| {
                        !prior.closed
                            && prior.fact.boards.unwrap().after == fact.boards.unwrap().after
                    }) {
                        prior.passers |= passers;
                        prior.passes.push(pass);
                        prior.last_fact = fact.id;
                        continue;
                    }
                    passes.push(pass);
                    PublicGroupKind::PassRun
                }
                PublicFactKind::LandPlayed { .. } => PublicGroupKind::PlayLand,
                PublicFactKind::SpellCast { .. }
                | PublicFactKind::Activated { .. }
                | PublicFactKind::TriggerPlaced { .. } => PublicGroupKind::Stack,
                PublicFactKind::AttackersDeclared { .. } => PublicGroupKind::DeclareAttackers,
                PublicFactKind::BlockersDeclared { .. } => PublicGroupKind::DeclareBlockers,
                PublicFactKind::Choice { .. } | PublicFactKind::Revealed { .. } => {
                    PublicGroupKind::Choice
                }
                PublicFactKind::Changed {
                    event: EventKind::TurnStarted,
                    ..
                } => {
                    if let Some(prior) = groups.last_mut() {
                        prior.closed = true;
                    }
                    continue;
                }
                PublicFactKind::Changed { .. } => continue,
            };
            if let Some(prior) = groups.last_mut() {
                prior.closed = true;
            }
            groups.push(PublicGroup {
                kind,
                fact,
                last_fact: fact.id,
                passes,
                passers,
                closed: false,
            });
        }
        groups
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
        let board = PublicBoard::capture(self);
        let step = board.observation.turn.step;
        self.public_facts.as_mut().expect("capture enabled").commit(
            PublicFactKind::Passed(PublicPass { actor, step }),
            board,
            None,
            Vec::new(),
            Vec::new(),
        );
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

    pub(crate) fn public_payment(&mut self) -> Option<PublicPayment> {
        let before = self.public_board()?;
        let log = self.public_facts.as_ref().unwrap();
        Some(PublicPayment {
            journal: Arc::clone(&log.identity),
            before,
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
        assignments: &[(
            crate::flow::event::ObjectEventRef,
            Vec<crate::flow::event::ObjectEventRef>,
        )],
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
        let mut taps = Vec::new();
        let mut removed = Vec::new();
        let source = production_source.and_then(visible);
        if let Some(id) = source {
            if board.definition(id).is_some() {
                roles.push(RoleBinding::new(id, PublicRole::Subject, 0));
            } else {
                removed.push(id);
            }
        }
        for object in payment
            .iter()
            .flat_map(|payment| log.taps.since(payment.first_tap).copied())
        {
            if let Some(id) = visible(object) {
                if board.definition(id).is_some() {
                    taps.push(id);
                } else {
                    removed.push(id);
                }
            }
        }
        for object in receipt
            .contributions()
            .iter()
            .filter_map(|paid| (paid.how != How::Tapped).then_some(paid.object))
            .chain(receipt.mana_sources().iter().map(|origin| origin.object))
        {
            if let Some(id) = visible(object) {
                if board.definition(id).is_none() {
                    removed.push(id);
                }
            }
        }
        taps.sort_unstable();
        taps.dedup();
        removed.sort_unstable();
        removed.dedup();
        roles.extend(
            taps.into_iter()
                .enumerate()
                .map(|(ordinal, id)| RoleBinding::new(id, PublicRole::Paid, ordinal)),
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

        let mut mana_sources: Vec<_> = receipt
            .mana_sources()
            .iter()
            .filter_map(|origin| visible(origin.object))
            .chain(source)
            .collect();
        mana_sources.sort_unstable();
        mana_sources.dedup();
        self.public_facts.as_mut().expect("capture enabled").commit(
            kind,
            board,
            payment.map(|payment| payment.before),
            roles,
            mana_sources,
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
            | GameEvent::BlockersDeclared { .. }
            | GameEvent::CombatDamageDealt { .. }
            | GameEvent::CombatDamageToPlayers { .. }
            | GameEvent::CombatDamageTotals { .. }
            | GameEvent::LoyaltyAbilityActivated { .. }
            | GameEvent::PermanentSacrificed { .. }
            | GameEvent::PermanentTargeted { .. }
            | GameEvent::Scried { .. }
            | GameEvent::CardsLeftGraveyard { .. }
            | GameEvent::SourceDealtDamage { .. }
            | GameEvent::StepStarted { .. } => return,
        };
        let step = Observation::turn_data(self, PlayerId(0)).step;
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

/// Ephemeral projection, indexed by slice-local board and group rows. Its
/// object references use the same one-based coordinates as observation joins.
/// Header columns: kind, actor, passers, first step, last step, turn, choice,
/// amount, second amount, one-based revealed definition, closed.
type PublicGroupHeader = (i32, usize, u8, i32, i32, u32, u32, i64, u32, u32, bool);

#[derive(Debug)]
pub(crate) struct PublicGroupSlice<'a> {
    pub(crate) since: u32,
    pub(crate) cursor: u32,
    /// Raw facts retain absolute seats.
    pub(crate) facts: Vec<&'a PublicFact>,
    /// IDs for journaled rows. A current row appended at read time has no ID.
    pub(crate) board_ids: Vec<u32>,
    /// The last row is the current public board, even for an empty suffix.
    pub(crate) boards: Vec<Observation>,
    pub(crate) lands_played: Vec<u32>,
    /// Outcome of the current position from the requested viewer's seat.
    pub(crate) game_over: bool,
    pub(crate) won: bool,
    pub(crate) group_header: Vec<PublicGroupHeader>,
    /// First fact, last fact (inclusive), before board, commit board.
    pub(crate) group_positions: Vec<(u32, u32, usize, usize)>,
    pub(crate) role_offsets: Vec<usize>,
    /// Object coordinate, role, ordinal. CostRemoved joins the before board.
    pub(crate) group_roles: Vec<(i32, i32, u32)>,
    /// One-based catalog key for CostRemoved, zero where no definition is known.
    pub(crate) role_definitions: Vec<u32>,
    pub(crate) pass_offsets: Vec<usize>,
    pub(crate) passes: Vec<(i32, usize)>,
}

#[derive(Debug)]
pub(crate) enum PublicGroupError {
    CaptureDisabled,
    InvalidViewer,
    CursorPastEnd,
    Encode(ObservationEncodeError),
}

impl Game {
    /// Read a public fact suffix and the current board without recording a cut.
    /// By default, start at the viewer's last decision. Re-read from the first
    /// fact of an open group to include its earlier passes.
    pub(crate) fn public_groups(
        &self,
        since: Option<u32>,
        viewer: PlayerId,
        limits: ObservationLimits,
    ) -> Result<PublicGroupSlice<'_>, PublicGroupError> {
        if viewer.0 > 1 {
            return Err(PublicGroupError::InvalidViewer);
        }
        let log = self
            .public_facts
            .as_deref()
            .ok_or(PublicGroupError::CaptureDisabled)?;
        let since = since.unwrap_or(log.last_decision_cursor[viewer.0]);
        let cursor = log.cursor();
        if since > cursor {
            return Err(PublicGroupError::CursorPastEnd);
        }
        let current = PublicBoard::capture(self);
        // Pass grouping ignores step changes, but the current row preserves them.
        let current_checkpoint = log
            .boards
            .last()
            .filter(|board| board.as_ref() == &current)
            .map(|_| log.boards.len - 1);
        let groups = log.groups_since(since);
        let mut needed: BTreeSet<_> = groups
            .iter()
            .flat_map(|group| {
                let boards = group.fact.boards.expect("group has a checkpoint");
                [boards.before, boards.after]
            })
            .collect();
        needed.extend(current_checkpoint);
        let mut indices = BTreeMap::new();
        let mut slice = PublicGroupSlice {
            since,
            cursor,
            facts: log.facts_since(since).collect(),
            board_ids: Vec::new(),
            boards: Vec::new(),
            lands_played: Vec::new(),
            game_over: self.is_game_over(),
            won: self.winner_index() == Some(viewer.0),
            group_header: Vec::new(),
            group_positions: Vec::new(),
            role_offsets: vec![0],
            group_roles: Vec::new(),
            role_definitions: Vec::new(),
            pass_offsets: vec![0],
            passes: Vec::new(),
        };
        if let Some(&first) = needed.first() {
            for (id, board) in (first..).zip(log.boards_since(first)) {
                if needed.contains(&id) {
                    indices.insert(id, slice.boards.len());
                    slice.board_ids.push(id);
                    slice
                        .boards
                        .push(board.observation.clone().public_for_viewer(viewer));
                    slice.lands_played.push(board.lands_played);
                }
            }
        }

        let relative = |actor: PlayerId| actor.0 ^ viewer.0;
        let mut joins = BTreeMap::new();
        for group in groups {
            let fact = group.fact;
            let position = fact.boards.expect("group has a checkpoint");
            let before = indices[&position.before];
            let after = indices[&position.after];
            let board = &slice.boards[after];
            let (actor, choice, amount, amount2, definition) = match fact.kind {
                PublicFactKind::Passed(pass) => (pass.actor, 0, 0, 0, 0),
                PublicFactKind::LandPlayed { actor }
                | PublicFactKind::TriggerPlaced { actor, .. }
                | PublicFactKind::AttackersDeclared { actor }
                | PublicFactKind::BlockersDeclared { actor } => (actor, 0, 0, 0, 0),
                PublicFactKind::SpellCast { actor, x, mana, .. }
                | PublicFactKind::Activated { actor, x, mana, .. } => {
                    (actor, 0, i64::from(x), mana, 0)
                }
                PublicFactKind::Choice {
                    actor,
                    choice,
                    amount,
                    amount2,
                } => (actor, choice as u32, i64::from(amount), amount2, 0),
                PublicFactKind::Revealed { actor, definition } => (
                    actor,
                    PublicChoice::Revealed as u32,
                    0,
                    0,
                    definition.catalog_id().map_or(0, |id| id.0 + 1),
                ),
                PublicFactKind::Changed { .. } => unreachable!("consequence has no group"),
            };
            let passers = if viewer == PlayerId(0) {
                group.passers
            } else {
                (group.passers & 1) << 1 | (group.passers & 2) >> 1
            };
            let last_step = group.passes.last().map_or(fact.step, |pass| pass.step);
            slice.group_header.push((
                group.kind as i32,
                relative(actor),
                passers,
                fact.step as i32,
                last_step as i32,
                board.turn.turn_number,
                choice,
                amount,
                amount2,
                definition,
                group.closed,
            ));
            slice
                .group_positions
                .push((fact.id, group.last_fact, before, after));
            if fact.roles.len() > 32 {
                return Err(PublicGroupError::Encode(ObservationEncodeError::Capacity {
                    field: "group_roles",
                    capacity: 32,
                    actual: fact.roles.len(),
                }));
            }
            for role in &fact.roles {
                let row = if role.role == PublicRole::CostRemoved {
                    before
                } else {
                    after
                };
                let coordinates = match joins.entry(row) {
                    std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                    std::collections::btree_map::Entry::Vacant(entry) => entry.insert(
                        object_coordinates(&slice.boards[row], limits)
                            .map_err(PublicGroupError::Encode)?,
                    ),
                };
                let object = coordinates
                    .get(&(role.object.0 as i32))
                    .map_or(0, |index| index + 1);
                slice
                    .group_roles
                    .push((object, role.role as i32, role.ordinal));
                slice
                    .role_definitions
                    .push(role.definition.map_or(0, |definition| definition.0 + 1));
            }
            slice.role_offsets.push(slice.group_roles.len());
            slice.passes.extend(
                group
                    .passes
                    .into_iter()
                    .map(|pass| (pass.step as i32, relative(pass.actor))),
            );
            slice.pass_offsets.push(slice.passes.len());
        }
        if let Some(tail) = slice.group_header.last_mut() {
            tail.10 |= slice.game_over;
        }
        if current_checkpoint.is_none() {
            slice
                .boards
                .push(current.observation.public_for_viewer(viewer));
            slice.lands_played.push(current.lands_played);
        }
        Ok(slice)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        agent::action::{Action, ActionSpaceKind},
        state::{
            game_object::Target,
            player::{DecklistMode, GameSetup, PlayerConfig},
            zone::ZoneType,
        },
    };

    fn ready_game(skip_trivial: bool, decklists: DecklistMode) -> Game {
        let deck: std::collections::BTreeMap<String, usize> = [
            ("Mountain".into(), 12),
            ("Island".into(), 4),
            ("Forest".into(), 4),
            ("Hill Giant".into(), 4),
            ("Lightning Bolt".into(), 4),
            ("Gray Ogre".into(), 4),
            ("Shared Roots".into(), 4),
            ("Giant Koi".into(), 1),
            ("Impact Tremors".into(), 2),
            ("Uncharted Haven".into(), 1),
        ]
        .into();
        let mut setup: GameSetup = vec![
            PlayerConfig::new("first", deck.clone()),
            PlayerConfig::new("second", deck),
        ]
        .into();
        setup.decklists = decklists;
        let mut game = Game::new(setup, 7, false);
        game.keep_opening_hands();
        for player in [PlayerId(0), PlayerId(1)] {
            game.scenario_clear_hand(player);
            game.scenario_force_battlefield(player, "Mountain", true)
                .unwrap();
        }
        game.state.turn.current_phase = 1;
        game.state.turn.current_step = 0;
        game.skip_trivial = skip_trivial;
        game.restart_priority_round();
        game.publish_action_space(game.priority_action_space(game.active_player()));
        game
    }

    fn choose(game: &mut Game, chooser: impl Fn(&Action) -> bool) {
        let action = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .position(chooser)
            .unwrap();
        game.step(action).unwrap();
    }

    fn pass(game: &mut Game) {
        choose(game, |action| matches!(action, Action::PassPriority { .. }));
    }

    fn stream(game: &Game) -> (&PublicFactLog, Vec<PublicGroup<'_>>) {
        let log = game.public_facts.as_deref().unwrap();
        (log, log.groups_since(0))
    }

    #[test]
    fn public_facts_trigger_groups_follow_committed_order() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        for _ in 0..2 {
            game.scenario_force_battlefield(player, "Impact Tremors", true)
                .unwrap();
        }
        game.enable_public_facts();
        game.create_token("token.goblin_1_1_r", player).unwrap();
        game.tick().unwrap();
        let [first, second] = game.action_space().unwrap().actions.as_slice() else {
            panic!("expected a trigger order choice");
        };
        let offered_sources = [first, second].map(|action| {
            let Action::ChooseTrigger { trigger_id, .. } = action else {
                panic!("expected a trigger offer");
            };
            game.state
                .trigger_placement
                .as_ref()
                .unwrap()
                .remaining
                .iter()
                .find(|trigger| trigger.id == *trigger_id)
                .unwrap()
                .source_lki
                .as_ref()
                .unwrap()
                .presentation_id
                .0 as i32
        });
        let reversed = second.clone();
        choose(&mut game, |action| *action == reversed);
        game.tick().unwrap();
        let (log, groups) = stream(&game);
        let ordered: Vec<_> = groups
            .iter()
            .filter_map(|group| {
                let fact = group.fact;
                let PublicFactKind::TriggerPlaced { actor, ability } = fact.kind else {
                    return None;
                };
                assert_eq!(group.kind, PublicGroupKind::Stack);
                assert_eq!(actor, player);
                let before = log
                    .boards_since(fact.boards.unwrap().before)
                    .next()
                    .unwrap();
                let stack = &log
                    .boards_since(fact.boards.unwrap().after)
                    .next()
                    .unwrap()
                    .observation
                    .stack_objects;
                assert_eq!(before.observation.stack_objects.len() + 1, stack.len());
                let subject = fact.roles[0].object.0 as i32;
                assert_eq!(ability.0 as i32, subject);
                assert_eq!(stack[0].stack_object_id, subject);
                stack[0].source_permanent_id
            })
            .collect();
        assert_eq!(ordered, [offered_sources[1], offered_sources[0]]);
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert_eq!(slice.group_header.len(), 2);
        assert!(slice
            .group_header
            .iter()
            .all(|header| { header.0 == PublicGroupKind::Stack as i32 && header.6 == 0 }));
    }

    #[test]
    fn public_facts_retarget_commits_only_the_final_target() {
        use crate::flow::decision::EffectFrame;
        use crate::state::stack_object::StackObject;

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let opponent = game.non_active_player();
        game.scenario_force_card_in_hand(player, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        announce_bolt(&mut game, opponent);
        let StackObject::Spell(spell) = game.state.stack_objects.last().unwrap() else {
            panic!("expected Bolt")
        };
        let object = Target::StackSpell(spell.object);
        let spell_id = spell.id;
        game.enable_public_facts();
        let decision = game
            .next_retarget(player, object, Vec::new(), false)
            .unwrap();
        game.continue_resolution(EffectFrame::new(player, Vec::new()), Some(decision));
        game.tick().unwrap();
        assert!(stream(&game).1.is_empty());
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseTarget { target: Target::Player(target), .. } if *target == player),
        );
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one target commit")
        };
        assert!(matches!(
            group.fact.kind,
            PublicFactKind::Choice {
                choice: PublicChoice::TargetsChosen,
                ..
            }
        ));
        let target_id = game.state.players[player.0].id;
        assert_eq!(
            group.fact.roles,
            [
                RoleBinding::new(spell_id, PublicRole::Subject, 0),
                RoleBinding::new(target_id, PublicRole::Target, 0),
            ]
        );
        let board = log
            .boards_since(group.fact.boards.unwrap().after)
            .next()
            .unwrap();
        assert_eq!(
            board.observation.stack_objects.last().unwrap().targets[0].player_id,
            Some(target_id.0 as i32)
        );
    }

    #[test]
    fn public_facts_off_board_activation_uses_only_a_visible_source() {
        let mut root = ready_game(false, DecklistMode::Closed);
        let player = root.active_player();
        root.scenario_force_card_in_hand(player, "Giant Koi")
            .unwrap();
        let object = root.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let printing = root.state[object].definition_id.0 as i32;
        root.state
            .mana_pool_mut(player)
            .add(&crate::state::mana::Mana::parse("2"), None);
        for discard_source in [false, true] {
            let mut game = root.clone();
            game.state[object].activated_abilities[0].discard_source = discard_source;
            game.scenario_refresh_priority().unwrap();
            game.enable_public_facts();
            choose(
                &mut game,
                |action| matches!(action, Action::ActivateCardAbility { object: chosen, .. } if *chosen == object),
            );
            let (log, groups) = stream(&game);
            let [group] = groups.as_slice() else {
                panic!("expected one activation")
            };
            assert_eq!(group.kind, PublicGroupKind::Stack);
            let stack = &log
                .boards_since(group.fact.boards.unwrap().after)
                .next()
                .unwrap()
                .observation
                .stack_objects[0];
            assert_eq!(
                stack.source_card_registry_key,
                if discard_source { printing } else { -1 }
            );
            assert_eq!(stack.source_permanent_id.is_some(), discard_source);
            assert_eq!(stack.ability_index, discard_source.then_some(0));
        }
    }

    #[test]
    fn public_facts_turn_face_up_binds_the_revealed_permanent() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        game.scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
        let card = game.state.zones.zone_objects(ZoneType::Hand, player)[0];
        let printing = game.state[card].definition_id;
        let manifest = game.manifest(card, player);
        game.state
            .mana_pool_mut(player)
            .add(&crate::state::mana::Mana::parse("2R"), None);
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        choose(
            &mut game,
            |action| matches!(action, Action::TurnFaceUp { object, .. } if *object == manifest),
        );
        if game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .any(|action| matches!(action, Action::PayCost { .. }))
        {
            choose(&mut game, |action| matches!(action, Action::PayCost { .. }));
        }
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one face-up commit")
        };
        assert!(matches!(
            group.fact.kind,
            PublicFactKind::Choice {
                choice: PublicChoice::TurnedFaceUp,
                amount: 3,
                ..
            }
        ));
        let role = group.fact.roles[0];
        assert_eq!(role.role, PublicRole::Subject);
        let before = log
            .boards_since(group.fact.boards.unwrap().before)
            .next()
            .unwrap();
        let after = log
            .boards_since(group.fact.boards.unwrap().after)
            .next()
            .unwrap();
        assert_eq!(before.definition(role.object), Some(None));
        assert_eq!(after.definition(role.object), Some(Some(printing)));
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert!(slice.group_roles[0].0 > 0);
    }

    #[test]
    fn public_facts_land_entry_choice_commits_on_the_final_board() {
        let mut root = ready_game(false, DecklistMode::Closed);
        let player = root.active_player();
        root.scenario_force_card_in_hand(player, "Uncharted Haven")
            .unwrap();
        root.scenario_refresh_priority().unwrap();
        root.enable_public_facts();
        choose(&mut root, |action| {
            matches!(action, Action::PlayLand { .. })
        });
        assert!(stream(&root).1.is_empty());
        let boards = [0, 1].map(|index| {
            let mut game = root.fork_with_public_facts();
            choose(
                &mut game,
                |action| matches!(action, Action::ChooseMode { mode, .. } if *mode == index),
            );
            let (log, groups) = stream(&game);
            let [group] = groups.as_slice() else {
                panic!("expected one land play")
            };
            assert_eq!(group.kind, PublicGroupKind::PlayLand);
            let before = log
                .boards_since(group.fact.boards.unwrap().before)
                .next()
                .unwrap();
            let board = log
                .boards_since(group.fact.boards.unwrap().after)
                .next()
                .unwrap();
            assert_eq!(before.lands_played, 0);
            assert_eq!(board.lands_played, 1);
            let subject = group.fact.roles[0].object.0 as i32;
            let row = board
                .observation
                .agent_permanents
                .iter()
                .chain(&board.observation.opponent_permanents)
                .find(|row| row.id == subject || row.object_id == Some(subject))
                .unwrap();
            assert!(row.tapped);
            assert!(
                game.public_groups(Some(0), player, Default::default())
                    .unwrap()
                    .group_roles[0]
                    .0
                    > 0
            );
            board.clone()
        });
        assert_ne!(boards[0], boards[1]);
    }

    #[test]
    fn public_facts_departure_expires_effects_before_the_board_cut() {
        use crate::state::effect::{Affected, EffectDuration, Modification};

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let source = game
            .permanent_object(game.battlefield_permanents(player)[0])
            .unwrap();
        let target = game
            .permanent_object(game.battlefield_permanents(game.non_active_player())[0])
            .unwrap();
        let modification = Modification::ModifyPt {
            power: 1,
            toughness: 1,
        };
        game.record_continuous(
            None,
            None,
            player,
            [Affected::Object(source)],
            modification.clone(),
            EffectDuration::EndOfTurn,
        );
        game.record_continuous(
            None,
            Some(source),
            player,
            [Affected::Object(target)],
            modification.clone(),
            EffectDuration::WhileYouControlSource,
        );
        game.record_continuous(
            None,
            None,
            player,
            [Affected::Object(target)],
            modification,
            EffectDuration::EndOfTurn,
        );
        game.enable_public_facts();
        game.move_object(source, ZoneType::Graveyard);

        let (log, groups) = stream(&game);
        assert!(groups.is_empty());
        assert_eq!(log.boards.len, 1);
        let departure = log
            .facts_since(0)
            .find(|fact| {
                matches!(
                    fact.kind,
                    PublicFactKind::Changed {
                        event: EventKind::CardMoved,
                        ..
                    }
                )
            })
            .unwrap();
        assert!(departure.boards.is_none());
        assert_eq!(
            log.boards_since(0)
                .next()
                .unwrap()
                .observation
                .shared_effects
                .as_ref()
                .unwrap()
                .len(),
            3
        );
        game.tick().unwrap();
        pass(&mut game);
        let (log, groups) = stream(&game);
        let next = groups.last().unwrap().fact.boards.unwrap().after;
        let after = log.boards_since(next).next().unwrap();
        let remaining = after.observation.shared_effects.as_ref().unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].members[0].order, 0);
        packed_groups(&game, player);
    }

    #[test]
    fn public_facts_reveals_export_only_the_printing() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let object = game.library_top_objects(player, 1)[0];
        let definition = game.state[object].definition_id;
        game.enable_public_facts();
        game.reveal_object_to_hand(object, player, Default::default());
        let (_, groups) = stream(&game);
        assert_eq!(groups[0].kind, PublicGroupKind::Choice);
        assert!(groups[0].fact.roles.is_empty());
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        let header = slice.group_header[0];
        assert_eq!(header.6, PublicChoice::Revealed as u32);
        assert_eq!(header.9, definition.0 + 1);
        assert!(slice
            .boards
            .iter()
            .all(|board| board.agent_cards.is_empty()));
    }

    #[test]
    fn public_facts_fixed_modes_commit_even_without_a_board_change() {
        use crate::{flow::decision::EffectFrame, state::ability::Effect};

        let mut root = ready_game(false, DecklistMode::Closed);
        let player = root.active_player();
        root.enable_public_facts();
        root.run_frame(EffectFrame::new(
            player,
            vec![Effect::Modal {
                modes: vec![vec![], vec![]],
            }],
        ));
        root.tick().unwrap();
        for mode in [0, 1] {
            let mut game = root.fork_with_public_facts();
            choose(
                &mut game,
                |action| matches!(action, Action::ChooseMode { mode: choice, .. } if *choice == mode),
            );
            let (_, groups) = stream(&game);
            let [group] = groups.as_slice() else {
                panic!("expected one mode commit")
            };
            assert!(matches!(group.fact.kind, PublicFactKind::Choice {
                choice: PublicChoice::ModeChosen, amount, ..
            } if amount == mode as u32));
            assert_eq!(
                group.fact.boards.unwrap().before,
                group.fact.boards.unwrap().after
            );
        }
    }

    #[test]
    fn public_facts_card_name_uses_the_public_row_and_ignores_navigation() {
        use crate::{
            flow::decision::{EffectFrame, ResolutionTarget},
            state::ability::Effect,
        };

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let target = game.non_active_player();
        game.enable_public_facts();
        let mut frame = EffectFrame::new(
            player,
            vec![Effect::NameAndExileFromTargetPlayer { count: 1 }],
        );
        frame.targets.push(ResolutionTarget {
            share: 0,
            target: Target::Player(target),
            requirement: 0,
            legal: true,
            division: 0,
        });
        game.run_frame(frame);
        game.tick().unwrap();
        choose(&mut game, |action| {
            matches!(action, Action::ChooseMode { mode: 1, .. })
        });
        assert!(stream(&game).1.is_empty());
        let row = match &game.state.suspended_decision.as_ref().unwrap().decision {
            crate::flow::decision::Decision::NameCard { scope, .. } => scope.start,
            _ => panic!("expected naming"),
        };
        choose(&mut game, |action| {
            matches!(action, Action::ChooseMode { mode: 0, .. })
        });
        let (_, groups) = stream(&game);
        assert!(matches!(groups[0].fact.kind, PublicFactKind::Choice {
            actor, choice: PublicChoice::CardNamed, amount, ..
        } if actor == player && amount as usize == row + 1));
    }

    #[test]
    fn public_facts_passes_ignore_hidden_legality_and_dispatch() {
        let mut samples = Vec::new();
        for skip_trivial in [false, true] {
            for hand in ["Gray Ogre", "Lightning Bolt"] {
                let mut game = ready_game(skip_trivial, DecklistMode::Closed);
                let opponent = game.non_active_player();
                let active = game.active_player();
                game.scenario_force_card_in_hand(opponent, hand).unwrap();
                assert_eq!(
                    game.priority_action_space(opponent)
                        .actions
                        .iter()
                        .any(|a| matches!(a, Action::CastSpell { .. })),
                    hand == "Lightning Bolt",
                );
                // Stop at both ends of the tested exchange, even in the
                // trivial-eliding games. Only the opponent's pass can elide.
                game.state.players[active.0].mana_pool =
                    crate::state::mana::Mana::parse("R").into();
                game.scenario_force_card_in_hand(active, "Lightning Bolt")
                    .unwrap();
                game.scenario_refresh_priority().unwrap();
                game.enable_public_facts();
                pass(&mut game);
                if game.action_space().unwrap().player == Some(opponent) {
                    pass(&mut game);
                }
                // The active player gets priority at beginning of combat and
                // R has emptied. Compare exactly the first exchange and its board.
                let log = game.public_facts.unwrap();
                let facts: Vec<_> = log.facts_since(0).take(2).cloned().collect();
                assert_eq!(
                    facts.iter().map(|fact| fact.kind).collect::<Vec<_>>(),
                    [active, opponent].map(|actor| PublicFactKind::Passed(PublicPass {
                        actor,
                        step: StepKind::Main
                    })),
                );
                assert_eq!(
                    facts[0].boards.unwrap().after,
                    facts[1].boards.unwrap().after
                );
                samples.push((facts, log.boards_since(0).next().unwrap().clone()));
            }
        }
        assert!(samples.iter().all(|sample| *sample == samples[0]));
    }

    #[test]
    fn public_facts_projection_survives_resampling() {
        let mut root = ready_game(false, DecklistMode::Open);
        let viewer = root.active_player();
        let opponent = root.non_active_player();
        root.scenario_force_card_in_hand(opponent, "Lightning Bolt")
            .unwrap();
        root.scenario_force_card_in_hand(opponent, "Gray Ogre")
            .unwrap();
        let private = Observation::for_player(&root, opponent);
        let public = Observation::public(&root);
        assert_eq!(public.agent.player_index, 0);
        assert_eq!(public.opponent.player_index, 1);
        assert!(public.agent_cards.is_empty() && public.opponent_cards.is_empty());
        assert!(public.action_space.actions.is_empty());
        assert!(public.continuation.is_empty());
        assert!(public.agent.unseen_counts.is_none() && public.opponent.unseen_counts.is_none());

        let mut changed_hand = false;
        for seed in 0..8 {
            let mut sampled = root.clone();
            sampled.determinize(viewer, seed).unwrap();
            changed_hand |=
                Observation::for_player(&sampled, opponent).agent_cards != private.agent_cards;
            assert_eq!(Observation::public(&sampled), Observation::public(&root));
            let actor = sampled.action_space().unwrap().player.unwrap();
            sampled.enable_public_facts();
            sampled.record_public_pass(actor);
            let mut same_actor = root.clone();
            same_actor.enable_public_facts();
            same_actor.record_public_pass(actor);
            assert_eq!(
                packed_groups(&sampled, viewer),
                packed_groups(&same_actor, viewer)
            );
        }
        assert!(
            changed_hand,
            "the control should change what the opponent sees"
        );

        root.state.disclosure = crate::state::player::DecklistDisclosure::Closed;
        let closed = Observation::public(&root);
        assert!(closed.agent.main_counts.is_none() && closed.opponent.main_counts.is_none());
        assert!(
            closed.agent.sideboard_counts.is_none() && closed.opponent.sideboard_counts.is_none()
        );
    }

    #[test]
    fn public_facts_pass_groups_cross_steps_and_preserve_cursors() {
        let mut game = ready_game(false, DecklistMode::Closed);
        game.enable_public_facts();
        let active = game.active_player();
        let other = game.non_active_player();

        pass(&mut game);
        let cut = game.public_facts.as_ref().unwrap().cursor();
        assert_eq!(cut, 1);
        pass(&mut game);
        pass(&mut game);
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one pass run")
        };
        assert_eq!(group.kind, PublicGroupKind::PassRun);
        assert_eq!(group.fact.id, 0);
        assert_eq!(group.fact.boards.unwrap().after, 0);
        assert_eq!(group.passers, 3);
        assert_eq!(
            group.passes,
            [
                PublicPass {
                    actor: active,
                    step: StepKind::Main
                },
                PublicPass {
                    actor: other,
                    step: StepKind::Main
                },
                PublicPass {
                    actor: active,
                    step: StepKind::BeginningOfCombat
                },
            ]
        );
        assert_eq!(log.last_decision_cursor[active.0], 2);
        assert_eq!(log.last_decision_cursor[other.0], 1);
        assert_eq!(
            log.facts_since(cut).map(|fact| fact.id).collect::<Vec<_>>(),
            [1, 2]
        );
        assert!(
            matches!(&log.groups_since(cut)[..], [group] if group.kind == PublicGroupKind::PassRun
                     && group.fact.id == 1 && group.passes.len() == 2)
        );
        let suffix = game.public_groups(None, other, Default::default()).unwrap();
        assert_eq!(suffix.since, cut);
        assert_eq!(suffix.cursor, 3);
        assert_eq!(
            suffix.facts.iter().map(|fact| fact.id).collect::<Vec<_>>(),
            [1, 2]
        );
        assert_eq!(
            suffix.passes,
            [
                (StepKind::Main as i32, 0),
                (StepKind::BeginningOfCombat as i32, 1)
            ]
        );
        assert!(game.clone().public_facts.is_none());
        let mut fork = game.fork_with_public_facts();
        pass(&mut fork);
        assert!(fork.public_facts.as_ref().unwrap().cursor() > 3);
        assert_eq!(log.cursor(), 3);
        let mut snapshot = game.rollback_snapshot();
        pass(&mut game);
        std::mem::swap(&mut snapshot, &mut game);
        assert_eq!(game.public_facts.unwrap().cursor(), 3);
    }

    #[test]
    fn public_facts_empty_slice_has_a_board_and_passes_split_on_public_changes() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        game.enable_public_facts();
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert_eq!(slice.board_ids, [0]);
        assert_eq!(slice.boards.len(), 1);
        assert!(slice.group_header.is_empty());

        game.record_public_pass(player);
        game.change_life(player, -1);
        game.record_public_pass(game.non_active_player());
        let turn = game.state.turn.turn_number;
        game.state.turn.turn_number += 1;
        game.record_public_pass(player);
        let (log, groups) = stream(&game);
        assert_eq!(groups.len(), 3);
        assert!(groups.iter().all(|group| group.passes.len() == 1));
        assert_eq!(
            groups.iter().map(|group| group.closed).collect::<Vec<_>>(),
            [true, true, false]
        );
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert_eq!(
            slice
                .group_header
                .iter()
                .map(|header| header.5)
                .collect::<Vec<_>>(),
            [turn, turn, turn + 1],
        );
        let end = game
            .public_groups(Some(log.cursor()), player, Default::default())
            .unwrap();
        assert_eq!(
            end.board_ids,
            [groups.last().unwrap().fact.boards.unwrap().after]
        );
        assert!(end.group_header.is_empty());
    }

    #[test]
    fn public_facts_a_turn_fact_closes_the_open_tail_without_a_new_board() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        game.enable_public_facts();
        game.record_public_pass(player);
        assert!(!stream(&game).1[0].closed);
        game.emit_observation_event(GameEvent::TurnStarted {
            player: game.non_active_player(),
            turn_number: game.state.turn.turn_number + 1,
        });
        let (log, groups) = stream(&game);
        assert!(groups[0].closed);
        assert_eq!(groups[0].last_fact, 0);
        assert_eq!(log.cursor(), 2);
        assert_eq!(log.boards.len, 1);
    }

    #[test]
    fn public_facts_keeps_all_roles_when_the_packed_limit_is_exceeded() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let subject = game.state.players[player.0].id;
        game.enable_public_facts();
        game.record_public_commit(
            PublicFactKind::AttackersDeclared { actor: player },
            None,
            (0..33)
                .map(|ordinal| RoleBinding::new(subject, PublicRole::Target, ordinal))
                .collect(),
        );
        let log = game.public_facts.as_ref().unwrap();
        assert_eq!(log.groups_since(0)[0].fact.roles.len(), 33);
        assert!(matches!(
            game.public_groups(Some(0), player, Default::default()),
            Err(PublicGroupError::Encode(ObservationEncodeError::Capacity {
                field: "group_roles",
                capacity: 32,
                actual: 33,
            }))
        ));
    }

    #[test]
    fn public_facts_cast_board_has_spell_and_target_before_resolution() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let opponent = game.non_active_player();
        game.scenario_force_card_in_hand(player, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        choose(&mut game, |action| {
            matches!(action, Action::CastSpell { .. })
        });
        assert_eq!(
            game.public_facts.as_ref().unwrap().cursor(),
            0,
            "announcement is private"
        );
        assert_eq!(
            game.action_space().unwrap().kind,
            ActionSpaceKind::ChooseTarget
        );
        choose(
            &mut game,
            |action| matches!(action, Action::ChooseTarget { target: Target::Player(p), .. } if *p == opponent),
        );
        if game.action_space().unwrap().kind != ActionSpaceKind::Priority {
            choose(&mut game, |action| {
                matches!(action, Action::TapForMana { .. } | Action::PayCost { .. })
            });
        }
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one committed cast, got {groups:?}");
        };
        assert_eq!(group.kind, PublicGroupKind::Stack);
        assert_eq!(group.fact.id, 0);
        assert_eq!(
            group
                .fact
                .roles
                .iter()
                .map(|row| row.role)
                .collect::<Vec<_>>(),
            [PublicRole::Subject, PublicRole::Target, PublicRole::Paid]
        );
        let board = &log
            .boards_since(group.fact.boards.unwrap().after)
            .next()
            .unwrap()
            .observation;
        let spell = &board.stack_objects[0];
        assert_eq!(
            spell.spell.as_ref().unwrap().characteristics.name,
            "Lightning Bolt"
        );
        assert_eq!(
            spell.targets[0].player_id,
            Some(game.state.players[opponent.0].id.0 as i32)
        );
        let permanents = if player.0 == 0 {
            &board.agent_permanents
        } else {
            &board.opponent_permanents
        };
        assert!(permanents[0].tapped);
        assert_eq!(game.state.players[opponent.0].life, 20);
    }

    #[test]
    fn public_facts_now_shows_the_resolved_permanent() {
        use crate::state::player::ManaPayment;

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        for _ in 0..2 {
            game.scenario_force_battlefield(player, "Mountain", true)
                .unwrap();
        }
        game.scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
        game.mana_payment[player.0] = ManaPayment::Auto;
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();

        choose(&mut game, |action| {
            matches!(action, Action::CastSpell { .. })
        });
        let announced = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert_eq!(announced.boards.len(), announced.board_ids.len());
        assert_eq!(announced.boards.len() - 1, announced.group_positions[0].3);
        let announced_ids = announced.board_ids;

        pass(&mut game);
        pass(&mut game);
        let resolved = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert!(!resolved.game_over);
        assert_eq!(resolved.board_ids, announced_ids);
        assert_eq!(resolved.boards.len(), resolved.board_ids.len() + 1);
        let committed = &resolved.boards[resolved.group_positions[0].3];
        let now = resolved.boards.last().unwrap();
        assert_eq!(committed.stack_objects.len(), 1);
        assert_eq!(committed.agent_permanents.len(), 3);
        assert!(now.stack_objects.is_empty());
        assert_eq!(now.agent_permanents.len(), 4);

        let empty = game
            .public_groups(Some(resolved.cursor), player, Default::default())
            .unwrap();
        assert!(empty.group_header.is_empty());
        assert!(empty.facts.is_empty());
        assert!(empty.board_ids.is_empty());
        assert_eq!(empty.boards.as_slice(), std::slice::from_ref(now));
        assert_eq!(
            empty.lands_played,
            [resolved.lands_played[resolved.boards.len() - 1]]
        );
    }

    #[test]
    fn public_facts_now_reports_the_winner_and_closes_lethal_combat() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let attacker = game.active_player();
        let defender = game.non_active_player();
        game.scenario_force_battlefield(attacker, "Gray Ogre", true)
            .unwrap();
        game.scenario_set_life(defender, 2);
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();

        pass(&mut game);
        pass(&mut game);
        let combat = game
            .public_groups(Some(0), attacker, Default::default())
            .unwrap();
        assert_eq!(combat.boards.len(), combat.board_ids.len() + 1);
        assert_eq!(
            combat.boards.last().unwrap().turn.step,
            StepKind::BeginningOfCombat
        );

        pass(&mut game);
        pass(&mut game);
        choose(&mut game, |action| {
            matches!(
                action,
                Action::DeclareAttacker {
                    attack: Some(_),
                    ..
                }
            )
        });
        for _ in 0..3 {
            pass(&mut game);
        }
        let live = game
            .public_groups(Some(0), attacker, Default::default())
            .unwrap();
        assert!(!live.group_header.last().unwrap().10);

        let mut fork = game.fork_with_public_facts();
        pass(&mut fork);
        for viewer in [attacker, defender] {
            let finished = fork
                .public_groups(Some(0), viewer, Default::default())
                .unwrap();
            assert!(finished.game_over);
            assert_eq!(finished.won, viewer == attacker);
            assert!(finished.group_header.last().unwrap().10);
            assert_eq!(finished.board_ids, live.board_ids);
            assert_eq!(finished.boards.len(), finished.board_ids.len() + 1);
            let now = finished.boards.last().unwrap();
            let loser = if viewer == attacker {
                &now.opponent
            } else {
                &now.agent
            };
            assert_eq!(loser.life, 0);
        }
        let original = game
            .public_groups(Some(0), defender, Default::default())
            .unwrap();
        assert_eq!(original.boards.last().unwrap().agent.life, 2);
        assert!(!original.game_over);
        assert!(!original.group_header.last().unwrap().10);
    }

    fn shared_roots(findable: bool) -> (Vec<PublicFact>, PackedGroups) {
        let mut game = ready_game(true, DecklistMode::Closed);
        let player = game.active_player();
        let opponent = game.non_active_player();
        // Exchange the library's only candidate with a nonbasic card in hand.
        let mountains: Vec<_> = game
            .state
            .zones
            .zone_objects(ZoneType::Library, player)
            .iter()
            .copied()
            .filter(|&object| {
                matches!(
                    game.state[object].name.as_str(),
                    "Mountain" | "Island" | "Forest"
                )
            })
            .collect();
        for &mountain in &mountains {
            game.state.place_object(mountain, player, ZoneType::Hand);
        }
        game.scenario_force_card_in_hand(player, "Shared Roots")
            .unwrap();
        game.scenario_force_card_in_hand(player, "Gray Ogre")
            .unwrap();
        if findable {
            game.state
                .place_object(mountains[0], player, ZoneType::Library);
            game.scenario_force_card_in_hand(player, "Gray Ogre")
                .unwrap();
        }
        game.state.players[player.0].mana_pool = crate::state::mana::Mana::parse("1G").into();
        game.scenario_force_card_in_hand(opponent, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        let roots = game
            .state
            .zones
            .zone_objects(ZoneType::Hand, player)
            .iter()
            .copied()
            .find(|&object| game.state[object].name == "Shared Roots")
            .unwrap();
        choose(
            &mut game,
            |action| matches!(action, Action::CastSpell { object, .. } if *object == roots),
        );
        assert_eq!(game.action_space().unwrap().player, Some(opponent));
        pass(&mut game);
        assert_eq!(
            game.action_space().unwrap().kind == ActionSpaceKind::LookAndSelect,
            findable
        );
        if findable {
            choose(&mut game, |action| matches!(action, Action::Decline { .. }));
        }
        let log = game.public_facts.as_ref().unwrap();
        assert_eq!(
            log.facts_since(0)
                .filter(|f| matches!(
                    f.kind,
                    PublicFactKind::Choice {
                        choice: PublicChoice::Searched,
                        ..
                    }
                ))
                .count(),
            1,
        );
        (
            log.facts_since(0).cloned().collect(),
            packed_groups(&game, player),
        )
    }

    #[test]
    fn public_facts_search_with_no_offer_and_decline_emit_the_same_stream() {
        assert_eq!(shared_roots(false), shared_roots(true));
    }
    #[derive(Debug, PartialEq, Eq)]
    struct PackedGroups {
        roles: Vec<(i32, i32, u32)>,
        offsets: Vec<usize>,
        tables: Vec<(String, Vec<i32>, Vec<u8>)>,
    }

    fn packed_groups(game: &Game, viewer: PlayerId) -> PackedGroups {
        use crate::agent::{
            observation_encoder::{ActionOverflow, ObservationEncoderConfig},
            observation_layout::configured_arrays,
            observation_rows::PackedRows,
        };

        let config = ObservationEncoderConfig {
            layout: Default::default(),
            action_overflow: ActionOverflow::Error,
        };
        let slice = game
            .public_groups(Some(0), viewer, config.layout.limits)
            .unwrap();
        let mut rows = PackedRows::new(&configured_arrays(&config.layout).unwrap());
        for board in &slice.boards {
            rows.append(board, &config).unwrap();
        }
        PackedGroups {
            roles: slice.group_roles,
            offsets: slice.role_offsets,
            tables: rows
                .tables
                .into_iter()
                .map(|(name, table)| (name, table.offsets, table.values))
                .collect(),
        }
    }

    fn announce_bolt(game: &mut Game, target: PlayerId) {
        choose(game, |action| matches!(action, Action::CastSpell { .. }));
        choose(
            game,
            |action| matches!(action, Action::ChooseTarget { target: Target::Player(player), .. } if *player == target),
        );
    }

    #[test]
    fn public_facts_payment_and_target_roles_match_public_spend() {
        use crate::state::player::{ManaFloats, ManaPayment};

        let mut root = ready_game(false, DecklistMode::Closed);
        let player = root.active_player();
        let opponent = root.non_active_player();
        let island = root
            .scenario_force_battlefield(player, "Island", true)
            .unwrap();
        let forest = root
            .scenario_force_battlefield(player, "Forest", true)
            .unwrap();
        for source in [island, forest] {
            let object = root.permanent_object(source).unwrap();
            root.state[object].mana_abilities = vec![crate::state::card::ManaAbility {
                mana: crate::state::mana::Mana::parse("R"),
            }];
        }
        root.mana_floats[player.0] = ManaFloats::All;
        root.scenario_force_card_in_hand(player, "Lightning Bolt")
            .unwrap();
        root.scenario_refresh_priority().unwrap();
        root.enable_public_facts();

        let mut automatic = root.fork_with_public_facts();
        automatic.mana_payment[player.0] = ManaPayment::Auto;
        announce_bolt(&mut automatic, opponent);
        let automatic_log = automatic.public_facts.as_ref().unwrap();
        let automatic_cast = automatic_log
            .facts_since(0)
            .find(|fact| matches!(fact.kind, PublicFactKind::SpellCast { .. }))
            .unwrap();
        let paid = automatic_cast
            .roles
            .iter()
            .find(|role| role.role == PublicRole::Paid)
            .unwrap()
            .object;
        let offered_tap = |game: &Game, id| {
            game.battlefield_permanents(player)
                .into_iter()
                .find(|&permanent| game.permanent_event_ref(permanent).unwrap().entity == id)
                .unwrap()
        };
        let source = offered_tap(&automatic, paid);

        let mut manual = root.fork_with_public_facts();
        announce_bolt(&mut manual, opponent);
        assert_eq!(manual.public_facts.as_ref().unwrap().cursor(), 0);
        let rolled_back = manual.rollback_snapshot();
        choose(
            &mut manual,
            |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
        );
        assert_eq!(
            packed_groups(&manual, opponent),
            packed_groups(&automatic, opponent)
        );

        let mut different = rolled_back;
        choose(
            &mut different,
            |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent != source),
        );
        assert_ne!(
            packed_groups(&manual, opponent).roles,
            packed_groups(&different, opponent).roles
        );

        let mut different_target = root.fork_with_public_facts();
        announce_bolt(&mut different_target, player);
        choose(
            &mut different_target,
            |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
        );
        assert_ne!(
            packed_groups(&manual, opponent).roles,
            packed_groups(&different_target, opponent).roles
        );

        // This time the source was tapped before announcement. Its mana still
        // pays, but treating it as an available pre-payment land would be wrong.
        let mut floated = root.fork_with_public_facts();
        choose(
            &mut floated,
            |action| matches!(action, Action::TapForMana { permanent, .. } if *permanent == source),
        );
        announce_bolt(&mut floated, opponent);
        if floated.pending_choice.is_some() {
            choose(&mut floated, |action| {
                matches!(action, Action::PayCost { .. })
            });
        }
        let log = floated.public_facts.as_ref().unwrap();
        let cast = log
            .facts_since(0)
            .find(|fact| matches!(fact.kind, PublicFactKind::SpellCast { .. }))
            .unwrap();
        assert_eq!(cast.mana_sources, [paid]);
        assert!(!cast.roles.iter().any(|role| role.role == PublicRole::Paid));
    }

    #[test]
    fn public_facts_rollback_after_a_payment_tap_restores_board_and_journal() {
        use crate::state::player::ManaFloats;

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        for name in ["Mountain", "Mountain", "Forest", "Island"] {
            game.scenario_force_battlefield(player, name, true).unwrap();
        }
        game.scenario_force_card_in_hand(player, "Hill Giant")
            .unwrap();
        game.mana_floats[player.0] = ManaFloats::All;
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        let untouched = game.fork_with_public_facts();
        let snapshot = game.rollback_snapshot();
        choose(&mut game, |action| {
            matches!(action, Action::CastSpell { .. })
        });
        let permanent = game
            .action_space()
            .unwrap()
            .actions
            .iter()
            .find_map(|action| match action {
                Action::TapForMana { permanent, .. } => Some(*permanent),
                _ => None,
            })
            .unwrap();
        choose(
            &mut game,
            |action| matches!(action, Action::TapForMana { permanent: source, .. } if *source == permanent),
        );
        assert!(game.state.permanents[permanent].as_ref().unwrap().tapped);
        assert_eq!(game.public_facts.as_ref().unwrap().taps.len, 1);
        assert_eq!(game.public_facts.as_ref().unwrap().cursor(), 0);
        assert_eq!(game.public_facts.as_ref().unwrap().boards.len, 1);

        let mut restored = snapshot;
        let mut untouched = untouched;
        for branch in [&mut restored, &mut untouched] {
            assert!(!branch.state.permanents[permanent].as_ref().unwrap().tapped);
            pass(branch);
        }
        assert!(stream(&restored)
            .0
            .facts_since(0)
            .eq(stream(&untouched).0.facts_since(0)));
        assert_eq!(
            packed_groups(&restored, player),
            packed_groups(&untouched, player)
        );
    }

    #[test]
    fn public_facts_sacrificed_source_joins_the_pre_payment_board() {
        use crate::state::mana::Mana;

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let target = game.non_active_player();
        let treasure = game.create_token("token.treasure", player).unwrap();
        let treasure_id = game.permanent_event_ref(treasure).unwrap().entity;
        let treasure_key = game
            .observed_source_definition(game.permanent_object(treasure).unwrap())
            .unwrap();
        let mountain = game.battlefield_permanents(player)[0];
        game.tap_permanent(mountain, false);
        game.scenario_force_card_in_hand(player, "Lightning Bolt")
            .unwrap();
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        announce_bolt(&mut game, target);
        choose(
            &mut game,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == treasure),
        );
        if game.paying().is_some() {
            let mode = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .filter_map(|action| match action {
                    Action::ChooseMode { mode, .. } => Some(*mode),
                    _ => None,
                })
                .next()
                .unwrap();
            choose(
                &mut game,
                |action| matches!(action, Action::ChooseMode { mode: chosen, .. } if *chosen == mode),
            );
        }
        assert!(game.permanent_object(treasure).is_none());
        assert_eq!(game.state.players[player.0].mana_pool, Mana::default());
        let (_, groups) = stream(&game);
        let index = groups
            .iter()
            .position(|group| group.kind == PublicGroupKind::Stack)
            .unwrap();
        let cast = groups[index].fact;
        let role = cast
            .roles
            .iter()
            .position(|role| role.role == PublicRole::CostRemoved)
            .unwrap();
        assert_eq!(cast.roles[role].object, treasure_id);
        assert_eq!(cast.roles[role].definition, Some(treasure_key));
        let slice = game
            .public_groups(Some(0), target, Default::default())
            .unwrap();
        let row = slice.role_offsets[index] + role;
        assert!(slice.group_roles[row].0 > 0);
        assert_eq!(slice.role_definitions[row], treasure_key.0 + 1);
    }

    #[test]
    fn public_facts_foretell_hides_the_card_and_keeps_the_payment() {
        use crate::state::{card::StaticAbility, mana::ManaCost};

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        game.scenario_force_battlefield(player, "Mountain", true)
            .unwrap();
        for name in ["Gray Ogre", "Hill Giant"] {
            game.scenario_force_card_in_hand(player, name).unwrap();
            let object = game
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .iter()
                .copied()
                .find(|object| game.state[*object].name == name)
                .unwrap();
            game.state[object]
                .statics
                .push(StaticAbility::Foretell(ManaCost::parse("{1}")));
        }
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();

        let samples = ["Gray Ogre", "Hill Giant"].map(|name| {
            let mut branch = game.fork_with_public_facts();
            let object = branch.state.zones.zone_objects(ZoneType::Hand, player).iter().copied()
                .find(|object| branch.state[*object].name == name).unwrap();
            choose(&mut branch, |action| matches!(action, Action::Foretell { object: selected, .. } if *selected == object));
            let (log, groups) = stream(&branch);
            let [group] = groups.as_slice() else { panic!("expected one committed special action") };
            assert!(matches!(group.fact.kind, PublicFactKind::Choice {
                choice: PublicChoice::Foretold, amount: 2, ..
            }));
            assert_eq!(group.fact.roles.len(), 2);
            assert!(group.fact.roles.iter().all(|role| role.role == PublicRole::Paid));
            assert_eq!(branch.state.zones.size(ZoneType::Exile, player), 1);
            (log.facts_since(0).cloned().collect::<Vec<_>>(), packed_groups(&branch, player))
        });
        assert_eq!(samples[0], samples[1]);
    }

    #[test]
    fn public_facts_resolution_payment_records_waterbend_taps() {
        use crate::{
            flow::decision::EffectFrame,
            state::ability::{Effect, PaymentCost},
        };

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        let creature = game
            .scenario_force_battlefield(player, "Gray Ogre", true)
            .unwrap();
        let creature_id = game.permanent_event_ref(creature).unwrap().entity;
        game.enable_public_facts();
        game.run_frame(EffectFrame::new(
            player,
            vec![Effect::OptionalPayment {
                cost: PaymentCost::Waterbend { generic: 1 },
                if_paid: Vec::new(),
                if_declined: Vec::new(),
            }],
        ));
        game.publish_action_space(game.suspended_decision_action_space().unwrap());
        choose(
            &mut game,
            |action| matches!(action, Action::WaterbendTap { permanent, .. } if *permanent == creature),
        );
        choose(&mut game, |action| matches!(action, Action::PayCost { .. }));

        let (_, groups) = stream(&game);
        let index = groups
            .iter()
            .position(|group| {
                matches!(
                    group.fact.kind,
                    PublicFactKind::Choice {
                        choice: PublicChoice::CostPaid,
                        ..
                    }
                )
            })
            .unwrap();
        let paid = groups[index].fact;
        assert_eq!(paid.boards.unwrap().before, 0);
        assert_eq!(
            paid.roles,
            [RoleBinding::new(creature_id, PublicRole::Paid, 0)]
        );
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert!(slice.group_roles[slice.role_offsets[index]].0 > 0);
    }

    #[test]
    fn public_facts_priority_mana_modes_commit_the_chosen_pool() {
        use crate::state::{mana::Mana, player::ManaFloats};

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        // A Treasure provides a native mana choice, including a source that
        // has left the battlefield by the time its output commits.
        let treasure = game.create_token("token.treasure", player).unwrap();
        let id = game.permanent_event_ref(treasure).unwrap().entity;
        game.mana_floats[player.0] = ManaFloats::All;
        game.scenario_refresh_priority().unwrap();
        game.enable_public_facts();
        choose(
            &mut game,
            |action| matches!(action, Action::ActivateAbility { permanent, .. } if *permanent == treasure),
        );
        assert!(stream(&game).1.is_empty());
        choose(&mut game, |action| {
            matches!(action, Action::ChooseMode { mode: 1, .. })
        });
        let (log, groups) = stream(&game);
        let [group] = groups.as_slice() else {
            panic!("expected one mana production")
        };
        assert!(matches!(
            group.fact.kind,
            PublicFactKind::Choice {
                choice: PublicChoice::ManaProduced,
                ..
            }
        ));
        let definition = log
            .boards_since(group.fact.boards.unwrap().before)
            .next()
            .unwrap()
            .definition(id)
            .flatten()
            .unwrap();
        assert_eq!(
            group.fact.roles,
            [RoleBinding {
                definition: Some(definition),
                ..RoleBinding::new(id, PublicRole::CostRemoved, 0)
            }]
        );
        assert_eq!(group.fact.mana_sources, [id]);
        let slice = game
            .public_groups(Some(0), player, Default::default())
            .unwrap();
        assert!(slice.group_roles[0].0 > 0);
        assert_eq!(slice.role_definitions, [definition.0 + 1]);
        assert_eq!(game.state.players[player.0].mana_pool, Mana::parse("U"));
        assert!(group.fact.boards.unwrap().after > 0);
        assert_eq!(log.groups_since(0).len(), 1);
    }

    #[test]
    fn public_facts_blocker_bindings_change_with_assignments() {
        let mut root = ready_game(false, DecklistMode::Closed);
        let attacker = root.active_player();
        let defender = root.non_active_player();
        let a = root
            .scenario_force_battlefield(attacker, "Gray Ogre", true)
            .unwrap();
        let b = root
            .scenario_force_battlefield(attacker, "Hill Giant", true)
            .unwrap();
        let c = root
            .scenario_force_battlefield(defender, "Gray Ogre", true)
            .unwrap();
        let d = root
            .scenario_force_battlefield(defender, "Hill Giant", true)
            .unwrap();
        root.scenario_refresh_priority().unwrap();
        root.enable_public_facts();
        for _ in 0..4 {
            pass(&mut root);
        }
        for _ in 0..2 {
            choose(&mut root, |action| {
                matches!(
                    action,
                    Action::DeclareAttacker {
                        attack: Some(_),
                        ..
                    }
                )
            });
        }
        for _ in 0..2 {
            pass(&mut root);
        }

        let mut swapped = root.fork_with_public_facts();
        for (game, pairs) in [
            (&mut root, [(c, a), (d, b)]),
            (&mut swapped, [(c, b), (d, a)]),
        ] {
            for _ in 0..2 {
                choose(game, |action| {
                    matches!(action, Action::DeclareBlocker { blocker, attacker: Some(attacker), .. }
                    if pairs.contains(&(*blocker, *attacker)))
                });
            }
        }
        let swaps = [&root, &swapped].map(|game| {
            let log = game.public_facts.as_ref().unwrap();
            let group = log
                .groups_since(0)
                .into_iter()
                .find(|group| group.kind == PublicGroupKind::DeclareBlockers)
                .unwrap();
            let position = group.fact.boards.unwrap();
            let before = log.boards_since(position.before).next().unwrap();
            let after = log.boards_since(position.after).next().unwrap();
            let count_blocking = |board: &PublicBoard| {
                board
                    .observation
                    .agent_permanents
                    .iter()
                    .chain(&board.observation.opponent_permanents)
                    .filter(|row| row.blocking.is_some())
                    .count()
            };
            assert_eq!(count_blocking(before), 0);
            assert_eq!(count_blocking(after), 2);
            assert_eq!(group.fact.roles.len(), 4);
            assert_eq!(group.fact.roles[0].role, PublicRole::Blocker);
            assert_eq!(group.fact.roles[1].role, PublicRole::Blocked);
            packed_groups(game, defender).roles
        });
        assert_ne!(swaps[0], swaps[1]);
    }

    #[test]
    fn public_facts_private_scry_order_is_invariant() {
        use crate::{
            flow::decision::{EffectFrame, FrameCompletion},
            state::ability::Effect,
        };

        let mut root = ready_game(false, DecklistMode::Closed);
        let player = root.active_player();
        let viewer = root.non_active_player();
        root.enable_public_facts();
        let pair = [false, true].map(|reverse| {
            let mut game = root.fork_with_public_facts();
            let mut frame = EffectFrame::new(player, vec![Effect::Scry { count: 2 }]);
            frame.completion = FrameCompletion::Continue;
            game.run_frame(frame);
            for _ in 0..2 {
                game.publish_action_space(game.suspended_decision_action_space().unwrap());
                let space = game.action_space().unwrap();
                let selected = if reverse { space.actions.len() - 2 } else { 0 };
                let action = space.actions[selected].clone();
                game.execute_action(&action).unwrap();
            }
            let log = game.public_facts.as_ref().unwrap();
            let facts: Vec<_> = log.facts_since(0).cloned().collect();
            assert!(matches!(
                facts.as_slice(),
                [PublicFact {
                    kind: PublicFactKind::Choice {
                        choice: PublicChoice::Scried,
                        amount: 2,
                        amount2: 0,
                        ..
                    },
                    ..
                }]
            ));
            (facts, packed_groups(&game, viewer))
        });
        assert_eq!(pair[0], pair[1]);

        let mut branch = root.fork_with_public_facts();
        branch.run_frame(EffectFrame::new(player, vec![Effect::Scry { count: 2 }]));
        for to_bottom in [true, false] {
            branch.publish_action_space(branch.suspended_decision_action_space().unwrap());
            choose(
                &mut branch,
                |action| matches!(action, Action::ScryCard { to_bottom: bottom, .. } if *bottom == to_bottom),
            );
        }
        let header = branch
            .public_groups(Some(0), viewer, Default::default())
            .unwrap()
            .group_header[0];
        assert_eq!(
            (header.6, header.7, header.8),
            (PublicChoice::Scried as u32, 2, 1)
        );
    }
    #[test]
    fn public_facts_mulligan_bottoming_keeps_only_the_public_count() {
        let deck = [("Mountain".into(), 20), ("Gray Ogre".into(), 20)].into();
        let mut game = Game::new(
            vec![
                PlayerConfig::new("first", deck),
                PlayerConfig::new("second", [("Mountain".into(), 40)].into()),
            ],
            7,
            false,
        );
        game.state.disclosure = crate::state::player::DecklistDisclosure::Closed;
        game.enable_public_facts();
        choose(&mut game, |action| {
            matches!(action, Action::ChooseMode { mode: 1, .. })
        });
        choose(&mut game, |action| {
            matches!(action, Action::ChooseMode { mode: 0, .. })
        });
        let pair = ["Mountain", "Gray Ogre"].map(|name| {
            let mut branch = game.fork_with_public_facts();
            let space = branch.action_space().unwrap();
            let index = space.actions.iter().position(|action| matches!(
                action, Action::SelectCard { object, .. } if branch.state[*object].name == name
            )).unwrap();
            branch.step(index).unwrap();
            let log = branch.public_facts.as_ref().unwrap();
            let facts = log.facts_since(0).cloned().collect::<Vec<_>>();
            assert!(matches!(
                facts.as_slice(),
                [
                    PublicFact {
                        kind: PublicFactKind::Choice {
                            choice: PublicChoice::Mulliganed,
                            amount: 1,
                            ..
                        },
                        ..
                    },
                    PublicFact {
                        kind: PublicFactKind::Choice {
                            choice: PublicChoice::Kept,
                            ..
                        },
                        ..
                    },
                ]
            ));
            (facts, packed_groups(&branch, PlayerId(1)))
        });
        assert_eq!(pair[0], pair[1]);
    }

    #[test]
    fn public_facts_face_down_permanent_keeps_only_the_public_face() {
        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        for name in ["Gray Ogre", "Hill Giant"] {
            game.scenario_force_card_in_hand(player, name).unwrap();
        }
        game.enable_public_facts();
        let pair = ["Gray Ogre", "Hill Giant"].map(|name| {
            let mut branch = game.fork_with_public_facts();
            let hand = branch.state.zones.zone_objects(ZoneType::Hand, player);
            let object = hand
                .iter()
                .copied()
                .find(|object| branch.state[*object].name == name)
                .unwrap();
            let permanent = branch.manifest(object, player);
            assert_eq!(branch.state[permanent].retained_base().1.name, name);
            let log = branch.public_facts.as_ref().unwrap();
            (
                log.facts_since(0).cloned().collect::<Vec<_>>(),
                packed_groups(&branch, player),
            )
        });
        assert_eq!(pair[0], pair[1]);
    }

    #[test]
    fn public_facts_does_not_cut_during_a_face_down_exile_move() {
        use crate::flow::{cast_permission::PlayGrant, proposed_event::ZoneEntry};

        let mut game = ready_game(false, DecklistMode::Closed);
        let player = game.active_player();
        for name in ["Gray Ogre", "Hill Giant"] {
            game.scenario_force_card_in_hand(player, name).unwrap();
        }
        game.enable_public_facts();
        let samples = ["Gray Ogre", "Hill Giant"].map(|name| {
            let mut branch = game.fork_with_public_facts();
            let object = branch
                .state
                .zones
                .zone_objects(ZoneType::Hand, player)
                .iter()
                .copied()
                .find(|object| branch.state[*object].name == name)
                .unwrap();
            let exiled = branch.move_object_with_entry(
                object,
                ZoneType::Exile,
                ZoneEntry {
                    face_down: true,
                    ..Default::default()
                },
            );
            assert!(!branch.is_face_down_in_exile(exiled));
            branch.change_life(player, -1);
            assert_eq!(stream(&branch).0.boards.len, 1);
            branch.state.cast_permissions.grant(PlayGrant {
                face_down: true,
                ..PlayGrant::new(exiled, player)
            });
            branch.record_public_pass(player);
            let log = branch.public_facts.as_ref().unwrap();
            assert_eq!(log.facts_since(0).count(), 3);
            assert!(log
                .boards_since(0)
                .all(|board| board.observation.agent_cards.is_empty()
                    && board.observation.opponent_cards.is_empty()));
            (
                log.facts_since(0).cloned().collect::<Vec<_>>(),
                packed_groups(&branch, player),
            )
        });
        assert_eq!(samples[0], samples[1]);
    }
}
