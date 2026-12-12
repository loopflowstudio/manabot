// combat_actions.rs
// Combat declaration and resolution methods on Game.

use crate::{
    agent::action::AgentError,
    flow::{
        combat::{AttackTarget, CombatState, DeclarationKind},
        decision::{Decision, EffectFrame, FrameCompletion, SuspendedResolution},
        event::{BlockAssignment, BlockerStatus, GameEvent},
        functioning_abilities::StaticSource,
        game::{CombatDamagePass, Game},
        proposed_event::{EventBinding, ProposedDamageTarget, ProposedEvent},
        statics::{Asker, BoardFeature, Characteristics, LayerBoard},
        turn::StepKind,
    },
    state::{
        card::{CreatureRule, Keyword, Restriction, StaticAbility},
        game_object::{ObjectId, PermanentId, PlayerId},
        mana::ManaCost,
    },
};

/// The declarations checked on a fork, in the order they must be made.
pub(super) type AttackCompletion = std::collections::VecDeque<(PermanentId, Option<AttackTarget>)>;

/// The next blocker whose share of the attacker’s damage is still a choice.
pub(crate) struct CombatDamageSplit {
    pub attacker: ObjectId,
    pub blocker: ObjectId,
    pub minimum: i32,
    pub remaining: i32,
    pub last: bool,
}

/// What one creature may answer in the sequential attack declaration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AttackObligation {
    Free,
    MustAttack,
    CantAttack,
}

impl Game {
    fn creature_rule(
        &self,
        id: PermanentId,
        view: &Characteristics,
        controller: PlayerId,
        wanted: CreatureRule,
    ) -> bool {
        self.player_has(
            controller,
            &crate::state::effect::Modification::CreatureRule(wanted),
        ) || self
            .try_creature_rules(id, view, controller, |rule| {
                if rule == wanted {
                    std::ops::ControlFlow::Break(())
                } else {
                    std::ops::ControlFlow::Continue(())
                }
            })
            .is_break()
    }

    /// Visits every functioning static creature rule that applies to `id`.
    fn try_creature_rules(
        &self,
        id: PermanentId,
        view: &Characteristics,
        controller: PlayerId,
        mut visit: impl FnMut(CreatureRule) -> std::ops::ControlFlow<()>,
    ) -> std::ops::ControlFlow<()> {
        let board = self.layer_board();
        let kinds = &board.static_kinds;
        let mut visit_rule = |source: StaticSource, ability: &StaticAbility| {
            if let StaticAbility::CreatureRule {
                scope,
                rule,
                condition,
            } = ability
            {
                if self.matches_static_scope(
                    scope,
                    source.permanent,
                    source.controller,
                    id,
                    controller,
                    |predicate| super::layers::matches_view(self, id, predicate, view, None),
                ) && condition.as_ref().is_none_or(|condition| {
                    // "As long as this creature has three or more
                    // judgment counters on it" reads its own source.
                    self.condition_holds(
                        condition,
                        source.controller,
                        None,
                        Some(source.object),
                        None,
                    )
                }) {
                    return visit(*rule);
                }
            }
            std::ops::ControlFlow::Continue(())
        };
        if kinds.shared_creature_rules {
            return self.try_for_each_functioning_static(None, visit_rule);
        }
        if !kinds.self_creature_rules {
            return std::ops::ControlFlow::Continue(());
        }
        // Only "this creature" rules function, and those reach only their
        // own source: read `id`'s statics instead of every source's.
        let (Some(permanent), Some(own)) = (self.state.permanents[id].as_ref(), board.get(id))
        else {
            return std::ops::ControlFlow::Continue(());
        };
        for (index, ability) in
            self.functioning_battlefield_statics(permanent.object, &own.static_abilities)
        {
            let source = StaticSource {
                object: permanent.object,
                permanent: Some(id),
                controller: permanent.controller,
                index,
            };
            visit_rule(source, ability)?;
        }
        std::ops::ControlFlow::Continue(())
    }

    /// What tapping `id` contributes to a crew or saddle cost (CR 702.122a,
    /// 702.171a): power, or toughness and a bonus when static rules say so.
    /// Teamwork and every other tap cost read plain power.
    pub(crate) fn crew_saddle_contribution(
        &self,
        id: PermanentId,
        view: &Characteristics,
        toward: crate::state::payment::Toward,
    ) -> i64 {
        use crate::state::payment::Toward;
        if !matches!(toward, Toward::Crew | Toward::Saddle) {
            return i64::from(view.power);
        }
        let controller = self.live_permanent(id).controller;
        let mut toughness = false;
        let mut bonus = 0i64;
        let _ = self.try_creature_rules(id, view, controller, |rule| {
            match rule {
                CreatureRule::CrewSaddleWithToughness => toughness = true,
                CreatureRule::CrewSaddlePowerBonus(more) => bonus += i64::from(more),
                _ => {}
            }
            std::ops::ControlFlow::Continue(())
        });
        let base = if toughness {
            view.toughness
        } else {
            view.power
        };
        i64::from(base) + bonus
    }

    pub(crate) fn attacks_despite_defender(
        &self,
        id: PermanentId,
        view: &Characteristics,
        controller: PlayerId,
    ) -> bool {
        view.keywords.has(Keyword::Defender)
            && self.creature_rule(id, view, controller, CreatureRule::AttacksDespiteDefender)
    }

    /// The amount assigned in combat (CR 510.1a), keeping the creature's power signed.
    fn combat_damage_amount(&self, id: PermanentId, view: &Characteristics) -> i32 {
        let controller = self.live_permanent(id).controller;
        if view.toughness > view.power
            && self.creature_rule(
                id,
                view,
                controller,
                CreatureRule::AssignDamageWithToughnessWhenGreater,
            )
        {
            view.toughness.max(0)
        } else if view.power < 0
            && self.creature_rule(
                id,
                view,
                controller,
                CreatureRule::AssignDamageWithAbsolutePower,
            )
        {
            view.power.saturating_abs()
        } else {
            view.power.max(0)
        }
    }

    /// Whether `attacker` is attacking `player` itself, not a planeswalker
    /// or battle they control or protect (CR 506.2, 508.1b).
    pub(crate) fn attacking_player(&self, attacker: PermanentId, player: PlayerId) -> bool {
        self.state.combat.as_ref().is_some_and(|combat| {
            combat.defender(attacker) == Some(AttackTarget::Player(player))
                && self.state.permanents[attacker]
                    .as_ref()
                    .is_some_and(|permanent| permanent.attacking)
                && !self.is_phased_out(attacker)
        })
    }

    /// Defenders a creature can attack in a two-player game (CR 508.1b, 508.4).
    pub(crate) fn attack_targets(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = AttackTarget> + '_ {
        let opponent = self.next_player(player);
        std::iter::once(AttackTarget::Player(opponent)).chain(
            self.layer_views(self.iter_battlefield_permanents(opponent))
                .filter_map(|(id, view)| {
                    view.types.is_planeswalker().then(|| {
                        AttackTarget::Permanent(self.permanent_object(id).expect("battlefield"))
                    })
                }),
        )
    }

    pub(crate) fn declaration_targets(
        &self,
        player: PlayerId,
    ) -> impl Iterator<Item = AttackTarget> + '_ {
        self.attack_targets(player).filter(|&target| {
            let AttackTarget::Permanent(object) = target else {
                return true;
            };
            let id = self.state.permanent_of(object).expect("offered defender");
            !self.has_restriction(id, Restriction::CantBeAttacked)
                && (!self.has_restriction(id, Restriction::CantBeAttackedByMoreThanOne)
                    || !self.state.combat.iter().any(|c| {
                        c.attack_targets[c.already_attacking..]
                            .iter()
                            .any(|(_, d)| *d == Some(target))
                    }))
        })
    }

    pub(crate) fn attack_target_subject(
        &self,
        defender: AttackTarget,
    ) -> Option<crate::state::target::Target> {
        use crate::state::target::Target;
        match defender {
            AttackTarget::Player(player) => Some(Target::Player(player)),
            AttackTarget::Permanent(object) => {
                self.state.permanent_of(object).map(Target::Permanent)
            }
        }
    }

    /// What the declaration in progress lets `attacker` do, given the
    /// creatures already declared this step and those still to answer
    /// (CR 508.1c-d). Each prefix the offers allow extends to a legal
    /// declaration that obeys every requirement it still can.
    ///
    /// A creature that can't attack alone needs a partner declared in this
    /// step (CR 506.5): it can't attack when none is declared and none is
    /// left to answer, and the last creature left to answer must join one
    /// declared alone.
    pub(crate) fn attack_obligation(&self, attacker: PermanentId) -> AttackObligation {
        if let Some(combat) = &self.state.combat {
            if combat.attackers_to_declare.is_empty() {
                let declared = &combat.attack_targets[combat.already_attacking..];
                let needs_partner = |id| self.has_restriction(id, Restriction::CantAttackAlone);
                match declared {
                    [] if needs_partner(attacker) => return AttackObligation::CantAttack,
                    [(partner, _)] if needs_partner(*partner) => {
                        return AttackObligation::MustAttack
                    }
                    _ => {}
                }
            }
        }
        if !self.has_permitted_attack(attacker) {
            AttackObligation::CantAttack
        } else if (self.must_attack(attacker) || self.last_partner_of_a_required_attacker())
            && self.untaxed_attack_exists()
        {
            AttackObligation::MustAttack
        } else {
            AttackObligation::Free
        }
    }

    /// Whether the creature now asked is the only partner left for one that
    /// both must attack and can't attack alone: staying home would break that
    /// requirement (CR 508.1d, 506.5).
    fn last_partner_of_a_required_attacker(&self) -> bool {
        let Some(combat) = &self.state.combat else {
            return false;
        };
        let [waiting] = combat.attackers_to_declare[..] else {
            return false;
        };
        combat.attack_targets.len() == combat.already_attacking
            && self.has_restriction(waiting, Restriction::CantAttackAlone)
            && self.must_attack(waiting)
            && self.has_permitted_attack(waiting)
    }

    fn has_permitted_attack(&self, attacker: PermanentId) -> bool {
        // The opposing player is always among the declaration targets.
        !self.may_have_restriction(Restriction::CantAttackYou)
            || self
                .declaration_targets(self.active_player())
                .any(|target| self.attack_permitted(attacker, target))
    }

    /// The mana that must be paid for one creature to attack `target`: the
    /// sum of the attack taxes the defending player's permanents impose
    /// (CR 508.1d), `None` when attacking it is free. Planeswalkers and
    /// battles are never taxed by "can't attack you" (CR 506.2).
    pub(crate) fn attack_tax(&self, target: AttackTarget) -> Option<ManaCost> {
        let AttackTarget::Player(defender) = target else {
            return None;
        };
        if !self.may_have_board_feature(BoardFeature::AttackTax) {
            return None;
        }
        let mut total: Option<ManaCost> = None;
        let _ = self.try_for_each_functioning_static(Some(defender), |source, ability| {
            if let StaticAbility::AttackTax { cost, condition } = ability {
                if condition.as_ref().is_none_or(|condition| {
                    self.condition_holds(
                        condition,
                        source.controller,
                        None,
                        Some(source.object),
                        None,
                    )
                }) {
                    total = Some(
                        total
                            .as_ref()
                            .map_or_else(|| cost.clone(), |t| t.plus(cost)),
                    );
                }
            }
            std::ops::ControlFlow::Continue(())
        });
        total
    }

    /// CR 508.1d: a requirement never obliges paying a cost to attack, so
    /// "attacks each combat if able" binds only while a defender can be
    /// attacked for free.
    fn untaxed_attack_exists(&self) -> bool {
        let active = self.active_player();
        !self.may_have_board_feature(BoardFeature::AttackTax)
            || self
                .declaration_targets(active)
                .any(|target| self.attack_tax(target).is_none())
    }

    /// The total attack tax owed by the creatures declared in this
    /// declaration so far (CR 508.1h), `None` when it is free.
    pub(crate) fn declared_attack_tax(&self) -> Option<ManaCost> {
        let combat = self.state.combat.as_ref()?;
        let declared = &combat.attack_targets[combat.already_attacking..];
        if declared.is_empty() || !self.may_have_board_feature(BoardFeature::AttackTax) {
            return None;
        }
        declared
            .iter()
            .filter_map(|&(_, target)| self.attack_tax(target?))
            .reduce(|total, cost| total.plus(&cost))
    }

    /// Whether no "can't attack you" effect bars `attacker` from `target`
    /// (CR 508.1c). Only the player is barred; a planeswalker or battle that
    /// player controls stays attackable (CR 506.3).
    fn attack_permitted(&self, attacker: PermanentId, target: AttackTarget) -> bool {
        let AttackTarget::Player(defender) = target else {
            // "Attacks a player other than you if able": a planeswalker
            // doesn't satisfy it while the player can be attacked without
            // paying an attack cost (CR 508.1d).
            let controller = self.live_permanent(attacker).controller;
            let player = AttackTarget::Player(self.next_player(controller));
            return !self
                .attack_requirement_sources(attacker)
                .any(|source| source == controller)
                || !self.attack_permitted(attacker, player)
                || self.attack_tax(player).is_some();
        };
        if !self.may_have_restriction(Restriction::CantAttackYou) {
            return true;
        }
        let board = self.layer_board();
        let barred = self
            .restriction_sources(&board, attacker, Restriction::CantAttackYou)
            .any(|source| self.live_permanent(source).controller == defender);
        !barred
    }

    /// Whether the active player could still pay every attack tax if
    /// `attacker` also attacked `target` (CR 508.1h). A creature without
    /// vigilance taps as it attacks (CR 508.1f), before costs are paid, so it
    /// can't tap for mana toward the declaration's taxes.
    pub(crate) fn attack_affordable(&self, attacker: PermanentId, target: AttackTarget) -> bool {
        if !self.attack_permitted(attacker, target) {
            return false;
        }
        if !self.may_have_board_feature(BoardFeature::AttackTax) {
            return true;
        }
        let owed = match (self.declared_attack_tax(), self.attack_tax(target)) {
            (Some(declared), Some(tax)) => declared.plus(&tax),
            (Some(cost), None) | (None, Some(cost)) => cost,
            (None, None) => return true,
        };
        let player = self.live_permanent(attacker).controller;
        let taps = !self
            .characteristics(attacker)
            .keywords
            .has(Keyword::Vigilance);
        let permissions =
            crate::flow::payment::CostPermissionContext::from_help(Default::default())
                .with_reserved_tap(taps.then_some(attacker));
        self.payable_with_help(player, &self.pooled_mana(player), &owed, permissions)
    }

    /// A tax can make a required future attack or a lone attacker's partner
    /// unpayable. Test the remaining declaration on a fork before allowing
    /// a choice that could leave no legal way to finish.
    pub(super) fn attack_completion(
        &self,
        attacker: PermanentId,
        target: Option<AttackTarget>,
    ) -> Option<AttackCompletion> {
        if self.attack_needs_completion(attacker, target) {
            self.fork_unobserved()
                .complete_attack_declaration(attacker, target)
        } else {
            Some(AttackCompletion::new())
        }
    }

    fn attack_needs_completion(&self, attacker: PermanentId, target: Option<AttackTarget>) -> bool {
        let Some(combat) = &self.state.combat else {
            return false;
        };
        if combat.attackers_to_declare.is_empty()
            || !self.may_have_board_feature(BoardFeature::AttackTax)
        {
            return false;
        }
        let declared = &combat.attack_targets[combat.already_attacking..];
        let lone = match (declared, target) {
            ([], Some(_)) => Some(attacker),
            ([(partner, _)], None) => Some(*partner),
            _ => None,
        };
        let needs_partner =
            lone.is_some_and(|id| self.has_restriction(id, Restriction::CantAttackAlone));
        let opponent = AttackTarget::Player(self.non_active_player());
        let owes_tax = target == Some(opponent)
            || declared.iter().any(|&(_, target)| target == Some(opponent));
        let needs_untaxed_attack = owes_tax
            && combat
                .attackers_to_declare
                .iter()
                .any(|&id| self.must_attack(id))
            && self.untaxed_attack_exists();
        (needs_partner || needs_untaxed_attack) && self.attack_tax(opponent).is_some()
    }

    // Each candidate already meets its obligation and can pay at this prefix.
    // Keep the prefix for alternatives; advance the final (often only) choice in place.
    fn complete_attack_declaration(
        &mut self,
        mut attacker: PermanentId,
        mut target: Option<AttackTarget>,
    ) -> Option<AttackCompletion> {
        let mut prefix = AttackCompletion::new();
        loop {
            prefix.push_back((attacker, target));
            if let Some(defender) = target {
                if !self.permanent_can_attack(attacker) {
                    return None;
                }
                self.record_attacker(attacker, defender);
            } else {
                self.state
                    .decline_declarer(DeclarationKind::Attackers, attacker);
            }
            let next = self
                .state
                .next_declarer(DeclarationKind::Attackers)
                .expect("attack_needs_completion requires a remaining attacker");
            let obligation = self.attack_obligation(next);
            let targets = self
                .declaration_targets(self.active_player())
                .filter(|&defender| {
                    obligation != AttackObligation::CantAttack
                        && self.attack_affordable(next, defender)
                });
            let mut choices = (obligation != AttackObligation::MustAttack)
                .then_some(None)
                .into_iter()
                .chain(targets.map(Some));
            let mut choice = choices.next()?;
            for alternative in choices {
                if let Some(mut suffix) = self.attack_completion(next, choice) {
                    prefix.append(&mut suffix);
                    return Some(prefix);
                }
                choice = alternative;
            }
            if !self.attack_needs_completion(next, choice) {
                return Some(prefix);
            }
            attacker = next;
            target = choice;
        }
    }

    /// CR 508.1h: once every creature has answered, the active player pays
    /// the declaration's total attack tax through the resolution payment.
    /// Each declaration was offered only while the total stayed payable, so
    /// the payment can't be declined.
    pub(crate) fn charge_attack_tax(&mut self, active: PlayerId) -> bool {
        let Some(owed) = self.declared_attack_tax() else {
            return false;
        };
        self.state.mark_attack_tax_charged();
        let mut payment = crate::flow::payment::PaymentProgress::new(
            active,
            vec![crate::flow::payment::CostComponent::mana(owed)],
            Vec::new(),
            Vec::new(),
        );
        payment.committed = true;
        let mut frame = EffectFrame::new(active, Vec::new());
        frame.completion = FrameCompletion::Continue;
        *self.state.suspended_decision_mut() = Some(SuspendedResolution {
            frame,
            decision: payment.decision(),
        });
        true
    }

    pub(crate) fn declare_attacker(
        &mut self,
        permanent_id: PermanentId,
        attack: Option<AttackTarget>,
    ) -> Result<(), AgentError> {
        let obligation = self.attack_obligation(permanent_id);
        let Some(target) = attack else {
            if obligation == AttackObligation::MustAttack && self.permanent_can_attack(permanent_id)
            {
                return Err(AgentError(
                    "creature must attack to obey the attack requirements".to_string(),
                ));
            }
            self.state
                .decline_declarer(DeclarationKind::Attackers, permanent_id);
            return Ok(());
        };

        if self.state.permanents[permanent_id].is_none() {
            return Err(AgentError("attacker permanent not found".to_string()));
        }
        if !self.permanent_can_attack(permanent_id) {
            return Err(AgentError("permanent cannot attack".to_string()));
        }
        if obligation == AttackObligation::CantAttack {
            return Err(AgentError("creature can't attack alone".to_string()));
        }
        if !self.attack_affordable(permanent_id, target) {
            return Err(AgentError("can't pay the cost to attack".to_string()));
        }
        self.record_attacker(permanent_id, target);
        Ok(())
    }

    fn record_attacker(&mut self, permanent_id: PermanentId, target: AttackTarget) {
        let has_vigilance = self
            .characteristics(permanent_id)
            .keywords
            .has(Keyword::Vigilance);
        if let Some(permanent) = self.state.permanents[permanent_id].as_mut() {
            permanent.attacking = true;
        }
        if !has_vigilance {
            // CR 508.1f — Attackers without vigilance become tapped, which
            // fires "becomes tapped" triggers.
            self.tap_in_batch(permanent_id, false);
        }
        if let Some(combat) = self.state.combat.as_mut() {
            combat.attack_targets.push((permanent_id, Some(target)));
            combat.attacker_to_blockers.entry(permanent_id).or_default();
            if let Some(exposure) = self.exposure_mut() {
                exposure.combat.attackers.push(permanent_id);
            }
        }
    }

    pub(crate) fn declare_blocker(
        &mut self,
        blocker: PermanentId,
        attacker: Option<PermanentId>,
    ) -> Result<(), AgentError> {
        if let Some(attacker_id) = attacker {
            if !self.blocker_can_block_attacker(&self.layer_board(), blocker, attacker_id) {
                return Err(AgentError(
                    "block declaration is illegal for this attacker/blocker pair".to_string(),
                ));
            }
            if let Some(combat) = self.state.combat.as_mut() {
                combat.assign_blocker(blocker, attacker_id);
                if let Some(exposure) = self.exposure_mut() {
                    exposure.combat.blocks.push((blocker, attacker_id));
                }
            }
        } else {
            self.state
                .decline_declarer(DeclarationKind::Blockers, blocker);
        }
        Ok(())
    }

    fn combat_after_block_declaration(&self) -> Option<&CombatState> {
        let turn = &self.state.turn;
        match turn.current_step_kind() {
            StepKind::DeclareBlockers if !turn.turn_based_actions_complete => None,
            StepKind::DeclareBlockers | StepKind::CombatDamage | StepKind::EndOfCombat => {
                self.state.combat.as_deref()
            }
            _ => None,
        }
    }

    fn defending_player_of(&self, attacker: PermanentId) -> Option<PlayerId> {
        let defender = self.combat_after_block_declaration()?.defender(attacker)?;
        if !self.still_in_combat(attacker) {
            return None;
        }
        match defender {
            AttackTarget::Player(player) => Some(player),
            AttackTarget::Permanent(object) if self.is_valid_permanent_defender(object) => {
                self.source_controller(object)
            }
            AttackTarget::Permanent(_) => None,
        }
    }

    fn assign_effect_blocker(
        &mut self,
        blocker: PermanentId,
        attacker: PermanentId,
        status: BlockerStatus,
    ) -> Option<BlockAssignment> {
        let defender = self.defending_player_of(attacker)?;
        let permanent = self.state.permanents.get(blocker.0)?.as_ref()?;
        if permanent.controller != defender
            || self.is_phased_out(blocker)
            || !self.with_layer_view(blocker, |view| {
                view.is_creature() && !view.types.is_battle()
            })
        {
            return None;
        }
        let combat = self.state.combat.as_mut()?;
        Some(BlockAssignment {
            attacker,
            became_blocked: combat.assign_blocker(blocker, attacker),
            blocker: Some((blocker, status)),
        })
    }

    /// Make a battlefield creature block after the blocker declaration (CR 509.3a–d).
    /// Returns whether it began blocking this attacker.
    /// A creature can block at most one attacker that is still in combat.
    pub fn make_creature_block(&mut self, blocker: PermanentId, attacker: PermanentId) -> bool {
        let Some(combat) = self.state.combat.as_ref() else {
            return false;
        };
        if self.attacker_blocked_by(blocker).is_some() {
            return false;
        }
        let status = if combat.is_blocking(blocker) {
            BlockerStatus::AlreadyBlocking
        } else {
            BlockerStatus::NewlyBlocking
        };
        let Some(assignment) = self.assign_effect_blocker(blocker, attacker, status) else {
            return false;
        };
        self.emit_trigger_event(GameEvent::BlocksAssigned(vec![assignment]));
        self.process_game_events();
        true
    }

    /// Make an attacker become blocked without adding a blocker (CR 509.3c).
    pub fn make_attacker_blocked(&mut self, attacker: PermanentId) -> bool {
        let Some(combat) = self.combat_after_block_declaration() else {
            return false;
        };
        if !combat.attackers().any(|id| id == attacker) || !self.still_in_combat(attacker) {
            return false;
        }
        if !self
            .state
            .combat
            .as_mut()
            .expect("attacking")
            .mark_blocked(attacker)
        {
            return false;
        }
        self.emit_trigger_event(GameEvent::BlocksAssigned(vec![BlockAssignment {
            attacker,
            became_blocked: true,
            blocker: None,
        }]));
        self.process_game_events();
        true
    }

    pub(super) fn record_entering_blockers(&mut self, entries: Vec<(ObjectId, ObjectId)>) {
        let assignments: Vec<_> = entries
            .into_iter()
            .filter_map(|(attacker, entrant)| {
                let attacker = self.state.permanent_of(attacker)?;
                let blocker = self.state.permanent_of(entrant)?;
                self.assign_effect_blocker(blocker, attacker, BlockerStatus::EnteredBlocking)
            })
            .collect();
        if !assignments.is_empty() {
            self.emit_trigger_event(GameEvent::BlocksAssigned(assignments));
        }
    }

    pub(super) fn first_strikers(&self) -> impl Iterator<Item = PermanentId> + '_ {
        self.state
            .combat
            .iter()
            .flat_map(|combat| {
                combat
                    .attackers()
                    .chain(combat.attacker_to_blockers.values().flatten().copied())
            })
            .filter(|id| {
                self.still_in_combat(*id)
                    && self.creature_deals_damage_in_pass(*id, CombatDamagePass::FirstStrike)
            })
    }

    pub(crate) fn resolve_combat_damage(&mut self) {
        let Some(combat) = &self.state.combat else {
            return;
        };
        let pass = if combat.regular_damage_step {
            CombatDamagePass::NormalWithFirstStrike
        } else {
            let first_strikers: Vec<_> = self.first_strikers().collect();
            if first_strikers.is_empty() {
                CombatDamagePass::Normal
            } else {
                self.state.set_first_strikers(first_strikers);
                CombatDamagePass::FirstStrike
            }
        };
        let mut frame = EffectFrame::new(self.active_player(), Vec::new());
        frame.completion = FrameCompletion::Continue;
        self.assign_combat_damage(frame, pass, Vec::new());
    }

    pub(crate) fn assign_combat_damage(
        &mut self,
        mut frame: EffectFrame,
        pass: CombatDamagePass,
        assigned: Vec<i32>,
    ) {
        let mut events = Vec::new();
        let result = self.visit_combat_damage(pass, &assigned, |source, target, amount| {
            events.push(ProposedEvent::Damage {
                source: Some(source),
                target,
                amount,
                combat: true,
            });
        });
        match result {
            None => {
                frame.batch = Some(self.event_batch(EventBinding::Combat, events));
                self.run_frame(frame);
            }
            Some(split) => {
                *self.state.suspended_decision_mut() = Some(SuspendedResolution {
                    frame,
                    decision: Decision::AssignCombatDamage {
                        player: self.active_player(),
                        attacker: split.attacker,
                        blocker: split.blocker,
                        minimum: split.minimum,
                        remaining: split.remaining,
                        last: split.last,
                        pass,
                        assigned,
                    },
                });
            }
        }
    }

    /// Whether a creature recorded in combat still takes part: one that
    /// left the battlefield or phased out is removed from combat, and an
    /// attacker it blocked stays blocked (CR 506.4).
    pub(crate) fn still_in_combat(&self, permanent_id: PermanentId) -> bool {
        self.state.permanents[permanent_id].is_some() && !self.is_phased_out(permanent_id)
    }

    /// The attacker this creature blocks, if the attacker is still in combat.
    pub(crate) fn attacker_blocked_by(&self, blocker: PermanentId) -> Option<PermanentId> {
        self.state
            .combat
            .as_ref()?
            .attacker_to_blockers
            .iter()
            .find_map(|(&attacker, blockers)| {
                (blockers.contains(&blocker) && self.still_in_combat(attacker)).then_some(attacker)
            })
    }

    fn is_valid_permanent_defender(&self, object: crate::state::game_object::ObjectId) -> bool {
        self.state.permanent_of(object).is_some_and(|id| {
            self.still_in_combat(id)
                && self.characteristics(id).types.is_planeswalker()
                && self.state.permanents[id].as_ref().unwrap().controller
                    == self.non_active_player()
        })
    }

    pub(crate) fn remove_invalid_defenders(&mut self) {
        let Some(combat) = &self.state.combat else {
            return;
        };
        let mut removed = Vec::new();
        for &(_, target) in &combat.attack_targets {
            if let Some(AttackTarget::Permanent(object)) = target {
                if !self.is_valid_permanent_defender(object) {
                    removed.push(object);
                }
            }
        }
        if removed.is_empty() {
            return;
        }
        // Only borrow tracked state mutably when a defender actually leaves so
        // no-op checks preserve layer caches.
        let combat = self.state.combat.as_mut().expect("checked above");
        for object in removed {
            combat.remove_defender(object);
        }
    }

    /// Visit the assignments already determined for this damage step, stopping at
    /// the first unanswered split. Only discretionary splits consume a choice.
    /// Scene reads the same source, recipient and amount that CR 510.2 will deal.
    pub(crate) fn visit_combat_damage(
        &self,
        pass: CombatDamagePass,
        assignments: &[i32],
        mut assign: impl FnMut(ObjectId, ProposedDamageTarget, i32),
    ) -> Option<CombatDamageSplit> {
        let combat = self.state.combat.as_ref().expect("combat damage step");
        let board = self.layer_board();
        let mut choices = assignments.iter().copied();

        for attacker_id in combat.attackers() {
            let defender = match combat.defender(attacker_id) {
                Some(AttackTarget::Player(player)) => Some(ProposedDamageTarget::Player(player)),
                Some(AttackTarget::Permanent(object))
                    if self.is_valid_permanent_defender(object) =>
                {
                    Some(ProposedDamageTarget::Object(object))
                }
                _ => None,
            };
            if !self.still_in_combat(attacker_id) {
                continue;
            }
            let attacker_ref = self.live_permanent(attacker_id).object;
            let attacker_deals = self.creature_deals_damage_in_pass(attacker_id, pass);

            let attacker_damage = self.combat_damage_amount(attacker_id, board.view(attacker_id));
            let attacker_keywords = board.view(attacker_id).keywords;
            let attacker_has_trample = attacker_keywords.has(Keyword::Trample);
            let attacker_has_deathtouch = attacker_keywords.has(Keyword::Deathtouch);

            let declared_blockers = combat
                .attacker_to_blockers
                .get(&attacker_id)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let blockers: Vec<PermanentId> = declared_blockers
                .iter()
                .copied()
                .filter(|blocker_id| self.still_in_combat(*blocker_id))
                .collect();

            for blocker_id in &blockers {
                let blocker_ref = self.live_permanent(*blocker_id).object;
                if !self.creature_deals_damage_in_pass(*blocker_id, pass) {
                    continue;
                }
                let blocker_damage =
                    self.combat_damage_amount(*blocker_id, board.view(*blocker_id));
                assign(
                    blocker_ref,
                    ProposedDamageTarget::Object(attacker_ref),
                    blocker_damage,
                );
            }

            if !attacker_deals {
                continue;
            }
            let mut remaining_damage = attacker_damage;
            let mut can_trample = attacker_has_trample && defender.is_some();
            for (index, &blocker_id) in blockers.iter().enumerate() {
                if remaining_damage <= 0 {
                    break;
                }
                let Some(blocker) = self.state.permanents[blocker_id].as_ref() else {
                    continue;
                };
                let blocker_toughness = self.characteristics(blocker_id).toughness;
                let needed_damage = (blocker_toughness - blocker.damage).max(0);
                let lethal = if needed_damage == 0 {
                    0
                } else if attacker_has_deathtouch {
                    1
                } else {
                    needed_damage
                };
                // CR 510.1c and 702.19b: damage can be divided freely among
                // blockers. Only assigning damage to the defender requires lethal.
                let last = index + 1 == blockers.len();
                let minimum = if !last {
                    0
                } else if can_trample {
                    lethal.min(remaining_damage)
                } else {
                    remaining_damage
                };
                let assigned = if minimum == remaining_damage {
                    minimum
                } else if let Some(amount) = choices.next() {
                    amount
                } else {
                    return Some(CombatDamageSplit {
                        attacker: attacker_ref,
                        blocker: blocker.object,
                        minimum,
                        remaining: remaining_damage,
                        last,
                    });
                };
                can_trample &= assigned >= lethal;
                assign(
                    attacker_ref,
                    ProposedDamageTarget::Object(blocker.object),
                    assigned,
                );
                remaining_damage -= assigned;
            }

            if let Some(target) = defender.filter(|_| {
                !combat.is_blocked(attacker_id) || (can_trample && remaining_damage > 0)
            }) {
                assign(attacker_ref, target, remaining_damage);
            }
        }
        None
    }

    fn creature_deals_damage_in_pass(
        &self,
        permanent_id: PermanentId,
        pass: CombatDamagePass,
    ) -> bool {
        let keywords = self.characteristics(permanent_id).keywords;
        let has_first = keywords.has(Keyword::FirstStrike);
        let has_double = keywords.has(Keyword::DoubleStrike);
        match pass {
            CombatDamagePass::FirstStrike => has_first || has_double,
            CombatDamagePass::NormalWithFirstStrike => {
                has_double
                    || !self
                        .state
                        .combat
                        .as_ref()
                        .unwrap()
                        .first_strikers
                        .contains(&permanent_id)
            }
            CombatDamagePass::Normal => true,
        }
    }

    pub(crate) fn eligible_attackers(&self, player: PlayerId) -> Vec<PermanentId> {
        if !self.player_can_attack(player) {
            return Vec::new();
        }
        self.iter_battlefield_permanents(player)
            .filter(|&id| self.creature_can_attack(id))
            .collect()
    }

    fn player_can_attack(&self, player: PlayerId) -> bool {
        !self.player_has(
            player,
            &crate::state::effect::Modification::Restriction(Restriction::CantAttack),
        )
    }

    fn permanent_can_attack(&self, id: PermanentId) -> bool {
        self.state.permanents[id].as_ref().is_some_and(|permanent| {
            self.creature_can_attack(id) && self.player_can_attack(permanent.controller)
        })
    }

    /// Whether a permanent can be declared as an attacker (CR 508.1a):
    /// a creature that can tap, without defender unless an effect lets it
    /// attack as though it didn't have defender (Platypus-Bear).
    fn creature_can_attack(&self, permanent_id: PermanentId) -> bool {
        let Some(permanent) = self.state.permanents[permanent_id].as_ref() else {
            return false;
        };
        let view = self.characteristics(permanent_id);
        let defender_applies = view.keywords.has(Keyword::Defender)
            && !self.attacks_despite_defender(permanent_id, &view, permanent.controller);
        view.is_creature()
            && self.permanent_can_tap(permanent_id)
            && !defender_applies
            && !self.has_restriction(permanent_id, Restriction::CantAttackOrBlock)
            && !self.has_restriction(permanent_id, Restriction::CantAttack)
            && self
                .state
                .turn
                .combat_attackers
                .as_ref()
                .is_none_or(|attackers| {
                    self.permanent_matches_predicate(permanent_id, attackers, Asker::SourceNotKept)
                })
    }

    pub(crate) fn eligible_blockers(&self, player: PlayerId) -> Vec<PermanentId> {
        let board = self.layer_board();
        self.iter_battlefield_permanents(player)
            .filter(|&permanent_id| self.can_block(&board, permanent_id))
            .collect()
    }

    /// Whether the permanent may be declared as a blocker at all (CR
    /// 509.1a-b): an untapped creature that no prohibition keeps from
    /// blocking every attacker. Pairwise restrictions are
    /// [`Self::blocker_can_block_attacker`]'s.
    fn can_block(&self, board: &LayerBoard, id: PermanentId) -> bool {
        let Some(permanent) = self.state.permanents[id].as_ref() else {
            return false;
        };
        let view = board.view(id);
        !permanent.tapped
            && view.is_creature()
            && !self.has_restriction_on(board, id, Restriction::CantAttackOrBlock)
            && !self.has_restriction_on(board, id, Restriction::CantBlock)
            // CR 702.147a.
            && !view.keywords.has(Keyword::Decayed)
    }

    pub(super) fn blocker_can_block_attacker(
        &self,
        board: &LayerBoard,
        blocker_id: PermanentId,
        attacker_id: PermanentId,
    ) -> bool {
        let Some(attacker) = self.state.permanents[attacker_id].as_ref() else {
            return false;
        };
        if !self.can_block(board, blocker_id) {
            return false;
        }
        let blocker_view = board.view(blocker_id);
        let attacker_view = board.view(attacker_id);
        let blocker_source = super::resolution::TargetingSource::layered(
            self.live_permanent(blocker_id).controller,
            blocker_view,
        );

        if blocker_view.static_abilities.iter().any(|ability| {
            matches!(ability, StaticAbility::BlockRestriction(restriction)
                if self.restriction_forbids_block(restriction, blocker_id, attacker_id, blocker_id))
        }) {
            return false;
        }
        if attacker_view
            .static_abilities
            .iter()
            .any(|ability| match ability {
                StaticAbility::BlockRestriction(restriction) => self.restriction_forbids_block(
                    restriction,
                    attacker_id,
                    attacker_id,
                    blocker_id,
                ),
                _ => blocker_source.is_warded_off_by(ability, attacker.controller),
            })
        {
            return false;
        }
        if self
            .restriction_sources(board, blocker_id, Restriction::CantBlockYourCreatures)
            .any(|source| self.live_permanent(source).controller == attacker.controller)
        {
            return false;
        }
        if self.effect_forbids_block(attacker_id, blocker_id) {
            return false;
        }
        if self.has_restriction_on(board, attacker_id, Restriction::CantBeBlocked) {
            return false;
        }
        // Blockers are declared one at a time; a second blocker is refused.
        if self
            .restriction_sources(board, attacker_id, Restriction::CantBeBlockedByMoreThanOne)
            .next()
            .is_some()
            && self
                .state
                .combat
                .as_ref()
                .and_then(|combat| combat.attacker_to_blockers.get(&attacker_id))
                .is_some_and(|blockers| blockers.iter().any(|&other| other != blocker_id))
        {
            return false;
        }

        let attacker_keywords = attacker_view.keywords;
        let blocker_keywords = blocker_view.keywords;
        if attacker_keywords.has(Keyword::Flying)
            && !(blocker_keywords.has(Keyword::Flying) || blocker_keywords.has(Keyword::Reach))
        {
            return false;
        }
        // CR 702.28b: shadow blocks and is blocked only across shadow.
        if attacker_keywords.has(Keyword::Shadow) != blocker_keywords.has(Keyword::Shadow) {
            return false;
        }
        // CR 702.36b.
        if attacker_keywords.has(Keyword::Fear)
            && !(blocker_view.types.is_artifact()
                || blocker_view.colors.contains(&managym_state::mana::Color::Black))
        {
            return false;
        }
        // CR 702.14c: the defending player controls a matching land.
        let defender = self.live_permanent(blocker_id).controller;
        for ability in attacker_view.static_abilities.iter() {
            let StaticAbility::Landwalk(quality) = ability else {
                continue;
            };
            if self.iter_battlefield_permanents(defender).any(|land| {
                board.view(land).types.is_land()
                    && self.permanent_matches_predicate_on_board(
                        land,
                        quality,
                        Asker::Rules,
                        board,
                    )
            }) {
                return false;
            }
        }

        true
    }
}
