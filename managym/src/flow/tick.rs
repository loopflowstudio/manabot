// tick.rs
// Game loop: step, tick, turn_tick, tick_priority, and turn-based actions.

use super::history_reads::PlayerHistoryFact;
use crate::{
    agent::action::{Action, ActionSpace, ActionSpaceKind, AgentError},
    flow::{
        combat::DeclarationKind,
        combat_actions::{AttackCompletion, AttackObligation},
        decision::{EffectFrame, FrameCompletion},
        event::{BlockAssignment, BlockerStatus, GameEvent},
        game::{Game, GameOutcome},
        priority::LoopSample,
        proposed_event::EventBinding,
        turn::{PhaseKind, StepKind, TurnSkips, TurnState, PHASE_STEPS},
    },
    state::{
        ability::TurnStep,
        card::Skipped,
        game_object::{PermanentId, PlayerId},
        permanent::CounterKind,
        zone::ZoneType,
    },
};
use std::sync::Arc;

impl Game {
    pub fn step(&mut self, action: usize) -> Result<bool, AgentError> {
        if self.is_game_over() {
            return Err(AgentError("game is over".to_string()));
        }
        let decision = self
            .published_decision
            .take()
            .ok_or_else(|| AgentError("no active action space".to_string()))?;

        if action >= decision.space.actions.len() {
            let len = decision.space.actions.len();
            self.published_decision = Some(decision);
            return Err(AgentError(format!(
                "Action index {action} out of bounds: {len}"
            )));
        }

        if let Err(error) = self.execute_published_choice(&decision.space, action) {
            self.published_decision = Some(decision);
            return Err(error);
        }
        self.finish_published_choice(decision.space.player, action)
    }

    /// Commit evidence only if the selected rules action executes successfully.
    pub(crate) fn execute_published_choice(
        &mut self,
        space: &ActionSpace,
        index: usize,
    ) -> Result<(), AgentError> {
        let action = &space.actions[index];
        let pending_memory = crate::agent::decision_memory::capture(self, space, action);
        let exposure = self.exposure_choice(space, index);
        self.execute_action(action)?;
        crate::agent::decision_memory::commit(self, pending_memory);
        if let Some(choice) = exposure {
            self.commit_capture_choice(choice);
        }
        Ok(())
    }

    /// Record a published choice after rules execution reaches the next boundary.
    pub(crate) fn finish_published_choice(
        &mut self,
        actor: Option<PlayerId>,
        selected: usize,
    ) -> Result<bool, AgentError> {
        let done = self.finish_action_step()?;
        if let Some(choices) = &mut self.committed_choices {
            Arc::make_mut(choices).push((actor.expect("published chooser").0, selected));
        }
        Ok(done)
    }

    /// Finish one externally committed action after its complete declaration
    /// has been applied. Structured commands reuse this boundary so an atomic
    /// cast-plus-target has the same SBA, priority, tracking, and consistency
    /// behavior as the legacy positional path.
    pub(crate) fn finish_action_step(&mut self) -> Result<bool, AgentError> {
        self.state.require_sba_check();

        let game_over = self.tick()?;
        self.assert_stack_consistent();

        Ok(game_over)
    }

    /// Fold indistinguishable object offers and publish the resulting external
    /// decision, invalidating commands decoded from earlier offer sets.
    pub(crate) fn publish_action_space(&mut self, action_space: ActionSpace) {
        let (action_space, aliases) = self.fold_action_space(action_space);
        self.publish_folded_action_space(action_space, aliases);
    }

    /// Publish an already-folded external decision with its alias pairs.
    /// Overwrites aliases on every call and clears them at game over.
    pub(crate) fn publish_folded_action_space(
        &mut self,
        mut action_space: ActionSpace,
        aliases: crate::flow::interchangeable::ActionAliases,
    ) {
        self.assert_library_knowledge();
        self.decision_epoch = self
            .decision_epoch
            .checked_add(1)
            .expect("decision epoch exhausted");
        action_space.player = action_space
            .actions
            .first()
            .map(|action| action.player())
            .map(|player| self.decision_controller(player));
        self.remember_player_information(self.state.suspended_decision.is_some());
        let aliases = if action_space.kind == ActionSpaceKind::GameOver {
            None
        } else {
            aliases
        };
        self.published_decision = Some(Arc::new(crate::flow::game::PublishedDecision {
            space: action_space,
            aliases,
        }));
    }

    pub fn play(&mut self) -> Result<(), AgentError> {
        while !self.is_game_over() {
            self.step(0)?;
        }
        Ok(())
    }

    pub fn drain_events(&mut self) -> Vec<GameEvent> {
        self.state.events_mut().take()
    }

    pub(crate) fn tick(&mut self) -> Result<bool, AgentError> {
        let mut completion = AttackCompletion::new();
        loop {
            let action_space = self
                .opening_actions()
                .or_else(|| self.turn_tick(&mut completion));
            if self.is_game_over() {
                self.finish_combat_capture();
                self.publish_folded_action_space(ActionSpace::game_over(), None);
                return Ok(true);
            }

            if let Some(space) = action_space {
                debug_assert!(
                    space.kind != ActionSpaceKind::Priority || !self.has_instruction_reveals(),
                    "a library reveal outlived its instruction"
                );
                let (space, aliases) = self.fold_action_space(space);
                if space.actions.is_empty() {
                    return Err(AgentError(format!(
                        "empty non-terminal action space: {:?}",
                        space.kind
                    )));
                }
                if let Some(action) = self.automatic_payment_action(&space)? {
                    completion.clear();
                    self.execute_action(&action)?;
                    self.skip_trivial_count += 1;
                    continue;
                }
                if !self.skip_trivial || space.actions.len() > 1 {
                    if space.kind != ActionSpaceKind::Priority && space.actions.len() > 1 {
                        // A player chooses: the chain is no longer mandatory.
                        self.state.clear_loop_watch();
                    }
                    self.publish_folded_action_space(space, aliases);
                    return Ok(false);
                }
                let action = &space.actions[0];
                // Only consecutive declarations along the verified path share its proof.
                match action {
                    Action::DeclareAttacker {
                        permanent, attack, ..
                    } if completion.front() == Some(&(*permanent, *attack)) => {
                        completion.pop_front();
                    }
                    _ => completion.clear(),
                }
                self.execute_action(action)?;
                self.skip_trivial_count += 1;
            } else {
                completion.clear();
            }
        }
    }

    pub(crate) fn visible_step(&self) -> StepKind {
        let step = self.state.turn.current_step_kind();
        if step == StepKind::CombatDamage
            && self
                .state
                .combat
                .as_ref()
                .is_some_and(|c| c.in_first_strike_damage_step())
        {
            StepKind::FirstStrikeCombatDamage
        } else {
            step
        }
    }

    /// The step the players enter if everyone passes on an empty stack.
    #[cfg(any(feature = "python", test))]
    pub(crate) fn step_after_passes(&self) -> StepKind {
        let turn = &self.state.turn;
        if turn.cleanup_priority {
            return StepKind::Cleanup;
        }
        if self.visible_step() == StepKind::FirstStrikeCombatDamage {
            return StepKind::CombatDamage;
        }
        let mut position = turn.next_step_position();
        while let Some(step) = self.skipped_step(position) {
            position = super::turn::position_after(position.0, step);
        }
        match PHASE_STEPS[position.0][position.1] {
            StepKind::CombatDamage if self.first_strikers().next().is_some() => {
                StepKind::FirstStrikeCombatDamage
            }
            next => next,
        }
    }

    fn turn_tick(&mut self, completion: &mut AttackCompletion) -> Option<ActionSpace> {
        let step = self.state.turn.current_step_kind();

        if !self.state.turn.step_initialized {
            self.on_step_start(step);
            self.state.set_step_initialized(true);
            self.state.set_turn_based_actions_complete(false);
            self.refresh_visible_cards();
        }

        if let Some(space) = self.suspended_decision_action_space() {
            return Some(space);
        }

        if !self.state.turn.turn_based_actions_complete {
            if let Some(space) = self.perform_turn_based_actions(step, completion) {
                return Some(space);
            }
            self.state.set_turn_based_actions_complete(true);
            if let Some(space) = self.suspended_decision_action_space() {
                return Some(space);
            }
        }

        if step != StepKind::Untap {
            if let Some(space) = self.tick_priority(step) {
                return Some(space);
            }
            if !self.state.turn.step_initialized || self.is_game_over() {
                return None;
            }
        }

        self.on_step_end(step);
        // Read before writing: a mutable borrow of `state` advances every
        // derived-cache revision, and most damage steps have no second pass.
        if self.visible_step() == StepKind::FirstStrikeCombatDamage {
            self.state.begin_regular_damage_step();
            return None;
        }
        if self.state.turn.cleanup_priority {
            // CR 514.3a: repeat cleanup after its priority round finishes.
            self.state.repeat_cleanup_step();
        } else {
            self.advance_to_next_step();
        }

        None
    }

    /// CR 725.1d: leaving a combat step early also ends its combat phase.
    pub(crate) fn end_step_for_cleanup(&mut self) {
        let step = if self.state.turn.current_phase_kind() == PhaseKind::Combat {
            StepKind::EndOfCombat
        } else {
            self.state.turn.current_step_kind()
        };
        self.on_step_end(step);
        self.state.start_cleanup();
    }

    /// A skipped step has no turn-based actions, triggers or priority.
    fn advance_to_next_step(&mut self) {
        let mut step = self.state.turn.current_step;
        loop {
            self.advance_step_past_skipped_turns(step);
            let turn = &self.state.turn;
            let Some(skipped) = self.skipped_step((turn.current_phase, turn.current_step)) else {
                if !turn.player_controls.is_empty() {
                    self.state.start_control_interval();
                }
                return;
            };
            self.remember_player_information(false);
            step = skipped;
        }
    }

    /// Advance from `step`, spending the records of any turn that passes
    /// over (CR 614.10a).
    fn advance_step_past_skipped_turns(&mut self, step: usize) {
        let seats = [PlayerId(0), PlayerId(1)];
        let owed = if self.state.effects.has_replacement() {
            seats.map(|player| self.turn_skip_records(player))
        } else {
            [0; 2]
        };
        let mut skips = TurnSkips {
            extra_turns: if self.state.turn.extra_turns.is_empty() {
                [false; 2]
            } else {
                seats.map(|player| self.skips(player, Skipped::ExtraTurn))
            },
            next_turns: owed,
        };
        self.state.advance_step_from(step, &mut skips);
        for player in seats {
            let spent = owed[player.0] - skips.next_turns[player.0];
            self.spend_turn_skips(player, spent);
        }
    }

    /// Return the step of this phase to advance from when a replacement
    /// effect (CR 614.10) or an empty combat (CR 508.8) skips the step.
    /// Skipping the combat phase passes over all of its steps (CR 500.11).
    fn skipped_step(&self, (phase, step): (usize, usize)) -> Option<usize> {
        let active = self.active_player();
        let kind = PHASE_STEPS[phase][step];
        if matches!(kind, StepKind::DeclareBlockers | StepKind::CombatDamage)
            && self
                .state
                .combat
                .as_ref()
                .is_none_or(|c| !c.had_attackers())
        {
            return Some(step);
        }
        let turn_step = super::triggers::turn_step(kind)?;
        if turn_step == TurnStep::Combat && self.skips(active, Skipped::CombatPhases) {
            return Some(PHASE_STEPS[phase].len() - 1);
        }
        self.skips(active, Skipped::Step(turn_step)).then_some(step)
    }

    /// Give the active player priority with no passes yet in the round, as
    /// at a step's start and after resolution (CR 117.3a–b).
    pub(crate) fn restart_priority_round(&mut self) {
        let active = self.active_player();
        self.state.priority_mut().start_round(active);
    }

    pub(super) fn pass_priority(&mut self, player: PlayerId) {
        self.record_public_pass(player);
        let next = self.next_player(player);
        self.state.priority_mut().on_pass(next);
    }

    fn on_step_start(&mut self, step: StepKind) {
        self.restart_priority_round();
        self.state.priority_mut().clear_loop_watch();
        if step == StepKind::Untap {
            let player = self.active_player();
            if let Some(exposure) = self.exposure_mut() {
                exposure.mana_turns[player.0].push(Default::default());
            }
            let event = GameEvent::TurnStarted {
                player,
                turn_number: self.state.turn.turn_number,
            };
            self.state.events_mut().push(event.clone());
            self.emit_observation_event(event);
            // What an extra turn's creator arranged "during that turn" starts
            // with it (CR 500.7), before anything in the turn can happen.
            if let Some(turn) = self.state.take_turn_beginning() {
                let mut frame = EffectFrame::new(turn.player, turn.during);
                frame.source_identity = turn.source;
                frame.completion = FrameCompletion::Continue;
                self.run_frame(frame);
            }
        }
        // CR 500.11: only steps that begin count; skipped ones never do.
        let active = self.active_player();
        match step {
            StepKind::BeginningOfCombat => {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(active, PlayerHistoryFact::CombatPhases)
                        .combat_phases,
                    1,
                );
            }
            StepKind::End => {
                super::turn::saturating_bump(
                    &mut self
                        .state
                        .record_player(active, PlayerHistoryFact::EndSteps)
                        .end_steps,
                    1,
                );
                self.expire_end_step_cast_grants(active);
            }
            _ => {}
        }
        // Emitted (not just logged) so step-based triggers such as
        // "at the beginning of your upkeep" can see it.
        self.emit(GameEvent::StepStarted { step });
        if step == StepKind::Upkeep {
            self.queue_suspend_upkeep();
        }
        match step {
            StepKind::BeginningOfCombat => {
                // CR 507.1 — Beginning of combat creates/refreshes combat state.
                self.state.combat = Some(Box::default());
            }
            StepKind::DeclareAttackers => {
                // CR 508.1 — Active player declares attackers.
                let active = self.active_player();
                let eligible = self.eligible_attackers(active);
                self.state
                    .begin_declaration(DeclarationKind::Attackers, eligible);
            }
            StepKind::DeclareBlockers => {
                // CR 509.1 — Defending player declares blockers.
                let defender = self.non_active_player();
                let eligible = self.eligible_blockers(defender);
                self.state
                    .begin_declaration(DeclarationKind::Blockers, eligible);
            }
            _ => {}
        }
    }

    fn on_step_end(&mut self, step: StepKind) {
        // CR 106.4 — Unspent mana empties at the end of each step and phase,
        // respecting classes that survive until end of combat or end of turn.
        self.clear_mana_pools(step);
        if step == StepKind::EndOfCombat {
            // CR 511.3 — Creatures stop being attacking as combat ends.
            for permanent in self.state.permanents.iter_mut().flatten() {
                permanent.attacking = false;
            }
            self.finish_combat_capture();
            self.state.combat = None;
            self.end_combat_effects();
        }
        self.remember_player_information(false);
    }

    /// Keep exact printing evidence from temporary visibility while it holds.
    pub(crate) fn remember_player_information(&mut self, inspections: bool) {
        let temporary_visibility = inspections
            || self
                .state
                .cast_permissions
                .face_down
                .iter()
                .any(|record| record.viewer.is_some())
            || self.captured_bindings().any(|binding| {
                binding.known_to.contains(&true)
                    && self.state.live(binding.object) == Some(binding.object)
            });
        if !temporary_visibility && self.state.turn.player_controls.is_empty() {
            return;
        }
        for owner in [PlayerId(0), PlayerId(1)] {
            if self.decision_controller(owner) != owner {
                self.remember_hand(owner);
            } else if temporary_visibility {
                self.remember_decklist(owner, &[]);
            }
        }
    }

    fn perform_turn_based_actions(
        &mut self,
        step: StepKind,
        completion: &mut AttackCompletion,
    ) -> Option<ActionSpace> {
        match step {
            StepKind::Untap => {
                // CR 502.2 — Active player untaps permanents they control.
                // "Until your next turn" ends as the turn begins, and their
                // phased-out permanents phase in first (CR 502.1), before
                // the day/night check (CR 502.2). A daybound or nightbound
                // permanent phasing in is reconciled before that check, and
                // its turning over is matched against the face it turned to
                // before the check can turn it back (CR 603.2).
                let active = self.active_player();
                // CR 502.3 — Each choice not to untap comes before the
                // permanents untap, one question at a time: either answer
                // takes that permanent out of the next round of questions.
                if let Some(space) = self.ask_next_may_not_untap(active) {
                    return Some(space);
                }
                self.end_until_your_next_turn_effects(active);
                self.refresh_control();
                self.presentation_cut();
                self.phase_in(active);
                self.sync_day_night();
                self.process_game_events();
                self.check_day_night_at_untap();
                self.mark_permanents_not_summoning_sick(active);
                self.untap_all_permanents(active);
                self.end_controllers_next_untap_step(active);
                self.untap_during_other_untap_steps(active);
                None
            }
            StepKind::Main => {
                // CR 715.3c — As the precombat main phase begins, the active
                // player puts a lore counter on each Saga they control.
                let active = self.active_player();
                let events = self
                    .layer_views(self.iter_battlefield_permanents(active))
                    .filter(|(_, view)| view.final_chapter().is_some())
                    .map(
                        |(id, _)| crate::flow::proposed_event::ProposedEvent::CounterChange {
                            provenance: crate::flow::proposed_event::CounterProvenance::new(
                                crate::flow::proposed_event::EventCause::TurnAction,
                            ),
                            target: self.permanent_object(id).expect("battlefield"),
                            kind: CounterKind::Lore,
                            delta: 1,
                            by: Some(active),
                        },
                    );
                let mut frame = crate::flow::decision::EffectFrame::new(active, Vec::new());
                frame.batch = Some(self.event_batch(EventBinding::None, events));
                frame.completion = crate::flow::decision::FrameCompletion::Continue;
                self.run_frame(frame);
                None
            }
            StepKind::Draw => {
                // CR 504.1 — Active player draws one card in the draw step.
                let active = self.active_player();
                self.run_draws(active, 1, true);
                None
            }
            StepKind::DeclareAttackers => {
                let active = self.active_player();
                if self.state.combat.as_ref().is_some_and(|combat| {
                    combat.attackers_to_declare.is_empty() && !combat.attack_tax_charged
                }) && self.charge_attack_tax(active)
                {
                    return self.suspended_decision_action_space();
                }
                let Some(attacker) = self.state.next_declarer(DeclarationKind::Attackers) else {
                    // CR 508.1 — Attack triggers fire once the whole batch of
                    // attackers has been declared.
                    let first = self.state.finish_declaration(DeclarationKind::Attackers);
                    let combat = self
                        .state
                        .combat
                        .as_ref()
                        .expect("declaration began combat");
                    if first == combat.attack_targets.len() {
                        self.record_public_attackers(active, first);
                        return None;
                    }
                    let declared = combat.attack_targets[first..].to_vec();
                    let mut attackers = Vec::with_capacity(declared.len());
                    let mut permanent_defenders = Vec::new();
                    let mut visible_defenders = Vec::new();
                    self.state
                        .record_player(active, PlayerHistoryFact::Attacked)
                        .attacked = true;
                    for (attacker, target) in declared {
                        attackers.push(attacker);
                        let object = self.permanent_object(attacker).expect("declared attacker");
                        self.state.record_attack(object);
                        if let Some(target @ super::combat::AttackTarget::Permanent(defender)) =
                            target
                        {
                            permanent_defenders.push((attacker, target));
                            if let (Some(a), Some(d)) = (
                                self.permanent_event_ref(attacker),
                                self.object_event_ref(defender),
                            ) {
                                visible_defenders.push((a, d));
                            }
                        }
                    }
                    let visible_attackers: Vec<_> = attackers
                        .iter()
                        .filter_map(|&permanent| self.permanent_event_ref(permanent))
                        .collect();
                    let total_power = self.with_layer_board(|board| {
                        attackers
                            .iter()
                            .map(|&id| board.view(id).power)
                            .sum::<i32>()
                    });
                    let total_power = u32::try_from(total_power).unwrap_or(0);
                    let history = self
                        .state
                        .record_player(active, PlayerHistoryFact::MaxAttackBatchPower);
                    let earlier_max_power = history.max_attack_batch_power;
                    history.max_attack_batch_power = earlier_max_power.max(total_power);
                    self.record_public_attackers(active, first);
                    self.emit(GameEvent::AttackersDeclared {
                        permanent_defenders: (!permanent_defenders.is_empty())
                            .then(|| Box::new(permanent_defenders)),
                        player: active,
                        attackers,
                        total_power,
                        earlier_max_power,
                    });
                    if !visible_attackers.is_empty() {
                        self.emit_observation_event(GameEvent::CombatAttackersDeclared {
                            player: active,
                            defender: self.non_active_player(),
                            permanent_defenders: (!visible_defenders.is_empty())
                                .then(|| Box::new(visible_defenders)),
                            attackers: visible_attackers,
                        });
                    }
                    return None;
                };
                Some(self.declare_attacker_action_space(active, attacker, completion))
            }
            StepKind::DeclareBlockers => {
                let defending = self.non_active_player();
                let Some(blocker) = self.state.next_declarer(DeclarationKind::Blockers) else {
                    self.state.finish_declaration(DeclarationKind::Blockers);
                    let mut assignments = Vec::new();
                    let mut visible_assignments = Vec::new();
                    let combat = self.state.combat.as_ref().expect("block declaration");
                    for (&attacker, blockers) in &combat.attacker_to_blockers {
                        if blockers.is_empty() {
                            continue;
                        }
                        for (index, &blocker) in blockers.iter().enumerate() {
                            // Each blocker declares once. The attacker's first blocker
                            // also makes it become blocked (CR 509.3c).
                            assignments.push(BlockAssignment {
                                attacker,
                                became_blocked: index == 0,
                                blocker: Some((blocker, BlockerStatus::NewlyBlocking)),
                            });
                        }
                        let Some(attacker) = self.permanent_event_ref(attacker) else {
                            continue;
                        };
                        let blockers: Vec<_> = blockers
                            .iter()
                            .filter_map(|&id| self.permanent_event_ref(id))
                            .collect();
                        if !blockers.is_empty() {
                            visible_assignments.push((attacker, blockers));
                        }
                    }
                    self.record_public_blockers(defending, &visible_assignments);
                    if !assignments.is_empty() {
                        self.emit_trigger_event(GameEvent::BlocksAssigned(assignments));
                    }
                    if !visible_assignments.is_empty() {
                        self.emit_observation_event(GameEvent::BlockersDeclared {
                            assignments: visible_assignments,
                        });
                    }
                    return None;
                };
                Some(self.declare_blocker_action_space(defending, blocker))
            }
            StepKind::CombatDamage => {
                // CR 510.1 — Assign and deal combat damage.
                self.resolve_combat_damage();
                None
            }
            StepKind::Cleanup => {
                // CR 514.1 — The active player discards down to their
                // maximum hand size.
                let player = self.active_player();
                let hand_size = self.state.zones.size(ZoneType::Hand, player);
                let excess = self
                    .maximum_hand_size(player)
                    .map_or(0, |maximum| hand_size.saturating_sub(maximum));
                if excess > 0 {
                    self.suspend_rule_decision(crate::flow::decision::Decision::Discard {
                        player,
                        remaining: excess,
                        selected: Vec::new(),
                    });
                    return self.suspended_decision_action_space();
                }
                // CR 514.2 — Damage marked on permanents is removed during cleanup.
                self.clear_damage();
                self.end_turn_modifiers();
                self.presentation_cut();
                None
            }
            _ => None,
        }
    }

    pub(super) fn declare_attacker_action_space(
        &self,
        active: PlayerId,
        attacker: PermanentId,
        completion: &mut AttackCompletion,
    ) -> ActionSpace {
        let mut can_finish = |target| {
            if completion.front() == Some(&(attacker, target)) {
                return true;
            }
            let Some(path) = self.attack_completion(attacker, target) else {
                return false;
            };
            if !path.is_empty() {
                *completion = path;
            }
            true
        };
        let obligation = self.attack_obligation(attacker);
        let must_attack = obligation == AttackObligation::MustAttack;
        let can_decline = !must_attack && can_finish(None);
        let suppress_attack = obligation == AttackObligation::CantAttack
            || (can_decline && self.declined_interchangeable_attacker(attacker));
        let actions = if suppress_attack {
            vec![Action::DeclareAttacker {
                player: active,
                permanent: attacker,
                attack: None,
            }]
        } else {
            let mut targets = self.declaration_targets(active).filter(|&target| {
                self.attack_affordable(attacker, target) && can_finish(Some(target))
            });
            targets
                .next()
                .map(Some)
                .into_iter()
                .chain(can_decline.then_some(None))
                .chain(targets.map(Some))
                .map(|attack| Action::DeclareAttacker {
                    player: active,
                    permanent: attacker,
                    attack,
                })
                .collect()
        };
        ActionSpace {
            player: Some(active),
            kind: ActionSpaceKind::DeclareAttacker,
            actions,
            focus: Vec::new(),
        }
    }

    pub(super) fn declare_blocker_action_space(
        &self,
        defending: PlayerId,
        blocker: PermanentId,
    ) -> ActionSpace {
        ActionSpace {
            player: Some(defending),
            kind: ActionSpaceKind::DeclareBlocker,
            actions: self.block_actions(defending, blocker),
            focus: Vec::new(),
        }
    }

    fn tick_priority(&mut self, step: StepKind) -> Option<ActionSpace> {
        // An automatic pass changes only the priority holder. Reuse this
        // invocation's fixed-point proof until a stack object resolves.
        let mut stabilized = false;
        loop {
            // A suspended resolution owns the game until its decision is
            // made — no SBAs, triggers, or priority in between (CR 608.2).
            if let Some(decision_space) = self.suspended_decision_action_space() {
                return Some(decision_space);
            }

            if let Some(choice_space) = self.pending_choice_action_space() {
                return Some(choice_space);
            }

            if !stabilized {
                if let Some(space) = self.stabilize_before_priority() {
                    return Some(space);
                }
                // CR 514.3a: only an SBA or a waiting trigger opens cleanup priority.
                if !TurnState::step_has_priority(step) && !self.state.turn.cleanup_priority {
                    return None;
                }
                stabilized = true;
            }
            if self.is_game_over() {
                return None;
            }
            if self.state.priority.resolution_owed {
                // CR 117.5: state-based losses and newly stacked triggers
                // determine whether the resolution ended the game or the chain.
                self.state.priority_mut().resolution_owed = false;
                if self.end_mandatory_loop() {
                    return None;
                }
            }

            if self.state.priority.consecutive_passes >= self.state.players.len() {
                self.restart_priority_round();
                if !self.stack_is_empty() {
                    // CR 117.4, 405.2 — If all players pass with a nonempty stack, resolve top object.
                    self.resolve_top_of_stack();
                    self.refresh_visible_cards();
                    self.presentation_cut();
                    if !self.state.turn.step_initialized || self.is_game_over() {
                        // A turn-ending resolution leaves this priority round.
                        return None;
                    }
                    self.state.priority_mut().resolution_owed = true;
                    stabilized = false;
                    continue;
                }
                return None;
            }

            let player = self.state.priority.holder;
            self.capture_priority_mana(player);
            let space = self.priority_action_space(player);
            if self.skip_trivial && space.actions.len() == 1 {
                self.skipped_priority_passes += 1;
                self.pass_priority(player);
                continue;
            }

            return Some(space);
        }
    }

    /// Count one finished resolution toward the CR 104.4b watch, ending the
    /// game in a draw once it shows a mandatory loop; true if it did. An
    /// emptied stabilized stack ends any chain, so it ends the watch instead.
    fn end_mandatory_loop(&mut self) -> bool {
        if self.stack_is_empty() {
            self.state.priority_mut().clear_loop_watch();
            return false;
        }
        // Taken out of the state so the sample can read the whole state.
        let mut watch = self
            .state
            .priority_mut()
            .loop_watch
            .take()
            .unwrap_or_default();
        let looped = watch.repeats(|| {
            let seats = [PlayerId(0), PlayerId(1)];
            LoopSample {
                fingerprint: self.state.loop_fingerprint(),
                life: seats.map(|seat| self.state.players[seat.0].life),
                poison: seats
                    .map(|seat| self.state.players[seat.0].counters.get(CounterKind::Poison)),
                can_lose: seats.map(|seat| !self.protected_from_loss(seat)),
            }
        });
        self.state.priority_mut().loop_watch = Some(watch);
        if looped {
            self.finish_game(GameOutcome::Draw {
                mandatory_loop: true,
            });
        }
        looped
    }
}
