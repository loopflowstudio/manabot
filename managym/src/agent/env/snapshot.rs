//! An immutable decision boundary. Only live branches have projection caches,
//! producer sinks or a generation used to admit append-only memory transport.
use super::*;
use crate::{
    agent::{
        action::{ActionSpace, ActionSpaceKind},
        decision_memory::DecisionLog,
        policy_history::HistoryWindow,
    },
    flow::{
        game::{GameState, PendingChoice, TrackedState},
        turn::PhaseKind,
    },
    state::{card::CardDefId, hash::state_digest},
};
use std::{collections::BTreeSet, sync::OnceLock};

mod replay;

/// A detached live position shareable by any number of restoring threads.
#[derive(Debug)]
pub struct GameSnapshot {
    digest: OnceLock<String>,
    state: GameState,
    pool_history_reads: crate::flow::history_reads::HistoryReads,
    pool_morph_or_suspend: bool,
    hypothesized_for: crate::known_decklist::HypothesisSeat,
    seen: Option<Arc<[crate::known_decklist::SeenLedger; 2]>>,
    decision_memory: [DecisionLog; 2],
    memory_enabled: bool,
    include_own: bool,
    history: HistoryWindow,
    published_decision: Option<Arc<crate::flow::game::PublishedDecision>>,
    pending_choice: Option<PendingChoice>,
    epoch: u64,
    candidates: crate::flow::game::CandidateBindings,
    skip_trivial: bool,
    skipped: usize,
    priority_passes: usize,
    mana_floats: [ManaFloats; 2],
    mana_payment: [ManaPayment; 2],
    heuristics: [Option<Box<Heuristic>>; 2],
    last_step_events: Vec<GameEvent>,
    decision_events: bool,
    policies: [PlayerPolicy; 2],
    reset_seed: u64,
    reset_setup: Option<Arc<GameSetup>>,
    provenance: Option<GameProvenance>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<GameSnapshot>();
};

#[derive(Clone, Copy, Debug)]
pub enum BranchMode {
    Exact { reseed: Option<u64> },
    ShuffleLibraries { seed: u64 },
    Determinize { viewer: usize, seed: u64 },
}

#[derive(Clone, Debug)]
pub struct RestoreOptions {
    pub mode: BranchMode,
    pub enable_decision_memory: Option<bool>,
    pub forced_first_action: Option<usize>,
    pub game_state_edits: Option<Arc<[GameStateEdit]>>,
    pub external_choosers: bool,
    pub mana_payment: Option<[ManaPayment; 2]>,
}

impl RestoreOptions {
    pub fn exact(reseed: Option<u64>) -> Self {
        Self {
            mode: BranchMode::Exact { reseed },
            enable_decision_memory: None,
            forced_first_action: None,
            game_state_edits: None,
            external_choosers: false,
            mana_payment: None,
        }
    }
}

impl Default for RestoreOptions {
    fn default() -> Self {
        Self::exact(None)
    }
}

/// Public board and decision summary at the saved boundary.
pub struct SnapshotMetadata {
    pub turn: u32,
    pub phase: PhaseKind,
    pub life: [i32; 2],
    pub board_counts: [usize; 2],
    pub stack_len: usize,
    pub action_count: usize,
    pub action_kind: Option<ActionSpaceKind>,
    pub acting_player: Option<usize>,
    pub terminal: bool,
    pub active_card_defs: Vec<CardDefId>,
}

impl Env {
    pub fn snapshot_metadata(&self) -> Result<SnapshotMetadata, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("snapshot before reset".into()))?;
        Ok(SnapshotMetadata::from_position(
            &game.state,
            game.action_space(),
        ))
    }

    pub fn snapshot(&self) -> Result<GameSnapshot, AgentError> {
        let game = self
            .game
            .as_ref()
            .ok_or_else(|| AgentError("snapshot before reset".into()))?;
        Ok(GameSnapshot {
            digest: OnceLock::new(),
            state: GameState::clone(&game.state),
            pool_history_reads: game.pool_history_reads,
            pool_morph_or_suspend: game.pool_morph_or_suspend,
            hypothesized_for: game.hypothesized_for,
            seen: game.seen.clone(),
            decision_memory: game.decision_memory.clone(),
            memory_enabled: game.decision_memory_enabled,
            include_own: game.decision_memory_include_own,
            history: game.policy_history.clone(),
            published_decision: game.published_decision.clone(),
            pending_choice: game.pending_choice.clone(),
            epoch: game.decision_epoch,
            candidates: game.semantic_object_candidates.borrow().clone(),
            skip_trivial: game.skip_trivial,
            skipped: game.skip_trivial_count,
            priority_passes: game.skipped_priority_passes,
            mana_floats: game.mana_floats,
            mana_payment: game.mana_payment,
            heuristics: self.heuristics.clone(),
            last_step_events: self.last_step_events.clone(),
            decision_events: self.decision_events,
            policies: self.player_policies,
            reset_seed: self.reset_seed,
            reset_setup: self.reset_setup.clone(),
            provenance: self.provenance.clone(),
        })
    }
}

impl GameSnapshot {
    /// Materialize a new live game generation, continuing both viewer logs.
    pub fn restore(&self, options: RestoreOptions) -> Result<Env, AgentError> {
        self.restore_checked(options).map_err(AgentError::from)
    }

    pub fn restore_checked(&self, options: RestoreOptions) -> Result<Env, DeterminizeError> {
        let edits = options.game_state_edits.filter(|edits| !edits.is_empty());
        if edits.is_some() && options.forced_first_action.is_some() {
            return Err(AgentError(
                "game_state_edits cannot be combined with forced_first_action".into(),
            )
            .into());
        }
        if let BranchMode::Determinize { viewer, .. } = options.mode {
            crate::flow::search::sampling_viewer(
                self.state.players.len(),
                self.state.disclosure,
                self.hypothesized_for,
                viewer,
            )?;
        }
        let forced = if let Some(index) = options.forced_first_action {
            let space = self
                .action_space()
                .filter(|_| !self.state.is_game_over())
                .ok_or_else(|| {
                    AgentError("forced_first_action requires a non-terminal decision".into())
                })?;
            let action = space
                .actions
                .get(index)
                .ok_or_else(|| AgentError(format!("forced_first_action {index} out of bounds")))?;
            Some((index, space.player, action))
        } else {
            None
        };
        let mut env = self.live_env();
        if options.external_choosers {
            env = env.with_player_policies([PlayerPolicy::Agent; 2]);
        }
        if let (Some(mana_payment), Some(game)) = (options.mana_payment, env.game.as_mut()) {
            // Keep the published root offers. Only subsequent ticks use the new payment mode.
            game.mana_payment = mana_payment;
            game.clear_staged_announced_actions();
            // Scalar provenance replays the live setup's payment mode.
            env.forget_provenance();
        }
        if let Some(edits) = edits {
            env.apply_intervention(Intervention::GameStateEdits { edits })?;
        }
        let intervention = match options.mode {
            BranchMode::Exact { reseed } => reseed.map(|seed| Intervention::Reseed { seed }),
            BranchMode::ShuffleLibraries { seed } => Some(Intervention::ShuffleLibraries { seed }),
            BranchMode::Determinize { viewer, seed } => {
                env.determinize_checked(viewer, seed)?;
                None
            }
        };
        if let Some(op) = intervention {
            env.apply_intervention(op)?;
        }
        if let Some(enabled) = options
            .enable_decision_memory
            .filter(|&enabled| enabled != self.memory_enabled)
        {
            env.apply_intervention(Intervention::SetDecisionMemory { enabled })?;
        }
        if let Some((index, chooser, action)) = forced {
            let current = env.game.as_ref().and_then(|g| g.action_space());
            let seat = env
                .current_agent_index()
                .ok_or_else(|| AgentError("no active chooser".into()))?;
            if Some(PlayerId(seat)) != chooser
                || current.and_then(|s| s.actions.get(index)) != Some(action)
            {
                return Err(AgentError(format!(
                    "forced_first_action {index} changed after resampling"
                ))
                .into());
            }
            if env.player_policies[seat] == PlayerPolicy::Agent {
                env.step(index as i64)?;
            } else {
                env.apply_intervention(Intervention::ForceAction { action: index })?;
            }
        }
        Ok(env)
    }

    fn live_env(&self) -> Env {
        let game = Game {
            state: TrackedState::new(self.state.clone()),
            pool_history_reads: self.pool_history_reads,
            pool_morph_or_suspend: self.pool_morph_or_suspend,
            hypothesized_for: self.hypothesized_for,
            seen: self.seen.clone(),
            decision_memory: self
                .decision_memory
                .each_ref()
                .map(DecisionLog::fork_lineage),
            decision_memory_enabled: self.memory_enabled,
            record_viewer_history: true,
            decision_memory_include_own: self.include_own,
            policy_history: self.history.clone(),
            published_decision: self.published_decision.clone(),
            pending_choice: self.pending_choice.clone(),
            decision_epoch: self.epoch,
            semantic_object_candidates: self.candidates.clone().into(),
            skip_trivial: self.skip_trivial,
            skip_trivial_count: self.skipped,
            skipped_priority_passes: self.priority_passes,
            mana_floats: self.mana_floats,
            mana_payment: self.mana_payment,
            derived: Default::default(),
            payment_cache: Default::default(),
            staged_announced: Default::default(),
            statistics: None,
            ability_coverage: None,
            presentation: None,
            public_facts: None,
            card_capture: None,
            #[cfg(any(test, feature = "python"))]
            external_trigger_batch: None,
            committed_choices: None,
            capture_originals: Default::default(),
            capture_drawing: None,
        };
        Env {
            game: Some(game),
            heuristics: self.heuristics.clone(),
            last_step_events: self.last_step_events.clone(),
            decision_events: self.decision_events,
            player_policies: self.policies,
            provenance: self.provenance.clone(),
            reset_setup: self.reset_setup.clone(),
            decision_memory_enabled: self.memory_enabled,
            decision_memory_include_own: self.include_own,
            capture_generation: GAME_GENERATION.fetch_add(1, Ordering::Relaxed),
            ..Env::new(self.reset_seed, self.skip_trivial, false)
        }
    }

    fn action_space(&self) -> Option<&ActionSpace> {
        self.published_decision.as_ref().map(|d| &d.space)
    }

    pub fn metadata(&self) -> SnapshotMetadata {
        SnapshotMetadata::from_position(&self.state, self.action_space())
    }

    /// Read the saved decision owner without collecting the board summary.
    pub fn acting_player(&self) -> Option<usize> {
        snapshot_chooser(self.action_space(), self.state.is_game_over())
    }

    pub fn seed(&self) -> u64 {
        self.reset_seed
    }

    pub fn skip_trivial(&self) -> bool {
        self.skip_trivial
    }

    pub fn decision_memory_enabled(&self) -> bool {
        self.memory_enabled
    }

    pub fn decision_memory_include_own(&self) -> bool {
        self.include_own
    }

    pub fn state_digest(&self) -> &str {
        self.digest.get_or_init(|| {
            state_digest(
                &self.state,
                default_content_pack(),
                self.action_space(),
                self.pending_choice.as_ref(),
                self.skip_trivial,
                self.skipped,
            )
        })
    }

    pub(crate) fn compatible(
        &self,
        options: &RestoreOptions,
        skip_trivial: bool,
        memory: bool,
        include_own: bool,
    ) -> bool {
        self.skip_trivial == skip_trivial
            && (options.external_choosers
                || options
                    .enable_decision_memory
                    .unwrap_or(self.memory_enabled)
                    == (memory || include_own))
            && self.include_own == include_own
    }
}

fn snapshot_chooser(space: Option<&ActionSpace>, terminal: bool) -> Option<usize> {
    space
        .filter(|_| !terminal)
        .and_then(|s| s.player)
        .map(|p| p.0)
}

impl SnapshotMetadata {
    fn from_position(state: &GameState, space: Option<&ActionSpace>) -> Self {
        let mut definitions = BTreeSet::new();
        let mut board_counts = [0; 2];
        for seat in [PlayerId(0), PlayerId(1)] {
            for &object in state.zones.battlefield_objects(seat) {
                if let Some(id) = state.permanent_of(object) {
                    let permanent = state.permanents[id]
                        .as_ref()
                        .expect("live battlefield permanent");
                    board_counts[permanent.controller.0] += 1;
                    definitions.insert(state[object].definition_id);
                }
            }
        }
        definitions.extend(
            state
                .stack_objects
                .iter()
                .filter_map(|obj| obj.source_definition_id()),
        );
        let terminal = state.is_game_over();
        let space = space.filter(|_| !terminal);
        SnapshotMetadata {
            turn: state.turn.turn_number,
            phase: state.turn.current_phase_kind(),
            life: state.players.each_ref().map(|p| p.life),
            board_counts,
            stack_len: state.stack_objects.len(),
            action_count: space.map_or(0, |s| s.actions.len()),
            action_kind: space.map(|s| s.kind),
            acting_player: snapshot_chooser(space, terminal),
            terminal,
            active_card_defs: definitions.into_iter().collect(),
        }
    }
}

#[cfg(test)]
mod resolving_ability_tests;
#[cfg(test)]
mod rollout_mana_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn owned_activation_replays_an_object_bound_target_and_pending_payment() {
        use crate::{
            agent::{action::Action, decision_surface::DecisionVerb},
            decision::Command,
            flow::payment::Operation,
            state::{game_object::Target, stack_object::StackObject, zone::ZoneType},
        };

        let mut env = Env::new(42, false, false);
        let boomerang = "Trusty Boomerang";
        let creature = "Monastery Swiftspear";
        let instant = "Lightning Bolt";
        let deck = [
            ("Mountain".into(), 20),
            (creature.into(), 8),
            (boomerang.into(), 6),
            (instant.into(), 6),
        ];
        env.reset(GameSetup {
            mana_floats: [ManaFloats::All, ManaFloats::Off],
            ..vec![
                PlayerConfig::new("a", BTreeMap::from(deck)),
                PlayerConfig::new("b", BTreeMap::from([("Mountain".into(), 40)])),
            ]
            .into()
        })
        .unwrap();

        let mut bound_target = None;
        for _ in 0..120 {
            let game = env.game.as_ref().unwrap();
            let actions = &game.action_space().unwrap().actions;
            let name = |permanent| &game.state[game.permanent_object(permanent).unwrap()].name;
            let announce = actions.iter().any(|action| {
                matches!(action, Action::CastSpell { object, .. } if game.state[*object].name == instant)
            }) && game
                .battlefield_permanents(PlayerId(0))
                .into_iter()
                .filter(|id| name(*id) == "Mountain" && !game.state.permanents[*id].as_ref().unwrap().tapped)
                .take(2)
                .count() == 2;
            let single = |card| {
                (card == creature || card == boomerang)
                    && !game
                        .battlefield_permanents(PlayerId(0))
                        .into_iter()
                        .any(|id| name(id) == card)
            };
            let (index, _) = actions
                .iter()
                .enumerate()
                .min_by_key(|(_, action)| match *action {
                    Action::ActivateAbility { permanent, .. }
                        if announce && name(*permanent) == creature =>
                    {
                        0
                    }
                    Action::ChooseMode { mode: 0, .. }
                    | Action::PayCost { .. }
                    | Action::ChooseTarget { .. }
                    | Action::PlayLand { .. } => 1,
                    Action::CastSpell { object, .. } if single(&game.state[*object].name) => 2,
                    Action::ActivateAbility { permanent, .. }
                        if name(*permanent) == boomerang
                            && game.state.permanents[*permanent]
                                .as_ref()
                                .unwrap()
                                .attached_to
                                .is_none() =>
                    {
                        3
                    }
                    Action::PassPriority { .. }
                    | Action::Decline { .. }
                    | Action::DeclareAttacker { attack: None, .. } => 4,
                    _ => 5,
                })
                .unwrap();
            if let Action::ActivateAbility { permanent, .. } = actions[index] {
                if name(permanent) == creature {
                    let source = game.permanent_object(permanent).unwrap();
                    // The instant's offer issues an exact binding for the creature.
                    let frame = env.semantic_decision_frame().unwrap();
                    let candidate = frame
                        .object_candidates
                        .into_iter()
                        .find(|address| {
                            game.semantic_object_candidates.borrow().get(address) == Some(&source)
                        })
                        .expect("Lightning Bolt offers the creature as a candidate");
                    bound_target = Some((permanent, candidate));
                }
            }
            env.step(index as i64).unwrap();
            if bound_target.is_some() {
                break;
            }
        }
        let (target, candidate) = bound_target.expect("the creature announces its granted ability");
        let frame = env.semantic_decision_frame().unwrap();
        let offer = frame
            .offers
            .iter()
            .find(|offer| offer.verb == DecisionVerb::ChooseTarget)
            .expect("the activated ability can target its source");
        let command = Command {
            command_id: "boomerang-target".into(),
            expected_revision: frame.revision,
            offer_id: offer.id.0,
            object_preconditions: vec![candidate],
        };
        env.execute_semantic_command(&command).unwrap();
        let game = env.game.as_ref().unwrap();
        assert!(matches!(
            game.pending_choice,
            Some(PendingChoice::Pay { .. })
        ));
        let snapshot = env.snapshot().unwrap();
        let mut altered = env.snapshot().unwrap();
        let Some(PendingChoice::Pay { payment, .. }) = &mut altered.pending_choice else {
            unreachable!();
        };
        let Operation::Activation {
            ability,
            ability_index,
            ..
        } = &mut payment.operation
        else {
            unreachable!();
        };
        let grant = ability.acquired.take().expect("announced attached grant");
        let grantor = grant.attachment.unwrap().grantor;
        let source = game.permanent_object(target).unwrap();
        assert!(game.activation_catalog_program(
            source,
            game.state[source].definition_id,
            None,
            *ability_index,
            Some(grant),
            &ability.effects,
        ));
        assert_ne!(altered.state_digest(), snapshot.state_digest());
        let raw = snapshot.to_replay_json().unwrap();
        let rebuilt = GameSnapshot::from_replay_json(&raw).unwrap();
        assert_eq!(rebuilt.state_digest(), snapshot.state_digest());
        let mut restored = rebuilt.restore(Default::default()).unwrap();
        for branch in [&mut env, &mut restored] {
            // The grantor can leave while the already-announced payment is open.
            let game = branch.fixture_game_mut();
            assert_eq!(game.state[grantor].name, boomerang);
            game.move_object(grantor, ZoneType::Graveyard);
            game.tick().unwrap();
            let game = branch.game.as_ref().unwrap();
            let index = game
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| matches!(action, Action::PayCost { .. }))
                .unwrap();
            branch.step(index as i64).unwrap();
            let game = branch.game.as_ref().unwrap();
            let Some(StackObject::ActivatedAbility(ability)) = game.state.stack_objects.last()
            else {
                panic!("the paid ability must reach the stack");
            };
            assert_eq!(ability.answers.chosen, [Target::Permanent(target)]);
            assert_eq!(ability.acquired, Some(grant));
        }
        assert_eq!(
            restored.state_digest().unwrap(),
            env.state_digest().unwrap()
        );
    }

    #[test]
    fn concurrent_exact_snapshots_preserve_the_witness_and_live_decision_memory() {
        let mut source = Env::new(42, true, false).with_decision_memory_include_own(true);
        let players = ["a", "b"].map(|name| {
            PlayerConfig::new(
                name,
                BTreeMap::from([("Mountain".into(), 8), ("Gray Ogre".into(), 4)]),
            )
        });
        source.reset(players.to_vec()).unwrap();
        source.step(0).unwrap();
        source.set_seed(99);
        let snapshot = Arc::new(source.snapshot().unwrap());
        let prefix = source.selected_witness().unwrap();
        let logs = source.game.as_ref().unwrap().decision_memory.clone();
        assert!(logs.iter().all(|log| !log.is_empty()));
        let generation = source.capture_generation;
        source.step(0).unwrap();
        let after = source.selected_witness().unwrap();
        let next_logs = source.game.as_ref().unwrap().decision_memory.clone();
        assert_ne!(logs, next_logs);
        drop(source);

        let cold =
            Arc::new(GameSnapshot::from_replay_json(&snapshot.to_replay_json().unwrap()).unwrap());
        let mut generations = BTreeSet::from([generation]);
        thread::scope(|scope| {
            let handles: Vec<_> = [snapshot.clone(), snapshot.clone(), cold]
                .into_iter()
                .map(|snapshot| {
                    let (prefix, logs, after, next_logs) = (&prefix, &logs, &after, &next_logs);
                    scope.spawn(move || {
                        let mut branch = snapshot.restore(RestoreOptions::default()).unwrap();
                        assert_eq!(branch.seed(), 42);
                        assert_eq!(&branch.selected_witness().unwrap(), prefix);
                        assert_eq!(&branch.game.as_ref().unwrap().decision_memory, logs);
                        branch.step(0).unwrap();
                        assert_eq!(&branch.selected_witness().unwrap(), after);
                        assert_eq!(&branch.game.as_ref().unwrap().decision_memory, next_logs);
                        branch.capture_generation
                    })
                })
                .collect();
            for handle in handles {
                assert!(generations.insert(handle.join().unwrap()));
            }
        });
        assert_eq!(
            snapshot
                .restore(Default::default())
                .unwrap()
                .selected_witness()
                .unwrap(),
            prefix
        );
    }
}

#[cfg(test)]
mod card_history_tests {
    use super::{Env, RestoreOptions};
    use crate::{
        agent::action::Action,
        decision::Command,
        state::{
            game_object::{PlayerId, Target},
            player::PlayerConfig,
            zone::ZoneType,
        },
    };

    #[test]
    fn drake_hatcher_snapshot_binds_the_amount_dealt_by_the_same_source() {
        use crate::{flow::combat::CombatState, state::permanent::CounterKind};
        let mut env = Env::new(418, true, false);
        let deck = [
            ("Drake Hatcher".to_string(), 12),
            ("Island".to_string(), 28),
        ]
        .into();
        env.reset(vec![
            PlayerConfig::new("Hatcher", deck),
            PlayerConfig::new("Opponent", [("Forest".into(), 40)].into()),
        ])
        .unwrap();
        let game = env.game.as_mut().unwrap();
        game.keep_opening_hands();
        let actor = game.active_player();
        let source = game
            .scenario_force_battlefield(actor, "Drake Hatcher", true)
            .unwrap();
        game.state.combat = Some(Box::new(CombatState {
            attack_targets: vec![(
                source,
                Some(crate::flow::combat::AttackTarget::Player(
                    game.next_player(actor),
                )),
            )],
            ..Default::default()
        }));
        let combat = env.snapshot().unwrap();
        for amount in [1, 3] {
            let mut branch = combat.restore(Default::default()).unwrap();
            let game = branch.game.as_mut().unwrap();
            game.state.permanents[source]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, amount - 1);
            game.resolve_combat_damage();
            let [trigger] = game.state.pending_triggers.as_slice() else {
                panic!("one Hatcher trigger")
            };
            assert_eq!(trigger.triggering_amount, amount);
            assert_eq!(trigger.player, Some(PlayerId(1 - actor.0)));
            game.state.permanents[source]
                .as_mut()
                .unwrap()
                .change_counters(CounterKind::PlusOnePlusOne, 1 - amount);
            let witness = branch.selected_witness().unwrap();
            let pending = branch.snapshot().unwrap();
            let mut restored = pending.restore(Default::default()).unwrap();
            assert_eq!(restored.selected_witness().unwrap(), witness);
            let game = restored.game.as_mut().unwrap();
            assert!(game.flush_triggers().is_none());
            game.resolve_top_of_stack();
            assert_eq!(
                game.state.permanents[source]
                    .as_ref()
                    .unwrap()
                    .counter_count(CounterKind::Incubation),
                amount
            );
        }
    }

    #[test]
    fn steel_hellkite_pending_snapshot_retains_combat_seat_after_source_departure() {
        use crate::agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::stack, observation_rows::InputRows,
        };
        use crate::flow::proposed_event::ProposedDamageTarget;
        let mut env = Env::new(418, true, false);
        let deck = [("Steel Hellkite".to_owned(), 12), ("Forest".to_owned(), 28)]
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        env.reset(vec![
            PlayerConfig::new("a", deck.clone()),
            PlayerConfig::new("b", deck),
        ])
        .unwrap();
        let game = env.game.as_mut().unwrap();
        game.keep_opening_hands();
        let actor = game.state.priority.holder;
        let victim = PlayerId(1 - actor.0);
        let hit = game
            .scenario_force_battlefield(actor, "Steel Hellkite", true)
            .unwrap();
        let other = game
            .scenario_force_battlefield(actor, "Steel Hellkite", true)
            .unwrap();
        let source = game.permanent_object(hit).unwrap();
        let token = game.create_token("token.food", actor).unwrap();
        for (permanent, combat) in [(other, false), (hit, true)] {
            assert!(
                game.commit_damage(
                    game.permanent_object(permanent),
                    ProposedDamageTarget::Player(victim),
                    1,
                    combat
                )
                .committed
            );
        }
        game.state.players[actor.0].mana_pool = crate::state::mana::Mana::parse("2").into();
        game.publish_action_space(game.priority_action_space(actor));
        let command = |env: &Env, index: usize| {
            let frame = env.semantic_decision_frame().unwrap();
            Command {
                command_id: format!("hellkite-{}-{index}", frame.revision),
                expected_revision: frame.revision,
                offer_id: frame.offers[index].id.0,
                object_preconditions: vec![],
            }
        };
        let root = env.snapshot().unwrap();
        let root_witness = env.selected_witness().unwrap();
        for permanent in [hit, other] {
            let mut branch = root.restore(RestoreOptions::default()).unwrap();
            let index = env.game.as_ref().unwrap().action_space().unwrap().actions.iter().position(|action| matches!(action, Action::ActivateAbility {permanent: source, ability_index: 1, ..} if *source == permanent)).unwrap();
            branch
                .execute_semantic_command(&command(&env, index))
                .unwrap();
            let zero = branch
                .game
                .as_ref()
                .unwrap()
                .action_space()
                .unwrap()
                .actions
                .iter()
                .position(|action| matches!(action, Action::ChooseMode { mode: 0, .. }))
                .unwrap();
            branch
                .execute_semantic_command(&command(&branch, zero))
                .unwrap();
            let game = branch.game.as_mut().unwrap();
            game.move_object(source, ZoneType::Graveyard);
            let affected = game.affected_permanent(token);
            game.apply_continuous(
                None,
                victim,
                affected,
                crate::state::effect::Modification::Control,
                crate::state::effect::EffectDuration::Indefinite,
            );
            let pending = branch.snapshot().unwrap();
            let mut restored = pending.restore(RestoreOptions::default()).unwrap();
            assert_eq!(
                restored.selected_witness().unwrap(),
                branch.selected_witness().unwrap()
            );
            let game = restored.game.as_mut().unwrap();
            for viewer in [actor, victim] {
                let obs = Observation::for_player(game, viewer);
                let eligible = &obs.stack_objects[0].combat_damage_to_players;
                assert_eq!(
                    eligible.as_slice(),
                    if permanent == hit {
                        std::slice::from_ref(&victim.0)
                    } else {
                        &[]
                    }
                );
                let encoded = InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap();
                let spell = encoded.row("stack", 0);
                assert_eq!(
                    spell[stack::COMBAT_DAMAGE_TO_ME],
                    f32::from(permanent == hit && viewer == victim)
                );
                assert_eq!(
                    spell[stack::COMBAT_DAMAGE_TO_OPPONENT],
                    f32::from(permanent == hit && viewer == actor)
                );
            }
            game.resolve_top_of_stack();
            assert_eq!(game.state.permanents[token].is_none(), permanent == hit);
            if permanent == other {
                let mut countered = pending.restore(RestoreOptions::default()).unwrap();
                let g = countered.game.as_mut().unwrap();
                let id = g.state.stack_objects.last().unwrap().id();
                g.counter_ability(id, None);
                let source = g.state.permanents[other].as_ref().unwrap().object;
                assert!(g.state.turn.ability_uses_this_turn.keys().any(|key| {
                    key.source == source
                        && key.slot == crate::state::ability::AbilitySlot::Activated(1)
                }));
            }
        }
        assert_eq!(env.selected_witness().unwrap(), root_witness);
    }

    #[test]
    fn predator_ooze_remembers_only_the_exact_damage_pair_this_turn() {
        use crate::agent::{
            observation::Observation, observation_encoder::ObservationEncoderConfig,
            observation_layout::relation, observation_rows::InputRows,
        };
        use crate::flow::game::Game;
        use crate::flow::proposed_event::ProposedDamageTarget;
        let mut env = Env::new(418, true, false);
        let deck = [("Predator Ooze".to_owned(), 12), ("Forest".to_owned(), 28)].into();
        env.reset(vec![
            PlayerConfig::new("p0", deck),
            PlayerConfig::new(
                "p1",
                [("Hill Giant".into(), 12), ("Forest".into(), 28)].into(),
            ),
        ])
        .unwrap();
        let game = env.game.as_mut().unwrap();
        game.keep_opening_hands();
        let source = game
            .scenario_force_battlefield(PlayerId(0), "Predator Ooze", true)
            .unwrap();
        let victim = game
            .scenario_force_battlefield(PlayerId(1), "Hill Giant", true)
            .unwrap();
        let recipient = game.permanent_object(victim).unwrap();
        let ooze = game.permanent_object(source).unwrap();
        let hit = |g: &mut Game, source| {
            assert!(
                g.commit_damage(
                    Some(source),
                    ProposedDamageTarget::Object(recipient),
                    1,
                    false
                )
                .committed
            )
        };
        let other = game
            .scenario_force_battlefield(PlayerId(0), "Predator Ooze", true)
            .unwrap();
        let other_ooze = game.permanent_object(other).unwrap();
        let mut alternate = game.clone();
        hit(&mut alternate, other_ooze);
        hit(game, ooze);
        let config = ObservationEncoderConfig::default();
        for viewer in [PlayerId(0), PlayerId(1)] {
            let encoded_pair = |g: &Game| {
                let obs = Observation::for_player(g, viewer);
                let encoded = InputRows::read(&obs, &config).unwrap();
                let rows: Vec<_> = encoded
                    .rows("relations")
                    .into_iter()
                    .filter(|r| r[relation::KIND] == 11.)
                    .collect();
                assert_eq!(rows.len(), 1);
                (rows[0][relation::SOURCE], rows[0][relation::REFERENCE])
            };
            let pair = encoded_pair(game);
            let other_pair = encoded_pair(&alternate);
            assert_ne!(pair.0, other_pair.0);
            assert_eq!(pair.1, other_pair.1);
            assert!(pair.0 > 0. && pair.1 > 0.);
        }
        let witness = env.selected_witness().unwrap();
        let snapshot = env.snapshot().unwrap();
        let fork = || snapshot.restore(RestoreOptions::default()).unwrap();
        let blink = |g: &mut Game, object| {
            let exiled = g.move_object(object, ZoneType::Exile);
            g.move_object(exiled, ZoneType::Battlefield)
        };
        let die = |g: &mut Game, object| {
            g.move_object(object, ZoneType::Graveyard);
            g.process_game_events();
            g.state.pending_triggers.len()
        };
        let mut branch_env = fork();
        assert_eq!(branch_env.selected_witness().unwrap(), witness);
        let repeated = branch_env.game.as_mut().unwrap();
        hit(repeated, ooze);
        assert_eq!(die(repeated, recipient), 1);
        assert!(repeated.flush_triggers().is_none());
        let pending = branch_env.snapshot().unwrap();
        let mut restored = pending.restore(RestoreOptions::default()).unwrap();
        let countered = restored.game.as_mut().unwrap();
        let repeated = branch_env.game.as_mut().unwrap();
        let id = countered.state.stack_objects.last().unwrap().id();
        countered.counter_ability(id, None);
        repeated.resolve_top_of_stack();
        assert_eq!(repeated.characteristics(source).power, 2);
        assert_eq!(countered.characteristics(source).power, 1);

        let mut branch = fork().game.take().unwrap();
        let returned = blink(&mut branch, recipient);
        assert_eq!(die(&mut branch, returned), 0);
        let mut branch = fork().game.take().unwrap();
        blink(&mut branch, ooze);
        assert_eq!(die(&mut branch, recipient), 0);
        let mut both = fork().game.take().unwrap();
        hit(&mut both, other_ooze);
        assert_eq!(die(&mut both, recipient), 2);
        assert_eq!(env.selected_witness().unwrap(), witness);
        let game = env.game.as_mut().unwrap();
        game.keep_opening_hands();
        let initial_turn = game.state.turn.turn_number;
        while game.state.turn.turn_number == initial_turn {
            game.state.turn.advance_step();
        }
        assert_eq!(die(game, recipient), 0);
    }

    #[test]
    fn panda_snapshot_replays_source_and_target_reentry() {
        let mut env = Env::new(418, false, false);
        let deck = [
            "Fiendish Panda",
            "Gray Ogre",
            "Hill Giant",
            "Serra Angel",
            "Forest",
        ]
        .into_iter()
        .map(|name| (name.to_owned(), 8))
        .collect();
        env.reset(vec![
            PlayerConfig::new("Panda", deck),
            PlayerConfig::new("Opponent", [("Forest".into(), 40)].into()),
        ])
        .unwrap();
        let game = env.game.as_mut().unwrap();
        game.keep_opening_hands();
        let player = PlayerId(0);
        let panda = game
            .scenario_force_battlefield(player, "Fiendish Panda", true)
            .unwrap();
        let mut bury = |name| {
            let object = game
                .state
                .zones
                .zone_objects(ZoneType::Library, player)
                .iter()
                .copied()
                .find(|id| game.state[*id].name == name)
                .unwrap();
            game.move_object(object, ZoneType::Graveyard)
        };
        let giant = bury("Hill Giant");
        let ogre = bury("Gray Ogre");
        bury("Fiendish Panda");
        bury("Serra Angel");
        game.gain_life(player, 3);
        assert!(game.stabilize_before_priority().is_none());
        game.resolve_top_of_stack();
        assert_eq!(game.characteristics(panda).power, 4);
        let dead = game.move_object(game.permanent_object(panda).unwrap(), ZoneType::Graveyard);
        let choice = game.stabilize_before_priority().unwrap();
        let targets: Vec<_> = choice
            .actions
            .iter()
            .map(|action| match action {
                Action::ChooseTarget { target, .. } => *target,
                _ => panic!("expected a graveyard target"),
            })
            .collect();
        assert_eq!(targets.len(), 2);
        assert!(targets.contains(&Target::GraveyardCard(ogre)));
        let index = targets
            .iter()
            .position(|target| *target == Target::GraveyardCard(giant))
            .unwrap();
        game.publish_action_space(choice);

        let frame = env.semantic_decision_frame().unwrap();
        let command = Command {
            command_id: "return-giant".into(),
            expected_revision: frame.revision,
            offer_id: frame.offers[index].id.0,
            object_preconditions: vec![],
        };
        let snapshot = env.snapshot().unwrap();
        let boundary = |branch: &Env| {
            (
                branch.selected_witness().unwrap(),
                serde_json::to_value(branch.semantic_decision_frame().unwrap()).unwrap(),
                [0, 1].map(|seat| branch.observation_for_player(seat).unwrap().to_json()),
            )
        };
        let original = boundary(&env);
        for move_target in [false, true] {
            let replay = || {
                let mut branch = snapshot.restore(RestoreOptions::default()).unwrap();
                assert_eq!(boundary(&branch), original);
                branch.execute_semantic_command(&command).unwrap();
                let game = branch.game.as_mut().unwrap();
                let card = game.state.card_of(giant).unwrap();
                if move_target {
                    let away = game.move_object(giant, ZoneType::Exile);
                    game.move_object(away, ZoneType::Graveyard);
                } else {
                    let returned = game.move_object(dead, ZoneType::Battlefield);
                    assert_eq!(
                        game.characteristics(game.state.permanent_of(returned).unwrap())
                            .power,
                        3
                    );
                }
                game.resolve_top_of_stack();
                assert_eq!(
                    game.state.zones.zone_of(game.state.object_of(card)),
                    Some(if move_target {
                        ZoneType::Graveyard
                    } else {
                        ZoneType::Battlefield
                    })
                );
                game.scenario_refresh_priority().unwrap();
                boundary(&branch)
            };
            assert_eq!(replay(), replay());
        }
        assert_eq!(boundary(&env), original);
    }
}
