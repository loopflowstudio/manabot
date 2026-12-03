//! Private inputs for replaying the external calls to one scalar game.
use super::*;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum RecordedAction {
    Index(i64),
    Command(String),
}

impl RecordedAction {
    fn replay(&self, env: &mut Env) -> Result<(), AgentError> {
        match self {
            Self::Index(i) => env.step(*i).map(|_| ()),
            Self::Command(raw) => {
                let command = serde_json::from_str(raw).map_err(|e| AgentError(e.to_string()))?;
                env.execute_semantic_command(&command).map(|_| ())
            }
        }
    }
}

/// Isolated vector recovery from a loaded or unjournaled position. Kept private
/// to its slot; the scalar snapshot export still requires a replayable deal.
#[derive(Debug)]
pub(super) struct SlotReplay {
    root: Arc<GameSnapshot>,
    options: RestoreOptions,
    // With a dealt journal, the suffix already lives there at this offset.
    at_action: usize,
    pub(super) local_actions: Vec<RecordedAction>,
}

impl Env {
    pub(in crate::agent) fn retain_slot_root(
        &mut self,
        root: Arc<GameSnapshot>,
        options: RestoreOptions,
    ) {
        self.slot_replay = Some(Box::new(SlotReplay {
            root,
            options,
            at_action: self
                .provenance
                .as_ref()
                .map_or(0, |trace| trace.actions.len()),
            local_actions: Vec::new(),
        }));
    }

    /// Hold a length, not a reference to the live copy-on-write action journal.
    pub(in crate::agent) fn isolated_step_boundary(&mut self) -> Result<usize, AgentError> {
        if let Some(trace) = &self.provenance {
            return Ok(trace.actions.len());
        }
        if let Some(replay) = &self.slot_replay {
            return Ok(replay.local_actions.len());
        }
        self.retain_slot_root(Arc::new(self.snapshot()?), RestoreOptions::default());
        Ok(0)
    }

    pub(in crate::agent) fn isolated_error_frame(
        &self,
        boundary: usize,
    ) -> Result<String, AgentError> {
        let before = if let Some(replay) = &self.slot_replay {
            let mut env = replay.root.restore(replay.options.clone())?;
            let actions = self
                .provenance
                .as_ref()
                .map_or(replay.local_actions.as_slice(), |trace| &trace.actions);
            for action in &actions[replay.at_action..boundary] {
                action.replay(&mut env)?;
            }
            env
        } else {
            // A dealt vector slot receives only indices. Loaded slots, including
            // any Commands and object bindings they inherited, use their snapshot.
            self.provenance
                .as_ref()
                .expect("marked dealt slot")
                .replay_prefix(self.reset_seed, boundary, Default::default())?
        };
        serde_json::to_string(&before.semantic_decision_frame()?)
            .map_err(|e| AgentError(e.to_string()))
    }
}

fn yes() -> bool {
    true
}
fn is_true(value: &bool) -> bool {
    *value
}
fn agents() -> [PlayerPolicy; 2] {
    [PlayerPolicy::Agent; 2]
}
fn both_agents(policies: &[PlayerPolicy; 2]) -> bool {
    *policies == agents()
}

/// A fork shares its origin and committed prefix until its first write.
/// An unjournaled mutation drops the prefix while retaining the reset setup.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct GameProvenance {
    #[serde(rename = "player_configs", with = "seats")]
    pub setup: Arc<GameSetup>,
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub skip_trivial: bool,
    #[serde(default = "agents", skip_serializing_if = "both_agents")]
    pub player_policies: [PlayerPolicy; 2],
    #[serde(default = "yes", skip_serializing_if = "is_true")]
    pub decision_memory: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub decision_memory_include_own: bool,
    pub actions: Arc<Vec<RecordedAction>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub interventions: Arc<Vec<BoundaryIntervention>>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BoundaryIntervention {
    pub at_action: usize,
    #[serde(flatten)]
    pub op: Intervention,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum Intervention {
    Reseed { seed: u64 },
    ShuffleLibraries { seed: u64 },
    Determinize { viewer: usize, seed: u64 },
    SetDecisionMemory { enabled: bool },
    ForceAction { action: usize },
    GameStateEdits { edits: Arc<[GameStateEdit]> },
}

impl GameProvenance {
    /// Rebuild through the interventions at the requested external action boundary.
    pub(super) fn replay_prefix(
        &self,
        seed: u64,
        prefix_len: usize,
        mut remaining_frames: BTreeSet<String>,
    ) -> Result<Env, AgentError> {
        let mut env = Env::new(seed, self.skip_trivial, false)
            .with_player_policies(self.player_policies)
            .with_decision_memory(self.decision_memory)
            .with_decision_memory_include_own(self.decision_memory_include_own);
        env.reset((*self.setup).clone())?;
        let mut interventions = self.interventions.iter().peekable();
        let actions = &self.actions[..prefix_len];
        for action_index in 0..=actions.len() {
            loop {
                if !remaining_frames.is_empty() {
                    env.restore_frame_candidates(|key| Ok(remaining_frames.remove(key)))
                        .map_err(|e| {
                            AgentError(format!("snapshot frame at action {action_index}: {e}"))
                        })?;
                }
                let Some(item) = interventions.next_if(|item| item.at_action == action_index)
                else {
                    break;
                };
                env.apply_intervention(item.op.clone()).map_err(|error| {
                    AgentError(format!(
                        "snapshot intervention at action {action_index}: {error}"
                    ))
                })?;
            }
            if let Some(action) = actions.get(action_index) {
                action
                    .replay(&mut env)
                    .map_err(|e| AgentError(format!("snapshot action {action_index}: {e}")))?;
            }
        }
        if !remaining_frames.is_empty() {
            return Err(AgentError("snapshot object candidate frame missing".into()));
        }
        Ok(env)
    }

    pub fn record_intervention(&mut self, op: Intervention) {
        Arc::make_mut(&mut self.interventions).push(BoundaryIntervention {
            at_action: self.actions.len(),
            op,
        });
    }

    pub fn push(&mut self, action: RecordedAction) {
        Arc::make_mut(&mut self.actions).push(action);
    }
}

// Retained evidence spells game-level settings on each seat.
mod seats {
    use super::*;
    use serde::{de::Error, Deserializer, Serializer};

    #[derive(Serialize, Deserialize)]
    struct Seat<P> {
        #[serde(flatten)]
        player: P,
        #[serde(default, skip_serializing_if = "ManaFloats::is_off")]
        mana_floats: ManaFloats,
        #[serde(default, skip_serializing_if = "ManaPayment::is_manual")]
        mana_payment: ManaPayment,
        #[serde(default, skip_serializing_if = "DecklistDisclosure::is_open")]
        disclosure: DecklistDisclosure,
    }

    pub(super) fn serialize<S: Serializer>(setup: &GameSetup, s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(setup.players.iter().enumerate().map(|(i, player)| Seat {
            player,
            mana_floats: setup.mana_floats[i],
            mana_payment: setup.mana_payment[i],
            disclosure: setup.decklists.resolve(0), // resolved at reset
        }))
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Arc<GameSetup>, D::Error> {
        let seats = <[Seat<PlayerConfig>; 2]>::deserialize(d)?;
        if seats[0].disclosure != seats[1].disclosure {
            return Err(D::Error::custom("inconsistent seat disclosure"));
        }
        Ok(Arc::new(GameSetup {
            decklists: seats[0].disclosure.into(),
            mana_floats: seats.each_ref().map(|s| s.mana_floats),
            mana_payment: seats.each_ref().map(|s| s.mana_payment),
            players: seats.into_iter().map(|s| s.player).collect(),
        }))
    }
}
