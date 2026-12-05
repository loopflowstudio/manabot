use std::{
    fs,
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{Condvar, Mutex},
    thread,
    time::{Duration, Instant},
};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    atomic_write_json, checkpoint, invariants, panic_message, player_configs, selected_action,
    Checkpoint, ConformancePair, FuzzSummary, Orientation, CONTRACT_ID, OPTIMIZED_ID, REFERENCE_ID,
};
use crate::{
    agent::action::Action,
    cards::content_pack::default_content_pack,
    flow::{
        ability_coverage::{AbilityCounts, AbilityKey},
        game::Game,
        search::mix_seed,
        state_edit::GameStateEdit,
    },
    state::player::PlayerConfig,
};

const FAILURE_SCHEMA_VERSION: u32 = 3;
pub const DEFAULT_CASE_TIMEOUT_MS: u64 = 5_000;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Start {
    pub decks: Vec<PlayerConfig>,
    pub edits: Vec<GameStateEdit>,
}

impl Start {
    fn authored(orientation: Orientation) -> Result<Self, String> {
        Ok(Self {
            decks: player_configs(orientation)?,
            edits: Vec::new(),
        })
    }

    fn build(&self, seed: u64, measure: bool, reference: bool) -> Result<Execution, String> {
        if reference {
            return ConformancePair::from_configs(self.decks.clone(), seed).map(Execution::Paired);
        }
        let mut game = Game::new(self.decks.clone(), seed, true);
        if !self.edits.is_empty() {
            while game.state.opening().is_some() {
                let space = game
                    .action_space()
                    .ok_or("opening has no active action space")?;
                let index = space
                    .actions
                    .iter()
                    .position(|action| {
                        matches!(
                            action,
                            Action::ChooseMode { mode: 0, .. } | Action::Decline { .. }
                        )
                    })
                    .ok_or("opening does not offer keep or decline")?;
                game.step(index).map_err(|error| error.to_string())?;
            }
            game.edit_game_state(&self.edits)
                .map_err(|error| error.to_string())?;
        }
        if measure {
            game.ability_coverage = Some(Box::default());
        }
        Ok(Execution::Native(game))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureReceipt {
    pub schema_version: u32,
    pub contract_id: String,
    pub content_digest: String,
    pub reference: Option<String>,
    pub optimized: String,
    pub start: Start,
    pub game_seed: u64,
    pub choice_seed: u64,
    pub max_commands: usize,
    pub case_timeout_ms: u64,
    pub failing_step: usize,
    pub action_tape: Vec<Value>,
    pub last_matching_checkpoint: Option<Checkpoint>,
    pub error: String,
}

impl FailureReceipt {
    pub(super) fn new(
        start: Start,
        seed: u64,
        case_index: usize,
        max_commands: usize,
        case_timeout_ms: u64,
        reference: bool,
    ) -> Self {
        let case_index = case_index as u64;
        Self {
            schema_version: FAILURE_SCHEMA_VERSION,
            contract_id: CONTRACT_ID.into(),
            content_digest: default_content_pack().content_digest(),
            reference: reference.then(|| REFERENCE_ID.into()),
            optimized: OPTIMIZED_ID.into(),
            start,
            game_seed: mix_seed(seed, case_index * 2),
            choice_seed: mix_seed(seed, case_index * 2 + 1),
            max_commands,
            case_timeout_ms,
            failing_step: 0,
            action_tape: Vec::new(),
            last_matching_checkpoint: None,
            error: String::new(),
        }
    }

    pub(super) fn persist(&self, directory: &Path, case_index: usize) -> Result<PathBuf, String> {
        let path = directory.join(format!(
            "case-{case_index:04}-game-{}-choice-{}.json",
            self.game_seed, self.choice_seed
        ));
        atomic_write_json(&path, self)?;
        Ok(path)
    }

    fn compare(&self, observed: &Self, path: &Path) -> Result<String, String> {
        if self.action_tape != observed.action_tape
            || self.last_matching_checkpoint != observed.last_matching_checkpoint
            || self.failing_step != observed.failing_step
            || self.error != observed.error
        {
            return Err(format!(
                "{} failure reproduction drifted\nexpected_step={}\nactual_step={}\nexpected_error={}\nactual_error={}",
                path.display(), self.failing_step, observed.failing_step, self.error, observed.error
            ));
        }
        Ok(format!(
            "reproduced failure at step {}: {}",
            observed.failing_step, observed.error
        ))
    }
}

enum Execution {
    Native(Game),
    Paired(ConformancePair),
}

impl Execution {
    fn game(&self) -> &Game {
        match self {
            Self::Native(game) => game,
            Self::Paired(pair) => &pair.optimized,
        }
    }

    fn step(&mut self, index: usize, action: &Value) -> Result<Checkpoint, String> {
        match self {
            Self::Paired(pair) => pair.apply_semantic_action(action),
            Self::Native(game) => {
                game.step(index)
                    .map_err(|error| format!("AgentError: {error}"))?;
                checkpoint(game)
            }
        }
    }
}

struct Progress {
    receipt: FailureReceipt,
    deadline: Instant,
    finished: bool,
}

pub(super) struct CaseOutcome {
    pub commands: usize,
    pub counts: std::collections::BTreeMap<AbilityKey, AbilityCounts>,
    pub failure: Option<FailureReceipt>,
}

pub(super) enum CaseHandoff<'a> {
    Run {
        directory: &'a Path,
        index: usize,
    },
    Replay {
        path: &'a Path,
        expected: &'a FailureReceipt,
    },
}

impl CaseHandoff<'_> {
    fn hang(&self, receipt: &FailureReceipt) -> ! {
        let result = match self {
            Self::Run { directory, index } => receipt
                .persist(directory, *index)
                .and_then(|path| Err(format!("{}; replay {}", receipt.error, path.display()))),
            Self::Replay { path, expected } => expected.compare(receipt, path),
        };
        match result {
            Ok(message) => {
                println!("{message}");
                std::process::exit(0);
            }
            Err(error) => {
                eprintln!("semantic conformance failed: {error}");
                std::process::exit(1);
            }
        }
    }
}

fn run_case_with(
    receipt: FailureReceipt,
    measure: bool,
    handoff: CaseHandoff<'_>,
    mut after_step: impl FnMut(&mut Execution),
) -> CaseOutcome {
    let timeout = Duration::from_millis(receipt.case_timeout_ms);
    let progress = Mutex::new(Progress {
        receipt,
        deadline: Instant::now() + timeout,
        finished: false,
    });
    let changed = Condvar::new();
    thread::scope(|scope| {
        scope.spawn(|| {
            let mut progress = progress.lock().unwrap();
            while !progress.finished {
                let wait = progress.deadline.saturating_duration_since(Instant::now());
                if wait.is_zero() {
                    progress.receipt.error = "hang: case made no progress".into();
                    handoff.hang(&progress.receipt);
                }
                (progress, _) = changed.wait_timeout(progress, wait).unwrap();
            }
        });

        let (start, game_seed, choice_seed, reference, max_commands) = {
            let progress = progress.lock().unwrap();
            let receipt = &progress.receipt;
            (
                receipt.start.clone(),
                receipt.game_seed,
                receipt.choice_seed,
                receipt.reference.is_some(),
                receipt.max_commands,
            )
        };
        let mut execution = None;
        let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
            execution = Some(start.build(game_seed, measure, reference)?);
            let execution = execution.as_mut().unwrap();
            invariants::check(execution.game())?;
            let initial = checkpoint(execution.game())?;
            {
                let mut progress = progress.lock().unwrap();
                progress.receipt.last_matching_checkpoint = Some(initial);
                progress.deadline = Instant::now() + timeout;
            }
            let mut rng = ChaCha8Rng::seed_from_u64(choice_seed);
            for step in 0..max_commands {
                let game = execution.game();
                if game.is_game_over() {
                    break;
                }
                let space = game
                    .action_space()
                    .ok_or("game has no active action space")?;
                if space.actions.is_empty() {
                    return Err("game reached a nonterminal empty action space".into());
                }
                let index = rng.gen_range(0..space.actions.len());
                let (_, _, action) = selected_action(game, index)?;
                {
                    let mut progress = progress.lock().unwrap();
                    progress.deadline = Instant::now() + timeout;
                    progress.receipt.failing_step = step;
                    progress.receipt.action_tape.push(action.clone());
                }
                let checkpoint = execution.step(index, &action)?;
                after_step(execution);
                invariants::check(execution.game())?;
                progress.lock().unwrap().receipt.last_matching_checkpoint = Some(checkpoint);
            }
            Ok(())
        }));
        let mut progress = progress.lock().unwrap();
        progress.finished = true;
        changed.notify_one();
        let counts = match execution {
            Some(Execution::Native(game)) => game
                .ability_coverage
                .map(|sink| sink.counts)
                .unwrap_or_default(),
            _ => Default::default(),
        };
        let commands = progress.receipt.action_tape.len();
        let error = match result {
            Ok(Ok(())) => None,
            Ok(Err(error)) => Some(error),
            Err(payload) => Some(format!("panic: {}", panic_message(payload))),
        };
        let failure = error.map(|error| {
            progress.receipt.error = error;
            progress.receipt.clone()
        });
        CaseOutcome {
            commands,
            counts,
            failure,
        }
    })
}

pub(super) fn run_case(
    receipt: FailureReceipt,
    measure: bool,
    handoff: CaseHandoff<'_>,
) -> CaseOutcome {
    run_case_with(receipt, measure, handoff, |_| {})
}

pub fn fuzz(
    seed: u64,
    cases: usize,
    max_commands: usize,
    failure_directory: &Path,
) -> Result<FuzzSummary, String> {
    if cases == 0 || !(1..=2_000).contains(&max_commands) {
        return Err("fuzz cases and max_commands must be within bounded nonzero limits".into());
    }
    let orientations = [
        Orientation::UrLessonsVsGwAllies,
        Orientation::GwAlliesVsUrLessons,
        Orientation::ElementalLeftVsRight,
        Orientation::ElementalRightVsLeft,
        Orientation::SacrificeLeftVsRight,
        Orientation::SacrificeRightVsLeft,
    ];
    let mut commands = 0;
    for index in 0..cases {
        let start = Start::authored(orientations[index % orientations.len()])?;
        let receipt = FailureReceipt::new(
            start,
            seed,
            index,
            max_commands,
            DEFAULT_CASE_TIMEOUT_MS,
            true,
        );
        let outcome = run_case(
            receipt,
            false,
            CaseHandoff::Run {
                directory: failure_directory,
                index,
            },
        );
        if let Some(receipt) = outcome.failure {
            let path = receipt.persist(failure_directory, index)?;
            return Err(format!(
                "fuzz case {index} failed: {}; replay {}",
                receipt.error,
                path.display()
            ));
        }
        commands += outcome.commands;
    }
    Ok(FuzzSummary { cases, commands })
}

pub(super) fn replay_failure_receipt(
    path: &Path,
    receipt: &FailureReceipt,
) -> Result<String, String> {
    replay_failure_with(path, receipt, |_| {})
}

fn replay_failure_with(
    path: &Path,
    receipt: &FailureReceipt,
    after_step: impl FnMut(&mut Execution),
) -> Result<String, String> {
    if receipt.schema_version != FAILURE_SCHEMA_VERSION || receipt.contract_id != CONTRACT_ID {
        return Err("unsupported failure receipt contract".into());
    }
    if receipt.content_digest != default_content_pack().content_digest()
        || receipt
            .reference
            .as_deref()
            .is_some_and(|id| id != REFERENCE_ID)
        || receipt.optimized != OPTIMIZED_ID
    {
        return Err("failure receipt content or executor identity drift".into());
    }
    if !(1..=2_000).contains(&receipt.max_commands)
        || receipt.case_timeout_ms == 0
        || (receipt.reference.is_some() && !receipt.start.edits.is_empty())
    {
        return Err("invalid failure receipt bounds or start".into());
    }
    let mut replay = receipt.clone();
    replay.action_tape.clear();
    replay.failing_step = 0;
    replay.last_matching_checkpoint = None;
    replay.error.clear();
    let outcome = run_case_with(
        replay,
        receipt.reference.is_none(),
        CaseHandoff::Replay {
            path,
            expected: receipt,
        },
        after_step,
    );
    let observed = outcome
        .failure
        .ok_or_else(|| format!("{} no longer reproduces: {}", path.display(), receipt.error))?;
    receipt.compare(&observed, path)
}

pub(super) fn remove_receipt(path: &Path) -> Result<(), String> {
    fs::remove_file(path).map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probe(timeout_ms: u64) -> FailureReceipt {
        let start = Start {
            decks: ["one", "two"]
                .into_iter()
                .map(|name| PlayerConfig::new(name, [("Forest".into(), 24)].into()))
                .collect(),
            edits: Vec::new(),
        };
        FailureReceipt::new(start, 24301, 0, 1, timeout_ms, false)
    }

    #[test]
    fn panic_and_invariant_failures_replay_at_the_recorded_action() {
        let root = std::env::temp_dir().join(format!("bounded-cases-{}", std::process::id()));
        let break_invariant = |execution: &mut Execution| {
            let Execution::Native(game) = execution else {
                unreachable!()
            };
            let object = game.state.zones.zone_objects(
                crate::state::zone::ZoneType::Library,
                crate::state::game_object::PlayerId(0),
            )[0];
            // The original zone slot still exists, but this board row no longer
            // points at it. The harness must report the corrupt boundary.
            let row = &game.state[object];
            let permanent = crate::state::permanent::Permanent::new(row.id, object, row);
            game.state.permanents.push(Some(permanent));
        };
        let panic: fn(&mut Execution) = |_| panic!("bounded panic control");
        let cases: [(fn(&mut Execution), &str); 2] = [
            (panic, "panic: bounded panic control"),
            (break_invariant, "invariant: permanent missing"),
        ];
        for (index, (fault, expected)) in cases.into_iter().enumerate() {
            let outcome = run_case_with(
                probe(DEFAULT_CASE_TIMEOUT_MS),
                true,
                CaseHandoff::Run {
                    directory: &root,
                    index,
                },
                fault,
            );
            let receipt = outcome.failure.unwrap();
            assert!(receipt.error.starts_with(expected), "{}", receipt.error);
            assert_eq!(receipt.action_tape.len(), 1);
            let path = receipt.persist(&root, index).unwrap();
            let receipt: FailureReceipt = super::super::load_json(&path).unwrap();
            assert!(replay_failure_with(&path, &receipt, fault)
                .unwrap()
                .contains(expected));
            assert!(replay_failure_receipt(&path, &receipt)
                .unwrap_err()
                .contains("no longer reproduces"));
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn watchdog_child() {
        let Some(root) = std::env::var_os("MANAGYM_WATCHDOG_TEST_DIR").map(PathBuf::from) else {
            return;
        };
        let wait = |_: &mut Execution| thread::park_timeout(Duration::from_secs(3));
        if let Some(path) = std::env::var_os("MANAGYM_WATCHDOG_TEST_REPLAY").map(PathBuf::from) {
            let receipt: FailureReceipt = super::super::load_json(&path).unwrap();
            replay_failure_with(&path, &receipt, wait).unwrap();
        } else {
            run_case_with(
                probe(500),
                true,
                CaseHandoff::Run {
                    directory: &root,
                    index: 0,
                },
                wait,
            );
        }
        panic!("watchdog did not terminate the process");
    }

    #[test]
    fn watchdog_retains_the_stuck_action_and_replay_reproduces_it() {
        use std::process::Command;

        let root = std::env::temp_dir().join(format!("bounded-hang-{}", std::process::id()));
        let mut child = Command::new(std::env::current_exe().unwrap());
        child
            .args([
                "--exact",
                "conformance::bounded::tests::watchdog_child",
                "--nocapture",
            ])
            .env("MANAGYM_WATCHDOG_TEST_DIR", &root);
        let output = child.output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let path = fs::read_dir(&root).unwrap().next().unwrap().unwrap().path();
        let receipt: FailureReceipt = super::super::load_json(&path).unwrap();
        assert_eq!(receipt.action_tape.len(), 1);
        assert_eq!(receipt.error, "hang: case made no progress");
        assert!(receipt.last_matching_checkpoint.is_some());
        let output = child
            .env("MANAGYM_WATCHDOG_TEST_REPLAY", path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("reproduced failure at step 0"));
        fs::remove_dir_all(root).unwrap();
    }
}
