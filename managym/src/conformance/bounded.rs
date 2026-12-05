use std::{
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
pub const DEFAULT_CASE_TIMEOUT_MS: u64 = 30_000;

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

    fn build(&self, seed: u64, reference: bool) -> Result<Execution, String> {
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
        game.ability_coverage = Some(Box::default());
        Ok(Execution::Native(game))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Case {
    pub start: Start,
    pub game_seed: u64,
    pub choice_seed: u64,
    pub max_commands: usize,
    pub case_timeout_ms: u64,
    pub reference: Option<String>,
}

impl Case {
    pub(super) fn new(
        start: Start,
        seed: u64,
        identity: u64,
        max_commands: usize,
        case_timeout_ms: u64,
        reference: bool,
    ) -> Self {
        let stream = identity.wrapping_mul(2);
        Self {
            start,
            game_seed: mix_seed(seed, stream),
            choice_seed: mix_seed(seed, stream + 1),
            max_commands,
            case_timeout_ms,
            reference: reference.then(|| REFERENCE_ID.into()),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct FailureReceipt {
    pub schema_version: u32,
    pub contract_id: String,
    pub content_digest: String,
    pub optimized: String,
    #[serde(flatten)]
    pub case: Case,
    pub failing_step: usize,
    pub action_tape: Vec<Value>,
    pub last_matching_checkpoint: Option<Checkpoint>,
    pub error: String,
}

impl FailureReceipt {
    fn new(case: Case) -> Self {
        Self {
            schema_version: FAILURE_SCHEMA_VERSION,
            contract_id: CONTRACT_ID.into(),
            content_digest: default_content_pack().content_digest(),
            optimized: OPTIMIZED_ID.into(),
            case,
            failing_step: 0,
            action_tape: Vec::new(),
            last_matching_checkpoint: None,
            error: String::new(),
        }
    }

    pub(super) fn persist(&self, directory: &Path, label: &str) -> Result<PathBuf, String> {
        let path = directory.join(format!(
            "{label}-game-{}-choice-{}.json",
            self.case.game_seed, self.case.choice_seed
        ));
        atomic_write_json(&path, self)?;
        Ok(path)
    }

    fn persist_failure(&self, directory: &Path, label: &str) -> String {
        match self.persist(directory, label) {
            Ok(path) => format!("{}; replay {}", self.error, path.display()),
            Err(error) => format!("{}; could not write receipt: {error}", self.error),
        }
    }

    fn compare(&self, observed: &Self, path: &Path) -> Result<String, String> {
        if self.action_tape != observed.action_tape
            || self.last_matching_checkpoint != observed.last_matching_checkpoint
            || self.failing_step != observed.failing_step
            || (self.error != observed.error
                && !(self.error == "hang: case made no progress"
                    && observed.error == timeout_error(self.case.case_timeout_ms)))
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

pub(super) enum Execution {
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

fn timeout_error(timeout_ms: u64) -> String {
    format!("timeout: step exceeded {timeout_ms} ms")
}

pub(super) fn run_case(
    case: Case,
    on_timeout: impl FnOnce(&FailureReceipt) -> Result<String, String> + Send,
    mut after_step: impl FnMut(&mut Execution),
) -> CaseOutcome {
    let timeout = Duration::from_millis(case.case_timeout_ms);
    let progress = Mutex::new(Progress {
        receipt: FailureReceipt::new(case.clone()),
        deadline: Instant::now() + timeout,
        finished: false,
    });
    let changed = Condvar::new();
    thread::scope(|scope| {
        let (progress, changed) = (&progress, &changed);
        let timeout_ms = case.case_timeout_ms;
        scope.spawn(move || {
            let mut progress = progress.lock().unwrap();
            while !progress.finished {
                let wait = progress.deadline.saturating_duration_since(Instant::now());
                if wait.is_zero() {
                    progress.receipt.error = timeout_error(timeout_ms);
                    match on_timeout(&progress.receipt) {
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
                (progress, _) = changed.wait_timeout(progress, wait).unwrap();
            }
        });

        let mut execution = None;
        let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
            execution = Some(case.start.build(case.game_seed, case.reference.is_some())?);
            let execution = execution.as_mut().unwrap();
            invariants::check(execution.game())?;
            let initial = checkpoint(execution.game())?;
            {
                let mut progress = progress.lock().unwrap();
                progress.receipt.last_matching_checkpoint = Some(initial);
                progress.deadline = Instant::now() + timeout;
            }
            let mut rng = ChaCha8Rng::seed_from_u64(case.choice_seed);
            for step in 0..case.max_commands {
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
        let case = Case::new(
            start,
            seed,
            index as u64,
            max_commands,
            DEFAULT_CASE_TIMEOUT_MS,
            true,
        );
        let label = format!("case-{index:04}");
        let fail = |receipt: &FailureReceipt| {
            format!(
                "fuzz case {index} failed: {}",
                receipt.persist_failure(failure_directory, &label)
            )
        };
        let outcome = run_case(case, |receipt| Err(fail(receipt)), |_| {});
        if let Some(receipt) = outcome.failure {
            return Err(fail(&receipt));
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
    let case = &receipt.case;
    if receipt.content_digest != default_content_pack().content_digest()
        || case
            .reference
            .as_deref()
            .is_some_and(|id| id != REFERENCE_ID)
        || receipt.optimized != OPTIMIZED_ID
    {
        return Err("failure receipt content or executor identity drift".into());
    }
    if !(1..=2_000).contains(&case.max_commands)
        || case.case_timeout_ms == 0
        || (case.reference.is_some() && !case.start.edits.is_empty())
    {
        return Err("invalid failure receipt bounds or start".into());
    }
    let outcome = run_case(
        case.clone(),
        |observed| receipt.compare(observed, path),
        after_step,
    );
    let observed = outcome
        .failure
        .ok_or_else(|| format!("{} no longer reproduces: {}", path.display(), receipt.error))?;
    receipt.compare(&observed, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn probe(timeout_ms: u64) -> Case {
        let start = Start {
            decks: ["one", "two"]
                .into_iter()
                .map(|name| PlayerConfig::new(name, [("Forest".into(), 24)].into()))
                .collect(),
            edits: Vec::new(),
        };
        Case::new(start, 24301, 0, 1, timeout_ms, false)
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
            let label = format!("case-{index:04}");
            let outcome = run_case(
                probe(DEFAULT_CASE_TIMEOUT_MS),
                |receipt| Err(receipt.persist_failure(&root, &label)),
                fault,
            );
            let receipt = outcome.failure.unwrap();
            assert!(receipt.error.starts_with(expected), "{}", receipt.error);
            assert_eq!(receipt.action_tape.len(), 1);
            let path = receipt.persist(&root, &label).unwrap();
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
    fn paired_fuzz_failure_replays_at_the_recorded_action() {
        let case = Case::new(
            Start::authored(Orientation::UrLessonsVsGwAllies).unwrap(),
            24301,
            0,
            1,
            DEFAULT_CASE_TIMEOUT_MS,
            true,
        );
        let fault = |execution: &mut Execution| {
            assert!(matches!(execution, Execution::Paired(_)));
            panic!("paired replay control");
        };
        let receipt = run_case(case, |_| Err("unexpected timeout".into()), fault)
            .failure
            .unwrap();
        let json = serde_json::to_value(&receipt).unwrap();
        assert_eq!(json["reference"], REFERENCE_ID);
        let receipt: FailureReceipt = serde_json::from_value(json).unwrap();
        assert!(
            replay_failure_with(Path::new("paired.json"), &receipt, fault)
                .unwrap()
                .contains("panic: paired replay control")
        );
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
            run_case(
                probe(500),
                |receipt| Err(receipt.persist_failure(&root, "case-0000")),
                wait,
            );
        }
        panic!("watchdog did not terminate the process");
    }

    #[test]
    fn watchdog_retains_the_stuck_action_and_replay_reproduces_it() {
        use std::process::Command;

        let root = std::env::temp_dir().join(format!("bounded-timeout-{}", std::process::id()));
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
        assert_eq!(receipt.error, "timeout: step exceeded 500 ms");
        assert!(receipt.last_matching_checkpoint.is_some());
        // A saved v3 receipt used flat fields and the older timeout message.
        let mut legacy: Value = super::super::load_json(&path).unwrap();
        assert_eq!(legacy["schema_version"], 3);
        assert_eq!(legacy["game_seed"], receipt.case.game_seed);
        assert!(legacy.get("case").is_none());
        legacy["error"] = Value::String("hang: case made no progress".into());
        let legacy_path = root.join("legacy.json");
        atomic_write_json(&legacy_path, &legacy).unwrap();
        let output = child
            .env("MANAGYM_WATCHDOG_TEST_REPLAY", legacy_path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout).contains("reproduced failure at step 0"));
        fs::remove_dir_all(root).unwrap();
    }
}
