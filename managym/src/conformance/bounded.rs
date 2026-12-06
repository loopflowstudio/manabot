use std::{
    panic::{catch_unwind, AssertUnwindSafe},
    path::{Path, PathBuf},
    sync::{Condvar, Mutex},
    thread,
    time::Duration,
};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    atomic_write_json, checkpoint,
    differential::{
        check_noop_write_silence, check_replacement_and_prohibition_invariants, LifeBaseline,
    },
    invariants, panic_message, player_configs, selected_action, semantic_action_index, Checkpoint,
    ConformancePair, FuzzSummary, Orientation, CONTRACT_ID, OPTIMIZED_ID, REFERENCE_ID,
};
use crate::{
    agent::action::{Action, ActionSpace},
    cards::content_pack::default_content_pack,
    flow::{
        ability_coverage::{AbilityCounts, CoverageKey},
        game::Game,
        search::mix_seed,
        state_edit::GameStateEdit,
    },
    state::{
        game_object::PlayerId,
        permanent::CounterKind,
        player::{GameSetup, ManaFloats, PlayerConfig},
    },
};

const FAILURE_SCHEMA_VERSION: u32 = 3;
const PROBE_INTERVAL: usize = 16;
pub const DEFAULT_CASE_TIMEOUT_MS: u64 = 30_000;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Start {
    pub decks: Vec<PlayerConfig>,
    pub edits: Vec<GameStateEdit>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub post_counters: Vec<PermanentCounters>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mana_floats: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermanentCounters {
    pub player: usize,
    pub name: String,
    pub counter: CounterKind,
    pub count: i32,
}

impl Start {
    fn authored(orientation: Orientation) -> Result<Self, String> {
        Ok(Self {
            decks: player_configs(orientation)?,
            edits: Vec::new(),
            post_counters: Vec::new(),
            mana_floats: false,
        })
    }

    fn build(&self, seed: u64, reference: bool) -> Result<Execution, String> {
        if reference {
            return ConformancePair::from_configs(self.decks.clone(), seed).map(Execution::Paired);
        }
        let mut setup = GameSetup::from(self.decks.clone());
        if self.mana_floats {
            setup.mana_floats = [ManaFloats::All; 2];
        }
        let mut game = Game::new(setup, seed, true);
        if !self.edits.is_empty() || !self.post_counters.is_empty() {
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
        if !self.post_counters.is_empty() {
            let mut edits = Vec::new();
            for counters in &self.post_counters {
                let first = edits.len();
                edits.extend(game.state.permanents.iter().flatten().filter_map(|row| {
                    (row.controller == PlayerId(counters.player)
                        && game.state[row.object].name == counters.name)
                        .then_some(GameStateEdit::SetCounters {
                            permanent: row.id.0 as i32,
                            counter: counters.counter,
                            count: counters.count,
                        })
                }));
                if edits.len() == first {
                    return Err(format!(
                        "post_counters: player {} controls no permanent named {:?}",
                        counters.player, counters.name
                    ));
                }
            }
            game.edit_game_state(&edits)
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
    started: Option<Duration>,
    finished: bool,
}

pub(super) struct CaseOutcome {
    pub commands: usize,
    probe_samples: usize,
    pub counts: std::collections::BTreeMap<CoverageKey, AbilityCounts>,
    pub failure: Option<FailureReceipt>,
    slowest_step: Option<(usize, Duration)>,
}

fn timeout_error(timeout_ms: u64) -> String {
    format!("timeout: step exceeded {timeout_ms} ms")
}

#[cfg(unix)]
pub(super) fn case_clock() -> Duration {
    let mut time = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    // SAFETY: time points to writable storage for one timespec.
    let status = unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut time) };
    assert_eq!(status, 0, "cannot read process CPU time");
    Duration::new(time.tv_sec as u64, time.tv_nsec as u32)
}

#[cfg(not(unix))]
pub(super) fn case_clock() -> Duration {
    use std::time::Instant;

    static ORIGIN: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    ORIGIN.get_or_init(Instant::now).elapsed()
}

fn step_timing(step: usize, elapsed: Duration) -> String {
    let clock = if cfg!(unix) { "CPU" } else { "wall" };
    format!(
        "step {step} ({:.2} ms {clock})",
        elapsed.as_secs_f64() * 1_000.0
    )
}

pub(super) enum Actions<'a> {
    Choose(&'a mut dyn FnMut(&Game, &ActionSpace, &mut ChaCha8Rng) -> Option<usize>),
    Replay(&'a [Value]),
}

fn check_sampled_proposals(game: &Game, choice_seed: u64, commands: usize) -> Result<(), String> {
    let seed = mix_seed(choice_seed, commands as u64);
    let context = |kind, error| format!("differential {kind} after {commands} commands: {error}");
    check_noop_write_silence(game).map_err(|error| context("no-op", error))?;
    check_replacement_and_prohibition_invariants(game, seed)
        .map_err(|error| context("replacement", error))?;
    #[cfg(test)]
    if tests::FAIL_PROBE_SEED.get() == Some(seed) {
        return Err(context("replacement", "injected probe failure".into()));
    }
    Ok(())
}

pub(super) fn run_case(
    case: Case,
    mut actions: Actions<'_>,
    clock: impl Fn() -> Duration + Sync,
    on_timeout: impl Fn(&FailureReceipt, Duration) -> Result<String, String> + Sync,
    mut after_step: impl FnMut(&mut Execution),
) -> CaseOutcome {
    let timeout = Duration::from_millis(case.case_timeout_ms);
    let progress = Mutex::new(Progress {
        receipt: FailureReceipt::new(case.clone()),
        started: Some(clock()),
        finished: false,
    });
    let changed = Condvar::new();
    let stop = |progress: &mut Progress, elapsed| {
        progress.receipt.error = timeout_error(case.case_timeout_ms);
        match on_timeout(&progress.receipt, elapsed) {
            Ok(message) => {
                println!("{message}");
                std::process::exit(0);
            }
            Err(error) => {
                eprintln!("semantic conformance failed: {error}");
                std::process::exit(1);
            }
        }
    };
    thread::scope(|scope| {
        scope.spawn(|| {
            let mut progress = progress.lock().unwrap();
            while !progress.finished {
                if let Some(started) = progress.started {
                    let elapsed = clock().saturating_sub(started);
                    if elapsed >= timeout {
                        stop(&mut progress, elapsed);
                    }
                    // Wall time only schedules the next sample of the budget clock.
                    let wait = (timeout - elapsed).max(Duration::from_millis(1));
                    (progress, _) = changed.wait_timeout(progress, wait).unwrap();
                } else {
                    progress = changed.wait(progress).unwrap();
                }
            }
        });

        let mut execution = None;
        let mut slowest_step = None;
        let mut probe_samples = 0;
        let result = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
            execution = Some(case.start.build(case.game_seed, case.reference.is_some())?);
            let execution = execution.as_mut().unwrap();
            let life_baseline = LifeBaseline::capture(execution.game());
            invariants::check(execution.game(), &life_baseline)?;
            check_sampled_proposals(execution.game(), case.choice_seed, 0)?;
            probe_samples += 1;
            let initial = checkpoint(execution.game())?;
            {
                let mut progress = progress.lock().unwrap();
                let elapsed = clock().saturating_sub(progress.started.take().unwrap());
                if elapsed >= timeout {
                    stop(&mut progress, elapsed);
                }
                progress.receipt.last_matching_checkpoint = Some(initial);
            }
            let mut rng = ChaCha8Rng::seed_from_u64(case.choice_seed);
            let mut commands = 0;
            for step in 0..case.max_commands {
                let game = execution.game();
                if game.is_game_over() {
                    if matches!(&actions, Actions::Replay(tape) if step < tape.len()) {
                        return Err(format!("game ended before recorded action at step {step}"));
                    }
                    break;
                }
                let space = game
                    .action_space()
                    .ok_or("game has no active action space")?;
                if space.actions.is_empty() {
                    return Err("game reached a nonterminal empty action space".into());
                }
                let (index, action) = match &mut actions {
                    Actions::Replay(tape) => {
                        // Check the next decision even if the failure left no action to record.
                        let Some(action) = tape.get(step) else {
                            break;
                        };
                        (semantic_action_index(game, action)?, action.clone())
                    }
                    Actions::Choose(choose) => {
                        let Some(index) = choose(game, space, &mut rng) else {
                            break;
                        };
                        (index, selected_action(game, index)?.2)
                    }
                };
                {
                    let mut progress = progress.lock().unwrap();
                    progress.receipt.failing_step = step;
                    progress.receipt.action_tape.push(action.clone());
                    progress.started = Some(clock());
                    changed.notify_one();
                }
                let checkpoint = execution.step(index, &action)?;
                after_step(execution);
                invariants::check(execution.game(), &life_baseline)?;
                commands += 1;
                if commands % PROBE_INTERVAL == 0 {
                    check_sampled_proposals(execution.game(), case.choice_seed, commands)?;
                    probe_samples += 1;
                }
                let mut progress = progress.lock().unwrap();
                let elapsed = clock().saturating_sub(progress.started.take().unwrap());
                if elapsed >= timeout {
                    stop(&mut progress, elapsed);
                }
                progress.receipt.last_matching_checkpoint = Some(checkpoint);
                if slowest_step.is_none_or(|(_, previous)| elapsed > previous) {
                    slowest_step = Some((step, elapsed));
                }
            }
            // Coverage can stop before the cap, and replay stops at the end
            // of its tape. Both must probe that same completed boundary.
            if commands % PROBE_INTERVAL != 0 {
                {
                    let mut progress = progress.lock().unwrap();
                    progress.started = Some(clock());
                    changed.notify_one();
                }
                check_sampled_proposals(execution.game(), case.choice_seed, commands)?;
                probe_samples += 1;
                let mut progress = progress.lock().unwrap();
                let elapsed = clock().saturating_sub(progress.started.take().unwrap());
                if elapsed >= timeout {
                    stop(&mut progress, elapsed);
                }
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
            probe_samples,
            counts,
            failure,
            slowest_step,
        }
    })
}

fn choose_uniform(_: &Game, space: &ActionSpace, rng: &mut ChaCha8Rng) -> Option<usize> {
    Some(rng.gen_range(0..space.actions.len()))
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
    let mut probe_samples = 0;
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
        let outcome = run_case(
            case,
            Actions::Choose(&mut choose_uniform),
            case_clock,
            |receipt, _| Err(fail(receipt)),
            |_| {},
        );
        if let Some(receipt) = outcome.failure {
            return Err(fail(&receipt));
        }
        commands += outcome.commands;
        probe_samples += outcome.probe_samples;
    }
    Ok(FuzzSummary {
        cases,
        commands,
        probe_samples,
    })
}

pub(super) fn replay_failure_receipt(
    path: &Path,
    receipt: &FailureReceipt,
) -> Result<String, String> {
    replay_failure_with(path, receipt, case_clock, |_| {})
}

pub(super) fn replay_failure_with(
    path: &Path,
    receipt: &FailureReceipt,
    clock: impl Fn() -> Duration + Sync,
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
        || receipt.action_tape.len() > case.max_commands
        || (case.reference.is_some()
            && (!case.start.edits.is_empty()
                || !case.start.post_counters.is_empty()
                || case.start.mana_floats))
    {
        return Err("invalid failure receipt bounds or start".into());
    }
    let timeout = receipt.error == timeout_error(case.case_timeout_ms);
    let outcome = run_case(
        case.clone(),
        Actions::Replay(&receipt.action_tape),
        clock,
        |observed, elapsed| {
            if !timeout {
                return Err(format!("replay timed out: {}", observed.error));
            }
            let timing = if observed.action_tape.is_empty() {
                format!("setup ({:.2} ms)", elapsed.as_secs_f64() * 1_000.0)
            } else {
                step_timing(observed.failing_step, elapsed)
            };
            Ok(format!(
                "reproduced timeout at {timing}: {}",
                observed.error
            ))
        },
        after_step,
    );
    if timeout && outcome.failure.is_none() {
        let slowest = outcome.slowest_step.map_or_else(
            || "no recorded actions".to_owned(),
            |(step, elapsed)| format!("slowest {}", step_timing(step, elapsed)),
        );
        return Ok(format!(
            "{} no longer times out ({slowest})",
            path.display()
        ));
    }
    let observed = outcome
        .failure
        .ok_or_else(|| format!("{} no longer reproduces: {}", path.display(), receipt.error))?;
    receipt.compare(&observed, path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        cell::Cell,
        fs,
        sync::atomic::{AtomicU64, Ordering},
    };

    thread_local! {
        pub(super) static FAIL_PROBE_SEED: Cell<Option<u64>> = const { Cell::new(None) };
    }

    fn probe(timeout_ms: u64) -> Case {
        let start = Start {
            decks: ["one", "two"]
                .into_iter()
                .map(|name| PlayerConfig::new(name, [("Forest".into(), 24)].into()))
                .collect(),
            edits: Vec::new(),
            post_counters: Vec::new(),
            mana_floats: false,
        };
        Case::new(start, 24301, 0, 1, timeout_ms, false)
    }

    #[test]
    fn native_receipt_round_trips_mana_floats_but_paired_replay_rejects_them() {
        let mut case = probe(DEFAULT_CASE_TIMEOUT_MS);
        let old = serde_json::to_value(&case.start).unwrap();
        assert!(old.get("mana_floats").is_none());
        let old: Start = serde_json::from_value(old).unwrap();
        assert!(!old.mana_floats);
        assert_eq!(
            old.build(case.game_seed, false).unwrap().game().mana_floats,
            [ManaFloats::Off; 2],
        );

        case.start.mana_floats = true;
        let receipt = serde_json::to_value(FailureReceipt::new(case)).unwrap();
        assert_eq!(receipt["schema_version"], 3);
        assert_eq!(receipt["start"]["mana_floats"], true);
        let mut restored: FailureReceipt = serde_json::from_value(receipt).unwrap();
        let execution = restored
            .case
            .start
            .build(restored.case.game_seed, false)
            .unwrap();
        assert_eq!(execution.game().mana_floats, [ManaFloats::All; 2]);

        restored.case.reference = Some(REFERENCE_ID.into());
        assert_eq!(
            replay_failure_receipt(Path::new("paired.json"), &restored).unwrap_err(),
            "invalid failure receipt bounds or start",
        );
    }

    #[test]
    fn start_counts_are_applied_to_each_matching_permanent_after_moves() {
        let mut start = probe(DEFAULT_CASE_TIMEOUT_MS).start;
        for player in [0, 0, 1] {
            start.edits.push(GameStateEdit::MoveToBattlefield {
                player,
                name: "Forest".into(),
                zone: None,
                controller: None,
                ready: true,
                tapped: false,
                attached_to: None,
            });
        }
        let old = serde_json::to_value(&start).unwrap();
        assert!(old.get("post_counters").is_none());
        assert_eq!(start, serde_json::from_value(old).unwrap());

        start.post_counters.push(PermanentCounters {
            player: 0,
            name: "Forest".into(),
            counter: CounterKind::PlusOnePlusOne,
            count: 3,
        });
        let receipt = FailureReceipt::new(Case::new(
            start.clone(),
            24301,
            0,
            1,
            DEFAULT_CASE_TIMEOUT_MS,
            false,
        ));
        let restored: FailureReceipt =
            serde_json::from_value(serde_json::to_value(receipt).unwrap()).unwrap();
        let execution = restored
            .case
            .start
            .build(restored.case.game_seed, false)
            .unwrap();
        let counts = execution
            .game()
            .state
            .permanents
            .iter()
            .flatten()
            .map(|row| row.counter_count(CounterKind::PlusOnePlusOne))
            .collect::<Vec<_>>();
        assert_eq!(counts, [3, 3, 0]);

        start.post_counters[0].name = "Island".into();
        assert!(start
            .build(24301, false)
            .err()
            .unwrap()
            .contains("controls no permanent named"));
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
                Actions::Choose(&mut choose_uniform),
                case_clock,
                |receipt, _| Err(receipt.persist_failure(&root, &label)),
                fault,
            );
            let receipt = outcome.failure.unwrap();
            assert!(receipt.error.starts_with(expected), "{}", receipt.error);
            assert_eq!(receipt.action_tape.len(), 1);
            let path = receipt.persist(&root, &label).unwrap();
            let receipt: FailureReceipt = super::super::load_json(&path).unwrap();
            assert!(replay_failure_with(&path, &receipt, case_clock, fault)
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
        let receipt = run_case(
            case,
            Actions::Choose(&mut choose_uniform),
            case_clock,
            |_, _| Err("unexpected timeout".into()),
            fault,
        )
        .failure
        .unwrap();
        let json = serde_json::to_value(&receipt).unwrap();
        assert_eq!(json["reference"], REFERENCE_ID);
        let receipt: FailureReceipt = serde_json::from_value(json).unwrap();
        assert!(
            replay_failure_with(Path::new("paired.json"), &receipt, case_clock, fault)
                .unwrap()
                .contains("panic: paired replay control")
        );
    }

    #[test]
    fn differential_probe_failures_replay_at_setup_interval_and_early_stop() {
        let root = std::env::temp_dir().join(format!("bounded-probes-{}", std::process::id()));
        let mut case = probe(DEFAULT_CASE_TIMEOUT_MS);
        case.max_commands = 32;
        for boundary in [0_usize, 16, 17] {
            FAIL_PROBE_SEED.set(Some(mix_seed(case.choice_seed, boundary as u64)));
            let mut chosen = 0;
            let receipt = run_case(
                case.clone(),
                Actions::Choose(&mut |game, space, rng| {
                    if chosen == 17 {
                        return None;
                    }
                    chosen += 1;
                    choose_uniform(game, space, rng)
                }),
                case_clock,
                |_, _| Err("unexpected timeout".into()),
                |_| {},
            )
            .failure
            .expect("sampled boundary must surface the injected failure");
            let error = format!(
                "differential replacement after {boundary} commands: injected probe failure"
            );
            assert_eq!(receipt.error, error);
            assert_eq!(receipt.action_tape.len(), boundary);
            let step = boundary.saturating_sub(1);
            assert_eq!(receipt.failing_step, step);
            let path = receipt
                .persist(&root, &format!("probe-{boundary}"))
                .unwrap();
            let receipt: FailureReceipt = super::super::load_json(&path).unwrap();
            assert_eq!(
                replay_failure_receipt(&path, &receipt).unwrap(),
                format!("reproduced failure at step {step}: {error}")
            );
            FAIL_PROBE_SEED.set(None);
        }
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn stuck_game_replays_after_the_last_recorded_action() {
        for (remove_space, expected) in [
            (true, "game has no active action space"),
            (false, "game reached a nonterminal empty action space"),
        ] {
            let mut case = probe(DEFAULT_CASE_TIMEOUT_MS);
            case.max_commands = 2;
            let fault = |execution: &mut Execution| {
                let Execution::Native(game) = execution else {
                    unreachable!()
                };
                if remove_space {
                    game.clear_published_decision();
                } else {
                    game.action_space_mut().unwrap().actions.clear();
                }
            };
            let receipt = run_case(
                case,
                Actions::Choose(&mut choose_uniform),
                case_clock,
                |_, _| Err("unexpected timeout".into()),
                fault,
            )
            .failure
            .unwrap();
            assert_eq!(receipt.error, expected);
            assert_eq!(receipt.action_tape.len(), 1);
            let json = serde_json::to_value(&receipt).unwrap();
            assert_eq!(json["schema_version"], 3);
            let receipt: FailureReceipt = serde_json::from_value(json).unwrap();
            assert_eq!(
                replay_failure_with(Path::new("stuck.json"), &receipt, case_clock, fault).unwrap(),
                format!("reproduced failure at step 0: {expected}")
            );
        }
    }

    #[test]
    fn watchdog_child() {
        let Some(root) = std::env::var_os("MANAGYM_WATCHDOG_TEST_DIR").map(PathBuf::from) else {
            return;
        };
        let cpu_ms = AtomicU64::new(0);
        let clock = || Duration::from_millis(cpu_ms.load(Ordering::Relaxed));
        let time_out = || {
            cpu_ms.store(600, Ordering::Relaxed);
            thread::sleep(Duration::from_secs(3));
            panic!("watchdog did not terminate the process");
        };
        if let Some(path) = std::env::var_os("MANAGYM_WATCHDOG_TEST_REPLAY").map(PathBuf::from) {
            let receipt: FailureReceipt = super::super::load_json(&path).unwrap();
            replay_failure_with(&path, &receipt, clock, |_| time_out()).unwrap();
        } else {
            let mut case = probe(500);
            case.max_commands = 2;
            let mut steps = 0;
            run_case(
                case,
                Actions::Choose(&mut choose_uniform),
                clock,
                |receipt, _| Err(receipt.persist_failure(&root, "case-0000")),
                |_| {
                    steps += 1;
                    if steps == 2 {
                        time_out();
                    }
                },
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
        assert_eq!(receipt.action_tape.len(), 2);
        assert_eq!(receipt.failing_step, 1);
        assert_eq!(receipt.error, "timeout: step exceeded 500 ms");
        assert!(receipt.last_matching_checkpoint.is_some());
        let output = child
            .env("MANAGYM_WATCHDOG_TEST_REPLAY", &path)
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert!(String::from_utf8_lossy(&output.stdout)
            .contains("reproduced timeout at step 0 (600.00 ms"));

        let json: Value = super::super::load_json(&path).unwrap();
        assert_eq!(json["schema_version"], 3);
        assert_eq!(json["game_seed"], receipt.case.game_seed);
        assert!(json.get("case").is_none());
        let mut receipt = receipt;
        receipt.case.max_commands = 3;
        let mut steps = 0;
        let message =
            replay_failure_with(&path, &receipt, || Duration::ZERO, |_| steps += 1).unwrap();
        assert!(message.contains("no longer times out (slowest step"));
        assert_eq!(steps, receipt.action_tape.len());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn watchdog_allows_wall_time_without_budget_clock_progress() {
        let outcome = run_case(
            probe(10),
            Actions::Choose(&mut choose_uniform),
            || Duration::ZERO,
            |_, _| Err("unexpected timeout while the CPU clock was stationary".into()),
            |_| thread::sleep(Duration::from_millis(40)),
        );
        assert!(outcome.failure.is_none());
        assert_eq!(outcome.commands, 1);
    }
}
