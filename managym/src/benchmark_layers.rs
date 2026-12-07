//! Opt-in layer attribution for bounded fixtures, never enabled in wheels.
//! Timers are inclusive and overlap (board includes dependency and clone time).
//! Allocation traffic is measured separately by `allocator`.

use crate::flow::statics::BoardReader;
use std::{
    cell::RefCell,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Instant,
};

/// One physical fill across all forks. Outcomes settle on the last drop.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct SyncBoardCounts {
    pub fills: u64,
    pub reused_by_rules: u64,
    /// At least one fork evicted the board. Neither sync counts as reuse.
    pub invalidated_unused: u64,
    /// All references disappeared without a revision eviction.
    pub discarded_unused: u64,
}

#[derive(Clone, Default, serde::Serialize)]
pub struct Metrics {
    pub boards: u64,
    pub enduring_story: SyncBoardCounts,
    pub day_night: SyncBoardCounts,
    /// Indexed battlefield sources examined per committed event (inclusive).
    pub trigger_sources: u64,
    /// Matched ordinary/granted battlefield occurrences before placement.
    /// Cast, graveyard and delayed trigger paths are not included.
    pub triggers_found: u64,
    /// `TriggerIndex` rebuilds (cache misses after a trigger or layer revision).
    pub trigger_indexes: u64,
    pub source_plans: u64,
    pub board_ns: u64,
    pub contexts_cloned: u64,
    pub clone_ns: u64,
    pub dependency_passes: u64,
    pub dependency_ns: u64,
    pub comparisons: u64,
    pub edges: u64,
    pub mana_invalidations: u64,
}

thread_local! {
    // A board retains its recording interval even if the benchmark resets
    // the counters or moves a fork to another thread before dropping it.
    static STORY: RefCell<Arc<Mutex<SyncBoardCounts>>> = Default::default();
    static DAY_NIGHT: RefCell<Arc<Mutex<SyncBoardCounts>>> = Default::default();
    #[cfg(debug_assertions)]
    static VALIDATING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static METRICS: RefCell<Metrics> = RefCell::new(Metrics::default());
}

pub fn reset() {
    STORY.replace(Default::default());
    DAY_NIGHT.replace(Default::default());
    METRICS.with(|m| *m.borrow_mut() = Metrics::default());
}

pub fn snapshot() -> Metrics {
    let mut metrics = METRICS.with(|m| m.borrow().clone());
    metrics.enduring_story = STORY.with_borrow(|counts| counts.lock().unwrap().clone());
    metrics.day_night = DAY_NIGHT.with_borrow(|counts| counts.lock().unwrap().clone());
    metrics
}

#[cfg(debug_assertions)]
pub(crate) fn validating_board() -> impl Drop {
    struct Validation(bool);
    impl Drop for Validation {
        fn drop(&mut self) {
            VALIDATING.set(self.0);
        }
    }
    Validation(VALIDATING.replace(true))
}

pub(crate) struct SyncBoardFill {
    counts: Arc<Mutex<SyncBoardCounts>>,
    read: AtomicBool,
    invalidated: AtomicBool,
}

impl SyncBoardFill {
    pub(crate) fn new(reader: BoardReader) -> Option<Self> {
        let counts = match reader {
            BoardReader::Rules => return None,
            BoardReader::EnduringStory => &STORY,
            BoardReader::DayNight => &DAY_NIGHT,
        }
        .with_borrow(Arc::clone);
        counts.lock().unwrap().fills += 1;
        Some(Self {
            counts,
            read: false.into(),
            invalidated: false.into(),
        })
    }

    pub(crate) fn read(&self) {
        #[cfg(debug_assertions)]
        if VALIDATING.get() {
            return;
        }
        self.read.store(true, Ordering::Relaxed);
    }

    pub(crate) fn invalidate(&self) {
        self.invalidated.store(true, Ordering::Relaxed);
    }
}

impl Drop for SyncBoardFill {
    fn drop(&mut self) {
        let mut counts = self.counts.lock().unwrap();
        if *self.read.get_mut() {
            counts.reused_by_rules += 1;
        } else if *self.invalidated.get_mut() {
            counts.invalidated_unused += 1;
        } else {
            counts.discarded_unused += 1;
        }
    }
}

/// Eight isolated pool writes and taps on cloned, warmed fixture boards.
/// This attributes cache work; whole-action costs belong to the step trace.
pub fn probe(game: &mut crate::Game, id: crate::state::game_object::PermanentId) {
    use crate::state::{game_object::PlayerId, mana::Mana};
    for operation in ["mana", "tap"] {
        for sample in 0..8 {
            let mut branch = game.clone();
            branch.characteristics(id);
            reset();
            crate::allocator::start();
            let start = Instant::now();
            if operation == "mana" {
                *branch.state.mana_pool_mut(PlayerId(0)) = Mana::parse("RR").into();
            } else {
                branch.state.tap(id);
            }
            branch.characteristics(id);
            let elapsed = start.elapsed().as_nanos();
            let traffic = crate::allocator::stop();
            println!(
                "{}",
                serde_json::json!({"probe":operation, "sample":sample,
                "elapsed_ns":elapsed, "metrics":snapshot(),
                "allocation_count":traffic.0, "allocated_bytes":traffic.1})
            );
        }
    }
}

pub(crate) fn record(f: impl FnOnce(&mut Metrics)) {
    METRICS.with(|m| f(&mut m.borrow_mut()));
}

pub(crate) struct Timer(Instant, fn(&mut Metrics, u64));

impl Timer {
    pub(crate) fn new(record: fn(&mut Metrics, u64)) -> Self {
        Self(Instant::now(), record)
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        record(|m| self.1(m, self.0.elapsed().as_nanos() as u64));
    }
}

/// Recompute block or priority offers without observation construction or cache resets.
pub fn actions(
    game: &crate::Game,
    player: crate::state::game_object::PlayerId,
) -> Vec<crate::agent::action::Action> {
    if let Some(crate::agent::action::Action::DeclareBlocker {
        blocker,
        player: defender,
        ..
    }) = game.action_space().and_then(|s| s.actions.first())
    {
        return game.block_actions(*defender, *blocker);
    }
    game.compute_player_actions(player)
}

/// Re-enumerate the first target clause in the eight single-target casting fixtures.
pub fn cast_targets(game: &crate::Game) -> Vec<crate::agent::action::Action> {
    let Some(crate::flow::game::PendingChoice::ChooseTargets { targeting, .. }) =
        &game.pending_choice
    else {
        panic!("quality-targets must be choosing targets");
    };
    let spell = targeting.cast.spell(&game.state[targeting.object]);
    let requirements = spell.target_requirements_for_modes(&targeting.chosen_modes);
    let requirement = &requirements[targeting.targets.clause];
    assert_eq!(
        (
            requirement.min_for(i32::from(targeting.cast.x), targeting.cast.kicked),
            requirement.max_for(i32::from(targeting.cast.x), targeting.cast.kicked),
        ),
        (1, 1)
    );
    game.legal_spell_targets(targeting.player, targeting.object, spell, requirement)
        .map(|target| crate::agent::action::Action::ChooseTarget {
            player: targeting.player,
            target,
        })
        .collect()
}

/// Read one object, then the complete board through the shared scan.
pub fn characteristics(game: &crate::Game) -> usize {
    use crate::state::game_object::PermanentId;
    let ids: Vec<_> = game
        .state
        .permanents
        .iter()
        .enumerate()
        .filter_map(|(i, p)| p.as_ref().map(|_| PermanentId(i)))
        .collect();
    if let Some(&id) = ids.first() {
        std::hint::black_box(game.characteristics(id));
    }
    game.characteristics_many(ids.iter().copied())
        .map(std::hint::black_box)
        .count()
}

/// One controlled event, using the ordinary indexed matcher. The caller forks
/// first: this intentionally leaves the resulting triggers pending.
pub fn triggers(game: &mut crate::Game, event: crate::flow::event::GameEvent) {
    game.state.pending_events.push(event);
    game.process_game_events();
}
