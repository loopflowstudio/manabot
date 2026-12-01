# MTG-564: Auto-disarm watchdog game journaling after transient slow-step recovery

## Outcome

A `diagnostics="standard"` run that the watchdog escalates (slow rate, as at
u134 of `fdn-tla@40902`, or a stall) writes `PRODUCER.snapshot.json`,
`stacks.txt`, an `escalations.jsonl` row and a journaled `PRODUCER.jsonl` for
the recovery window, then returns to `"standard"` once the escalated
operation completes a clean run. After that, captures stop journaling, stop
`semantic_decision_frames_json` on isolated steps, turn off the native profiler
they turned on, and `per_step=True` operations stop writing `operation.json`.
Explicit `level="detailed"`, `escalate()` and `diagnostics.request` stay
detailed for the run. A hang, raise or `os._exit` while escalated never stands
down and leaves the snapshot and journal on disk.

Evidence: the slow step took 333.6 s against `stall_seconds=600`, so slow-rate
detection (`Diagnostics._progress`) escalated; journaling then raised
non-stepping overhead ~70× (0.31 → 18–37 s/update) for the rest of the run.

## Done when

1. Transient slow-rate or stall escalation → snapshot, stacks, escalate row,
   journal across the recovery window → level back to `"standard"` with a
   disarm row in `escalations.jsonl`.
2. On the next native boundary after disarm, `RecordedVectorEnv` and
   `ScalarCapture` drop a watch-owned journal (and stale `_boundary` /
   `_call_evidence`), call `native.disable_profiler()` only if they enabled it,
   clear `record_games` they set, and stop isolated-step frame requests.
3. Hang / raise / crash while escalated: no disarm; replayable evidence.
4. Requested detailed (constructor, `escalate()`, `diagnostics.request`),
   caller `journal_path=`, Command journals and `Env(enable_profiler=True)` are
   never disabled by recovery.
5. **Latest escalation wins**: a second escalation in one run re-arms cleanly
   and replaces `PRODUCER.snapshot.json` / `PRODUCER.jsonl`;
   `escalations.jsonl` keeps the full history. Docs say so. A run whose level
   is detailed only because it is being watched keeps its evidence through
   `CaptureScope.retire_cursors()`.

Acceptance check:

```bash
uv sync --locked --python 3.13 --extra dev --no-install-package managym
UV_NO_SYNC=1 uv run --extra dev maturin develop --manifest-path managym/Cargo.toml --features python
UV_NO_SYNC=1 uv run python scripts/public_api.py check
UV_NO_SYNC=1 uv run --extra dev pytest tests/env/test_diagnostics.py \
  tests/env/test_game_record_writer.py tests/training/test_training_game_journals.py \
  tests/test_public_api_contract.py -q
(cd managym && cargo test --lib profiler)
```

The training test drives a self-play-shaped `CaptureScope` + `RecordedVectorEnv`
(`step_isolated_into_buffers`): frame-call count 0 before the slow u134,
> 0 during u135 (replayable `vector.jsonl`), 0 from u136; `profiler_enabled`
back to `False`; `operation.json` sequence stops growing on `per_step`
operations; evidence intact after `retire_cursors()`.

## Design (revised from `scratch/concept-review.html`, 2026-12-01)

The review kept: owner-thread deferral of journal changes, the native
`disable_profiler` / `profiler_enabled` pair, and suppressing slow-rate checks
and EMA folding while an automatic escalation is open (the fix for the
journaling feedback loop). It replaced the plan's flag-heavy state machines
with the shapes below. Headless run: recommended directions taken; marked
**[review]** for `ship-review`.

### Diagnostics (`managym/diagnostics.py`)

- `self.requested: Level` — set by the constructor, raised to `"detailed"` by
  public `escalate()` and `diagnostics.request`; never lowered.
- `self._escalation: Escalation | None` — the open automatic escalation:
  `@dataclass Escalation(reason, operation, sequence, progressed=False)`;
  `operation` is the name written in the escalate row, `sequence` the marker
  count when raised.
- `level` becomes a read-only property: `"detailed"` if requested is detailed
  or an escalation is open, else `requested`. Existing readers unchanged.
- The watchdog (`check()` stall, `_progress()` slow rate) calls a private
  `_escalate(reason, automatic=True)`; public `escalate()` (and
  `diagnostics.request`) raises `requested` to `"detailed"` and clears any open
  `self._escalation` without writing a disarm row, so a pinned run never disarms
  or emits a spurious disarm row later.
- **Closing rule [review]**: an open escalation closes when a non-`per_step`
  operation that *started after* it (`started sequence > escalation.sequence`)
  returns cleanly within `stall_seconds` and either has the escalation's
  operation name or reported progress; an escalation raised outside any
  operation closes at the next healthy top-level `progress()`. Raise, hang or
  crash closes nothing; a new watchdog escalation replaces the open record.
  Closing appends the disarm row and calls `capture.disable_journal()` on live
  captures. Passed over: the old plan's `slow_rate`/`stall` modes, public
  `recovery_windows`, and a cap of 5 operations encoding self-play's phase list
  (same outcome on every walked case, more state, new public surface). Known
  consequence: a one-off stalled phase with no repeat and no `progress()`
  stays detailed (today's behavior).
- Rows: `{"event": "escalate" | "disarm", "automatic": bool, "reason",
  "timestamp", "operation"}`; an old row without `event` reads as an
  escalation. Existing readers index `reason`/`operation`/`timestamp` only.

### Captures (`managym/recording.py`)

- `_watch_path: Path | None` — the only field the watchdog thread writes;
  `enable_journal(path)` and `disable_journal()` are each one assignment.
- Owner-thread fields: `_journal_owner: Literal["caller", "command", "watch"]
  | None` (replaces `_automatic_journal`, which means "a Command opened it"),
  `_watch_profiler` (this capture enabled the profiler), `_watch_recording`
  (vector capture set `record_games`).
- `_sync_journal(native)` replaces `_activate_journal` (and its
  `RecordedVectorEnv` override) at every native boundary and in `close()`:
  read `_watch_path` once; open when wanted and no journal (enable profiler
  only if `not native.profiler_enabled`, materialize vector branch roots);
  close when not wanted and owner is `"watch"` (clear journal, `_boundary`,
  `_call_evidence`; disable profiler / `record_games` only if this capture set
  them). Never touches caller or Command journals. `_recording` / `_failure`
  read the owner where they read `_automatic_journal`.
- `ScalarCapture.close()` publishes no extra row for a journal pending close.

### Native (`managym/src/agent/vector_env.rs`, `src/python/vector_env_bindings.rs`, `src/python/bindings.rs`)

`disable_profiler()` (`Env` guarded via `reject_guarded_mutation`) and
`#[getter] profiler_enabled` on `Env` and `VectorEnv`; disabled survives
reset/`replace_slot`. Declare in `managym/__init__.pyi`, record with plain
`scripts/public_api.py record` (non-breaking addition).

### CaptureScope (`manabot/env/failures.py`)

`detailed` / `retire_cursors()` read `diagnostics.requested`, not `level`, so a
watched run's evidence is never deleted as settled cursors (the old plan said
no change was needed; the review showed otherwise).

### Kept from the original plan

- No `RunSettings` field (Etude resume identity); no change to the slow
  native step (MTG-565), `DurableJournal` or replay formats; no rentals.
- Files keep `0o700`/`0o600`; no security review needed.

## Passes

Status (write-docs, 2026-12-01): user docs updated ahead of implementation;
branch has no code changes yet. Changed doc paths for the implementation step to
read and keep in sync:

- `docs/engine-python.md` (`## Locate a stall`)
- `docs/training.md` (`## Diagnosing stalled training` and `### Storage, overhead and retention`)
- `manabot/README.md` (diagnostics overview paragraph)

Next is Pass 1. Checked: `level` has no writers outside
`managym/diagnostics.py` (lines 65, 187), so the read-only property is safe;
only reader outside it is `manabot/env/failures.py:97`.

### Pass 1 — native toggle, capture ownership, diagnostics record
Rust toggle + Rust test for reset persistence; `.pyi` + public API record;
rebuild extension. `recording.py` ownership/`_sync_journal`; `diagnostics.py`
`requested`/`Escalation`/rows/closing rule; `failures.py` one-word change.
Existing suites (acceptance list) pass. Teaches whether the closing rule holds
against `test_phase_progress_excludes_time_between_phases`
(`tests/env/test_diagnostics.py:126-142`, asserts detailed right after the slow
operation returns — the rule keeps it detailed since that invocation started
before the escalation).

### Pass 2 — tests and docs
`tests/env/test_diagnostics.py`: transient stall and slow-rate (standalone
`progress()` and a collection/learning/probe cycle where the journaled rate
stays slow) disarm after one clean window; re-arm replaces evidence (latest
wins) with full row history; one-off `init` stall closed by a later
progressing operation; raise and subprocess `os._exit` while escalated keep
evidence and never disarm; requested detailed, `escalate()`,
`diagnostics.request`, caller `journal_path`, `Env(enable_profiler=True)` stay
on. `tests/training/test_training_game_journals.py`: the end-to-end check
above, including `retire_cursors()` while watched and after re-arm. Docs:
`docs/engine-python.md`, `docs/training.md` — automatic stand-down, latest
escalation wins, requested detailed is sticky. Then the acceptance check plus
`cargo fmt --check` and clippy.

## Decisions taken headless (see `scratch/questions.md`)

- Second escalation: latest wins (alternative: numbered per-escalation files —
  changes documented paths and grows without bound on a recurring slow step).
- `diagnostics.request` pins detailed until the run ends; a way to stand a live
  run back down is not in this Task.

## Deferred findings

- Operator stand-down of a live run (e.g. `diagnostics.release`): would have
  saved the 4 GPU hours by hand; needs a new operator file and docs. Separate
  Task if wanted.
