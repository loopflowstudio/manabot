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
detailed for the run; the watchdog still writes automatic rows, snapshots and
stacks for their stalls and slowdowns, as on base. A hang, raise or `os._exit` while escalated never stands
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
5. A second escalation replaces `PRODUCER.snapshot.json`. It replaces
   `PRODUCER.jsonl` if stand-down reached a native boundary, and keeps the
   journal open if both transitions happened between calls.
   `escalations.jsonl` keeps the full history. A run whose level is detailed
   only because it is being watched keeps its evidence through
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
- `self._escalation: Escalation | None` — the open automatic escalation.
  Its operation name and marker sequence identify when it began. The durable
  row carries the reason. Each operation tracks its own progress so a later
  phase cannot inherit progress from one that raised.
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
- Rows: `{"event": "escalate" | "stand_down" (pass 4 rename), "automatic": bool, "reason",
  "timestamp", "operation"}`; an old row without `event` reads as an
  escalation. Existing readers index `reason`/`operation`/`timestamp` only.

### Captures (`managym/recording.py`)

- `_watch_path: Path | None` — the only field the watchdog thread writes;
  `enable_journal(path)` and `disable_journal()` are each one assignment.
- Owner-thread fields: `_journal_owner: Literal["caller", "command", "watch"]
  | None` (replaces `_automatic_journal`, which means "a Command opened it"),
  `_watch_profiler` (the native handle whose profiler this capture enabled),
  `_watch_recording` (vector capture set `record_games`).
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

- Pass 1, native toggle, capture ownership and diagnostics recovery, built in `7600daf50`.
- Pass 2, recovery, re-arm, pinned detail and crash tests plus operator docs, built in `7600daf50`.
- Pass 3, sustained-slowdown adaptation **[review]** and same-path journal continuity, built in `3a4c7b5a1`.
- Pass 4 (next): two findings from the post-pass-3 `scratch/concept-review.html`
  (walk on HEAD `d8ca51ef6` confirmed pass 3: 60-update 10× slowdown settled
  after 5 escalate/stand-down pairs, trailing rate 1000 → 100.4).
  1. **Pinned runs lost slow-rate rows.** Base returned early from
     `Diagnostics._progress` only for `off`; pass 1 narrowed both guards to
     `requested != "standard"`, so a run started detailed or pinned by
     `diagnostics.request` writes no row, snapshot or stacks for a 50× slow
     collection (stalls still do). Restore `self.requested == "off"` as the
     early return and drop the in-lock `requested` guard;
     `_escalate(automatic=True)` already refuses to open an `Escalation` on a
     pinned run, and samples keep folding into the trailing rate. Test: a run
     started detailed reports a slow collection → `escalations.jsonl` gains an
     `"automatic": true` row, level stays detailed, no stand-down row follows.
  2. **Rename `disarm` → `stand_down` [review]** before the string reaches
     retained files: row `"event": "stand_down"`, `_disarm` → `_stand_down`,
     and "re-arms the watchdog" → "escalates again" in `docs/engine-python.md`,
     `docs/training.md` and `manabot/README.md`; update tests. The watchdog is
     never off, so "disarm" misleads. Passed over: keeping `disarm` and
     rewording the prose.
  Rerun the acceptance pytest set, `scripts/public_api.py check` and Ruff.

With an injected 10× slowdown, the review saw 40 events across 40 updates
with the trailing rate frozen at 1000. The pass 3 fixture recorded five
escalate/disarm pairs, then stayed standard for the remaining 30 updates.
The second escalation used a trailing rate of 820, confirming that the
triggering sample was included and the journaled sample was excluded.
The scalar journal retained its boundary sequence across a same-path re-arm
between calls. The buffered fixture requested frames only on recovery
updates 135 and 138. The profiler turned off after each window, and the
replacement journal survived cursor retirement byte for byte.

Pass 3 verification: 123 Python acceptance tests, the public API check, and
Ruff lint and format checks passed. The prior pass's focused Rust profiler
reset test passed. The full debug Rust suite and Clippy are deferred to CI.
The prior workspace format check showed the same suggestions on the four
edited Rust files as `origin/main`. Clippy stopped at the existing
`reversed_empty_ranges` lint in `managym/src/flow/play.rs:1803`.

## Decisions taken headless (see `scratch/questions.md`)

- Sustained slowdown: trailing rate absorbs the triggering sample so escalations
  stop (alternative: keep alternating, or stay detailed).

- Snapshot per escalation: latest wins (built; alternative numbered files per
  escalation, still open for `ship-review`).
- Second escalation: latest snapshot and one journal per producer, with the
  journal continuing if stand-down and re-arm happen between native calls.
- `diagnostics.request` pins detailed until the run ends; a way to stand a live
  run back down is not in this Task.

## Deferred findings

- Operator stand-down of a live run (e.g. `diagnostics.release`): would have
  saved the 4 GPU hours by hand; needs a new operator file and docs. Separate
  Task if wanted.
