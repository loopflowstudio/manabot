# MTG-583: Replay failed self-play ledger entries without a missing identities key

## Done when

- `uv run python -m manabot.training.state.game_errors <ledger> --attempt N` on a
  real existing receipt (entry has no `identities`; `context` holds only `out`,
  `seed`, `update`) never raises `KeyError`. Without `--allow-changed-runtime`
  it exits 2 naming the missing runtime identities and the flag; with it, it
  replays, leaves the ledger byte-identical and reports `"matches_runtime": null`.
- Every non-completed entry written by `append_attempt` (so by `self_play`)
  carries top-level `entry["identities"]`, the build bound when the ledger was
  opened. `completed` entries carry none.
- On a `self_play`-written failed line, the CLI replays on the same build with
  `"matches_runtime": true`; on changed native bytes or engine recording source
  it exits 2 without the flag and reports `"matches_runtime": false` with it.
- `managym.replay`, `manabot.sim.replay`, `GameRecord` inputs to `game_errors`
  and `open_ledger` across old and new parents keep working; published API
  (`tests/public_api.json`) unchanged.

## Root cause (in code)

- `manabot/training/loops/self_play.py:1184` passes `failures.context()`
  (`seed`, `update`, `out`) to `append_attempt`; no writer ever recorded
  identities (`git log -S'context["identities"]'` finds no commit; every other
  caller passes `{}`).
- `manabot/training/state/game_errors.py:412` indexes
  `entry["context"]["identities"]` before `require_replay_runtime`, so even
  `--allow-changed-runtime` crashes.
- `tests/training/test_game_errors.py:542-551` fabricates
  `{"identities": {"engine_extension_sha256": ...}}` in `context`; it is the only
  receipt with that key. `.lf/qa/training.md:406-408` notes the gap as a
  workaround. `docs/training.md` (~line 1542) already claims the receipt holds
  "error and identities".

## Design (after concept review, `scratch/concept-review.html`)

1. **The ledger owns the build.** `GameErrorLedger` gains
   `identities: Mapping[str, object]`, bound in `open_ledger` from
   `dict(runtime_identities())`. Binding at open (run startup) keeps the hash
   true to the loaded binary even if the tree is rebuilt mid-run, and keeps
   hashing out of the collection loop. `GameErrorLedger` is not in `__all__`.
2. **Top-level `entry["identities"]`**, written by `append_attempt` only when
   `attempt.outcome != "completed"` (deadline/abandoned lines are replayable, so
   they carry it). `context` stays the caller's, unedited; no
   "unless already present" override.
   *Marked for review (irreversible once runs write it):* top level, ledger-owned
   (chosen, matches `GameRecord.identities`) vs. the earlier plan's
   `context["identities"]` (passed over: two owners, a caller override, and its
   only merit is matching the key the crashing line read).
3. **One check, tri-state.** `managym/replay.py` adds
   `RuntimeCheck(native_sha256: str, matches: bool | None, reason: str | None)` and
   `check_replay_runtime(identities: Mapping[str, object] | None, *, require_source: bool = False)`;
   `require_replay_runtime` delegates to it, keeping its `str` return and its
   existing messages; missing/empty identities gives
   `"recorded runtime identities are missing; explicit --allow-changed-runtime required"`
   and `matches=None`.
4. **Ledger lines always check source.** `main()` reads
   `evidence.identities if evidence else entry.get("identities")` and calls
   `check_replay_runtime(identities, require_source=True)`; a non-Mapping
   `identities` is a `parser.error` even with the flag. Exit 2 via
   `parser.error(check.reason)` when `reason` and no flag. JSON output for both
   ledger and `GameRecord` inputs adds `"matches_runtime"` and `"native_sha256"`.
   The "historical extension-only ledger receipt" is a test fixture, not
   history, so there is no key-presence `require_source` branch;
   `require_source=False` stays only for `manabot.sim.replay` arena traces.
5. Fail closed on absent identities; per-line (~320 bytes) rather than a header
   row (breaks one-based `--attempt` and every `entry["attempt"]` reader) or a
   sidecar (a fetched `0000.jsonl` must stand alone).

| Receipt | No flag | `--allow-changed-runtime` |
|---|---|---|
| No / `null` / `{}` identities (all existing real ledgers) | exit 2, missing identities | replays, `null` |
| Same build | replays, `true` | replays, `true` |
| Native bytes differ | exit 2, "native bytes differ…" | replays, `false` |
| Source digest differs | exit 2, "engine source differs…" | replays, `false` |
| Non-Mapping `identities` | exit 2 | exit 2 |
| Completed line | exit 2, "select a failed attempt" | same |

Exclusions: no change to `replay_attempt` semantics, `GameAttempt`,
`GameErrorPolicy`, `GameErrorState`, `settle`, capacity limits, or historical
ledger files. `self_play.py` needs no change.

## Pass 1 complete in `86007eb95`

Focused tests passed for a real self-play capacity failure, ledger resume over
mixed receipts, source and native drift, malformed and missing identities,
canonical game records, arena replay, and engine record replay. The published
API snapshot and changed-file Ruff checks passed. Defer the full acceptance
list to CI.

```sh
uv run --extra dev --extra artifacts pytest \
  tests/training/test_game_errors.py tests/training/test_self_play_loop.py \
  tests/env/test_engine_recording.py tests/env/test_game_record_writer.py \
  tests/training/test_automatic_game_capture.py \
  tests/test_public_api_contract.py tests/test_package_boundaries.py -q
```

The CLI reproduced the new self-play failure with matching runtime, binding and
error. For `fdn_vs_fdn_tla/fdn-tla@40902`, the full ledger fetch stalled. The
published `experiments/data/mtg540/results/fdn-tla@40902/failed-attempts.jsonl`
retains original line 780 (seed 51500) at export line 2. It exited 2 without
the flag. With the flag it reported `matches_runtime: null`, agreed on the
binding, and advanced after 558 commands on the current build. The export stayed
byte-identical.

## Code concept review of `86007eb95` (`scratch/concept-review.html`)

Verdict: the built change matches the design; nothing must change before
shipping. Counterexamples held (resume across rebuild, native-only receipt
refused as `false`, `identities: []` exits 2 with the flag, old
`require_replay_runtime` callers unchanged, frozen throughput protocol
unaffected). Its one in-scope suggestion, reading the native digest once from
`runtime_identities()` in `check_replay_runtime`, is passed over: arena replays
(`require_source=False`) would hash every engine source file, and both values
come from one file in one process. No implementation work remains; open
choices are questions 1-3 in `scratch/questions.md` for ship-review.

## Deferred findings

- **One build comparison across replay commands** (concept review finding 2;
  the ledger CLI's `false` also does not say whether bytes or source differed).
  `RecordWalker.build_differs` compares version/source/native but skips absent
  keys; `managym.replay` and `manabot.sim.replay` with
  `--allow-changed-runtime` never say whether the build changed. Would take:
  both CLIs emit `matches_runtime` from `check_replay_runtime`, and
  `build_differs` derived from it (an output-field addition on two CLIs plus a
  naming decision for the walk field). Recommend filing as its own Task.
- **Receipts name a digest, not a revision** (review question 2). The refusal
  says "use the original revision" but a receipt holds only a source digest;
  the operator finds the commit from the Etude run. Would take: record the
  source commit on failed receipts as checkpoints do (`checkpoint_source`).
  Separate Task if wanted.
- Two failure records (ledger `GameAttempt` vs. `GameRecord` under `failures/`)
  replayed by one CLI with two output shapes (finding 5): a redesign of training
  failure evidence; dropped here beyond naming `matches_runtime` the same in
  both shapes.

## Compress verification

Fourteen focused tests passed, including a bounded CLI replay of a real
self-play failure, mixed-parent resume, and CLI admission for absent, changed
and malformed identities. The public API snapshot matched. The source and
native digest functions now live with recording, so source-aware replay can
compare both while reading the extension once. Arena's native-only check
still skips the engine source tree.
