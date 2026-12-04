# MTG-679 credit assignment

Deliver PR #722 with the offline credit probe, training controls, cast-timing
telemetry, and the nine-arm fork declaration. December 4 steering uses the
completed probe as evidence for the code PR. The 500-root attempt has no
recovered summary. The code pass has no experiment launches.

- Native clocks, learner controls and legacy-save admission landed in the branch at `b6110e6ab`.
- Shared cast timing and per-update telemetry landed in the branch at `97557f799`.
- The branch/filter probes and fixed timing KL callback landed in the branch at `7adde23ac`.
- The balanced fork declaration and retained-row scaling landed in the branch at `e27782bf2` and `09ef8a01a`.
- The retained advantage metric and CLI QA landed in the branch at `65bb842f5`, `8dd738dab` and `72034f24f`.
- The 16,384-row replay and 120-root branch result are in the
  [fork report](../../../experiments/reports/credit_assignment_forks.md#offline-probe-evidence).
- The arm scales, parent filter scope and evaluation grid landed in the branch at `737df4de1`.

The preceding draft head `ef3848ba9` passed 27 CI checks after a runner retry.
Sync to main includes the focus-scoring fix `bcc0fba89`, learner milestones by
default `f522d5796`, and warm-Adam catalog projection `1fa41d4a8`. The old
plan and verification history remain in `64cd84aee:scratch/plan.md`.

The sync kept main's token table resize path and reconciled credit clocks with
the current turn schedule. Commit `838d454c2` updated the extra-turn fixtures
and the timing callback's v11 checkpoint admission. Seven engine schedule tests
passed in 52.27 seconds including compilation. The Python matrix took 63.17
seconds with 163 passes, two skips and one timing callback failure. The timing
callback and the framework-free import passed on the repaired code in 4.49
seconds. Six declaration and historical play-count checks passed in 1.34
seconds. The public API check and the offline Etude check passed, and Etude
accepted all nine arms. The full verifier selection includes all card test
roots, conformance and rules. Run those through CI.

#708's head is an ancestor of this branch and #722 targets main, so landing
#722 delivers all of #708; `own_turn_rounds` never ships and needs no alias or
snapshot refresh. The published `RolloutBatch.clock_readings` field is the only
public addition. The learner controls remain private.

The historical u400 raw and EMA policies are retained. The parent output
inventory and its rolling-save prefix had no u400 learner artifact. The
checked-in recipe binds the raw policy used for weight-only QA. The
warm-Adam comparison requires a digest-pinned learner input.

Proceed through Compress, QA, and review and publication. Scope the CI
conclusion to the synced head ahead of landing.

## Evidence pass

- `8a4068ce2` moved both completed probes into the fork report, documented
  the Phase 0d provenance and recorded comparison, corrected the clock axis
  contract, and removed the orphan resume marker.
- The retained JSON hashes and all four report tables matched the source
  summaries and declaration. No tracked links point to the removed notes.
- The verifier from `b29a7d97f` passed 231 tests in 70.326 seconds including
  the dev build. Two fork declaration tests and five context checks passed
  in 1.23 seconds. The public API check passed in 1.16 seconds. Etude
  accepted all nine arms offline in 0.98 seconds.
- The [concept review](concept-review.page.html) recorded the trade-offs.
  The three ship-review decisions remain in [questions.md](questions.md).
- Realign pass 2 confirmed all four evidence-pass review targets at
  `e0e7aaecd`: no tracked link into `scratch/`, the `ADVANTAGE_SCALES` comment
  points to the report's declared-vs-recorded table, the docs name
  `ENGINE_CLOCKS` as the last axis, and `resume_learning` has no marker. No
  targets remain; ship-review decides scales, arm names and #708.

## Compress verification

All nine serialized training job declarations matched `60b9c5b27` after
constructing the parent and fork learning settings directly. Ten focused
probe and declaration tests passed in 11.72 seconds, including a continuation
whose final policy precedes a learner checkpoint. Ruff passed on the five
changed Python files.

## Deferred findings

- Note B: per-root incremental output for long branch probes. File Task only if
  the 500-root run is attempted again.
- Note E: `turns_completed`/`phase_segments_completed` are `serde(skip)`; a game
  rebuilt from serialized state restarts them. Drop: no served path rebuilds
  training games from serialized state.
