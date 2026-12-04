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
- The 16,384-row filter replay and completed 120-root branch result are in [the probe notes](../../../scratch/credit-assignment-probe.md).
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

## Concept review at `c54b8ca6b` (`.lf/scratch/mtg-679/concept-review.page.html`)

Concepts line up: one clock table, one trace name, one cast-timing rule, one
filter. Front-door findings:

1. Declared `ADVANTAGE_SCALES` (Phase 0d, unrecorded) sit 7–13% under the
   recorded 16,384-row replay (`d7c4fbbb…`), gap growing with lambda. The
   2026-12-03 fork direction specifies the Phase 0d values, so this pass keeps
   them and the report states both replays side by side. **For ship-review:**
   swap to the recorded values (recommended by review), keep Phase 0d with its
   output, or rerun larger. Freezes at first Wave 2 launch, not at merge.
2. The report and code comment cite `scratch/credit-assignment-probe.md`,
   which is cleared before landing. Fix here.
3. Four arms say `round` for the own-turn clock (`fork-round-*`). The Task
   named `fork-round-raw`/`fork-round-fixed`, so names stay. **For
   ship-review:** rename to `fork-own-turn-{raw,000,010,050}` before any launch.
4. #722 contains #708: land #722, a person closes #708.
- `docs/training-loop.md` states `clock_readings` as `[T, E, 3]`; say the last
  axis follows `ENGINE_CLOCKS` and may grow. Fix here.
- Note C: `resume_learning` (`manabot/training/loops/self_play.py` ~717)
  carries a `# compatibility: remove in 0.4.0` marker with nothing under it.
  Drop it. Fix here.

## Next pass: evidence into the report

- Move the filter-replay table, paired-branch tables, their commands, digests
  and the unrecovered 500-root note from `scratch/credit-assignment-probe.md`
  into `experiments/reports/credit_assignment_forks.md`, with a declared-vs-
  recorded scale table; delete the scratch file.
- Make the comment above `ADVANTAGE_SCALES` (`experiments/credit_assignment_forks.py:68`)
  say truthfully where the values come from and point at the report section.
- Docs sentence on the `clock_readings` last axis; drop the stale marker.
- Checks: `tests/eval/test_experiment_files.py` credit-fork cases,
  `tests/infra/test_context_docs.py`, `scripts/public_api.py check`, plus a
  grep that nothing tracked links into `scratch/credit-assignment-probe.md`.

## Review targets

- No tracked file links to `scratch/`; the fork report alone carries the probe
  commands, digests and tables the design rests on.
- The `ADVANTAGE_SCALES` comment names its source accurately and the report
  shows declared and recorded scales side by side.
- `docs/training-loop.md` says the `clock_readings` last axis follows
  `ENGINE_CLOCKS`; `resume_learning` has no orphan compatibility marker.
- Scales, arm names and #708 closure are listed as open person decisions for
  ship-review.

## Deferred findings

- Note B: per-root incremental output for long branch probes. File Task only if
  the 500-root run is attempted again.
- Note E: `turns_completed`/`phase_segments_completed` are `serde(skip)`; a game
  rebuilt from serialized state restarts them. Drop: no served path rebuilds
  training games from serialized state.
