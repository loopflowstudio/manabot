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

The published API snapshot includes the optional `RolloutBatch.clock_readings`
field. PR #708 is still open. If it publishes `own_turn_rounds` before #722
lands, retain that field as a deprecated compatibility surface and refresh the
snapshot against main. The learner controls remain private.

The historical u400 raw and EMA policies are retained. The parent output
inventory and its rolling-save prefix had no u400 learner artifact. The
checked-in recipe binds the raw policy used for weight-only QA. The
warm-Adam comparison requires a digest-pinned learner input.

Proceed through Compress, QA, and review and publication. Scope the CI
conclusion to the synced head ahead of landing.
