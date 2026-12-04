# Decision-shape training stalls

Observed 2026-11-15 UTC after the repaired six-job launch at source
b3b47e82d31bbdb8f151bb392ed61cf67d4522ff.

The launcher still said running, but direct SSH reads of each node's own
training/run.json confirmed no updates for roughly two hours on the four
control jobs. Combat stopped progressing at 17/54 updates (957298cf5b02,
0bbba4c6eb90); mana at17/40 (06b0117497fc,a1e699cc6f54). Baseline seed26501
38b377941f9d also stopped at111 for over40minutes. Baseline seed26502
4218e16c4678 continued:147 at the first direct check,159 later.

All three provider pods were RUNNING. Training processes still existed and
held CUDA memory; thread states included futex waits. No terminal training
exception was logged. This does not establish a card, native engine, Torch,
collector or persistence cause. R2 reads also timed out, but matching stale
local files prove that reporting delay alone does not explain the stalls.

Live stack inspection with py-spy (native and nonblocking Python modes) was
denied by the container's ptrace permissions. No host security settings were
changed. Earlier action-cutoff artifacts exist, but have not been shown to
explain these stalls. Do not attribute the new stalls to Koh without evidence.

All five training output directories, including available checkpoints,
run.json, game-attempt ledgers and failure files, were copied by SCP into
/Users/jack/src/manabot.mtg-265-decision-shapes/.runs/stalled-20261115/
under baseline26501,combat26501,combat26502,mana26501,mana26502. All three
SCP commands completed with exit0 before node deletion. The17-update runs
have only their initial checkpoint; combat54 has three checkpoints, mana40
two, baseline111 five. No completed six-seed learning comparison exists.

Cancellation was requested for all five stalled runs. The two control pods
opsg4qsv72e1o8 andiz9foqpir9vv9v were explicitly deleted through the provider
API at05:22:09 and05:22:11 UTC; subsequent GETs confirmed absence. The
stalled baseline Python PID6148 was stopped with SIGTERM only after checking
its exact attempt working directory0397c2fa953f and module; the healthy
baseline process on that shared pod was not targeted. SDK subsequently
confirmed baseline26501 cancelled at111. Remaining provider pod is
8po82zneuu9qse / mtg265-l4-held-9e942f7adbee.

The original supervisor waits for terminal states; it did not detect these
nonterminal stalls. It remains responsible for eventual lease cleanup, with
no automatic rentals allowed. No new rental has been requested for diagnosis.

A diagnostic retry is being prepared as mtg265-hang-diagnostic-20261115 on
the remaining GPU's free slot. Its wrapper is .runs/decision_shapes.py in
the study checkout: same repairedsource,combatseed26501,500-update damping
horizon,calibration-only ID, no scored milestones. It exports
PYTHONFAULTHANDLER=1, disables core files and bounds the command with a
40-minute timeout that sends SIGABRT for thread traces (then kills after15s).
Job window2hours/USD2, contained within the existing USD16 lease ceiling;
no additional GPU. Source publication is exec35065; command-size check is
exec96392 and must be inspected before treating the probe as launched.
The runtime command is in the immutable job receipt; it is an operational
probe, not a scored training candidate. A diagnostic deadline by itself is
not proof of a hang: inspect update progress and the resulting trace.

Next: verify the diagnostic command and its admission, include that cohort
in the one active supervisor, then use the captured location to identify an
actual problematic game/deck. Jack Heart's existing direction permits
study-specific card/deck exclusions; apply any exclusion consistently across
arms and include sideboards because Learn can access them. Do not guess a
card or silently change population in just one arm. TheUSD55 total remains.

Diagnostic command-size check completed:297bytes, so no shell argument
size issue. Runbca62f5daf0f is admitted and running. Current supervisor
exec63445 replaces exec77352 and includes all three cohorts. Controls
are now confirmedcancelled in Etude; baseline111 is also cancelled.
Both control GPU deletions were provider-confirmed. Sole remaining
physical study GPU8po82zneuu9qse hosts healthybaseline26502 and the bounded
probe. Preserve the fixed source and do not count calibration as scored.

Finalturnread: healthybaseline4218e16c4678 at166updates, diagnostic
bca62f5daf0f running at0updates. SupervisorPID99149 is live (exec63445).
Reportchanges committed/pushed separately; training remains sourceb3b47e82d3.

2026-11-15 new direction: Jack Heart asked "(1) how does rhis compare tot he existing game log gen for evals (2) cannnyou prioritiize gettingnthg the study going w this even before ive reviewed".
Prioritize instrumented study retries without merging PR540 or waiting for its
review. Existing baseline26502 finished500updates; preserve it. Launcher state
was stale after the shared Etude database/client consolidation; the new client
refreshed it to succeeded500. Use the current client for orchestration and the
original study SDK in an isolated environment for source/runtime validation.
The study checkout's dirty pyproject.toml/uv.lock belong to other work and stay
out of this backport. Original supervisor is no longer live; establish exactly
one new supervisor when new jobs are admitted. Backport capture/replay and
operation instrumentation only, preserving existing backend and native engine.
Focused backport capture/replay/recipe verification:120passed in33.80seconds.
