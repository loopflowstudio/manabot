# Why the mana-spending study has not delivered a longer-trained evaluation

Investigation: 2026-11-16. Jack Heart: "lets $5whys on why its taking lke 3 days and we have no evals for traiend models on mana spending".

The missing outcome is still open. There is one small equal-update evaluation, but no longer-trained matched mana comparison. Training is not confirmed running. This investigation changed no training code, launched no job and rented no machine.

Follow-through2026-11-16Pacific after Jack's "ok keep going": the diagnosis of
the incorrect attempt-output input path was verified with fresh-cache downloads
of all four exact worker URLs. An owned CPU66→67rehearsal delivered full learner
files and4valid replayed mirror games. Original-population mana then completed
66→100in27.7active minutes; all core learner files were delivered despite an
optional control-file404. Etude now has a real360-game scored comparison at
25/50/100, with all384attempts retained and one reproducibly broken paired block
excluded consistently. A live100→500continuation has confirmed updates105,
uses progress deadlines and performs evaluation/report publication after GPU
cleanup. Details and material limits are in mana-training-readout.md. The
original investigation above remains a dated account, not the current status.

## What actually exists

- Baseline seed26502, run4218e16c4678: 500 updates, retained final state.
- Original 900-deck mana seed26502, run9b87af18dcdb: paused at66, retained raw/EMA/Adam. This is the original-population candidate.
- Yue-excluded mana seed26501, run30036323e3eb: paused at169. Its879-deck training population differs; it cannot silently replace the original candidate in a matched comparison.
- Quick head-to-head: both original-population seed26502 raw checkpoints at50. 64/64 valid replayed games on the Mac mini, 152.10 seconds of evaluation excluding setup. Mana won12/32 ordinary-mode games and15/32 source-taps-mode games. One seed and a small panel do not establish playing strength.
- Latest continuation0a39ecf51384, attemptbd792c553bcc: terminal lost/create_unconfirmed, approximatelyUSD8.52, started_at=None, no tally, zero outputs. GPU88f7nhy984hkg5 confirmed deleted2026-11-16T21:02:56.329370UTC. There is no new checkpoint and no evidence that Yue recurred in this attempt.

The user described roughly three days. The current six-run source was committed Nov14; the broader investigation began earlier. The evidence below does not allocate every elapsed hour to a cause.

## Causal chain and branches

### 1. Why no longer-trained matched evaluation?

The original mana run stopped at66 while its baseline reached500. We did not recover reliable training and checkpoint delivery. Separately, the launch supervision did not invoke evaluations when usable checkpoints became available. The study already contains scored-milestone evaluation generation, but the controllers inspected here queue training, wait for terminal outcomes and clean up rentals; they do not call that evaluation stage. The requested small head-to-head was run only after Jack asked for it.

This is a delivery failure as well as a training failure. The evaluation itself taking152seconds contradicts the idea that scoring was intrinsically a days-long bottleneck. The agent's operating loop treated launches, repairs and PR progress as intermediate stopping points without requiring a train → delivered checkpoint → scored result cycle.

### 2. Why did training fail or progress slowly?

There were distinct failures, not one repeatedly recurring defect:

1. Initial six-run admission reached policy tokens absent from the vocabulary. A dynamically generated Koh effect escaped printed-card discovery and a separate manual registration list. Exhaustive effect tests checked serialization but not membership in the actual policy vocabulary. Short seed28 smokes passed; actual study seeds failed as early as update0. The original error omitted token identifiers, requiring another diagnostic paid attempt.
2. Native source-tap play had a reproducible Yue-associated empty-decision loop: an announced activation's tap/life costs were not reserved in nested waterbend. The retained stream24/seed37037/action196 reproduces it. This was a real engine defect, not an Academy UI crash or a proven Torch backward stall.
3. Durable per-boundary journals added synchronous snapshot/serialization/storage work on the collection path. Original mana took318.3minutes to reach50 versus64.7minutes for the baseline. Its full run spent93.7% of active time in collection. The logging work was useful for retaining the Yue reproduction, but its end-to-end training cost was not bounded before broad use.
4. Continuation then encountered capacity/placement and launch-authoring problems, followed by a separate input-delivery failure before confirmed training start.

The filtered/optimized calibration reached50 in87.9minutes and169 overall, but changed population, source and placement as well as logging. It does not isolate logging's causal share. Five earlier unlogged stalls are not all explained by the retained Yue reproduction.

### 3. Why did the latest retry consume another rental without progress?

Preflight proved that the frozen engine repair admitted the parent's full learner state and advanced the retained Yue game. It did not prove that the new worker could fetch the exact declared inputs through the launcher transport.

The continuation authoring script fetched parent outputs locally, then declared keys such as training/run.json with run=9b87af18dcdb. Inspection of the installed launcher shows two different address constructions: output fetch reads jobs/<run>/attempts/<attempt>/<name>, whereas run-bound Input resolution appends its key directly to jobs/<run>/. Diagnostics repeatedly showed GET jobs/9b87af18dcdb/training/run.json returning404. Successful parent output fetch therefore did not validate the continuation's input address. The same-storage relay shortcut also does not itself copy that output into the declared input location.

This establishes a missing-input address at the continuation boundary. Whether an older/newer SDK publishing contract contributed, and whether any other missing source object independently prevented bootstrap, remain open. Range-request404 and usage-journal PUT500 also occurred. The terminal label create_unconfirmed does not negate the confirmed physical GPU or establish that the provider failed to allocate it.

The strict controller rented first, queued second, then waited only for terminal status. It had source/duration/input-metadata assertions and eventual cleanup, but no worker-start, first-update or checkpoint-delivery deadline. It did not abort on persistent staging errors. A dollar/lifetime cap bounded the bill, not time to useful training. The agent ended the prior turn at setting_up without verifying the first update; that missed feedback loop allowed roughly an entire rental window to pass.

Earlier avoidable authoring errors compounded placement delays: only the stage watchdog was changed initially, leaving the larger top-level regime watchdog; the shell continued after job generation failed and read an older job file. That request was cancelled before learning. These call for fail-fast generation and validating the exact submitted document, rather than attributing all delay to provider capacity.

### 4. Why were these gaps discovered serially in paid runs?

The smoke checks validated individual components: tokens serialize, a random seed advances, a checkpoint loads, a repaired retained game advances. They did not validate the whole deployed route using the actual study seed, input address, worker environment, checkpoint publication and evaluation consumer. Each patch allowed the next untested boundary to become the next paid discovery.

The missing guard is a small complete delivery rehearsal before expanding to a six-run cohort or a long continuation. The model is only478466 trainable parameters, width64/two attention layers/four heads; a completed500-update baseline and the earlier1952-update Small TLA run contradict model size or inherent infeasibility as sufficient explanations.

### 5. What about scope and parallel work?

The initial #523 experiment was not the study Jack wanted: "that experiment was noy really what i wanted". It was abandoned, with useful background handed to265. Autotapper, logging, native repair and Academy work then had separate branches and reviews. Several were explicitly requested; logging enabled the native reproduction. The evidence does not support blaming those requests for every delay.

The operational gap was maintaining the actual training/evaluation critical path while those branches proceeded. No controller enforced delivery of a scored checkpoint as its success condition. Stale combat 'running' labels were also not proof of live training. Progress reporting needed to distinguish queued, worker-started, advancing, checkpoint-delivered and evaluated.

## Fixed versus proposed

Already done:

- Missing-token registration and diagnostic identifiers fixed. MTG369/PR534 subsequently merged the actual-vocabulary effect-witness coverage guard.
- MTG350/PR551 merged the Yue reservation repair. Its narrow backport onto the frozen study engine passed directed debug tests, full learner-state admission and the retained-game continuation. No new paid training has verified that backport end to end.
- Slow continuous journals disabled in the latest continuation configuration. This configuration change produced no new throughput measurement because that attempt never confirmed a start.
- Existing u50 head-to-head completed and retained. Latest rental terminal and deleted.

Prevention proposals, not implemented by this investigation:

1. Before another rental, verify every exact continuation Input through the worker's delivery route, including byte/hash checks. Use an owned machine or equivalent nonpaid staging check. A successful output-fetch call alone is insufficient.
2. Run a small complete train → publish → fetch → evaluate cycle, including a continuation, before another long cohort. Keep the study population and seed explicit. Success means a replay-verified result file, not merely admission.
3. Give the supervisor bounded setup and first-update deadlines, explicit no-progress detection, and immediate escalation/cleanup for persistent missing declared inputs. Verify with controlled missing-input and stalled-progress fixtures; do not rent a GPU to test failure handling.
4. Trigger evaluation from delivered milestones; preserve the last useful scored result when training fails. For this study, local paired evaluation is already demonstrated feasible. Keep the filtered calibration separately labelled.
5. Measure normal and diagnostic recording cost on the same fixed workload before enabling expensive journaling broadly. Retain cheap phase/progress markers normally; bounded journaling remains available for a reproduced problem.
6. Generate and validate the exact job atomically with fail-fast scripting, then admit it. Track worker progress and artifact delivery independently from provider allocation and terminal cleanup.

Next useful action: repair and demonstrate the exact continuation input-delivery path without a new rental, then demonstrate one complete resumed-checkpoint/evaluation cycle. Only that would justify another long paid continuation. The present finding is available for review; training remains stopped, and this note is not evidence of a repair.

## Evidence locations

- This checkout: scratch/decision-shapes-vocabulary-failure.md, decision-shapes-stalls.md, throughput-and-logging.md, quick-equal-update-eval.md and training-continuation.md retain the observed run outcomes and human direction.
- Study checkout /Users/jack/src/manabot.mtg-265-decision-shapes: experiments/decision_shapes.py and experiments/decision_shapes_quick_eval.md; .runs/resume-no-journals/{prepare.py,launch-strict.py,launch-strict.log,admission-strict.json}; parent state in that directory; .runs/quick-head-to-head/mini-results/outputs retains the64-game result.
- Installed launcher inspected in /Users/jack/src/manabot.a82046-retain-opt-in/.venv/lib/python3.13/site-packages/etude/launch/: storage/bucket.py fetch/_fetch and scheduler.py _relay/_carry. These establish the distinction between fetching recorded attempt outputs and resolving declared run inputs.
# Additional observed delivery failure — 2026-11-17 UTC

The 200-update matched evaluation was actually published (29/60 ordinary,
33/60manual sources). The subsequent interruption was supervision, not a
reproduced engine/card stall: the worker advanced214→228 while one storage
observation blocked locally. The custom scoped Scheduler.tick lacked stock
tick's Stale handling. Once its five-minute placement lease expired, Stale
propagated into a finally that cancelled the worker regardless of why the
controller failed. Worker receipt confirms cancelled02:16:44.548534UTC,
exit-15, with no final complete learner exports. Periodic225raw weights survive,
but no225Adam/EMA state does. Full100state remains intact. GPU deletion confirmed
02:24:05.951262UTC. Settled study launcher total44.07937399903841946907154161USD.

The retry controller now catches fencing like stocktick, bounds observations
to45seconds, and releases a machine only after terminal observation; a
controller exception never cancels healthy work from finally. Fresh heartbeat
evidence is required before diagnosing stale completed updates. Those changes
are implemented in study`.runs/resume-500-retry/launch.py`, not an Etude SDK
release. Reusing an existing queued request requires zero allocated attempts;
unknown liveness still forbids a replacement. Source/inputs reverified before
the placement request. L40S admission refused before acquisition,USD0; the
same queuedIDbe20e41fb3bf is being placed on an available4090 instead.

This traces a concrete leverage point: observation faults were coupled to
destructive cleanup. More random game smokes would not test that path. The
remaining broader question is whether to make portable CUDA learner exports
periodic; that is not implemented here and must not be represented as recovery.

