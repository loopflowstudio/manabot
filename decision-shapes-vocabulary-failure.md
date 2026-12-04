# Decision-shape training vocabulary failure — causal investigation

2026-11-15 UTC. Requested in this conversation: "$5whys".

## Outcome and current limit

The approved six-run study produced no completed 500-update training or
learnability comparison. All six jobs in `mtg265-study-20261114d`, source
`ee0281c0d402`, failed policy vocabulary admission. Baseline seeds 26501/26502
stopped at updates 2/12; combat at 0/15; manual taps at 7/6. The diagnostic
retry `13bb90d47e30`, source `972424a47c0b`, also failed at update zero.
This affected every arm, rather than establishing a difference between them.

The three L4 leases were terminated by the supervisor after both cohorts
ended (each terminate returned exit 0; supervisor exited 0). No replacement
training or additional rental was launched during this investigation.

The specific missing entries are patched in the existing study checkout,
`/Users/jack/src/manabot.mtg-265-decision-shapes`. Two debug record-vocabulary
tests passed (0.07 seconds after compilation); the cp313 release extension
was rebuilt and replaced atomically. Rebuilt-extension admission and record-coverage tests passed: 10 tests in
26.62 seconds. This is not yet verification of a repaired training run.

## What the runs established

- Earlier seed-28 smokes `362f5ba6146d`, `9729cdd9186d`, `a767d947ac05`
  each completed two updates with all 256 streams, on source `ee0281c0d402`.
  Actual study seeds were 26501 and 26502. The combat study failure at update
  zero disproves an explanation based only on needing more than two updates.
- Every original study log ends with `ValueError: policy received a program
  token outside the vocabulary`. Those errors do not identify the tokens.
- Diagnostic `13bb90d47e30` retained the original combat seed and 500-update
  damping horizon, with a 1.2-hour job ceiling. It identified three keys:
  `(1, 0x31ddff0e)` = `/Effect::HaveAbilitiesOf`,
  `(2, 0x3decd349)` = field `definition`,
  `(3, 0x193062ff)` = `Effect::HaveAbilitiesOf`.
  Matching used native `catalog_token_value`, not guessed hash names.
- The pre-repair bounded world coverage test passed, as did the admission
  diagnostic regression. Passing that sweep did not exclude this failure.
- The retained original combat game-attempt ledger has 111 completed games;
  no failed in-progress game/observation is present. Its run receipt retains
  the generic exception and ledger, not a replayable admission incident.

## Causal chain

1. **Why did learning stop?** Policy admission rejected a legal observation
   containing program tokens absent from its initialized embedding vocabulary.
   Failing closed preserves exact semantics; mapping unknown tokens to a
   shared fallback would hide the defect. The diagnostic traceback ends at
   `policy/admission.py::_require_keys`, before sampling a legal action.

2. **Why were those tokens absent?** The policy assembles its token table
   from printed catalog programs plus native `record_vocabulary` entries.
   Koh, the Face Stealer's resolution builds `Effect::HaveAbilitiesOf` modes
   dynamically for cards exiled with Koh (`flow/resolution.rs`). Its printed
   definition contains `ChooseExiledWithSource`, not the generated effect.
   The explicit runtime supplement listed several other generated effects,
   but omitted `HaveAbilitiesOf` and field `definition` at the frozen source.

3. **Why could this drift remain valid code?** The serializer can produce
   tokens for the complete rules types, while runtime vocabulary registration
   is a separately maintained list. There was no exhaustive contract check
   relating all existing effect witnesses to the vocabulary consumed by a
   real policy. The observability guard already includes a HaveAbilitiesOf
   witness, but checks that its token is emitted from a synthetic definition;
   it does not check membership in the actual catalog vocabulary. The runtime
   registration regression independently enumerated only selected examples.

4. **Why did existing gameplay tests and smoke admission miss it?** Koh's
   directed tests verify choosing modes and acquiring abilities without passing
   that pending choice through a catalog policy. The random coverage sweep
   places every eligible card in some deck, but `cards_played` counts names in
   those decks; it does not measure casting or exercising each ability. Each
   game is bounded at 600 decisions and may end early at a capacity limit.
   The CUDA numerical gate checks arithmetic and optimizer behavior, not
   completeness of runtime vocabulary. Seed-28 smoke success was limited
   evidence about those sampled paths, yet all six study jobs were admitted
   without a deterministic check for runtime-only token closure.

This establishes a mismatch between serialization coverage and policy
admission coverage. There is no evidence that changing prompts or demanding
longer random smokes alone would eliminate that mismatch. Stop the causal
claim here; do not invent a reason why the original entry was omitted.

## Two useful branches

**Diagnosis was slower than necessary.** The original generic ValueError
hid the kind/hash. Numerical incidents capture extra state only for
NumericalError; the policy-admission ValueError occurs outside both that
path and the collector's check/deadline abandonment handler. Thus completed
game receipts survived, but the offending ongoing game did not. This forced
a separate bounded retry to discover three deterministic identifiers.

**The cohort amplified a shared defect.** After the first combat failure,
one baseline independently failed with the same admission signature. The
other four were left running while diagnostics were prepared; they later
failed too. This was one frozen source across three decision variants, so
independent jobs were not protection against a common representation defect.
The lease caps and eventual supervisor cleanup worked. We have not established
what the cheapest cancellation threshold would have been.

## Fixes made versus proposals

Already made in the study checkout:

- Register the missing variant, closing structure and field; add an actual
  HaveAbilitiesOf value to the runtime-token membership regression.
- Include missing kind/hash keys in admission errors. All six admission tests
  passed before the native repair; this improves diagnosis without accepting
  unknown tokens or altering valid model inputs.
- Retain failed run identities and stop all three study leases. Do not score
  partial operational runs or rebind their checkpoints to the expanded table.

Proposals, not approved implementation work:

- Extend the existing exhaustive effect-witness test to check every emitted
  nonnumeric/non-reference token against the *actual policy vocabulary*.
  This closes the exact gap that already had a Koh witness. Verify that
  removing HaveAbilitiesOf registration makes the contract test fail. Prefer
  this deterministic check over more random games as the primary guard.
- Add a directed Koh pending-choice observation-to-policy-admission test.
  It should reach a real multi-choice mode and validate all emitted tokens,
  not only prove that the card resolves correctly. Keep the random sweep as
  supplementary coverage and describe its metric as cards dealt.
- Retain a bounded, replayable admission-failure incident with the failing
  observation, game identity and action prefix, reusing existing incident
  machinery where possible. Inject an unknown token and prove the original
  exception plus replay context survives. This speeds diagnosis; it does
  not substitute for complete vocabulary registration.
- Consider stopping a study cohort when the same invariant fails across
  independent arms, pending diagnosis. Evaluate against retained timings
  and scoped cancellation fixtures before adding automation; never cancel
  unrelated experiments.

No broad serializer redesign, extra protocol, longer blanket test suite or
new spending approval is justified by this incident alone.

## Open questions and next useful action

Only the diagnostic retry identifies these exact three keys. The other six
receipts establish the same error class/message, not that no other missing
keys occurred. No repaired full training has completed, so additional
runtime-only omissions remain possible. A passing bounded sweep cannot settle
that question.

Finish rebuilt-extension checks, then exercise the failed combat seed on the
repaired frozen source before replacing the full cohort. Review the proposed
exhaustive vocabulary contract as the durable prevention. Preserve the original
source/run IDs and the USD55 total authorization throughout.

## Training continuity direction (2026-11-15 UTC)

Jack Heart: "Okay let's try to get training running. Just when you hit a bug figure out a way to get the training going. Individual cards like this being broken are fine. Just remove them. Skip decks that have them or something like that if necessary".

This authorizes study-specific deck/card exclusions to get the exploratory
training running, recorded consistently across arms; it does not change
world admission or Academy playability. Try the repaired source first.

## Repaired training restart (2026-11-15 UTC)

Jack Heart: "Okay let's try to get training running. Just when you hit a bug figure out a way to get the training going. Individual cards like this being broken are fine. Just remove them. Skip decks that have them or something like that if necessary". This is experiment-specific exclusion authority, not global card admission.

No live old cohort/controller was found. Launcher retained mtg265 rental costs
total approximately USD1.1071 (including estimates); do not reconstruct bills.
Repaired source b3b47e82d31bbdb8f151bb392ed61cf67d4522ff is pushed.
First new L4: mtg265-l4-held-9e942f7adbee (provider8po82zneuu9qse),
23-hour timer and USD16 ceiling. Calibration cohort
mtg265-cal-repaired-20261115, run1fa799261cc9: combat-pick seed26501,
two updates,1.2-hour job ceiling. Its seed matches the update-zero failure.

One supervisor `.runs/decision-shapes-restart.py` now waits for calibration.
Only if it succeeds, it queues cohort mtg265-study-20261115 on the same
source, six500-update jobs,21-hour allowance and USD15.5 job ceiling; then
it rents exactly two more L4s, each USD16/23hours. Supply max0 prevents
auto-renting. Total replacement lease caps48 plus eval5 plus earlier1.11
is below55. Supervisor waits for six terminal outcomes and terminates
its three leases in finally. It writes .runs/decision-shapes-restart.log
and .runs/decision-shapes-restart-machines.txt. No fourth lease. Read fresh
state before launching, cancelling or reporting success. MTG-369 auto graph
c4e32d25-5557-41f2-9514-ffe75cf30829 is running independently.

Calibration1fa799261cc9 succeeded at2 updates. Retained TrainingRun records
168.26s collection,41.31s learning,212.38s stage wall for the single job.
The supervisor has advanced to source preparation for the six full jobs.
Its exec session is1711, log .runs/decision-shapes-restart.log. No second
controller should be started. Training source remains b3b47e82d31b even
though later report-only commits describe this launch.

Capacity repair after full admission: only the baseline L4 was acquired.
Additional80GB creates c3ff7d1f1284 and83ceff99814a returned HTTP400;
provider inventory confirmed no pods and termination was requested for both.
A later80GB request ff6caf3f30c5 also returned HTTP400; preserve its unknown
create receipt until inventory/termination confirms absence.

A new manual-only supply mtg265-l4-48-held keeps the same pinned image, L4,
USD0.69 ceiling and two slots but asks8vCPUs/48GB. It successfully acquired
mtg265-l4-48-held-a8e5905a3b0f, provideropsg4qsv72e1o8. The baseline
runs38b377941f9d and4218e16c4678 continue (both lastupdate1). Four unstarted
control jobs in the oldcohort were cancelled atUSD0, avoiding duplicates.
Replacement four-job cohort mtg265-study-20261115-l4-48 is in source
preparation (exec22563), unchanged sourceb3b47e82d3/seed/500updates/21hours.
Supervision has moved from restart.py (stopped) to watch.py; it must include
BOTH cohorts after the new one is admitted. Cleanup authority is its dynamic
.runs/decision-shapes-watch-machines.txt, not the obsolete restart-machine list.
No more than three actual study GPUs and USD48 replacement lease caps.

Both48GB L4s are provider-confirmed: a8e5905a3b0f/opsg4qsv72e1o8 and
57d34622f6b2/iz9foqpir9vv9v. Exactly three actual study GPUs including
9e942f7adbee/8po82zneuu9qse; no fourth rental. Their limits remainUSD16
each/23hours. Oldfour unstarted jobs are confirmedcancelledUSD0. Their
replacement cohort's source publication remains in progress (exec22563).
Originalrestart.py controller was stopped. watch.py is restored while
publication completes; refresh its COHORTS to include the four-job cohort
and restart it once that cohort exists, preserving a single scheduler.

## Six-job restart established (2026-11-15 UTC)

All six active job commands are now running on three provider-confirmed L4s,
sourceb3b47e82d31bbdb8f151bb392ed61cf67d4522ff, target500updates,
256streams,900train/100heldout; no card/deck exclusions have been needed.
- Baselinecohort mtg265-study-20261115:38b377941f9d/4218e16c4678
  on9e942f7adbee/8po82zneuu9qse (both lastconfirmedupdate3 beforecontrolsstarted).
- Controlcohort mtg265-study-20261115-l4-48:
  combat957298cf5b02/0bbba4c6eb90 on a8e5905a3b0f/opsg4qsv72e1o8;
  mana06b0117497fc/a1e699cc6f54 on57d34622f6b2/iz9foqpir9vv9v.
  These four are in initial running/startup phases; no study result yet.

The only scheduler now is .runs/decision-shapes-watch.py (exec77352).
COHORTS includesBOTH cohorts; it waits for terminal outcomes then cleans
.runs/decision-shapes-watch-machines.txt. Thatfile contains the threeactual
leases plus ff6caf3f30c5 (unacquired HTTP400 request, provider inventory
confirmedabsent; manualtermination sawbusy and finalcleanup will retry).
restart.py and earlierwatchcontrollers were stopped. Do not relaunch them,
queue duplicates, or rent a fourthactualGPU. Currentcaps remainUSD16/23h
peractuallease,48hardware+5eval+prior1.1071 retainedestimate below55.
The scientificquestion and source remainunchanged despite the capacityroute.
