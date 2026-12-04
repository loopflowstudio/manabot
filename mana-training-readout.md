# Training and readout continuation — 2026-11-16

## 18-choice inspection and larger evals — 2026-11-17

Jack Heart: "can we look at those 18 cases to see if there is a "reason"".
All18 reconstructed with exact60-game replay agreement and native cloned payment
branches. They are8payments across7games:2same exactsources,3basic-copy swaps,
3changes to remainingcolors. LostDays preserves3Islands vsautopay1(plausible,
no demonstrated follow-up); CunningManeuver preservesblack with emptyhand;
FireNavyTrebuchet preservesblack but loses immediatelegalFireNationCadets cast
that autopay retained. Mixedbehavior, no proof of learned superiorselection.
Full case audit .runs/mana-report/manual-payment-cases.md and JSON in MTG-265;
retainedR2 prefix experiments/decision-shapes-readout-20261116/manual-payment-cases-u500.
Allselectedsourcescurrentlyunanimated; samecolorsdoesnotproveidentityirrelevance.

Jack Heart: "should we like 5x the games for these evals for the last couple sizes to get more data."
OwnedMini expansion now running400 then500, bothmodes,60freshmatchedblocks
perpanel plusoriginal15primary =300scoredgamesperpanel ifallnewblocksvalid.
960additionalattempts; no rental/training/newTask. Freshpairs excludeoriginal16,
scheduleRandom26596001; dealindices16-75. Originals retained. Script
.runs/expanded-eval-20261117/evaluate.py in MTG-265, remoteevaluate-expanded.py
besidefrozenC3source. Parentunifiedexec62356 attachedSSH, logscontroller-retry.log;
remoteexpanded-u400-20261117/eval.log. First2blockscompleted8/8valid.
Initialsetupfailedbeforegamesbecauseexternal scriptresolvedassetsrelativeitsown
path; fixedtoreadfrozenworkingdirectory, failurelogretained. No competingprocess.
Per-mode deadlines2100s,2CPUgamesmax. Needcollectoutputs,verifyreplay/cellcounts,
reportnewfailureswithmatchedexclusion; neverpoolpartialblocksorreplaceoldresults
silently. 500queuedafter400; notyetclaimedrunning. Baselinesremainpaused.

## Final delivered readout — 2026-11-17T08:43UTC

Both seed26502 arms reached500 updates. Mana run be20e41fb3bf / attempt
eaee8839ff16 completed, raw/EMA/Adam and native record delivered and hash-verified;
GPU afiyhmnwun5une confirmed deleted08:14:52UTC. No training remains running.
Baselines remain paused. Launcher study total approximatelyUSD48.88 including
retries, some estimated, withinUSD55. Original six-run study remains incomplete.

At500, manual-trained model won33/60 ordinary-mode games and28/60 manual-mode
games against the automatic-payment-trained500 model. No heuristic opponent.
Both bots share each game's evaluation mode, and both arms were evaluated in
both modes at25/50/100/200/300/400/500. One seed gives no stable strength benefit.
Voluntary source taps at500:18/312 reached eligible microdecisions vs0/298 for
baseline. This is usage, not evidence of better source selection.

Independent completion audit passed14panels/896attempted/895valid/840primary
scored, checkpoint hashes joined to native update records, all native replay
receipts matching. Known100ordinary pair09leg3 failure retained; entire pair09
excluded across all points/modes. No policy action overflow. Final learner raw
SHA808d99da4f5d97cd654508186aa1d8b6d86f11a60a52a3a77a7f4d2df8866a96.

Final report .runs/mana-report/decision_shapes.html in MTG-265 checkout;
R2 manifest r2://manabot/experiments/decision-shapes-readout-20261116/manifest.json
points to Etude generation20261117T084155076697Z, native archives, analysis and
delivery audit. Final HTML visually checked; source reports committed e8a791869e.
Unrelated pyproject.toml/uv.lock edits preserved. MTG-347 stopped Graph/PR523 is
not resumed. Final report is available in this conversation.

## Current authoritative state (supersedes progress below)

2026-11-17T07:03UTC: **400readout delivered/published**, same15primaryblocks:
34/60ordinary,29/60manual;128/128newgamesvalid/replayed. This reversesthe
300manual-modeedge; no stableadvantage inthisone-seedseries. Conditional
voluntarytaps32/301formana vs0/279baseline; manaalsochose266automaticand
3othermanaabilitiesamongthose301microdecisions. Full64manualpaneltapcounts
48in20gamesvsbaseline3in1game;primary60rawtapcounts44vs3. Modeeffect−8.3pp,
95%paired-dealinterval[−18.3,+1.7]. Pointready
`.runs/resume-500-retry/readout-u400/readout-ready.json`; checkpoint
b669acf30eab1aba39021a302d9edbca7e5ccb75c53f38d9467a10af060e4970,
actualR2jobs/be20e41fb3bf/checkpoints/learner_transitions-19843906.pt.
Helper75588exited0,includingfresh60-gameopportunityreplayandpublication.
Latestgeneration20261117T065822157273Z;selectedseries768attempted,767valid,
720primaryscoredgames. Report/explanationsnowstatelearnedopponents,gamepoint
definitionandbotharmsineachsharednativemode upfront; noheuristicdataadded.
MDreportscommitted,onlyunrelatedpyproject/uv.lockdirty.

Livecontinuationbe20e41fb3bf stilladvancing,414verifiedincontrollerlog after
freshSDK411/delivery31s;supervisor60394 remainslive. GPUafiyhmnwun5une,
8hour/USD9cap unchanged;nonewrentalorbaseline. Final500readout stillpending.
AtterminalcontrollerfetchesnativeRun+raw/EMA/Adam,terminatesonlyitsGPU,then
callbackskipspublished200/300/400byverifiedSHAandplays500onMini. Staywithit
andverifyfull500delivery/reportandprovidercleanupbeforegoalcomplete.

Jack Heart asked: "what foes that score mab" / "mean"; then "did it play
agains heuristic? are ypu evaluating both arms in each others envs in addition
to w the setting they wer yrained on?" Answered: these are learned-versus-learned
equal-updateheadtoheads, noheuristicreference. Botharms useeachsharednative
evaluationmode; bothplayerssharethemodewithineachgame. At300,ordinary30–30,
manualoptions35–25in favorofmanual-trained. Updatedtheactualreportopening
andquick-evalMDtostateopponent,scoredefinitionandcrossedsettingsexplicitly.
Thiswasclarification, notnewdirectiontoaddheuristicgames orrestarttraining.

2026-11-17T05:53UTC: goal pass made progress. **300readout published**:
30/60ordinary,35/60manual on the same15pairedblocks,128/128valid/replayed
nativegames. Readyreceipt`.runs/resume-500-retry/readout-u300/readout-ready.json`.
Checkpoint432432fc40047c61115962c4514fcf194cc57c347ab47996cf03736a9e156b4d,
actualtrackingURIjobs/be20e41fb3bf/checkpoints/learner_transitions-15319436.pt.
Livecontinuationbe20e41fb3bf verified at325,delivery31sold; supervisor60394
stilllive. SamephysicalGPUafiyhmnwun5une,nonewrun/rental/baseline. During
an earlierwait thetoolcodehostreset; sameexternal60394andSDKrunremainedlive
andwere revalidated, not restarted. New400/500comparisons stillpending;
goal remainsactive, do notcompletefrom the300point.

Added exact opportunity measurement using unchanged frozenMiniC3runtime:
`.runs/audit-payment-opportunities.py` observesstepsinsideexisting_replay_game
validation, checksnative/sourceidentity via policy_action_cutoff.identities
(arena runtime_identities has no source_sha256), and retains everyframe,
Command,actor,state,terminal check. Counts only policy-visiblefirst64actions.
`.runs/collect-payment-opportunities.py` runs each60primarymanual-modegames
in a remotechild with240sbound, fetchesresults, independently checks tapcounts
againstoriginalCommands, cachesvalidatedpointJSON and writesreporttable.
Allfivepoints25/50/100/200/300passed exactreplay. No new scoredgames or policy
inference. Currentconditional voluntarymanualtaps / bothmanualandautomatic
offered microdecisions (mana vs baseline):25=156/437vs376/597;
50=15/352vs205/503;100=8/305vs3/291;200=24/330vs0/312;
300=12/316vs0/282. Repeatedtaps cancreatefurthermicrodecisions. Do not turn
theseinto independentpaymentrates orsource-optimalityclaims. Rawfull64-game
tapcounts at300are26vs7; opportunitycounts useprimary60andexclude decisions
withoutautomaticcompletion. At200automaticchoices306/330vs312/312.

LatestactualEtudeHTMLincludes theconditionaltable; primaryseries640attempted,
639valid,600scored,one trainingseed. Publishedgeneration20261117T055133810143Z;
manifest.json also retains exactreadout/auditcode andadditional-point mapping
as immutableanalysisobjects, separatelyfromfrozenC3runtime. Futurepointcallback
automaticallyrunsopportunitycollector before render/publication. Existing
validatedpointJSONcaches avoid repeatingoldreplays. EnsureMiniavailable.
ReportandquickevalMDcommitted, unrelatedpyproject/uv.lockstilldirtyuntouched.

2026-11-17T04:18UTC: **retry200readout delivered and published**. Runbe20e41fb3bf
is still live and advancing (212verified), sourceC3,controller60394. Do not
restart. New200checkpoint SHA7ea93d518b037d93836756f786f65ebb48355d3d6dc51afa6a70260f1b0fdf67,
4927595bytes, actualR2jobs/be20e41fb3bf/checkpoints/learner_transitions-10627208.pt.
128/128newgames valid/replayed, zero policyaction overflows/droppedchoices,
zero integrity failures. On the same15primaryblocks: **31/60ordinary,
34/60manual**. Manualsource taps47in23/64games versus baseline11in4/64;
waterbend taps53/35separate. Modeeffect+5.0pp, paired-deal95%interval
[−6.7,+16.7], one trainingseed. This supersedes old20029/33in the primary
curve; the interrupted branch's original games/numbers remain separate.

Actualreport `.runs/mana-report/decision_shapes.html`, publishedgeneration
20261117T041633643065Z. Pointreadyreceipt
`.runs/resume-500-retry/readout-u200/readout-ready.json`. Evalhelperfirst
execution71412completednativegamesbutfailedrender; afterrepair rerun70735
exited0, skippedallalready-materializedmatches, publishedandwrotereadymarker.
No eval games rerun for the repair. Browserproofreport-u200-retry.png visibly
has8players' fourpoints with correct51.7/56.7numbers and separate modecharts.

The row-count guard caught legacyquerycache retaining old200blocks even after
the selected store had been moved/rebuilt. Supportedstatsdb(rebuild=True)
now runs before each render, then checks exactly one player per trainingline
and selectedupdate, plus60rows/15blocks per split cell. This fixes derived
view state without altering native results. Old derivedstore is preserved
under`.runs/mana-report/prior-segments/20261117T041333Z`. Newintegrityaudit
is evaluation-integrity-u200-be20e41fb3bf.json; earlierintegrityaudit remains
a historical audit of the earlier200branch. Longer300/400/500readout remains
pending; goal is active. Baselines stillpaused, no newrental.

Next goal pass was a verified wait: live60394 revalidated, then8bounded55s
waits on that same handle, advancing131→139. No new run or rental. Bounded
`caffeinate -i -w 41257` runs as exec99084 while the exact local supervisor
PythonPID41257exists, to prevent idle-hostsleep delaying observation/cleanup.
This guard exits with that process and is not a second training controller.

2026-11-17T03:02UTC goal turn: previous turn was progress (recovered execution
and delivered the200readout). Revalidated live unifiedexec60394 and fresh
SDKrunbe20e41fb3bf, advancing106→129. Actual125tracking checkpoint is present
atjobs/be20e41fb3bf/checkpoints/learner_transitions-6790102.json/.pt,
SHAeefe95c5de8310d509bfc8795fe2e6f1019cf3dccba776f2eb51e586a0c209ba,
4927595bytes. No new rental, baseline training or Graph. Longer matched
readout200/300/400/500still pending on the retry; goal remains active.

Readoutcallback now replaces checkpoint-specific behavior paragraphs as well
as tables; it removes stale latest-point paragraphs and preserves superseded
branch panels separately. Descriptive mode-difference audit added to the
actualEtude report and published generation20261117T030026316116Z. It
resamples15wholepaired-deal blocks, retaining4legsandbothmodes,100000draws,
seed26502. Manualmode-minus-ordinary mana score changes at25/50/100/200:
−11.7,+6.7,−11.7,+6.7percentagepoints. Corresponding95%percentile intervals:
[−25.0,+1.7],[0,+13.3],[−20.0,−3.3],[−5.0,+18.3]. Descriptiveone-seed
results, not evidence of a stable method advantage. Audit script
`.runs/audit-mode-differences.py` runs in futurecallback; JSON is published.

Separately audited all512retained evaluation traces: zero policycutoff
overflows/droppedactions and zero replaymismatches, including the failed
game's matched panic. Only the alreadyreported100ordinarypair09leg3 shows
execution_failures=1. Saved`.runs/mana-report/evaluation-integrity-audit.json`
is a historical25–200audit, not an automatically extendingclaimaboutlaterpoints.

2026-11-17T02:27UTC: actual update200 evaluation was delivered and published:
29/60 ordinary decisions,33/60manual sources, same15paired blocks; all128
attempted games valid and replay-verified. Report now has8players, four
milestones,512attempted/511valid/480primary scored games. Ready marker:
study`.runs/resume-500/readout-u200/readout-ready.json`; checkpointSHA
0eb82bedef9b43d3ddf9cfda4ed7b5536f88e02f8b17c2655cd3df91c2542487.

Run1734a29d05b4 is **cancelled**, not live. A storage observation blocked
beyond the5minute placement lock; the custom supervisor propagated Stale,
then its finally requested cancellation of healthy learning at228. Worker
receipt confirms cancelled02:16:44UTC,exit-15; the native record is interrupted,
128additionalupdates from100. No final raw/EMA/Adam exports or recovery artifact
exist. The first run.json fetch found a final-size mismatch; direct actual bytes
were separately retained at`.runs/resume-500/outputs/training/run.json`,
SHA3b93062d7a6c9a9be4c69986de0a24540f3604e83b472345acadab46cc84ee52.
ProviderGPUatjny11f7iakod confirmeddeleted02:24:05.951262UTC. Currentlauncher
totalUSD44.07937399903841946907154161, including this failed segment.

Retry from the complete100state, not weights-only225, uses the exact same
C3job and inputs, newcontroller`.runs/resume-500-retry/launch.py`, unified
exec60394, runbe20e41fb3bf. Source/inputs reverified before acquisition.
L40S rent was refused before acquisition atUSD0. Samequeuedrun rerouted to
manual-only exclusive supplymtg265-resume-4090: confirmedphysical4090
afiyhmnwun5une, machinemtg265-resume-4090-63556be617a1,
session63556be617a1, attempteaee8839ff16. Actual updates101–104 verified by
02:38UTC, fresh delivery5.5seconds old. Supervisor60394 remains live.
It catches Stale like stockScheduler.tick, bounds each observation to45seconds,
and never cancels from a controller-fault finally. A stalled-progress decision
requires a fresh delivered heartbeat. Worker/job/rental deadlines stay in force.
Read admission.json/log and live execution before calling this training active.
No baseline restart. Same8hour/USD9cap fits remaining55authorization.

Callback will score retry200/300/400/500; an existing same-update result from
another branch is retained in prior-segments, then the primary derived store
is rebuilt so candidates cannot be pooled at one coordinate. Native arenas
remain immutable. R2publication now uses complete Etude generations, with
manifest.etude_source naming the current one rather than reusing a directory
that could retain superseded match blocks.

Updated200behavior audit excludes waterbend: mana34manualsource taps in18/64
games, baseline7in5/64; ordinarypaymentPayCost370/342. Waterbend taps77/20
are separate even though bothverbs map to policyTapForCost. Existing25/50/100
counts were already correctly filtered and matched the fresh audit. Helper
`.runs/audit-payment-behavior.py` now runs in each readout callback. Results
storedpayment-behavior-audit.json and published with the actualEtudeHTML.
Generationverified20261117T023637005600Z; manifest.json selectsit. Browserproof
`.runs/mana-report/report-u200.png` visibly has two modecharts with allfour
points and correcttablevalues. No extra games were played for audit/QA.

Browser proof during the next verified wait: headless Chrome with an isolated
profile rendered the actual Etude HTML. Screenshot is
`.runs/mana-report/report.png`, DOM is rendered-dom.html. Two uPlot canvases
show both mode-specific curves, with the same values as the verified score
table. Narrative, one-seed qualification and failure-exclusion methods are
visible. This was actual artifact QA, no new games or rental. Live exec20679
continued advancing through146during the check. Full longer readout still pending.

2026-11-17T00:59UTC goal follow-through: previous goal turn made concrete
progress; this turn revalidated live exec20679 and launcher clocks121→124.
Audited the terminal callback against the study's declared scored milestones:
it previously selected only the latest export. Corrected it to evaluate every
retained shared200/300/400/500checkpoint, plus the latest real shared export
if paused short of500. Verified those exports are scheduled and their baseline
partners exist. No additional rental or change to live training. Goal remains
active pending the longer readout; source is .runs/finish-delivered-point.py.

Original-population mana26502 has reached100, with raw/EMA/Adam delivered and
verified. Run cff017ad04a1, attempt5735187418ab: native completed34additional
updates from66,27.7minutes active training. GPU sfwjthy2x7e355 deleted
2026-11-17T00:01:36.267818UTC. The optional etude-result.json fetch returned404;
the actual native run record and all three learner files were fetched separately.
9053/9063training games completed;10engine-error games were discarded and
1660samples replaced. No policy action overflows. No deck-population change.

**Live continuation100→500:** run1734a29d05b4, attempt24f1a1094f55,
session19d18fbb8aea, physicalL40S atjny11f7iakod,
machine mtg265-resume-l40s-19d18fbb8aea. Same sourceC3,900decks,500-step
damping; complete raw/EMA/Adam import; collector/RNG restart declared.
Eight-hour/USD9lease; job7.25hours,regime23400seconds,finalization600,
stopreserve300. Total launcher rental cost before this segment
USD42.13381099617730839153412425; cap9fits total55authorization. Baselines
remain paused; slow continuous journals off. Actual completed updates105
confirmed; read fresh state rather than treating this number as current.

Controller `.runs/resume-500/launch.py`, admission.json, launch.log in the
study checkout. Unified exec20679. Source/queue publication occurs before rent;
all exact worker URLs were downloaded with fresh caches, and full100learner
admission passed on Mini before acquisition. Same admission/first-update/stale
progress deadlines as the100pilot. Controller fetches native record+learner
files, releases only its GPU, then `.runs/finish-delivered-point.py` selects the
latest real shared checkpoint, evaluates on Mini and updates/publishes the report.
No automatic rental replacement. Existing admission means do not submit again.

**Stable operator environment:** borrowed540checkout was removed during this
turn; use `/Users/jack/src/manabot.mtg-265-decision-shapes/.runs/operator/.venv`.
Its exact SDK0.4source came from Mini's already-used frozen control package
f8d44e7f88471d45d43a12680da691b028fbbe90ca92f6688889030fed21b055;
report dependencies match frozen DuckDB1.5.6/NumPy2.4.2. Nothing in another
checkout's environment was replaced. Invoke from `.runs/operator` with
`uv run --no-project --python .venv/bin/python python ...`. Launcher operations
use the real default ETUDE_HOME; only the isolated legacy report renderer sets
ETUDE_HOME to `.runs/report-home-legacy`. Do not confuse its cache with launch DB.
Nest Doppler etude/prd and manabot/prd when provider+R2 are needed; never print
secret values or signed URLs.

**Actual Etude report ready through100:**
`.runs/mana-report/decision_shapes.html`,154568bytes at last render;
`page-data.json` has6players,2separate decision-mode environments and12verified
split cells,60scored games/15paired blocks per cell. Source score data is
`.runs/mana-readout-complete-pairs`. Renderer `.runs/render-mana-report.py`
adds the research narrative to Etude's HTML; Etude itself does not include the
sibling Markdown automatically. Native recorder `.runs/build-mana-readout.py`
materializes retained games without rerunning them. Plain schemas/plots tested
against native sums. Data and report backed up at
`r2://manabot/experiments/decision-shapes-readout-20261116/etude` and sibling
report/manifest.json paths. `.runs/publish-mana-report.py` retains immutable
arena archives and exact replay extension; rerun after final local rendering.

384games attempted at25/50/100,383valid completions. At100ordinary mode,
pair09leg3 reproduces `clauses are bound before resolution` panic. The entire
pair09block is excluded across both modes and all checkpoints, leaving360
primary scored games; the23other valid games plus failure remain in the
excluded_games table and original evidence. This applies the direction to
skip broken cases rather than stall the study for another card repair. All
native replays matched, including the reproduced failed outcome.

Primary mana scores (ordinary/manual modes),60games each:
25:36/60,29/60;50:25/60,29/60;100:32/60,25/60. One training seed: no stable
early advantage. Full64-game manual-mode behavioral counts: mana individual
taps182→44→34, games with a tap51→21→16; baseline413→260→16, in59→57→7games.
Baseline had no manual-source training. Counts reflect different reached
states, not per-opportunity rates. Full automatic-pay counts mana373→446→404,
baseline319→409→398. The older64-game u50 panel remains separate.

Future callback adds an additional point only from a genuinely shared
checkpoint (final500or a retained monitor if paused). It handles baseline500's
final filename separately and preserves the actual candidate monitor filename.
Unexpected new failed pairs currently stop ETL assertions rather than silently
change scores; if that occurs, retain them and apply a documented common paired
exclusion consistently across all points before regenerating. No new rental is
needed for evaluation/analysis. Keep the goal active until the longer readout
is delivered; don't label the whole study complete from this early pilot.

## Earlier handoff and preparation

Jack Heart: "ok keep going" after the five-whys. Active goal:
"come back with an etude report showing interesting data on how mana payment options affect learnability".
Keep baselines paused; slow continuous game journals off. No new Task or Graph.
The existing study checkout remains /Users/jack/src/manabot.mtg-265-decision-shapes.

## Delivery repair verified

The continuation incorrectly declared training/run.json and learner files
relative to the parent's run root. These are attempt outputs. Correct keys are
attempts/c7eee875460d/training/<file> under parent9b87af18dcdb. All four
incorrect keys returned404; all four corrected signed-URL downloads passed
SHA256/length checks using fresh caches. The c3b4ee382eb527c304a4490c206f44a0f43259c2
source archive also downloaded through the worker path. No rental was needed.

Owned Mini rehearsal decision_shapes/b5dd9dda131c, attempt9dbe5a811401,
session5b92c9da9103: actual full-state continuation66→67 completed in roughly
five minutes on CPU. Etude delivered run record and raw/EMA/Adam files. The
delivered raw checkpoint then completed4/4 replay-verified mirror games under
manual source taps. These are device-change delivery checks, excluded from the
study comparison. No baseline was trained.

## Current real continuation

Run cff017ad04a1, attempt5735187418ab, sourcec3b4ee382eb527c304a4490c206f44a0f43259c2.
Machine mtg265-resume-l40s-77f3f4c86315, physical provider sfwjthy2x7e355,
manual-only supply mtg265-resume-l40s. Four-hour rental/USD5 cap, original
900 decks and mana seed26502, original parent66, target100,500-step damping.
Raw/EMA/Adam preserved; portable collector/RNG restart is explicit. Latest
confirmed updates70; subsequent fresh controller/launcher reads supersede this.

Controller .runs/resume-no-journals/launch-u100.py; log launch-u100.log,
admission-u100.json and request-u100.json in that study checkout. It requires
learner admission within30minutes and a first update within10minutes after
import, then aborts after10minutes without advancing completed updates.
It cancels its run and terminates only its own rental on exit. It fetches
terminal run record plus raw/EMA/Adam into outputs-u100. Do not duplicate or
restart this admitted run. Its exact current job was preflighted before rent.

Launcher rental total before this segment: USD41.53616383479675283174000001,
reported by Scheduler.rentals, inside the existing USD55 authorization. This
supersedes earlier estimated-cost snapshots; do not reconstruct bills.

## Evaluation and report next

The baseline's retained100 checkpoint is monitor-00000003.pt,4927595 bytes,
SHA256ac22e44ccc5a2d5cec5161912dfa75ba5ac687e4b2dbb5d9ee4a7ce7ef9660e5.
Use the new original-population mana100 checkpoint if actually reached, never
the filtered169 calibration or CPU67 rehearsal. If paused below100, report it
and use only a genuine common retained milestone; do not rename an update.

The committed evaluator now accepts QUICK_EVAL_MANIFEST with common update,
seed, player names, file basenames, SHA256 and lengths; QUICK_EVAL_PAIRS defaults8.
Planned next panel16pairs ×4crossed legs ×2shared modes =128games on Mini,
with the same96Yue-free held-out entries. Both players get each panel's native
decision mode. New engine includes the frozen-study Yue repair; retain its
runtime revision, and do not portray cross-update differences as purely training.

Mini eval runtime /Users/jack/.cache/manabot-evals/mana-readout-20261116/source
is the exact c3b4ee source with a matching cp313 extension and an existing venv
reused read-only. Source binding passed. Smoke outputs are its sibling
smoke-eval; local copy under .runs/resume-no-journals/owned-smoke/smoke-eval.
Future real output must be a separate u100 directory with a separate manifest.

.runs/build-mana-readout.py materializes native retained rows into actual Etude
evaluation blocks (no games replayed or rerun by this postprocessor), preserving
checkpoint hashes, update coordinates, per-game scores and receipt paths.
Store .runs/mana-readout-data; report configuration .runs/mana-report/decision_shapes.py.
It records u50 now and can add u100 from .runs/resume-no-journals/u100-eval/outputs
once admission-u100.json also carries the actual attempt id. Report and ETL
must remain explicit about one training seed, finite deal blocks and exploratory scope.

Additional u50 behavioral audit: manual-mode baseline196PayCost/117TapForCost,
mana217PayCost/9TapForCost; fourteen versus ten other activated abilities and
one decline each. Counts deduplicated by Command ID over32games. Repeated taps
are separate choices; different reached states prevent per-opportunity or
strategic-benefit conclusions. Retained in manual-use-audit.json.

## Landing direction — 2026-11-17T16:20UTC

Jack Heart: "ok, lets focus on landing the core manual payment change and the smarter autotapper. the smarter autotapper diff till seems like it has a lot of junk in it".
Core manual choice default: "Default on". Delivery slice MTG-382, checkout
/Users/jack/src/manabot.mtg-382-land-core-manual, PR554. Created/claimed for this
explicit new delivery request; no study Task or PR523 revived. Base code patch
c563330ea9:351added/6removed across11files, noexperiments/combat/Academyfeature.
30manaunit,20casting/activation/mana rules,65textCommand,sourcechoiceintegration
andall-target/all-featureclippy passed; newLLMrendererunderstands tap_for_mana
atPAY_OR_NOT separatelyfromwaterbend. Sourceguardunitsumsaturating. Native
CPython3.13 releaseextensionbuilt/atomicallyinstalled. ManualdeliverGraph
19dd2895-0064-4920-957f-bbee90f1d04b / process4152b1a3 running gate. Parentexec62614,
/tmp/manual-payment-ship-result.json. It owns shared historical replay/test
compatibility repairs; rootmustnoteditthatcheckoutwhileworkerownsit. Core
workerreports223selectednativedebug/68replayencodingpasses, 3b5fcdfa6308published.

Autotapper524 checkout /Users/jack/src/manabot.mtg-347-smart-tap. Syncedmain;
49debugpaymenttests,5authoredlive/headless/replaytests,all-targetclippy pass.
Refreshedactivew17-v4 corpus andrestoredobsoletev3evidence (oldPR'sv3diffwasjunk).
TwohugeauthoredreceiptJSONfiles (~16,700addedlines) are required generated
paymentbehavior evidence, not Academyfeatures. No experiment/sourcecontrol/UI
code in524. Currentheadbeforefinalpublishing f93bacb212;currentbenchmarkref
f62b5201e isthisPR'sown timing-passing run44120472876. Search105.067vs99.537s
(+5.6%),worst2.370vs2.767s,steps19581.9/svs18980.4/s:alltiminglimits pass, only
intentionallychangeddigests/countsfailed. Recordedthisrunasreference via
scripts/engine_budget.py;10%toleranceunchanged, docsreferenceupdated. This
supersedesold24%regressionquestion. Olduserreply "Allow the measured cost"
arrivedlater, butexceptionnotneededforlatest524timings.

Useralsoexplicitlyanswered "Accept the manual-choice cost" toPR554fresh
+16.3%searchtotal/+28.4%worstreply,fasterstepping. Steereddeliveryworkerwith
exactacceptance;approvedcost mayberecordedoncecorrectness/currentchecks pass.
Normalfuture10%budgetstays. Manualworkerhasalsoimplementedsourcefeasibility
shortcut preservingfullsolverfornestedcosts;newCIwillmeasurethathead.

Conformancetestrepair f93bacb212 isolatedonefile: check_frozen_case previously
regeneratedreference/optimizedfullgamesandthenreplayedthepairagain. Temur164
hit300s. Removedredundantsecondfulltraversal, leavingall14wholetracedigests and
lockstep checks plusseparatepublichandoffreplaytest. All20nowpass;largest181.778s,
total192.567s,none skipped, no seed/timeoutchanged. Handedcommittomanualworker
tocherry-pick, don'tduplicateedit. Smartplainlandingprocessnowrunning
`lf land --wait-and-fix`, exec96398, /tmp/autotapper-land.log; nootherGraph/process
ownedthatcheckoutatlaunch. Do notstartsecondwatcher. NeitherPRmergedyet.

5xexpanded400/500evalsfinishedonMini;960newgamesallvalid across60freshblocks
perpanel. Downloadedarchive .runs/expanded-eval-20261117/outputs.tar.gz inMTG265;
summary.json there. Newpoints400ordinary129/240,manual132/240;500ordinary128/240,
manual121/240. Withoriginalprimary60:400163/300ordinary,161/300manual;
500161/300ordinary,149/300manual. These are preliminarysummaryjoins, not yet
independently audited or incorporated into the publishedEtude report. Original
study remainsfrozen;noGPU/trainingrunning,baselinespaused. Focus remainslanding.

## Shipping stopped at explicit request

Jack Heart: "can you stop the automerge". Held MTG-382 shipping, terminated the
confirmed standalone524 `lf land --wait-and-fix` process PID59192, and disabled
GitHub auto-merge on both524and554. Do not restart either landing process or
re-arm auto-merge without a new explicit request to ship/land. Scope review of
524remainsrequested:19143addedlines,16740of them in two generated authored-match
receipts; runtime mana.rs429+autotapper.rs1254 includes focused tests. Remaining
fixture/support changes are to be reviewed, not assumed acceptable from counts.
