# Equal-update payment-model head-to-head

Scores are game points for the manual-trained bot against the
automatic-payment-trained bot at the same update count: one point per win,
half per draw, zero per loss. These results use two learned checkpoints,
without a heuristic opponent. Both bots share each game's evaluation setting.
Both training arms are tested under ordinary source payment and under manual
source options, including the setting they did not train in. This readout
compares the arms' relative strength; it does not provide a fixed-opponent
learning curve.

## Common-runtime early results — 2026-11-16 Pacific

The384scheduled games at25/50/100updates produced383valid completions and
one reproducible native panic (`clauses are bound before resolution`), at
100updates, ordinary mode, pair09, leg3. Exclude that entire paired block
across every checkpoint and both modes; retain all original games, including
the23other valid games in that block, in the evidence. The primary comparison
therefore has360scored games,15complete paired blocks/60games per panel.

| Updates | Mana-trained score, ordinary decisions | Mana-trained score, manual sources |
| --- | --- | --- |
| 25 | 36/60 (60.0%) | 29/60 (48.3%) |
| 50 | 25/60 (41.7%) | 29/60 (48.3%) |
| 100 | 32/60 (53.3%) | 25/60 (41.7%) |
| 200 | 31/60 (51.7%) | 34/60 (56.7%) |
| 300 | 30/60 (50.0%) | 35/60 (58.3%) |
| 400 | 34/60 (56.7%) | 29/60 (48.3%) |

The200checkpoint added128valid, replay-verified games. The complete series
now has512attempted,511valid and480primary scored games. The original384
games and the same common pair09exclusion described above remain unchanged.

The300checkpoint adds another128valid, replay-verified games, bringing the
selected series to640attempted,639valid and600primary scored games. Its
checkpointSHAis432432fc40047c61115962c4514fcf194cc57c347ab47996cf03736a9e156b4d.
Exact replay of the60primarymanual-modegames found12/316voluntaryfixedtaps
when automatic completion was also available for mana, versus0/282for baseline.
This measures reached microdecisions rather than independent whole payments;
it does not establish better source selection. Earlierpoints' corresponding
rates and exact retained analysis code appear in the actualEtude report.

At400, all128gamescompleted/replayed; primaryscores34/60ordinaryand29/60manual
reversedtheearliermanual-modeedge. The selectedseriesnowhas768attempted,
767validand720primaryscoredgames. Conditionalvoluntarytapswere32/301formana
and0/279forbaseline. Themodeeffect−8.3pphasadescriptivepaired-deal95%interval
[−18.3,+1.7]. Checkpointb669acf30eab1aba39021a302d9edbca7e5ccb75c53f38d9467a10af060e4970.

One training seed,26502: no stable early head-to-head advantage is visible.
All new evaluations use the same c3b4ee382eb527c304a4490c206f44a0f43259c2
runtime. These scores are not a claim about method superiority across seeds.

On the full64-game manual-mode panels, mana-trained individual taps fell
182→44→34at25/50/100updates; games with at least one manual tap fell
51→21→16. Baseline taps fell413→260→16, in59→57→7games, despite no
manual-source training. Automatic-payment actions numbered373→446→404for
mana and319→409→398for baseline. These are chosen-action counts over
different reached states, not per-payment opportunity rates. Both policies
increasingly used the automatic payer; the manual-trained policy did so earlier.

At200, manual source taps were47in23/64games for mana and11in4/64for baseline.
Automatic-payment choices in ordinary payment decisions were409and397.
These exclude waterbend: its taps numbered53and35. Both native verbs encode
as policy action typeTapForCost; action-space kind distinguishes them in
retained traces. Thus baseline has seen the tap action type during training,
although not the additional fixed-source offers. The chosen-action audit is
retained as`.runs/mana-report/payment-behavior-audit.json`.

Mana runcff017ad04a1 completed66→100in27.7minutes of active training,
retaining full raw/EMA/Adam.9053of9063training game attempts completed;
10engine-error games were discarded, with1660samples replaced. All900decks
remained in the recipe. There were zero policy-action overflows in that
segment and the evaluated panels. The GPU was confirmed deleted at
2026-11-17T00:01:36.267818UTC. A missing optional launcher control file did
not prevent fetching/hash-verifying the run record and all three learner files.

Actual Etude HTML and table data are retained at
`.runs/mana-report/decision_shapes.html` and
the Etude generation named by
`r2://manabot/experiments/decision-shapes-readout-20261116/manifest.json`.

The current200checkpoint is the retry's
7ea93d518b037d93836756f786f65ebb48355d3d6dc51afa6a70260f1b0fdf67.
The earlier interrupted branch's200scores (29/60ordinary,33/60manual) remain
separate retained evidence. They are not pooled with this series. A replaced
comparison rebuilds the legacy Etude query cache from the selected blocks.
Immutable native arena archives and the exact replay extension are recorded
by that prefix's sibling manifest.json. The HTML includes methods, the failed
block's exclusion and paired-deal uncertainty; it keeps decision modes as
separate environments. CPU delivery-smoke games and the older64-game u50
panel are excluded from this series.

Continuation1734a29d05b4 reached228before supervisor-triggered cancellation:
a storage observation exceeded its placement lock, and controller cleanup
cancelled healthy training. Its200checkpoint and games survive, but final
raw/EMA/Adam exports do not. The GPU is confirmeddeleted. Launcher study
cost then totaledUSD44.07937399903841946907154161.

Retrybe20e41fb3bf preserves complete100raw/EMA/Adam,900decks,500-step damping
and sourceC3. Its bounded observations handle placement fencing, and controller
faults no longer cancel live learning from finally. After L40S capacity refusal
atUSD0, the samequeuedrun acquiredRTX4090afiyhmnwun5une. Updates101–103
are confirmed. The8hour/USD9lease cap fits the original55authorization.
Baseline remains paused. Primary same-update comparisons from this retry
replace, rather than pool with, the interrupted branch; oldgames remain retained.
Its terminal callback evaluates every shared200/300/400/500milestone plus
the latest shared export if paused, on the ownedMini, then updates the report.

## Earlier schedules and observations

2026-11-16 expanded exploratory readout, before the new games: evaluate
matched raw checkpoints at25,50and100updates, each under both shared decision
modes, on16fixed held-out deck pairs (128games per checkpoint). All three
points use the c3b4ee382eb527c304a4490c206f44a0f43259c2 evaluator and the
same frozen-study engine with the narrow Yue repair. Re-evaluate50rather than
pool its earlier eight-pair panel from a different runtime. The original64
games and report remain separate evidence. No additional training is needed
for25or50;100depends on successful completion of cff017ad04a1. This is one
training seed's exploratory early trajectory, not a general method claim.

2026-11-16 continuation: the original mana candidate stopped at66; its first
GPU continuation delivered no updates because its declared input keys omitted
the parent's attempt directory. All four corrected inputs have now been
downloaded through the worker's signed-URL path with fresh caches and verified
against the recorded SHA256/lengths. The frozen source archive also downloaded.
An owned Mac mini rehearsal, `decision_shapes/b5dd9dda131c`, completed one
CPU update from66to67 and Etude delivered raw/EMA/Adam plus its run record.
That device-change rehearsal is delivery evidence, not a study candidate.

The evaluator now accepts an explicit `QUICK_EVAL_MANIFEST` with common update,
training seed, player names, file basenames, hashes and lengths, and an explicit
`QUICK_EVAL_PAIRS` (default8). The original u50 defaults and frozen outputs
remain reproducible from their original commit. Use one mirror pair of the
delivered rehearsal checkpoint to verify evaluation consumption before a
longer continuation; keep those games out of the learning comparison.

The retained u50 manual-mode Commands add a behavioral observation: among
PAY_OR_NOT decisions the baseline chose196 automatic payments and117
individual source taps, whereas the mana-trained policy chose217 automatic
payments and9 individual source taps. There were also14versus10 activated
abilities and one declined choice per policy. These are chosen-action counts
over32games, deduplicated by Command ID; repeated source taps count separately.
They are not per-opportunity rates or proof that either policy pays better,
because the policies encountered different states. Source:
`.runs/quick-head-to-head/manual-use-audit.json` and the original retained traces.

Exploratory check requested 2026-11-16 UTC: compare available policies at the
same number of updates, not a scored finding about learnability. Compare raw
update-50 checkpoints of seed26502: baseline4218e16c4678 and original
mana-taps9b87af18dcdb, both trained on the same900-deck population. The latter
ended at66updates due to its wall budget; the separate Yue-excluded169-update
calibration is not substituted into this comparison.

Eight deterministic pairs from the held-out100-deck corpus, excluding decks
with Yue in the main or sideboard for both policies, with four crossed
deck/seat legs per pair. Run32games under ordinary decisions and32under
source-tap decisions; the process-wide mode applies equally to both policies.
Report these modes separately: neither mode is a neutral common action space.
Shared native trivial-decision skipping and first-legal policy overflow remain
as trained. Keep all attempted, invalid, timed-out and unattempted games;
only complete replay-verified four-leg pairs enter a paired score.

Use the committed study engine/backend and exact world-bound checkpoints;
never rebind a checkpoint or insert the new production autotapper. Original
monitoring receipts bind both files to50updates. Files and summaries are Etude
outputs; detailed evaluation retains Commands, replay receipts and allocation
identity. No games run on the laptop. No baseline training restarts.

One manually acquired L4, at most two hours and USD2 including startup, with
one bounded job and cleanup afterward. The launcher's study rental total at
planning was USD32.11969780140406483881217442; this fits the existing USD55
total authorization. Do not automatically acquire replacements or retry a
failed admission without inspecting it. This small one-seed comparison has
limited precision and cannot establish a general training-method benefit.

2026-11-16 placement change: the user suggested the laptop or Mac mini for
this small panel. GPU run e9589a885adf was cancelled during setup, with no
games delivered. Move the same checkpoint pair and schedule to an isolated
source/runtime directory on mini-heart, using CPU inference and two active
games. Do not replace another checkout's environment. Source changes only
placement/device and concurrency; report it as the same exploratory check.

## Results — Mac mini CPU

All64scheduled games completed, with no draws, invalid games, timeouts or
replay failures. Candidate was the mana-taps-trained50update checkpoint;
opponent was the baseline-trained50update checkpoint, both seed26502.
Checkpoint digests were verified against the frozen input receipts in every
evaluation request. Both panels used the same8held-out deck pairs drawn from
96Yue-free entries, crossing decks/seats over4legs.

| Shared decision mode | Baseline wins | Mana-trained wins | Mana-trained win rate | Evaluation seconds |
| --- | ---: | ---: | ---: | ---: |
| Ordinary decisions | 20/32 | 12/32 | 37.5% | 69.94 |
| Manual source taps | 17/32 | 15/32 | 46.875% | 82.16 |

These are separate mode panels, not64independent games in one arena. With
one training seed and8paired-deal blocks per mode, this small exploratory
check establishes that the checkpoints can play/replay under both modes;
it does not establish either training method's superiority or equivalence.
The baseline won more games in this sample.

Evaluation itself took152.10seconds summed over pair receipts, excluding
environment setup/native compilation. Mini results and full traces remain at
`/Users/jack/.cache/manabot-evals/decision-shapes-u50/outputs/`; a local copy is
being retained under `.runs/quick-head-to-head/mini-results/`. Placement source
is74d21dec68. The cancelled GPU attempt played no games; its specific pod was
provider-confirmed deleted before this result. No baseline training restarted.
