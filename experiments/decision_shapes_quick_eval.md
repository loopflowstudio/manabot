# Equal-update payment-model head-to-head

## Completed readout — 2026-11-17 Pacific

These are game points for the manual-trained bot against the automatic-payment-
trained bot at the same update count: one per win, half per draw, zero per loss.
There were no primary draws. Both are learned checkpoints, without a heuristic
opponent. Both bots share each game's evaluation setting. Both training arms
are tested under ordinary source payment and under manual source options,
including the setting they did not train in.

| Updates | Manual-trained points: ordinary decisions | Manual-trained points: manual sources |
| --- | --- | --- |
| 25 | 36/60 (60.0%) | 29/60 (48.3%) |
| 50 | 25/60 (41.7%) | 29/60 (48.3%) |
| 100 | 32/60 (53.3%) | 25/60 (41.7%) |
| 200 | 31/60 (51.7%) | 34/60 (56.7%) |
| 300 | 30/60 (50.0%) | 35/60 (58.3%) |
| 400 | 34/60 (56.7%) | 29/60 (48.3%) |
| 500 | 33/60 (55.0%) | 28/60 (46.7%) |

One training seed, 26502: the manual-mode edge at 200–300 reversed at 400–500.
The final 500-update result is 33/60 ordinary and 28/60 manual. This pilot does
not show a stable playing-strength benefit, establish equivalence, or measure
absolute improvement against a fixed reference. Each model has 478,466 trainable
parameters; both use the original 900 training decks and 500-step damping.

Sixteen fixed held-out deck pairs drawn from the 96-deck Yue-free pool, four
crossed deck/seat legs and two shared native modes give 128 attempted games per
checkpoint. Across seven points: 896 attempted, 895 valid. At 100 ordinary mode,
pair 09 leg 3 reproduces `clauses are bound before resolution`. Excluding that
entire pair across all points and both modes leaves 840 primary scored games,
15 complete paired blocks/60 games per panel. The other 55 valid games in that
block and the failure remain retained. Intervals resample whole paired-deal
blocks and do not measure variation across training seeds. Deals are reused
across checkpoints. All native replay receipts matched their retained outcomes.

Exact replay of the primary manual-mode games also measures the opportunities
where both automatic completion and a fixed-source tap were policy-visible.
At 500, the mana-trained bot chose voluntary taps in 18/312 such decisions
(5.8%); baseline chose them in 0/298. Earlier rates and the full conditional
counts are in the Etude report. Waterbend and decisions without automatic
completion are separate. Repeated taps can create more decisions within one
payment; these rates describe reached decisions, not source-selection quality.
On the full 64-game manual panels, source taps at 500 were 29 in 13 games for
mana and 10 in four games for baseline.

Actual Etude HTML: `.runs/mana-report/decision_shapes.html`. The complete current
Etude data generation, native arenas, exact replay extension, analysis code,
completion audit and learner delivery hashes are named by
`r2://manabot/experiments/decision-shapes-readout-20261116/manifest.json`.
The verifier independently joined native winners, registered checkpoint hashes,
training update records and replay receipts to the Etude cells at all seven
points. It confirmed the 896/895/840 totals and zero policy-action overflows.

Final mana run be20e41fb3bf continued complete raw/EMA/Adam state from update
100 to 500, same 900 decks and source C3. It completed 106,547 of 106,573 game
attempts, discarding 26 engine-error games and replacing 4,519 samples. All
learner files were delivered/hash-verified, and GPU afiyhmnwun5une was confirmed
deleted at 2026-11-17T08:14:52Z. Launcher-reported study cost, including retries,
is approximately USD48.88, within USD55; some costs remain estimated. Baselines
remain paused. The original six-run comparison remains incomplete.

At 500, mana had 133,107 completed games and 24,388,819 learner transitions;
baseline had 133,908 and 24,577,902. Equal updates therefore give close, but not
identical, sample counts. Mana's earlier training crossed a narrow Yue repair
and collector/RNG restarts; all new evaluations use the same frozen C3 runtime.
These differences limit causal attribution to the action-space change. No
claim about later production autotapper changes is made.

The interrupted continuation1734a29d05b4 reached228and retained an earlier
200-update checkpoint. Its29/60ordinary,33/60manual results remain separate;
the primary series uses the retry's200checkpoint. Rebuilding the derived
Etude query cache prevents superseded branch blocks from being pooled. The
older64-game u50 panel from another runtime and CPU delivery-smoke games are
excluded. No new games were run by materialization or the completion audit.

## What did the 18 voluntary taps change?

Exact policy-free replay of the 500-update primary manual-mode panel finds
18 voluntary fixed-source taps across **8 payments in 7 games**. All 60 game
replays match their original frames, Commands, actors, state digests and outcomes.
At each choice, a native clone compares automatic completion with the recorded
remaining payment choices. This evaluates payment consequences, not win value
or the policy's intent. No additional games, inference or rental were needed.

| Payment | Manual taps | Automatic payment | Recorded completed payment | Interpretation |
| --- | ---: | --- | --- | --- |
| Epic Downfall, {1}{B} | 1 | Swamp115 + Island117 | Swamp115 + Island145 | Different Island copy; same remaining color counts. |
| Shared Roots, {1}{G} | 1 | Swamp109 + Forest128 | Same sources | Matches automatic payment. |
| Zuko's Conviction, {4}{B} | 1 | Swamp114, Islands116/123/132, Swamp149 | Same sources | Matches automatic payment; both preserve the animated Swamp139, which subsequently attacks. |
| Path to Redemption, {1}{W} | 2 | Plains153 + Island160 | Plains169 + Island160 | Different Plains copy; same remaining color counts. |
| Lost Days, {4}{U} | 5 | Three Islands + two Plains | One Island + four Plains | Leaves three Islands/two Plains rather than one Island/four Plains: plausible color preservation, but no blue card remains in hand at payment. The next actions crack a Clue and play a Plains; no demonstrated payoff from saved blue. |
| Cunning Maneuver, {1}{R} | 2 | Swamp122 + Mountain138 | Mountains138/159 | Preserves black instead of red. Hand is empty after casting; no demonstrated black-mana follow-up. |
| Fire Nation Warship, {3} | 3 | Mountains116/121/125 | Mountains116/121/134 | Different Mountain copy; same remaining color counts. All cards in hand apart from the Warship require black, and no Swamp is available. |
| Fire Navy Trebuchet, {2}{B} | 3 | Swamps117/131 + Mountain122 | Mountains122/142 + Swamp131 | Preserves black instead of red. Counterexample: automatic completion leaves Fire Nation Cadets as a legal immediate cast; actual payment removes that option and trivial skipping proceeds to attackers. Cadets is cast later in the actual game, not at this decision. |

Five of the eight payments match the automatic source set or differ only in
basic-land identity/color counts. Three change the colors left untapped; one
has a plausible benefit, one has no evident follow-up, and one loses a concrete
immediate cast. This is **mixed behavior, not evidence of learned superior mana
management**. Card identity can matter even between basic lands, including future
animation and turn history; matching colors is not a proof of strategic
interchangeability. None of the selected sources in these 18 decisions is
currently animated. These are eight payments, not 18 independent examples.

Trace locations (pair / crossed leg / starting decision revision):
Epic Downfall 04/0/67; Shared Roots 06/1/21; Zuko's Conviction 07/0/50;
Path to Redemption 07/1/79; Lost Days 07/1/152; Cunning Maneuver 10/1/94;
Fire Nation Warship 13/3/23; Fire Navy Trebuchet 15/3/30.
All are from run be20e41fb3bf, update500, seed26502, frozen C3 runtime.
Native snapshots, all 18 choices and cloned branches: `mana-cases-u500.json`.
Analysis script: `.runs/inspect-mana-cases.py`. The frozen text renderer rejects
these experimental tap offers, so the audit uses native capture/observation JSON
directly rather than changing the frozen runtime.

Retained case audit: `r2://manabot/experiments/decision-shapes-readout-20261116/manual-payment-cases-u500/manifest.json`.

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
