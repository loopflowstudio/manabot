# MTG-725 open questions

- **`MEDIUM` cap sizing (reversible).** Taken: `44 h / $6.00 / 8` (exact 2× of
  `22 h / $3.00 / 4`). Alternative: `40 h / $5.50 / 6`.
- **Equal-updates endpoint against shorter frozen cohorts (reversible).** Taken:
  `equal_update_target` reads the highest shared update (`u400` / `u2000`).
  Alternative: mark equal-updates missing when the control ends early.
- **Keep `tla-v3` for the 4,000-step schedule (hard to undo once `tla-v3`
  control pins exist).** Taken: keep the version, dated ledger amendment.
  Alternative: bump to `tla-v4`. For `ship-review`. Note: MTG-655's 2,000-step
  TLA+FDN champion is also titled `tla-v3` but never used the standing `settings()`.
- **Equal-time endpoint release (changes a documented rule for future trials).**
  Taken: read once the candidate is past the control end. Alternative: wait for
  run end (~13 h later on L4). For `ship-review`.

- **`tla-v3` cohort owner (outward).** Recommended: steer MTG-662 to also pin
  the `tla-v3` `MEDIUM` cohort. Alternative: a separate Task. For `ship-review`.

- The evaluator uses Etude’s saved checkpoint order for the last save at each
  update, including saves on a continuation.
- Draft publication uses `gh pr create --draft` with the installed Loopflow
  version. Its `lf publish` command marks PRs ready.

# MTG-671 open questions

- **CR 601.2g/h payment order (needs a person).** The engine offers one interleaved
  payment decision and withholds a delve exile until a graveyard-reading mana ability
  is tapped. Following the rules' order (activate mana abilities, then pay) would remove
  delve-vs-mana coupling but changes the payment action space, replay digests and
  Academy's payment panel. Taken: leave as is (2a). Alternative: file a Task to study it.
- **One read set vs. direct/characteristic split (reversible).** Taken: one read set;
  Teval + Theorix runs a ≤ generic+1 state coupled search. Revisit if `bench_steps` shows it.

- The shared read slice uses a graveyard-and-exile revision so an exile-only
  zone move refreshes a layer that counts exiled cards.
- The catalog guard checks registered definitions and their inset spells.
  Catalog registration supplies the back faces, meld results, tokens and emblems.
- The ten-Forest regression treats 155 visited states as an upper bound so a
  cheaper search can pass. Its payable and unpayable controls cover legality.
- The classifier returns `None` for settled statics. A retained static may
  have an empty read set, so the catalog guard still checks it.

## MTG-685 sync

Main retains the shared scratch paths for MTG-671. The MTG-685 plan and tour
are archived in `.lf/scratch/mtg-685-review` alongside its earlier reviews.

## MTG-716 sync

Consign uses the composable target clause from main. Its ability branch adds
an optional kind restriction, so clauses that accept either ability kind keep
their existing serialized form.

## MTG-703 sync

The Academy fixtures use main's recorded commands, which match the Hobbit
branch's commands. The combined catalog gets new conformance receipts under
`hob-batch-1-target-clauses`. The main-side receipts remain as frozen evidence.

## MTG-716 and MTG-703 sync

Mind Twist selects X cards from the targeted hand and discards them as a
batch through the random selection path used by Curse-Marring Demon and
Getaway Barrel. The Academy openings retain main's Commands, which match
the FRA branch's Commands. The active receipts use the combined catalog.
The FRA review notes are archived in `.lf/scratch/mtg-716-review`.

## MTG-597 assumptions and choices

Settled choices and their alternatives live in the plan's "Choices taken
headless". Open for ship-review:

- **Scope widening (premise question).** Standard-set judgment (~2,840 unbuilt
  identities) moves into `review.jsonl` and the November ledgers freeze, which
  changes `card-implement.md` and `card-batch.md`. Taken because one record per
  idea; the roadmap did not say either way.
- **CLI name** `scripts/cards/coverage.py report|refresh` is cheap now and
  awkward later.

## MTG-597 implementation choices

- Kept defect-only rows for admitted cards and authored-set reports such as
  `report --set lea`. Authored sets can report test gaps using the native
  catalog. Target lists supply the membership for `--missing`.
- Kept `targets.tsv` as the work order and `--cube <list>=<path>` for cube
  imports. Sheet rows follow their hosts from the shared sheet inventory.
- Added `report --members` for per-identity audit evidence, including the
  complete paper Arena list when bulk data is supplied. `--missing` prints
  Oracle IDs so authors can find the exact review row.
- The frozen VOW ledger only covers the 41-card batch now admitted, and the
  November snapshot has no TRK ledger. Used the available cube and Standard
  reviews when they overlap. Kept blank cohort fields for the 329 unbuilt
  identities where the retained sources supplied no judgment.
- When two ledgers reviewed the same identity, the earlier target supplies
  the cohort. Kept each distinct obligation and uncertainty and ordered
  dependencies with the earlier target's entries first.
- Card authors record cross-Task blockers in the batch plan. The review row
  keeps rules judgment, and its `defects` field tracks known card bugs.
- **Sheet rows leave `targets.tsv` (revises the earlier done-when).** Concept
  review 2 recommended 19 hand-written rows with sheets derived from
  `SHEETS`, and committed membership in both report modes. Taken (1a, 2a,
  3a); alternatives in the plan's "Choices taken headless".
- **Bulk snapshot older than committed membership.** Show `dates unavailable`
  for the affected New and Reprinted cells and keep the committed identity
  counts. Refresh alone resolves the pinned sheet printing IDs.
- **Adjacent products → direct card check (revises done-when).** Concept
  review 3 recommended asking "which new Standard-legal cards are in no
  Standard list" over the bulk file and deleting `ADJACENT` and its table
  (1a). Taken for Pass 4; alternatives 1b (keep both) and 1c (as built) in
  the plan's "Choices taken headless".
- **Banned booster cards are Stage 1 work (concept review 4, 1a/2a).**
  Taken: commit `<set>-boosters.tsv` so a set closes for Limited; Vivi
  Ornitier and Cori-Steel Cutter move from Gaelaria to FIN/TDM. Alternative:
  keep bulk-only (1b) or as built (1c/2b). Roadmap silent; for ship-review.
- When the flags are unpopulated, both report modes show the committed host
  count with the unpopulated marker. A refresh drops a generated booster list
  if the supplied snapshot no longer flags its host.
- The set's `--missing` output prints shared set and main-booster cards once.
  Selecting the booster list directly still shows all its missing cards.
- The Standard gap groups each identity under its first paper set. Same-day
  printings use the first set code alphabetically. The cutoff uses Standard
  targets present in the supplied snapshot. With no target dates, the check
  has no cutoff and emits no gap lines.

## MTG-725 sync

The shared plan, concept review and tour continue to describe MTG-597. The
MTG-725 versions of those three files are in main commit `76532034d`.

## MTG-582 sync

The Academy openings use main's recorded Commands, which match the VOW branch's
Commands. The Hobbit and VOW receipts use the suffix `hob-batch-1-vow-commons`.
The branch keeps its VOW plan and tour in `scratch/`.

The MTG-582 compress pass keeps the existing JSON shapes for searches and
library looks. It uses the Serde attributes on each selection domain. The
VOW reading order and handoff record stay with its plan under `scratch/`.

The FRA sync uses the shared benchmark advance helper and keeps both catalog
fixtures' entries. The refreshed receipts use the suffix
`fra-special-guests-hob-batch-1-vow-commons`.
- **Stale planning rows (concept review 5, 1a).** Taken: removed the seven
  rows for cards main built after the conversion; rerun `report` after the last
  sync before landing. Alternative 1b: leave them for the next VOW Task.

## MTG-597 compression

A selected authored set includes linked defects for its eligible definitions,
including cards outside the visible membership lists. This follows the same
selection rule as its untested-card and leftover-review problems.

## MTG-597 draft publication

- The installed `lf` lacks `lf pr publish` and its `lf publish` creates ready
  PRs. Use `gh pr create --draft` after `lf sync`.
- The final verifier passed 22 Rust catalog tests and 247 Python tests. The
  December 4 snapshot reproduced all 42 lists and showed zero new Standard
  identities outside the targets. Reconciliation found all 517 FDN ledger
  identities admitted and all obligations retained for the 121 unbuilt HOB
  entries. Each live set list omits the five basic lands in its ledger.

## MTG-689 sync

Main's VOW notes keep their paths. The CUDA compile plan, questions and tour
are archived in `mtg-689-review/`. CUDA compilation applies to v11 policies.
The benchmark pins the measured 2,000-update schedule while the standing TLA
recipe adopts 4,000 updates.
This sync target predates PR #736. The later landing of PR #736 or #738
owns enabling compile in `load_evaluator` and recording it in
`InferenceExecution`.

The installed Academy smoke test reproduced HTTP 500 with FastAPI 0.165.1
and OpenTelemetry 1.46. Disable FastAPI's OpenTelemetry log integration in
Academy while keeping the existing local logging and supported dependency range.


## MTG-738 assumptions and choices

Settled design lives in the plan's "Design" section. Open for ship-review:

- **Same execution config for calibration and scoring (reversible).** Taken
  per concept review. Passed over: calibrate at workers=1, score at workers=4.
- **Panels moved to screen 192..207, confirm 208..271 (reversible before
  scored runs).** The earlier 32..111 overlapped the standing TLA control's
  scheduled indices 0..191.
- **Missed rungs stay on the curve at observed latency (taken, recommended).**
- **MTG-720 runner migration (outward).** Recommended: after flat_mirror
  parity, steer MTG-720 to adopt the shared harness. Not done here.
- **Later challengers' promotion panel (taken, recommended).** Reuse the
  published confirm panel for comparison only; promote on fresh reserve deals.
- Checked the old restore against the synced base. Preserve main's mirror tree
  and credit clocks and resume the harness from the reconciled dependency
  stack. The [plan](plan.md) records the merge conflicts.
- Wrote the pre-play report while the stack is being reconciled. The five-point
  scaling and 55% direct-duel predictions are hypotheses for this panel, based
  on the earlier mirror study and MTG-720's registered duel threshold. The
  report leaves promotion decisions for the scored evidence.

- **Pass 1 stage selection (reversible).** Use a JSON stage file selected by
  `MANABOT_SEARCH_STAGE` for seed panels, worker count and measured or frozen
  integer budgets. Keep the stage file and scoring revision together so the
  offline reader reuses the exact environment and match keys. The initial
  w64 screen uses MLX fp32 and one worker on mini-r2 with the MLX extra.
- **Offline fixture (reversible).** Use a tiny seeded CPU checkpoint and two
  bounded land decks for the CLI and custom-worker smoke. Incumbent parity
  uses real w64 weights and the first two scheduled TLA screen deals.
- **Panel exposure.** Keep the declared indices. MTG-739 uses 200–203 for
  calibration and has declared a conditional confirmation subset of 240–271.
  Recheck completed exposure before MTG-738 confirmation and annotate it in
  the report.
- **Colab placement.** Use `colab-l4-4x-s2` for both screens.
  Keep one worker and retain fp32 for w64 and bf16 for w384l8. Start with the
  declared budgets 32 and 128 and use the first delivered deals as the
  throughput probe. Bound the grouped screen windows at six and nine hours,
  respectively. When the quoted free slots were no longer usable and
  immediate launch hit the scheduler lock, submit through Etude's queue on
  the same template. Read the actual lease and cost admission before any
  follow-up. Do not submit duplicates while either request is live.

  The workspace SDK stays locked at 0.5.1. Use a 0.5.3 uv overlay for this
  server's launcher database:

  ```sh
  doppler run -p manabot -c prd -- uv run --no-sync \
    --with 'etude-sdk[eval,s3]==0.5.3' etude wait --experiment search_ladder
  ```

- **Sync onto `64e7b6478a` (reversible).** Keep MTG-738's active plan,
  decisions, concept review and tour at the shared scratch paths. MTG-732's
  versions remain in the incoming parent. Keep main's vectorized evaluation
  ownership and document the scalar search runner alongside it. Search uses
  main's device selector and resident cache after removal of
  `policies_for_match`. Read frozen Colab deliveries at their scoring revision.

- **Held readback.** Read the grouped launch ID or a member run directly from
  Etude's tournament records. A stage file labels held runs and flags unheld
  arms. It never regenerates a match key. Both old Colab IDs reopen all 96
  original Dynamo failures from the synced checkout without a source archive.

- **After the failed screens.** Keep compilation and the declared compact CUDA
  layout on both widths. Fix the input that Dynamo guarded in inference mode.
  Treat CPU Dynamo parity as a code check and require a replay-verified L4 deal
  before treating the repair as a working measurement path.

- **Offer contract for the ladder (reversible until scoring; for ship-review).**
  Both pins save `max_actions=64`, `action_overflow="first-legal"`. Measure
  that retained prefix on the live root and every simulated ply, as
  `manabot/eval/search_seat.py:106` does. Passed over: widening root, flat
  rollouts and tree layout to all offers, which measures a different
  deployment and needs its own baseline.

- **Sync onto `76f9aaac2c` (reversible).** Keep the active MTG-738 plan,
  review pages, decisions and tour at the shared scratch paths. MTG-227's
  scratch versions remain in the incoming parent. Take main's engine,
  conformance receipts and FRA/VOW curriculum unchanged.

- **Probe placement (reversible).** Use the initial 32-command flat and
  128-command tree budgets, only deal 192 per comparison. Reserve at most
  0.5 h / USD 0.40 per comparison before considering any screen. The observed
  job window starts with the first recorded match callback and ends at the
  last recorded delivery. Launcher allocation time and slot occupancy remain
  separate cost-sizing observations.

- **Cutoff accounting (reversible).** Use the native fixed-layout root encoder.
  The convenience encoder widens before applying overflow, which the two-offer
  fixture exposed. On simulated rows, inspect the native frame only when
  the encoded row reaches the cap. This counts actual omissions without adding
  a native binding or decoding frames on ordinary plies.

- **Sync onto `53d535a912` (reversible).** Keep MTG-738's active plan, review
  pages, decisions and tour at the shared scratch paths. MTG-764's versions
  remain in the incoming parent. Compare pooled hero policy inputs with the
  same fixed layout and overflow mode as the tree evaluator. Keep both
  truncation counts and the pooled-prior rounding diagnostic.

- **Full screen reservation (reversible).** Use a fresh `colab-calibration-1`
  pass for both widths, since this is a new measurement and the two original
  Colab screens are frozen failures. Etude sums the three comparison caps
  into one group per width. Each one-hour, USD 0.50 comparison declaration
  therefore gives its group three hours and USD 1.50, not three hours per
  comparison. Keep the raw, flat-32 and tree-128 arms together on the first
  screen. Read the run IDs returned at submission, not the proposal IDs.

  Requote with the pinned SDK overlay and the explicit storage source the
  server requires. Set the stage to `w64-calibration-1.json` or
  `w384l8-calibration-1.json` in `.lf/scratch/search-ladder/`.

  ```sh
  MANABOT_SEARCH_STAGE=.lf/scratch/search-ladder/w64-calibration-1.json \
    doppler run -p manabot -c prd -- uv run --no-sync \
    --with 'etude-sdk[eval,s3]==0.5.3' etude launch experiments/search_ladder.py \
    --rent colab-l4-4x-s2 --source r2://manabot/jobs/search_ladder --quote
  ```

- **Full screen submission (reversible).** Use `etude queue` on the same
  shared L4 template with the same quoted stage files. The earlier immediate
  launch hit the scheduler lock. Wait on the two accepted launch IDs
  (`search_ladder/evals-dd2becd563ac` and `search_ladder/evals-e13eba5198d3`)
  without submitting duplicate screens.

- **Second screen grouping (reversible).** Use one measured flat-128
  member for both w64 targets that proposed 128. Keep the exact distinct
  proposals on w384l8. Budget 2.5 h / USD 1.30 and 4 h / USD 2.00 for the
  groups against the measured-panel projections of 1.36 h and 2.58 h. Once
  delivered, pass the initial grouped run and the relevant new member run
  to `calibrate --run` in that order, using the algorithm name as
  `--comparison`. Reading the whole second group as one target's history
  would wrongly mix the w384l8 flat budgets. Check that the held and proposed
  scoring environments still match after sync.

- **Sync onto `0ceae02f9d` (reversible).** Keep MTG-738's active plan,
  decisions, concept review and tour at the shared scratch paths. MTG-228's
  versions remain in the incoming parent. Take its Earthbend regressions and
  QA notes unchanged. The only incoming runtime source edit is a rule
  citation, which changes source identity even though gameplay is unchanged.

- **Freeze the scorer separately from the Task branch (reversible before
  confirmation).** Recover the exact `bd32393fa3` source with `etude source`
  from `search_ladder/evals-dd2becd563ac` and pass the current stage file by
  absolute path. Both declared second screens then match the first screen's
  held environment exactly. Keep one worker on the shared L4, as the
  measured history cannot calibrate a different GPU class. Keep the sync
  in the Task checkout. Don't substitute the held digest into a declaration
  made from newer source.

  Etude accepted both launches. Wait on those IDs together, without
  resubmitting w384l8 after a capacity refusal:

  ```sh
  doppler run -p manabot -c prd -- uv run --no-project \
    --with 'etude-sdk[eval,s3]==0.5.3' etude wait \
    search_ladder/evals-6ec07af45d4b search_ladder/evals-9d3be3b31347
  ```

- **Read each complete member as it arrives (reversible).** A partial
  `summarize` result shows progress, but only an exact 16-deal member can
  feed `calibrate`. This lets w64 calibration progress while w384l8 waits
  for capacity, without turning delivery observations into strength evidence.
  For the next w64 flat proposal, use the held member rather than guessing
  from the incomplete table:

  ```sh
  doppler run -p manabot -c prd -- uv run --no-sync python -m experiments.search_ladder calibrate \
    --input r2://manabot/jobs/search_ladder --comparison flat_mirror --target 0.5 \
    --run evals-dd2becd563ac --stage .lf/scratch/search-ladder/w64-calibration-1.json \
    --run w64-screen-colab-calibration-2-flat-128-flat_mirror-vs-raw-3a6cadc806dd \
    --stage .lf/scratch/search-ladder/w64-calibration-2.json
  ```

  The same flat member supplies the 2.0 s target. The w64 tree member is
  `w64-screen-colab-calibration-2-tree-512-mirror_tree-vs-raw-fba3f4ba1ab7`.

  For w384l8 use the initial group `evals-e13eba5198d3`, then the held member
  for each target with `w384l8-calibration-2.json`:

  | Target | Member |
  | --- | --- |
  | Flat 0.10 s | `w384l8-screen-colab-calibration-2-flat-20-flat_mirror-vs-raw-5b574682d2b3` |
  | Flat 0.50 s | `w384l8-screen-colab-calibration-2-flat-122-flat_mirror-vs-raw-76b9551bb22f` |
  | Flat 2.00 s | `w384l8-screen-colab-calibration-2-flat-128-flat_mirror-vs-raw-a410978c0065` |
  | Tree 0.50 s | `w384l8-screen-colab-calibration-2-tree-500-mirror_tree-vs-raw-1133e52ac413` |

- **Sync onto `ca2349014f` (reversible).** Keep MTG-738's active plan,
  decisions, concept review and tour at the shared scratch paths. The
  incoming MTG-780 scratch versions remain in main at `ca2349014f`.
  Take main's engine, ability coverage report and QA evidence unchanged.
  No checked-in conformance receipts changed. Keep held L4 calibration
  bound to its original scorer at `bd32393fa3`.

- **Placement handoff.** Read the two existing runs in place. Use the L4
  third-stage quote as a sizing receipt only. Do not submit it or apply its
  L4 budgets to G4 or mini-r2. Keep the work on one frozen source and one
  placement within any replacement calibration and confirmation. The
  `flat-20` member has a stored failure at seed 41104, leg 0, so its timing
  cannot feed `calibrate` even after all remaining deliveries arrive. Check
  the terminal run and read its other members from the table above before
  realigning. The error alone does not distinguish a single slow decision
  from the cumulative leg deadline.

- **G4 starts a new ladder series (reversible, realign after review 3).**
  Keep both L4 screens as their own labeled evidence and bind every G4
  timing to a G4 raw baseline under workers=1 and one native search thread.
  Passed over: reusing the L4 raw screen with G4 candidates (saves one raw
  screen, changes the ruler). Budget priority if USD 20 runs short: 0.50 s
  tree-vs-flat duel and both standard anchors per width, then reprice the
  other rungs from G4.
- **Report drops threshold predictions (realign after review 3).**
  `search_program.md` stated "≥5 pp" and "≥55%" predictions with
  rule-out/unresolved verdicts; the Done-when and wave direction say no
  pre-registered verdicts. Rewrite as question, method, confounds and cap.

- **Sync onto `7ecaa35f17` (reversible).** Keep the MTG-738 plan, notes,
  concept review and tour at the active scratch paths. The incoming MTG-452
  and MTG-711 scratch versions remain in main at `7ecaa35f17`; the FIN
  handoff also remains in `scratch/plan.md`. Keep main's rules, observation
  layout and conformance receipts, including the new FIN receipts. The
  branch added no conformance receipts to supersede. The held L4 series
  still belongs to its original scorer.

- **Timing provenance (reversible).** Set placement to the Etude on-demand
  or pool name, not the individual lease. The worker records its attempt
  beside native threads and inference. The reader joins the attempt to the
  launcher's retained assignment. Restore historical latencies as labeled
  evidence only. The pinned SDK can read the blocks, but the current launcher
  needs the Etude 0.5.3 overlay to verify an allocation. Do not guess a class
  from a CUDA result when that launcher evidence is missing.

- **Reuse the synced engine build (reversible).** The old local extension
  predates `combat_damage_source`. Use the existing CPython 3.13 extension
  from the matching `manabot.fra-and-vow-training` engine source for focused
  tests only. The fresh native rebuild, worker discovery and full diff
  verifier remain with CI.

- **Default both anchor seatings (reversible).** Omitted `opponent` means raw
  and native-v4 in every panel. Explicit opponents are for direct duels or
  a deliberate one-opponent diagnostic. Compare scores on the intersection
  of complete deals and leave unmatched results in individual rows. Read
  historical raw-only runs without a stage file to show only held evidence.

- **Use one shared deal within each G4 probe (reversible).** w64 uses
  position 192 (seed 41092) and flat-32. w384l8 uses position 204
  (seed 41104) for all three comparisons, including the flat-20 retry of
  the L4 failure case on a new placement. Start tree at 128 for both widths.
  These are timing probes, not calibrations. Each width declares one worker,
  one native search thread, and six 0.5 h / USD 0.40 comparison windows
  with both anchors. They sum to 3 h / USD 2.40 per width before the live
  Etude quote.

  For a fresh quote or a new stage, check `etude limits` and
  `etude status --experiment search_ladder` with the 0.5.3 launcher client.
  Set `width` to `w64` or `w384l8` for the existing stage files. The server
  client requires the scoped `--source` argument even for a quote.

  ```sh
  MANABOT_SEARCH_STAGE=".lf/scratch/search-ladder/${width}-g4-probe.json" \
    doppler run -p manabot -c prd -- uv run --no-sync \
      --with 'etude-sdk[eval,s3]==0.5.3' etude launch experiments/search_ladder.py \
      --rent colab-g4-s8 --source r2://manabot/jobs/search_ladder --quote
  ```

  For new work within the cap, use `etude queue` with the same options
  except `--quote`. Use the held scorer for the full screens.

- **Keep controller repair separate from this experiment (reversible).**
  The SSH API recovered, but `studio.loopflow.etude-server` exits because
  `launcher.sqlite` lacks `run_identity` and `experiment_declarations`.
  Do not upgrade the shared database or drive its global queue from the
  experiment step. A fresh launcher heartbeat is the unblock condition.
  `mini-heart` only controls rented CUDA jobs. After recovery, inspect
  the existing run IDs before any retry. The w64 run is `evals-fbb46d19b6af`
  and w384l8 is `evals-a407fb4a0444`. Read each with its matching stage:

  ```sh
  doppler run -p manabot -c prd -- uv run --no-sync \
    --with 'etude-sdk[eval,s3]==0.5.3' python -m experiments.search_ladder summarize \
    --input r2://manabot/jobs/search_ladder --run evals-fbb46d19b6af \
    --stage .lf/scratch/search-ladder/w64-g4-probe.json
  ```

- **Sync onto `cce1034ba4` (reversible).** Keep the active MTG-738 plan,
  questions, concept review, tour and ladder stages in this checkout as
  ignored scratch. Take main's decision to stop tracking scratch, including
  this branch's stage JSON. Keep main's conformance receipts unchanged.

- **First eager L40S screen (reversible).** Start w384l8 at flat-96 and
  tree-256, each vs raw and native-v4 alongside raw itself, on exact deals
  192–207. Use six jobs of two hours and USD 2.50. Etude groups identical
  worker environments into a serial machine job, so declare unique shard
  names as environment variables and read all six launch IDs together.
  G4 is a compiled one-deal probe only. It verified seed 41104 but showed
  raw means dominated by slow outliers, so carry over neither intercept.
  Hold scorer `dc5ef9e74448` across calibration and confirmation.

  A RunPod availability query returned provider-side `RUNPOD_API_KEY is
  not set` despite the documented nested Doppler wrapper supplying it to
  the client. The quote itself refused on the one-machine L40S limit.
  Queue only on the approved target and do not change credentials,
  controller configuration, or someone else's active lease from this task.

## 2026-12-06 L40S six-shard queue failed at source preparation
Launch b210e6d58b6f (six shards, rp-l40s-s6) failed: source preparation did not finish
before the reservation expired (12:34 -> 12:40 UTC), then retries hit "already failed".
No job command started; no spend billed for it. Not retried headlessly: a retry repeats the
multi-minute source publish and needs a fresh quote/commitment refresh. Next operator step:
refresh quote, re-queue with the same stage file, and read back via search_ladder summarize.

## 2026-12-06 realign after concept review 4 (for ship-review)
- Raw intercept from the in-match opponent seat; raw-vs-raw dropped after the first L40S screen validates (reverses review 3). Recommended yes.
- Duels "matched" by in-match time ratio 0.90–1.10, absolute seconds beside. Recommended yes.
- Eager L40S accepted as the first curves' deployment, compiled curve after MTG-759. Recommended yes.
- Scorer revision moves from dc5ef9e74448 to the post-sync commit; nothing was held at dc5ef9e744.

- **Pass 13 redo queued (2026-12-06, commit f9dcf52098).** Targets 1, 2, 4 landed with tests (27 passed, 85 s); the tree was already synced onto origin/main (0 behind), so scoring sources are f9dcf52098. `etude launch --quote` said rp-l40s-s6 was at its machine limit, so `etude queue` ran without `--max-usd` (the flag is not accepted). w384l8 queued all six shards (`evals-11d2dba53b63`, `-f867814ed3f9`, `-926df10b1742`, `-3ff751e84f5f`, `-370b7ab4b139`, `-c31403e3e587`); commitments now ~USD 18.92 of 20. **w64 queued only its raw-vs-raw shard** (`evals-59b5019d2c65`); the other five were refused by the cap. Assumption: leave it (cheap raw timing on L40S); the w64 flat/tree screens wait for settled spend or a decision on the cap, and w384l8 is the priority anyway. Next: read w384l8 shards with `summarize`/`calibrate`, freeze budgets into `FROZEN` (editing experiments/search_ladder.py changes the scoring environment, so do it after reading, in the confirmation commit).

## 2026-12-06 pass 13: summarize rejection root cause
The six w384l8 shards completed and delivered all 16 deals each. `summarize` rejected them because the worker recorded `compiled=True` (load_evaluator ignored MANABOT_TORCH_COMPILE=0) while the stage schedules compiled=False. Producer fixed (placement + load_evaluator now record the effective mode). The delivered shards stay mislabelled, and the fix changes the scoring source, so reading them needs either a re-queue (cap: ~USD 18.92 of 20 committed, not affordable) or a decision to relax the held-environment check for these six runs only. Not done headlessly: relaxing the check weakens the guard.
