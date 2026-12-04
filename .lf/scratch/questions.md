# MTG-683 open questions and assumptions

All three concept-review questions were answered headless with the review's recommendation; each is reversible and marked for `ship-review` in the plan.

- **Q1 → 1a: emit `"finish ability"` plus a `Target::StackAbility` reference from `effect_execution` and Scene.**
  Adds one hashed name (`effect_execution.rs`, `cards/token_renames.rs`). Passed over: no token (1b), where the frame doesn't say which stack row is resolving. If Pass 1 shows the pinned v11 pilot moves, bring the diff to a person (1c) instead of re-recording.

- **Q2 → 2a: keep `MATCH_STATE_HASH_VERSION = 41` and reword its comment.**
  The encoding is byte-identical for every state that never held `resolving_state_trigger`. Passed over: bumping to 42 and re-recording every receipt and fixture.

- **Q3 → 3a: clone the resolving ability first, then measure.**
  Add an abilities-only borrow only if the paired measurement is outside the 10% budget. Removing the spell clone is separate `engine-performance` work. Passed over: borrowing for all three variants.

- **Engine Budget baseline and frozen conformance receipts.** Keep the clone candidate for directed rules coverage. The paired abilities-only borrow ran the same workloads and increased worst-reply time. Bring the worst-reply overage and moved digests to `ship-review`. The pinned v11 pilot passed. See the Pass 1 measurements in the plan.
- **Scene links the choice holder to the ability's stack row.** Read the caller chain for that join so an entry replacement or spell announcement can own the prompt during ability resolution. The stack row retains its separate source link.
- **State-trigger fixtures.** Emperor Crocodile triggers when its controller has no other creatures. The Crocodile and Olivia fixtures substitute scry for the resolving instructions to keep each trigger's identity and condition intact through a choice. The still-true condition should produce a fresh occurrence before priority.
- **Freeze the Academy receipts while realigning spell capture.** The paired run found a later payment-offer change after ward counters Allies at Last. Keep the narrower semantic-kernel receipt and stage the Academy receipts for diagnosis. Pass 3 records the code paths and witnesses.

- **Concept review 2 Q1 → 1a: drop the mana receipt from the retained `SpellLki.copiable` spell.** Reversible; for `ship-review`. Passed over 1b (capture only for copy-capable triggers) and 1c (re-record Academy receipts).
- **Concept review 2 Q2 → 2a: judge the worst-reply overage after the fix from one fresh paired run, with moved games attributed.**
- **Pass 4 receipt comparison.** Review the four suspension checkpoints and the lifetime of the ward copy record. The 174 Academy Commands and their events are identical to the frozen run. The terminal hash still differs because canonical state keeps the ward capture past stack release. Keep the recorded receipts for the review.
- **Pass 4 Engine Budget.** The diagnostic reproduced every reference digest by restoring pre-existing mana retention and removing ward only while it resolved. Decide which departed spell choices future instructions can read before adopting a baseline.

- **Concept review 3 Q1 → 1a: release a departed spell's copy data when the last waiting or stacked trigger naming it leaves, in `remove_stack_ability`/`exile_stack`.** Reversible; for `ship-review`. Passed over 1b (move it onto the trigger now — belongs in MTG-625) and 1c (keep it all game and re-record every receipt).
- **Concept review 3 Q2 → 2a: re-record the frozen Academy authority and parity receipts in this PR once only the four suspended choices and two inventory rows differ, listing them.** Re-recording frozen evidence is for a person at `ship-review`; alternative 2b holds the PR.
- **Concept review 3 Q3 → 3a: adopt a new Engine Budget baseline from one paired run if every moved game is attributed to the base's dead-receipt land splitting.** For `ship-review`; alternative 3b brings the run to a person first.
- **MTG-625 brief addition (outward, not done headless):** move the retained copy data onto the trigger. Recorded in the plan's deferred findings for `ship-review` to add.

## MTG-683 sync

Keep the MTG-683 assumptions first alongside the incoming notes from main.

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
