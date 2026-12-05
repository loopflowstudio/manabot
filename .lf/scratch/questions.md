# MTG-736 open questions

- **Runtime vocabulary derived from witnesses (concept review 1a, reversible, for ship-review).** Taken: `register_runtime_tokens` serializes per-type `Pattern => value` witnesses; typed lists stay only for names with no live type. Alternative 1b: typed lists plus macro test witnesses.
- **Clear payment object ids at the write (2a).** Taken. Alternative: witness with empty fields and a comment.
- **Unknown tokens stay fatal in release (3a).** Taken; no Task filed.
- **Concept review 2 (reversible, for ship-review).** Taken: deny unused
  bindings/unreachable arms in `witnesses!` (alt: type-qualified patterns);
  `GameEvent` as four plain values (alt: keep one omit shape for all subset
  types); live `Effect` names split out of `register_retained_tokens` (alt:
  leave as built). The split includes the `index` field that
  `Effect::SelectTargetRequirement` still serializes.

- **Register all 7 missing resolving `CostComponent` variants + `Field("exiled")` now (reversible, for review).** Taken: register `Forage`, `ExileFromGraveyard`, `Reveal`, `Tap`, `TapPower`, `AddCounters`, `Source` and `Field("exiled")` alongside `EntryChoice::Number` and `EXECUTION_TEXT` `"cycling"`, so every variant emitted by `CostComponent::resolving` is admitted. Alternative: register only variants currently used on printed `MayPay`/`Ward`/`EntryUnless::Pay` cards.
- **Expose `ManaSpent` and `PlayGrantExtension` as `pub(crate)` for struct-literal exhaustiveness (reversible, for review).** Taken: `pub(crate)` struct + fields so `record_vocabulary::tests` constructs complete literals without `..Default::default()`. Alternative: `#[cfg(test)]` constructor helpers in their defining modules.
- **Keep historical unused `runtime_tokens()` and `EXECUTION_TEXT` entries intact (reversible).** Removing them would require classifying retirements in `token_renames.rs` and checking checkpoint compatibility, which is out of scope for MTG-736.

- `Game::draw_replacement` uses the first eligible replacement. The Necrodominance fixture changes Eruth's replacement instructions to scry so it can observe the retained number during a real draw-replacement suspension.
- Resolution payment advances its first component. The projection copies that payment only when it needs to move selected objects into viewer joins.
- The Python workflow needs the locked dev environment and a dev extension. Debug assertions are useful for the policy admission regression, so use the dev build described by the verifier.
- The Python incident fixture uses automatic mana payment and three distinct
  creatures to reach sacrifice through ordinary offers with native
  forced-decision skipping enabled.

- Compression uses the same variant identifier for the exhaustive match and the
  serialized constructor. The earlier pattern/value spelling and runtime
  assertion can go because mismatched variants cannot be expressed.

## MTG-736 sync

Keep the MTG-736 plan, concept review and tour in the shared scratch paths
for the active Graph. The MTG-741 versions remain in main at `cb74d9db5801`.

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

## MTG-677 sync

CUDA v11 compilation stays scoped to registered checkpoint evaluation. Academy
and sweep forwards keep the eager execution measured in the search report.
Main's QA page keeps its path. The search QA source moves to
`scratch/search-sweep-qa.page.html` beside its screenshots.

Keep both vector readers during the credit-assignment sync. Search reads
terminal winners through `winner_indices`, and credit assignment reads live
decision counters through `_acting_player_clocks`.

## MTG-741 assumptions and choices

- **`WHOLE_SET_BOOSTERS = {"fra"}` in `scripts/cards/limited_sheets.py::main_booster`, no promo clause (concept review 1a, taken headless; for ship-review).** Passed over: the planned `UNFLAGGED_BOOSTER_SETS` with a `not promo` clause, whose name collides with "unflagged means no index" and whose clause selects nothing.
- **Per-sheet `indexed_in_boosters` switch (concept review 2a, taken headless).** File a separate Task to delete it; folding it in (2b) would change `dft`/`tdm`/`eoe`/`ecl`/`spm` pools, outside this Task.
- **Select `fra-spg` by `released_at="2026-10-02"` with no new JSONL fixture (reversible, for ship-review).** `set:spg` + `released_at == "2026-10-02"` uniquely matches all 10 FRA Play Booster Special Guests (CN 159–168) on Scryfall and already backs `.lf/wave/coverage/targets/fra-spg.tsv`. Passed over: adding a duplicate `managym/cards/tests/fixtures/fra-spg-bonus-sheet.jsonl`.
- Scope the printing refresh to the FRA memberships. The December 4 snapshot
  adds 28 unrelated memberships and changes reprint metadata under both
  generator versions. Keep those changes for a separate catalog refresh.
- The Rust catalog test checks exact FRA membership. The Python test uses
  the public format to count 295 cards, admit a pool-backed deck containing
  Ajani Resolute and Necrodominance, and reject Force of Negation.
- Headless ship-review kept `WHOLE_SET_BOOSTERS = {"fra"}`, the `2026-10-02`
  release-date selector for `fra-spg`, and the FRA-scoped `boosters.tsv` diff
  unchanged, left `LimitedSheet.indexed_in_boosters` removal and the 28-row
  Scryfall snapshot drift with MTG-729 (no duplicate Task filed), and advanced
  to delivery; Questions 1–2 remain open on `ship-review.page.html`.
