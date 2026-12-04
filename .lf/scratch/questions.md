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

## MTG-706 assumptions (reversible)

- The sync at `76532034d` keeps the HOB 2 plan in the shared scratch path. The MTG-725 plan is recorded in that main commit.
- **Recruit composed as a catalog helper (no dedicated `Effect::Recruit`).** Zero HOB cards trigger on or replace "recruit" as a keyword action, and `Decision::Discard` already populates `frame.this_way` through `discard_batch(EventBinding::ThisWay, ...)`. Taken: compose `recruit()` in `managym/cards/src/hob.rs`; promote to an engine variant only if a future card references recruit events.
- **Unifying `Effect::AttachSourceTo` -> `Effect::Attach` (M5).** Taken: unify into `Effect::Attach { attachment, what }` (defaulting `attachment` to `ObjectSelector::This` with `skip_serializing_if`) and map `Effect::AttachSourceTo` -> `Effect::Attach` in `managym/src/cards/token_renames.rs`. Reversible fallback: keep the variant name `AttachSourceTo` and add optional `attachment` if any frozen pilot asserts the literal name without `token_renames.rs` resolution.
- **`Dwarven Shortsword` + token doubling.** Taken: follow `CreateTokens("token.dwarf_2_2_r", 1)` with `SelectCards` from `CreatedThisWay` (`min: 1, max: 1`) -> `Attach(This, Selected)`, which skips trivially for 1 Dwarf under `skip_trivial` and offers a complete choice when Bard creates 2 Dwarves.
- **`token.bird_soldier_4_4_w_flying` color.** Scryfall's THOB token JSON (`9ed2d2f3-e1b0-41e0-a29d-31624e5e9004`) currently has `colors: []`, while `The Eagles Are Coming!` Oracle text explicitly specifies "4/4 white Bird Soldier creature token with flying". Taken: set `Colors::from_iter([Color::White])` per Oracle text.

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

## MTG-706 sync with VOW

The combined effect catalog has 104 variants. Bramble Armor uses the
shared attachment effect, and zone movement keeps both resumable draws
and library placement. The VOW receipts carry forward. The HOB 2 plan
refreshes combined-catalog evidence in Slice 6.

Tarmogoyf landed on main in `4433cd324`. MTG-706 covers the 41 HOB cards.

## MTG-706 slice 6 (reversible)

- Receipt suffix `hob-2-scoped-results` names the active combined catalog.
  The earlier suffixes kept growing (`fra-special-guests-hob-batch-1-vow-commons`).
- The local venv got the locked `dev` extra through
  `uv sync --extra dev --inexact --no-install-workspace`, so the editable
  engine and its installed release extension stayed in place.

## MTG-706 concept review (pass 7, reversible)

- **`equipped` representations.** Taken: cut the departed field, and the in-layer path too if the MTG-671 catalog guard would refuse an under-read static. Alternative: keep the in-layer path as an untested guard. For `ship-review`.
- **Spell division unification.** Taken: deferred as a Task to file. Alternative: wait for a second card that needs the spell-only shape.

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

## MTG-706 sync with the coverage audit

The shared plan, concept review and tour describe HOB 2. The coverage audit's
versions are in main commit `8936514ea`. The November HOB ledger stays frozen at
that revision. The live audit removes the 36 HOB 2 judgments backed by directed
tests and keeps the five that still need them. The old ledger cites a
Goblin-town Flunkies test for Down, Down to Goblin-town, so that Saga's
obligation remains open.

## MTG-706 performance comparison

Use the Task's synchronized merge base `8936514ea0` for the budget comparison.
The earlier revision at the top of the plan dates the card audit. For the two
trigger-order searches, include size 12 because their size-4 rollouts can
finish choosing the trigger order within the four-step horizon.

For HOB CPU sampling, use the size-16 boards, three replies and a
16-world, four-rollout search so the short checkpoints yield samples.
Keep the four-step horizon. The four-world stock replies remain the
instruction and digest comparison.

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

For the HOB draw queue, keep each owed draw in player order. A FIFO queue
preserves the existing serialized sequence and lets each completed batch
hand the remaining draws directly to its successor.

## MTG-706 draft publication

Use `gh pr create --draft` after `lf sync`. The installed Loopflow publisher
creates ready PRs and the older `lf pr publish` promotes drafts.

## MTG-706 ship-review (headless)

- Advanced to delivery as built (PR #757). Filed follow-up Task `733c11`
  (`task_733c11bb70094bb0a28e1c5104824783`, `engine` wave, pending Linear sync
  via `lf task sync 733c11`) to retire `PrintedCharacteristics.division` and
  `target_shares`.
- Open questions Q1–Q3 remain on `.lf/scratch/ship-review.page.html`:
  (1) keeping the in-layer `CardPredicate.equipped` guard,
  (2) Dáin Ironfoot + Bard using one reflexive trigger per CR 603.12, and
  (3) leaving the five untested composing HOB 2 cards tracked in `review.jsonl`
  for `MTG-727`.

## MTG-677 sync

CUDA v11 compilation stays scoped to registered checkpoint evaluation. Academy
and sweep forwards keep the eager execution measured in the search report.
Main's QA page keeps its path. The search QA source moves to
`scratch/search-sweep-qa.page.html` beside its screenshots.

Keep both vector readers during the credit-assignment sync. Search reads
terminal winners through `winner_indices`, and credit assignment reads live
decision counters through `_acting_player_clocks`.

## MTG-706 integration repair

Use six fixed card programs ending around the GRU's 64-step boundaries for
gradient parity. The live catalog binding has its own test. The former
full-catalog width-64 case took 54.98 seconds locally and hit CI's five-minute
limit in backward on `e294a60cff`.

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
  to delivery; Questions 1–2 remain open in the review page at `cb74d9db58`.

## MTG-706 sync with FRA boosters

The shared plan, concept review, ship review and tour stay with HOB 2. The
FRA versions remain in main commit `cb74d9db58`. FRA booster membership
lives outside card definition digests, so the existing HOB 2 receipts apply.
