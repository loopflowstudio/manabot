# MTG-597: Repeatable per-set card coverage and release audit

Brief: "repeatable set audit; report Special Guests and bonus sheets separately
for Limited (FRA SPG and FCA were missed by Standard-only counts)."

## User-visible outcome

Card authors and the coverage operator run one CLI,
`scripts/cards/coverage.py` (`report`, `refresh`), over three versioned records
in `.lf/wave/coverage/`: `targets.tsv`, `targets/<list>.tsv` and `review.jsonl`.
`report` joins released Scryfall printings, Oracle identities, faces, reprints,
Play Booster Special Guests, bonus sheets and adjacent products to eligible
`managym` definition keys, to the card's set test file and to defects linked in
`review.jsonl`. Nobody writes whether a card is built or tested: `report`
derives both. `review.jsonl` holds only judgment about unbuilt cards (cohort,
dependencies, obligation, uncertainty, defects). The November set ledgers and
the December snapshot become frozen history.

Each set report separates **Standard** from **Limited**, and within Limited
shows **main boosters**, **Special Guests (`spg`)** and **bonus sheets**
(`fra-spg`, `fin-fca`, `tla-tle`, `eoe-eos`, `spm-mar`, `msh-mar`, `sos-soa`,
`tmt-pza`, `trk-sds`, …) on separate rows with `new`, `reprinted`,
`admitted`, `indexed`, `verified` and `missing` counts. A problems section
follows: admitted but untested, missing reprint or booster index, open or stale
defect, admitted cards whose review row is still open.

**Done when:**
- `coverage.py report --bulk <default-cards>` against current main prints, per
  set, Standard and Limited tables with Special Guests and bonus sheets on their
  own rows (FRA SPG 10/10 admitted; FIN FCA's 64 identities beside FIN's
  Standard and Limited-main rows), verified beside admitted, adjacent-product
  Standard-legality checks, ordered-target ownership starting with VOW ahead of
  Standard, cubes and paper Arena, per-cube net additions, Arena bucket gaps and
  the problems section.
- The first-owner function, called with December's target order and the frozen
  ledgers' fields, reproduces the frozen December cube metrics in a test;
  `.lf/wave/coverage/research/coverage-2026-12/` is untouched.
- `targets.tsv` (19 hand-written rows: VOW, the 14 Standard sets, the three
  cubes, Arena; sheets follow their host from `SHEETS`), `targets/<list>.tsv`
  (VOW, the 14 Standard sets, every Standard-era SPG and bonus-sheet list,
  Elemental/Crucible/Gaelaria) and
  `review.jsonl` (retained judgment for unbuilt VOW, Standard-set and cube
  identities) are committed and checked offline in CI. Arena has a row in
  `targets.tsv` and no membership file. Review for the 329 VOW and TRK
  identities with no retained judgment is deferred.
- `card-implement.md` and `card-batch.md` read judgment from `report --missing`
  and use the Oracle ID to edit or remove a row in `review.jsonl`. The
  November ledgers are frozen.
- A one-time comparison of `report` against the FDN (closed) and HOB (open)
  November ledgers shows the conversion lost no judgment, and `report --set fdn`
  shows Demonic Pact (`ori.demonic_pact`) and Maze's End (`dgm.mazes_end`)
  admitted and verified. The problems it surfaces are genuine (expected:
  Kaito, Cunning Infiltrator untested in `fdn.rs`; Large Bear untested in
  `hob.rs`).

## Demo and acceptance check

```bash
uv run python scripts/cards/coverage.py report \
  --bulk .cache/scryfall/default-cards.jsonl.gz \
  --set fdn --set fra --set fin --set hob --set vow
uv run python scripts/cards/coverage.py report --set hob --missing   # offline
uv run --no-sync pytest tests/infra/test_card_coverage_audit.py tests/infra/test_ci_selection.py -q
```

Expected: separate rows for `Standard`, `Limited (main)` (or
`booster_flags_unpopulated` for `fra`, `hob`), `Limited (Special Guests)`
(`fdn-spg`, `fra-spg`) and `Limited (bonus sheet)` (`fin-fca`), then adjacent
products, ownership and problems. The offline `--missing` call lists unbuilt HOB
cards with cohort and obligation and needs no download. Pytest passes in < 2 s
with no network and no Rust build.

## Source of truth

1. **Playable catalog and indexes:** live `managym.content_pool("world")`
   (eligible), `managym.set_cards([code])`, `managym/cards/src/boosters.tsv`, or
   a `--catalog-json` snapshot. Never derive support from ledgers or tests.
2. **Scryfall:** `default-cards.jsonl.gz` (as `refresh_printings.py` uses),
   streamed; optional `oracle-cards.jsonl.gz`.
3. **Special Guests and bonus sheets:** new `scripts/cards/limited_sheets.py`,
   read by `refresh_printings.py` and `coverage.py`. Probe facts:
   - No `spg`, `mar`, `fca`, `eos`, `soa`, `pza`, `sds` or `tle` printing has
     `booster: true`.
   - `spg` groups by host `released_at`: `fdn` 2024-11-15 cn 74–83; `dft`
     2025-02-14 cn 84–103; `tdm` 2025-04-11 cn 104–118; `eoe` 2025-08-01 cn
     119–128; `ecl` 2026-01-23 cn 129–148; `sos` 2026-04-24 cn 149–158a; `fra`
     2026-10-02 cn 159–168. Dedupe by `oracle_id`.
   - `mar` groups by `released_at`: `spm` 2025-09-26 cn 1–40 (40), `msh`
     2026-06-26 cn 41–100 (58).
   - Whole-set sheets (`parent_set_code` = host): `fin`→`fca` (64), `eoe`→`eos`
     (45), `tmt`→`pza` (20), `sos`→`soa`, `trk`→`sds` (30); historical
     `bro`→`brr`, `mom`→`mul`, `stx`→`sta`, `woe`→`wot`.
   - Printing-subset sheets pinned by fixture: `tla`→`tle`
     (`managym/cards/tests/fixtures/tle-bonus-sheet.jsonl`, 61) and `fdn`→`spg`
     (`fdn-spg-bonus-sheet.jsonl`, 10).
   - Main-set booster flags populated on `vow`, `fdn`, `tla`, `spm`, `ecl`,
     `eoe`, `dft`, `fin`, `tdm`; unpopulated on `fra`, `hob`, `msh`, `sos`,
     `tmt`, `trk`.
4. **Records under `.lf/wave/coverage/`:**
   - `targets.tsv`: columns `list`, `kind`, `label` in work order, written
     only by people: `vow`; the 14 Standard sets in roadmap order (`fdn`,
     `tla`, `fra`, `hob`, `msh`, `sos`, `spm`, `tmt`, `ecl`, `trk`, `eoe`,
     `dft`, `fin`, `tdm`); `elemental`, `crucible`, `gaelaria`; `arena`. Sheet
     targets are derived from `SHEETS` directly after their host in every mode.
   - `targets/<list>.tsv`: `oracle_id`, `copies`, `name`, sorted by
     `(name.casefold(), oracle_id)`, written only by `refresh`; `report` always
     counts membership from these files (with or without `--bulk`). None for
     `arena`. A `SHEETS` entry without its file fails with "run refresh".
   - `review.jsonl`: one line per `oracle_id`, sorted by it. `oracle_id`,
     `cohort` (unprefixed), `tier`, `dependencies` (primary family first),
     optional `obligation`, `uncertainty`, `defects` (`MTG-<n>`). Rows exist for
     unbuilt cards with judgment; the PR that builds a card and witnesses its
     obligation removes its row. A leftover row for an admitted card is a
     problem line, not a CI failure.
5. **Tests and defects:**
   - "Tested" means the card's name is a string literal in
     `managym/cards/tests/cards/<definition_set>.rs` (comments stripped), where
     `definition_set = key.partition(".")[0]`. This finds helper-built tests
     (Spinner of Souls in `fdn.rs`, Part in Friendship in `hob.rs`) and ignores
     quotes in doc comments (`fdn.rs:261`). A filler mention counts; the column
     help says so. Other-set mentions are a hint, never verified.
   - `verified = admitted and tested and no open defect`.
   - Defects live only in `review.jsonl`. `--tasks-json <path>` flags a linked
     Task that is no longer open as `stale_defect`.

## Choices taken headless (for ship-review)

- **Standard judgment moves into `review.jsonl`; ledgers freeze; no
  `reconcile` verb** (concept review finding 1, question 1a). Widens conversion
  from 875 rows to about 3,700 and edits `card-implement.md` and
  `card-batch.md`. *Alternative:* convert cubes and VOW only and ship
  `reconcile` — passed over because it keeps two records for one idea on the
  stage being worked, plus a verb that audits hand edits the tool makes
  unnecessary. The roadmap sketched `review.jsonl` without saying whether
  Standard joins it; this reads it widely.
- **No `convert-december` verb or `--standard-only-stages` flag.** The
  conversion runs once in this Task (a throwaway script, not committed); the
  parity test calls the owner function directly.
- **One defect home: `review.jsonl`** (question 2a). *Alternative:* also join
  `#[ignore = "MTG-n"]` — passed over: no card test carries one, and it would
  mark every card an ignored test names.
- **Name `scripts/cards/coverage.py` with `report` and `refresh`** (question
  3a), replacing the deleted `managym/cards/tests/cards/coverage.py`.
  *Alternative:* `audit_coverage.py` with `report`/`sync` — `sync` collides
  with `lf sync`, and `refresh` matches `refresh_printings.py`.
- **No committed Arena membership.** `report --bulk` computes Arena total and
  buckets. *Revisit* when Stage 3 is worked and needs offline ownership.
- **`boosters.tsv` unchanged.** `limited_sheets.py` carries
  `indexed_in_boosters` per pairing so `refresh_printings.py` output stays
  byte-identical; the report's `indexed` column shows the gap.
- **`fdn.jsonl` is not edited.** The report row confirms MTG-428's two cards.
- **Committed membership always; sheets derived from `SHEETS`** (concept
  review 2, questions 1a and 2a). `report --bulk` adds only Scryfall-only
  columns; `refresh` is the one way lists change, so a membership change
  arrives as a reviewable diff. `targets.tsv` drops its 15 sheet rows and
  `host` column; `ADJACENT` drops the sheet codes. This revises the earlier
  done-when that put sheet rows in `targets.tsv`; sheet membership files stay.
  *Alternatives:* keep the bulk override (1b) or add a stale-list problem (1c);
  keep 34 rows (2b) — passed over because each leaves one fact with two
  writers. Reversible: no batch has edited the records yet.
- **Older bulk snapshots may lack dates for committed members.** Keep the
  identity counts and show `dates unavailable` in New and Reprinted when
  classification is incomplete. Only `refresh` resolves pinned sheet
  printing IDs.
- **Companion-product Standard cards: table count, problem only for new
  cards** (question 3a). `standard_outside_targets` fires only when the
  identity's `first_paper` is not earlier than the host's release.
  *Alternative:* keep all 84 lines (3c) — passed over: they are pre-rotation
  reprints nobody can act on.
- **Records live in `.lf/wave/coverage/`** beside `GOAL.md`, not in
  `managym/cards/` and not over the December snapshot.

## Affected surfaces

- **New:** `scripts/cards/limited_sheets.py`, `scripts/cards/coverage.py`
  (library + CLI, comment-aware literal scan inside), the three records,
  `tests/infra/test_card_coverage_audit.py` (distinct basename from
  `tests/model/test_record_coverage.py`).
- **Modified:** `scripts/cards/refresh_printings.py` (reads
  `limited_sheets.py`, same output); `.lf/skills/card-implement.md` (line 36:
  stop updating the set ledger; remove the built card's `review.jsonl` row) and
  `.lf/skills/card-batch.md` (step 1: read `report --missing`);
  `.github/ci/select-tests.sh` and
  `tests/infra/test_ci_selection.py` (route `scripts/cards/*` and the records
  to `python_unit`); `managym/cards/tests/cards/README.md` Coverage section
  (lines ~100–101) points at `scripts/cards/coverage.py`; a frozen-history
  note in `.lf/wave/coverage/research/standard-2026-11/`.
- **Deleted:** `managym/cards/tests/cards/coverage.py` (only the README
  references it).
- **Unchanged:** `research/coverage-2026-12/` and its `verify_roadmap.py`;
  `scripts/check_tle_coverage.py` and `tests/infra/test_tle_allocation.py`;
  managym's public API; `managym/cards/tests/cards/scryfall.rs`.

## User docs written before implementation

Edited in place (read before Pass 1 so the CLI and record schema match):
- `managym/cards/tests/cards/README.md` (`## Coverage`)
- `.lf/wave/coverage/research/standard-2026-11/README.md` (frozen-history note)

Design questions surfaced while writing the docs:
1. **Defect-only rows for admitted cards in `review.jsonl`.** Since `review.jsonl`
   is the sole home for `defects` and `verified = admitted and tested and no
   open defect`, an admitted card with an open bug Task must remain in
   `review.jsonl` with `oracle_id` and `defects` (omitting `cohort`, `tier`,
   `dependencies`). Only an admitted card whose row still carries planning
   judgment (`cohort`/`obligation`) or has no `defects` should emit the
   leftover-review problem line. Should record validation allow defect-only rows
   (`oracle_id` + `defects`)?
2. **`refresh` CLI for cubes and future releases.** The docs specify
   `coverage.py refresh --bulk <path>` (preserving existing cube TSVs and
   `targets.tsv` ordering while syncing sheet rows from `limited_sheets.py`
   under their host sets) with optional repeatable `--cube <list>=<path>` for
   plain-text cube exports. Confirm that `targets.tsv` owns the work order (so
   future releases need only a `targets.tsv` row + `refresh`) and that `--cube`
   uses `<list>=<path>`.
3. **`report --set` on sets outside `targets.tsv` (for example `lea`).**
   Deleting `managym/cards/tests/cards/coverage.py` removes `--set lea
   --untested`. Should `report --set <code>` reject non-target sets, or fall
   back to reporting authored-set admission and `admitted_untested` problems
   from `managym.content_pool("world")`?

## Absent and error states

- Unpopulated booster flags: `Limited (main)` shows `booster_flags_unpopulated`
  and the paper nonbasic count, never `0/0`; SPG and bonus rows still report.
- No `--bulk`: membership, ownership, cube additions, admission, tested,
  defects and `--missing` work from committed records; Scryfall-only fields
  print `requires --bulk`.
- `import managym` fails without `--catalog-json`: fail fast naming
  `managym/AGENTS.md#rust-commands-and-bindings`.
- An eligible card with no Oracle join (by `scryfall_id`, then exact name or
  unambiguous face) or a duplicate Oracle ID is a hard error naming the key.
- Duplicate `oracle_id`, unknown list, orphan `targets/*.tsv` or bad UUID fails
  record validation.

## Operational boundary

Offline test < 2 s, no network, no Rust build. Full `report --bulk` streams
~110k printings: < 15 s, < 512 MiB RSS. Standard library only; 3.12-compatible.
Scryfall downloads are explicit `curl` into gitignored `.cache/scryfall/`.

## Security

Reads public Scryfall bulk data, repository files and an optional local Task
JSON. No credentials or uploads; no security review needed.

## Exclusions

MTG-49 kernel gate; MTG-230 drafting; new card definitions or rules; managym
API changes; adding unflagged sets or missing SPG pairings to `boosters.tsv`;
editing frozen snapshots.

## Passes

- Pass 1 delivered the CLI, generated records, shared sheet selectors and frozen ownership parity in `5039459c4`.

### Evidence from Pass 1

- Starting commit `236963afe35174aa4ed2f04b7e12dde1da61954d`. The pass-scoped
  verifier passed 233 tests in 11.647 s including the dev extension and
  `test_card_coverage_audit.py`. The audit tests alone passed in 0.06 s.
  Ruff and the staged diff check passed.
- Scryfall Default Cards snapshot from 2026-12-04 10:06:28 UTC is cached at
  `.cache/scryfall/default-cards.jsonl.gz`. The full report took 3.30 s
  and 113.3 MiB peak RSS with the checkout's dev extension. The old and new
  printing refreshers produced byte-identical `reprints.tsv` and `boosters.tsv`
  against that same bulk snapshot and catalog.
- FRA has 280/280 admitted Standard identities and 10/10 admitted and
  verified Special Guests, with zero indexed in FRA boosters. Its main row
  reports `booster_flags_unpopulated`. FIN has 305 Standard identities,
  294 Limited main identities and 64 FCA identities, with seven admitted
  and six verified on the FCA row.
- FDN reported 512/512 admitted Standard identities and 484 verified.
  `report --set fdn --members` shows `ori.demonic_pact` and `dgm.mazes_end`
  admitted and verified. FDN Kaito and HOB Large Bear have no witness in
  their definition-set test file. Compared the CLI output to all 121
  unbuilt HOB obligations and confirmed each original obligation appears.
- Converted 4,827 source rows into 3,007 distinct unbuilt reviews. For 128
  overlapping reviews, the earliest target supplies the cohort and all
  distinct obligations are retained. No pending implementation metadata
  named a Task for these rows.
- The plan assumed fourteen November Standard ledgers and a VOW ledger
  covering unbuilt cards. The November records predate TRK, and the
  December VOW record only covers a now-admitted 41-card batch. Of 3,336
  unbuilt VOW, Standard and cube identities, 329 lack judgment in the
  retained input after cross-list reuse (35 VOW and 294 TRK). The report
  lists each with its Oracle ID and blank judgment. Filling those gaps
  requires card review beyond the conversion.

- Pass 2 moved both authoring skills and CI to the audit, updated the guide,
  and deleted the old scanner in `9ae9adbce`.

### Evidence from Pass 2

- The verifier scoped to `ffdda90df86757e63423c0b022f01f42e03c477c` passed
  22 Rust catalog tests and 102 Python tests in 50.276 s including the dev
  extension build. Python took 0.68 s. Workflow validation, Ruff and the
  staged diff check passed.
- The documented five-set bulk audit and offline Hobbit report matched the
  command output. Rechecked all 121 unbuilt Hobbit obligations against the
  November ledger. All 512 FDN target identities appear in its frozen ledger
  and are admitted, with 484 verified including Demonic Pact and Maze's End.
  The November ledger data and December snapshot match main byte for byte.

- Pass 3 made the committed lists authoritative, derived sheet order, narrowed
  adjacent-product problems and updated the authoring docs in `551ca358b`.

### Evidence from Pass 3

- The verifier scoped to `61601b381cca68f386d02d29c69727a15aafd2fb` passed
  22 Rust catalog tests and 241 Python tests in 21.032 s including the dev
  extension build. Python took 9.62 s, and the 10 audit tests alone took
  0.06 s. Workflow validation, Ruff and the staged diff check passed.
- All 30 set and sheet rows agreed offline and with bulk for identities and
  all coverage status counts. The full audit took 3.05 s and 111.0 MiB peak
  RSS. The Adjacent products table matched the prior full audit, and its 84
  prior `standard_outside_targets` problem lines dropped to zero. The fixture
  still flags a newly printed companion card and covers an older bulk
  snapshot missing a committed sheet member.
- Running `refresh` with the cached snapshot reproduced every membership
  file byte for byte. The fixture verifies that `targets.tsv` stays
  byte-identical during refresh and a missing sheet list names the command.
  The frozen December parity test passed, and both frozen ledger datasets
  match main. The offline Hobbit output retains 121 owned missing cards and
  the Foundations report verifies Demonic Pact and Maze's End.

## Review targets

Pass 1–2 targets (sheet rows, no hand status, offline `--missing`, parity
test, two verbs) were all met in concept review 2 (`f2be50150`). Pass 3 must
make these true:

1. `report --set fra` and `report --bulk --set fra` print the same identity
   counts for each committed list, read from `targets/*.tsv`. Changing a list
   changes both, and only `refresh` generates those files (test).
2. `targets.tsv` has 19 rows and no `host` column; `fra-spg`, `fin-fca` etc.
   still print on their own Limited rows right after their host and own cards
   in that order (parity test still passes). `refresh` does not write
   `targets.tsv`; `ADJACENT` holds no code that `SHEETS` already carries. A
   `SHEETS` entry with no committed list fails naming `refresh`.
3. A full `report --bulk` has zero or near-zero `standard_outside_targets`
   lines, each a card whose first paper printing is not before its host's
   release; the Adjacent products table still counts all of them (test with
   one old reprint and one new card).
4. Offline Ownership `Admitted` cells print `requires --bulk` rather than a
   smaller number under the same label.
5. `card-batch.md` and `card-implement.md` say `--missing` prints the full
   judgment and the Oracle ID is for editing or removing the row; no second
   lookup step.
6. `coverage.py` has one `ROOT` and one records-directory name, and no
   unused constants. The guide's new-release steps are two hand edits
   (`targets.tsv` row, `SHEETS`/`ADJACENT` as needed) plus `refresh`.

## Deferred findings

- **File Task — booster pairings for flagged hosts.** `refresh_printings.py`
  pairs FCA, TLE and FDN SPG with hosts but not DFT/TDM/EOE/ECL SPG or EOS,
  whose hosts have populated flags. Closing it changes
  `Limited.of_boosters`; add the pairings and delete `indexed_in_boosters`.
  Excluded here because it changes engine pools.
- **Drop — fold `check_tle_coverage.py --bonus-sheet`** into the `tla-tle`
  row: `test_tle_allocation.py` still imports it; revisit when TLE allocation
  fixtures retire.
- **Drop — ignored tests still count as mentions.** None exist in card tests.
- **Drop — `off-standard` stage labels itself "VOW".** Only matters when a
  second off-Standard list is requested; fix then by using the list's code.
- **Drop — defect fields have no data yet** (review note 1). The roadmap's
  verified definition needs the field; reshape on the first real defect.
- **File Task (TRK/VOW card review) — 329 identities without judgment**
  (294 TRK, 35 VOW). `--missing` shows blank cohorts and `card-batch.md`
  tells authors to review first; the TRK batch plans absorb it.
