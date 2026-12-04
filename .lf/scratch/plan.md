# MTG-597: Repeatable per-set card coverage and release audit

Brief: "repeatable set audit; report Special Guests and bonus sheets separately
for Limited (FRA SPG and FCA were missed by Standard-only counts)."

## User-visible outcome

Card authors and the coverage operator run one CLI,
`scripts/cards/coverage.py` (`report`, `refresh`), over three versioned records
in `.lf/wave/coverage/`: `targets.tsv`, `targets/<list>.tsv` and `review.jsonl`.
`report` joins released Scryfall printings, Oracle identities, faces, reprints,
Play Booster Special Guests and bonus sheets to eligible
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
  Standard and Limited-main rows), verified beside admitted, a Standard
  outside-targets check (Standard-legal identities first printed on or after
  the earliest Standard target and in no Standard list; revised from the
  per-product "adjacent-product" table by concept review 3), ordered-target ownership starting with VOW ahead of
  Standard, cubes and paper Arena, per-cube net additions, Arena bucket gaps and
  the problems section.
- The first-owner function, called with December's target order and the frozen
  ledgers' fields, reproduces the frozen December cube metrics in a test;
  `.lf/wave/coverage/research/coverage-2026-12/` is untouched.
- `targets.tsv` (19 hand-written rows: VOW, the 14 Standard sets, the three
  cubes, Arena; sheets follow their host from `SHEETS`), `targets/<list>.tsv`
  (VOW, the 14 Standard sets, the main-booster list of each flagged set,
  every Standard-era SPG and bonus-sheet list, Elemental/Crucible/Gaelaria) and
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
(`fdn-spg`, `fra-spg`) and `Limited (bonus sheet)` (`fin-fca`), then
ownership and problems (no Adjacent products table). The offline `--missing` call lists unbuilt HOB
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
     `dft`, `fin`, `tdm`); `elemental`, `crucible`, `gaelaria`; `arena`.
     Each host's main-booster file supplies its first Limited target. Its
     sheets follow in `SHEETS` order in every mode.
   - `targets/<list>.tsv`: `oracle_id`, `copies`, `name`, sorted by
     `(name.casefold(), oracle_id)`, written only by `refresh`; `report` always
     counts membership from these files (with or without `--bulk`). None for
     `arena`. A `SHEETS` entry without its file fails with "run refresh".
     `<set>-boosters.tsv` exists only for hosts with populated booster flags;
     its absence means `booster_flags_unpopulated`.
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
- **Standard coverage asked of cards, not products** (concept review 3,
  question 1a). Delete `ADJACENT` and the Adjacent products table; one bulk
  check flags Standard-legal identities first printed in paper on or after the
  earliest Standard target's release that no Standard list holds, grouped by
  set code. Revises the done-when's "adjacent-product Standard-legality
  checks": the check widens (catches unlisted products and a new set with no
  `targets.tsv` row), the table goes. *Alternatives:* add the direct check and
  keep the table (1b), or as built (1c) — passed over: a hand edit per release
  and 36 rows per run with no action. Reversible.
- **A set closes for Limited as well as Standard; main-booster lists are
  committed** (concept review 4, questions 1a and 2a). Banned cards still in
  a set's boosters (today Vivi Ornitier `fin`, Cori-Steel Cutter `tdm`, both
  unbuilt; Gran-Gran and Badgermole Cub `tla`, built) move from Stage 2
  (Gaelaria) to their set's Stage 1 work. The Standard list keeps its
  legal-today meaning. *Alternatives:* drop `& self.legal` so the set list is
  the whole paper set (contradicts the roadmap's legal-list Standard); name
  extras only under `--bulk` (offline card Tasks still miss them); as built
  (1c/2b, closure reports quote the bulk row). The roadmap does not say
  whether banned booster cards are Stage 1 work — for ship-review. Reversible.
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
  alongside the committed host list's count. SPG and bonus rows still report.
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

- Pass 1 — CLI, generated records, shared sheet selectors, frozen ownership
  parity (`5039459c4`).
- Pass 2 — both card skills and CI moved to the audit, guide updated, old
  scanner deleted (`9ae9adbce`).
- Pass 3 — committed lists authoritative in both modes, sheet order derived
  from `SHEETS`, adjacent problems narrowed, authoring docs (`551ca358b`).
  Concept review 3 (`86ef2d647`) found all six Pass 3 targets met.
- Pass 4 — bulk Standard gap check grouped by first paper set (`dd43bd84d`).
  Concept review 4 (`8bd8fd837`) found all five Pass 4 targets met; zero
  Standard gaps on the 2026-12-04 snapshot, 3.27 s / 116 MiB full run.
- Pass 5 — nine committed main-booster lists drive offline and bulk Limited
  coverage, missing cards and first ownership (`2783012b3`).

### Evidence (Pass 5)

- The December 4 snapshot reproduced all 42 membership lists byte for byte
  in a temporary directory (3.32 s, 75 MiB peak RSS). The full bulk report
  took 3.46 s and 116 MiB peak RSS and found zero Standard gaps. All 45 set
  and Limited rows agreed with the offline counts.
- Offline TDM shows 271 main-booster identities and 245 missing. Cori-Steel
  Cutter and Vivi Ornitier appear in offline `--missing` with Stage 1 owners
  `tdm-boosters` and `fin-boosters`. TLA's Gran-Gran and Badgermole Cub are
  admitted and verified. FDN's Demonic Pact and Maze's End are verified,
  FRA SPG is 10/10 verified, and FIN FCA has 64 identities.
- Pass verifier from `0c0a150a5` passed 22 Rust catalog tests and 241 Python
  tests in 139.799 s including the dev build. Frozen December parity,
  workflow validation, Ruff and Git diff checks passed.
- If concept review 5 raises another Fix-here membership finding, stop for
  review. Reviews 2–4 each met their targets and found another ownership gap.

### Evidence (Passes 1–3, reuse; do not rerun)

- Scryfall Default Cards snapshot 2026-12-04 10:06:28 UTC cached at
  `.cache/scryfall/default-cards.jsonl.gz`. Full report 3.05–3.30 s, ~111 MiB
  peak RSS. Old and new printing refreshers produce byte-identical
  `reprints.tsv`/`boosters.tsv`; `refresh` reproduces every membership file
  byte for byte and leaves `targets.tsv` unchanged.
- FRA 280/280 Standard admitted, SPG 10/10 admitted and verified, 0 indexed
  in boosters, main row `booster_flags_unpopulated`. FIN 305 Standard, 294
  Limited main, FCA 64 (7 admitted, 6 verified). Offline and bulk agree on all
  30 set and sheet rows.
- FDN 512/512 admitted, 484 verified; Demonic Pact and Maze's End admitted and
  verified. Of FDN's 28 untested lines, 27 are tested in another set's file;
  only Kaito, Cunning Infiltrator has no mention anywhere. Across all 1,680
  admitted: 85 `admitted_untested`, 59 of them named in another card test
  file (corrects review 2's "no test mention"). Closure reports quote the
  count with the "also named in" hint.
- Full run problems: 119 lines (85 `admitted_untested`, 32
  `missing_booster_index`, 2 `missing_set_index`), zero
  `standard_outside_targets`.
- Conversion: 4,827 source rows → 3,007 unbuilt reviews; 128 overlaps take the
  earliest target's cohort and keep all obligations. All 121 unbuilt HOB
  obligations survive. 329 unbuilt identities lack judgment (294 TRK, 35 VOW).
- Pass 3 verifier (`61601b381`): 22 Rust catalog tests + 241 Python
  tests in 21.0 s; the 10 audit tests 0.06 s. Workflow validation, Ruff and
  diff check passed. Frozen December parity test passes; November ledgers and
  December snapshot match main byte for byte.

## Review targets

Pass 5 must make these true (checked first by concept review 5):

1. `refresh` writes `targets/<set>-boosters.tsv` for each set target whose
   main-set booster flags are populated (vow, fdn, tla, spm, ecl, eoe, dft,
   fin, tdm) and none for unflagged hosts (fra, hob, msh, sos, tmt, trk);
   `refresh` in a temporary directory reproduces every committed file byte
   for byte.
2. `report` reads the `Limited (main)` row from that file in both modes: the
   offline `report --set tdm` row has numbers (271 total, not
   `requires --bulk`), unflagged hosts still print `booster_flags_unpopulated`,
   and offline and bulk agree on every row. The bulk-only main-booster branch
   (`coverage.py` ~868–889, `selected_ids.update(inventory.booster…)`) is gone.
3. `report --set tdm --missing` and `report --set fin --missing` list
   Cori-Steel Cutter and Vivi Ornitier offline; Ownership gives them to
   `tdm-boosters` / `fin-boosters` (Stage 1), not Gaelaria. Gran-Gran and
   Badgermole Cub read admitted on `tla-boosters`.
4. A fixture test covers a banned booster card: on the `-boosters` list,
   absent from the Standard list, present in offline `--missing`. The
   committed-records test pins the boosters file set, so a deleted file fails CI.
5. The guide (`managym/cards/tests/cards/README.md` Coverage) describes the
   boosters list beside sheets; earlier behavior holds (frozen December parity,
   FDN Demonic Pact/Maze's End verified, FRA SPG 10/10, FIN FCA 64).

## Deferred findings

- **Notes from concept review 4, no fix asked:** Arena buckets prints ~200
  rows per full run (revisit when Stage 3 starts); a set with no
  `targets.tsv` row prints all ~280 names on one gap line (count would do;
  speculative); rotation empties a Standard list and `refresh` then fails
  "No released members" (fair prompt; first exercised at next rotation).

- **File Task — tests filed under the batch's set, not the card's** (review 3
  finding 2). 59 admitted cards' only test mentions live in another set's
  file (e.g. Chandra, Torch of Defiance in `fra.rs`; Jazal Goldmane, Prayer of
  Binding in `fdn.rs`). Move each directed test to its definition set's file
  and write a test where the mention was only a prop. The audit keeps the
  filing rule (README:70-71); edits Rust tests across 42 set files.
- **File Task — booster pairings for flagged hosts** (review 3 finding 3).
  32 `missing_booster_index` lines: all 10 `fra-spg`, plus admitted cards on
  `msh-mar`, `sos-soa`, `spm-mar`, `trk-sds`, `tmt-pza`; also DFT/TDM/EOE/ECL
  SPG and EOS unpaired in `refresh_printings.py`. Closing it changes
  `Limited.of_boosters`; add the pairings and delete `indexed_in_boosters`.
  Engine pool change, outside this Task.
- **File Task (TRK/VOW card review) — 329 identities without judgment**
  (294 TRK, 35 VOW). `--missing` shows blank cohorts and `card-batch.md`
  tells authors to review first; the TRK batch plans absorb it.
- **Drop — fold `check_tle_coverage.py --bonus-sheet`** into the `tla-tle`
  row: `test_tle_allocation.py` still imports it; revisit when TLE allocation
  fixtures retire.
- **Drop — ignored tests still count as mentions.** None exist in card tests.
- **Drop — `off-standard` stage labels itself "VOW".** Fix with the list's
  code when a second off-Standard list is requested.
- **Drop — defect fields have no data yet.** The roadmap's verified definition
  needs the field; reshape on the first real defect.
- **Drop — `copies` stored, never reported.** Keeps what the cube export said;
  ownership counts identities.
