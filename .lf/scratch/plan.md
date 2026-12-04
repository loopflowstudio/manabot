# MTG-597: Repeatable per-set card coverage and release audit

## User-visible outcome

Card authors and coverage operators get one repeatable CLI (`scripts/cards/audit_coverage.py`) backed by three versioned records under `.lf/wave/coverage/` (`targets.tsv`, `targets/<list>.tsv`, `review.jsonl`). At any commit, running it joins released Scryfall printings, Oracle identities, faces, reprints, Play Booster Special Guests, bonus sheets and adjacent products to eligible `managym` definition keys, directed Rust tests in `managym/cards/tests/cards/<set>.rs`, and open linked defects.

Every set report separates **Standard** from **Limited**, and within Limited reports **main boosters**, **Special Guests (`spg`)**, and **bonus sheets** (such as `fra-spg`, `fin-fca`, `tla-tle`, `eoe-eos`, `spm-mar`, `msh-mar`, `sos-soa`, `tmt-pza`, `trk-sds`) on distinct rows with `new`, `reprinted`, `admitted`, `indexed`, `verified`, and `missing` counts—closing the blind spot where Standard-only counts missed FRA SPG and FCA. First delivery owners, stage columns, per-cube additions, Arena buckets, and reconciliation mismatches against retained ledgers are computed directly from the ordered target lists rather than hand-edited in dated snapshots.

**Done when:**
- Running `audit_coverage.py report` against current main and a Scryfall Default Cards bulk export outputs per-set Standard and Limited tables with Special Guests and bonus sheets broken out separately (showing FRA SPG 10/10 admitted and FIN FCA's 64 identities alongside FIN's Standard and Limited-main rows), verified counts beside admitted counts, adjacent-product Standard-legality checks, ordered-target ownership starting with VOW ahead of Standard/cubes/paper Arena, per-cube net additions, and Arena bucket gaps.
- Running `audit_coverage.py convert-december` and evaluating in December target order reproduces the frozen December cube metrics while leaving `.lf/wave/coverage/research/coverage-2026-12/` untouched.
- `.lf/wave/coverage/targets.tsv`, per-identity `.lf/wave/coverage/targets/<list>.tsv` (VOW, all 14 Standard sets, all Standard-era SPG and bonus-sheet lists, Elemental/Crucible/Gaelaria cubes, and paper Arena), and `.lf/wave/coverage/review.jsonl` are committed and guarded offline in CI.
- Reconciling one closed set (`fdn`, explicitly confirming `Demonic Pact` / `ori.demonic_pact` and `Maze's End` / `dgm.mazes_end` from MTG-428) and one open set (`hob`) against their retained ledgers reports only genuine, actionable mismatches (such as admitted cards missing an own-set test, stale ledger statuses, reprint index gaps, and Limited sheets absent from Standard-only ledgers).

## Demo and acceptance check

**Demo (operator release audit against live catalog):**

```bash
uv run python scripts/cards/audit_coverage.py report \
  --bulk .cache/scryfall/default-cards.jsonl.gz \
  --set fdn --set fra --set fin --set hob --set vow
```

Shows separate rows per set for `Standard`, `Limited (main)` (or explicit `booster_flags=unpopulated` for `fra` and `hob`), `Limited (Special Guests)` (`fdn-spg`, `fra-spg`), and `Limited (bonus sheet)` (`fin-fca`), with `new`, `reprinted`, `admitted`, `indexed`, `verified`, `missing`, and `unverified` columns, followed by adjacent-product checks and ordered-target ownership summaries.

**Headless acceptance check (CI-safe offline + live catalog):**

```bash
# 1. Offline contract, December-snapshot parity, Limited sheet separation, test/defect join, and committed record schema
uv run --no-sync pytest tests/infra/test_coverage_audit.py tests/infra/test_ci_selection.py -q

# 2. Live reconciliation of one closed set (FDN, incl. Demonic Pact & Maze's End) and one open set (HOB)
uv run python scripts/cards/audit_coverage.py reconcile \
  --bulk .cache/scryfall/default-cards.jsonl.gz --set fdn --format json
uv run python scripts/cards/audit_coverage.py reconcile \
  --bulk .cache/scryfall/default-cards.jsonl.gz --set hob --format json
```

Expected:
- Pytest passes in `< 2 s` with zero network calls and no Rust build required.
- `fdn` reconciliation confirms all 512 Standard identities and 10 FDN SPG identities are admitted, confirms `Demonic Pact` (`ori.demonic_pact`) and `Maze's End` (`dgm.mazes_end`) are admitted and verified, and surfaces actionable mismatches (e.g. `Kaito, Cunning Infiltrator` missing an own-set test in `managym/cards/tests/cards/fdn.rs`, basics in the November ledger, and `fdn-spg` absent from the November Standard-only ledger).
- `hob` reconciliation lists newly admitted HOB cards vs. the November ledger, flags unpopulated Scryfall booster flags, verifies reprint/test joins, and reports remaining missing identities.

## Source of truth

1. **Playable catalog & set/booster indexes:** Live `managym.content_pool("world")` (`eligibility == "eligible"`), `managym.set_cards([code])`, and `managym/cards/src/boosters.tsv` (or a `--catalog-json` snapshot for offline/deterministic runs). Never re-derive support from ledgers or tests.
2. **Scryfall printings & Oracle metadata:** Scryfall `default-cards.jsonl.gz` (same download used by `scripts/cards/refresh_printings.py`), with optional `--oracle oracle-cards.jsonl.gz` for exact December-snapshot reproduction.
3. **Play Booster Special Guests & bonus-sheet host pairings:** New shared module `scripts/cards/limited_sheets.py`, read by both `scripts/cards/refresh_printings.py` and `scripts/cards/audit_coverage.py`.
   - *Verified via live Scryfall probe:* None of `spg`, `mar`, `fca`, `eos`, `soa`, `pza`, `sds`, or `tle` set `booster: true` in Scryfall.
   - `spg` printings group by host `released_at` matching each premier set (`fdn` `2024-11-15` cn 74–83; `dft` `2025-02-14` cn 84–103; `tdm` `2025-04-11` cn 104–118; `eoe` `2025-08-01` cn 119–128; `ecl` `2026-01-23` cn 129–148; `sos` `2026-04-24` cn 149–158a; `fra` `2026-10-02` cn 159–168). Deduplicating by `oracle_id` collapses multi-treatment printings (e.g., 20 prints in `dft`/`ecl`) to exact unique identities.
   - `mar` (Marvel Universe) groups by `released_at`: `spm` (`2025-09-26`, cn 1–40, 40 identities) and `msh` (`2026-06-26`, cn 41–100, 58 identities).
   - Whole-set bonus sheets (`parent_set_code` = host): `fin`→`fca` (64 identities), `eoe`→`eos` (45), `tmt`→`pza` (20), `sos`→`soa`, `trk`→`sds` (30), plus historical `bro`→`brr`, `mom`→`mul`, `stx`→`sta`, `woe`→`wot`.
   - Printing-subset bonus sheets pinned by fixture: `tla`→`tle` (`managym/cards/tests/fixtures/tle-bonus-sheet.jsonl`, 61 identities) and `fdn`→`spg` (`managym/cards/tests/fixtures/fdn-spg-bonus-sheet.jsonl`, 10 identities).
   - Main-set Scryfall `booster: true` nonbasic flags (verified): populated on `vow` (267), `fdn` (271), `tla` (281), `spm` (188), `ecl` (268), `eoe` (261), `dft` (271), `fin` (294), `tdm` (271); unpopulated (`0`) on `fra`, `hob`, `msh`, `sos`, `tmt`, `trk`.
4. **The three coverage records under `.lf/wave/coverage/`:**
   - `.lf/wave/coverage/targets.tsv`: tab-separated, columns `list`, `stage`, `kind`, `host`, `label`.
     - Order: `vow` (`stage=vow`, `kind=set-limited`), then the 14 post-rotation Standard sets in roadmap order (`fdn`, `tla`, `fra`, `hob`, `msh`, `sos`, `spm`, `tmt`, `ecl`, `trk`, `eoe`, `dft`, `fin`, `tdm`) with each host's `spg` and `bonus-sheet` lists immediately beside its host (`fdn-spg`, `tla-tle`, `fra-spg`, `msh-mar`, `sos-spg`, `sos-soa`, `spm-mar`, `tmt-pza`, `ecl-spg`, `trk-sds`, `eoe-spg`, `eoe-eos`, `dft-spg`, `fin-fca`, `tdm-spg`), then `elemental`, `crucible`, `gaelaria` (`stage=stage2`, `kind=cube`), then `arena` (`stage=stage3`, `kind=arena`).
   - `.lf/wave/coverage/targets/<list>.tsv`: tab-separated, exact three columns `oracle_id`, `copies`, `name`, sorted by `(name.casefold(), oracle_id)`.
   - `.lf/wave/coverage/review.jsonl`: one JSON line per reviewed `oracle_id` (sorted by `oracle_id`). Fields: `oracle_id`, `cohort` (`str | null`, unprefixed—the report prepends `<owner>-`), `tier` (`"composition" | "shared-machinery" | "single-mechanic" | null`), `dependencies` (`list[str]`, primary rule family first), and optional `obligation`, `uncertainty`, `defects` (`list[str]` of `MTG-<n>` IDs). Clean admitted cards with no obligation, uncertainty, or defect have no row.
5. **Directed tests & open linked defects:**
   - Directed tests live in `managym/cards/tests/cards/<definition_set>.rs` where `definition_set = key.partition(".")[0]` (first-printing set).
   - *Verified bug in existing `managym/cards/tests/cards/coverage.py`:* raw `re.findall(r'"([^"]+)"', body)` breaks on quotes inside doc comments (e.g. `fdn.rs:261`: `/// ... Hungry Ghoul's "{1},`) and misses file-local helper functions called by `#[test]` functions (e.g. `Spinner of Souls` in `fdn.rs`, `Part in Friendship` in `hob.rs`, `Old Rutstein` in `vow.rs`). `scripts/cards/test_evidence.py` fixes both with a single-pass Rust comment/string lexer, transitive local-helper call tracing within `<set>.rs`, and `#[ignore = "MTG-<n>: ..."]` extraction.
   - `verified = admitted and bool(own_set_tests) and not open_defects`. `other_set_tests` (e.g. `Undying Malice` tested in `fdn.rs`/`dsk.rs` rather than `vow.rs`) is reported as a diagnostic hint, never counted as verified.
   - Open defects join `review.jsonl` `defects` plus `#[ignore = "MTG-<n>: ..."]` from card tests; `--tasks-json <path>` or `--check-open-tasks` (`lf task list --json`) flags any linked defect whose task is no longer open as a stale-defect mismatch.

## Choices made for review (headless)

- **Location of the three records (`.lf/wave/coverage/`):** Placed directly under `.lf/wave/coverage/{targets.tsv,targets/,review.jsonl}` beside `GOAL.md` and `research/`. *Passed over:* putting them inside `managym/cards/` (mixes planning targets with packaged engine sources and wheel exclusion rules) or overwriting `research/coverage-2026-12/` (breaks frozen snapshot SHA-256 verification).
- **Single `targets/arena.tsv` list vs. 195 per-bucket files:** One `targets/arena.tsv` (~15.8k rows, ~960 KB) for Stage 3 membership, with the 195-row newest-first Arena set-bucket breakdown computed on demand from Scryfall bulk data in `report`. *Passed over:* 195 separate tiny `targets/arena-<set>.tsv` files (noisy diffs, 215-row `targets.tsv`).
- **SPG and bonus sheets as first-class lists in `targets.tsv`:** Gives FRA SPG, FIN FCA, TLA TLE, etc. exact per-identity `targets/<host>-<sheet>.tsv` records and Stage 1 Limited ownership, while `report` also offers a `--standard-only-stages` / December-order view for exact comparison against the December snapshot. *Passed over:* deriving SPG/bonus sheets only ephemerally from Scryfall during `report` (cannot commit/review membership or compute ownership for cubes offline).
- **Keep `boosters.tsv` unchanged in `refresh_printings.py`:** `limited_sheets.py` marks which pairings have populated host booster flags (`indexed_in_boosters=True`) so `refresh_printings.py` produces the exact existing `boosters.tsv` and keeps `managym/cards/tests/cards/scryfall.rs` green (including `non_limited_products_and_unflagged_sets_have_no_booster_index`). *Passed over:* writing unflagged sets into `boosters.tsv` now (out of scope and breaks `Limited.of_boosters` contract).
- **`fdn.jsonl` update for MTG-428:** Commit `10217a2f0` already marked `Demonic Pact` (`ori.demonic_pact`) and `Maze's End` (`dgm.mazes_end`) as `"status": "implemented"` in `.lf/wave/coverage/research/standard-2026-11/sets/fdn.jsonl`, but left `"confidence": "full-text planning review; runtime behavior unverified"` despite passing tests in `ori.rs` and `dgm.rs`. We will update those two rows' `confidence` to `"native card fixtures passed"` and confirm both as admitted + verified in `fdn` reconciliation, while leaving `research/coverage-2026-12/` byte-for-byte frozen.

## Affected surfaces and consumers

- **New:**
  - `scripts/cards/limited_sheets.py` — single registry of Play Booster Special Guests and bonus sheets + Scryfall matching rules.
  - `scripts/cards/test_evidence.py` — Rust-aware directed-test and `#[ignore = "MTG-<n>"]` defect scanner over `managym/cards/tests/cards/*.rs`.
  - `scripts/cards/audit_coverage.py` — repeatable CLI (`convert-december`, `sync`, `report`, `reconcile`) and importable Python library.
  - `.lf/wave/coverage/targets.tsv`, `.lf/wave/coverage/targets/*.tsv` (34 lists), `.lf/wave/coverage/review.jsonl`.
  - `tests/infra/test_coverage_audit.py` — offline unit, December-parity, and committed-record integrity suite.
- **Modified:**
  - `scripts/cards/refresh_printings.py` — delegate `bonus_sheet_hosts()` to `scripts/cards/limited_sheets.py` with zero change to generated `reprints.tsv` / `boosters.tsv`.
  - `.lf/wave/coverage/research/standard-2026-11/sets/fdn.jsonl` — refresh `confidence` on `Demonic Pact` and `Maze's End` (MTG-428).
  - `.github/ci/select-tests.sh` and `tests/infra/test_ci_selection.py` — route `scripts/cards/*` and `.lf/wave/coverage/{targets.tsv,targets/*,review.jsonl}` to `python_unit`.
  - `managym/cards/tests/cards/README.md` — add concise pointer to `scripts/cards/audit_coverage.py`.
- **Must keep working unchanged:**
  - `.lf/wave/coverage/research/coverage-2026-12/` (including `tools/verify_roadmap.py` SHA-256 pins).
  - `scripts/check_tle_coverage.py` and `tests/infra/test_tle_allocation.py`.
  - `managym` public Python API (`tests/public_api.json`, `tests/test_public_api_contract.py`) and `managym/cards/tests/cards/scryfall.rs`.

## Absent and error states

- **Unpopulated Scryfall booster flags (`fra`, `hob`, `msh`, `sos`, `tmt`, `trk`):** `Limited (main)` reports `status="booster_flags_unpopulated"` (never `0/0` or `missing=0`), displays main-set paper nonbasic count in notes, and still reports `Limited (Special Guests)` and `Limited (bonus sheet)` rows in full.
- **Offline mode (no `--bulk` supplied to `report`):** Computes target-list membership, ownership, stage columns, cube additions, admission, directed-test verification, and defects from committed `targets/*.tsv` + `review.jsonl` + catalog; marks Scryfall-only fields (`new`/`reprinted`, `Limited (main)` booster flags, adjacent products, Arena bucket release dates) as `requires --bulk` rather than fabricating zeros.
- **Unbuilt native extension:** If `--catalog-json` is omitted and `import managym` fails, fail fast with a clear actionable error citing `managym/AGENTS.md#rust-commands-and-bindings` or `--catalog-json`.
- **Missing or invalid Scryfall join:** Any eligible world-pool card that fails to join an Oracle ID (by `scryfall_id`, then exact Oracle name / unambiguous face name) or duplicates an Oracle ID raises a hard error naming the definition key.
- **Duplicate/malformed records:** Duplicate `oracle_id` in `targets/<list>.tsv` or `review.jsonl`, unknown list in `targets.tsv`, orphaned `targets/*.tsv` file not listed in `targets.tsv`, or invalid UUID fails schema validation immediately.
- **Unindexed admitted card:** Card admitted in `content_pool("world")` but missing from `managym.set_cards([set])` (or `boosters.tsv` for booster-indexed sets) is surfaced as an actionable `missing_reprint_index` / `missing_booster_index` mismatch (`run scripts/cards/refresh_printings.py`).
- **Stale defect link:** When `--tasks-json` / `--check-open-tasks` is passed and a defect ID in `review.jsonl` or `#[ignore]` is no longer open, report an actionable `stale_defect` mismatch instead of silently holding the card unverified.

## Operational boundary

- Offline CI test suite (`tests/infra/test_coverage_audit.py`): `< 2 s` wall time, zero network access, zero Rust compilation.
- Full release audit over Scryfall `default-cards.jsonl.gz` (~110k printings) + all `managym/cards/tests/cards/*.rs` files: streaming line-by-line JSON parse (do not retain raw printing dicts in memory), `< 15 s` wall time, `< 512 MiB` peak RSS.
- Python 3.12+ standard library only (no new third-party dependencies); keep source syntax compatible with CPython 3.12 and 3.13.
- Scryfall bulk downloads stay explicit operator steps (`curl` into gitignored `.cache/scryfall/`); CI never hits Scryfall.

## Security and privacy

Reads only public Scryfall bulk data, local repository files, and optional local `lf task list --json` output. No credentials, secrets, telemetry, outbound uploads, or untrusted runtime inputs. `lf security-review` is not required.

## Exclusions

- Historical kernel-change gate (`MTG-49`) and automated definition drafting (`MTG-230`).
- Authoring new card definitions, changing engine rules, modifying `managym` public Python APIs, or adding unflagged sets to `managym/cards/src/boosters.tsv`.
- Rewriting or mutating the frozen December snapshot (`.lf/wave/coverage/research/coverage-2026-12/`).

## What goes

- Removes duplicated bonus-sheet host declarations from `scripts/cards/refresh_printings.py` (moved to `scripts/cards/limited_sheets.py` as the single source of truth; `refresh_printings.py` keeps its CLI and output contract).
- Replaces ad-hoc hand edits to dated research ledgers for ongoing coverage tracking (frozen snapshots under `.lf/wave/coverage/research/` remain preserved as read-only historical evidence).
- Leaves `managym/cards/tests/cards/coverage.py`, `scripts/check_tle_coverage.py`, and `research/coverage-2026-12/tools/` intact so existing docs and verification tests keep working.

## Passes

### Pass 1 — Core audit engine, shared Limited sheets, Rust test scanner, and December conversion (de-risking pass)
- Create `scripts/cards/limited_sheets.py` and refactor `scripts/cards/refresh_printings.py` to consume it without changing `reprints.tsv`/`boosters.tsv` behavior.
- Create `scripts/cards/test_evidence.py` (Rust comment/string lexer, local-helper call tracer, `#[ignore = "MTG-..."]` defect extractor).
- Create `scripts/cards/audit_coverage.py` with `convert-december`, `sync`, `report`, and `reconcile` subcommands (supporting both live `managym` and `--catalog-json`).
- Run `convert-december` to populate `.lf/wave/coverage/targets/{elemental,crucible,gaelaria}.tsv` and `.lf/wave/coverage/review.jsonl` (834 reviewed cube rows + 41 VOW rows, zero conflicts, no admitted boilerplate).
- Add `tests/infra/test_coverage_audit.py` proving:
  - December-order evaluation reproduces exact December cube counts (`401/250/511`, `164/213/326`, `131` Standard, `703` Stage 2, `13/52/54` overlaps, `21` single-mechanic).
  - Separate `Standard`, `Limited (main)` (populated vs. unpopulated), `Limited (Special Guests)` (`fra-spg`, `fdn-spg`), and `Limited (bonus sheet)` (`fin-fca`, `tla-tle`) counts with `new`/`reprinted`/`admitted`/`indexed`/`verified`/`missing`.
  - Rust test scanner fixes the `fdn.rs:261` doc-comment quote bug, traces `Spinner of Souls` / `Part in Friendship` helpers, and handles `#[ignore = "MTG-..."]` and open/closed defect reconciliation.
  - `reconcile` detects every mismatch category and `refresh_printings.py` retains exact bonus-sheet parity.
- **Proves:** One streaming audit over the three-record design reproduces the December snapshot, separates Limited SPG/bonus sheets cleanly, and joins Rust directed tests and defects accurately.

### Pass 2 — Generate live per-identity target lists and reconcile FDN (closed) and HOB (open)
- Fetch current Scryfall `default-cards.jsonl.gz` into `.cache/scryfall/` via `curl` and build/load the current `managym` extension (or dev wheel via `verify_plan.py`).
- Run `audit_coverage.py sync` to generate `.lf/wave/coverage/targets.tsv` (VOW first, then the 14 Standard sets with their SPG & bonus-sheet lists, then the 3 cubes, then paper Arena) and all per-identity `.lf/wave/coverage/targets/<list>.tsv` files.
- Run `audit_coverage.py report` across all sets (measuring wall time `< 15 s` and RSS `< 512 MiB`) and confirm `FRA SPG` (10/10 admitted) and `FIN FCA` (64 identities) are reported separately for Limited.
- Run `audit_coverage.py reconcile` on `fdn` (closed; confirming `Demonic Pact` and `Maze's End` from MTG-428 and refreshing their stale `confidence` in `fdn.jsonl`) and `hob` (open), checking every surfaced mismatch is genuine and actionable.

### Pass 3 — CI guards, routing, docs, and final verification
- Extend `tests/infra/test_coverage_audit.py` to validate every committed `.lf/wave/coverage/` record (`targets.tsv`, all 34 `targets/*.tsv`, `review.jsonl`, frozen December SHA-256s untouched).
- Route `scripts/cards/*` and `.lf/wave/coverage/{targets.tsv,targets/*,review.jsonl}` to `python_unit` in `.github/ci/select-tests.sh` and update `tests/infra/test_ci_selection.py`.
- Document the repeatable audit workflow concisely in `managym/cards/tests/cards/README.md`.
- Run `uv run --no-sync python scripts/verify_plan.py run` and `ruff check` on all touched Python files; confirm all selected checks pass.
