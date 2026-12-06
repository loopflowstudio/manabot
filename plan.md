# Close Oracle rulings for HOB and FIN 1-3

## Outcome & demo

Every built card in HOB (193 cards, 553 WotC rulings, 78 zero-ruling cards) and currently built FIN batches 1–3 (156 cards, 615 WotC rulings, 52 zero-ruling cards; union 344 cards, 1,168 rulings, 125 zero-ruling cards) has every WotC Oracle ruling recorded in `managym/tests/fixtures/oracle_rulings.jsonl` as `tested` (pointing to a witness that actually asserts the ruling), `out-of-scope` (with reason), or `needs` (with missing card/mechanic slugs), and every zero-ruling card recorded in `managym/tests/fixtures/oracle_rulings_none.txt`. Any rules divergence exposed by a ruling is verified against the Comprehensive Rules and Oracle text (never against other engines) and either fixed in this branch or tracked with a filed bug Task and `#[ignore = "<id>: <reason>"]` reproducing witness. HOB (188/188 target cards built) is added to `CLOSED_SETS` in `managym/tests/rules/oracle_rulings_ledger.rs`.

**Headless acceptance check (demo):**

```bash
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci \
  --ignore-default-filter --test rules_tests -E 'test(oracle_rulings)' --test-threads 2)
uv run --no-project python scripts/rulings_census.py --set vow --set fra --set hob --set fin
```

Both commands exit 0 with:
- `oracle_rulings_ledger_is_valid` passing with `CLOSED_SETS` including `("hob", 553)` (verified against the live census snapshot).
- Live census reporting `missing rulings: 0`, `missing zero-ruling cards: 0`, `stale rows: 0` across `vow`, `fra`, `hob`, `fin`.
- All added/updated witness tests passing in debug via `uv run --no-sync python scripts/verify_plan.py run`.

## Source of truth & affected surfaces

- **Authoritative rules:** Comprehensive Rules + Oracle card text + Scryfall WotC rulings bulk snapshot (`scripts/rulings_census.py`, probed at snapshot `2026-12-06T10:00:32.711+00:00`). Never validate expected outcomes against another engine.
- **Canonical ledger files:**
  - `managym/tests/fixtures/oracle_rulings.jsonl` — sorted by `(card, published_at, ruling_hash)`. Identical `ruling_hash` across cards must share the exact same `summary` and classification (`status`, plus `reason` or `needs` when non-tested; `tested` rows may cite different witnesses).
  - `managym/tests/fixtures/oracle_rulings_none.txt` — sorted catalog keys with zero WotC rulings. Six scoped cards (`lea.forest`, `lea.island`, `lea.mountain`, `lea.plains`, `lea.swamp`, `ody.syncopate`) are already present; 119 remain to add (`73` HOB, `46` FIN).
  - `managym/tests/rules/oracle_rulings_ledger.rs` — offline CI guard (`oracle_rulings_ledger_is_valid`). Add `("hob", 553)` to `CLOSED_SETS` (alphabetical: `fra`, `hob`, `vow`).
- **Closed-set gate scope decision (FIN):** Do **not** add `"fin"` to `CLOSED_SETS` yet. `hob` is 100% built (188/188 targets in `.lf/wave/coverage/targets/hob.tsv`), whereas `fin` has 149/305 targets built and 156 unbuilt across `MTG-714` (active right now in `card-implement`), `MTG-710`, `MTG-715`, and `MTG-713`. Because `CLOSED_SETS` fails whenever any built card in `cards_printed_in(set)` is missing from the ledger or the set total drifts, pinning `"fin"` before FIN 4–7 land would break `MTG-714` on merge. Every FIN 1–3 row in `oracle_rulings.jsonl` and `oracle_rulings_none.txt` is still checked by `oracle_rulings_ledger_is_valid` (schema, dates, ordering, shared classifications, test existence) and verified complete by `scripts/rulings_census.py --set fin`.
- **Witness test targets:**
  - `managym/cards/tests/cards/hob.rs` (`--test hob`, currently 193 tests) — HOB native cards.
  - `managym/cards/tests/cards/fin.rs` (`--test fin`, currently 239 tests) — FIN 1–3 native cards.
  - `managym/cards/tests/cards/ogw.rs` & `por.rs` (`--test n_r`) — `ogw.wastes` (3 rulings; `wastes_is_a_typeless_basic_land` already exercises Constructed unlimited copies and Limited basic-land station) and `por.wood_elves` (1 ruling).
  - `managym/cards/tests/cards/xln.rs` (`--test s_z`) — `xln.settle_the_wreckage` (4 rulings).
  - `managym/tests/rules/` (`--test rules_tests`) — engine-wide rules witnesses only (not card-specific).
- **Engine/card fix surfaces (conditional on divergences):** If a ruling exposes a real bug in `managym/src/`, `managym/state/`, or `managym/cards/src/{hob,fin,ogw,por,xln}.rs`, fix it directly in-branch (or file a bug Task and add an `#[ignore = "<id>: <reason>"]` witness if the fix requires an independent architectural change). Note that touching engine or card definitions requires checking observability/vocabulary tests, rebuilding the Python extension, and refreshing conformance/Academy receipts in place if hashes or traces move.
- **Absent / error states:**
  - A missing card or ruling fails `scripts/rulings_census.py` (nonzero exit) and, for `CLOSED_SETS`, fails `oracle_rulings_ledger_is_valid`.
  - A `needs` slug that matches a catalog card fails the census as stale; a card cannot appear in both `oracle_rulings.jsonl` and `oracle_rulings_none.txt`.
  - An ignored witness without `#[ignore = "<6-hex-id|MTG-n>: <reason>"]` fails `oracle_rulings_ledger_is_valid`; ignored witnesses are reported separately from active `tested` rows by the census.

## Probe findings (census breakdown)

From live snapshot `2026-12-06T10:00:32.711+00:00` (dumped to `.lf/scratch/hob_fin_missing.jsonl`):
- **Total missing:** 1,168 rows across 219 cards with rulings + 119 missing zero-ruling cards.
  - `hob`: 193 cards (115 with 553 rulings, 78 with none; 5 basics already in `oracle_rulings_none.txt`). Native: 548 rulings (`hob.*`); reprints: `por.wood_elves` (1), `xln.settle_the_wreckage` (4).
  - `fin`: 156 cards (104 with 615 rulings, 52 with none; 5 basics + `ody.syncopate` already in `oracle_rulings_none.txt`). Native: 612 rulings (`fin.*`); reprints: `ogw.wastes` (3).
- **Heavy deduplication:** The 1,168 rows collapse to **362 unique `ruling_hash`es**:
  - **54 rows (15 hashes)** are already classified in `oracle_rulings.jsonl` from VOW/FRA (Flashback x6, copy/modal/excess-damage/free-X=0/token-exile/informational note).
  - **839 additional rows (72 shared hashes)** are mechanic boilerplate and multi-card shared rulings, most of which already have named witnesses in `managym/tests/fixtures/mechanic_rulings.jsonl` (HOB: 31 tested across Adventure, Amass, Hone, Landfall, Recruit, Storied; FIN: 38 tested + 2 Commander `out-of-scope` across Transforming DFC, Saga creatures/update, Meld, Flashback, Landfall, Town).
  - **284 rows** are card-specific singletons (137 `hob`, 139 `fin`, 3 `ogw`, 1 `por`, 4 `xln`).
- **Verified classification traps caught during probes:**
  - `ogw.wastes` (`40226c4b706f`): Limited basic-land station exclusion **is** modeled in `managym::format::limited::Limited` and already tested in `cards::ogw::wastes_is_a_typeless_basic_land` — classify `tested`, not `out-of-scope`.
  - `fin.zodiark_umbral_god` (`41cb1af55e44`), `fin.malboro` (`8bdb670eacfb`), `fin.jecht_reluctant_guardian` (`83b3cf8b3837`): mention turn order, but also state 2-player-testable simultaneous sacrifice / step ordering. Verify each against CR 101.4 instead of blanketing `out-of-scope`.
  - True `out-of-scope` candidates identified so far: Commander color identity (`12e5ee46b9dc` x29, `ca8d9280f6ba` x2), multiplayer player-leaving-the-game (`hob.celebrate_the_mountain_king` `02f6f39b5408`, `hob.dreaded_bat_cloud` `36da569a36cd`), informational note (`9a0874a0f948` x1, already in ledger).

## Boundaries & security

- **Resource limits:** Follow `managym/AGENTS.md`: run Cargo builds sequentially with `CARGO_BUILD_JOBS=2` and nextest with `--test-threads 2`; always validate in debug (`--profile ci`, 5-minute per-test timeout). Run `scripts/rulings_census.py` via `uv run --no-project python` to avoid triggering an accidental full maturin rebuild.
- **No `lf security-review` needed:** Pure rules tests, fixtures, and any local engine/card bug fixes; no auth, secrets, untrusted external ingestion, or outbound user data.

## What goes

- **Deletions:** None planned (unless an engine fix retires dead helper code, in which case delete it in the same commit). Clean up temporary `.lf/scratch/hob_fin_*` files only if desired after `build` (they are untracked scratch).
- **Exclusions:**
  - Unbuilt FIN cards (batches 4–7: `MTG-714`, `MTG-710`, `MTG-715`, `MTG-713`) and adding `"fin"` to `CLOSED_SETS`.
  - Joining `mechanic_rulings.jsonl` and `oracle_rulings.jsonl` by `ruling_hash` (separate Task `81d2a5`).
  - Other built sets (`tla` -> `610f86`, `fdn` -> `f90b3f`, remaining sets -> `795ee9`).
  - Existing open CR 117.3c Task `8d3663` (already shipping in `#832`); if any HOB/FIN ruling hits CR 117.3c, reference `8d3663` with an ignored witness rather than duplicating the fix.

## Passes

### Pass 1: Shared rulings, reprints, zero-ruling cards, and high-risk divergence audit
De-risk the engine early while closing ~80% of total rows:
1. Add all 119 missing zero-ruling HOB/FIN cards to `managym/tests/fixtures/oracle_rulings_none.txt` (sorted).
2. Classify all 78 shared `ruling_hash`es (884 rows) plus the 15 VOW/FRA-overlapping hashes (54 rows):
   - Re-verify every cited `mechanic_rulings.jsonl` witness actually asserts every clause of the WotC ruling text (strengthen or split tests if any clause is unverified).
   - Write/verify witnesses for shared hashes not in `mechanic_rulings.jsonl` (linked-ability multi-exile summing on `hob.bifur_melodic_rider`/`hob.wizards_staff`, Wizard token trigger resolution, flicker new-object & token-ceases-to-exist, empty-hand discard, X=0 in graveyard/copy, ETB/enters-with on token copies, play-from-exile timing, alternate flashback phrasing).
3. Audit all 8 reprint rulings (`ogw.wastes`, `por.wood_elves`, `xln.settle_the_wreckage`) — check `ogw.wastes` `0f25a16e5f10` ("can't choose Wastes as a land type": verify whether any catalog card asks to choose a land type or classify `needs` / `tested` accurately).
4. Probe and test the highest-risk singleton rules interactions first so any engine fixes happen before bulk test authoring:
   - `hob.elrond_moon_reader` (`a0a6ec4775a0`: creature mana ability triggers activated-ability trigger)
   - `hob.thranduil_the_elvenking` (`b5477c1bc0a1`, `cc0a28cc1ce8`: gained linked abilities not linked; self-name substitution)
   - `hob.bard_king_of_dale` (`72281ecb1189`: resolved permanent spell copies are not created tokens)
   - `hob.head_of_the_hunt` (`e9c1e42ae441`) & `hob.the_master_of_laketown` (`0b26485476a4`): simultaneous departure + replacement / life-loss
   - `hob.uneasy_partings` (`c25c0e70b525`): melded permanent library ordering
   - `fin.gogo_master_of_mimicry` (`ef878064b843` + ability-copy suite) & `fin.summon_gf_cerberus` (spell-copy suite)
   - `fin.sephiroth_fabled_soldier` (`4f634912e5c0`), `fin.sidequest_raise_a_chocobo` (`f2af756f244c`), `fin.zenos_yae_galvus` (`2ed4556943c6`): entering back-face-up does not transform
   - `fin.esper_origins` (`a3e5a466783d`): sorcery cannot enter battlefield / permanent cannot transform into sorcery
   - `fin.ardyn_the_usurper` (`5e22239585fc`): copy type/color/P/T overwrite exceptions
   - `fin.zodiark_umbral_god` (`41cb1af55e44`), `fin.hecteyes`, `fin.jecht_reluctant_guardian`, `fin.kefka_court_mage`, `fin.malboro`: CR 101.4 turn-order / simultaneous choices
5. Fix any exposed engine/card divergences (or file bug Tasks + ignored witnesses) and verify affected test binaries + `oracle_rulings_ledger_is_valid`.

### Pass 2: Remaining HOB singletons & HOB closed-set gate
1. Audit all remaining `hob.*` singleton rulings (137 total HOB singletons minus Pass 1) against CR and Oracle text.
2. Reuse existing `cards::hob::*` tests only where they genuinely assert the ruling; add/extend focused tests in `managym/cards/tests/cards/hob.rs` (keeping `cards()` order) for every uncovered ruling.
3. Fix any HOB card/engine divergences (or file bug Task + ignored witness).
4. Add `("hob", 553)` to `CLOSED_SETS` in `managym/tests/rules/oracle_rulings_ledger.rs` (using the live census count).
5. Run `oracle_rulings_ledger_is_valid`, `--test hob --test n_r --test s_z`, and `uv run --no-project python scripts/rulings_census.py --set hob` -> 0 missing, 0 stale.

### Pass 3: Remaining FIN 1–3 singletons
1. Audit all remaining `fin.*` singleton rulings (139 total FIN singletons minus Pass 1) against CR and Oracle text.
2. Reuse existing `cards::fin::*` tests only where they genuinely assert the ruling; add/extend focused tests in `managym/cards/tests/cards/fin.rs` (keeping `cards()` order) for every uncovered ruling.
3. Fix any FIN card/engine divergences (or file bug Task + ignored witness).
4. Run `oracle_rulings_ledger_is_valid`, `--test fin --test n_r`, and `uv run --no-project python scripts/rulings_census.py --set fin` -> 0 missing, 0 stale.

### Pass 4: Verification, receipt refresh (if needed), and closure report
1. Re-run fresh live census across all four audited sets:
   `uv run --no-project python scripts/rulings_census.py --set vow --set fra --set hob --set fin`
   Confirm 0 missing rulings, 0 missing zero-ruling cards, 0 stale rows, and exact `CLOSED_SETS` counts.
2. If any engine (`managym/src/`, `managym/state/`) or card definition (`managym/cards/src/`) changed:
   - Rebuild the native extension from `managym/` and install atomically.
   - Run observability/vocabulary checks and refresh conformance receipts (`./scripts/record-conformance`) and Academy fixtures (`uv run --extra dev python scripts/refresh_academy_fixtures.py`) in place if digests or traces changed.
3. Run `uv run --no-sync python scripts/verify_plan.py run`, `uv run --no-project python scripts/card_tests.py`, `cargo fmt --all -- --check`, and `cargo clippy --all-targets --all-features -- -D warnings`.
4. Compile the per-set counts table (built cards, WotC rulings, active tested, ignored witnesses, needs, out-of-scope, snapshot timestamp) and list every fixed or filed divergence for the PR summary.
