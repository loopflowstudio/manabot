# MTG-741: Index Reality Fracture (FRA) Play Boosters in `boosters.tsv` for `Limited.of_boosters`

## User-visible outcome

`managym.format.Limited.of_boosters(["fra"])` returns the 295-card Reality
Fracture Play Booster Limited format (285 main-set FRA cards including the five
basic lands + 10 FRA Play Booster Special Guests) instead of raising
`ValueError: no booster index for "fra". Use Limited(cards) with a card list`.
Future runs of `scripts/cards/refresh_printings.py` preserve all 295 FRA
booster entries automatically, and `scripts/cards/coverage.py report --set fra`
audits both `fra-boosters` (280/280 indexed) and `fra-spg` (10/10 indexed) with
zero `missing_booster_index` problems.

**Done when:**
- `managym.format.Limited.of_boosters(["fra"])` succeeds in Python with 295
  legal cards (exact union of the 285 FRA printings and the 10 FRA Special
  Guests, disjoint), accepts FRA main-set and Special Guest cards, rejects
  non-FRA cards, and passes `fmt.issues(entry["human_build"], pool=CardPool(entry["cards"])) == []`
  with zero issues across all 5,731 FRA 17Lands PremierDraft trophy pools
  (leaving `vow`, `tla`, and `fdn` unchanged).
- `scripts/cards/refresh_printings.py <default-cards.jsonl.gz>` reproduces
  `managym/cards/src/boosters.tsv` cleanly (including all 295 `fra` rows), and
  `scripts/cards/coverage.py refresh --bulk <default-cards.jsonl.gz>` reproduces
  `.lf/wave/coverage/targets/fra-boosters.tsv` (280 rows), with
  `scripts/cards/coverage.py report --set fra` showing zero
  `missing_booster_index` problems.
- Rust catalog tests (`managym/cards/tests/cards/scryfall.rs`), Python format
  tests (`tests/training/test_format_legality.py`), and coverage audit tests
  (`tests/infra/test_card_coverage_audit.py`) pass, and docs reflect `fra`
  booster indexing.

## Demo and acceptance check

```bash
# 1. Rust catalog validation (debug)
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-cards --test catalog)

# 2. Rebuild dev/release extension and run Python format + coverage tests
uv run --no-sync python -m pytest \
  tests/training/test_format_legality.py \
  tests/infra/test_card_coverage_audit.py \
  tests/infra/test_ci_selection.py -q

# 3. Direct acceptance check against all 5,731 FRA 17Lands PremierDraft trophy pools
uv run --no-sync python -c '
import json
from pathlib import Path
import managym

fmt = managym.format.Limited.of_boosters(["fra"])
ids = {name: i for i, name in enumerate(managym.card_names())}
legal = {name for name, i in ids.items() if fmt.cards[i]}
assert len(legal) == 295, len(legal)
assert "Ajani Resolute" in legal and "Necrodominance" in legal

data = json.loads(Path("/Users/jack/src/manabot.fra-and-vow-training/experiments/data/fra/pools-v1/corpus.json").read_text())
assert len(data["pools"]) == 5731
issues = sum(
    1 for row in data["pools"]
    if fmt.issues(row["human_build"], pool=managym.CardPool(row["cards"]))
)
assert issues == 0, f"{issues} FRA pools had issues"
print(f"OK: {len(legal)} cards, 0/{len(data[\"pools\"])} FRA trophy pool issues")
'

# 4. Coverage audit reports fra-boosters and fra-spg indexed
uv run --no-sync python scripts/cards/coverage.py report --set fra
```

Expected: catalog tests pass; all Python tests pass; acceptance check prints
`OK: 295 cards, 0/5731 FRA trophy pool issues`; `coverage.py report --set fra`
shows `Limited (main) | fra-boosters | 280 ... Indexed: 280` and
`Limited (Special Guests) | fra-spg | 10 ... Indexed: 10` with zero
`missing_booster_index` lines.

## Probe findings and de-risking

1. **Scryfall `booster` flags are still unpopulated for `fra` (and `sos`, `hob`, `msh`, `tmt`, `trk`).**
   Probed `api.scryfall.com` on 2026-12-04: `set:fra+is:booster` returns `not_found`
   (0 cards); all 461 `fra` printings (CN 1–461) have `booster: false`. The other
   unflagged sets (`sos`, `hob`, `msh`, `tmt`, `trk`) also return 0 for `is:booster`,
   so refreshing from a current Scryfall bulk snapshot will not unexpectedly index
   unrelated sets.
2. **All 285 `fra` main-set cards are Play Booster cards (no non-booster exclusives).**
   Across all 461 `fra` printings (`include_extras=true` returns 285 unique cards):
   - CN 1–280 are 280 distinct non-basic cards (all `promo: false`, `games: ["paper", "mtgo", "arena"]`).
   - CN 281–290 are the 5 basic lands (`Plains`, `Island`, `Swamp`, `Mountain`, `Forest`).
   - CN 291–461 are alt-art/showcase/promo printings of those exact same 285 Oracle IDs (0 Oracle IDs outside CN 1–290).
   - All 285 are already in `managym` (`268` authored in `managym/cards/src/fra.rs` + `17` reprints in `managym/cards/src/reprints.tsv`, including the 5 basics).
3. **All 10 FRA Play Booster Special Guests match `set:spg` + `released_at: "2026-10-02"` uniquely.**
   Probed `set:spg+date:2026-10-02&unique=prints`: exact 10 printings (CN 159–168),
   all `games: ["paper", "arena", "mtgo"]`, all already defined and indexed under
   `spg` in `managym/cards/src/reprints.tsv`, and disjoint from `fra`:
   - `lrw.austere_command` (*Austere Command*, CN 160)
   - `mid.consider` (*Consider*, CN 164)
   - `mh3.consign_to_memory` (*Consign to Memory*, CN 162)
   - `wwk.eye_of_ugin` (*Eye of Ugin*, CN 159)
   - `who.flesh_duplicate` (*Flesh Duplicate*, CN 161)
   - `lea.mind_twist` (*Mind Twist*, CN 166)
   - `mh3.necrodominance` (*Necrodominance*, CN 165)
   - `tmp.root_maze` (*Root Maze*, CN 168)
   - `roe.splinter_twin` (*Splinter Twin*, CN 167)
   - `m21.sublime_epiphany` (*Sublime Epiphany*, CN 163)
4. **Exact 295/295 match on all 5,731 FRA 17Lands PremierDraft trophy pools.**
   Checked `/Users/jack/src/manabot.fra-and-vow-training/experiments/data/fra/pools-v1/corpus.json`
   (schema v2, 5,731 pools): union of all card names across `cards` and `human_build`
   is exact 295 cards = 285 FRA + 10 FRA SPG (0 extra, 0 missing; 0 `human_build`
   under 40 cards; 0 non-basic counts exceeding pool).
5. **Generator ownership.**
   `scripts/refresh_card_fixture.py` owns only `managym/tests/fixtures/scryfall_cards.json`
   (Oracle conformance snapshot) and does not touch `boosters.tsv`.
   `scripts/cards/refresh_printings.py` (reading `scripts/cards/limited_sheets.py`)
   is the sole generator of `managym/cards/src/reprints.tsv` and `managym/cards/src/boosters.tsv`.
6. **Engine/API impact.**
   `managym/cards/src/printings.rs` embeds `boosters.tsv` via `include_str!("boosters.tsv")`
   outside rules definitions. Editing `boosters.tsv` does not change `CardDefId`,
   card digests, catalog tokens, observation layouts, Engine Budget digests,
   Academy fixtures, or `tests/public_api.json`. It requires rebuilding the
   native `_managym` extension so Python reads the updated table.

## Source of truth

- **`scripts/cards/limited_sheets.py`** owns booster membership rules for both
  `refresh_printings.py` and `coverage_records.py`:
  - Add `UNFLAGGED_BOOSTER_SETS = {"fra"}` (verified whole-set Play Booster pools
    whose Scryfall `booster` flags are still unpopulated) and update
    `main_booster(printing)` to admit `(printing["booster"] or (printing["set"] in UNFLAGGED_BOOSTER_SETS and not printing.get("promo", False)))`
    under the existing `BOOSTER_SET_TYPES` and `NON_LIMITED_BOOSTERS` guards.
  - Flip `LimitedSheet("fra", "spg", "Special Guests", True, released_at="2026-10-02")`
    so `indexed_in_boosters` is `True`.
- **`scripts/cards/refresh_printings.py`** generates `managym/cards/src/boosters.tsv`
  (and `reprints.tsv`) from Scryfall `default-cards.jsonl.gz` (saved as
  `.cache/scryfall/default-cards.jsonl.gz` so the file header stays
  `# Scryfall Default Cards (default-cards.jsonl.gz)`).
- **`managym/cards/src/boosters.tsv`** supplies `managym_cards::cards_in_booster("fra")`,
  which `managym.format.Limited.of_boosters(["fra"])` reads in
  `managym/src/python/deck_bindings.rs`.
- **`.lf/wave/coverage/targets/fra-boosters.tsv`** (generated by
  `scripts/cards/coverage.py refresh --bulk ...`) supplies the committed
  280-card non-basic main-booster target for `coverage.py`.

## Choices made headless (for review)

- **Share `UNFLAGGED_BOOSTER_SETS = {"fra"}` in `scripts/cards/limited_sheets.py::main_booster` and commit `.lf/wave/coverage/targets/fra-boosters.tsv` (reversible).**
  Because Scryfall still sets `booster: false` on all 461 `fra` printings,
  hand-editing `boosters.tsv` alone would be wiped by the next
  `refresh_printings.py` run. Sharing the verified `fra` Play Booster rule in
  `limited_sheets.py` keeps one source of truth across `refresh_printings.py`
  and `coverage.py`, lets `coverage.py report --set fra` audit both main-set
  (`fra-boosters`) and Special Guest (`fra-spg`) booster indexing, and simplifies
  to removing `"fra"` from `UNFLAGGED_BOOSTER_SETS` once Scryfall populates the
  flags.
  *Alternatives passed over:* (a) hand-edit `boosters.tsv` only (silently
  clobbered by `refresh_printings.py`); (b) keep the `fra` override private to
  `refresh_printings.py` (leaves `coverage.py` reporting `booster_flags_unpopulated`
  for `fra` and never auditing main-set FRA entries in `boosters.tsv`).
- **Keep `fra-spg` selected by `released_at="2026-10-02"` with no new fixture file (reversible).**
  Unlike TLE (61 Source Material cards out of 114 TLE printings), `set:spg` +
  `released_at == "2026-10-02"` uniquely selects all 10 FRA Special Guests on
  Scryfall and already drives `.lf/wave/coverage/targets/fra-spg.tsv`.
  *Alternative passed over:* adding a `managym/cards/tests/fixtures/fra-spg-bonus-sheet.jsonl`
  printing-ID fixture beside `fdn-spg-bonus-sheet.jsonl` (unnecessary duplication;
  would also complicate synthetic bulk tests in `test_card_coverage_audit.py`).

## Affected surfaces and consumers

- **Generator & coverage rules:**
  - `scripts/cards/limited_sheets.py` — add `UNFLAGGED_BOOSTER_SETS = {"fra"}` to `main_booster()`, set `indexed_in_boosters=True` on `fra-spg`.
  - `managym/cards/src/boosters.tsv` — regenerated via `refresh_printings.py` (adds `fra` to all 285 main-set FRA cards + 10 FRA SPG guests = 295 entries; verify diff on all other sets is zero or only expected Scryfall updates, keeping `reprints.tsv` unchanged if no unintended drift).
  - `.lf/wave/coverage/targets/fra-boosters.tsv` — generated via `coverage.py refresh --bulk ...` (280 non-basic FRA cards).
- **Tests:**
  - `managym/cards/tests/cards/scryfall.rs` — remove `"fra"` from `non_limited_products_and_unflagged_sets_have_no_booster_index`; add `fra_booster_pool_combines_its_set_with_exactly_the_special_guests_sheet` verifying `cards_in_booster("fra") == cards_printed_in("fra") ∪ fra_spg` (285 + 10 = 295, disjoint, every guest in `spg`).
  - `tests/training/test_format_legality.py` — remove `"fra"` from `test_limited_booster_sets_report_missing_indexes`; add `test_fra_booster_format_includes_exactly_the_reality_fracture_special_guests` verifying `Limited.of_boosters(["fra"])` has 295 cards (285 FRA + 10 SPG), accepts an FRA main-set card, basic lands, and all 10 FRA SPG cards, and rejects non-FRA cards.
  - `tests/infra/test_card_coverage_audit.py` — update the synthetic unpopulated-flags test fixture from `"fra"` to `"sos"` (genuinely unflagged, keeping `spg` date isolation tested against `2026-04-24` vs `2026-10-02`) and add `"fra"` to the committed `*-boosters` host assertion in `test_committed_coverage_records_validate`.
- **Docs:**
  - `managym/README.md` — add `Limited.of_boosters(["fra"])` beside `tla` and `fdn`.
  - `docs/deck-building.md` — document `["fra"]` (295 cards: 285 main-set + 10 SPG) and remove `fra` from the unindexed sets list.
  - `README.md` — update the FRA summary line to show `285` `fra` + `10` `spg` (`295` in `Limited.of_boosters(["fra"])`).
  - `docs/engine.md` — add one sentence for `Limited.of_boosters(["fra"])` beside `tla` and `fdn`.
  - `managym/cards/tests/cards/README.md` — update the `coverage.py report --set fra` example table to show `fra-boosters` (280/280 indexed) and `fra-spg` (10/10 indexed).
  - `managym/cards/AGENTS.md` — note that `scripts/cards/limited_sheets.py` also covers verified whole-set booster pools whose Scryfall flags are unpopulated (`fra`) and release-date-grouped SPG sheets.
- **Unchanged:** `scripts/refresh_card_fixture.py`, `managym/src/format/`, `managym/src/python/deck_bindings.rs`, `tests/public_api.json`, Academy fixtures, `vow`/`tla`/`fdn` booster pools.

## Absent and error states

- Standalone `"spg"` continues to raise `ValueError: no booster index for "spg". Use Limited(cards) with a card list`.
- Other sets with unpopulated Scryfall flags (`"sos"`, `"hob"`, `"msh"`, `"tmt"`, `"trk"`) continue to have no booster index and raise the same `ValueError`.
- Unknown set codes continue to raise `ValueError: unknown booster set ...`.
- If a Scryfall bulk file is missing the `2026-10-02` SPG printings or has no `fra` main-set printings, `refresh_printings.py` fails fast with a `ValueError`.

## Operational boundary

- Offline catalog and unit tests need no network and run in seconds.
- `refresh_printings.py` and `coverage.py refresh` stream `.cache/scryfall/default-cards.jsonl.gz` (gitignored) in <10 s and <200 MiB RSS.
- No training or GPU workloads; no memory-heavy local runs.

## Security and privacy

Reads only public Scryfall bulk data, repository files, and a local 17Lands
public dataset corpus for one-off verification. No credentials, secrets,
outbound writes, or untrusted runtime inputs; no `lf security-review` required.

## Exclusions

- Indexing other unflagged sets (`sos`, `hob`, `msh`, `tmt`, `trk`) or other
  unindexed SPG sheets (`dft`, `tdm`, `eoe`, `ecl`, `sos`) — left to their own
  set/coverage Tasks.
- Adding FRA trophy pool corpora or training recipes to the repository.
- Modifying `managym.format.Limited` Python API or `scripts/refresh_card_fixture.py`.

## What goes

- Removal of `"fra"` from the unindexed-set lists in
  `managym/cards/tests/cards/scryfall.rs`,
  `tests/training/test_format_legality.py`, and `docs/deck-building.md`.
- No files or symbols are deleted; existing `vow`, `tla`, `fdn`, and bonus-sheet
  booster pools must survive unchanged.

## Passes

### Pass 1 (single end-to-end pass)

1. Update `scripts/cards/limited_sheets.py` (`UNFLAGGED_BOOSTER_SETS = {"fra"}`
   in `main_booster`, `indexed_in_boosters=True` on `fra-spg`).
2. Download Scryfall `default-cards.jsonl.gz` into gitignored
   `.cache/scryfall/default-cards.jsonl.gz` via `curl` (after verifying the
   extension is built or using the synced dev venv), run
   `uv run --no-sync python scripts/cards/refresh_printings.py .cache/scryfall/default-cards.jsonl.gz`
   and `uv run --no-sync python scripts/cards/coverage.py refresh --bulk .cache/scryfall/default-cards.jsonl.gz`,
   and audit `git diff managym/cards/src/boosters.tsv managym/cards/src/reprints.tsv .lf/wave/coverage/targets/`
   to confirm exact 295 `fra` additions in `boosters.tsv` and 280 rows in
   `fra-boosters.tsv` with no unintended drift.
3. Update tests (`managym/cards/tests/cards/scryfall.rs`,
   `tests/training/test_format_legality.py`,
   `tests/infra/test_card_coverage_audit.py`) and docs (`managym/README.md`,
   `docs/deck-building.md`, `README.md`, `docs/engine.md`,
   `managym/cards/tests/cards/README.md`, `managym/cards/AGENTS.md`).
4. Run validation:
   - Rust formatting (`cargo fmt --manifest-path managym/Cargo.toml --all -- --check`)
     and debug catalog tests (`managym-cards --test catalog`).
   - Rebuild and atomically install `_managym` for CPython 3.13.
   - Run `tests/training/test_format_legality.py`,
     `tests/infra/test_card_coverage_audit.py`, `tests/infra/test_ci_selection.py`,
     `scripts/public_api.py check`, `scripts/cards/coverage.py report --set fra`,
     and `scripts/verify_plan.py run`.
   - Run the 5,731 FRA 17Lands PremierDraft trophy pool verification script
     asserting 295 legal cards and 0/5,731 issues.
