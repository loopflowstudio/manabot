# Card tests

A card's behavior tests live in the file named for its first printing.
For example, `tests/cards/lea.rs` exercises cards defined in `src/lea.rs`.
Run Cargo from `managym/` so workspace-local Cargo configuration applies.
Type-check the catalog and run the card's test.

```sh
cargo check -p managym-cards
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test h_l lea::ancestral_recall_draws_three -- --exact
```

After a card edit in a warm target, the check recompiles its set crate
and the catalog. The directed test also rebuilds the thin `managym` crate
and the selected test binary. Untouched sets, tokens, engine and test support
stay fresh locally and can hit a warm shared cache in a new worktree.
[Card rebuild measurements](../../../../docs/benchmarks/card-rebuild.md)

## Test roots

The test target takes its name from the crate that compiles the set file.
For example, `sets/h_l/src/lib.rs` mounts `src/lea.rs`, so Cargo's `h_l`
target mounts `tests/cards/lea.rs` and runs it with `--test h_l`.

| `--test` root | Mounts (`managym/cards/tests/cards/`) |
|---|---|
| `fdn`, `fin`, `fra`, `hob`, `sos`, `tdm`, `tla`, `tle`, `vow` | That set's test file (`<set>.rs`) |
| `a_c`, `d_g`, `h_l`, `m`, `n_r`, `s_z` | Tests for the sets compiled by the matching bucket crate |
| `catalog` | `definitions.rs` and `scryfall.rs` |
| `observability` | `observability.rs` (exhaustive effect witness) |

To run all tests for one set, pass its test root. For a shared root, also
filter by set:

```sh
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test tla
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test h_l lea::
```

With nextest: `CARGO_BUILD_JOBS=2 cargo nextest run --test-threads 2 -p managym-cards --test h_l -E 'test(lea::)'`.

Run one Cargo build at a time. For a change across several sets, pass all
affected roots together so Cargo builds shared dependencies once.

```sh
CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test fra --test h_l --test catalog
```

Run directed filters in `rules_tests`, `conformance_tests` or `scenario_tests`
only when the edit also touched `managym/state/` or `managym/src/`; leave the
full debug workspace suite to CI.

Register a new set file as described in the opening comment in
`managym/cards/src/lib.rs`. When you add `managym/cards/tests/cards/<set>.rs`,
mount it unconditionally at the top level of Cargo's `<name>` test target
with `#[path = "cards/<set>.rs"] mod <set>;`, adjusting the path relative
to the target's source. Keep helpers in the behavior modules or shared test
support. The usual source is `managym/cards/tests/<name>.rs`. An explicit
`[[test]]` can move that source while keeping the target name.

From the repository root, run the catalog guard with
`uv run --no-project python scripts/card_tests.py`. It checks set
registration, file mounts and runnable tests in Cargo's active targets.
The catalog's `definitions.rs` and `scryfall.rs` and the observability
witness `observability.rs` each require a file and their owning target.
The observability target must include the runnable
`observability::every_effect_variant_reaches_the_learning_tokens` test.
Local verification and CI require that test to pass in their nextest JUnit reports.

- File a test with the set of the card it is about, even when its scenario uses
  cards from other sets (basics, removal, filler creatures).
- Engine rules that are not about one card — injected abilities, fixture cards
  such as Crossroads of Destiny, token mechanics — stay in the engine's
  `managym/tests/rules/`.
- Single-card ledger witnesses live in the card's first-printing set file.
  When renaming a `cards::<set>::<test>`, update its references in the
  [CR example](../../../tests/fixtures/cr_examples.jsonl),
  [external scenario](../../../tests/fixtures/external_scenarios.jsonl),
  [Oracle rulings](../../../tests/fixtures/oracle_rulings.jsonl),
  [release-note rulings](../../../tests/fixtures/mechanic_rulings.jsonl), and
  [judge Q&A](../../../tests/fixtures/judge_qa.jsonl) ledgers. A witness may
  cover multiple cards that share the same Oracle ruling, and both rulings
  ledgers can reference the same witness. An ignored witness needs a bug Task
  in `#[ignore = "<id>: <reason>"]` (legacy `MTG-<n>` or six lowercase hex
  digits). Removing the attribute restores active coverage without a ledger
  edit.
- A set file is flat and in the card order of its set file's `cards()`. A
  setup used by one card's tests sits just before them; tests that exercise a
  mechanic across many cards follow at the end.
- Scenario helpers shared with the rules tests live in the
  `managym-test-support` crate (`managym/tests/support/`): `game.rs` builds a
  game, `play.rs` drives it, `inspect.rs` reads it and `cards.rs` holds shared
  card-test helpers. It depends on `managym-engine` rather than `managym-cards`,
  so card edits never recompile it.
- Direct fixture moves can queue triggers at an existing priority decision.
  Step through trigger placement before calling `settle`, which also returns
  when the stack and suspended decisions are already empty.

Tests and coverage never qualify or gate a card. A card is supported when its
set file defines it (see `managym/src/world.rs`); a missing test is a gap to
fill, not a support decision.

## Coverage

Run `scripts/cards/coverage.py` from the repository root to audit set coverage,
find unbuilt or untested cards, and refresh the versioned target lists under
`.lf/wave/coverage/`. Rebuild the [native extension](../../../AGENTS.md#rust-commands-and-bindings)
after card edits so `managym.content_pool("world")` and `managym.set_cards`
are current, or pass `--catalog-json <path>` in an unbuilt checkout.

List unbuilt cards for a set offline (no Scryfall download required):

```sh
uv run python scripts/cards/coverage.py report --set hob --missing
```

```text
## Missing: hob

| Card | Owner | Cohort | Tier | Dependencies | Obligation | Uncertainty | Defects | Oracle ID |
|---|---|---|---|---|---|---|---|---|
| Long-Bodied Grey Dog | hob | scoped-results | — | payment-provenance | Flash/reach body creates a tapped Treasure; creation terms must not tap pre-existing tokens. | — | — | 6f83da19-fd89-44ec-88f3-0c3fddfbd1b2 |
…
```

When a set has a booster list (`<set>-boosters`), its `--missing` section adds
cards such as Cori-Steel Cutter or bonus-sheet reprints that are in boosters
outside the Standard list. Cards shared by the set list and booster list appear
once. Use `--set tdm-boosters --missing` to see all missing booster cards
directly.

Omit `--missing` to inspect one set's offline counts and its problems list
(including admitted cards that have no test in their set file):

```sh
uv run python scripts/cards/coverage.py report --set fdn
```

Add `--members` to see each identity's Oracle ID, owner, definition key,
test witness status and verification. For an authored set outside the target
lists, such as `lea`, `report --set lea` gives admission and test gaps.

For a full release audit — separating Standard from Limited boosters (one
`Limited (collation)` list for collated sets, or Scryfall main boosters,
Special Guests (`spg`) and bonus sheets for uncollated sets), checking for gaps
in the Standard lists, and reporting Arena buckets — download
[Scryfall Default Cards](https://scryfall.com/docs/api/bulk-data) into
gitignored `.cache/scryfall/default-cards.jsonl.gz` with `curl` and pass
`--bulk`:

```sh
uv run python scripts/cards/coverage.py report \
  --bulk .cache/scryfall/default-cards.jsonl.gz \
  --set fdn --set fra --set hob --set fin
```

```text
## fdn — Foundations

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | fdn | 512 | 139 | 373 | 512 | 512 | 512 | 0 |
| Limited (collation) | fdn-boosters | 281 | 135 | 146 | 281 | 281 | 281 | 0 |

## fra — Reality Fracture

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | fra | 280 | 268 | 12 | 280 | 280 | 280 | 0 |
| Limited (collation) | fra-boosters | 290 | 268 | 22 | 290 | 290 | 290 | 0 |

## hob — The Hobbit

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | hob | 188 | 186 | 2 | 188 | 188 | 188 | 0 |
| Limited (collation) | hob-boosters | 188 | 186 | 2 | 188 | 188 | 188 | 0 |

## fin — Final Fantasy

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | fin | 305 | 300 | 5 | 149 | 149 | 149 | 156 |
| Limited (collation) | fin-boosters | 357 | 288 | 69 | 157 | 157 | 157 | 200 |

## Ownership
…
## Arena buckets
…
## Collation status (informational)
- collation_missing_cards: fin — 200 cards

## Problems
None
```

- **Admitted** means an eligible definition in `managym.content_pool("world")`.
- **Indexed** means present in `managym.set_cards([code])` (set rows), joined
  to the definition key by Oracle ID in `managym/cards/src/oracle_ids.tsv`
  (collated `Limited (collation)` rows), or present in
  `managym/cards/src/boosters.tsv` (uncollated Limited rows). For a collated
  set (one with
  `managym/cards/src/collation/<set>.json`), the collation file is the sole
  authority for booster membership: `refresh` writes one `<set>-boosters.tsv`
  from the collation's non-basic cards (covering main boosters and any bonus
  sheets together), `report` labels that row `Limited (collation)`, and
  `refresh_printings.py` writes no `boosters.tsv` rows for collated set codes.
  Uncollated sets fall back to Scryfall booster flags and `SHEETS` in
  `scripts/cards/limited_sheets.py`: sets without a committed main-booster list
  still show `booster_flags_unpopulated` beside their count, while their Special
  Guests and bonus sheets report separately.
- **Collation gates (`CLOSED_LIMITED_SETS` and `--close <set>`):**
  `missing_collation`, `collation_missing_cards`, and
  `collation_target_mismatch` fail in `## Problems` (exit status 1) only for
  sets in `CLOSED_LIMITED_SETS` (`fdn`, `fra`, `hob`, `tla`, `vow`) or sets
  explicitly claiming closure with `--close <set>`. Sets still in progress
  (such as `fin` or `msh`) report the same lines under
  `## Collation status (informational)` and exit 0:
  - `missing_collation: <set>` — no checked-in collation file exists. A set is
    not Limited-complete until its collation is generated.
  - `collation_missing_cards: <set> — <N> cards` — a checked-in collation can
    produce unadmitted cards. Passing `--missing` also lists them under
    `Missing: <set> collation` (excluding cards already shown under the set's
    other missing tables).
  - `collation_target_mismatch: <set> — ...` — `<set>-boosters.tsv` is missing
    or disagrees with `managym/cards/src/collation/<set>.json` (run
    `coverage.py refresh` to regenerate it).
- **Tested** means the card's name appears as a string literal in
  `managym/cards/tests/cards/<definition_set>.rs` with comments stripped, where
  `definition_set` is the prefix of the definition key before `.`. A filler
  mention counts as tested; mentions in other sets' test files appear only as a
  hint and never count as tested.
- **Verified** means `admitted`, `tested`, and no open defect in `review.jsonl`.
- Both report modes count the committed set, main-booster, sheet and cube lists.
  Bulk data supplies printing dates, paper Arena membership and the total of
  all admitted Oracle identities in Ownership. These fields show
  `requires --bulk` offline. New and Reprinted
  show `dates unavailable` when bulk data lacks the host or a member date.
- Set and paper Arena membership exclude basic lands. Cube membership follows
  the supplied export.
- Every bulk report flags Standard-legal cards outside all Standard lists
  whose first paper printing was on or after the earliest Standard target's
  release. Each `standard_outside_targets` line groups cards by their first
  paper printing's set, even when `--set` filters the report.
- Pass `--tasks-json <path>` (from `lf task list --json > .cache/open-tasks.json`)
  to flag any defect in `review.jsonl` whose linked Task is no longer open as
  `stale_defect`.

### Coverage records and refresh

The records under `.lf/wave/coverage/` hold target ordering, membership and
card judgment. `report` derives build and test status from the catalog and
tests.

- `targets.tsv` (`list`, `kind`, `label`) gives the delivery order for
  `vow`, the Standard sets, the cubes (`elemental`, `crucible`, `gaelaria`),
  and `arena`. Each set's `<set>-boosters` list follows the set; for uncollated
  sets, Special Guests and bonus sheets follow in the order defined in
  `scripts/cards/limited_sheets.py` (collated sets fold bonus sheets into
  `<set>-boosters.tsv`).
- `targets/<list>.tsv` (`oracle_id`, `copies`, `name`, sorted by
  `(name.casefold(), oracle_id)`): Oracle membership for each set, booster,
  sheet and cube list. `refresh` derives `<set>-boosters.tsv` from
  `managym/cards/src/collation/<set>.json` for collated sets (preserving full
  Scryfall display names such as `A // B` split and double-faced names), or
  from Scryfall's booster flags for uncollated sets. Standard-banned cards can
  still belong to the set's Limited work. `arena` has no membership file and is
  computed from `--bulk`.
- `review.jsonl` (one JSON object per `oracle_id`, sorted by `oracle_id`):
  judgment for unbuilt cards (`cohort`, optional `tier`, `dependencies` with
  primary family first, optional `obligation`, `uncertainty`, and `defects` as
  `MTG-<n>`). A blank cohort in `--missing` means the identity has no recorded
  cohort. Read its Oracle text and review the affected rules before assigning
  it to a batch. Use the reported Oracle ID to record the cohort and the
  behavior the tests must exercise. Remove the row in the PR that admits the
  card and tests its obligation, or keep only `oracle_id` and `defects` while
  a known bug Task stays open. Planning rows for admitted cards appear under
  `Problems`.

For a new release, add its row to `targets.tsv` in delivery order. Until the
set has a checked-in collation, add any Special Guests or bonus sheets to
`SHEETS` in `scripts/cards/limited_sheets.py`. Once
`managym/cards/src/collation/<set>.json` is checked in, remove the set's
entries from `SHEETS` and delete any split `<set>-*.tsv` sheet lists;
`refresh` derives `<set>-boosters.tsv` directly from the collation. Run
`refresh` after adding a release, checking in a collation, or updating
printings, and commit the regenerated files. Pass `--cube <list>=<path>` to
replace a cube's membership from a plain-text export.

```sh
uv run python scripts/cards/coverage.py refresh \
  --bulk .cache/scryfall/default-cards.jsonl.gz
uv run python scripts/cards/coverage.py refresh \
  --bulk .cache/scryfall/default-cards.jsonl.gz \
  --cube elemental=.cache/cubes/elemental.txt
```

## Scryfall printing check

`managym/tests/fixtures/scryfall_cards.json` stores each non-fixture card,
meld result, and printed token under its Scryfall printing ID. Each printing
keeps its own faces, including transform and modal backs, Adventure, Omen,
and Prepare insets, and double-faced tokens.

After changing the catalog, rebuild the native extension and refresh the
snapshot. The default fetches printings from Scryfall in batches. Pass
`--bulk .cache/scryfall/default-cards.jsonl.gz` to use a local Default Cards
archive. If any catalog printing cannot be fetched, the script names it on
stderr, exits 1, and leaves the existing snapshot untouched.
[Extension rebuild instructions](../../../AGENTS.md#rust-commands-and-bindings) ·
[Scryfall bulk downloads](https://scryfall.com/docs/api/bulk-data)

```sh
uv run python scripts/refresh_card_fixture.py
```

CI runs three offline checks from the repository root.

```sh
# Catalog printing IDs, face structure, names, type lines, mana costs, colors, P/T, loyalty and defense
uv run --extra dev python -m pytest tests/infra/test_check_scryfall.py -q

# Oracle text, keyword flags and the naming catalog
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --test conformance_tests)

# ID format and uniqueness, definition keys, reprints and booster pools
(cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards --test catalog scryfall:: -- --test-threads 2)
```

`managym/tests/fixtures/scryfall_exceptions.json` pins verified Scryfall
errors (or creator-set token overrides) by printing ID and field name. Check
mismatches against the printed card or token and creating card's Oracle text
and fix the definition first; add an exception only when Scryfall is
demonstrably wrong, citing that evidence in `reason`. Each entry pins both
values, and the checker fails if either changes, they agree, `reason` is
blank, or the printing leaves the catalog.

To check printing structure and fields against live or bulk data without
refreshing the snapshot, run the drift check. Repeated `--key` and `--set`
options select their union. Sets match catalog key prefixes, so `--set token`
selects tokens. With no filter the check includes unkeyed meld results.

```sh
uv run python managym/cards/tests/cards/check_scryfall.py \
  --key tdm.disruptive_stormbrood --key token.jace
uv run python managym/cards/tests/cards/check_scryfall.py \
  --bulk .cache/scryfall/default-cards.jsonl.gz --set tla
```

The command reports the definition, face, field and values for mismatches.
Any problem, including an unknown filter or missing printing, gives exit status 1.

## Booster collation

Checked-in per-set Play and Draft Booster tables live under
`managym/cards/src/collation/<set>.json` and back
`managym.format.BoosterCollation` ([Opening booster packs](../../../../docs/deck-building.md#opening-booster-packs)).
Each file stores booster-scoped card metadata (`oracle_id`, booster-printing
rarity, colors, `is_basic`, `is_land`) and exactly two booster definitions,
`paper` and `arena` (`arena: "paper"` when the two collapse identically). Card
admission joins `oracle_id -> key` through `managym/cards/src/oracle_ids.tsv`,
so incremental card-batch PRs never churn `<set>.json` when newly authored cards
are admitted via `refresh_printings.py`. Collated set codes are omitted from
`managym/cards/src/boosters.tsv`; the engine reads their booster membership
directly from `<set>.json`.

Rebuild a collation from the pinned MTGJSON v5 snapshot:

```sh
uv run python scripts/cards/refresh_collation.py --set tla
```

The generator checks each download's `meta.version` against `MTGJSON_VERSION`
before caching it under `.cache/mtgjson/<version>/`. Each generated set records
its source version, date, and file hashes. If the live snapshot has changed,
supply the pinned files or bump the pin before regenerating.

When Arena observations or publisher evidence disagree with MTGJSON, cite the
evidence beside the `(set, "paper" | "arena", sheet)` entry in `OVERRIDES`.
The generator rejects unknown set codes, unknown options, and unmatched sheets.

- `balance_colors` enables or disables color balancing in the native sampler.
- `rarity_weights` sets the relative totals for `common`, `uncommon`, and
  `rare_or_mythic` before printings merge by Oracle ID. Printings within each
  bucket retain their relative weights.

Compare 100,000 opened Arena packs per set (adjust with `--packs`) against
the frozen 10,000-pack 17Lands sample (`validate_collation.py` discovers sets
from `managym/cards/src/collation/*.json`):

```sh
uv run python scripts/cards/validate_collation.py --table --set tla --set fra
```

The table reports rarity mix, mythic rate, basics, lands, bonus cards, and
five-color common coverage. Offline tests also compare common card rates by
color count. A column can reach `|z|` between 2 and 3 through sampling variance.
Check a larger 17Lands sample before adjusting a weight. Use `--refresh` to
cache the source under `.cache/17lands/` and rebuild the histograms and per-card
counts in `tests/fixtures/collation/17lands_p1p1_sample.json`.

Run the offline collation guards (no network required) from the repository root
after rebuilding the native extension:

```sh
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 -p managym-cards --test catalog scryfall:: -p managym-engine --lib format::collation)
uv run --extra dev pytest tests/training/test_pack_collation.py -q
```

## Effect vocabulary checks

On the default content pack, debug builds check every stream leaving
`TokenWriter::into_rules_tokens` against the program-token vocabulary
(`catalog_tokens()` ∪ `runtime_tokens()`).
A failure panics with each missing `(kind, 0x…)` pair, covering live effects,
suspended frames and last-known characteristics. The exact admission rules
are in the [engine guide](../../../../docs/engine.md#program-token-vocabulary).

- For an engine enum serialized by a runtime projection, list one constructor
  per variant in `witnesses!` in `managym/src/agent/record_vocabulary.rs`. For
  example, `Number(1)` registers both `EntryChoice::Number` and its closing
  token. List variants handled outside the serializer under `omit`. The
  compiler checks coverage. For a struct, supply a complete literal and
  populate the optional fields that the projection can emit.
- For a new label written by `Projection`, add the string to `EXECUTION_TEXT`
  in `managym/src/agent/effect_execution.rs`. The debug writer checks this
  list on every field.
- For an `Effect` variant, extend `effect_witnesses` and its exhaustive map in
  `observability.rs`. The test reports missing keys with their serialization
  path. Register runtime-only variant, closing and field names in
  `record_vocabulary.rs`.

Use catalog values for incidental witness data. Project storage IDs as
viewer-visible references or clear them before serialization.

Run the engine vocabulary and card observability checks from `managym/`.

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -p managym-cards --lib --test observability -E 'test(record_vocabulary) | test(effect_execution) | test(observability::every_effect_variant_reaches_the_learning_tokens)'
```

After [rebuilding the native extension](../../../AGENTS.md#rust-commands-and-bindings),
run the Python admission and checkpoint-compatibility checks from the
repository root:

```sh
uv run --extra dev python -m pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q
```
