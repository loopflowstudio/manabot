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

When a set has a main-booster list, its `--missing` section adds cards
such as Cori-Steel Cutter that are in boosters after a Standard ban. Cards
shared by the set list and booster list appear once. Use
`--set tdm-boosters --missing` to see all missing main-booster cards directly.

Omit `--missing` to inspect one set's offline counts and its problems list
(including admitted cards that have no test in their set file):

```sh
uv run python scripts/cards/coverage.py report --set fdn
```

Add `--members` to see each identity's Oracle ID, owner, definition key,
test witness status and verification. For an authored set outside the target
lists, such as `lea`, `report --set lea` gives admission and test gaps.

For a full release audit — separating Standard from Limited main boosters,
Special Guests (`spg`) and bonus sheets, checking for gaps in the Standard
lists, and reporting Arena buckets — download [Scryfall Default Cards](https://scryfall.com/docs/api/bulk-data)
into gitignored `.cache/scryfall/default-cards.jsonl.gz` with `curl` and pass
`--bulk`:

```sh
uv run python scripts/cards/coverage.py report \
  --bulk .cache/scryfall/default-cards.jsonl.gz \
  --set fdn --set fra --set fin --set hob --set vow
```

```text
## fdn — Foundations

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | fdn | 512 | 139 | 373 | 512 | 512 | 484 | 0 |
| Limited (main) | fdn-boosters | 271 | 135 | 136 | 271 | 271 | 258 | 0 |
| Limited (Special Guests) | fdn-spg | 10 | 0 | 10 | 10 | 10 | 10 | 0 |

## fra — Reality Fracture

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | fra | 280 | 268 | 12 | 280 | 280 | 274 | 0 |
| Limited (main) | fra-boosters | 280 | 268 | 12 | 280 | 280 | 274 | 0 |
| Limited (Special Guests) | fra-spg | 10 | 0 | 10 | 10 | 10 | 10 | 0 |

## fin — Final Fantasy

| Scope | List | Total | New | Reprinted | Admitted | Indexed | Verified | Missing |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Standard | fin | 305 | 300 | 5 | 8 | 8 | 5 | 297 |
| Limited (main) | fin-boosters | 294 | 289 | 5 | 8 | 8 | 5 | 286 |
| Limited (bonus sheet) | fin-fca | 64 | 0 | 64 | 7 | 7 | 6 | 57 |

## Ownership
…
## Arena buckets
…
## Problems
- admitted_untested: fdn.kaito_cunning_infiltrator (Kaito, Cunning Infiltrator) — no literal in fdn.rs (also named in fra.rs)
- admitted_untested: hob.large_bear (Large Bear) — no literal in hob.rs
```

- **Admitted** means an eligible definition in `managym.content_pool("world")`.
- **Indexed** means present in `managym.set_cards([code])` (set rows) or
  `managym/cards/src/boosters.tsv` (Limited). For a collated set (one with
  `managym/cards/src/collation/<set>.json`), the collation is the Limited
  target: a `Limited (collation)` row reports unique cards, admitted, and
  missing, replacing the `booster_flags_unpopulated` placeholder. Uncollated
  sets without a committed main-booster list still show
  `booster_flags_unpopulated` beside their count, while their Special Guests
  and bonus sheets report separately.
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
  - `collation_target_mismatch: <set> — ...` — the union of a set's Scryfall
    `Limited (main)`, Special Guests, and bonus-sheet rows disagrees with its
    collation card set.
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
  and `arena`. Each set's main-booster list follows the set, then its Special
  Guests and bonus sheets in the order defined in `scripts/cards/limited_sheets.py`.
- `targets/<list>.tsv` (`oracle_id`, `copies`, `name`, sorted by
  `(name.casefold(), oracle_id)`): Oracle membership for each set, main-booster,
  sheet and cube list. `refresh` generates `<set>-boosters.tsv` when Scryfall
  has populated the set's booster flags or `WHOLE_SET_BOOSTERS` in
  `scripts/cards/limited_sheets.py` lists the set. Standard-banned cards can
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

For a new release, add its row to `targets.tsv` in delivery order. Add its
Special Guests and bonus sheets to `SHEETS` in `scripts/cards/limited_sheets.py`.
Run `refresh` to generate the membership files and commit them with the edits.
Run the same refresh after a printing update.
Pass `--cube <list>=<path>` to replace a cube's membership from a plain-text
export.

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
are admitted via `refresh_printings.py`.

Generate or rebuild collation files from the pinned MTGJSON v5 snapshot (fetched
via `curl` into gitignored `.cache/mtgjson/<MTGJSON_VERSION>/`, with
`meta.version`, `meta.date`, and per-file SHA-256 hashes recorded in each file's
`source` block):

```sh
uv run python scripts/cards/refresh_collation.py --set fdn --set tla --set fin
```

```text
fdn: 286/286 cards admitted
tla: 347/347 cards admitted
fin: 163/363 cards admitted
```

Because MTGJSON's v5 API URL is unversioned, `refresh_collation.py` checks each
downloaded payload's `meta.version` against `MTGJSON_VERSION` and fails if a
newer snapshot is live. Bump `MTGJSON_VERSION` deliberately before regenerating;
sets omitted from `--set` keep the version their recorded hashes came from.

Whenever 17Lands or publisher evidence disagrees with MTGJSON, record a named
`(set, "paper" | "arena", sheet)` entry in `OVERRIDES` in
`scripts/cards/refresh_collation.py` citing the measured evidence:

```python
OVERRIDES = {
    ("tla", "arena", "common"): {"balance_colors": True},
    ("tla", "arena", "wildcard"): {
        "rarity_weights": {"common": 42, "uncommon": 750, "rare_or_mythic": 208},
    },
}
```

Unknown override keys and entries matching no sheet fail the generator. Only two
keys are accepted:

- `balance_colors: bool` — written onto the sheet in `<set>.json` so the native
  sampler balances monocolor draws around the colors already drawn. The checked-in
  common sheets keep their colorless, monocolor, and multicolor card rates while
  covering all five colors when the draw has room.
- `rarity_weights: {"common": int, "uncommon": int, "rare_or_mythic": int}` —
  generator-time rescale applied to MTGJSON printing weights by each printing's
  own rarity bucket before printings collapse to Oracle IDs, preserving
  within-bucket relative weights and reducing weights by GCD without changing
  `<set>.json`'s schema (a printing whose rarity is in no bucket raises).

Validate Arena pack distributions against the frozen 10,000-pack 17Lands
unopened-pack fixture and print a Markdown comparison table (`common`,
`uncommon`, `rare`, `mythic`, `rare_or_mythic`, `mythic_rate`, `basic`, `land`,
`bonus`, and `five_color_commons`):

```sh
uv run python scripts/cards/validate_collation.py --table --set tla --set fra
```

`--packs` defaults to `100000`. The offline collation tests share this default
with the validator and also compare common-sheet card rates by color count.
Because the frozen fixture is a 10,000-pack draw, a true model scores roughly
N(0, 1) per column against it, and an occasional column can sit between
`|z| = 2` and `3` from fixture variance alone. Verify against a larger 17Lands
slice before adding an override, and never tune weights or seeds to the fixture.
Pass `--refresh` to fetch or update `.cache/17lands/` and rebuild
`tests/fixtures/collation/17lands_p1p1_sample.json` (histograms and per-card
appearance counts only, never raw packs).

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
