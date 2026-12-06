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

`managym/tests/fixtures/scryfall_cards.json` stores a printing-ID-keyed snapshot
of Scryfall's native printing records for every non-fixture catalog `card`,
`meld_result`, and printed `token` — including `id`, `set`, `layout`, and
`card_faces` (transform and modal backs, Adventure/Omen/Prepare insets, and
double-faced tokens). Rules fixtures, `back_face` rows (covered by their
front's `card_faces[1]`), emblems, and unprinted tokens (`scryfall_id: None`)
are excluded.

After adding or changing definitions, rebuild the
[native extension](../../../AGENTS.md#rust-commands-and-bindings) and refresh
the snapshot:

```sh
# Live batched refresh via Scryfall POST /cards/collection (default)
uv run python scripts/refresh_card_fixture.py

# Offline refresh using the Default Cards archive
uv run python scripts/refresh_card_fixture.py \
  --bulk .cache/scryfall/default-cards.jsonl.gz
```

```text
wrote managym/tests/fixtures/scryfall_cards.json (2145 printings)
```

Any unresolved printing ID is reported and exits with status 1.

### Offline CI verifiers

CI reads `scryfall_cards.json` with zero network calls; each verifier owns a
separate set of facts:

```sh
# Printing identity, face structure, shell fields, and stale-checked exceptions
uv run --extra dev python -m pytest tests/infra/test_check_scryfall.py -q

# Oracle text, keyword flags, and naming catalog across every face
(cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --test conformance_tests)

# Printing-ID format/uniqueness, keys, reprint tables, and booster pools
(cd managym && cargo test -p managym-cards --test catalog scryfall::)
```

- **`tests/infra/test_check_scryfall.py`** asserts that `scryfall_cards.json`
  keys match the catalog printings one-for-one (no missing or stale IDs) and
  runs `check_scryfall.problems()` across every catalog printing. It checks
  printing `id`, card `set`, and `layout`; pairs transform and modal backs;
  selects Adventure, Omen, and Prepare insets (deriving inset colors when
  absent on Scryfall); checks CR 111.4 token naming and double-faced token face
  selection; reports unsupported multi-face layouts; and compares `name`,
  `type_line`, `mana_cost` (including repeated pips and `{0}`), `colors`,
  `power`, `toughness` (including `*` and `N+*`), `loyalty`, and `defense` on
  every face.
- **`conformance_tests`** compares normalized `text_box` against `oracle_text`
  and per-face `keywords` for every non-fixture card, back face, meld result,
  inset face, and printed token, and verifies that the naming catalog matches
  non-token snapshot faces (plus the two retained fixture back faces).

Known shell-field discrepancies (such as upstream Scryfall omissions or
creator-sized `*/*` tokens whose base P/T is `0/0`) are pinned in
`managym/tests/fixtures/scryfall_exceptions.json`, keyed by printing UUID, then
field name, with `{"engine": …, "scryfall": …, "reason": …}`. An exception
suppresses a mismatch only while both engine and Scryfall still match the
pinned values and still disagree; if upstream Scryfall or the engine changes or
the printing leaves the catalog, the check fails with a stale-exception error
so the entry is removed.

### Drift check against live or bulk Scryfall

Run `check_scryfall.py` to run the same structure, shell-field, and exception
checks directly against live Scryfall or a fresh
[Scryfall Default Cards](https://scryfall.com/docs/api/bulk-data) archive
without rewriting `scryfall_cards.json`.

Check selected keys live (batched `POST /cards/collection`, up to 75 IDs per
request with 0.15 s between batches):

```sh
uv run python managym/cards/tests/cards/check_scryfall.py \
  --key tdm.disruptive_stormbrood --key msh.monica_rambeau \
  --key fin.esper_origins --key token.jace
```

```text
checked 4 definitions, 0 problems
```

Check a set or the whole catalog offline:

```sh
uv run python managym/cards/tests/cards/check_scryfall.py \
  --bulk .cache/scryfall/default-cards.jsonl.gz --set tla
```

Repeat `--key` and `--set` to check their union. Sets match the prefix before
the dot, so `--set token` selects token printings. Omit both filters to check
the whole catalog, including unkeyed meld results (reported by registry name).

Each mismatch names the definition, face when applicable, field, and both
values. Unknown keys and sets, missing printings, failed batches, and stale
exceptions count toward `checked <N> definitions, <M> problems` and exit with
status 1.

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

Generate or rebuild collation files from the pinned MTGJSON v5 snapshot (cached
under gitignored `.cache/mtgjson/<version>/` via `curl`, with SHA-256 hashes
recorded in each file's `source` block):

```sh
uv run python scripts/cards/refresh_collation.py --set fdn --set tla --set fin
```

```text
fdn: 286/286 admitted (paper: play, arena: play-arena)
tla: 347/347 admitted (paper: play, arena: play-arena)
fin: 163/363 admitted, 200 missing (paper: play, arena: play-arena)
```

Validate Arena pack distributions against 17Lands unopened-pack data and print a
Markdown comparison table (commons, uncommons, rares, mythics, mythic rate,
multi-rare rate, basics, lands, bonus-sheet rate, and five-color-commons share):

```sh
uv run python scripts/cards/validate_collation.py --table
```

Pass `--refresh` to fetch or update `.cache/17lands/` and rebuild the frozen
aggregate fixture `tests/fixtures/collation/17lands_p1p1_sample.json` (which
stores per-metric histograms and per-card appearance counts, never raw packs).
Whenever 17Lands disagrees with MTGJSON beyond tolerance (for example, five-color
common balance on Arena Play Boosters), record the change as a named entry in
`OVERRIDES` in `scripts/cards/refresh_collation.py` citing the measured metric.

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
