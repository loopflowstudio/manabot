MTG-705 — `75884cd375` fixed the ward payment and verified Smaug’s Treasure provenance. Next, measure Bolg’s sacrifice-candidate scan against all 28 outcomes in the [HOB plan](../../scratch/plan.md#profile-backed-optimization-slices).

# MTG-736: Register EntryChoice::Number and enforce exhaustive runtime program vocabulary checks

## User-visible outcome

v11 catalog policies prepare and train on games containing `By Invitation Only`,
`Necrodominance`, and every other runtime-projected suspension without failing
with `ValueError: policy received a program token outside the vocabulary`.
Adding a new variant to any runtime-serialized enum or a new field to any
runtime-serialized struct fails `cargo test` at compile time until it is
explicitly registered or handled in the exhaustive witness suite, preventing
silent drift between `managym` rules types and `managym.runtime_tokens()`.

**Done when:**
- A suspended `By Invitation Only` resolution after choosing a number (and
  `Necrodominance` at its life-payment choice and when suspended on a post-choice
  draw replacement) passes debug `Observation::new(&game, [])`,
  `InputRows::read(...)`, `missing_program_tokens(&frame.effect_execution) == ∅`,
  and Python v11 policy preparation without error.
- `managym.runtime_tokens()` includes `(3, "EntryChoice::Number", 0x08c00736)`,
  `(1, "/EntryChoice::Number", 0x6317e6a4)`, `(6, "cycling", 0x7e695746)`, and every
  resolving `CostComponent` variant and field emitted by `Decision::Payment`.
- Every audited runtime-serialized engine-crate enum and struct is registered
  from one constructor per witnessed variant in
  `managym/src/agent/record_vocabulary.rs`: the macro expands to an exhaustive
  match with no wildcard arms, and `register_runtime_tokens` serializes the
  witness values instead of reading typed name lists. Struct witnesses are
  complete literals with no `..Default::default()`. A new variant or field
  fails to compile until its witness exists, and no further string is needed.
  (Revised by concept review 1, choice 1a.)
- Debug Rust suites (`record_vocabulary`, `effect_execution`, `vow`, `mh3`,
  `observability`), `scripts/public_api.py check`, and Python tests
  (`tests/model/test_effect_vocabulary.py`, `tests/model/test_admission.py`,
  `tests/model/test_pinned_pilot.py`) all pass after an atomic extension rebuild.

## Demo & acceptance check

1. Debug Rust exhaustive vocabulary & card observation regressions:
   ```sh
   CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 -p managym-engine -E 'test(record_vocabulary) | test(effect_execution)'
   CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 -p managym-cards --test vow --test m --test observability -E 'test(by_invitation_only) | test(necrodominance) | test(every_effect_variant_reaches_the_learning_tokens)'
   ```
   Expected: all tests pass in debug with `TokenWriter::into_rules_tokens` debug
   assertions active; `by_invitation_only` verifies `EntryChoice::Number` tokens
   appear in `frame.effect_execution` and `missing_program_tokens` is empty.

2. Native extension rebuild + Python v11 policy admission & live preparation:
   ```sh
   (cd managym && uv run --project .. --extra play maturin build --profile dev -i ../.venv/bin/python -m Cargo.toml -o target/wheels)
   # atomically install matching _managym.cpython-313-darwin.so into managym/
   uv run --no-sync python scripts/public_api.py check
   uv run --no-sync python -m pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q
   ```
   Expected: `public_api.py check` passes; `test_effect_vocabulary.py` admits
   `(1, 0x6317e6a4)` and `(3, 0x08c00736)` AND prepares a live suspended
   `By Invitation Only` observation through v11 `ActorCritic`; `test_pinned_pilot.py`
   reproduces the recorded pilot unchanged.

## Source of truth

- `managym/src/agent/record_vocabulary.rs`:
  - `register_runtime_tokens` registers runtime-only symbols into `VOCABULARY.runtime`,
    exposed to Python as `managym.runtime_tokens()`.
  - `PROGRAM_VOCABULARY` is the union of `catalog_tokens(default_content_pack())`
    and `VOCABULARY.runtime`.
  - `missing_program_tokens` checks any token stream against `PROGRAM_VOCABULARY`
    (ignoring numeric `Integer`/`Boolean` literals).
- `managym/src/agent/effect_execution.rs`:
  - `EXECUTION_TEXT` is the single list of text field/value labels written by
    `Projection`; `register_runtime_tokens` imports it directly.
- `managym/src/cards/tokens.rs`:
  - `TokenWriter::into_rules_tokens` enforces `missing_program_tokens(&self.tokens).is_empty()`
    via `debug_assert!` on the default content pack.

## Audit findings (all runtime `rules_tokens` / `TokenWriter` call sites)

Every production runtime token emitter in `managym/src/` was audited (excluding
`scene/`, which uses `rules_tokens_unchecked` with its own vocabulary):

1. **`managym/src/agent/effect_execution.rs`** (`Projection`, `characteristic_values`,
   `copiable_values`):
   - **Missing (MTG-736 production crash):** `EntryChoice::Number(u32)`
     (`managym/state/src/permanent.rs:264`), serialized at lines 771, 1174, 1875.
     `record_vocabulary.rs:358-361` omitted `"Number"`, causing missing keys
     `(1, 0x6317e6a4)` (`Structure("/EntryChoice::Number")`) and
     `(3, 0x08c00736)` (`Variant("EntryChoice::Number")`).
   - **Missing (new audit finding):** `"cycling"` written at line 832
     (`FrameCompletion::Activated { cycling: true, .. }`) is absent from
     `EXECUTION_TEXT` (lines 130–344). Any cycling activation that suspends
     during payment panics on `debug_assert!(EXECUTION_TEXT.contains(&name))` in
     debug and fails v11 admission in release.
   - **Missing (new audit finding):** `Decision::Payment(progress)` (line 2123)
     serializes `progress.owed: Vec<CostComponent>`, populated by
     `CostComponent::resolving(cost)` (`managym/src/flow/payment.rs:291-363`).
     `record_vocabulary.rs:317-328` omits seven resolving variants produced by
     `CostComponent::resolving`:
     - `CostComponent::Forage { exiled }` (also missing `Field("exiled")`)
     - `CostComponent::ExileFromGraveyard { predicate, remaining }`
     - `CostComponent::Reveal(Box<CardPredicate>)`
     - `CostComponent::Tap(TapCost, Toward)`
     - `CostComponent::TapPower { power, toward, selected }` (`power` and `toward`
       are in `catalog_tokens()` via `PaymentCost::TapPower`; `selected` is
       skipped when empty)
     - `CostComponent::AddCounters(CounterKind, u16)`
     - `CostComponent::Source(How)`
     The remaining six `CostComponent` variants (`ExileFromHand`, `TapPays`,
     `RemoveSourceCounters`, `Loyalty`, `ExileGrantor`, `TapGrantor`) are
     announced-only (`PendingChoice::Pay`, where `project_pending_payment` does
     not serialize `payment.owed`; `TapPays`/`ExileGrantor`/`TapGrantor` also
     hold raw `ObjectId`s).
   - **Verified clean:** `EffectFrame.selected_from` is `Option<Arc<ZoneSelection>>`
     (not `SelectionDomain`, which is never serialized); `CastChoices` always
     clears `route: None` before serializing; `EventBinding::Moved` and
     `EventBinding::Exploit` are projected structurally without serializing
     their enum variants; `EventBinding::Countered` and `EventBinding::ExileLinked`
     clear their `ObjectId` fields to `None` before serializing; `GameEvent` in
     `FrameCompletion::Event` is restricted to the 4 operation completion events
     (`Scried`, `Proliferated`, `Surveilled`, `LibrarySearched`).
2. **`managym/src/agent/continuation.rs`** (lines 296, 725):
   - Serializes `&[Effect]` (exhaustively guarded by `observability.rs`) and
     `&CardPredicate` (for `DelayedTriggerEvent::TappedForMana`).
3. **`managym/src/agent/observation.rs`** (lines 760, 800, 823, 1670, 3042):
   - Serializes `ObjectSelector::NextSpellYouCast`, `StateBasedAction`, 9
     `Modification` variants in `ContinuousEffectData::of_modification`,
     `Mana::of_class(class, amounts)` (`Mana`, `ManaClass`, `ManaExpiry`,
     `ManaRestriction`, `SpendPredicate`, `SpendEffect`), and `PaymentCost` in
     `ward_program`. All currently in `catalog_tokens()` ∪ `runtime_tokens()`;
     exhaustive witnesses will lock them down.
4. **`managym/src/agent/observation_encoder.rs`** (lines 1297, 1312):
   - Serializes `PlayGrantTerms` (including `PlayGrantExtension` in
     `managym/src/agent/play_grant.rs`) and `(bool, CardType)`. `CardType::Kindred`
     is already registered via `SourceQuality::ALL` (`record_vocabulary.rs:170-174`).

### Compatibility & risk checks (verified)

- **`token_renames.rs`:** None of the added tokens (`EntryChoice::Number`,
  `"cycling"`, the 7 `CostComponent` variants, `Field("exiled")`) appear as
  retired entries in `managym/src/cards/token_renames.rs`.
- **Stored checkpoints & `test_pinned_pilot.py`:** Fresh models append
  `runtime_tokens()` rows after `catalog_tokens()`; stored checkpoints bind by
  saved `(kind, value)` key. Purely additive entries preserve all existing token
  hashes and checkpoint bindings. Existing entries (including historical
  `EventBinding::SacrificedBy` and older `EXECUTION_TEXT` strings) stay intact.
- **Public API:** No published Python or Rust signature changes; `ManaSpent`
  (`effect_execution.rs`) and `PlayGrantExtension` (`play_grant.rs`) become
  `pub(crate)` (internal only).
- **Engine Budget:** `register_runtime_tokens` executes once inside
  `LazyLock<Vocabulary>`. Hot-path stepping, search, and digests are untouched.

## Design choices (for review)

- **Registration is derived from witnesses (concept review Q1 → 1a, taken
  headless, for ship-review).** Each listed constructor names an arm of a
  type-qualified exhaustive match and supplies the value passed to the token
  writer. A variant outside this serializer appears by name under `omit`.
  The writer collects names during vocabulary initialization. The ordinary
  projection writer uses a zero-sized sink. Explicit names cover historical
  keys and the runtime-only `Effect` cases guarded by the cards crate.
- **Runtime vocabulary grows by incidental names inside witnesses** (a
  predicate field, a subtype). Python skips keys the catalog already has; fresh
  models gain a few rows; stored checkpoints and the pinned pilot bind as
  before because every existing key survives.
- **Clear object ids at the `Decision::Payment` write (concept review Q2 →
  2a).** `CostComponent::TapPower.selected` and `RemoveCounters.choosing_from`
  serialize raw `ObjectId` slots inside `progress.owed`
  (`effect_execution.rs:2122`). Project them as joins
  (`out.object_ids(...)`, as the announced path does at line 1609) or clear
  them before writing, as `EventBinding::Countered`/`ExileLinked` already are.
  `choosing_from` is set mid-payment (`flow/payment.rs:914`), so this is
  reachable, not only hypothetical. Witnesses then carry no id fields.
- **Unknown tokens stay fatal (Q3 → 3a).** The guard is the fix.
- **Register all 7 resolving `CostComponent` variants + `Field("exiled")`**
  (review agrees under either design).
- **`ManaSpent` and `PlayGrantExtension` become `pub(crate)`** (review agrees;
  needed for complete struct-literal witnesses).

## Affected surfaces and consumers

- `managym/cards/tests/cards/README.md`: updated `Effect vocabulary checks`
  contributor guide for witness-derived runtime vocabulary registration,
  `EXECUTION_TEXT` labels, and the engine/cards/Python verification commands.
- `managym/src/agent/record_vocabulary.rs`: `register_runtime_tokens` additions
  and compiler-enforced exhaustive witness tests.
- `managym/src/agent/effect_execution.rs`: add `"cycling"` to `EXECUTION_TEXT`,
  make `ManaSpent` `pub(crate)`, add regression test covering `cycling: true`
  in `FrameCompletion::Activated`.
- `managym/src/agent/play_grant.rs`: make `PlayGrantExtension` and its fields
  `pub(crate)`.
- `managym/cards/tests/cards/vow.rs`: debug observation + `InputRows::read` +
  `missing_program_tokens` regression for `By Invitation Only` at both
  `ChooseEntryValue` and the suspended post-`ChooseValue` sacrifice decision.
- `managym/cards/tests/cards/mh3.rs`: debug observation + `InputRows::read` +
  `missing_program_tokens` regression for `Necrodominance` at `ChooseEntryValue`
  and while choosing between Bard's and Eruth's draw replacements after
  paying life.
- `tests/model/test_effect_vocabulary.py`: incident-key regression for
  `(1, 0x6317e6a4)` and `(3, 0x08c00736)` plus live end-to-end v11 policy
  preparation on a suspended `By Invitation Only` game.
- Downstream consumers (unchanged code, verified compatible):
  - `manabot/policy/catalog.py` (reads `managym.runtime_tokens()`)
  - `manabot/scene/input.py` (also unions `managym.runtime_tokens()`)
  - `tests/model/test_pinned_pilot.py` and `tests/model/test_admission.py`.

## Absent and error states

- Debug Rust build with an unregistered runtime token: `TokenWriter::into_rules_tokens`
  panics naming the exact missing `(kind, 0x...)` keys.
- Debug Rust build with an unregistered `Projection` label: `Projection::field_name`
  panics naming the unregistered field string.
- Rust `cargo test` after adding a variant or field to a covered runtime type:
  fails to compile at the exhaustive `match` or struct literal in
  `record_vocabulary.rs`.
- Python policy admission with a missing token: raises `ValueError` with
  `policy received a program token outside the vocabulary; missing keys: ...`.

## Operational boundary

- Zero runtime latency or memory regression on `bench_search` / `bench_steps`
  (adding ~17 entries to the one-time `LazyLock<Vocabulary>`).
- Local Rust checks run with `CARGO_BUILD_JOBS=2` and `--test-threads 2`.
- No full-size self-play or training runs on the development laptop; v11 policy
  preparation is verified with small test fixtures in `tests/model/`.

## Exclusions

- Removing historical/unused tokens from `register_runtime_tokens` or
  `EXECUTION_TEXT` (would require `token_renames.rs` entries and checkpoint
  retirement review).
- Changing `Scene` vocabulary admission (`managym/src/scene/` uses
  `rules_tokens_unchecked` intentionally).
- Refactoring `CostComponent` to split announced vs. resolving components or
  changing any serialized wire format.

## What goes

- The typed per-type string lists in `register_runtime_tokens` for every type
  with a witness, and the non-exhaustive
  `runtime_only_programs_have_catalog_tokens` value list it is checked by.
  Only the no-live-type name list stays.

## Concept review 3 (`3afb729638`)

Verdict: nothing to change. All four review-2 targets hold: a stale omit name
fails to compile (`#[deny(unused_variables, unreachable_patterns)]` on the
witness match), `GameEvent` is four plain `register_rules` values,
`register_retained_tokens` holds only keys nothing writes, and the
`runtime_tokens()` set is unchanged (3,195 triples, pass 3). Review-2 choices
1a/2a/3a landed as recommended in `840219e10f`; they remain reversible choices
for ship-review.

## Review targets

None open. Ship-review owns the headless design choices above (1a witnesses,
2a payment joins, 3a fatal unknown tokens, review-2 1a/2a/3a, review-3 1a).

## Deferred findings

- **Marker trait tying `Projection::field` call sites to witnessed types**
  (review note). Drop: which types are covered stays an audit backed by the
  debug check in `into_rules_tokens` plus card tests; not worth its weight here.
- **Release runs count unknown tokens against an unknown row instead of
  stopping** (review Q3). Drop: kept fatal (3a).
- **Five runtime-only `Effect` names typed as strings in
  `register_runtime_tokens`** (review 3 Q1 → 1a). Drop: the cards crate's
  `every_effect_variant_reaches_the_learning_tokens` already guards every
  `Effect` variant exhaustively; engine-crate values would duplicate the cards
  crate's examples. Revisit if the list grows or `Effect` witnesses move into
  the engine crate.
- **Skipped-value field in a witness registers nothing; missing keys print as
  hex only** (review 3 notes). Drop: the debug `into_rules_tokens` check is the
  backstop, and the compile error now arrives first.

## Passes

- Pass 1 `3c3af5ad48`: witness-derived registration, viewer-safe payment
  joins, debug By Invitation Only / Necrodominance regressions (35 nextest
  checks passed).
- Pass 2 `c540360ab0`: live By Invitation Only sacrifice prepares through a
  v11 catalog policy; 16 effect-vocabulary, 8 admission/pinned-pilot/record
  tests and `public_api.py check` passed. Broad card selection and full record
  coverage sweep deferred to CI.
- Pass 3 `840219e10f` (base `04c32ac55a`): rejected stale omit bindings,
  registered the four projected completion events directly, and grouped live
  `Effect` keys with their fields. The temporary stale `ExileFromHand` edit
  failed compilation with unused-variable and unreachable-pattern errors.
  The focused nextest selection passed 22 tests in 204.1 seconds including the
  temporary comparison, which matched all 3,195 sorted `runtime_tokens()`
  triples. Both temporary edits were reverted. The diff verifier passed 101
  card observability tests, 60 engine tests, a dev extension rebuild and 62
  Python tests in 750.958 seconds. The public API check passed in 18.3 seconds.
  The edited file passed rustfmt. The workspace format check reported a
  pre-existing difference in `snapshot.rs`.

## Compress verification

Commit `61bf2c1d3c` derives each match arm from the constructor used for
registration. Rust compiler probes rejected an uncovered variant, a stale
omission, a duplicate and an incomplete struct variant. The combined debug
run passed 29 repository tests and a temporary comparison of all 3,195
ordered runtime token triples against the pre-pass extension. The two card
regressions share the frame admission check. The card crate check and
rustfmt on the four changed Rust files also passed.

## Publication verification

Synced onto `aed6729703` and added witnesses for the draw, amass and play
permission types from main. The Necrodominance fixture now reaches a real
draw replacement choice between Bard and Eruth after paying life.
All 131 targeted debug Rust tests passed, including the card observability
suite, both incident cards, cycling, the payment joins and main's new draw,
amass and permission cases. The public API check passed.

The rebuilt debug extension exports all 471 explicit registrations from
the synced base. All surviving pre-sync keys keep their hashes. Main's
retirement table accounts for the nine superseded keys. A v11 catalog
policy prepared both Necrodominance decisions through the Python bindings.
All 22 effect vocabulary, policy admission and pinned pilot tests passed.

The publication sync onto `8dff6fcdab` kept the vocabulary code intact and
resolved six scratch conflicts. After rebuilding the debug extension for
main's Torch-only training change, the same 22 Python tests passed. Both
live Necrodominance decisions prepared again, all 471 explicit vocabulary
registrations were present, and the public API check passed.
