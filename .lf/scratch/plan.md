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
  `(1, "/EntryChoice::Number", 0x6317e6a4)` (hashes taken from `name_value`,
  not from this plan; the review could not recompute them), `(6, "cycling", ...)`, and every
  resolving `CostComponent` variant and field emitted by `Decision::Payment`.
- Every audited runtime-serialized engine-crate enum and struct is registered
  from one witness per variant (pattern => value) in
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
   CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test-threads 2 -p managym-cards --test vow --test mh3 --test observability -E 'test(by_invitation_only) | test(necrodominance) | test(every_effect_variant_reaches_the_learning_tokens)'
   ```
   Expected: all tests pass in debug with `TokenWriter::into_rules_tokens` debug
   assertions active; `by_invitation_only` verifies `EntryChoice::Number` tokens
   appear in `frame.effect_execution` and `missing_program_tokens` is empty.

2. Native extension rebuild + Python v11 policy admission & live preparation:
   ```sh
   (cd managym && uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels)
   # atomically install matching _managym.cpython-313-darwin.so into managym/
   uv run --no-sync python scripts/public_api.py check
   uv run --no-sync --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q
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
  headless, for ship-review).** A ~15-line `macro_rules!` takes
  `Pattern => value` pairs per type, expands to an exhaustive no-wildcard match
  plus a `Vec` of values, and asserts each value matches its own pattern.
  `register_runtime_tokens` writes each witness through a name-reporting path
  of the token writer (the four name sites, e.g. `TokenWriter::variant` at
  `managym/src/cards/tokens.rs:428`) used once inside the `LazyLock`; the hot
  push path is untouched. Variants never written at runtime say so in their
  arm (`ExileFromHand => never written`). A short explicit list remains for
  names with no live type (`EventBinding::SacrificedBy`, older
  `EXECUTION_TEXT` strings, single-variant supplements like
  `LoyaltyCost::MinusX`, `DayNight::Day`). `Effect` keeps its hand list (its
  witnesses live in the cards crate). Passed over: 1b (typed lists + macro
  test witnesses; correct but two things to keep in step) and schemars
  derivation (no rules type derives `JsonSchema`; would duplicate the writer's
  serializer conventions). Fallback if the reporting writer is not clean
  without touching the hot path: 1b.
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
  and at a suspended post-`ChooseValue` `OrderReplacement` decision (using
  `Sakashima of a Thousand Faces` + two `Eruth, Tormented Prophet` draw
  replacements).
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

## Review targets

The next concept review passes when:

1. Adding a variant to `EntryChoice` (or any witnessed type) fails to compile
   at its witness macro, and adding the witness arm alone makes
   `runtime_tokens()` include the new variant's names — no string list edit.
2. A witness value that does not match its own pattern fails a test.
3. `register_runtime_tokens` contains hand-typed names only for entries with
   no live type; `rg '"Number"' managym/src/agent/record_vocabulary.rs`
   finds no typed `EntryChoice` list.
4. A suspended payment whose `owed` holds `TapPower { selected: [..] }` or
   `RemoveCounters { choosing_from: Some(..) }` writes no raw slot number and
   no unregistered `selected`/`choosing_from` field (debug
   `into_rules_tokens` passes; ids appear as joins or not at all).
5. The By Invitation Only and Necrodominance debug observation regressions
   and the Python live v11 preparation regression pass; every pre-existing
   `runtime_tokens()` key is still present (compare against `main`'s list).

## Deferred findings

- **Marker trait tying `Projection::field` call sites to witnessed types**
  (review note). Drop: which types are covered stays an audit backed by the
  debug check in `into_rules_tokens` plus card tests; not worth its weight here.
- **Release runs count unknown tokens against an unknown row instead of
  stopping** (review Q3). Drop: kept fatal (3a).

## Passes

### Pass 1 — Witness-derived registration, incident fixes, Rust regressions

1. Write the `Pattern => value` witness macro in `record_vocabulary.rs` and a
   name-reporting path on the token writer used only in registration.
2. Convert every audited engine-crate type (list in the audit above: core
   brief list, `EntryChoiceKind`, `CardType`, `StateBasedAction`,
   `ManaRestriction`, `SpendEffect`, `PaymentCost`, `CopyException`,
   `ReplacementEffect`, `LinkedGrant`, `CreatureTypes`, the 9 serialized
   `Modification` variants, the 4 `GameEvent` completions, and structs
   `CastChoices`, `CounterProvenance`, `ManaSpent`, `PlayGrantExtension`,
   `ZoneSelection`, `HybridAnnouncement`, `Help`, `EffectiveTrigger`,
   `ManaClass`/`Mana`) to witnesses, including `EntryChoice::Number` and the 7
   resolving `CostComponent` variants; delete their typed lists. Keep the
   no-live-type list.
3. Add `"cycling"` to `EXECUTION_TEXT`; `pub(crate)` on `ManaSpent` and
   `PlayGrantExtension`.
4. Project `selected`/`choosing_from` in `Decision::Payment` as joins (or
   clear them) and add a debug test reaching a mid-payment `RemoveCounters`
   or `TapPower` with ids set.
5. Tests: witness-matches-pattern test; a key-superset test against the
   previous key set (every old key survives); `cycling: true` projection
   test; By Invitation Only (vow.rs) and Necrodominance (mh3.rs) debug
   observation + `InputRows::read` + `missing_program_tokens` regressions as
   specified in "Affected surfaces".
6. Verify in debug: `cargo fmt --check`, `cargo check -p managym --features
   python`, nextest on `record_vocabulary`, `effect_execution`,
   `token_renames`, and cards `vow`, `mh3`, `observability`.

Teaches: whether the name-reporting writer stays off the hot path cleanly
(else fall back to 1b) and how many incidental keys the witnesses add.

### Pass 2 — Rebuild, Python regressions, final validation

1. Atomic `maturin build --release` and `.so` install.
2. `tests/model/test_effect_vocabulary.py`: incident-key regression for the
   two `EntryChoice::Number` keys (values from `name_value`) and live v11
   preparation on a suspended By Invitation Only game.
3. `scripts/public_api.py check`; pytest `test_effect_vocabulary.py`,
   `test_admission.py`, `test_pinned_pilot.py`; `scripts/verify_plan.py plan`.
