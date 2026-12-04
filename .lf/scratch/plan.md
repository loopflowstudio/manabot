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
  `(1, "/EntryChoice::Number", 0x6317e6a4)`, `(6, "cycling", ...)`, and every
  resolving `CostComponent` variant and field emitted by `Decision::Payment`.
- Every runtime-serialized enum and struct has a compiler-enforced exhaustive
  witness test in `managym/src/agent/record_vocabulary.rs` with no wildcard
  match arms and no `..Default::default()` struct fillers.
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

- **Register all 7 missing resolving `CostComponent` variants + `Field("exiled")`
  now** (made for review; alternative: register only variants currently used in
  `MayPay`/`Ward`/`EntryUnless::Pay` cards). Registering all variants emitted by
  `CostComponent::resolving` makes the exhaustive `CostComponent` and
  `PaymentCost` witnesses pass cleanly and prevents the next card that puts e.g.
  `Forage` or `Reveal` in a resolving cost from hitting the same training crash.
- **Make `ManaSpent` and `PlayGrantExtension` (and their fields) `pub(crate)`**
  (made for review; alternative: add `#[cfg(test)]` helper constructors). Direct
  `pub(crate)` struct-literal construction in `record_vocabulary::tests` without
  `..Default::default()` gives true compile-time field exhaustiveness with zero
  extra boilerplate.
- **Exhaustive enum witnesses use a no-wildcard `match` + variant-count / unique-tag
  verification, matching struct variants without `..`** (made for review;
  alternative: a proc/declarative macro). Plain `match` arms without wildcards
  or `..` match the existing idiom in `observability.rs`, catch both new enum
  variants AND new fields on struct variants at compile time, and stay readable.

## Affected surfaces and consumers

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

- The non-exhaustive hand-written value list in
  `managym/src/agent/record_vocabulary.rs::tests::runtime_only_programs_have_catalog_tokens`
  is replaced in place by compiler-enforced exhaustive enum and struct witness
  checks. No production paths or fixtures are removed.

## Passes

### Pass 1 — Rust registrations, exhaustive compiler-enforced witnesses, and debug card observation regressions

1. **Register missing runtime tokens & execution label:**
   - In `managym/src/agent/record_vocabulary.rs` (`register_runtime_tokens`):
     - Add `"Number"` to `"EntryChoice"`.
     - Add `"Forage"`, `"ExileFromGraveyard"`, `"Reveal"`, `"Tap"`, `"TapPower"`,
       `"AddCounters"`, `"Source"` to `"CostComponent"`.
     - Add `"exiled"` to the runtime `Field` list.
   - In `managym/src/agent/effect_execution.rs`:
     - Add `"cycling"` to `EXECUTION_TEXT`.
     - Make `ManaSpent` and its fields `pub(crate)`.
   - In `managym/src/agent/play_grant.rs`:
     - Make `PlayGrantExtension` and its fields `pub(crate)`.
2. **Replace non-exhaustive runtime witness test with compiler-enforced exhaustive witnesses** in `managym/src/agent/record_vocabulary.rs::tests`:
   - Enums with exhaustive `match` (no wildcards, no `..` on struct variants)
     and witness-set completeness assertions:
     - Core brief list: `EntryChoice`, `EventBinding`, `SpellProfile`,
       `LibraryEnd`, `ManaExpiry`, `SpendPredicate`, `CostComponent`, `How`,
       `Toward`, `EventCause`, `Bending`, `DamageTransform`, `ZoneType`.
     - Additional audited runtime enums: `EntryChoiceKind`, `CardType`,
       `StateBasedAction`, `ManaRestriction`, `SpendEffect`, `PaymentCost`
       (checked both directly as `ward_program` and via `CostComponent::resolving`),
       `CopyException`, `ReplacementEffect`, `LinkedGrant`, `CreatureTypes`,
       and the 9 `Modification` variants serialized in
       `ContinuousEffectData::of_modification`.
     - Retained `GameEvent` completion variants (`Scried`, `Proliferated`,
       `Surveilled`, `LibrarySearched`).
   - Structs constructed as complete literals without `..Default::default()`
     and with all `skip_serializing_if` fields active so every field name is
     serialized and checked:
     - `CastChoices`, `CounterProvenance`, `ManaSpent`, `PlayGrantExtension`,
       `ZoneSelection`, `HybridAnnouncement`, `Help`, `EffectiveTrigger`,
       `ManaClass` / `Mana`.
3. **Add debug observation regression tests:**
   - `managym/src/agent/effect_execution.rs`: test `FrameCompletion::Activated`
     with `cycling: true` through `Projection::finish` (triggers `EXECUTION_TEXT`
     assert and `into_rules_tokens`).
   - `managym/cards/tests/cards/vow.rs`: test `By Invitation Only` calling
     `Observation::new(s.game(), [])` + `InputRows::read(&obs, &ObservationEncoderConfig::default()).unwrap()`
     at both the `ChooseEntryValue` decision and the suspended post-`ChooseValue`
     creature-sacrifice decision; assert `missing_program_tokens` is empty and
     that `EntryChoice::Number` variant + closing structure tokens are present
     in `frame.effect_execution`.
   - `managym/cards/tests/cards/mh3.rs`: test `Necrodominance` calling
     `Observation::new` + `InputRows::read` at `ChooseEntryValue` (`LifeToPay`)
     and at a suspended post-`ChooseValue` `OrderReplacement` draw decision
     (with `Sakashima of a Thousand Faces` + two `Eruth, Tormented Prophet`s),
     asserting `missing_program_tokens` is empty and `EntryChoice::Number`
     tokens are emitted.
4. **Verify Pass 1 in debug:**
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `cargo check --manifest-path managym/Cargo.toml -p managym --features python`
   - Debug nextest runs on `managym-engine` (`record_vocabulary`,
     `effect_execution`, `token_renames`) and `managym-cards` (`vow`, `mh3`,
     `observability`).

### Pass 2 — Rebuild native extension, add Python v11 admission/preparation regressions, and verify full diff

1. **Rebuild native extension atomically** from `managym/` via `maturin build --release`
   and install the matching `cp313` `.so` into `managym/` via temp-file rename.
2. **Add Python regressions in `tests/model/test_effect_vocabulary.py`:**
   - Incident-key regression for `[(1, 0x6317e6a4), (3, 0x08c00736)]` verifying
     both have distinct admitted embedding rows and that dropping either from
     `managym.runtime_tokens()` raises the exact `missing keys` `ValueError`.
   - Live end-to-end v11 preparation regression using `managym.Env` scenario
     helpers to cast and resolve `By Invitation Only`, choose `2` with 3 Gray
     Ogres on board, encode the suspended observation via
     `encode_observation_batch`, and run v11 policy preparation + forward
     without error.
3. **Final validation:**
   - `uv run --no-sync python scripts/public_api.py check`
   - `uv run --no-sync --extra dev pytest tests/model/test_effect_vocabulary.py tests/model/test_admission.py tests/model/test_pinned_pilot.py -q`
   - `uv run --no-sync python scripts/verify_plan.py plan` (confirm every
     required check for the diff is covered and passing).
