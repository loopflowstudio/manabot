# MTG-624: Make `CardPredicate` source-relative checks require a source, and negations composable

## User-visible outcome

Card and engine authors get a smaller, bug-proof `CardPredicate`:

- **Every evaluation names who asks.** Source-relative checks (`Namesake`, `ChosenColor`, `ChosenSubtype`, `ChosenName`, and later MTG-578's `ExiledWithSourceName`) are one `SourceRelation` enum held as `source_relation: Option<SourceRelation>` on `CardPredicate`. Each engine verb (one per candidate kind) takes an `Asker` (`Source`, `Entering`, `Frame`, `SourceNotKept`, `Rules`), so no call site can omit the question of where its source is. `SourceNotKept` sites are exactly the slots `managym/cards/tests/cards/definitions.rs` denies. `CardPredicate::source_available` makes a missing source safe on every path: debug panic, release fails the whole predicate.
- **One composable negation.** The six mirrored negation fields (`not_flying`, `not_subtypes`, `not_card_types`, `nonbasic`, `nonlegendary`, and `token: Option<bool>`) are replaced by positive `token: bool` plus `none_of: Vec<CardPredicate>` (the exact dual of `any_of: Vec<CardPredicate>`). Any predicate atom or compound conjunction can now be negated and composed without adding new per-field mirrors.
- **Behavior is unchanged for every authored card.** Four latent bugs that no current card reaches are fixed on purpose, each with a directed test that fails on `main` (see Pass 1). Every authored card plays identically, Academy/text descriptions keep their idiomatic Magic wording (`nontoken`, `nonbasic`, `nonlegendary`, `nonland`, `noncreature`, `non-Angel`, `without flying`), released v11 checkpoints load via `managym/src/cards/token_renames.rs` and compute identical probabilities on the pinned pilot game, and Engine Budget stays within 10% with identical benchmark digests.

## Acceptance check

From the repository root, after rebuilding the native extension:

```bash
cargo fmt --manifest-path managym/Cargo.toml --all -- --check
cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings
cargo test --manifest-path managym/Cargo.toml
uv run --extra play maturin build --release -i .venv/bin/python -m managym/Cargo.toml -o managym/target/wheels
uv run --no-sync pytest tests/model/test_pinned_pilot.py tests/model/test_record_coverage.py tests/model/test_effect_vocabulary.py tests/model/test_checkpoint_binding.py
```

Expected result:

- All Rust debug tests pass (including `managym-state`, `managym-engine`, `managym-cards`, `definitions`, `conformance_tests`, and `semantic_conformance_tests`), including new `#[should_panic]` debug-assert tests proving a rules-verb evaluation of a `SourceRelation` fails fast even when nested in `any_of`/`none_of` or preceded by a short-circuiting field, a test pinning the release fallback (`none_of: [chosen_subtype]` with no source fails the whole predicate, never matches), and directed tests for the four latent bug fixes.
- `tests/model/test_pinned_pilot.py` replays all 109 decisions of `tests/fixtures/pinned_pilot/v11/game.json` with identical legal-offer digests and policy probabilities (within `1e-5`, zero rank changes) without re-recording the pinned pilot.
- Every seeded game in `conformance/semantic-kernel-w17-v6/` reproduces the exact same command count and terminal outcome as `evidence-fdn-special-guests.json`.
- Release `bench_steps` and `bench_search` reproduce the exact four decision/search digests in `managym/perf/baseline.json` within the 10% Engine Budget tolerance.

## Demo

Run the directed predicate contract tests and the card-set tests for the migrated source-relative and negated cards in debug mode:

```bash
cargo test --manifest-path managym/Cargo.toml -p managym-state predicate
cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards definitions
cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards valkyries_call
cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards tla::zhao_taps_nonbasic_lands_and_makes_them_mountains_once_he_conquers
```

The output shows:

- `managym-state` passing its `#[should_panic]` debug-assert tests for context-free `SourceRelation` evaluation alongside composable `none_of`/`any_of` tests.
- `definitions` passing the full-catalog audit confirming no authored card places `source_relation` in a slot evaluated without its source and rejecting a synthetic misplaced one.
- `Valkyrie's Call` (`none_of: [token, Angel]`) and `Zhao` (`none_of: [basic]`) passing unchanged.

## Source of truth

- `managym/state/src/predicate.rs` owns `CardPredicate`, `SourceRelation`, `PredicateSource<'a>`, `CardPredicate::reads_source`, `CardPredicate::reads_power`, `SourceRelation::matches`, `CardPredicate::matches_source_relation`, and `CardPredicate::matches_printing_with_source`.
- `managym/src/flow/statics.rs` owns `Asker` and the evaluating verbs (one per candidate kind, each taking an `Asker`) and the one `object_predicate_source` builder.
- `managym/src/flow/layers.rs` (`CharacteristicView::matches` and `ReadSet::predicate`) is the single battlefield/LKI evaluator and layer dependency reader, delegating source-relative checks to `CardPredicate::matches_source_relation`.
- `managym/src/cards/token_renames.rs` is the sole ledger classifying retired `CardPredicate` field tokens so stored v11 checkpoints bind cleanly.

## Design choices made for review

Steer from Jack Heart: *"Refactor on the code graph, based on main."* Because kickoff ran headless, these design choices are settled below for implementation and flagged for review:

1. **`none_of: Vec<CardPredicate>` over `not: Option<Box<CardPredicate>>` (or an expression-tree enum).**
   - *Why:* Real cards in this catalog combine multiple exclusions on one predicate: `Valkyrie's Call` (`managym/cards/src/fdn.rs:3906`, nontoken AND non-Angel), `Power Word Kill` (`managym/cards/src/afr.rs:58`, non-Angel/Demon/Devil/Dragon), `Solve for Disappointment` (`managym/cards/src/fra.rs:1403`, nonland/noninstant/nonsorcery), and `Dai Li Indoctrination` (`managym/cards/src/tla.rs:2713`). With `not: Option<Box<CardPredicate>>`, writing two fields inside `not` silently means `!(A && B)` instead of `!A && !B`, forcing nested `any_of` inside `not` for multi-exclusion cards. With `none_of: Vec<CardPredicate>`, `none_of: vec![A, B]` means `!A && !B`, while `none_of: vec![CardPredicate { A, B }]` means `!(A && B)` — full boolean composability as the exact dual of `any_of: Vec<CardPredicate>`, with zero heap allocation when empty and flat `Default` ergonomics preserved.
   - *Passed over:* `not: Option<Box<CardPredicate>>` (8 bytes smaller per `CardPredicate`, but multi-exclusion De Morgan footgun) and an `enum PredicateExpr` tree (loses `..Default::default()` ergonomics and the flat conjunctive fast path).

2. **Every verb takes an `Asker`; one `source_relation: Option<SourceRelation>` field.** (Revised after the plan-stage review to required-source verbs; revised again after the code-stage review, see Pass 4, because a frame's source is lawfully optional and 32 sites needed it.)
   - *Why:* Every predicate call identifies what is known about the asking ability. Sites holding an exact source use `Source`, resolution uses `Frame`, and a prospective choice uses `Entering`. Pending decisions and sampling constraints can run after discarding the source and name `SourceNotKept`. The catalog audit rejects source relations in those slots. `Rules` marks a source-independent rules check.
   - `source_relation: Option<SourceRelation>` rather than `source_relations: Vec<SourceRelation>`: no card conjoins two relations and `any_of`/`none_of` already compose them. The field name avoids `source`, which is already a field token with other meanings (`effect.rs:388`, `payment.rs:35`). These names become learning tokens, so this is the one choice costly to undo.
   - `PredicateSource { name, chosen }` is built in exactly one engine function (`object_predicate_source`); `SourceRelation::matches` takes it by type. Every `match` on `SourceRelation` is exhaustive.
   - *Passed over (review):* the original plan's "leave all calls, assert inside" (meets the Task's letter but keeps the silent default and the second map); adding sources to every pending decision (changes serialized decisions and digests); `Vec<SourceRelation>`; splitting `CardPredicate` into two types (nearly every slot can hold a source-relative filter).

3. **Three-valued Kleene logic (`Option<bool>`) in `managym/src/agent/heuristic/impact.rs`.**
   - *Why:* `impact::predicate` reads `PermanentData` (which omits subtypes and some other fields) and acts as a conservative over-approximation (unknown fields treat as match). Naively writing `!predicate(p, excluded)` for `none_of` would invert an unknown subtype like `none_of: [Angel]` into `false` for every creature, breaking heuristic targeting/sweeps on non-Angel / non-Dragon / non-Human cards. Evaluating `eval(p, rule) -> Option<bool>` (`Some(true)` / `Some(false)` / `None` for unrepresented fields) and taking `unwrap_or(true)` at the top level preserves exact conservative semantics for `none_of`, while accurately evaluating `keyword(Flying)`, `supertype("basic")`, `supertype("legendary")`, `token`, and `card_type`/`card_types_any`.
   - *Passed over:* Pattern-matching only single-atom `none_of` clauses in `impact.rs` (fragile and non-composable).

4. **Replace `strip_graveyard_arrival`'s `Cow` clone with explicit graveyard-arrival booleans in `matches_printing_with_source`.**
   - *Why:* `Game::strip_graveyard_arrival` (`managym/src/flow/statics.rs:1173`) cloned the entire `CardPredicate` whenever `from_battlefield_this_turn` or `put_into_graveyard_this_turn` was set, and only worked at the top level (not inside `any_of` or `none_of`). Passing `GraveyardArrival { from_battlefield_this_turn, put_into_graveyard_this_turn }` directly into `matches_printing_with_source` eliminates the clone and makes those flags composable under `any_of` and `none_of`.

## Affected surfaces and consumers

- **`managym-state` (`managym/state/src/predicate.rs`, `managym/state/src/ability.rs`):**
  - `CardPredicate` fields reshaped; `SourceRelation` and `PredicateSource<'a>` added; ergonomic constructors/combinators (`token`, `nontoken`, `keyword`, `supertype`, `nonbasic`, `nonlegendary`, `not`, `and_not`, `with_source`, `namesake`, `chosen_color`, `chosen_subtype`, `chosen_name`).
  - `ability.rs:3192` (`empower_jace`): `token: Some(true)` → `token: true`.
  - No Python public API (`managym/__init__.pyi`, `tests/public_api.json`) exposes `CardPredicate`.
- **Engine evaluators and source plumbing (`managym/src/flow/`):**
  - `layers.rs`: `ReadSet::predicate` exhaustively matches `SourceRelation` and recurses into `none_of` (also fixing pre-existing gap where `nonlegendary` did not mark `SUPERTYPES`); `CharacteristicView::matches` shares `PredicateSource` from `managym-state`, asserts `!p.reads_source()` when `source.is_none()` before short-circuiting, evaluates `none_of` after cheap scalar checks; `SourceMatches` off-battlefield (`layers.rs:2329`) passes `self.predicate_source(predicate, Some(source))` instead of `None`.
  - `statics.rs`: unified `object_predicate_source` helper (covering live permanents on a `LayerBoard`, entering objects with `EntryChoice`, departed LKI, and stack/other objects); fixes `object_matches_with_source` (`statics.rs:1151`), which previously dropped `source.name` for off-battlefield targets; wires source through `condition_holds`; removes `strip_graveyard_arrival`.
  - `resolution.rs`: fixes `effect_value_in` (`resolution.rs:319`), which previously fabricated `PredicateSource { name: "", chosen }` only when `chosen` was `Some` and passed `None` for ordinary `effect_value` calls; wires source through `select` (`ObjectSelector::Each`, `ZoneMatching`, `Matching`, `Except::Matching`).
  - `triggers.rs`: fixes `TriggerCondition::Casts`'s `nth` check (`triggers.rs:2548`), which previously called `recorded_cast_matches_predicate` without source while the triggering spell check passed source; wires `source_object` into `TriggerSubject::Matching`.
  - `payment.rs:1792`: `token: Some(true)` → `token: true`.
- **Descriptions, heuristics, and vocabulary (`managym/src/agent/`, `managym/src/cards/`):**
  - `agent/ability_description.rs`: exhaustive match on `SourceRelation` and idiomatic `none_of` formatting preserving existing text for all existing cards (important for `record_vocabulary.rs` restriction/condition strings and Academy offer labels), with `not (...)` fallback for arbitrary compound exclusions.
  - `agent/heuristic/impact.rs`: three-valued Kleene evaluation for `none_of` and `supertype`.
  - `cards/token_renames.rs`: retire the 8 field names no longer emitted anywhere in the catalog (`namesake`, `chosen_subtype`, `chosen_name`, `not_flying`, `not_subtypes`, `not_card_types`, `nonbasic`, `nonlegendary`). Keep `chosen_color` (still emitted by `Effect::AddOneColorManaValue`) and `token` (still emitted by `CardPredicate.token: bool`) live.
- **Card definitions (`managym/cards/src/*.rs`, ~90 negated-field sites + 6 source-relative sites across 33 set files):**
  - Convert all mirrored negations to `none_of` / combinators (`nonland()`, `noncreature()`, `nontoken()`, `.and_not(...)`) and `token: Some(true)` to `token: true`.
  - Convert the 6 source-relative cards (`tla.rs` Phoenix Fleet Airship, `xln.rs` Sorcerous Spyglass, `eld.rs` Heraldic Banner, `m12.rs` Adaptive Automaton, `fdn.rs` Banner of Kinship, `m19.rs` Diamond Mare) to `SourceRelation` helpers.
- **Tests, conformance receipts, and Academy fixtures:**
  - Rust tests referencing removed fields: `managym/src/flow/resolution_tests.rs`, `managym/tests/rules/cr_613_continuous_effects.rs`, `managym/cards/tests/cards/observability.rs` (including line 6620 asserting `not_card_types` token).
  - `managym/cards/tests/cards/definitions.rs`: generalize the `"namesake"` check to `"source_relation"`, denied in authored slots that can be evaluated without the source. Note: converting `not_subtypes` to `none_of: [subtype / subtypes_any]` also brings all negated subtypes under `every_authored_subtype_has_a_category` automatically.
  - Because `ContentPack::content_digest()` (`managym/src/cards/content_pack.rs:178`) hashes `serde_json::to_vec(&definitions)`, reshaping `CardPredicate` changes `content_digest` (and therefore match-state hashes that embed `content_digest`). Record fresh evidence without modifying earlier frozen evidence files:
    - New `conformance/semantic-kernel-w17-v6/evidence-card-predicate.json` wired into `managym/tests/semantic_conformance_tests.rs` (verifying every case keeps the exact `commands` and `outcome` of `evidence-fdn-special-guests.json`).
    - Fresh authored-match authority receipt (`scripts/generate_authored_match_receipt.py`), parity receipt (`uv run --extra dev python -m conformance.authored_match_parity write`), and Academy opening fixtures (`scripts/refresh_academy_fixtures.py`).
  - Pinned pilot (`tests/model/test_pinned_pilot.py`): plays `Gray Ogre + Mountain` vs `Badgermole Cub + Forest`; with the 8 retired field entries in `token_renames.rs`, stored programs rebind cleanly and the test stays green with no re-recording.

## Absent and error states

- **No source context (`source: None`) with a source-relative predicate (`predicate.reads_source()`):**
  - `source_available` asserts in debug builds before matching, including before boolean short-circuiting.
  - Release builds: the top-level predicate fails as a whole (checked once at entry, before `any_of`/`none_of` recursion), so `none_of: [chosen_subtype]` cannot turn a missing source into a match. Pinned by a test. *For review:* panicking in release instead (stop a training run rather than misplay) was passed over because a release panic aborts Academy games and rollouts for a fault debug CI already catches.
  - Catalog definition time: `managym/cards/tests/cards/definitions.rs` fails with the exact card name and JSON pointer.
- **Source present (`Some(PredicateSource { name, chosen })`) with no entry choice (`chosen: None`):**
  - Legitimate runtime state (e.g., a copy or permanent that did not execute `AsEntersChoose`). `ChosenColor`, `ChosenSubtype`, `ChosenName` evaluate to `false` without panicking.
- **Source present with empty name (`name: ""`, e.g. face-down permanent per CR 708.2a / CR 201.2a):**
  - `SourceRelation::Namesake` evaluates to `false` (an unnamed object has no namesake, matching `CardPredicate::accepts_name`).
- **Empty `none_of` / empty `any_of` / `source_relation: None`:**
  - Vacuously satisfied (identity for conjunction), zero heap allocations, skipped during serialization.
- **Unknown/unrepresented field inside `none_of` in `heuristic/impact.rs`:**
  - Three-valued `None` negates to `None` and defaults to `true` at the top level (never falsely rejects a legal permanent).

## Operational boundary

- **Engine Budget (`managym/perf/baseline.json`):** `bench_steps` and `bench_search` within 10% tolerance on CI, reproducing all 4 baseline digests verbatim.
  - `CardPredicate` loses two `Vec` fields (`not_subtypes`, `not_card_types`, 48 bytes) and gains `source_relation: Option<SourceRelation>` (~1–2 bytes) + `none_of: Vec<CardPredicate>` (24 bytes) while losing 6 bool/Option fields — stack size is equal or smaller.
  - Fast conjunctive path checks cheap scalar fields before recursing into `none_of`/`any_of`, and empty `none_of` and `source_relation: None` cost one check each with zero heap allocation.
  - Removing `strip_graveyard_arrival`'s `Cow` clone removes an allocation on graveyard-arrival predicate checks.
- **CI debug validation:** All Rust checks must pass in debug (`cargo test`) so every `debug_assert!` runs.

## Exclusions

- **`exiled_with_source_name` / `Game::object_matches_linked` (MTG-578, VOW):** Not present on `main` (per steer: *"Refactor on the code graph, based on main."*). `SourceRelation` and `PredicateSource` are shaped so MTG-578 adds `SourceRelation::ExiledWithSourceName` in one place with compiler-enforced coverage across evaluation, layer dependencies, and descriptions, without adding dead code now.
- **`no_counters` vs `with_counter`:** Kept separate because `no_counters` tests `counters.is_empty()` (all counter kinds) whereas `with_counter` tests `+1/+1` counters specifically — they are not negations of each other.
- **Public Python API (`managym/__init__.pyi`, `tests/public_api.json`):** Unchanged (`CardPredicate` is Rust-internal).
- **`MATCH_STATE_HASH_VERSION`:** Remains `36` unless match-state layout itself changes (only `content_digest` changes from card-definition serialization; check `match_state_hash_tests.rs` in Pass 2).
- **Security and privacy:** No auth, credentials, network, deployment, or viewer-privacy boundaries change; `lf security-review` is not needed.

## What goes

- Removed from `CardPredicate` (`managym/state/src/predicate.rs`):
  - Fields: `namesake`, `chosen_color`, `chosen_subtype`, `chosen_name`, `not_flying`, `not_subtypes`, `not_card_types`, `nonbasic`, `nonlegendary`, and `Option<bool>` representation of `token`.
  - Methods: `CardPredicate::matches_choice`, `CardPredicate::matches_printing_with_choice`.
- Removed from `managym/src/flow/layers.rs`:
  - Duplicate local `PredicateSource` definition (moved to `managym-state`).
- Removed from `managym/src/flow/statics.rs`:
  - `Game::strip_graveyard_arrival` (and its `Cow` clone).
- Removed from `managym/src/flow/resolution.rs`:
  - Ad-hoc `PredicateSource { name: "", chosen: Some(choice) }` workaround in `effect_value_in`.
- Retired in `managym/src/cards/token_renames.rs` (kept as historical entries so old checkpoints load):
  - `(Field, "namesake", None)`, `(Field, "chosen_subtype", None)`, `(Field, "chosen_name", None)`, `(Field, "not_flying", None)`, `(Field, "not_subtypes", None)`, `(Field, "not_card_types", None)`, `(Field, "nonbasic", None)`, `(Field, "nonlegendary", None)`.
- Survives intact:
  - All frozen conformance evidence files (`evidence-fdn-special-guests.json`, earlier receipts), `tests/fixtures/pinned_pilot/v11/pilot.safetensors` and `game.json`, all card behaviors and tests, all Academy offer labels.

## Passes

- **Pass 1** (`0edccd080`): source-aware evaluators, `none_of`, catalog migration, latent-bug witnesses.
- **Pass 2** (`230c49f84`, `f742897ba`): eight retired field tokens classified; departed ability source kept in resolution predicates.
- **Pass 3** (`2e2c481db`..`ab25049ca`): release wheel; 29 model tests incl. all 109 pinned-pilot decisions; Academy openings, authored-match authority/parity (174 offers, 1,050 projections) and semantic conformance (14 cases, 3,161 Commands) unchanged; 14 focused debug engine tests; all four Engine Budget digests matched.
- **Pass 4** (`940d679c0`): require an `Asker` at each matching verb, pass the source for activation discounts and live mana-color counts, and audit stored predicates and retained-printing CDA counts. 144 focused debug engine tests, seven debug state predicate tests and the five predicate catalog tests passed. The CPython 3.13 wheel passed the pinned pilot's 109 decisions. Its native libraries passed the release missing-source probe, all nine definition tests and all 20 semantic conformance tests, including the 14 frozen games. Engine Budget reproduced the steps digest across 119,453 steps and all three 40-decision search digests.

## Done when

- Every predicate evaluation in the engine names its `Asker`; no `_in_context`, `_rules_predicate`, or bare `matches_view(…, None)` outside the verb layer.
- `Rules` and absent-source predicates debug-assert; release fails the whole predicate, and that fallback is tested in the debug profile.
- `definitions.rs` denies `source_relation` exactly in the slots evaluated with `Asker::SourceNotKept`.
- Zero mirrored negation fields; all cards use `none_of` and `token: bool`.
- All Rust debug tests, conformance/parity/Academy fixtures, pinned pilot, clippy/fmt and Engine Budget digests pass with unchanged gameplay.

## Deferred findings

- **`PredicateSource` holds precomputed answers, not the asker** (both concept reviews). `ExiledWithSourceName` needs the source's linked exile from game state. Belongs to MTG-578: answer a relation from the source's `ObjectId` (with `Asker` in place, from the asker) and pass the answer into the state crate's evaluator as a closure.
- **Carry the source into stores that dropped it** (review Q2, option a taken: audit and stop). `LoyaltyAtInstantSpeed` records, `combat_attackers`, `ZoneSelection` and pending decisions (e.g. `exile_choice_candidates`). Pending decisions change serialized decisions and state digests. Separate Task when a card needs a source relation in one of those slots.

## Review notes

- Plan-stage concept review (settled): kept `none_of`, `token: bool`, graveyard arrival as arguments, Kleene logic in `impact.rs`, one `object_predicate_source`; required-source verbs; `source_relation: Option<SourceRelation>`; explicit latent-fix tests.
- Code-stage concept review (settled): Q1 → (a) one verb per candidate kind taking `Asker`, built in Pass 4; Q2 → (a) audit-and-stop (deferred above). Q3 (release panic vs fail-the-predicate) stays open in `scratch/questions.md`; current choice stands.
- Post-Pass-4 concept review (`scratch/concept-review.html`, at `c91e83444`): concepts line up; read from source, nothing run. Three label fixes queued as Pass 5; findings 4 (audit matched by hand) and 5 (`PredicateSource` precomputed answers) are the two deferred findings above. Passed over by the review: merging `Rules` and `SourceNotKept` (loses the greppable audit list) and `SourceNotKept(Slot)` (a slot enum that exists only for a test).

## Docs

- `docs/engine.md` (`## Cards as programs` prowess example and `### Predicates`)
- `managym/README.md` (zone filters and `Asker`)

## Next

**Pass 5 — Asker labels (from the post-Pass-4 review; no gameplay change).** In `managym/src/flow/statics.rs` and callers:

1. Doc comment on each `Asker` variant stating what a caller promises: `Source` (an ability of this exact appearance, live or departed), `Entering`, `Frame` (a rules-made frame has no source), `SourceNotKept` (an ability's predicate read from a store with no source; every use is a slot `definitions.rs` denies), `Rules` (a predicate the engine built itself; never reads a source).
2. Add `Asker::if_present(Option<ObjectId>)` (`Source` or `SourceNotKept`, documented as "the source left during the game; slot audited") and use it at the seven run-time sites (`payment.rs:612-615` and `:1076`, `mana.rs:3760` and `:5470`, `mana/coupled.rs:678`, `layers.rs:2362`, plus any other `map_or(Asker::SourceNotKept, Asker::Source)`). Bare `SourceNotKept` stays only at stores with no source field. Put the "shares one answer per predicate across sources" reason on `tap_bonuses` (`mana.rs:~5600`) too.
3. `condition_holds` (`statics.rs:1808-1810`): no `Rules` fallback for an ability's condition. Make `check_intervening_if`'s source an `ObjectId` (all four callers pass `Some`); label what remains of the no-frame `check_condition` fallback `SourceNotKept` via `if_present`, and add any reachable `Condition` predicate slots to `sourceless_predicate_slot` in `managym/cards/tests/cards/definitions.rs`. After this, `Asker::Rules` appears only beside an engine-built predicate literal.

Checks: `cargo fmt` on changed files, focused debug tests (`-p managym-state predicate`, `-p managym-cards --test cards definitions`, the engine tests covering intervening-if and payment), clippy on the engine crate. Gameplay is unchanged, so no digest, pilot or conformance rerun unless the build changes behavior. It teaches whether any authored `Condition` slot is evaluated without its source.

Then review using `scratch/tour.yaml`. The full debug suite, all-target clippy and paired Engine Budget timing remain for CI. The workspace formatting check still reports differences in 11 untouched files.
