# MTG-541 Plan: Derive card-printed deck copy-limit exceptions (Hare Apparent) in `managym.format`

## Outcome

`Constructed` derives Hare Apparent's printed "A deck can have any number of
cards named Hare Apparent." from the card definition, with no name allowlist.
Legality gates the exception (CR 113.6n: it cannot make an illegal card legal);
pool-based Limited still bounds it by pool count (CR 100.2b); explicit
`unlimited=[...]` stays as a separate format-level override and composes
idempotently. Hare Apparent is the only defined card with such an exception;
Tempest Hawk, Cid, Slime Against Humanity belong to their set Tasks and pick
the primitive up automatically.

## Done

- Pass 1 (`97730b5d3`): side-field design — `DeckCopyLimit {Unlimited, Max(NonZeroU32)}`
  on `CardDefinition` and `ObjectDefinition`, `Axis.deck_copy_limits`,
  `card_copy_limit` in `constructed.rs`, Limited pool test, Python tests in
  `tests/training/test_format_legality.py`, `format.pyi` and
  `docs/deck-building.md` text. Concept review at `a8c2c94be`
  (`scratch/concept-review.page.html`) ran `cargo test -p managym --lib format::`
  in debug: 9 passed. No other recorded test results for pass 1.

## Concept review findings and their disposition

- **F1 — printed ability stored as a side field.** CLAUDE.md: "A static
  ability or additional cost is a variant of `StaticAbility` or
  `AdditionalCost`, never a new field." `BeginOnBattlefield` is the existing
  before-the-game precedent. Taken (headless, recommended option; review
  question 1a). **For ship-review:** alternative was keeping the field and
  adding a named CLAUDE.md exception — passed over because it writes a second
  card model into the rules and keeps digests still only by hiding a mechanic
  from tokens.
- **F2 — `Max(n)` has no consumer.** `deck_belief._known_format_counts`
  (`manabot/belief/deck_belief.py:371`) would clip it to `max_copies`; no
  Standard card needs it. Drop it (review question 2a). A fixed-count card adds
  `StaticAbility::UpToInDeck(NonZeroU32)` with a `fmt.copy_limits` array and
  its belief consumer in that change.
- **F3 — wrong citations.** The plan cited CR 113.6a and claimed CR 707.2 makes
  the exception non-copiable. Correct: CR 113.6n; a copy copies the ability, it
  simply never functions in a game. Doc comment says "functions only during deck
  construction".

## Pass 2 (next): move the exception into `StaticAbility`

1. `managym/state/src/card.rs`: add `StaticAbility::AnyNumberInDeck` (doc cites
   CR 113.6n, "functions only during deck construction; can't make an illegal
   card legal"). Delete `DeckCopyLimit`, `CardDefinition.deck_copy_limit`,
   `ObjectDefinition.deck_copy_limit` and their `None` sites
   (`card.rs`, `managym/src/cards/content_pack.rs`, `fin.rs`, `msh.rs`, `tla.rs`).
2. `managym/src/flow/functioning_abilities.rs`: arm
   `AnyNumberInDeck => FunctionZones::DeckConstruction` (new variant if absent),
   never functioning in any game zone.
3. `managym/cards/src/fdn.rs` `hare_apparent()`: `static_abilities:
   vec![StaticAbility::AnyNumberInDeck]`.
4. `managym/src/format/mod.rs`: `Axis.any_number: Vec<bool>` read from
   `printed.static_abilities` like `basics`; `constructed.rs` limit = `Some(0)`
   if illegal, `None` if basic or any-number, else `Some(max_copies)`. Drop the
   `Max` unit test (`printed_copy_limit_applies_only_to_legal_cards` or its
   successor) and the `docs/deck-building.md` "assumes every finite copy limit
   equals `fmt.max_copies`" caveat.
5. Every exhaustive match on `StaticAbility` (ability text, learning tokens,
   layers/statics, observability guard): add the arm. LLM text should render the
   printed sentence. Add the `observability.rs` StaticAbility witness row naming
   Hare Apparent and its test.
6. Expected moves: content digest / catalog tokens change. Rebuild the
   extension, run `tests/model/test_pinned_pilot.py`; if it fails, `scripts/pinned_pilot.py
   record --reason "Hare Apparent gains StaticAbility::AnyNumberInDeck"`.
   Refresh Academy fixtures with
   `uv run --extra dev python scripts/refresh_academy_fixtures.py` if digests moved.
   `scripts/engine_budget.py` digest may move too — leave to CI and record if so.
7. Verify (debug): `cargo test -p managym --lib format::`, cards test
   `hare_apparent` and the observability guard,
   `cargo fmt --manifest-path managym/Cargo.toml --all --check`, clippy;
   `uv run --extra dev pytest tests/training/test_format_legality.py tests/belief/test_deck_belief.py tests/model/test_pinned_pilot.py tests/test_public_api_contract.py -q`;
   `uv run python scripts/public_api.py check`.

Python surface, `format.pyi`, Python tests and `deck_belief` stay as they are.

## Edge cases the tests already pin (keep passing)

`of_sets(["fdn"])` accepts 36+15 Hare Apparent; Llanowar Elves still capped at
4; `max_copies=1, include_basics=False` keeps Hare Apparent unlimited; non-FDN
formats keep it illegal and `unlimited=["Hare Apparent"]` raises; Limited pool
of 2 caps at 2.

## Deferred findings

- `card-perf`: many Hare Apparents yield n(n-1)/2 Rabbit tokens; existing
  stress states `duplicate-creatures`, `duplicate-tokens`, `triggers` cover the
  shape. No gameplay hot path changes.
