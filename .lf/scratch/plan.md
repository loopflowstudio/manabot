# MTG-651: Preserve reveal and shuffle boundaries within library instructions

## Outcome & demo

Every library card revealed during a resolving spell or ability carries its still-live appearance to any library reorder or shuffle inside that resolving instruction (CR 701.20a, 701.20d), and every "shuffle and put that card [at an end]" search instruction excludes the selected card from the shuffle and keeps its compound exposure boundary intact (CR 701.24b, 401.6):

- **Instruction-scoped reveals (`Spinner of Souls`, `Reveal`, `RevealLibraryTop`, `RevealUntil`, `SeparatePiles`)**: a card revealed while in its library retires its exact `ObjectId` and viewer `PublicId` (keeping its physical `CardId` and `known_library` definition/position facts) whenever a reorder in the same resolving instruction moves it to a different rank, places 2+ cards in a random order (`BottomRandom`), or shuffles the library (even if the physical card returns to its old rank). A declined trigger, a private look without reveal, and a revealed card already in its final place keep their exact `ObjectId`. Instruction reveals end when the resolving spell or ability completes and do not persist to later spells/abilities or widen hypothetical sampling.
- **Excluded-card shuffle-and-place (`Cruel Tutor`, `Campus Guide`, `Loyal Tutor`, `Old Thrush`)**: a single compound `Effect::ShuffleAndPlace` shuffles only the non-selected library cards, retires revealed cards in that shuffled remainder, places the selected card(s) at the requested library end before `refresh_visible_cards()` runs, and retires a revealed selected card only if its rank actually changed. Continuous top-of-library effects (`Melek, Izzet Paragon`) never observe or emit `CardRevealed` for an intermediate random card beneath the placed card, and selecting a card already on top keeps its appearance live with no spurious re-reveal.

**Headless acceptance check:**
```sh
cd managym && CARGO_BUILD_JOBS=2 cargo test -p managym-cards \
  --test fdn --test n_r --test s_z --test fra --test hob --test d_g --test observability -- \
  foundations_5f_spinner_of_souls cruel_tutor campus_guide loyal_tutor old_thrush \
  cr_701_20d every_effect_variant_reaches_the_learning_tokens
```
followed by directed engine rules tests in `managym/tests/rules/`, semantic conformance (`cargo test --manifest-path managym/Cargo.toml --test semantic_conformance_tests`), and Python snapshot/Academy/API verification with the rebuilt CPython 3.13 extension.

## Source of truth & affected surfaces

### Canonical records & state

1. **Standing library-top exposure** (`GameState::library_top_exposure: Option<Box<[LibraryTopExposure; 2]>>`, `managym/src/state/knowledge.rs`): unchanged role — owns continuous static library-top reveals (CR 401.6) across instructions.
2. **Instruction-scoped library revelations** — state-owned, beside the standing set, so the reorder verbs that already read state see them:
   - A per-owner `instruction: BTreeSet<ObjectId>` on the existing boxed exposure record in `managym/src/state/knowledge.rs` (`#[serde(skip_serializing_if = "BTreeSet::is_empty")]`, `game_object::exact`), holding the library appearances the resolving spell or ability is keeping revealed (CR 701.20a). The Rust type drops `Top` from its name (`LibraryExposure`); the `GameState` field and its serialized key `library_top_exposure` keep their spelling, so `MATCH_STATE_HASH_VERSION` stays `42` and `GameState` gains zero inline bytes. `revealed` keeps its CR 401.6 meaning (appearances a static effect has shown on top, renewed when one returns to the top); `update_revealed_top` reads only `revealed`.
   - **One predicate.** `Game::was_revealed_in_library(owner, object)` answers for both sets. Every reorder and shuffle site already calls it or takes the set (`place_in_library`, `put_on_top_of_library`, `shuffle_library`), so frame-less callers (`proposed_event.rs` replacement shuffles and placements, `Decision::SearchNamed`, `close_cast_window`) retire instruction reveals with no signature change. `forget_library_appearance` removes from both; a retired object is never re-inserted under its renewed `ObjectId` (CR 701.20d).
   - **One recording verb.** `reveal_library_objects` and the position-private reveal of a selected library card both go through one `Game` method that inserts objects currently in `ZoneType::Library`. Sites: `Effect::RevealUntil`, `Effect::Reveal`, `Effect::RevealLibraryTop`, `Effect::SeparatePiles { public: true }`, `Decision::PartitionPiles` face-up reveal, `Effect::OpponentChoosesRevealed`, `Effect::MillUntil` (before the mill batch, for a replacement that leaves the card in the library).
   - **One expiry.** `run_payment_frame` clears both seats' `instruction` sets where a root frame finishes its spell, ability or rule batch (`Spell`, `Ability`, `Priority`, `Continue`, `EndTurn`, `PlayLand`, `TurnFaceUp`), and collapses the box to `None` when every set is empty. Completions that resume a caller of the same resolution (`Frame`, `Selection`, `Pass`, `Event`, `ResolutionPayment`, `Decision`, `ManaOutput`, `DiscardPayment`, `DiscardDuringResolution`, `Paid`, `Activated`) leave them alone: a shuffle inside a nested payment still reorders the outer instruction's revealed cards (CR 701.20d names no cause). A `debug_assert!` where a player receives priority proves no instruction reveal outlives its instruction.
   - `EffectFrame` gains no field. `selected_revealed` / `selected_library_top` stay: they decide what `known_library` publishes, not which appearance is live.
3. **Compound CR 701.24b instruction** (`Effect::ShuffleAndPlace { what: ObjectSelector, end: LibraryEnd }` + constructor `Effect::shuffle_and_place`, `managym/state/src/ability.rs`). It is one variant because `run_payment_frame` calls `refresh_visible_cards()` between queued effects: two effects always expose the shuffled remainder's top to `Melek, Izzet Paragon` before the placement:
   - Authored on `por.cruel_tutor`, `stx.campus_guide`, `fra.loyal_tutor`, and `hob.old_thrush` in place of `[Effect::ShuffleLibrary, Effect::put_in_library(Selected, Top)]`.
   - Backed by `ZoneManager::shuffle_library_excluding` (`managym/state/src/zone.rs`), which extracts the excluded `CardZoneEntry` rows without leaving `ZoneType::Library` (`slots.states[slot].zone` stays `Some(ZoneType::Library)`), shuffles only the remaining entries with `&mut state.rng`, and reinserts the excluded entries at `end`.
   - Absent/empty `what` (e.g. selected object departed before execution) degrades cleanly to shuffling the entire library.
   - After the excluded shuffle, placement is the existing `reorder_library_cards(what, end, frame)` path that `Move`-within-library uses; `ShuffleAndPlace` adds no ordering, `OrderLibrary` or `BottomRandom` branch of its own. All four cards place one card on `Top`; that is what the directed tests cover.

### Consumers & projections

- **Reorder & shuffle execution** (`managym/src/flow/zones.rs`, `decision.rs`, `resolution.rs`, `proposed_event.rs`):
  - **Retire what the operation places, by where it ends up.** CR 701.20d retires "revealed cards that are reordered". A reorder operation (`place_library_order`, `put_on_top_of_library`, `Decision::Scry`, `Decision::OrderLibrary`, `reorder_library_cards`, the placement half of `Effect::ShuffleAndPlace`) compares each *placed* revealed card's rank from the end it goes to before the operation with its rank after the whole operation, as `put_on_top_of_library` does today; `Bottom` and single-card `BottomRandom` get the same whole-operation comparison instead of `place_in_library`'s per-step check (which today retires both cards of a two-card library put back in their original order, and misses a card placed first and pushed up by the next). A multi-card `BottomRandom` retires every revealed card it places. A revealed card the operation does not place stays live when another card's placement shifts it, as it does today when a card arrives on top of it from another zone.
  - A shuffle retires every revealed card in the set it shuffles, whatever rank each returns to: the whole library for `shuffle_library` (all eight callers), the non-selected remainder for `ZoneManager::shuffle_library_excluding`.
  - When a revealed card moves to a known position (single-card `BottomRandom` from top, or `ShuffleAndPlace` to `Top`), `library_order_pins[owner]` retains the renewed `ObjectId` alongside `known_library` (`public`/`own`).
- **Interchangeability** (`managym/src/flow/interchangeable.rs`): the state walk marks every `ObjectId` in the `instruction` sets (beside `current`) so revealed and unrevealed copies in the same zone are never folded together.
- **Hypothetical sampling** (`managym/src/flow/selection_sampling.rs`, `managym/src/flow/search.rs`): `VisibleObjects`, `HiddenCommitments`, `pending_public_objects`, and `library_deal_facts` stay strictly on existing viewer evidence (`known_library`, `library_top_exposure`, active `Decision` reveals). A sampled world that deals a revealed-but-unpinned physical card elsewhere leaves a stale entry, which every reader already tolerates by checking `zone_of(object) == Some(ZoneType::Library)` (the standing set's rule); the sets add no sampling constraint.
- **Viewer projections & learning surfaces**:
  - `Observation::for_player` (`agent/observation.rs`) reads `VisibleObjects` and `library_facts`; no new columns or schema changes.
  - `Scene` (`scene/execution.rs`) reads `ContextRead::Selected` via `Effect::visit_selector`, which includes `Effect::ShuffleAndPlace { what, .. }`.
  - `ability_description.rs` describes `Effect::ShuffleAndPlace` cleanly for Academy/LLM text.
  - `cards/tests/cards/observability.rs` adds `Effect::ShuffleAndPlace` to the exhaustive `Effect` match and token witness. `Effect::ShuffleLibrary` stays unchanged, so `token_renames.rs` needs no retirement entry.
- **Replay digests & fixtures**:
  - `content_digest` changes for the four migrated cards (`por.cruel_tutor`, `stx.campus_guide`, `fra.loyal_tutor`, `hob.old_thrush`).
  - Refresh the Academy opening fixtures (`scripts/refresh_academy_fixtures.py`) and record a fresh named conformance receipt trio (`conformance/semantic-kernel-w17-v6`, `authored-match-w17-v2`, `authored-match-parity-w17-v2`), keeping all earlier receipts frozen.
  - Check `bench_steps` and `bench_search` digests against `managym/perf/baseline.json` (none of those four cards appear in the benchmark decks; if any digest moves, inspect why before touching `baseline.json`).

## Boundaries & security

- **Inline size ceilings** (`managym/src/flow/game.rs:1296-1302`): the `instruction` set lives inside the existing boxed exposure record, so `GameState`, `TrackedState` and `Game` gain no inline bytes, and `Effect::ShuffleAndPlace` is smaller than existing `Effect::Move`/`SelectCards` (`size_of::<Effect>()` unchanged). Verify with non-test `cargo check --manifest-path managym/Cargo.toml`.
- **Hot-path performance (Engine Budget)**: When `library_top_exposure` is `None` (the common case), `was_revealed_in_library` is one `Option::is_none` check with zero heap allocation and zero library scan. While an instruction reveal is live the box is `Some`, so `reconcile_library_tops` takes its existing no-grant path for the rest of that resolution only.
- **Snapshot & replay recovery**: Restoring a `GameSnapshot` at a mid-resolution choice (Spinner of Souls optional modal, Cruel Tutor / Campus Guide card selection) and replaying the exact recorded `Command` reproduces identical `search_state::witness`, renewed `ObjectId` generation, viewer `PublicId`, and `CardRevealed` history. Cold replay (`to_replay_json` / `from_replay_json`) verifies state digests end to end.
- **Privacy boundary**: Instruction reveals never leak into `VisibleObjects` or `HiddenCommitments` beyond existing public/viewer evidence, and `ShuffleAndPlace` never lets `refresh_visible_cards()` observe or leak the random card beneath a placed top card.
- **Security review**: Not needed — no auth, secrets, network/outbound data, or untrusted external inputs.

## What goes

- **Deleted**:
  - `Game::shuffle_library_with_selection` (`managym/src/flow/zones.rs:269`): `shuffle_library(player)` is the full shuffle again and `shuffle_and_place_in_library` is the CR 701.24b excluded-card shuffle + placement.
  - The old unretired equality assertion `assert_eq!(library(&s, 0)[0], pinned[0], "the Forest is on the bottom")` in `managym/cards/tests/cards/fdn.rs:5187` (turned into the retirement + snapshot-restore witness), plus the raw `ObjectId`-equality comparisons on randomly reordered revealed cards in `fdn.rs:5207-5211`, `fdn.rs:5237-5240`, and buried Campus Guide selection in `stx.rs:759` (updated to assert physical `CardId` continuity and `ObjectId` retirement).
- **Exclusions**:
  - No changes to `managym/__init__.pyi` or `manabot/` public API (`scripts/public_api.py check` stays clean).
  - No `token_renames.rs` changes (`Effect::ShuffleLibrary` stays live as a unit variant).
  - No `MATCH_STATE_HASH_VERSION` bump (stays `42`; the `instruction` set is omitted when empty).
  - No changes to historical frozen conformance receipts or `managym/tests/fixtures/cr_examples.jsonl` (701.20d / 701.24b have no unreviewed/bug rows in the CR worked-example ledger).

## Passes

### Pass 1: Instruction-scoped revelations & CR 701.20a/d retirement (proves `EffectFrame` scoping & size ceilings)
- Add the per-owner `instruction` set to the boxed exposure record (type renamed `LibraryExposure`, serialized key unchanged), extend `was_revealed_in_library` and `forget_library_appearance` to both sets, extend the box's empty-collapse, and mark the set in `interchangeable.rs`.
- Add the one recording method and call it at `Effect::RevealUntil`, `Effect::Reveal`, `Effect::RevealLibraryTop`, `Effect::SeparatePiles { public: true }`, `Decision::PartitionPiles`, `Effect::OpponentChoosesRevealed`, and `Effect::MillUntil`.
- Clear the sets at root-frame completion in `run_payment_frame`; add the priority-time `debug_assert!`.
- Move `Bottom` / `BottomRandom` placement to the whole-operation comparison of placed cards; `shuffle_library` takes both sets.
- Turn `foundations_5f_spinner_of_souls` into the retirement + snapshot-restore witness; update the multi-card `BottomRandom` assertions in `fdn.rs`; add directed tests covering declined trigger, card already in its final place (1-card library), private look (no retirement), shuffled revealed card returning to its old rank, reveal expiry after the resolving instruction finishes, an unplaced revealed card shifted by another card's placement (stays live), two revealed cards put back on the bottom in their original order (both stay live), and a replacement shuffle inside a mill batch (`proposed_event.rs`) retiring a card `RevealUntil` left revealed in the library.
- Verify non-test `cargo check --manifest-path managym/Cargo.toml` (inline `size_of` ceilings) and run targeted debug tests (`fdn`, `d_g`, engine rules/resolution tests).

### Pass 2: CR 701.24b excluded-card shuffle-and-place & compound exposure boundary
- Add `ZoneManager::shuffle_library_excluding` in `managym/state/src/zone.rs`.
- Add `Effect::ShuffleAndPlace { what: ObjectSelector, end: LibraryEnd }` + `Effect::shuffle_and_place` in `managym/state/src/ability.rs` (including `visit_selector` / `target_spec`), `ability_description.rs`, and `cards/tests/cards/observability.rs`.
- Implement `Effect::ShuffleAndPlace` in `resolution.rs` / `zones.rs`, delete `shuffle_library_with_selection`, and migrate `por.rs` (`Cruel Tutor`), `stx.rs` (`Campus Guide`), `fra.rs` (`Loyal Tutor`), and `hob.rs` (`Old Thrush`).
- Add directed tests in `por.rs`, `stx.rs`, and `managym/tests/rules/` proving:
  - Selected card is excluded from the shuffle (exact remainder order parity against shuffling the `N - 1` other cards directly with the same RNG seed).
  - Compound exposure boundary with `Melek, Izzet Paragon` for both `Cruel Tutor` and `Campus Guide` (both buried selection and already-top selection): no intermediate remainder card is ever exposed, `known_library` and `Observation::for_player` for both seats show only the final top card, and `determinize` / `shuffle_unseen_libraries` stay on existing viewer evidence (rank 1 stays resampleable).
  - Exact replay witness: snapshot before `SelectCard`, execute semantic `Command`, restore snapshot and replay `Command` (plus `GameSnapshot::to_replay_json` / `from_replay_json` cold restore), asserting identical `search_state::witness`, `ObjectId` generation, viewer `PublicId`, and `CardRevealed` events.
- Run targeted debug tests (`n_r`, `s_z`, `fra`, `hob`, `fdn`, `d_g`, `observability`, `catalog`, `rules_tests`, engine unit tests).

### Pass 3: Extension rebuild, fixtures, conformance receipts, docs, and verification
- Rebuild the CPython 3.13 extension atomically into `managym/`.
- Run `uv run --extra dev python scripts/refresh_academy_fixtures.py` and verify only digests/revisions move (zero offer label changes).
- Record a fresh named conformance receipt set (`library-reveal-shuffle-boundaries`) across `semantic-kernel-w17-v6`, `authored-match-w17-v2`, and `authored-match-parity-w17-v2`, updating `conformance/README.md`, `managym/tests/semantic_conformance_tests.rs`, `conformance/authored_match_receipt.py`, and `conformance/authored_match_parity.py`.
- Confirm `docs/engine.md` (`#zones`) and `managym/README.md` (`Effect::ShuffleAndPlace` and `Indistinguishable objects`), drafted ahead of implementation, still match the built behavior and update `managym/cards/AGENTS.md` if needed.
- Run validation: `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`, `uv run --no-project python scripts/card_tests.py`, `uv run python scripts/public_api.py check`, `cargo test --manifest-path managym/Cargo.toml --test semantic_conformance_tests`, targeted Python snapshot/Academy tests, and release `bench_steps` / `bench_search` digest check against `managym/perf/baseline.json`.

## Docs updated

- `docs/engine.md` (`#zones`): instruction-scoped library reveals (CR 701.20a, 701.20d) with the `Spinner of Souls` example, and CR 701.24b excluded-card shuffle-and-place (`Effect::ShuffleAndPlace`) with the `Cruel Tutor` / `Campus Guide` + `Melek, Izzet Paragon` example.
- `managym/README.md`: `Effect::ShuffleAndPlace` (`Effect::shuffle_and_place`) authoring and visibility boundary alongside `Effect::Move.library_end` / `ShuffleLibrary`, plus active library reveals under `Indistinguishable objects`.

## Review targets

Concept review 1 (plan) moved the instruction reveals from `EffectFrame` to game state and narrowed retirement to placed cards. The built review checks:

- `EffectFrame` has no reveal-set field and no reorder or shuffle function takes a frame to find revealed cards; `was_revealed_in_library` is the only predicate reorder sites call.
- A directed test shuffles through `proposed_event.rs` (no frame in reach) and retires an instruction-revealed card.
- Exactly one site clears instruction reveals, and the priority-time `debug_assert!` exists.
- `Effect::ShuffleAndPlace` execution contains no ordering or random-bottom branch of its own.
- An unplaced revealed card shifted by another card's placement keeps its `ObjectId`.

