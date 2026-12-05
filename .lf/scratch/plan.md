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
2. **Instruction-scoped library revelations** (`EffectFrame::revealed_in_library: Option<Box<BTreeSet<ObjectId>>>`, `managym/src/flow/decision.rs`):
   - `None` whenever the resolving spell/ability has no currently live library reveals (omitted from `CanonicalMatchState` via `#[serde(skip_serializing_if = "Option::is_none")]`, serialized with `crate::state::game_object::exact` via a new `impl<T: ExactIds + ?Sized> ExactIds for Box<T>` in `managym/state/src/game_object.rs`). `MATCH_STATE_HASH_VERSION` stays at `42`.
   - Populated at every resolution reveal site for objects currently in `ZoneType::Library`: `Effect::RevealUntil`, `Effect::Reveal`, `Effect::RevealLibraryTop`, `Effect::SeparatePiles { public: true }`, `Decision::PartitionPiles` face-up reveal, `Effect::OpponentChoosesRevealed`, and `Effect::MillUntil` (before the mill batch in case a replacement leaves a card in the library).
   - Transferred by ownership (`take()`) into child scopes (`child_scope` callers: `complete_with_event`, `repeat_pass`, `choose_value_scope`, `select_scope`, `next_iteration`, `Decision::EachPlayerMay`) and merged back into the parent on `FrameCompletion::{Frame, Selection, Pass, Event, ResolutionPayment}`, pruning objects no longer in `ZoneType::Library` and collapsing empty sets to `None`.
   - Dropped automatically when the resolving spell or ability finishes (`Spell`, `Ability`, `Priority`, `Continue`, `EndTurn`, etc.). Separate sub-operations (`ManaOutput`, `DiscardPayment`, `Paid`, `Activated`, `TurnFaceUp`, `PlayLand`) never share an unrelated outer spell's instruction reveals.
   - An object retired by a reorder or shuffle is removed from `revealed_in_library` (and NOT re-inserted as the renewed `ObjectId`), matching CR 701.20d ("stop being revealed and become new objects").
3. **Compound CR 701.24b instruction** (`Effect::ShuffleAndPlace { what: ObjectSelector, end: LibraryEnd }` + constructor `Effect::shuffle_and_put_in_library`, `managym/state/src/ability.rs`):
   - Authored on `por.cruel_tutor`, `stx.campus_guide`, `fra.loyal_tutor`, and `hob.old_thrush` in place of `[Effect::ShuffleLibrary, Effect::put_in_library(Selected, Top)]`.
   - Backed by `ZoneManager::shuffle_library_excluding` (`managym/state/src/zone.rs`), which extracts the excluded `CardZoneEntry` rows without leaving `ZoneType::Library` (`slots.states[slot].zone` stays `Some(ZoneType::Library)`), shuffles only the remaining entries with `&mut state.rng`, and reinserts the excluded entries at `end`.
   - Absent/empty `what` (e.g. selected object departed before execution) degrades cleanly to shuffling the entire library.
   - Multi-card `what` with `LibraryEnd::Top | LibraryEnd::Bottom` shuffles the remainder and suspends on `Decision::OrderLibrary`; `LibraryEnd::BottomRandom` shuffles `what` together at index 0 and retires any revealed cards among them.

### Consumers & projections

- **Reorder & shuffle execution** (`managym/src/flow/zones.rs`, `decision.rs`, `resolution.rs`, `proposed_event.rs`):
  - One shared pre/post-index retirement helper compares pre-reorder indices of all currently revealed library objects (standing `library_top_exposure[owner].revealed` union `frame.revealed_in_library`) against post-reorder indices across the whole reorder operation (`place_in_library`, `place_library_order`, `put_on_top_of_library`, `Decision::Scry`, `Decision::OrderLibrary`, `reorder_library_cards`, `Effect::ShuffleAndPlace`). Any revealed object whose index changed — or that participated in a multi-card `BottomRandom` random reorder — retires via `renew_revealed_library_appearance`; any revealed object whose final index equals its pre-reorder index stays live.
  - Full shuffles (`Effect::ShuffleLibrary`, `EventBinding::Shuffle`, `ShuffleGraveyardIntoLibrary`, `Decision::SearchNamed`, `ExactSource` departed move, replacement shuffles in `proposed_event.rs`) retire every still-live standing or instruction-revealed object in `owner`'s library regardless of post-shuffle rank.
  - When a revealed card moves to a known position (e.g. single-card `BottomRandom` from top, or `ShuffleAndPlace` to `Top`), `library_order_pins[owner]` retains the renewed `ObjectId` alongside `known_library` (`public`/`own`).
- **Interchangeability** (`managym/src/flow/interchangeable.rs`): `walk_effect_frame` marks every `ObjectId` in `frame.revealed_in_library` so revealed and unrevealed copies in the same zone are never folded together.
- **Hypothetical sampling** (`managym/src/flow/selection_sampling.rs`, `managym/src/flow/search.rs`): `VisibleObjects`, `HiddenCommitments`, `pending_public_objects`, and `library_deal_facts` stay strictly on existing viewer evidence (`known_library`, `library_top_exposure`, active `Decision` reveals). `rebind_frame_selection` rebinds `frame.revealed_in_library` entries alongside `selected`/`unselected`/`this_way` so a sampled world keeps internal frame consistency without adding new sampling constraints.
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

- **Inline size ceilings** (`managym/src/flow/game.rs:1296-1302`): `EffectFrame::revealed_in_library: Option<Box<BTreeSet<ObjectId>>>` adds at most 8 bytes inline (`GameState <= 4096`, `TrackedState <= 4136`, `Game <= 5248`), and `Effect::ShuffleAndPlace` is smaller than existing `Effect::Move`/`SelectCards` (`size_of::<Effect>()` unchanged). Verify with non-test `cargo check --manifest-path managym/Cargo.toml`.
- **Hot-path performance (Engine Budget)**: When both `library_top_exposure` and `frame.revealed_in_library` are `None` (the common case), the pre/post-index retirement check takes two `Option::is_none` checks with zero heap allocation and zero library scan.
- **Snapshot & replay recovery**: Restoring a `GameSnapshot` at a mid-resolution choice (Spinner of Souls optional modal, Cruel Tutor / Campus Guide card selection) and replaying the exact recorded `Command` reproduces identical `search_state::witness`, renewed `ObjectId` generation, viewer `PublicId`, and `CardRevealed` history. Cold replay (`to_replay_json` / `from_replay_json`) verifies state digests end to end.
- **Privacy boundary**: Instruction reveals never leak into `VisibleObjects` or `HiddenCommitments` beyond existing public/viewer evidence, and `ShuffleAndPlace` never lets `refresh_visible_cards()` observe or leak the random card beneath a placed top card.
- **Security review**: Not needed — no auth, secrets, network/outbound data, or untrusted external inputs.

## What goes

- **Deleted**:
  - `Game::shuffle_library_with_selection` (`managym/src/flow/zones.rs:269`): replaced by `shuffle_library_in_frame` (full shuffle) and `shuffle_and_place_in_library` (CR 701.24b excluded-card shuffle + placement).
  - The old unretired equality assertion `assert_eq!(library(&s, 0)[0], pinned[0], "the Forest is on the bottom")` in `managym/cards/tests/cards/fdn.rs:5187` (turned into the retirement + snapshot-restore witness), plus the raw `ObjectId`-equality comparisons on randomly reordered revealed cards in `fdn.rs:5207-5211`, `fdn.rs:5237-5240`, and buried Campus Guide selection in `stx.rs:759` (updated to assert physical `CardId` continuity and `ObjectId` retirement).
- **Exclusions**:
  - No changes to `managym/__init__.pyi` or `manabot/` public API (`scripts/public_api.py check` stays clean).
  - No `token_renames.rs` changes (`Effect::ShuffleLibrary` stays live as a unit variant).
  - No `MATCH_STATE_HASH_VERSION` bump (stays `42`; new `EffectFrame` field is omitted when `None`).
  - No changes to historical frozen conformance receipts or `managym/tests/fixtures/cr_examples.jsonl` (701.20d / 701.24b have no unreviewed/bug rows in the CR worked-example ledger).

## Passes

### Pass 1: Instruction-scoped revelations & CR 701.20a/d retirement (proves `EffectFrame` scoping & size ceilings)
- Add `impl<T: ExactIds + ?Sized> ExactIds for Box<T>` in `managym/state/src/game_object.rs`.
- Add `EffectFrame::revealed_in_library: Option<Box<BTreeSet<ObjectId>>>` with helper methods (`record_library_reveals`, `take_library_reveals`, `merge_live_library_reveals`), wire `child_scope` ownership transfer, `run_payment_frame` merge-back + pruning on `Frame | Selection | Pass | Event | ResolutionPayment`, `interchangeable.rs` marking, and `selection_sampling.rs::rebind_frame_selection`.
- Record still-live library reveals at `Effect::RevealUntil`, `Effect::Reveal`, `Effect::RevealLibraryTop`, `Effect::SeparatePiles { public: true }`, `Decision::PartitionPiles`, `Effect::OpponentChoosesRevealed`, and `Effect::MillUntil`.
- Unify reorder & shuffle retirement across `zones.rs`, `decision.rs`, `resolution.rs`, and `proposed_event.rs` using the zero-allocation-fast-path pre/post-index helper (handling multi-card `BottomRandom`, `Scry`, `OrderLibrary`, and full shuffles returning a revealed card to its old rank).
- Turn `foundations_5f_spinner_of_souls` into the retirement + snapshot-restore witness; update the multi-card `BottomRandom` assertions in `fdn.rs`; add directed tests covering declined trigger, card already in its final place (1-card library), private look (no retirement), shuffled revealed card returning to its old rank, and reveal expiry after the resolving instruction finishes.
- Verify non-test `cargo check --manifest-path managym/Cargo.toml` (inline `size_of` ceilings) and run targeted debug tests (`fdn`, `d_g`, engine rules/resolution tests).

### Pass 2: CR 701.24b excluded-card shuffle-and-place & compound exposure boundary
- Add `ZoneManager::shuffle_library_excluding` in `managym/state/src/zone.rs`.
- Add `Effect::ShuffleAndPlace { what: ObjectSelector, end: LibraryEnd }` + `Effect::shuffle_and_put_in_library` in `managym/state/src/ability.rs` (including `visit_selector` / `target_spec`), `ability_description.rs`, and `cards/tests/cards/observability.rs`.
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
- Update `docs/engine.md` (and `managym/README.md` if affected) for instruction-scoped library revelations and CR 701.24b excluded-card shuffle-and-place.
- Run validation: `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`, `uv run --no-project python scripts/card_tests.py`, `uv run python scripts/public_api.py check`, `cargo test --manifest-path managym/Cargo.toml --test semantic_conformance_tests`, targeted Python snapshot/Academy tests, and release `bench_steps` / `bench_search` digest check against `managym/perf/baseline.json`.
