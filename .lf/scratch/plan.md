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
   - Backed by `ZoneManager::shuffle_library_excluding` (`managym/state/src/zone.rs`), which leaves the excluded `CardZoneEntry` rows at their ranks in `ZoneType::Library` and shuffles only the remaining entries with `&mut state.rng`. Placement afterwards moves the excluded cards, so its before/after rank comparison decides whether a revealed selection retires.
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

### Pass 1: done in `00fc8a2b74`
Instruction set on `LibraryExposure`, `Game::reveal_in_library` recording verb, `end_instruction_reveals` via `FrameCompletion::ends_instruction`, priority `debug_assert!` in `tick`, whole-operation bottom/scry placement (`put_on_bottom_of_library_in_order`; `put_on_bottom_of_library` deleted). Directed engine tests in `src/flow/resolution_tests.rs` (shuffle at old rank, expiry, private look, shifted-unplaced stays live, bottom whole-op incl. pushed-up, replacement shuffle via `proposed_event.rs`). Passing: `managym-engine --lib` (751), all `managym-cards` roots, all `managym` integration tests except `semantic_conformance_tests` (`frozen_ur_vs_gw_5eed`, `frozen_gw_vs_ur_5ef0` trace digests move, as expected from ObjectId renewal of revealed library cards; record in Pass 3 and confirm commands/winners unchanged there). Also updated `known_decklist/tests.rs`, `hob.rs` (Getaway Barrel, Part in Friendship) and `stx.rs` Campus Guide to follow physical cards. `verify_plan.py run` deferred to Pass 3 (it gates semantic conformance). For Pass 2: `shuffle_library_with_selection` now also renews instruction-revealed selected cards, so Campus Guide's buried Forest already retires on reaching the top.

### Pass 2: done in `9dbd1c25c5`
`ZoneManager::shuffle_library_excluding` + `Game::shuffle_library_excluding` (replaces deleted `shuffle_library_with_selection`; `shuffle_library` = empty exclusion), `Effect::ShuffleAndPlace`/`shuffle_and_place` (selector visit, target_spec, description, observability witness, `EFFECT_VARIANTS` 106), four cards migrated. Deviation from plan: excluded cards keep their ranks during the shuffle instead of being reinserted at `end`; placement is then plain `reorder_library_cards`, whose before/after rank comparison is what retires a moved revealed selection (reinserting at `end` first would hide the rank change). Tests: `resolution_tests.rs` `cr_701_24b_*` (N-1 RNG parity, retire remainder reveals/moved selection/top-selection stays, empty selection = full shuffle); `por.rs` Cruel Tutor + Melek (top selection no re-reveal, buried selection only reveal, both seats' observations, snapshot+Command replay witness); `stx.rs` Campus Guide + Melek. Passing: engine lib (754), card roots n_r s_z fra hob d_g fdn observability catalog, rules/engine/search/possible_worlds/interchangeable/content_pack/match_state_hash. `semantic_conformance_tests` now fails on every frozen case plus the inventory's `content_digest` (expected: four definitions changed) — Pass 3 records them. Cold `to_replay_json` witness not in card tests (Scenario snapshots have no replay provenance); Pass 3's authored-match parity receipts cover cold replay.

### Pass 3: done in `d110f221fa`
Rebuilt cp313 extension (atomic swap); Academy fixtures moved digests/match ids only. New `library-reveal-shuffle-boundaries` receipts: semantic (14 cases, 2,810 commands, outcomes unchanged; trace/state digests move), authored match (174 Commands, offers, viewer observation digests, winner unchanged; state witnesses move), parity (1,050 viewer comparisons agree). Docs (`docs/engine.md#zones`, `managym/README.md`, `cards/AGENTS.md`) match built behavior. Passing: `semantic_conformance_tests` (20), `cargo fmt --check`, `card_tests.py`, `public_api.py check`, `generate_authored_match_receipt --check`, release `bench_steps`/`bench_search` digests equal `managym/perf/baseline.json` (no baseline change), `verify_plan.py run --base 91fa97c740` in 328 s (merge base with main; `d75919d907` predates the main sync and would pull main's cost-modification diff into scope). All planned passes built.

## Docs updated

- `docs/engine.md` (`#zones`): instruction-scoped library reveals (CR 701.20a, 701.20d) with the `Spinner of Souls` example, and CR 701.24b excluded-card shuffle-and-place (`Effect::ShuffleAndPlace`) with the `Cruel Tutor` / `Campus Guide` + `Melek, Izzet Paragon` example.
- `managym/README.md`: `Effect::ShuffleAndPlace` (`Effect::shuffle_and_place`) authoring and visibility boundary alongside `Effect::Move.library_end` / `ShuffleLibrary`, plus active library reveals under `Indistinguishable objects`.

## Review targets

None open. Concept review 2 (built, at `fb7ad9d5fe`) found all five targets from review 1 met: no reveal set on `EffectFrame`, one predicate, one clearing site with the priority assert, a frame-less replacement shuffle test, no ordering branch in `Effect::ShuffleAndPlace`, shifted bystanders stay live. Page: `.lf/scratch/concept-review.page.html`.

## Deferred findings

For `ship-review`:

- **Fold recording into `reveal_cards`** (this work, ~10 lines). All four `reveal_cards` callers follow it with `reveal_in_library` on the same slice (`decision.rs:3990`, `decision.rs:4914`, `resolution.rs:3036`, `resolution.rs:4022`). `reveal_library_top` stays separate: the continuous reveal in `knowledge.rs` calls it and must not enter the instruction set.
- **`ShuffleAndPlace` description** (this work, small). `ability_description.rs:2826` builds the text with `"p{}"` and `[1..]` and repeats the selector. Printed wording is "shuffle and put that card on top".
- **Shuffle allocation** (note). `ZoneManager::shuffle_library_excluding` allocates two vectors on every library shuffle. Digests match the baseline; Engine Budget timing is left to CI. An empty-exclusion fast path fixes it if it shows.
- **`library_top_exposure` name** (separate outcome, for a person). The field, accessors and serialized key keep the old name so `MATCH_STATE_HASH_VERSION` stays `42`. Rename with the next hash-version bump.
- **Nested `Continue` frame** (speculative note). `ends_instruction` counts `Continue` as a root completion. No `Continue` frame runs inside a resolution today.
- **Reference engines.** XMage (`SearchLibraryPutOnLibraryEffect`) and Forge (`ChangeZone` with `LibraryPosition$ 0`) each model the tutor as one effect and shuffle the found card before moving it. Phase was not read.
