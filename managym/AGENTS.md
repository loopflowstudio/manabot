# Managym engine agent guide

## Rust commands and bindings

- Run Cargo and Maturin builds sequentially across checkouts. Use `CARGO_BUILD_JOBS=2` and `--test-threads 2` for nextest or test binaries.
- Rebuild/install `managym/_managym*.so` atomically (avoiding macOS codesign `SIGKILL`) via `uv run python scripts/build_managym_extension.py` (defaults `CARGO_BUILD_JOBS=2`, falls back to `uv run --extra play maturin`).
- Check Python bindings without linking via `cargo check -p managym --features python` (maturin supplies macOS Python linker flags).
- Validate Rust changes in debug (`cargo nextest run --profile ci --ignore-default-filter` with those concurrency flags); `-j` is test threads, not build jobs.
- Match Cargo package selection when comparing local release benchmarks: workspace default members enable `fixtures`, whereas `-p managym` uses only package defaults.

## Decisions, replay, and observations

- Return broken runtime invariants as `Result<_, AgentError>` (optional `debug_assert!`), never `expect`/`panic!`.
- `active_player` is turn owner; `Decision`/`Action.player()` is rules owner; `ActionSpace.player` (resolved once in `publish_action_space`) is chooser — read it directly, never remap.
- Give fixtures distinguishable objects for live choices (trivial skipping folds single offers); use `combat_priority_setup` for combat priority windows.
- Inside `ForPlayer`, the resolving spell/ability keeps its controller across nested choices; discard replacements check that controller, including resolution-paid discards.
- Prefer `decision` / `decision_group` over `offer` in new core engine code. When changing declaration offers, test a recorded object-bound `Command` through cold snapshot restore.
- Canonical viewer JSON strips `action_space.focus`; never feed a `toJSON`/`from_json` round-trip to native heuristics — replay decisions to preserve live projections.
- Search clones omit statistics/recording sinks and copy provenance; rollback snapshots restore them. Use `fork_unobserved` for rollouts/rules probes, `fork_observed` for previews/presentation, and `Game::clone` only when pending events and viewer history must survive.
- Install retained vector roots via `reset_each_into_buffers(setups, seeds=seeds)`; a plain reset then seed reset logs a spurious interrupted game.
- Focus convention: resolution payments (ward/"unless pays") and off-battlefield activations focus `object_id`; battlefield activations focus `permanent.id`.
- Scene reader binds either card-frame layout from checkpoint metadata and fingerprints their shared projection contract; other layouts need their writing revision.
- Native priority orders every spell cast before pass, so a sampled pass confirms the retained action prefix still contains all cast offers.
- Open-ended vocabularies (counters, added subtypes, sets, used abilities, continuous/copy effects) belong in fact rows, never fixed columns.
- A stacked activation owns its chosen effects (catalog joins are observation provenance, never resolution authority); project effective activated abilities with `cards::tokens::public_activation` before encoding text.
- Model rules state/observations directly after the CR, not derived consequence flags. Extend wire/checkpoint enums by name (or append discriminants); keep legacy `v11` policy inputs frozen for `0.4.0` removal (project new state into `Observation`, `Experience`, `Scene`, `text_observation`, `Academy`).
- Record hidden-info reveals at their rules site and update the viewer ledger before moves/shuffles erase evidence. Deal unseen opponent zones (hand/library/face-down exile/manifests/morphs) jointly respecting slot constraints; unexposed pending moves keep source zones.
- Face-down exile can emit `CardMoved` before look-at resolves — public board capture must honor `face_down`. Only `FaceDownExile` grants look-at permission, never play grants.
- Card names (`Decision::NameCard`) are not game objects; never allocate card slots or invent definitions for them.
- `PlayerConfig::new` bypasses submitted-deck admission; admission-rejection fixtures must call `.submit_to_world()`.

## State, identity, and performance

- Stay under `flow/game.rs` `size_of` ceilings by boxing cold fields (`Option<Box<...>>`), never hot tables like `ZoneManager.slots`.
- Hold `ObjectId` for "that creature"/targets/events and `CardId` for ownership/"that card"; facts cross zone changes only as a `CarryOver` field citing its CR 400.7 sub-rule, never hand-copied.
- Keep dense `CardDefId`s in hot loops; key external hashes, fixtures, receipts, and model/replay boundaries by stable card key + referenced definitions, and shard checked-in card metadata/rulings by set so card PRs never collide or shift IDs.
- Route `flow/` moves through `LatestAppearance` (`move_appearance`/`move_object_with_entry`) and cessation through `cease_object` (keeping `DepartedObject` for LKI); call `capture_object_move` on other quiet transitions (incl. meld).
- Departed-source consumers read LKI and `source_base`/`source_face` provenance, never a later appearance's copy state; recorded spell/mill/discard predicates use `recorded_object_matches_predicate`.
- Combat declaration queues and declined lists are not `TrackedState` writes and must never feed a layer, static, or trigger source.
- Definition-derived statics apply in definition order (e.g., Honest Work loss before grant); granted statics keep acquisition order when attachments renew timestamps ([Layer 6](../docs/engine.md#layer-6-keyword-timestamps)).
- Card-definition AST types in `state/src` derive/implement `Walk` (`managym_state::walk`); readers walk the typed AST via `Visitor`, never `serde_json::to_value`.
- Any duration-bounded change ("until end of turn", etc.) is an `Effect::ApplyContinuous` record (`state/effect.rs`), never a new `Permanent` or `Player` field.
