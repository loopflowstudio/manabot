# Managym engine agent guide

## Rust commands and bindings

- Run Cargo and Maturin builds sequentially across checkouts. Use `CARGO_BUILD_JOBS=2` and `--test-threads 2` for nextest or test binaries.
- Rebuild the Python extension from `managym/`:
  ```sh
  uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels
  ```
  Extract the matching interpreter `.so` into `managym/` and replace atomically (`mv`) to avoid macOS codesign `SIGKILL`.
- Check Python bindings without linking via `cargo check -p managym --features python` (maturin supplies macOS Python linker flags).
- Always validate Rust changes in debug (`CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --test-threads 2 --ignore-default-filter`; `-j` aliases test threads, not build jobs): `debug_assert!` compiles out of release builds.
- Match Cargo package selection when comparing local release benchmarks: workspace default members enable `fixtures`, whereas `-p managym` uses only package defaults.

## Decisions, replay, and observations

- Surface broken runtime invariants as `Result<_, AgentError>` (with optional `debug_assert!` for local failures), never `expect`/`panic!` that kills a Python training worker.
- `active_player` is turn owner; `Decision`/`Action.player()` is rules owner; `ActionSpace.player` (resolved once in `publish_action_space`) is chooser — read it directly, never remap.
- Give fixtures distinguishable objects for live choices (trivial skipping folds a single offer); use `combat_priority_setup` for combat priority windows under trivial skipping.
- Inside `ForPlayer`, the resolving spell/ability keeps its controller across nested choices; discard replacements check that controller, including resolution-paid discards.
- Prefer `decision` / `decision_group` over `offer` in new core engine code. When changing declaration offers, test a recorded object-bound `Command` through cold snapshot restore.
- Canonical viewer JSON strips `action_space.focus`; never feed a `toJSON`/`from_json` round-trip to native heuristics — replay decisions to preserve live projections.
- Search clones omit statistics/recording sinks and copy provenance; transactional rollback snapshots must restore them.
- Install retained vector roots with `reset_each_into_buffers(setups, seeds=seeds)`; an ordinary reset followed by a seed reset logs a spurious interrupted game.
- Focus convention: resolution payments (ward/"unless pays") and off-battlefield activations focus `object_id`; battlefield activations focus `permanent.id`.
- Scene reader binds either card-frame layout from checkpoint metadata and fingerprints their shared projection contract; other layouts need their writing revision.
- Native priority orders every spell cast before pass, so a sampled pass confirms the retained action prefix still contains all cast offers.
- Open-ended vocabularies (counter kinds, added subtypes, set names, used abilities, continuous effects, copy effects/exceptions) belong in fact rows, never fixed columns.
- A stacked activation owns its chosen effects (catalog joins are observation provenance, never resolution authority); project effective activated abilities with `cards::tokens::public_activation` before encoding text.
- Model rules state and observations directly after the Comprehensive Rules, not derived consequence flags. Extend wire/checkpoint enums by name (or append integer discriminants) and map new variants to append-only named columns, preserving legacy coarse columns for stored checkpoints.
- Record hidden-info reveals at their rules site and update the viewer ledger before moves/shuffles erase evidence. Deal unseen opponent hand/library/face-down exile/manifests jointly respecting slot constraints; unexposed pending moves keep source zones.
- Face-down exile can emit `CardMoved` before the look-at effect resolves — public board capture must honor `face_down`. Only `FaceDownExile` grants look-at permission; play grants never do.
- Card names (`Decision::NameCard`) are not game objects; never allocate card slots or invent definitions for them.
- `PlayerConfig::new` bypasses submitted-deck admission; admission-rejection fixtures must call `.submit_to_world()`.

## State, identity, and performance

- Stay under `flow/game.rs` `size_of` ceilings by boxing cold fields (`Option<Box<...>>`), never hot tables like `ZoneManager.slots`.
- Hold `ObjectId` for "that creature"/targets/events and `CardId` for ownership/"that card"; facts cross zone changes only as a `CarryOver` field citing its CR 400.7 sub-rule, never hand-copied.
- Route internal `flow/` zone moves through `LatestAppearance` (`move_appearance` / `move_object_with_entry`) and object cessation through `cease_object`, keeping `DepartedObject` for LKI reads; call `capture_object_move` for other quiet zone transitions (including each meld component) so physical-copy capture stays continuous.
- Departed-source consumers read LKI and `source_base`/`source_face` provenance, never a later appearance's copy state; recorded spell/mill/discard predicates use `recorded_object_matches_predicate`.
- Debug `TrackedState` revalidates the raw layer board and trigger index on the first read after a write. Combat declaration queues and declined lists do not count as writes and must never feed a layer, static, or trigger source.
- Definition-derived statics on a source apply in definition order (e.g., Honest Work's loss before grant). Granted statics keep acquisition order when attachments renew timestamps ([Layer 6](../docs/engine.md#layer-6-keyword-timestamps)).
- Any duration-bounded change ("until end of turn", etc.) is an `Effect::ApplyContinuous` record (`state/effect.rs`), never a new `Permanent` or `Player` field.
