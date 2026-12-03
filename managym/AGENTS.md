# Managym agent guide

## Rust commands and bindings

- After a Rust edit, rebuild from `managym/`:
  `uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels`.
  Choose the wheel for the active interpreter and platform (cp312 and cp313
  differ). Copy the extension into `managym/` under its original filename.
  Write a new file and rename it atomically to avoid macOS killing imports of
  an overwritten mapped extension.
- From `managym/`, `cargo check -p managym --features python` checks bindings
  without linking. Maturin supplies the macOS flags for dynamic Python symbols.
- From root, run `cargo fmt --manifest-path managym/Cargo.toml --all` to
  format every workspace member.
- Keep the top crate's `lib` definition inline in `managym/Cargo.toml`.
  Maturin can prune `[lib]` when staging Python and Rust in the same directory.
  Verify that the unpacked sdist selects `managym/src/extension.rs`.
- Register private functions on `managym._managym` with `setattr`. PyO3's
  `add_function` appends to `__all__`, which the top-level package re-exports.

## Decision ownership

`TurnState.active_player` / `Game::active_player()` identifies whose turn it is.
Native `Decision.player()` and `Action.player()` identify whose rules decision,
actions and resources apply. Published `ActionSpace.player` identifies the
chooser: `publish_action_space` resolves control once from the legal actions.
Env dispatch, observations and Command/offer actors read that chooser directly;
never remap it again. Player control grants in-game inspection through native
`shares_information`, never private sideboard access or outside-game selection.

A `ForPlayer` instruction changes who performs its effects. The resolving
spell or ability keeps its controller across that scope and any choice in
it. Discard replacements use that controller to determine who caused the
discard, including a discard paid during resolution.

Use `decision` and `decision_group` vocabulary in new core code.
`semantic_decision_frame_json` and `execute_semantic_command_json` project
the action-aligned `decision_surface` without choices and reject nonempty
`Command.answers`. Grouped input (`flow/decision_group/`, `managym.decision_group`,
Academy `decision_group_command`) compiles typed choices to sequential native
`Action`s on a clone before live execution. Action spaces, observations and
digests stay the same. Record the native Command with its object preconditions.
Academy's presentation Command uses a separate revision scope.

Native snapshot v1 cold replay reads action indices or Commands. Issued object
candidates bind the entire action-aligned offer projection, and the final state
digest includes the current action space. When changing declaration offers,
exercise a recorded object-bound Command through cold restore.

Native heuristic selection consumes the live viewer `Observation`, including
`action_space.focus` (source identity for target/cost decisions). Canonical viewer
JSON omits that focus; a `toJSON`/`from_json` round trip is not an equivalent
selector input. Replay decisions to retain the live projection.
Combat damage assignment uses `Modal` with obligation code 32. The offers
carry the amount in `mode_index` and focus the attacker and the current
blocker. `division_amount` carries announced spell and ability target shares.
`Observation::for_player` omits presentation events; built-in stepping retains
the last live projection's events so combat history survives scalar calls and
exact forks. Player policies belong to Env/VectorEnv chooser seats, separate
from rules/deck PlayerConfig and world identity.

Optional statistics and private recording share native setup, movement and
committed-choice facts. Search clones omit those sinks and their copy provenance;
transactional rollback snapshots must restore them. Training supplies recorder
paths and phase markers; engine recording never discovers training scope.
Install retained vector roots with `reset_each_into_buffers(setups, seeds=seeds)`.
An ordinary reset followed by a seed reset creates a separate interrupted game
in recording and statistics. An explicit `SlotLoad.fresh(seed=...)` names one
backfill game and leaves the slot's automatic seed sequence alone. Configure
`decision_events=True` when detached decision views need the last step's events.
Enable native statistics before the first reset.

`protocol/*.schema.json` has no generator. Patch the files when a protocol
type changes; the Rust schema tests compare them byte for byte with what
`schemars` derives. A resolution payment's focus (ward, "unless pays") is the
permanent's `object_id`, never its permanent id. A battlefield activation
offer focuses the permanent's `id`. An activation from another zone focuses
the card's object id.

## Observations and policy input

- From 0.3.0, policy input is v11 and always records
  `ObservationConfig.policy_input_version` in checkpoints, replays and
  saved configs. A missing version means v1. Raise `UnsupportedPolicyInput`
  naming `v0.2.6` for v9-v10 and `ac601834d` for v1-v8.
  V11 includes `player_turn_state` and `card_turn_state`. Card rows cover
  cards outside the battlefield and stack. Permanent rows carry effective
  `CharacteristicsData`, object identity and token status. The `stack`
  holds every spell (`SpellData`) and ability (source references only).
  The permanent or spell's card id indexes that same row for focus,
  relations and history. Each game thing has one row.
- Open-ended vocabularies (counter kinds, added subtypes, set names, used
  abilities, continuous-effect records, copy effects and their exceptions) are
  fact rows, never columns. Active effects are shared records: `effects`
  headers own bounded offset/count slices into `effect_details` and
  `effect_members`; members keep one-based public object joins. Detail and fact
  rows carry learning-token kinds and exact signed i32 values in two 16-bit
  halves; raw storage identities never enter these tokens. A stacked activation
  owns its chosen effects; catalog joins are observation provenance, never
  resolution lookup authority.
- Overflow raises typed capacity errors. Only `action_overflow=first-legal`
  may truncate policy input. The TLA pilot uses 64 slots and aggregate
  replay-linked diagnostics (Jack Heart, 2026-11-04). Native legality and
  Academy retain all choices. An omitted overflow policy means error.
- Model and name observation fields after Comprehensive Rules state. Expose
  new state in policy input, LLM text and learning tokens together. Serialize
  wire and checkpoint enums by name in Observation JSON, or append integer
  discriminants. Append named policy columns and retain legacy coarse columns.
  Derive buffers from `ObservationSpace.layout`, validate keys and companion
  shapes before encoding and read by native name (`column("facts", "value")`).
  Test new columns on a constructed position. The sole encoder lives in
  `managym/src/agent/`. `managym/cards/tests/cards/observability.rs` guards
  each `Observation` field's tensor or fact mapping.
- `MatchConfig.decklists` and Academy `GameConfig.decklists` set native
  `GameSetup.decklists` (open by default). `GameState.disclosure` governs
  observations through `Game::decklist_known`. Keep search evidence on `Game`,
  keyed by the player who learned it. Bind a branch's sampling authority to
  the player who supplied the hypothesis. Search and possible worlds check
  `Game::require_sampling_authority`. Closed opponent rows are zero in the
  policy's `decklists` block (2 seats × max cards × 5).
  Academy's server keeps a closed opponent's deck name, the matchup's asset pack
  and unseen definition names out of its frames and viewer trace exports.
  Record reveals at their rules site and update the ledger before moves or
  shuffles erase evidence. Use the same viewer evidence, including known live
  captures, to report and sample a deck. Deal the opponent's unseen hand,
  library, face-down exile and manifests jointly from the remaining deck copies,
  respecting each slot's constraints. Unexposed pending moves keep their source
  zones and draw their printings from that deal.
- Face-down exile can emit `CardMoved` before the caller attaches its
  concealed play grant. Public board capture must honor the event's
  `face_down` marker or wait for the grant. `is_face_down_in_exile` reads grants.
- Naming is ordinary native decisions: `Decision::NameCard` holds a
  `NameScope`; scopes over `NAME_BRANCHING` (64) names offer balanced groups of
  eligible names, and only a name choice commits. `name_candidates[A,5]` at
  ordinary action capacity holds the name row, an optional definition
  reference, then a group's first and last name rows, all one-based, and an
  artifact-only flag. Policy group means use the eligible name rows. Names are
  not game objects; do not use card slots or invent definitions for them.
- Fact and shared-effect ids read the card encoder's token rows
  (`ModelConfig.record_vocabulary="catalog"`, the fresh default). Register hashed fact and shared-effect names in native
  `agent/record_vocabulary.rs`. Program admission uses the union of
  `catalog_tokens()` and `runtime_tokens()`, including every program token
  aliased by a record name. Decision-memory names live in native
  `agent/decision_memory.rs` and have their own rows when enabled.
  Schema-specific labels use an owner prefix (for example `OpponentMemory::Role`):
  the token namespace is shared, and an unprefixed label can collide with an
  existing rules field that has a different token meaning. Optional model
  capabilities select their catalog rows explicitly so disabled capabilities
  do not grow the default model's lookup buffers or parameters.

Native `PlayerConfig::new` bypasses deck admission for fixed/test setups.
Admission-rejection fixtures mark the config as submitted (`submit_to_world`).

- Native isolated failure receipts name `AgentError` / `NativePanic`; PyO3
  class names are `PyAgentError` / `PanicException`. Catch the former through
  its public export `managym.AgentError` (there is no `managym.PyAgentError`).
  Replay compares these through
  `managym.replay.matches_retained_error`, retaining original class names and
  full vector diagnostic payloads in evidence.
- `encode_observation_batch` and vector and rollout-pool writers raise
  `managym.ObservationCapacity` (`ValueError`, message
  `observation capacity exceeded: …`) for overflowing observation buffers.
  Collectors count by that type and propagate other failures. Vector steps
  record `ObservationCapacity` on recovery and raise `AgentError` otherwise
  (retained as `PyAgentError`).

## Debug tests and engine budget

- **Engine Budget** compares release `bench_search` and `bench_steps` with
  `managym/perf/baseline.json` on one runner. A >10% slowdown or digest
  change fails CI. For a moved digest, accepted cost, kept speedup or broken
  reference build, adopt the PR's run with `scripts/engine_budget.py record --reason`.
  Match Cargo package selection for local receipts. Workspace defaults enable
  `fixtures` on these examples. `-p managym` uses package defaults.
  [Engine performance budget](../docs/development.md#engine-performance-budget)
- To stay under the `size_of` ceilings in `managym/src/flow/game.rs`, box
  cold fields (`Option<Box<...>>`). Keep hot tables such as `ZoneManager.slots`
  inline to avoid indirect lookups and allocations on each `GameState::clone`.
- **Validate in debug before landing.** CI runs the dev profile (opt-level 1
  with debug assertions) using `cargo nextest run --profile ci --ignore-default-filter`.
  Use the same 5-minute timeout and ignore the default filter for every Rust
  check. Explicit filters still apply. Set `CARGO_BUILD_JOBS=2` and
  `--test-threads 2` (nextest's `-j` means test threads). Use
  `--tool-config-file` for a fresh report store per run. Debug checks cover
  invariants release and Clippy can miss, such as `create_token` requiring a
  token catalog key instead of a card key or printed name.
- From `managym/`, check card edits with `cargo check -p managym-cards`.
  Run the affected card test roots together and add directed rules tests for
  engine or state changes. CI runs the full suite. Mount behavior files under
  Cargo's active root with unconditional `#[path]` and a module name matching
  the file stem. [Card test roots](cards/tests/cards/README.md)

## Objects, zones and layers

`ObjectId` names a single zone appearance (CR 109) and goes stale on any
zone change (CR 400.7), including stack to battlefield. Use it for targets,
event subjects and "that creature". `CardId` names the physical `Card` for
the whole game (CR 108), for ownership and "that card". Bridge only through
`GameState::object_of(card)` and `card_of(object)`. Tokens and spell copies
have no card. Read departed appearances from `ObjectLkiLog`.
A zone move creates and returns a new object id. `ZoneManager::successor(old)`
finds the result of its one next move (CR 400.7e, j). Facts cross zones only
as `CarryOver` fields citing their CR 400.7 sub-rule. Keep slots private and
never build an `ObjectId` from a number. Tests use `now`, `zone_of`,
`permanent_of` and `move_card` to follow cards through engine moves. Stale ids
cannot move the new object or match its event. Native capture tracks physical
copies independently of rules events. Use `capture_object_move` for quiet
transitions, including each meld component and a token ceasing to exist.
[Objects and zones](../docs/engine.md#objects-and-zones)

`GameState::object` and `state[object]` check appearance identity against the
zone manager; `ObjectVec` has no object-id or card-id indexing. Zone-entry
code alone uses `entry_object` before placement (new tokens and outside-game
cards), still checking the allocated generation. Departed-source consumers
read LKI and `source_base`/`source_face` definition provenance, never a later
appearance's copy state. Recorded spell, mill and discard predicates use
`recorded_object_matches_predicate` after their captured appearance departs.
`AbilitySource` holds one id and the creator's exact
reference presence; v16 serialization projects both historical source fields.

A permanent's characteristics after continuous effects (name, types, colors,
keywords, static/triggered/activated abilities, power/toughness) are one view,
`Game::characteristics(id)`, which applies static abilities and effect records
in layer, dependency and timestamp order; callers read its fields, and rules
questions (`permanent_can_tap`, lethal damage) use it rather than re-deriving.
Its `activated_abilities` follow layer/timestamp order; activation, payment and
offer code indexes only that list, never `card.activated_abilities`. Resolution
consumes the effects captured at activation. `flow/layers.rs::evaluate_board` evaluates
the board without calling the public view; `flow/statics.rs` caches that board
and finalizes activation costs and dynamic mana outputs. Each immutable view is
shared as an `Arc<Characteristics>`. Whole-board readers use `characteristics_many`
(or internal `with_layer_board`/`with_layer_view` for non-reentrant borrowed reads
and `layer_views` when activation finalization is unnecessary), preserving
their input order and validating the shared board once per immutable scan.
`Game::state` is a `TrackedState` with
`Revisions` (`characteristics`, `mana_pools`, `tapped`, `triggers`): `DerefMut`
advances every counter, and its typed accessors (`tap`, `mark_damage`,
`events_mut`, `move_object`, `mana_pool_mut`, ...) advance only the counters
their field feeds. Tap/untap advances `tapped`; layers retain their board only
when no discovered scope, condition or value predicate reads tap state. Removing
a stun counter also advances `characteristics`. Route a hot write through a typed accessor only when no
layer, static condition or trigger source reads the field; debug builds
recompute every cached view and index on read and assert they match, so a
misclassified accessor fails `cargo test` in debug. A `BoardScan` narrows this
for the raw layer board only: it validates the board when it begins, and its
shared borrow excludes writes, so reads inside it skip the repeat. Hold one
across `&self` code that reads the board per source or per ability. Continuous-effect records
live in `EffectRecords` (indexed by affected object and player); trigger
sources are looked up per event kind through `TriggerIndex`
(`flow/triggers.rs`), invalidated by trigger and layer dependencies; departed-object
facts are an `ObjectLkiLog`. A cloned `Game` carries these caches.
Stacked abilities keep an exact source object across zone changes.
Live trigger and layer sources use the exact object. Battlefield triggers retain
their source’s battlefield LKI. Command-zone emblems get their controller from
their zone and their abilities from the emblem definition. Their display label
is separate from their rules name.
Layer rebuilds reuse immutable copiable source objects and static plans, bound to
exact definition identity, appearance and timestamp; copy/transform definition
changes invalidate that source. Intermediate layer objects detach on writes.
Conservative characteristic read/write summaries skip impossible dependency
probes; plausible pairs still compare instructions and generating-ability
existence. Debug rebuilds source plans independently and checks skipped pairs.
Static abilities of one source share a timestamp and apply in definition order,
so a definition lists an ability loss before the grant it keeps (Honest Work).
A change that lasts until end of turn, or for any other duration, is an
`Effect::ApplyContinuous` record (`state/effect.rs`; expiry in
`flow/effects.rs`), never a new `Permanent` or `Player` field.
