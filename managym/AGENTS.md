# Managym agent guide

## Rust commands and bindings

- Run local Cargo and Maturin builds sequentially across the checkouts you
  compare. Export `CARGO_BUILD_JOBS=2` and pass `--test-threads 2` to nextest
  or to the test binary after `cargo test --`.
- After changing Rust under `managym/` (the engine, `state/` or `cards/`), rebuild
  from `managym/` with the root uv project:
  `uv run --project .. --extra play maturin build --release -i ../.venv/bin/python -m Cargo.toml -o target/wheels`,
  then place the matching interpreter/platform `.so` from the wheel in
  `managym/`, preserving its filename (for example,
  `_managym.cpython-313-darwin.so` for the macOS development interpreter).
  Never copy a cp312 extension into a cp313 environment or vice versa.
  Replace it atomically (write a new
  file, then rename); overwriting a mapped extension in place can trigger macOS
  code-signature termination on subsequent imports.
- Use `cargo check -p managym --features python` from `managym/` to check the
  bindings without linking. Maturin supplies the macOS linker flags that let
  the extension resolve Python symbols at load time.
- Format all Rust workspace members with `cargo fmt --manifest-path managym/Cargo.toml --all`;
  formatting only the root package skips workspace members (`src`, `state`,
  `cards`, `tests/support`).
- Keep the top crate's `lib` definition inline in `managym/Cargo.toml`.
  Maturin prunes a `[lib]` table during source distribution assembly when the
  staged Python package and Rust crate share a directory. Check that Cargo
  still selects `managym/src/extension.rs` from the unpacked archive.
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

Use distinguishable objects in fixtures that need a live object choice.
The engine folds interchangeable objects into one offer, which automatic
decision skipping can take before the fixture observes it.
Rust `Scenario::new` fixtures expose forced passes by default. For rules tests
that use native trivial skipping and need to stop at a combat priority window,
`tests/support/game.rs::combat_priority_setup` gives the active player an untapped
basic land and enables mana floats.

A `ForPlayer` instruction changes who performs its effects. The resolving
spell or ability keeps its controller across that scope and any choice in
it. Discard replacements use that controller to determine who caused the
discard, including a discard paid during resolution.

Native `semantic_decision_frame_json` and `execute_semantic_command_json`
project the action-aligned `decision_surface` (no choices; rejects nonempty
`Command.answers`; prefer `decision` / `decision_group` vocabulary over `offer`
in new core engine code). Grouped input (`flow/decision_group/`,
`managym.decision_group`, Academy `decision_group_command`) compiles a typed
choice to sequential native `Action`s on a clone before stepping the live game
without widening action spaces, observations or digests. Recording preserves
the original native Command and its object preconditions; Academy's
presentation Command has a separate revision scope.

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

- From 0.3.0 onward, v11 is the published policy input
  (`ObservationConfig.policy_input_version`, always serialized): one row per
  game thing. Card rows hold cards outside the battlefield and stack;
  permanents own one effective `CharacteristicsData` projection plus object
  identity and token status; spells own a `SpellData` projection, and abilities
  carry only source references; the `stack`
  buffer holds every spell and ability. A battlefield object's or spell's card
  id indexes its permanent or stack row, so focus, relations and history name
  one row. Both `player_turn_state` and `card_turn_state` are part of v11.
  Checkpoints, replays and saved configurations must record v11. An omitted
  version in saved input means v1. Raise `UnsupportedPolicyInput` naming
  `v0.2.6` as the last release supporting v9-v10 and `ac601834d` as the
  last revision supporting v1-v8.
- Private Scene self-play writes Torch checkpoint containers with
  `policy_input: "scene"`, its model and decision settings, and the writer's
  learned word keys. Catalog definition coordinates select printed programs
  during host preparation. Scene names cards in naming decisions with public
  text tokens. Reopen the checkpoints through the Torch backend.
  Scene owns its native projection in `managym/src/scene/`. Its edge labels,
  prompt terms and constructed text declare their words in `scene/words.rs`.
  Scene admits its vocabulary after projection, while each decision still owns
  its text. Its token writers use the unchecked serializers so the debug v11
  vocabulary assertion cannot turn an unreadable Scene slot into a process error.
  Keep encoded printing vectors on the fixed inference owner and close the
  collection scope before stepping the optimizer. Fused Adam can update
  weights without advancing PyTorch version counters.
  Scene collects complete games with both seats learning. Its rolling save
  owns recovery, and its milestones publish raw and EMA policies.
  The ordinary Scene reader admits both card-frame layouts and binds the
  exact columns from checkpoint metadata. The arena fingerprints their shared
  projection contract because the opponent's registration sets policy seeds.
  Other Scene layouts need their writing revision. The public library
  continues to use v11 configuration and checkpoint admission.
- Open-ended vocabularies (counter kinds, added subtypes, set names, used
  abilities, continuous-effect records, copy effects and their exceptions) are
  fact rows, never columns. Active effects are shared records: `effects`
  headers own bounded offset/count slices into `effect_details` and
  `effect_members`; members keep one-based public object joins. Detail and fact
  rows carry learning-token kinds and exact signed i32 values in two 16-bit
  halves; raw storage identities never enter these tokens. A stacked activation
  owns its chosen effects; catalog joins are observation provenance, never
  resolution lookup authority. Project an effective activated ability with
  `cards::tokens::public_activation` before encoding its text. Its pricing
  context belongs to payment, and a grantor paying a cost is an object join.
- Fact, relation and capacity overflow raise typed capacity errors. Only
  `action_overflow=first-legal` may truncate policy input. The TLA pilot
  uses it with 64 policy slots and aggregate replay-linked diagnostics.
  Native legality and Academy retain all choices,
  and an omitted overflow policy means error. Native priority orders every
  spell cast before pass, so a sampled pass guarantees its retained action
  prefix still contains every cast offer.
- Model and name rules state and observation fields directly after the
  Comprehensive Rules, not derived consequence flags; new state reaches policy
  input, LLM text and learning tokens together. To extend an enum that crosses
  a wire or checkpoint boundary, serialize it by name in Observation JSON (or
  append its discriminant if integer-serialized) and map new variants into
  append-only named policy columns (keeping any legacy coarse column set) for
  stored checkpoints. Pass
  `ObservationSpace.layout` to encoding and derive buffers from it, validate
  keys and companion shapes before encoding, read columns by native name
  (`column("facts", "value")`), test new columns on a constructed position, and
  keep the sole encoder in `managym/src/agent/`;
  `managym/cards/tests/cards/observability.rs` enforces
  every `Observation` field's tensor or fact mapping.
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
- Face-down exile can emit `CardMoved` before the effect that lets a player
  look at the card resolves. Public board capture must honor the event's
  `face_down` marker. The `FaceDownExile` record answers both whether an
  exiled card is face down and who may look at it; play grants never do.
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

Native `PlayerConfig::new` creates a fixed/test setup and bypasses submitted-deck
admission. Admission-rejection fixtures must mark the config as submitted
(`submit_to_world`); otherwise an invalid deck can reach game construction.

- Native isolated failure receipts name `AgentError` / `NativePanic`; PyO3
  class names are `PyAgentError` / `PanicException`. Catch the former through
  its public export `managym.AgentError` (there is no `managym.PyAgentError`).
  Replay compares these through
  `managym.replay.matches_retained_error`, retaining original class names and
  full vector diagnostic payloads in evidence.
- An observation that does not fit its buffers raises
  `managym.ObservationCapacity` (a `ValueError`, message
  `observation capacity exceeded: …`) from `encode_observation_batch` and
  the vector and rollout-pool batch writers. Collectors that count capacity failures catch
  that type, never a message prefix, and propagate other failures. Vector
  steps keep raising `AgentError` for an unrecovered one (retained evidence
  names `PyAgentError`) and record `ObservationCapacity` when they recover.

## Debug tests and engine budget

- Engine speed is budgeted in CI: `Engine Budget` compares release
  `bench_search` and `bench_steps` against `managym/perf/baseline.json` on
  one runner (never across runners) and fails a PR >10% slower or with a
  changed digest. A moved digest, accepted cost, kept speedup or broken
  reference build adopts the PR's run with `scripts/engine_budget.py record
  --reason` ([engine performance budget](../docs/development.md#engine-performance-budget)).
  Match Cargo package selection when comparing local release receipts. The
  workspace's default members enable `fixtures` on these examples, while
  `-p managym` builds them with only the package's default features.
  To stay under inline `size_of` ceilings in `managym/src/flow/game.rs`, box
  cold or rarely populated fields (`Option<Box<...>>`), never an always-hot
  lookup table (`ZoneManager.slots`), which adds pointer indirection on every
  lookup and a heap allocation on every `GameState::clone`.
- **CI runs the Rust suite in debug, so validate in debug before landing.**
  The dev profile is opt-level 1 with debug assertions on; CI runs it with
  `cargo nextest run --profile ci --ignore-default-filter`, which terminates
  any test after 5 minutes.
  The diff verifier and CI keep the checked-in `ci` timeouts and use
  `--ignore-default-filter` for every Rust check. Explicit test filters still
  apply. `--tool-config-file` gives each nextest run a fresh report store.
  While editing cards, run `cargo check -p managym-cards` from `managym/`.
  Run the affected card test roots together, adding directed rules tests for
  engine or state changes. CI runs the full suite. [Card test roots](cards/tests/cards/README.md)
  Cargo names the active card test root. Mount behavior files there with an
  unconditional `#[path]` and the module name matching the file stem.
  `cargo test --release` alone is not enough: the engine guards its invariants
  with `debug_assert!`, which compiles out of release entirely, so a test can
  pass green in release and still fail CI. `create_token` is the live example —
  it `debug_assert!`s that the key resolves in the token catalog, so passing
  a card key or a printed name is release-silent and debug-fatal. Clippy does not
  catch this either.

## Objects, zones and layers

An `ObjectId` names one appearance of a card, token or copy in one zone (CR
109) and goes stale when that object changes zones (CR 400.7), stack to
battlefield included; a `CardId` names the physical `Card` (CR 108: owner and
definition) for the whole game. `GameState::object_of(card)` and
`card_of(object)` are the only bridges; a token or spell copy has no card.
Hold an `ObjectId` for "that creature", a target or an event subject, a
`CardId` for ownership or "that card", and read what a departed object was
from `ObjectLkiLog`. A zone move is the one place an object is made from
another and returns the new id; `ZoneManager::successor(old)` finds what an
object became by its one next move (CR 400.7e, j). A fact crosses a zone
change only as a `CarryOver` field citing its CR 400.7 sub-rule, never as a
field copied by hand or an id that keeps working. Slots are private storage:
never build an `ObjectId` from a number, in tests included. A test that
follows one card through moves the engine made uses the support helpers
`now`, `zone_of`, `permanent_of` and `move_card`; a pre-move id passed to
`Game::move_object` or compared with an event's object does nothing or fails
([objects and zones](../docs/engine.md#objects-and-zones)).
Native card capture tracks physical-copy continuity independently of rules
events. Use `capture_object_move` for each quiet zone transition, including
each meld component and a token that ceases to exist.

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
their input order.
`Game::state` is a `TrackedState` with
`Revisions` (`characteristics`, `mana_pools`, `tapped`, `triggers`): `DerefMut`
advances every counter, and its typed accessors (`tap`, `mark_damage`,
`events_mut`, `move_object`, `mana_pool_mut`, ...) advance only the counters
their field feeds. Tap/untap advances `tapped`; layers retain their board only
when no discovered scope, condition or value predicate reads tap state. Removing
a stun counter also advances `characteristics`. Route a hot write through a typed accessor only when no
layer, static condition or trigger source reads the field; debug builds
recompute every cached view and index on read and assert they match, so a
misclassified accessor fails `cargo test` in debug. Debug `TrackedState` counts
every mutable access; the raw layer board and trigger index revalidate on the
first read after a write and trust the cache until the next one. Combat
declaration queues and declined lists (`next_declarer`, `decline_declarer`)
are not counted: no layer, static or trigger source may read them.
Continuous-effect records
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
Definition-derived statics on one source share a timestamp and apply in
definition order, so a definition lists an ability loss before the grant it
keeps (Honest Work). Granted statics keep their acquisition order when an
attachment renews its timestamp ([Layer 6](../docs/engine.md#layer-6-keyword-timestamps)).
A change that lasts until end of turn, or for any other duration, is an
`Effect::ApplyContinuous` record (`state/effect.rs`; expiry in
`flow/effects.rs`), never a new `Permanent` or `Player` field.
