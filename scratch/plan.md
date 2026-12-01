# MTG-609 Plan: Replace unjoined ordinal matching in v11 policy inputs with explicit joins and ability/mode slicing

Status: Passes 1–3 built native metadata, archive compatibility, frame-owned
programs and asking-frame context. Pass 4 found a collision in the proposed
printed clause join. Resolve it in review before building the slice catalog.
The earlier attempt (`9ce5ac2a0`) stopped on three counterexamples before
changing the engine or producing runtime results. The follow-up concept review
(`scratch/concept-review.html`) reshaped the design. Its recommendations are
marked **[review]** for `ship-review`.

## Docs

- `docs/observation-and-model.md` (`Explicit joins and ability slices`, `relations.asks`, `facts.is_reference` and `ContinuationFrame.effect_execution_reference_positions`)
- `manabot/README.md` (`ModelConfig(world="world", explicit_joins=True)`)
- `manabot/backends/mlx.md` (`explicit_joins` backend coverage)
- `managym/README.md` (packed archive widths and native continuation metadata)

## Outcome

A model built with `ModelConfig(explicit_joins=True)` (Torch and MLX) reads
pending work through host-indexed joins instead of integer matching. One
concept carries it: **a continuation frame owns its program, the objects that
program names, its parent, and whether it is the frame asking for this
decision.**

1. **Frame owns its program.** Each `ContinuationProgram` fact's GRU state is
   added into its frame's slot of `frame_context` (host index
   `facts/programs/frames [P] = row * cap + (id - 1)`, same arithmetic as
   `frame_indexes`), not into the controlling player's object row. Today the
   program lands on the player and the frame is told apart only by
   `id / 128` — the largest unjoined ordinal in the area.
2. **Program references are joins.** At each `effect_execution` reference token
   the program GRU receives the referenced object's embedding, resolved through
   the frame's kind-10 row (object, else definition, else nothing) and the 1-based slot integer reads 0.
3. **Parents propagate.** `frame_context` propagates top-down along
   host-indexed `relation::PARENT` edges (nonlinear residual MLP per depth
   level).
4. **The asking frame is named.** Each decision reads its asking frame's
   propagated context; the all-rows mean only when no frame asks (priority,
   combat declarations).
5. **Ability / mode / clause slices.** `SemanticCardEncoder` encodes
   per-ability, per-mode and per-clause sub-programs; actions, stack and
   relations gather the exact slice instead of an integer selector into a
   whole-card vector.

In the join path the program-fact `id` number and kind-10 relation `ordinal`
read zero. Fresh model configurations select this path. Stored v11 checkpoints
with an omitted or false field use their original architecture and weights.
The shared `learning_schema.json` keeps its token vocabulary.

## Done when

- Swapping `effect_execution` slot ordinals (`1 <-> 2`) leaves the program
  encoding identical; changing the referenced object's state or departed LKI
  definition changes it and sends gradient into objects and definitions;
  plain integers (`kept on top: 2`, `X: 1`, `frame.program` amounts) unaffected.
- Two frames of one player with different programs give different contexts to
  their own decisions. Programs leave the player embedding unchanged before
  shared decision context is applied.
- The asking frame's context changes when its parent changes (not "the mean
  changes" — sensitivity under a mean is a test property, not a join). Cyclic,
  self, conflicting or out-of-range parents raise `ValueError` at preparation.
- A program whose frame was truncated by relation capacity raises the existing
  typed capacity error, never drops silently (test).
- Printed activated/triggered abilities, spell modes, trigger modes and
  targeting clauses get exact slice embeddings in actions, stack and relations,
  including unseen cards after `bind_catalog` rebinding; non-rules-mode
  `ChooseMode` (X, piles, damage, replacement order, mid-resolution
  `Decision::Modal`) gets slice 0 = exact zero.
- Torch ↔ MLX agree within `manabot.backends.parity.TOLERANCES` on logits,
  values, gradients and safetensors round-trips (f32/bf16, plain,
  `bucketed_shapes`, `live_tokens`, `ObjectEncoder`) with the flag on.
- Pinned pilot, `tests/verify/test_effect_execution_input.py`,
  `test_package_boundaries.py`, `test_public_api_contract.py`,
  `scripts/public_api.py check`, Rust `observability.rs` pass.
- Host-prep + forward overhead measured on real observations: ~0 with the flag
  off; small with it on (target <5% prep, <10% forward).

Demo:
```bash
uv run --extra dev --extra mlx pytest tests/model/test_explicit_joins.py \
  tests/model/test_pinned_pilot.py tests/verify/test_effect_execution_input.py \
  tests/env/test_named_observation_layout.py tests/test_public_api_contract.py \
  tests/test_package_boundaries.py -q
```

## Lifecycle (direction, 2026-12-01)

Jack Heart: "this is the kind of thing where i still want to be able to load old policies for some time but eventually i likely want to delete the old format".
Keep the pre-join architecture as one isolated compatibility graph targeting
0.4.0. Fresh models default to `explicit_joins=True`. A saved config that
omits the field selects the legacy architecture. After removal, loading a
legacy checkpoint raises a typed unsupported error naming the last 0.3.x
release that loads it, following `UnsupportedPolicyInput`. Raise any obstacle
to flipping the fresh default in this PR at ship-review.

## Decisions

1. **One field `explicit_joins: bool`** (default true for fresh models)
   **[review; irreversible once published]**. Passed over: three flags
   (`fact_reference_join`, `continuation_parent_propagation`,
   `semantic_slices`) for per-feature ablation — the parts now depend on each
   other (programs and parents both build `frame_context`; mode slices read the
   asking frame), three published names cost three deprecations, and they
   multiply parity configurations by eight. Ablation stays possible in tests by
   constructing sub-encoders directly. Write the field when true and resolve
   omission at saved-config entry points. Preserve the legacy architecture
   identity and separate the legacy program route under one 0.4.0 tag.
   `architecture_identity` currently revalidates `model_dump()`. Preserve
   an explicit legacy choice through that revalidation and omit it from
   the historical hash payload.
   Slices require a catalog. Fresh `ModelConfig()` selects the installed
   catalog. An explicitly worldless configuration selects the legacy layout
   with learned definition embeddings.
2. **Programs add to their frame only, not also the player** **[review]**.
   Passed over: both.
3. **Asking is one frame-level category `ContinuationFrame.asks`**
   (omitted when 0) projected as appended `relations.asks`: 0 not asking,
   1 asking, 2 a spell's mode, 3 a triggered ability's mode; written where the
   frame is built from the `PendingChoice`/`Decision` in hand. Host turns it
   into `decision_frames [B]`; the mode slice is the asking frame's
   `source_definition`, `ability`, `spell_profile` plus the action's `mode`.
   Nothing is added to actions, so canonical action JSON, the pinned pilot's
   offer hash and viewer identities do not move **[review; field name and
   codes irreversible once shipped, append-only]**. Passed over: the earlier
   `relations.asking` flag plus per-action `actions.mode_selects` (repeats one
   decision fact on every action row and changes hashed action JSON); reusing
   the `decision` column (always serialized, read by stored checkpoints).
4. **References resolve through their kind-10 row on the host.** Only one
   fact column is appended: `facts.is_reference`. The host maps a flagged
   program token (frame f, slot s) to the kind-10 row (f, ordinal = s) and
   reads that row's `reference` if present, else `reference_definition`, else
   nothing (covers departed objects, pending token definitions and copy faces).
   A player-only kind-10 reference uses the joined player row. A flagged token
   with no matching row in a batch that did not overflow is an admission
   `ValueError` **[review]**. Passed
   over: engine-written `facts.reference`/`reference_definition` (second owner
   of the reference, two more words on every fact row for every model).
   No `TokenKind` (`learning_schema_sha256` pinned on stored checkpoints).
5. **`ReferenceSlot` newtype.** `reference_slot` returns it; the token writer
   handles it like `CardDefId`: emits the same single integer token (sequence
   unchanged) and records its position in
   `ContinuationFrame.effect_execution_reference_positions` (`pub`, serde
   default, skipped when empty). Direct and nested (applied replacement
   tuples) references share one path; `scry_kept_on_top` reads recorded
   positions instead of skipping the count; a debug assertion requires a
   position for every reference **[review; field irreversible once shipped]**.
6. **Recordings state their columns.** The `ObservationBatch` archive header
   records each packed table's column count; a missing entry means the widths
   of the first format-1 writer (small frozen table). Decoding builds the
   layout at those widths, the digest still guards the bytes, and consumers
   ask the layout whether it supplies a named column: `accepts_layout` for
   default models (saved prefix), typed refusal naming the column under
   `explicit_joins` **[review]**. Passed over: zero-widening old rows (zero is
   a claim), a format 2 refusing format 1 (`from_bytes` shipped in 0.3.1;
   `main` stays patch-compatible), a converter.
7. **Old forms under `explicit_joins`.** Narrow archive and a captured frame
   with references but no positions raise typed errors at preparation naming
   what is missing. A capture from before `asks` cannot be told from "no frame
   asks": it reads the all-frames mean, documented in
   `docs/observation-and-model.md` **[review]**. Passed over: refusing by
   capture revision (needs a revision witness on every capture path). One
   test per form. The new structural columns (`facts.is_reference`,
   `relations.asks`) have zero numeric width. The legacy path keeps its
   numeric projection widths, including five fact numeric fields.
8. **Parent propagation**: `parent_projection = Linear(2W,W) → Tanh →
   Linear(W,W)` residual, applied per topological depth level with
   out-of-place `index_add` / `.at[].add`; zero device ops when no nesting.
   Add `parent_projection` to `_SEQUENCES` in `manabot/backends/mlx/checkpoint.py`.
   The engine emits parent before child, so the host cycle check is admission
   only.
9. **Proposed slices** (key requires revision after pass 4) live in separate
   `semantic_cards.slice_{keys,rows,tokens,lengths}`
   buffers (`bind_catalog` requires `len(tokens) == len(definition_keys)`),
   encoded by the shared `token_embedding` + GRU; `bias=False` projections
   (`slice_action`, `slice_stack`, pre-Tanh `continuation.slice_projection`)
   built at the end of `__init__` so earlier RNG draws match. Through
   `_definition_table` when `stream_norm`. Slice catalog from native
   `catalog_slices` (same `TokenWriter`, same `definition_ref` rows), private
   `_catalog_slices` registered with `setattr`. Kinds 1–7 keyed
   `(kind<<56)|(def_row<<32)|(arg0<<16)|arg1`: activated ability, triggered
   ability, spell mode (arg0 = profile 0 front/1 adventure/2 omen), triggered
   mode, spell/activated/triggered clause. ~2–2.5k slices.

## Constraints (source-checked)

- Plain integers and reference slots share `(TokenKind::Integer, n)`
  (`managym/src/agent/effect_execution.rs`: `objects()` emits a count then
  1-based slots; `applied replacements` tuples call `reference_slot` directly
  and serialize a bare slot; the replacement-order fixture in
  `managym/src/flow/proposed_event.rs` produces them).
- `managym/src/python/observation_batch/archive.rs` rebuilds the layout from
  saved capacities and widths before comparing the schema digest. Archive
  consumers can use `layout.supplies_column`. Gather requires identical packed
  layouts because it copies row bytes directly.
- `managym/src/agent/observation_json.rs` writes the action space into bytes
  bound by viewer identities and search witnesses; `scripts/pinned_pilot.py`
  hashes `toJSON()` actions. Frame fields with omitted defaults (`x`,
  `spell_profile`, `division_remaining`) are the established route.
- `tests/fixtures/effect-execution-v8.json` uses `deny_unknown_fields` and
  asserts appended `facts` columns are zero; serde default keeps it passing.
- `observability.rs` destructures `ContinuationFrame` exhaustively; also
  update `managym/__init__.pyi`, `tests/public_api.json` (plain `record`).
- Fresh models read `relation::PARENT` as `GATHER` and schedule its edges in
  `projection/objects.rs`. `action.continuation_index` is set only for
  `ChooseTrigger`. Kind-11 damage relations have their own frame, `PARENT = 0`.

## Passes

1. **Archive widths and native join metadata** built in `914b9d949`, with the pre-change archive in `12a731733`.
2. **Frame-owned programs and execution reference joins** built in `25b802872` on Torch and MLX, including fresh catalog admission and saved v11 compatibility.
3. **Parents and the asking frame** built in `1bdc02428` on Torch and MLX, including prepared batch joins.
4. **Slices**. Replan the key and its native provenance before implementing the
   catalog, binding, preparation, encoders and inference cache. See the
   counterexample below.
5. **Combined parity, public API, overhead measurement** (the appended physical
   fields are one byte per live fact row and four per live relation row).

Pass 2 verified slot permutation, live permanent and player references, departed
definitions and gradients, typed relation overflow, and refusal of missing
columns or slot positions. Torch padded facts agreed with MLX compact facts on
float32 program embeddings after a safetensors reload. The pinned pilot, v8
capture, format-1 archive, public API and package boundaries passed. The
documented fresh inference returned two legal probabilities summing to 1.0.

Pass 3 verified a two-edge chain from a real Fabled Passage choice, sensitivity
to the parent and its program, parent-projection gradients, the historical
mean, and rebasing across prepared batches. Concatenation now retains frame
program and reference joins as well. Malformed packed parents raised
`ValueError` for cycles, self links, conflicts and missing parents. Torch–MLX
shared context, logits and values agreed in float32 after safetensors load.
The pinned pilot, archive and public API checks passed. Cached inference on the
native choice returned 20 legal probabilities summing to 1.0.

## Pass 4 counterexample

Bumi, King of Three Trials can choose two printed modes with two Lessons in
the graveyard. Choose the counters and scry modes (0 and 1), or the counters
and earthbend modes (0 and 2). Both produce a placing-trigger frame with the
same definition, ability 0, spell profile 0, no single chosen mode, and
active clause 0. The first clause targets a player in the first position and
a controlled land in the second. The resolved `frame.program` differs, but the
planned slice key cannot distinguish the two clauses.

`cargo test --manifest-path managym/Cargo.toml -p managym-cards --test cards bumi_ -- --nocapture`
passed all five tests with a temporary two-position witness. The shared
`(kind, asks, source.definition, ability, spell_profile, mode, active_clause)`
was `(8, 1, Some(152), Some(0), 0, None, Some(0))`. The witness checked that
only the scry position offered player 0, only the earthbend position offered
the controlled Forest, and the emitted programs differed. Keep those two
positions for a regression that asserts the revised joins differ.

`managym/src/flow/triggers.rs` derives the requirements from the chosen
effects. `managym/state/src/ability.rs` assembles those effects in printed
order and returns the requirements as a list for the resulting program.
`managym/src/agent/continuation.rs` writes the local clause index and the
single-mode summary into relations. The existing
`bumi_two_chosen_modes_project_as_the_program_while_targeting` card test
covers the same loss of the single-mode field during placement and on the stack.

Review should start at the native targeting requirements and preserve a clause's
printed origin when composing selected modes, then carry that join into
`continuation.rs` and `policy_input/projection/objects.rs`. The targeted
program can also contain clauses with no printed origin. The slice design
needs to say how those clauses are read. Check activation provenance at the
same boundary. `layers.rs` can clear or filter the effective activated list
before appending grants, so an in-range offer index alone cannot certify a
printed ability. The starting points are `Observation::action_focus` and
the activation offer projection in `observation.rs`.

Slice implementation, combined parity and overhead measurement are pending.

## Asking frame coverage

- Priority, declare attackers, declare blockers and the three opening stages
  (keep/mulligan, bottom cards and optional battlefield entries) have no
  asking frame. Game-over and nonacting observations carry no asking frame.
- The delegated-decision frame records who chooses. An underlying announcement
  or obligation keeps ownership of its question. Delegated priority and combat
  declarations still have no asking frame.
- A suspended decision marks the innermost obligation with 1, including
  combat damage assignment, replacement order and mid-resolution modal
  choices. Retained callers are inactive.
- Announcements carry 1, with 2 reserved for `PendingChoice::SpellMode`.
  Trigger ordering marks the placement cursor with 1. Trigger targeting
  marks the trigger being placed with 1. Its printed mode choice marks that
  same frame with 3. Waiting triggers and their cursor are inactive during
  that choice.

## Deferred findings

- **Kind-2 target and kind-8 remembered relation rows also carry `ordinal`.**
  Not checked whether any `frame.program` token refers to them by number.
  Separate outcome: read `frame.program` token streams for target/remembered
  indexes and either show none exist or join them the same way.

## Exclusions

Mid-resolution `Decision::Modal` slicing (runtime-synthesized modes; already in
`effect_execution` tokens); granted activated abilities beyond the printed count
(slice 0); `learning_schema.json`/`TokenKind` changes; removing kind-10 rows;
training campaigns. Frozen fixtures
(`tests/fixtures/pinned_pilot/v11/*`, `effect-execution-v8.json`) stay
untouched. No security surface (viewer-safe references, printed catalog rules
only).
