# MTG-609 Plan: Replace unjoined ordinal matching in v11 policy inputs with explicit joins and ability/mode slicing

Status: docs committed in `fce25e217` (describe the superseded five-column
design; revise in pass 1). Pass 1 (`9ce5ac2a0`) stopped before changing the
engine on three counterexamples. The fresh concept review
(`scratch/concept-review.html`, after pass 1) reshaped the engine change;
its recommendations are taken below and marked **[review]** for `ship-review`.

## Docs (written before implementation; pass 1 revises them to `asks` + `is_reference`)

- `docs/observation-and-model.md` (`Explicit joins and ability slices`, v11 layout widths, `actions.mode_selects`, host-only readings, `relations.asking`, `facts` reference joins and `ContinuationFrame.effect_execution_reference_positions`)
- `manabot/README.md` (`ModelConfig(world="world", explicit_joins=True)`)
- `manabot/backends/mlx.md` (`explicit_joins` backend coverage)
- `managym/README.md` (fact-kind 14 reference join columns and `ContinuationFrame.effect_execution_reference_positions`)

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

Under the flag the program-fact `id` number and kind-10 relation `ordinal`
read 0 (they would select nothing). Off, nothing moves: default
`ModelConfig()`, stored v11 checkpoints (pinned pilot),
`content/semantic/current/learning_schema.json` and the `0.3.x` public API
contract are unchanged; the field is omitted when false.

## Done when

- Swapping `effect_execution` slot ordinals (`1 <-> 2`) leaves the program
  encoding identical; changing the referenced object's state or departed LKI
  definition changes it and sends gradient into objects and definitions;
  plain integers (`kept on top: 2`, `X: 1`, `frame.program` amounts) unaffected.
- Two frames of one player with different programs give different contexts to
  their own decisions; the controller's player row is unaffected by programs
  under the flag.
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

## Decisions

1. **One field `explicit_joins: bool`** (default off, `exclude_if` false)
   **[review; irreversible once published]**. Passed over: three flags
   (`fact_reference_join`, `continuation_parent_propagation`,
   `semantic_slices`) for per-feature ablation — the parts now depend on each
   other (programs and parents both build `frame_context`; mode slices read the
   asking frame), three published names cost three deprecations, and they
   multiply parity configurations by eight. Ablation stays possible in tests by
   constructing sub-encoders directly. `explicit_joins=True` requires
   `world is not None` (slices need a catalog) — `ValueError` at construction.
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
   nothing (covers departed objects, pending token definitions, copy faces,
   player-only references). A flagged token with no matching row in a batch
   that did not overflow is an admission `ValueError` **[review]**. Passed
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
   test per form. New structural columns (`facts.is_reference`,
   `relations.asks`) are host-only readings with zero numeric width, so
   default fresh models' widths and Rust `projection.rs`'s 5 fact numeric
   fields don't move.
8. **Parent propagation**: `parent_projection = Linear(2W,W) → Tanh →
   Linear(W,W)` residual, applied per topological depth level with
   out-of-place `index_add` / `.at[].add`; zero device ops when no nesting.
   Add `parent_projection` to `_SEQUENCES` in `manabot/backends/mlx/checkpoint.py`.
   The engine emits parent before child, so the host cycle check is admission
   only.
9. **Slices** live in separate `semantic_cards.slice_{keys,rows,tokens,lengths}`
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
  saved capacities and compares a digest of the current column table: any
  appended column makes existing archives unreadable today. Used by learner
  parity captures and belief-training inputs (whether any outlives its
  revision is unverified).
- `managym/src/agent/observation_json.rs` writes the action space into bytes
  bound by viewer identities and search witnesses; `scripts/pinned_pilot.py`
  hashes `toJSON()` actions. Frame fields with omitted defaults (`x`,
  `spell_profile`, `division_remaining`) are the established route.
- `tests/fixtures/effect-execution-v8.json` uses `deny_unknown_fields` and
  asserts appended `facts` columns are zero; serde default keeps it passing.
- `observability.rs` destructures `ContinuationFrame` exhaustively; also
  update `managym/__init__.pyi`, `tests/public_api.json` (plain `record`).
- `observation_layout.rs` test: replace `columns.last() == "valid"` with
  `columns[fact::VALID]`, widths 12 → 13.
- Fresh models read `relation::PARENT` as `GATHER`, never read by
  `projection/objects.rs`. `action.continuation_index` is set only for
  `ChooseTrigger`. Kind-11 damage relations have their own frame, `PARENT = 0`.

## Passes

1. **Recordings state their columns + engine facts** (next). (a) Before any
   column change, emit an archive fixture from today's writer and commit it;
   add per-table column counts to the archive header with the frozen
   first-writer table; decode at saved widths; layout "supplies column"
   query. (b) `ReferenceSlot`, `effect_execution_reference_positions`,
   `ContinuationFrame.asks`, `facts.is_reference`, `relations.asks`,
   host-only placed readings, extents. List every decision kind with no
   asking frame (opening hands, delegated, combat damage assignment, where a
   triggered ability's mode is chosen…) and record it here. Revise
   `docs/observation-and-model.md` and `managym/README.md` to the two-column
   design. Done when: the old-archive fixture decodes, pinned pilot / v8
   capture / public API record / `observability.rs` pass untouched in
   meaning. Teaches whether appends leave stored data readable.
2. **Frame owns program and references.** `ModelConfig.explicit_joins`; host
   slabs `facts/programs/{frames, ref_rows}` via kind-10 resolution,
   id/ordinal zeroing under the flag; Torch `FactEncoder`/`ContinuationEncoder`
   and MLX mirrors; capacity-truncation and old-form refusal tests.
3. **Parents and the asking frame.** Host depth levels + validation,
   `decision_frames` from `relations.asks`; propagation.
4. **Slices.** Native catalog, binding/rebinding, host lookups from the
   asking frame's `asks`, encoders, `PolicyInference` slice cache.
5. **Combined parity, public API, overhead measurement** (count the saved
   fact-row words with the flag off).

## Deferred findings

- **Kind-2 target and kind-8 remembered relation rows also carry `ordinal`.**
  Not checked whether any `frame.program` token refers to them by number.
  Separate outcome: read `frame.program` token streams for target/remembered
  indexes and either show none exist or join them the same way.

## Exclusions

Mid-resolution `Decision::Modal` slicing (runtime-synthesized modes; already in
`effect_execution` tokens); granted activated abilities beyond the printed count
(slice 0); `learning_schema.json`/`TokenKind` changes; removing kind-10 rows;
changing defaults or training campaigns. Frozen fixtures
(`tests/fixtures/pinned_pilot/v11/*`, `effect-execution-v8.json`) stay
untouched. No security surface (viewer-safe references, printed catalog rules
only).
