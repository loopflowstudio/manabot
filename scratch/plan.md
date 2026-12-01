# MTG-609 Plan: Replace unjoined ordinal matching in v11 policy inputs with explicit joins and ability/mode slicing

Status: docs committed in `fce25e217`. Implementation pass 1 stopped before
changing the engine. See **Pass 1 findings** before starting another pass.
The concept review's headless choices are marked **[review]** below for
`ship-review`.

## Docs (written before implementation)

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
   the program GRU receives the referenced object's embedding (definition
   embedding for departed LKI objects) and the 1-based slot integer reads 0.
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
3. **Asking frame is an appended `relations.asking` flag** on the rows of the
   frame whose decision this is; host turns it into `decision_frames [B]`
   **[review]**. Passed over: a per-action column, or filling
   `action.continuation` for every action — stored checkpoints read that column
   (pinned pilot would change) and it means "the frame this offer picks" for
   `ChooseTrigger`.
4. **`actions.mode_selects`** category appended, written in the
   `Action::ChooseMode` arms in `managym/src/agent/observation.rs` (~L2718):
   0 not a rules mode, 1 spell mode, 2 triggered-ability mode **[review]**. The
   mode slice is the asking frame's `source_definition`, `ability`,
   `spell_profile` plus the action's `mode`. Replaces the earlier host
   inference table (seven negative conditions over frame headers), which would
   attach a wrong program when a new decision reuses `ChooseMode`.
5. **Fact columns appended, no new `TokenKind`**: `reference`,
   `reference_definition`, `is_reference` (renamed from `reference_slot`: it
   is a flag that tells an unrevealed reference from a plain integer)
   **[review]**. `learning_schema_sha256` is pinned on every stored v11
   checkpoint (`manabot/model/interface.py`, `manabot/model/world.py`), so a
   `TokenKind` is ruled out.
6. **`ContinuationFrame.effect_execution_reference_positions`** (`pub`,
   `#[serde(default, skip_serializing_if = "Vec::is_empty")]`) — needed so
   replayed captures carry positions; lands on the published `managym` stub
   **[review; irreversible once shipped]**. Alternative: wait for a release that
   can add a reference token kind.
7. **New structural columns are host-only readings.** `facts.is_reference`,
   `relations.asking` and `actions.mode_selects` get `PLACED_READINGS` entries
   that give no numeric input width (`Reading.MASK` or equivalent), so default
   fresh models' widths don't move and Rust `projection.rs`'s hardcoded 5 fact
   numeric fields still match Python `Layout.fact_width`. `reference` gathers,
   `reference_definition` looks up (also width 0) (my call; alternative: let
   them reach the default model as features — rejected, "off, nothing moves").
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

## Constraints found in de-risking (still true)

- Plain integers and reference slots share `(TokenKind::Integer, n)`
  (`effect_execution.rs` ~L481: `objects()` emits a count then 1-based slots),
  so matching by value corrupts counts. Positions are recorded in
  `Projection::reference` (`self.tokens.len() - 1`).
- `tests/fixtures/effect-execution-v8.json` deserializes frames with
  `deny_unknown_fields` and asserts appended `facts` columns are zero; serde
  default keeps it passing untouched.
- `observability.rs` (~L3526, L3897) destructures `ContinuationFrame`
  exhaustively — register the new field there; also `managym/__init__.pyi`,
  `tests/public_api.json` (plain `record`).
- `observation_extents.rs` joins need `Object(fact::REFERENCE, 1)`.
- `observation_layout.rs` test: replace `columns.last() == "valid"` (~L1214)
  with `columns[fact::VALID]`, widths 12 → 15.
- Fresh models today read `relation::PARENT` as `GATHER`, which
  `projection/objects.rs` never reads — they don't see parents at all.
- `action.continuation_index` is set only for `ChooseTrigger`
  (`observation.rs` L1250).
- Kind-11 standalone damage relations have their own frame and `PARENT = 0`.

## Pass 1 findings

- **The planned reference-position hook misses applied replacement sources.**
  `managym/src/agent/effect_execution.rs` calls `reference_slot` directly
  when it writes `applied replacements`. The source slot is the first integer
  in each serialized tuple, alongside ordinary rule integers. A position
  recorded only by `Projection::reference` leaves that slot numeric, so
  renumbering references would still change the program encoding. The
  replacement-order fixture in `managym/src/flow/proposed_event.rs` produces
  these retained identities. Realign the token-writing boundary to record
  positions for both direct and nested references while preserving the
  existing token sequence. Definition-only references also include pending
  token definitions and copy faces, in addition to departed objects.
- **Appending columns breaks existing packed v11 archives.**
  `managym/src/python/observation_batch/archive.rs` hashes the exact
  shapes and packed fields and rejects a different schema before reading the
  tables. Stored checkpoint reading prefixes do not apply to this reader.
  The format is used by learner parity captures and belief-training inputs.
  Realign the first pass around a verified old-archive read path before
  appending columns. The regression needs a payload emitted before the change.
- **Keep action metadata outside canonical viewer JSON.**
  `managym/src/agent/observation_json.rs` writes the action space into the
  bytes bound by semantic viewer identities and search witnesses.
  `scripts/pinned_pilot.py` also hashes the ordered actions from `toJSON()`.
  Decide where to retain the engine's mode category so capture replay restores
  the join without changing those bytes.

The documentation commit was the only earlier result available. The source
checks confirmed the direct replacement-slot writer and exact packed schema
check. Native and Python runtime checks are deferred until the revised slice
has an implementation.

## Passes

1. **Engine appends + compatibility.** All native ABI changes at once so
   pinned pilot, public API record, observability guards and fixtures settle
   once: three fact columns + positions field + extents; `relations.asking`;
   `actions.mode_selects`; placed readings; admission of
   `facts.reference_definition`. Implementer lists every decision kind with no
   asking frame (opening hands, delegated decisions, combat damage assignment,
   …) and confirms each is intended — record the list here. Teaches whether
   appends really leave stored checkpoints and v8 captures untouched.
2. **Frame owns program and references.** `ModelConfig.explicit_joins`;
   host slabs `facts/programs/{frames, ref_targets, ref_mask, ref_definitions}`,
   id/ordinal zeroing under the flag; Torch `FactEncoder`/`ContinuationEncoder`
   and MLX mirrors; capacity-truncation test.
3. **Parents and the asking frame.** Host depth levels + validation,
   `decision_frames`; propagation; decisions read the asking frame.
4. **Slices.** Native catalog, `catalog_tables(slices=True)`, binding /
   rebinding, host lookups using `mode_selects` + asking frame, encoders,
   `PolicyInference` slice cache, `ObjectEncoder`.
5. **Combined parity, public API, overhead measurement.**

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
