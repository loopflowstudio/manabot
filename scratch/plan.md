# MTG-609 Plan: Replace unjoined ordinal matching in v11 policy inputs with explicit joins and ability/mode slicing

Status: Passes 1–11 build native join metadata, archive compatibility,
retained programs and reference joins, parent and asking-frame context, and
printed ability, mode and targeting-clause slices. The concept review of
`03b33ed5d` (`scratch/concept-review.page.html`, commit `ebe08cd60`) found two
identity gaps in stack recovery; pass 12 closes them. The fresh default still
goes to ship review under Q3b.

## Docs

- `docs/observation-and-model.md` (`Explicit joins and ability slices`, `relations.asks`, `relations.reads_own_program`, `facts.program_role`, and continuation token positions)
- `manabot/README.md` (`ModelConfig(world="world", explicit_joins=True)`)
- `manabot/backends/mlx.md` (`explicit_joins` backend coverage)
- `managym/README.md` (packed archive widths and native continuation metadata)

The docs describe printed slices and retained programs under the hold-or-miss
rule.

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
4. **The asking frame is named.** Each decision reads the all-rows mean
   ("everything pending") plus, when a frame asks, that frame's propagated
   context **[review: added, not replacing]**.
5. **A frame reads one text.** When the frame's printed join holds, actions,
   stack and relations gather the exact printed ability / mode / clause slice.
   When it misses (the engine wrote `frame.program`: several chosen modes,
   inline or granted abilities, or an "up to" ability with no chosen modes), every printed slice
   reads exact zero and the active clause joins to its position in the
   frame's own program.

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
  changes" — sensitivity under a mean is a test property, not a join). With a
  frame asking, changing a non-ancestor stack frame's target changes the
  decision's context. Cyclic,
  self, conflicting or out-of-range parents raise `ValueError` at preparation.
- A program whose frame was truncated by relation capacity raises the existing
  typed capacity error, never drops silently (test).
- Printed activated/triggered abilities, spell modes, trigger modes and
  targeting clauses get exact slice embeddings in actions, stack and relations
  when the join holds, including unseen cards after `bind_catalog` rebinding.
  Join misses, granted abilities and non-rules `ChooseMode` (X, piles, damage,
  replacement order, mid-resolution `Decision::Modal`) read slice 0 (exact
  zero). The two Bumi positions have equal printed coordinates but different
  frame contexts and clause readings.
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
   1 asking, 2 asking for a printed mode of this frame (written only when the
   frame's join holds, so a modal choice on a granted or inline ability reads 1)
   **[review: was 2 spell mode / 3 trigger mode. Both derive from the
   pending decision fact, not the action-space kind]**. Host turns it into
   `decision_frames [B]`. The mode slice is the asking frame's
   `source_definition`, `ability` or `spell_profile` plus the action's `mode`.
   The decision context is mean plus asking frame **[review]**. Built as
   replacement in `1bdc02428`. Passed over: asking frame alone, which drops
   non-ancestor stack frames such as the spell being responded to.
   Nothing is added to actions, so canonical action JSON, the pinned pilot's
   offer hash and viewer identities do not move **[review; field name and
   codes irreversible once shipped, append-only]**. Passed over: the earlier
   `relations.asking` flag plus per-action `actions.mode_selects` (repeats one
   decision fact on every action row and changes hashed action JSON); reusing
   the `decision` column (always serialized, read by stored checkpoints).
4. **References resolve through their kind-10 row on the host.** One
   fact column is appended: `facts.program_role` **[review; name and codes
   irreversible]**: 0 not a program token, 1 source program, 2 source-program
   clause start, 3 execution, 4 execution reference slot. This replaces the
   unreleased `facts.is_reference` flag and the ordinal-restart split between
   `frame.program` and `frame.effect_execution`. Passed over: keeping the flag and later
   appending clause and occurrence flags. The host maps a flagged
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
   test per form. The new structural columns (`facts.program_role`,
   `relations.asks`, `relations.reads_own_program`) have zero numeric width. The legacy path keeps its
   numeric projection widths, including five fact numeric fields.
8. **Parent propagation**: `parent_projection = Linear(2W,W) → Tanh →
   Linear(W,W)` residual, applied per topological depth level with
   out-of-place `index_add` / `.at[].add`; zero device ops when no nesting.
   Add `parent_projection` to `_SEQUENCES` in `manabot/backends/mlx/checkpoint.py`.
   The engine emits parent before child, so the host cycle check is admission
   only.
9. **Slices are printed only and gated by the frame's join** **[review]**.
   Catalog keys: ability `(def, ability | spell profile)`, mode `(…, mode)`,
   clause `(…, mode, clause)` where mode is the frame's single chosen mode or
   none. The frame's join holds when the engine applies the
   `catalog_join_misses` rule and writes no `frame.program`. The engine states
   the miss on the frame as `reads_own_program`,
   omitted when false. It covers "up to" with zero modes, where the composed program is
   empty. Activation offers need the same hold-or-miss answer from
   `Observation::action_focus`, because `layers.rs` can drop printed abilities
   before grants. On a miss, the active clause and each chosen target's clause
   join to a role-2 clause-start position in the frame's own program, recorded
   by the token writer in `ContinuationFrame.program_clause_positions`.
   The proposed buffers remain:
   `semantic_cards.slice_{keys,rows,tokens,lengths}`, shared
   `token_embedding` + GRU, `bias=False` slice projections built last in
   `__init__`, `_definition_table` under `stream_norm`, and a private native
   `_catalog_slices` registered with `setattr`. Passed over: carrying printed
   origin through `chosen_trigger_effects`/`PendingTrigger`, which reaches into
   the state crate and stored trigger records and does not cover inline programs.
10. **One hold-or-miss rule for every frame kind** **[reviews `fb4df61dd`
    and `2a4aaa275`]**. A frame joins the catalog row its coordinates name
    when it describes the rules the frame runs. Otherwise
    `reads_own_program` and the frame carries those effects.
    - *Stacked spells* (Q1a): use `(definition, spell_profile, mode)` on
      announcements and stack frames. Both compare the effective spell
      program with the catalog. When a back-face spell lands, its public
      definition is already the showing back row and the catalog accepts
      that coordinate for the same printed slice. Prepared spells and copies
      with different programs keep their effect tokens. Legacy policies mask
      the stacked frame's profile through 0.3.x. Pre-profile captures keep
      their original bytes.
    - *Inline triggers* (Q2a): an inline frame always carries its retained
      effects; delete the `targeted_inline` filter in
      `ProgramProjection::trigger_program` (`managym/src/agent/continuation.rs`)
      and the inline branch's read of `trigger.program` in
      `pending_trigger_program` / `stacked_trigger_program`. Invariant:
      `reads_own_program` implies `program` is the whole text; empty runs
      nothing. Passed over: documenting "empty may mean elsewhere".
    - *Activations* (Q3a): `activation_catalog_program` compares the
      `ActivatedAbilityDefinition` at `(source definition, index)` with the
      mana price set aside. Non-mana costs, effects and grant origin still
      participate. The native action row carries the witness (omitted from
      canonical viewer JSON), projected as an appended
      `actions.reads_own_program` column **[review; column name irreversible]**.
      The numeric ability remains for missed offers. A stack row keeps its
      numeric ability and mode whenever slice binding returns zero.
    - Fact-row cost (Q4): take it now; pass 8 measures it with a stacked Omen
      and a prepared spell included.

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
- `tests/fixtures/effect-execution-v8.json` keeps its original fact and
  relation prefixes. Old captures supply source and execution occurrence
  roles from their token lists and no clause or reference markers.
- `observability.rs` destructures `ContinuationFrame` exhaustively; also
  update `managym/__init__.pyi`, `tests/public_api.json` (plain `record`).
- Fresh models read `relation::PARENT` as `GATHER` and schedule its edges in
  `projection/objects.rs`. `action.continuation_index` is set only for
  `ChooseTrigger`. Kind-11 damage relations have their own frame, `PARENT = 0`.

## Passes

1. **Archive widths and native join metadata**: `914b9d949`, with the pre-change archive in `12a731733`.
2. **Frame-owned programs and execution reference joins**: `25b802872` (Torch and MLX).
3. **Parents and the asking frame**: `1bdc02428` (Torch and MLX).
4. **Slices (stopped)**: the Bumi counterexample (`9af08999e`) led to the concept review and Decision 9.
5. **Additive asking context, program roles and native join misses**: `f431efaf7`.
6. **Targeted inline trigger clauses**: `e64287179`. Printed slices stopped on
   the prepared spell collision (resolved by Decision 10).
7. **One hold-or-miss rule and printed program slices**: `b44a25972` (native offers and frames, host joins, Torch and MLX).
8. **Combined parity and public API verification**: `a92c395ea`. Timing and packed costs below.
9. **Preserved selectors on missed joins and joined repriced abilities and stacked spell profiles** (`4e3db6454`).
10. **Stack identity, clause target joins, packed recovery and legacy fact budgets** (`3bdda5cce`).
11. **Shared text stack association, exact ability targets, legacy grant fact budgets and conditional clause layout** (`e20d71f63`).
12. **Stack identity in text and one complete association** (next; see below).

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

Pass 5 ran six focused debug Rust checks. Bumi's two placing frames shared
the printed coordinates and each marked the clause in its own program. The
zero-mode stack frame reported a miss with an empty program. The departed
source with a noncatalog mode asked with code 1. The observation field audit
and public API snapshot check passed. After rebuilding the CPython 3.13
extension in the dev profile, 18 focused Python checks passed. A changed
non-ancestor stack target changed the shared context while the asking
frame's own context held. Program schedules followed roles when packed
ordinals changed. Torch and MLX agreed in float32 after a safetensors load,
the format-1 archive and v8 captures still loaded, and the pinned pilot
reproduced its recorded game.

Pass 6's owed Earth Rumble debug check passed. Both the archived inline
trigger round-trip and pinned pilot passed against the pass 6 extension.

Pass 7's seven focused Rust checks covered Earth Rumble, the untargeted
reflexive trigger, Heartwood Crafter and Codie's copy, the Omen, a granted
activation offer and the complete observation field audit. The first wheel
exposed two failures. Fabled Passage's layer-supplied spending purpose made
equality miss an unchanged printed ability. A misplaced reading made archive
preparation read the appended action flag past the 0.3.1 row. Comparing in
the same spending context and using a host-only reading address those cases.

The rebuilt CPython 3.13 dev wheel passed six focused Python checks,
including Abrade's cast, modes, clause, stack and prepared batching, Momo's
printed mode offers after its source left, Earth Rumble's packed capture and
saved policy, the pinned pilot, Torch–MLX frame parity and the original
format-1 archive. Torch and cached MLX also agreed on Abrade's mode logits and
value in float32. The public API snapshot and Ruff passed.

### Pass 8 verification

The `tests/model/test_explicit_joins.py` matrix compares CPU Torch float32
against MLX float32 and bfloat16 in plain, bucketed and live-token modes.
The shared damped objective exercises logits, values and gradients through
printed modes and clauses, reference slots, parent propagation, a stacked
Omen and both a prepared spell and its copy. The live-token variant checks
cached inference and exact master weights after a Torch-to-MLX-to-Torch
safetensors round-trip. `ObjectEncoder` checks live rows directly in float32
and a masked-mean prediction head and its gradients in both precisions.
The per-object linear probe differed by 0.01067 in one bfloat16 row, so the
scalar value tolerance is reported for the pooled head. The catalog growth
fixture also binds a writer without Abrade and checks the live mode slices.

After sync, the CPython 3.13 dev wheel passed all 108 tests in the demo command.
The standalone public API snapshot and Ruff passed. Pass 7 ran the Rust
observation field audit. The audit under the post-sync per-set test root is
deferred to CI.

### Pass 8 cost measurements

The first run used 64 distinct midgame observations from
`scripts/bench_policy_input.py::tla_batch`, plus the two single-position
stack fixtures in `tests/model/test_explicit_joins.py`. The model was the
TLA w160l8 profile with `focus_film` and `stream_norm`, using cached
float32 inference on an M4 Max. Torch ran with one CPU thread and MLX ran
on Metal. The median of 11 rotated wall-clock samples followed two warmup
rounds. Host preparation measures `prepare(inference=True)`. Forward starts
with already prepared rows and includes Metal completion. The benchmark
used the pass 7 extension and the pass 8 Python code.

The old-width arm reconstructs the first format-1 writer's packed columns.
Only the two stack fixtures also drop the new retained-program rows in that
arm. On and off read identical new captures. Byte totals include packed
values and offsets.

| Position | Old-width bytes | Old widths with retained rows | Current bytes |
|---|---:|---:|---:|
| TLA, 64 distinct rows | 333,553 | 333,553 | 337,312 |
| Stacked Omen, 32 program tokens | 1,699 | 2,883 | 3,022 |
| Prepared spell and copy, 10 tokens each | 2,161 | 2,901 | 2,992 |

| TLA, 64 distinct rows | Prep ms old / off / on | Forward ms old / off / on |
|---|---:|---:|
| Torch CPU | 26.65 / 18.72 / 23.19 | 524.30 / 483.57 / 589.52 |
| MLX Metal | 31.99 / 28.73 / 37.16 | 23.60 / 20.68 / 24.36 |

On this shared host the first timings put joins above both targets, with
23.9% and 29.4% higher preparation time and 21.9% and 17.8% higher forward
time. The old/off comparison varied with contention, so these medians
alone do not establish a precise overhead.

The post-sync control repeated eight midgame TLA positions eight times to
hold batch size at 64 with less fixture work. It measured calling-thread CPU
time for preparation and Torch forward, and wall time through Metal
completion for MLX forward. The two stack fixtures reproduced the byte
counts above. The 64-row control added 6,704 packed bytes (1.74%).

| Position and backend | Prep ms old / off / on | Forward ms old / off / on |
|---|---:|---:|
| TLA, Torch CPU | 2.588 / 2.699 / 2.913 | 175.012 / 174.744 / 177.099 |
| TLA, MLX Metal | 2.542 / 2.304 / 2.485 | 13.203 / 13.964 / 13.680 |
| Stacked Omen, Torch CPU | 0.503 / 0.674 / 0.719 | 5.459 / 5.989 / 6.395 |
| Stacked Omen, MLX Metal | 0.322 / 0.479 / 0.512 | 7.579 / 12.600 / 12.035 |
| Prepared spell and copy, Torch CPU | 0.505 / 0.599 / 0.643 | 5.338 / 5.928 / 6.121 |
| Prepared spell and copy, MLX Metal | 0.310 / 0.388 / 0.411 | 6.840 / 8.658 / 8.083 |

The TLA control measured 7.9% added preparation on both backends. Forward
changed by +1.3% on Torch and −2.0% on MLX. The control supports the forward
target and misses the preparation target. The new spell facts increase
storage and preparation even with joins off. The fresh default's cost
remains a ship-review decision.

Frame context L2 norms at initialization were 3.15 for the Omen and 2.88 for
each prepared-spell frame. With the zero-initialized fact output weight set
to 0.1 × identity, the context change had L2 norm 22.35 for the 32-token
Omen and 7.03 for each 10-token prepared spell. This probe measures the
scale of the unnormalized sum, with training behavior still unmeasured.

### Pass 9 stacked Omen measurement

The same Twinmaw Stormbrood Omen position was encoded using the pass 8 and 9
extensions. Packed values and offsets fell from 3,022 to 1,710 bytes as the
32 retained tokens became one printed slice join. The new capture is 11
bytes larger than the first-writer-width arm in the pass 8 table.

On Torch CPU, the w160l8 policy with seed 609, eight attention heads,
`focus_film` and `stream_norm` gave a frame context norm of 3.15 before the
change and 6.77 after. Setting the fact output weight to 0.1 × identity
changed that context by 22.35 L2 before and 0 after. This isolates the
stacked Omen's contribution. The pass 8 TLA preparation result and the
prepared-spell program-weight finding remain open for review.

The CPython 3.13 dev wheel passed all 111 checks in the demo, including the
pinned pilot and the Torch–MLX matrix. The public API snapshot and Ruff
passed. The documented inference example returned two legal probabilities
summing to 1.0. Live Adventure and modal back-face casts read the same
printed slice at the cast offer and on the stack.

Twelve focused Rust checks passed with `CARGO_BUILD_JOBS=2` in
`observability`, `fra`, `m`, `n_r`, `tdm` and `tla`. They covered the
observation field audit, repriced and granted activations, stacked Adventure,
Omen and back faces, Omen copies, prepared spells and their copies, and
retained trigger clauses.

### Pass 10 verification and cost

The dev-profile CPython 3.13 wheel on `3bdda5cce` passed 64 focused Python
checks. The set included Torch–MLX forward and gradient parity, the pinned
pilot, v8 execution captures, the first-writer archive and named layouts.
Two activations on one source still bound to the same stack rows after
reordering their captured frames. Mixing Abrade's viewer state with a
Lightning Bolt continuation raised the stack association error. Earth Rumble
retained both clause operands as joins. Relabeling the clauses left its
program encoding equal, and an empty clause had no reference route. A
capture without clause starts kept the numeric active-clause reading.

Soul Tether and Codie's copy wrote 20 rows to `retained_programs`. Their
ordinary facts matched the reconstructed pre-join projection byte for byte.
A legacy model with a nonzero fact head produced identical logits and value
at a fact capacity that raised `ObservationCapacity` in the join reader.
Both policies can consume the same packed batch. The decision-memory demo
checked packed action and focus recovery and completed one ordinary CPU
update with checkpoint reload. The public API and package-boundary checks
passed. The import-location check used `uv run --no-sync python -m pytest`
from the checkout so Python loaded the source-tree engine extension. A live
Photon cast bound the same printed slice on announcement and on the stack.
The focused Rust Earth Rumble and observation-field-audit tests both passed.

The 8×8 TLA control used the same eight sampled positions repeated eight
times, the w160l8 model with `focus_film` and `stream_norm`, float32,
cached inference and one Torch CPU thread on an M4 Max. Medians use 11
rotated samples after two warmup rounds. Preparation uses calling-thread
CPU time. Forward uses calling-thread CPU time on Torch and wall time
through completion on MLX. Old-width inputs drop the appended action, fact
and relation columns and the empty retained table.

| Backend | Prep ms old / off / on | Forward ms old / off / on |
|---|---:|---:|
| Torch CPU | 5.006 / 5.127 / 4.961 | 332.233 / 337.073 / 351.792 |
| MLX Metal | 4.717 / 3.774 / 4.029 | 114.054 / 269.393 / 62.818 |

On the same packed batch, preparation changed by −3.2% on Torch and +6.8%
on MLX. Torch forward was +4.4%. Shared machine load made the MLX forward
medians too variable to judge its overhead. The packed batch grew from
386,192 to 393,988 bytes (+2.0%) and contained no retained program payload.
MLX preparation still misses the <5% target, so the fresh default goes to
ship review (Q3b).

### Pass 11 verification

The CPython 3.13 dev wheel passed 138 checks across the demo, archive
round-trips and focused text and historical capture tests. The run included
Torch–MLX parity, the pinned pilot, the public API and package boundaries.
The standalone public API and Ruff checks passed. Two new assertions passed
on targeted retry after updating the expected public permanent and stack
coordinates.

Reversing the Abrade and Lightning Bolt frames preserved the rendered stack.
Swapping their IDs raised the native association error during text capture
admission. A witnessless capture rendered positionally. Bolt Bend joined
each selected Wildheart Invoker activation to its own row after packed and
viewer JSON recovery, and the legacy reader gathered the shared source.
The Boomerang grant's 14 program tokens stayed out of the ordinary fact
bytes during announcement and on the stack. A nonzero-head Torch legacy
policy produced identical logits and value at the original capacity.

Nine focused native checks passed in the engine, `observability`, `tla`,
`d_g` and `s_z`. They covered two native copies of the same Boomerang
activation, its legacy fact budget during suspended resolution, and a
two-clause conditional trigger through placement, the stack and suspension.
The conditional trigger retained the original serialized token words. The
prepared player operand gathered the first eligible player with its
numeric slot zeroed. The TLA preparation control remains for the merge
revision at ship review.

## Pass 12 (next): stack identity in text and one complete association

From review `ebe08cd60` (live probe: Wildheart Invoker activated twice, Bolt
Bend targets either activation).

1. **Text follows the selected stack entry.** `manabot/semantic/text_observation.py`
   (stack lines, ~L1418) renders `clause N: <fact_reference(target.reference)>`,
   so choosing stack ID 181 or 180 printed the same `targets clause 1: P1
   (Wildheart Invoker)`; expected the stack aliases S2 / S3. When
   `ClauseTarget.stack_object_id` is present, render the target by that stack
   entry's alias; keep `reference` for witnessless captures and the legacy
   policy projection. No new capture field. Extend the two-activation test
   through text rendering and JSON capture recovery (both selections give
   distinct lines; reordering valid frames keeps aliases and stack order; a
   witnessless capture still renders the source).
2. **Completeness lives in the shared association.** `stack_associations`
   (`managym/src/agent/continuation.rs` ~L1607) accepts a frame set where some
   frames carry `stack_object_id` and a stack entry has none; only the Python
   adapter `_stack_frame_indexes` (`managym/src/python/bindings.rs` ~L5239)
   rejects it ("missing stack frame"). Removing only Bolt Bend's frame ID let
   native JSON recovery accept the capture and packed preparation turned its
   slice row 222 into 0. Move the check into `stack_associations`: when any
   frame ID is present, every stack entry must have exactly one frame, else
   `invalid continuation stack association`. Keep the historical all-absent
   branch; do not fill gaps by position. `_stack_frame_indexes` then reads the
   checked result. Test: drop one frame ID → JSON recovery, packed preparation
   (`slices.rs`, archive) and text all raise the same error.

Checks: focused debug Rust for `continuation`/`observability`; rebuild the
CPython 3.13 dev extension; the demo command plus
`tests/semantic/test_text_observation.py` and
`tests/env/test_observation_batch_archive.py`.

## Pass 4 counterexample (keep as regression)

Bumi, King of Three Trials with two Lessons: choose modes 0 and 1 or 0 and 2.
Both placing-trigger frames share `(kind 8, asks 1, def 152, ability 0,
profile 0, mode None, active_clause 0)`, while clause 0 targets a player in
one position and a controlled land in the other. A temporary two-position
witness in `cargo test --manifest-path managym/Cargo.toml -p managym-cards
--test cards bumi_ -- --nocapture` showed that the emitted programs differ.
Requirements are composed in `managym/src/flow/triggers.rs` and
`managym/state/src/ability.rs`. The clause index is written in
`managym/src/agent/continuation.rs`.

## Pass 6 counterexample: Prepared spell copies (keep as regression)

`heartwood_mana_pays_its_prepared_spell_but_no_hand_spell`
(`managym/cards/tests/cards/fra.rs`): cast Soul Tether from Heartwood
Crafter's prepared copy and have Codie copy it. Both stacked spells and an
ordinary Heartwood Crafter cast emit `(def 517, profile 0, no mode)` with no
miss; `from_prepared` is true for the cast and false for the copy. Setup:
`priority_root` with Heartwood Crafter in hand, five Forests and Codie on the
battlefield; cast the Crafter, pass to the next cast offer, cast Soul Tether,
pass until both are stacked. Frames are built in
`managym/src/agent/continuation.rs::stack_frame`; the ability rule to mirror
is `managym/src/flow/resolution.rs::catalog_join_misses`.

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
- Announcements carry 1, and a printed spell mode choice carries 2 (as built).
  Trigger ordering marks the placement cursor with 1. Trigger targeting
  marks the trigger being placed with 1. The pending mode rule marks it with
  2 when the printed join holds and 1 when it misses. Waiting triggers and
  their cursor are inactive during that choice.

## Deferred findings

- **Ship-review questions** (review `ebe08cd60`, same as Q24): 1a keep the
  published capture fields (`ContinuationFrame.stack_object_id`,
  `ClauseTarget.stack_object_id`, `retained_programs`, `program_role` and
  `asks` codes) with one complete stack association vs 1b revisit them;
  2a rerun the TLA preparation control on the merge revision before flipping
  the fresh default (pass 10: Torch −3.2%, MLX +6.8% against <5%, Torch
  forward +4.4%, MLX forward inconclusive) vs 2b enable with the cost
  documented.

- **Kind-8 remembered relation rows also carry `ordinal`.** Review
  `0cad647cc` found clause targets referenced by number (pass 10 joins them)
  and no per-object ordinal behind `Remembered` selectors. File a Task to
  audit the remaining kind-8 token streams.
- **Placement `asks` codes read the action-space kind** (review finding 5,
  dropped): with no pending choice or suspension, `OrderTriggers` and
  `ChooseTarget` are the only decisions a placement raises, so the kind is
  the fact.
- **Program weight in frame context** (reviews `2a4aaa275` finding 5 and
  `0cad647cc` finding 7: file a Task). A frame's context is the mean of its
  relation rows plus the sum of its program token outputs. Retained prepared
  spells change context by 7.03 L2 per 10 tokens at 0.1 × identity versus
  2.88 at initialization (pass 9 removed the Omen case). Train one short run
  with the flag on, read the fact output weight and context norms on actual
  misses, then choose between a mean and a learned scale.

## Exclusions

Mid-resolution `Decision::Modal` slicing (runtime-synthesized modes; already in
`effect_execution` tokens); `learning_schema.json`/`TokenKind` changes; removing kind-10 rows;
training campaigns. Frozen fixtures
(`tests/fixtures/pinned_pilot/v11/*`, `effect-execution-v8.json`) stay
untouched. No security surface (viewer-safe references, printed catalog rules
only).
