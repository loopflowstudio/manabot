# MTG-554: one last-known snapshot per departed object per observation

## Outcome

A policy observation writes each departed object's last-known snapshot once,
in the first continuation frame that reads it. Every later frame that reads
the same object keeps its own reference row and writes a seven-token pointer
(reference plus `last known in frame`) to that snapshot. A copy (departed or pending token copy) names its catalog row and copy
exceptions instead of re-serializing the copied card's whole definition.

The constructed reproductions of the two MTG-540 overflows (facts 549 and 562
against `max_facts=512`, on 18- and 20-permanent boards) encode within 512
facts. Uncharted Voyage and its child Surveil frame together emit fewer than
100 execution tokens.

## What the code does today

- `Projection` (`managym/src/agent/effect_execution.rs:289`) is built per
  frame by seven `project_*` entry points; `last_known: Vec<ObjectId>` lives
  on it, so `lki()` (`:809`) and `spell_lki()` (`:411`) dedupe within one
  frame only.
- `continuation_frames` (`managym/src/agent/continuation.rs:508`) builds
  frames in index order: opening, stack top-down (`stack_frame`), then
  `append_private_frames` (cast caller chain, announcement, suspended chain,
  trigger placement), then delayed triggers and scheduled turns, which
  project nothing.
- `describe_effect_execution` (`continuation.rs:1058`) re-projects with
  text, and `Projection::finish` debug-asserts the text pass reproduces the
  policy tokens. It walks stack frames, then the announcement, then
  resolution frames: not frame order (a cast caller's frames precede the
  announcement).
- A departed object's `VisibleReference` carries its definition only
  (`continuation.rs:373`), so two departed objects of one definition share a
  reference slot. A pointer needs an identity the reference cannot give.
- Each execution token is one `ContinuationProgram` fact with the frame's
  one-based index as `id` (`observation_encoder.rs:1170`); the same index is
  `relation::FRAME`. A frame index in a token is therefore joinable.
- `lki()` writes `append_definition(&values.definition)` whenever
  `ObjectLki.copiable` is `Some` (`:887`). `retain_copiable_values`
  (`cards/content_pack.rs:519`) keeps a snapshot for copies, transformed or
  face-down forms, and any kind or face mismatch with the catalog row.
- A copy's shown face is its source's copiable face with exceptions applied
  in order; `CopyEffect.of` is the source's definition id
  (`state/src/game_object.rs:757-787`). So the definition is recomputable
  from `(of, exceptions)` whenever the source showed its catalog row. The
  live board already describes a copy that way (`FactKind::Copy` plus
  `copy_exception_facts`, `observation_encoder.rs:1193`), never by AST.
- Pending token copies (`TokenSource::Copy`, `effect_execution.rs:1112`)
  write the same full definition beside `copy definition` and
  `copy exceptions`.

## Design

Revised 2026-11-30 after `scratch/concept-review.html` (pre-implementation
review at ac2b7d6bb). Review findings, by substance, and where each landed:

- `CardDefId` serializes as `TokenKind::Integer` (`cards/tokens.rs:465`,
  `:537`), never `DefinitionRef`; runtime execution tokens can only join
  the catalog through a `VisibleReference`. So `copy exceptions` emitting
  `&values.copy` leaks a raw integer `of` and joins nothing. → §2.
- `Object::show` (`state/src/game_object.rs:1002`) sets `definition_id` to
  the shown face, so `pre-event object` / `copy definition` already
  reference the shown row. The planned `last copiable definition` token
  covered a case that does not occur. → dropped; reuse `copy front face`.
- Comparing only `printed` erases CR 707.8a vs 712.9 (`back_face`). → §2
  compares `back_face` too.
- In `TokenSource::Copy`, `values.definition` does not yet include the
  creation's `exceptions` (`game_object.rs:722-732`); matching after
  appending them fails on every excepted copy. → §2 matches on
  `values.copy.exceptions` only.
- Two walks (`continuation_frames`, `describe_effect_execution`) already
  disagree on order, and `stack_frame` runs `project_trigger_damage` then
  `project_stack_object` on one frame, so `finish`'s parity
  `debug_assert!` fires if that frame writes anything else. → §1 one walk.
- `decision_context_from_frames` (`decision_context.rs:354`) flattens every
  frame's summary into one `view.pending`, so repeated "Last known …" lines
  would show N times in Academy. → summary on the owner only.
- A pointer `(frame, ordinal)` is 5 tokens plus 2 for `pre-event object`:
  7, not 4. Estimates below use 7.

### 1. Snapshots shared across the frames of one observation

One walk projects every frame: `project_continuation_frames(&self, viewer,
frames: &mut [ContinuationFrame], text: bool)` in `continuation.rs`, owning
one `LastKnown` (`(ObjectId, owning frame, ordinal)` list) and passing it
with the frame index to every `project_*`. `continuation_frames` builds the
headers and calls it with `text = false`; `describe_effect_execution`
calls the same function with `text = true` (keeping `finish`'s parity
check, now over identical order). The hand-written cursor walk in
`describe_effect_execution` goes. `project_trigger_damage` is deleted and
its `DamageEvent::Amount` field folds into `project_stack_object` (as
`project_pending_trigger` already does). `Projection.last_known` stays the
within-frame guard.

`lki()` and `spell_lki()`:

- First read in the observation: today's tokens and summary, unchanged;
  recorded with this frame's index and its ordinal among snapshots it owns.
- Later frame: `pre-event object` (own reference slot, so its kind-10
  relation row still joins this frame to the object), then
  `last known in frame: (frame, ordinal)`, one-based. No summary line; the
  description note reads `last known in frame: F<frame>#<ordinal>`.
- `snapshot: current characteristics` (object still current) is unchanged
  and unrecorded.

Choice for review (review option 1a, recommended there too): the owner stays
byte-identical so 0.3.x checkpoints and the pinned pilot compute what they
did; one new `EXECUTION_TEXT` entry `last known in frame`. Passed over (1b):
an observation-wide `last known id: k` on owner and repeats — symmetric,
avoids the linear-frame vs `log1p` pointer mismatch in `FactEncoder`, but
changes every single-frame LKI stream. Once trained on, retiring
`last known in frame` needs a `token_renames.rs` entry and a minor-release
break.

Trigger-placement frames are projected last, so they never own a snapshot
an earlier frame points to.

### 2. One copiable-form encoding, compact when the catalog rebuilds it

`ContentPack::catalog_copiable_row(&self, values: &CopiableValues) ->
Option<CardDefId>` tries `values.definition_id`, then `copy.of` and its
back face; applies `values.copy.exceptions` (never pending creation
exceptions) to the row and requires both `printed ==
values.definition.printed` and `row.back_face ==
values.definition.back_face`.

Also check the chosen row's face relationship. Both a catalog back face and a
single-faced copy showing that face have `back_face = None`. When
`values.faces` is absent, use `ContentPack::front_face` to keep that copy on the
full-definition path as specified below. A catalog meld-result row likewise
has no back face and can match the printed values, so exclude
`ObjectDefinition::is_meld_result` from compaction.

One `Projection::copiable_values(values, extra_exceptions,
shown_referenced: Option<CardDefId>)` serves `lki()` and
`TokenSource::Copy`:

- Catalog match: no `append_definition`; `copy definition` (existing token)
  only when the row is not already `shown_referenced`; `copy front face`
  (existing) when `faces.back_up`; `copy exceptions` as the
  `&[CopyException]` slice (inherited then extra), omitted when empty. No
  raw `CardDefId`, no new vocabulary.
- No match (face-down, melded, single-faced copy of a DFC per review option
  2a, off-catalog source): `append_definition` + exceptions as today.

This changes `TokenSource::Copy` streams for every pending token copy
(raw-integer `copy` and the AST go), not only departed copies. If the
pinned pilot or Academy fixtures carry one, declare the break with
`scripts/pinned_pilot.py record --reason`; do not work around it.
The vocabulary keeps the `CopyEffect` structure tokens for stored v11
observations.

Matching borrows catalog values through an `Arc` and clones the characteristics
only when applying inherited exceptions. These frames are rare enough to match
directly.

## Acceptance check

```
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  -p managym -p managym-cards --lib --test cards --test-threads 2 \
  -E 'test(last_known) | test(pending_token_copy_keeps) | test(retained_creation_precedes_allocation)'
```

in debug, passing these new tests:

1. **Parent and child resolution frames share one snapshot.** Uncharted
   Voyage on a token copy of Ran and Shaw, paused at Surveil
   (`managym/cards/tests/cards/fdn.rs`): one frame holds
   `last known characteristics`; the other holds `pre-event object` and
   `last known in frame` naming it; both frames keep a reference row for the
   departed object; the frames' execution tokens total under 100; the
   decision context's `pending` holds one "Last known" line.
2. **Copied spells share a departed cost payer.** Mirrorwing Dragon with
   Lost Days copies paid by a since-departed Hama
   (`managym/cards/tests/cards/tla.rs` or `emn.rs`, whichever owns the
   interaction): exactly one frame carries Hama's snapshot, each other frame
   carries its own `contribution`/`paid by` and a pointer, and
   `encode_observation_batch` at `max_facts=512` succeeds.
3. **Compact departed copy.** A departed plain token copy adds zero copiable
   payload tokens. Its pre-event reference already joins the catalog row. A
   copy with a `SetBasePt` exception keeps it in `copy exceptions`. A
   face-down departure and a single-faced copy of a DFC still write the full
   definition. A pending Ran and Shaw token copy keeps its Nonlegendary
   exception in the compact form.
4. **Same definition, two departed objects.** Two departed tokens of one
   definition in one owning frame get ordinals 1 and 2 and a later frame's
   pointer names the right one.
5. **Text pass agrees.** `describe_effect_execution` on position 1 leaves
   tokens unchanged (the `finish` assertion) with a cast caller chain and an
   announcement both present.
6. **Damage trigger with a departed object.** A stacked "whenever this
   deals damage" trigger whose frame also reads a departed object projects
   without the parity assertion firing (debug).

Then the existing consumers, unchanged in expectation:

```
uv run python -m pytest tests/model/test_pinned_pilot.py \
  tests/verify/test_effect_execution_input.py tests/sim/test_heuristic.py -q
uv run --extra dev python scripts/refresh_academy_fixtures.py
```

Expect the same commands, state digests, and frame contents. The navigation
refresh generates fresh `match_id` values and their corresponding
`frame_hash` values.

If the pinned pilot's game does contain a departed copy or a cross-frame
repeat, the test fails and the break is declared with
`scripts/pinned_pilot.py record --reason`; it is not worked around.

## Consumers that must keep working

- Policy facts and relation rows (`observation_encoder.rs`,
  `continuation.rs:1331`): no type or layout change; `ContinuationFrame` and
  `protocol/*.schema.json` are untouched.
- `scry_kept_on_top` and `chosen_object_action` scan tokens by label within
  one frame; neither reads last-known tokens.
- `decision_capture.rs:185` collects definition ids from references and
  `DefinitionRef` tokens; compact copies reach it through `copy definition`
  / `pre-event object` references (today's raw-integer `of` never did).
- `manabot/semantic/text_observation.py` and Academy read the description
  and summary strings; `decision_context_from_frames` flattens summaries, so
  a repeat writes none.
- `agent/heuristic/tests.rs:946` calls `project_decision` directly and takes
  the new arguments.
- Engine Budget digests (`managym/perf/baseline.json`): adopt with
  `scripts/engine_budget.py record --reason` only if a benchmark position
  moves.

## Absent and error states

- No departed object read: nothing new is written.
- Nonacting viewer: only stack frames exist, so sharing runs across those.
- An owner always precedes its pointers in frame order, and both live in one
  observation; a pointer can never name a frame the viewer lacks.
- Overflow that remains after this change still raises
  `ObservationCapacity`; no truncation is added.

## Exclusions

- Raising or unifying `max_facts` (MTG-548).
- Deduplicating `contribution`/`paid by`, remaining-instruction programs or
  frame `program` tokens across copied spells.
- Retiring the raw-integer `last known definition` (see Deferred).
- Any change to what `ObjectLkiLog` retains.

## What goes

- The unconditional `append_definition(&values.definition)` and raw
  `CopyEffect`/`(copy, exceptions)` fields in `lki()` and `TokenSource::Copy`.
- The second walk in `describe_effect_execution` and `project_trigger_damage`.
- Tests asserting a full definition inside a departed copy's snapshot, if
  any exist (`flow/resolution_tests.rs:1941` reads these tokens; check it).

## Passes

1. **One walk, shared snapshots** — implemented in `2bfc66fbe`. Both constructed card positions encode within 512 facts before copy compaction.
2. **One copiable encoding** — implemented in `998c5e2e8`. Six focused engine tests and eight card tests passed.
3. **Consumers verified.** The rebuilt CPython 3.13 debug extension passed all 19 pinned-pilot, effect-execution, and heuristic tests. Academy replayed four demos and five navigation positions. The demos were byte-identical and all navigation data matched after excluding generated match IDs and their frame hashes. The tracked fixtures were restored to their committed bytes.

The two overflow regressions use constructed positions. The original MTG-540
R2 receipts have not been replayed. Engine Budget remains for CI.

No security or privacy surface changes: the same viewer-safe references are
written, fewer times.

## Documentation

Updated ahead of implementation:

- `docs/observation-and-model.md` (`### Relations and facts`): documents
  observation-wide last-known snapshot ownership and `last known in frame`
  pointers across continuation frames, owner-only `pending` summaries,
  v11 checkpoint compatibility, and compact catalog-matched copiable forms.
- `managym/README.md`: updates the fact-kind 14 continuation projection and
  `describe_effect_execution` summary to match the single frame-ordered walk,
  shared snapshots, and compact copiable forms.

## Deferred findings

- **Raw-integer `last known definition` (0.4.0).** `lki()` (`:886`) and
  `spell_lki()` (`:421`) emit `CardDefId` as a learned integer, against
  "never learn a `CardDefId`"; `pre-event object` already joins the row.
  Removing it changes every LKI stream and needs a `token_renames.rs`
  retirement: a separate 0.4.0 Task. Promoting departed objects to an
  observation-level `FactKind`/table (v12) belongs with it.
