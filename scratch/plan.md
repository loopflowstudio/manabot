# MTG-548: one `ObservationLimits`, relations and permanents at 256

## Outcome

A game with 66 pending relation rows or 97 permanents on one side encodes
instead of raising `observation capacity exceeded`. Every row capacity of the
policy input is a field of one native value, `managym.ObservationLimits`; no
capacity is a Rust constant inside the encoder. Released checkpoints, the
pinned pilot included, load and compute what they computed before.

v11 is untouched: one row per game thing, the same columns, the same weights,
no input version bump.

## What the code does today

- `ObservationEncoderConfig` (`managym/src/agent/observation_encoder.rs:172`)
  holds eleven flat `max_*` capacities. `configured_arrays`
  (`observation_layout.rs:939`) resolves each variable axis from them.
- Four capacities are constants instead: `continuation::RELATION_ROWS = 64`
  (continuation frames at `continuation.rs:1351`, damage relations at
  `observation_encoder.rs:581`, archive validation at
  `observation_batch/archive.rs:349`), and `shared_effects::EFFECT_ROWS = 128`,
  `DETAIL_ROWS = 4096`, `MEMBER_ROWS = 2048` (`shared_effects.rs:171`,
  membership order at `:270`, archive at `archive.rs:489`). The layout declares
  their axes with fixed extents (`observation_layout.rs:1067`, `:1116–1133`).
- `managym.ObservationLayout(**flat kwargs)` (`python/layout_bindings.rs:138`)
  is the Python constructor; `ObservationSpace` (`manabot/env/observation.py:205`)
  copies thirteen fields from `ObservationConfig` (`manabot/infra/config.py:91`)
  into it. `managym/replay.py:575` rebuilds a layout from recorded buffer shapes.
- A checkpoint's space is rebuilt from its saved `observation_hypers`
  (`manabot/policy/checkpoint.py:535`, `backends/torch/checkpoint.py:172`), and
  `validate_saved_columns` (`manabot/model/world.py:262`) requires every saved
  buffer's leading extents to equal the rebuilt ones. The pinned pilot saved
  `relations: [64, 49]` and no relation limit, so a larger default refuses it.
- Preparation requires the batch layout to equal the policy's space exactly
  (`manabot/policy/spans.py:379`), so one config → one space → one layout is
  already the only path a limit travels.

## Findings that shape the design

1. **Row limits reach weights in one place only.** No parameter is sized by a
   row count (`space.shapes` is read in `manabot/model` only for column
   widths; `max_focus_objects`, which does size weights, is a column width
   and not a limit — see Design). `historical_mean` value aggregation "averages every slot, padding
   included" over the object table (`backends/torch/policy.py:936`), and belief
   rows keep object padding too (`policy/buckets.py:52`). So the three object
   limits (cards, permanents, stack) are part of what a `historical_mean` or
   belief checkpoint computes; relations, effects, details, members, facts,
   events and actions never are. The pinned pilot is `historical_mean` with
   40 permanents, and its saved config names all three object limits (stack by
   its omitted default, 32, which does not change).
2. **Nothing native allocates by capacity.** Batches are packed CSR rows; a
   limit is an admission bound and the stride of object coordinates
   (`observation_encoder.rs:389–406`). Packed fields are `int32`, `uint8`
   flags or `float32` (`observation_layout.rs:823`), so 256 rows and the
   802-slot object table fit.
3. **The padded Python path does pay.** `SelfPlay.bucketed_shapes` defaults to
   `False` and `ModelConfig.value_aggregation` to `historical_mean`, which
   keeps object padding even when bucketed. Under all defaults the object
   sequence grows from 2 + 2·60 + 2·40 + 32 = 234 to 666 slots.
   Measured here (CPU, one thread, width 64, 2 layers, 64 rows of one
   mid-game position, 64 action slots), per forward with preparation:

   | permanents per player | padded, either aggregation | bucketed `historical_mean` | bucketed `masked_mean` |
   | --- | --- | --- | --- |
   | 40 | 48–50 ms | 39 ms | 34 ms |
   | 96 | 64–69 ms | 59 ms | 29 ms |
   | 256 | 104 ms | 82 ms | 31 ms |

   A padded forward costs 2.1× at 256 what it costs at 40, and 1.5× what it
   costs at 96. A bucketed `masked_mean` model, the shape of the frontier
   recipes, pays nothing.
4. **`KNOWN_LIBRARY_ROWS` is not an encoding limit.** It is twice
   `KNOWN_LIBRARY_CAPACITY`, the bound `LibraryKnowledge::bound` applies to
   game state (`managym/src/state/knowledge.rs:99`). The observation can never
   hold more, and changing it changes state digests. It stays where it is and
   the layout keeps reading it.
5. **Dumps must stay byte-stable.** Checkpoints, regimes under
   `experiments/regimes/` and retained seating records store
   `ObservationConfig` dumps with flat `max_*` keys, and the fields are
   published (`tests/public_api.json:612`). A nested `limits` key would change
   every dump and remove published fields on `0.3.x`.
6. **The pinned pilot computes the same policy under larger limits.**
   Replaying its recorded 109-decision game on this revision with the space
   swapped for a larger one: facts 2048 and actions 1024 give a maximum
   probability difference of 0; permanents 256 gives 3e-8 (its value output,
   which `historical_mean` does tie to object padding, is not part of the
   recording). Relations at 256 need the rebuilt engine and are pass 1's
   first result.

## Design

### The one place: native `ObservationLimits`

`managym/src/agent/observation_limits.rs` declares every limit once: name,
default, the layout axis it resolves, whether it sets object-coordinate
strides, and one line of documentation.

| limit | default | was |
| --- | --- | --- |
| `cards_per_player` | 60 | `max_cards_per_player` |
| `permanents_per_player` | **256** | `max_permanents_per_player` = 40 |
| `stack_objects` | 32 | `max_stack_objects` |
| `actions` | 512 | `max_actions` |
| `events` | 32 | `max_events` |
| `facts` | 512 | `max_facts` |
| `relations` | **256** | `RELATION_ROWS` = 64 |
| `effects` | 128 | `EFFECT_ROWS` |
| `effect_details` | 4096 | `DETAIL_ROWS` |
| `effect_members` | 2048 | `MEMBER_ROWS` |
| `decision_records`, `decision_references`, `decision_reference_details`, `decision_members` | 0 | `max_decision_*` |

`focus_objects` is not a limit: it sizes `action_layer` ((focus + 1)·D) and
`focus_film` (focus·D) in Torch and MLX (`backends/torch/policy.py:224`, `:419`;
`backends/mlx/policy.py:366`). It stays a structural parameter,
`ObservationLayout(*, policy_history=False, focus_objects=2, limits=None)`,
compared exactly like a column width. `ObservationLimits` holds only the 14
row capacities (concept review F1).

Each declaration also carries its contract role: **object stride**
(cards, permanents, stack: must equal the model's) or **row limit** (every
other: belongs to the run). This role table, not `layout.axis_buffers`
(`observation_extents.rs:36`, buckets.py's 12-axis trim map, which omits
decision memory and includes `action_focus`), is what compatibility reads
(concept review F2).

- `ObservationEncoderConfig` becomes `{ limits, focus_objects, action_overflow, policy_history }`.
  The encoder, `continuation::write_rows`, `shared_effects::encode` and archive
  validation read `limits`; the four constants are deleted.
- `configured_arrays` resolves an axis through the declaration, so the
  relation, effect, detail and membership axes become variable extents like
  every other. `managym.observation_layout()` then reports `None` for them, as
  it already does for cards or facts.
- Python gets a frozen `managym.ObservationLimits(*, cards_per_player=60, …)`
  with value equality, hashing, `repr`, pickling and `as_dict()`.
  `ObservationLayout(*, policy_history=False, focus_objects=2, limits=None)`
  takes it and exposes `layout.limits`. The flat keywords stay on
  `ObservationLayout` as one deletable compatibility graph, each bound as
  `Option<usize> = None`: passing any warns `DeprecationWarning` for removal
  in `0.4.0`; passing one together with `limits=` raises `ValueError`;
  omitted ones take `ObservationLimits::default()`; `max_focus_objects`
  forwards to `focus_objects` (F5). Every caller in the repository
  converts, including `__reduce__` and `managym/replay.py::_search_layout`,
  which reads the four new limits from recorded shapes and falls back to
  64/128/4096/2048 for a receipt that predates them.

### Format-1 batch archives keep their wire keys

`archive.rs::SavedConfig` `#[serde(flatten)]`s `ObservationEncoderConfig` and
checks `header.schema == schema(&layout)` over resolved shapes. It gets its
own explicit flat `max_*` format-1 fields, always written; the four new keys
decode to the legacy 64/128/4096/2048 when absent, so every stored archive
and backend capture still decodes and still matches its schema hash. No
format bump (F3).

### manabot: `ObservationConfig` is the limits' serialized spelling

`ObservationConfig` keeps its flat `max_<limit>` fields and gains
`max_relations`, `max_effects`, `max_effect_details` and `max_effect_members`
(positive; omitted from a dump when equal to the fixed literals
256/128/4096/2048, not to a moving default, so every existing dump keeps its
bytes and a later default change never flips what a saved dump contains).
`max_cards_per_player`, `max_permanents_per_player` and `max_events` gain
`gt=0`, and decision-memory all-zero-or-all-positive is checked on
construction (F5). `architecture_identity` (`manabot/model/architecture.py:73`)
drops the four new keys before hashing, so a non-default relation limit never
changes a model's identity and existing receipts stay byte-identical (F4).
The older row limits (`max_actions`, `max_facts`, …) stay in the hash: removing
them would change every stored receipt. Defaults are read from `managym.ObservationLimits()`, not written
again. `ObservationConfig.limits` returns the native value and
`ObservationSpace` passes it to the layout. A test holds the two together:
the config's `max_*` fields are exactly the native limit names, with equal
defaults.

`manabot.env.observation.RELATION_ROWS` and
`manabot.env.shared_effects.{SHARED_EFFECT_SHAPES, EFFECT_ROWS, DETAIL_ROWS, MEMBER_ROWS}`
are deleted (neither is published); their three test readers take the extents
from a space.

Choice made for review. Passed over: a nested `limits` field on
`ObservationConfig` (finding 5), and Python-owned defaults mirrored into Rust
(two tables to keep equal).

### One compatibility rule, at load and at run time

Columns, dtypes, `focus_objects` and object strides are the model contract;
row limits belong to the run. One predicate, built from the native role table
and exposed on the layout, is used by `validate_saved_columns` (checkpoint
load) and by every place that today demands `batch.layout.shapes ==
space.shapes` for one model: `observation_spans` (`policy/spans.py:381`),
`unpack_observation` (`policy/captured_observations.py:61`) and
`env/target_practice.py:114`. Buffers on a row-limit axis may have any row
count; capacities and bucket sizes are read from the incoming
`batch.layout`, not the policy's space. This makes
`backends/torch/bot.py::evaluate_observation`'s action widening work; a
regression test scores an observation with more offers than
`space.config.max_actions` (F2).

Cross-checkpoint checks (`eval/card_evaluation.py:175`,
`sim/native_game.py:232`, `eval/vector.py`, `sim/sim.py`) still require equal
spaces; see Deferred findings.

So a saved config that omits the four new limits loads at the runtime
defaults: the pinned pilot keeps 60/40/32 object strides from its own record
and gains 256 relation rows. Nothing about a stored file is rewritten.

Passed over: reading an omitted limit as the legacy 64. It keeps the strict
check but leaves every released checkpoint failing on the boards this Task
exists for, and treats a runtime bound as model identity.

### Defaults that move

- `permanents_per_player` 40 → 256 in the native default, the stub and
  `ObservationConfig`. **For review:** `elemental_self_play()`
  (`recipes/builders.py`) keeps its explicit 40: its docstring says its
  observation is the frozen `elemental-long-183-v1` recipe's, and it runs
  padded (`bucketed_shapes` default `False`), where 256 costs 2.1×. Passed over:
  256 with `bucketed_shapes=True` (no cost for its `masked_mean` model, but
  changes a recipe that claims to mirror a frozen one).
- Frozen definitions keep their values: `experiments/tla_frontier.py` and
  `experiments/mana_taps.py` name 96, the regimes under `experiments/regimes/`
  name 40 or 96. `experiments/opponent_memory.py` inherits the default, so it
  gains an explicit `max_permanents_per_player=40` to stay what it was.
  MTG-540's experiment is not edited.
- Relations 64 → 256 for every run on this revision, frozen ones included: a
  frozen regime never named the bound, and the only games it changes are ones
  that used to end in a capacity error.

## Acceptance check

```
uv run --extra dev python -m pytest tests/env/test_observation_limits.py \
  tests/model/test_pinned_pilot.py tests/test_public_api_contract.py \
  tests/env/test_named_observation_layout.py -q
uv run python scripts/public_api.py check
```

`test_observation_limits.py` builds one constructed position with 66 relation
rows and 97 permanents on a side and shows, through
`managym.encode_observation_batch` and a policy forward: it encodes under
default limits; it raises `managym.ObservationCapacity` naming
`continuation relations 66 > 64` under `ObservationLimits(relations=64)`; the
config's fields equal the native limits; and a checkpoint record saved with
`relations: [64, 49]` is admitted while one with a different permanent stride
is refused.

## Absent and error states

- A limit of zero is refused when the layout is built, as now; decision-memory
  limits are all zero or all positive.
- Overflow of any limit raises `managym.ObservationCapacity` with the field,
  count and limit. Only `action_overflow="first-legal"` truncates.
- A saved config with no relation or effect limits means the runtime default.
- A checkpoint whose object strides differ from the space it is checked
  against is refused with the buffer named.

## Operational boundary

The final [cost table](../docs/observation-and-model.md#cost-of-max_permanents_per_player256-on-padded-forwards)
holds relations at 256. At 256 permanents versus 40 the padded CPU sample was
roughly six times as expensive with learner preparation and three times with
inference preparation. Bucketed `masked_mean` kept similar timings. The earlier
exploratory timings do not identify the preparation mode. Local verification
used focused model and training checks. Full suites are deferred to CI.

Engine Budget must not move: the change adds no allocation and no per-row
work; a moved `bench_steps` digest would mean a benchmark encodes under
defaults and is recorded with `scripts/engine_budget.py record --reason`.

## Exclusions

- No token stacking, no new columns, no input version.
- `KNOWN_LIBRARY_ROWS` stays an engine-state bound.
- Raising a limit on a run already in progress, and resuming a run under
  object limits other than the ones it started with.
- `historical_mean` as the model default, and `bucketed_shapes=False` as the
  loop default.

## What goes

- `continuation::RELATION_ROWS`, `shared_effects::{EFFECT_ROWS, DETAIL_ROWS, MEMBER_ROWS}`.
- The eleven flat `max_*` fields of the Rust `ObservationEncoderConfig`
  (about 21 construction sites in `managym/` convert to `limits`).
- `manabot.env.observation.RELATION_ROWS`; `SHARED_EFFECT_SHAPES`,
  `EFFECT_ROWS`, `DETAIL_ROWS`, `MEMBER_ROWS` in `manabot/env/shared_effects.py`.
- The row-count comparison for limit axes in `validate_saved_columns`.
- Survives: every serialized `max_*` key, the published `ObservationConfig`
  fields and `ObservationLayout` keywords, checkpoint files, regimes, the
  pinned pilot's bytes and recording.

## Passes

Branch synced onto main `bf42c0cde` on 2026-11-30 (F6); docs drafted before pass 1.

### User-facing docs written

- `docs/engine.md` — `managym.ObservationLimits`, `ObservationLayout(limits=..., focus_objects=...)` + deprecation shim, format-1 archive compatibility, `ObservationCapacity` example, canonical 14-limit table (`#observation-limits`), and updated `observation_layout()` variable-extent note.
- `docs/observation-and-model.md` — `ObservationConfig` (`max_<limit>`, `.limits`, dump/identity stability), one compatibility rule at load and runtime (`#observation-limits-and-compatibility` and `#what-a-checkpoint-is-bound-to`), updated Layout table defaults, and the padded vs bucketed forward cost table for `max_permanents_per_player=256`.
- `manabot/README.md` — updated `#shared-effect-inputs` and `#policy-action-capacity` around `ObservationLimits` / `ObservationConfig.limits`.
- `managym/README.md` — updated shared-effect and policy-input capacity paragraphs to point to `managym.ObservationLimits` and `docs/engine.md#observation-limits`.

1. **Native limits and checkpoint compatibility** — complete in `f4cb29a3f`. The 66-relation fixture scores through action widening, the original format-1 batch decodes, and the pinned pilot, public API and debug Rust capacity checks pass.

   At 40 permanents, the padded CPU median for prepare and forward was 15.25 ms
   with 64 relations and 31.74 ms with 256. Both arms used 64 repeated rows from
   `collision_branches()`, 64 action slots, width 64, two attention layers, one
   thread and the same policy weights. The paired run alternated limits and
   measured 12 calls per arm after four warmups. Measure the permanent increase
   with the relation limit held at 256 before updating the cost table.

2. **Permanents at 256 and the standing configs** — complete in `a8fe16f54`. The 97-permanent, 66-relation fixture encodes, archives and scores, and both smaller limits raise typed errors. Fresh settings use 256. Opponent-memory and Elemental keep 40. Focused checks report 46 passed and one CUDA skip.
3. **Final audit** — complete in `5791760fe`. The engine and model docs match
   the live layout and the encoding examples ran successfully. Arena admission
   and replay preserve explicit relation and shared-effect capacities. The
   directed layout, arena admission, frontier registration, and monitoring
   checks covered 29 distinct passing tests. The public API snapshot check
   passed. The complete debug Rust suite and Engine Budget remain for CI.

4. **Finish the runtime contract (post-implementation concept review, `scratch/concept-review.html`)** — next.
   The review at `b73887e1d` found the stride/row-limit rule stops short of
   three surfaces; each was confirmed in the source on 2026-11-30.
   - **R1 replay.** `manabot/sim/replay.py:201` compares
     `expected_world(...) != current_binding_form(binding)` exactly, so a
     scenario trace saved with `relations: [64, 52]` fails with
     `scenario world/setup/input mismatch` once the default is 256. Route it
     through `validate_checkpoint_world` (closing `env` on failure); add a
     replay test of a pre-change trace in `tests/verify/test_checkpoint_scenarios.py`.
   - **R2 one layout owner on a selection.** Add `ObservationSelection.layout`
     (the batch's layout; space layout when empty) and read capacities from it:
     `PackedActions.pack` (`training/rollout/actions.py:67`, uses
     `space.config.max_actions`), `concatenate` (`policy/spans.py:211`, checks
     `space.config`, fails late in `gather`), empty `project`, and
     `backends/mlx/state.py:254` (`space.shapes`). `evaluate_observation`
     (`backends/torch/bot.py:24`) widens actions by building a layout, not a
     Pydantic space copy. Test: pack and concatenate a selection widened past
     `max_actions`.
   - **R3 `ObservationLayout` as a value.** Add `__eq__`, `__hash__`,
     `__repr__`, `focus_objects`, `policy_history` (additive; `public_api.py
     record`), so `spans.batch_layout`'s `lru_cache` hits across widened calls
     and archive loads and pickling round-trips equal. Move encode-time
     `action_overflow` off the layout's config onto `ObservationBatch` so a
     format-1 archive records the mode actually used. Fix the stale "Up to 64
     relation rows" comment (`continuation.rs:32`).
   Choices for review (headless, recommended directions taken):
   `evaluate_observation` widens only actions; a caller wanting more relations
   than a checkpoint names supplies a runtime space (passed over: clamping every
   row limit to the defaults, which silently changes what a caller asked for).
   Archives record the real overflow mode (passed over: a fixed `"Error"`
   format-1 constant, which keeps capture bytes but records a falsehood).
   Teaches: whether any other reader still sizes from `space.config`.
   Done when the acceptance check plus the replay, selection and layout
   equality tests pass and `public_api.py check` is clean after `record`.

## Deferred findings

- **Cross-limit matchmaking (concept review F7).** `eval/vector.py:189`
  (`vector_layout_key`), `sim/sim.py:220` (`_shared_observation_config`),
  `eval/card_evaluation.py:175` and `sim/native_game.py:232` refuse to seat two
  checkpoints whose observation configs differ, e.g. a 256-permanent
  checkpoint against a 40/96 baseline. Takes: for equal object strides, encode
  one batch at the elementwise max of row limits (possible once the pass-1
  predicate lands); for different strides, encode per seat or remap object
  joins. Separate Task.
- **0.4.0 removals:** the unused `_is_agent_template` buffer
  (`backends/torch/policy.py:278`, never read) and the deprecated flat
  `max_*` keywords on `ObservationLayout`.
- **Row limits out of `architecture_identity`.** It drops the four new limits
  but still hashes `max_actions`, `max_facts`, `max_events`,
  `max_decision_*` to keep `layout_version: 2` receipts byte-identical;
  unifying them needs `layout_version: 3`.
- **Resuming under larger object limits** is sound for `masked_mean`, not for
  `historical_mean` or belief models; nothing checks it (from questions.md).

## Done when

- A 66-relation, 97-permanent position encodes and reaches a policy under
  default limits, and overflows by name under smaller explicit ones.
- A source search finds no definitions or uses of the retired row constants.
- The pinned pilot test, the public API check and contract test pass with no
  `--allow-break` and no re-recorded pilot.
- Frozen regime files and `experiments/tla_frontier.py` are unchanged.
- Existing format-1 batch archives decode; an observation with more offers
  than the checkpoint's `max_actions` scores through `evaluate_observation`.
