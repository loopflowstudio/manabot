# MTG-584 Plan: Size stack and fact buffers for FDN trophy self-play positions

## Outcome

Brief: assess stack and fact budgets and memory footprint for the 11 stack and
19 fact overflows in MTG-540 (`c61dad81c`), preserving checkpoints and typed
overflow; verify representative receipts in the normal policy encoder; no rental.

The answer has two halves (concept review, `scratch/concept-review.html`):

- **Facts are a row budget (`CapacityRole::RowLimit`).** Raise the native
  default and `tla_trophy` (`tla-v2`) to `max_facts=2048`. No checkpoint binds
  it; `max_facts` is always serialized (no `exclude_if`), so every saved config
  keeps its value. This removes all 19 fact stops (599 max observed).
- **The stack is an object stride (`CapacityRole::ObjectStride`)**, part of what
  a cohort's model is, like permanents. **The stack default stays 32.** Deep
  stacks (11 stops in 439,498 games; 6 are `Homunculus Horde` doubling) still
  stop with a typed `ObservationCapacity` in `tla_trophy`, exactly as the 65
  permanent stops past 96 do. Stack and permanents rise together at the next
  cohort cut (`tla-v3`). The report and PR say this plainly.

Typed overflow is unchanged: any position over a configured limit raises
`managym.ObservationCapacity` naming field, count and capacity; nothing truncates.

## Evidence (MTG-540 census, reproduced on `9187912ab`)

439,498 games, 0 engine errors, 102 `ObservationCapacity` stops: permanents 65
(`97..178` > 96), relations 7 (already fixed by MTG-548), **stack 11**
(`33..34` > 32), **facts 19** (`528..599` > 512, all `ContinuationProgram`
`effect_execution` tokens; 18 from TLA cards). All 30 stack/fact receipts replay
with `matches_binding=True, matches_error=True`. Reproducers (seed `65868`, 34
`Authority of the Consuls` triggers; seed `113993`, 599 `Koh, the Face Stealer`
facts) are in `scratch/fdn_reproducers.jsonl`.

Memory (`w160l8` 5×32, `B=256`): CSR `ObservationBatch` stores live rows only
(0 bytes added). Bucketed `live_tokens=True` minibatches with up to 512 facts
pay **0 MB** extra. A 599-fact minibatch buckets to 1024 at `3.36 GB` saved
`bf16` tensors. A 1025–2048-fact minibatch is estimated at `~4.9 GB` of saved
tensors against the 11 GiB per-process VRAM cap on a 2-slot L4.
Unbucketed padded: `+13.76 MB` host `Prepared` and `~+750 MB` `bf16` saved
tensors per `+512` fact slots.

## Choices made for review (headless)

1. **`facts=2048`** (passed over `1024`: only 1.7× over 599; `4096`: `~+4.5 GB`
   bf16 spike risk on CUDA padded facts).
2. **Stack default stays 32** (review Q1(a)). Passed over raising it to 128:
   `max_stack_objects` omits 32 on dump, so with a 128 default a pinned 32
   dumps as omitted and re-validates as 128 (`self_play.py:1298`
   `SelfPlay.model_validate(settings.model_dump())`), silently moving
   `tla_trophy` off its cohort; omission would gain two meanings, which cannot
   be undone once checkpoints are written. No recipe on main would use 128.
   Dropped with it: the `from_checkpoint` stack rule, the `GameAttempt` patch,
   and all `max_stack_objects=32` pins.
3. **One reader rule** (review Q3(a)): `policy_input_mismatch` in
   `manabot/env/observation.py` beside `ObservationSpace`:
   native `accepts_layout` plus equal decision contract (`max_actions`,
   `action_overflow`, decision-memory presence and `include_own`,
   `max_focus_objects`, `policy_history_version`, and when `seat_mana=True`,
   `mana_payment` and `mana_floats`). Row budgets may differ. Object strides
   must match. The helper stays internal.
   - **Caught while writing docs:** `eval/vector.py` must pass `seat_mana=False`
     (matching `docs/evaluation.md` and `tests/eval/test_vector_eval.py`),
     because two checkpoints seated in one vector deal keep independent
     per-seat `mana_payment`/`mana_floats` via `MatchConfig`. `self_play.py`
     (`pretrained_policy` and `teacher_policy`) keeps `seat_mana=True` because
     the checkpoint reads the run's own seat observations.

## Implemented

- `e3a3199fb` sets the native and trophy budgets to 2048, pins the frozen recipes
  at 512, and uses one reader rule for warm starts, teachers, and vector seats.
  Vector deals record their combined row limits and share slots when the
   combined layout, action-overflow policy and capture settings match.
- `0d630a573` routes MLX warm starts through fresh policy construction on the
  run's space, with the checkpoint's weights and readings. Vector backfill
  compares the encoder's settings. Admission errors name the differing field.
- `f1a613bd5` aligns MLX with Torch by keeping checkpoint critic units and
  bindings on the loaded source policy. The fresh learner takes the weights
  and readings. Self-play publishes its own signed-outcome declaration.
- Concept review at `0d630a573` (`scratch/concept-review.html`, 12:16) had one
  in-scope finding (f7: MLX warm start copied the checkpoint's
  `value_semantic`/`belief_binding`/`world_binding`); `f1a613bd5` built its
  recommended (a). `sim/search/local_update.py` reads `world_binding` off a
  checkpoint it loads itself, never a warm-started learner. Its other findings
  are the Deferred findings below. No implementation work remains.
- QA (`scratch/qa.page.html`) found `manabot sim` and scalar evaluation games
  refusing mixed fact budgets; `shared_space` beside `policy_input_mismatch`
  now sizes the vector runner, `manabot sim` and the scalar evaluation child.
- Publication review found that plain scalar checkpoint players still encoded
  at their own budget. They now encode at the shared game's budget, exercised
  with the 599-fact receipt and the 512-fact checkpoint. Checkpoint-guided
  search keeps its registered policy configuration.
- The retained witnesses live in `tests/fixtures/fdn-stack-and-facts-capacity.jsonl`.
  `tests/model/test_fdn_capacity.py` uses them for typed overflow, archive round
  trip, Torch and MLX scoring, and mixed-budget checkpoint admission.

## Acceptance check

```bash
uv run pytest tests/model/test_fdn_capacity.py tests/model/test_pinned_pilot.py \
  tests/env/test_observation_limits.py \
  tests/model/test_capacity.py tests/model/test_policy_input_rejection.py \
  tests/training/test_tla_trophy_recipe.py tests/eval/test_vector_eval.py \
  tests/eval/test_batch_play.py && uv run python scripts/public_api.py check
```

Done when: default and `tla_trophy` `max_facts=2048`, frozen recipes keep 512,
stack default and all strides unchanged; both receipts reproduce their typed
errors at recorded limits and score cleanly at the sized limits; 2048-fact runs
kickstart from and vector-evaluate against 512-fact checkpoints; docs updated.

Pass 1 passed 34 focused Python checks on the rebuilt CPython 3.13 extension.
Pass 2 passed all 102 acceptance and targeted tests in 393 s on that extension.
Coverage included both retained receipts, the pinned pilot, mixed-budget
vector play, the pretrained and teacher paths, and MLX memory branching on
CPU and MPS. The public API snapshot matched and Ruff checks passed.
Pass 3 passed all 100 acceptance and targeted tests in 347 s, including the
Torch and MLX warm-start metadata regression and MLX memory branches on CPU
and MPS. The public API snapshot matched and Ruff checks passed.
The compress pass shared checkpoint loading and deck admission between warm
starts and teachers and isolated vector row-budget selection. Both retained
receipts and the mixed-budget vector regression passed (9 tests, 15.99 s).
The focused Rust debug test remains for CI after its build spent eight minutes
compiling under shared load in Pass 1. Live CUDA memory validation remains
future GPU work.

## Exclusions

- Stack/permanent stride raise for `tla_trophy` (`tla-v3` cohort cut).
- CUDA `facts="live_rows"` compaction.
- `experiments/fdn_vs_fdn_tla.py` (MTG-540 branch only).
- `game_errors` CLI `identities` key (MTG-583).

## Deferred findings

- **Evaluation reads its row budget off the checkpoints** (review Q1; separate
  Task, recommended (a): new tournaments only, retained ones finish under their
  recorded budgets). Vector with two checkpoints widens to the larger budget,
  while a checkpoint vs heuristic encodes at the checkpoint's own budget (512
  for frozen controls), so the same position can play in one deal and hit the
  typed capacity limit in another. New tournaments could raise each positive
  row limit to at least the native default at game admission.
  Not here: the brief says preserve existing checkpoints' behavior and this
  changes which positions frozen controls are scored on. Bias at census rate
  (19/439,498) is far below noise; truncations are counted in game integrity.
  `docs/evaluation.md` states the widest-seat rule today.

- **`actions` is a native `RowLimit` but part of the decision contract.**
  `accepts_layout` admits a 64-action policy on a 512-action layout, so Python
  callers must compare `max_actions`/`action_overflow`. A third `CapacityRole`
  (or native action check) would let the reader rule be `accepts_layout` alone.
  Needs a native change, rebuild, pinned-pilot and archive tests. Separate Task.
- **`architecture_identity` hashes `max_facts` and `max_events`** (MTG-548
  excluded the newer row budgets). A 2048-fact `tla-v2` trial gets a different
  identity than its 512-fact controls with the same model. Nothing gates on it;
  note in the report, file a Task only if a comparison keys on it.
- **MTG-540 FDN-only arm** has no TLA cohort to match and could cut its own
  strides (256 permanents, 128 stack) in its experiment file, removing 76 of its
  stops with no change here. Belongs to MTG-540.
