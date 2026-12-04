# Plan: Fork a learner milestone after additive input and catalog changes (MTG-695)

## Outcome

A self-play run whose `SelfPlay.pretrained` is a parent's learner milestone
(`NNNNNNNN-learner.safetensors`) starts with warm Adam, the parent's
`counts.optimizer_updates` and `param_steps`, and its EMA, even after `main`
appended input columns, grew a sized reading (`actions.play_route`
`one_hot:10 -> one_hot:11` in `613950d145`), or added cards, names, tokens or
fact kinds (41 Crimson Vow cards in `613950d145`, right after warm forking
landed in `7b115505f`).

**A fork is its parent's model, whichever file starts it** (concept review,
2026-12-03). A policy start already rebuilds the model at the checkpoint's
saved readings and fact kinds, keeps its stored card programs and retired token
rows, and binds new cards through `manabot/policy/binding.py` with
`weights[1:].mean(axis=0)` rows. A learner start does the same for `raw`; the
milestone adds EMA and Adam, which follow the binder's row map (new rows: mean
weights, zero moments). Columns `main` appended after the parent are not read,
exactly as for a policy start; nothing is widened, so no tensor is part old
and part new and `param_steps` carries over unchanged.

**Marked for review (deviates from the Task text).** The Task asks that newly
appended columns and one-hot bins be "freshly initialized (weights per policy
loader)". The policy loader has no such weights: it never reads appended
columns. The previous plan widened the learner to current columns, which needed
three invented rules (zero new columns, moved one-hot overflow slot,
`param_steps` on half-new tensors), a Python restatement of the native
projection layout, and made a learner start and a policy start of the same
parent produce different models. Passed over for those reasons. If a lineage
must read new columns, widening becomes one explicit act for both kinds of
start (separate Task). `scratch/questions.md` Q1.

**Marked for review (on-disk format).** The milestone carries everything a
policy checkpoint records: `world_fields` header (`world_binding`,
`writer_catalog`, `input_columns`, `input_readings`), fact kinds, and the
policy's lookup buffers, including the `semantic_cards.tokens` program table
(~11.5 MB measured at the local size; parameters dominate at recipe size).
Passed over: the earlier ~215 KB subset, which forced current programs on a
fork and made it disagree with a policy start on cards whose programs changed.
Adding fields later is harder than dropping them once parents are published.
`scratch/questions.md` Q2.

## Shared mechanisms

- **Model from the parent's record, in one place.** `create()` /
  `backend.runtime.create_policy` today builds `ActorCritic` with the parent's
  readings but the current `FACT_KINDS` and current token-table size, then loads
  strictly (`manabot/backends/torch/runtime.py:57-67`; torch checkpoint loader
  does pass `fact_kinds` and resizes the token table,
  `manabot/backends/torch/checkpoint.py:222-239`). Read, not run: a policy start
  across a grown `FACT_KINDS` or a retired token likely fails today. Build the
  learner from the loaded parent's shape (readings, fact kinds, token rows,
  program table) in one place so policy and learner starts share it. Check MLX
  `manabot/backends/mlx/runtime.py` for the same gap.
- **One binder, four arrays.** Expose the row map that `rebind_program_tokens`
  and `named_rows` compute (`manabot/policy/binding.py`) and apply it with a
  fill rule to `raw`/`ema` (mean of `[1:]`) and `exp_avg`/`exp_avg_sq` (zero).
  `renamed_name_texts()` seeded rows copy weights only; moments stay zero.
  Binder error messages stay the refusal text (missing key names
  `token_renames.rs`).
- **Learner milestone readable as a policy.** `export_learner_milestone` writes
  the policy record and buffers beside the four parameter copies, so the
  restore reads its `raw` part through the shared policy reader
  (`load_checkpoint` path) and admits it like any published policy. Rolling
  saves (`write_learner` via `export_continuation`) stay unchanged and strict.
- **`resume_buffers` stays strict**; the fork admits the catalog through the
  binder instead. No `allow_differ`.
- **Older milestones** (no recorded policy record/buffers, i.e. written between
  `7b115505f` and this change): existing exact-match check only, with the
  existing advice to start from the sibling raw policy with `warmup_updates`.

## Passes

Pass 1 complete in `81ea38c8a`: both entry points retain saved readings and fact kinds with raw-policy output parity, warm Adam/EMA and update-zero retry. Public API check passed in 0.8s and scoped verification passed 233 tests in 70.6s (Torch and MLX). At current catalog size the semantic lookup arrays occupy 11,621,042 bytes, including 11,460,640 bytes for the card programs.

Pass 2 complete in `41013ec42`: the policy binder moves raw, EMA and Adam through the same catalog joins. A reconstructed earlier catalog with one fewer Crimson Vow card, reordered names, and renamed and retired tokens verified both training entry points and retry at update zero on Torch and MLX. Exact-deck bindings, older milestones and rolling saves retain their strict checks. Pass scope `905563719` verified 236 tests in 25.9s. Policy binding and rolling-save checks passed 13 tests in 7.3s, and the public API check passed in 0.9s.

Pass 3 complete in `50757ea2b`. `docs/training.md` explains the exact-deck limit beside catalog growth and the separate rolling-save checks. The acceptance suite passed 134 tests in 60.44s, including Torch and MLX, and the public API check passed in 1.28s. The pass-scoped verification selected no checks for the docs diff from `a2f23202e`. The exported fixture milestone confirmed 11,621,042 bytes of lookup buffers, including 11,460,640 bytes of card programs.

## Done when

- A learner milestone written before an additive column, sized-reading or
  catalog change restores through `restore_pretrained_learner` via
  `fresh_iteration` and `self_play` (retry at update 0 included), keeping warm
  Adam, `counts.optimizer_updates` and `param_steps`, with step-0 outputs equal
  to the same parent's raw policy started through the policy path.
- Non-additive changes, unexplained catalog removals, corrupted milestones and
  rolling-save schema drift are refused with messages naming the difference.
- Acceptance passes:

```bash
uv run python scripts/public_api.py check && \
uv run --extra dev pytest \
  tests/training/test_warm_fork.py \
  tests/training/test_portable_adam.py \
  tests/training/test_cross_backend_continuation.py \
  tests/model/test_checkpoint_binding.py \
  tests/model/test_input_readings.py \
  tests/test_public_api_contract.py \
  tests/test_package_boundaries.py
```

## Review targets

Concept review of `ce31ae19c` (`scratch/concept-review.html`, 2026-12-03):
the four earlier targets hold (one construction path via `policy_from_arrays`
→ `create_policy`; `RowBinding` moves EMA and moments; `resume_buffers` and
rolling saves untouched; the `play_route` test compares against
`backend.load_policy` of the sibling raw file). It raised four `Fix here`
findings, scheduled as pass 4. The next review passes when:

1. **A learner milestone always carries its policy record.** A milestone
   without `policy` in its header is refused in `read_pretrained_learner`
   with the docs' advice (start from the sibling raw policy with
   `warmup_updates`). `LearnerFork.checkpoint` is required, `inputs` and the
   exact-match branch in `restore_pretrained_learner`
   (`learner_checkpoint.py:300-312`) go, `admit_learner_arrays` no longer
   takes `shapes=None` for that path, `create()` builds a learner arm one way,
   and the "older learner milestones" paragraph in `docs/training.md` (~line
   897) becomes one sentence. A test writes a record-less milestone and
   checks the refusal text.
   **Marked for review:** record-less milestones exist only from `7b115505f`
   (2026-12-03, in no release; newest tag v0.3.1). Passed over: keeping the
   path with `# compatibility: remove in 0.4.0`, which is the answer if a
   parent run with such milestones must fork with warm Adam (Q4).
2. **`LearnerFork` is renamed `AdmittedLearner`** (it is the admitted parent,
   like `AdmittedPolicy`); `LearningFork` keeps its name (serialized
   `learning_fork`).
3. **A milestone whose stored buffers disagree with its own digests** is
   refused with a message saying the milestone's buffers differ from its
   record, not the rolling-save "card catalog changed" advice; a test tampers
   the buffers without fixing the digests.
4. **Both entry points pass `checkpoint=fork.checkpoint` plainly**
   (`self_play.py:1337`, `:1555`); the `create` double in
   `tests/training/test_training_run_record.py` takes the parameter.

Not fixed (review notes): the milestone states model/observation/readings/
digests in both the shared header and the nested policy record, reconciled by
three comparisons — kept so `write_learner` stays one function. Torch reads
fact kinds from a module shape where MLX reads recorded dims — correct, local.

## Passes (remaining)

Pass 4 (~30 min): the four targets above, then the acceptance command under
`## Done when`. Teaches nothing new about the model; it removes the second
milestone kind before parents are published in this format.

## Deferred findings

- **Widening a lineage to new columns** — File Task if Q1 is answered "yes":
  one explicit operation for policy and learner files alike.
- **Smaller milestone (215 KB subset)** — Drop unless Q2 is answered "no";
  costs agreement with the policy start on changed programs.
