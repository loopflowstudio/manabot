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

### Pass 2 — catalog changes through the binder
- Expose row maps from `manabot/policy/binding.py` for
  `semantic_cards.token_embedding.weight` and `name_candidates.embedding.weight`.
  `read_pretrained_learner` already admits the parent's `raw` through
  `admit_checkpoint`. Apply that map to EMA and both moments, and replace the
  recorded fork's live buffer comparison with that admission. Continue checking
  recorded buffer digests against the writer's arrays and checking legacy
  milestones and rolling saves against the live arrays.
- Test a parent on a smaller/reordered world catalog (renamed and retired tokens
  from `managym.catalog_token_renames()`, new cards). Retained rows keep moments,
  new rows mean/zero, and raw equals the sibling policy. Exact-deck checkpoints
  compare their non-schema binding fields exactly, including naming vocabulary,
  and `world=None` has no catalog binding path for `card_definitions.weight`.
  Preserve that policy restriction and test its application to learner forks.
- Refusals: unexplained missing key, `belief_count_buckets > 0`,
  `record_vocabulary="hashed"` catalog drift (as the loader), renamed/reordered
  columns (`validate_saved_columns`), changed `ModelConfig`/`ObservationConfig`,
  nonfinite or negative `exp_avg_sq`, older milestone with changed buffers.

### Pass 3 — docs and acceptance
- Docs drafted in place in `docs/training.md` (`#reuse-a-published-policy` and
  `#recovery`): learner fork = parent's model + EMA + Adam; new columns are not
  read; catalog binds as for policies; rolling saves stay strict. Verify the
  implementation matches `docs/training.md` (including measured milestone size).
- Acceptance command below.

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

The next concept review passes when:

1. A learner start and a policy start of the same parent build the same model
   (same readings, fact kinds, token rows, programs) through one construction
   path; no column projection, one-hot remapping or `link_*` creation exists.
2. EMA and both Adam moments move through the binder's own row map; no second
   implementation of renames, definition refs or name admission.
3. `resume_buffers` and rolling-save restore are unchanged and strict.
4. The `play_route` `one_hot:10` fork test compares against `load_checkpoint`
   of the sibling raw policy, not a hand-built expectation.

## Deferred findings

- **Widening a lineage to new columns** — File Task if Q1 is answered "yes":
  one explicit operation for policy and learner files alike.
- **Smaller milestone (215 KB subset)** — Drop unless Q2 is answered "no";
  costs agreement with the policy start on changed programs.
