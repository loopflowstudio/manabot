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

- **Model from the parent's record.** Both starts use the admitted policy's
  readings, fact kinds, token rows and program table when building the learner.
  Torch shares token-table sizing between inference and training. MLX uses the
  dimensions recorded by the checkpoint.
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
- **Older milestones** without a policy record are refused at admission. Start
  from the sibling raw policy with `warmup_updates`. The format without the
  policy record was introduced in `7b115505f` and did not ship in a release (Q4).

## Passes

Pass 1 complete in `81ea38c8a`: both entry points retain saved readings and fact kinds with raw-policy output parity, warm Adam/EMA and update-zero retry. Public API check passed in 0.8s and scoped verification passed 233 tests in 70.6s (Torch and MLX). At current catalog size the semantic lookup arrays occupy 11,621,042 bytes, including 11,460,640 bytes for the card programs.

Pass 2 complete in `41013ec42`: the policy binder moves raw, EMA and Adam through the same catalog joins. A reconstructed earlier catalog with one fewer Crimson Vow card, reordered names, and renamed and retired tokens verified both training entry points and retry at update zero on Torch and MLX. Exact-deck bindings, older milestones and rolling saves retain their strict checks. Pass scope `905563719` verified 236 tests in 25.9s. Policy binding and rolling-save checks passed 13 tests in 7.3s, and the public API check passed in 0.9s.

Pass 3 complete in `50757ea2b`. `docs/training.md` explains the exact-deck limit beside catalog growth and the separate rolling-save checks. The acceptance suite passed 134 tests in 60.44s, including Torch and MLX, and the public API check passed in 1.28s. The pass-scoped verification selected no checks for the docs diff from `a2f23202e`. The exported fixture milestone confirmed 11,621,042 bytes of lookup buffers, including 11,460,640 bytes of card programs.

Pass 4 complete in `45bbedcc0`. The milestone requires its policy record and identifies corrupt lookup buffers. The public API check passed in 1.24s, acceptance passed 134 tests in 54.54s on Torch and MLX, and verification scoped to `da5de4e68` passed 256 tests in 43.77s including the training run record tests.

Pass 5 complete in `0f0918287` after sync `babfe3af9b` brought in MTG-694 (`f522d5796`). The default exporter includes the policy record and the guide budgets about 260 MB per `w384l8` milestone. Resuming at update two backfilled the missing file with the sibling raw policy record and the selected save's tensors. A fork from that file reproduced raw, EMA, Adam moments and step counts at update zero. The older-file refusal names the raw sibling and `warmup_updates`. The public API check passed in 0.80s, acceptance with MTG-694's tests passed 139 on Torch and MLX in 61.36s, and verification scoped to `babfe3af9b` passed 237 tests in 25.18s including the dev extension build.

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

## Concept review

Concept review of `4c5dfaf13` (`scratch/concept-review.html`, 2026-12-03): the
four pass-4 findings are met (policy record required, `AdmittedLearner`,
digest-checked buffers with their own message, explicit `checkpoint=`). Concepts
line up on this branch; the mismatch is `main` after MTG-694.

## Review targets

1. Branch is synced with `origin/main` (includes `f522d5796`);
   `checkpoint_learner=True` stays the default and default milestones are
   written by `export_learner_milestone` with the policy record.
2. `docs/training.md` tells one story: drop "A fork requires matching model and
   observation settings, input readings and lookup-buffer digests", "The learner
   file omits lookup buffers and is smaller…", and "Older milestones with a
   learner file from an explicit opt-in are already available for forks"; the
   disk figure includes lookup buffers (~11.6 MB per milestone).
3. MTG-694's tests that fork from a default milestone fork from one this
   branch's exporter wrote; a resumed-parent test shows the backfill milestone
   carries a policy record and forks warm.
4. Refusing a record-less milestone says the situation in one sentence: written
   before milestones recorded their policy, so it cannot be bound to the current
   catalog; start from the sibling `NNNNNNNN-raw.safetensors` with
   `warmup_updates` (`manabot/training/state/learner_checkpoint.py:228`), same test.
5. Acceptance command above passes, plus MTG-694's added tests.

Decision for review (headless, Q4/review Q1 → 1a): keep refusing record-less
milestones; land before the next parent launch from `main`. Passed over: the
exact-match path with a `# compatibility: remove in 0.4.0` marker for a
few-hours window. Reading the sibling raw file's record was passed over because
an Etude input stages one file.

Left alone (review notes, no fix): duplicated model/readings/digests between
the shared header and nested policy record (keeps `write_learner` one function);
the second shape check in `restore_pretrained_learner`.

## Deferred findings

- **Widening a lineage to new columns** — File Task if Q1 is answered "yes":
  one explicit operation for policy and learner files alike.
- **Smaller milestone (215 KB subset)** — Drop unless Q2 is answered "no";
  costs agreement with the policy start on changed programs.
