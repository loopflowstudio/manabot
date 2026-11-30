# MTG-534 — Standing TLA trophy recipe, control cohort, promotion ledger

## Outcome

A TLA trophy trial is one short file naming the standing recipe (`tla-v1`), a
preset (`small` / `medium` / `large`) and one change. It trains only the
candidate; `eval_jobs(state)` seats it against the frozen `tla-v1` controls in
R2 at equal updates and equal active time, plus anchors. Promotion rules and a
ledger are written once. No GPU spend. MTG-509 is the first consumer.

The full design (pass 1–3 plan) is at `808483148^:scratch/plan.md`; pass 3
removed `scratch/` early. Docs are the current contract: `docs/experiments.md`
("The standing TLA recipe"), `manabot/recipes/tla_trophy.md`,
`docs/training.md`, `experiments/README.md`.

## Acceptance check

```bash
uv run etude check experiments/tla_trial_template.py
uv run etude check manabot/recipes/tla_trophy.py
uv run python -m pytest tests/training/test_tla_trophy_recipe.py \
  tests/training/test_tla_trophy_cohort.py tests/eval/test_tla_control.py \
  tests/eval/test_experiment_files.py tests/test_package_boundaries.py -q
uv run python scripts/public_api.py check
```

## Done

- Passes 1–2 (`19ab8e0b3`, `e5c46c30e`): presets, pools, 36 pins, pin reader,
  helper. Pass 3 (`808483148`): recipe `Config`/`settings`/`train_settings`/
  `training_job`, unplaced controls with per-deal `head_to_head` seatings,
  template, ledger test, wave memory. Settings equal both incumbents at HEAD.

## Pass 4 (next): concept review 4 fixes (`scratch/concept-review.html`, 11:57)

All five in-scope findings, recommendations taken headless (questions 1a, 2a,
3a). F2–F4 change scheduled tournaments: fixed once a trial runs.

1. **F1 boundary (failing on HEAD, reproduced this realign):**
   `tests/test_package_boundaries.py::test_evaluation_child_modules_import_without_array_framework`
   fails with `AssertionError: ['etude.train']` because `manabot.eval.tla_control`
   imports `manabot/recipes/tla_trophy.py` (training stack) and top-level
   `manabot.training.report.head_to_head`. Move `RECIPE_VERSION`, `ROOT`,
   `POOLS`, `corpus_input`, `corpus_path`, `playable`, `deck`, `Preset`,
   `SMALL`/`MEDIUM`/`LARGE` into new training-free
   `manabot/recipes/tla_trophy_spec.py`; `tla_trophy.py`, the cohort,
   `tla_control.py` and `experiments/tla_trophies.py` import from it (no
   re-export layer beyond what trials need; trials read `tla_trophy_spec.*`
   directly if simpler). Import `head_to_head` (and ML/PERF) inside
   `control_report()`. Add `tla_trophy_spec.py` to `tla_control`'s
   `Environment.files` (`git add -N` first). Passed over 2b (spread across
   cohort and tla_control).
2. **F2 mutual-nearest equal time:** `time_comparisons()` emits `(i, j)` only
   when candidate `i` and control `j` are each other's nearest by
   `training_seconds` within 15%; when ended, the last mutual pair is the
   160-deal endpoint. Test: on the `speed=1/1.5` fixture every candidate
   checkpoint appears at most once per control (today u250 pairs with both
   u350 and u400); pairs are monotone across incremental prefixes for speeds
   0.4×–2.5× on MEDIUM and LARGE; the 1.8× fixture still pairs u400 with u250.
   Passed over: dedupe by checkpoint after the fact (a running pair later flips).
3. **F3 symmetric control pairing:** equal time loops every candidate lineage
   over every control run (delete `by_seed.get(..., controls[0])`). Test:
   3-seed rc (40901–40903) plays each control equally. Passed over 1b
   (same-seed only, raise otherwise) and round-robin (2:1 when M % K != 0).
4. **F4 slots and caps:** equal updates (one job per control checkpoint) and
   anchors (one per anchor) use `CheckpointSlot()` with
   `games=len({run.seed for run in runs}), seeds="every"`; equal time stays per
   pair. Each job's cap from its own deal count: 0.5 h / USD 0.65 per 32-deal
   job, 1.0 h / USD 1.30 per 160-deal job (delete the family-split cent
   allocation). Extend the `etude.page.build` test: pooled scores, no phantom
   players, full coverage, no notes once complete.
5. **F5:** `Config.updates` / `checkpoint_every` default to `MEDIUM`'s;
   `training_job` still enforces preset parity. Check
   `etude check manabot/recipes/tla_trophy.py`.
6. Remove `scratch/` in the final pre-land commit only (not mid-loop).

Docs already updated in this realign (`docs/experiments.md`): mutual-nearest
symmetric equal time, `CheckpointSlot` families, per-job caps,
`tla_trophy_spec.py` in the promotion PR file list. Implement must match them.

Teaches: whether the eval child stays training-free and the report pools
correctly with slot tournaments. After this pass, the acceptance check above is
the release check.

## Choices for ship-review

- Helper in `manabot/eval/tla_control.py` (callback path fixed once a trial runs).
- `tla-v1` restates incumbent values; settings-equality test is the link.
- `large` one seed, caveated at equal time.
- Guard thresholds (saturation ceiling 0.151/0.111, 24 GiB RSS, 11 GiB VRAM) are new numbers.
- rc verification runs become the next cohort.
- Review 4: 1a symmetric, 2a spec module, 3a slots + startup-safe floors. A full
  2-seed MEDIUM pass reserves ~USD 15–20 (under `--max-usd 25`) until F6.

## Deferred findings

- **F6 (Etude):** `etude/jobs.py:group_evaluations` sums per-job caps,
  including startup per job. A loopflowstudio/etude Task would budget one
  shared startup allowance per grouped eval, letting per-job floors shrink.
- **`ModelConfig.world` names three things** (retired label, deck admission,
  card-program toggle). A 0.4.0 Task would replace it with a boolean, keeping
  read aliases.
- **No VRAM series in training panels.** A Task would log
  `coordinates/vram_peak_bytes` per update and plot it beside RSS; the ledger
  marks peak VRAM bench-checked until then.
