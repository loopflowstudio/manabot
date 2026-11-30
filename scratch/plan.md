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

- Pass 4 (`088c87a0a`): training-free evaluator imports, symmetric mutual-nearest
  equal-time pairs, shared equal-update and anchor tournaments, per-job caps,
  and standalone MEDIUM defaults. Both Etude checks and the public API check
  passed. Targeted pytest had 106 passes and one MLX-dependent skip. Synthetic
  MEDIUM and LARGE pages had full coverage and no notes.

## Choices for ship-review

- Helper in `manabot/eval/tla_control.py` (callback path fixed once a trial runs).
- `tla-v1` restates incumbent values; settings-equality test is the link.
- `large` one seed, caveated at equal time.
- Guard thresholds (saturation ceiling 0.151/0.111, 24 GiB RSS, 11 GiB VRAM) are new numbers.
- rc verification runs become the next cohort.
- Review 4 used symmetric mutual-nearest time pairing, a shared spec module,
  and slots with per-job caps. The offline two-seed MEDIUM fixture at the
  controls' pace declares 43 jobs with USD 32.50 in eval caps. That exceeds
  the original USD 25 assumption for a full pass. No GPU work launched.
- Etude averages opponent scores on seated curves and omits a point interval
  when a checkpoint meets multiple controls. The promotion readout needs
  its pooled interval from the evaluation records.
- Remove scratch/ in the final pre-land commit.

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
