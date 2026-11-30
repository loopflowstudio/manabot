# Open questions and assumptions (MTG-534)

Assumptions taken in the plan; each is reversible.

- The H2H helper stays in `experiments/tla_control.py`; only the pins and the
  recipe live in `manabot/recipes/`. Would the trophy held-out evaluation be
  better moved into `manabot/eval/` in a later Task?
- Guard thresholds are new numbers: combat saturation no higher than the worst
  control seed over the final 50 updates; per-process RSS at most 24 GiB and
  peak VRAM at most 11 GiB on a 2-slot Colab L4. Are these the intended bars?
- A `medium` screen joins the rc when its equal-time interval excludes 50%.
  Is a fixed minimum effect wanted as well?
- The rc's verification runs (3 medium seeds, one large) become the next
  cohort. The brief says "top up to 3–5 seeds"; `tla-v1` starts with 2 medium
  seeds and 1 large and no top-up is run by this Task.
- `small` is 10 updates on seed 40902 with a USD 0.50 cap; its hours and cap
  are guesses from the L4 bench in `tla_trophies_colab.md`.
- The control cohort's large run (`82c5d1d1b7cf`) and medium runs
  (`c7209b4711a0`) wrote different checkpoint sizes for `w160l8`. Not
  investigated; H2H loads each by its own recorded contract.
- No VRAM time series was found in the training panels; the VRAM guard is read
  from a bench unless the build finds one.
