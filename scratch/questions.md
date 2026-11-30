# Open questions and assumptions (MTG-534)

Assumptions taken in the plan; each is reversible.

- Irreversible once a trial runs: the H2H helper lives in
  `manabot/eval/tla_control.py` (its callback path enters stored eval
  provenance). Alternative was `experiments/tla_control.py`.
- Equal-time pairs drop when the two times differ by more than 15%. Is 15%
  the intended tolerance?
- Guard thresholds are new numbers: combat saturation no higher than the worst
  control seed over the final 50 updates; per-process RSS at most 24 GiB and
  peak VRAM at most 11 GiB on a 2-slot Colab L4. Are these the intended bars?
- A `medium` screen joins the rc when its pooled equal-time interval excludes
  50% and no seed loses. Is a fixed minimum effect wanted as well?
- The rc's verification runs (3 medium seeds, one large) become the next
  cohort. The brief says "top up to 3–5 seeds"; `tla-v1` starts with 2 medium
  seeds and 1 large and no top-up is run by this Task.
- `small` is 10 updates on seed 40902 with a USD 0.50 cap; its hours and cap
  are guesses from the L4 bench in `tla_trophies_colab.md`.
- The control cohort's large run (`82c5d1d1b7cf`) and medium runs
  (`c7209b4711a0`) wrote different checkpoint sizes for `w160l8`. Not
  investigated; H2H loads each by its own recorded contract.
- Review 2 choices taken (reversible until a trial runs): tla-v1 keeps 8×20
  heads outside `validate_training_model`; control heuristic curves (v3) are
  not overlaid on v4 trials; anchors are checkpoints only; ceilings attack
  15.1% / block 11.1%. Alternative for the overlay: a one-off v4 heuristic
  pass on the pinned controls.
- No VRAM time series exists in the training panels; the VRAM guard is read
  from a bench (deferred finding in the plan).
- Equal-time tolerance is 15% of the larger observed time, so it is symmetric.
  Ties choose the earlier checkpoint. A finished candidate can use the closest
  saved control checkpoint just beyond the overlap when within tolerance.
- The heuristic uses a checkpoint slot and divides its deal count over the
  candidate seeds. Head-to-head and anchors use fixed checkpoint pairs with
  one play per deal. Etude applies every slot seating to every held checkpoint,
  which would cross the intended pairs.
- Review 3 choices taken (irreversible once a trial runs: seating names,
  tags, player names and environment files enter stored eval records):
  unplaced controls named `{experiment}/{run}-u{N}`; `head_to_head` over
  per-deal seatings `{family}-deal-{i}`; family-only tags; per-family caps
  split across jobs; `batch_play.py` in the environment digest. Alternative:
  wait for an Etude change letting tag-selected curves render varying
  opponents as seated points.
- `tla-v1` keeps `ModelConfig(world="world")`; renaming that field to a
  boolean is a separate 0.4.0 Task.
