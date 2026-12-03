# Open questions (MTG-684)

1. **Milestone learner file name (lasts in stored runs).** Proceeding with
   `out/policies/NNNNNNNN-learner.safetensors` and opt-in
   `SelfPlay.checkpoint_learner=True`. Alternatives: no milestone learner
   (ship warmup only), or stop parents at fork points and hand-copy `state/`.
   Confirm the name before merge.
2. **Learning changes on `etude continue`.** Dropped (`fork_learning`): a
   changed objective is a fresh warm-started run, matching
   `docs/training.md`. The brief listed etude continue as one example route;
   reopen if that route is wanted.
3. **PPO warmup.** `warmup_updates` on `DampedPolicyLearning` only.
4. **Milestone learner registration in Etude (surfaced by `write-docs`).**
   Etude's `run.checkpoints` and `run.final` (`checkpoints.last`) do not filter
   by `role`, so calling `run.checkpoint(..., role="learner")` would mix
   non-evaluable learner files into `run.checkpoints` / `run.final` /
   `state.lines` and break `eval_jobs(state)` that iterate `run.checkpoints`.
   Proceeding with `out/`-member-only (`write_milestone` writes
   `out/policies/NNNNNNNN-learner.safetensors`, shipped in `out.json` and read
   via `parent.out.file(...).input("start")` on `TrainingJob(inputs=(...,))`,
   matching `experiments/mana_taps.py`; direct `Path(...)` for unshipped local
   runs). Reopen if `run.checkpoint(..., role="learner")` (with role filtering
   in callers) is preferred.

5. **Pre-existing (QA): invalid learning fields report the wrong union arm.**
   `SelfPlay.learning: Learning | DampedPolicyLearning` is not discriminated, so
   `warmup_updates=-1` (or any invalid damped-policy field) surfaces through
   Etude as `SelfPlay.learning.Learning.gradient: Input should be 'ppo'`; the
   real error is further down the 17-error list. `Field(discriminator="gradient")`
   would fix it but changes a published model's schema; left for its own Task.
