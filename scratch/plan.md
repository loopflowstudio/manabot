# Plan: Warm-Optimizer Forks and LR Warmup (MTG-684)

## Outcome

An experiment can fork arms from a fixed update of a long parent run (the
`credit_assignment_forks` shape: one Etude `Input` per arm, a control beside
treatments, one report) without cold-start Adam shock:

1. **Warm fork from a learner file.** `SelfPlay.pretrained` accepts either a
   published policy file (weights only, as today) or a *learner file* (raw +
   EMA + Adam moments, model and learning settings in its header). A fresh run
   started from a learner file inherits raw, EMA and warm Adam
   (`exp_avg`, `exp_avg_sq`, `param_steps`; `counts.optimizer_updates =
   adam.step`), may change its learning settings, and records what it
   inherited and changed (`learning_fork`) in `attempts/<start>.json` and
   `config.json`.
2. **Milestones can carry the learner.** A recipe opts in
   (`SelfPlay.checkpoint_learner=True`) to publish a learner file beside each
   milestone, so a fork at u400 of a run that trained on stays reachable after
   the rolling save moves past it (saves roll and are deleted:
   `docs/training.md` "Etude removes the saves it replaces").
3. **LR warmup for weight-only forks.** `DampedPolicyLearning.warmup_updates`
   (default 0, serialized explicitly) ramps the rate linearly: update `k ≤ N`
   uses `(k-1)/N × target` (update 1 at rate 0 fills Adam's moments without
   moving weights), update `N+1` is the full rate. Applied after the
   min/max clamp; reads the absolute update, so a resumed run does not re-warm.

Ordinary retries, resumes and `etude continue` keep today's behavior and
guards with no special case (`Counts.learning` mismatch and record-less
saves still refused).

## Done when

- Ordinary resume and `etude continue` still refuse changed learning settings
  and saves predating `Counts.learning`.
- `warmup_updates=N` ramps the damped-policy rate `0 → target` over updates
  `1..N` on Torch and MLX; `warmup_updates=0` is a bit-for-bit no-op; saves
  whose `Counts.learning` omits the key resume when the current value is 0.
- A fresh run with `pretrained=<learner file>` restores raw, EMA and warm
  Adam, applies new learning settings, records `learning_fork`, retries from
  its retained `inputs/policy-<sha256>.safetensors` companion, and after its
  first save is an ordinary run.
- `checkpoint_learner=True` publishes the learner file at each milestone so an
  arm can name it as an Etude `Input` (see design note on `run.out` vs
  `run.checkpoint(..., role="learner")` under **Docs** below).
- `uv run python scripts/public_api.py check` passes with no change to
  `tests/public_api.json`; package-boundary and training tests pass locally.
  Zero cloud runs.

## Design (decided in realign from the concept review; marked for ship-review)

- **One start field.** `pretrained` reads either file kind; what is inherited
  follows from what the file holds. The plan's `pretrained_state` (save-folder
  input, `PretrainedStateReference`, `resolve_state_folder`,
  `admit_pretrained_state`, `inputs/state-<digest>/`, exclusivity validator)
  is dropped: a save folder at the fork point no longer exists once the parent
  trains on, and a folder cannot be one Etude `Input`. The existing
  single-file companion (`policy-<sha256>.safetensors`), `policy_checksums`
  and `learner_digest` carry a learner file with no second admission path.
- **No `fork_learning` on `etude continue`.** A continued child is the
  parent's job, seed, clock and streams, so it cannot be an arm beside a
  control; the guide already sends objective changes to a fresh warm-started
  run (`docs/training.md` ~1561). A stored permission flag would also re-fork
  every grandchild continued from that config. This drops
  `allow_ema_change`, `allow_teacher_change`, teacher re-admission on
  continuation and the `inherited_fork` gate. *Alternative passed over:* the
  brief's first example ("etude continue or explicit parent state dir"); the
  brief's "or" is satisfied by the explicit-parent path. Surface at
  ship-review.
- **Warmup on `DampedPolicyLearning` only.** `Learning` (PPO) has one caller
  (`manabot/recipes/builders.py`) and no fork uses it; adding it would change
  `effective_learning_rate` and `updates/ppo.py` for a hypothetical caller.
- **Fresh clock, Adam step carried.** The fork starts at `updates=0` with its
  own seed and streams; `counts.optimizer_updates` starts at the parent's
  `adam.step` so `admit_adam` (`state/optimizer.py`) is unchanged. Say in the
  guide that an arm's optimizer-updates line starts above zero.
- **Learner file header carries the model.** A bare save
  `learner.safetensors` has no model config (it lives in `state.json`); the
  published learner file adds `model`, `learning` and the `inputs` payload to
  the header so admission checks settings, not just shapes. Belief trainers
  are not carried (exclusion stands).
- **Open, name lasts in stored runs (questions.md Q1):** the milestone name
  `policies/NNNNNNNN-learner.safetensors` beside `-raw`/`-ema`
  (`policy_path` in `state/policy_sources.py` knows only `raw`/`ema`;
  `stored_policy` refuses other kinds) and the flag name
  `checkpoint_learner`. Proceeding with these; confirm before merge.

## Shared mechanisms

- `state/learner_checkpoint.py` owns raw, EMA and Adam tensor encoding,
  admission and loading for both rolling saves and learner milestones.
- `create()` builds the learner from a seed or a published policy. When a
  fresh run has an admitted learner milestone, `restore_pretrained_learner`
  installs its tensors and returns the parent's learning record and changed
  keys for the attempt. A selected rolling save goes through ordinary recovery.

## Docs (written before implementation)

Edited in place:
- `docs/training.md` (directory layout, run record `learning_fork` & `inputs.pretrained`, `warmup_updates` under Schedules and clocks, `optimizer_updates` start note under Costs and counters, warm-optimizer forks & weight-only `warmup_updates` under Reuse a published policy, Checkpoint cadence, Recovery and Portable learner continuation)
- `docs/learning.md` (`warmup_updates` under Step sizes and Fidelity table)

Design question surfaced by writing the docs (`questions.md` Q4):
- **How Etude exposes milestone learner files: `out/` member only vs `run.checkpoint(..., role="learner")`.**
  Etude's `TrainingRunSummary.checkpoints` and `final` (`self.checkpoints.last`)
  do not filter by `role`, and `state.lines` adds a separate line per role.
  Calling `run.checkpoint(learner_path, role="learner", ...)` in `publish()`
  would mix non-evaluable learner files into `run.checkpoints` and `run.final`,
  breaking existing `eval_jobs(state)` that iterate `run.checkpoints`. Leaving
  `publish()` with its single policy `run.checkpoint` call keeps evaluation
  clean: Etude automatically ships `out/policies/NNNNNNNN-learner.safetensors`
  in `out.json`, so shipped runs hand it to arms via
  `parent.out.file("policies/00000400-learner.safetensors").input("start")` on
  `TrainingJob(inputs=(...,))` (the same `run.out.file(...)` pattern
  `experiments/mana_taps.py` uses for raw siblings), while unshipped local runs
  pass the file path directly to `SelfPlay.pretrained`. The docs take the
  `out/`-only path; confirm before Pass 2 if `role="learner"` checkpoint
  registration is wanted instead.

## Passes

### Pass 1 — LR warmup
- `618b6a914` applies warmup after the clamp on the absolute update clock for Torch and MLX, and admits older damped-policy records with the field omitted as zero. `verify_plan.py` from `85eb78ab0` passed 228 tests in 11.568s including the two backend updates. Directed resume, run-record, package-boundary and public API tests passed (81 in 16.90s). The public API snapshot matches and the learner digest for newly written damped-policy records includes the explicit setting.

### Pass 2 — learner milestones and warm forks
- `6112bbea0` ships opt-in learner milestones in Etude's output inventory and admits them through `SelfPlay.pretrained`. A local parent advanced to update 4 and replaced its update-2 rolling save. The fork inherited exact update-2 raw, EMA and Adam tensors, recorded the changed learning keys, retried from retained bytes after the staged input disappeared, and resumed under ordinary learning guards after its first save. The fixture passed on Torch and in both Torch/MLX directions. Acceptance passed 158 tests in 131.75s and the public API snapshot matched. `verify_plan.py` from `c75e7b8cd` passed 233 tests in 17.285s including the dev extension build. No cloud runs.

### Compress

The checkpoint format has one owner. The self-play loop binds milestone
publication once per run and retains the `publish` hook that the teacher
actor-rows trial uses for wall-time measurements. The focused warm-fork,
resume, weight-only and metadata checks passed on Torch and MLX (20 tests).
The public API snapshot matched.

## Acceptance check

```bash
uv run python scripts/public_api.py check && \
uv run --extra dev pytest tests/test_public_api_contract.py \
  tests/test_package_boundaries.py tests/training/test_warm_fork.py \
  tests/training/test_self_play_loop.py tests/training/test_training_run_record.py \
  tests/training/test_pretrained.py tests/training/test_kickstart.py \
  tests/training/test_cross_backend_continuation.py -q
```

## Review targets

Concept review of `5d5ae5439` met all three prior targets (one start field;
warmup only on `DampedPolicyLearning`, update 1 at rate 0, old saves at 0;
warm fork after the parent's rolling save moved on). Its one in-work finding
was docs: a fork restarts the schedule (rate, τ, kickstart fade, warmup read
the arm's update from 1), so `"changed": []` is not a matched control. Fixed
in realign: `docs/training.md` "Reuse a published policy" now holds the
parent's rates via `rates(U + 1)` in the learner example, rewords the
`changed` note and adds a "Schedule position" paragraph covering both file
kinds. Chosen over building schedule inheritance (review Q1 option a; c would
start arms past zero and reopen the selected-save invariant). No targets
remain for another pass; ship-review decides the open questions below.

## Open for ship-review

- Review Q2: should `experiments/tla_frontier.py` turn on
  `checkpoint_learner`? As built: off, per parent when a fork is planned.
  MTG-655 has no learner files, so its forks remain weights-only + warmup.
- Review Q3 / questions.md Q1: `NNNNNNNN-learner.safetensors` and
  `checkpoint_learner` last in stored runs; proceeding with them.
- questions.md Q2 (no `fork_learning` on `etude continue`) and Q4
  (`out/`-only learner files, not `run.checkpoint(role=...)`).

## Deferred findings

- Drop — `fork_learning` on `etude continue` (concept review finding 3);
  reopen only if a person answers questions.md Q2 "yes".
- Drop — `Learning` (PPO) warmup; reopen on a real PPO fork caller.
- File Task if wanted — learner file roughly triples milestone size; a
  retention policy for learner milestones (keep only named fork points).
- Drop — learner header lacks the parent's `learner_transitions` (only a
  `decision_schedule` parent needs it to compute held rates; none today);
  rolling `state/.../learner.safetensors` is not accepted by `pretrained`
  (no model/learning header); `checkpoint_learner` also writes at update 0.

## Exclusions

No published-API changes, no cloud runs, no architecture/value-head transfer
from a learner file (those forks use a policy file + `warmup_updates`), no
belief-trainer state transfer.

## Ship review (headless, 2026-12-03)

Advanced to delivery with the built defaults: learner milestone name and
`checkpoint_learner` kept, `tla_frontier` left off, no learning changes on
`etude continue`, `out/`-only learner files. Pre-existing undiscriminated
`SelfPlay.learning` error filed as MTG-688. Questions 1–4 on
`scratch/ship-review.html` remain open for a person.
