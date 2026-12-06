This PR adds a way to compare critics on the same held-out positions and declares an experiment that tests whether late-game restarts improve value estimates before the restart region.

<!-- loopflow:task-pr-context:start -->
> [!NOTE]
> **Task:** [Design and run backward forking and late-game state re-injection experiments · MTG-788](https://linear.app/loopflow/issue/MTG-788/design-and-run-backward-forking-and-late-game-state-re-injection)
> **PR lifecycle:** Merge delivers the code. Record independent later work as Tasks and comments; complete the delivered outcome.
<!-- loopflow:task-pr-context:end -->

## What changes

- The Value Lens captures one root per completed held-out game, targeting progress deciles. Independent pilot continuations identify contested roots. Separate scoring halves estimate squared critic error without counting finite-rollout noise as critic error. Candidate checkpoints can reuse the parent's continuation outcomes or play their own with `--self-rollouts`. Capturing never overwrites an existing root pack.
- The restart bank filters fresh decisions by observable turn and life totals, samples roots uniformly, and independently shuffles the libraries for each restart. Each positive-weight restart row can train the critic on terminal outcomes while the fresh target and actor selection rules stay unchanged.
- The preregistered Etude declaration compares late and midgame restarts with two fresh-only controls warm-started from one TLA/FDN parent. It uses matched held-out full games as the strength check and the contested T2–5 lens slice as the pre-restart transfer readout. Fresh Brier deciles are a secondary diagnostic and do not isolate turns before T6.

The screen changes root selection, critic coverage, and value targets together. It cannot isolate the contribution of any one change. Library shuffles hold the opponent's hidden hand fixed, so the lens estimates error conditional on that hand. Outcome-dependent rollout failures can still bias it.

## Verified

- The head-to-head resume and deck-bound mirror tests now use fixed 10-card libraries. This bounds live checkpoint play by deck exhaustion while preserving Etude worker, score delivery, resume, and mirror admission coverage. The five-minute CI watchdog is unchanged.
- On the rebuilt engine, the two-update CPU smoke captured 32 roots per update and completed one restart. At update 2, 62 restart rows reached the critic and 16 reached the actor.
- The raw checkpoint gave four fixture roots and all 24 continuations without censoring. Re-scoring the saved pack reproduced the capture table.
- The public API snapshot and all 17 public API tests passed. Changed-file lint and Etude's offline declaration check passed.

## Production study

The parent and forks have not run. The Colab quote did not confirm a cost before assignment, so the parent's $1.50 budget is not yet verified. Confirm the parent fits that cap before renting. Run the 128-root parent lens before the four forks and retain the $6.50 total cap.

See the [preregistration and local smoke](https://github.com/loopflowstudio/manabot/blob/7921d6bfc5d5a23eb211219294dc84a6d49f1672/experiments/reports/state_reinjection.md) and the [Value Lens commands](https://github.com/loopflowstudio/manabot/blob/7921d6bfc5d5a23eb211219294dc84a6d49f1672/docs/evaluation.md#real-game-value-lens).
