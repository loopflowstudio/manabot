# MTG-679 decisions

- Keep main's shared scratch paths and record this Task's handoff here. The
  earlier review pages and verification history remain in commit
  `64cd84aee`.
- Use the December 4 completed-probe evidence for code review. The fork
  report has the checkpoint, summary digests and coverage. The paired
  probe command uses settings recovered from the completed summary.
- Keep the raw policy as the verified weight-only input for the checked-in
  fork declaration. The warm-Adam run needs a separate recorded learner
  artifact at the intended parent update.
- Ship-review decides whether to use the recorded 16,384-row replay scales.
  The Phase 0d scales from the 2026-12-03 direction are 7–13% lower. Review
  also decides whether to rename `fork-round-*` to `fork-own-turn-*` before
  launching any arms, and whether to close #708 once #722 lands.
