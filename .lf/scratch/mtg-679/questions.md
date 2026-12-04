# MTG-679 decisions

- Keep main's shared scratch paths and record this Task's handoff here. The
  earlier review pages and verification history remain in commit
  `64cd84aee`.
- Use the December 4 completed-probe evidence for the code review. Record the
  exact checkpoint, summary digest and coverage in the probe notes.
- Keep the raw policy as the verified weight-only input for the checked-in
  fork declaration. The warm-Adam run needs a separate recorded learner
  artifact at the intended parent update.
- Open for ship-review: declared advantage scales (Phase 0d per the
  2026-12-03 direction vs the recorded 16,384-row replay, 7–13% higher),
  renaming `fork-round-*` to `fork-own-turn-*`, and closing #708 once #722
  lands. All reversible until the first Wave 2 launch.
