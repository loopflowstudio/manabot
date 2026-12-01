# MTG-614 — Bind inline trigger modes before resolution

## Passes

1. Pass 1 was committed as `8ee2f2d908b72cd67a21a630686d7c05fbeb0b1b`. Printed and inline triggers share placement, stack rules and intervening-condition checks. All 66 focused debug tests passed across two runs.
2. Pass 2 completed the release check with all six Koh tests passing and prepared the PR draft below. The review order is in `scratch/tour.yaml`.
3. **Next: restore the intervening "if" in the viewer's projected program.**
   The concept review of `8ee2f2d90` (`scratch/concept-review.page.html`,
   f1) found that moving the condition beside the program dropped it from
   `stacked_trigger_program` / `pending_trigger_program`. On `main` a
   `Modification::GrantTriggered` with an "if" (Face Yourself) projected
   `[Effect::If { condition, then }]`; now it projects the effects alone.
   Add `TriggerRule::shown(chosen)` in `managym/state/src/ability.rs`
   (wrap `chosen(..)` in a description-only `Effect::If` when
   `intervening_if` is set) and use it in both projection functions **for
   inline carriers only**, so printed-trigger observations stay byte-equal
   to `main` and the pinned pilot does not move. Marked for review:
   the alternative wraps every projected trigger (more truthful for a
   printed modal trigger that chose two modes) but moves printed
   observations; passed over to keep this crash fix observation-neutral.
   Assert the frame's program carries the condition in
   `granted_targeted_trigger_binds_its_clause_and_checks_before_counting_resolution`.
   Delivers: granted conditional triggers show the same program tokens as
   on `main`. Run the CR 603 and Koh tests in debug.

## Crash evidence

TLA self-play `l4_depth_stabilizers/w384l8-qk@40902` panicked at update 228 on
`main@aa18b26` with `unreachable!("trigger modes are chosen at placement")`,
exit 137. The worker panic left no game-error ledger entry for replay. The
cause was found by audit.

Koh, the Face Stealer is the card that reaches the bug in the TLA pools. It
can inherit Appa's attack trigger, Momo's leave trigger or Zuko's first-main
trigger. The old placement path skipped inline mode choices, so the
unbound `Effect::TriggerModes` reached the resolver. Wrapping an acquired
intervening condition in `Effect::If` also hid mode and target clauses. Koh
can reach that path with Wardens of the Cycle or Fire Nation Engineer.

## PR draft

**Choose inherited trigger modes before placing the ability on the stack**

Koh, the Face Stealer could inherit a modal ability and crash a TLA
self-play worker when the trigger resolved. Inherited and delayed abilities
now use the same mode and target choices as printed triggers. Players choose
a mode first, see its legal targets, and see the chosen mode on the stack.

Acquired triggers carry their intervening “if” condition alongside their
effects. This keeps their mode and target clauses visible during placement and
lets resolution recheck the condition before counting the trigger as resolved.

The TLA worker stopped at update 228 without recording the failed game. The
engine audit traced the panic to the inherited trigger placement path.

## Verification

- Nextest covered Koh, CR 603, match-state hashes and target authority.
  The Koh card tests exercise both Appa modes, Momo after departure, Zuko's
  chosen modes across turns and Wardens' intervening condition. The CR 603
  tests cover a granted targeted trigger and a delayed modal trigger.
- The formatting check passed on changed Rust files. Workspace formatting
  reported existing differences in untouched files. Strict all-targets,
  all-features Clippy stopped on existing lints. The same check with
  `--cap-lints warn` compiled successfully and reported no diagnostics in
  changed lines.
- All six Koh tests passed in the release profile (nextest run
  `cd2125f2-a846-4a91-a973-9bd5c61c7e58`). The run used
  `CARGO_BUILD_JOBS=2 cargo nextest run --release --manifest-path managym/Cargo.toml -p managym-cards --test cards --test-threads 2 -E 'test(tla::koh_the_face_stealer)'`.
  The full suites belong to CI.

## Deferred findings

- Preserve the acquired ability's slot and event metadata in a separate Task.
  Inline occurrences still use ability slot 0. Appa's entry and attack
  abilities have identical mode programs, so its chosen instructions join
  correctly today. Other acquired abilities can join the wrong catalog slot
  or share a resolution-count key. Inline descriptions still use "delayed
  ability" for their event label.
- A distinct modal program in the triggered ability type would eliminate the
  resolver invariant and its placement assertion. It requires card and token
  vocabulary changes.
- Wrapping the condition for printed modal triggers that chose several
  modes (review f1 alternative) would move printed observations; needs a
  pinned-pilot decision.
- Whether the engine should return a typed game error instead of panicking
  on a violated resolution invariant remains open.
