# MTG-614 — Bind inline trigger modes before resolution

## Passes

1. Pass 1 was committed as `8ee2f2d908b72cd67a21a630686d7c05fbeb0b1b`. Printed and inline triggers share placement, stack rules and intervening-condition checks. All 66 focused debug tests passed across two runs.
2. Pass 2 completed the release check with all six Koh tests passing and prepared the PR draft below. The review order is in `scratch/tour.yaml`.
3. Pass 3 (`a99d69258`) restored the intervening “if” in projected inline programs (placement and stack). 19 focused debug tests passed.
4. **Next — pass 4: show the “if” on every projected trigger.** The concept review at `e0436d90c` (`scratch/concept-review.page.html`, f1) found pass 3 covers only inline carriers, which no authored card uses with an “if”. The real case is Face Yourself (`managym/cards/src/fra.rs`): its `CopyException::GrantTriggered` end-step trigger fires as a printed ability, misses the catalog join and projects `rule.chosen(..)` without “if you control no planeswalker”. Same as `main`, but the README sentence pass 3 added is false for it.
   - In `stacked_trigger_program` (`managym/src/flow/resolution.rs:122`) and `pending_trigger_program` (`managym/src/flow/triggers.rs:335`): the carrier decides whether to project (inline → `trigger.program`, printed → `catalog_join_misses`), and both branches project `rule.shown(..)`. Reduce `pending_trigger_effects` to its placement-assert caller.
   - Add a Face Yourself test in `managym/cards/tests/cards/fra.rs` asserting the condition appears in the program while placed, on the stack and in the resolving frame.
   - Run `tests/model/test_pinned_pilot.py`. If it moves, declare it with `scripts/pinned_pilot.py record --reason` (printed “if” triggers with a catalog miss now show their condition).
   - Re-run the Koh, CR 603 and fra card tests in debug.
   - Review choice (headless, review's recommendation taken): project the condition everywhere. Passed over: keep printed projections equal to `main` and correct the README sentence; that leaves the policy told a token copy is sacrificed unconditionally.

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
Every projected trigger program, inline or printed (Face Yourself's granted
end-step sacrifice), includes its condition during target selection and on
the stack.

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
- All 13 CR 603 tests and six Koh tests passed in debug after the projection
  fix (nextest run `3eaca965-256c-4a0a-80a5-46b09590fab8`). The full suites,
  engine budget and pinned pilot are deferred to CI.

## Deferred findings

- Preserve the acquired ability's slot and event metadata in a separate Task.
  `Operation::Inherit` already records the slot on
  `EffectiveTrigger.ability_index`; firing replaces it with 0
  (`TriggerAbility::Granted(grant) => (0, ..)`). Readers of the 0: catalog
  join, resolution-count key, `trigger_damage`, the event label. Moves
  inherited-trigger observations (pinned pilot). Appa's entry and attack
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
