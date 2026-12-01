# MTG-614 — Bind trigger modes and target clauses before resolution

## Passes

1. Pass 1 was committed as `8ee2f2d908b72cd67a21a630686d7c05fbeb0b1b`. Printed and inline triggers share placement, stack rules and intervening-condition checks. All 66 focused debug tests passed across two runs.
2. Pass 2 completed the release check with all six Koh tests passing and prepared the PR draft below. The review order is in `scratch/tour.yaml`.
3. Pass 3 (`a99d69258`) restored the intervening “if” in projected inline programs (placement and stack). 19 focused debug tests passed.
4. Pass 4 (`2fbc0d35a`) applied review finding f1 from `e0436d90c`. Every projected trigger program shows its intervening condition, including Face Yourself's end-step trigger.
5. Concept review of `a5e1d9ed7` against `main`: "nothing to change in this work" for the trigger-modes panic.
6. Pass 6 (`74b9cf53b`) reproduced the sibling target-clause panic, added the Koh
   and Fire Nation Engineer regression, and checked both placement invariants.
   `bind_effect_clauses` became `EffectFrame::for_stack`, the one constructor
   for spell, activation and trigger frames.
7. Realign after pass 6: no concept review newer than `a5e1d9ed7` exists
   (`scratch/concept-review.html` predates `74b9cf53b`). One look at the pass 6
   diff found no simpler shape. No in-scope implementation remains; next is
   ship-review with the PR draft below.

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

TLA self-play `l4_depth_stabilizers/w384l8-base@40902` panicked at update 276 on
`main@aa18b26` with `unreachable!("clauses are bound before resolution")` at
`resolution.rs:1704`. In a directed reproduction at that revision, Koh inherited
Fire Nation Engineer. Its controller attacked, then resolved Koh's end-step raid
trigger. The wrapper hid the explicit clause from placement and carried it into
the resolver. The crash report did not identify the failed game.

Cast spells and activations announce targets from their selected or captured
programs. Copies keep the mode and requirement indices, and retargeting uses
the same requirements as resolution. A delayed or reflexive trigger enters
placement with its own program. The catalog contains no clauses inside branches
that run during resolution.

## PR draft

**Bind inherited trigger modes and targets before resolution**

Koh, the Face Stealer could crash a TLA self-play game after inheriting a modal
trigger or an intervening-condition trigger with a target clause. Inherited
abilities now use the same placement rules as printed triggers. Players choose
modes first, choose their legal targets, and see the chosen program on the stack.

Acquired triggers carry their intervening “if” condition alongside the effects.
Placement can read the target clauses with all their restrictions. Resolution
rechecks the condition before counting the trigger as resolved. The projected
program shows the condition during placement, on the stack, and while a decision
suspends resolution.

Spell and ability resolution use one frame constructor to bind the target
clauses of the placed program. The catalog check covers both invariants,
including modes and fresh reflexive or delayed triggers.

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
  fix (nextest run `3eaca965-256c-4a0a-80a5-46b09590fab8`).
- The pinned v11 pilot replay passed after rebuilding the CPython 3.13
  extension for pass 4. Its recorded legal offers and probabilities matched.
- Pass 4 passed 88 debug tests across FRA, CR 603 and Koh (nextest run
  `aede68c7-3725-47d4-a0c8-5db309db8589`). Face Yourself's test checks the
  program during trigger ordering, on the stack and in suspended resolution.
- Pass 4 introduced no rustfmt differences. FRA has three existing
  import-format differences outside the changed lines.
- Pass 6 reproduced the panic at line 1704 on `aa18b26` (nextest
  `0007994a-f762-4e14-adff-f29970e7ff89`). The branch passed all 31 card and
  CR 603/608 tests (`eba224e5-c82d-4347-89a8-62f36272eca9`). All 31 target
  authority tests passed in the preceding run
  (`a45f75d2-e9eb-4fd7-8723-9a7785d9e0b7`). That run exposed a catalog test
  false positive for the player selector of the same name, corrected in the
  passing run. Formatting passed on all changed Rust files.
- The pinned v11 pilot passed again after rebuilding and atomically installing
  the CPython 3.13 extension for pass 6. Its legal offers and probabilities
  matched the recording.
- The compress pass passed 13 CR 603 tests and 12 focused card tests, including
  both Koh regressions, the Face Yourself projection and Ravenous Amulet's
  last-known counters. Rustfmt passed on the eight edited Rust files.
- The full suites and engine budget are deferred to CI.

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
- A distinct modal program in the triggered ability type (`Effects | Modal`,
  condition beside it) would eliminate the resolver invariant, the catalog test
  and the placement assertion (`contains_trigger_modes` goes with it). It
  requires about thirteen card edits and a hashed-name rename entry. The same
  change could give the projected "if" the catalog row's shape: today a catalog
  row carries `intervening_if` as a field and a projected program wraps
  `Effect::If`, so the policy sees one idea in two token shapes (review f5).
- The slot Task (first bullet) should also check TLA creatures with two
  different non-modal triggers, which the review did not enumerate.
- Whether the engine should return a typed game error instead of panicking
  on a violated resolution invariant remains open.
