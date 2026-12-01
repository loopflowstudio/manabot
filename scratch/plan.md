# MTG-614 — Bind inline trigger modes before resolution

## Passes

1. Pass 1 was committed as `8ee2f2d908b72cd67a21a630686d7c05fbeb0b1b`. Printed and inline triggers share placement, stack rules and intervening-condition checks. All 66 focused debug tests passed across two runs.
2. Pass 2 completed the release check with all six Koh tests passing and prepared the PR draft below. The review order is in `scratch/tour.yaml`.
3. Pass 3 (`a99d69258`) restored the intervening “if” in projected inline programs (placement and stack). 19 focused debug tests passed.
4. Pass 4 (`2fbc0d35a`) applied review finding f1 from `e0436d90c`. Every projected trigger program shows its intervening condition, including Face Yourself's end-step trigger.
5. Concept review of `a5e1d9ed7` against `main`: "nothing to change in this work" for the trigger-modes panic.
6. **Next pass: the sibling `TargetClause` panic (steer, Jack Heart, 2026-12-01).** Quote:
   "Audit and fix both placement-before-resolution invariants (Effect::TriggerModes at
   resolution.rs:2896 and Effect::TargetClause at resolution.rs:1704) together … with
   focused Rust regression tests for both." Crash: `l4_depth_stabilizers/w384l8-base@40902`,
   update 276, `main@aa18b26`, `resolution.rs:1704` `unreachable!("clauses are bound before
   resolution")` (now `managym/src/flow/resolution.rs:1695`).
   Starting facts: `bind_effect_clauses` (`managym/state/src/ability.rs:3594`) binds only
   top-level `TargetClause`s; callers are `resolution.rs:620/797/846`. A clause nested
   under `Effect::If` (main's acquired intervening-if wrapper, which this branch removed),
   a chosen mode, `May`/`Optional`, or reached by a path that skips those three callers
   panics. Pass:
   - Reproduce on `main` first: find which TLA card/path (Koh inheriting a targeted
     trigger with an "if"? 25+ TLA `TargetClause` sites in `managym/cards/src/tla.rs`)
     reaches the arm, and whether this branch already closes it.
   - Audit every place, copy, queue and resolve path for spells and abilities whose
     program holds a `TargetClause` (nested included); bind it at the shared authority
     (`TriggerRule`/placement) so both invariants have one owner. If a nested clause
     is legal authoring, bind recursively or reject it in the catalog test.
   - Regression test reproducing the exact card/scenario in
     `managym/cards/tests/cards/tla.rs` (or the card's set file), plus a CR 603 rules test
     if the path is general. Debug nextest, rebuild extension, pinned pilot check.
   - Update the PR draft title/body to cover both panics.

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
end-step sacrifice), includes its condition during placement, on the stack,
and in a suspended resolution.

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
  fix (nextest run `3eaca965-256c-4a0a-80a5-46b09590fab8`).
- The pinned v11 pilot replay passed after rebuilding the CPython 3.13
  extension for pass 4. Its recorded legal offers and probabilities matched.
- Pass 4 passed 88 debug tests across FRA, CR 603 and Koh (nextest run
  `aede68c7-3725-47d4-a0c8-5db309db8589`). Face Yourself's test checks the
  program during trigger ordering, on the stack and in suspended resolution.
- Pass 4 introduced no rustfmt differences. FRA has three existing
  import-format differences outside the changed lines.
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
