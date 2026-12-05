# MTG-227 — Deathtouch expires at the state-based check

A creature that survives deathtouch keeps its marked damage. Losing indestructible later in the turn lets a fresh deathtouch hit destroy it. The earlier hit has already been checked (CR 704.5g–h).

## Implementation

1. `TrackedState::mark_damage` records positive damage from a deathtouch source on the permanent.
2. `Game::perform_state_based_batch` reads damage and layered characteristics when choosing simultaneous deaths, after any legend choices. It then clears the deathtouch record on every live permanent, including noncreatures, before resolving death events.
3. Clearing a record counts as a tracked write. Revision counters retain their values. The batch returns `SbaProgress::Stable` when nothing else happened.

The regression cases cover a second hit after losing indestructible, loss of an indestructible grantor in the same batch, a suspended legend choice, a temporarily unanimated land, and a stable check. Fynn and Bite Down deal two one-point hits to Zetalpa, a 4/8. The second hit destroys it after ability loss.

## Verification

From `managym/`:

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --locked --profile ci --ignore-default-filter \
  -p managym -p managym-engine --lib --test rules_tests --test-threads 2 \
  -E 'test(cr_704_5h) | test(cr_704_5g) | test(audit_sba_toughness_damage_indestructible_boundary_matrix)'
```

The original ignored audit failed on base `64e7b6478a`. Before the implementation fix, all four integration regressions reproduced the bug. At `fc854266c9`, all five directed tests and 23 semantic conformance tests passed with the frozen digests intact. Rustfmt and the cards crate check passed. Strict Clippy had existing diagnostics outside the changed lines.

After compression, all seven tests selected above passed.

## Handoff

The per-permanent flag is part of the canonical digest. Positions where it previously outlived the check can change digest. A choice during resolution or the legend rule can still precede the check. The existing observation exposes marked damage during that choice.
