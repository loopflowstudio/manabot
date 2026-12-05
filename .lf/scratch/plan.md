# MTG-763: Recreate prepared insets when permanents phase in

Pass 1 built in `3ecea51616` from `ec4357eef5616261f1b1c8d55fa22071323b6936`: phasing preserves the prepared designation, removes the old exile copy immediately, and recreates the current copiable inset after control settles. Casting ends preparation at payment commit.

## Review targets

- `managym/src/flow/effects.rs` owns the phasing transitions. `managym/src/flow/zones.rs` owns the designation and copy lifecycle. The generic effect filter, cast-permission authority, and departure state-based action retain their existing jobs.
- Run `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter -p managym-cards --test sos prepared_designation_remakes_the_current_inset_when_phasing_in --test-threads 2`. The previously ignored test now sees Craft with Pride vanish, Twofold Intent appear, and no copy come back after Twofold Intent is cast.
- Review `docs/engine.md` with the SOS, observability, and Scene tests. Preparation reaches both viewers' v11 shared effects and Scene without a new layout column.

## Verification

Formatting and diff checks passed. The catalog check took 7.31s, SOS and observability passed 123 tests in 1.685s, and the engine preparation and Scene filter passed eight in 0.157s (test execution times). The pass-scoped verifier receipt, including elapsed time and commands, is `.cache/verify-plan.json` after a passing run.

MTG-764 remains ignored. Bounded phase-out records exist only as shortcuts in other tests and do not run the untap phase-in transition.

## Concept review (built, pass 1)

All three review targets are met at `982a55e035`: the two phasing hooks are the only prepared code in `effects.rs`, the SOS phase-in test passes without `#[ignore]`, and the observability and Scene tests show the designation to both viewers with no new column. Page: `.lf/scratch/concept-review.page.html`.

## Deferred findings

- Note, speculative: the copy is refreshed only at prepare and at phase-in. A prepared permanent that phases in while copying an object with no prepare spell keeps its designation with no copy, and gets none if that copy effect later ends. No catalog card reaches it; XMage refreshes at the same moments; the diff does not edit the copy-effect path.
- Separate outcome, small: engine tests phase permanents out with `EndOfTurn` as a shortcut, which expires without `phase_in`. Convert them to `Indefinite` and the untap step. The diff neither adds to nor edits those tests.

## Compress

Preparation takes the live permanent selected by resolution or installed on
entry. Cast commit uses the existing exact-copy lookup before moving the spell.
The Teferi’s Protection scenario checks both sources across phasing by identity.

From `managym/`, `CARGO_BUILD_JOBS=2 cargo check -p managym-cards` passed.
The focused command passed all 24 selected tests, including SOS, v11 and Scene.

```sh
CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter \
  -p managym-cards --test sos --test observability -p managym-engine --lib \
  -E 'test(/prepar|glasswright|emeritus_of_truce|changing_copiable_values/)' --test-threads 2
```
