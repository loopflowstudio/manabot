# Task 28153b decisions and assumptions

Historical MTG-605 notes remain in commit `6dacc9ef70` and `.lf/scratch/coverage-baseline.md`.

## Choices made headless

1. **CI strategy: PR regression canary + nightly full-catalog sweep (passed over per-PR rotating set and per-PR `--sets all`).**
   - Serial debug `--sets all` (1,843 front faces) takes ~11–16 min on Apple Silicon (~20–30 min on `ubuntu-latest`), which is over budget for per-PR `Semantic Kernel Conformance`.
   - A UTC-day rotating Standard set on PRs would surprise unrelated PRs when the day rolls over and would still omit non-Standard sets (like `m13.krenko_mob_boss`).
   - Instead: `.github/workflows/ci.yml` keeps a deterministic <15 s PR check (`--sets jou` plus a `--cards` canary pinning `m13.krenko_mob_boss` and fixed regressions), while `.github/workflows/ability-coverage-nightly.yml` (mirroring `macos-nightly.yml`) runs the full debug `coverage --sets all` sweep every night on `main` and on `workflow_dispatch`.
   - Reversible: both workflow files are standalone edits.

2. **A set is its printings, reprints included.**
   - `coverage --sets <set>` partitions cards by first-printing key prefix (`key.split_once('.')`), where `fdn` has 145 first-printing cards. Via `reprints.tsv` / `world::set_cards`, `fdn` contains 443 additional reprints (including `m13.krenko_mob_boss` and `rix.fanatical_firebrand`).
   - Reversed in concept review: `coverage --sets <set>` selects by `ContentPack::cards_printed_in` (reprints included), the meaning `world::set_cards` and formats already use. Rows stay scope-invariant because each game is seeded from its card key. A scoped run is then the set's report; no second view is assembled by hand. Reversible: about ten lines in `inventory`.

3. **Krenko timeout fix also covers `MTG-765`.**
   - `MTG-765` is currently unstarted in `engine` and describes the exact Krenko debug CPU timeout that `28153b` requires fixing. Fix the underlying `TrackedState` revision invalidation, `ReferenceCensus` linear watch scan, and `drain_pending_events` debug validation directly here rather than deferring it.

4. **Game-ending resolution attribution (`Effect::WinGame` / `Effect::LoseGame`).**
   - `run_payment_frame` exits its `while !self.is_game_over()` loop before `FrameCompletion::Ability` / `FrameCompletion::Spell` invokes `capture_resolution`, which leaves `zen.felidar_sovereign`'s winning trigger counted as `stacked_never_resolved`.
   - Fix attribution on the `ability_coverage` sink when `is_game_over()` ends an active spell/ability frame, keeping `card_capture` and frozen replay digests untouched unless Pass 2 shows `card_capture` expects it too.

5. **Untap exemptions are read before any permanent untaps.** `untap_all_permanents` and `untap_during_other_untap_steps` now collect every exemption first and then untap (CR 502.3 untaps simultaneously). Previously a "doesn't untap" check ran after earlier permanents had untapped. Focused tests and frozen traces are unchanged; release `bench_steps` digests are still to be checked in Pass 4.

6. **Declaration bookkeeping is exempt from the debug write count rather than moved out of `GameState`.** `next_declarer` / `decline_declarer` leave `TrackedState::writes` unchanged, so ≈6,000 auto-skipped declines validate the board once. No layer, static or trigger source reads `attackers_to_declare`, `blockers_to_declare` or `declined_*` (grep-verified); moving them out of `GameState` would have touched the match-state hash and frozen digests. Reversible: two accessor bodies.

## Sync onto main at `cd80069563`

Keep the MTG-770 plan, decisions, review pages and tour at their shared scratch
paths. The MTG-768 versions remain in the incoming parent. Keep main's
Valakut implementation, fixtures and pinned receipts unchanged. A focused
semantic trace will check whether the combined branch matches main's receipt.

## Academy Watch CI repair

Use the transport's enabled state as the board-ready signal after the counter
changes. Growing Watch history changes the total before the new position loads,
so the old test sometimes stepped past the searched choice. No production
transport change or timeout adjustment is needed.

## Sync onto main at `4668922a96`

Keep the MTG-770 plan, decisions, review pages and tour at their active scratch
paths. The MTG-296 versions remain in the incoming parent, and its targeting
tests and docs carry through unchanged. This sync changes no receipt or catalog
files.

## Decision-memory Integration repair

Treat the numeric-binding failure as a test-fixture issue. Give the detail map
a controlled ordinal-and-value readout so the summary assertion tests binding
without depending on random initialization. Keep the existing tolerance and
production policy unchanged.
