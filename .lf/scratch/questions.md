# MTG-227 decisions and assumptions

Headless kickoff choices (reversible, recorded for review):

1. **Clear `deathtouch_damage` in `Game::perform_state_based_batch` immediately after candidate discovery drops `board`, before running `events` or `finish_state_based_batch`.**
   - Preserves `deathtouch_damage` across `Decision::LegendRule` suspension (which occurs before `perform_state_based_batch`), so non-indestructible creatures in the same simultaneous batch still die once legend choices complete.
   - Clears before `EventBinding::Deaths` runs, so if batch 1 kills an indestructible grantor or a replacement effect saves a creature, batch 2 in `stabilize_before_priority` does not destroy the surviving creature—and any hypothetical deathtouch damage dealt during replacement execution would not be wiped by `finish_state_based_batch`.
   - Alternatives passed over: clearing at the start of `perform_state_based_actions` (would break simultaneous legend-rule batches); clearing in `finish_state_based_batch` (leaves `deathtouch_damage` set during suspended replacement choices and could clobber damage dealt during batch resolution).

2. **Add `TrackedState::clear_deathtouch_damage(&mut self)` scanning all live `self.state.permanents`, calling `note_write()` only when a flag cleared and advancing zero `Revisions` counters.**
   - Mirrors `mark_damage` / `clear_damage` / `set_damage`: no cached layer board, trigger index, mana pool, or turn-history derivation reads `deathtouch_damage`, while `note_write()` still exercises debug recomputation validation whenever a write happens.
   - Covers noncreature and phased-out permanents that would be skipped by a creature-only or `board.iter()` loop.
   - Alternatives passed over: mutating `self.state.permanents` via `DerefMut` (would invalidate all revision caches on every SBA check, regressing search/step budgets); clearing only creatures seen in `board.iter()` (would leave stale history on temporarily un-animated or phased-out permanents).

3. **Do not mark `performed = true` when clearing `deathtouch_damage`.**
   - Matches CR 704.3 and `Player::drew_when_empty` in `commit_state_based_losses` (CR 704.5b): checking and expiring the flag when no permanent is destroyed is not a performed state-based action, so `perform_state_based_actions()` returns `SbaProgress::Stable` and does not grant spurious cleanup-step priority.
   - Alternative passed over: setting `performed = true` on clear (would cause an unnecessary extra SBA iteration and grant cleanup priority whenever an indestructible creature survived deathtouch damage during cleanup).

4. **Keep `has_lethal_damage`'s `permanent.deathtouch_damage && permanent.damage > 0` check and tighten `TrackedState::mark_damage` to `if deathtouch && amount > 0`.**
   - Preserves consistency with `GameStateEdit::SetDamage(0)` (`docs/engine-python.md`) and `audit_sba_toughness_damage_indestructible_boundary_matrix` (`cr_704_sba.rs:467-468`), while preventing direct callers with nonpositive `amount` from setting a dangling flag.
   - Alternative passed over: removing `&& permanent.damage > 0` from `has_lethal_damage` (not needed by any card or rule in scope, and diverges from `set_damage(0)`'s documented contract).

Concept review (plan stage, headless):

5. **Move the audit probe to `cr_704_sba.rs` as a `cr_704_5h_*` test and fold the planned fresh-deathtouch case into it.** The probe pins 704.5h, not 608, and the planned test rebuilt its fixture. Reversible: a test move.
6. **Assert `SbaProgress::Stable` in `flow/sba.rs`'s in-crate tests.** The function is `pub(crate)`; widening visibility for a test was passed over.
7. **Keep the per-permanent bool.** A drained per-check list on turn state would make the lifetime structural but removes a serialized `Permanent` field and moves every digest. Phase, Forge and XMage all use a per-object bool.

Implementation (headless):

8. **Use real card effects wherever the regression does not need a constructed batch.** Fynn and Bite Down deal both one-point hits to a 3/3 Hill Giant, so the second hit proves deathtouch rather than total marked damage. The Walls of Ba Sing Se supplies the static grant in the simultaneous batch. The other fixtures inject the damage marks needed to stage an exact check.
