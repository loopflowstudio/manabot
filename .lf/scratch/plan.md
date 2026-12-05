# MTG-227: Clear deathtouch damage history when state-based actions check it (CR 704.5h)

## Outcome & demo

`Permanent::deathtouch_damage` records positive damage dealt by a source with deathtouch *since the last time state-based actions were checked* (CR 704.5h / 702.2b), instead of persisting until the cleanup step. Each state-based action batch reads the flag during lethal-damage discovery and clears it immediately afterward without counting the clear as a performed SBA (matching `Player::drew_when_empty` under CR 704.5b). A creature that survives an SBA check (because it has indestructible, ceased to be a creature before the check, or had its indestructible grantor die in the same simultaneous batch) keeps its marked damage (`Permanent::damage`, CR 704.5g) until cleanup but is not destroyed on a later SBA check for prior deathtouch damage. The ignored audit probe `audit_deathtouch_does_not_reapply_after_surviving_an_sba_check` is enabled and passes.

**Headless acceptance check (demo):**

```bash
CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml \
  --test rules_tests --ignore-default-filter \
  -E 'test(audit_deathtouch_does_not_reapply_after_surviving_an_sba_check) | test(cr_704_5h)' \
  --test-threads 2
```

Probed on base `64e7b6478a`: `audit_deathtouch_does_not_reapply_after_surviving_an_sba_check` is currently `#[ignore]` and fails at `managym/tests/rules/cr_608_resolution.rs:450` with `left: Some(Graveyard), right: Some(Battlefield)`.

## Source of truth & affected surfaces

- **Canonical state:** `Permanent::deathtouch_damage: bool` (`managym/state/src/permanent.rs`).
- **Writers:**
  - `TrackedState::mark_damage` (`managym/src/flow/game.rs`): sets `permanent.deathtouch_damage = true` when `deathtouch && amount > 0`.
  - **New** `TrackedState::clear_deathtouch_damage(&mut self)` (`managym/src/flow/game.rs`): iterates `self.state.permanents.iter_mut().flatten()`, resets any `true` `deathtouch_damage` to `false`, and calls `self.note_write()` only when at least one flag changed. Does not advance any `Revisions` counter (no cached layer board, trigger index, mana pool, or history view reads `deathtouch_damage`, and debug builds still validate cache agreement on the next read after `note_write()`).
  - `TrackedState::set_damage` (`managym/src/flow/game.rs`) and `Permanent::clear_damage` (`managym/state/src/permanent.rs`) keep clearing `deathtouch_damage = false` when damage is zeroed or cleared at cleanup.
- **SBA check authority:** `Game::perform_state_based_batch` (`managym/src/flow/sba.rs`):
  - Both `perform_state_based_actions()` (direct batch) and `perform_state_based_actions_with_legends()` (after `Decision::LegendRule` completes) funnel through `perform_state_based_batch`.
  - Candidate discovery reads `Game::has_lethal_damage` (`managym/src/flow/statics.rs`, whose sole caller is `sba.rs`).
  - Immediately after the candidate-discovery block drops `board`—before running `events` or calling `finish_state_based_batch()`—call `self.state.clear_deathtouch_damage()`.
  - Why here:
    1. Does not clear before `Decision::LegendRule` suspends, so a creature with deathtouch damage in the same simultaneous batch as a legend-rule choice is still destroyed once the choice finishes.
    2. Clears before `events` run, so if batch 1 destroys a permanent granting indestructible (or a replacement saves a creature), batch 2 in `stabilize_before_priority` sees `deathtouch_damage == false` and does not destroy the surviving creature.
    3. Clears across all live `self.state.permanents`, covering permanents that stopped being creatures or phased out before the SBA check.
    4. Does not set `performed = true`, so an indestructible creature surviving deathtouch damage leaves the check `SbaProgress::Stable` (no SBA loop, no spurious cleanup-step priority).
    5. Early returns on `is_game_over()` or `commit_state_based_losses()` end the game immediately, so no further SBA check runs.
- **Other consumers & unaffected surfaces:**
  - `Game::has_lethal_damage` (`managym/src/flow/statics.rs`) and `sba.rs` comments: update citations to `CR 704.5g/h`; add doc comment on `Permanent::deathtouch_damage`.
  - `managym/cards/tests/cards/observability.rs`: already classifies `deathtouch_damage` as `Seen::Transient`; update its rationale string to reflect checking and clearing before priority. No policy input, observation layout, wire schema, or Python API changes.
  - `CanonicalMatchState` (`managym/src/state/hash.rs`): serializes `Permanent`, including `deathtouch_damage`. Settled states after an indestructible creature survives deathtouch damage now hash `deathtouch_damage: false` instead of leaking `true` until cleanup. Conformance and benchmark manifests do not construct indestructible+deathtouch boards, so digests are expected to remain unchanged; verify `semantic_conformance_tests` during implementation.
  - `same_permanent_record_cheap` (`managym/src/flow/interchangeable.rs`) and `GameStateEdit::SetDamage`: unchanged.

## Boundaries & security

- **Performance & scale:** One linear pass over live `permanents` checking a `bool` per SBA batch, skipping `note_write()` when none is set and advancing zero `Revisions` counters. Negligible runtime cost and zero cache-invalidation impact on `bench_search` / `bench_steps`.
- **Determinism & debug invariants:** Deterministic across clones, forks, and replays; `note_write()` preserves debug `TrackedState` recomputation checks whenever a flag actually clears.
- **Security:** Internal rules-engine state transition only; no auth, secrets, outbound data, or untrusted input. `lf security-review` is not needed.

## What goes

- Remove `#[ignore = "audit proposal: clear deathtouch history after an SBA check"]` from `audit_deathtouch_does_not_reapply_after_surviving_an_sba_check` in `managym/tests/rules/cr_608_resolution.rs`.
- **Exclusions:** Keep `Permanent::damage` marked until cleanup (CR 704.5g). Do not alter combat damage assignment or `excess_for_damage` (CR 120.4a / 702.19b). Do not modify observation schemas, Python bindings, or historical research notes (`.lf/wave/coverage/research/...`).

## Passes

### Pass 1: Clear deathtouch damage on SBA check and verify CR 704.5h edge cases

1. Add `TrackedState::clear_deathtouch_damage` in `managym/src/flow/game.rs` and tighten `mark_damage` to `if deathtouch && amount > 0`.
2. Call `self.state.clear_deathtouch_damage()` in `Game::perform_state_based_batch` (`managym/src/flow/sba.rs`) immediately after candidate discovery drops `board`. Update CR 704.5g/h doc comments in `managym/src/flow/sba.rs`, `managym/src/flow/statics.rs`, `managym/state/src/permanent.rs`, and the transient rationale in `managym/cards/tests/cards/observability.rs`.
3. Remove `#[ignore]` from `audit_deathtouch_does_not_reapply_after_surviving_an_sba_check` in `managym/tests/rules/cr_608_resolution.rs`.
4. Add directed CR 704.5h tests in `managym/tests/rules/cr_704_sba.rs`:
   - **Simultaneous SBA chain:** a static indestructible grantor dies in batch 1 while a protected creature (toughness > 1) has 1 deathtouch damage; batch 1 kills the grantor and clears `deathtouch_damage`, and batch 2 lets the formerly protected creature survive (with a control asserting a protected creature with `damage >= toughness` still dies in batch 2 under CR 704.5g).
   - **Legend-rule suspension:** a simultaneous `Decision::LegendRule` plus a non-indestructible creature with 1 deathtouch damage still destroys that creature after the legend choice resolves, while an indestructible creature with 1 deathtouch damage in the same batch survives with `deathtouch_damage == false`.
   - **Noncreature at SBA check:** a permanent dealt deathtouch damage while animated that stops being a creature before SBAs are checked loses `deathtouch_damage` and survives becoming a creature again later that turn.
   - **Stable return & fresh deathtouch:** `perform_state_based_actions()` returns `SbaProgress::Stable` when only an indestructible creature with `deathtouch_damage` is present (clearing the flag without spinning or granting cleanup priority), and fresh deathtouch damage dealt after losing indestructible still destroys the creature.
5. Validate in debug:
   - `cargo fmt --manifest-path managym/Cargo.toml --all -- --check`
   - `PYO3_PYTHON=../.venv/bin/python cargo clippy --manifest-path managym/Cargo.toml --all-targets --all-features -- -D warnings`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --profile ci --ignore-default-filter --test rules_tests --test semantic_conformance_tests --test-threads 2`
   - `uv run --no-sync python scripts/verify_plan.py run --base <pass-start-commit>`
