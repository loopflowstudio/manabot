# MTG-660: Skip Declare Blockers and Combat Damage when no attackers are declared (CR 508.8)

## User-visible outcome

When a combat phase has no creatures declared as attackers and no creatures put
onto the battlefield attacking, the engine skips both `DeclareBlockers` and
`CombatDamage` completely and proceeds directly from `DeclareAttackers` to
`EndOfCombat` (CR 508.8):

- **Explicit-step / debug callers (`skip_trivial` disabled):** Turn 1 of a
  Mountain-vs-Island game visits `BeginningOfCombat -> DeclareAttackers ->
  EndOfCombat -> PostcombatMain` instead of stopping for priority in
  `DeclareBlockers` and `CombatDamage`.
- **Standard runners (`skip_trivial` enabled — training, search, Academy,
  conformance):** Players holding instants or activated abilities no longer
  receive illegal priority windows in `DeclareBlockers` or `CombatDamage` during
  empty combats, and no empty-combat `StepStarted`, `eligible_blockers`,
  `resolve_combat_damage`, or skipped-priority passes execute.
- **Public fact log (`PublicFactLog`):** Skipping `DeclareBlockers` eliminates
  the spurious empty `BlockersDeclared` fact groups and `DeclareBlockers` /
  `CombatDamage` pass facts on empty combats (reported as 56 of 269 groups in
  MTG-558 QA on frontier seed 11).
- **Scene policy input (`step_after_passes`):** During `DeclareAttackers`
  priority on an empty stack with no attackers, `step_after_passes` reports
  `StepKind::EndOfCombat` (`COMBAT_END`) instead of `StepKind::DeclareBlockers`.

## Done when

Derived from `.lf/wave/engine/GOAL.md` and the MTG-660 brief:

- An empty combat (no eligible attackers, or every eligible attacker declined)
  never enters `DeclareBlockers` or `CombatDamage`, never emits `StepStarted`
  for them, never surfaces priority in them (with or without `skip_trivial`,
  even when a player holds a castable instant), and enters `EndOfCombat`
  directly.
- A combat in which any creature was declared as an attacker *or* put onto the
  battlefield attacking (CR 508.4) still runs `DeclareBlockers` and
  `CombatDamage`—including when all declared attackers are removed from combat
  during `DeclareAttackers` priority (CR 508.8).
- Additional combat phases (CR 500.8) evaluate CR 508.8 independently per
  combat phase.
- `Game::step_after_passes()` and Scene's `step_after_passes` column match the
  exact step entered after passes in all combat cases.
- `PublicFactLog` records zero `BlockersDeclared` facts and zero
  `DeclareBlockers`/`CombatDamage` pass facts for empty combats.
- All debug Rust tests, semantic conformance cases, Academy receipts and opening
  fixtures, public API checks, and Python unit/model/Academy tests pass, with
  no inline `Game`/`GameState` size increase and no Engine Budget regression.

## Demo and acceptance check

### Demo

Run the directed CR 508.8 rules tests and a headless Mountain-vs-Island probe
through the rebuilt `managym` extension:

```bash
cd managym && CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter \
  -E 'test(cr_508_8) | test(step_skip) | test(public_facts_empty_combat)'
```

And via Python against the rebuilt extension:

```bash
uv run --no-sync python -c '
import managym
deck_a = managym.PlayerConfig("red", {"Mountain": 40})
deck_b = managym.PlayerConfig("blue", {"Island": 40})
env = managym.Env(seed=1, skip_trivial=False)
obs, _ = env.reset([deck_a, deck_b])
steps = []
for _ in range(40):
    step = str(obs.turn.step)
    if not steps or steps[-1] != step:
        steps.append(step)
    if obs.turn.turn_number > 1:
        break
    obs, _, done, _, _ = env.step(0)
print(steps)
assert "StepEnum.CombatDeclareBlockers" not in steps
assert "StepEnum.CombatDamage" not in steps
assert "StepEnum.CombatEnd" in steps
'
```

Expected output: Turn 1 combat steps transition `CombatBegin ->
CombatDeclareAttackers -> CombatEnd -> PostcombatMainStep` with neither
`CombatDeclareBlockers` nor `CombatDamage` present.

### Full acceptance verification

1. Rust debug suite and lints (`managym/`):
   - `cargo fmt --all -- --check`
   - `cargo clippy --all-targets --all-features -- -D warnings`
   - `CARGO_BUILD_JOBS=2 cargo nextest run --profile ci --ignore-default-filter --test-threads 2`
     (including `rules_tests`, `semantic_conformance_tests`, `engine_tests`,
     `interchangeable`, `step_skip_tests`, `public_facts`, and card test roots).
2. Python & Academy checks (from repo root after atomic `.so` rebuild):
   - `uv run --no-sync python scripts/public_api.py check`
   - `uv run --no-sync pytest tests/model/test_scene_board.py tests/env/test_skip_forced_decisions.py tests/academy/test_stops.py tests/academy/test_choice_navigation.py tests/academy/test_learn_setup.py tests/academy/test_authored_match_authority.py tests/academy/test_authored_match_parity.py -q`
   - `uv run --no-sync python -m conformance.authored_match_parity verify`
   - `uv run --no-sync python -m conformance.public_commitment_parity verify`
3. Release benchmark sanity check (`bench_steps` and `bench_search` built with
   `--release --locked` matching workspace defaults; CI `Engine Budget` supplies
   the single-runner paired comparison for baseline adoption at ship review).

## Source of truth

Two coordinated points in `managym/src/flow/` own CR 508.8:

1. **`CombatState::had_attackers`** (`managym/src/flow/combat.rs`):
   - `pub had_attackers: bool` (`#[serde(skip_serializing_if = "std::ops::Not::not")]`).
   - `pub fn had_attackers(&self) -> bool { self.had_attackers || !self.attack_targets.is_empty() }`.
   - Set to `true` in exactly two rules sites:
     - `managym/src/flow/tick.rs` (`perform_turn_based_actions`,
       `StepKind::DeclareAttackers`) when attacker declaration completes with
       `first < combat.attack_targets.len()` (at least one creature declared as
       an attacker in CR 508.1).
     - `managym/src/flow/zones.rs` (`install_permanent`) when a creature enters
       the battlefield attacking (`entry.attack_target.is_some()` and
       `self.state.combat.is_some() && self.characteristics(id).types.is_creature()`,
       CR 508.4).
   - Never cleared by `CombatState::remove_from_combat`. Reset naturally on each
     new combat phase by `on_step_start(StepKind::BeginningOfCombat)` (`self.state.combat = Some(Box::default())`) and cleared on `on_step_end(StepKind::EndOfCombat)` (`self.state.combat = None`).
2. **`Game::skipped_step`** (`managym/src/flow/tick.rs`):
   - Single skip authority already shared by both `skip_steps_if_required` (actual
     turn progression in `turn_tick`) and `step_after_passes` (Scene projection).
   - When `PHASE_STEPS[phase][step]` is `StepKind::DeclareBlockers` and
     `self.combat_has_no_attackers()` (`self.state.combat.as_deref().is_none_or(|c| !c.had_attackers())`),
     returns `Some(step + 1)` (`CombatDamage` index, advancing directly to
     `EndOfCombat` in one step).
   - When `PHASE_STEPS[phase][step]` is `StepKind::CombatDamage` and
     `self.combat_has_no_attackers()`, returns `Some(step)` (advancing to
     `EndOfCombat` even if a fixture entered `DeclareBlockers` directly with an
     empty combat).

## Design choices (made for review)

Because kickoff ran headlessly, these choices were taken and marked for review:

1. **Track `had_attackers: bool` on `CombatState` instead of checking only
   `combat.attack_targets.is_empty()`.**
   - *Why:* CR 508.8 says *"If no creatures are declared as attackers or put onto
     the battlefield attacking, skip the declare blockers and combat damage
     steps."* `retire_permanent` (`zones.rs:1593`) leaves destroyed attackers in
     `attack_targets`, but `remove_permanent_from_combat` (`zones.rs:1581`,
     called on control change, phase-out, regenerate, or explicit combat removal)
     removes them from `attack_targets`. Tracking `had_attackers` preserves
     CR 508.8 when all declared attackers are removed from combat during
     `DeclareAttackers` priority. Falling back to `!self.attack_targets.is_empty()`
     inside `had_attackers()` keeps test fixtures that construct
     `CombatState { attack_targets: ..., ..Default::default() }` working without
     modification.
   - *Passed over:* Checking `attack_targets.is_empty()` alone (simpler by one
     bool, but wrong when a declared attacker is removed from combat before
     `DeclareBlockers`).
2. **Keep `MATCH_STATE_HASH_VERSION = 42` with conditional `had_attackers_removed`
   in `CanonicalCombat` (`managym/src/state/hash.rs`).**
   - *Why:* `hash.rs:27-30` states adding state keeps the version when encoding
     is byte-identical for states that do not use it. Serializing
     `had_attackers_removed: combat.had_attackers && combat.attack_targets.is_empty()`
     with `skip_serializing_if = "std::ops::Not::not"` distinguishes the rare
     "attacker declared then all removed from combat" state from an empty combat
     without altering any other state's canonical bytes.
   - *Passed over:* Bumping `MATCH_STATE_HASH_VERSION` to 43.
3. **Add `TrackedState::advance_step_from(step: usize)` (`managym/src/flow/game.rs`)
   for `skip_steps_if_required`.**
   - *Why:* Previously `skip_steps_if_required` wrote
     `self.state.turn.current_step = step;` via `TrackedState::deref_mut()`,
     invalidating every derived cache (`characteristics`, `mana_pools`,
     `tapped`, `triggers`, `history`). That was cold before (only Necrodominance
     / skip-combat effects); with CR 508.8 it runs on every empty combat (~50%
     of turns). Verified via grep across `managym/src/flow/` that neither
     `layers.rs` nor `triggers.rs` reads `current_step`, and
     `TrackedState::advance_step` already leaves revisions untouched within the
     same turn. Debug builds recompute and assert cached views on every read,
     so any hidden dependency will fail debug tests immediately.
   - *Passed over:* Leaving `self.state.turn.current_step = step;` in place.
4. **Keep `DeclareAttackers` priority (CR 508.2) and `record_public_attackers`
   unchanged.**
   - *Why:* Under CR 508.2, players still receive priority in `DeclareAttackers`
     even when no attackers are declared (for example, to cast an instant before
     `EndOfCombat` or put a creature onto the battlefield attacking). Skipping
     `DeclareBlockers` naturally removes empty `BlockersDeclared` public fact
     groups and `DeclareBlockers`/`CombatDamage` pass facts without altering
     `DeclareAttackers` semantics.
   - *Passed over:* Skipping `DeclareAttackers` priority when no attackers exist,
     or suppressing empty `AttackersDeclared` facts.
5. **Keep Academy `ACTIVE_COMBAT_STOP_STEPS` unchanged and update only its
   comment (`managym/academy/server.py:285-287`).**
   - *Why:* Academy's Arena-style stop suppression on `declare_attackers` and
     `declare_blockers` when `_has_attackers(obs)` is false still applies to
     `declare_attackers` priority (CR 508.2) and to `declare_blockers` after all
     attackers were removed from combat.

## Affected surfaces and consumers

| Surface / Consumer | Impact | Action |
| --- | --- | --- |
| `managym/src/flow/combat.rs` | Add `had_attackers: bool` and `had_attackers(&self) -> bool` on `CombatState`. | Edit |
| `managym/src/flow/tick.rs` | Set `combat.had_attackers = true` on nonempty attacker commit; add `combat_has_no_attackers()` and CR 508.8 branches in `skipped_step`; use `advance_step_from` in `skip_steps_if_required`. | Edit |
| `managym/src/flow/zones.rs` | Set `combat.had_attackers = true` in `install_permanent` when a creature enters attacking. | Edit |
| `managym/src/flow/game.rs` | Add `TrackedState::advance_step_from(step: usize)`. | Edit |
| `managym/src/state/hash.rs` | Add `had_attackers_removed` (`skip_serializing_if = "Not::not"`) to `CanonicalCombat`; keep `MATCH_STATE_HASH_VERSION = 42`. | Edit |
| `managym/src/flow/interchangeable.rs` | Add `had_attackers: _` in `walk_combat_state` exhaustive destructure. | Edit |
| `managym/src/flow/step_skip_tests.rs` | Add `step_after_passes` tests for empty combat, declared attacker, removed attacker, and entering attacking. | Edit |
| `managym/src/agent/public_facts/tests.rs` | Add test asserting zero `BlockersDeclared` facts and zero `DeclareBlockers`/`CombatDamage` passes on empty combat (both `skip_trivial` modes). | Edit |
| `managym/tests/rules/cr_508_attackers.rs` | Add directed CR 508.8 tests (Mountain-vs-Island explicit steps, instant-in-hand with `skip_trivial`, creature entering attacking, attacker removed from combat + state hash check, additional combat reset). | Edit |
| `managym/tests/rules/cr_510_combat_damage.rs` | `cr_510_negative_no_attacker_means_no_player_damage` currently calls `decline_attack()` then `advance_to_active_step(0, StepKind::CombatDamage)`. Update to advance to `StepKind::EndOfCombat` and assert blockers/damage were skipped. | Edit |
| `managym/tests/semantic_conformance_tests.rs` & `conformance/semantic-kernel-w17-v6/` | 14 frozen cases run games with instants; empty-combat skips will change traces/command counts. Record new `evidence-skip-empty-combat.json` (retaining prior evidence files) and verify reference/optimized lockstep passes. | Re-record & verify |
| `conformance/authored-match-w17-v2/`, `conformance/authored-match-parity-w17-v2/`, `conformance/authored_match_parity.py`, `conformance/public_commitment_parity.py`, `conformance/README.md` | If `ur-vs-gw` seed 0 hits any empty combat with instants, regenerate authority & parity receipts with `scripts/generate_authored_match_receipt.py` and `conformance.authored_match_parity write`, verify `public_commitment_parity`, and document in `conformance/README.md`. | Verify / re-record |
| `managym/academy/fixtures/*-opening-v1.json` | Five live opening fixtures (`learn`, `precision`, `precision-mana`, `convoke`, `choice-navigation-opening-v1`) use `auto_pass: false` with 8–63 `Pass priority` commands. Any empty-combat `Pass priority` in `DeclareBlockers`/`CombatDamage` will disappear; prune only those removed passes and run `scripts/refresh_academy_fixtures.py` so every fixture still lands on its target decision. Leave historical `*-w17*.json` files untouched. | Verify / refresh |
| `managym/academy/server.py` | Update comment on `ACTIVE_COMBAT_STOP_STEPS` (line 286). Behavior unchanged. | Edit |
| `tests/model/test_scene_board.py` | Add check that Scene `step_after_passes` at `DeclareAttackers` with 0 attackers equals `COMBAT_END` and passing lands in `COMBAT_END`. | Edit |
| `managym/perf/baseline.json` | `bench_steps` and `bench_search` digests (and `bench_steps` step count) will move because empty combat instant windows are skipped. Measure locally before/after; CI `Engine Budget` paired run provides the reference for baseline adoption at ship review. | Measure; adopt from CI at ship-review |
| `docs/engine.md` / `managym/README.md` | Document CR 508.8 empty-combat step skipping concisely. | Edit |
| Published API (`tests/public_api.json`, `managym/__init__.pyi`, `protocol/*.schema.json`) | Unchanged. Verify with `scripts/public_api.py check`. | Verify only |

## Absent and error states

- **`self.state.combat` is `None`:** `combat_has_no_attackers()` returns `true`
  (no attackers exist). Normal combat always initializes `combat` in
  `on_step_start(BeginningOfCombat)` and clears it in `on_step_end(EndOfCombat)`.
- **Directly constructed `CombatState` in unit tests:** `had_attackers()` checks
  `self.had_attackers || !self.attack_targets.is_empty()`, so fixtures setting
  only `attack_targets` behave identically.
- **State edit mid-declaration:** Because `had_attackers` is set at the
  `DeclareAttackers` batch commit (`first < combat.attack_targets.len()`), if a
  `GameStateEdit` removes a partially declared attacker before declaration
  finishes and all remaining creatures decline, `had_attackers` remains `false`.
- **Triggers and expirations at `EndOfCombat`:** `EndOfCombat` is never skipped
  by CR 508.8, so `StepStarted { EndOfCombat }`, "at end of combat" delayed
  triggers, `ManaExpiry::EndOfCombat`, `PlayerControlDuration::NextCombat`,
  `finish_combat_capture()`, and `additional_combats` (CR 500.8) all run
  unchanged.
- **`test_no_runner_turns_skipping_off` guard (`tests/env/test_skip_forced_decisions.py`):**
  Do not write `skip_trivial=false` / `skip_trivial=False` anywhere in
  `managym/src/`, `manabot/`, `academy/`, `scripts/`, or `experiments/`
  (including doc comments). Keep such fixtures in `managym/tests/` or `tests/`.

## Operational boundary

- **Inline memory:** `CombatState` lives inside `Option<Box<CombatState>>` on
  `GameState`, so adding `had_attackers: bool` adds 0 bytes to `GameState`,
  `TrackedState`, `Game`, `Object`, `Permanent`, and `DerivedCache` (verify in
  both debug and release profiles per `.lf/qa/engine.md:548`).
- **Throughput & Engine Budget:** Skipping `DeclareBlockers` and `CombatDamage`
  on empty combats avoids `on_step_start`, `eligible_blockers`,
  `resolve_combat_damage`, `stabilize_before_priority`, up to 4
  `priority_action_space` evaluations, and `clear_mana_pools` per empty combat,
  and `advance_step_from` avoids invalidating layer/trigger caches. Expect equal
  or faster `bench_steps` and `bench_search` within the 10% CI budget, with
  moved digests and fewer `bench_steps` steps.
- **Test runtime:** Keep all debug tests well under CI's 5-minute nextest
  timeout; run Cargo builds with `CARGO_BUILD_JOBS=2` and nextest with
  `--test-threads 2`.

## Exclusions

- No change to `DeclareAttackers` priority (CR 508.2).
- No change to `record_public_attackers` emitting an `AttackersDeclared` fact at
  the end of `DeclareAttackers`.
- No change to Academy stop keys (`ACTIVE_COMBAT_STOP_STEPS`) or UI stop bar.
- No `MATCH_STATE_HASH_VERSION` bump.
- No public Python or Rust API surface changes.

## What goes

- Replace the obsolete assumption in
  `managym/tests/rules/cr_510_combat_damage.rs::cr_510_negative_no_attacker_means_no_player_damage`
  that `StepKind::CombatDamage` is reached after declining all attacks.
- Prune only the removed empty-combat `Pass priority` steps from live Academy
  `*-opening-v1.json` fixtures (retaining all historical `*-w17*.json` fixtures
  and prior `conformance/` receipts untouched).

## Passes

### Pass 1: Core CR 508.8 engine change, unit/rules tests, and full Rust debug verification

- Implement `CombatState::had_attackers` (`combat.rs`, `tick.rs`, `zones.rs`,
  `interchangeable.rs`, `hash.rs`), `TrackedState::advance_step_from`
  (`game.rs`), and the CR 508.8 skip branches in `Game::skipped_step`
  (`tick.rs`).
- Update `cr_510_negative_no_attacker_means_no_player_damage` and add directed
  tests in `cr_508_attackers.rs`, `step_skip_tests.rs`, and
  `public_facts/tests.rs`.
- Run the full debug Rust suite (`rules_tests`, `engine_tests`,
  `interchangeable`, all card test roots, and `semantic_conformance_tests`) to
  confirm zero unexpected test failures and measure exact conformance drift.
- Re-record `conformance/semantic-kernel-w17-v6/evidence-skip-empty-combat.json`
  and verify reference/optimized lockstep equivalence across all 14 cases plus
  fuzz/property checks.
- **What this proves:** Core rules correctness, debug-assert cache validity for
  `advance_step_from`, zero regressions across the card catalog, and lockstep
  equivalence between explicit-step and `skip_trivial` execution.

### Pass 2: Extension rebuild, Scene/Academy/conformance consumers, docs, and release check

- Build and atomically install the updated `managym` extension (`release` build
  so `size_of` ceilings and release benchmarks are checked too).
- Update `managym/academy/server.py` comment, add the Scene `step_after_passes`
  test in `tests/model/test_scene_board.py`, and run Academy, env, model, and
  public API test suites.
- If live Academy opening fixtures (`*-opening-v1.json`) or authored-match /
  parity / public-commitment receipts drift from removed empty-combat passes,
  prune the removed empty-combat passes, refresh with
  `scripts/refresh_academy_fixtures.py`, regenerate conformance receipts with
  their official writers, verify every parity check, and record the summary in
  `conformance/README.md`.
- Update `docs/engine.md` / `managym/README.md` with a concise note on CR 508.8.
- Run local release `bench_steps` / `bench_search` comparison and verify
  `cargo fmt --all -- --check`, `cargo clippy --all-targets --all-features -- -D warnings`,
  and `scripts/public_api.py check`.
