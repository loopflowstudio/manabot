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
   (`conformance.public_commitment_parity verify` is not an acceptance check:
   it stops at its authority SHA check on the base and on this branch; see
   Deferred findings.)
3. Release benchmark sanity check (`bench_steps` and `bench_search` built with
   `--release --locked` matching workspace defaults; CI `Engine Budget` supplies
   the single-runner paired comparison for baseline adoption at ship review).

## Source of truth

Concept review 1 (`.lf/scratch/concept-review.page.html`, commit `0fc33880c5`)
replaced the kickoff's `had_attackers` design; its recommendations 1a and 2a
are taken (headless, marked for review below).

1. **`CombatState::attacker_removed`** (`managym/src/flow/combat.rs`):
   - `#[serde(skip_serializing_if = "std::ops::Not::not")] pub attacker_removed: bool`
     — "an attacker was removed from combat (CR 506.4); its row is gone but
     this combat still had an attacker (CR 508.8)".
   - Set in exactly one place: `CombatState::remove_from_combat`, inside the
     branch that deletes an `attack_targets` row (blocker removals don't set it).
   - `pub fn had_attackers(&self) -> bool { !self.attack_targets.is_empty() || self.attacker_removed }`.
   - `attack_targets` already records every creature declared or put onto the
     battlefield attacking (CR 508.4 pushes a row in `install_permanent`) and
     keeps rows through death and bounce (`retire_permanent`). Only
     `remove_from_combat` (phase-out `effects.rs:121`, control change
     `zones.rs:1572`, state edit `state_edit.rs:651`) loses the fact, so no
     write at the declaration commit or in `install_permanent`.
   - Reset per combat by `on_step_start(BeginningOfCombat)` (`Box::default()`),
     dropped at `on_step_end(EndOfCombat)`.
   - Prior art: Phase checks `attackers.is_empty() && removed_attackers_this_combat.is_empty()`
     (`crates/engine/src/game/turns.rs`); Forge and XMage check current
     attackers only and wrongly skip after a removal.
2. **`Game::skipped_step`** (`managym/src/flow/tick.rs:296`), the single skip
   authority for `skip_steps_if_required` and `step_after_passes`:
   - One predicate for both steps: `else if self.skips_step(active, kind) || self.skipped_without_attackers(kind) { Some(step) }`,
     where `skipped_without_attackers(kind)` is `kind` ∈ {`DeclareBlockers`,
     `CombatDamage`} and `self.state.combat.as_deref().is_none_or(|c| !c.had_attackers())`.
     The callers already loop, so declare blockers lands on combat damage and
     that is skipped too (one extra loop turn per empty combat).
   - Doc comment names CR 508.8 beside CR 614.10.
3. **Hash** (`managym/src/state/hash.rs`): `CanonicalCombat` carries the same
   `attacker_removed` field with the same skip rule; `MATCH_STATE_HASH_VERSION`
   stays 42 (byte-identical for every state that never removed an attacker).

## Design choices (made for review)

1. **Store `attacker_removed`, set in `remove_from_combat`** (review 1a).
   *Passed over:* the kickoff's `had_attackers` field set at declaration and
   entry with a same-named fallback method and a third hash name (three names,
   three write sites); and `attack_targets.is_empty()` alone (Forge/XMage —
   wrong after a removal).
2. **Hash emits the field whenever set** (review 2a). A combat with one
   attacker removed and one still attacking hashes apart from one where only
   the second was declared; those states already differ in turn history
   (`record_attack`), so no transposition is lost. *Passed over:* emitting only
   when no attacker rows remain (a derived value under a different name).
3. **`TrackedState::advance_step_from(step)`** (`managym/src/flow/game.rs`) for
   `skip_steps_if_required`, instead of `DerefMut` cache invalidation on every
   empty combat. `advance_step` already moves the step without bumping
   revisions; `layers.rs`/`triggers.rs` don't read `current_step`; debug builds
   assert cached views.
4. **Keep `DeclareAttackers` priority (CR 508.2), `record_public_attackers`, and
   Academy `ACTIVE_COMBAT_STOP_STEPS` unchanged.** Update only the
   `ACTIVE_COMBAT_STOP_STEPS` comment (`managym/academy/server.py:285-287`),
   whose "without altering engine step progression" becomes false.

Known and accepted: an Academy state edit that removes a partly declared
attacker while declaration is still open sets the flag, so that combat runs
blockers and damage with no attackers. Only an edit reaches it (declaration has
no priority window); note, not a fix.

## Affected surfaces and consumers

| Surface / Consumer | Impact | Action |
| --- | --- | --- |
| `managym/src/flow/combat.rs` | Add `attacker_removed: bool` (set in `remove_from_combat`) and `had_attackers()` on `CombatState`. | Edit |
| `managym/src/flow/tick.rs` | One CR 508.8 predicate in `skipped_step` returning `Some(step)`; doc comment; `advance_step_from` in `skip_steps_if_required`. | Edit |
| `managym/src/flow/game.rs` | Add `TrackedState::advance_step_from(step: usize)`. | Edit |
| `managym/src/state/hash.rs` | Add `attacker_removed` (`skip_serializing_if = "Not::not"`) to `CanonicalCombat`; keep `MATCH_STATE_HASH_VERSION = 42`. | Edit |
| `managym/src/flow/interchangeable.rs` | Add `attacker_removed: _` in `walk_combat_state` exhaustive destructure. | Edit |
| `managym/src/flow/step_skip_tests.rs` | Add `step_after_passes` tests for empty combat, declared attacker, removed attacker, and entering attacking. | Edit |
| `managym/src/agent/public_facts/tests.rs` | Add test asserting zero `BlockersDeclared` facts and zero `DeclareBlockers`/`CombatDamage` passes on empty combat (both `skip_trivial` modes). | Edit |
| `managym/tests/rules/cr_508_attackers.rs` | Add directed CR 508.8 tests: Mountain-vs-Island explicit steps; instant in hand with `skip_trivial`; attacker declared then phased out by Teferi's Protection (`cards/src/c17.rs`) cast in `DeclareAttackers` priority, blockers and damage still run, state hash differs from an empty combat; one creature entering attacking via a pushed `attack_targets` row; additional combat resets the flag. | Edit |
| `managym/tests/rules/cr_510_combat_damage.rs` | `cr_510_negative_no_attacker_means_no_player_damage` currently calls `decline_attack()` then `advance_to_active_step(0, StepKind::CombatDamage)`. Update to advance to `StepKind::EndOfCombat` and assert blockers/damage were skipped. | Edit |
| `managym/tests/semantic_conformance_tests.rs` & `conformance/semantic-kernel-w17-v6/` | `evidence-skip-empty-combat.json` records all 14 cases in reference/optimized lockstep. Trace digests and terminal hashes changed. All cases retain their command counts and outcomes. | Done |
| `conformance/authored-match-w17-v2/`, `conformance/authored-match-parity-w17-v2/`, `conformance/authored_match_parity.py`, `conformance/public_commitment_parity.py`, `conformance/README.md` | If `ur-vs-gw` seed 0 hits any empty combat with instants, regenerate authority & parity receipts with `scripts/generate_authored_match_receipt.py` and `conformance.authored_match_parity write`, verify `public_commitment_parity`, and document in `conformance/README.md`. | Verify / re-record |
| `managym/academy/fixtures/*-opening-v1.json` | Five live opening fixtures (`learn`, `precision`, `precision-mana`, `convoke`, `choice-navigation-opening-v1`) use `auto_pass: false` with 8–63 `Pass priority` commands. Any empty-combat `Pass priority` in `DeclareBlockers`/`CombatDamage` will disappear; prune only those removed passes and run `scripts/refresh_academy_fixtures.py` so every fixture still lands on its target decision. Leave historical `*-w17*.json` files untouched. | Verify / refresh |
| `managym/academy/server.py` | Update comment on `ACTIVE_COMBAT_STOP_STEPS` (line 286). Behavior unchanged. | Edit |
| `tests/model/test_scene_board.py` | Add check that Scene `step_after_passes` at `DeclareAttackers` with 0 attackers equals `COMBAT_END` and passing lands in `COMBAT_END`. | Edit |
| `managym/perf/baseline.json` | `bench_steps` and `bench_search` digests (and `bench_steps` step count) will move because empty combat instant windows are skipped. Measure locally before/after; CI `Engine Budget` paired run provides the reference for baseline adoption at ship review. | Measure; adopt from CI at ship-review |
| `docs/engine.md`, `managym/README.md`, `docs/academy.md` | Document CR 508.8 empty-combat step skipping, public-fact/Scene `step_after_passes` behavior, and Academy stops/Full Control windows. (Drafted in `write-docs`; verify the `docs/engine.md` Python example against the rebuilt extension in Pass 2.) | Done; verify example |
| Published API (`tests/public_api.json`, `managym/__init__.pyi`, `protocol/*.schema.json`) | Unchanged. Verify with `scripts/public_api.py check`. | Verify only |

## Absent and error states

- **`self.state.combat` is `None`:** `skipped_without_attackers` treats it as no attackers
  (no attackers exist). Normal combat always initializes `combat` in
  `on_step_start(BeginningOfCombat)` and clears it in `on_step_end(EndOfCombat)`.
- **Directly constructed `CombatState` in unit tests:** `had_attackers()` reads
  the rows first, so fixtures setting only `attack_targets` behave identically.
- **State edit mid-declaration:** removing a partly declared attacker sets
  `attacker_removed`; see the accepted note under Design choices.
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
  `GameState`, so adding `attacker_removed: bool` adds 0 bytes to `GameState`,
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

- Pass 1 (engine + directed tests + semantic re-record): `b0c7e0d4a4`,
  `cada5b3173`, `30f769402a`. 28 focused Rust tests incl. 14 conformance cases.
- Pass 2 (consumers): `0ae3c72723`, results `6683ac10e0`. Scene regression
  (fails before the rule), 61 focused Python tests, five Academy openings
  pruned of 40 passes and landing on the same decisions, authored replay 174
  commands / 1,050 viewer checks, public API check, fmt, Ruff, diff verifier
  349 Rust + 242 Python tests. Inline sizes unchanged in debug and release.
  Paired release bench vs `23f3098b02` (shared host): 48,857 → 50,709 steps/s;
  raw samples in `.cache/mtg-660/engine-budget/`.
- Concept review 2: `841a9fc33d` — no engine change; two separate outcomes
  deferred below.

## Review targets

Concept review 2 (`.lf/scratch/concept-review.page.html`, commit `841a9fc33d`)
found targets 1–3 met in the built code (one `attacker_removed` writer, one
`skipped_without_attackers` predicate naming CR 508.8, all seven directed
tests present) and no engine change to make. Remaining for ship:

1. CI runs the full Rust workspace suite and the Academy browser suites green
   on the PR (not run locally; the branch has no PR yet).
2. CI `Engine Budget` supplies the new `managym/perf/baseline.json` reference
   (local paired run: steps 117,147 → 115,897, search 49.1 → 42.0 s).
3. Clippy's seven denied lints in `managym/state` match the base; CI's
   toolchain decides whether they block.

## Deferred findings

- **Keep the row on removal instead of a flag** (concept review 1, finding 4;
  *Drop*). If `remove_from_combat` kept the `attack_targets` row as death does,
  CR 508.8 would need no new state, but `still_in_combat` would change meaning
  and ~13 readers of `attack_targets`/`attackers()` (damage, blocks, layers,
  Scene, hash) would move. One bool does the job.
- **Public-commitment verifier cannot verify** (concept review 2, finding 1;
  *File Task*). `conformance/public_commitment_parity.py` and
  `scripts/verify-public-commitment-parity` stop at the authority SHA check
  (expects `39ec3796`, file hashes `48f7a851`) on base and branch; nothing runs
  them. Review recommends deleting the verifier and script and keeping the
  receipts as frozen evidence (1a), over re-recording with a CI job (1b). Needs
  someone to say whether the property still matters; this diff only reworded
  the README line.
- **Conformance corpora accumulate superseded receipts** (concept review 2,
  finding 2; *File Task*). `conformance/authored-match-w17-v2/` holds 38 files
  (46 MB), code reads only the newest; this change adds ~60k receipt lines to
  ~1k lines of real change. Overwriting one receipt per corpus (history in git)
  changes a convention across three corpora, so it is its own Task (2a).
