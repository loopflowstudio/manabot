# MTG-558 (PR 1 of 3): Viewer-Safe Consolidated Public Step Stream

> Parallel review notes (`scratch/paradigm-*.md`, `scratch/review-rmt-*.md`) are active reference documents — do not modify or delete them.

## Review required before Pass 1

- **Private resolution groups cannot be driven by dispatched actions alone.**
  Reproduced with TLA's Shared Roots, seed 42, closed lists and
  `skip_trivial=False`. Start both deals with the same roster (3 Forest,
  16 Gray Ogre, 1 Shared Roots), two Forests on the battlefield and Shared
  Roots in hand. Put the third Forest in hand in one deal and a Gray Ogre in
  hand in the other. Cast Shared Roots and let it resolve without finding a
  card. When the Forest is in hand, the engine shuffles and goes straight to
  priority. When it is in the library, the engine offers Select Forest and
  Decline. After taking Decline and yielding priority in both deals, the
  opponent's semantic observation differs only in decision and identity
  metadata. The public board is equal. A `ResolveChoice` row for the actual
  `Decline` alone exposes the hidden Forest. The search instruction in
  `managym/src/flow/resolution.rs` takes the same decline effects when
  `candidates.is_empty()` without dispatching an `Action`. Decide whether to
  record a public outcome for both executions at the rules boundary, including
  executions with zero dispatched actions.
- **A mutable `PassRun` and an entry-index cursor cannot partition the stream.**
  On an unchanged Main board, seat 0 passes and appends a run. Seat 1 can see
  that prefix at its decision. Its pass extends that same run, leaving the
  entry count unchanged. A slice from the pre-action count omits the new pass.
  Moving the cursor back by one repeats the prefix, and waiting to publish the
  run hides the first pass at the intervening decision. Decide whether to make
  cursors address a position inside the run and return only the newly visible
  descriptors, or change where runs split.

The previous implementation pass left only the plan in `fa587b135`. Native
capture, its readout, the invariance suite and the TLA census depend on these
two decisions. `ee375a617` independently fixed `PublicEventLog`. The regression
failed before the fix, then passed alongside the existing viewer-safety test.
The public API check matched `tests/public_api.json`.

## Direction

Replace ad-hoc per-decision history capture with a strictly **viewer-safe, exhaustive, consolidated public step stream** in `managym` (`ConsolidatedStep`), built across **3 clean PRs**:

- **PR 1 (`MTG-558`, this checkout):** Native Rust `ConsolidatedStep` stream (`board_before: PublicObservation` + `action: ConsolidatedPublicAction`), exhaustive 18 → 6 consolidation with zero dropped actions, adversarial invariance tests, TLA count & timing census, sibling `PublicEventLog` pass-leak fix, and `docs/belief-and-memory.md` Track 2 update. Strictly internal on `0.Y.x` (`tests/public_api.json` and `managym/__init__.pyi` stay unchanged; legacy `DecisionLog` stays untouched until `0.(Y+1).0` deletion).
- **PR 2 (follow-up Task):** Compressed memory space `Z_t: [B, K, D]` (`latent_plus_delta` primary, plus `none` / `delta` / `full → K` controls) in `OpponentHandPredictor` (Torch & MLX parity, whole-game BPTT), comparing checkpoint digest architectures (RMT-style `GameObjectAttention([Z; board_before; action])` with RATE `GRUCell` gate vs. factored `ObjectEncoder → GRU` vs. lightweight cross-attention) on held-out NLL and throughput.
- **PR 3 (follow-up Task):** Wire detached `Z_t: [B, K, D]` into `ActorCritic` (A/B testing **both** readouts: appending `Z` into `GameObjectAttention` self-attention vs. head-only cross-attention, keeping PPO 100% row-shuffled) + PUCT search leaf carry (`[leaves, K, D]`) + Elo benchmark.

## Core Design Invariants (PR 1)

Every entry in the stream is one `ConsolidatedStep`:

```rust
pub struct ConsolidatedStep {
    /// Public-only board observation captured at the FIRST (potentially
    /// trivial/skipped) decision of this consolidated group.
    pub board_before: PublicObservation,
    /// Completed public outcome of the whole group (exhaustive over all 18 Actions).
    pub action: ConsolidatedPublicAction,
}
```

Two hard requirements:
1. **First-decision board fidelity:** `board_before` is always captured at the time of the **FIRST** (potentially trivial/skipped) decision represented by the consolidated entry — preserving the exact open mana, stack, combat, life, and permanents that existed when the player acted or passed.
2. **Exhaustive 18 → 6 mapping (zero dropped actions):** Every engine `Action` variant (all 18 in `managym/src/agent/action.rs`), whether explicit, `skip_trivial`, `tick_priority` auto-pass, or `automatic_payment_action`, maps directly into one of 6 consolidated entries (aligned with `flow/decision_group`):
   - **`PlayLand`** ← `Action::PlayLand` (pre-play public board + land card ref)
   - **`CastOrActivate`** ← `CastSpell`, `ActivateAbility`, `ActivateCardAbility`, `Foretell`, `TurnFaceUp` **plus all cast/activation sub-steps** (`ChooseMode`, `ChooseTarget`, `TapForMana`, `WaterbendTap`, `PayCost`, `Decline` for optional/up-to). Staged on initiation (`board_before` captured at the first step), committed only once the spell/ability lands on the stack / completes (cancelled casts discard the staged entry and emit nothing). Records the spell/ability definition, modes, targets, and which mana sources tapped (so manual payment and `automatic_payment_action` emit identical entries).
   - **`DeclareAttackers`** ← all `Action::DeclareAttacker` in that declare-attackers step (same group boundary as `flow/decision_group`), recording `board_before` at the first attacker decision + full `(attacker → defender)` pairs (including empty attacks).
   - **`DeclareBlockers`** ← all `Action::DeclareBlocker` in that declare-blockers step (same group boundary as `flow/decision_group`), recording `board_before` at the first blocker decision + full `(blocker → attacker)` pairs (including empty blocks).
   - **`ResolveChoice`** ← one completed resolution decision group (`OpeningHands` keep/mulligan + private bottoming, `ScryCard` → `looked / to_bottom`, `Surveil` → `looked / to_gy` + binned cards, `SelectCard`, `LearnTakeLesson`, `LearnDiscard`, `ChooseTrigger`, standalone `PayCost` / `Decline` / `ChooseMode` / `ChooseTarget`). `board_before` captured at the first decision of that group; payload contains **strictly public outcomes** (never private card identities or internal click count).
   - **`PassRun`** ← **ALL `Action::PassPriority`** (chosen, `skip_trivial`, and `tick_priority` auto-passes!). Consecutive passes while the public board state (turn, permanents/tapped state, stack, combat, life, hand sizes, lands played) has not changed consolidate into **one `PassRun`** carrying `board_before` at the first pass + ordered `(step, actor)` descriptors. Splits naturally whenever a spell/trigger resolves, a player draws/untaps, or combat/board changes. This captures open-mana stack/combat declines, Main2 leave-up, End Step holds, and missed land drops (`lands_played == 0`) uniformly without synthetic special cases or dropped passes.

### Viewer-Safety by Construction

- **One shared seat-neutral stream per game (both seats).** Rebased to viewer perspective only when projecting an `ObservationBatch` for a viewer. No `viewer` argument on push, no `own_projection`, no clearing on hidden-world hypothesis.
- **`PublicObservation` (public-only snapshot):** Built from `Observation`'s public-zone projection with **both hands empty, libraries hidden, zero `ActionSpace` / legal actions, zero prompt kind/candidates, and zero private facts** (`known_hand` / remembered library omitted). Never inspects `space.actions.len()` or `skip_trivial`.
- **Unified pass path:** Explicit `Action::PassPriority`, `tick.rs` trivial single-action passes, and `tick_priority` auto-passes all route into the exact same `record_pass_priority(actor, step)` hook.
- **Exhaustive Rust `match`:** No wildcard `_ => {}` over `Action` in the consolidator, so adding a new `Action` variant fails compilation until mapped.

### Storage, Cursors, Clones, and Rollback

- **Persistent copy-on-write storage on `Game`:** `Arc`-chunked immutable log (`public_steps: PublicStepLog`), opt-in (`public_steps_enabled: bool`, default `false`) so disabled overhead is zero and `bench_steps` / `bench_search` digests do not move.
- **Clones & Rollback:** `rollback_snapshot()` preserves the log, staged group, and cursors. Default `Game::clone()` disables recording on the clone (zero search/MC overhead); an internal `fork_with_public_steps()` (or explicit flag) shares existing `Arc` chunks copy-on-write and appends only to the clone's branch without mutating the parent.
- **Dual per-viewer cursors on `Game`:**
  - `last_decision_cursor: [u32; 2]` — set to `pre_action_len` on committed published decision for viewer `v = game.decision_controller(action.player())` (exact disjoint partition for `latent_plus_delta`).
  - `last_exchange_cursor: [u32; 2]` — anchored at the start of the most recent exchange containing opponent activity (prevents consecutive-decision Main1 amnesia for stateless `delta`).
  - Non-chooser reads (`observation_for_player`) and rejected/stale commands never advance either cursor.
- **Internal Python surface (`0.Y.x` patch-clean):** Expose internal constructors/readouts ONLY via `setattr` on `managym._managym` (never `add_function` or `managym/__init__.pyi`, never `PUBLIC_MODULES`). Include a private helper to export a game's `ConsolidatedStep`s (or `[cursor..end)` slice) as viewer-rebased `ObservationBatch` + structured step metadata so PR 2 can plug straight in.

## Sibling Leak Fix & Docs (Also in PR 1)

- **`manabot/belief/deck_gameplay.py`:** Remove `PRIORITY_PASS_PRIORITY` from `_PUBLIC_ACTION_MAP` (keeping `EVENT_KINDS` indices intact for existing checkpoints) so `PublicEventLog` carries no `skip_trivial` timing leak, plus a regression test in `tests/belief/test_deck_hypothesis.py`.
- **`docs/belief-and-memory.md` (`### Track 2`):** Update Track 2 to reflect the 3-PR `ConsolidatedStep` + compressed `Z: [B, K, D]` plan (keeping §4's post-convergence API standardization note intact).

## What Stays Untouched in PR 1

- Legacy `DecisionLog` (`managym/src/agent/decision_memory.rs`), `MemoryStore`, `policy_history.rs`, and all published APIs in `tests/public_api.json` / `managym/__init__.pyi` stay untouched (deleted together at the `0.(Y+1).0` standardization cut).
- No neural model changes (`OpponentHandPredictor`, `ActorCritic`, `HandHead`) in PR 1 — those belong to PR 2 and PR 3.

## Passes

1. **Rust `PublicStepLog` + `PublicObservation` + 18 → 6 consolidator.** Implement `managym/src/agent/public_steps.rs`, wire `Game`, `tick.rs` / `flow/action.rs` / `flow/combat` / `flow/decision` commit points cleanly, add `rollback_snapshot()` and clone semantics + dual cursors, and expose internal `managym._managym` hooks via `setattr`.
2. **Adversarial invariance tests + TLA census.** Add Rust tests for hidden-hand invariance (castable instant vs. dead card, `skip_trivial` on/off), dispatch invariance (`skip_trivial` on vs. off), manual vs. auto-tapper invariance, private scry/mulligan-bottoming invariance, and rollback/clone isolation. Run a census on 40+ TLA games (`ur-lessons-vs-gw-allies` or TLA deck pack) reporting median/p90/p99/max `ConsolidatedStep` counts by kind (`PassRun`, `CastOrActivate`, `PlayLand`, `DeclareAttackers`, `DeclareBlockers`, `ResolveChoice`), serialized bytes, and Rust `public_snapshot` wall-clock overhead. Record the exact census findings in this plan.
3. **Track 2 docs + contract checks.** `ee375a617` completed the sibling `PublicEventLog` pass fix, regression, and its Track 2 note. Update the rest of `docs/belief-and-memory.md` after the native design review. Verify `uv run python scripts/public_api.py check` is clean and `tests/test_public_api_contract.py` + `tests/model/test_pinned_pilot.py` + `tests/belief/test_deck_hypothesis.py` pass with the rebuilt extension.

## Done When

- `CARGO_BUILD_JOBS=2 cargo nextest run --manifest-path managym/Cargo.toml --test-threads 2 public_steps` passes in debug, covering hidden-hand invariance, `skip_trivial` dispatch invariance, manual-vs-auto payment invariance, private-choice invariance, exhaustive 18→6 consolidation, and clone/rollback isolation.
- TLA census numbers (step counts by kind, bytes, Rust snapshot timing overhead) are measured and recorded in `scratch/plan.md`.
- `uv run python scripts/public_api.py check` passes with zero public API changes.
- `uv run python -m pytest tests/belief/test_deck_hypothesis.py tests/test_public_api_contract.py tests/model/test_pinned_pilot.py -q` passes after rebuilding the extension.
