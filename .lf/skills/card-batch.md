---
requires: a card or mechanic cohort and the interactions it must support
produces: a slice-ordered implementation plan in `.lf/scratch/plan.md`
action_style: procedural
---
Plan the cohort in `.lf/scratch/plan.md` so every card is CR-faithful, composes from orthogonal engine primitives, and is tested against the edge cases other engines already hit.

1. **Audit against real engine types, not ledger tags.** Check each card against `managym/state/` and `managym/cards/`: cards that compose today, cards needing one shared primitive, and cards waiting on another Task's authority (mark those pending in the set ledger; never shortcut). Plan a unification slice whenever the cohort extends a split vocabulary or cramped owner.
2. **Learn from engines that already hit the hard cases.** Phase, Forge, and XMage have built most mechanics, and their tests record the interactions that broke them — sticking points a reading of Oracle text misses. Read their implementations for rule ownership and scaling, and **their tests for the scenarios our batch cards and mechanics must get right**:
   - [Phase](https://github.com/phase-rs/phase) — `crates/engine/src/game/{casting,mana_payment,payment_transaction,layers,static_source_index,trigger_index,triggers,ledger,replacement}.rs`, `crates/engine/src/types/{mana,game_state_size}.rs` (plus engine tests)
   - [Forge](https://github.com/Card-Forge/forge) — `forge-game/src/main/java/forge/game/{trigger,replacement,staticability,cost,combat}/`, `forge-gui/res/cardsfolder/`, `forge-gui-desktop/src/test/java/forge/`
   - [XMage](https://github.com/magefree/mage) — `Mage/src/main/java/mage/abilities/keyword/`, `Mage.Sets/src/mage/cards/`, `Mage.Tests/src/test/java/org/mage/test/cards/`
   Judge fit for managym by self-play speed, fast exact forks, compact state, complete offers under `skip_trivial`, and append-only v11 observations (skip parser/IR rewrites). Under `## Shared mechanisms`, write one note per new or reshaped mechanism citing each engine's implementation and tests (or "no precedent"), the CR rule, single owner, managym choice, and the test scenarios our Rust fixtures will reproduce. For batch cards built from existing primitives, note their non-trivial XMage/Forge test scenarios in their slice.
3. **Slice riskiest primitive first.** Cut coherent slices (one primitive + unlocked cards, or 10–30 composing cards), naming [card test roots](../../managym/cards/tests/cards/README.md), focused `cargo test` filters, deleted symbols, and [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks) on the final slice. Under `## Stress shapes` (for `card-perf`), list any board that can grow copies or choices (cards, step, growth axis).
4. **Never trade rules accuracy for convenience.** Keep offers complete, replay/fork identity intact, viewer privacy strict, and frozen inputs untouched. Ask a person before breaking `scripts/pinned_pilot.py`, public API, or `scripts/engine_budget.py`.
