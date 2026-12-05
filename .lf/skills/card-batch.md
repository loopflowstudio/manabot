---
requires: a card or mechanic cohort and the interactions it must support
produces: a slice-ordered implementation plan in `.lf/scratch/plan.md`
action_style: procedural
---
Plan the card cohort in `.lf/scratch/plan.md` as faithful cards built on orthogonal engine primitives.

1. **Audit against engine types, not ledger tags.** Check each card against `managym/state/` and `managym/cards/`. Sort into: cards that compose today, cards needing one small shared primitive, and cards waiting on another Task's authority (mark those pending in the set ledger with the missing authority; write no shortcuts). Plan a unification slice whenever the cohort extends a split vocabulary or cramped owner.
2. **Check prior art before inventing types.** For each new or reshaped shared mechanism, name the Comprehensive Rule, its single owner, and its wire/observation shapes. Inspect how all three engines handle the mechanic first:
   - [Phase](https://github.com/phase-rs/phase) — `crates/engine/src/game/{casting,mana_payment,payment_transaction,layers,static_source_index,trigger_index,triggers,ledger,replacement}.rs`, `crates/engine/src/types/{mana,game_state_size}.rs`
   - [Forge](https://github.com/Card-Forge/forge) — `forge-game/src/main/java/forge/game/{trigger,replacement,staticability,cost,combat}/`, `forge-gui/res/cardsfolder/`, `forge-gui-desktop/src/test/java/forge/`
   - [XMage](https://github.com/magefree/mage) — `Mage/src/main/java/mage/abilities/keyword/`, `Mage.Sets/src/mage/cards/`, `Mage.Tests/src/test/java/org/mage/test/cards/`
   Judge fit for managym by self-play throughput, fast exact forks, compact `Game`/`ManaCost`, complete offers under `skip_trivial`, catalog-keyed IDs, and append-only v11 observations (skip parser/IR/storage rewrites). Under `## Shared mechanisms`, write one note per mechanism citing each engine (or "no precedent"), the managym choice, affected workload, and the directed Rust interaction test.
3. **Cut slices of 30–50 minutes, riskiest primitive first.** One shared primitive plus the batch cards it unlocks, or 10–30 cards that already compose. Skip one-card slices unless one card exercises a new primitive.
4. **Name checks, deletions, and stress boards up front.** For each slice list its [card test roots](../../managym/cards/tests/cards/README.md), focused `cargo test` filters, key multi-card interactions, changed wire/observation/token surfaces, and obsolete symbols it deletes. Include [card-batch handoff checks](../../docs/development.md#card-batch-handoff-checks) in the final slice. Under `## Stress shapes` (kept outside slice summaries for `card-perf`), add one line per potentially expensive board naming cards, step reached, and what grows (copies or choices); link affected mechanism notes to it.
5. **Never sacrifice rules accuracy.** Keep offers complete, replay/fork identity intact, viewer privacy strict, and frozen input versions untouched. Pause for a person before breaking `scripts/pinned_pilot.py`, public API, or `scripts/engine_budget.py`.
