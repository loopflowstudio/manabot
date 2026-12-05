---
requires: a card or mechanic cohort and the interactions it must support
produces: a slice-ordered implementation plan in `scratch/plan.md`
action_style: procedural
---
Plan the batch in `scratch/plan.md`. Each cohort tests the engine's vocabulary.
Aim for faithful cards and a clear, simple, elegant, performant engine. Plan a
unification slice whenever the cohort extends a split vocabulary or edits a
cramped owner.

1. Read the cohort and its interaction examples. For work on a target list, run
   the [coverage report](../../managym/cards/tests/cards/README.md#coverage)
   with `--missing`, as in this Hobbit example.
   `uv run python scripts/cards/coverage.py report --set hob --missing`.
   The report prints the full card judgment. Use its Oracle ID when editing
   or removing the row in `.lf/wave/coverage/review.jsonl`. Review identities
   with blank cohorts before assigning them to a batch. Check each card against
   the native rules types (`managym/state/`) and catalog (`managym/cards/`).
   Group cards that compose from today's types, cards that need a small shared primitive, and
   cards that need an authority another Task owns. Record the missing authority
   and owning Task in the plan, and add any new rules judgment to the review row.
2. For each new or reshaped shared mechanism, name the Comprehensive Rule,
   its single engine owner, and its wire and observation shapes. Compose selectors, conditions,
   triggers, effects and replacements independently. Reshape an existing type
   when it forces a card to combine unrelated rules in one variant.

   Before choosing a representation, inspect the closest implementation and
   regression tests in all three engines.

   - [Phase](https://github.com/phase-rs/phase) — `crates/engine/src/game/{casting,mana_payment,payment_transaction,layers,static_source_index,trigger_index,triggers,ledger,replacement}.rs`
     and `crates/engine/src/types/{mana,game_state_size}.rs`.
   - [Forge](https://github.com/Card-Forge/forge) — `forge-game/src/main/java/forge/game/{trigger,replacement,staticability,cost,combat}/`,
     the card's script under `forge-gui/res/cardsfolder/`, and simulation tests
     under `forge-gui-desktop/src/test/java/forge/`.
   - [XMage](https://github.com/magefree/mage) — the keyword under `Mage/src/main/java/mage/abilities/keyword/`, the
     card under `Mage.Sets/src/mage/cards/`, and its tests under
     `Mage.Tests/src/test/java/org/mage/test/cards/`.

   Look for missed interactions, scaling costs and clearer rule ownership.
   Judge fit by RL and self-play throughput,
   fast exact search forks, compact inline `Game` and `ManaCost`, complete
   sequential offers with low branching under `skip_trivial`, catalog-keyed identities and
   learnable append-only v11 observations. Skip parser, IR and storage rewrites.

   Under `## Shared mechanisms`, give each mechanism one note. For each
   engine, cite a source or regression, or record that you found no precedent.
   Explain the choice for managym, identify the affected workload and name the
   directed Rust test, its source scenario and the expected rules outcome.
3. Cut the buildable cards into mechanism-ordered slices sized for roughly
   30–50 minutes of implementation each (one shared primitive with every card
   in the batch it unlocks, or 10–30 cards that already compose). Avoid tiny
   one-card slices (unless one card alone exercises a new primitive) and avoid
   oversized multi-primitive slices that saturate context. List the slices in
   build order, riskiest primitive first.
4. For each slice, search XMage and Forge tests by card and mechanic. For each
   relevant edge case, cite the upstream test and name the existing or planned
   Rust test that checks its outcome. Include cross-card interactions. List the
   [card test roots](../../managym/cards/tests/cards/README.md), focused engine
   or state filters and changed native, Python, LLM-text or learning-token surfaces.
   Preserve complete offers, replay and fork identity, viewer privacy and
   frozen input versions.
   Under `## Stress shapes`, give each potentially expensive board one line
   for `card-perf` naming the cards, the decision or step reached, and what
   grows (copies or distinct choices). Link any affected mechanism's note to that
   line. Keep both sections outside slice summaries.
   Identify cache ownership and the work that grows with board size. Include
   the [handoff checks](../../docs/development.md#card-batch-handoff-checks)
   in the final slice.
5. List obsolete symbols each slice deletes (no invented deletion for a pure
   addition) and record the author's synergies and interaction checks in
   `scratch/plan.md`. Card authors don't choose experiment decks or launch
   training; known bugs stay scoped defects, not support gates.

Run again on an existing plan, keep finished slices and change only what the
code now contradicts. A cross-Task handoff names a committed revision and
paths, never just a path in another checkout.
