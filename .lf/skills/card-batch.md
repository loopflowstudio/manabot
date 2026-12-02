---
requires: a card or mechanic cohort and the interactions it must support
produces: a slice-ordered implementation plan in `scratch/plan.md`
action_style: procedural
---
Plan the batch in `scratch/plan.md`. A cohort is how the engine's vocabulary
gaps surface: faithful card behavior, engine clarity, simplicity, elegance and
performance are all goals. Plan a unification slice in this cohort when it
extends a split rules vocabulary or edits a cramped owner, rather than leaving
two spellings.

1. Read the cohort, its interaction examples and the set ledger. Check each
   card against the native rules types (`managym/state/`) and catalog
   (`managym/cards/`), not the ledger's tags. Sort the batch into cards that
   compose from today's types, cards waiting on a small shared primitive, and
   cards waiting on an authority another Task owns. Mark the last group
   pending in the ledger with the missing authority; write no one-off
   shortcuts for them.
2. Design any new primitive cleanly on the first pass so later review does not
   have to rewrite it: small orthogonal pieces (selectors, conditions,
   triggers, effects, replacements) that compose—reshaping cramped existing
   types when needed—instead of specialized variants that fuse multiple axes
   for one card. Before choosing a representation for any new or reshaped
   shared mechanism, read how a peer engine solves the same rules problem,
   starting with the closest precedent:
   [Phase (`phase-rs/phase`)](https://github.com/phase-rs/phase)
   (Rust peer: `crates/engine/src/game/{casting,mana_payment,payment_transaction,layers,static_source_index,trigger_index,triggers,ledger,replacement}.rs`,
   `crates/engine/src/types/{mana,game_state_size}.rs`),
   [Forge](https://github.com/Card-Forge/forge) or
   [XMage](https://github.com/magefree/mage). Consult another engine only
   when the first leaves a rules or scaling question open. Identify rules edge
   cases, interactions and scaling traps that card text can miss. Examine
   module boundaries for a clearer division of ownership and primitives that
   compose. Design for Manabot's single-authority
   rules, RL and self-play throughput, fast exact search forks, compact inline
   `Game` and `ManaCost` layouts, low decision branching under `skip_trivial`,
   and learnable append-only v11 observations. Adopt a pattern only after
   you can explain why it fits those priorities. Give each changed shared
   mechanism one design note under a `## Shared mechanisms` section of
   `scratch/plan.md`, outside the slice summaries: the engine source or
   regression test it cites, why you adopt or diverge, the directed Rust
   test that covers it and the workload it changes (skip parser, IR or storage
   rewrites). State direct Comprehensive Rules ownership and
   wire/observation shapes up front.
3. Cut the buildable cards into mechanism-ordered slices sized for roughly
   30–50 minutes of implementation each (one shared primitive with every card
   in the batch it unlocks, or 10–30 cards that already compose). Avoid tiny
   one-card slices (unless one card alone exercises a new primitive) and avoid
   oversized multi-primitive slices that saturate context. List the slices in
   build order, riskiest primitive first.
4. Read the cited engine's regression and edge-case tests for each mechanism.
   Turn relevant cases into planned directed Rust tests using managym's
   fixtures and record the source scenario and expected rules outcome in that
   mechanism's design note. Give each slice the
   [card test roots](../../managym/cards/tests/cards/README.md) for its changed
   set files, any focused engine or state test filters, the interactions that
   show its cards working together,
   and any native, Python, LLM-text or learning-token surfaces it changes.
   Preserve complete offers, replay and fork identity, viewer privacy and
   frozen input versions.
   Name the large-board shapes that could make the new cards expensive so
   `card-perf` runs them as
   [stress states](../../docs/development.md#stress-states): one line each
   under a `## Stress shapes` section of `scratch/plan.md`, outside the slice
   summaries (the cards, the decision or step it reaches, and the dimension
   that grows: copies or distinct choices). A mechanism note's workload points
   at its line.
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
