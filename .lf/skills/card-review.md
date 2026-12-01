---
extends: concept-review
---
## Card coverage

Record every finding with narrowest reproductions and file/symbol targets on
`scratch/concept-review.html` so `realign` can plan one batched fix pass.

1. **Outward contracts and rules.** Check new or changed rules types, wire/JSON
   fields, v11 observation columns, learning tokens, Commands, offer shapes and
   Academy prompts against the Comprehensive Rules. Flag broken replay/forks,
   missing stale rejection, viewer-privacy leaks, silent choice truncation or
   frozen input-version drift. When payment changed, verify competing legal
   spends (auto spends the most restricted applicable pooled mana first, manual
   keeps meaningful choices, receipt separates committed contributions from
   floating mana).
2. **Inward composability.** Trace at least two cards through each new or
   changed mechanism. Flag card-specific engine dispatch, duplicated rules
   state, adapters, fused multi-axis variants and surviving obsolete
   predecessors. Every new variant should let the next 20 cards of its kind be
   card-file edits, not new engine code.
3. **Prior art in other MTG engines.** When adding or reshaping a shared
   mechanism, inspect how [Phase (`phase-rs/phase`)](https://github.com/phase-rs/phase)
   — Rust peer (`crates/engine/src/game/{casting,mana_payment,payment_transaction,layers,static_source_index,trigger_index,triggers,ledger,replacement}.rs`,
   `crates/engine/src/types/{mana,game_state_size}.rs`) — as well as
   [Forge](https://github.com/Card-Forge/forge) and
   [XMage](https://github.com/magefree/mage) solve the same rules problem.
   Look for rules edge cases, interactions and scaling traps that card text
   can miss. Check whether a clearer split of module responsibilities would
   make primitives easier to compose and give each rule a single authority.
   Require each borrowed pattern to fit Manabot's RL and self-play throughput,
   fast exact search forks, compact inline `Game` and `ManaCost` layouts,
   complete sequential offers with low branching under `skip_trivial`, and
   learnable append-only v11 observations (skip parser, IR or storage rewrites).
   Read the other engines' regression and edge-case tests for missed
   interactions. Cite the source scenario and describe the expected rules
   outcome for a directed test using managym's Rust fixtures.
4. **Simplification and deletion.** Check the branch diff for duplicated
   helpers, dead code, unnecessary indirection, leftover scaffolding and stale
   tests, listing the deepest obsolete owner first.
5. **Workspace cross-consumer checks.** Compile and run affected debug Rust
   tests (`conformance_tests`, `rules_tests`, `scenario_tests` and touched card
   suites), plus `tests/model/test_pinned_pilot.py`, LLM-text observation
   coverage, Academy fixture/schema parity and `tests/public_api.json` when
   those surfaces changed. Skip full games and training checks.
