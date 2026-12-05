MTG-712 — the FIN 2 structured-choices plan (48 cards, 7 shared mechanisms, 4 stress shapes, 9 slices) lives in [`scratch/plan.md`](../../scratch/plan.md).

## Review targets

1. **Unify `Decision::SelectCards` library-look visibility across v11 `effect_execution`, Scene `choices`, and Academy `decision_context`, and cover Choco stage-2 privacy under `determinize`:** Add `Decision::library_look(&self) -> Option<LibraryLook>` and route `library_inspection`, `publicly_revealed`, `managym/src/agent/effect_execution.rs:2002`, `managym/src/scene/choices.rs:1228`, and `managym/src/decision_context.rs:753` through it. Test Choco stage 2 (`"inspected"`, Scene `inspected_cards`, `"private_inspection"`, stage-2 `determinize` privacy) and Memories Returning picks 1 and 3 (`"inspected"`, Scene `inspected_cards`, public revealed-pool prompt — never `"Only you have seen them"`).
2. **Test `EffectContext::counter_tax_x` against a live board for Swallowed by Leviathan:** Extend `managym/src/agent/heuristic/tests.rs` to score/choose `Swallowed by Leviathan` against an opponent's spell across varying graveyard counts (e.g., 0 vs 3 cards with 2 opponent mana).
3. **Guard Gilgamesh's zero-Samurai reflexive choice** with `If(Samurai >= 1, …)` and test that no decision is offered.

Next pass (10) delivers all three; then `verify_plan.py run --base 7282483cfb` and card-perf for stress shapes 2–4.

## Deferred findings

See `## Deferred findings` in [`scratch/plan.md`](../../scratch/plan.md) and `.lf/scratch/concept-review.page.html` (`Condition::TargetDealtDamageThisTurn` pilot break, `CoinFlipped` presentation line, `EachPlayerChooses.per_chooser`, `RemoveCounters.chosen` >1 overload, `CastPermissionData` duration enum, pre-existing modal target audit, speculative notes).
