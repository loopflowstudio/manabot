
## Molt Tender (DFT 3) design notes
- Graveyard exile is paid by count in the pure planner (`CostBudget.graveyard`, `Obligation::Exile(n)`); `ManaActivation.graveyard_exile` from `mana_graveyard_exile()` (one unrestricted exile cost only; restricted predicates stay stack abilities).
- Never auto-tapped (`mana_tap_needs_decision`). Graveyard budget is 0 when payment is coupled or delving (no double-spend).
- Execution: `complete_mana_upfront` queues a SelectCards exile; no new Decision field.
- Tests: priority activation is `activate(.., 1)` with `allow_priority_floats`; then `select_card`. 5/5 molt_tender pass.
