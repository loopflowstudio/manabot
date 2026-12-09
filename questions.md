
## Molt Tender (DFT 3) design notes
- Graveyard exile is paid by count in the pure planner (`CostBudget.graveyard`, `Obligation::Exile(n)`); `ManaActivation.graveyard_exile` from `mana_graveyard_exile()` (one unrestricted exile cost only; restricted predicates stay stack abilities).
- Never auto-tapped (`mana_tap_needs_decision`). Graveyard budget is 0 when payment is coupled or delving (no double-spend).
- Execution: `complete_mana_upfront` queues a SelectCards exile; no new Decision field.
- Tests: priority activation is `activate(.., 1)` with `allow_priority_floats`; then `select_card`. 5/5 molt_tender pass.

## Pass 22 notes
- Molt Tender projection: cost is the shared PaymentCost::ExileFromGraveyard, already projected by ability_description/decision_context/scene; observability+catalog suites pass, no new test.
- Ledger test refs must be top-level `fn` in dft.rs (ledger_guard); witnesses moved there.
- tests/model/test_record_coverage.py[76] fails: game 77 (decks have no DFT cards) Repulsor Blast (msh Teamwork) -> "empty non-terminal action space: LookAndSelect" after ChooseTarget. Not in this cohort; likely pre-existing msh bug exposed by pool deal shift. Needs a bug Task.
- Local clippy 1.98 flags managym-state lints in untouched lines; defer to CI.
- Open: Slice 7 dft_third.rs bench_states cohort, refresh_academy_fixtures only if hash/rules changed (not), final CI.

## Pass 24 notes
- Molt Tender + Delve: planner zeroes the graveyard-exile budget whenever delve help is present (mana.rs ~4012), so a Tender is never used together with delve. Sound but incomplete: two graveyard cards (one delve, one Tender) can't cast a {1}{G} spell under Teval. Test (d) asserts only the no-double-spend half. Completeness gap = low-value, unfiled (no real card pair outside Teval).

## Pass 35 notes
- `CardPredicate.any_counter` (Bulwark Ox "with counters on them") grew `Effect` past 904 B; ceiling raised to 912 in flow/game.rs rather than renaming serialized `no_counters` into a tri-state (would change token/program serialization). Revisit if the ceiling is hit again.
- `CombatState.attacked: Vec<ObjectId>` backs `Condition::AttackedThisCombat` (combat-scoped, survives removal from combat).
