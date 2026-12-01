# Ship-review decisions (2026-12-01)

## Verbatim reply from Jack Heart

> (1) `scratch/ship-review.html` § f1: Pre-delivery gaps on PR #670 (quiet-move Aura panic, 3 missing LLM decision labels, 28 missing Scryfall snapshots): Fix here (2) `scratch/ship-review.html` § f2: Migrate activation-cost flag bag and fused or-pay costs onto PaymentCost (F15): Fix here (3) `scratch/ship-review.html` § f3: Unify remaining duplicate rules vocabularies (value/layer algebras, cast-free verbs, EachPlayer* & distinct-search): Fix here (4) `scratch/ship-review.html` § f4: Open keywords as one list (Keyword::FACT_KEYWORDS) & pre-existing bench_states self-test drift: Fix here (5) `scratch/ship-review.html` § f5: Forge/XMage prior-art check & cosmetic ChooseEntryValue rename: Drop

## Reading

- **Build more** on this Task (`MTG-543`) before delivery; file no follow-up Tasks.
- **Fix here:** `f1` (pre-delivery PR #670 gaps), `f2` (F15 activation-cost flag bag & fused or-pay migration onto `PaymentCost`), `f3` (remaining duplicate rules vocabularies: value/layer algebras, cast-free verbs, `EachPlayer*`, `SearchDistinctNames{OpponentSplits}`), and `f4` (`Keyword::FACT_KEYWORDS` list & pre-existing `bench_states` self-test drift).
- **Drop:** `f5` (Forge/XMage prior-art check & cosmetic `ChooseEntryValue` rename).
- **Unanswered questions (`q1`, `q2`):** Yuriko's `AloneAtDefender` vs. planeswalker attackers and whether `managym.Keywords.split_second` stays on the Python stub were not selected in this reply; keep their current defaults unless directed otherwise, and surface again at the next `ship-review`.
