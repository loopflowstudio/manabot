# MTG-589 assumptions and questions

Reversible defaults taken headless (2026-12-01); each is a numbered choice in `scratch/plan.md`.

1. Ledger statuses reduced to `tested`/`needs`/`out-of-scope`; open bugs read from `#[ignore = "MTG-<n>: …"]` (plan choice 1; concept review Q4 → a).
2. Copy-spell fold: new `Effect::CopySpell` for new cards and fold `CopyTriggeringSpellForEach` with a token rename; `CopyTriggeringObject` stays (choice 6; Q1 → a). **Hard to undo once checkpoints train on the renamed token — surface at ship-review.**
3. Spell copies clear mana only, keep life and sacrifices (choice 7; Q3).
4. Follow-on grouping lives in coverage Wave memory plus PR body (choice 9; Q2 → b).
5. `Redirect::OwnerLibraryShuffled` folds into `OwnerLibrary { end }` with a rename entry; alternative is a separate `OwnerLibraryTop` (choice 8).
6. Full-card fidelity gate, `701.12a #1` stays `needs`, first non-promo English printings (`/tmp/mtg589-debut-printings.json`) — carried from kickoff.
