# Questions (MTG-614)

- Concept review f1 (headless, recommended taken): single `TriggerRule` view instead of the
  earlier plan's `trigger_mode_rule` + `pending_raw_effects` + per-reader `if inline`. Reversible.
- f5: wrong catalog join for inherited triggers past ability 0 is left for its own Task; Koh is
  the only `Inherit` card and it is in the TLA pools.
- Should a broken engine invariant in one game end a training run (release build has no
  placement assert)? Not decided.
- Box the captured intervening condition so an uncommon predicate adds only
  one pointer to each ordinary trigger record. Serialization uses the same
  condition shape.
- Keep the Wardens scenario with Koh's TLA tests to reuse its inheritance
  setup. The rules test uses a granted targeted ability whose condition can
  fail through an ordinary battlefield change.
- Review f1 (headless, safe call taken): wrap the intervening condition into the
  projected program for inline carriers only, keeping printed observations equal to
  `main`. Alternative: wrap every projected trigger. Reversible.
- Review f1 at e0436d90c reverses the pass-3 call: project the "if" on printed catalog-miss
  triggers too (Face Yourself), declaring a pinned-pilot break if needed. Taken for pass 4.
  Alternative: keep printed equal to `main`, fix the README sentence.
- Keep explicit target clauses at the top level of the placed program.
  The catalog uses that shape after selecting a mode. Conditional branches
  with their own targets use a reflexive trigger when the rules call for one.
- Keep showing partially chosen modes in trigger descriptions. Placement and
  the projected program use the whole rule until the choice is final.
- Ship review filed inherited slot and event provenance, typed modal programs,
  and condition projection in MTG-625. MTG-413 already tracks native panic
  recovery. Use the Fire Nation Engineer target wording as a witness for MTG-604.
