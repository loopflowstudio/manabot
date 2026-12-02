# MTG-629 open choices (realign 2026-12-01)

- Old in-flight runs without a saved learning record refuse resume (alternative: infer logit_z_loss=0). Reversible.
- learner_digest changes with explicit dumps; treated as a new evidence version.
- RunSettings/SelfPlayRecipe keep exclude_if so Etude resume_conflicts accepts old declarations.
- Run record path layout (out/config.json, out/attempts/<start_update>.json, out/inputs/...) becomes a contract once shipped — hard to undo.
- Use the Etude run address to scope `config.json` to one run. A continued child writes its own config after admission, since it can change settings and starts with a copy of the parent's output.
