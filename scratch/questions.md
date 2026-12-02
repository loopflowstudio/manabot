# MTG-629 open choices (realign 2026-12-01)

- Old in-flight runs without a saved learning record refuse resume (alternative: infer logit_z_loss=0). Reversible.
- learner_digest changes with explicit dumps; treated as a new evidence version.
- RunSettings/SelfPlayRecipe keep exclude_if so Etude resume_conflicts accepts old declarations.
- Run record path layout (out/config.json, out/attempts/<start_update>.json, out/inputs/...) becomes a contract once shipped — hard to undo.
- Use the Etude run address to scope `config.json` to one run. A continued child writes its own config after admission, since it can change settings and starts with a copy of the parent's output.
- Keep the newest attempt at the top level of its starting-update file and earlier entries in `prior_attempts`. Two attempts can start from the same save if the first makes no progress.
- Keep a local companion when old checkpoint metadata supplies only a bare run name without its experiment. That name cannot identify the source from a different experiment's output.
