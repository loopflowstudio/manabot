# MTG-629 open choices (realign 2026-12-01)

- Old in-flight runs without a saved learning record refuse resume (alternative: infer logit_z_loss=0). Reversible.
- learner_digest changes with explicit dumps; treated as a new evidence version.
- RunSettings/SelfPlayRecipe keep exclude_if so Etude resume_conflicts accepts old declarations.
- Run record path layout (out/config.json, out/attempts/<start_update>.json, out/inputs/...) becomes a contract once shipped — hard to undo.
- Use the Etude run address to scope `config.json` to one run. A continued child writes its own config after admission, since it can change settings and starts with a copy of the parent's output.
- Keep the newest attempt at the top level of its starting-update file and earlier entries in `prior_attempts`. Two attempts can start from the same save if the first makes no progress.
- Keep a local companion when old checkpoint metadata supplies only a bare run name without its experiment. That name cannot identify the source from a different experiment's output.
- (realign, post-implementation review) Each attempt file carries the full resolved settings, not a diff or override list. Policies use the Etude input artifact locator when it resolves to the admitted bytes, else a checksum companion. Caller-supplied snapshot inputs are recorded as requirements + provenance only.
- With implicit `track()` clocks, log the initial coordinates once to declare the axes without moving the step. Keep `reward` beside `settings` so the latter can still be read as `SelfPlay`.
- Etude 0.5.1 workers expose input paths without their launch descriptors. Use the producer's exact raw or EMA key and an `Input` record when the local Etude track can verify its bytes. Use a companion when the source is elsewhere or cannot be verified.
- Docs cite the interim l4_depth_stabilizers receipt (12d3f9acb); the brief's +9.4/56.3% figures have no receipt in the repo.
- (realign 2, second review) Retain a continued child's inherited save once under `out/inputs/state-<sha256>/`; ordinary retries keep Etude's rolling retention. Alternative: retain every resumed boundary. Path form joins the irreversible layout choice.
- `config.json` becomes a view of the earliest committed attempt for the run address, written after it.
- (realign 3, third review) Record paths become `out/runs/<experiment>/<run>/{config.json,attempts/}`; inputs stay shared at `out/inputs/`. Alternative: clear inherited files at start or check owners at fetch. Irreversible once readers use it — flagged for ship-review.
- Pass 6 uses the declaration's experiment and run name even for compact Etude addresses. A variable-depth path such as `runs/local/config.json` would conflict with a run named `local/config.json`.
- (realign 3) Policies always retain a checksum companion; Etude locator kept as provenance. Alternative: locator-only when "durable" — Etude 0.5.1 cannot tell.
