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
- (realign 3) Policies always retain a checksum companion; Etude locator kept as provenance. Alternative: locator-only when "durable" — Etude 0.5.1 cannot tell.
- (realign 4, fourth review) Record directory becomes `out/runs/<RunRecord.id>/_training/` (verbatim address, reserved leaf) — replaces the `<experiment>/<run>` form, which collided for compact vs qualified addresses. Irreversible once readers use it.
- (realign 4) Drop the derived `continuation.run`; lineage is Etude's source key plus the archived save until Etude carries the exact parent address.
- (realign 4) Remote fetch of a record is documented as eventually consistent; consistent publication is an Etude Task. Alternative passed over: a manabot reader that waits for inputs.
- (realign 5, fifth review) Retry loads the run's retained warm-start policy; a different policy at the recipe path is refused (alternative: silently ignore it). A replacement warm start takes a new run address.
- (realign 5) Learning objective fixed across retries and continuations; documented beside `etude continue` (alternative: define an objective transition with inherited Adam — new capability).
- (implement 8) A missing or damaged retained policy fails admission with the expected SHA-256, even when the recipe path has a matching copy. The committed attempt is the authority for retries.
- (realign 6, sixth review) First admission fixes model/observation/objective/inputs before the first save; target and execution settings stay per attempt. Alternative: compare whole attempt (rejects batch-size/export changes).
- (realign 6) Save header carries admitted input references for continued children; pre-pass saves fall back to recipe-path admission. Irreversible once saves are written with the fields.
- (implement 9) Bind the header's `inputs` to `Counts.inputs_sha256`, using the existing counts digest check. Save references cover retained policies and the sampled roster. The retry compares a fixed match with the first attempt's inlined match.
- (realign 7, seventh review) One `AdmittedSetup` (deck input fixed-or-sampled, policy input contract, behavior) in first attempt and save header, compared at startup on retry, restore and child admission. Alternative: whole-attempt comparison (rejects target/batch-size changes). Irreversible once saves carry it.
- (realign 7) A child whose pointer is missing after committing an inherited start refuses and names its archived save; alternative passed over: auto-rewind to archive (could discard later child work).
- (implement 10) The fixed match lives in `inputs.decks`, where a sampled run records its roster reference. Recreating a fixed run uses that value as `SelfPlay.match`. Portable saves retain the existing counts readings and buffer header for compatibility.
- (realign 8, eighth review) Missing pointer with surviving save/milestone refuses, naming the save; Etude's pointer stays authority. Alternative passed over: pick newest folder (may select an uncommitted save).
- (realign 8) Child verifies inherited digest until it writes its own save; saves record their producing run. Alternative: require inherited digest for every save at that update (discards planned-stop recovery).
- (realign 8) Collection settings join `AdmittedSetup`; quota/target per attempt. Irreversible once saves carry it.
- (realign 8) New saves carry the policy input contract only in the setup; old Counts.readings/buffers decoded for legacy saves only.
- (implement 11) Keep the deck source in `inputs.decks`, with the four collector settings in `inputs.collection`. The presence of collection admission identifies saves with one policy input contract.
- (realign 9, ninth review) Stopped the loop after pass 11 and filed the remaining admission gaps as MTG-650 rather than a twelfth pass; reviews kept finding new operator-manipulated recovery cases without converging.
- (compress) Keep the record format and recovery decisions from pass 11. Policy construction receives a copy of the settings with the staged paths. The attempt retains the original settings and portable input references.
- (ship-review implementation) Use the existing release preflight test suite for removal deadlines. Label the shared object-attention call only during a profiling sample so ordinary training and replay timings keep their existing call paths.
- (compress) Check the default collection row limit and decision schedule in the emitted run record. That fixture exercises both fields through the training entry point.

## Headless ship-review (2026-12-02)

- Kept the admitted record and the 0.4.0 cutoff. The preceding pass covered the deadline, profiler and shared header, and QA reproduced the run from its record. Kept the existing Etude pointer authority and the interim stabilizer receipt.
- MTG-650 already owns the remaining Manabot admission gaps. Filed Etude 86f7ee for the related handoff, publication and retention work. Filed MTG-667 for the 0.4.0 migration and MTG-668 for the other training loops. The snapshot portability idea and pre-existing profiler capture cleanup can wait.
- Delivery owns the Academy History recheck. The same browser scenario failed on the PR base at a different assertion. The PR's only Rust hunk is a comment, and paired Engine Budget samples preserve the full native workloads and digests.
