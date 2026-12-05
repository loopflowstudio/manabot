# Evaluation agent guide

### Etude card evaluation

If the diff verifier selects Etude evaluation tests, add `--extra evaluation`
to the locked development sync so those tests have DuckDB.

Etude page builds reload repository neighbours, including imported helpers.
Tests that build pages and retain module-level references must restore saved
`sys.modules` entries and remove neighbours first imported during the build,
while keeping new dependency imports (including Torch lazy registrations).

Etude lists a file in its experiment pages if it defines `training_jobs`,
`eval_jobs` or `report`. Standalone benchmark CLIs use `render_report` for
their offline report renderer.

Etude discovers experiment files with `runpy`; pass evaluation callbacks from
their canonical importable module, not the discovery file's `<run_path>`
namespace or a `python -m` invocation's `__main__`. Exercise discovery with
`etude.controller.declarations.read_experiment` in runner tests, or
`etude.controller.declarations.read_training_jobs` for a file's `training_jobs()`.
Local evaluation must supply `ETUDE_OUTPUT_DIR` when its callback writes replay
evidence; create the directory before starting local evaluation because Etude
writes progress there before calling the experiment. Launched jobs receive it
automatically. Local evaluation and reporting also read the default tracking
directory alongside `--source`. Set `ETUDE_TRACK_DIR` to a study-specific
directory for both commands when smoke and full tournaments share a name.
Etude imports evaluation callbacks by module and qualified name, including local
runs. Use an importable top-level synchronous `def play(match)` or
`def play_batch(matches, emit)`. When seating explicit matches with
`evaluating(Environment, matches=...)`, give each checkpoint an outside address
or a fully specified policy reference. For an unseeded policy, pass `seed=None`
explicitly along with its role. In a benchmark, a fixed checkpoint pair plays
its seating once with the declared game count. A `CheckpointSlot` applies its
seating to every supplied checkpoint and divides the game count across seed
pairs at each point. With `seeds="every"` and one fixed opponent, set `games`
from all of the job and role's lines in `ExperimentState.lines` to give each
held checkpoint one game, even when selecting checkpoints from only some of
those lines. Etude requires unique seating names within a benchmark.
To pool fixed pairs in a report, reuse the per-deal names across benchmarks
and select those names with `Matches(seating=...)`. When tournaments request
the same pending matches, Etude assigns them to the first declaration and
writes a tournament record only when there is work for it. Declare the primary
comparison first. Etude reports credit the stored result to each declared
schedule holding the match in the same environment, even without a tournament
record for that schedule.
When an offline fixture writes a tournament for another experiment's report
to include, pass its name as `evaluating(..., run=tournament.name)`. Etude
0.5.1 recognizes a plain tournament name or the launcher's hyphenated suffix.
It resolves included tournaments by name across experiments. A report that
selects the same name from several sources should name the omitted sources.
Etude 0.5.1 treats an empty `Include.jobs` as every training job in the
experiment. List the evaluated jobs explicitly for an archive-only source
so its checkpoints can place heuristic points without pulling in other jobs.
In fixtures for this filter, set `ETUDE_JOB_NAME` on the training declarations
to populate the same `job_name` field as the launcher.

Each worker owns checkpoint loading and residency through
`manabot.eval.agents.PolicyCache`. Automatic `manabot.eval.batch_play.play_deals`
groups matches by device after checking whether MLX can score their seated
checkpoints.

`managym.policy.encode_policy_observations` widens the action axis for
full-offer consumers, even when given `first-legal`. For checkpoint-prefix
parity, encode roots with `managym.encode_observation_batch` and keep the same
fixed layout and overflow mode in the vector rollouts. Slot-loaded vectors
can read native frames without a vector-wide reset via
`semantic_decision_frames_json`.

`eval.agent_loader.select_device()` chooses the framework
and device (`--device`, `MANABOT_EVAL_DEVICE`, `ETUDE_EVAL_DEVICE`, then first
available); `load_with_precision` returns an evaluator with a bound host
projection and synchronous forward. Keep the NumPy arrays inside `Prepared`
C-contiguous at host preparation. Seating configs containing records with
omitted fields must pass their JSON model dump so a retained tournament compares
alike on resume. Persistence fixtures that inject local outcomes use
`tests/fixtures/evaluation_callbacks.py` across the real worker process
boundary.

Etude hashes tracked source paths (`git add -N` admits new files for local
implementation checks). Eval runs are sealed blocks: each game's card evidence
is a blob of its match, named in `card_plays` by SHA256 and read back through
`etude.eval.query.read_blobs`. Card queries read only `CARD_ROLLUPS`; open the
database with `manabot.eval.card_query.card_db`, and give a changed rollup a new
name. Never put card evidence in the checkpoint namespace. Per-file runs from
earlier SDKs become readable through `etude convert-eval`, which writes blocks
beside their files and never rewrites them; converting stored data is an
explicit step of its own.

Configure rental storage at `r2://manabot/jobs` when the run reads checkpoints
from other experiments. The launcher issues direct checkpoint URLs inside the
machine's storage prefix. Scope any explicit launch `--source` listing to the
experiment when its checkpoints are already pinned.

Etude evaluation tables use `seat` for the participant's index in
`Match.players`, and `game_seat` for its native game seat (0 is on the play).
Store loaded runtime fingerprints in `Result.execution`. Etude persists that
field on completed matches outside the portable environment and match keys.
Record inference backend and device from the selection that supplies the
worker's policy cache. Standing TLA deal positions address the digest-verified
held-out split. Resolve those positions before checking the selected pools for
card support.
Join results to `seats` on `(run, match, seat)` and to `players` on `player`;
group native play/draw reports by `game_seat`. Etude's conversion owns the
historical `player`/`seat` column rename; never rewrite retained tables for it.
For endpoint scores, Etude's `matches.newest = 1` identifies the supplying
delivery in the matching `runs.environment`. Join plays and receipts on
`(run, match)` and count a standing TLA deal only after all four legs score.
To reproduce a cited tournament run, assemble its stored `TournamentRun`
alone and select matching `done` deliveries from that run by `(run, match)`.
Etude can reuse a tournament member name when a new launch retries exactly
the same match keys. Scope provenance-sensitive reads to the launch folder
before joining its member rows to the worker attempt or original failure.
An explicit `evaluating(environment, matches=...)` in a fresh run can replay
a delivered partial deal under its original match key and environment.
Every Etude result row names a participant `seat` or a declared `group`; use
`group: all` for a receipt covering the whole match. `card_plays.game` is the
native trace's game ID, not its leg index; join evaluator rows to retained card
blobs by `trace_sha256` within the match, then validate the blob's deal and leg.

### Etude client surface

Use the Etude revision in `uv.lock` for the synchronous `play` / `play_batch`
evaluation pool. Etude's shared records,
storage and errors live in `etude.records`, `etude.storage` and `etude.errors`, and training
uses `etude.train.tracking`. Experiment entry points are `training_jobs()` and
`eval_jobs(state)`; discovery is in `etude.controller.declarations`, state in `etude.jobs`.
A resumed tracker uses `resume=True`; its first logged row sets the supersession
coordinate, and an attempt that logs nothing supersedes nothing. Retained
nested tracker declarations still decode through Etude's `RunRecord`.
