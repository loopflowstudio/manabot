# MTG-452 decisions and assumptions

Headless kickoff choices (reversible, recorded for ship-review):

1. **Keep `manabot/verify/text_observation.py` in place rather than moving its helpers to `tests/fixtures/`.**
   - Probe found 5 surviving production modules (`manabot/belief/demo.py`, `manabot/verify/{action_cases,decision_memory,representation,trigger_order}.py`), `scripts/pinned_pilot.py`, 3 active experiments (`experiments/{deck_belief,hand_belief,scene_mode_binding}.py`), `tests/env/test_skip_forced_decisions.py`, and 81 test files importing from `manabot.verify.text_observation`. Production modules and scripts cannot import from `tests/fixtures/`. Keeping `manabot/verify/text_observation.py` intact preserves those production callers and the LLM text-observation representation proof without churning 81 test files.
   - Alternative passed over: split the 65-line root helpers into a new `manabot/env/roots.py` and move only `run_demo` into `tests/`.

2. **Use `etude.eval.tournament.evaluating` + `etude.eval.query.statsdb` (with `--extra evaluation` in `.github/workflows/baseline.yml`) for `recipes/baseline.py` / `verify/learning_regression.py` and `manabot/eval/run.py`.**
   - Probe confirmed `etude-sdk` uses `duckdb` (`extra == 'eval'`) as its sole table query layer (`statsdb`) and does not depend on `pyarrow`. Adding `--extra evaluation` to `baseline.yml` matches `manabot-integration.yml` and `card-evaluation.yml`, avoiding a custom Parquet reader or a second storage layer in Manabot, and requiring no Etude PR.
   - Alternative passed over: write a custom Parquet/JSON reader beside Etude to avoid DuckDB in `baseline.yml`.

3. **Name the standalone arbitrary-matchup Etude runner `manabot/eval/head_to_head.py`** (concept review renamed it from `run.py`: `run` already means an Etude run in `evaluating(..., run=)` and the `runs` table). It adds no table and no compute class; the baseline calls its library function.
   - Supports arbitrary two-player matchups (checkpoint vs checkpoint, checkpoint vs heuristic/random/scripted_greedy, code vs code) on `AuthoredMatchup`, `DeckMatchup`, or default Allies/Lessons through Etude `evaluating(..., resume=True)` + `manabot/eval/workers.py::eval_workers`, with its own compute envelope (`etude-policy-<precision>-auto-v1`) and result contract while preserving historical `policy-cpu-one-thread-one-pass` receipts untouched.
   - Alternative passed over: adding a `manabot eval` subcommand to `manabot/cli.py` (can still be added as a thin wrapper if desired without duplicating logic).

4. **Stabilize resumed-tournament checkpoint keys by seating checkpoints via `checkpoint_player(ref)` (checkpoint bytes/address + flat seat options in `Player.config`), and delete `PlayerRegistration.identity_sha256` instead of redefining it** (concept review: every caller is deleted in this Task, and historical receipts recorded the old hash).
   - Probe of `etude.eval.records.CheckpointPlayer.key` confirmed it hashes `f"checkpoint:{self.checkpoint.key}"` + `self.config`. Previously `card_evaluation.py` and `benchmark.py` stuffed a serialized `PlayerRegistration` (carrying `writer_revision` and `stored_programs`) into `CheckpointPlayer.config`, causing resumed tournaments across revisions to re-hash participants and replay completed matches. Removing mutable producer metadata from `CheckpointPlayer.config` and `PlayerRegistration.identity_sha256` makes checkpoint identity follow the checkpoint bytes.
   - Alternative passed over: keeping `PlayerRegistration` inside `CheckpointPlayer.config` with an allowlist of stripped fields.

5. **Delete `eval/pairing.py::play_pairing`; its callers use `batch_play.play_deals`, with zero per-deal `/dev/shm` scratch files** (concept review: a delegate would make `pairing.py` and `vector.py` import each other, and scalar-versus-vector parity tests would compare the vector runner with itself).
   - Probe timed `tests/eval/test_pairing_play.py::test_pairing_plays_native_disclosure_and_blanked_checkpoint[open-False-None]` at 11.28s on M4 Max (42.37s total for the file) due to serial scalar `play_cell`, per-decision fsynced capture journals, `recorded_viewer_frame`, `audit_view` SHA-256 hashing, and `/dev/shm` → disk copytree. Running all 4 legs concurrently in one `RecordedVectorEnv` and settling in-memory via `managym.replay.walk` eliminates both the disk I/O and the CI 60s wall-clock race (MTG-401 #2).

6. **Spell the card-page and CLI play/draw filter as `Seat` / `seats` / `--seat` (`card_page.py`, `cards.py`).**
   - Aligns with `game_seat` in evaluation tables (MTG-401 #4) with `"play"` ("On the play") / `"draw"` ("On the draw") options and `"Play and draw"` all-seats label.
   - Alternative passed over: exposing numeric `0`/`1` labels in the UI dropdown.

7. **MTG-401 #3 test status on `main`:**
   - Probe confirmed `tests/sim/test_puct_compatibility.py` and `tests/sim/test_conditional_search.py` already pass on `main` (25 passed in 23.62s) and already run in CI (`manabot-integration.yml` `sim` group). `test_puct_compatibility.py` still uses `sim/native_game.py` and `sim/evaluation_records.py`, so Pass 2 migrates its replay check onto `ScalarCapture` + `managym.replay.walk`.
   - `tests/verify/test_learning_regression.py` was explicitly ignored in `manabot-integration.yml` (`experiment` group) because its 16 serial scalar games were slow; Pass 2 migrates `report_recipe` to vectorized Etude play and un-ignores `test_learning_regression.py` in `manabot-integration.yml`.

8. **Preserve `experiments/evaluation_statistics_cost.py` as an archival reference script (not imported by any test or workflow) while deleting `experiments/report_prototype/` and `scripts/verify-eval-performance-report{,.mjs}`.**
   - `experiments/report_prototype/` is the sole consumer of `manabot/reports/{inference,evaluation}.py` and is explicitly called out for removal alongside those modules and the `Evaluation Perf report proof` CI step.
   - `experiments/evaluation_statistics_cost.py` compares historical commits `de878234`/`5af8490a` and is not imported anywhere; leaving it out of CI avoids rewriting historical benchmark prose while keeping `experiments/` clean of broken active scripts. (If `test_module_hygiene.py` scans `experiments/`, it only collects edges from `experiments/` to `manabot/`, so archival scripts never cause false positives.)

9. **Tag `manabot/managym/__init__.py` with `# compatibility: remove in 0.4.0 (manabot.managym engine alias)` and enforce deadline markers in `tests/infra/test_module_hygiene.py`.**
   - Matches existing `0.4.0` markers verified by `tests/infra/test_release.py::test_compatibility_removal_deadlines`.

## Concept review (plan pass, 2026-12-05): choices a person may want to reverse

These are written into stored data once games are played, so they are worth a look before Pass 1 lands. Each has a default the plan now follows.

10. **`LegContext` is the wire format of `record.context["evaluation"]` in new card-evidence blobs.** Default: keep today's key spellings, write only the keys a surviving reader reads (listed in `plan.md` under Concepts), and ignore extra keys on read so older blobs validate. New blobs stop carrying `registrations`, `worker_performance`, `integrity`, `cell_id` and `deal_block`. Nothing in the repository reads those from a blob; a consumer outside it would lose them.
11. **Game ids and player seeds change for new games.** `match_id` / `card_plays.game` becomes `<arena>:<match key>:<deal>:<leg>` (was `<arena>:<cell id>:<deal>:<leg>`, where the cell id hashed both registrations). Seeds use a new derivation, `pairing-deal-role-v1`, that reads the arena, content suite, deal and role only. A tournament resumed across this change holds legs sampled under both derivations. Each is replay-verified and they pool as ordinary games, but re-running an old deal no longer reproduces its trajectory; the stored record does.
12. **Fresh card tournaments start a new Etude environment.** Omitting `CardConditions.key` and the `registration` blob changes the environment and match keys, so the first card run after this Task plays every deal once more. Earlier tournaments stay readable and are not rewritten. This is the last such re-key: afterwards keys follow checkpoint bytes.
13. **Pre-`GameRecord` Command traces lose their viewer-frame checks.** `replay_trace` still re-executes them and checks state digests at every step, actor and outcome, which is what Academy's arena import and `card_query.audit` need. It no longer recomputes viewer frames, offers or private-exposure counts (`sim/frames.py` goes). The smaller alternative, dropping Command-trace import and removing `verify_arena` from the `managym.bots` extension protocol, changes an engine-side interface and was not taken headless.
14. **`PlayerRegistration` keeps three readers off the play path** (`sim/guidance.py`, `sim/players.py`, `scripts/release/smoke.py`). Retiring the model entirely means rewriting search-player construction and the release smoke check; left for a separate outcome unless Pass 2 finds those readers already dead.

## Write-docs pass (2026-12-05): reversible CLI/doc assumptions

15. **`manabot.eval.head_to_head` CLI uses repeatable `--candidate` and `--precision auto` by default** (alternatives: `--checkpoint`, `--precision float32`). `--candidate` fits code-vs-code and multi-candidate paired runs; `--precision auto` matches `eval_throughput.py` and keeps measured `bf16` wins on by default.
16. **Flagged `<output_dir>/failures/*.jsonl` vs. `<output_dir>/games/*.jsonl` for `keep_game_logs=True`** in `plan.md`: writing the user docs showed that storing passing games under `failures/` reads awkwardly; left aligned with `plan.md` until Pass 1 settles it.

## Pass 1 (implement, 2026-12-05)

17. **Kept game logs and failed legs share `<out>/arena/<match key>/failures/<deal>.<leg>.jsonl`** (resolves 16, matching `docs/evaluation.md`). One directory, one reader; a `games/` split stays a one-line change in `pairing.leg_directory`.
18. **`play_pairings` falls back to `ETUDE_OUTPUT_DIR` for failure records when no `output_dir` is passed.** The deleted `admit_pairing` read the same variable (plus a `.runs/<arena>` fallback, now dropped), and `play_deals` passes none, so launched trials would otherwise lose failed records.
19. **`eval_throughput` summaries drop `replay` and `background_replay_seconds`.** Replay now runs inside the per-deal settle on the replay pool and is not timed separately; games are counted from the emitted, replay-verified results. Retained reports under `experiments/reports/` keep their historical numbers.

## Pass 2 (implement, 2026-12-05)

20. **`head_to_head --precision` defaults to `float32`** (reverses 15's `auto`). `auto` needs each checkpoint's model config before Etude seats it; `recommended_eval_precision` can be wired in when a caller wants it. `--slots` and `--keep-game-logs` were dropped from the CLI: slots are a `play_deals` argument the Etude callback cannot receive, and kept logs are a `PairingSpec` flag that would change the match key.
21. **`head_to_head` reads delivered deals from `statsdb` before evaluating and plays only the missing ones.** Etude's explicit-match `evaluating(resume=True)` names its run from the match list, so a call naming one more deal opened a new run and replayed every deal (seen in the first test run: 10 deliveries instead of 6).

## Pass 2b (implement, 2026-12-05)

22. **`CardEvaluationSpec.players` holds seat strings** (checkpoint path or `random`/`scripted_greedy`/`heuristic`, read by `head_to_head.seat`) instead of `PlayerRegistration`s plus a `checkpoints` map. The bounded `cards verify` schedule is now `scripted_greedy` vs `random`: two `Code("scripted_greedy")` entrants would be the same Etude player. `allow_deck_repetition` needs no seat config because `admit_pairing` already admits every checkpoint with it.
23. **New card games are admitted without per-player ABI checks.** Play-time `admit_pairing` binds checkpoint ABIs and the environment binds engine/content identity; `admit_card_game` still checks registration ABIs for historical games. The schedule test dropped its `observation_abi_sha256` case. A checkpoint seat's trained mana settings are taken from the game's own setup when comparing it to the schedule.

- Pass 2c: `tla_frontier` and `mana_taps` reports now score Etude's `plays` table (from `pairing_result`) instead of each callback's own `games` table. Results stored by earlier revisions keep `games`; their reports are read at the commit that wrote them (the freeze is the commit and run ID). `tla_frontier` no longer checks a checkpoint's observation against `OBSERVATION` before play; vector admission validates seats. Reversible by restoring the check in `pairing_spec` with a checkpoint read.

## Pass 2d (implement, 2026-12-05)

24. **Elemental scores a `games` table built from `plays` rows** (plus `unit`, `deal`) rather than switching its report to `plays`, so the report keeps reading retained Elemental tournaments. New rows drop `terminated`/`truncated`/`decisions`/`seconds`; the environment is unchanged, so a resumed tournament mixes old and new rows for different matches. Bumping the environment config would separate them at the cost of replaying every group.
25. **Elemental retains records only under `ETUDE_OUTPUT_DIR`** (the `.runs/elemental` fallback is gone, like 18). A forward error now fails the group as `ForwardError` instead of producing invalid games.

## Pass 2e (implement, 2026-12-05)

26. **No `replay_trace`; Command traces keep `replay_games` with viewer-frame checks** (reverses 13). Academy's historical Command-envelope import (`table_bots.verify_arena`) and `card_query.replays` still call it, and `sim/frames.py` stays for `record_actions` and `test_text_observation`. Renaming to `replay_trace` and dropping frames is a later reduction once nothing writes Command traces (`scripts/release/academy_replay_smoke.py` still does, as the Academy import contract fixture). `docs/evaluation.md` now names `replay_games`.
27. **The `manabot.sim.replay` CLI is gone; `python -m managym.replay` replays retained failure records** (it already handled `GameRecord` failure snapshots with the same bounds). `release.yml` checks `managym.replay --help`; `docs/training.md` and `docs/evaluation.md` point there. The settle_leg CLI test lives in `test_vector_eval::test_code_seat_opens_once_per_leg_with_role_seeds`, where a failure record already exists.
28. **Academy opens an edited `GameRecord` as a diverged prefix rather than rejecting it.** That is `import_record`'s existing contract; the configured-launch test asserts `stop == "diverged"`. Command-envelope tampering keeps its rejection test in `test_watch`.
29. **Live tests inside "What goes" files were kept, not deleted.** `test_etude_agents` (loader/device/precision), `test_arena_log_conformance` (Arena export), `test_mirror_admission` and `test_authored_matchup` (matchup admission), `test_evaluation_policy_inputs` (row sampling, packed transfer), `test_evaluation_models` (dPUCT registrations, frozen compute identity from `test_retained_compute`, runtime fingerprint reuse from `test_evaluation_match`). Only tests of deleted code went.
30. **`experiments/evaluation_statistics_cost.py` deleted** (archival; imported deleted modules). Its report `.md` names the last commit with it (`ba4e4967ad`), as do `experiments/README.md` and `seat_comparison.py` for the two-deck benchmark.
31. **`checkpoint_scenarios` deleted now (Pass 3 item)** because it needed `replay_environment`'s scenario branch, which the slim replay drops.
32. **`manabot/semantic/decision_contract.py` kept.** It is live: `verify/decision_memory.py` (production) and `scripts/bench_observation_support.py` plus ~12 test files bind frames and apply revision-checked Commands through it (~40 call sites). Deleting it means either duplicating its revision check at each site or moving it onto `managym.decision`'s surface; neither belongs in a deletion pass. Revisit only if the module-hygiene gate flags it.
33. **`BoundSemanticPack` kept as the catalog binding; only the pre-v11 projection went.** `policy.catalog` tables and `model.world.checkpoint_world` (`learning_schema_sha256`) need the manifest-validated catalog join. `world.py` still hashes `BoundSemanticPack.bind(manifest).schema.raw` so the manifest check stays; the digest is unchanged. `bind_policy_catalog` moved into `manabot.policy.catalog`.
34. **Dropped coverage with the projection:** the viewer-projection determinization test (`test_actual_viewer_projection_hides_determinized_private_cards…`) and artifact-header round trip tested only the deleted projection. Sideboard-program and reference tests were rewritten against catalog arrays.

35. Module hygiene allowlist (Pass 4). `sim.guidance` has no production caller after this Task; only PUCT/registered-game tests use it. Kept in `TEST_ONLY` rather than rewriting those tests here; a follow-up could fold it into `tests/fixtures/` or give it a caller. The `trigger-order-w17*.json` Academy fixtures' provenance `recipe` string now names `tests.fixtures.trigger_order.configure_root`; `WORLDS.md` keeps the historical module name.

## Built concept review (2026-12-05)

36. **Should Academy keep importing pre-`GameRecord` Command envelopes?** As built it does (26). The card-digest check in `replay_environment` means only same-revision traces replay, so the import is exercised by its own fixture writer. Dropping it removes `verify_arena` from the `managym.bots` extension protocol and about 450 lines; not taken headless because it is an engine-side interface and changes how historical Command-trace card blobs fail audit.
37. **Review targets assume head-to-head deals may be re-keyed now.** Moving `head_to_head` to indexed `games=1` matches changes its match keys. Nothing retained uses the module yet (it is new in this Task; baseline evaluation directories are per run), so no stored deal is orphaned.

37. Head-to-head invalid-deal replay relies on `evaluating(Environment, matches=...)` with no `run=` opening a fresh random run each call (Etude `declare`), so a stored-done key is played again and `matches.newest = 1` picks the later delivery. Under a launcher that sets `ETUDE_RUN`, the resumed run's done-set would skip it; head-to-head is local-only today, so no guard was added.

## Sync onto main at cd80069563

Keep the MTG-452 plan, decisions, tour, and review pages in the shared scratch
slots. The incoming MTG-768 scratch artifacts describe a separate, shipped
change and remain in the merge parent. Keep its rules fix and frozen receipts.

## Academy UI repair for e06abb906e

Keep the native passive-opponent game and the existing resume assertion. The
first command update can acknowledge the human move before bot and automatic
actions reach the next decision. Wait for an enabled offer or the game result
before treating that update as a settled stop. No timeout change is needed.

## Sync onto main at 4668922a96

Keep the MTG-452 plan, decisions, tour, and review pages in the active scratch
slots. MTG-296's separate review and decisions are available in the incoming
merge parent. Keep its targeting tests and engine documentation as merged.

## Sync onto main at fe7c4155ab

Keep the MTG-452 plan, decisions, tour, and review pages in the active scratch
slots. MTG-770's scratch versions remain in the merge parent. Keep its separate
ability-sweep report, CI gates, and engine fixes as merged. No conformance
receipts were regenerated by this sync.

## MTG-711 publish review

Use `origin/main` as the base. Restore unrelated QA and ship-review pages and
keep the shared decision history from main. FIN's own build decisions are in
`../../scratch/questions.md`.

## MTG-711 sync with main at `4668922a96`

Keep the active FIN plan pointer, review page pairs, and tour at their existing
paths. Keep main's MTG-296 QA, targeting tests, documentation, and decision
notes. MTG-296's plan, review pages, and tour remain in main history.

## MTG-711 card-perf after Slice 10

Use the current merge base with `origin/main` (`4668922a96`) for the release
comparison. Use the five existing FIN recipes at their planned sizes. Read
search counters per complete reply and record simulation counts beside them
to show how much of the growth comes from offering more choices.

## MTG-711 engine-measure after Slice 10

Reuse the release pair from card-perf because the engine and semantic inputs
at `7e9fbb8938` match `cf865c2872`. Keep checkpoint selection, rollout
tracing and the affordability probe local to this measurement. Sizes 4, 8
and 16 and the existing four-world search are sufficient to separate work per
choice from the number of choices. For the probe, compare every native
transition as well as the work counters because skipping a Boolean witness
request changes the benchmark's witness stream.

## MTG-711 sync with main at `89052b7c38`

Keep the FIN plan pointer, review page pairs and tour in the active scratch
slots. Keep main's scoped MTG-452 decision notes and append the FIN decisions.
The earlier shared log and MTG-452 review pages remain in merge-parent history.
The FIN combat-hit writer participates in main's debug derived-state write
tracking at the point where it inserts a new hit.

## MTG-711 performance review after the Slice 11 revert

Use the synced merge base `89052b7c38` for the card-branch comparison.
Use `db10193ce6` for the rejected probe's before-and-after comparison. Its
engine and semantic inputs match the retained candidate `b852774525`.
Run the curated release workloads one at a time on the M4 Max. Previous
measurements put peak RSS below 64 MiB for each executable.

## MTG-711 free tap witness comparison

Use the ordinary activation search as the debug reference by giving each free
tap a one-use limit. Payment search can only consume untapped sources, so
this leaves the same concrete choices in the fixture.

## MTG-711 performance review, pass 2

Use the archived release binaries from the synced base `89052b7c38` for the
whole-branch comparison and `35ad17d1b7` for the free-tap comparison. The
measured candidate `ac7d593615` and review head `46cf5dde77` have identical
engine sources. Use the existing size-16 checkpoint driver to sample the
postcombat search separately from setup (expected peak RSS below 64 MiB).

## MTG-711 source scan comparison

Use the slice 12 release binaries for the comparison with `ac7d593615`.
Pass start `d8cd13abf2` changes only review notes since that engine revision.
Run the full Blitzball recipe and the curated workloads serially on the M4
Max (expected peak RSS below 64 MiB). Count source visits and time the scan
in a separate postcombat trace so the clocks stay outside the release comparison.

## MTG-711 performance review, pass 3

Use the saved paired slice 13 runs against `ac7d593615` and rerun the
whole-branch comparison against the archived `89052b7c38` release.
Use the existing checkpoint driver on the review head for CPU sampling.
The earlier small fixture and default workloads put expected peak RSS below
64 MiB per benchmark on the M4 Max. Run one benchmark at a time.

## MTG-711 scan direction

Use a second Blitzball layout with the Towns and Ramens before the attackers
to check the opposite source order. Compare each layout to its own forward
scan because changing battlefield order changes object identities. The pass
starts at `234362fd8a`, with the engine tree of `5f2e7f6d0d`. Expected peak
RSS is under 64 MiB per release benchmark on the M4 Max.

## MTG-711 performance review, pass 4

Reuse the archived locked release binaries for the paired curated run on the
M4 Max. The merge base is 89052b7c38 and the review head has the engine tree
of 4ffa2b078d. Previous fixtures put peak benchmark RSS below 64 MiB. Run one
workload at a time and sample separate processes for attribution.

## MTG-711 sync onto `64e7b6478a`

The shared scratch filenames show the active Task's review. Keep the FIN
plan, notes, tour and paired review pages here. The MTG-732 versions remain
in the incoming commit. Accept its TLA implementation, tests and QA
unchanged. The incoming tree changes no engine or catalog inputs, so this
sync does not regenerate conformance receipts.

For the MTG-711 reservation probe, let the first exact table allocate normally.
On the next insertion into a full, nonempty table below the 16-state
classification threshold, reserve only the difference to 16. Compare retired
instructions separately from the instrumented checkpoint traces.

## MTG-711 performance review, pass 5

Reuse the completed M4 Max search runs after comparing the base and
candidate engine and semantic trees with their measured revisions.
Repeat the steps pair and FIN fixtures one at a time (expected peak below
64 MiB), and sample separate processes for CPU attribution.

## MTG-711 sync onto `7779223640`

Keep the FIN plan, tour and review pages in the shared scratch slots. The
incoming task reviews remain in main history. Both sides pin the same
Academy opening choices, so replay the incoming fixtures on the combined
engine and keep the choices unchanged. Preserve main's frozen conformance
receipts and replace the three FIN-only receipts with one combined set.

### MTG-711 whole-payment scan

The sync at `d1535f1436` changed engine and catalog code since slice 15.
Use both its unmodified build and the retained `3c701bb8c4` binary as
controls. Count from the end as the per-cost scan does, while the witness
continues to try the first legal source in its usual order. Run the existing
M4 Max fixtures sequentially, with expected benchmark peak RSS below 64 MiB.

### MTG-711 performance review, pass 6

Use the synced pass start (`d1535f1436`) to isolate slice 16 and the
branch base (`7779223640`) to measure the full FIN change on curated play
and search. Run the release fixtures one at a time on the M4 Max. Prior
measurements put expected peak RSS below 64 MiB per benchmark.

### MTG-711 compress

Use the latest MTG-711 compress commit (`c7007c9600`) as the review boundary.
Keep the slice 16 search order and bounds. MTG-783 owns further performance
work. Use a dev extension for the required Python handoff checks.

### MTG-711 publication sync

Keep the FIN plan, decisions, review pages and tour in the shared scratch
slots. Main's MTG-228 versions remain at `0ceae02f9d`; retain its code and
shared QA changes, along with the incoming prepare-spell identity fix.

### MTG-711 ship-review pass 2 (headless)

Standing in for Jack Heart: advance to delivery. All four pass-1 CI failures
are fixed (Slice 10 + pass 1), Slices 12–16 cut Blitzball size-16 payment
search instructions by 45% with byte-identical ordered traces and witness
digests, both follow-ups clearing the Task bar are filed (`MTG-776`,
`MTG-783`), and the compiled ship-review page is at
`.lf/scratch/ship-review.html`. Questions 1 (MTR 7.3 `format::basics()`) and 2
(`refresh_card_fixture.py` User-Agent) remain open on the page. In-progress CI
run `47559758961` and Release packages run `47559758873` on `937a2a9e48` are
left to CI / `land`.

### MTG-711 sync onto `61d16faed1`

Keep the FIN plan, notes, review pages and tour in the active scratch
slots. The MTG-240 versions remain in the incoming commit. Keep main's
Layer 6 implementation, tests, docs and QA alongside FIN's typed activation
spending and history reads. This sync does not change the catalog or
replace any conformance receipts.

### MTG-711 sync onto `ca2349014f`

Keep the FIN plan, notes, review pages and tour in the active scratch slots.
The MTG-780 versions remain in main at `ca2349014f`. Keep main's ability
sweep, mana attribution and QA changes. The catalog is unchanged by the sync
and the existing verifiers still read all three FIN conformance receipts.

# MTG-737 open choices (made for review in headless kickoff)

- **2×2 model scale (`w160l8` vs `w64l2`).** Taken: `w160l8` (`width=160, heads=5 (5×32), depth=8`) with `tla_trophy.playable("train")` (7,859 pools), `streams=32`, `collection_rows=32`, `learner_rows=64`, `minibatch_rows=64`, `workers=2, threads=1`, `updates=400` — exercises non-4 aligned heads (`5×32`), tests `card_frames` at real scale, and avoids 134-deck overfitting. Budget safety is enforced by the Pass 2 10-update Blackwell smoke gate (scales `minibatch_rows=128` or trims to `updates=300` / `streams=16` if projected 8-run cost exceeds `$15` of the `$20` cap). Alternative passed over: `w64l2` (`heads=4`, matching MTG-698), which would not exercise non-4 head counts and previously plateaued near 17% vs `native-v4`.
- **`ProgramBlock` FFN expansion (`2 * width` vs `4 * width` / `heads * width`).** Taken: `2 * width` with `layer_init` and `nn.ReLU()` — matches the replaced program Transformer's FFN ratio and keeps printed card-bank encoding fast and close to GRU's parameter footprint. Alternative passed over: `4 * width` or `heads * width`, which adds ~50–150% more FFN FLOPs across every unique printed card program on every minibatch.
- **RoPE precision and placement.** Taken: `qk_rms_norm(q, k, 1.3)` followed by split-half FP32 RoPE (`theta=10000.0`, non-persistent `rope_frequencies` buffer) cast back to `q.dtype` (`bfloat16` under autocast) before `attend_packed`. Keeps exact FP32 rotation precision on long expanded AST programs while dispatching directly to BF16 varlen FlashAttention. Alternative passed over: interleaved RoPE or BF16 trig ops.
- **Checkpoint architecture versioning.** Taken: add `"program_encoder": "rope_qk_norm"` to `scene_architecture(model)` only when `model.encoder == "transformer"`, leaving GRU's architecture receipt byte-identical so existing MTG-698 / MTG-609 GRU checkpoints continue loading unchanged while pre-modernization transformer checkpoints fail cleanly with `UnsupportedPolicy`.
- **Shared Blackwell co-tenancy.** All 8 runs queue onto the existing shared `rp-pro6000-s8` template per ml-research wave memory (no bespoke template). Equal-time uses one common per-seed budget (shortest of the four endpoint `training_seconds`), not per-pair `min(t_a, t_b)`; report unused seconds and co-tenancy. Cleanup verifies this study's slots and settled spend, not machine deletion.
- **Default decision rule (concept review).** Taken: incumbent `gru-base`; primary = endpoint TLA H2H at the common per-seed time budget; promote only on wins in both seeds, Bonferroni (3 challengers) paired lower bound > 50%, clean guards, FDN vs `native-v4` within 3 pp of incumbent; ties → cheaper per-row arm; neutral keeps incumbent. The 3 pp FDN tolerance is this run's pick. Alternative passed over: judging "any clear win" after scores are visible.
- **Damping horizon after sync.** Taken: keep `IterationSchedule(steps=2000, reference_steps=10_000)` even though `origin/main` now binds `tla_trophy.settings` to 4,000 updates; record the resolved horizon with each checkpoint grid.
- **Automatic heads for smaller widths.** Include head width 2 among the preferred divisors so direct Transformer construction also accepts even widths with no wider supported divisor. CPU parity explicitly uses five heads at width 30 to exercise the relaxed width rule.
- **Local replay timing.** Use an untrained checkpoint on a training deal for the timing fixture. Allow 240 seconds per leg in that fixture after two expirations at 120 seconds during concurrent builds.
- **Smoke sizing and reservations.** Time both encoders with frames on to exercise the larger input. Give each 10-update smoke at most 45 minutes and USD 2.10. Give each grid run USD 1.95 and an initial five-hour ceiling so Etude's reservations fit under USD 20 when packed. Calibrate the endpoint and final time allowance from the smoke before queueing the grid.
- **CPU admission fixture.** Use two streams and one worker for the real TLA update. Reopen its raw checkpoint on one training deal with a 240-second per-leg limit, consistent with the Pass 1 shared-host timing allowance.
- **TLA scoring arena.** Taken: TLA games use the standing `tla-trophy-standing` arena for environment, evaluation key and player seeds (study/stage live in benchmark names), because the study already uses the standing deals, rules and scorer. Alternative passed over: passing the study arena into TLA play for distinct player seeds.
- **Equal-time heuristic scores.** Taken: add `native-v4` pairs at the common per-seed budget with the same selected checkpoints (+512 deal comparisons for two seeds); duels stay primary.
- **Pass 2b sync.** Kept the MTG-698 stack after a direct sync to main conflicted across the Scene layout and historical scorer. MTG-698 PR #742 remains at ship-review. The scoring work can be verified on the stacked checkout. Revisit the CUDA gate on the combined tree when the parent lands or supplies an equivalent synced base.
- **Smoke-gated grid exposure.** Taken: `training_jobs()` offers only the two smokes until both timing receipts and the four-arm CUDA parity proof exist, then exposes all eight runs together. Alternative passed over: listing all ten from a fresh state and relying on named-job launches plus the USD 20 ceiling.
- **Scoring process count.** Taken: one scoring process with two replay threads (the demonstrated receipt). Alternative passed over: four processes, which needs a bounded receipt at that concurrency.
- **Grid admission proof.** Pin both finished smoke checkpoint digests after the CUDA parity and packed-cost review. A completed smoke alone cannot release the grid before the common endpoint is chosen.
- **Packed endpoint.** Use the benchmark's eight-to-two slot ratio and 15 minutes of setup and partial-packing allowance. The projection exceeded USD 15 at 400 updates, so all arms use 300 updates. The first GRU timing run stays in the record alongside the fresh ten-update recheck after the precision fix.
- **MTG-698 sync.** Keep the Scene plan, concept review, questions, and tour at their working paths. The incoming notes remain at `49f6a6a694`. Apply the cuDNN TF32 switch for BF16 in the shared Torch precision module.
- **Post-landing CUDA recheck.** Reuse the Transformer smoke setup under `cuda-gate@73701` on the shared `rp-pro6000-s8` template and publish a single training update after the four parity cases. Keep using the completed ten-update smokes for the packed projection. Use an Etude 0.5.3 command overlay for the launcher's upgraded database and retain the repository lock for training.

## MTG-737 sync with Hobbit Adventures

Keep the Scene plan, concept review and tour on their working paths.
The incoming MTG-707 versions remain in main at `145eab78b0`.

For checkpoints from launch revision `67a7280ce8`, recreate the archived
scorer and matching native engine before scoring. The subsequent Hobbit sync
changed the catalog and the earlier temporary scorer directory has expired.
Preserve the scoring stages and promotion rule. The retained partial weights
cannot fill either seed's update-200 or update-300 panels.

## MTG-737 realign after interrupted grid (headless, 2026-12-04)

- Took all four concept-review "Fix here" findings at 35931e9b41 into the next pass: cast projection on the synced engine, depth-8 regrouped Blackwell parity, group-placement quote, fresh cohort.
- Lifted the `managym` exclusion for the Scene cast projection only (two arms stopped there). Alternative: wait on MTG-699; passed over because it blocks the study. Flagged for ship-review.
- `lf task status` for MTG-699/MTG-744 returned no readable fields: their state is unknown; check before relying on their fixes.

## MTG-737 sync with Scene preparation

Keep the Scene plan, concept review and tour at the active scratch paths.
Main at `5660c4d58a` retains the incoming review files. Use the reordered
native rows for both parity checks so they exercise chunk-wide numeric
readings. Keep the four-arm Blackwell smoke selector separate from the
GRU checks at the L4 training sizes.

## MTG-737 corrected cohort

Keep the original Etude experiment to share its USD 20 limit. Use a
`cast-pricing` job suffix for new smoke and study runs. The scorer maps those
jobs to the frozen arm labels and the previous revision still addresses the
original cohort. Require the depth-8 gate in each timing smoke's setup.

Use Etude 0.5.3 for placement on the shared launcher. Etude 0.5.1 remains
the locked worker SDK. The direct group quote uses credentials injected from
`etude/prd` and `manabot/prd` into the launcher command on `mini-heart.local`.
Freeze one source receipt outside the preparation reservation and reuse it
for all eight requests at the same resolved revision. The first submission
expired while repeating Git source preparation and acquired no rental.
The Iroh card oracle stays in the card suite, with the same scenario through
both layouts in the Rust Scene suite. Apply the MTG-744 precision candidate
on this branch using the existing cuDNN TF32 switch and qualify the combined
revision with the study's four-arm Blackwell fixture.

Use a study-local `ETUDE_HOME` for the locked 0.5.1 CPU scorer. Read launch
status and spend with the installed Etude 0.5.3 client. Scoring discovers
the checkpoints directly in R2 with credentials from `manabot/prd`.

Keep the paired readout in the Task scratch directory so it leaves the
frozen scoring source identity intact. The overlap tiebreak uses each arm's
mean of its two seed-level warm milliseconds-per-learner-row medians.
The scorer smoke uses the two admitted update-10 timing artifacts and a
separate track from the frozen u200 and endpoint panels.

The first scoring pass used one Etude worker on the M4 Max with the declared
64 game slots and two replay threads. A four-leg TLA smoke peaked at
0.85 GiB RSS and replayed all four legs. Scaling that entire process peak
with the slot count gives a 13.54 GiB estimate against 128 GiB installed
and 96% free. Use the live Etude track for results and leave the prior smoke
track untouched. The readout pairs the prediction contrasts by held-out
deal seed before resampling and uses the existing promotion thresholds.

The first scoring pass sealed 52 early deals before it was stopped to
increase the worker count. Four workers fit the measured headroom on the
same host. Resume the incomplete Etude pass with the locked SDK, limiting
R2 discovery to this experiment via `advance(scoped=True)` and changing
only the `EvalJob.workers` execution setting in memory. Keep the frozen
callbacks, match identities, per-leg deadline, and replay evidence.

Run endpoint stages individually, primary equal-time TLA then FDN, then
equal-update and own-u50. The R2 listing already held the first interrupted
equal-time block. Preserve scored blocks and set aside only the three local
header-only attempt folders for equal-update, own-u50 and FDN under
`.runs/tla-scene-encoder-2x2/interrupted-attempts/`. The simultaneous resume
hit `eval_run_tournament_conflict` on an existing unplayed declaration.
The stage-scoped resume keeps the frozen evidence, isolates TLA from FDN,
and reuses all R2 deliveries in the same arena.

Recover a delivered timeout only by replaying the whole identical deal in a
fresh Etude run in its original environment. Keep the original receipt and
the 120-second limit. Deal 40939 used one replay with the bulk scorer active
and one with it stopped. Neither completed leg 2, so leave the affected
endpoint score missing for review.

## MTG-737 sync with the rules scenario ledger

Keep the Scene plan, concept review and tour at their working paths.
The MTG-754 versions remain on main at `762d196508`. Keep the MTG-737 decisions here.

## MTG-737 realign (decision pass 2, 2026-12-05)

- Scoring amendment is study-local: `game_seconds=300` only in the Scene 2×2 scorer's declared environment; the shared pool-pairing default stays 120 s. Alternative passed over: raising the shared default (changes other experiments' evidence).
- Directed default (Transformer, frames off) ships regardless of the frozen rule's verdict; both are recorded side by side for ship-review.

## MTG-737 sync with vector evaluation and comparison planning

Keep the MTG-737 plan, concept review and tour on their working paths. The
incoming MTG-732 versions remain in main at `64e7b6478a`. Keep both Scene
regressions: Iroh cast pricing and Command parity, and combat projection after
an attacker leaves.

## MTG-737 pass 7 scoring identity

Pass start `099a6e99be`. The preceding sync landed `64e7b6478a` in
`cc5923e69a`. Use an inert source archive of pre-sync `20f24bbd8a` to
resume CPU play. Its scoring code and native engine sources are identical to
`4a110290c2` before the amendment. Retain the installed pre-sync extension
before rebuilding the task checkout. Its SHA-256
`1ff11e91b500803e2c45bdef597007042939f7ad03d4a5efbdce1b4b7c2d7641`
matches the original leg-2 failure recording. The digest-verified corpora
are linked into the archive. The former 120-second scoring source digest
`7c492620b9500bcc17520decdf57da69375b985a0e711d3d240590e9e146c798`
reproduces from the archive's tracked source bytes. Set `ETUDE_SOURCE_DIR`
to the archive root and disable bytecode writes so Etude's source fingerprint
uses archive-relative names and never includes generated caches or the
surrounding task checkout's git index.

Overlay the committed `experiments/tla_scene_encoder_2x2.py` and the two
`.lf/scratch/mtg-737/` scorer scripts onto the archive. The amendment records
separate scoring environments and never rewrites the 120-second receipts.
If interrupted, keep all sealed Etude blocks and repeat the same stage
command. A score is counted only after the replay-verified four legs settle.
Previously timed-out amended matches are reported, not retried.

From the Task checkout, with `study_dir="$PWD/.runs/tla-scene-encoder-2x2"`
and `checkout="$PWD"`, run from `"$study_dir/writer"`:

```sh
mkdir -p "$study_dir/out-300s"
doppler run --project manabot --config prd -- env \
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/.lf/scratch/mtg-737" \
  ETUDE_SOURCE_DIR="$PWD" ETUDE_COMMIT=20f24bbd8a \
  ETUDE_HOME="$study_dir/etude-home" ETUDE_TRACK_DIR="$study_dir/track" \
  ETUDE_OUTPUT_DIR="$study_dir/out-300s" OMP_NUM_THREADS=1 \
  MANABOT_EVAL_DEVICE=cpu \
  uv run --no-project --python "$checkout/.venv/bin/python" python -u \
  .lf/scratch/mtg-737/score_endpoint.py --track "$study_dir/track"
```

Use `--stage equal-time` (or `fdn`, `equal-update`, `own-u50`) to bound a
run to one panel. For the readout, keep the same environment and replace the
script with `.lf/scratch/mtg-737/read_comparison.py --track "$study_dir/track"
--output "$study_dir/readout-300s.json"`. Do not use the synced checkout's
engine or overwrite `readout-endpoint-stop.json`.

After the display-only changes in pass 8, keep the archived study declaration
at blob `4ba8aaaf21505c16a85ec1fc8f65f3ae1f353722` from `5bf8ee4406`.
It is part of the scoring fingerprint. The updated measurement-only reader
can run from the Task checkout via the absolute script path
`"$checkout/.lf/scratch/mtg-737/read_comparison.py"` while keeping the same
working directory and environment. Pass `--tables "$study_dir/tables-300s.md"`
for the report's Markdown. The amended fingerprint is
`309addf1bcf4e16cced2c2e56df4a804d8ec862b202dcfc971e7b260a1d4d8fb`.

The matched prefix got shorter at the longer cap. Recorded per-decision
policy latency over the same first 527 commands totaled 5.85 s in the
120-second solo attempt and 14.31 s in the 300-second probe. That difference
does not explain the full gameplay clock change. Command replay also took
236.02 elapsed seconds in the probe versus 171.31 previously, despite
executing four fewer decisions. The receipts establish unequal wall time on
the same trajectory, not a policy regression or a terminal outcome.

The resumed readout is `.runs/tla-scene-encoder-2x2/readout-300s.json`.
It reports both TLA occurrences of 40939 as invalid leg 2, includes the
recorded timeout reason, and finds no missing or failed replay for either.
A subsequent scorer invocation recognized the sealed invalid result and
returned one unscored deal without opening another Etude run. The same
Etude match key appears in FDN but remains missing in its other arena.
The 120-second readout and all original deliveries were left in place.

Pass checks from `099a6e99be`: the native Scene price/Command test passed
in 0.484 s after a 6m58s build. The TLA cast oracle passed in 0.327 s after a
3m10s build. Public API matched. The first focused Python batch passed 82
cases and exposed one outdated admission call after sync. Its directed
rerun passed in 7.51 s after correcting the test to check the vector
pairing contract. The isolated readout fixture passed five cases in
12.41 s. The exact-base diff verifier was stopped after 37.575 s when the
admission fixture needed editing, before any runtime test or receipt.
The dev extension rebuilt and installed atomically in 4m36s. The broad
diff verifier selection and Engine Budget comparison belong to CI.

On the rebuilt synced engine, the checkpoint, full study declaration,
arena-readout fixtures and Transformer save/resume passed 13 tests in
13.09 s. The two Transformer CPU collection/learner parity cases (frames
off/on) passed in 5.09 s. The `experiments.scene_mode_binding` baseline
fixture ran in 9.26 s at 587 MiB peak RSS. No scoring or test process was
left running.

## MTG-737 realign after pass 7 (concept review fd5fd1fa48)

- **Open for ship-review (a person decides):** close the study with deal 40939
  (`gru-frames@73702` vs `native-v4`, leg 2) as an identified unscored deal,
  since it timed out at both 120 s and 300 s on the same action prefix. Taken
  in the plan as the recommended direction so the remaining deals finish;
  alternative passed over: a third, separately declared scoring protocol.
- **Taken:** remove `promotion()`/`chosen` from the active reader; report the
  pre-registered rule as a historical comparator only (ml-research direction
  against frozen switch rules). The directed Transformer/frames-off default
  stands on its own evidence.

## MTG-737 sync onto 7779223640

The task-local plan, decisions, concept-review pair, and tour stay with MTG-737.
The incoming MTG-227 scratch versions remain in `main` history. The ledger keeps
both the incoming FRA/VOW curriculum row and the Scene encoder verdicts.

## MTG-737 sync onto 3e8d6020e2

Keep the Scene questions and tour at their Task paths. MTG-740's questions
and tour remain in its main commit. Retain all three mirror-study ledger
rows and both Scene verdicts. The writer archive stays pinned.

## MTG-737 pass 8 verification and resume

The complete-deal display and reader landed in `a66880ac14`. The exact
pass-base verifier from `5bf8ee4406` passed 239 focused tests in 211.127 s,
including its dev wheel build. The seven directed reader and declaration
fixtures passed in 55.11 s of pytest time. The API snapshot matched, 51
package-boundary tests passed in 60.47 s, the Etude declaration check passed,
and the Etude page built from the local track. After sync `cd04f8311e`,
three directed reader and report tests passed in 23.60 s.

The first equal-time start opened a declaration with no outcomes but stopped
because the allocation output directory was missing. Preserve that empty
declaration under `interrupted-attempts/`; create the directory before play.
The retryability fix in `6085c76909` treats an interrupted worker's row
(`matches.retry`) as still pending and keeps actual game errors and delivered
timeouts sealed. Its three directed fixtures passed in 8.58 s after sync.
The exact-base verifier from `cd04f8311e` passed the five context-doc checks
in 1.323 s. For a later stage, overlay the corrected `score_endpoint.py`
from `6085c76909` onto the writer archive. It changes orchestration only.
Do not replace the frozen experiment module or replay deal 40939.

Equal-time run `tla-scene-encoder-2x2-equal-time-300s-4dd734f608e5` scored
all 257 outstanding replay-verified deals (1,028 legs) in 1,242 scoring
seconds and 1,256.10 s end to end. The four-worker command reported about
13.88 GiB maximum RSS. Coverage reached 1,279/1,280, with only deal 40939
unscored. The first clean readout is `readout-pass8-equal-time.json` under
the study directory. It also records the expected equal-update copy of
the exception and zero failed Command replays.

FDN run `tla-scene-encoder-2x2-fdn-300s-a284008f3f7c` sealed 231 valid deals
(924 legs), including its own 40939. It stopped via SIGTERM after 471.60 s
at the pass boundary. Etude retained 921 retryable interruption rows, and
the reader classifies them as pending. The same stage command resumes them
without replaying the 231 delivered deals. No scoring workers remain.
The updated `readout-300s.json` and `tables-300s.md` match the committed
report. Coverage is 1,024/1,024 early, 1,279/1,280 equal-time, 231/1,152
FDN, 127/1,280 equal-update and 0/128 own-u50. Only the two TLA occurrences
of 40939 are invalid and there are zero failed Command replays.
The prior amended readout is preserved as `readout-pass7-300s.json`.
Main advanced to `53d535a912` during FDN scoring, after the sync through
`3e8d6020e2`. The next Graph sync can take it without changing the archive.

## MTG-737 sync onto 53d535a912

Keep the root scratch files scoped to the Scene study. The incoming MTG-764
review and decisions remain in `53d535a912`. Keep its prepare-spell identity
changes and Scene fixture assertions alongside the branch's cast projection
and Transformer changes. No conformance receipts changed in this sync.

## MTG-737 pass 9 FDN completion

Pass start `3779117c0b` after sync to `53d535a912`. The archive's
experiment blob, extension SHA-256 and amended fingerprint all matched the
pass 7 pins. Left the archived declaration and callbacks unchanged. Used the
same four-worker invocation with repeated `--stage` arguments to proceed
from FDN to equal-update and own-u50 without restarting the writer.

The FDN continuation `tla-scene-encoder-2x2-fdn-300s-906b9146b267` sealed
921 deals (3,684 legs) in 2,821 scoring seconds. Along with the 231 earlier
deals, FDN is 1,152/1,152 under the amended environment, with zero unscored
deals and zero failed Command replays. The independent FDN 40939 stayed
sealed. The complete FDN readout is in `readout-pass9-fdn.json` and
`tables-pass9-fdn.md` under the study directory. They preserve the two
invalid TLA occurrences and show zero vocabulary keys rebound to zero
across the eight FDN checkpoints.

The pass-8 snapshot is retained as `readout-pass8-300s.json`. The exact-base
verifier from `3779117c0b` passed 240 selected tests in 54.822 s against the
complete FDN tables, including its dev wheel package step. Engine Budget
remains with CI.

## MTG-737 sync onto 7ecaa35f17

Keep the Scene plan, decisions, review pages, and tour in the active scratch
slots. The incoming FIN versions remain in `7ecaa35f17`, with its detailed
plan in `scratch/plan.md`. Keep main's float64 stacking oracle across both
Scene encoders and both card-frame settings. The incoming FIN conformance
receipts remain intact and no branch receipts are superseded.

## MTG-737 pass 10 evidence handoff

Pass start `0314877291`. Reuse the sync step's dev build (4m 20s, two Cargo
jobs) and its eight passing single-process battlefield and sideboard
stacking cases (15.45s). The merge kept main's activation spending and
keyword-expiry test alongside the shared `CastPrice` and Iroh test.

Published the original readout bytes. A fetch with the destination absent
and a temporary empty cache downloaded 1,097,626 bytes from R2 in 1.21s and
matched SHA-256 `fd9ae1df1ffb1767463b2f1340ef97da6663f0e88fae2e598ff2e1435673f5db`.
The equal-update Transformer/GRU frames-off entry for seed 73701, deal
40939 names run `ab2c84d7f832` and the amended TLA environment. Both
GRU-frames/native-v4 seed-73702 entries for deal 40939 record invalid leg
2 with its timeout, no score, and no failed replay. No scoring reran.
`tests/infra/test_experiment_data_untracked.py` passed in 0.09s.

`uv run --no-sync python scripts/verify_plan.py run --base 0314877291`
selected a second dev build and four representative integration files.
Stopped that build when the shared host's load average reached 110.
There is no verifier receipt for this publication diff. Engine Budget
and exact-base integration stay with CI.

## MTG-737 compression

Treat the prepared program schedule as private to its policy. The GRU and
Transformer share checkpoint-level projection names and keep their own token
ordering. Use the pinned writer and declaration blob above for the sealed study.

Seventeen single-worker fixtures passed across program packing, checkpoint
loading, CPU fused-Adam parity, grid admission and complete-deal accounting.
A direct comparison with c1765c7005 matched every seeded state-dict key and
tensor, legal logits and critic value on a fixed CPU position for all three
encoders with both frame layouts. The recorded Blackwell gate supplies the
GPU evidence.

## MTG-737 publication scope

Keep the active Scene plan, review page, and tour in their shared slots.
Preserve main's decision notes unchanged and append only the Scene decisions.
Copies of other Tasks' notes from earlier syncs remain in branch history.
Publish with deal 40939 marked unavailable in both affected panels and leave
acceptance of that exception to ship-review. Do not resume scoring.

Publication review synced cleanly onto main at `7ecaa35f17`. The focused
single-worker suites passed 93 tests. Four CUDA cases skipped locally and
are covered by the recorded Blackwell gate. The public API snapshot, initial
Etude declaration check, and Rust format check passed. The sealed readout
matches the manifest and accounts for 4,862 scored entries and two timeout
entries for the same deal. Engine Budget and exact-base integration are
still CI checks.
