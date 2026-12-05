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

# MTG-712 Slice 1 assumptions

- `LibraryLook` is derived from the live reveal ledger (`was_revealed_in_library`)
  rather than the planned `EffectFrame.this_way_revealed` flag: one source of
  truth, no new frame state. `LibraryTop` private looks keep `look: None` so
  existing decision digests do not move.
- Delivery Moogle's "library and/or graveyard" branch searches the library
  first (may fail to find, CR 701.23b) and then offers the graveyard with
  `min: 0`; the graveyard-only mode keeps `min: 1`. Reversible if review wants
  the fallback mandatory.

## MTG-712 Slice 2 (Opera Love Song)

- XMage's `UntilNextEndStepTest` checks a +1/+1 boost with `Duration.UntilYourNextEndStep`; managym has the duration only for play grants. The eight ledger rows cite the permission test as `tested` because the CR 513.1 timing windows are identical. A continuous-effect duration of the same name waits for a card that needs it.
- `until_your_next_end_step` is a new additive boolean on cast permissions, like `pay_life`, rather than a named duration enum on the view (the deferred cost/duration-by-name reshape stays its own change).

## MTG-712 Slice 3 (The Gold Saucer)

- Coin flips are a verb plus a condition (`Effect::FlipCoin`, `Condition::WonFlip` read through `Effect::If`) instead of the planned `FlipCoin { on_win, on_lose }`: the card guide's "a verb that depends on its result is an `If` composition" rule (like `Condition::Moved`), no new nested-effect walkers, and "if you lose the flip" is `Condition::not(WonFlip)`. The result lives in `EffectFrame.won_flip` (scope-local like `moved`; a bool in existing padding, `size_of` checks pass).
- No forced-flip override hook: tests reseed the rules RNG (`Game::reseed`) over 16 seeds and assert both outcomes occur and replay identically. A CR 705.3 forced-win effect (Edgar) would add its override inside `Game::flip_coin`.
- `GameEvent::CoinFlipped` has no Academy presentation line or policy event row yet (explicit `return vec![]` beside `Proliferated`); the flip's consequence (a Treasure) is visible. Adding a `Flipped` presentation kind touches the experience schema, Python and Academy; left for the final slice or review to decide.

## MTG-712 Slice 6

- Elixir's "diverted by a replacement" subcase has no directed test: no
  catalog card replaces a graveyard-to-library move (Rest in Peace is not
  defined, and it only affects moves into a graveyard). The
  `in_zone: Some(Library)` filter is the same one milled-card counts use.
- `CountersRemovedThisWay` totals every `RemoveCounters` in the scope rather
  than only the latest one, because the kind-choice loop continues as
  further `RemoveCounters { chosen: Some(_) }` instructions. Selection scopes
  start their own count, so Garnet reads only its removals.

## MTG-712 Slice 7

- Qutrub Forayer's test covers noncombat damage (Lightning Bolt) only. The
  predicate reads the same `taken_this_turn` bit that combat damage sets, and
  prevented damage never sets it (`take_damage` records only positive
  amounts), so no separate combat or prevention subcase was added.
- `ObjectSelector::AttachedTo` is unsupported in layer value evaluation (the
  `LayerValueEnv` falls through to `None`); no static ability uses it. Add a
  layer arm and an attachment read dependency when one does.
- The first damage to a permanent each turn now advances `revisions.history`.
  Check the engine-budget run for any cost from evicting history-reading
  layer boards at that point.
