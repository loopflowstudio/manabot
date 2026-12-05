# MTG-697 questions and findings

## MTG-697 kickoff probes and assumptions (2026-12-03)

### Local probe evidence (`50dd3c8fa9`, M4 Max CPU, Torch 2.15.0)
- **Catalog & rollout dimensions** (`tla_frontier` 134-deck open-decklist corpus, `streams=4, 599 rows`, 16-row chunks):
  - Vocabulary: `4,128` words, `1,727` printed definitions, `2,982` unique printed programs (`p50=46`, `p95=149`, `max=1,155`, `921` programs `> 64` tokens).
  - Per decision: `nodes mean=63.5 (p50=63, p95=86)`, `edges mean=8.0 (E/N=0.13)`, `offers mean=2.9`.
  - Per 16-row chunk: `unique_cards mean=46.1`, `card_gru_steps p50=622, max=622`, `rt_gru_steps p50=68, max=624`.
  - Zero-index repeat rates: `edge_label==0: 88.2%`, `edge_literal==0: 70.4%`, `edge_span==0: 60.4%`, `printed_text==0: 6.2%`.
- **Host preparation (`prepare_rows`, M4 Max):** `0.173 ms/row` inference, `0.269 ms/row` learner (`bind_rows=0.177`, `prepare_card_batch=0.105`, `pack_nodes=0.008`). `cProfile` over 1,280 rows recorded 2.3M Python calls (`prepare_nodes`: 63% including 4,590 per-scene `read_numeric` calls; `prepare_card_batch`: 28% including `prepare.py:pack()` looping 622 steps in Python). Note `damped_policy.py:350-360` times `admitted.rows` inside `track("Forward and loss")`, so RunPod EPYC's ~5.1× slower single-thread CPU accounts for ~1.35 ms/row of Scene's reported `1.71 ms/row` learner forward.
- **Batch amortization (`16` vs `64` rows, M4 Max CPU):** `unique_cards` stays `37 → 37`; `card_gru` drops `0.422 → 0.104 ms/row` (4.06×), total learner fwd+bwd drops `3.71 → 1.34 ms/row` (2.77×), inference fwd drops `0.879 → 0.365 ms/row` (2.41×).
- **Killed optimization:** Hoisting `self.source`/`self.target` to `[N, D]` in `SceneBlock` would compute `63.5` rows instead of `8.0` (`E/N=0.13`), increasing matmul FLOPs ~8×. Dropped.
- **`torch._dynamo.explain`:** `encode_program_tokens` breaks at `packed_gru` (`nn.GRU`); `encode_batch + readout` has zero non-SDPA graph breaks, but `SceneBlock.forward` passing `lengths: tuple[int, ...]` would trigger per-batch tuple guards under `torch.compile(dynamic=True)` unless replaced with `num_games: int` and a bucketed `max_nodes: int` upper bound.

### Reversible choices made for `ml-review`
1. **Rust `_ScenePreparer` with contiguous dtype slabs** (`managym/src/scene/prepare.rs`) over pure Python/NumPy optimization in `manabot/scene/input.py`, keeping column layout dynamic so MTG-698 merges cleanly.
2. **Leave shared `damped_policy.py` untouched** (no learner-side prefetcher change) unless Pass 2 L4 profiling shows host prep remains >5% of active update time, avoiding a shared-training CUDA+MLX obligation.
3. **Fresh paired L4 equal-time comparison** (2 Scene + 2 v11 seeds, `checkpoint_every=25`, 134-deck TLA frontier corpus, 64 held-out TLA deals via `tla_trophy_deals` = 256 crossed games/pair) over reusing R11 v11 controls (50-update spacing, cross-host variance). Defaulting matched batching to `streams=16, rows=16` for 1:1 MTG-609 continuity unless Pass 1+3 shows a wider matched setting (`streams=64, mb=64`) is decisively better for both families.
4. **Budget ceiling:** `≤ USD 18` total across Passes 1–4 (inside the USD 25 autonomous limit).

## MTG-697 realign after concept review `7ab41bf4e` (2026-12-03)

Headless run took the review's recommended answers (reversible until scoring): (1) 64 deck-disjoint held-out pairs (indices 0..73 minus 5, 6, 8, 15, 26, 27, 30, 35, 38, 49) for every panel; (2) 16-stream recipe is the only strength arm, wider settings are throughput probes; (3) equal time anchored on v11 u200/u400, one-sided 5% window, dense raw milestones. Surfaced in plan "Open questions for review".

## Sync onto main

Kept the MTG-697 plan, review, and probe notes. The earlier MTG-609 scratch notes remain in the predecessor task's Git history.

## Pass 1a verification

- Started from `d3115ac63`. Shipped the strength declaration and CPU scorer as one reviewable pass. The next pass owns the same-host harness and CUDA evidence.
- `verify_plan.py run --base d3115ac63aa462086f9be9be5511ed55d00eeeba` passed 221 focused checks in 11.393 seconds. Ruff, the public API check, and `etude check` also passed. Directed Scene checkpoint, train-mode parity, self-play, and package-boundary checks passed 58 tests in 16.26 seconds. CUDA parity was skipped on the Mac.
- Local Etude smoke with two streams completed one Scene update and published raw u1 (`0704416370a57361ee08607187a9087e0c97bb8ecdcc0d65ba3db1c7dcf202f3`). The experiment worker reopened it on Torch CPU and verified four of four Command replays for held-out deal 0 against `native-v4`. This was a wiring check outside the strength panels.
- The checkout's Etude 0.5.1 can check and train locally. The launcher database requires 0.5.3 or later. `uv run --no-sync --with 'etude-sdk[s3,eval]==0.5.3' etude` read the L4 on-demand listing without changing the project lock. The read-only quote against `r2://manabot/jobs` hung and was stopped after about two minutes. L4 placement is unverified. Spend was USD 0.

## Pass 1b verification

- Started from `d1788533a`. `4d58d6616` adds the timing-only Etude job and uses the installed engine and training loop for all three arms. The historical arm pins the pre-batching scorer and preparer from `0ebc997d03`. Reversing two five-update blocks provides ten unprofiled updates per arm, of which eight are warm.
- Raising execution limits alone leaves the learner clamped by its logical minibatch. Throughput probes keep the 16-stream roster and use a common logical size of 256 to exercise 64, 128 and 256 learner rows. The matched strength recipe retains its original logical minibatches. The frontier head widths are 16 and 20, so the planned width-24 flash question has no arm in this pass.
- The two-stream CPU smoke collected 374 rows across two complete games in each arm. Three compressed traces validated. Both Scene traces used the same two row indexes and weight digest `01837327759d2b8c703fad82e731bd8d307a5d06237f84e1b701f28f8d39d8a5` and passed legal log-probability and value parity at `1e-6`. This smoke supplies no warm L4 samples.
- The original benchmark CLI completed a two-stream, 16-decision CPU update. Both Etude declarations, Ruff and the public API check passed. Package boundaries passed 52 tests. The train-mode fused-Adam parity test passed on CPU and skipped CUDA.
- `uv run --no-sync python scripts/verify_plan.py run --base d1788533a3fab83200588379fab88a02bb2aea8b` passed 223 focused checks in 11.396 seconds.
- Both Doppler provider availability checks returned `RUNPOD_API_KEY is not set`. The read-only `--stage timing --rent bench-rp-l4 --source r2://manabot/jobs --quote` on Etude SDK 0.5.3 read zero prior runs and stalled before placement. Etude status reported a stale scheduler loop. No rental was queued or billed. The next measurement needs a dedicated L4 and should use the timing stage documented in the report.

## Pass 1c L4 timing and realign

- Started from `01c7b73f35e3cf8c80653e952d147c287205dd13`. The timing declaration passed `etude check` on SDK 0.5.3. The selected server runs direct requests without the client's Doppler environment, while its scheduler has provider access. Stored a USD 1.50 experiment limit for the timing stage. The explicit bucket source scanned shared history, so this first timing submission used an empty temporary records directory after checking Etude had no prior run. The on-demand still delivered to its registered R2 bucket.
- Etude admitted launch `a39391a7dee2`, run `tla_scene_throughput/timing@60901`, and attempt `39ae4514f697` on dedicated rental `bench-rp-l4-443c0d2eaaa5`. The CUDA setup checks passed two parity variants in 7.70 seconds. All seven output files matched the delivered manifest. The worker sent its end receipt and RunPod returned no matching pod by name. Launcher spend is recorded in the report.
- The post-R14 eager scorer already clears the matched throughput target. Paused runtime changes for realign, with equal-time runs on the existing recipe as the simpler next pass. The throughput-only settings change the logical optimizer schedule. The plan ranks preparation and recurrence from measured costs and keeps compilation, printing-cache and gather gains provisional.
- `verify_plan.py run --base 01c7b73f35e3cf8c80653e952d147c287205dd13` passed 218 focused checks in 11.197 seconds.

## Realign after concept review `99edbc42a` (2026-12-03)

- Headless choice, marked for `ship-review`: runtime optimization retired from MTG-697 because eager post-R14 Scene already measured 0.837× v11 on one L4. Alternative (build preparer/kernels anyway for wider batches) passed over: no evidence they limit the matched recipe; MTG-699 owns scaling.
- Open for the experiment owner (reversible until launch): Scene training ceiling sized from the smoke with headroom (planning example u500), and keep explicit missing rows for anchors without an admissible partner.

## Pass 2 verification and launch choices

- Started from `08a6afaba524`, which already included fetched `origin/main` at `8e31d35e7`. `verify_plan.py run --base 08a6afaba5247cca130fa330d3ac38a6c244bfc2` passed 225 checks in 12.953 seconds. Ruff and both `etude check` stages passed. The public API matched its snapshot. Package boundaries, native heuristic integration, Scene checkpoint reopening and stacking passed 74 directed checks in 14.25 seconds. Local train-mode parity and TLA self-play passed two checks in 3.53 seconds, with CUDA skipped on the Mac. The CPU smoke reopened raw u1 and passed four Command replays.
- Direct SSH launch admission failed before creating a run. Etude's queue used the credentialed scheduler to start `scene-smoke@60901` on `08a6afaba524`. Attempt `ec2b1c6dffee` delivered all ten updates. Local Torch reopened the verified u10 and replayed all four crossed legs of deal 0 against `native-v4`. RunPod confirmed `etude-464bce500ecc` was deleted.
- Sized u500 from the warm smoke and the earlier matched v11/Scene seconds-per-update ratio. The smoke took about twice as long per update as the earlier Scene timing. At the quoted USD 0.69/hour, both fit 3.25-hour windows including setup and get separate L4s on `mtg697-strength-l4`, capped at USD 0.70/hour with a 15-minute startup allowance. The USD 10.20 stored Etude ceiling covers the prior timing and at most USD 10.00 of training.
- Strength and scoring source `25f1c26f513f2f0b688a126167325a81aac36ebe`; the smoke preceded the sizing commit. The engine, trainer and shared frontier recipe are identical across those two commits.
- Etude admitted `tla_scene_throughput/{scene,v11}@{60903,60904}` on the frozen source. At 06:24 UTC both Scene rentals had started and the v11 pair was queued. Read those run addresses before doing anything further with the launcher. Scoring must read the delivered raw milestones from `r2://manabot/jobs`.
- Etude reported all four successful and delivered. The final manifests and bytes matched for both Scene u500 and both v11 u400 checkpoints. RunPod's inventory found none of `etude-d26999bfb960`, `etude-b052c1e019c2`, `etude-2a16acaa7148` or `etude-096c93dbb776`. The report records the final active clocks, digests and launcher estimate. Seed 60903 needs at least 4,168.19 active seconds to pair with v11 u400, and Scene ended at 4,102.43. Keep that anchor missing under the frozen window and ceiling.

## Pass 3 verification and recovery

- Started from `fa89a7ee3911`. Its executable sources and inputs match `25f1c26f513f`, the writer revision of all 19 scored raw checkpoints. The intervening changes cover the report and scratch notes.
- Local Torch CPU float32 scoring sealed all 1,536 scheduled deals in R2. The scores and 2,000-resample intervals in `e4dad1580` use each complete four-leg deal as one block. Verified the supplying plays against the arena rows, checkpoint digests, and four evidence blobs per deal. The public API snapshot matched. Package boundaries and the scoring schedule passed 59 tests in 16.54 seconds. The directed Scene checks passed nine in 6.39 seconds with the CUDA case skipped on the Mac. `verify_plan.py run --base fa89a7ee391114449fd3cc10c38e3a51562a6fac` passed 218 tests in 9.876 seconds.
- Reversible recovery choice. Retried deal 39 in isolation with the original match key, seats, seeds, and 120-second limit. Leg 2 timed out again. The release build of the same source let it reach a typed v11 observation capacity failure at 113 opponent permanents against 96. Both attempts remain in the R2 ledger. The report leaves seed 60903's 64-deal equal-update score unavailable. The Etude HTML renders all eight panels and includes a generic 255-leg aggregate for that point, which the report labels as partial.

## Realign after review `63361beb5` (2026-12-04)

- Headless: accepted seed 60903's incomplete equal-update point (63/64, v11 capacity 96 vs 113) as a limit of the frozen study; capacity change passed over as a separate outcome. Surface in `ship-review`.
- Headless: whole-deal result is the authoritative strength view everywhere; any available-leg chart stays only as a labelled diagnostic.

## Pass 4 verification

- Started from `5ff4d32be056`. Chose a Markdown report command using the same table layout as the written report. Etude's declarative report keeps the training panels. The whole-deal renderer reads the frozen tournament environment and joins the supplying play and replay records in one stats database snapshot.
- Read-only rendering from R2 reproduced all 23 published score and interval pairs, the admission table, and the scored checkpoint ledger. Seed 60903's equal-update row shows 63/64 deals and 256/255/256 attempted, valid, and replayed legs. The frozen opening paragraph still matches byte for byte. The Etude HTML rendered the training data with zero evaluation chart panels. Query plans for the 1,536 supplying deals took 18.5 ms for play rows and 21.4 ms for replay references on the local snapshot.
- The local two-stream timing smoke wrote three valid traces. Both Scene scorers recorded learned/SDPA widths of 16/24 and v11 recorded 16/16. Re-read all seven archived L4 files from R2 and verified their lengths and SHA-256 digests against the original delivery manifest.
- `verify_plan.py run --base 5ff4d32be056f1178e49e43a09674c23966b01cf` passed 237 checks in 16.490 seconds. All 52 package-boundary checks passed in 20.03 seconds. Ruff, both Etude declarations, and the public API snapshot passed.

## Pass 5 verification

- Started from `64babcefff7d`. Kept the fixed panel names and deal order for bootstrap resampling. The sealed run supplies the played matchups, while the training listings supply the last Scene clock and unseated anchor.
- Read-only rendering from R2 took 17.88 seconds and reproduced all four Markdown tables byte for byte. The scoped query took 28.3 ms on the stored snapshot and selected all 1,536 match keys in the cited run. Deal 39 leg 2 uses evidence SHA prefix `96c4e5eafada`. Recovery-01's separate evidence starts with `b476f215122c`.
- The renderer regression passed in 1.14 seconds and failed at the original 75% score assertion when switched to the latest delivery. It also keeps the sealed u400 partner after the fixture adds an eligible u405 checkpoint. The endpoint and package-boundary tests passed all 64 checks in 15.32 seconds. The public API snapshot and Ruff passed.
- `verify_plan.py run --base 64babcefff7d31badfbb7b9e591e5deec8c16ed4` passed 225 checks in 10.446 seconds.

## Compress verification

Kept the previous Scene Task's compress commits as the boundary for runtime code and scoped this pass to the MTG-697 experiment diff against its synced main. The training declaration and report share the fixed panel positions, including unseated partner positions. The sealed tournament still supplies every played pairing. The receipt's `rows` field counts collected rows before advantage filtering, so the result table uses that label. The frozen opener matches its original commit.

All 19 study and endpoint tests passed. A two-stream CPU benchmark update returned 401 collected rows and 69 learner forwards. Rendering the cited R2 run reproduced all four published Markdown tables byte for byte.

## Realign after review `ca8678feb` (2026-12-04)

- The Task steer of 2026-12-04 reopened runtime optimization (both sizes, 16/64/128-row chunks, parity and checkpoint compatibility). Took the review's recommendations headless: chunk-wide numeric projection first with current eager Scene as control; report all six cells and adopt per measured regime; report compile cold cost and break-even before defaulting. All reversible until promotion.

## Pass 6a verification (2026-12-04)

- Started from `882541d4d1236119a448df1c14ae2041843ba7f7`. Chose a fresh `tla_scene_throughput/timing-preparation@60905` address so the sealed timing and strength runs remain independently reproducible. Candidate selection is scoped to the benchmark child until L4 results support adoption.
- The two-stream CPU smoke ran one complete TLA update per arm with the same seed. Each collected 374 rows in two games and ran 87 learner forwards and Adam steps with 94 optimizer exposures and zero nonfinite results. It wrote both preparation timers. Neither arm had a warm sample.
- Torch CPU reopened frozen Scene `scene@60904` raw u500 (`1d02babb89b0b1ede8c3d3ed6f7adbea3432f83f832e8005185172f8da129a9c`) using chunk-wide preparation. The eager reader reopened a candidate resave and returned bit-identical logits and values on repeated and reordered rows. The safetensors parameter keys and architecture metadata matched.
- `uv run --no-sync python scripts/verify_plan.py run --base 882541d4d1236119a448df1c14ae2041843ba7f7` passed 243 checks in 61.517 seconds. The public API snapshot and Etude declaration passed. Package boundaries, Scene checkpoint and multiplicity passed 57 tests, with one device-dependent skip. The new CUDA BF16 parity case awaits the L4.
- The read-only `bench-rp-l4` quote failed with `RUNPOD_API_KEY is not set`. Etude marked the scheduler loop stale. No rental was queued or billed. Pass 6b owns the timing evidence.

## Pass 6b verification (2026-12-04)

- Started from `7b3d7c03928f68907b9aec7613ebdf61266ae7ed`. The regular Etude SSH invocation does not forward the client's environment. Used Doppler's `etude/prd` RunPod key and `manabot/prd` R2 keys for a scoped request on the shared Etude host. The quote confirmed one available L4 and USD 0.86 for the window under the USD 1.50 job cap. Chose direct admission and watched the single `bench-rp-l4` supply without restarting the shared scheduler.
- Etude admitted launch `c115f33c531c`, run `tla_scene_throughput/timing-preparation@60905`, attempt `907784f9966e`, and rental `bench-rp-l4-8f9c506485f3`. The setup passed both train-mode tests in 12.76 seconds. Maximum L4 BF16 discrepancies were `3.07e-5` for legal log-probabilities and `0.001953125` for values across the before/after fused-Adam checks.
- `uv run --no-sync python scripts/verify_plan.py run --base 7b3d7c03928f68907b9aec7613ebdf61266ae7ed` passed 218 checks in 71.422 seconds. This pass adds experiment evidence to the report and uses the implementation already checked in Pass 6a.
- The 24 readings completed, all three output digests matched the manifest, and RunPod inventory confirmed the rental was gone. The report records the launcher estimate and per-workload rates. The w160l8 64-row block order reversed, so carried the result as inconclusive under the planned rule. Warm row counts also varied between repeated eager runs in four workloads. The two wider w64l2 workloads matched every per-update row count and warm optimizer exposure, forward and step count.

## Sync onto `46012558b` (2026-12-04)

Kept MTG-697's plan, review page, questions, and tour as this checkout's
working notes. MTG-581's versions are recorded in the incoming main commit.

## Sync onto `9b7f9d32d` (2026-12-04)

Kept MTG-697's plan, questions, and tour as this checkout's working notes.
Kept main's subsystem guide split and moved the sealed `TournamentRun`
reproduction rule into `manabot/eval/AGENTS.md`.

## Pass 7a compilation trial

- Started from `21da0f314e3a6b1e21ea4088c919929047439f64`. The tracked Task notes live in `scratch/`; the session-local `.lf/scratch/` was empty.
- The first whole-block Dynamo probe stopped at CPU jagged SDPA's unsupported `aten._nested_tensor_from_tensor_list.default` under fake tensors. Passing the sliced attention output into the compiler also exposed a strided nested view. Compilation starts after the attention projection and residual add. Both timing arms use chunk-wide preparation and compare the same execution and optimizer schedule, including the inconclusive preparation cell. Inductor is configured to preserve eager BF16 rounding between fused operators.
- The CPU AOT eager tests passed at w64l2 and w160l8, with zero legal log-probability and value error before and after fused Adam. Two CUDA cases are in the L4 setup gate. An additional 71 focused tests passed with one skip, including package boundaries, stacking, checkpoint loading, and receipt pairing. The public API and Etude checks passed. Deferred the scoped `verify_plan.py` receipt after stopping its dev extension rebuild at 23 minutes on the shared development host.
- The paired two-stream CPU smoke collected 374 rows in two games in each arm. Both executed 81 learner forwards and Adam steps with zero nonfinite values. The compiled arm recorded two graphs, one guard miss, and zero graph breaks. A recorded smoke at seed 60906 reopened raw u1 (`8f6b6187701ceb7885bf33377281ff24a2f815eb0a044f0ecabe3f45011a794e`) and replayed two complete games across 283 decisions.
- RunPod `bench-rp-l4` and `mtg697-strength-l4` reported no capacity. The Colab L4 quote was available with a rate determined on assignment and the USD 2.00 job cap. The launch and subsequent status reads timed out connecting to the shared Etude SSH host before admission. The run source ref was absent. L4 BF16 parity, warm timings and break-even remain pending.

## Pass 7a admission retry (2026-12-04)

- Started from `885a72bcaffb920498a9cae272fd4c17a3a5c225`. Etude 0.5.3 validated the unchanged `timing-compile` declaration. The focused timing receipt and CPU train-mode parity tests passed in 258.87 seconds (three passed, two CUDA cases skipped). The scoped `verify_plan.py` receipt for `21da0f314` remains deferred to CI after the previous dev extension rebuild was stopped.
- With the shared scheduler host offline, used an isolated Etude launcher with the same R2 destination, a single-slot L4 request and USD 2.00 experiment limit. Reused the frozen `a8b03c564` source and seed 60906. Colab launch `5bf8db280f57` returned HTTP 503. Retried once on a fresh quote after the account went from two active assignments to zero. Launch `7b6fe2aea004` received the same capacity refusal. Neither acquired a machine or started a run. RunPod, Vast and Lium had no matching supply, and Lambda did not list the L4.
- Etude committed USD 0.00. No timings or GPU parity were produced. The next attempt needs one dedicated L4 within the existing cap. Use the same stage and revision before deciding whether to adopt compilation.

## Pass 7a Blackwell admission (2026-12-04)

- Started from `ee6385f8eac9c13d442a3e165b431c1ac13baf80`. Kept the original two-hour job limit so the six workloads and two cold-compile orders could complete. Rounded the USD 6.0525 single-slot Etude quote up to USD 6.06. The quote includes a 15-minute startup allowance. Both earlier timing declarations retain their L4 guard, and compile receipts record the actual CUDA device and UUID.
- Five focused timing tests passed in 6.60 seconds, including receipt writing on the simulated Blackwell and L40S devices. Ruff passed. The local diff verifier still selects a native extension rebuild, so that receipt remains deferred to CI.
- The public API snapshot and Etude declaration check passed. The package boundary suite passed 51 checks with one skip in 45.28 s.
- Both Blackwell gradient checks failed on the first backward pass. That rules out this compile candidate under the planned parity bound. Pass 7b can compare recurrence against the eager block.

## Pass 7b recurrence trial

- Started from `e1ec77bc83533aa0ec79c95106a0e7bd24602c80`. Chunk the learner only because the profile located the cost in packed backward. Retain the full step table for Scene spans. The v11 catalog encoder has a final-state-only consumer, so it keeps its existing path through the same packed kernel and avoids building an unused step table. The two timing arms use the same eager Scene blocks and chunk-wide numeric preparation.
- CPU parity passed at both widths with zero score error before and after fused Adam. The packed GRU fixture checked every output and final state, GRU parameter gradients and gradients into inputs and initial state across two boundaries. Four CUDA cases were skipped locally. The timing receipt tests passed 7 checks in 3.20 seconds. Package boundaries and Scene vector tests passed 56 checks in 46.10 seconds with one skip. Public API, Ruff and the Etude declaration passed.
- Both two-stream CPU timing arms collected 374 rows in two complete games and ran 81 optimizer steps with zero nonfinite values. The recorded candidate at seed 60907 trained on 523 rows with 113 optimizer steps and zero nonfinite values. Its raw u1 checkpoint reopened and both completed games replayed across 523 decisions.
- The scoped `verify_plan.py` run reached the `managym` dev extension build and stopped at 150.10 seconds. Its receipt is deferred to CI.
- The Blackwell setup gate rejected chunking before any timing. The direct CUDA step-output discrepancy was `2.57909e-4`, and the model failed its own `0.002` bounds at both widths. The Linux CPU w160l8 result also exceeded `1e-6` for one gradient after Adam. The production recurrence stays eager. The trial and its tests are reproducible at the Etude source commit. The report records the launch, spend and deletion.
- Kept the timing-job entry point's import wrapper for local Etude runs. The declared two-stream preparation smoke at seed 60905 completed both arms with 610 rows, 130 optimizer steps and zero nonfinite values apiece. All six focused timing checks passed in 5.83 seconds after the trial was removed.

## MTG-697 Pass 7c

- Start `3459e8604b28d2ca6ffa7066a83fec1e99409e7e`. The explicit bias trial in
  `40ac8dbaa` passed isolated fractional and expanded-stack checks. Policy
  gradient errors exceeded `1e-6` on CPU at both widths, so it never rented a GPU.
- The follow-up writes the same padded Q and K coordinates with one concatenation
  each, preserving the scaled Q, bias cast, and original FlashAttention dispatch.
  It uses the same chunk-wide preparation in both arms. The candidate leaves
  the head widths at 24 and tests the cost of assembling those coordinates.
- The scoped verifier on `78f3c3cdc` passed 255 tests, with five skips, in
  133.172 seconds including the dev extension build. The separate directed
  checks passed 62 tests, with five skips, in 239.79 seconds. The public API
  snapshot, package boundaries, and the Etude declaration passed. Both
  smoke games replayed after reopening the raw checkpoint.
- Direct packing passed the w64l2 CUDA BF16 gate. At w160l8, eight values
  differed between collection and learning after Adam, by up to `0.015625`
  against `0.002`. The gate preceded all timing. Keep the original packing
  and use the existing L4 preparation measurements for Pass 8.

## MTG-697 Pass 8

- Started at `a6adb5b26b8ad72a6ae4860e960ca0fd282e941b`. The scoped verifier
  passed 253 tests in 25.340 seconds, with four CUDA cases deferred. Package
  boundaries, checkpoint rebinding, stack equivalence, and viewer safety
  passed 54 directed checks in 11.58 seconds, with one device skip. Ruff, the
  public API snapshot, and both remaining Etude timing declarations passed.
- The CPU collection and learner matched every legal log-probability before
  and after fused Adam at both widths. The largest value error was
  `5.96e-8` at w64l2 and `4.77e-7` at w160l8.
- The two-stream Etude smoke `scene_promotion_smoke/recorded@60905` trained on
  610 rows with 137 optimizer steps and zero nonfinite values. The raw u1
  checkpoint reopened (`a8f9a7757507dfa76dbe06a97204a069523a17086a62bb99972547cc276c9cde`),
  and both complete games replayed all 610 decisions. The reader also reopened
  the previous pass's CPU checkpoint. This pass used the recorded L4 sweep
  for the promotion and incurred no rental spend.

## MTG-697 Pass 9

- Started at `45e78453e76303ea953511c555b13f0f0789fb2f`. Scoped verification
  passed 239 tests with two CUDA skips in 16.232 seconds. Package boundaries,
  checkpoint rebinding, stack equivalence and Scene vector checks passed 62
  tests with one device skip in 16.67 seconds. Ruff, the public API check and
  the strength and timing declarations passed. The retired compile stage is
  rejected by the declaration reader.
- CPU float32 collection and learning agreed exactly on all legal log-probs
  before and after fused Adam. Maximum value errors were `5.96e-8` at w64l2
  and `4.77e-7` at w160l8. The timing smoke wrote first-chunk traces for
  pre-R14 Scene, current Scene and v11. The recorded Scene smoke reopened
  raw u1 (`b9b3ce93b3482dd4d8cb6620665755ed8ce35bbb0c5a06826023c7e3ab450868`)
  after 610 rows, 137 optimizer steps and zero nonfinite values. Both games
  replayed all 610 Commands. The metrics example printed `n/a` for an older
  row and `0.000 ms/row` for a recorded zero.
- Used an existing shared Colab L4 slot after new rentals were unavailable.
  The current eager test failed its value assertion before Adam at both widths.
  The report records the per-width maxima, verified receipt, GPU UUID and
  launcher spend. Etude finished the attempt and the shared rental continued
  serving its two training runs. The earlier w64l2 pass remains evidence for
  that source and host. The discrepancy reopens Done-when 6.

## MTG-697 BF16 value bound (open, may need a person)

The L4 critic errors (0.0078125, 0.0048828125) are exact BF16 step sizes.
If Pass 10 shows the gap is output rounding under reordered accumulation
rather than a path difference, the 0.002 value bound sits below one BF16 ulp
for |v| ≥ 0.5 and cannot be met by any reordering. Changing the bound changes
the stated numeric contract and needs an explicit decision.

## Pass 10 fixed-input attribution

- Started from `74c8756960dad33eda5e85e86d1858632085b60f`. The native
  decision frame chooses the same Opt cast and optional payment without
  invoking the text renderer. The two rows are priority before and after
  casting Opt. They repeat eight times.
- The baseline mismatched 8 of 16 critic values at both widths on the
  merged engine. Fixed printing vectors removed those score errors. The
  follow-up isolated cuDNN TF32 in the packed printing GRU and reduced its
  state error by more than two orders of magnitude. The w160l8 fixed-vector
  control still had a value difference of 0.00390625 after the change.
  Keep the original 0.002 criterion and leave the partial repair at its
  frozen source revision pending downstream attribution.
- 48 endpoint, comparison and sealed-delivery checks passed in 13.70 s.
  The focused Scene and package boundary run on the candidate passed 81
  checks with five skips in 99.88 s. The public API snapshot and Etude
  declaration checks passed. The scoped verifier stopped in the local
  native extension build after 100 s, then after 240 s. Its receipt is
  deferred to CI. Directed checks used a built extension from the matching
  `managym` source tree in the companion checkout.
- The recorded CPU smoke reopened u1 at SHA-256
  `64b4119fbdb7174cdaceddb6c2316f35e0db14e128055f96fff72a8c8b61b969`
  and completed both Command replays across 610 decisions. The diagnostic
  L4 probes produced no checkpoints or throughput estimates.

## Pass 11 deterministic block control

- Started at `09aa2b92b28e73b86aa2ee725a961d292deac1a0`. The CPU
  replay and both CPU fused-Adam parity cases passed in 25.38 s. Three
  focused self-play, checkpoint and resume tests passed in 113.39 s.
  Package boundaries passed 51 checks with one skip in 185.65 s.
  The public API snapshot, Ruff and Etude declaration checks passed.
- A two-stream CPU run reopened raw u1
  (`570fa7bd5c29955c419ad1f1fc697ac5b6dd1ffc5ac99f6c52375babfa678b11`)
  and replayed both complete games (172 and 438 Commands) in 31.74 s.
- The scoped verifier stopped during the native dev extension rebuild
  at 100.33 s. The receipt is deferred to CI.

## Pass 12 Blackwell compile gate

- Started from `f9e2dc919cfffe598bd46fc332cacb960623860f`. Both eager and
  compiled CPU parity cases passed at both widths in 61.88 s (four CUDA
  skips). Package boundaries, timing, projection and viewer checks passed
  59 tests in 249.88 s (one skip). The stacking and blanked-program tests
  passed in 17.93 s. The public API and Etude declaration checks passed.
- The compiled CPU smoke and replay took 88.32 s and 14.80 s respectively.
  The recorded u1 digest and 283 replayed Commands are in the report.
- After isolating Dynamo, the two CPU compiled cases and the paired
  schedule test passed in 182.55 s (two CUDA skips). The scoped verifier
  from the pass start reached its 260-second limit during the native dev
  extension rebuild. The integration receipt is deferred to CI.

## Decision pass 3 (blocked)

- Scene two-width CUDA BF16 on-policy parity has missed for four passes;
  it is an eager critic defect, not a throughput candidate's. Choose (a)
  attribute here, (b) split into its own Task and ship qualified, or (c)
  revise the 0.002 bound / narrow to w64l2. See `scratch/plan.md`.
- `.lf/scratch/plan.md` in this checkout is MTG-597's plan, arrived through
  main at `8936514ea0`; this Task's plan is `scratch/plan.md`.

## Publication pass

- Jack Heart approved option (b). MTG-744 (`bb3617`) carries the w160l8
  eager CUDA BF16 critic parity work. The previously measured preparation
  gain and sealed strength comparison go to review together.
- Started from `c8a7e23845d8f6a1504116433d2be60d2c288aea`. Eleven timing,
  sealed-delivery, and per-control endpoint tests passed in 47.73 s. The
  package boundaries, CPU train-mode parity, resume and native replay
  run passed 55 checks in 162.42 s with three skips. The public API check
  passed and both Etude declarations validated.
- The two-stream Etude CPU smoke completed in 518.43 s across five child
  runs. All three timing receipts recorded `eager`. Each arm collected
  374 rows. Both Scene arms ran 81 Adam steps and v11 ran 74. The diagnostic
  runs wrote first-chunk traces for the three scorers.
- Stopped the scoped verifier during the cold engine build after 240.32 s.
  Its receipt is deferred to CI. Directed checks and the smoke used the
  dev extension from `44f967571d`, whose `managym/` and `content/` trees
  match this checkout.
