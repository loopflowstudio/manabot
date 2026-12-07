# Printed characteristics in layer seed construction

**Plan zero implementation slices.** The current engine already reuses each permanent’s seed across board revisions and search forks. Sharing the printed view across incarnations saved 0.24% of guest instructions on the full step workload. Native step timings overlapped, and the candidate failed to show a repeatable search win. Keep the existing engine default and performance baseline.

## Where the CPU time went

Base commit `9d33ecd54ece0fc85cd038a5382fe9c49d84ba43`, release workspace defaults. External gperftools sampling used the same executables as the clean runs, in separate invocations. Each count includes the named function’s callees, so columns can overlap.

| Workload | Total samples | build_seed | compute_board | priority_action_space | Other prominent work |
|---|---:|---:|---:|---:|---|
| 512 curated games | 1,923 | 11 (0.57%) | 194 (10.1%) | 383 (19.9%) | Observation::try_new, 594 (30.9%) |
| Search-64, three seeds × 40 decisions | 44,152 | 361 (0.82%) | 7,587 (17.2%) | 13,732 (31.1%) | 79 seed samples included creature-type derivation and 62 included printed trigger construction |

The earlier SOS estimates were 10.5% for steps and 15.7% for search. Both current profiles place the whole seed builder below 1%. The 79 and 62 samples are respectively 0.18% and 0.14% of total search samples. Recounting the independent release profiles from Task ffa91c on e707554f87 also gives small whole-program shares (20/3,622 and 136/15,684). See `managym/src/flow/layers.rs`, where `evaluate_board` checks definition, incarnation, timestamp, entry choice and controller before calling `build_seed`.

## Same-host candidate

The disposable [patch](measure/printed-view.patch) shared the completed `Arc<Characteristics>` for an unchosen catalog face. It checked the exact printed Arc behind the definition ID before sharing, removing repeated ability, name and subtype clones, creature-type classification, and view finalization on hits. The raw debug evaluator, chosen entrants and noncatalog faces retained fresh construction. Source objects, node keys, static plans, controller and timestamps remained per incarnation. No rule, legal offer, observation, trivial-skip setting or debug assertion was changed.

| Full workload | Base | Candidate | Interpretation |
|---|---:|---:|---|
| Steps, guest instructions | 35,894,709,658 | 35,809,806,976 | 84,902,682 fewer, or 0.237% |
| Steps, median elapsed across three runs | 7.552 s | 7.603 s | Base range 7.176–7.651 s, candidate 7.237–7.633 s |
| Search, first pair, base first | 166.744 s | 174.283 s | Candidate took 4.52% longer across the three seeds |
| Search, reversed order on CPU 0 | 175.194 s | 174.992 s | Candidate took 0.12% less time. The first pair’s difference did not repeat |

Hardware instruction events were denied by the rental. Cachegrind counted guest instructions with cache and branch simulation disabled in a separate full run. Native measurements used the uninstrumented release binaries. The comparison ran on one AMD EPYC 7742 rental with rustc 1.100.1, the locked workspace dependency set, default allocator, two Cargo jobs and one workload at a time. Peak native benchmark RSS was about 60 MiB. Native runs recorded zero cgroup throttling.

## Board scaling

The three requested states ran at 4, 8 and 16 copies. A cold board read invalidates the board but retains source seeds. All 99 characteristics and single-step rows built zero seeds in the measured operation. Both arms allocated exactly the same number of times and bytes in every row. The priority characteristics read allocated 5/6/7 times for each duplicate state and 11/22/35 for diverse statics. Sharing views cannot reduce those counts.

Search does create new permanents. Each table cell sums the five bounded search checkpoints at that size.

| State | Seed builds, sizes 4 / 8 / 16 | Allocations avoided, sizes 4 / 8 / 16 |
|---|---:|---:|
| Diverse statics | 8 / 7 / 8 | 56 / 49 / 56 |
| Duplicate creatures | 25 / 24 / 18 | 168 / 168 / 126 |
| Duplicate tokens | 25 / 24 / 23 | 175 / 168 / 161 |

Across 45 search rows, the candidate saved 1,127 of 241,537 allocations (0.47%) and 120,428 of 55,545,672 allocated bytes (0.22%). All 26 rows that built seeds saved allocations. As boards grew, the number of new seeds stayed roughly flat. The combined state profile had only 177 samples, with zero in the seed builder. The exact work counters carry the scaling conclusion.

## Verification

The 512 games ended with 113,735 steps, zero caps and digest 4384023519714133525. Both arms matched all three committed search digests (5846306511490100383, 6849724801651806960 and 874563612510166907), every full ordered BLAKE3 score digest, every legal-action count, 22,016 simulations and zero cap hits. At all three board sizes the complete state-output digests and work counters matched. The combined 144-row digest was `97278027499b0742eb4f4a9e3ed247f865302d374e63f1f70638f98385ad48bf`.

Run `uv run --no-project python .lf/scratch/measure/verify.py` from the repository root. The [base](measure/run-base.sh), [candidate](measure/run-probe.sh) and [search repeat](measure/repeat-search.sh) commands are beside the JSONL, timing and compressed stack receipts under `measure/`. RunPod confirmed [termination](measure/rental-termination.txt) after receipt verification. The candidate remains a scratch patch. The tracked checkout has no changes.

The workflow validator encountered the existing installed-lf schema mismatch (missing `interactive` and unsupported breakpoint step kind). The [validator log](measure/workflows.log) records the failure. There are no tracked workflow edits.
