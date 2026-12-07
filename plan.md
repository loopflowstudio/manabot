# Storied layer-board measurement after #869

**Plan zero implementation slices.** Skipping every Storied check on the measured boards without Storied eliminated zero layer evaluations. Each search seed and each Sin resolution size gave the same result. Keep the existing effective-keyword check and its timing before trigger matching and state-based actions.

| Workload | Evaluations first requested by Storied | Total evaluations with the rule | Total with the check bypassed |
| --- | ---: | ---: | ---: |
| 512 curated games | 76,449 | 216,437 | 216,437 |
| Search-64, seed 1 | 971,781 | 3,003,335 | 3,003,335 |
| Search-64, seed 2 | 822,440 | 2,455,927 | 2,455,927 |
| Search-64, seed 3 | 613,004 | 1,916,667 | 1,916,667 |
| Sin resolving, 4 / 8 / 16 lands | 8 / 16 / 32 | 12 / 24 / 48 | 12 / 24 / 48 |

## Why the profiles charge Storied

On the unmodified merge commit e707554f87, 160/3,622 step samples (4.42%) and 1,172/15,684 search samples (7.47%) were under sync_enduring_story. Of these, 150 and 1,114 included compute_board. This reproduces the earlier attribution on 19a1d422bd.

During event draining, pending_events_mut preserves layer revisions. Ordinary trigger matching then calls trigger_index. Invalidating the board also invalidates that index, whose builder needs the board. In the steps profile, compute_board stacks with trigger_index as their next visible caller went from zero to 96 samples when Storied was bypassed. At an instruction boundary, sync_day_night immediately follows sync_enduring_story and reads the same board. During stabilization day/night reads it first.

Of 2,407,225 search evaluations first requested by Storied, 1,813,316 occurred while draining events and 593,909 at instruction boundaries. Stabilization initiated zero. Active diagnostics saw no effective Storied in 31,869,337 search calls or 868,344 step calls. The raw step and search traces retained all legal choices and native trivial skipping. A production absence predicate would need to handle grants, copies, phasing, loss of abilities and changes of controller. Even a free predicate saved zero rebuilds on these fixtures.

## Checks and measurements

One dedicated RunPod rental, AMD EPYC 7443P, rustc 1.100.1. The control is the unchanged checkout. The measurement candidate omitted the rule entirely on the verified negative fixtures. Both used workspace default members, locked dependencies, default allocator and normal release optimization. Builds and measurements ran serially. Clean timing and external gperftools sampling used the same saved release executables. Only the separate board counters and bench_states runs enabled the benchmark feature.

- **Steps.** Both executables returned 113,735 steps, zero capped games and digest 4384023519714133525. Median user CPU across three runs was 6.81 s for control and 6.51 s for bypass.
- **Search.** All 120 action counts, 22,016 simulations, zero caps and full ordered score digests matched. Seed digests were 5846306511490100383, 6849724801651806960 and 874563612510166907. Summed reply time was 147.858 s for control and 145.757 s for bypass, one timing run each. These times include eliminating the check itself and potential binary layout effects.
- **Instructions.** The rental denied hardware retired-instruction events. The native timing runs used 99% CPU with no cgroup throttling. Cachegrind counted 36,768,058,592 versus 36,707,535,248 guest instructions across the full step workload, a 0.165% reduction for eliminating the entire check. This software count and the CPU profiles are separate from native timing.
- **Sin.** At sizes 4/8/16, active and bypassed resolutions allocated exactly 482/901/1,751 times. In the repeated resolution-only checks, the size-16 median times ranged from 0.252–0.270 ms active and 0.239–0.253 ms bypassed. Both arms reproduced the same state and legal decision surfaces across sizes. The aggregate BLAKE3 was 5724a8042bb42ccaddff6406157a293110418fdcd17926c6b7847b40029b341b.
- **Positive control.** Bifur resolving saw effective Storied on all seven checks and built one layer board at each size with the real rule. Ten named Storied-related debug fixtures passed on the identical Git tree in #869, including Bifur matching its own entry, both controllers qualifying, ability loss and the legend rule. The matching lines are in measure/base-debug-fixtures.txt. [Rust tests](https://github.com/manabot-community/manabot/actions/runs/47727911323/job/146330850555)

The exact Cargo commands, disposable patch, outputs and folded CPU stacks are in measure/. Run `uv run --no-project python .lf/scratch/measure/verify.py` from the repository root to check the receipts. The repository workflow validator fails on an existing schema mismatch. lf 0.16.1 emits breakpoint steps and omits the interactive field expected by scripts/check_loopflow_workflows.py. Details are in measure/workflows.log.
