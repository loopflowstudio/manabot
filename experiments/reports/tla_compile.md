# CUDA self-play forward compilation

This timing experiment compares eager Torch with Inductor (`dynamic=True`) on the tensor body of `forward_distribution`. Both arms use 256-row optimizer minibatches, Rust host preparation and one dedicated L4. The first launch used the workload at `7b115505fe9ac5df36d0b4a000f2e2976557e2d2`. The comparison reran both arms on the synced engine. The approved rental ceiling is USD 10.

**Keep eager as the CUDA default.** Inductor saved 9.25–21.65 seconds per v3 update over u3–8. Startup kept eager ahead through update 8 in every complete pair, and Inductor exceeded the eager-repeat tolerance on fixed v3 inputs.

The first pass runs solo `tla-v3` (w384l8, 6×64) before `tla-v2` (w160l8, 5×32), with seeds 40901 and 40902. Each seed runs eager, compiled, compiled, eager in fresh processes with cold caches. It records eight updates per cell, including startup and the u3–8 window. The driver samples finished games at 0.2% and uses two Inductor compilation workers. Each cell retains its settings, original Etude rows, saved state, sampled games, process logs and host memory samples. The host receipt identifies the GPU, CPU, dependency versions and engine and lockfile digests.

The primary reading is one seed's active seconds per update. Report paired differences, games per active hour, end-to-end elapsed time and the first cumulative crossover. Read compile and recompile logs alongside the measured window. Behavior parity on identical Prepared rows and packed memory headroom remain separate gates before promotion. Eight updates cannot establish playing strength.

## Same-row v3 parity protocol

The parity job uses one fresh standing v3 update on a dedicated L4. The eager run retains collection calls 0, 31 and 127, the first learner minibatch with its sampled actions and frozen targets, and the initial raw policy. It samples game journals at 2%. The comparison uses live-token packing and BF16 on both sides. Each comparison shares the same Prepared inputs, starting weights, legal support and targets. Eager runs twice to establish the maximum absolute difference allowed for each measured output on those rows. The candidate compiles only the tensor body with Inductor and `dynamic=True`. A candidate exceeds the gate if any difference in legal logits, critic output, selected-action log ratios, loss or unclipped gradients exceeds the corresponding eager-repeat difference. Each learner trial also completes the production clipped Adam step. A completed game sample must replay to its recorded terminal state and winner. The run has a one-hour job limit, a USD 1.50 job cap and the existing cumulative experiment ceiling.

The retained `out/capture/` folder holds native observation bytes, learner targets, capture settings, sample indices and initial checkpoint. `out/parity.json` reports measured differences and replay results. The CPU smoke substitutes an eager candidate and uses the exact-quota smoke workload to exercise capture and comparison.

On December 4, `tla_compile/v3-parity@40901` at `d7c3f18978979` captured all four inputs and recorded 57 optimizer steps with zero skipped or rejected. The comparison passed a Python device string to the BF16 scope, which requires a Torch device. It stopped before either numerical arm ran. Etude confirmed the rental was deleted and reported approximately USD 0.04. `tla_compile/v3-parity-rerun@40901` at `4cd8e2b30fd3` corrects the device argument and repeats the same protocol on its own L4.

## Replay of the timed v3 games

All 28 completed sampled journals from the eight v3 timing cells replayed to their recorded final state and winner through `managym.replay.walk`. Each eager–Inductor pair retained the same completed game seeds at the same update. Four of 14 paired action streams and final states agreed exactly, all before the first optimizer update. The winner differed in four paired games. Across the two eager-repeat pairs, three of seven action streams and final states agreed, and three winners differed. Across the two Inductor-repeat pairs, two of seven action streams and final states agreed, and two winners differed. These are repeated trajectories from a small sample. Divergence also occurred within eager, so this sample cannot attribute trajectory changes to compilation or measure playing strength. The game journals are under `out/v3-solo-*/track/measurement/measurement@*/out/games/` in the same-host run.

## Admission

The full 7,859-deck corpus exceeds Etude's 1 MiB run-config field when expanded. The driver passes the verified corpus as an input and records the expanded settings inside the cell. A CPU smoke completed one exact-quota update in 32.36 active seconds (225.46 seconds elapsed), saved 771 tensor digests and recorded zero rejected or skipped steps. The scoped verifier passed 227 tests in 853.568 seconds including the extension build.

Etude run `tla_compile/solo@0` used driver commit `2659ed47abc9a3353bdb951398f5a681f56dcc7c` on dedicated Colab L4 `colab-l4-b2ec484ff3f9`. Launcher setup installed Torch `2.15.0+cu132`. The launcher enforced a USD 10 stored experiment ceiling and the job declared the same cap.

## First CUDA attempt

Etude completed the first v3 eager cell (seed 40901) on December 3. The cell took 170.10 active seconds through u2, averaged 82.45 active seconds/update over u3–8 and produced 11,214 games per active hour in that window. All eight updates took 664.81 active seconds and 698.16 elapsed seconds. Peak allocated and reserved CUDA memory were 6.28 and 6.60 GiB. Sampled training-process RSS peaked at 3.40 GiB. The cell recorded zero rejected or skipped steps. The raw rows, host receipt and memory samples are retained under `r2://manabot/jobs/tla_compile/solo@0/out/`.

The active second cell appeared under `benchmark-cells/` in the bucket before it finished. Etude's courier scans the whole run directory, including siblings of `out/`. This exposed training files to background uploads during timing and would also expose Inductor's live compiler cache. The run was canceled during the second eager cell. Etude confirmed deletion of the L4 at 23:08 UTC and reported approximately 1.06 CU (USD 0.11) for the rental. No compiled cell ran.

The corrected driver stages cells outside the run directory, under a hidden directory that Etude skips during run discovery. It publishes the receipts after all timed work or when a cell raises an error. The regression test exercises Etude's own discovery and publication logic. The staged CPU smoke passed. The scoped verifier passed 228 tests in 54.737 seconds including the cached extension build.

## Same-host rerun

Colab refused the corrected launch on December 3 with HTTP 503 and acquired no machine. The shared Etude launcher lacked its RunPod credential. An isolated Etude 0.5.3 launcher used the existing Doppler credential and a USD 9 stored limit, within the cumulative USD 10 approval. It launched `tla_compile/solo-timing@0` at `86765084374102714a740276f7fdec6accaa6d4d` on RunPod L4 `mtg689-l4-8d236262746c`.

Host `1096ba91a054` exposed an AMD EPYC 9254 with 48 schedulable CPUs and one L4 on NVIDIA driver 595.112.07. The worker recorded CPython 3.13.8, Torch 2.15.0+cu132 and Etude 0.5.1. The host receipt pins the engine binary, lockfile and corpus. It has no cgroup CPU quota or memory limit reading. The admission and cell receipts are under `r2://manabot/jobs/tla_compile/solo-timing@0/`.

Fifteen of the sixteen cells completed eight updates. The final v2 eager control recorded six updates in 281.19 active seconds. Its next collection stalled in native isolated stepping. The 600-second watchdog captured the pending operation, vector snapshot and stack. The training process exceeded 36 GiB sampled RSS and was still growing, so the child was stopped. This leaves one v2 pair incomplete.

The driver published the completed cells and the partial control together. The first cell object appeared in R2 at 02:21:32 UTC, four seconds after the last child exited. All 95 fetched timing, settings, tensor, memory and log receipts matched the direct reads from the pod. Etude marked the overall run failed and confirmed deletion at 02:41 UTC on December 4. Its reported rental cost was approximately USD 1.61.

| Model | Seed | Cell | Execution | u1–2 active s | u3–8 active s/update | u3–8 games/active h | u1–8 active s | Elapsed s |
|---|---:|---:|---|---:|---:|---:|---:|---:|
| v3 | 40901 | 1 | Eager | 102.9 | 55.79 | 16,563 | 437.6 | 454.9 |
| v3 | 40901 | 2 | Inductor | 448.7 | 36.06 | 25,691 | 665.1 | 689.9 |
| v3 | 40901 | 3 | Inductor | 416.7 | 36.90 | 25,042 | 638.1 | 662.1 |
| v3 | 40901 | 4 | Eager | 98.0 | 58.55 | 15,761 | 449.3 | 466.4 |
| v3 | 40902 | 1 | Eager | 104.0 | 54.83 | 16,863 | 433.0 | 452.2 |
| v3 | 40902 | 2 | Inductor | 477.9 | 35.94 | 25,740 | 693.6 | 717.5 |
| v3 | 40902 | 3 | Inductor | 465.3 | 42.21 | 21,905 | 718.6 | 742.2 |
| v3 | 40902 | 4 | Eager | 105.1 | 51.46 | 17,909 | 413.8 | 430.0 |
| v2 | 40901 | 1 | Eager | 85.7 | 42.04 | 22,136 | 337.9 | 349.3 |
| v2 | 40901 | 2 | Inductor | 414.8 | 121.92 | 7,618 | 1,146.3 | 1,170.9 |
| v2 | 40901 | 3 | Inductor | 422.5 | 43.56 | 21,309 | 683.9 | 737.8 |
| v2 | 40901 | 4 | Eager | 84.6 | 40.05 | 23,114 | 324.9 | 335.8 |
| v2 | 40902 | 1 | Eager | 87.1 | 44.28 | 20,949 | 352.8 | 366.2 |
| v2 | 40902 | 2 | Inductor | 403.9 | 39.70 | 23,289 | 642.1 | 672.4 |
| v2 | 40902 | 3 | Inductor | 391.2 | 45.76 | 20,295 | 665.8 | 689.4 |
| v2 | 40902 | 4 | Eager, stopped | 84.4 |  |  |  | 1,265.2 |

For v3, Inductor saved 19.73 and 21.65 seconds per later update on seed 40901, and 18.89 and 9.25 seconds on seed 40902, pairing cells 1/2 and 4/3. Eager took 1.22–1.59× as long over u3–8. Peak summed process-tree RSS rose from 3.53 to 6.75 GiB across the arms. Peak allocated/reserved CUDA memory was 6.68/7.79 GiB eager and 6.38/7.45 GiB with Inductor.

The three complete v2 pairs changed later update time by +79.88, +3.51 and −4.58 seconds with Inductor. The 554.86-second update in the first compiled 40901 cell spent 521.42 seconds in native stepping. Every compiled cell hit a Dynamo recompile limit for at least one function. The v3 recompile messages ended within the first two updates. The v2 logs show recompiles beyond u2 in every cell, so its u3–8 timings include compilation. There was no cumulative crossover in any complete pair through u8.

The serialized workload settings matched within each size. All completed cells recorded zero skipped and rejected steps. In each complete eager repeat pair, 781 of 805 saved tensor digests differed and Adam step counts varied. The compiled runs also diverged, so independent self-play training cannot establish same-input parity. The job retained sampled games and settings. The v2 result supplies no steady speedup claim.

### Timing by phase

The table uses the four complete v3 pairs and the three complete v2 pairs. Phase entries are means in seconds per update over u3–8. Calls are collection sample calls per six-update window. Rows/call and both rates show the range across cells. Decisions and games use active training hours.

| Size and arm | Native step | Encoding | Inference and selection | Learning | Calls | Rows/call | Million decisions/h | Games/h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v3 eager | 2.97 | 0.56 | 21.89 | 23.67 | 3,944–5,377 | 67–92 | 3.68–4.22 | 15,761–17,909 |
| v3 Inductor | 3.59 | 0.52 | 9.72 | 18.48 | 3,822–4,189 | 85–91 | 5.17–5.82 | 21,905–25,740 |
| v2 eager | 2.56 | 0.52 | 15.72 | 18.31 | 3,791–4,545 | 75–86 | 4.59–4.89 | 20,949–23,114 |
| v2 Inductor | 35.70 | 0.49 | 6.53 | 18.65 | 3,645–4,727 | 71–90 | 1.59–5.10 | 7,618–23,289 |

The v2 compiled native-step mean includes a single 521.42-second native step phase. The solo receipts contain no evaluation `performance.json` from which to calculate evaluation's share.

## Same-row v3 result

Inductor exceeded the predeclared eager-repeat tolerance on the dedicated L4. The two eager trials agreed exactly on every measured output. All three arms preserved legal support, produced finite outputs and gradients, and completed the clipped Adam step. The capture's full eager update recorded 57 optimizer steps with zero skipped or rejected.

| Maximum absolute difference | Input rows | Eager repeat | Inductor vs. eager |
|---|---:|---:|---:|
| Collection call 0 legal logits | 256 | 0 | 0 |
| Collection call 31 legal logits | 256 | 0 | 7.63e-5 |
| Collection call 127 legal logits | 228 | 0 | 9.16e-5 |
| Collection critic outputs across the three calls | 740 | 0 | 3.91e-3 |
| Learner legal logits | 256 | 0 | 7.63e-5 |
| Learner critic outputs | 256 | 0 | 3.91e-3 |
| Learner selected-action log ratios | 256 | 0 | 4.58e-5 |
| Learner unclipped gradient elements | 256 | 0 | 2.07e-3 |
| Learner minibatch loss | 256 | 0 | 2.95e-5 |

All four completed capture journals replayed through 1,242 actions to the recorded terminal states and winners. The candidate recompiled for different packed shapes and again when gradients were enabled. Keep eager as the CUDA default. The observed fixed-row differences and the trajectory divergence in the timing repeats make a paired-seed strength screen a prerequisite to reconsidering promotion. Packed headroom remains unmeasured.

`tla_compile/v3-parity-rerun@40901` ran on RunPod L4 `mtg689-l4-b18aeb67576f` with Torch 2.15.0+cu132 and NVIDIA driver 595.112.07. The complete host, data and comparison receipts are under `r2://manabot/jobs/tla_compile/v3-parity-rerun@40901/out/`. `parity.json` has SHA-256 `db34665575d517521a1bc3d192d5fa864325bc43bce6e5b600a7ba87b4f0e2fa`. Etude confirmed deletion and reported approximately USD 0.08 for the rerun. The scoped verifier passed 225 tests with one skip in 85.987 seconds.

See the [comparison plan](../../scratch/plan.md) and the [historical timing receipts](tla_aligned_bf16.md).
