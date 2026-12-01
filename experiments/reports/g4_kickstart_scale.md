# Exploratory G4 kickstarted width scaling and two-epoch trial

## Exploratory

**Exploratory.** Four BF16 runs shared one 4-slot Colab G4 (RTX PRO 6000 Blackwell) for its 20-hour window. All four were kickstarted from the pinned `w160l8@u2000` teacher, with the teacher loss fading to zero at update 200. No run reached its 800-update target: the three one-epoch arms stopped at updates 673–715 and the two-epoch arm at update 485. Across 4,352 scheduled policy-only evaluation games (4,327 decided), widening the student from `w384l8` (23.9M) to `w512l8` (41.5M) or `w768l8` (91.2M) did not improve play at matched updates. It also did not change wall-clock per update in this packed setting. Two learner epochs halved pre-fade speed and lost strength.

- **Width:** At update 600, `w384l8` scored `60.2% ± 9.4` against `native-v4`. `w512l8` scored `55.5% ± 7.1` and `w768l8` `54.7% ± 8.4`. Paired over the same 32 deals, the larger widths trail by `−4.7 ± 10.8` and `−5.5 ± 9.9 pts`. Head-to-head against `w384l8` at update 600, they score `45.3% ± 6.7` and `45.3% ± 5.8`. All intervals include zero or 50%. Width bought no detectable strength in 600 updates.
- **Two epochs:** `w384l8-ks-e2` took `205.8 s/update` before fade, against `101.7` for one epoch. It reached update 400 at 17.6 h, against 10.7 h. At update 400 it trails the one-epoch anchor head-to-head (`44.5% ± 5.9`) and against the teacher (`−10.9 ± 6.5 pts` paired, CI `[−17.4, −4.5]`).
- **Teacher:** No student reached parity with the `w160l8@u2000` teacher. The best was `w384l8-ks-e1` at update 600, with `46.1% ± 8.0`. All 12 checkpoints scored `31–46%`.
- **Compute:** Teacher forwards cost `36–38 s/update` in the one-epoch arms before fade. That is about 35% of update time, much more than the `~8–11%` seen on A40 with a `w64` teacher. After fade, update time fell to `91–97 s/update` over updates 201–400. Wall-clock per update is nearly flat from 23.9M to 91.2M parameters. Four runs sharing 48 vCPUs, not model width, set the pace.
- **What changes next:** Keep `w384l8`, `epochs=1` as the G4 kickstart anchor. Drop the two-epoch arm. Before scaling width again, pack fewer runs per G4 or give the wide arms their own slots. Size the horizon to finish inside the 20-hour window (about 700 updates when packed four-wide).

This is an exploratory report. Its numbers are directional and will not be cited as findings without a dedicated replicated study.

## Question

Does a larger BF16 student, or a second learner epoch, make better use of a 4-slot Colab G4? The setup is the TLA trophy self-play stack, cross-architecture kickstarted from the pinned `w160l8@u2000` teacher with `policy_weight=0.2` and a linear fade to zero at update 200. The trial compares strength at matched updates and the per-update compute cost.

Because this is an exploratory trial, no committed prediction or decision threshold was declared before scoring.

## Method

All arms are declared in [`experiments/g4_kickstart_scale.py`](../g4_kickstart_scale.py) and launched at `3e8074acbd2d`. They share the `tla_trophies` recipe: `tau_scale=0.1`, 7,859 training and 873 held-out trophy pools, closed decklists and policy input v11. Shared settings are `focus_film=True`, `stream_norm=True`, `streams=256`, `rows=512`, `workers=6` and `threads=2`, with BF16 CUDA, `schedule_steps=2000`, seed `40902` and raw checkpoints every 200 updates. The teacher is `tla_trophies_colab_500k_v2/w160l8@40902` at update 2000 (SHA-256 `26ff27b7…1f37`). It scored `89.0%` against the earlier heuristic in [`tla_trophies_colab.md`](tla_trophies_colab.md). It was not rescored against `native-v4` here.

| Arm | Width | Parameters | Heads × width | Learner epochs | Teacher weight |
| --- | --- | ---: | --- | ---: | --- |
| `w384l8-ks-e1` (anchor) | `w384l8` | 23.9M | `6×64` | 1 | `0.2 → 0` by u200 |
| `w384l8-ks-e2` | `w384l8` | 23.9M | `6×64` | 2 | `0.2 → 0` by u200 |
| `w512l8-ks-e1` | `w512l8` | 41.5M | `8×64` | 1 | `0.2 → 0` by u200 |
| `w768l8-ks-e1` | `w768l8` | 91.2M | `12×64` | 1 | `0.2 → 0` by u200 |

All four ran concurrently on one machine, `colab-g4-s4-2f2d27bcc897`, with 95 GiB VRAM, 48 vCPUs and 177 GiB RAM. Every per-run timing therefore includes contention from the other three runs.

**Evaluation.** Every match is policy-only, with raw checkpoints evaluated in BF16 and no search. Each uses the same 32 held-out trophy deals, with seats and decks crossed: 4 games per deal, 128 per checkpoint and opponent. Each trained checkpoint (`u200`, `u400`, `u600`) played four opponents:

- the `native-v4` heuristic
- the pinned `w160l8@u2000` teacher
- itself at half its updates
- for non-anchor arms, `w384l8-ks-e1` at the same update

Only `u400` has a half-training opponent (`u200`), because no `u100` or `u300` checkpoints exist. Intervals are two-sided 95% t-intervals clustered by deal (`df = 31`, `t = 2.040`). Paired differences subtract per-deal scores on the same 32 deals.

The 1,088 scheduled matches (4,352 games) all completed. A cancelled evaluation attempt left 80 matches failed with SIGTERM, and all of them were replayed. 4,327 games were decided, with no draws. 25 games hit the per-game wall-clock budget, all in `w512l8-ks-e1` `u400`-vs-`u200` across 13 deals. They stay in the denominator as missing.

## Results

### 1. Does a wider student play better at matched updates?

Not in this window. Against `native-v4`, all three widths move together through update 400. By update 600, `w384l8` is nominally ahead. Every paired difference against `w384l8` includes zero, and the direct head-to-heads sit at or below 50%.

| Arm vs `native-v4` (128 games per point) | u200 | u400 | u600 |
| --- | ---: | ---: | ---: |
| `w384l8-ks-e1` (23.9M) | `47.7% ± 9.5` | `53.9% ± 8.3` | **`60.2% ± 9.4`** `[50.8, 69.6]` |
| `w512l8-ks-e1` (41.5M) | `47.7% ± 8.4` | `50.0% ± 7.6` | `55.5% ± 7.1` `[48.3, 62.6]` |
| `w768l8-ks-e1` (91.2M) | `50.8% ± 9.3` | `55.5% ± 7.5` | `54.7% ± 8.4` `[46.3, 63.1]` |
| `w384l8-ks-e2` (23.9M, 2 epochs) | `48.4% ± 7.6` | `45.3% ± 9.6` | — |

| Paired vs `w384l8-ks-e1`, against `native-v4` (32 deals) | u200 | u400 | u600 |
| --- | ---: | ---: | ---: |
| `w512l8-ks-e1` | `+0.0 ± 10.0` | `−3.9 ± 8.9` | `−4.7 ± 10.8` `[−15.5, +6.2]` |
| `w768l8-ks-e1` | `+3.1 ± 9.4` | `+1.6 ± 8.9` | `−5.5 ± 9.9` `[−15.4, +4.4]` |
| `w384l8-ks-e2` | `+0.8 ± 9.0` | `−8.6 ± 11.4` `[−20.0, +2.8]` | — |

| Head-to-head vs `w384l8-ks-e1` at the same update (128 games) | u200 | u400 | u600 |
| --- | ---: | ---: | ---: |
| `w512l8-ks-e1` | `50.0% ± 9.7` | `54.7% ± 7.0` `[47.7, 61.7]` | `45.3% ± 6.7` `[38.7, 52.0]` |
| `w768l8-ks-e1` | `51.6% ± 6.8` | `50.0% ± 6.9` | `45.3% ± 5.8` `[39.5, 51.1]` |
| `w384l8-ks-e2` | `51.6% ± 7.6` | **`44.5% ± 5.9`** `[38.6, 50.5]` | — |

Within-arm progress against `native-v4` was clearest for the anchor. `w384l8-ks-e1` gained `+12.5 ± 10.5 pts` from u200 to u600 (`[+2.0, +23.0]`). `w512l8` gained `+7.8 ± 8.1` (`[−0.3, +15.9]`). `w768l8` gained `+3.9 ± 10.0` (`[−6.1, +13.9]`) and was flat from u400 to u600 (`−0.8 ± 8.1`).

### 2. How close do the students get to their teacher?

None reach it. The anchor improved fastest against the teacher, by `+11.7 ± 7.9 pts` from u200 to u400 (`[+3.8, +19.6]`), then flattened to `46.1%` at u600. Every interval above u200 still lies below or barely touches 50%.

| Arm vs `w160l8@u2000` teacher (128 games per point) | u200 | u400 | u600 |
| --- | ---: | ---: | ---: |
| `w384l8-ks-e1` | `33.6% ± 7.1` | `45.3% ± 5.8` `[39.5, 51.1]` | **`46.1% ± 8.0`** `[38.1, 54.1]` |
| `w512l8-ks-e1` | `35.9% ± 7.2` | `43.0% ± 7.0` | `43.0% ± 7.0` `[36.0, 49.9]` |
| `w768l8-ks-e1` | `37.5% ± 6.1` | `36.7% ± 7.2` | `40.6% ± 7.2` `[33.5, 47.8]` |
| `w384l8-ks-e2` | `31.2% ± 7.6` | `34.4% ± 5.5` `[28.9, 39.9]` | — |

Paired against the anchor on the teacher deals, `w384l8-ks-e2` at u400 is `−10.9 ± 6.5 pts` (`[−17.4, −4.5]`). This is the only comparison in the trial whose interval excludes zero. `w768l8` at u400 is `−8.6 ± 8.4` (`[−17.0, −0.1]`) and returns to `−5.5 ± 10.2` at u600. `w512l8` stays within `±3.1` at every point.

### 3. Do students keep improving after the fade?

After the teacher loss reached zero at update 201, every arm scored at least 50% against its own u200 checkpoint at u400. The two-epoch arm was the only one whose interval excludes 50%.

| Arm, u400 vs self at u200 | Score | 95% CI | Games |
| --- | ---: | ---: | ---: |
| `w384l8-ks-e1` | `52.3% ± 6.2` | `[46.1, 58.6]` | 128 |
| `w384l8-ks-e2` | `57.8% ± 7.0` | `[50.8, 64.8]` | 128 |
| `w512l8-ks-e1` | `57.3% ± 9.5`* | `[47.7, 66.8]` | 103 of 128 |
| `w768l8-ks-e1` | `51.6% ± 8.5` | `[43.0, 60.1]` | 128 |

\*25 of 128 games timed out at the per-game wall-clock budget, so this row clusters 31 deals with at least one decided game. Decided games pool to `55.3%`. Counting every missing game as a loss or as a win bounds the score at `[44.5%, 64.1%]`.

All four runs logged exact linear teacher-weight decay: `0.2` at u1, `0.101` at u100, `0.001` at u200 and exact `0.0` from u201. There were zero non-finite counts across all 2,550 logged updates. Teacher forward KL fell from `0.57–0.64` nats at u1 to `0.03–0.19` nats at u100.

## Compute and timing profile

Timings come from each run's `time/*` metrics and the `coordinates/training_seconds` clock, which counts active collection and learning seconds. All four runs shared one GPU and 48 vCPUs throughout, so each figure includes the others' load.

| Arm | Pre-fade u1–200: s/update (collect / learn / teacher fwd) | Post-fade u201–400: s/update (collect / learn) | u401–600: s/update (collect / learn) | Games/hr pre → post | Hours to u200 / u400 / u600 |
| --- | --- | --- | --- | --- | --- |
| `w384l8-ks-e1` | **`101.7`** (`26.1` / `75.5` / `37.7`) | **`91.1`** (`60.8` / `30.3`) | `98.0` (`73.2` / `24.8`) | `9.6k → 11.9k` | `5.65 / 10.71 / 16.15` |
| `w384l8-ks-e2` | **`205.8`** (`71.3` / `134.4` / `69.5`) | **`111.3`** (`67.0` / `44.2`) | `92.6`† (`44.9` / `47.6`) | `5.1k → 8.8k` | `11.43 / 17.61 / —` |
| `w512l8-ks-e1` | **`110.9`** (`34.0` / `76.8` / `37.0`) | **`90.6`** (`61.7` / `28.9`) | `108.3` (`81.3` / `27.0`) | `8.8k → 10.8k` | `6.16 / 11.19 / 17.21` |
| `w768l8-ks-e1` | **`109.4`** (`27.4` / `81.9` / `35.9`) | **`96.5`** (`60.8` / `35.8`) | `111.5` (`80.8` / `30.8`) | `9.0k → 11.1k` | `6.08 / 11.44 / 17.64` |

†`w384l8-ks-e2` covers u401–485 only.

- **Teacher cost is large on a packed G4.** Teacher forwards took `36–38 s/update` in the one-epoch arms, about 35% of pre-fade update time and nearly half of learning time. The two-epoch arm took `69.5 s/update` because it runs the teacher on both passes. All of it disappeared at u201, as designed, and learning time fell to `29–36 s/update`.
- **Collection time rose after the fade.** Update time fell by only `10–20 s`, not the full teacher cost, because collection time rose from `26–34` to about `61 s/update`. Most of that rise was environment stepping, `2–8` to `24–27 s`, while policy inference stayed at `13–18 s`. Plausibly, the four runs' collectors began contending for the 48 vCPUs once no run was held in a long GPU learning phase. These runs cannot separate that from changes in game length. Decisions per game were `164–186` throughout.
- **Width costs almost nothing per update here.** Post-fade learning time was `30.3`, `28.9` and `35.8 s/update` for 23.9M, 41.5M and 91.2M parameters. Total update times were within `±10%`. Peak CUDA allocation was `3.3 / 4.8 / 7.7 GiB`, and peak RSS was `4.38–4.40 GB` in every run. At this scale on this GPU, shared CPU collection is the bottleneck, not model width.
- **Totals at the stop:** In about 19.5–19.8 h of active training per run, the arms played `190.4k` games (`w384l8-e1`, 715 updates), `180.4k` (`w512l8`, 677), `179.5k` (`w768l8`, 673) and `129.3k` (`w384l8-e2`, 485).

**Cost.** The launcher admitted the four runs under the experiment's `--max-usd 25` limit, asking `$6.00` per run. It recorded `$0.00` billed for the Colab G4 rental, which Colab meters in compute units. All evaluation ran on owned machines at `$0.00`: `mini-heart` handled three evaluation launches, and a local Etude evaluation sealed the final tournaments.

## What changes next

1. **Keep `w384l8`, `epochs=1` as the G4 kickstart anchor, and drop multi-epoch learning for kickstarted G4 runs.** The second epoch doubled pre-fade update time and made the teacher forward twice as expensive. It also trailed the anchor at u400, by `−10.9 ± 6.5 pts` against the teacher and `44.5% ± 5.9` head-to-head.
2. **Do not scale width on a 4-way-packed G4 until collection is not the limit.** Per-update cost is flat in width because the four runs share 48 vCPUs. A wider-model study should give each wide arm more CPU, with fewer runs per G4 or a dedicated slot, and run past 600 updates. These runs only show that more width gives no early strength gain.
3. **Fit the horizon to the window.** Four packed runs reach about 670–715 updates in the 20-hour Colab window, and a two-epoch run about 485. Declare targets that finish inside it, or split them into continuations, rather than relying on `updates=800`.
4. **Rescore the teacher against `native-v4`.** A teacher-vs-heuristic point on the same 32 deals would anchor the teacher head-to-head scale. Its `89.0%` was measured against the earlier heuristic.

## Caveats

- **One seed, one packed machine:** Every arm has one training seed (`40902`) and 128 games per point. With `±6–10 pt` deal intervals, no width difference is resolved. All arms also shared CPU, GPU and memory bandwidth, so the two-epoch arm's heavier learning phases slowed the other three, and the reverse.
- **Incomplete horizon:** No arm reached `updates=800`. The comparison covers u200–u600 only, or u200–u400 for `w384l8-ks-e2`. Wider models may need more updates to pay off.
- **Missing games:** 25 of 128 `w512l8-ks-e1` u400-vs-u200 games timed out at the per-game wall-clock budget. Its half-training row is bounded at `[44.5%, 64.1%]`. No other tournament has missing games.

---

## Appendix: runs, evaluations, and change log

### Runs

| Etude run ID | Commit | Machine | Attempts | Final update | Active hours |
| --- | --- | --- | --- | ---: | ---: |
| `g4_kickstart_scale/w384l8-ks-e1@40902` | `3e8074acbd2d` | `colab-g4-s4-2f2d27bcc897` | 2 (both stopped, exit 75) | 715 | 19.74 |
| `g4_kickstart_scale/w384l8-ks-e2@40902` | `3e8074acbd2d` | `colab-g4-s4-2f2d27bcc897` | 2 (both stopped, exit 75) | 485 | 19.80 |
| `g4_kickstart_scale/w512l8-ks-e1@40902` | `3e8074acbd2d` | `colab-g4-s4-2f2d27bcc897` | 2 (both stopped, exit 75) | 677 | 19.72 |
| `g4_kickstart_scale/w768l8-ks-e1@40902` | `3e8074acbd2d` | `colab-g4-s4-2f2d27bcc897` | 2 (both stopped, exit 75) | 673 | 19.52 |

### Evaluations

| Evaluation run | Host | Outcome |
| --- | --- | --- |
| `g4_kickstart_scale/evals-c1c69e1c46cb` | `mini-heart` | Succeeded, 160/160 matches |
| `g4_kickstart_scale/evals-14431f42cc11` | `mini-heart` | Succeeded, 96/96 matches |
| `g4_kickstart_scale/evals-b629de936225` | `mini-heart` | Cancelled with a tally of 272 done and 176 failed of 448. Recorded failures were SIGTERM, and all were replayed later |
| 16 sealed tournaments under `r2://manabot/jobs/g4_kickstart_scale/g4-ks-scale-*` | local Etude evaluation | Finished |

Matches are content-addressed, so the four sources hold disjoint matches. No match finished in more than one run. Together they cover all 1,088 scheduled matches across 34 (arm, opponent, checkpoint) points.

### Dated change log

- **2026-11-30 20:19 UTC (`3e8074acbd2d`):** Launched all four arms on `colab-g4-s4` under `--max-usd 25`. Colab refused capacity 23 times before the G4 came up, and all four runs started at 20:46 UTC.
- **2026-12-01 03:05–12:19 UTC:** `mini-heart` evaluated the checkpoints available at the time, u200 and u400, in three launches. The third was cancelled, and its unfinished matches were rerun.
- **2026-12-01 15:57–16:50 UTC:** Each run's first attempt stopped (exit 75) after 19.1–19.9 h. Each resumed on the same machine from its latest state, then stopped again at 16:49–16:50 UTC when the 20-hour window closed. The launcher kept probing Colab for `w384l8-ks-e2` and `w512l8-ks-e1` until 18:42 UTC. Capacity was refused 56 times, and the runs were not resumed.
- **2026-12-01:** Local Etude evaluation completed the remaining matches, including every u600 checkpoint and `w384l8-ks-e2` u400. The report was written from the evaluation blocks and training metric blocks in `r2://manabot/jobs/g4_kickstart_scale/` and the launcher's attempt records.
