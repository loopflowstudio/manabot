# Big Scene 9-set geometric Jace curriculum with CRN probes and WSD LR

**Exploratory.** First full-scale combination of `tla-v4` Big Scene (`W384L12_P6`, 41.4M params, RMSNorm + SwiGLU, EMA export), all nine real 17Lands trophy corpora (`FDN, VOW, FRA, TLA, FIN, TMT, MSH, HOB, SPM` — 69,178 playable training pools, 2,360 eligible nonbasic cards), observe-only Periodic CRN Progress Probes, cohort-stratified telemetry, and Warmup-Stable-Decay (WSD) learning rates over 2,500 updates.

## Question and arms

Does staging a 9-set Limited self-play run through a geometric cross-set card-pool curriculum (`64 -> 128 -> 256 -> 512 -> 1024 -> 2,360` nonbasics) or uniform set-by-set expansion improve held-out 9-set playing strength over flat 9-set training at `u2500`, and what do the observe-only CRN Progress Probe trajectories (`old` vs `new` cohort against stage-start weights and `native-v4`) tell us about empirical stage-advancement thresholds?

All four arms train from scratch at seed `40902` on standing `tla-v4` `W384L12_P6` (`bf16` CUDA, `streams=256`, `transitions=64`, `minibatch_rows=256`, `epochs=1`, `ema=0.99` with warmup, `checkpoint_weights="ema"`, `#1000` micro-batch VRAM caps ~14.4 GiB, `tau` on standing 4,000-update `IterationSchedule`), with `progress_probe_every=50` and `progress_probe_deals=63` (7 deals per set × 4 crossed legs = 252 games per cohort/opponent cell; 504g single-cohort, 1,008g two-cohort).

| Arm | Deck schedule (`same_group_prob=1.0`, equal 1/9 set weights at full pool) | WSD LR (`warmup_updates=25`, peak `1e-4` -> `1e-5` cosine) |
| --- | --- | --- |
| `flat-9set` | Control: all 9 sets and all 69,178 real train pools from `u1` | Decay `u1501 -> u2500` (1,000u) |
| `jace-geometric-fast` | Cross-set top `64 -> 128 -> 256 -> 512 -> 1024 -> full` nonbasics, 150u/stage (full at `u750`) | Decay `u1501 -> u2500` (1,000u) |
| `jace-geometric-slow` | Same nested ladder, 250u/stage (full at `u1250`) | Decay `u1751 -> u2500` (750u) |
| `set-by-set-9` | Uniform set-by-set `FDN -> VOW -> FRA -> TLA -> FIN -> SPM -> TMT -> HOB -> MSH`, 100u/stage (full at `u800`) | Decay `u1501 -> u2500` (1,000u) |

## Method, confounds, and cost

- **Cross-set Jace projection:** Card frequency is normalized per set (equal weight across all 9 sets) and interleaved across `WUBRGWUBRGMC` so `cards-64` spans all five colors plus multicolor/colorless lands (`31` spells, `29` creatures, `4` nonbasic lands). Projected stages `64..1024` use 1,024 deterministically subsampled train pools per set (9,216 decks/stage, 115,258 total decks across 54 groups, ~2.7 GiB peak RSS during admission) while the final `full` stage uses all 69,178 unchanged real train pools — matching `flat-9set` and `set-by-set-9` identically during consolidation. Each Jace run writes `out/deck-pool-audit.json`.
- **Strongest confounds:** Single seed (`40902`) per arm (exploratory — cannot separate small effects from seed variance); projected early Jace stages change card-pool size, power level, duplicate copies, and deck coherence together; `jace-geometric-slow` delays WSD decay to `u1751` (`750u` decay vs `1,000u` on the other three arms).
- **Clocks and evaluation:** Report updates, active training hours (`training_seconds`, excluding `time/progress_probe`), `time/progress_probe` overhead, games, and environment decisions alongside scores. Held-out evaluation plays disjoint playable held-out pools separately on each of the 9 sets locally on M4 Max MLX (`ETUDE_EVAL_WORKERS=1`, `$0` rental): 16 deals/set on `u750, u1250, u1750` vs `native-v4`, 32 deals/set at `u2500` vs `native-v4` (288 deals = 1,152 games/arm), and 32 deals/set direct paired head-to-head across all 6 arm pairs at `u2500` (32 disjoint deals fit inside FIN's 76 playable held-out pools).
- **Hardware and cap:** Colab ONLY — pack all four arms (`4 x 16 GiB = 64 GiB`) onto shared `colab-g4-s8` alongside sibling tasks (`MTG-691`, `98287f`), falling back to `colab-l4-4x-s2` if G4 returns 503. Declared cap is `$24.00` (`$6.00`/run, `max_hours=11.9` per Colab G4 lease rule with `updates=2500` and `max_usd` as real stop conditions, `16` attempts; Colab CU billing).

## Status

- **2026-12-11 (operational):** Updated `max_hours` from `120.0` to `11.9` at commit `002984f8176f` before any run started (cancelling the `$0.00` queued admission at `051de89692`) to comply with the Colab G4 11.9h lease rule, and submitted all four arms onto `colab-g4-s8` under a `$24.00` ceiling.
- **2026-12-11 (blocked on R2 account split):** All four arms placed on `colab-g4-s8-4cea2837dde6` and ended `lost (input_undelivered)` during input preparation (`~$0.26` estimated across attempts; `~$0.04` committed in `etude limits`). The worker verified the four older corpora (`pools.json`, `fdn_pools.json`, `vow_pools.json`, `fra_pools.json`, uploaded 2026-12-07) and received HTTP 404 for all five new corpora (`fin_pools.json`, `tmt_pools.json`, `msh_pools.json`, `hob_pools.json`, `spm_pools.json`, published 2026-12-10). `etude usage` shows hosted Etude Server's `r2` storage serves `manabot.0c2116589ccf3a86ed97e12f122b37e4.r2.cloudflarestorage.com`, whereas Doppler `manabot/prd` still points `R2_ACCOUNT_ID` at `4287a6a1ac71c3552a6a5a8819abd4a0` (where all nine `sha256/*` objects exist and `jobs/` stopped updating on 2026-12-08). Unblocking requires updating `manabot/prd` R2 credentials to `0c2116589ccf3a86ed97e12f122b37e4` (so `manabot.data publish` and local `etude eval`/`etude report` share the server's bucket), publishing the five missing `sha256/*` corpora there, and resuming the four runs below.
- **2026-12-11 (report step, no results):** No arm has trained, so there is no finding and no ledger row yet. Doppler `manabot/prd` `R2_ACCOUNT_ID` still names the old account; `etude limits` still shows `~$0.04` of `$24.00` committed. The four arms need relaunching once the five new corpora are published to the server's bucket.

| Arm | Run ID | Commit | State | Launcher cost |
| --- | --- | --- | --- | --- |
| `flat-9set@40902` | [`cbed80538fd147679e0abf02a026e356`](https://server.etude.gg/runs/cbed80538fd147679e0abf02a026e356) | `002984f8176f` | `lost (input_undelivered)` | `~0.75 CU (~$0.07)` |
| `jace-geometric-fast@40902` | [`dde25fb39bad4244a80b40a9a77569cf`](https://server.etude.gg/runs/dde25fb39bad4244a80b40a9a77569cf) | `002984f8176f` | `lost (input_undelivered)` | `~0.75 CU (~$0.07)` |
| `jace-geometric-slow@40902` | [`f1080ea59b6948c69728a33f92b28d53`](https://server.etude.gg/runs/f1080ea59b6948c69728a33f92b28d53) | `002984f8176f` | `lost (input_undelivered)` | `~0.61 CU (~$0.06)` |
| `set-by-set-9@40902` | [`86a6fcd9c0fd43a4bb3c1c40afe57766`](https://server.etude.gg/runs/86a6fcd9c0fd43a4bb3c1c40afe57766) | `002984f8176f` | `lost (input_undelivered)` | `~0.59 CU (~$0.06)` |
