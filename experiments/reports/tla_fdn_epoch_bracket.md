# Epochs and learning rate on 50/50 TLA+FDN w384l8

**Exploratory.** Five arms completed 400 updates on the shared RunPod L40S. The one-epoch, 4× learning-rate arm delivered its update-100 checkpoint before a CUDA out-of-memory failure. Held-out scoring on the owned mini was interrupted at 14:00 UTC. The retained results cover all eligible matched-time comparisons and part of the equal-update grid. Across the six training ledgers, all 58 recovered games reproduced observation-capacity failures.

## Question

Does increasing optimizer epochs, scaling the learning rate, or both let a freshly trained `w384l8` (`tla-v3`) beat the one-epoch baseline sooner on held-out TLA and FDN when each seat trains on a 50/50 mixture of the two sets?

Packing `tla-v3` updates into `minibatch_rows=256` reduces optimizer steps per rollout compared with smaller minibatches. Taking more optimizer passes per rollout (`epochs`) increases per-update work and active wall time; raising the learning rate increases step size at no extra wall time; combining both tests where learning speeds up versus where damped-KL stability breaks down. Because this is an exploratory single-seed screen, it declares no pre-committed threshold or finding claim.

## Method

All six arms are defined in `experiments/tla_fdn_epoch_bracket.py`, validated at `5786ee7f22` on top of `6e4efc10a`. Every arm trains from scratch (no kickstarting teacher) on shared seed `40902` for 400 updates using the stabilized `tla-v3` stack: `w384l8` (`hidden_dim=384`, 8 attention layers, 6 heads, FFN 1536, `focus_film=True`, `stream_norm=True`, `attention_qk_norm=True`, `value_aggregation="masked_mean"`), `bf16` CUDA precision, observation v11 (`max_facts=2048`), `DampedPolicyLearning` (`tau_scale=0.1`, `advantage_quantile=0.75`, `min_advantage=0.01`, `minibatch_rows=256`, `logit_z_loss=1e-4`, `IterationSchedule(steps=2000, reference_steps=10000)`), `streams=256`, `transitions=64`, `rows=512`, `workers=4`, `threads=2`, and raw checkpoints every 100 updates.

At the baseline learning rate (`0.0001` cap, `0.5` decaying numerator), the screen tests one, two, and four epochs. It pairs those against one epoch at 4× rate and two or four epochs at 3× rate. Each rate multiplier scales both the cap and the decaying numerator proportionally so every arm stays at its target rate through update 400 rather than decaying back toward `0.0001`.

| Arm | Epochs | Learning rate (u1–u400) | Decaying numerator | Nominal displacement vs. control |
| --- | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (control) | 1 | `0.0001` | `0.5` | `1×` |
| 2 epochs, 1× rate | 2 | `0.0001` | `0.5` | `2×` |
| 4 epochs, 1× rate | 4 | `0.0001` | `0.5` | `4×` |
| 1 epoch, 4× rate | 1 | `0.0004` | `2.0` | `4×` |
| 2 epochs, 3× rate | 2 | `0.0003` | `1.5` | `6×` |
| 4 epochs, 3× rate | 4 | `0.0003` | `1.5` | `12×` |

**Confound separation and cost accounting:**

- *Learned skill vs. deck strength and seat order:* held-out evaluation draws disjoint pools from the 873 playable held-out TLA pools and 1,655 playable held-out FDN pools with closed decklists. Each deal plays four crossed games (both decks × both seats), using the same 32 deals (128 games) per set at updates 100, 200, and 300, and 64 deals (256 games) per set at update 400.
- *Rules changes and exposure:* all six arms use the same engine and training commit, v11 observation layout, seed `40902`, from-scratch initialization, and 50/50 per-seat group-balanced training roster (7,859 playable TLA training pools and 14,899 playable FDN training pools). Heuristic scores can be plotted by updates or `training_seconds`. Head-to-head matches pair each candidate against the control at the same update and at the nearest control checkpoint in active seconds within the standing 15% relative tolerance. Earlier checkpoints win ties and unmatched time points stay empty. Etude shares the match results when both comparisons select the same checkpoint pair.
- *Policy-only compute vs. search:* all evaluations play raw policy checkpoints in `bf16` on owned `mini-r2` with zero search, against the `native-v4` heuristic and head-to-head against the control.
- *Cost and training health beside strength:* alongside game scores, the screen records Adam steps per update (`numerical/optimizer_steps`), active seconds per update (`3,600 / updates_per_hour`), launcher-recorded USD spend, entropy, KL, critic explained variance (`value_scale/explained_variance`), clip fraction, rejected steps, and RMS log-partition of legal logits (`sqrt(logit_z_loss)`). Etude enforces a USD 15 experiment ceiling and a USD 2.50 cap on each of six 13-hour slots on one RunPod L40S.

## Results

The control finished at 48.0% on FDN and 40.6% on TLA against native-v4 (123 and 104 points out of 256). At equal updates through u300, both two-epoch arms scored above 50% against the control on each set. With active training time matched, the two-epoch baseline-rate arm scored 51.6% on FDN and 49.2% on TLA at its u300 against control u400.

The five successful arms supplied all four milestones. The stopped arm supplied u100. These 21 checkpoints schedule 3,456 unique crossed deals (13,824 games). The latest R2 delivery at 13:58 UTC covers 2,393 unique deals with 9,571 scored games and one reproduced crash. Another 1,063 deals await delivery. Sixty-four deals supply both an equal-update and a matched-time comparison.

Each cell gives **FDN / TLA** score percentages on the full scheduled set, or the number of delivered deals when coverage is partial. A range gives the lower and upper score with the failed leg worth zero or one. A dash marks an unavailable checkpoint or a time pair outside the declared tolerance. Parentheses identify the matched control checkpoint.

### Against native-v4

| Arm | Update 100 | Update 200 | Update 300 | Update 400 |
| --- | ---: | ---: | ---: | ---: |
| `ep1-lr1` | 28.1 / 21.1 | 34.4 / 30.5 | 41.4 / 30.5 | 48.0 / 40.6 |
| `ep1-lr4` | 24.2 / 20.3 | — | — | — |
| `ep2-lr1` | 30.5 / 26.6 | 46.9 / 36.7 | 46.9–47.7 / 42.2 | 27/64 deals / 34/64 deals |
| `ep2-lr3` | 32.0 / 25.0 | 45.3 / 30.5 | 43.0 / 37.5 | 28/64 deals / 31/64 deals |
| `ep4-lr1` | 31.2 / 19.5 | pending / pending | pending / pending | pending / pending |
| `ep4-lr3` | 25.0 / 12.5 | 31.2 / 22.7 | pending / pending | pending / pending |

### Against the control at equal updates

| Arm | Update 100 | Update 200 | Update 300 | Update 400 |
| --- | ---: | ---: | ---: | ---: |
| `ep1-lr4` | 41.4 / 48.4 | — | — | — |
| `ep2-lr1` | 53.9 / 52.3 | 60.9 / 52.3 | 58.6 / 50.8 | 50/64 deals / 37/64 deals |
| `ep2-lr3` | 55.5 / 53.1 | 56.2 / 52.3 | 58.6 / 51.6 | 33/64 deals / 56/64 deals |
| `ep4-lr1` | 42.2 / 44.5 | 22/32 deals / 27/32 deals | pending / pending | pending / pending |
| `ep4-lr3` | 45.3 / 44.5 | 42.2 / 39.1 | pending / pending | pending / pending |

### Against the control at matched active time

| Arm | Update 100 | Update 200 | Update 300 | Update 400 |
| --- | ---: | ---: | ---: | ---: |
| `ep1-lr4` | 41.4 / 48.4 (u100) | — | — | — |
| `ep2-lr1` | — | 53.9 / 45.3 (u300) | 51.6 / 49.2 (u400) | — |
| `ep2-lr3` | — | 47.7 / 46.9 (u300) | 45.3 / 46.1 (u400) | — |
| `ep4-lr1` | 49.2 / 38.3 (u200) | — | — | — |
| `ep4-lr3` | 39.8 / 35.9 (u200) | 34.4 / 29.7 (u400) | — | — |

### Training health

Active seconds and Adam steps per update are means across all delivered rows. Entropy, collection KL, critic explained variance and clip fraction are means over the final 20 delivered updates. Logit z RMS is the square root of mean logit z-loss over the same window. No update recorded a rejected or skipped step, nonfinite value or legal-probability underflow across 2,106 delivered rows.


| Arm | Updates with metrics | Adam steps/update | Active s/update | Entropy | Collection KL | Critic EV | Logit z RMS | Clip fraction | Rejected steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ep1-lr1` | 400 | 40.4 | 51.3 | 0.341 | 0.0140 | 0.928 | 2.89 | 0.081 | 0 |
| `ep1-lr4` | 106 | 41.4 | 60.9 | 0.510 | 0.0129 | 0.925 | 2.23 | 0.113 | 0 |
| `ep2-lr1` | 400 | 82.4 | 71.7 | 0.386 | 0.0287 | 0.923 | 2.16 | 0.155 | 0 |
| `ep2-lr3` | 400 | 80.9 | 70.9 | 0.418 | 0.0273 | 0.929 | 2.16 | 0.174 | 0 |
| `ep4-lr1` | 400 | 158.7 | 93.8 | 0.528 | 0.0548 | 0.917 | 1.80 | 0.372 | 0 |
| `ep4-lr3` | 400 | 161.4 | 93.0 | 0.564 | 0.0570 | 0.923 | 1.64 | 0.370 | 0 |

## Interpretation

Two epochs improved equal-update head-to-head scores through update 300 on both sets. The baseline-rate arm was closest to parity against the control at matched time. The full update-400 comparison remains open. The standing `tla-v3` recipe uses one epoch at the baseline rate.

## Caveats

- **Single-seed design:** once run, all six arms share seed `40902`, so paired-deal intervals describe deal variance on that seed rather than cross-seed replication. Any candidate worth promoting would still need multi-seed confirmation.
- **Runtime ceiling:** Hitting update 400 within 13 hours requires averaging at most 117 seconds per update, even before setup. The previous six-slot L40S benchmark measured 103.3 seconds per update for the one-epoch recipe. Four-epoch arms may time out before the endpoint. [GPU packing benchmark](gpu_packing_bench.md)

## Appendix

### Run ledger

Etude launched these run IDs at commit `4c4535ddb4c5839786d3f7d219eb91be1249de25` (UTC 2026-12-04). Etude confirmed that rental `rp-l40s-s6-6e4cb9c80e7d` ended at 12:04 UTC. The 12:08 UTC launcher read estimated USD 10.84 against the USD 15 cap and attributed the following cost to each run.

| Etude run ID | Status | Launcher cost (USD) |
| --- | --- | ---: |
| `tla_fdn_epoch_bracket/ep1-lr1@40902` | Succeeded, u400 | ~1.8073 |
| `tla_fdn_epoch_bracket/ep2-lr1@40902` | Succeeded, u400 | ~1.8073 |
| `tla_fdn_epoch_bracket/ep4-lr1@40902` | Succeeded, u400 | ~1.8073 |
| `tla_fdn_epoch_bracket/ep1-lr4@40902` | Failed, last launcher update 107, u100 checkpoint available | ~1.8073 |
| `tla_fdn_epoch_bracket/ep2-lr3@40902` | Succeeded, u400 | ~1.8073 |
| `tla_fdn_epoch_bracket/ep4-lr3@40902` | Succeeded, u400 | ~1.8073 |

### Pinned commits and inputs

- Branch base commit: `6e4efc10a81ff04e11ec97bc6a387b9dffc752bc`
- Validated design commit: `5786ee7f229b5a410d45f5686722ca151ed76071`
- Budget-hold commit: `ab22b0c599b5d6c41a7ec349b045324f76075377`
- TLA trophy corpus (`experiments/data/mtg409/pools-v2/corpus.json`, 17,321,701 bytes; 7,859 playable train / 873 playable held-out): SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`
- FDN trophy corpus (`experiments/data/mtg540/pools-v1/corpus.json`, 30,594,096 bytes; 14,899 playable train / 1,655 playable held-out): SHA-256 `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`

### Dated change log

**2026-12-04 UTC — launch held before rental.** Etude validated all six arms at `5786ee7f229b5a410d45f5686722ca151ed76071` and listed no existing runs for `tla_fdn_epoch_bracket`. The mini-heart launcher database was compatible with SDK 0.5.3. MTG-696 omits the amount of the weekly RunPod cap, and the launcher's spending limits are per experiment. The remaining weekly allowance could not be verified. No rental started, no run IDs were assigned, and all checkpoint evaluations remain pending. Experiment spend was USD 0.

**2026-12-04 UTC — evaluation scheduling verified offline.** Equal-update and matched-time evaluations now enter the schedule independently as their checkpoint pairs become available. Both comparisons reuse the same crossed-deal results when their checkpoints coincide.

**2026-12-04 UTC — rental window shortened.** The six-slot target was registered and the USD 15 experiment ceiling set. Etude quoted the L40S at USD 1.09/hour and refused 14 hours under the per-arm caps. The next quote uses 13 hours with the same update target and comparisons.

**2026-12-04 UTC — all six arms admitted.** Etude quoted USD 14.44 for one shared rental. The first submission expired during Git source preparation, before any run was recorded. The second submission reused local Git objects and admitted the same commit on all six slots. [Etude source-preparation defect](loopflow://etude/task/4b04c7)

**2026-12-04 UTC — first failure replays.** The first ledger read covered updates 8–21, depending on arm. All 18 recovered games replayed to the recorded decision and error using semantic Commands. Four exceeded 32 stack rows and 14 exceeded 96 permanent rows. [Stack capacity](loopflow://manabot/task/MTG-584) · [Permanent capacity](loopflow://manabot/task/MTG-548)

**2026-12-04 03:24 UTC — one-epoch, 4× rate arm stopped.** The learner requested 768 MiB while the shared GPU had 680.69 MiB free in the fact encoder. This limits the arm’s comparison to update 100. The launcher recorded update 107. Delivered metrics through update 106 and all three recovered games in its delivered ledger are available under `experiments/data/mtg696/ep1-lr4/`. The three Command replays matched the original errors (two permanent overflows and one stack overflow).

**2026-12-04 03:30 UTC — evaluation resumed on the owned mini.** Disk exhaustion interrupted the two-worker pass. R2 retained all 32 control FDN deals and 15 of 32 control TLA deals at update 100. Etude resumed outstanding evaluations with one Metal worker from the launch checkout.

**2026-12-04 07:21 UTC — control reached update 400.** The training ledger contains 108,447 completed games and six recovered observation-capacity failures. All six Command replays reproduced the recorded decision and error. Across 400 delivered updates, the control averaged 51.3 active seconds per update and recorded zero rejected steps, skipped steps or nonfinite values. The endpoint policy, health rows, counts and failure evidence are published under `experiments/data/mtg696/ep1-lr1/`.

**2026-12-04 09:37 UTC — both two-epoch arms reached update 400.** The baseline-rate arm averaged 71.7 active seconds per update and completed 108,477 games. The 3× rate arm averaged 70.9 seconds and completed 109,014 games. All 21 recovered failures reproduced on Command replay (19 permanent overflows and two stack overflows). Neither arm recorded a rejected step or nonfinite value. Endpoint policies and per-update health are published under `experiments/data/mtg696/`.

**2026-12-04 UTC — first held-out game failure.** At update 300, `ep2-lr1` earned 60 points in 127 scored FDN games against native-v4. One scheduled game failed, leaving the score bounded by 60–61 points out of 128 (46.9–47.7%). On deal 54008, leg 1, the Command replay matched the decision at action index 209 and reproduced 129 permanents against a limit of 96. The original game, Commands and replay receipt are published under `experiments/data/mtg696/evaluation-failures/`. [Permanent capacity](loopflow://manabot/task/MTG-548)

**2026-12-04 12:04 UTC — training ended.** Both four-epoch arms reached update 400. Across the six original attempts, 573,044 training games completed. All 58 recovered failures reproduced at the recorded decision with the same error (47 permanent overflows, 11 stack overflows). Etude reported the shared rental deleted at 12:04 UTC, and RunPod inventory confirmed its pod was absent. Held-out scoring continued on the owned mini.

**2026-12-04 14:00 UTC — evaluation delivery interrupted.** The owned mini became unreachable over its LAN and Tailscale addresses during endpoint scoring. R2 retained the run ledger, dealt game outcomes and comparisons through the last delivered blocks. Per-deal coverage and scores, per-game evidence references, and all evaluation run IDs are published under `experiments/data/mtg696/evaluation/`. [Artifact manifest](../data.manifest.json)
