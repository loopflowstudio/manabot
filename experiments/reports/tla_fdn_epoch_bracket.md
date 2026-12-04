# Epochs and learning rate on 50/50 TLA+FDN w384l8

**Exploratory.** No training runs or evaluations executed for this screen, so it reports no playing-strength or training-health numbers. Launch was held before renting a RunPod L40S because the remaining weekly RunPod spending allowance could not be verified from the task specification or the launcher's per-experiment limits. Zero checkpoints were produced, zero evaluation games were played, and experiment spend is USD 0.00. Nothing changes in the standing `tla-v3` recipe; the six-arm experiment definition is validated and ready to run once the weekly RunPod cap and six-slot L40S rental target are confirmed.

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
- *Rules changes and exposure:* all six arms pin the same engine and training commit, v11 observation layout, seed `40902`, from-scratch initialization, and 50/50 per-seat group-balanced training roster (7,859 playable TLA training pools and 14,899 playable FDN training pools). Heuristic scores are read on both updates and `training_seconds` over deals shared by each checkpoint pair. Head-to-head matches pair each candidate against the control at the same update (sample utilization) and at the nearest control checkpoint in active seconds within the standing 15% relative tolerance (wall-clock efficiency; earlier wins ties; unmatched points stay empty; games are reused when both clocks select the same checkpoint).
- *Policy-only compute vs. search:* all evaluations play raw policy checkpoints in `bf16` on owned `mini-r2` with zero search, against the `native-v4` heuristic and head-to-head against the control.
- *Cost and training health beside strength:* alongside game scores, the screen records Adam steps per update (`numerical/optimizer_steps`), active seconds per update (`3,600 / updates_per_hour`), launcher-recorded USD spend, entropy, KL, critic explained variance (`value_scale/explained_variance`), clip fraction, rejected steps, and RMS log-partition of legal logits (`sqrt(logit_z_loss)`). Training is budgeted at USD 24.00 total across six USD 4.00 / 20-hour slots on one six-slot RunPod L40S, subject to the remaining weekly RunPod allowance.

## Results

No training runs, checkpoints, or evaluation games executed because launch was held before renting a RunPod L40S. Every planned strength, speed, and training-health measurement is unobserved, and total experiment spend is USD 0.00.

| Arm | Run state | Updates completed | Active pace (`s/update`) | Spend | Held-out TLA at u400 | Held-out FDN at u400 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 epoch, 1× rate (control) | Held before rental | `0 / 400` | — | `$0.00` | — (`0 / 64` deals) | — (`0 / 64` deals) |
| 2 epochs, 1× rate | Held before rental | `0 / 400` | — | `$0.00` | — (`0 / 64` deals) | — (`0 / 64` deals) |
| 4 epochs, 1× rate | Held before rental | `0 / 400` | — | `$0.00` | — (`0 / 64` deals) | — (`0 / 64` deals) |
| 1 epoch, 4× rate | Held before rental | `0 / 400` | — | `$0.00` | — (`0 / 64` deals) | — (`0 / 64` deals) |
| 2 epochs, 3× rate | Held before rental | `0 / 400` | — | `$0.00` | — (`0 / 64` deals) | — (`0 / 64` deals) |
| 4 epochs, 3× rate | Held before rental | `0 / 400` | — | `$0.00` | — (`0 / 64` deals) | — (`0 / 64` deals) |

## What they support

The executed work supports no claim about playing strength, sample efficiency, wall-clock learning speed, or damped-KL stability under higher epochs or higher learning rates. It verifies only that the six-arm experiment specification (`experiments/tla_fdn_epoch_bracket.py`) passes offline Etude validation (`6 runs, up to 120 machine-hours, $24.00`), that `mini-heart.local` is compatible with Etude SDK 0.5.3 with zero existing runs for `tla_fdn_epoch_bracket`, and that no money was spent before the weekly RunPod cap could be checked.

## Recommendation

Keep the standing `tla-v3` defaults (`epochs=1`, `learning_rate_max=0.0001`, `learning_rate_scale=0.5`) unchanged.

Before launching this screen:

1. Confirm the numeric weekly RunPod spending cap and verify that at least USD 24.00 remains in the current week's allowance.
2. Add or select a six-slot RunPod L40S on-demand definition on `mini-heart.local`; the three existing L40S definitions (`exp73-layout-gpu-l40s`, `mtg265-resume-l40s`, `bench-rp-l40s`) each allow only one run per machine.
3. Run launcher commands with Etude SDK 0.5.3 against `mini-heart.local`.

Once those operational prerequisites are settled, run `experiments/tla_fdn_epoch_bracket.py` unchanged and replace the unobserved results in this report with the measured curves, paired-deal intervals, and training-health numbers.

## Caveats

- **No empirical evidence:** zero training updates and zero evaluation games ran. Do not cite this report as evidence for or against changing epochs or learning rate.
- **Single-seed design:** once run, all six arms share seed `40902`, so paired-deal intervals describe deal variance on that seed rather than cross-seed replication. Any candidate worth promoting would still need multi-seed confirmation.
- **Per-experiment vs. weekly spending limits:** `etude limits` enforces per-experiment committed caps rather than a weekly RunPod allowance, so weekly provider spend must be checked outside `etude limits` before launching.
- **Six-slot L40S rental configuration missing:** launching against the existing single-slot L40S on-demand definitions would not pack all six arms onto one machine and would alter rental cost and startup-allowance exposure.

## Appendix

### Run ledger

| Job (`tla_fdn_epoch_bracket`) | Seed | Validated commit | Run ID | Status | Spend |
| --- | ---: | --- | --- | --- | ---: |
| `ep1-lr1` | 40902 | `5786ee7f229b5a410d45f5686722ca151ed76071` | None (not launched) | Held before rental | USD 0.00 |
| `ep2-lr1` | 40902 | `5786ee7f229b5a410d45f5686722ca151ed76071` | None (not launched) | Held before rental | USD 0.00 |
| `ep4-lr1` | 40902 | `5786ee7f229b5a410d45f5686722ca151ed76071` | None (not launched) | Held before rental | USD 0.00 |
| `ep1-lr4` | 40902 | `5786ee7f229b5a410d45f5686722ca151ed76071` | None (not launched) | Held before rental | USD 0.00 |
| `ep2-lr3` | 40902 | `5786ee7f229b5a410d45f5686722ca151ed76071` | None (not launched) | Held before rental | USD 0.00 |
| `ep4-lr3` | 40902 | `5786ee7f229b5a410d45f5686722ca151ed76071` | None (not launched) | Held before rental | USD 0.00 |

### Admission checks and launcher state

Verified with `etude-sdk==0.5.3` against `mini-heart.local`:

- `etude check experiments/tla_fdn_epoch_bracket.py`: passed offline (`6 runs, up to 120 machine-hours, $24.00`; each arm `max_hours=20`, `max_usd=4.00`, `max_attempts=1`).
- `etude runs --experiment tla_fdn_epoch_bracket`: 0 runs.
- `etude checkpoints --experiment tla_fdn_epoch_bracket`: 0 checkpoints.
- `etude limits`: no spending-limit entry for `tla_fdn_epoch_bracket`.
- `etude ondemands`: existing RunPod L40S definitions (`exp73-layout-gpu-l40s`, `mtg265-resume-l40s`, `bench-rp-l40s`) each allow 1 run per machine; no 6-slot L40S definition is configured.
- Local Etude database under SDK 0.5.3 reported a pending `ondemand_startup_allowance` migration (`scratch/questions.md`); `mini-heart.local` was compatible with SDK 0.5.3.

### Pinned commits and inputs

- Branch base commit: `6e4efc10a81ff04e11ec97bc6a387b9dffc752bc`
- Validated design commit: `5786ee7f229b5a410d45f5686722ca151ed76071`
- Budget-hold commit: `ab22b0c599b5d6c41a7ec349b045324f76075377`
- TLA trophy corpus (`experiments/data/mtg409/pools-v2/corpus.json`, 17,321,701 bytes; 7,859 playable train / 873 playable held-out): SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`
- FDN trophy corpus (`experiments/data/mtg540/pools-v1/corpus.json`, 30,594,096 bytes; 14,899 playable train / 1,655 playable held-out): SHA-256 `e82e522fcfb7f11a05d121905b6a578a069e97badf091056ce189d2855748cb2`

### Dated change log

**2026-12-04 UTC — launch held before rental.** Etude validated all six arms at `5786ee7f229b5a410d45f5686722ca151ed76071` and listed no existing runs for `tla_fdn_epoch_bracket`. The mini-heart launcher database was compatible with SDK 0.5.3. MTG-696 omits the amount of the weekly RunPod cap, and the launcher's spending limits are per experiment. The remaining weekly allowance could not be verified. No rental started, no run IDs were assigned, and all checkpoint evaluations remain pending. Experiment spend was USD 0.
