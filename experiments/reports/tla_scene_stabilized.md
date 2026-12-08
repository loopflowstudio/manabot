# Stabilized ScenePolicy on TLA and FDN

Can a stabilized Scene policy beat the standing w384l8 v11 policy on held-out
TLA both per update and per hour, while also improving zero-shot play on FDN?
The probe measures whether depth-scaled residuals, a small critic readout,
independent critic clipping, and RMSNorm with SwiGLU restore healthy training
updates. The screen varies program depth, board depth, or width around
w256l8-p4. All arms use the same TLA training population and seed 40902. The
study caps hosted training, parity, and scoring at USD 35. One training seed
leaves seed variance unmeasured, and shared GPU contention can affect elapsed
training time.

Parity and both training cohorts use the RTX PRO 6000. On December 7,
2026, the live offer omitted GPU memory, so Etude priced training as
exclusive rentals. Setting the supply's usable GPU memory to 80 GiB let
Etude quote each full cohort on one host.

| Initial window | RunPod supply | Requested job hours | Window cap | Hosted quote |
| --- | --- | ---: | ---: | ---: |
| CUDA parity | `rp-pro6000-s8` | 2.01 | $6.10 | $6.08 |
| Four probe arms | `rp-pro6000-s8` | 2.42 | $7.20 | $7.18 |
| Six screen arms | `rp-pro6000-s8` | 8.44 | $23.40 | $23.38 |
| Scoring | `rp-l40s-s6` | Set by dollar cap | $2.50 per window | Pending checkpoints |

At the reference six-slot v11 pace of 48.5 seconds/update, u500 takes
about 6.74 active hours. At $2.69/hour, the $23.40 screen cap covers about
8.70 rental hours, with room for roughly 60 seconds per update after setup.
Use the settled spend after each stage to check the balance for the next.

The December 7 parity attempt from `a55b10057a` lost its machine before
startup. Etude deleted the pod after the rental guardian failed to start.
The CUDA check produced no receipt. After the guardian fix deployed, the
study synced the Rust Scene batch preparer and quiet state-based checks
from main. The parity job now allows two attempts under a cumulative
$6.20 cap so the same run can resume on the synced source.
[Etude run record](https://server.etude.gg/runs/5880dc8aa4b142498f49e10bd135766a)

On December 8 UTC, parity passed on the RTX PRO 6000 with CUDA 13.2 and
Torch 2.15.0 from `ab0b961fa1`. The four cases compared both backbones at
w256 and w384 before and after fused Adam. Across 48 comparisons, the
maximum absolute legal log-probability and critic errors were
`2.54e-5` and `1.14e-5` on full batches, and `1.65e-4` and `1.31e-5`
after regrouping. The probe was submitted from the same revision after
parity completed. Etude placed all four arms on one RTX PRO 6000 and
quoted $7.18 for the cohort. [Probe anchor run](https://server.etude.gg/runs/8d8746fa776b4df3944a30e3c69eb9f0)

All four probe arms logged five updates and failed on their first
combat diagnostic. That diagnostic reads v11 observation columns and Scene
has no such layout. The corrected Scene jobs disable the diagnostic. The
v11 control keeps the standing recipe's diagnostic cadence. Etude requires
identical configs on resume, so the corrected probe starts from initialization
under the `probe-no-combat-` job names, with the same source and seed.

The first probe also exposed a gap between quote and placement. Etude
quoted a shared rental, then gave each timed attempt the hours its share
could buy at the full machine rate. The resulting training deadline was
about 25 minutes after allocation. The corrected cohorts use only their
dollar caps and update targets. Etude's placement code priced four probe
arms at $7.20 for about 2.68 hours and six screen arms at $23.40 for about
8.70 hours, inclusive of startup, at the observed $2.69/hour rate.
Scoring windows also use their dollar caps so the two tournaments in a
window share its full rental time.

Etude placed the corrected probe on one RTX PRO 6000 with the full
2.68-hour rental window and the $7.20 cap.
[Corrected probe anchor run](https://server.etude.gg/runs/7dc46c2970a0422c89e5cc3e77805563)

## Run the study

Use the same published revision for the CUDA parity run, probe and screen.
Start with the offline declarations.

```sh
uv run --no-sync etude check experiments/tla_scene_stabilized.py
uv run --no-sync etude check experiments/tla_scene_stabilized.py --stage parity
uv run --no-sync etude check experiments/tla_scene_stabilized.py --stage screen
```

Check hosted `etude limits` and quote each stage before launching. Use
`doppler run -p manabot -c prd -- doppler run -p etude -c prd --` for hosted
commands. Add `doppler run -p loopflow -c prd --` as the innermost wrapper
for credentials to the hosted rental's delivery account. Keep at most six
training processes on a 64 GiB host and use one host for each matched cohort.
Let `--rent` select the delivery store.

```sh
uv run --no-sync etude launch experiments/tla_scene_stabilized.py --revision COMMIT \
  --stage parity --job cuda-collection-parity --rent rp-pro6000-s8 --quote
uv run --no-sync etude launch experiments/tla_scene_stabilized.py --revision COMMIT \
  --stage probe --rent rp-pro6000-s8 --quote
uv run --no-sync etude launch experiments/tla_scene_stabilized.py --revision COMMIT \
  --stage screen --rent rp-pro6000-s8 --quote
```

1. Launch with `--stage parity --job cuda-collection-parity`. To resume the
   December 7 run from the synced revision, add `--resume`. Wait for a successful
   `cuda-collection-parity` run before launching training. The stored
   `collection-parity.txt` shows legal log-probability and critic agreement
   before and after fused Adam at w256l8-p4 and w384l8-p4 with both backbones.
   The full-batch bound is 0.002 for both outputs, and the regrouped critic
   bound is 0.01.
2. Launch with `--stage probe`. The four `probe-no-combat-` arms target u200 with depth
   residual scaling and the small critic initialization. Compare global
   vs independent clipping, LayerNorm/ReLU vs RMSNorm/SwiGLU, and w256 vs
   w384 under fixed learning rate. Use pre-clip critic and transformer norms,
   clip fraction, value loss, warm update time, and errors to choose the
   screen settings. After the probe stops, quote and run both 32-deal
   native-v4 scores together with `--stage evaluate --rent rp-l40s-s6`.
   They provide a coarse check for regressions when there is capacity and
   enough budget for the screen quote as well. With no scoring capacity,
   use the training diagnostics to choose the screen settings.
3. Launch with `--stage screen`. The defaults use LayerNorm/ReLU, global
   clipping, and the standing learning rate. Pass
   `--screen-backbone rmsnorm_swiglu`, `--separate-critic-clip`, or
   `--wide-learning-rate-max 0.0000667` if the probe supports that change.
   The v11 control takes the standing recipe in every case.
4. After the screen stops, use `--stage evaluate --rent rp-l40s-s6` to quote
   and launch scoring. TLA compares all arms at the shared saved update and
   at comparable active time against native-v4, plus each Scene arm directly
   against the new v11 control.
   After reviewing the TLA results, set `MANABOT_SCENE_FINALISTS` to three
   comma-separated Scene screen job names in the same order on each scoring
   invocation. Quote and launch the two finalist tournaments together. They
   seat the finalists against each other on TLA and against native-v4 and
   v11 on FDN. FDN also includes the v11 vs native-v4 anchor.

For each cohort, use the latest update saved by every arm, up to u200 for the
probe and u500 for the screen. Record both reached updates with the scores.
Each screen matchup uses the same 64 deals within its format and plays all
four deck and seat assignments. The active-time budget is the fastest arm's
active training time to the shared update. Each arm uses its last checkpoint
within that budget and at most 15% below it. The final readout will use
paired-deal intervals on complete deals. A claim about reproducible
improvement also needs an independent training seed for the leading Scene
arm and v11.
