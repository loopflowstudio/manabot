# Stabilized ScenePolicy on TLA and FDN

Can a stabilized Scene policy beat the standing w384l8 v11 policy on held-out
TLA both per update and per hour, while also improving zero-shot play on FDN?
The probe measures whether depth-scaled residuals, a small critic readout,
independent critic clipping, and RMSNorm with SwiGLU restore healthy training
updates. The screen varies program depth, board depth, or width around
w256l8-p4. All arms use the same TLA training population and seed 40902. The
study caps hosted training, parity, and scoring at USD 25. One training seed
leaves seed variance unmeasured, and shared GPU contention can affect elapsed
training time.

On December 7, 2026, hosted Etude accepted the resized standalone CUDA parity
window. It still rejected both training cohorts. The RunPod offers lacked a
GPU memory capacity, so Etude quoted only one exclusive job per host when
given short diagnostic windows with enough dollars for a solo run. The
packed budgets require all four probe arms or all six screen arms to fit on
one host. The two-tournament scoring windows also require packing. The USD
25 limit has zero committed. CUDA parity, probe diagnostics, and strength
results are pending.

| Window | RunPod supply | Job hours | Window cap | Hosted quote |
| --- | --- | ---: | ---: | --- |
| CUDA parity | `rp-pro6000-s8` | 2.01 | $6.10 | $6.08 accepted |
| Four probe arms | `rp-l40s-s6` | 2.86 | $3.40 | $0.85 per arm refused |
| Six screen arms | `rp-pro6000-s8` | 2.71 | $7.98 | $1.33 per arm refused |
| Three scoring windows | `rp-l40s-s6` | 2.04 each | $7.50 | Pending checkpoints and packed capacity |
| Total | | | **$24.98** | |

The windows use $2.69/hour on the RTX PRO 6000 and $1.09/hour on L40S,
including a 15-minute startup reserve. Before submitting parity, verify
that the two supplies advertise usable GPU memory and that each training
quote places its whole cohort together. At the reference six-slot v11 pace
of 48.5 seconds/update, the screen window allows roughly 200 updates before
job overhead. The Scene arms' pace on this revision is unmeasured.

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
commands. Keep at most six training processes on a 64 GiB host and use one
host for each matched cohort. Let `--rent` select the delivery store.

```sh
uv run --no-sync etude launch experiments/tla_scene_stabilized.py --revision COMMIT \
  --stage parity --job cuda-collection-parity --rent rp-pro6000-s8 --quote
uv run --no-sync etude launch experiments/tla_scene_stabilized.py --revision COMMIT \
  --stage probe --rent rp-l40s-s6 --quote
uv run --no-sync etude launch experiments/tla_scene_stabilized.py --revision COMMIT \
  --stage screen --rent rp-pro6000-s8 --quote
```

1. Launch with `--stage parity` and wait for a successful
   `cuda-collection-parity` run before launching training. The stored
   `collection-parity.txt` shows legal log-probability and critic agreement
   before and after fused Adam at w256l8-p4 and w384l8-p4 with both backbones.
   The full-batch bound is 0.002 for both outputs, and the regrouped critic
   bound is 0.01.
2. Launch with `--stage probe`. The four arms target u200 with depth
   residual scaling and the small critic initialization. Compare global
   vs independent clipping, LayerNorm/ReLU vs RMSNorm/SwiGLU, and w256 vs
   w384 under fixed learning rate. Use pre-clip critic and transformer norms,
   clip fraction, value loss, warm update time, and errors to choose the
   screen settings. After the probe stops, quote and run both 32-deal
   native-v4 scores together with `--stage evaluate --rent rp-l40s-s6`.
   They provide a coarse check for regressions. Wait for both before
   submitting the screen.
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
