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

On December 7, 2026, hosted Etude rejected the parity and probe quotes on both
the RTX PRO 6000 ($2.69/hour) and L40S ($1.09/hour). It also rejected the
six-arm screen quote on the RTX PRO 6000. The job budgets did not cover the
requested rental windows. The USD 25 study limit is in place with zero
committed. Revise the rental windows and packing before launch. CUDA parity,
probe diagnostics, and strength results are pending.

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
commands and the shared RunPod RTX PRO 6000, with L40S as fallback. Keep at most
six training processes on a 64 GiB host and use one host for each matched cohort.
Let `--rent` select the delivery store for training quotes. For the parity
quote, pass `--stage parity --job cuda-collection-parity --quote`.

1. Launch with `--stage parity` and wait for a successful
   `cuda-collection-parity` run before launching training. The stored
   `collection-parity.txt` shows legal log-probability and critic agreement
   before and after fused Adam at w256l8-p4 and w384l8-p4 with both backbones.
   The full-batch bound is 0.002 for both outputs, and the regrouped critic
   bound is 0.01.
2. Launch with `--stage probe`. The four arms train through u200 with depth
   residual scaling and the small critic initialization. Compare global
   vs independent clipping, LayerNorm/ReLU vs RMSNorm/SwiGLU, and w256 vs
   w384 under fixed learning rate. Use pre-clip critic and transformer norms,
   clip fraction, value loss, warm update time, and errors to choose the
   screen settings. The 32-deal TLA and FDN scores against native-v4 are a
   coarse check for regressions.
3. Launch with `--stage screen`. The defaults use LayerNorm/ReLU, global
   clipping, and the standing learning rate. Pass
   `--screen-backbone rmsnorm_swiglu`, `--separate-critic-clip`, or
   `--wide-learning-rate-max 0.0000667` if the probe supports that change.
   The v11 control takes the standing recipe in every case.
4. Use `--stage evaluate` to quote and launch scoring for saved checkpoints.
   TLA screens all arms at u500 and at comparable active time against
   native-v4, plus each Scene arm directly against the new v11 control.
   After reviewing the TLA results, set `MANABOT_SCENE_FINALISTS` to three
   comma-separated Scene screen job names in the same order on each scoring
   invocation. The additional evaluation seats those three against each other
   on TLA and against native-v4 and v11 on FDN, with the v11 vs native-v4
   anchor included on FDN. Use `--source r2://manabot/jobs` for hosted runs.

Each screen matchup uses the same 64 deals within its format and plays all
four deck and seat assignments. The active-time budget is the fastest arm's
u500 active training time, using each arm's last checkpoint within that
budget. Checkpoints more than 15% below the budget do not count as
time-matched. The final readout will use paired-deal intervals on complete
deals. A claim about reproducible improvement also needs an independent
training seed for the leading Scene arm and v11.
