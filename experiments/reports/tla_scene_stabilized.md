# Stabilized ScenePolicy on TLA and FDN

Can a stabilized Scene policy beat the standing w384l8 v11 policy on held-out
TLA both per update and per hour, while also improving zero-shot play on FDN?
The probe measures whether depth-scaled residuals, a small critic readout,
independent critic clipping, and RMSNorm with SwiGLU restore healthy training
updates. The screen varies program depth, board depth, or width around
w256l8-p4. All arms within each cohort use the same TLA training population
and seed. The probe uses seed 40902 and the replacement screen uses 40903.
The study caps hosted training, parity, and scoring at USD 35. One training
seed per arm leaves seed variance unmeasured, and shared GPU contention can
affect elapsed training time.

Each Scene finalist gave up its lead over v11 in at least one direct panel.
W384l8-p4 led the two-panel TLA ranking at 53.32%, and w256l8-p4 led at
u500 on FDN with 53.91%. The direct intervals all reach or cross 50%.
W256l8-p4 is the candidate for a repeat at a second seed. It reached u500
13% sooner than v11 in active training time and finished ahead on three of
four direct point estimates. The study supports keeping the standing v11
recipe, with LayerNorm/ReLU and global clipping for Scene.

## Probe at update 200

All four corrected runs saved u200 on the same RTX PRO 6000. The
u176–u200 window had zero rejected optimizer steps and zero nonfinite
counts in each arm. The norms and critic shares below come from one
optimizer step per arm. Loss and PPO clip fraction are means across 25
updates, and active time is the median of collection plus learning time.

| Arm | Pre-clip gradient norm | Critic share of squared norm | Estimated clipped program norm | PPO clip fraction | Value loss | Active s/update |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| w256 init | 1.251 | 15.0% | 0.0280 | 8.68% | 0.06777 | 16.66 |
| w256 separate clip | 0.989 | 20.5% | 0.0321 | 6.24% | 0.05375 | 16.63 |
| w256 SwiGLU | 1.105 | 31.1% | 0.0305 | 9.66% | 0.07361 | 19.26 |
| w384 SwiGLU | 0.946 | 62.2% | 0.0313 | 7.22% | 0.05017 | 22.92 |

The screen uses LayerNorm/ReLU, global clipping, and the standing learning
rate at both widths. The init arm missed the 0.3–0.6 gradient norm target.
Its program encoder norm before clipping rose from 0.111 to 0.131 compared
with the historical MTG-785 u200 anchor, and the PPO clip fraction reached
8.68%. The historical comparison combines different revisions and uses one
optimizer sample per run.

The init critic took 15% of the squared pre-clip norm at u200, below the
25% threshold for carrying separate clipping forward. The separate clip
reduced value loss at u200 and lowered the PPO clip fraction in both the
u126–u150 and u176–u200 windows. The w256 SwiGLU arm had higher value loss
in both windows and took 19.26 versus 16.66 active seconds per update in the
final window. In the earlier window, with all four jobs still training,
the corresponding times were 13.50 and 13.67 seconds. The w384 SwiGLU arm
had lower value loss than w256 SwiGLU in both windows, so the screen keeps
the standing learning rate at w384.

Both probe tournaments scored every deal against native-v4 at u200, with
128 games per arm per format. TLA uses held-out deals and FDN tests
zero-shot transfer. Deltas are paired against w256 init on the same deals.
The brackets give 95% bootstrap intervals across the 32 four-game deals
in each format.

| Arm | TLA score | TLA delta (pp) | FDN score | FDN delta (pp) |
| --- | ---: | ---: | ---: | ---: |
| w256 init | 38.28% | | 31.25% | |
| w256 separate clip | 32.03% | −6.25 [−13.28, +0.78] | 28.12% | −3.12 [−11.72, +6.25] |
| w256 SwiGLU | 39.06% | +0.78 [−6.25, +7.81] | 33.59% | +2.34 [−4.69, +9.38] |
| w384 SwiGLU | 38.28% | 0.00 [−7.81, +7.03] | 38.28% | +7.03 [−0.78, +14.84] |

Separate clipping scored lower in both formats. The wide SwiGLU arm
had the highest FDN score and took 20% more active training time than the
init arm to reach u200. All paired intervals include zero. The screen
keeps the settings selected from the training diagnostics.
The two tournaments shared an L40S rental quoted at USD 2.50. Both used
scoring revision `1c160a46d7` and its Managym build.
[TLA probe](https://server.etude.gg/runs/d72397cfc8654f0896c13415288f77e9)
· [FDN probe](https://server.etude.gg/runs/f0c63b9efd6b4aaf9edfce1fd3c79201)

## Architecture screen

After the probe rental closed on December 8 UTC, the study had committed
USD 3.49. Etude re-quoted the selected six-arm screen at USD 23.40 for a
single 8.70-hour RTX PRO 6000 rental and placed the six jobs together on
`rp-pro6000-s8-bcb2aa94fa86`.
[Screen anchor run](https://server.etude.gg/runs/9035dbf000ed4fb591f59121b863fb89)

Five of the first six screen jobs hit uv's 300-second timeout waiting for
the shared cuDNN download lock. The remaining arm reached u1 before the
rental was stopped. The replacement starts all six arms together from
initialization on seed 40903. Packed setup now waits up to 20 minutes for
uv cache locks. The first screen yielded no matched checkpoint. Etude placed
the replacement on `rp-pro6000-s8-f70cbe036377` at the same USD 23.40 quote.
It retains the parity-verified training revision and leaves USD 5.25 of the
study cap for screen scoring at admission. All six replacement arms
delivered their first training update by 02:19 UTC on December 8.
[Replacement screen anchor](https://server.etude.gg/runs/79ecc887e0c0463f8670e69e4b2441df)

The replacement finished all six runs at u500 on one Blackwell for about
$9.6 in settled rental spend. All six terminal policy checkpoints were
delivered with digests, including p6, the last arm to reach u500. The p2
arm reached u500 first at 2.831 active hours and set the time budget. The
equal-time panel uses each arm's last checkpoint inside that budget.

| Arm | Active hours at u500 | Matched-time update | Matched active hours |
| --- | ---: | ---: | ---: |
| Scene w256l8-p4 | 3.192 | 425 | 2.629 |
| Scene w256l8-p2 | 2.831 | 500 | 2.831 |
| Scene w256l8-p6 | 4.121 | 350 | 2.724 |
| Scene w256l12-p4 | 3.577 | 400 | 2.733 |
| Scene w384l8-p4 | 3.732 | 400 | 2.797 |
| v11 w384l8 | 3.683 | 350 | 2.716 |

Active time counts collection and learning. The selected checkpoints
range from 92.9% to 100% of the p2 budget. These are times on a shared host
whose load changed as arms finished.

All six arms logged zero rejected optimizer steps and zero nonfinite counts
in u476–u500. The p6 arm's sampled pre-clip norm was 0.58, compared with 1.09
for p2 and 1.76 for p4 at the same width and board depth. Program depth
didn't order the gradient norms at this endpoint. The sample is one
optimizer step per arm, so it cannot establish persistent differences.

The first scoring submission exceeded Etude's 4 MiB worker-reply limit.
The native-v4 comparison fit as a separate 704-deal tournament. The first
640-deal head-to-head placement joined that pod during shutdown and played no
deals. Its retry on a fresh rental still exceeded the reply limit. The final
screen sends the 384 program-depth and 256 board-shape head-to-head deals in
separate jobs, each with an exclusive rental. The schedule retains all
match keys, and both checkpoint panels use the probe's scorer and card
catalog. Submit one scoring job after the preceding rental settles.

The first 384-deal program-depth pod lost its Etude join response before play.
Etude returned HTTP 502 on two L40S resubmissions. On December 8 at 07:22 UTC
Etude held the rebuilt program-depth schedule in the Blackwell queue and
the board-shape schedule in the L40S queue. Both were waiting for rentals.
Etude's last completed provisioner pass was at 07:12 UTC. After the
provisioner restarted, both jobs reached their RunPod workers shortly after
12:20 UTC. The program-depth job finished all 384 deals on an RTX PRO
6000 Blackwell, and the board-shape job finished all 256 deals on an L40S.
[Program-depth head-to-head](https://server.etude.gg/runs/0bcc06964a524999ad290e3d4495cdb4)
· [Board-shape head-to-head](https://server.etude.gg/runs/bd7bf54eaf864f12b08bcf9e17b13389)

### Held-out TLA against native-v4

P2 reached 50.0% against native-v4 at the matched time, 9.38 percentage
points ahead of v11. P6 reached 54.7% at u500, 10.55 points ahead of v11,
after taking 46% more active time than p2 to reach u500. At its own
matched-time pin, p6 reached 44.5%. The choice of training budget changes
which program depth produces the strongest policy against the heuristic.

All 704 unique deals scored, giving 256 games per matchup per panel.
The p2 u500 matchup appears in both panels. Deltas subtract v11's score
on the same deals in the same panel. Brackets give paired 95% bootstrap
intervals with the four-game deal as the resampling unit.
[TLA native-v4 tournament](https://server.etude.gg/runs/d169e118e42e4d56ae54f28c5225893b)

| Arm | Matched-time score | Matched-time delta (pp) | u500 score | u500 delta (pp) |
| --- | ---: | ---: | ---: | ---: |
| Scene w256l8-p4 | 46.48% | +5.86 [0.00, +12.12] | 46.88% | +2.73 [−3.52, +8.98] |
| Scene w256l8-p2 | 50.00% | +9.38 [+3.12, +15.62] | 50.00% | +5.86 [−0.78, +12.50] |
| Scene w256l8-p6 | 44.53% | +3.91 [−3.52, +11.33] | 54.69% | +10.55 [+3.91, +17.19] |
| Scene w256l12-p4 | 48.05% | +7.42 [+1.56, +13.67] | 50.78% | +6.64 [0.00, +12.89] |
| Scene w384l8-p4 | 49.61% | +8.98 [+3.12, +15.23] | 49.61% | +5.47 [−0.78, +11.72] |
| v11 w384l8 | 40.62% | — | 44.14% | — |

At the matched-time pins, p2 declared 61.9% of offered attacks and 87.5%
of offered blocks against native-v4. P6 declared 33.6% and 83.3%,
respectively. V11 declared 84.1% of attacks and 70.3% of blocks. These
rates reflect the opportunities each policy encountered in its own games.

### Direct TLA games against v11

The wider w384l8-p4 Scene led the two-panel direct ranking at 53.32%.
W256l8-p4 had the highest matched-time score at 54.69%, then dropped to
48.44% at u500. P2 and p6 led different panels against native-v4 but
averaged below 50% in direct play. Every direct interval reaches or crosses
50%.

Both shards delivered all 640 unique deals. Each cell covers 256 games and
shows the score and its 95% bootstrap interval across the 64 deals.

| Scene arm | Matched time | u500 |
| --- | ---: | ---: |
| w256l8-p4 | 54.69% [50.00, 59.38] | 48.44% [43.36, 53.12] |
| w256l8-p2 | 53.52% [49.22, 57.81] | 46.09% [42.19, 50.39] |
| w256l8-p6 | 47.66% [43.36, 51.95] | 51.17% [46.88, 55.47] |
| w256l12-p4 | 50.39% [45.70, 54.69] | 51.95% [47.27, 56.64] |
| w384l8-p4 | 54.30% [49.22, 59.38] | 52.34% [47.27, 57.42] |

Ranking by mean direct score across both panels advanced w384l8-p4,
w256l8-p4, and w256l12-p4, in that order, to the TLA finalist duels and
zero-shot FDN tests.

### TLA finalist duels

W384l8-p4 scored 51.17% against w256l8-p4 at matched time and 48.44% at
u500. Both beat the 12-layer finalist at u500 by a few points. All six
intervals include 50%. The tournament scored all 384 deals on Blackwell.
[TLA finalist tournament](https://server.etude.gg/runs/db80095a36784cfc99cfb5cdbd13aadb)

| Matchup, score from the first arm | Matched time | u500 |
| --- | ---: | ---: |
| w384l8-p4 vs w256l8-p4 | 51.17% [46.09, 56.25] | 48.44% [43.75, 53.52] |
| w384l8-p4 vs w256l12-p4 | 51.95% [46.88, 56.64] | 51.56% [46.48, 56.64] |
| w256l8-p4 vs w256l12-p4 | 48.05% [42.97, 52.73] | 52.73% [48.05, 57.42] |

### Zero-shot FDN against native-v4

At u500, w256l8-p4 and w384l8-p4 both scored 41.80%, 5.47 points above
v11. At matched time, the gains ranged from 0.78 to 1.56 points. All six
paired intervals include zero. FDN scores were lower than TLA scores for
every finalist and the control. The largest u500 drop among the finalists
was w256l12-p4, from 50.78% to 37.50%.

All 512 FDN native-v4 deals scored on Blackwell. The intervals below use
the same 64 four-game deals to compare each Scene arm with v11 within its
panel. [FDN native-v4 tournament](https://server.etude.gg/runs/034af64861494eb3b8d69d79cb7ccdcc)

| Arm | Matched-time score | Matched-time delta (pp) | u500 score | u500 delta (pp) |
| --- | ---: | ---: | ---: | ---: |
| Scene w256l8-p4 | 35.55% | +1.17 [−4.69, +7.03] | 41.80% | +5.47 [−1.56, +12.50] |
| Scene w256l12-p4 | 35.16% | +0.78 [−5.08, +6.64] | 37.50% | +1.17 [−4.30, +6.64] |
| Scene w384l8-p4 | 35.94% | +1.56 [−5.08, +8.20] | 41.80% | +5.47 [−0.78, +11.72] |
| v11 w384l8 | 34.38% | — | 36.33% | — |

At u500 on FDN, w256l8-p4 and w384l8-p4 declared 78.8% and 80.2% of
offered blocks, compared with 59.5% for v11. They reached the same score
while taking 66.4% and 43.2% of offered attacks, respectively.

### Direct FDN games against v11

W256l8-p4 had the strongest u500 transfer result at 53.91%, with a
95% interval of [48.44%, 59.38%]. Its matched-time score was 50.39%.
At u500, the other two finalists fell below 50%. All 384 deals scored
on L40S. [FDN head-to-head tournament](https://server.etude.gg/runs/964961b651da4395bdf9232e2b0d2fed)

| Scene arm | Matched time | u500 |
| --- | ---: | ---: |
| w256l8-p4 | 50.39% [45.31, 55.47] | 53.91% [48.44, 59.38] |
| w256l12-p4 | 51.17% [46.88, 55.47] | 45.70% [41.02, 50.39] |
| w384l8-p4 | 50.39% [44.92, 55.86] | 48.83% [42.58, 55.08] |

## Hosted runs

Parity and both training cohorts use the RTX PRO 6000. On December 7,
2026, the live offer omitted GPU memory, so Etude priced training as
exclusive rentals. Setting the supply's usable GPU memory to 80 GiB let
Etude quote each full cohort on one host.

| Initial window | RunPod supply | Requested job hours | Window cap | Hosted quote |
| --- | --- | ---: | ---: | ---: |
| CUDA parity | `rp-pro6000-s8` | 2.01 | $6.10 | $6.08 |
| Four probe arms | `rp-pro6000-s8` | 2.42 | $7.20 | $7.18 |
| Six screen arms | `rp-pro6000-s8` | 8.44 | $23.40 | $23.38 |
| Scoring | `rp-l40s-s6` | Set by dollar cap | $2.50 per stage | $1.09/hour |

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

On December 8, L40S capacity was unavailable at the native-v4 FDN and TLA
finalist quotes. Each switched to an RTX PRO 6000 at a $1.25 cap. The FDN
head-to-head ran on L40S between those windows. All three used the pinned
scorer revision `dfdcda383148` and BF16 inference. Etude reported $16.68 of
the $35 study ceiling committed after all scoring rentals closed.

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

Use a Managym extension built from the scoring checkout when quoting and
launching tournaments. The extension supplies the recorded card catalog digest.
Recover that checkout with `etude source <eval-run-address> <directory>` for
follow-up tournaments that need the same scoring environment.

For the completed probe's scoring environment, recover
`tla_scene_stabilized/evals-d8901ef8c9fa`. The recovered declaration selects
seed 40902 for both cohorts. Apply the experiment-file diff from `cdead2857f`
to select seed 40903 and the experiment-file diffs from `c6b7aef16e` and
`2cc0a06d47` to split the scoring jobs. Keep the recovered Managym build
and verify that the scorer and card catalog digests still match the probe.
Commit the declaration in the recovered checkout and run the evaluation
commands from there with `--revision HEAD`.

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
4. After the screen stops, quote scoring from the recovered checkout with
   `uv run --no-sync python -m etude launch experiments/tla_scene_stabilized.py
   --revision HEAD --stage evaluate --rent rp-l40s-s6 --quote`. Check that
   both panels have checkpoints for all six arms before launching. TLA
   compares all arms at the shared saved update and
   at comparable active time against native-v4, plus each Scene arm directly
   against the new v11 control. The native-v4 tournament, program-depth
   head-to-head, and board-shape head-to-head take separate L40S windows.
   Their combined cap is $2.50. A full schedule can exceed the quote endpoint's 1 MiB
   request limit. For this study, the pricing request omitted the executable
   config and preserved each job's resources, inputs, and dollar cap. The
   launch submitted the full executable schedules.
   After reviewing the TLA results, set `MANABOT_SCENE_FINALISTS` to three
   comma-separated Scene screen job names in the same order on each scoring
   invocation. Quote and launch the TLA finalist duels, FDN native-v4
   tournament, and FDN v11 head-to-head in separate windows. FDN also
   includes the v11 vs native-v4 anchor.

For each cohort, use the latest update saved by every arm, up to u200 for the
probe and u500 for the screen. Record both reached updates with the scores.
Each screen matchup uses the same 64 deals within its format and plays all
four deck and seat assignments. The active-time budget is the fastest arm's
active training time to the shared update. Each arm uses its last checkpoint
within that budget and at most 15% below it. The readout uses paired-deal
intervals on complete deals. A claim about reproducible
improvement also needs an independent training seed for the leading Scene
arm and v11.
