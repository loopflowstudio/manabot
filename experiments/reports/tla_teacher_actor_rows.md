# Actor-only teacher forwarding on TLA trophy decks

Can forwarding the frozen teacher only on rows selected for the actor save
training time while preserving the playing strength of the w384l8 kickstart
recipe? On two paired training seeds at u40, the prediction is at least 20%
lower elapsed training time, a held-out head-to-head score of at least 0.48 at
equal updates, and a score above 0.50 at equal wall time. A result under 20%
time saved, under 0.48 at equal updates, or at most 0.50 at equal wall time
refutes the corresponding prediction. The cost cap is USD25
including the diagnostic rentals.

## Held-out results · December 1–2, 2026

Actor rows cut time to u40 by 32.8% on seed 40901 and 40.5% on seed
40902. The equal-update head-to-head scores were 53.2% and 51.6%, with
both deal intervals spanning 50%. At the nearest saved checkpoints in
elapsed time, actor rows scored 67.2% and 57.8% head-to-head and scored
higher against the heuristic on both seeds. At equal updates, the
heuristic scores favored a different arm on each seed.

| Seed | Equal updates, actor / dense | Time saved | Equal wall time, actor / dense | Dense minus actor time at matched checkpoints |
| --- | --- | ---: | --- | ---: |
| 40901 | u40 69.22 min / u40 102.94 min | 32.8% | u40 69.22 min / u28 73.10 min | +3.88 min |
| 40902 | u40 61.90 min / u40 104.09 min | 40.5% | u40 61.90 min / u24 57.79 min | −4.11 min |

Each score is shown with its 95% percentile interval and wins, draws and
losses for the first player. The intervals use 2,000 resamples of whole
deals, with shared draws across the three matchups in each reading.

| Seed | Matchup | Equal updates | Equal wall time |
| --- | --- | --- | --- |
| 40901 | Actor vs. dense | 53.2% [45.2–62.1], 66/0/58 | 67.2% [61.7–73.4], 86/0/42 |
| 40901 | Actor vs. heuristic | 36.3% [29.0–43.5], 45/0/79 | 37.5% [29.7–45.3], 48/0/80 |
| 40901 | Dense vs. heuristic | 38.7% [31.5–46.0], 48/0/76 | 33.6% [25.0–42.2], 43/0/85 |
| 40902 | Actor vs. dense | 51.6% [45.3–58.6], 66/0/62 | 57.8% [52.3–64.1], 74/0/54 |
| 40902 | Actor vs. heuristic | 44.5% [37.5–51.6], 57/0/71 | 44.5% [37.5–51.6], 57/0/71 |
| 40902 | Dense vs. heuristic | 39.1% [31.2–46.9], 50/0/78 | 30.5% [24.2–36.7], 39/0/89 |

Etude evaluation `tla-teacher-actor-rows-agents-v1-25f6ed2f8bf7` recorded
320 distinct four-leg matches and 1,279 valid games. Leg 3 of held-out
deal 16 (deal seed 40915) in the seed 40901 equal-update head-to-head
replayed but ended with `environment or observation truncated`. All three
matchups at that endpoint use the remaining 31 deals. The other readings
each use 32 complete deals. The intervals quantify deal variation within
each seed. The two training seeds give two observations of training variation.

The four `tla_teacher_actor_rows` training runs used GPU
`GPU-f3267196-dc65-d1b7-6142-a685cda4ac07`, driver 595.112.07,
Torch 2.15.0+cu132, and native extension SHA-256
`c56222162a0d8898058dd35a7f2f8d9df13d672e5d3716446340bde84c9fc617`.
Teacher time is included in learner time. The learner used on-policy
games, so completed decision counts differ between arms.

| Run | Collection | Learner | Teacher forward | Completed games | Learner decisions | Game failures | Discarded samples |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `actor@40901` | 18.15 min | 50.44 min | 13.59 min | 10,655 | 1,998,639 | 3 | 538 |
| `dense@40901` | 15.12 min | 87.15 min | 51.80 min | 10,619 | 1,920,583 | 3 | 1,042 |
| `actor@40902` | 14.43 min | 46.87 min | 12.72 min | 10,681 | 1,875,694 | 2 | 486 |
| `dense@40902` | 15.15 min | 88.25 min | 52.35 min | 10,624 | 1,951,993 | 3 | 1,143 |

On December 2, Etude's metric-free discovery state prevented the initial
evaluation from reading any endpoint times. Commit `8cf9a690a` reads
the metric from the sealed runs before selecting endpoints. Evaluation
ran on the frozen actor tree with this repair (`7214164ec46b`), with the
source checkout on `PYTHONPATH` so heuristic source identity could read
the tracked Rust files. The four training runs and the scoring schedule
use the original pins and selection rule.

The sealed Etude runs and replay receipts are retained in
`.runs/mtg-575/strength/cohort-records/`. All 44 raw checkpoint digests
verified after transfer. Reading the copied metric blocks and scores
reproduced the report data in `cohort-results.json`.

Etude recorded rental `exp73-layout-gpu-96c69754de00` deleted at 04:21 UTC
with USD3.8794 billed plus an estimated USD0.2443. RunPod confirmed deletion
with HTTP 404.

## Strength comparison

Train the dense control and actor-row candidate on one dedicated RunPod L4,
in the order dense then actor for seed 40901 and actor then dense for seed
40902. The experiment uses the pinned w160l8 u2000 teacher, the trophy pool
snapshot, the w384l8 student and one learning epoch. Both arms use the same
locked dependencies, native build, observation capacities and bounded game
recovery from the trophy recipe. Retain game errors, discarded samples and
completed work per update with active phase timings. Save raw checkpoints
at u0 and every four updates through u40. Measure elapsed monotonic time
from the first update until each checkpoint publication returns.

For each seed, score the two u40 policies and the checkpoints nearest to
the earlier of the two u40 wall times. An elapsed-time tie selects the
earlier update. Each comparison includes head-to-head and both checkpoints
against the versioned trophy heuristic. All three matchups use the same
32 held-out trophy deals, 128 games each across four deck and seat assignments,
at float32 evaluation precision. Identical matchup and checkpoint pairs are
scored once and shared by both endpoint readings. Report wins, draws,
losses and the 95% interval resampling whole deals for each seed, alongside
both endpoints' checkpoint updates and wall times. Report incomplete deals
and use the common set of complete four-leg deals in each paired reading.
Review weighs the equal-update and equal-time readings after seeing the results.

The training revisions were `3d54aac70` (actor) and `90e3e984f` (dense).
If the locally created dense commit is missing, recreate its source tree
from the frozen actor commit and the dense module in `0602bc78d`. Git can
assign the reconstructed commit a new ID.

```sh
actor=3d54aac7001e3574d5898fb883d85ca564068daa
dense=90e3e984f9733eb1fb5ef11971c7374ebea1b815

if ! git cat-file -e "$dense^{commit}" 2>/dev/null; then
  update=manabot/training/updates/damped_policy.py
  index_dir=$(mktemp -d)
  export GIT_INDEX_FILE="$index_dir/index"
  git read-tree "$actor"
  git update-index --cacheinfo "100644,$(git rev-parse "0602bc78d:$update"),$update"
  dense_tree=$(git write-tree)
  dense=$(git commit-tree "$dense_tree" -p "$actor" -m 'Freeze the dense teacher control')
  unset GIT_INDEX_FILE
  rm "$index_dir/index"
  rmdir "$index_dir"
fi
git diff --name-only "$actor" "$dense"
```

Stage both source trees and the two pinned inputs on the same rented L4.
Use a fresh shared `ETUDE_HOME` with `MTG575_INPUTS` pointing to the staged
input files. Build the engine once from the common tree and keep the locked
environment while switching revisions. The L4 window is up to 14 hours with
`--max-usd 21`, including scoring. Run the jobs serially and select the
evaluation from the resulting saved checkpoint times.

```sh
file=experiments/tla_teacher_actor_rows.py
git switch --detach "$dense"
uv run --no-sync etude train "$file" --job dense --seed 40901
git switch --detach "$actor"
uv run --no-sync etude train "$file" --job actor --seed 40901
uv run --no-sync etude train "$file" --job actor --seed 40902
git switch --detach "$dense"
uv run --no-sync etude train "$file" --job dense --seed 40902
git switch --detach "$actor"
git cherry-pick 8cf9a690a
PYTHONPATH="$PWD" ETUDE_INPUTS_DIR="$MTG575_INPUTS" MANABOT_EVAL_DEVICE=cuda \
  uv run --no-sync etude eval "$file"
uv run --no-sync etude report "$file"
```

Retain the sealed Etude runs and replay evidence from the rental's `track/`
directory before terminating the machine.

## L4 preflight · December 1, 2026

`tla_teacher_actor_rows_preflight/actor@40902` and `dense@40902` each
completed one update on the same L4 with the shared native build. Both
published raw checkpoints at u0 and u1 and logged zero game errors.
The host recorded GPU UUID `GPU-2d34235c-77b0-5cf1-0f56-fdead3c8118b`,
driver 595.112.07, Torch 2.15.0+cu132 and native extension SHA-256
`e4fd732fbd590712249cf27c923908b795aec530b7f9e68e33c6d5f28793631f`.

| Arm | Learner rows | Active learner time | Wall time through u1 publication |
| --- | ---: | ---: | ---: |
| Actor rows | 57,514 | 105.76 s | 144.58 s |
| Dense | 57,514 | 215.53 s | 255.02 s |

Both u1 checkpoints loaded for a four-leg head-to-head and one four-leg
comparison per checkpoint against the versioned heuristic. All twelve games
replayed on one training-pool deal. Preflight runs, replay records and host
details are retained under `.runs/mtg-575/strength/`.

Etude recorded `exp73-layout-gpu-285a5faa6842` deleted at 21:19 UTC for
an estimated USD0.21. RunPod confirmed deletion with HTTP 404.

## Fixed-rollout characterization

The pinned dense and candidate teacher forwards read a shared CUDA rollout
from the w384l8, one-epoch, actor-filter benchmark at seed 40902. The probe
sampled eight mixed chunks across 58,052 decisions, with 1,988 dense rows
and 449 selected actor rows. The noise-floor arm forwarded every dense
row in four smaller calls per chunk, then compared the same selected rows.
Statistics below are in nats except argmax agreement.

| Compared with dense at the same precision | Mean / median absolute log delta | Max log delta | Mean / p95 per-row KL | Argmax agreement |
| --- | ---: | ---: | ---: | ---: |
| Float32 actor rows | 1.31e-6 / 4.77e-7 | 2.29e-5 | -9.18e-10 / 6.74e-8 | 449/449 |
| BF16 actor rows | 0.01900 / 0.00120 | 0.34365 | 4.64e-5 / 1.09e-4 | 445/449 |
| BF16 dense re-chunked | 0.02025 / 0.00138 | 0.49999 | 4.59e-5 / 1.76e-4 | 448/449 |

Float32 passed `rtol=1e-5, atol=2e-6` on legal log probabilities.
The slightly negative float32 KL mean comes from using the rounded
float32 log probabilities. The largest BF16 actor-row change was on an
action with dense probability 1.22e-16. The largest twelve log deltas
occurred on actions with dense probability at most 1.40e-4. The actor
comparison and the re-chunking control produced similar KL magnitudes.
Four BF16 argmaxes still changed with actor selection. This check
measures target perturbations on one rollout.

Reproduce with `.runs/mtg-575/epochs/characterize_actor.py`,
`actor_benchmark.py` (the original one-epoch adapter), and
`actor_damped_policy.py` (the candidate module). Run from the pinned CUDA
base with the shared environment and input files. The receipt
`actor-characterization.json` holds the per-row KLs and the probabilities
for the largest deltas. The CUDA module under test matches `ebd2155cc`.
