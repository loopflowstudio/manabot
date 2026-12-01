# Actor-only teacher forwarding on TLA trophy decks

Can forwarding the frozen teacher only on rows selected for the actor save
training time while preserving the playing strength of the w384l8 kickstart
recipe? On two paired training seeds at u40, the prediction is at least 20%
lower elapsed training time, a held-out head-to-head score of at least 0.48 at
equal updates, and a score above 0.50 at equal wall time. A result under 20%
time saved, under 0.48 at equal updates, or at most 0.50 at equal wall time
refutes the corresponding prediction. The cost cap is USD25
including the diagnostic rentals. Held-out strength scoring is pending.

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

On the launch checkout, set `actor` to the frozen candidate experiment
commit. Create the dense control from the same tree using a temporary Git
index and the dense update module from `0602bc78d`. The command leaves the
checkout and its index untouched.

```sh
actor=FROZEN_EXPERIMENT_COMMIT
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
git diff --name-only "$actor" "$dense"
```

Stage both exact commits and the two pinned inputs on the same rented L4.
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
ETUDE_INPUTS_DIR="$MTG575_INPUTS" MANABOT_EVAL_DEVICE=cuda \
  uv run --no-sync etude eval "$file"
uv run --no-sync etude report "$file"
```

Retain the sealed Etude runs and replay evidence from the rental's `track/`
directory before terminating the machine. The experiment source is frozen at
`3d54aac7001e3574d5898fb883d85ca564068daa`. Its paired dense tree is
`90e3e984f9733eb1fb5ef11971c7374ebea1b815`.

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
replayed on one training-pool deal. The u40 cohort and held-out scores are
pending. Preflight runs, replay records and host details are retained under
`.runs/mtg-575/strength/`.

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
measures target perturbations on one rollout. Playing strength is unmeasured.

Reproduce with `.runs/mtg-575/epochs/characterize_actor.py`,
`actor_benchmark.py` (the original one-epoch adapter), and
`actor_damped_policy.py` (the candidate module). Run from the pinned CUDA
base with the shared environment and input files. The receipt
`actor-characterization.json` holds the per-row KLs and the probabilities
for the largest deltas. The CUDA module under test matches `ebd2155cc`.
