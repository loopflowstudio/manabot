# Restarting self-play from contested boards

Can a critic learn more from extra continuations of close board states
than from starting every game at turn one? The local fixture showed that
a captured position can restart and contribute rows to both losses.
**No production runs have been scored**, so there is no evidence yet
that restarts improve value estimates or full-game play.

## What the comparison would isolate

The four forks share a from-scratch `w384l8` parent trained on a 50/50
TLA/FDN seat mixture. They start from its update-400 learner milestone
with raw weights, EMA and Adam intact, and hold the parent's update-401
learning rate and damping for up to 200 more updates. Two fresh-only
controls show how much ordinary fork variation to expect. Control A
shares a seed with both restart arms, and control B uses a different one.

| Arm | Where episodes start |
| --- | --- |
| Fresh-only controls | New games |
| Midgame restarts | New games plus captured decisions on turns 2–7, with at least 6 life on both sides |
| Late restarts | New games plus captured decisions from turn 6 onward |

Both restart arms capture fresh decisions with at least three legal
actions and a life difference of at most 10. They reserve 80% of episode
starts for new games and target up to 20% restarts when eligible roots
exist. Continuations reshuffle the libraries and play to a terminal
outcome. The 20% describes episode starts, not the share of training
rows. Count actual starts and retained rows before interpreting any effect.

The restart rows also use terminal value targets and all positive-weight
restart rows reach critic loss. That bundles the choice of starting state
with a different value target and critic filter. A positive result would
support testing the bundle, without telling us which part helped.

## What would make restarts useful?

Read the critic and full-game outcomes together. On common held-out
roots, Value Lens compares value predictions to continuation outcomes
and estimates the sampling noise floor. Score against each fork's own
continuations to check calibration under its policy. For late restarts,
a clearer estimate on contested turns 2–5 as well as turn 6 onward
would suggest that the benefit reaches earlier decisions through
bootstrapping. Fresh-game Brier is useful for monitoring, but its
progress bins overlap the restart region and cannot establish that.

For full-game strength, compare raw fork policies against both controls
on 64 crossed TLA and 64 crossed FDN deals per checkpoint. Read active
time alongside equal-update scores. When pooling checkpoints, keep
all legs and checkpoints of a deal together. Checkpoints from one
training seed do not replicate the experiment.

Keep fresh-only training as the default. Revisit if production forks
improve contested-board calibration beyond root-level noise and hold
up against both controls in full games. Confirm a promising result on
another seed before making it a recipe default. The paid-compute cap
for the planned experiment is $6.50, with scoring on owned compute.

## Local handoff smoke

A two-update CPU fixture used 16-card Gray Ogre mirrors, a width-16
model, six streams, and capture probability 1. It captured 32 roots
per update. At update 2 it completed one restart, with 51 snapshot
rows reaching critic loss and 13 retained for the actor. Fresh-game
Brier was 0.2515 and 0.2507 at the two updates.

```sh
mkdir -p .runs
smoke_dir=$(mktemp -d .runs/state-reinjection-smoke-XXXXXX)
printf '%s\n' 'from experiments.state_reinjection import train' > "$smoke_dir/recipe.py"
ETUDE_TRACK_DIR="$smoke_dir/track" uv run --extra artifacts etude train \
  "$smoke_dir/recipe.py" --experiment state_reinjection_smoke \
  --config '{"arm":"midgame-restarts","fixture":true,"device":"cpu","updates":2,"checkpoint_every":2,"streams":6,"rows":64,"workers":1,"threads":1}'
ckpt="$smoke_dir/track/state_reinjection_smoke/out/policies/00000002-raw.safetensors"
uv run python scripts/run_value_lens.py capture --checkpoint "$ckpt" \
  --match gray-ogre --games 4 --roots 4 --pilot 2 --half 2 --streams 4 \
  --out-dir "$smoke_dir/lens"
uv run python scripts/run_value_lens.py score --cache "$smoke_dir/lens" --checkpoint "$ckpt"
```

The raw checkpoint supplied all four Value Lens roots and all 24
continuations. Re-scoring the cache reproduced the table, but none
of the roots met the contested pilot interval. Peak process RSS was
460 MiB for training and 382 MiB for capture. That checks the handoff
and metrics, not warm-Adam training, realistic capture rates or a
calibration gain.

## Evidence

[Experiment declaration](../state_reinjection.py) ·
[Value Lens capture and scoring](../../docs/evaluation.md#real-game-value-lens).
The production forks depend on the parent's `00000400-learner.safetensors`.
