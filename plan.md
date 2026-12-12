# Execution plan: Scene `credit_assignment_forks` (Task 765bd7)

## Budget & placement constraints

- **Hard Etude cap:** `<= $25.00` total (**Colab ONLY** — `colab-g4-s8` preferred with `max_hours=11.9`, fallback `colab-l4-4x-s2`; never RunPod).
  - Note: check `etude limits` (`credit_assignment_forks` is currently at `$15.00`); raise to `$25.00` with `doppler run -p manabot -c prd -- etude limit credit_assignment_forks 25` if needed before launching all 9 arms.
- **All evaluations run locally at $0 on M4 Max MLX:** `ETUDE_EVAL_WORKERS=1` (never `mini-r2`, never rented GPU).

## Step-by-step runbook for `experiment-run`

### 1. Acquire the Scene `w160l8-p4` `u400` warm-Adam parent anchor

First check whether `small_exit/anchor-u400@81002` (or `@81001`) has finished delivering its R2 outputs (both succeeded on `colab-g4-s8-d3f1fda07e0c` for `$1.45` / `$1.11`, pending courier retry on `game-attempts/*.jsonl` at design time):

```bash
mkdir -p .lf/scratch/parent
doppler run -p manabot -c prd -- etude fetch small_exit/anchor-u400@81002 out/policies/00000400-learner.safetensors .lf/scratch/parent/
doppler run -p manabot -c prd -- etude fetch small_exit/anchor-u400@81002 out/policies/00000400-raw.safetensors .lf/scratch/parent/
doppler run -p manabot -c prd -- etude fetch small_exit/anchor-u400@81002 out/policies/00000400-ema.safetensors .lf/scratch/parent/
```

- **If delivered:** Pin `PARENT_LEARNER` (`00000400-learner.safetensors`) and `PARENT_POLICY` (`00000400-ema.safetensors` — or `00000400-raw.safetensors` if `small_exit` only published raw) in `experiments/credit_assignment_forks.py`. Saves ~$1.45 and ~1.7h.
- **If `d3f1fda07e0c` expires without delivering:** Launch the built-in `--stage anchor` fallback on `colab-g4-s8` (`max_hours=11.9`, `max_usd=$2.00`, ~1.7h actual):
  ```bash
  doppler run -p manabot -c prd -- uv run --no-sync etude launch experiments/credit_assignment_forks.py --rent colab-g4-s8 --revision "$(git rev-parse HEAD)" --stage anchor
  ```
  Then fetch `parent-u400@81002`'s `00000400-raw.safetensors` into `.lf/scratch/parent/`.

### 2. Run the offline Scene causal/retention probe & calibrate `ADVANTAGE_SCALES`

Run BOTH offline probes locally on M4 Max using the Scene `u400` parent **raw** policy (matching collection weights):

```bash
# 2a. Filter replay (complete-games, matching Scene standing training; ~16k+ rows)
uv run --no-sync python scripts/credit_assignment_probe.py filter-replay \
  --checkpoint .lf/scratch/parent/00000400-raw.safetensors \
  --population tla --device mps --streams 16 --transitions 64 \
  --batch-closure complete-games \
  --out-dir .lf/scratch/scene-probe/filter-replay

# 2b. Causal cast-vs-pass branch probe (120 balanced Main 1 / Main 2 / Opponent-turn roots x 16 paired rollouts)
uv run --no-sync python scripts/credit_assignment_probe.py branch-probe \
  --checkpoint .lf/scratch/parent/00000400-raw.safetensors \
  --population tla --device mps --streams 16 --roots 120 --rollouts 16 \
  --out-dir .lf/scratch/scene-probe/branch-probe
```

Record the measured Scene `advantage_scale` values for `own-turn-0.00`, `own-turn-0.10`, `own-turn-0.50`, and `phase-segment-0.70` in `experiments/credit_assignment_forks.py`, set `ADVANTAGE_SCALES_CALIBRATED = True`, populate the Scene offline probe section of `experiments/reports/credit_assignment_forks.md`, run `uv run --no-sync etude check experiments/credit_assignment_forks.py`, and commit before launching the forks.

### 3. Queue all 9 warm-Adam Scene forks on `colab-g4-s8`

```bash
doppler run -p manabot -c prd -- etude limit credit_assignment_forks 25
doppler run -p manabot -c prd -- uv run --no-sync etude launch \
  experiments/credit_assignment_forks.py \
  --rent colab-g4-s8 \
  --revision "$(git rev-parse HEAD)"
```

All 9 arms (`FORK_RESOURCES = Resources(vram_gb=8, ram_gb=11, vcpus=2)`, `max_hours=11.9`, `max_usd=$2.25` each) pack up to 8-way onto `colab-g4-s8` right behind active Colab runs (~$7–$13 expected actual, <= $22.25 ceiling including optional anchor).

### 4. Score locally at $0 on M4 Max MLX (`ETUDE_EVAL_WORKERS=1`)

Once forks finish and deliver `00000100-ema.safetensors`..`00000400-ema.safetensors`:

```bash
ETUDE_EVAL_WORKERS=1 MANABOT_EVAL_DEVICE=mlx \
  doppler run -p manabot -c prd -- uv run --no-sync etude eval \
  experiments/credit_assignment_forks.py \
  --source r2://manabot/jobs
```

Verify complete coverage across:
- `tla-native-v4-curve` (64 deals × 4 milestones × 9 arms) + `tla-native-v4-endpoint-extra` (+64 deals at u400 -> 128 deals/arm)
- `tla-fork-control-a-u200` (64 deals × 8 challengers) + `tla-fork-control-a-u400` (128 deals × 8 challengers)
- `tla-parent-kl` (32 deals × u200/u400 × 9 arms)
- Optional: `scripts/run_value_lens.py` on M4 Max MLX for `fork-v095` and top finalists if critic accuracy differs.

### 5. Decision & promotion

Compare all 9 arms against both `fork-control-a` and the `fork-control-b` A/A noise floor, inspect Main 1 / Main 2 / opponent-turn cast-when-able and fixed-parent KL/cast-delta, update `experiments/reports/credit_assignment_forks.md` + `experiments/ledger.tsv`, and promote any clear winner into `DampedPolicyLearning` / `tla_trophy.py` defaults.
