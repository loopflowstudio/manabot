# CUDA self-play forward compilation

**Decision at measurement.** Collection inference is a measured candidate at w160. There are zero production slices ready. The historical compiled arm used narrow minibatches, a different L4 session from its eager control, and an earlier engine. The next comparison is eager versus Inductor on the same L4 with the standing 256-row minibatch. Promotion depends on the result at each model size.

## What the eight-update runs measured

At `19cf5408d24b`, seed 40901, 256 streams, two-slot Colab L4, BF16, bucketed live tokens, fused Adam, w160l8 5×32. Means below use u3–8. Read the sealed Etude Update time rows at `r2://manabot/jobs/tla_aligned_bf16/bf16-5x32-{fused,compiled,mb256}@40901/metrics/`. Copies of the three metric blocks and their declarations are under `.runs/mtg689/receipts/tla_aligned_bf16/`. The manifest pins `experiments/data/tla_aligned_bf16/bench_summary.json` at `bd62fc814b8d183b1767c6753797372248c5fc691db1ff1b03e72af12107f319`. Host sessions and SDPA dispatch are in [the run ledger](../experiments/reports/tla_aligned_bf16.md).

| u3–8, seconds per update unless indicated | Eager ~64 | Compiled ~64 | Eager 256 |
|---|---:|---:|---:|
| Collection | 76.5 | 38.5 | 80.3 |
| Environment step incl. encoding | 5.18 | 5.54 | 19.37 |
| Native stepping / encoding (children) | 3.69 / 0.87 | 4.14 / 0.85 | 17.71 / 1.04 |
| Observation retention / preparation | 0.23 / 15.56 | 0.21 / 15.32 | 0.27 / 15.34 |
| Inference and action selection | 51.23 | 13.80 | 41.31 |
| Rollout recording / assembly | 0.59 / 0.13 | 0.49 / 0.12 | 0.50 / 0.12 |
| Stream bookkeeping | 1.63 | 1.49 | 1.75 |
| Learning incl. optimizer | 57.49 | 33.87 | 18.29 |
| Mean active seconds/update | 134.0 | 72.4 | 98.6 |
| Games/h, total games ÷ total active hours | 6,914 | 12,802 | 9,397 |
| Collection sample calls in six updates / mean rows per call | 4,739 / 70.1 | 4,290 / 77.3 | 3,779 / 91.1 |
| Idle stream steps in six updates | 880,963 | 766,458 | 623,152 |
| Peak process RSS / CUDA allocated (decimal GB, published summary) | 3.47 / 1.52 | 4.63 / 1.53 | 3.48 / 2.22 |

Both seats shared one self-policy and one sample group per vector step. The frozen collector increments micro-steps by active rows and idle steps by the other slots. Thus calls = (Δenvironment decisions + Δidle stream steps) / 256; the six-update decision counts were 332,221 / 331,782 / 344,272. These are collection sample calls. Other policy work, e.g. learner bootstrap, has its own calls. Complete-game closure explains idle slots. No serving-limit diagnosis follows from these counts.

The published 7,198 / 12,908 / 9,960 games/h average the six individual update rates. The table uses a ratio of totals. Eager ~64 occupied session `0d351df6228b`; compiled ~64 and eager 256 used `f67155ddb0ae`. Co-tenants changed. Eager 256 had a 142.2 s collection on u5. The apparent 1.85× steady speedup also excludes a large startup cost. Through u2, compiled accumulated 866.4 active seconds against eager's 265.0. Through u8, compiled still took **1,300.9 s against 1,069.0 s**. Keep cold-start time and the first cumulative crossover in any result.

The biggest observed phase difference is in collection inference. Lower launch overhead is a hypothesis. The raw rows already differ in games, actions sampled per update and idle work. Selected pre-step log-ratio peaks at u3–8 were 0.00310 eager and 0.00749 compiled, with zero rejected steps. These metrics compare collection and learner within an arm. They do not quantify between-arm policy differences. The 400-update strength screen used eager execution. The former w384 bench used 8×48; standing v3 uses 6×64. There is no measured compiled-256 speed, long-run strength result, or paired-host memory headroom for either target. See also the fixed-hardware caveats in [training update time](../experiments/reports/training-update-time.md).

## One-host comparison

On December 3 the checkout host was Darwin arm64. Etude listed the two `mtg344-l4` rentals running `tla_scene_parity` seeds 50903/50904 and the Colab L4 running `tla_fdn_champion` seed 65501. The measurement pass started no workers or rentals. The December 3 steer then approved a dedicated L4 under USD 10. Prioritize v3 solo, v2 solo, same-row numerical parity, then packed headroom. The [solo timing protocol](../experiments/reports/tla_compile.md) records the Etude driver and its limits.

Freeze both arms at `7b115505fe9ac5df36d0b4a000f2e2976557e2d2` including Rust preparation from `c20901af44`, one release engine build, locked CPython 3.13 / Torch 2.15.0+cu132 / Etude 0.5.1. Record actual installed versions, engine binary and lock digests, GPU UUID, driver, CPU model, schedulable CPUs, quota and memory limit with every cell (the host fields formerly recorded in TrainingRun.host). Repeat both arms after any source or machine change. Use the pinned pools-v2 corpus SHA-256 `fcf307a506405682936f8310f6eb1059cba23c2ee2ff947e6b137af449004ecb`; retain each run's admitted roster, vocabulary, input readings and lookup digests.

* v3 uses the standing builder. v2 uses the pre-v3 model/learning choices from `e1142b3240a2` on this build (w160l8, 5×32, FFN 1280, QK normalization off, z-loss zero, two epochs). v3 is w384l8, 6×64, FFN 1536, QK normalization on, z-loss 1e-4, one epoch. Both use fresh initialization, v11, 2,048 facts, 128 cards and 96 permanents per player, 64 action slots, first-legal overflow, 32 events, complete games, 256 streams, four workers, two threads, transitions 64, learner/bootstrap execution rows 512, BF16, fused Adam, minibatch_rows 256 and Rust host preparation. Compare serialized settings within each size.
* Primary metric is one seed's active seconds/update. For each size run seeds 40901 and 40902 separately, then as a two-seed pack, on the same otherwise idle host. Interleave eager / compiled / compiled / eager for each arrangement (two repeats per arm). Fresh process and cold compiler cache per run. Include u3–8, report u1–2 and end-to-end elapsed separately. Show all ordinals and paired differences. If u3–8 are still compiling or host drift covers the gain, report inconclusive.
* For packing, log update wall timestamps. Take fully overlapping post-warmup update intervals and state exactly which ordinals were used. Compare each packed seed to its solo run on those ordinals, and report games and decisions per common wall hour alongside each seed's latency. Require at least three complete overlapping updates per seed. Record compile-worker and training-process RSS, available host RAM, cgroup peak/current versus limit, CUDA allocated and reserved peaks and device free memory including during startup. Standing two-slot limits are 24 GiB RSS and 11 GiB reserved VRAM per process. Stop at capacity failure or memory pressure.
* Keep original per-update rows, settings, raw/EMA and Adam tensor-content digests (when EMA exists), counts, saved state, and sampled game seeds/actions/endings per run. A byte-identical repeat is the deterministic control. For CUDA compare eager repeats on identical saved Prepared rows and parameters first. Require identical masks, finite legal logits/values/gradients, zero rejected or skipped steps, and no change in replay validity. Predeclare the tolerance on matched logits, values, gradients and selected log-ratios as the maximum same-input eager-repeat difference per metric. Publish absolute differences even on failure. Differences outside that envelope or diverging games require a separate paired-seed learning screen at matched updates and wall time, with held-out paired deals, early and sharp-policy checkpoints and the standing combat guards, before any default decision. Eight updates cannot establish strength.

### Etude solo driver

The first local smoke found a concrete limit in the copied benchmark driver: serializing the 7,859-deck roster into `BenchmarkConfig` produced a 6.4 MiB value, which Etude rejected at its 1 MiB `RunRecord.config` limit. The Etude experiment binds the same digest-verified corpus as an input and reconstructs the settings in each cell. It uses the same self-play loop and Etude update clocks and retains the complete settings alongside the saved state.

The revised CPU smoke passed and retained one timed update, the portable save and 771 tensor digests. `uv run --no-sync python scripts/verify_plan.py run --base e88ca2d9fced9c48ef7faad8b1203113b1e40615` passed 227 tests in 853.568 seconds including the native extension build. Etude assigned `tla_compile/solo@0` at `2659ed47abc9` to `colab-l4-b2ec484ff3f9` under the stored USD 10 cap.

### Manual reproduction on a dedicated CUDA host

The maintained bench invokes its Etude worker with a hard 240 s timeout and deletes its temporary home. The prior compiled u1 alone took 620 s. For this deferred measurement, generate an ignored copy of the driver with a longer timeout, a retained home and a worker-local arm selector. The recipe, row reader, per-update clocks and training function are the maintained benchmark's. No installed or frozen source changes. Run from the pinned checkout with Bash.

```bash
set -eu
dir="$PWD/.runs/mtg689"
mkdir -p "$dir"
uv sync --locked --python 3.13 --extra artifacts --extra dev
doppler run -p manabot -c prd -- uv run --no-sync python -m manabot.data fetch experiments/data/mtg409/pools-v2/corpus.json
export PYTHONPATH="$dir:$PWD" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
cat > "$dir/arms.py" <<'PY'
from contextlib import nullcontext
import os
from unittest.mock import patch

import torch
from manabot.backends.torch.policy import ActorCritic
from manabot.recipes.tla_trophy import Config, settings
from manabot.training.loops.self_play import SelfPlay
from scripts.bench_training_update import BenchmarkConfig, train as train_update

def v3() -> SelfPlay:
    return settings(Config(device="cuda"))

def v2() -> SelfPlay:
    base = v3()
    model = base.model.model_copy(update=dict(hidden_dim=160, num_attention_heads=5,
        attention_feedforward_dim=1280, attention_qk_norm=False))
    learning = base.learning.model_copy(update=dict(epochs=2, logit_z_loss=0.0))
    return base.model_copy(update=dict(model=model, learning=learning))

def train(config: BenchmarkConfig) -> None:
    assert config.settings.device == "cuda" and config.settings.precision == "bf16"
    scope = nullcontext()
    if os.environ["BENCH_ARM"] == "compiled":
        body = torch.compile(ActorCritic._forward_distribution_body,
                             backend="inductor", dynamic=True)
        scope = patch.object(ActorCritic, "_forward_distribution_body", body)
    with scope:
        train_update(config)
PY
sed -e 's/timeout=240,/timeout=7200,/' \
    -e 's/TemporaryDirectory(prefix="manabot-update-")/nullcontext(os.environ["BENCH_HOME"])/' \
    -e 's/from scripts.bench_training_update import BenchmarkConfig, train/from arms import BenchmarkConfig, train/' \
    scripts/bench_training_update.py > "$dir/bench.py"

cell() (
    size=$1 seed=$2 arm=$3 group=$4 rep=$5
    out="$dir/$size/$group/$rep-$arm/$seed"
    mkdir -p "$(dirname "$out")"
    mkdir "$out"
    export BENCH_ARM="$arm" BENCH_HOME="$out" TORCHINDUCTOR_CACHE_DIR="$out/inductor" TRITON_CACHE_DIR="$out/triton"
    hostname > "$out/host.txt"
    lscpu >> "$out/host.txt"
    taskset -pc $$ >> "$out/host.txt"
    cat /proc/self/cgroup >> "$out/host.txt"
    nvidia-smi -q > "$out/gpu.txt"
    sha256sum uv.lock > "$out/build.txt"
    uv run --no-sync python -c 'import managym._managym as m; print(m.__file__)' | xargs sha256sum >> "$out/build.txt"
    /usr/bin/time -v -o "$out/time.txt" uv run --no-sync python "$dir/bench.py" \
        --recipe "arms:$size" --device cuda --seed "$seed" --streams 256 --updates 8 \
        --json "$out/rows.json" > "$out/summary.json" 2> "$out/run.log"
)
# One sampler per host. On cgroup v2 resolve the training shell's limits.
cg="/sys/fs/cgroup$(cut -d: -f3 < <(rg '^0::' /proc/self/cgroup))"
test -r "$cg/memory.max" || cg=/sys/fs/cgroup
test -r "$cg/memory.current"
test -r "$cg/cpu.max"
test -r "$cg/memory.max"
cat "$cg/cpu.max" "$cg/memory.max" > "$dir/host-limits.txt"
(
    while true; do
        date -u +%s.%N
        rg 'MemAvailable:' /proc/meminfo
        cat "$cg/memory.current"
        ps -eo pid=,ppid=,rss=,comm=
        nvidia-smi --query-gpu=uuid,memory.free,memory.used --format=csv,noheader,nounits
        sleep 2
    done
) > "$dir/host-samples.txt" &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
for size in v2 v3; do
    for group in solo packed; do
        rep=0
        for arm in eager compiled compiled eager; do
            rep=$((rep+1))
            if [ "$group" = solo ]; then
                cell "$size" 40901 "$arm" solo "$rep"
                cell "$size" 40902 "$arm" solo "$rep"
            else
                cell "$size" 40901 "$arm" packed "$rep" & first=$!
                cell "$size" 40902 "$arm" packed "$rep" & second=$!
                result=0
                wait "$first" || result=1
                wait "$second" || result=1
                test "$result" = 0
            fi
        done
    done
done
```

Join the UTC host samples to the Etude writer timestamps and attribute workers by process tree. The two-second sampler bounds the observed peak from below. Read the cgroup high-water counter when scoped to the cell, and distinguish sampled host headroom from the allocator's peak. Use a fresh results directory for a new pass. Profile launches or transfers separately only if attribution remains open.

## Conditional integration and focused checks

If the matched comparison clears host drift and memory/behavior gates, the one integration to consider is an internal CUDA-training-only call of the compiled **unbound** tensor body with the live module as receiver. Keep admission and inference-scope checks outside compilation. Exercise both collection and learner gradients. Check whether graph breaks or recompiles erase the gain. A copied EMA must use its own parameters; optimizer parameter identities, state keys, saved arrays and export/reload results must survive eager ↔ compiled resume and continuation. Repeat the normal entry-point measurement after integrating. Verify exact-quota and a GRU fixture with its declared decision capacities and bounded collection/learner rows. CPU, MPS and standalone evaluation must continue to take their ordinary entry points. A strength or memory failure holds promotion.

Focused checks after a candidate exists (also run the CUDA behavior comparisons above):

```bash
uv run pytest -q tests/model/test_inference.py tests/model/test_torch_container_load.py tests/model/test_packed_gru.py
uv run pytest -q tests/training/test_batch_closure.py tests/training/test_memory_learner_fold.py tests/training/test_warm_fork.py
uv run python scripts/public_api.py check
```

PRs #711, #723, #722 and #536 were open at measurement. Recheck their Torch or recipe changes before implementing and rerun the comparison on the merged build if the baseline changes.

## Delete — do not maintain

Discard the local benchmark adapter and compiler caches after retaining the evidence. Keep the historical experiment and its receipts at their frozen identities. Carry forward no instance-dictionary binding, deepcopy workaround, public compile flag, second policy-input path, CUDA Graphs mode or profiler in the timed path.
