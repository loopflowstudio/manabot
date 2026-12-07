"""One dedicated CUDA host for the frozen Scene collection comparison."""
from decimal import Decimal
import os
from pathlib import Path
import signal
import subprocess
import tarfile

from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from experiments.tla_compile import staged_cells
from manabot.experiment.setup import machine_setup
from manabot.recipes.tla_trophy_pools import ROOT, corpus_input, corpus_path


class Config(BaseModel):
    pass


def train(config: Config) -> None:
    from tempfile import TemporaryDirectory

    corpus = corpus_path().resolve()
    env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith("ETUDE_") or name in {"ETUDE_COMMIT", "ETUDE_SOURCE_DIR"}
    }
    env["SCENE_TIMING_CORPUS"] = str(corpus)
    with track(config=config) as run, staged_cells(run.out) as staging:
        result = staging / "result"
        env["SCENE_TIMING_OUT"] = str(result)
        with TemporaryDirectory(dir=staging) as folder:
            kit = Path(folder)
            for file, contents in FILES.items():
                (kit / file).write_text(contents)
            try:
                with subprocess.Popen(["bash", str(kit / "run-cells.sh")],
                                      cwd=ROOT, env=env, start_new_session=True) as cells:
                    try:
                        code = cells.wait(timeout=2250)
                    except BaseException:
                        os.killpg(cells.pid, signal.SIGKILL)
                        raise
                    if code:
                        raise subprocess.CalledProcessError(code, cells.args)
            finally:
                with tarfile.open(staging / "receipts.tar.gz", mode="w:gz") as out:
                    for path in sorted(result.glob("*.json")) + sorted(result.glob("*.log")) + sorted(result.glob("*.npz")):
                        out.add(path, arcname=path.relative_to(result))
                    for name in ("rows.json", "tensors.json", "games.json", "run.log",
                                 "process-start", "process-end"):
                        for path in sorted(result.glob(f"[0-9]*/{name}")):
                            out.add(path, arcname=path.relative_to(result))
                # Etude tracks the compact receipts, not multi-GiB caches/checkpoints.
                import shutil

                shutil.rmtree(result, ignore_errors=True)


def training_jobs() -> list[TrainingJob[Config]]:
    return [TrainingJob(name="matched", train=train, config=Config(),
                        setup=machine_setup(" --extra artifacts"),
                        repo=str(ROOT), extras=("artifacts",), inputs=(corpus_input(),), seeds=(40902,),
                        max_hours=0.75, max_usd=Decimal("2.85"), max_attempts=1)]


FILES = {'cell_receipt.py': '"""Read a completed three-update cell without adding instrumentation to its timers."""\nfrom hashlib import sha256\nimport json\nfrom pathlib import Path\nimport sys\n\nfrom experiments.tla_compile import retain_measurement\n\nout = Path(sys.argv[1])\nretain_measurement(out, 40902, 3)\nattempts = out / "track/measurement/measurement@40902/out/game-attempts"\ngames = []\nfor path in sorted(attempts.glob("*.jsonl")):\n    for line in path.read_text().splitlines():\n        attempt = json.loads(line)["attempt"]\n        if attempt["outcome"] == "resource_limit":\n            raise ValueError("capacity failure in timed workload")\n        games.append({k: attempt.get(k) for k in (\n            "stream", "seed", "seat", "matchup", "decks_digest", "outcome",\n            "actions", "valid_samples", "discarded_samples",\n        )})\nif not games:\n    raise ValueError("no sampled game ledger")\nencoded = json.dumps(games, sort_keys=True, separators=(",", ":")).encode()\n(out / "games.json").write_text(json.dumps({"count": len(games), "sha256": sha256(encoded).hexdigest()}))\n', 'measurement.py': '"""Matched training cells or one separate collection preparation profile."""\n\nfrom collections import Counter\nfrom contextlib import nullcontext\nimport cProfile\nimport os\nimport pstats\nfrom pathlib import Path\nfrom unittest.mock import patch\n\nfrom etude.jobs import TrainingJob\n\nfrom experiments.tla_scene_allocation import (\n    CONTROL,\n    SEED,\n    Config,\n    train as allocation_train,\n)\nfrom manabot.recipes.tla_trophy_pools import corpus_input\n\n\ndef profile_preparation(config: Config) -> None:\n    from manabot.backends.torch.collection import CollectionScope\n    from dataclasses import fields\n\n    import numpy as np\n\n    from manabot.scene.input import PreparedScene\n    from manabot.scene.rows import PackedScenes, SceneRows\n\n    prepare = CollectionScope._prepare\n    profile = cProfile.Profile()\n    shapes = Counter()\n    forward_rows = Counter()\n    predict = CollectionScope._predictions\n\n    samples = {}\n\n    def prepared(scope, observation, **kwargs):\n        result = profile.runcall(prepare, scope, observation, **kwargs)\n        if isinstance(result, PreparedScene):\n            lengths = result.graph.node_lengths\n            shapes[len(lengths), sum(lengths), max(lengths)] += 1\n            if isinstance(observation, SceneRows) and len(observation) > 1:\n                bucket = (len(observation) - 1).bit_length()\n                rows = observation.scenes\n                batch = rows[0].batch\n                if bucket not in samples and all(row.batch is batch for row in rows):\n                    samples[bucket] = (batch, observation)\n        return result\n\n    def predicted(scope, obs, profiler):\n        forward_rows[len(obs.legal)] += 1\n        return predict(scope, obs, profiler)\n\n    with (\n        patch.object(CollectionScope, "_prepare", prepared),\n        patch.object(CollectionScope, "_predictions", predicted),\n    ):\n        allocation_train(config)\n    out = Path(os.environ["SCENE_TIMING_OUT"])\n    for bucket, (batch, observation) in sorted(samples.items()):\n        np.savez_compressed(\n            out / f"prep-rows-{bucket}.npz",\n            **{field.name: getattr(batch, field.name) for field in fields(PackedScenes)},\n            selected=np.array([row.bounds for row in observation.scenes]),\n            action_capacity=observation.action_capacity,\n        )\n    print(f"forward calls by rows: {sorted(forward_rows.items())}", flush=True)\n    print(\n        f"prepared chunks by (rows, total nodes, max nodes): {sorted(shapes.items())}",\n        flush=True,\n    )\n    pstats.Stats(profile).sort_stats("cumulative").print_stats(35)\n    pstats.Stats(profile).sort_stats("tottime").print_stats(35)\n\n\ndef train(config: Config) -> None:\n    if os.environ.get("SCENE_TIMING_DIAGNOSTIC") == "1":\n        profile_preparation(config)\n        return\n    import torch._dynamo\n    from torch._dynamo.utils import counters\n\n    scene_compiled = (\n        config.arm != CONTROL and os.environ["MANABOT_TORCH_COMPILE"] == "1"\n    )\n    strict = (\n        torch._dynamo.config.patch(fail_on_recompile_limit_hit=True)\n        if scene_compiled\n        else nullcontext()\n    )\n    try:\n        with strict:\n            allocation_train(config)\n    finally:\n        print(f"Dynamo counters: {dict(counters)}", flush=True)\n    if scene_compiled and (\n        not counters["stats"]["unique_graphs"] or counters["graph_break"]\n    ):\n        raise RuntimeError(\n            "Scene timing did not run the complete compiled board scorer"\n        )\n\n\ndef training_jobs() -> list[TrainingJob[Config]]:\n    arm = os.environ["SCENE_TIMING_ARM"]\n    updates = 1 if os.environ.get("SCENE_TIMING_DIAGNOSTIC") == "1" else 3\n    config = Config(arm=arm, rows=512 if arm == CONTROL else 256, updates=updates)\n    return [\n        TrainingJob(\n            name="measurement",\n            train=train,\n            config=config,\n            seeds=(SEED,),\n            inputs=(corpus_input().model_copy(update={"uri": Path(os.environ["SCENE_TIMING_CORPUS"]).as_uri()}),),\n            max_hours=2,\n            max_usd=3,\n        )\n    ]\n', 'run-cells.sh': '#!/usr/bin/env bash\n# Run once on the capped dedicated CUDA worker, from the candidate repository root.\nset -euo pipefail\nkit="$(cd "$(dirname "$0")" && pwd)"\nout="$SCENE_TIMING_OUT"\nmkdir "$out"\nexport PYTHONPATH="$PWD" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1\nexport TORCH_LOGS=recompiles,graph_breaks TORCHINDUCTOR_COMPILE_THREADS=2\nuv run --no-sync python -c \'from pathlib import Path; import sys; from experiments.tla_compile import record_host; record_host(Path(sys.argv[1]))\' "$out"\np2=scene-w384l8-p2-m4\np6=scene-w384l8-p6-m4\nv11=v11-w384l8-control\n# Separate diagnostic on the frozen p6 workload. Capture CPU prep and a few\n# native batches for exact offline array comparison without rerunning games.\nmkdir "$out/prep"\nSCENE_TIMING_ARM="$p6" SCENE_TIMING_DIAGNOSTIC=1 MANABOT_TORCH_COMPILE=0 \\\n  ETUDE_HOME="$out/prep" uv run --no-sync python -m etude train "$kit/measurement.py" \\\n  --source "$out/prep/track" > "$out/preparation.log" 2>&1\nexport MANABOT_COMPILE_CACHE_REMOTE=0 MANABOT_COMPILE_CACHE_DIR="$out/parity-megacache"\nexport TORCHINDUCTOR_CACHE_DIR="$out/parity-inductor" TRITON_CACHE_DIR="$out/parity-triton"\nfor arm in "$p2" "$p6"; do\n  echo "CUDA BF16 gate: $arm"\n  MANABOT_TORCH_COMPILE=1 uv run --no-sync python - "$arm" > "$out/parity-$arm.log" 2>&1 <<\'PY\'\nimport sys\n\nimport torch._dynamo\nfrom torch._dynamo.utils import counters\n\nfrom experiments.tla_scene_allocation import verify_cuda_parity\n\ntry:\n    with torch._dynamo.config.patch(fail_on_recompile_limit_hit=True):\n        verify_cuda_parity(sys.argv[1])\nfinally:\n    print(f"Dynamo counters: {dict(counters)}", flush=True)\nif not counters["stats"]["unique_graphs"] or counters["graph_break"]:\n    raise RuntimeError("parity did not exercise the complete compiled board scorer")\nPY\n  grep -q \'same-input rows=\' "$out/parity-$arm.log"\ndone\n# Keep candidate cache writes local. Start timing with cold private compiler caches.\nexport MANABOT_COMPILE_CACHE_REMOTE=0\nexport MANABOT_COMPILE_CACHE_DIR="$out/megacache"\nexport TORCHINDUCTOR_CACHE_DIR="$out/inductor" TRITON_CACHE_DIR="$out/triton"\ni=0\nfor cell in "$v11:1" "$p2:0" "$p2:1" "$p6:1" "$p6:0" "$p6:0" "$p6:1" "$p2:1" "$p2:0" "$v11:1"; do\n  i=$((i + 1))\n  echo "cell $i: $cell"\n  export SCENE_TIMING_ARM="${cell%:*}" MANABOT_TORCH_COMPILE="${cell#*:}"\n  cell_out="$out/$i-$SCENE_TIMING_ARM-$MANABOT_TORCH_COMPILE"\n  mkdir "$cell_out"\n  # Hermetic Etude tracking per process. Bind the corpus through the job.\n  date -u +%s > "$cell_out/process-start"\n  env \\\n    ETUDE_HOME="$cell_out" uv run --no-sync python -m etude train "$kit/measurement.py" \\\n    --source "$cell_out/track" > "$cell_out/run.log" 2>&1\n  date -u +%s > "$cell_out/process-end"\n  uv run --no-sync python "$kit/cell_receipt.py" "$cell_out"\ndone\n'}
