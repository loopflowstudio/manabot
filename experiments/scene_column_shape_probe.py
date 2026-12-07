"""Temporary matched CUDA receipt for Scene's variable node-value rows."""
from dataclasses import replace
from decimal import Decimal
import logging
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from manabot.experiment.setup import machine_setup


class Config(BaseModel):
    pass


def train(config: Config) -> None:
    from experiments.tla_compile import staged_cells

    with track(config=config) as run, staged_cells(run.out) as out:
        env = dict(
            os.environ,
            PYTHONPATH=str(Path(__file__).resolve().parents[1]),
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            MANABOT_TORCH_COMPILE="1",
            MANABOT_COMPILE_CACHE="1",
            MANABOT_COMPILE_CACHE_REMOTE="0",
            MANABOT_COMPILE_CACHE_DIR=str(out.parent / ".scene-shape-megacache"),
            TORCHINDUCTOR_COMPILE_THREADS="2",
            TORCH_LOGS="recompiles,graph_breaks",
        )
        failures = []
        for mode in ("before", "cold", "replay"):
            if mode == "before":
                env["MANABOT_COMPILE_CACHE_DIR"] = str(out.parent / ".scene-shape-before-megacache")
            else:
                env["MANABOT_COMPILE_CACHE_DIR"] = str(out.parent / ".scene-shape-megacache")
            env["TORCHINDUCTOR_CACHE_DIR"] = str(out.parent / f".scene-shape-inductor-{mode}")
            env["TRITON_CACHE_DIR"] = str(out.parent / f".scene-shape-triton-{mode}")
            with (out / f"{mode}.log").open("w") as log:
                try:
                    result = subprocess.run(
                        [sys.executable, __file__, mode],
                        stdout=log, stderr=subprocess.STDOUT, env=env, timeout=220,
                    )
                    if result.returncode:
                        failures.append(mode)
                except subprocess.TimeoutExpired:
                    failures.append(mode + "-timeout")
            if mode == "cold" and failures:
                break
        if failures:
            raise RuntimeError(f"failed node-shape probe cells: {failures}")


def training_jobs() -> list[TrainingJob[Config]]:
    return [
        TrainingJob(
            name="matched", train=train, config=Config(),
            setup=machine_setup(""), repo=str(Path(__file__).resolve().parents[1]),
            seeds=(40902,), max_hours=0.24, max_usd=Decimal("0.64"), max_attempts=1,
        )
    ]


def verify(mode: str) -> None:
    from contextlib import nullcontext
    from unittest.mock import patch

    import torch
    import torch._dynamo
    from torch._dynamo.utils import counters
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from manabot.backends.torch.arrays import on_device
    from manabot.backends.torch.scene_policy import SceneInference, ScenePolicy
    from manabot.training.scene_collection_check import reordered_opt_rows

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("manabot.backends.torch.compile_cache").setLevel(logging.INFO)
    torch.manual_seed(609)
    torch.set_num_threads(1)
    rows = reordered_opt_rows()
    model = ScenePolicy(384, 6, depth=8, program_depth=6, mlp_mult=4).cuda().train()
    owner = SceneInference(model, compile_board=True)
    annotation = (
        patch("torch._dynamo.decorators.mark_unbacked", lambda *args, **kwargs: None)
        if mode == "before" else nullcontext()
    )
    phases = []
    errors = [0.0, 0.0, 0.0, 0.0]
    print(f"{mode} host={os.uname().nodename} {torch.cuda.get_device_name()} Torch={torch.__version__}", flush=True)
    try:
        with (
            annotation, torch.no_grad(),
            torch._dynamo.config.patch(fail_on_recompile_limit_hit=True),
        ):
            for size in (1, 2):
                obs = on_device(model.prepare_admitted(rows.select(slice(0, size))), "cuda")
                max_nodes = max(obs.graph.node_lengths)
                assert len(obs.graph.node_values[2]) == 0
                for count in (0, 1, 4):
                    destinations = list(obs.graph.value_nodes)
                    values = list(obs.graph.node_values)
                    destinations[2], destinations[1] = (
                        destinations[1][:count].clone(), destinations[1][count:].clone(),
                    )
                    values[2], values[1] = (
                        values[2].new_ones((count, values[2].shape[1])), values[1][count:].clone(),
                    )
                    graph = replace(obs.graph, value_nodes=tuple(destinations), node_values=tuple(values))
                    with torch.autocast("cuda", dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                        programs = model.encode_programs(obs.programs)
                        eager_logits, eager_value = model._score_board(graph, programs, max_nodes)
                        torch.cuda.synchronize()
                        start = perf_counter()
                        logits, value = owner.score_board(graph, programs, max_nodes)
                        torch.cuda.synchronize()
                        phases.append(perf_counter() - start)
                        samples = []
                        for _ in range(5):
                            start = perf_counter()
                            owner.score_board(graph, programs, max_nodes)
                            torch.cuda.synchronize()
                            samples.append(1e3 * (perf_counter() - start))
                    float_value = model._score_board(graph, programs.float(), max_nodes)[1]

                    def legal_log_probs(packed):
                        padded = packed.float().new_full((obs.legal.numel(),), -torch.inf)
                        return padded.index_copy(0, obs.offer_slots, packed.float()).view_as(obs.legal).log_softmax(-1)[obs.legal]

                    errors = list(map(max, zip(errors, (
                        (legal_log_probs(logits) - legal_log_probs(eager_logits)).abs().max().item(),
                        (value - eager_value).abs().max().item(),
                        (value - float_value).abs().max().item(),
                        (eager_value - float_value).abs().max().item(),
                    ), strict=True)))
                    print(f"games={size} rows={count}: first_s={phases[-1]:.4f} warm_ms={median(samples):.4f} graphs={counters['stats']['unique_graphs']} max_errors={errors}", flush=True)
        assert errors[0] <= 0.002 and errors[1] <= 0.01 and errors[2] <= 0.01
        assert counters["stats"]["unique_graphs"] == (6 if mode == "before" else 2)
        assert not counters["graph_break"]
        if mode == "replay":
            assert counters["inductor"]["fxgraph_cache_hit"] + counters["aot_autograd"]["autograd_cache_hit"] >= 2
        print(f"total_first_seconds={sum(phases):.3f} max_errors={errors}", flush=True)
    finally:
        print({section: dict(counters[section]) for section in ("stats", "inductor", "aot_autograd", "graph_break")}, flush=True)


if __name__ == "__main__":
    verify(sys.argv[1])
