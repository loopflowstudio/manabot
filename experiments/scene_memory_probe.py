"""One-off CUDA peak-memory reading for oversized Scene minibatches (not committed)."""

import json
import subprocess
import sys
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
from etude.jobs import TrainingJob
from etude.train.tracking import track
from pydantic import BaseModel

from manabot.experiment.setup import machine_setup

ROOT = Path(__file__).resolve().parents[1]
ROWS = 256
NODES_PER_ROW = 1040


class Probe(BaseModel):
    device: str = "cuda"


def tile(row, target):
    """One decision grown to about `target` nodes by copying its game objects."""
    from manabot.scene.rows import PackedScenes

    batch = row.batch
    # Objects are the board's most common node; players, turn and ask stay unique.
    pairs = np.stack((row.nodes["kind"], row.nodes["value"]), axis=1)
    kinds, counts = np.unique(pairs, axis=0, return_counts=True)
    objects = np.flatnonzero((pairs == kinds[counts.argmax()]).all(axis=1))
    extra = max(0, round((target - len(row.nodes)) / len(objects)))
    old = row.edges
    touched = old[np.isin(old["source"], objects) | np.isin(old["target"], objects)]
    position = np.full(len(row.nodes), -1)
    position[objects] = np.arange(len(objects))
    nodes, edges = [row.nodes], [old]
    for copy in range(extra):
        start = len(row.nodes) + copy * len(objects)
        part = touched.copy()
        for end in ("source", "target"):
            moved = position[touched[end]]
            part[end] = np.where(moved >= 0, start + moved, touched[end])
        part["offered"] = -1
        nodes.append(row.nodes[objects])
        edges.append(part)
    nodes, edges = np.concatenate(nodes), np.concatenate(edges)
    # Parallel relations bring the board to the incident's three edges per node.
    filler = edges.copy()
    filler["offered"] = -1
    edges = np.concatenate((edges, np.resize(filler, 3 * len(nodes) - len(edges))))
    actions = row.action_metadata
    scene = batch.scenes[row.index : row.index + 1].copy()
    scene["node_start"], scene["node_end"] = 0, len(nodes)
    scene["edge_start"], scene["edge_end"] = 0, len(edges)
    scene["action_start"], scene["action_end"] = 0, len(actions)
    tables = batch.handle.tables() | {
        "scenes": scene.tobytes(),
        "nodes": nodes.tobytes(),
        "edges": edges.tobytes(),
        "actions": actions.tobytes(),
    }
    return PackedScenes.from_tables(tables).row(0)


def spike(device, width, heads, depth, scale):
    import torch

    from manabot.backends.torch.collection import CollectionSession
    from manabot.backends.torch.scene_policy import ScenePolicy
    from manabot.env.match import Match, Reward
    from manabot.infra.config import RewardConfig
    from manabot.scene.rows import SceneRows, SceneSpace
    from manabot.training.rollout.collection import close_collector, collect, open_collector

    torch.manual_seed(609)
    space = SceneSpace()
    agent = ScenePolicy(
        width, heads, depth=depth, encoder="transformer", program_depth=4,
        backbone="rmsnorm_swiglu", space=space,
    )
    collector = open_collector(
        space, Match(), Reward(RewardConfig()), num_envs=8, seed=609,
        opponent_mode="self", numerics=CollectionSession(device="cpu", seed=609),
    )
    try:
        batch = collect(collector, deepcopy(agent), ROWS // 8)
    finally:
        close_collector(collector)
    rows = batch.observation_selection
    assert isinstance(rows, SceneRows)
    target = NODES_PER_ROW // scale
    # The retained table also holds decisions outside the trained rows.
    print("PROBE-ROWS", batch.actions.shape, len(rows), flush=True)
    big = tuple(tile(row, target) for row in rows.scenes)
    return agent, replace(batch, observation_selection=SceneRows(big, rows.action_capacity))


def measure(device, label, width, heads, depth, scale, unsplit):
    import torch

    from manabot.backends.torch.checkpoint import TorchBackend
    from manabot.backends.torch.learner import Learner
    from manabot.training.learning import DampedPolicyLearning
    from manabot.training.updates.damped_policy import update_damped_iteration

    cuda = device == "cuda"
    precision = "bf16" if cuda else "float32"
    with TorchBackend().runtime.scoped(1, precision, device):
        agent, batch = spike(device, width, heads, depth, scale)
        limits = {"execution_nodes": 10**9, "execution_edges": 10**9} if unsplit else {}
        learner = Learner(agent, device, minibatch_rows=ROWS, precision=precision, **limits)
        learning = DampedPolicyLearning(
            gradient="damped_policy", filter_scope="actor_critic",
            advantage_quantile=0, min_advantage=0, epochs=1, minibatch_rows=ROWS,
        )
        graphs = batch.observation_selection
        reading = {
            "label": label, "unsplit": unsplit, "rows": len(graphs),
            "nodes": int(graphs.node_counts.sum()),
            "edges": int(graphs.edge_counts.sum()),
        }
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            result = update_damped_iteration(learner, batch, learning, 1)
            reading["nonfinite"] = result["numerical"]["nonfinite_count"]
        except torch.OutOfMemoryError as error:
            reading["oom"] = str(error).splitlines()[0]
        if cuda:
            reading["peak_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            reading["peak_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
        print("PROBE " + json.dumps(reading), flush=True)
        return reading


def train(config: Probe) -> None:
    smoke = config.device == "cpu"
    with track(config=config):
        shapes = (("w384l8", 384, 6, 8), ("w256l12", 256, 4, 12), ("w384l12", 384, 6, 12))
        if smoke:
            shapes = (("tiny", 32, 2, 2),)
        for unsplit in (False, True):
            for label, width, heads, depth in shapes:
                # Each reading runs in its own process so peaks do not carry over.
                subprocess.run(
                    [sys.executable, __file__, config.device, label, str(width),
                     str(heads), str(depth), "8" if smoke else "1", str(int(unsplit))],
                    check=False, cwd=ROOT,
                )
        if not smoke:
            subprocess.run(
                "uv run --no-sync --with pytest==9.0.2 python -m pytest -q -rs "
                "tests/training/test_scene_self_play.py tests/training/test_scene_microbatch.py "
                "-k 'agree_before_and_after_update or blackwell_scene_study_parity "
                "or microbatch or split or retain or index_add'",
                shell=True, check=False, cwd=ROOT,
            )


def training_jobs():
    return [
        TrainingJob(
            name="probe", train=train, config=Probe(), smoke=Probe(device="cpu"),
            seeds=(609,), repo=str(ROOT), setup=machine_setup(" --extra artifacts"),
            max_usd=2.9, max_hours=0.75,
        )
    ]


if __name__ == "__main__":
    device, label, *numbers = sys.argv[1:]
    width, heads, depth, scale, unsplit = map(int, numbers)
    measure(device, label, width, heads, depth, scale, bool(unsplit))
