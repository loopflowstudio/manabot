"""Walk seed-609 games with native-v4 heuristics, projecting a Scene at every choice."""

import importlib.util
import json
from pathlib import Path
import sys

import torch

from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.pools import Pool
from manabot.recipes import tla_trophy_pools as trophies
import managym
from managym._managym import _scene
from managym.experience_projection import definition_names

spec = importlib.util.spec_from_file_location(
    "fdn", Path("experiments/fdn_vs_fdn_tla.py")
)
assert spec is not None and spec.loader is not None
fdn = importlib.util.module_from_spec(spec)
sys.modules["fdn"] = fdn
spec.loader.exec_module(fdn)


def walk(label: str, pools: tuple[Pool, ...]) -> None:
    torch.manual_seed(609)
    policy = ScenePolicy().eval()
    env = managym.Env(seed=609)
    obs, _ = env.reset(
        [
            managym.PlayerConfig(
                f"p{i}", trophies.deck(p).main, trophies.deck(p).sideboard
            )
            for i, p in enumerate(pools[:2])
        ]
    )
    names = definition_names(env)
    heur = [managym.Heuristic(), managym.Heuristic()]
    n = 0
    last = None
    while True:
        try:
            scene = _scene(env)
            with torch.no_grad():
                pos = policy.prepare(scene)
                policy(pos)
        except Exception as e:
            print(label, "stopped after", n, "choices:", type(e).__name__, e)
            context = json.loads(env.decision_context_json(obs.agent.player_index))
            print(
                "  turn",
                obs.turn.turn_number,
                context.get("stage"),
                context.get("instruction"),
            )
            print(
                "  actions",
                [(a.action_type, a.description) for a in obs.action_space.actions][:8],
            )
            print("  last stack", last)
            return
        if obs.stack_objects:
            last = [
                (
                    o.characteristics.name
                    if o.characteristics
                    else names.get(o.source_card_registry_key, str(o.kind)),
                    o.description,
                )
                for o in obs.stack_objects
            ]
        seat = obs.agent.player_index
        action = heur[seat].select_action(obs)
        obs, _, done, trunc, _ = env.step(action)
        n += 1
        if done or trunc:
            print(
                label,
                "finished after",
                n,
                "choices;",
                "truncated" if trunc else "reached game over",
            )
            return


with torch.no_grad():
    walk("FDN", fdn.playable("fdn", "train"))
    walk("TLA", trophies.playable("train"))
