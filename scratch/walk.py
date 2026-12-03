"""Walk seed-609 games with native-v4 heuristics, projecting a Scene at every choice."""
import sys
import torch
import managym
from managym._managym import _scene
from manabot.backends.torch.scene_policy import ScenePolicy
from manabot.recipes import tla_trophy_pools as trophies
import importlib.util, pathlib

spec = importlib.util.spec_from_file_location("fdn", pathlib.Path("experiments/fdn_vs_fdn_tla.py"))
fdn = importlib.util.module_from_spec(spec); sys.modules["fdn"] = fdn; spec.loader.exec_module(fdn)

def walk(label, pools):
    torch.manual_seed(609)
    policy = ScenePolicy().eval()
    env = managym.Env(seed=609)
    obs, _ = env.reset([managym.PlayerConfig(f"p{i}", trophies.deck(p).main, trophies.deck(p).sideboard) for i, p in enumerate(pools[:2])])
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
            surf = env.decision_surface()
            print("  turn", obs.turn.turn_number, obs.action_space.action_space_type, env.search_context_json(False)[:100] if False else "")
            import json; print(json.dumps(json.loads(managym.semantic_decision_frame_json(env) if hasattr(managym,"semantic_decision_frame_json") else "{}"))[:2000] if False else [ (a.action_type, a.description) for a in obs.action_space.actions][:8], obs.action_space.focus if hasattr(obs.action_space,"focus") else None)
            print("  last stack", last); print("  stack", [(o.name if hasattr(o,"name") else o) for o in obs.stack_objects])
            return
        if obs.stack_objects: last = [(o.characteristics.name, o.description) for o in obs.stack_objects]
        seat = obs.agent.player_index
        action = heur[seat].select_action(obs)
        obs, _, done, trunc, _ = env.step(action)
        n += 1
        if done or trunc:
            print(label, "finished after", n, "choices; winner", obs.won if hasattr(obs, "won") else "?")
            return

with torch.no_grad():
    walk("FDN", fdn.playable("fdn", "train"))
    walk("TLA", trophies.playable("train"))
