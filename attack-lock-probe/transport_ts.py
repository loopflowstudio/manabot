"""transport_any.py CKPT [RUNJSON|-] [games]: token sensitivity to creature stats, any revision.

At DECLARE_ATTACKER decisions (games played uniformly at random so the state
distribution does not depend on the checkpoint), edit my creatures or the
opponent's to 9/9 untapped and report the relative change of the focused
attacker's token before and after attention, plus the declare-decline gap change.
"""
import json, random, sys, warnings
import numpy as np
import torch
warnings.simplefilter("ignore")
import managym
from manabot.env.observation import ACTION_DECLARED_INDEX
import os
TS = os.environ.get("TS_SCALE")
ckpt = sys.argv[1]; runjson = sys.argv[2] if len(sys.argv) > 2 else "-"; games = int(sys.argv[3]) if len(sys.argv) > 3 else 6
try:
    from manabot.backends.torch.checkpoint import load_checkpoint
except ImportError:
    from manabot.model.checkpoint import load_checkpoint
agent, space = load_checkpoint(ckpt); agent.eval()
MODE = "new"
try:
    from manabot.backends.torch.policy import PolicyInference
    scope = PolicyInference(agent, cache_catalog=False).__enter__()
    prep = lambda obs: scope.prepare(obs)
except ImportError:
    try:
        from manabot.model.inference import PolicyInference
        scope = PolicyInference(agent).__enter__()
        prep = lambda obs: scope.prepare({k: torch.as_tensor(v) for k, v in obs.items()})
        MODE = "mid"
    except ImportError:
        from manabot.training.learning.learner import observation_tensors
        prep = lambda obs: observation_tensors(obs, "cpu")
        MODE = "old"
captured = {}
orig = agent._attend_objects
def spy(objects, *a, **k):
    out = orig(objects, *a, **k)
    captured["pre"], captured["post"] = objects, out
    return out
agent._attend_objects = spy
def run(obs):
    with torch.no_grad():
        logits, _ = agent(prep(obs))
    f = int(obs["action_focus"][0, 0, 0])
    l = logits[0, :2].double().numpy()
    d = obs["actions"][0, :2, ACTION_DECLARED_INDEX]
    gap = (l[0] - l[1]) if d[0] == 1 else (l[1] - l[0])
    return captured["pre"][0, f].clone().float(), captured["post"][0, f].clone().float(), gap
def edit(obs, key):
    out = {k: v.copy() for k, v in obs.items()}
    rows = out[key][0]; c = (rows[:, 6] > 0) | (rows[:, 7] > 0)
    rows[c, 6] = 0.9; rows[c, 7] = 0.9; rows[c, 1] = 0.0
    return out
rel = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-9))
regime = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"] if runjson != "-" else {}
ELEMENTAL = "deck_source" not in regime
decks = list(managym.authored_deck_keys("elemental-world-v2")) if ELEMENTAL else regime["deck_source"]["decks"]
rng = random.Random(3); out = []
for g in range(games):
    a, b = rng.sample(decks, 2)
    env = managym.Env(seed=7000 + g, skip_trivial=True)
    raw, _ = env.reset([managym.authored_deck_setup("elemental-world-v2", a), managym.authored_deck_setup("elemental-world-v2", b)] if ELEMENTAL else [managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])])
    for step in range(3000):
        acts = raw.action_space.actions; types = [int(x.action_type) for x in acts]
        if len(acts) == 2 and types[0] == types[1] == 3:
            obs = {k: v[None] for k, v in space.encode(raw).items()}
            if TS is not None:
                for key in ("agent_permanents", "opponent_permanents"):
                    obs[key][..., 35] *= float(TS)
            opp = obs["opponent_permanents"][0]
            if ((opp[:, 6] > 0) | (opp[:, 7] > 0)).any():
                pre, post, gap = run(obs)
                pre_m, post_m, gap_m = run(edit(obs, "agent_permanents"))
                pre_o, post_o, gap_o = run(edit(obs, "opponent_permanents"))
                out.append((rel(pre, pre_m), rel(post, post_m), rel(pre, pre_o), rel(post, post_o), gap, gap_m - gap, gap_o - gap, float(pre.norm())))
        # prefer attacking so combat states occur; otherwise random
        idx = rng.randrange(len(acts))
        raw, _, done, _, _ = env.step(idx)
        if done: break
r = np.array(out)
print("ckpt", ckpt.split("/")[-1][:26], MODE, "n", len(r))
for i, name in enumerate(("token pre-attn  change, my creatures 9/9", "token post-attn change, my creatures 9/9", "token pre-attn  change, opp creatures 9/9", "token post-attn change, opp creatures 9/9", "gap", "gap change, my 9/9", "gap change, opp 9/9", "pre-attn token norm")):
    print(f"  {name:44s} mean={r[:, i].mean():8.4f} sd={r[:, i].std():.4f}")
