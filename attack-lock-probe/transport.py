"""transport.py CKPT RUNJSON [games]: does attention carry the opponent's board into my attacker's token?

At each DECLARE_ATTACKER decision, edit opponent creatures (or my own) and measure the
relative change of (a) the attacker's pre-attention token, (b) its post-attention token.
"""
import json, random, sys, warnings
import numpy as np
import torch
warnings.simplefilter("ignore")
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.policy import PolicyInference
import managym

ckpt, runjson = sys.argv[1], sys.argv[2]
games = int(sys.argv[3]) if len(sys.argv) > 3 else 6
agent, space = load_checkpoint(ckpt)
agent.eval()
decks = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"]["deck_source"]["decks"]
rng = random.Random(7); np_rng = np.random.default_rng(7)
captured = {}
orig = agent._attend_objects
def spy(objects, *a, **k):
    out = orig(objects, *a, **k)
    captured["pre"], captured["post"] = objects, out
    return out
agent._attend_objects = spy

def tokens(scope, obs):
    prepared = scope.prepare(obs)
    with torch.no_grad():
        logits, value = agent(prepared)
    f = int(prepared.focus[0, 0])
    return captured["pre"].flatten(0, 1)[f].clone(), captured["post"].flatten(0, 1)[f].clone(), logits, float(value[0])

def edit(obs, key):
    out = {k: v.copy() for k, v in obs.items()}
    rows = out[key][0]
    c = (rows[:, 6] > 0) | (rows[:, 7] > 0)
    rows[c, 6] = 0.9; rows[c, 7] = 0.9; rows[c, 1] = 0.0
    return out

rel = lambda a, b: float((a - b).norm() / a.norm().clamp_min(1e-9))
rows = []
with PolicyInference(agent, cache_catalog=False) as scope:
    for g in range(games):
        a, b = rng.sample(decks, 2)
        env = managym.Env(seed=1000 + g, skip_trivial=True)
        raw, _ = env.reset([managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])])
        for step in range(3000):
            obs = {k: v[None] for k, v in space.encode(raw).items()}
            acts = raw.action_space.actions
            n = len(acts)
            types = [int(x.action_type) for x in acts]
            pre, post, logits, value = tokens(scope, obs)
            if n == 2 and types[0] == types[1] == 3:
                opp = obs["opponent_permanents"][0]
                if ((opp[:, 6] > 0) | (opp[:, 7] > 0)).any():
                    pre_o, post_o, _, value_o = tokens(scope, edit(obs, "opponent_permanents"))
                    pre_m, post_m, _, value_m = tokens(scope, edit(obs, "agent_permanents"))
                    rows.append((rel(pre, pre_o), rel(post, post_o), rel(pre, pre_m), rel(post, post_m), abs(value - value_o), abs(value - value_m), float(post.norm()), float(pre.norm())))
            l = logits[0, :n].double().numpy(); p = np.exp(l - l.max()); p /= p.sum()
            raw, _, done, _, _ = env.step(int(np_rng.choice(n, p=p)))
            if done: break
r = np.array(rows)
print("ckpt", ckpt.split("/")[-1], "n", len(r))
for i, name in enumerate(("attacker pre-attn  rel change, opp edit", "attacker post-attn rel change, opp edit", "attacker pre-attn  rel change, my edit", "attacker post-attn rel change, my edit", "|value change|, opp edit", "|value change|, my edit", "post norm", "pre norm")):
    print(f"  {name:42s} mean={r[:, i].mean():.4f} median={np.median(r[:, i]):.4f}")
