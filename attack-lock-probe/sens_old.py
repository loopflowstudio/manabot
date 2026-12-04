"""sens_old.py CKPT [games]: attack/block gap sensitivity at the MTG-183 revision."""
import random, sys, warnings
import numpy as np
import torch
warnings.simplefilter("ignore")
from manabot.model.checkpoint import load_checkpoint
from manabot.env.observation import ACTION_DECLARED_INDEX
from manabot.training.learning.learner import observation_tensors
import managym

ckpt = sys.argv[1]
games = int(sys.argv[2]) if len(sys.argv) > 2 else 10
agent, space = load_checkpoint(ckpt)
agent.eval()
pack = "elemental-world-v2"
keys = list(managym.authored_deck_keys(pack))
rng = random.Random(7); np_rng = np.random.default_rng(7)
res = {3: [], 4: []}
declared = {3: [0, 0], 4: [0, 0]}

def logits_of(obs):
    with torch.no_grad():
        logits, _ = agent(observation_tensors(obs, "cpu"))
    return logits[0].double().numpy()

def gap(obs):
    l = logits_of(obs)
    d = obs["actions"][0, :2, ACTION_DECLARED_INDEX]
    return (l[0] - l[1]) if d[0] == 1 else (l[1] - l[0])

def edit(obs, key, fn, nofocus=False):
    out = {k: v.copy() for k, v in obs.items()}
    if key:
        rows = out[key][0]
        creature = (rows[:, 6] > 0) | (rows[:, 7] > 0)
        fn(rows, creature)
    if nofocus:
        out["action_focus"][:] = -1
    return out

def weak(rows, c): rows[c, 6] = 0.0; rows[c, 7] = 0.1; rows[c, 1] = 1.0
def strong(rows, c): rows[c, 6] = 0.9; rows[c, 7] = 0.9; rows[c, 1] = 0.0

for g in range(games):
    a, b = rng.sample(keys, 2)
    env = managym.Env(seed=1000 + g, skip_trivial=True)
    raw, _ = env.reset([managym.authored_deck_setup(pack, a), managym.authored_deck_setup(pack, b)])
    for step in range(3000):
        obs = {k: v[None] for k, v in space.encode(raw).items()}
        acts = raw.action_space.actions
        n = len(acts)
        l = logits_of(obs)[:n]
        p = np.exp(l - l.max()); p /= p.sum()
        types = [int(x.action_type) for x in acts]
        choice = int(np_rng.choice(n, p=p))
        if n == 2 and types[0] == types[1] and types[0] in (3, 4):
            opp = obs["opponent_permanents"][0]
            res[types[0]].append((
                gap(obs),
                gap(edit(obs, "opponent_permanents", weak)),
                gap(edit(obs, "opponent_permanents", strong)),
                gap(edit(obs, "agent_permanents", weak)),
                gap(edit(obs, "agent_permanents", strong)),
                gap(edit(obs, None, None, nofocus=True)),
                int(((opp[:, 6] > 0) | (opp[:, 7] > 0)).sum()),
            ))
            declared[types[0]][int(obs["actions"][0, choice, ACTION_DECLARED_INDEX])] += 1
        raw, _, done, _, _ = env.step(choice)
        if done: break
print("ckpt", ckpt.split("/")[-1][:24])
for t, name in ((3, "ATK"), (4, "BLK")):
    r = np.array(res[t])
    if not len(r): continue
    has = r[:, 6] > 0
    print(f"{name} n={len(r)} declared={declared[t][1]}/{sum(declared[t])} (opp has creatures in {has.sum()})")
    for i, label in enumerate(("base", "opp creatures 0/1 tapped", "opp creatures 9/9 untapped", "my creatures 0/1", "my creatures 9/9", "no focus")):
        col = r[has, i]; delta = col - r[has, 0]
        print(f"   {label:28s} gap mean={col.mean():6.2f} sd={col.std():5.2f} | delta mean={delta.mean():6.2f} sd={delta.std():5.2f}")
    if (~has).any():
        print(f"   base gap when opp has no creatures: mean={r[~has,0].mean():.2f} (n={(~has).sum()})")
