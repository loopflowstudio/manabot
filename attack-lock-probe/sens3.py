"""sens.py CKPT RUNJSON [games]: does the attack/block gap respond to the board?"""
import json, random, sys, warnings
import numpy as np
import torch
warnings.simplefilter("ignore")
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.model.inference import PolicyInference
from manabot.env.observation import ACTION_DECLARED_INDEX
import managym

ckpt, runjson = sys.argv[1], sys.argv[2]
games = int(sys.argv[3]) if len(sys.argv) > 3 else 10
agent, space = load_checkpoint(ckpt)
agent.eval()
regime = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"]
ELEMENTAL = "deck_source" not in regime
decks = list(managym.authored_deck_keys("elemental-world-v2")) if ELEMENTAL else regime["deck_source"]["decks"]
rng = random.Random(7); np_rng = np.random.default_rng(7)
res = {3: [], 4: []}
declared = {3: [0, 0], 4: [0, 0]}

def gap(scope, obs):
    with torch.no_grad():
        logits, _ = agent(scope.prepare({k: torch.as_tensor(v) for k, v in obs.items()}))
    l = logits[0, :2].double().numpy()
    d = obs["actions"][0, :2, ACTION_DECLARED_INDEX]
    return (l[0] - l[1]) if d[0] == 1 else (l[1] - l[0])

def edit(obs, key, fn):
    out = {k: v.copy() for k, v in obs.items()}
    rows = out[key][0]
    creature = (rows[:, 6] > 0) | (rows[:, 7] > 0)
    fn(rows, creature)
    return out

def weak(rows, c): rows[c, 6] = 0.0; rows[c, 7] = 0.1; rows[c, 1] = 1.0
def strong(rows, c): rows[c, 6] = 0.9; rows[c, 7] = 0.9; rows[c, 1] = 0.0

with PolicyInference(agent) as scope:
    for g in range(games):
        a, b = rng.sample(decks, 2)
        env = managym.Env(seed=1000 + g, skip_trivial=True)
        raw, _ = env.reset([managym.authored_deck_setup("elemental-world-v2", a), managym.authored_deck_setup("elemental-world-v2", b)] if ELEMENTAL else [managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])])
        for step in range(3000):
            obs = {k: v[None] for k, v in space.encode(raw).items()}
            with torch.no_grad():
                logits, _ = agent(scope.prepare({k: torch.as_tensor(v) for k, v in obs.items()}))
            acts = raw.action_space.actions
            n = len(acts)
            l = logits[0, :n].double().numpy()
            p = np.exp(l - l.max()); p /= p.sum()
            types = [int(x.action_type) for x in acts]
            if n == 2 and types[0] == types[1] and types[0] in (3, 4):
                opp_creatures = int(((obs["opponent_permanents"][0][:, 6] > 0) | (obs["opponent_permanents"][0][:, 7] > 0)).sum())
                res[types[0]].append((
                    gap(scope, obs),
                    gap(scope, edit(obs, "opponent_permanents", weak)),
                    gap(scope, edit(obs, "opponent_permanents", strong)),
                    gap(scope, edit(obs, "agent_permanents", weak)),
                    gap(scope, edit(obs, "agent_permanents", strong)),
                    opp_creatures,
                ))
            choice = int(np_rng.choice(n, p=p))
            if n == 2 and types[0] == types[1] and types[0] in (3, 4):
                declared[types[0]][int(obs["actions"][0, choice, ACTION_DECLARED_INDEX])] += 1
            raw, _, done, _, _ = env.step(choice)
            if done: break
print("ckpt", ckpt.split("/")[-1])
for t, name in ((3, "ATK"), (4, "BLK")):
    r = np.array(res[t])
    if not len(r): continue
    has = r[:, 5] > 0
    print(f"{name} n={len(r)} declared={declared[t][1]}/{sum(declared[t])} (opp has creatures in {has.sum()})")
    for i, label in enumerate(("base", "opp creatures 0/1 tapped", "opp creatures 9/9 untapped", "my creatures 0/1", "my creatures 9/9")):
        col = r[has, i]
        delta = col - r[has, 0]
        print(f"   {label:28s} gap mean={col.mean():6.2f} sd={col.std():5.2f} | delta mean={delta.mean():6.2f} sd={delta.std():5.2f}")
    if (~has).any():
        print(f"   base gap when opp has no creatures: mean={r[~has,0].mean():.2f} (n={(~has).sum()})")
