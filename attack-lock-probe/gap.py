"""gap.py CKPT RUNJSON [games]: self-play with the checkpoint on its own training decks.

Reports per action-space-type entropy, and for DECLARE_ATTACKER/BLOCKER the
declare-minus-decline logit gap, with and without the focus object.
"""
import collections, json, random, sys, warnings
from dataclasses import replace
import numpy as np
import torch
warnings.simplefilter("ignore")
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.policy import PolicyInference
from manabot.env.observation import ACTION_DECLARED_INDEX
import managym

ckpt, runjson = sys.argv[1], sys.argv[2]
games = int(sys.argv[3]) if len(sys.argv) > 3 else 12
agent, space = load_checkpoint(ckpt)
agent.eval()
decks = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"]["deck_source"]["decks"]
rng = random.Random(7)
np_rng = np.random.default_rng(7)
ent = collections.defaultdict(list)
gaps = {3: [], 4: []}
gaps_nofocus = {3: [], 4: []}
declared = {3: [0, 0], 4: [0, 0]}
feat = {3: [], 4: []}
mass = collections.defaultdict(list)
NAMES = {0:"LAND",1:"CAST",2:"PASS",3:"ATK",4:"BLK",5:"TARGET",6:"ACTIVATE",7:"SCRY_KEEP",8:"SCRY_BOTTOM",9:"SELECT",10:"DECLINE",11:"PAY",12:"MODE",13:"TAP",14:"LEARN_TAKE",15:"LEARN_DISCARD",16:"TRIGGER"}
with PolicyInference(agent, cache_catalog=False) as scope:
    for g in range(games):
        a, b = rng.sample(decks, 2)
        env = managym.Env(seed=1000 + g, skip_trivial=True)
        raw, _ = env.reset([managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])])
        for step in range(3000):
            obs = {k: v[None] for k, v in space.encode(raw).items()}
            prepared = scope.prepare(obs)
            with torch.no_grad():
                logits, _ = agent(prepared)
                masked = replace(prepared, focus_mask=torch.zeros_like(prepared.focus_mask))
                logits_nf, _ = agent(masked)
            acts = raw.action_space.actions
            n = len(acts)
            l = logits[0, :n].double().numpy()
            p = np.exp(l - l.max()); p /= p.sum()
            kind = int(raw.action_space.action_space_type)
            ent[kind].append((float(-(p * np.log(p.clip(1e-300))).sum()), np.log(n), float(l.max() - l.min())))
            types = [int(x.action_type) for x in acts]
            if len(set(types)) > 1:
                for t in set(types):
                    mass[(kind, t)].append(float(sum(p[i] for i in range(n) if types[i] == t)))
            if n == 2 and types[0] == types[1] and types[0] in (3, 4):
                d = obs["actions"][0, :2, ACTION_DECLARED_INDEX]
                yes, no = (0, 1) if d[0] == 1 else (1, 0)
                gaps[types[0]].append(l[yes] - l[no])
                lnf = logits_nf[0, :n].double().numpy()
                gaps_nofocus[types[0]].append(lnf[yes] - lnf[no])
            choice = int(np_rng.choice(n, p=p))
            if n == 2 and types[0] in (3, 4):
                declared[types[0]][int(obs["actions"][0, choice, ACTION_DECLARED_INDEX])] += 1
            raw, _, done, _, _ = env.step(choice)
            if done:
                break
print("ckpt", ckpt.split("/")[-1])
print("kind  n   meanH  meanH/log(n)  mean-gap(max-min)  frac H<0.01")
for kind, rows in sorted(ent.items()):
    r = np.array(rows)
    multi = r[r[:, 1] > 0]
    print(f"{kind:4d} {len(r):4d} {r[:,0].mean():.3f} {np.mean(multi[:,0]/multi[:,1]) if len(multi) else float('nan'):.3f} {r[:,2].mean():8.2f} {np.mean(r[:,0]<0.01):.2f}")
for t, name in ((3, "ATK"), (4, "BLK")):
    g = np.array(gaps[t]); gn = np.array(gaps_nofocus[t])
    if len(g):
        print(f"{name} n={len(g)} declared={declared[t][1]}/{sum(declared[t])} gap mean={g.mean():.2f} sd={g.std():.2f} min={g.min():.2f} p10={np.percentile(g,10):.2f} p50={np.median(g):.2f} max={g.max():.2f} | no-focus gap mean={gn.mean():.2f} sd={gn.std():.2f} min={gn.min():.2f}")

print("when >1 action type is offered: kind/type  n  mean-mass  frac>0.999  frac<0.001")
for (kind, t), v in sorted(mass.items()):
    v = np.array(v)
    if len(v) >= 5:
        print(f"  kind {kind:2d} {NAMES.get(t,t):>9} n={len(v):4d} mass={v.mean():.3f} >.999={np.mean(v>0.999):.2f} <.001={np.mean(v<0.001):.2f}")
