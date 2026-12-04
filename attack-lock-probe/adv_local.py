"""adv_local.py CKPT [RUNJSON|-] [games]: per-row GAE(0.5) advantages of sampled actions, by action type.

Self-play with the checkpoint (both seats, sampled). Advantages follow each player's own
decisions with terminal +/-1, lambda 0.5, baseline = the checkpoint's own critic.
"""
import json, random, sys, warnings
import numpy as np
import torch
warnings.simplefilter("ignore")
import managym
from manabot.env.observation import ACTION_DECLARED_INDEX

ckpt = sys.argv[1]
runjson = sys.argv[2] if len(sys.argv) > 2 else "-"
games = int(sys.argv[3]) if len(sys.argv) > 3 else 40
try:
    from manabot.backends.torch.checkpoint import load_checkpoint
except ImportError:
    from manabot.model.checkpoint import load_checkpoint
agent, space = load_checkpoint(ckpt)
agent.eval()
try:
    from manabot.backends.torch.policy import PolicyInference
    scope = PolicyInference(agent, cache_catalog=False).__enter__()
    forward = lambda obs: agent(scope.prepare(obs))
except ImportError:
    try:
        from manabot.model.inference import PolicyInference
        scope = PolicyInference(agent).__enter__()
        forward = lambda obs: agent(scope.prepare({k: torch.as_tensor(v) for k, v in obs.items()}))
    except ImportError:
        from manabot.training.learning.learner import observation_tensors
        forward = lambda obs: agent(observation_tensors(obs, "cpu"))

regime = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"] if runjson != "-" else {}
ELEMENTAL = "deck_source" not in regime
decks = list(managym.authored_deck_keys("elemental-world-v2")) if ELEMENTAL else regime["deck_source"]["decks"]
rng = random.Random(11); np_rng = np.random.default_rng(11)
LAM = 0.5
rows = []  # (type, declared, advantage, delta)
for g in range(games):
    a, b = rng.sample(decks, 2)
    env = managym.Env(seed=5000 + g, skip_trivial=True)
    setup = [managym.authored_deck_setup("elemental-world-v2", a), managym.authored_deck_setup("elemental-world-v2", b)] if ELEMENTAL else [managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])]
    raw, _ = env.reset(setup)
    track = {0: [], 1: []}  # per player: (type, declared, value)
    winner = None
    for step in range(4000):
        obs = {k: v[None] for k, v in space.encode(raw).items()}
        with torch.no_grad():
            logits, value = forward(obs)
        acts = raw.action_space.actions
        n = len(acts)
        l = logits[0, :n].double().numpy(); p = np.exp(l - l.max()); p /= p.sum()
        choice = int(np_rng.choice(n, p=p))
        track[raw.agent.player_index].append((int(acts[choice].action_type), int(obs["actions"][0, choice, ACTION_DECLARED_INDEX]), float(value[0])))
        raw, _, done, _, info = env.step(choice)
        if done:
            winner = info.get("winner_index")
            break
    if winner is None:
        continue
    for player, seq in track.items():
        reward = 1.0 if winner == player else -1.0
        adv = 0.0
        out = []
        for i in reversed(range(len(seq))):
            v = seq[i][2]
            delta = (reward - v) if i == len(seq) - 1 else (seq[i + 1][2] - v)
            adv = delta + LAM * adv
            out.append((seq[i][0], seq[i][1], adv, delta))
        rows.extend(out)
r = np.array(rows)
A = r[:, 2]
threshold = max(np.quantile(np.abs(A), 0.75), 0.01)
ret = np.abs(A) >= threshold
print("ckpt", ckpt.split("/")[-1][:28], "rows", len(r), "retain threshold", round(float(threshold), 4), "overall mean A", round(float(A.mean()), 4))
NAMES = {0:"LAND",1:"CAST",2:"PASS",3:"ATK",4:"BLK",5:"TARGET",6:"ACTIVATE",11:"PAY",13:"TAP"}
print("type        n   meanA    medA  frac>0 | retained n  meanA   medA  frac>0 | sum of retained A / all retained rows")
def line(name, m):
    if m.sum() < 5: return
    mr = m & ret
    print(f"{name:9s} {m.sum():5d} {A[m].mean():+.4f} {np.median(A[m]):+.4f} {np.mean(A[m] > 0):.2f} | {mr.sum():5d} {A[mr].mean() if mr.any() else float('nan'):+.4f} {np.median(A[mr]) if mr.any() else float('nan'):+.4f} {np.mean(A[mr] > 0) if mr.any() else float('nan'):.2f}")
for t, name in NAMES.items():
    line(name, r[:, 0] == t)
for t, name in ((3, "ATK"), (4, "BLK")):
    line(name + " decl", (r[:, 0] == t) & (r[:, 1] == 1))
    line(name + " pass", (r[:, 0] == t) & (r[:, 1] == 0))
