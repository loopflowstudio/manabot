"""fit.py CKPT RUNJSON: how fast does the fresh model learn a board-dependent attack rule?

Fixed dataset of DECLARE_ATTACKER decisions from random play. Target: declare iff the
attacker's power exceeds the largest toughness among the opponent's untapped creatures
(or the opponent has none). Cross-entropy on the two offers, Adam lr 1e-4 as in training.
TS_SCALE multiplies the permanent timestamp column (35).
"""
import json, os, random, sys, warnings
import numpy as np, torch
warnings.simplefilter("ignore")
import managym
from manabot.backends.torch.checkpoint import load_checkpoint
from manabot.backends.torch.arrays import on_device
from manabot.env.observation import ACTION_DECLARED_INDEX
ckpt, runjson = sys.argv[1], sys.argv[2]
TS = float(os.environ.get("TS_SCALE", "1"))
RULE = os.environ.get("RULE", "cross")
torch.manual_seed(0)
agent, space = load_checkpoint(ckpt); agent.train()
decks = json.loads(json.load(open(runjson))["declaration"]["config_json"])["training"]["regime"]["deck_source"]["decks"]
rng = random.Random(3); data = []; labels = []
g = 0
while len(data) < 1536:
    a, b = rng.sample(decks, 2); g += 1
    env = managym.Env(seed=9000 + g, skip_trivial=True)
    raw, _ = env.reset([managym.PlayerConfig("a", a["decklist"]), managym.PlayerConfig("b", b["decklist"])])
    for step in range(3000):
        acts = raw.action_space.actions; types = [int(x.action_type) for x in acts]
        if len(acts) == 2 and types[0] == types[1] == 3:
            o = space.encode(raw)
            f = int(o["action_focus"][0, 0]); c = o["agent_cards"].shape[0]
            me = o["agent_permanents"][f - 2 - 2 * c]
            opp = o["opponent_permanents"]; blockers = opp[(opp[:, -1] == 1) & (opp[:, 1] == 0) & ((opp[:, 6] > 0) | (opp[:, 7] > 0))]
            wall = blockers[:, 7].max() if len(blockers) else -1.0
            y = (me[6] > wall) if RULE == "cross" else (me[6] >= 0.25)
            decl_first = o["actions"][0, ACTION_DECLARED_INDEX] == 1
            labels.append(0 if (y == decl_first) else 1)  # index of the correct offer
            o["agent_permanents"][:, 35] *= TS; o["opponent_permanents"][:, 35] *= TS
            data.append(o)
        raw, _, done, _, _ = env.step(rng.randrange(len(acts)))
        if done: break
data, labels = data[:1536], np.array(labels[:1536])
decl = np.array([0 if d["actions"][0, ACTION_DECLARED_INDEX] == 1 else 1 for d in data])
print(f"TS_SCALE={TS} RULE={RULE} rows={len(data)} frac target=declare {np.mean(labels == decl):.3f}")
def batch(idx):
    obs = {k: np.stack([data[i][k] for i in idx]) for k in data[0]}
    return on_device(agent.prepare(obs), "cpu")
train, test = np.arange(1024), np.arange(1024, 1536)
opt = torch.optim.Adam(agent.parameters(), lr=1e-4)
def evaluate():
    agent.eval(); correct = 0
    with torch.no_grad():
        for s in range(0, len(test), 128):
            idx = test[s:s + 128]; logits, _ = agent.forward_distribution(batch(idx))
            correct += int((logits[:, :2].argmax(-1).numpy() == labels[idx]).sum())
    agent.train(); return correct / len(test)
order = np.random.default_rng(0)
print("step 0 test acc", round(evaluate(), 3))
for step in range(1, 601):
    idx = order.choice(train, 64, replace=False)
    logits, _ = agent.forward_distribution(batch(idx))
    loss = torch.nn.functional.cross_entropy(logits[:, :2], torch.as_tensor(labels[idx]))
    opt.zero_grad(); loss.backward(); opt.step()
    if step in (50, 100, 200, 300, 400, 600):
        print(f"step {step} loss {float(loss):.3f} test acc {evaluate():.3f}", flush=True)
