"""script.py [games]: scripted players, no model. Seat X declares attackers with prob pa and
blockers with prob pb; everything else uniformly random; opponent is 50/50. X's win rate."""
import random, sys, warnings
warnings.simplefilter("ignore")
try:
    import managym; managym.authored_deck_keys
except Exception:
    from manabot import managym
games = int(sys.argv[1]) if len(sys.argv) > 1 else 300
pack = "elemental-world-v2"
keys = list(managym.authored_deck_keys(pack))
stats = {}
def play(g, pa, pb):
    rng = random.Random(g)
    a, b = random.Random(g // 2).sample(keys, 2)
    x = g % 2
    env = managym.Env(seed=50000 + g // 2, skip_trivial=True)
    raw, _ = env.reset([managym.authored_deck_setup(pack, a), managym.authored_deck_setup(pack, b)])
    for _ in range(40000):
        acts = raw.action_space.actions; t = [int(q.action_type) for q in acts]
        who = raw.agent.player_index
        if len(acts) == 2 and t in ([3, 3], [4, 4]):
            d0 = getattr(acts[0], "declared", True)
            p = (pa if t[0] == 3 else pb) if who == x else 0.5
            want = rng.random() < p
            i = 0 if want == bool(d0) else 1
        else:
            i = rng.randrange(len(acts))
        raw, r, done, _, info = env.step(i)
        if done:
            if not raw.won and r == 0: return None
            winner = raw.agent.player_index if raw.won else 1 - raw.agent.player_index
            return winner == x
    return None
for name, pa, pb in (("always attack, 50% block", 1.0, 0.5), ("never attack, 50% block", 0.0, 0.5), ("50% attack, always block", 0.5, 1.0), ("50% attack, never block", 0.5, 0.0), ("always attack, always block", 1.0, 1.0)):
    res = [play(g, pa, pb) for g in range(games)]
    done = [r for r in res if r is not None]
    print(f"{name:30s} win {sum(done)/max(1,len(done)):.3f} n={len(done)}", flush=True)
