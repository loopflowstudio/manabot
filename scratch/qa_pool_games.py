"""Random self-play over the TLA pool corpus human builds (mtg282 pools-v2): each Koh deck against a
random corpus deck, actions uniform over non-pass offers 70% of the time."""
import collections, json, random, sys, time
import managym

print(managym.__file__, flush=True)
decks = [{"decklist": p["human_build"]} for p in json.load(open("../../experiments/data/mtg282/pools-v2/corpus.json"))["pools"]]
koh = [d for d in decks if "Koh, the Face Stealer" in d["decklist"]]
games, seed0 = int(sys.argv[1]), int(sys.argv[2])
out, errs, steps = collections.Counter(), collections.Counter(), 0
t0 = time.time()
for g in range(seed0, seed0 + games):
    rng = random.Random(g)
    a, b = rng.choice(koh), rng.choice(decks)
    seats = [a, b] if g % 2 == 0 else [b, a]
    env = managym.Env(seed=g)
    try:
        obs, _ = env.reset([managym.PlayerConfig(f"p{i}", d["decklist"], d.get("sideboard") or None, world=managym.WORLD_SETUP)
                            for i, d in enumerate(seats)])
        for _ in range(5000):
            acts = obs.action_space.actions
            non = [i for i, x in enumerate(acts) if not str(x.action_type).endswith("PassPriority")]
            act = rng.choice(non) if non and rng.random() < 0.7 else rng.randrange(len(acts))
            obs, r, term, trunc, info = env.step(act)
            steps += 1
            if term or trunc:
                out["finished"] += 1; break
        else:
            out["step_cap"] += 1
    except BaseException as e:
        out[type(e).__name__] += 1
        errs[(type(e).__name__, str(e).splitlines()[0][:160] if str(e) else "")] += 1
print(f"{games} games, {steps} steps, {time.time()-t0:.1f}s", dict(out))
for k, n in errs.most_common(): print(f"  {n:4d} {k}")
