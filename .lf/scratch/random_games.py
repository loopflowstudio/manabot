"""Biased random games with Diaochan and Goblin Smuggler; count errors and self-targets."""
import json, random, time, managym
A = managym.ActionEnum
deck = {"Mountain": 22, "Diaochan, Artful Beauty": 10, "Goblin Smuggler": 14, "Gray Ogre": 14}
setup = managym.GameSetup([managym.PlayerConfig("a", deck), managym.PlayerConfig("b", deck)])
t = time.time(); errors = []; done = 0; activations = 0; self_offers = 0; self_picks = 0
for seed in range(60):
    rng = random.Random(seed); env = managym.Env(seed=seed)
    obs, _ = env.reset(setup)
    pending_source = None
    try:
        for step in range(3000):
            if obs.game_over: done += 1; break
            acts = obs.action_space.actions
            seat = obs.agent.player_index
            if obs.action_space.action_space_type == managym.ActionSpaceEnum.CHOOSE_TARGET:
                subj = json.loads(env.decision_offer_subjects_json(seat))
                names = [[o["object"]["label"] for o in s if "object" in o] for s in subj]
                if any("Diaochan, Artful Beauty" in n for n in names): self_offers += 1
                i = rng.randrange(len(acts))
                if "Diaochan, Artful Beauty" in names[i]: self_picks += 1
            else:
                pref = [i for i, a in enumerate(acts) if a.action_type in (A.PRIORITY_ACTIVATE_ABILITY, A.PRIORITY_PLAY_LAND, A.PRIORITY_CAST_SPELL)]
                i = rng.choice(pref) if pref and rng.random() < 0.85 else rng.randrange(len(acts))
                if acts[i].action_type == A.PRIORITY_ACTIVATE_ABILITY: activations += 1
            obs = env.step(i)[0]
    except Exception as e:  # noqa: BLE001
        errors.append((seed, repr(e)[:200]))
print(f"games 60, finished {done}, activations {activations}, target choices offering Diaochan {self_offers}, picks naming Diaochan {self_picks}")
print("errors", errors)
print(f"{time.time()-t:.1f}s")
