"""Where does action_focus point on real DECLARE_ATTACKER/BLOCKER decisions?"""
import random
import sys

import numpy as np

from manabot.env.observation import ACTION_DECLARED_INDEX, ObservationSpace
from manabot.infra.config import ObservationConfig
import managym

version = int(sys.argv[1])
space = ObservationSpace(ObservationConfig(policy_input_version=version))
enc = space.encoder
rng = random.Random(3)
env = managym.Env(seed=5, skip_trivial=True)
configs = [managym.authored_deck_setup("ur-lessons-vs-gw-allies", k) for k in ("ur_lessons", "gw_allies")]
raw, _ = env.reset(configs)
seen = 0
keys_printed = False
for step in range(4000):
    acts = raw.action_space.actions
    types = {int(a.action_type) for a in acts}
    if types & {3, 4} and seen < 6:
        obs = space.encode(raw)
        if not keys_printed:
            print({k: v.shape for k, v in obs.items()})
            keys_printed = True
        seen += 1
        focus = obs["action_focus"][: len(acts)]
        print("types", [int(a.action_type) for a in acts], "declared", obs["actions"][: len(acts), ACTION_DECLARED_INDEX], "native focus ids", [list(a.focus) for a in acts])
        print(" focus idx", focus.tolist())
        # region sizes
        sizes = [("agent_player", 1), ("opponent_player", 1)]
        for k in ("agent_cards", "opponent_cards", "agent_permanents", "opponent_permanents"):
            sizes.append((k, obs[k].shape[0]))
        if "stack" in obs:
            sizes.append(("stack", obs["stack"].shape[0]))
        for f in focus[0]:
            if f < 0:
                continue
            off = int(f)
            for name, n in sizes:
                if off < n:
                    valid_key = {"agent_cards": "agent_cards_valid", "opponent_cards": "opponent_cards_valid", "agent_permanents": "agent_permanents_valid", "opponent_permanents": "opponent_permanents_valid", "stack": "stack_valid"}.get(name)
                    v = obs[valid_key][off] if valid_key and valid_key in obs else None
                    row = obs[name][off] if obs[name].ndim == 2 else obs[name]
                    print(f"  focus {int(f)} -> {name}[{off}] valid={v} nonzero={np.count_nonzero(row)}")
                    break
                off -= n
            else:
                print(f"  focus {int(f)} -> OUT OF RANGE")
        me = raw.agent_permanents
        print("  agent perms:", [(p.id, getattr(p, 'registry_key', None)) for p in me][:12])
    raw, _, done, _, _ = env.step(rng.randrange(len(acts)))
    if done:
        raw, _ = env.reset(configs)
print("seen", seen)
