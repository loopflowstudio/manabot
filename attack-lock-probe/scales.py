"""Per-column value ranges of the float policy-input buffers over sampled games."""
import random
import numpy as np
import managym
from manabot.env.observation import ObservationSpace

space = ObservationSpace()
decks = list(managym.authored_deck_keys("elemental-world-v2"))
rng = random.Random(3)
hi: dict[str, np.ndarray] = {}
sq: dict[str, np.ndarray] = {}
cnt: dict[str, np.ndarray] = {}
for g in range(6):
    a, b = rng.sample(decks, 2)
    env = managym.Env(seed=500 + g, skip_trivial=True)
    raw, _ = env.reset([managym.authored_deck_setup("elemental-world-v2", d) for d in (a, b)])
    for _ in range(400):
        for k, v in space.encode(raw).items():
            v = np.asarray(v)
            if v.dtype.kind != "f" or v.ndim < 2:
                continue
            rows = v.reshape(-1, v.shape[-1]).astype(np.float64)
            live = rows[np.abs(rows).sum(1) > 0]
            if not len(live):
                continue
            hi[k] = np.maximum(hi.get(k, 0), np.abs(live).max(0))
            sq[k] = sq.get(k, 0) + (live**2).sum(0)
            cnt[k] = cnt.get(k, 0) + len(live)
        n = len(raw.action_space.actions)
        raw, _, term, trunc, _ = env.step(rng.randrange(n))
        if term or trunc:
            break
for k in sorted(hi):
    rms = np.sqrt(sq[k] / cnt[k])
    big = [(i, round(float(hi[k][i]), 2), round(float(rms[i]), 2)) for i in np.argsort(-hi[k])[:5]]
    print(f"{k:28s} cols={len(hi[k]):3d} median_max={np.median(hi[k][hi[k]>0]):.2f} top(col,max,rms)={big}")
