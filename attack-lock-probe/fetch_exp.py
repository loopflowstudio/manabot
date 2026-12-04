"""fetch_exp.py EXPERIMENT RUN...: download each run's stored checkpoints via Etude's reader."""
import sys
from pathlib import Path
from etude.storage import storage_from_uri
from etude.train.read import read
storage = storage_from_uri("r2://manabot/jobs")
exp = sys.argv[1]
out = Path(sys.path[0]) / "ckpt"
for run in sys.argv[2:]:
    try:
        r = read(storage, exp, run)
    except Exception as e:
        print(run, "ERR", type(e).__name__, str(e)[:200]); continue
    for c in r.checkpoints:
        u = int(c.at["updates"]); target = out / f"{run.split('@')[0]}-u{u}.pt"
        if u and not target.exists():
            uri = c.artifact.uri
            key = uri.split("r2://manabot/jobs/", 1)[-1]
            target.write_bytes(storage.get(key))
        print(run, u, c.artifact.uri[:120], target.exists())
