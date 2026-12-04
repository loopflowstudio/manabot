"""fetch_raw.py EXPERIMENT RUN...: download each run's raw learner policies."""
import sys
from pathlib import Path
from etude.storage import storage_from_uri
s = storage_from_uri("r2://manabot/jobs")
exp = sys.argv[1]; out = Path(sys.path[0]) / "ckpt"
for run in sys.argv[2:]:
    for k in sorted(s.keys(f"{exp}/{run}/out/policies/")):
        if k.endswith("-raw.safetensors"):
            u = int(k.split("/")[-1].split("-")[0])
            target = out / f"{run.split('@')[0]}-raw-u{u}.safetensors"
            if u and not target.exists(): target.write_bytes(s.get(k))
            if u: print(target.name)
