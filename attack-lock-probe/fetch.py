"""fetch.py RUN u1,u2,... : download checkpoints at those updates."""
import json, sys
from pathlib import Path
from etude.storage import storage_from_uri
s = storage_from_uri("r2://manabot/jobs")
run, wanted = sys.argv[1], {int(u) for u in sys.argv[2].split(",")}
out = Path(sys.path[0]) / "ckpt"
found = {}
for k in s.keys(f"{run}/checkpoints/"):
    if k.endswith(".json"):
        d = json.loads(s.get(k))
        at = d.get("at", d)
        u = at.get("updates")
        if u is not None: found[int(u)] = k[:-5] + ".pt"
print(run, sorted(found))
for u in sorted(wanted & set(found)):
    target = out / f"{run}-u{u}.pt"
    if not target.exists():
        target.write_bytes(s.get(found[u]))
    print("got", target, target.stat().st_size)
