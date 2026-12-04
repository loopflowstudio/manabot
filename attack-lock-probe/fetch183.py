import json, sys
from pathlib import Path
from etude.storage import storage_from_uri
d = json.load(open("experiments/protocols/elemental-183-rent.json"))
cps = list(d["launched"].values())[-1]["state"]["checkpoints"]
print(sorted(int(k) for k in cps))
s = storage_from_uri("r2://manabot/jobs")
for u in sys.argv[1].split(","):
    key = cps[u]["artifact"]["uri"].split("r2://manabot/jobs/")[1]
    t = Path(sys.path[0]) / "ckpt" / f"mtg183-u{u}.pt"
    if not t.exists(): t.write_bytes(s.get(key))
    print("got", t.name, t.stat().st_size)
