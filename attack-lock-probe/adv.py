import sys
from etude.storage import storage_from_uri
from etude.train.read import read
run = read(storage_from_uri("r2://manabot/jobs"), sys.argv[1], sys.argv[2])
names = set(run.metrics())
def series(name):
    if name not in names: return {}
    p = run.points(name, "updates")
    return dict(zip([int(v) for v in p.x], p.y))
NAMES = {0:"LAND",1:"CAST",2:"PASS",3:"ATK",4:"BLK",5:"TARGET",6:"ACTIVATE",9:"SELECT",10:"DECLINE",11:"PAY",13:"TAP"}
ups = sorted(series("entropy"))
pick = [u for u in ups if u in (1,5,10,20,30,40,50,75,100,150,200,300,400,500,800,1000,1500,1952)] or ups[::max(1, len(ups)//12)]
print("run", sys.argv[2], "updates available", ups[0], "..", ups[-1])
for t in (3, 4, 2, 0, 1, 11, 5, 10):
    print(f"-- type {t} {NAMES.get(t)} (bin 5+): update rows retained | raw q0 q25 q50 q75 q100 | retained q0 q25 q50 q75 q100")
    base = f"selection_groups/{t}/5+/"
    rows, ret = series(base + "rows"), series(base + "retained")
    raw = [series(base + f"advantage_quantiles/{i}") for i in range(5)]
    rq = [series(base + f"retained_advantage_quantiles/{i}") for i in range(5)]
    for u in pick:
        if u not in rows: continue
        print(f"  {u:5d} {int(rows[u]):6d} {int(ret.get(u, 0)):5d} | " + " ".join(f"{q.get(u, float('nan')):+.3f}" for q in raw) + " | " + " ".join(f"{q.get(u, float('nan')):+.3f}" for q in rq))
