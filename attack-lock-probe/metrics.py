import sys
from pathlib import Path
import numpy as np
from etude.train.read import read
src = sys.argv[1]
if src.startswith("r2://"):
    from etude.storage import storage_from_uri
    src = storage_from_uri(src)
else:
    src = Path(src)
run = read(src, sys.argv[2], sys.argv[3])
names = set(run.metrics())
def series(name):
    if name not in names: return {}
    p = run.points(name, "updates")
    return dict(zip([int(v) for v in p.x], p.y))
cols = ["tau","learning_rate","entropy","reference_kl","collection_kl","numerical/clip_fraction","numerical/optimizer_steps","numerical/legal_logit_gap_max","numerical/parameter_relative_delta","gradient_norm","advantage_abs_mean","rows","retained"]
data = {c: series(c) for c in cols}
def grp(t, field):
    out = {}
    for b in ("1-4","5+","terminal"):
        for k, v in series(f"selection_groups/{t}/{b}/{field}").items():
            out[k] = out.get(k, 0) + v
    return out
for t in (3, 4):
    data[f"t{t}rows"] = grp(t, "rows"); data[f"t{t}ret"] = grp(t, "retained")
ups = sorted(data["entropy"])
want = [u for u in ups if u in (1,2,5,10,15,20,25,30,40,50,75,100,150,200,300,400,500,600,800,1000,1200,1500,1952,2000,3000,4000,5000,5950)]
hdr = ["upd","tau","lr","H","refKL","colKL","clipf","steps","gapmax","reldelta","gnorm","|A|","rows","ret","atkrows","atkret","blkrows","blkret"]
print("\t".join(hdr))
for u in want:
    vals = [data[c].get(u, float("nan")) for c in cols] + [data[k].get(u, float("nan")) for k in ("t3rows","t3ret","t4rows","t4ret")]
    print(u, "\t".join(f"{v:.4g}" for v in vals), sep="\t")
