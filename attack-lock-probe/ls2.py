import sys, re, collections
from etude.storage import storage_from_uri
s = storage_from_uri("r2://manabot/jobs")
for run in sys.argv[1:]:
    keys = s.keys(run + "/")
    print(run, len(keys))
    tops = collections.Counter("/".join(k.split("/")[1:3]) for k in keys)
    for t, n in tops.most_common(15): print("   ", t, n)
    pts = [k for k in keys if k.endswith(".pt")]
    for k in pts[:40]: print("   PT", k)
