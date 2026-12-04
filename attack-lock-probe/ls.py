import sys, json
from etude.storage import storage_from_uri
s = storage_from_uri("r2://manabot/jobs")
for run in sys.argv[1:]:
    keys = s.keys(run + "/")
    print(run, len(keys))
    ck = [k for k in keys if "checkpoint" in k]
    other = [k for k in keys if "checkpoint" not in k]
    for k in other[:25]: print("  ", k)
    print("  checkpoints:", len(ck)); 
    for k in ck[:8] + ck[-3:]: print("    ", k)
    try:
        d = json.loads(s.get(run + "/run.json"))
        print("  experiment:", d.get("experiment"), d["declaration"].get("job_name"))
    except Exception as e:
        print("  run.json ERR", e)
