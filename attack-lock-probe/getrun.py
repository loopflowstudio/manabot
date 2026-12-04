import sys
from etude.storage import storage_from_uri
s = storage_from_uri("r2://manabot/jobs")
for run in sys.argv[1:]:
    open(f"{sys.path[0]}/{run}.run.json", "wb").write(s.get(run + "/run.json"))
