import sys
from etude.storage import storage_from_uri
from etude.train.read import read
storage = storage_from_uri("r2://manabot/jobs")
for exp, run in [a.split(":") for a in sys.argv[1:]]:
    try:
        r = read(storage, exp, run)
    except Exception as e:
        print(run, "ERR", type(e).__name__, str(e)[:300]); continue
    print(run, len(r.checkpoints))
    for c in r.checkpoints:
        print("  ", c.at, c.artifact.uri, c.artifact.sha256, c.artifact.size_bytes)
